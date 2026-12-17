# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
from contextlib import nullcontext
from typing import List, Optional, Set, Tuple, Union

from torch import Tensor

from megatron.core import tensor_parallel
from megatron.core.context_parallel import ContextParallelLayoutState
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.fp4_utils import get_fp4_context
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm.mamba_layer_config import MambaLayerConfig
from megatron.core.tensor_observation import observe_layer_residuals
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer

if HAVE_TE:
    from megatron.core.extensions.transformer_engine import te_checkpoint
else:
    te_checkpoint = None


def should_recompute_chunkpipe(config: TransformerConfig, *, training: bool) -> bool:
    """Select full-layer recompute for the current scheduled ChunkPipe forward."""
    if not training or not config.enable_chunkpipe:
        return False
    if config.recompute_granularity == 'full':
        raise ValueError("Explicit full activation recomputation is not supported with ChunkPipe.")

    if config.sft_chunkpipe_mode:
        group_size = config.chunkpipe_current_group_size
        if group_size <= 0:
            raise ValueError("ChunkPipe SFT requires the actual group size before model forward.")
        chunk_idx = config.chunkpipe_chunk_idx_in_group
    else:
        group_size = config.chunk_num_per_seq
        chunk_idx = config.chunkpipe_forward_microbatch % group_size

    recompute = chunk_idx + config.keep_activations_chunks < group_size
    if recompute and config.fine_grained_activation_offloading:
        raise ValueError(
            "Fine-grained activation offloading is not supported with full-layer "
            "recomputation; the recompute closure does not preserve the offload "
            "last-layer marker."
        )
    return recompute


def checkpointed_forward(
    self: MegatronModule,
    hidden_states: Tensor,
    attention_mask: Tensor,
    context: Optional[Tensor],
    context_mask: Optional[Tensor],
    rotary_pos_emb: Tensor,
    attention_bias: Optional[Tensor],
    packed_seq_params: PackedSeqParams,
    use_inner_quantization_context: bool,
    padding_mask: Optional[Tensor] = None,
    extract_layer_indices: Optional[Set[int]] = None,
    layer_offset: int = 0,
    cp_layout_state: Optional[ContextParallelLayoutState] = None,
    packed_sequence_cp_metadata: object | None = None,
    input_ids: Optional[Tensor] = None,
    recompute_num_layers: Optional[int] = None,
    *,
    recompute_for_chunkpipe: bool = False,
    **kwargs,
) -> Union[Tensor, Tuple[Tensor, Tensor]]:
    """Forward method with activation checkpointing.

    Args:
        extract_layer_indices (Set[int], optional): Global layer
            indices (across all pipeline stages) from which to
            extract features.
        layer_offset (int): The global layer offset for the current
            pipeline stage. Used to convert local layer indices to
            global indices when checking extract_layer_indices.
        cp_layout_state (ContextParallelLayoutState, optional): CP layout state for this forward.
        packed_sequence_cp_metadata (optional): Packed-sequence CP metadata for Mamba layers.
        input_ids (Tensor, optional): Token IDs forwarded to hash-routed MoE layers.
        recompute_num_layers (int, optional): Per-pipeline-stage recompute count resolved by the
            caller. Defaults to ``config.recompute_num_layers``.
        recompute_for_chunkpipe (bool): Checkpoint each layer independently for a ChunkPipe
            forward selected by the caller, without using the configured layer window.
        **kwargs: Additional non-specialized arguments forwarded to TransformerLayer.

    Returns:
        If extract_layer_indices is empty: hidden_states tensor
        If extract_layer_indices is non-empty: (hidden_states, intermediate_hidden_states) tuple
    """
    if extract_layer_indices is None:
        extract_layer_indices = set()
    intermediate_hidden_states: List[Tensor] = []

    # Wrap non-dual RoPE to tuple to unify custom_forward interface.
    is_dual_rope = isinstance(rotary_pos_emb, (tuple, list))
    assert not is_dual_rope or len(rotary_pos_emb) == 2, "Dual RoPE input length is not equal to 2"
    rotary_pos_emb = rotary_pos_emb if is_dual_rope else (None, rotary_pos_emb)

    def custom(start: int, end: int):
        def custom_forward(
            hidden_states,
            attention_mask,
            context,
            context_mask,
            rotary_pos_emb_local,
            rotary_pos_emb_global,
            padding_mask=None,
            input_ids=None,
        ):
            rotary_pos_emb = (
                (rotary_pos_emb_local, rotary_pos_emb_global)
                if is_dual_rope
                else rotary_pos_emb_global
            )

            for index in range(start, end):
                # Use self.layers[index] (not self._get_layer) so this
                # function works for both TransformerBlock and HybridStack.
                layer = self.layers[index]
                layer_packed_seq_params = packed_seq_params
                if cp_layout_state is not None:
                    hidden_states, layer_packed_seq_params = cp_layout_state.prepare_layer(
                        index, hidden_states
                    )
                # Keep both residuals in the layer's layout, inside the CP conversions.
                residual_accumulator = hidden_states

                # Get appropriate inner quantization context
                if use_inner_quantization_context:
                    if self.config.fp8:
                        inner_quantization_context = get_fp8_context(
                            self.config, layer.layer_number - 1
                        )
                    # TODO: check if fp4 is supported in this case
                    elif self.config.fp4:
                        inner_quantization_context = get_fp4_context(
                            self.config, layer.layer_number - 1
                        )
                    else:
                        inner_quantization_context = nullcontext()
                else:
                    inner_quantization_context = nullcontext()

                # Build the full TransformerLayer kwarg set; for non-TL
                # layers (currently MambaLayer in HybridStack) pop the kwargs
                # they don't accept and treat the return as a single tensor.
                layer_kwargs = dict(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    context=context,
                    context_mask=context_mask,
                    rotary_pos_emb=rotary_pos_emb,
                    attention_bias=attention_bias,
                    inference_context=None,
                    packed_seq_params=layer_packed_seq_params,
                    padding_mask=padding_mask,
                )
                inner_layer = getattr(layer, "inner_layer", layer)
                router = getattr(getattr(inner_layer, "mlp", None), "router", None)
                if input_ids is not None and getattr(router, "is_hash_layer", False):
                    layer_kwargs["input_ids"] = input_ids
                if isinstance(layer, TransformerLayer) or isinstance(
                    getattr(layer, "inner_layer", None), TransformerLayer
                ):
                    layer_kwargs.update(kwargs)
                with inner_quantization_context:
                    if isinstance(layer, TransformerLayer):
                        hidden_states, context = layer(**layer_kwargs)
                    elif isinstance(getattr(layer, "inner_layer", None), TransformerLayer):
                        # Hybrid mHC wrappers accept the TransformerLayer execution inputs,
                        # including hash-routing token IDs, but not cross-attention-only kwargs.
                        for k in ("context", "context_mask", "attention_bias"):
                            layer_kwargs.pop(k, None)
                        hidden_states, context = layer(**layer_kwargs)
                    else:  # MambaLayer (HybridStack `M` slot)
                        for k in (
                            "context",
                            "context_mask",
                            "attention_bias",
                            "padding_mask",
                            "input_ids",
                        ):
                            layer_kwargs.pop(k, None)
                        if (
                            packed_sequence_cp_metadata is not None
                            and type(layer.config) is MambaLayerConfig
                            and layer.config.linear_cp_mode == "chunkwise"
                        ):
                            layer_kwargs["packed_sequence_cp_metadata"] = (
                                packed_sequence_cp_metadata
                            )
                        hidden_states = layer(**layer_kwargs)
                        context = None

                # Some layer paths may still return a tuple (defensive).
                if isinstance(hidden_states, tuple):
                    hidden_states = hidden_states[0]
                observe_layer_residuals(layer, residual_accumulator, hidden_states)
                if cp_layout_state is not None:
                    hidden_states = cp_layout_state.finalize_layer(index, hidden_states)
            return hidden_states, context

        return custom_forward

    def chunk_runner(start: int, end: int, use_checkpoint: bool):
        nonlocal hidden_states, context
        cf = custom(start, end)
        # Unpack the RoPE tuple as torch cannot save tuples for backward pass.
        args = (
            hidden_states,
            attention_mask,
            context,
            context_mask,
            *rotary_pos_emb,
            padding_mask,
            input_ids,
        )
        if use_checkpoint:
            # Precision-aware activation checkpoint: TE under FP8/FP4,
            # tensor_parallel under BF16/FP16/FP32.
            if self.config.fp8 or self.config.fp4:
                hidden_states, context = te_checkpoint(
                    cf,
                    self.config.distribute_saved_activations,
                    tensor_parallel.random.get_cuda_rng_tracker,
                    self.pg_collection.tp,
                    *args,
                )
            else:
                hidden_states, context = tensor_parallel.checkpoint(
                    cf, self.config.distribute_saved_activations, *args
                )
        else:
            # Note: original block-branch no-checkpoint path omitted padding_mask
            # (relied on its default=None); restored here for consistency.
            hidden_states, context = cf(*args)

        if (end - 1 + layer_offset) in extract_layer_indices:
            intermediate_hidden_states.append(hidden_states)

    num_recompute_layers = (
        self.config.recompute_num_layers
        if recompute_num_layers is None
        else recompute_num_layers
    )

    if recompute_for_chunkpipe:
        for layer_idx in range(self.num_layers_per_pipeline_rank):
            chunk_runner(layer_idx, layer_idx + 1, True)
    elif self.config.recompute_method == 'uniform':
        # Uniformly divide the total number of layers and checkpoint
        # the input activation of each divided chunk.
        layer_idx = 0
        while layer_idx < self.num_layers_per_pipeline_rank:
            chunk_end = min(
                layer_idx + num_recompute_layers, self.num_layers_per_pipeline_rank
            )
            chunk_runner(layer_idx, chunk_end, True)
            layer_idx += num_recompute_layers
    elif self.config.recompute_method == 'block':
        # Checkpoint the input activation of only a set number of individual
        # layers and skip the rest. Need at least one input tensor with
        # gradient computation for the re-entrant autograd engine, so under
        # FP8/FP4 we skip checkpointing while hidden_states.requires_grad
        # is False (these slots get pushed past the recompute window).
        recompute_skip_num_layers = 0
        for layer_idx in range(self.num_layers_per_pipeline_rank):
            if (self.config.fp8 or self.config.fp4) and not hidden_states.requires_grad:
                recompute_skip_num_layers += 1
            use_checkpoint = (
                layer_idx >= recompute_skip_num_layers
                and layer_idx < num_recompute_layers + recompute_skip_num_layers
            )
            chunk_runner(layer_idx, layer_idx + 1, use_checkpoint)
    else:
        raise ValueError("Invalid activation recompute method.")

    # Return intermediate hidden states if feature extraction was requested
    if len(extract_layer_indices) > 0:
        return hidden_states, intermediate_hidden_states

    return hidden_states
