# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Differentiable KV prefixes and shared ChunkPipe input contracts."""

from collections import defaultdict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Optional

import torch
from torch.nn.functional import scaled_dot_product_attention
from torch.utils.checkpoint import checkpoint

from megatron.core.tensor_parallel.mappings import (
    gather_from_sequence_parallel_region,
    scatter_to_sequence_parallel_region,
)

_full_decoder_replay = ContextVar("chunkpipe_full_decoder_replay", default=0)


def is_full_decoder_replaying() -> bool:
    """Whether the active decoder call is the numerical-parity replay."""
    return _full_decoder_replay.get() != 0


def full_decoder_replay_phase() -> int:
    """Zero for chunks, one for the output replay, and two for backward replay."""
    return _full_decoder_replay.get()


def _zigzag_rows(length, group, device):
    width = length // (2 * group.size())
    rows = torch.arange(width, device=device)
    front = group.rank() * width
    return torch.cat((rows + front, rows + length - front - width))


def _gather_zigzag(tensor, group):
    """Undo front/mirrored-tail CP sharding. Backward sums all query ranks' dK/dV."""
    gathered = gather_from_sequence_parallel_region(tensor, group=group)
    pieces = gathered.chunk(2 * group.size())
    return torch.cat(pieces[::2] + pieces[::-2])


class _PackedGqaKv(torch.autograd.Function):
    """Expand GQA heads while preserving FA2's BF16 per-head reduction order."""

    @staticmethod
    def forward(ctx, tensor, repetitions):
        ctx.repetitions = repetitions
        ctx.key_heads = tensor.shape[2]
        return tensor.repeat_interleave(repetitions, dim=2)

    @staticmethod
    def backward(ctx, grad_output):
        sequence, batch, query_heads, *trailing = grad_output.shape
        grouped = grad_output.reshape(
            sequence, batch, ctx.key_heads, ctx.repetitions, *trailing
        )
        reduced = grouped.to(torch.bfloat16).sum(dim=3).to(grad_output.dtype)
        return reduced, None


class _KeepFp32Gradient(torch.autograd.Function):
    """Run in activation dtype while retaining FP32 gradients for the prefix."""

    @staticmethod
    def forward(ctx, tensor, dtype):
        ctx.input_dtype = tensor.dtype
        return tensor.to(dtype)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.to(ctx.input_dtype), None


@dataclass
class DecoderChunk:
    start: int
    end: int
    prefix: dict
    router_inputs: dict
    kv: dict = field(default_factory=dict)
    sequence_ids: Optional[torch.Tensor] = None
    row_valid: Optional[torch.Tensor] = None
    rotary_positions: Optional[torch.Tensor] = None
    rotary_length: Optional[int] = None
    sequence_length: Optional[int] = None
    replaying: bool = False
    forward_complete: bool = False
    document_offsets: Optional[list[int]] = None
    checkpointed: bool = False
    full_decoder_replay: bool = False
    projection_forward_id: Optional[object] = None
    projection_context: Optional[object] = None
    cp_group: Optional[torch.distributed.ProcessGroup] = None
    query_rows: Optional[torch.Tensor] = None
    defer_final_layernorm: bool = False

    def rotary_rows(self, embeddings):
        if self.cp_group is not None:
            return _gather_zigzag(embeddings, self.cp_group).index_select(0, self.query_rows)
        rows = slice(self.start, self.end)
        if self.rotary_positions is None:
            return embeddings[rows]
        return embeddings.index_select(0, self.rotary_positions[rows])

    def get_state(self, layer, key):
        """Read this layer's named state from the preceding chunk, if present."""
        return self.prefix.get((layer, key))

    def set_state(self, layer, key, state):
        """Publish this chunk's state without detaching its autograd graph."""
        self.kv[layer, key] = state

    def extend_kv(
        self,
        layer,
        key,
        value,
        *,
        shared_rotary_dim=0,
        accumulate_gradients_fp32=False,
        repeat_heads=1,
    ):
        if self.cp_group is not None:
            key = _gather_zigzag(key, self.cp_group)
            value = _gather_zigzag(value, self.cp_group)
        if shared_rotary_dim:
            # All chunks read the same growing prefix. Keep its leaf states in
            # FP32 so their gradients are summed before the single cast back to
            # the projection output dtype.
            accumulated = accumulate_gradients_fp32 and torch.is_grad_enabled()
            state_dtype = torch.float32 if accumulated else key.dtype
            non_rotary = key[..., :-shared_rotary_dim].to(
                dtype=state_dtype, memory_format=torch.contiguous_format
            )
            rotary = key[..., :1, -shared_rotary_dim:].to(
                dtype=state_dtype, memory_format=torch.contiguous_format
            )
            value_state = value.to(dtype=state_dtype, memory_format=torch.contiguous_format)
            prev_keys, prev_values, prev_rotary = self.prefix.get(layer, ((), (), ()))
            keys = prev_keys + (non_rotary,)
            values = prev_values + (value_state,)
            rotary_keys = prev_rotary + (rotary,)
            self.kv[layer] = keys, values, rotary_keys
            if not prev_keys:
                full_key = torch.cat(
                    (
                        non_rotary,
                        rotary.expand(
                            *non_rotary.shape[:-1], shared_rotary_dim
                        ),
                    ),
                    dim=-1,
                )
                return (
                    full_key if accumulate_gradients_fp32 else full_key.to(key.dtype),
                    value_state if accumulate_gradients_fp32 else value_state.to(value.dtype),
                )
            non_rotary = torch.cat(keys)
            rotary = torch.cat(rotary_keys).expand(*non_rotary.shape[:-1], shared_rotary_dim)
            full_key = torch.cat((non_rotary, rotary), dim=-1)
            return (
                full_key if accumulate_gradients_fp32 else full_key.to(key.dtype),
                (
                    torch.cat(values)
                    if accumulate_gradients_fp32
                    else torch.cat(values).to(value.dtype)
                ),
            )
        accumulated = accumulate_gradients_fp32 and torch.is_grad_enabled()
        key_state = key.float() if accumulated else key
        value_state = value.float() if accumulated else value
        if accumulated and repeat_heads > 1:
            key_state = _PackedGqaKv.apply(key_state, repeat_heads)
            value_state = _PackedGqaKv.apply(value_state, repeat_heads)
        prefix_keys, prefix_values = self.prefix.get(layer, ((), ()))
        keys = prefix_keys + (key_state,)
        values = prefix_values + (value_state,)
        self.kv[layer] = (keys, values)
        full_key = torch.cat(keys) if prefix_keys else key_state
        full_value = torch.cat(values) if prefix_keys else value_state
        if not accumulated:
            return full_key.to(key.dtype), full_value.to(value.dtype)
        return full_key, full_value

    def extend_keys(self, layer, key, *, accumulate_gradients_fp32=False):
        accumulated = accumulate_gradients_fp32 and torch.is_grad_enabled()
        state = key.float() if accumulated else key
        prefix_keys = self.prefix.get(layer, ())
        keys = prefix_keys + (state,)
        self.kv[layer] = keys
        full = torch.cat(keys) if prefix_keys else state
        return full if accumulated else full.to(key.dtype)

    def allowed_attention(self, device, attention_mask):
        q_rows = self.query_rows
        if q_rows is None:
            q_rows = torch.arange(self.start, self.end, device=device)
        kv_rows = torch.arange(self.end, device=device)
        allowed = kv_rows <= q_rows[:, None]
        if self.sequence_ids is not None:
            query_seq = self.sequence_ids[self.start : self.end]
            allowed = allowed & (query_seq[:, None] == self.sequence_ids[: self.end])
            allowed = allowed & self.row_valid[self.start : self.end, None] & self.row_valid[: self.end]
        if attention_mask is not None:
            allowed = allowed & ~attention_mask
        return allowed

    def attend(self, layer, query, key, value, attention_mask, *, shared_rotary_dim=0):
        packed_fa2 = self.document_offsets is not None and torch.is_grad_enabled()
        full_core_attention = (
            self.sequence_ids is None
            and attention_mask is None
            and self.sequence_length is not None
        )
        repeat_heads = query.shape[2] // key.shape[2] if packed_fa2 else 1
        key, value = self.extend_kv(
            layer,
            key,
            value,
            shared_rotary_dim=shared_rotary_dim,
            accumulate_gradients_fp32=packed_fa2 or full_core_attention,
            repeat_heads=repeat_heads,
        )
        if self.document_offsets is not None and attention_mask is None:
            # A causal query suffix must be aligned to the bottom right of its own
            # document prefix. A dense arbitrary mask selects a different SM80 kernel.
            from flash_attn import flash_attn_func

            outputs = []
            for start, end in zip(self.document_offsets, self.document_offsets[1:]):
                if start >= self.end:
                    break
                if end <= self.start or start == end:
                    continue
                lo, hi = max(start, self.start), min(end, self.end)
                rows = query[lo - self.start : hi - self.start]
                projected = (
                    _PackedFa2Attention.apply(
                        rows.transpose(0, 1).contiguous(),
                        key[start:hi].transpose(0, 1).contiguous(),
                        value[start:hi].transpose(0, 1).contiguous(),
                        layer.get_softmax_scale(query),
                        lo - start,
                        self.checkpointed,
                    )
                    if packed_fa2
                    else flash_attn_func(
                        rows.transpose(0, 1),
                        key[start:hi].transpose(0, 1),
                        value[start:hi].transpose(0, 1),
                        causal=True,
                        deterministic=self.checkpointed,
                        softmax_scale=layer.get_softmax_scale(query),
                    )
                )
                outputs.append(
                    projected.transpose(0, 1).flatten(2)
                )
            return torch.cat(outputs)
        if full_core_attention:
            from megatron.core.transformer.enums import AttnMaskType

            trailing_shape = query.shape[1:]
            query_zeros = query.new_zeros((self.start, *trailing_shape))
            suffix_rows = self.sequence_length - self.end
            query_suffix = query.new_zeros((suffix_rows, *trailing_shape))
            full_query = torch.cat((query_zeros, query, query_suffix), dim=0)
            value_prefix = _KeepFp32Gradient.apply(key, query.dtype)
            value_state = _KeepFp32Gradient.apply(value, query.dtype)
            key_padding = value_prefix.new_zeros(
                (self.sequence_length - self.end, *value_prefix.shape[1:])
            )
            value_padding = value_state.new_zeros(
                (self.sequence_length - self.end, *value_state.shape[1:])
            )
            full_key = torch.cat((value_prefix, key_padding), dim=0)
            full_value = torch.cat((value_state, value_padding), dim=0)
            if hasattr(layer, "_run_core_attention"):
                context = layer._run_core_attention(
                    full_query,
                    full_key,
                    full_value,
                    None,
                    attn_mask_type=AttnMaskType.causal,
                )
            else:
                context = layer.core_attention(
                    full_query,
                    full_key,
                    full_value,
                    None,
                    attn_mask_type=AttnMaskType.causal,
                )
            return context[self.start : self.end]
        if (
            self.sequence_ids is None
            and attention_mask is None
            and not getattr(layer.config, "multi_latent_attention", False)
        ):
            # Use the layer's configured attention backend for ordinary causal
            # text. SDPA selects a different kernel and reduction order from
            # the unchunked core-attention call.
            from megatron.core.transformer.enums import AttnMaskType

            mask_type = (
                AttnMaskType.causal_bottom_right
                if self.start
                else AttnMaskType.causal
            )
            if hasattr(layer, "_run_core_attention"):
                return layer._run_core_attention(
                    query,
                    key,
                    value,
                    None,
                    attn_mask_type=mask_type,
                )
            return layer.core_attention(
                query,
                key,
                value,
                None,
                attn_mask_type=mask_type,
            )
        allowed = self.allowed_attention(query.device, attention_mask)
        # The memory-efficient CUDA backward can accumulate gradients in a
        # different order on replay. Use the same reduction for retained chunks.
        backend = nullcontext()
        if self.checkpointed and query.is_cuda:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            backend = sdpa_kernel(SDPBackend.MATH)
        with backend:
            context = scaled_dot_product_attention(
                query.permute(1, 2, 0, 3),
                key.permute(1, 2, 0, 3),
                value.permute(1, 2, 0, 3),
                attn_mask=allowed,
                dropout_p=layer.config.attention_dropout if layer.training else 0.0,
                scale=layer.get_softmax_scale(query),
                enable_gqa=query.shape[2] != key.shape[2],
            )
        return context.permute(2, 0, 1, 3).contiguous().flatten(2)


@dataclass
class _ChunkPipeProjectionCall:
    module: object
    call_input: torch.Tensor
    parameters: tuple[torch.Tensor, ...]
    grad_output: Optional[torch.Tensor] = None
    grad_bias: Optional[torch.Tensor] = None
    source_ids: Optional[torch.Tensor] = None
    returns_bias: bool = False


class _ChunkPipeProjectionContext:
    """Collect chunk calls so each projection weight receives one full-batch wgrad."""

    def __init__(self):
        self._groups: dict[int, list[_ChunkPipeProjectionCall]] = {}
        self.sealed = False

    def register(
        self, module, call_input, parameters, *, returns_bias=False, chunk=None
    ):
        source_ids = None
        if (
            chunk is not None
            and chunk.sequence_ids is not None
            and call_input.shape[0] == chunk.end - chunk.start
        ):
            source_ids = chunk.sequence_ids[chunk.start : chunk.end].detach()
        call = _ChunkPipeProjectionCall(
            module,
            call_input.detach(),
            tuple(parameters),
            source_ids=source_ids,
            returns_bias=returns_bias,
        )
        self._groups.setdefault(id(module), []).append(call)
        return call

    def seal(self):
        self.sealed = True

    def accept(self, call, grad_output, grad_bias=None):
        call.grad_output = grad_output.detach()
        call.grad_bias = None if grad_bias is None else grad_bias.detach()
        key = id(call.module)
        group = self._groups.get(key)
        if (
            not self.sealed
            or group is None
            or any(item.grad_output is None for item in group)
            or any(item.returns_bias and item.grad_bias is None for item in group)
        ):
            return None
        del self._groups[key]
        return group


@dataclass
class _ChunkPipeEmbeddingCall:
    module: object
    args: tuple
    kwargs: dict
    source: int
    stage: str
    grad_output: Optional[torch.Tensor] = None


class _ChunkPipeEmbeddingGradientContext:
    """Recompute embedding gradients in unpacked source/model-call order."""

    def __init__(self, module):
        self.module = module
        self.calls = []
        self.sealed = False
        self.complete = False
        self.recomputing = False
        self.source_stage = None

    def wrap(self, args, kwargs, output):
        call = _ChunkPipeEmbeddingCall(
            self.module,
            tuple(args),
            dict(kwargs),
            *self.source_stage,
        )
        self.calls.append(call)
        parameters = tuple(
            parameter for parameter in self.module.parameters()
            if parameter.requires_grad
        )
        return _DeferredChunkPipeEmbeddingGradient.apply(
            output, self, call, *parameters
        )

    def seal(self):
        self.sealed = True

    def accept(self, call, grad_output):
        call.grad_output = grad_output.detach()
        if (
            not self.sealed
            or self.complete
            or any(item.grad_output is None for item in self.calls)
        ):
            return None
        self.complete = True
        parameters = tuple(
            parameter for parameter in self.module.parameters()
            if parameter.requires_grad
        )
        # Reference training runs source 0 (main, MTP), source 1 (main, MTP),
        # then sums their losses. Autograd traverses the accumulated graph in
        # reverse: later sources and the MTP branch reach the shared embedding
        # first. Reproduce that BF16 accumulation order explicitly.
        ordered = sorted(
            self.calls,
            key=lambda item: (
                -item.source,
                0 if item.stage == "post" else 1,
            ),
        )
        accumulated = [None] * len(parameters)
        self.recomputing = True
        try:
            with torch.enable_grad():
                for item in ordered:
                    output = self.module(*item.args, **item.kwargs)
                    gradients = torch.autograd.grad(
                        output,
                        parameters,
                        item.grad_output,
                        allow_unused=True,
                    )
                    for index, gradient in enumerate(gradients):
                        if gradient is not None:
                            previous = accumulated[index]
                            accumulated[index] = (
                                gradient
                                if previous is None
                                else previous + gradient
                            )
        finally:
            self.recomputing = False
        return tuple(accumulated)


class _DeferredChunkPipeEmbeddingGradient(torch.autograd.Function):

    @staticmethod
    def forward(ctx, output, context, call, *parameters):
        ctx.context = context
        ctx.call = call
        return output

    @staticmethod
    def backward(ctx, grad_output):
        gradients = ctx.context.accept(ctx.call, grad_output)
        if gradients is None:
            gradients = (None,) * len([
                parameter for parameter in ctx.context.module.parameters()
                if parameter.requires_grad
            ])
        return (None, None, None, *gradients)


class _PackedFa2Attention(torch.autograd.Function):
    """Use native FA2 dQ and accumulate FP32 dK/dV across packed query chunks."""

    @staticmethod
    def forward(ctx, query, key, value, scale, causal_offset, deterministic):
        from flash_attn import flash_attn_func

        q = query.contiguous()
        k = key.to(query.dtype).contiguous()
        v = value.to(query.dtype).contiguous()
        result = flash_attn_func(
            q,
            k,
            v,
            causal=True,
            deterministic=deterministic,
            softmax_scale=scale,
            return_attn_probs=True,
        )
        output, lse = result[0], result[1]
        ctx.scale = scale
        ctx.causal_offset = causal_offset
        ctx.deterministic = deterministic
        ctx.save_for_backward(q, key, value, output, lse)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        from flash_attn import flash_attn_func

        q, key, value, output, lse = ctx.saved_tensors
        k = key.to(q.dtype).contiguous()
        v = value.to(q.dtype).contiguous()
        with torch.enable_grad():
            q_requires_grad = q.detach().requires_grad_(True)
            native_output = flash_attn_func(
                q_requires_grad,
                k,
                v,
                causal=True,
                deterministic=ctx.deterministic,
                softmax_scale=ctx.scale,
            )
            grad_query = torch.autograd.grad(
                native_output, q_requires_grad, grad_output, allow_unused=True
            )[0]

        qh = q.float().transpose(1, 2)
        kh = key.float().transpose(1, 2)
        vh = value.float().transpose(1, 2)
        oh = output.float().transpose(1, 2)
        gh = grad_output.float().transpose(1, 2)
        heads = qh.size(1)
        key_heads = kh.size(1)
        if heads % key_heads:
            raise ValueError(
                f"Query heads ({heads}) must be divisible by KV heads ({key_heads})."
            )
        repeat = heads // key_heads
        if repeat > 1:
            kh = kh.repeat_interleave(repeat, dim=1)
            vh = vh.repeat_interleave(repeat, dim=1)
        columns = torch.arange(kh.size(2), device=q.device)
        grad_key = torch.zeros(
            (qh.size(0), heads, kh.size(2), qh.size(3)),
            dtype=torch.float32,
            device=q.device,
        )
        grad_value = torch.zeros(
            (qh.size(0), heads, vh.size(2), vh.size(3)),
            dtype=torch.float32,
            device=q.device,
        )
        for s0 in range(0, qh.size(2), 64):
            s1 = min(s0 + 64, qh.size(2))
            score = qh[:, :, s0:s1] @ kh.transpose(-1, -2)
            item_lse = lse[..., s0:s1].unsqueeze(-1)
            log2e = 1.4426950408889634
            probabilities = torch.exp2(
                score * (ctx.scale * log2e) - item_lse * log2e
            )
            rows = torch.arange(s0, s1, device=q.device) + ctx.causal_offset
            probabilities = probabilities.masked_fill(
                columns[None, :] > rows[:, None], 0.0
            )
            grad_probabilities = gh[:, :, s0:s1] @ vh.transpose(-1, -2)
            dot = (gh[:, :, s0:s1] * oh[:, :, s0:s1]).sum(
                dim=-1, keepdim=True
            )
            # Match FA2's BF16 intermediate rounding before multiplying by Q/K/V.
            grad_scores = ((grad_probabilities - dot) * probabilities).to(
                q.dtype
            ).float()
            value_probabilities = probabilities.to(q.dtype).float()
            grad_key.add_((grad_scores.transpose(-1, -2) @ qh[:, :, s0:s1]) * ctx.scale)
            grad_value.add_(value_probabilities.transpose(-1, -2) @ gh[:, :, s0:s1])
        if repeat > 1:
            # FA2's GQA backward rounds each query-head contribution before
            # reducing the shared KV head. Preserve that contract, then keep
            # the cross-chunk accumulator in FP32.
            grad_key = grad_key.to(q.dtype).reshape(
                qh.size(0), key_heads, repeat, *grad_key.shape[2:]
            ).sum(dim=2).float()
            grad_value = grad_value.to(q.dtype).reshape(
                qh.size(0), key_heads, repeat, *grad_value.shape[2:]
            ).sum(dim=2).float()
        grad_key = grad_key.transpose(1, 2).contiguous()
        grad_value = grad_value.transpose(1, 2).contiguous()
        return grad_query, grad_key, grad_value, None, None, None


def _slice_packed_replay_kwargs(replay_kwargs, start, end, sequence_length):
    sliced = dict(replay_kwargs)
    packed = sliced.pop("packed_seq_params", None)
    if packed is None:
        return sliced
    source_length = end - start

    def slice_rotary(item):
        if not torch.is_tensor(item):
            return item
        if item.shape[0] == sequence_length:
            item = item[start:end]
        elif item.shape[0] >= source_length:
            # Packed RoPE uses one position table starting at zero; every
            # logical source restarts at index zero.
            item = item[:source_length]
        return item.clone(memory_format=torch.contiguous_format)

    for name in ("rotary_pos_emb", "rotary_pos_cos", "rotary_pos_sin"):
        value = sliced.get(name)
        if isinstance(value, tuple):
            sliced[name] = tuple(slice_rotary(item) for item in value)
        elif torch.is_tensor(value):
            sliced[name] = slice_rotary(value)
    for name in ("padding_mask", "input_ids"):
        value = sliced.get(name)
        if torch.is_tensor(value) and value.shape[-1] == sequence_length:
            sliced[name] = value[..., start:end]
    mask = sliced.get("attention_mask")
    if torch.is_tensor(mask):
        if mask.ndim >= 2 and mask.shape[-2:] == (sequence_length, sequence_length):
            sliced["attention_mask"] = mask[..., start:end, start:end]
        elif mask.shape[-1] == sequence_length:
            sliced["attention_mask"] = mask[..., start:end]
    return sliced


def _run_full_decoder(decoder, hidden_states, replay_kwargs, *, replay_phase=1):
    config = decoder.config
    previous_chunkpipe = config.enable_chunkpipe
    had_input_tensor = hasattr(decoder, "input_tensor")
    previous_input = getattr(decoder, "input_tensor", None)
    # TransformerBlock substitutes input_tensor outside a DecoderChunk.
    if had_input_tensor:
        decoder.input_tensor = hidden_states
    # Run every inner layer through its normal (unchunked) path.
    config.enable_chunkpipe = False
    replay_token = _full_decoder_replay.set(replay_phase)
    try:
        packed = replay_kwargs.get("packed_seq_params")
        offsets = (
            packed.cu_seqlens_q.tolist()
            if packed is not None
            and getattr(packed, "cu_seqlens_q", None) is not None
            and packed.cu_seqlens_q.numel() > 2
            and (
                getattr(packed, "cu_seqlens_q_padded", None) is None
                or torch.equal(packed.cu_seqlens_q, packed.cu_seqlens_q_padded)
            )
            else None
        )
        # DSA selects top-k on the packed input. Splitting it changes BF16 projection
        # shapes and can change the selected keys during recomputation.
        if offsets and getattr(config, "experimental_attention_variant", None) != "dsa":
            # The packed reference is defined as one unchunked model call per
            # logical source. Reuse those calls so their projection reductions
            # and parameter-gradient accumulation order are identical.
            outputs = []
            for begin, finish in zip(offsets, offsets[1:]):
                kwargs = _slice_packed_replay_kwargs(
                    replay_kwargs, begin, finish, hidden_states.shape[0]
                )
                source_hidden = hidden_states[begin:finish].clone(
                    memory_format=torch.contiguous_format
                )
                if had_input_tensor:
                    decoder.input_tensor = source_hidden
                outputs.append(
                    decoder.forward(
                        hidden_states=source_hidden, **kwargs
                    )
                )
            output = torch.cat(outputs, dim=0)
        else:
            output = decoder.forward(
                hidden_states=hidden_states, **replay_kwargs
            )
    finally:
        _full_decoder_replay.reset(replay_token)
        config.enable_chunkpipe = previous_chunkpipe
        if had_input_tensor:
            decoder.input_tensor = previous_input
    return output[0] if isinstance(output, tuple) else output


class _RecomputeChunkPipeGradients(torch.autograd.Function):
    """Run the chunk path for scheduling and the full path for exact numerics."""

    @staticmethod
    def forward(ctx, hidden_states, decoder, replay_kwargs, *parameters):
        ctx.decoder = decoder
        ctx.replay_kwargs = replay_kwargs
        ctx.parameters = parameters
        device_type = hidden_states.device.type
        ctx.autocast = dict(
            device_type=device_type,
            enabled=torch.is_autocast_enabled(device_type),
            dtype=torch.get_autocast_dtype(device_type),
        )
        ctx.save_for_backward(hidden_states)
        # Calling forward directly avoids adding synthetic full-span entries
        # to observers of the real chunk calls.
        with torch.enable_grad():
            output = _run_full_decoder(decoder, hidden_states, replay_kwargs)
        return output.detach()

    @staticmethod
    def backward(ctx, grad_output):
        (hidden_states,) = ctx.saved_tensors
        hidden_states = hidden_states.detach().requires_grad_(True)
        with torch.enable_grad(), torch.autocast(**ctx.autocast):
            full_output = _run_full_decoder(
                ctx.decoder,
                hidden_states,
                ctx.replay_kwargs,
                replay_phase=2,
            )
            targets = (hidden_states, *ctx.parameters)
            gradients = torch.autograd.grad(
                full_output,
                targets,
                grad_output,
                allow_unused=True,
            )
        return (gradients[0], None, None, *gradients[1:])


_current_chunk: ContextVar[Optional[DecoderChunk]] = ContextVar("decoder_chunk", default=None)


def get_decoder_chunk() -> Optional[DecoderChunk]:
    """Return the active decoder chunk, if any."""
    return _current_chunk.get()


def should_update_router_state() -> bool:
    """Count only the graph that owns this batch, once before backward replay."""
    if not torch.is_grad_enabled() or full_decoder_replay_phase() == 2:
        return False
    chunk = get_decoder_chunk()
    return chunk is None or not (chunk.replaying or chunk.full_decoder_replay)


_streaming_stage = ContextVar("chunkpipe_streaming_stage", default=(None, None, None))


@contextmanager
def chunkpipe_streaming_stage(receive, send, start_source=None):
    """Supply per-chunk P2P callbacks for one logical pipeline stage."""
    token = _streaming_stage.set((receive, send, start_source))
    try:
        yield
    finally:
        _streaming_stage.reset(token)


def get_chunk_sizes(
    seq_length, chunksize=None, chunk_sizes=None, *, sequence_parallel_size=1, cp_size=1
):
    """Validate an explicit length table or derive equal chunks and a short tail."""
    if seq_length <= 0:
        raise ValueError("ChunkPipe requires a positive sequence length.")
    if chunksize is not None and chunk_sizes is not None:
        raise ValueError("Set only one of chunksize and chunk_sizes.")
    if chunk_sizes is not None:
        if not chunk_sizes or min(chunk_sizes) <= 0 or sum(chunk_sizes) != seq_length:
            raise ValueError("ChunkPipe chunk sizes must be positive and sum to the sequence length.")
        sizes = tuple(chunk_sizes)
    else:
        if chunksize is None or chunksize <= 0:
            raise ValueError("Set a positive chunksize or an explicit ChunkPipe length table.")
        sizes = tuple(min(chunksize, seq_length - start) for start in range(0, seq_length, chunksize))
    if cp_size > 1 and any(size % (2 * cp_size) for size in sizes):
        raise ValueError("Each zigzag chunk must be divisible by twice the context parallel size.")
    if any(size % (sequence_parallel_size * cp_size) for size in sizes):
        raise ValueError("ChunkPipe chunk sizes must be divisible by the sequence parallel size.")
    return sizes



def get_chunkpipe_source_loss_weight(source_tokens, global_source_groups, num_microbatches, dp_size):
    """Compensate schedule and DP averaging for the mean of per-source token means."""
    if isinstance(source_tokens, torch.Tensor):
        source_tokens = source_tokens.clamp_min(1)
    else:
        source_tokens = max(source_tokens, 1)
    if isinstance(global_source_groups, torch.Tensor):
        global_source_groups = global_source_groups.clamp_min(1)
    elif global_source_groups <= 0:
        raise ValueError("ChunkPipe requires a positive global source group count.")
    return (dp_size * num_microbatches) / (source_tokens * global_source_groups)



def _packed_layout(packed_seq_params, sequence_length, batch_size, device):
    if batch_size != 1 or packed_seq_params.qkv_format != "thd":
        raise ValueError("Packed ChunkPipe requires a single packed THD row per microbatch.")
    if packed_seq_params.local_cp_size not in (None, 1):
        raise ValueError("Packed ChunkPipe requires context parallel size 1.")
    cu_q = packed_seq_params.cu_seqlens_q
    cu_kv = packed_seq_params.cu_seqlens_kv
    padded_q = packed_seq_params.cu_seqlens_q_padded
    padded_kv = packed_seq_params.cu_seqlens_kv_padded
    if (
        cu_q is None or cu_kv is None or cu_q.numel() < 2 or not torch.equal(cu_q, cu_kv)
        or (padded_q is None) != (padded_kv is None)
        or (padded_q is not None and not torch.equal(padded_q, padded_kv))
    ):
        raise ValueError("Packed ChunkPipe requires identical query and KV boundaries.")
    rows = torch.arange(sequence_length, device=device)
    cu_q = cu_q.to(device=rows.device)
    physical = cu_q if padded_q is None else padded_q.to(device=rows.device)
    sequence_ids = torch.bucketize(rows, physical[1:], right=True)
    start = physical.index_select(0, sequence_ids)
    logical_lengths = torch.cat((cu_q.diff(), cu_q.new_zeros(1)))
    positions = rows - start
    row_valid = positions < logical_lengths.index_select(0, sequence_ids)
    return sequence_ids, row_valid, positions.masked_fill(~row_valid, 0)


def packed_mtp_attention(layer, query, key, value, packed_seq_params, attention_mask):
    """Use the decoder's causal layout for FP32 THD, which TE cannot execute on SM80."""
    config = layer.config
    ids, valid, _ = _packed_layout(packed_seq_params, query.shape[0], 1, query.device)
    outputs = []
    start = 0
    prefix = {}
    for size in get_chunk_sizes(query.size(0), config.chunksize, config.chunk_sizes):
        end = start + size
        state = DecoderChunk(start, end, prefix, {}, sequence_ids=ids, row_valid=valid)
        mask = attention_mask[..., start:end, :end] if attention_mask is not None else None
        q, k, v = (tensor[start:end].unsqueeze(1) for tensor in (query, key, value))
        outputs.append(state.attend(layer, q, k, v, mask))
        prefix = state.kv
        start = end
    return torch.cat(outputs)


def should_recompute_chunkpipe_gradients(config) -> bool:
    """Whether ChunkPipe uses the full decoder for exact forward and gradients."""
    return bool(
        getattr(config, "enable_chunkpipe", False)
        and torch.is_grad_enabled()
        and getattr(config, "context_parallel_size", 1) == 1
        and not getattr(config, "sequence_parallel", False)
        and getattr(config, "attention_dropout", 0) == 0
        and getattr(config, "hidden_dropout", 0) == 0
        # Routing noise must be sampled only for the graph used by backward.
        and not getattr(config, "moe_input_jitter_eps", None)
        and not getattr(config, "moe_router_force_load_balancing", False)
        and getattr(config, "moe_router_force_biased", None) is None
        # Global balancing and z-loss have state outside the decoder graph.
        and "global_aux_loss" not in getattr(config, "moe_router_load_balancing_type", ())
        and not getattr(config, "moe_z_loss_coeff", None)
    )


def forward_chunked_decoder(decoder, config, *, hidden_states, **kwargs):
    """Execute chunks in sequence with attached KV gradients and a full decoder result."""
    if hidden_states is None:
        hidden_states = decoder.input_tensor
    if hidden_states is None or any(kwargs.get(name) is not None for name in (
        "inference_context", "rotary_pos_cos", "rotary_pos_sin",
        "rotary_pos_cos_sin", "sequence_len_offset",
    )):
        raise ValueError("ChunkPipe requires GPT training inputs.")
    replay_kwargs = dict(kwargs)
    replay_kwargs.setdefault("attention_mask", None)
    receive, send, start_source = _streaming_stage.get()
    tp_group = decoder.tp_group if config.sequence_parallel else None
    sp_size = tp_group.size() if tp_group is not None else 1
    cp_size = getattr(config, "context_parallel_size", 1)
    cp_group = decoder.pg_collection.cp if cp_size > 1 else None
    sequence_length = hidden_states.shape[0] * sp_size * cp_size
    if start_source is not None:
        start_source((sequence_length, hidden_states.shape[1]))
    sizes = get_chunk_sizes(
        sequence_length, config.chunksize, config.chunk_sizes,
        sequence_parallel_size=sp_size, cp_size=cp_size,
    )
    attention_mask = kwargs.pop("attention_mask", None)
    padding_mask = kwargs.pop("padding_mask", None)
    input_ids = kwargs.pop("input_ids", None)
    rotary_pos_emb = kwargs.pop("rotary_pos_emb", None)
    packed_seq_params = kwargs.pop("packed_seq_params", None)
    if sp_size > 1:
        if receive is None:
            hidden_states = gather_from_sequence_parallel_region(
                hidden_states, tensor_parallel_output_grad=False, group=tp_group
            )
        if padding_mask is not None and padding_mask.shape[1] != sequence_length // cp_size:
            padding_mask = gather_from_sequence_parallel_region(
                padding_mask.T.contiguous(), tensor_parallel_output_grad=False, group=tp_group
            ).T.contiguous()
    projection_context = _ChunkPipeProjectionContext()
    layout = dict(
        sequence_length=sequence_length,
        cp_group=cp_group,
        projection_context=projection_context,
        projection_forward_id=object(),
        defer_final_layernorm=(
            packed_seq_params is not None
            and send is None
            and cp_size == 1
            and sp_size == 1
            and getattr(decoder, "final_layernorm", None) is not None
        ),
    )
    if cp_size > 1:
        if packed_seq_params is not None or cp_group.size() != cp_size:
            raise ValueError("ChunkPipe CP requires an unpacked sequence and its configured CP group.")
        # The data loader shards the complete sequence. Inside the pipeline each
        # chunk is independently sharded, including the leading and trailing rows.
        if receive is None:
            hidden_states = _gather_zigzag(hidden_states, cp_group)
        if rotary_pos_emb is not None:
            rotary_pos_emb = _gather_zigzag(rotary_pos_emb, cp_group)
        if input_ids is not None:
            input_ids = _gather_zigzag(input_ids.T, cp_group).T
        if padding_mask is not None:
            padding_mask = _gather_zigzag(padding_mask.T, cp_group).T
        if attention_mask is not None and attention_mask.size(-2) != sequence_length:
            attention_mask = _gather_zigzag(attention_mask.movedim(-2, 0), cp_group).movedim(0, -2)
    if packed_seq_params is not None:
        seq_ids, valid, positions = _packed_layout(
            packed_seq_params, sequence_length, hidden_states.shape[1], hidden_states.device
        )
        if padding_mask is not None:
            valid = valid & ~padding_mask[0].to(torch.bool)
        padding_mask = ~valid.unsqueeze(0)
        kwargs["packed_seq_params"] = None
        layout.update(
            sequence_ids=seq_ids, row_valid=valid, rotary_positions=positions,
            rotary_length=packed_seq_params.max_seqlen_q,
        )
        if (
            hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
            and attention_mask is None and config.attention_dropout == 0
            and not config.multi_latent_attention and config.kv_channels <= 256
            and config.kv_channels % 8 == 0 and bool(valid.all())
        ):
            from megatron.core.transformer.attention import flash_attn_varlen_func

            if flash_attn_varlen_func is not None:
                offsets = packed_seq_params.cu_seqlens_q.tolist()
                if offsets[0] == 0 and offsets[-1] == sequence_length:
                    layout["document_offsets"] = offsets
        if rotary_pos_emb is not None:
            rotary_pos_emb = rotary_pos_emb.index_select(0, positions)
    if attention_mask is not None and (
        attention_mask.dtype != torch.bool
        or attention_mask.shape[-2:] != (sequence_length, sequence_length)
    ):
        raise ValueError("ChunkPipe requires a boolean full-sequence attention mask.")
    keep = config.keep_activations_chunks
    if (getattr(config, "fine_grained_activation_offloading", False)
            and keep is not None and keep < len(sizes)):
        raise ValueError("ChunkPipe activation offloading requires retaining every chunk.")
    layout["checkpointed"] = keep is not None and torch.is_grad_enabled()
    recompute_gradients = (
        should_recompute_chunkpipe_gradients(config)
        and any(parameter.requires_grad for parameter in decoder.parameters())
    )
    layout["full_decoder_replay"] = recompute_gradients
    if keep is not None and keep > len(sizes):
        raise ValueError("keep_activations_chunks exceeds the number of chunks.")
    prefix = {}
    router_inputs = defaultdict(list)
    outputs = []
    chunk_inputs = []
    start = 0
    requires_kv = getattr(decoder, "chunkpipe_requires_kv", True) and len(
        getattr(decoder, "layers", (None,))
    ) > 0
    for index, size in enumerate(sizes):
        end = start + size
        rows = slice(start, end)
        if cp_size > 1:
            rows = _zigzag_rows(size, cp_group, hidden_states.device) + start
        state = DecoderChunk(
            start, end, prefix, router_inputs, query_rows=rows if cp_size > 1 else None, **layout
        )
        mask = attention_mask[..., rows, :end] if attention_mask is not None else None
        padding = padding_mask[:, rows] if padding_mask is not None else None
        if padding is not None and sp_size > 1:
            padding = padding.chunk(sp_size, dim=1)[tp_group.rank()].contiguous()
        rotary = rotary_pos_emb[rows] if rotary_pos_emb is not None else None

        chunk_kwargs = kwargs
        if input_ids is not None:
            # Hash-routed experts consume the same local rows as their activations.
            ids = input_ids[:, rows]
            if sp_size > 1:
                ids = ids.chunk(sp_size, dim=1)[tp_group.rank()]
            chunk_kwargs = dict(kwargs, input_ids=ids.contiguous())

        def run_chunk(
            hidden, state=state, mask=mask, padding=padding, rotary=rotary, chunk_kwargs=chunk_kwargs
        ):
            # The first call publishes this chunk's graph; checkpoint replay works on
            # the same prefix without mutating the graph used by later chunks.
            # An MLP-only virtual stage publishes no KV cache.
            replay = state.forward_complete
            current = (
                DecoderChunk(
                    state.start, state.end, state.prefix, defaultdict(list), replaying=True,
                    query_rows=state.query_rows, **layout
                )
                if replay
                else state
            )
            token = _current_chunk.set(current)
            try:
                return decoder(
                    hidden_states=hidden,
                    attention_mask=mask,
                    padding_mask=padding,
                    rotary_pos_emb=rotary,
                    **chunk_kwargs,
                )
            finally:
                _current_chunk.reset(token)

        if receive is not None:
            inputs = receive(size // cp_size // sp_size)
        else:
            inputs = hidden_states[rows]
            if sp_size > 1:
                inputs = scatter_to_sequence_parallel_region(inputs, group=tp_group)
        chunk_inputs.append(inputs)
        if recompute_gradients and keep is None:
            # The full replay supplies the mathematical gradient. Run the
            # observable chunk path without retaining a second gradient graph.
            with torch.no_grad():
                output = run_chunk(inputs)
        elif keep is not None and index < len(sizes) - keep and torch.is_grad_enabled():
            output = checkpoint(run_chunk, inputs, use_reentrant=False)
        else:
            output = run_chunk(inputs)
        state.forward_complete = True
        if not state.kv and requires_kv:
            raise ValueError("ChunkPipe requires a decoder that publishes attention or recurrent state.")
        if send is not None and not recompute_gradients:
            send(output)
        elif sp_size > 1:
            output = gather_from_sequence_parallel_region(
                output, tensor_parallel_output_grad=False, group=tp_group
            )
        if send is None and cp_size > 1:
            output = _gather_zigzag(output, cp_group)
        outputs.append(output)
        prefix = state.kv
        start = end

    projection_context.seal()
    postprocess = (
        torch.no_grad()
        if recompute_gradients and keep is None
        else nullcontext()
    )
    with postprocess:
        output = torch.cat(outputs)
        if send is None and cp_size > 1:
            output = output.index_select(
                0, _zigzag_rows(sequence_length, cp_group, output.device)
            )
        if layout["defer_final_layernorm"]:
            final_layernorm = decoder.final_layernorm
            packed_cu = getattr(packed_seq_params, "cu_seqlens_q", None)
            packed_padded = getattr(packed_seq_params, "cu_seqlens_q_padded", None)
            if (
                packed_cu is not None
                and (packed_padded is None or torch.equal(packed_cu, packed_padded))
                and packed_cu.numel() > 2
            ):
                offsets = packed_cu.tolist()
                output = torch.cat(
                    [
                        final_layernorm(output[start:stop])
                        for start, stop in zip(offsets, offsets[1:])
                    ],
                    dim=0,
                )
            else:
                output = final_layernorm(output)
            from megatron.core.utils import make_viewless_tensor

            output = make_viewless_tensor(
                inp=output, requires_grad=True, keep_graph=True
            )
        if send is None and sp_size > 1:
            output = scatter_to_sequence_parallel_region(output, group=tp_group)
        for router, chunks in router_inputs.items():
            scores, routing_maps, batch_sizes, padding = zip(*chunks)
            scores = torch.cat(scores)
            routing_map = torch.cat(routing_maps)
            with_padding_mask = any(padding)
            output = router._apply_aux_loss(
                output, scores, routing_map, with_padding_mask
            )
            output = router._apply_seq_aux_loss(
                output,
                scores,
                routing_map,
                sequence_length // cp_size // sp_size,
                batch_sizes[0],
                with_padding_mask,
            )
            output = router._apply_global_aux_loss(
                output, scores, routing_map, with_padding_mask
            )
    if recompute_gradients:
        parameters = tuple(
            parameter
            for parameter in decoder.parameters()
            if parameter.requires_grad
        )
        replayed_output = _RecomputeChunkPipeGradients.apply(
            torch.cat(chunk_inputs, dim=0),
            decoder,
            replay_kwargs,
            *parameters,
        )
        if keep is not None:
            # Retain a zero-valued dependency on the checkpointed chunk graph
            # so keep=0/1 still exercises its required backward replay.
            output = replayed_output + output * 0.0
        else:
            output = replayed_output
        if send is not None:
            start = 0
            for size in sizes:
                end = start + size
                send(output[start:end])
                start = end
    return output
