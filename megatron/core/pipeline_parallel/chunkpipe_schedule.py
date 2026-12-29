# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Stream decoder chunks across stages and backpropagate through each complete source."""

from contextlib import ExitStack

import torch
import torch.distributed as dist

from megatron.core.transformer.chunkpipe import chunkpipe_streaming_stage, get_chunk_sizes
from megatron.core.utils import get_attr_wrapped_model, get_model_config


class _ChunkWire:
    def __init__(self, send_group, recv_group, peer, shape, dtype, device, padded_rows):
        self.send_group, self.recv_group, self.peer = send_group, recv_group, peer
        self.shape, self.dtype, self.device = shape, dtype, device
        self.padded_rows = padded_rows
        self.sends = []

    def send(self, tensor):
        buffer = tensor.detach().contiguous()
        if self.padded_rows is not None and tensor.shape[0] < self.padded_rows:
            buffer = torch.nn.functional.pad(
                buffer, (0, 0, 0, 0, 0, self.padded_rows - tensor.shape[0])
            )
        request = dist.isend(buffer, dst=self.peer, group=self.send_group)
        self.sends.append((request, buffer))

    def receive(self, rows, *, requires_grad=False):
        shape = (self.padded_rows or rows, *self.shape[1:])
        buffer = torch.empty(shape, dtype=self.dtype, device=self.device)
        dist.recv(buffer, src=self.peer, group=self.recv_group)
        return buffer[:rows].detach().requires_grad_(requires_grad)

    def wait(self):
        for request, _ in self.sends:
            request.wait()
        self.sends.clear()


def forward_backward_streaming_chunkpipe(
    *,
    forward_step_func,
    data_iterator,
    model,
    num_microbatches,
    seq_length,
    micro_batch_size,
    p2p_communicator,
    pg_collection,
    forward_only,
    collect_non_loss_data,
    first_val_step,
    force_all_reduce,
):
    """Run ChunkPipe's forward wavefront and reverse chunk gradient transfer."""
    from megatron.core.pipeline_parallel.schedules import (
        _build_default_pg_collection,
        _reset_activation_offload,
        _get_pipeline_hidden_size,
        check_first_val_step,
        forward_step,
    )

    models = model if isinstance(model, list) else [model]
    iterators = data_iterator if isinstance(data_iterator, list) else [data_iterator]
    if len(models) != len(iterators):
        raise ValueError("Streaming ChunkPipe requires one iterator per virtual stage.")
    config = get_model_config(models[0])
    for stage in models:
        try:
            supported = get_attr_wrapped_model(stage, "supports_streaming_chunkpipe")
        except RuntimeError as error:
            raise ValueError("Streaming ChunkPipe requires a chunk-aware decoder at each virtual stage.") from error
        if not supported:
            raise ValueError("Streaming ChunkPipe requires a chunk-aware decoder at each virtual stage.")
    if (
        config.defer_embedding_wgrad_compute
        or config.gtp_weight_remat_size > 1
        or getattr(config, "moe_paged_stash", False)
        or any(getattr(getattr(module, "ddp_config", None), "use_megatron_fsdp", False)
               for module in models)
        or getattr(config, "freeze_base_model_for_mtp", False)
    ):
        raise ValueError(
            "Streaming ChunkPipe requires standard embedding gradients and unsharded stage weights."
        )
    if pg_collection is None:
        pg_collection = _build_default_pg_collection()
    if getattr(pg_collection, "pp", None) is None or getattr(pg_collection, "cp", None) is None:
        raise ValueError("Streaming ChunkPipe requires explicit single-model PP and CP groups.")
    group = p2p_communicator.pp_group if p2p_communicator is not None else pg_collection.pp
    if group.size() <= 1 or group is not pg_collection.pp:
        raise ValueError("Streaming ChunkPipe requires the model's pipeline group.")
    if getattr(config, "fine_grained_activation_offloading", False):
        _reset_activation_offload(pg_collection)
    cp_size = pg_collection.cp.size()
    parameter = next((param for stage in models for param in stage.parameters()), None)
    if parameter is not None:
        device = parameter.device
    elif torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device("cpu")
    hidden_width = _get_pipeline_hidden_size(config)
    sp_size = pg_collection.tp.size() if config.sequence_parallel else 1
    rank, pp_size = group.rank(), group.size()
    send_group = recv_group = group
    if pp_size == 2 and len(models) > 1:
        if group is dist.group.WORLD or dist.get_backend(group) == "ucc":
            raise ValueError("Streaming PP2 VPP requires two directional P2P communicators.")
        # PP2's wraparound goes back to the same peer. Use separate communicators
        # so a return-leg send cannot block a receive in the first direction.
        if rank == 0:
            recv_group = dist.group.WORLD
        else:
            send_group = dist.group.WORLD
    prev_rank = dist.get_global_rank(group, (rank - 1) % pp_size)
    next_rank = dist.get_global_rank(group, (rank + 1) % pp_size)

    def make_wire(source_shape):
        seq_length, batch_size = source_shape
        sizes = get_chunk_sizes(
            seq_length, config.chunksize, config.chunk_sizes, sequence_parallel_size=sp_size, cp_size=cp_size
        )
        shape = (seq_length // cp_size // sp_size, batch_size, hidden_width)
        sizes = tuple(size // cp_size // sp_size for size in sizes)
        padded_rows = max(sizes) if config.chunkpipe_variable_p2p == "padded" else None
        return (
            shape, sizes, _ChunkWire(send_group, recv_group, prev_rank, shape, config.pipeline_dtype, device, padded_rows),
            _ChunkWire(send_group, recv_group, next_rank, shape, config.pipeline_dtype, device, padded_rows),
        )

    def share_source_shape(source_shape=None):
        if source_shape is None:
            header = torch.empty(2, device=device, dtype=torch.int64)
        else:
            header = torch.tensor(source_shape, device=device, dtype=torch.int64)
        dist.broadcast(header, src=dist.get_global_rank(group, 0), group=group)
        return make_wire(header.tolist() if source_shape is None else source_shape)

    if config.timers is not None:
        config.timers("forward-backward", log_level=1).start(barrier=config.barrier_with_L1_time)
    data = []
    total_tokens = torch.zeros((), dtype=torch.int, device=device)
    if config.no_sync_func is None:
        no_sync = []
    elif isinstance(config.no_sync_func, list):
        no_sync = config.no_sync_func
    else:
        no_sync = [config.no_sync_func]

    param_sync = config.param_sync_func
    grad_sync = config.grad_sync_func
    if param_sync is not None and not forward_only:
        callbacks = param_sync if isinstance(param_sync, list) else [param_sync] * len(models)
        for callback, module in zip(callbacks, models, strict=True):
            callback(module.parameters())
    if grad_sync is not None and not no_sync and not forward_only:
        raise ValueError("ChunkPipe explicit gradient synchronization requires no_sync callbacks.")

    for microbatch in range(num_microbatches):
        shape = sizes = prev = next_stage = None
        graph = []
        start_source = None
        if not config.variable_seq_lengths:
            shape, sizes, prev, next_stage = make_wire((seq_length, micro_batch_size))
        elif rank != 0:
            shape, sizes, prev, next_stage = share_source_shape()
        else:
            def start_source(source_shape):
                nonlocal shape, sizes, prev, next_stage
                shape, sizes, prev, next_stage = share_source_shape(source_shape)

        with ExitStack() as stack:
            if not forward_only and (grad_sync is not None or microbatch + 1 < num_microbatches):
                for no_sync_func in no_sync:
                    stack.enter_context(no_sync_func())
            for vp_stage, (chunk_model, iterator) in enumerate(zip(models, iterators)):
                first = rank == 0 and vp_stage == 0
                last = rank == pp_size - 1 and vp_stage + 1 == len(models)
                inputs = []
                sent = []

                def receive(rows):
                    part = prev.receive(rows, requires_grad=not forward_only)
                    inputs.append(part)
                    return part

                def send(part):
                    if part.shape[1:] != shape[1:] or part.dtype != config.pipeline_dtype:
                        raise ValueError("Streaming ChunkPipe stage output has an unexpected shape or dtype.")
                    sent.append(part.shape[0])
                    next_stage.send(part)

                # Full logical shape for rotary/packing, with one allocated element.
                placeholder = (
                    None if first else torch.empty((), device=device, dtype=config.pipeline_dtype).expand(shape)
                )
                with chunkpipe_streaming_stage(
                    None if first else receive, None if last else send,
                    start_source if first else None,
                ):
                    output, num_tokens = forward_step(
                        forward_step_func, iterator, chunk_model, num_microbatches, placeholder,
                        data, config, pg_collection.cp.size(), collect_non_loss_data,
                        is_first_microbatch=check_first_val_step(
                            first_val_step, forward_only, microbatch == 0
                        ),
                        current_microbatch=microbatch,
                        vp_stage=vp_stage if len(models) > 1 else None,
                        is_last_stage=last,
                    )
                if (not last and tuple(sent) != sizes) or (
                    not first and tuple(part.shape[0] for part in inputs) != sizes
                ):
                    raise ValueError("Streaming ChunkPipe requires all decoder chunks in schedule order.")
                if last:
                    total_tokens += num_tokens
                graph.append((first, last, inputs, output))
            next_stage.wait()
            if not forward_only:
                for first, last, inputs, output in reversed(graph):
                    if last:
                        grad = None
                        if config.grad_scale_func is not None:
                            output = config.grad_scale_func(output)
                    else:
                        grads = [next_stage.receive(rows) for rows in reversed(sizes)]
                        grad = torch.cat(list(reversed(grads)))
                    if output.requires_grad:
                        torch.autograd.backward(output, grad)
                    if not first:
                        for part in reversed(inputs):
                            prev.send(part.grad if part.grad is not None else torch.zeros_like(part))
                prev.wait()

    if grad_sync is not None and not forward_only:
        callbacks = grad_sync if isinstance(grad_sync, list) else [grad_sync] * len(models)
        for callback, module in zip(callbacks, models, strict=True):
            callback(module.parameters())
    if not forward_only and config.finalize_model_grads_func is not None:
        config.finalize_model_grads_func(
            models, total_tokens if config.calculate_per_token_loss else None,
            pg_collection=pg_collection, force_all_reduce=force_all_reduce,
        )
    if config.timers is not None:
        config.timers("forward-backward").stop()
    return data
