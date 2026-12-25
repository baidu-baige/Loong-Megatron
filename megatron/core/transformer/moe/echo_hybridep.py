# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""HybridEP transport for unquantized ECHO expert replicas."""

from contextlib import nullcontext
from functools import lru_cache
from inspect import signature
from math import gcd

import torch

from megatron.core.transformer.moe import fused_a2a


_combine_events = {}


def _replica_slots(plan, local_experts, rank, ranks, slots_per_rank):
    """Order receiver slots by source rank and leave local weights outside the transport."""
    # HybridEP TMA requires a multiple of four routing columns per node.
    # Pad the transport stride without changing the logical placement limit.
    alignment = 4 // gcd(ranks, 4)
    stride = slots_per_rank + (-slots_per_rank % alignment)
    send_slots, receive_counts = [], [0] * ranks
    for destination in range(ranks):
        homes = sorted(
            expert // local_experts
            for expert, target, _ in plan
            if destination == target and expert // local_experts != target
        )
        if len(homes) > slots_per_rank:
            raise ValueError("ECHO HybridEP placement exceeds available replica slots.")
        for slot, home in enumerate(homes):
            if rank == home:
                send_slots.append(destination * stride + slot)
            if rank == destination:
                receive_counts[home] += 1
    return send_slots, receive_counts, stride


@lru_cache(maxsize=None)
def _weight_buffer(group, width, max_rows, slots, sms):
    if not fused_a2a.HAVE_HYBRIDEP:
        raise ImportError("ECHO HybridEP requires deep_ep.HybridEPBuffer.")
    constructor = fused_a2a.HybridEPBuffer
    kwargs = {}
    if sms is not None:
        kwargs.update(num_sms_dispatch_api=sms, num_sms_combine_api=sms)
    if "enable_custom_allgather" in signature(constructor.__init__).parameters:
        kwargs["enable_custom_allgather"] = False
    return constructor(
        group=group, hidden_dim=width, max_num_of_tokens_per_rank=max_rows,
        num_local_experts=slots, use_fp8=False, **kwargs,
    )


def reset_echo_hybridep_buffers():
    """Release group-bound replica buffers during expert-parallel teardown."""
    _combine_events.clear()
    _weight_buffer.cache_clear()
    weight_dispatch_stream.cache_clear()


@lru_cache(maxsize=None)
def weight_dispatch_stream(device):
    """Keep all replica weight exchanges for a device ordered on one stream."""
    return torch.cuda.Stream(device=device)


def _join_local_and_remote(local, remote, splits, rank):
    chunks = list(remote.split(splits[:rank] + splits[rank + 1:]))
    chunks.insert(rank, local)
    return torch.cat(chunks)


def _exchange_replicas(
    ctx, packed, weight_size, send, receive, plan, local_experts, group, slots, sms, stream
):
    rank, ranks = group.rank(), group.size()
    send_slots, receive_counts, slots = _replica_slots(plan, local_experts, rank, ranks, slots)
    if any(receive_counts[src] * weight_size != length for src, length in enumerate(receive) if src != rank):
        raise ValueError("ECHO HybridEP receive layout does not match the placement plan.")
    weights_by_destination = packed.split(send)
    remote_sends = tuple(piece for dst, piece in enumerate(weights_by_destination) if dst != rank)
    remote_weights = torch.cat(remote_sends).reshape(len(send_slots), weight_size)
    local_weights = weights_by_destination[rank]
    # HybridEP communicates aligned token rows. Encode a row ordinal in its FP32 probability
    # payload so transport ordering within an expert slot never controls weight layout.
    width = min(8192, ((weight_size + 127) // 128) * 128)
    rows_per_weight = (weight_size + width - 1) // width
    rows = len(send_slots) * rows_per_weight
    max_rows = max(rows_per_weight * slots * (ranks - 1), 1)
    alignment = fused_a2a.HYBRIDEP_TOKEN_ALIGNMENT
    max_rows = ((max_rows + alignment - 1) // alignment) * alignment
    rows_payload = torch.nn.functional.pad(
        remote_weights.to(torch.bfloat16), (0, rows_per_weight * width - weight_size)
    ).reshape(rows, width)
    payload = torch.nn.functional.pad(rows_payload, (0, 0, 0, max_rows - rows))
    route_map = torch.zeros((max_rows, slots * ranks), dtype=torch.bool, device=packed.device)
    metadata = torch.zeros_like(route_map, dtype=torch.float32)
    slot_ids = torch.tensor(send_slots, device=packed.device, dtype=torch.long)
    slot_ids = slot_ids.repeat_interleave(rows_per_weight)
    row_ids = torch.arange(rows, device=packed.device, dtype=torch.long)
    route_map[row_ids, slot_ids] = True
    ordinal = (slot_ids % slots) * rows_per_weight + row_ids % rows_per_weight
    metadata[row_ids, slot_ids] = ordinal.to(torch.float32) + 1
    buffer = _weight_buffer(group, width, max_rows, slots, sms)
    receive_rows = sum(receive_counts) * rows_per_weight
    previous_combine = _combine_events.get(buffer)
    if previous_combine is not None:
        # The next dispatch can enter HybridEP's host polling before its
        # prior combine finishes using the same buffer on the device.
        previous_combine.synchronize()
    if stream is not None:
        stream.wait_stream(torch.cuda.current_stream(packed.device))
        for tensor in (payload, route_map, metadata, local_weights):
            tensor.record_stream(stream)
    with torch.cuda.stream(stream) if stream is not None else nullcontext():
        values, order, _, _, handle = buffer.dispatch_with_permute(
            hidden=payload, routing_map=route_map, probs=metadata, scaling_factor=None,
            num_of_experts_per_rank=slots, pad_multiple=None,
            num_permuted_tokens=receive_rows if stream is not None else None,
            non_blocking=stream is not None,
        )
        permutation = order.reshape(-1).argsort()
        remote_received = values.index_select(0, permutation)
        remote_received = (
            remote_received.reshape(sum(receive_counts), rows_per_weight * width)
            [:, :weight_size].reshape(-1).to(packed.dtype)
        )
        result = _join_local_and_remote(local_weights, remote_received, receive, rank)
    ctx.save_for_backward(permutation)
    ctx.send, ctx.receive, ctx.rank, ctx.group = send, receive, rank, group
    ctx.width, ctx.rows_per_weight, ctx.weight_size = width, rows_per_weight, weight_size
    ctx.buffer, ctx.handle, ctx.stream = buffer, handle, stream
    return result


class _HybridReplicaExchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed, weight_size, send, receive, plan, local_experts, group, slots, sms, stream):
        return _exchange_replicas(
            ctx, packed, weight_size, send, receive, plan, local_experts, group, slots, sms, stream
        )

    @staticmethod
    def backward(ctx, grad):
        if grad.dtype == torch.float32:
            # HybridEP combine only transports BF16. Return the packed replica dW
            # in owner order without rounding before main_grad accumulation.
            returned = grad.new_empty(sum(ctx.send))
            torch.distributed.all_to_all_single(
                returned, grad.contiguous(), ctx.send, ctx.receive, group=ctx.group
            )
            return returned, None, None, None, None, None, None, None, None, None

        (permutation,) = ctx.saved_tensors
        rank, stream = ctx.rank, ctx.stream
        width, rows_per_weight, weight_size = ctx.width, ctx.rows_per_weight, ctx.weight_size
        gradients = grad.split(ctx.receive)
        local = gradients[rank]
        remote = torch.cat(gradients[:rank] + gradients[rank + 1:]).reshape(-1, weight_size)
        remote = torch.nn.functional.pad(
            remote.to(torch.bfloat16), (0, rows_per_weight * width - weight_size)
        ).reshape(-1, width)
        unpermuted = torch.empty_like(remote).index_copy_(0, permutation, remote)
        if stream is not None:
            compute = torch.cuda.current_stream(grad.device)
            permutation.record_stream(compute)
            stream.wait_stream(compute)
            for tensor in (unpermuted, local):
                tensor.record_stream(stream)
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            restored, _ = ctx.buffer.combine_with_unpermute(
                hidden=unpermuted, probs=None, handle=ctx.handle, pad_multiple=None,
            )
            send_weights = (sum(ctx.send) - ctx.send[rank]) // weight_size
            restored = restored[:send_weights * rows_per_weight].reshape(
                send_weights, rows_per_weight * width
            )
            restored = restored[:, :weight_size].reshape(-1).to(grad.dtype)
            result = _join_local_and_remote(local, restored, ctx.send, rank)
            if stream is not None or grad.is_cuda:
                event = _combine_events.get(ctx.buffer)
                if event is None:
                    event = torch.cuda.Event()
                    _combine_events[ctx.buffer] = event
                event.record(stream)
        if stream is not None:
            compute.wait_stream(stream)
            result.record_stream(compute)
        return result, None, None, None, None, None, None, None, None, None


def exchange_hybridep_weights(
    packed, *, weight_size, send, receive, plan, local_experts, group, slots, sms, stream=None
):
    """Dispatch and combine BF16 weight rows through HybridEP with an optional stream."""
    return _HybridReplicaExchange.apply(
        packed, weight_size, send, receive, plan, local_experts, group, slots, sms, stream
    )
