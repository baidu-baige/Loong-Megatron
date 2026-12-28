# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""HybridEP transport for ECHO expert replicas."""

from contextlib import nullcontext
from functools import lru_cache
from inspect import signature
from math import gcd, prod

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
def _weight_buffer(group, width, max_rows, slots, sms, use_fp8):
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
        num_local_experts=slots, use_fp8=use_fp8, **kwargs,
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
    ctx, packed, weight_size, send, receive, plan, local_experts, group, slots, sms, stream,
    scales=None,
):
    rank, ranks = group.rank(), group.size()
    send_slots, receive_counts, slots = _replica_slots(plan, local_experts, rank, ranks, slots)
    if any(receive_counts[src] * weight_size != length for src, length in enumerate(receive) if src != rank):
        raise ValueError("ECHO HybridEP receive layout does not match the placement plan.")
    # HybridEP communicates aligned token rows. Encode a row ordinal in its FP32 probability
    # payload so transport ordering within an expert slot never controls weight layout.
    width = min(8192, ((weight_size + 127) // 128) * 128)
    rows_per_weight = (weight_size + width - 1) // width
    rows = len(send_slots) * rows_per_weight
    max_rows = max(rows_per_weight * slots * (ranks - 1), 1)
    alignment = fused_a2a.HYBRIDEP_TOKEN_ALIGNMENT
    max_rows = ((max_rows + alignment - 1) // alignment) * alignment
    def prepare_rows(tensor, splits, size, row_width, dtype):
        pieces = tensor.split(splits)
        remote = torch.cat(pieces[:rank] + pieces[rank + 1:]).reshape(len(send_slots), size)
        remote = torch.nn.functional.pad(
            remote.to(dtype), (0, rows_per_weight * row_width - size)
        ).reshape(rows, row_width)
        return pieces[rank], torch.nn.functional.pad(remote, (0, 0, 0, max_rows - rows))

    use_fp8 = scales is not None
    local_weights, payload = prepare_rows(
        packed, send, weight_size, width, torch.uint8 if use_fp8 else torch.bfloat16
    )
    local_scales = scale_payload = None
    if use_fp8:
        # Each transport row has one FP32 scale slot per 128 UINT8 values.
        # Those slots carry scale bits, including packed MXFP8 E8M0 bytes.
        scale_width = width // 128
        scale_size = rows_per_weight * scale_width
        scale_send = [length // weight_size * scale_size for length in send]
        scale_recv = [length // weight_size * scale_size for length in receive]
        local_scales, scale_payload = prepare_rows(
            scales, scale_send, scale_size, scale_width, torch.float32
        )
    route_map = torch.zeros((max_rows, slots * ranks), dtype=torch.bool, device=packed.device)
    metadata = torch.zeros_like(route_map, dtype=torch.float32)
    slot_ids = torch.tensor(send_slots, device=packed.device, dtype=torch.long)
    slot_ids = slot_ids.repeat_interleave(rows_per_weight)
    row_ids = torch.arange(rows, device=packed.device, dtype=torch.long)
    route_map[row_ids, slot_ids] = True
    ordinal = (slot_ids % slots) * rows_per_weight + row_ids % rows_per_weight
    metadata[row_ids, slot_ids] = ordinal.to(torch.float32) + 1
    buffer = _weight_buffer(group, width, max_rows, slots, sms, use_fp8)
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
        if use_fp8:
            scale_payload.record_stream(stream)
            local_scales.record_stream(stream)
    with torch.cuda.stream(stream) if stream is not None else nullcontext():
        values, order, received_scales, _, handle = buffer.dispatch_with_permute(
            hidden=payload, routing_map=route_map, probs=metadata, scaling_factor=scale_payload,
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
        if use_fp8:
            remote_scales = received_scales.index_select(0, permutation).reshape(-1)
            return result, _join_local_and_remote(local_scales, remote_scales, scale_recv, rank)
    ctx.save_for_backward(permutation)
    ctx.send, ctx.receive, ctx.rank, ctx.group = send, receive, rank, group
    ctx.width, ctx.rows_per_weight, ctx.weight_size = width, rows_per_weight, weight_size
    ctx.buffer, ctx.handle, ctx.stream = buffer, handle, stream
    return result


def _return_replica_gradients(grad, send, receive, group):
    # The quantized dispatch handle describes UINT8 data and scales. Reverse
    # the placement splits directly for dense FP32 gradients.
    returned = grad.new_empty(sum(send))
    torch.distributed.all_to_all_single(
        returned, grad.contiguous(), send, receive, group=group
    )
    return returned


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
            returned = _return_replica_gradients(grad, ctx.send, ctx.receive, ctx.group)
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


def _replica_parameter_metadata(weight):
    from megatron.core.fp8_utils import (
        _unwrap_parameter_data,
        is_blockwise_float8tensor,
        is_float8tensor,
        is_mxfp8tensor,
    )

    if not is_float8tensor(weight):
        return {}, {"data": weight}, {}
    if not (is_mxfp8tensor(weight) or is_blockwise_float8tensor(weight)):
        raise TypeError("ECHO HybridEP requires MXFP8 or blockwise FP8 expert parameters.")
    tensor = _unwrap_parameter_data(weight)
    metadata = tensor.get_metadata()
    if metadata.get("is_2D_scaled") and metadata["columnwise_data"] is None:
        # TE can build the block transpose directly from the existing FP8 storage.
        tensor.update_usage(rowwise_usage=True, columnwise_usage=True)
        metadata = tensor.get_metadata()
    data = {}
    scales = {}
    for direction in ("rowwise", "columnwise"):
        raw = metadata.pop(f"{direction}_data")
        scale = metadata.pop(f"{direction}_scale_inv")
        if raw is not None:
            data[f"{direction}_data"] = raw
        if scale is not None:
            scales[f"{direction}_scale_inv"] = scale
    metadata.update(
        rowwise_data=None, columnwise_data=None, rowwise_scale_inv=None,
        columnwise_scale_inv=None,
    )
    return metadata, data, scales


class _QuantizedReplicaLayout:
    """Preserve TE's physical planes and logical parameter shapes across the exchange."""

    def __init__(self, templates):
        self.parameters = []
        data_bytes = scale_bytes = 0
        for template in templates:
            metadata, data, scales = _replica_parameter_metadata(template)
            data_layout, data_bytes = self._plane_layout(data, data_bytes)
            scale_layout, scale_bytes = self._plane_layout(scales, scale_bytes)
            self.parameters.append(
                (type(template), template.shape, template.dtype, metadata, data_layout, scale_layout)
            )
        # HybridEP carries 4 bytes of scale per 128 bytes of data. Pad the data
        # when TE's scale planes have alignment or shape padding of their own.
        self.data_size = max(data_bytes, 32 * scale_bytes)
        width = min(8192, ((self.data_size + 127) // 128) * 128)
        rows = (self.data_size + width - 1) // width
        self.scale_bytes = rows * width // 32

    @staticmethod
    def _plane_layout(planes, offset):
        layout = []
        for name, plane in planes.items():
            size = plane.numel() * plane.element_size()
            layout.append((name, offset, size, plane.dtype, plane.shape, plane.stride()))
            # Keep each reconstructed GEMM operand aligned in the packed storage.
            offset += size + (-size % 16)
        return layout, offset

    @staticmethod
    def _pack_planes(storage, planes, layout):
        if len(planes) != len(layout):
            raise ValueError("ECHO expert replicas must have matching quantized weight layouts.")
        for name, offset, size, dtype, shape, _ in layout:
            plane = planes[name]
            if plane.shape != shape or plane.dtype != dtype:
                raise ValueError("ECHO expert replicas must have matching quantized plane layouts.")
            storage[offset:offset + size].copy_(plane.contiguous().view(torch.uint8).reshape(-1))

    @staticmethod
    def _unpack_planes(storage, layout):
        planes = {}
        for name, offset, size, dtype, shape, stride in layout:
            plane = storage[offset:offset + size].view(dtype).reshape(shape)
            if plane.stride() != stride:
                plane = torch.empty_strided(shape, stride, dtype=dtype, device=storage.device).copy_(plane)
            planes[name] = plane
        return planes

    def pack(self, experts, device):
        data = torch.zeros((len(experts), self.data_size), dtype=torch.uint8, device=device)
        scales = torch.zeros((len(experts), self.scale_bytes), dtype=torch.uint8, device=device)
        with torch.no_grad():
            for data_row, scale_row, expert in zip(data, scales, experts, strict=True):
                for weight, parameter in zip(expert, self.parameters, strict=True):
                    _, _, _, metadata, data_layout, scale_layout = parameter
                    weight_metadata, weight_data, weight_scales = _replica_parameter_metadata(weight)
                    # The quantizer belongs to the local parameter, not the wire
                    # layout. Keep the receiving template's for TE GroupedLinear.
                    if metadata:
                        weight_metadata["quantizer"] = metadata["quantizer"]
                    if weight_metadata != metadata:
                        raise ValueError("ECHO expert replicas must use the same quantization format.")
                    self._pack_planes(data_row, weight_data, data_layout)
                    self._pack_planes(scale_row, weight_scales, scale_layout)
        return data.flatten(), scales.flatten().view(torch.float32)

    def unpack(self, data, scales):
        scales = scales.view(torch.uint8).reshape(-1, self.scale_bytes)
        weights = []
        for data_row, scale_row in zip(data.reshape(-1, self.data_size), scales, strict=True):
            for cls, shape, dtype, metadata, data_layout, scale_layout in self.parameters:
                planes = self._unpack_planes(data_row, data_layout)
                if metadata:
                    scales = self._unpack_planes(scale_row, scale_layout)
                    weights.append(cls(shape=shape, dtype=dtype, **(metadata | planes | scales)))
                else:
                    weights.append(planes["data"])
        return tuple(weights)


class _QuantizedReplicaExchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad_source, packed, scales, send, receive, layout, plan, local_experts,
                group, slots, sms, stream, *owner_edges):
        sizes = [prod(parameter[1]) for parameter in layout.parameters]
        expert_size = sum(sizes)
        send_bytes = [size // expert_size * layout.data_size for size in send]
        recv_bytes = [size // expert_size * layout.data_size for size in receive]
        packed, scales = _exchange_replicas(
            ctx, packed, layout.data_size, send_bytes, recv_bytes, plan, local_experts,
            group, slots, sms, stream, scales=scales,
        )
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            weights = layout.unpack(packed, scales)
        ctx.set_materialize_grads(False)
        ctx.send, ctx.receive, ctx.group = send, receive, group
        ctx.owner_sizes = [edge.numel() for edge in owner_edges]
        ctx.sizes = sizes * (sum(receive) // expert_size)
        # Even a rank with no incoming replicas must join the reverse exchange.
        return *weights, grad_source.new_empty(0)

    @staticmethod
    def backward(ctx, *gradients):
        *gradients, marker = gradients
        packed = marker.new_zeros(sum(ctx.receive), dtype=torch.float32)
        for target, grad in zip(packed.split(ctx.sizes), gradients, strict=True):
            if grad is not None:
                target.copy_(grad.reshape(-1))
        result = _return_replica_gradients(packed, ctx.send, ctx.receive, ctx.group)
        return marker, None, None, None, None, None, None, None, None, None, None, None, *result.split(
            ctx.owner_sizes
        )


def exchange_quantized_hybridep_weights(
    grad_source, owner_edges, *, outgoing, templates, send, receive, plan, local_experts, group,
    slots, sms, stream=None,
):
    """Send FP8 weights and scale planes, retaining the owner's dense gradient edges."""
    layout = _QuantizedReplicaLayout(templates)
    packed, scales = layout.pack(outgoing, grad_source.device)
    return _QuantizedReplicaExchange.apply(
        grad_source, packed, scales, send, receive, layout, plan, local_experts, group, slots, sms,
        stream, *owner_edges,
    )


def record_quantized_replica_stream(weights, stream):
    """Protect the underlying allocations when replica GEMMs use another stream."""
    from megatron.core.fp8_utils import is_float8tensor

    for weight in weights:
        if is_float8tensor(weight):
            for plane in weight.get_metadata().values():
                if isinstance(plane, torch.Tensor):
                    plane.record_stream(stream)
        else:
            weight.record_stream(stream)
