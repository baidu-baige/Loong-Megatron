# Copyright (c) 2026. All rights reserved.

"""Expert cloning over Megatron's native token dispatchers."""

import json
from collections import defaultdict, deque
from pathlib import Path

import torch
import torch.nn.functional as F

from megatron.core.utils import ensure_params_ready


_routing_statistics = defaultdict(lambda: defaultdict(list))
_statistics_output = None


def _greedy_assignments(spill, spare, average, slots):
    expert_order = spill.argsort(descending=True)
    rank_order = spare.argsort(descending=True)
    spill = spill[expert_order]
    spare = spare[rank_order]
    if slots == 1:
        # The original single-slot planner approximates best fit using eight
        # FIFO queues, moving a remainder to its new priority after a placement.
        queues = [deque() for _ in range(8)]
        interval = max(1, average // (len(queues) - 1))

        def add(expert, amount):
            priority = 0 if amount >= average else min(7, (average - amount) // interval + 1)
            queues[priority].append((expert, amount))

        for expert, amount in enumerate(spill.tolist()):
            if amount:
                add(expert, amount)
        placements = []
        for rank, cap in enumerate(spare.tolist()):
            if not cap:
                break
            queue = next((queue for queue in queues if queue), None)
            if queue is None:
                break
            expert, amount = queue.popleft()
            moved = min(amount, cap)
            placements.append((int(expert_order[expert]), int(rank_order[rank]), moved))
            if amount > moved:
                add(expert, amount - moved)
        return placements

    # A cumulative interval intersection assigns all experts in one pass.
    # Keep only the largest assignments that fit each destination's slots.
    ends = spill.cumsum(0)[:, None]
    capacities = spare.cumsum(0)[None, :]
    starts = torch.maximum(ends - spill[:, None], capacities - spare[None, :])
    possible = (torch.minimum(ends, capacities) - starts).clamp_min(0)
    amounts, experts = possible.topk(min(slots, spill.numel()), dim=0)
    return [
        (int(expert_order[experts[slot, rank]]), int(rank_order[rank]), int(amounts[slot, rank]))
        for rank in range(spare.numel()) for slot in range(amounts.shape[0]) if amounts[slot, rank]
    ]


def _sinkhorn_assignments(spill, load, average, slots, home):
    ranks = load.numel()
    node = torch.arange(ranks) // 8
    same_node = node[:, None] == node[None, :]
    kernel = torch.where(same_node, -1 / 3, -1.).exp()
    supply = (load - average).clamp_min(0)
    spare = (average - load).clamp_min(0)
    supply = supply * (spare.sum() / supply.sum().clamp_min(1.)).clamp_max(1.)
    right = torch.ones_like(spare)
    epsilon = 1e-8
    for _ in range(50):
        left = supply / (kernel @ right).clamp_min(epsilon)
        right = spare / (kernel.T @ left).clamp_min(epsilon)
    transport = left[:, None] * kernel * right[None, :]
    transport *= (spare / transport.sum(0).clamp_min(epsilon)).clamp_max(1.)
    transport = transport[home] / (load - average).clamp_min(1.)[home, None]
    own_rank = home[:, None] == torch.arange(ranks)[None, :]
    bonus = torch.where(same_node[home], 1., 1 / 3).masked_fill(own_rank, 0)
    scale = average / (spill.numel() // ranks)
    prior = scale * bonus + (scale * 0.1) * transport
    used = own_rank.clone()
    placements = []
    for _ in range(slots):
        assigned = torch.zeros_like(used)
        for _ in range(ranks):
            movable = torch.minimum(spill[:, None], spare[None, :])
            scores = (movable + prior).masked_fill(used | assigned.any(0) | (movable <= 0), -1e9)
            proposed = scores.topk(1, dim=0).indices
            valid = scores.max(0).values > -5e8
            if not valid.any():
                break
            proposals = torch.zeros_like(used).scatter_(0, proposed, valid[None, :])
            best_rank = scores.masked_fill(~proposals, -1e9).argmax(1)
            accepted = torch.zeros_like(used).scatter_(1, best_rank[:, None], proposals.any(1)[:, None])
            give = movable * accepted
            spill = (spill - give.sum(1)).clamp_min(0)
            spare = (spare - give.sum(0)).clamp_min(0)
            assigned |= accepted
            for expert, rank in accepted.nonzero().tolist():
                amount = int(give[expert, rank])
                if amount:
                    placements.append((expert, rank, amount))
        used |= assigned
    return placements


def plan_echo(counts, replicas_per_rank, algorithm):
    """Place expert spillover within spare slots using the selected ECHO algorithm."""
    ranks, experts = counts.shape
    per_rank = experts // ranks
    local_experts = counts.sum(0).reshape(ranks, per_rank)
    load = local_experts.sum(1)
    before = load.tolist()
    if algorithm == "sinkhorn":
        local_experts = local_experts.float()
        load = load.float()
        average = load.mean()
    else:
        average = int(load.sum() // ranks)
    sorted_load, order = local_experts.sort(dim=1)
    excess = (sorted_load.cumsum(1) - average).clamp_min(0)
    spill = torch.zeros_like(local_experts).scatter_(
        1, order, torch.cat((excess[:, :1], excess.diff(dim=1)), dim=1)
    ).flatten()
    home = torch.arange(experts) // per_rank
    if algorithm == "sinkhorn":
        plan = _sinkhorn_assignments(spill, load, average, replicas_per_rank, home)
    else:
        plan = _greedy_assignments(spill, (average - load).clamp_min(0), average, replicas_per_rank)
    after = list(before)
    for expert, rank, moved in plan:
        after[expert // per_rank] -= moved
        after[rank] += moved
    return plan, before, after


class _ExpertWeightExchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed, group, send_splits, recv_splits, pending, wire_dtype):
        ctx.group, ctx.send_splits, ctx.recv_splits = group, send_splits, recv_splits
        ctx.accumulator_dtype = packed.dtype
        packed = packed.to(wire_dtype)
        received = packed.new_empty(sum(recv_splits))
        pending.append(torch.distributed.all_to_all_single(
            received, packed, recv_splits, send_splits, group=group, async_op=True
        ))
        return received

    @staticmethod
    def backward(ctx, grad):
        grad = grad.to(ctx.accumulator_dtype)
        returned = grad.new_empty(sum(ctx.send_splits))
        torch.distributed.all_to_all_single(
            returned, grad.contiguous(), ctx.send_splits, ctx.recv_splits, group=ctx.group
        )
        return returned, None, None, None, None, None


class _ReplicaLinear(torch.autograd.Function):
    """Keep each partial dW in FP32 until the owner has added all replicas."""

    @staticmethod
    def forward(ctx, inputs, weight, bias):
        local_weight = weight.to(inputs.dtype)
        ctx.has_bias = bias is not None
        ctx.save_for_backward(inputs, local_weight)
        return F.linear(inputs, local_weight, bias.to(inputs.dtype) if ctx.has_bias else None)

    @staticmethod
    def backward(ctx, grad):
        inputs, weight = ctx.saved_tensors
        grad = grad.contiguous()
        if inputs.is_cuda:
            from megatron.core.tensor_parallel.layers import _wgrad_gemm

            dw = torch.empty_like(weight, dtype=torch.float32)
            _wgrad_gemm(dw, grad, inputs.contiguous())
        else:
            dw = grad.float().T @ inputs.float()
        db = grad.sum(dim=0, dtype=torch.float32) if ctx.has_bias else None
        return grad @ weight, dw, db


class _FusedReplicaWeight(torch.autograd.Function):
    """Accumulate replica gradients in the same buffer as the resident expert."""

    @staticmethod
    def forward(ctx, weight, quantized_transport):
        ctx.weight = weight
        if quantized_transport:
            # Only the autograd edge is used here. HybridEP reads the real
            # quantized parameter through its raw data and scale planes.
            return torch.zeros((), dtype=torch.float32, device=weight.device).expand(weight.numel())
        return weight.float().reshape(-1) if weight.dtype == torch.bfloat16 else weight.reshape(-1)

    @staticmethod
    def backward(ctx, grad):
        weight = ctx.weight
        # TE writes the resident contribution directly to main_grad. DDP therefore
        # ignores ordinary parameter gradients, including the replica's contribution.
        weight.main_grad.add_(grad.reshape(weight.shape))
        return torch._efficientzerotensor(weight.shape, dtype=weight.dtype, device=weight.device), None


def _expert_parameters(experts, local_index, add_bias):
    if hasattr(experts, "local_experts"):
        expert = experts.local_experts[local_index]
        params = expert.linear_fc1.weight, expert.linear_fc2.weight
        if add_bias:
            params += expert.linear_fc1.bias, expert.linear_fc2.bias
    else:
        fc1, fc2 = experts.linear_fc1, experts.linear_fc2
        params = getattr(fc1, f"weight{local_index}"), getattr(fc2, f"weight{local_index}")
        if add_bias:
            params += getattr(fc1, f"bias{local_index}"), getattr(fc2, f"bias{local_index}")
    return params


def echo_expert_slots(config, local_experts, ep_size):
    """Return spare and local FP32-accumulation slots per native token dispatcher rank."""
    replicas = config.moe_num_echo_experts // ep_size
    local = (
        local_experts
        if config.params_dtype == torch.bfloat16 and not config.gradient_accumulation_fusion
        else 0
    )
    return replicas, local


def _source_quotas(counts, plan, ep_size, replica_count):
    """Assign replica routes proportionally, then fill integral remainders in rank order."""
    tp_size = counts.shape[0] // ep_size
    rank_counts = counts.reshape(ep_size, tp_size, -1).sum(dim=1).T.tolist()
    remaining = [row.copy() for row in rank_counts]
    rank_quotas = []
    for expert, _, amount in plan[:replica_count]:
        total = sum(rank_counts[expert])
        quota = [count * amount // total for count in rank_counts[expert]]
        rank_quotas.append(quota)
        for rank, count in enumerate(quota):
            remaining[expert][rank] -= count

    # The old cumulative-interval pass visits spare slots in destination rank
    # order. The sort is stable, preserving the planner's slot order within a rank.
    for index in sorted(range(replica_count), key=lambda i: plan[i][1]):
        expert, _, amount = plan[index]
        quota = rank_quotas[index]
        need = amount - sum(quota)
        for rank, available in enumerate(remaining[expert]):
            count = min(available, need)
            quota[rank] += count
            remaining[expert][rank] -= count
            need -= count
        if need:
            raise ValueError("ECHO replica placement exceeds the source route count.")

    # The extra local FP32 slot uses every remaining route for that expert.
    rank_quotas.extend(remaining[expert] for expert, _, _ in plan[replica_count:])
    remaining_by_source = counts.T.tolist()
    quotas = []
    for (expert, _, _), rank_quota in zip(plan, rank_quotas, strict=True):
        quota = []
        for rank, need in enumerate(rank_quota):
            for source in range(rank * tp_size, (rank + 1) * tp_size):
                count = min(remaining_by_source[expert][source], need)
                quota.append(count)
                remaining_by_source[expert][source] -= count
                need -= count
        quotas.append(quota)
    return quotas


def record_echo(layer, prepared, tokens_per_expert):
    """Record the plan and the actual post-capacity count for this dispatch."""
    global _statistics_output

    config = layer.config
    if config.moe_echo_log_file is None and config.moe_echo_dump_dir is None:
        return
    counts, plan, before, after = prepared
    if counts is None:
        return
    from megatron.core.rerun_state_machine import get_rerun_training_step

    step = get_rerun_training_step()
    iteration = max(0, step - 1)
    global_rank = torch.distributed.get_rank()
    ep_rank = layer.ep_group.rank()
    received = int(sum(tokens_per_expert))
    record = dict(
        step=step, iteration=iteration, layer=layer.layer_number, rank=global_rank, ep_rank=ep_rank,
        algorithm=config.moe_echo_algorithm, placements=plan, before=before, after=after,
        received=received, capacity_factor=config.moe_received_token_capacity,
        overlap=config.moe_echo_expert_dispatch_overlap,
        token_transport=(config.moe_flex_dispatcher_backend
                         if config.moe_token_dispatcher_type == "flex" else config.moe_token_dispatcher_type),
        weight_transport=config.moe_echo_expert_dispatcher_type,
    )
    filters = ((iteration, config.moe_echo_log_steps), (layer.layer_number, config.moe_echo_log_layers))
    log_record = all(
        options is None or value in {int(item) for item in options.split(",")}
        for value, options in filters
    )
    if log_record:
        expert_before = counts.sum(dim=0).tolist()
        expert_after = expert_before.copy()
        for expert, _, amount in plan:
            expert_after[expert] -= amount
        total_routes = sum(before)
        average = total_routes / len(before)
        record.update(
            expert_before=expert_before,
            resident_expert_after=expert_after,
            rerouted_tokens=sum(amount for _, _, amount in plan),
            imbalance_before_pct=(max(before) / average - 1) * 100 if average else 0.,
            imbalance_after_pct=(max(after) / average - 1) * 100 if average else 0.,
        )
    if config.moe_echo_log_file is not None and log_record and ep_rank == 0:
        with open(config.moe_echo_log_file, "a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")
    if config.moe_echo_dump_dir is not None:
        directory = Path(config.moe_echo_dump_dir)
        ep_size = layer.ep_group.size()
        ep_counts = counts.reshape(ep_size, -1, counts.shape[-1]).sum(dim=1)
        if ep_rank == 0:
            _statistics_output = directory, global_rank
            clones = torch.bincount(torch.tensor([rank for _, rank, _ in plan], dtype=torch.long),
                                    minlength=ep_size)
            _routing_statistics["num_offloaded_experts_per_rank"][layer.layer_number].append(clones)
            _routing_statistics["rerouted_tokens_per_rank"][layer.layer_number].append(
                torch.tensor(after, dtype=torch.long)
            )
            if config.moe_echo_log_file is not None:
                _routing_statistics["tokens_per_expert_per_ep_rank"][layer.layer_number].append(
                    ep_counts
                )
                _routing_statistics["tokens_per_rank"][layer.layer_number].append(
                    torch.tensor(before, dtype=torch.long)
                )
        if log_record:
            directory.mkdir(parents=True, exist_ok=True)
            output = directory / f"echo-{global_rank}-{step}-{layer.layer_number}.jsonl"
            record["expert_routes_by_source_ep_rank"] = ep_counts.tolist()
            with output.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record) + "\n")


def dump_echo_statistics(iteration):
    """Flush the optional rank-local routing statistics collected during one iteration."""
    if not _routing_statistics:
        return
    directory, global_rank = _statistics_output
    directory = directory / f"iter_{iteration}"
    directory.mkdir(parents=True, exist_ok=True)
    stats = {
        metric: {layer: torch.stack(values) for layer, values in layers.items()}
        for metric, layers in _routing_statistics.items()
    }
    torch.save(stats, directory / f"data_rank_{global_rank}_ep_rank_0.pth")
    _routing_statistics.clear()


def prepare_echo(layer, routes):
    """Plan once per source; checkpoint replay must not reroute or log it again."""
    if not layer.training:
        return None, [], [], []
    group = layer.token_dispatcher.tp_ep_group
    ep_size = layer.ep_group.size()
    local_counts = routes.sum(dim=0, dtype=torch.int64).contiguous()
    counts = [torch.empty_like(local_counts) for _ in range(group.size())]
    torch.distributed.all_gather(counts, local_counts, group=group)
    counts = torch.stack(counts).cpu()
    ep_counts = counts.reshape(ep_size, -1, counts.shape[-1]).sum(dim=1)
    config = layer.config
    plan, before, after = plan_echo(ep_counts, config.moe_num_echo_experts // ep_size, config.moe_echo_algorithm)
    return counts, plan, before, after


def reroute_echo(layer, probs, routes, prepared):
    """Expand resident routes to the native dispatcher's resident and clone slots."""
    config = layer.config
    group = layer.ep_group
    ranks = group.size()
    source = layer.token_dispatcher.tp_ep_group.rank()
    local_experts = layer.num_local_experts
    replica_slots, local_slots = echo_expert_slots(config, local_experts, ranks)
    stride = local_experts + replica_slots + local_slots
    counts, original_plan, _, _ = prepared
    plan = original_plan.copy()

    # One fixed expert layout is shared by training and evaluation, so HybridEP
    # does not reuse a buffer configured for a different expert count after eval.
    num_tokens = routes.shape[0]
    routed = torch.zeros((num_tokens, ranks, stride), device=routes.device, dtype=torch.bool)
    scores = probs.new_zeros(routed.shape)
    routed[:, :, :local_experts] = routes.reshape(num_tokens, ranks, local_experts)
    scores[:, :, :local_experts] = probs.reshape(num_tokens, ranks, local_experts)
    if not plan:
        return scores.flatten(1), routed.flatten(1), plan, []

    if (
        local_slots
        and _expert_parameters(layer.experts, 0, config.add_bias_linear)[0].dtype == torch.bfloat16
    ):
        # Route the remaining half of a moved resident through an extra local
        # slot. Both halves then join in FP32 before casting the owner's dW.
        remaining = counts.sum(dim=0).tolist()
        for expert, _, moved in plan:
            remaining[expert] -= moved
        for expert in sorted({expert for expert, _, _ in plan}):
            if remaining[expert]:
                plan.append((expert, expert // local_experts, remaining[expert]))
    quotas = _source_quotas(counts, plan, ranks, len(original_plan))
    totals = {}
    for (expert, _, _), quota in zip(plan, quotas):
        totals[expert] = totals.get(expert, 0) + quota[source]
    resident_routes = routes.clone()
    if routes.is_cuda:
        from .echo_routing import select_rows

        selected = select_rows(resident_routes, totals)
    else:
        selected = {}
        for expert, total in totals.items():
            rows = routes[:, expert].nonzero().flatten()[:total]
            selected[expert] = rows
            resident_routes[rows, expert] = False
    cursor = dict.fromkeys(totals, 0)
    next_slot = [local_experts] * ranks
    placements = []
    for (expert, destination, _), quota in zip(plan, quotas, strict=True):
        home = expert // local_experts
        if destination == home:
            slot = local_experts + replica_slots + expert % local_experts
        else:
            slot = next_slot[destination]
            next_slot[destination] += 1
        placements.append((expert, destination, slot))
        count = quota[source]
        rows = selected[expert][cursor[expert] : cursor[expert] + count]
        cursor[expert] += count
        routed[rows, destination, slot] = True
        scores[rows, destination, slot] = probs[rows, expert]
    routed[:, :, :local_experts] = resident_routes.reshape(num_tokens, ranks, local_experts)
    scores = scores.masked_fill(~routed, 0)

    return scores.flatten(1), routed.flatten(1), plan, placements


def _pack_echo_weights(layer, plan, templates):
    config = layer.config
    rank, ranks = layer.ep_group.rank(), layer.ep_group.size()
    local_experts = layer.num_local_experts
    quantized_transport = False
    if config.moe_echo_expert_dispatcher_type == "hybridep" and config.fp8_param:
        from megatron.core.fp8_utils import is_float8tensor

        ensure_params_ready(templates)
        quantized_transport = any(is_float8tensor(weight) for weight in templates)
    wide_grad = layer.training and templates[0].dtype == torch.bfloat16
    weight_size = sum(param.numel() for param in templates)
    weight_send, weight_recv = [0] * ranks, [0] * ranks
    outgoing_weights = [[] for _ in range(ranks)]
    outgoing_parameters = [[] for _ in range(ranks)]
    accumulators = {}
    for expert, destination, _ in plan:
        home = expert // local_experts
        if home == rank:
            weights = _expert_parameters(layer.experts, expert % local_experts, config.add_bias_linear)
            ensure_params_ready(weights)
            if quantized_transport:
                outgoing_parameters[destination].append(weights)
            for weight in weights:
                if config.gradient_accumulation_fusion and weight.requires_grad:
                    outgoing_weights[destination].append(
                        _FusedReplicaWeight.apply(weight, quantized_transport)
                    )
                elif quantized_transport:
                    outgoing_weights[destination].append(
                        torch.zeros((), dtype=torch.float32, device=weight.device).expand(weight.numel())
                    )
                elif wide_grad:
                    if weight not in accumulators:
                        accumulators[weight] = weight.float().reshape(-1)
                    outgoing_weights[destination].append(accumulators[weight])
                else:
                    outgoing_weights[destination].append(weight.reshape(-1))
            weight_send[destination] += weight_size
        if destination == rank:
            weight_recv[home] += weight_size
    weight_values = [weight for dest in outgoing_weights for weight in dest]
    packed_weights = torch.empty(0, device=templates[0].device, dtype=templates[0].dtype)
    if not quantized_transport and weight_values:
        packed_weights = torch.cat(weight_values)
    if wide_grad:
        packed_weights = packed_weights.float()
    # Each collective must participate in backward on every EP rank, even if this
    # rank exports no replicas or its local weights/inputs are frozen.
    if torch.is_grad_enabled():
        if not packed_weights.requires_grad:
            packed_weights.requires_grad_()
    quantized = None
    if quantized_transport:
        quantized = (weight_values, [weight for dest in outgoing_parameters for weight in dest])
    return packed_weights, weight_send, weight_recv, quantized


def compute_echo_experts(
    layer, inputs, tokens_per_expert, dispatch_probs, plan, placements, resident_compute,
    *, packed=None, recompute_replica=False,
):
    """Run resident and clone experts on native-dispatch output."""
    config = layer.config
    group = layer.ep_group
    rank, ranks = group.rank(), group.size()
    local_experts = layer.num_local_experts
    if not plan:
        home_counts = tokens_per_expert[:local_experts]
        home_tokens = int(sum(home_counts))
        output = resident_compute(inputs[:home_tokens], home_counts, dispatch_probs[:home_tokens])
        return F.pad(output, (0, 0, 0, inputs.shape[0] - output.shape[0]))

    templates = _expert_parameters(layer.experts, 0, config.add_bias_linear)
    use_hybridep = config.moe_echo_expert_dispatcher_type == "hybridep"
    if use_hybridep and any(weight.dtype != torch.bfloat16 for weight in templates):
        raise ValueError("ECHO HybridEP weight dispatch requires BF16 experts.")
    wide_grad = layer.training and templates[0].dtype == torch.bfloat16
    param_sizes = [param.numel() for param in templates]
    weight_size = sum(param_sizes)
    if packed is None:
        packed = _pack_echo_weights(layer, plan, templates)
    packed_weights, weight_send, weight_recv, quantized = packed
    quantized_transport = quantized is not None
    # Some ranks have no replicas and others have no resident tokens. Make the
    # weight-return collective precede both token dispatch gradients everywhere.
    dependency = inputs[:0].sum() + dispatch_probs[:0].sum()
    packed_weights = packed_weights + dependency.to(packed_weights.dtype)
    counts_by_slot = [int(count) for count in tokens_per_expert]
    home_tokens = sum(counts_by_slot[:local_experts])
    pending = []
    weight_stream = None
    if use_hybridep:
        from megatron.core.transformer.moe.echo_hybridep import (
            exchange_hybridep_weights,
            exchange_quantized_hybridep_weights,
            record_quantized_replica_stream,
            weight_dispatch_stream,
        )

        if config.moe_echo_expert_dispatch_overlap:
            weight_stream = weight_dispatch_stream(packed_weights.device)
        transport = dict(
            send=weight_send, receive=weight_recv, plan=plan, local_experts=local_experts,
            group=group, slots=config.moe_num_echo_experts // ranks,
            sms=config.moe_flex_dispatcher_num_sms, stream=weight_stream,
        )
        if quantized_transport:
            cloned_weights = exchange_quantized_hybridep_weights(
                packed_weights, quantized[0], outgoing=quantized[1], templates=templates, **transport,
            )
        else:
            cloned_weights = (exchange_hybridep_weights(
                packed_weights, weight_size=weight_size, **transport,
            ),)
    else:
        cloned_weights = (_ExpertWeightExchange.apply(
            packed_weights, group, weight_send, weight_recv, pending,
            torch.bfloat16 if config.fp8 else packed_weights.dtype,
        ),)
        if not config.moe_echo_expert_dispatch_overlap:
            pending[0].wait()

    resident_output = resident_compute(
        inputs[:home_tokens], tokens_per_expert[:local_experts], dispatch_probs[:home_tokens]
    )
    if weight_stream is not None:
        compute_stream = torch.cuda.current_stream(cloned_weights[-1].device)
        compute_stream.wait_stream(weight_stream)
        if quantized_transport:
            record_quantized_replica_stream(cloned_weights[:-1], compute_stream)
        else:
            cloned_weights[0].record_stream(compute_stream)
    elif pending and config.moe_echo_expert_dispatch_overlap:
        pending[0].wait()

    def replica_compute(replica_inputs, replica_probs, *cloned_weights):
        if quantized_transport:
            parameter_count = len(templates)
            spans = [length // weight_size * parameter_count for length in weight_recv]
            weight_slices = []
            offset = 0
            for span in spans:
                weight_slices.append(cloned_weights[offset:offset + span])
                offset += span
            weight_span = parameter_count
        else:
            weight_slices = list(cloned_weights[0].split(weight_recv))
            weight_span = weight_size
        replica_weights = {}
        for expert, destination, slot in placements:
            if destination == rank:
                home = expert // local_experts
                weights = weight_slices[home][:weight_span]
                weight_slices[home] = weight_slices[home][weight_span:]
                replica_weights[slot] = weights
        if not config.moe_pad_expert_input_to_capacity and any(
            count and slot not in replica_weights
            for slot, count in enumerate(counts_by_slot[local_experts:], start=local_experts)
        ):
            raise RuntimeError("ECHO token dispatch populated an inactive replica slot.")
        if config.fp8:
            if not replica_weights:
                # Drop-and-pad can supply fixed rows even with no incoming clones.
                return replica_inputs * 0
            return layer.experts.echo_replica_forward(
                replica_inputs, counts_by_slot[local_experts:], replica_probs,
                {slot - local_experts: weights for slot, weights in replica_weights.items()}, templates,
                quantized_requires_grad=cloned_weights[-1].requires_grad if quantized_transport else None,
            )
        outputs = []
        offset = 0
        for slot, count in enumerate(counts_by_slot[local_experts:], start=local_experts):
            if not count:
                continue
            payload = replica_inputs[offset:offset + count]
            probabilities = replica_probs[offset:offset + count, None]
            offset += count
            if slot not in replica_weights:
                # Native drop-and-pad dispatch includes rows for inactive
                # replica slots. Its combiner still expects those positions.
                outputs.append(torch.zeros_like(payload))
                continue
            parameters = tuple(
                value.view_as(template)
                for value, template in zip(
                    replica_weights[slot].split(param_sizes), templates, strict=True
                )
            )
            fc1, fc2 = parameters[:2]
            fc1_bias, fc2_bias = parameters[2:] if config.add_bias_linear else (None, None)
            if config.moe_apply_probs_on_input:
                payload = (payload * probabilities).to(payload.dtype)
                probabilities = torch.ones_like(probabilities)
            linear_op = _ReplicaLinear.apply if wide_grad else F.linear
            activation = linear_op(payload, fc1, fc1_bias)
            if config.gated_linear_unit:
                gate, linear = activation.chunk(2, dim=-1)
                activation = config.activation_func(gate) * linear
            else:
                activation = config.activation_func(activation)
            activation = (activation * probabilities).to(templates[1].dtype)
            output = linear_op(activation, fc2, None)
            if fc2_bias is not None:
                # The native expert weights the row-parallel projection bias
                # by the router score after FC2, before dispatcher combine.
                output = output + probabilities * fc2_bias
            outputs.append(output.to(replica_inputs.dtype))
        return torch.cat(outputs) if outputs else replica_inputs

    real_rows = sum(counts_by_slot)
    replica_inputs = inputs[home_tokens:real_rows]
    replica_probs = dispatch_probs[home_tokens:real_rows]
    if recompute_replica:
        from megatron.core.transformer.utils import precision_aware_checkpoint

        replica_output = precision_aware_checkpoint(
            replica_compute, config, layer.tp_group, replica_inputs, replica_probs, *cloned_weights
        )
    else:
        replica_output = replica_compute(replica_inputs, replica_probs, *cloned_weights)
    # Every EP rank must join the weight gradient exchange, even when none of
    # its local clone slots received tokens.
    output = torch.cat((resident_output, replica_output)) + cloned_weights[-1][:0].sum().to(inputs.dtype)
    return F.pad(output, (0, 0, 0, inputs.shape[0] - output.shape[0]))


def run_echo(
    layer, probs, routes, dispatch, resident_compute, combine, *, prepared, recompute_experts=False
):
    """Route resident and cloned experts in one token exchange, with separate weights."""
    scores, routing_map, plan, placements = reroute_echo(layer, probs, routes, prepared)
    packed = None
    if (
        plan
        and layer.config.moe_echo_expert_dispatcher_type == "hybridep"
        and layer.config.moe_echo_expert_dispatch_overlap
    ):
        # Eager autograd must finish the token-dispatch branch before the owner weight
        # accumulation is ready. The fine-grained schedule orders its nodes explicitly.
        templates = _expert_parameters(layer.experts, 0, layer.config.add_bias_linear)
        packed = _pack_echo_weights(layer, plan, templates)
        packed_weights, _, _, quantized = packed
        dependency = packed_weights[:0].sum()
        if quantized is not None:
            owner_edges, _ = quantized
            dependency = sum((edge[:0].sum() for edge in owner_edges), dependency)
        scores = scores + dependency.to(scores.dtype)
    inputs, counts, scores = dispatch(scores, routing_map)
    output = compute_echo_experts(
        layer, inputs, counts, scores, plan, placements, resident_compute,
        packed=packed, recompute_replica=recompute_experts,
    )
    return combine(output)
