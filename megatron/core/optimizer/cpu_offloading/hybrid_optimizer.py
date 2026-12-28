# Copyright (c) 2025, NVIDIA CORPORATION and Alibaba PAI. All rights reserved.
import warnings
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict

import torch


@dataclass(frozen=True)
class FP8CPUOffloadProxy:
    """A blockwise model parameter and the owned range of its CPU master."""

    model_param: torch.Tensor
    start: int
    end: int

    def source_shard(self):
        from megatron.core.fp8_utils import dequantize_fp8_tensor

        get_initializer = getattr(self.model_param, "get_high_precision_init_val", None)
        source = get_initializer() if get_initializer is not None else None
        if source is None:
            source = dequantize_fp8_tensor(self.model_param)
        return source.reshape(-1)[self.start : self.end]


def _param_generator(cpu_optimizer):
    for group in cpu_optimizer.param_groups:
        for param in group["params"]:
            yield param


class HybridDeviceOptimizer(torch.optim.Optimizer):
    """
    HybridDeviceOptimizer is a custom optimizer designed to facilitate
    hybrid parameter updates across GPU and CPU. This optimizer allows
    users to adjust the fraction of parameters updated on the CPU and
    GPU through the `offload_fraction` parameter.

    It supports bf16 mixed-precision training. Additionally, the optimizer
    implements overlapping operations for improved performance, including
    gradient transfer from device to host (D2H) and parameter transfer
    from host to device (H2D).

    Example:
        from transformer_engine.pytorch.optimizers import FusedAdam as GPUAdam
        from torch.optim import AdamW as CPUAdam
        optimizer = HybridDeviceOptimizer(
            param_groups,
            cpu_optimizer_cls=CPUAdam,
            gpu_optimizer_cls=GPUAdam,
            offload_fraction=0.5,
            param_update_in_fp32=True,
            overlap_cpu_optimizer_d2h_h2d=True,
        )
        optimizer.step()

    Note:
        This optimizer is particularly useful in scenarios where memory
        constraints are present or when leveraging both CPU and GPU resources
        can lead to performance improvements.
    """

    def __init__(
        self,
        params,
        offload_fraction=0.5,
        cpu_optimizer_cls=None,
        gpu_optimizer_cls=None,
        param_update_in_fp32: bool = False,
        pin_cpu_grads: bool = True,
        pin_cpu_params: bool = True,
        overlap_cpu_optimizer_d2h_h2d: bool = True,
        grad_streaming: bool = False,
        grad_streaming_bucket_bytes: int = 4 * 2**30,
        contiguous_state: bool = False,
        defer_sub_optimizers: bool = False,
        dp_zero_layout=None,
        **kwargs,
    ):
        super(HybridDeviceOptimizer, self).__init__(
            params,
            defaults={
                "offload_fraction": offload_fraction,
                "cpu_optimizer_cls": cpu_optimizer_cls,
                "gpu_optimizer_cls": gpu_optimizer_cls,
                "param_update_in_fp32": param_update_in_fp32,
                "pin_cpu_grads": pin_cpu_grads,
                "pin_cpu_params": pin_cpu_params,
                "overlap_cpu_optimizer_d2h_h2d": overlap_cpu_optimizer_d2h_h2d,
                "grad_streaming": grad_streaming,
                "grad_streaming_bucket_bytes": grad_streaming_bucket_bytes,
                "contiguous_state": contiguous_state,
                **kwargs,
            },
        )

        self.offload_fraction = offload_fraction
        self.cpu_optimizer_cls = cpu_optimizer_cls
        self.gpu_optimizer_cls = gpu_optimizer_cls
        self.pin_cpu_grads = pin_cpu_grads
        self.pin_cpu_params = pin_cpu_params
        self.overlap_cpu_optimizer_d2h_h2d = overlap_cpu_optimizer_d2h_h2d
        self.param_update_in_fp32 = param_update_in_fp32
        self.grad_streaming = grad_streaming
        self.grad_streaming_bucket_bytes = grad_streaming_bucket_bytes
        if grad_streaming and grad_streaming_bucket_bytes <= 0:
            raise ValueError("CPU optimizer gradient streaming bucket size must be positive.")
        self.contiguous_state = contiguous_state
        self._dp_zero_layout = dp_zero_layout
        self.sub_optimizer_kwargs = kwargs

        # Ordinary DistributedOptimizer reconstructs HDO with process-local shards.
        if not defer_sub_optimizers:
            self._init_sub_optimizers()
        self._register_load_state_dict_hooks()

    def _set_gpu_optimizer_grads(self):
        if self.param_update_in_fp32:
            for param, inner_param in self.param_to_inner_param.items():
                if param in self.gpu_params_map_cpu_copy:
                    # Skip if the param is offloaded to CPU, it should be handled
                    # in the following part.
                    continue
                grad = getattr(param, "decoupled_grad", param.grad)
                inner_param.grad = grad.to(inner_param.dtype) if grad is not None else None
                if inner_param is not param:
                    inner_param.requires_grad = grad is not None

    def _set_sub_optimizer_grads(self):
        # Sync only CPU-owned grads on the D2H stream. GPU casts must remain
        # on the GPU optimizer's stream, including their allocator lifetime.
        for optimizer in self.cpu_optimizers:
            for param in _param_generator(optimizer):
                gpu_param = self.cpu_copys_map_gpu_param[param]
                grad = getattr(gpu_param, "decoupled_grad", gpu_param.grad)
                if grad is None:
                    param.grad = None
                    param.requires_grad = False
                    continue

                param.requires_grad = False
                if param not in self.cpu_copy_map_grad:
                    self.cpu_copy_map_grad[param] = torch.empty(
                        param.shape, dtype=param.dtype, pin_memory=self.pin_cpu_grads, device="cpu"
                    )

                param.grad = self.cpu_copy_map_grad[param]
                self.cpu_copy_map_grad[param].data.copy_(grad, non_blocking=True)
            self._cpu_optimizer_map_data_event[optimizer] = self._d2h_stream.record_event()

    def _stage_cpu_optimizer_grads(self, optimizer, buffer):
        offset = 0
        with torch.cuda.stream(self._d2h_stream):
            for param in _param_generator(optimizer):
                size = param.numel() * param.element_size()
                gpu_param = self.cpu_copys_map_gpu_param[param]
                grad = getattr(gpu_param, "decoupled_grad", gpu_param.grad)
                param.requires_grad_(False)
                param.grad = None
                if grad is not None:
                    param.grad = buffer[offset : offset + size].view(param.dtype).view(param.shape)
                    param.grad.copy_(grad, non_blocking=True)
                offset += (size + 15) // 16 * 16
            return self._d2h_stream.record_event()

    def _register_param_copy_back_gpu_hook(self):
        def param_copy_back_gpu_hook_closure():
            def param_copy_back_gpu_hook(optimizer, args, kwargs):
                self._h2d_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self._h2d_stream):
                    for param in _param_generator(optimizer):
                        gpu_param = self.cpu_copys_map_gpu_param[param]
                        if hasattr(gpu_param, "fp8_cpu_offload"):
                            continue
                        gpu_param.data.copy_(param.data, non_blocking=True)
                self._h2d_stream.record_event().wait(torch.cuda.current_stream())

            return param_copy_back_gpu_hook

        def fp32_param_copy_back_gpu_hook_closure():
            def fp32_param_copy_back_gpu_hook(optimizer, args, kwargs):
                for group in self.param_groups:
                    for param in group["params"]:
                        if param in self.gpu_params_map_cpu_copy:
                            # Skip if the param is offloaded to GPU, it has been
                            # copied back in the previous hook.
                            continue

                        if param in self.param_to_fp32_param:
                            fp32_param = self.param_to_fp32_param[param]
                            param.data.copy_(fp32_param.data)

            return fp32_param_copy_back_gpu_hook

        for optimizer in self.sub_optimizers:
            if optimizer is not self.gpu_optimizer:
                optimizer.register_step_post_hook(param_copy_back_gpu_hook_closure())
            elif self.param_update_in_fp32:
                optimizer.register_step_post_hook(fp32_param_copy_back_gpu_hook_closure())

    def step(self, closure=None):
        """
        Override the step method to perform the following operations:
            1. Sync the HDO param_groups to sub-optimizers.
            2. Sync the grads from GPU to CPU.
            3. Step the sub-optimizers.
            4. Sync the sub-optimizers state to HDO.
        """
        # Sync param_groups to sub-optimizers before each step to make sure
        # the lr, wd, etc. are up-to-date.
        self._sync_hdo_param_groups_to_sub_optimizers()

        self._set_gpu_optimizer_grads()
        self._d2h_stream.wait_stream(torch.cuda.current_stream())
        streamed_events = {}
        if self.grad_streaming:
            for index, optimizer in enumerate(self.cpu_optimizers[:2]):
                streamed_events[index] = self._stage_cpu_optimizer_grads(
                    optimizer, self._grad_staging_buffers[index]
                )
        else:
            with torch.cuda.stream(self._d2h_stream):
                self._set_sub_optimizer_grads()

        # Step the sub-optimizers.
        if self.gpu_optimizer:
            self.gpu_optimizer.step(closure)

        for index, cpu_optimizer in enumerate(self.cpu_optimizers):
            d2h_event = (
                streamed_events.pop(index)
                if self.grad_streaming
                else self._cpu_optimizer_map_data_event.pop(cpu_optimizer, None)
            )
            if d2h_event is not None:
                d2h_event.synchronize()
            cpu_optimizer.step(closure)
            if self.grad_streaming:
                for param in _param_generator(cpu_optimizer):
                    param.grad = None
                next_index = index + 2
                if next_index < len(self.cpu_optimizers):
                    streamed_events[next_index] = self._stage_cpu_optimizer_grads(
                        self.cpu_optimizers[next_index], self._grad_staging_buffers[index % 2]
                    )

        # Sync state and param_groups to HDO after each step.
        # NOTE: It is possible for the optimizer to change the properties
        #   in param_groups.
        self._bind_contiguous_cpu_state()
        self._sync_sub_optimizers_state_to_hdo()

    def _init_sub_optimizers(self):
        (
            self.cpu_param_groups,
            self.gpu_param_groups,
            self.gpu_params_map_cpu_copy,
            self.cpu_copys_map_gpu_param,
            self.param_to_fp32_param,
        ) = self._get_sub_optimizer_param_groups(self.offload_fraction)
        self.param_to_inner_param = {}
        self.inner_param_to_orig_param = {}
        for group in self.param_groups:
            for param in group["params"]:
                if param in self.param_to_fp32_param:
                    inner_param = self.param_to_fp32_param[param]
                elif param in self.gpu_params_map_cpu_copy:
                    inner_param = self.gpu_params_map_cpu_copy[param]
                else:
                    inner_param = param
                self.param_to_inner_param[param] = inner_param
                self.inner_param_to_orig_param[inner_param] = param
        self.fp32_param_to_orig_param = {v: k for k, v in self.param_to_fp32_param.items()}

        self.cpu_optimizers = []
        self._grad_staging_buffers = []
        if self.grad_streaming:
            max_bytes = 0
            for group in self.cpu_param_groups:
                batch = []
                batch_bytes = 0
                for param in group["params"]:
                    size = (param.numel() * param.element_size() + 15) // 16 * 16
                    if batch and batch_bytes + size > self.grad_streaming_bucket_bytes:
                        self.cpu_optimizers.append(self.cpu_optimizer_cls([{**group, "params": batch}]))
                        batch, batch_bytes = [], 0
                    batch.append(param)
                    batch_bytes += size
                    max_bytes = max(max_bytes, batch_bytes)
                if batch:
                    self.cpu_optimizers.append(self.cpu_optimizer_cls([{**group, "params": batch}]))
            if self.cpu_optimizers:
                self._grad_staging_buffers = [
                    torch.empty(max_bytes, dtype=torch.uint8, device="cpu", pin_memory=self.pin_cpu_grads)
                    for _ in self.cpu_optimizers[:2]
                ]
        elif self.overlap_cpu_optimizer_d2h_h2d:
            self.cpu_optimizers = self.build_cpu_optimizer_list(
                self.cpu_optimizer_cls, self.cpu_param_groups
            )
        elif len(self.cpu_param_groups) > 0:
            self.cpu_optimizers = [self.cpu_optimizer_cls(self.cpu_param_groups)]

        if len(self.gpu_param_groups) > 0:
            self.gpu_optimizer = self.gpu_optimizer_cls(self.gpu_param_groups)
        else:
            self.gpu_optimizer = None

        previous_arenas = (
            getattr(self, "_cpu_state_arenas", {}) if self._dp_zero_layout is not None else {}
        )
        self._cpu_state_arenas = {}
        self._cpu_state_slices = {}
        if (self.contiguous_state or self._dp_zero_layout is not None) and self.cpu_optimizers:
            if self.gpu_optimizer is not None or not all(
                isinstance(opt, (torch.optim.AdamW, torch.optim.Adam))
                or type(opt).__name__ == "DeepSpeedCPUAdam"
                for opt in self.cpu_optimizers
            ):
                warnings.warn("Contiguous CPU state requires fully offloaded Adam.")
            else:
                if self._dp_zero_layout is None:
                    length = 0
                    for optimizer in self.cpu_optimizers:
                        for param in _param_generator(optimizer):
                            self._cpu_state_slices[param] = slice(length, length + param.numel())
                            length += param.numel()
                else:
                    lengths, slices = self._dp_zero_layout
                    length = sum(lengths)
                    self._cpu_state_slices = {
                        self.param_to_inner_param[param]: span for param, span in slices.items()
                    }
                self._cpu_state_arenas = previous_arenas or {
                    key: torch.zeros(
                        length, dtype=torch.float32, device="cpu", pin_memory=self.pin_cpu_params
                    )
                    for key in ("master_param", "exp_avg", "exp_avg_sq")
                }
                for param, span in self._cpu_state_slices.items():
                    view = self._cpu_state_arenas["master_param"][span].view(param.shape)
                    if not previous_arenas or self._dp_zero_layout is None:
                        view.copy_(param.detach())
                    param.data = view
                if self._dp_zero_layout is not None:
                    self._bind_contiguous_cpu_state()
                    if not previous_arenas:
                        self._sync_sub_optimizers_state_to_hdo()

        self.cpu_copy_map_grad: Dict[torch.Tensor, torch.Tensor] = defaultdict(torch.Tensor)
        self._d2h_stream = torch.cuda.current_stream()
        self._h2d_stream = torch.cuda.current_stream()
        if self.overlap_cpu_optimizer_d2h_h2d or self.grad_streaming:
            self._d2h_stream = torch.cuda.Stream()
            self._h2d_stream = torch.cuda.Stream()
        self._cpu_optimizer_map_data_event = dict()

        self._register_param_copy_back_gpu_hook()

    @staticmethod
    def _cpu_optimizer_step(optimizer, step):
        # DeepSpeed stores an integer, while torch Adam(W) requires a scalar
        # tensor even when a resumed job switches CPU optimizer implementations.
        if type(optimizer).__name__ == "DeepSpeedCPUAdam":
            return int(step)
        if isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
            return torch.as_tensor(step, dtype=torch.float32, device="cpu")
        return step.cpu() if isinstance(step, torch.Tensor) else step

    @torch.no_grad()
    def _bind_contiguous_cpu_state(self):
        if not self._cpu_state_arenas:
            return
        for optimizer in self.cpu_optimizers:
            for param in _param_generator(optimizer):
                state = (
                    optimizer.state[param] if self._dp_zero_layout is not None
                    else optimizer.state.get(param, {})
                )
                if self._dp_zero_layout is not None:
                    state["step"] = self._cpu_optimizer_step(optimizer, state.get("step", 0))
                for key in ("exp_avg", "exp_avg_sq"):
                    moment = state.get(key)
                    if moment is None and self._dp_zero_layout is None:
                        continue
                    view = self._cpu_state_arenas[key][self._cpu_state_slices[param]].view(param.shape)
                    if moment is not None and moment.data_ptr() != view.data_ptr():
                        view.copy_(moment)
                    state[key] = view

    def get_dp_zero_state_arenas(self):
        """Return the CPU DP-zero storage while the optimizer state still aliases it."""
        if self._dp_zero_layout is None or not self._cpu_state_arenas:
            return None
        for outer, span in self._dp_zero_layout[1].items():
            state = self.state.get(outer, {})
            for key, arena in self._cpu_state_arenas.items():
                tensor = state.get(key)
                if tensor is None or tensor.data_ptr() != arena[span].data_ptr():
                    return None
        return self._cpu_state_arenas

    @staticmethod
    def build_cpu_optimizer_list(cpu_optimizer_cls, cpu_param_groups):
        """Build several cpu optimizers to enable overlap. Currently we naively
        assign each parameter to an individual optimizer.

        Args:
            cpu_optimizer_cls (Type[torch.optim.Optimizer]): A torch optimizer class
            cpu_param_groups (List[Dict[str, Any]]): The CPU parameter groups
        """
        cpu_optimizers = []

        if len(cpu_param_groups) == 0:
            return cpu_optimizers

        for group in cpu_param_groups:
            group_defaults = group.copy()
            params = group_defaults.pop("params")
            if isinstance(params, torch.Tensor):
                params = [params]
            for param in params:
                _cpu_param_group = group_defaults.copy()
                _cpu_param_group["params"] = [param]
                cpu_optimizers.append(cpu_optimizer_cls([_cpu_param_group]))
        return cpu_optimizers

    def _get_sub_optimizer_param_groups(self, offload_fraction: float):
        params = []
        for group in self.param_groups:
            params.extend(group["params"])
        params_total_numel = sum([param.numel() for param in params])
        gpu_params_total_numel = sum([param.numel() for param in params if param.is_cuda])
        cpu_params_total_numel = params_total_numel - gpu_params_total_numel
        offload_threshold = gpu_params_total_numel * offload_fraction
        offload_params_numel = 0
        cpu_param_groups = []
        gpu_param_groups = []
        gpu_params_map_cpu_copy = {}
        cpu_copys_map_gpu_param = {}
        param_to_fp32_param = {}
        for group in self.param_groups:
            gpu_group = group.copy()
            cpu_group = group.copy()
            gpu_group["params"] = []
            cpu_group["params"] = []
            for param in group["params"]:
                orig_param = param
                cpu_copy = False
                promote_to_fp32 = self.param_update_in_fp32 and param.dtype != torch.float32
                proxy = getattr(param, "fp8_cpu_offload", None)
                if proxy is not None:
                    param = getattr(self, "param_to_fp32_param", {}).get(orig_param)
                    if param is None:
                        source = proxy.source_shard()
                        param = source.detach().to(device="cpu", dtype=torch.float32, copy=True)
                        clear_initializer = getattr(
                            proxy.model_param, "clear_high_precision_init_val", None
                        )
                        if clear_initializer is not None:
                            clear_initializer()
                    cpu_copy = True
                    promote_to_fp32 = True
                elif offload_params_numel < offload_threshold and param.is_cuda:
                    dtype = torch.float32 if promote_to_fp32 else param.dtype
                    param = param.detach().to(device="cpu", dtype=dtype)
                    offload_params_numel += param.numel()
                    cpu_copy = True
                elif promote_to_fp32:
                    param = param.detach().to(dtype=torch.float32, copy=True)

                if cpu_copy:
                    if self.pin_cpu_params:
                        param = param.pin_memory()
                    gpu_params_map_cpu_copy[orig_param] = param
                    cpu_copys_map_gpu_param[param] = orig_param
                if promote_to_fp32:
                    param_to_fp32_param[orig_param] = param

                if param.is_cuda:
                    gpu_group["params"].append(param)
                else:
                    cpu_group["params"].append(param)
            if len(gpu_group["params"]) != 0:
                gpu_param_groups.append(gpu_group)
            if len(cpu_group["params"]) != 0:
                cpu_param_groups.append(cpu_group)

        return (
            cpu_param_groups,
            gpu_param_groups,
            gpu_params_map_cpu_copy,
            cpu_copys_map_gpu_param,
            param_to_fp32_param,
        )

    def _sync_sub_optimizers_state_to_hdo(self):
        """
        Update HDO state attribute to sub-optimizers.
        """

        # optimizer.state:
        # {
        #    torch.nn.Parameter: {
        #        str: Any,
        #    },
        #    ...
        # }
        new_state = defaultdict(dict)
        for optimizer in self.sub_optimizers:
            for param in optimizer.state:
                orig_param = self.inner_param_to_orig_param[param]
                new_state[orig_param] = optimizer.state[param]
                if self.param_update_in_fp32:
                    new_state[orig_param]["master_param"] = param
        self.state = new_state

        # FusedAdam keeps its counter in GPU parameter groups, whereas Torch
        # AdamW keeps per-parameter counters in state. Mirror the counters into
        # every outer group, including groups owned only by the CPU, so that
        # checkpoints and ChainedOptimizer step alignment see one current value.
        param_to_group = {p: group for group in self.param_groups for p in group["params"]}
        updated_groups = set()
        if self.gpu_optimizer is not None:
            for group in self.gpu_optimizer.param_groups:
                # Torch Adam/AdamW advance per-parameter counters; their group
                # step is only the stale value copied from HDO before the update.
                # FusedAdam instead advances the group counter itself.
                step = next(
                    (
                        int(self.gpu_optimizer.state[param]["step"])
                        for param in group["params"]
                        if "step" in self.gpu_optimizer.state.get(param, {})
                    ),
                    group.get("step"),
                )
                if step is not None:
                    orig_param = self.inner_param_to_orig_param[group["params"][0]]
                    outer_group = param_to_group[orig_param]
                    outer_group["step"] = step
                    updated_groups.add(id(outer_group))
        for optimizer in self.cpu_optimizers:
            for param, state in optimizer.state.items():
                outer_group = param_to_group[self.inner_param_to_orig_param[param]]
                if "step" in state and id(outer_group) not in updated_groups:
                    outer_group["step"] = int(state["step"])
                    updated_groups.add(id(outer_group))

    def _sync_hdo_state_to_sub_optimizers(self):
        for optimizer in self.sub_optimizers:
            new_state = defaultdict(dict)
            for group in optimizer.param_groups:
                for param in group["params"]:
                    orig_param = self.inner_param_to_orig_param[param]
                    new_state[param] = self.state.setdefault(orig_param, {})
            optimizer.state = new_state
        self._update_fp32_params_by_new_state()
        self._move_new_state_to_right_device()
        self._bind_contiguous_cpu_state()
        if self._dp_zero_layout is not None and self._cpu_state_arenas:
            for param in self._dp_zero_layout[1]:
                self.state[param]["master_param"] = self.param_to_inner_param[param]

    def _sync_hdo_param_groups_to_sub_optimizers(self):
        """Sync HDO new param_groups attribute (e.g. lr, wd, etc.) to sub-optimizers."""
        param_in_param_group_index = {}
        for i, group in enumerate(self.param_groups):
            for p_id, param in enumerate(group["params"]):
                inner_param = self.param_to_inner_param[param]
                param_in_param_group_index[inner_param] = (i, p_id)

        for optimizer in self.sub_optimizers:
            new_param_groups = []
            for group in optimizer.param_groups:
                new_group = group.copy()
                # After sync-up the sub-optimizer last update, we need to sync-up the
                # HDO new param_groups attributes to the sub-optimizer.
                assert len(group["params"]) > 0, "param_groups should not be empty"
                group_id, _ = param_in_param_group_index[group["params"][0]]
                update_group_attrs = self.param_groups[group_id].copy()
                del update_group_attrs["params"]
                new_group.update(update_group_attrs)

                new_param_groups.append(new_group)
            optimizer.param_groups = new_param_groups

    def _move_new_state_to_right_device(self):
        for optimizer in self.sub_optimizers:
            for param, state in optimizer.state.items():
                for k, v in state.items():
                    orig_param = self.inner_param_to_orig_param.get(param, param)
                    if k == "step" and optimizer is not self.gpu_optimizer:
                        v = self._cpu_optimizer_step(optimizer, v)
                    elif not isinstance(v, torch.Tensor):
                        continue
                    # Both owners may use the same Torch optimizer class.
                    elif optimizer is not self.gpu_optimizer:
                        if k in ("exp_avg", "exp_avg_sq") and v.is_floating_point():
                            v = v.to(device="cpu", dtype=param.dtype)
                        else:
                            v = v.to("cpu")
                    else:
                        v = v.to(param.device)
                    self.state[orig_param][k] = state[k] = v

    def _update_fp32_params_by_new_state(self):
        if not self.param_update_in_fp32:
            return
        for param, v in self.state.items():
            # Refresh every owner from the restored master, including CPU copies
            # of native FP32 parameters and GPU-owned native FP32 parameters,
            # whose inner copy is the parameter itself. The result must not
            # depend on whether the model weights were loaded first.
            inner_param = self.param_to_inner_param[param]
            master_param = v.get("master_param")
            if master_param is not None and master_param is not inner_param:
                inner_param.data.copy_(master_param)

    @torch.no_grad()
    def update_fp32_param_by_new_param(self):
        """
        Refresh optimizer copies after loading new model parameters.

        Already-FP32 parameters can also have a separate CPU copy, even though
        they are absent from param_to_fp32_param. Leaving that copy stale would
        overwrite the loaded model parameter on the first optimizer step.
        """
        for param, inner_param in self.param_to_inner_param.items():
            if inner_param is not param and not hasattr(param, "fp8_cpu_offload"):
                inner_param.copy_(param)

    def _register_load_state_dict_hooks(self):
        def pre_load_state_dict_hook(self, state_dict):
            """
            Pre-load state dictionary hook to prevent loss of precision in
            mixed-precision training.

            When loading a state dictionary with `torch.load_state_dict`,
            optimizer states are reset and cast from `float32` to `bfloat16`/`float16`,
            potentially losing precision. This hook replaces parameters with
            their `float32` copies to mitigate this issue.

            Args:
                state_dict (dict): The state dictionary to be loaded.

            Returns:
                dict: The modified state dictionary with `float32` parameters.
            """
            if not self.param_update_in_fp32:
                return state_dict

            new_state = {}
            for param, v in self.state.items():
                param = self.param_to_fp32_param.get(param, param)
                new_state[param] = v
            self.state = new_state

            for group in self.param_groups:
                for i, param in enumerate(group["params"]):
                    group["params"][i] = self.param_to_fp32_param.get(param, param)

            return state_dict

        self.register_load_state_dict_pre_hook(pre_load_state_dict_hook)

        def post_load_state_dict_hook(self):
            # 1. Replace the temporarily replaced fp32 parameters back. Please
            # refer to the documentation in `pre_load_state_dict_hook`.
            if self.param_update_in_fp32:
                new_state = {}
                for param, v in self.state.items():
                    orig_param = self.fp32_param_to_orig_param.get(param, param)
                    new_state[orig_param] = v
                self.state = new_state

                for group in self.param_groups:
                    for i, param in enumerate(group["params"]):
                        group["params"][i] = self.fp32_param_to_orig_param.get(param, param)

            # 2. After loading state_dict, the parameters may change, and we need to
            # reinitialize the sub-optimizers to regenerate the new parameters and
            # cpu copy pairs.
            self._init_sub_optimizers()
            self._sync_hdo_param_groups_to_sub_optimizers()
            self._sync_hdo_state_to_sub_optimizers()

        self.register_load_state_dict_post_hook(post_load_state_dict_hook)

    def zero_grad(self, set_to_none: bool = True):
        """
        Zero or zero to none the gradients of all the parameters in the model.
        """
        super(HybridDeviceOptimizer, self).zero_grad(set_to_none)
        for group in self.param_groups:
            for param in group["params"]:
                if hasattr(param, "decoupled_grad"):
                    if set_to_none:
                        param.decoupled_grad = None
                    else:
                        param.decoupled_grad.zero_()

    def dummy_step(self):
        """
        The dummy step can be used to initialize the potential optimizer.state,
        which can solve the problem of checkpoint loading for an inplace operation
        such as loading a torch distributed checkpoint, for example.

        A legacy Torch-format resume calls it after the model weights have been
        loaded, so it must leave the parameters unchanged: the optimizer copies
        are first refreshed from the current parameters, because the step copies
        them back, and the step runs at a zero learning rate.
        """
        self.update_fp32_param_by_new_param()
        # Groups without an "lr" key keep the sub-optimizer default, as before.
        learning_rates = {}
        for index, group in enumerate(self.param_groups):
            if "lr" in group:
                learning_rates[index] = group["lr"]
                group["lr"] = 0.0
            for param in group["params"]:
                proxy = getattr(param, "fp8_cpu_offload", None)
                if proxy is None:
                    param.grad = torch.randn_like(param)
                else:
                    param.decoupled_grad = torch.zeros(
                        proxy.end - proxy.start, dtype=torch.float32, device=param.device
                    )
        try:
            self.step()
        finally:
            for index, learning_rate in learning_rates.items():
                self.param_groups[index]["lr"] = learning_rate
            self.zero_grad()

    @property
    def sub_optimizers(self):
        """
        Return the list of sub-optimizers.
        """
        if self.gpu_optimizer is not None:
            return self.cpu_optimizers + [self.gpu_optimizer]
        return self.cpu_optimizers
