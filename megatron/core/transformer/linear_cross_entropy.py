# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from typing import Optional

import torch
from torch import Tensor

from megatron.core import tensor_parallel
from megatron.core.fusions.fused_linear_cross_entropy import linear_cross_entropy


def compute_linear_cross_entropy(
    hidden: Tensor,
    weight: Tensor,
    labels: Tensor,
    tp_group: Optional[torch.distributed.ProcessGroup],
    sequence_parallel: bool,
    reduction: str = "none",
    ignore_index: int = -100,
    return_argmax: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Keep labels and token losses batch-major across the sequence-major LCE boundary."""
    labels_sb = labels.transpose(0, 1).contiguous()
    result = linear_cross_entropy(
        hidden.contiguous(),
        weight,
        labels_sb,
        tp_group=tp_group,
        sequence_parallel=sequence_parallel,
        reduction=reduction,
        ignore_index=ignore_index,
        return_argmax=return_argmax,
    )
    if return_argmax:
        loss, predictions = result
    else:
        loss = result
    if reduction == "none":
        loss = loss.view_as(labels_sb).transpose(0, 1).contiguous()
    if return_argmax:
        return loss, predictions.view_as(labels_sb)
    return loss


class LinearCrossEntropyModule(tensor_parallel.ColumnParallelLinear):
    """Run the fused head through Module.__call__ so output-layer hooks still run."""

    def forward(
        self,
        input_: Tensor,
        weight: Optional[Tensor] = None,
        runtime_gather_output: Optional[bool] = None,
        inference_tp_ag_barrier: bool = False,
        *,
        labels: Optional[Tensor] = None,
        return_argmax: bool = False,
    ) -> Tensor | tuple[Tensor, Optional[Tensor]]:
        """Use the normal projection for logits and the fused projection for labels."""
        if labels is None:
            return super().forward(input_, weight, runtime_gather_output, inference_tp_ag_barrier)
        return compute_linear_cross_entropy(
            input_,
            self.weight if weight is None else weight,
            labels,
            self.tp_group,
            self.sequence_parallel,
            return_argmax=return_argmax,
        )
