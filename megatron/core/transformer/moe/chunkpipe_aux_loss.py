# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Deferred evaluation of a ChunkPipe group's native auxiliary loss."""

from typing import Callable

import torch


class DeferredChunkpipeAuxLoss(torch.autograd.Function):
    """Connect retained scores to loss math that needs later chunks' counts."""

    @staticmethod
    def forward(
        ctx, score_sum: torch.Tensor, evaluate: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        ctx.save_for_backward(score_sum)
        ctx.evaluate = evaluate
        return score_sum.new_zeros(())

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):
        (score_sum,) = ctx.saved_tensors
        with torch.enable_grad():
            score_sum = score_sum.detach().requires_grad_()
            loss = ctx.evaluate(score_sum)
            (grad_scores,) = torch.autograd.grad(loss, score_sum, grad_loss)
        return grad_scores, None
