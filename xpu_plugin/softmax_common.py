"""
Copyright (c) 2014 Baidu.com, Inc. All Rights Reserved
This module provides megatron-core-xpu plugin.
"""

import torch


def forward_cpu(input, scale, mask=None, *, causal=False):
    scores = input.float() if input.dtype in (torch.float16, torch.bfloat16) else input
    scores = scores * scale
    if mask is not None:
        scores = scores.masked_fill(mask, -torch.inf if causal else -10000.0)
    probabilities = torch.softmax(scores, dim=-1)
    if mask is not None and not causal:
        probabilities = probabilities.masked_fill(scores.amax(dim=-1, keepdim=True) == -10000.0, 0)
    return probabilities.to(input.dtype)


def backward(output_grads, softmax_results, scale):
    """Differentiate scaled softmax using the native caller's saved probabilities."""
    if softmax_results.dtype in (torch.float16, torch.bfloat16):
        output_grads = output_grads.float()
        probabilities = softmax_results.float()
    else:
        probabilities = softmax_results
    dot = (output_grads * probabilities).sum(dim=-1, keepdim=True)
    return (scale * probabilities * (output_grads - dot)).to(softmax_results.dtype)
