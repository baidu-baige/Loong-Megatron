"""
Copyright (c) 2014 Baidu.com, Inc. All Rights Reserved
This module provides megatron-core-xpu plugin.
"""

import torch

from ..softmax_common import backward, forward_cpu


def forward(input, scale):
    """Run XMLIR causal softmax, or the real CPU component implementation."""
    if input.device.type == "cpu":
        mask = torch.ones(input.shape[-2:], dtype=torch.bool, device=input.device).triu(1)
        return forward_cpu(input, scale, mask, causal=True)

    from torch_xmlir.nn import scaled_upper_triang_masked_softmax

    return scaled_upper_triang_masked_softmax.ScaledUpperTriangMaskedSoftmaxFunction.apply(
        input, scale
    )
