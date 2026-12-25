"""
Copyright (c) 2014 Baidu.com, Inc. All Rights Reserved
This module provides megatron-core-xpu plugin.
"""

from ..softmax_common import backward, forward_cpu


def forward(input, scale):
    """Run XMLIR scaled softmax, or the real CPU component implementation."""
    if input.device.type == "cpu":
        return forward_cpu(input, scale)

    from torch_xmlir.nn import scaled_softmax

    return scaled_softmax.ScaledSoftmaxFunction.apply(input, scale)
