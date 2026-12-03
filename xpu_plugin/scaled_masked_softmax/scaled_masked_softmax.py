"""
Copyright (c) 2014 Baidu.com, Inc. All Rights Reserved
This module provides megatron-core-xpu plugin.
"""

from ..softmax_common import backward, forward_cpu


def forward(input, mask, scale):
    """Run XMLIR masked softmax, or the real CPU component implementation."""
    if input.device.type == "cpu":
        return forward_cpu(input, scale, mask)

    from torch_xmlir.nn import softmax_with_mask

    return softmax_with_mask.SoftmaxWithMaskFunction.apply(input, mask, scale)


def get_batch_per_block(sq, sk, b, np):
    """Return the native extension's host-only softmax launch geometry."""
    next_power_of_two = 1 << (sk - 1).bit_length()
    warp_size = min(next_power_of_two, 32)
    batches_per_warp = 2 if next_power_of_two <= 128 else 1
    return (128 // warp_size) * batches_per_warp
