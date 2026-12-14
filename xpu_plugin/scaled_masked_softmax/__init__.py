"""
Copyright (c) 2014 Baidu.com, Inc. All Rights Reserved
This module provides megatron-core-xpu plugin.
"""

from .scaled_masked_softmax import backward, forward, get_batch_per_block

__all__ = ["forward", "backward", "get_batch_per_block"]
