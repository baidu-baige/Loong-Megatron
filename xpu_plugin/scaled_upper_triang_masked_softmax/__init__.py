"""
Copyright (c) 2014 Baidu.com, Inc. All Rights Reserved
This module provides megatron-core-xpu plugin.
"""

from .scaled_upper_triang_masked_softmax import backward, forward

__all__ = ["forward", "backward"]
