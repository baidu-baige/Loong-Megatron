# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# Default copy/pop launch sizes for non-Rubin GPUs: elements each program copies
# per inner-loop iteration, and the maximum number of programs per launch.
GLOBAL_BLOCK_SIZE = 1024
GLOBAL_MAX_BLOCKS = 2048
