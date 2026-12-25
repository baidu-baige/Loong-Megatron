# Copyright (c) 2026. All rights reserved.

"""Stable ECHO token selection by source quota, without per-expert CUDA nonzero."""

import torch
import triton
import triton.language as tl


@triton.jit
def _select_rows(routes, metadata, rows, num_tokens, stride_t, stride_e, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * 3
    expert = tl.load(metadata + idx)
    offset = tl.load(metadata + idx + 1)
    quota = tl.load(metadata + idx + 2)
    # One program owns a moved expert. Scan in token order so splitting the
    # result among replicas preserves both token order and probability gradients.
    count = 0
    for start in range(0, num_tokens, BLOCK):
        token = start + tl.arange(0, BLOCK)
        ptr = routes + token * stride_t + expert * stride_e
        hit = tl.load(ptr, mask=token < num_tokens, other=0).to(tl.int32)
        pos = count + tl.cumsum(hit, axis=0) - 1
        move = (hit != 0) & (pos < quota)
        tl.store(rows + offset + pos, token, mask=move)
        tl.store(ptr, 0, mask=move)
        count += tl.sum(hit, axis=0)


def select_rows(resident_routes, quotas):
    """Remove the first requested routes in-place and return one slice per expert."""
    sizes = list(quotas.values())
    rows = torch.empty(sum(sizes), device=resident_routes.device, dtype=torch.long)
    if rows.numel():
        metadata = []
        offset = 0
        for expert, quota in quotas.items():
            if quota:
                metadata.append((expert, offset, quota))
                offset += quota
        _select_rows[(len(metadata),)](
            resident_routes,
            torch.tensor(metadata, device=resident_routes.device, dtype=torch.int32),
            rows,
            resident_routes.shape[0],
            *resident_routes.stride(),
            BLOCK=512,
        )
    return dict(zip(quotas, rows.split(sizes)))
