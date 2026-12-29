# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Accept only the most recent ring-sized suffix of each request."""

from vllm.triton_utils import tl, triton


@triton.jit
def commit_ring_rows(
    Ring, Projected, Blocks, Qsl, Prefix, Counts, Active, Winners, Depths, Ancestors, LinearLengths,
    PAGE: tl.constexpr, ROWS: tl.constexpr, WIDTH: tl.constexpr, MAX_Q: tl.constexpr,
):
    req = tl.program_id(0)
    back = tl.program_id(1)
    block = tl.load(Blocks + req).to(tl.int64)
    if block <= 0:
        return
    root = tl.load(Qsl + req)
    tree = tl.load(Counts + req) > 0
    winner = tl.load(Winners + req)
    if tree:
        if tl.load(Active + req) == 0:
            return
        length = tl.load(Depths + winner).to(tl.int32) + 1
    else:
        length = tl.load(LinearLengths + req)
    depth = length - back - 1
    if depth >= 0:
        row = root + depth
        if tree:
            row = tl.load(Ancestors + winner * MAX_Q + depth).to(tl.int32)
        pos = tl.load(Prefix + req) + depth
        col = tl.arange(0, WIDTH)
        data = tl.load(Projected + row.to(tl.int64) * WIDTH + col)
        tl.store(Ring + block * PAGE + (pos % ROWS) * WIDTH + col, data)
