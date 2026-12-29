# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-only ancestor addressing for a flat tree node pool."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["N"])
def _ancestor_rows_kernel(
    Parents,
    Depths,
    Counts,
    Req,
    Qsl,
    Ancestors,
    Visible,
    NodeDepth,
    Hidden,
    Parent,
    PWIDTH: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    N,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    index = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    valid = index < N
    node = tl.where(valid, index, 0)
    req = tl.load(Req + node).to(tl.int32)
    root = tl.load(Qsl + req).to(tl.int32)
    end = tl.load(Qsl + req + 1).to(tl.int32)
    local = node - root
    if PWIDTH > 0:
        count = tl.minimum(tl.load(Counts + req), end - root - 1)
    else:
        count = tl.zeros((ROWS,), dtype=tl.int32)
    live = (local > 0) & (local <= count)
    if PWIDTH > 0:
        base = req * PWIDTH
        slot = tl.minimum(tl.maximum(local - 1, 0), PWIDTH - 1)
        depth = tl.load(Depths + base + slot)
        depth = tl.where(live, tl.minimum(tl.minimum(tl.maximum(depth, 1), MAX_DEPTH), local), 0).to(tl.int32)
        p = tl.load(Parents + base + slot)
        parent = tl.where(live, tl.minimum(tl.maximum(p, 0), tl.maximum(local - 1, 0)), 0).to(tl.int32)
    else:
        depth = tl.zeros((ROWS,), dtype=tl.int32)
        parent = tl.zeros((ROWS,), dtype=tl.int32)
    tl.store(NodeDepth + node, depth, valid)
    tl.store(Hidden + node, tl.where(live, node, root), valid)
    tl.store(Parent + node, root + parent, valid)

    # Seed the diagonal and reuse the already loaded parent for the
    # next column. Only intermediate hops need further parent gathers.
    cols = tl.arange(0, BLOCK)
    diagonal = (cols[None, :] == depth[:, None]) & (depth[:, None] > 0)
    ancestors = tl.where(diagonal, node[:, None], root[:, None])
    cursor = parent
    if PWIDTH > 0:
        for offset in range(1, MAX_DEPTH):
            column = depth - offset
            match = (cols[None, :] == column[:, None]) & (column[:, None] > 0)
            ancestors = tl.where(match, (root + cursor)[:, None], ancestors)
            if offset + 1 < MAX_DEPTH:
                slot = tl.minimum(tl.maximum(cursor - 1, 0), PWIDTH - 1)
                p = tl.load(Parents + base + slot)
                cursor = tl.minimum(tl.maximum(p, 0), tl.maximum(cursor - 1, 0)).to(tl.int32)

    dst = node[:, None] * (MAX_DEPTH + 1) + tl.where(cols <= MAX_DEPTH, cols, 0)[None, :]
    mask = valid[:, None] & (cols[None, :] <= MAX_DEPTH)
    tl.store(Ancestors + dst, ancestors, mask)
    tl.store(Visible + dst, cols[None, :] <= depth[:, None], mask)


def build_ancestors(parents, depths, counts, req_ids, qsl, max_depth):
    """Return device ancestor IDs and validity; host supplies only capacities.

    Each row contains the root followed by its ancestors through the node.
    Padding uses a safe root address and a false visibility bit.
    """
    n = req_ids.numel()
    ancestors = torch.empty((n, max_depth + 1), dtype=torch.long, device=parents.device)
    visible = torch.empty_like(ancestors, dtype=torch.bool)
    node_depth = torch.empty((n,), dtype=torch.long, device=parents.device)
    hidden = torch.empty_like(node_depth)
    parent = torch.empty_like(node_depth)
    if n:
        rows = 8
        _ancestor_rows_kernel[(triton.cdiv(n, rows),)](
            parents,
            depths,
            counts,
            req_ids,
            qsl,
            ancestors,
            visible,
            node_depth,
            hidden,
            parent,
            parents.shape[1],
            max_depth,
            n,
            triton.next_power_of_2(max_depth + 1),
            ROWS=rows,
        )
    return ancestors, visible, node_depth, hidden, parent
