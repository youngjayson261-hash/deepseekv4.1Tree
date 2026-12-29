# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gather only accepted hidden rows into the drafter context."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.states import RequestState

    from vllm_ascend.worker.v2.spec_decode.tree.speculator import AscendTreeSpeculator


class TreeDraftTokensHandler(DraftTokensHandler):
    """Reuse upstream publication and its single structured-output copy.

    Request-state tokens remain on device. The builder's selected-node count
    is uniform across requests and comes from host shapes, including during
    graph capture; it never reads the device ``tree.num_nodes`` buffer.
    """

    def __init__(
        self,
        device: torch.device,
        req_states: RequestState,
        speculator: AscendTreeSpeculator,
    ) -> None:
        super().__init__(device)
        self.req_states = req_states
        self.speculator = speculator

    def set_draft_tokens(self, input_batch: InputBatch, draft_tokens: torch.Tensor) -> None:
        # MRV2 pads the request-state tail with -1 on a shortened step.
        # Only a full-depth proposal may expand back to the tree budget.
        shape = self.speculator.tree_shape
        width = draft_tokens.shape[1]
        if width:
            nodes = shape.validate_selected_nodes(self.speculator.tree_builder.num_selected_nodes)
            if width < shape.depth:
                draft_tokens = draft_tokens[:, : min(width, nodes)]
            else:
                draft_tokens = self.req_states.draft_tokens[input_batch.idx_mapping, :nodes]
        super().set_draft_tokens(input_batch, draft_tokens)


def unique_context(hidden, aux):
    # Aux layers can expose aliases of the last hidden state.
    return list({x.data_ptr(): x for x in (hidden, *(aux or ())) if x is not None}.values())


def compact_tree_query_torch_(values, positions, path, starts, active, owner, local, rows):
    if not rows.numel() or not path.numel():
        return
    i = owner.clamp(0, path.size(0) - 1)
    b, end = starts[i], starts[i + 1]
    node = path[i, (local - 1).clamp(0, path.size(1) - 1)]
    move = (owner == i) & active[i] & (local > 0) & (local <= path.size(1))
    move &= (node >= 0) & (node < end - b) & (rows == b + local) & (rows < end)
    base = torch.where(move, b, rows)
    src = base + torch.where(move, node, 0)
    for x in values:
        x.copy_(x.index_select(0, src))
    positions.copy_(positions.index_select(0, base) + torch.where(move, local, 0))


def compact_context(batch, hidden, aux, *, workspace=None, stats=None):
    del workspace
    acceptance = getattr(batch, "tree_acceptance", None)
    if acceptance is None:
        return
    values = unique_context(hidden, aux)
    target = getattr(batch, "tree_graph", None)
    if target is not None:
        try:
            replayed = target.query.replay(values, batch.positions)
        except RuntimeError:
            if stats is not None:
                stats.record_lookup("query", hit=False)
            raise
        if stats is not None:
            stats.record_lookup("query", hit=replayed)
            if replayed:
                stats.record_replay("query")
            else:
                stats.record_fallback("query")
        if replayed:
            return
    # A successful graph replay already consumed the post-commit mask.
    path = acceptance.path_node_ids
    active = acceptance.active & (batch.tree_layout.num_nodes > 0)
    starts = batch.query_start_loc[: batch.num_reqs + 1]
    plan = batch.tree_plan
    n = batch.num_tokens
    rows = torch.arange(n, device=path.device)
    compact_tree_query_torch_(
        [x[:n] for x in values],
        batch.positions[:n],
        path,
        starts,
        active,
        plan["req_ids"],
        plan["local"],
        rows,
    )
