# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Best-first topology builder; model adapters supply only edge scores and state."""

from heapq import heappop, heappush

import torch

from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeLayout
from vllm_ascend.worker.v2.spec_decode.tree.scoring import BestFirstTable, IndependentScorer


class TreeBuilder:
    """Shared best-first tree selection and workspace ownership.

    Device tensors contain all topology/scoring state. Depth, width and buffer
    capacities are host integers. One builder is serialized across rounds;
    prepare_for_capture freezes its backing storage before graph capture.
    Best-first ranks unpenalized paths globally, resolving ties by parent node
    ID and then child rank.
    """

    def __init__(
        self,
        budget,
        topk,
        scorer=None,
        *,
        depth_penalty=None,
        keep_origin_chain=False,
        builder_mode="best-first",
        max_depth=None,
    ):
        if budget < 1 or topk < 1:
            raise ValueError("Tree budget and topk must be positive")
        if builder_mode != "best-first":
            raise ValueError("tree_spec_decode.tree_builder_mode only supports 'best-first'")
        if depth_penalty not in (None, 0) or keep_origin_chain:
            raise ValueError("Best-first requires zero depth penalty and no forced origin chain")
        if budget > 63 or topk > 16:
            raise ValueError("Best-first requires budget <= 63 and topk <= 16")
        self.builder_mode = builder_mode
        self.max_depth = max_depth
        self._table = None
        self.budget, self.topk = budget, topk
        self.scorer = scorer if scorer is not None else IndependentScorer()
        self.depth_penalty = 0.0
        self.keep_origin_chain = False
        self.num_selected_nodes = 0
        self._scratch_reqs = self._scratch_vocab = self._scratch_spec = 0
        self._scratch_frozen = False

    def prepare_for_capture(
        self,
        num_reqs: int,
        vocab: int,
        spec_num: int,
        device: torch.device,
    ) -> None:
        """Reserve topology and scoring buffers before capturing any graphs.

        The caller supplies the maximum batch size and the model's fixed
        vocabulary, depth and device. Subsequent builds must stay within these
        bounds. Freezing after preparation keeps captured addresses stable.
        This method prepares resources; it does not enable graph execution.
        """
        self._ensure_scratch(num_reqs, vocab, spec_num, device)
        self._scratch_frozen = True

    def _frontier_width(self, vocab: int) -> int:
        return min(self.topk, vocab, self.budget)

    def workspace_tensors(self):
        """Expose owned storage for graph accounting, without device reads."""
        if self._table is not None:
            return self._table.workspace_tensors() + self.scorer.workspace_tensors()
        return self.scorer.workspace_tensors()

    def _ensure_scratch(
        self,
        num_reqs: int,
        vocab: int,
        spec_num: int,
        device: torch.device,
    ) -> None:
        depth = spec_num if self.max_depth is None else self.max_depth
        if type(depth) is not int or not 1 <= depth <= min(spec_num, self.budget):
            raise ValueError("Best-first max_depth must fit both the draft depth and the budget")
        width = self._frontier_width(vocab)
        table = self._table
        if (
            table is None
            or num_reqs > table.ids.shape[0]
            or table.ids.device != device
            or table.width != width
            or len(table.capacities) != depth
            or vocab > self._scratch_vocab
            or spec_num > self._scratch_spec
        ):
            if self._scratch_frozen:
                raise ValueError("Tree build exceeds its captured workspace capacity")
            self._scratch_reqs = max(num_reqs, self._scratch_reqs)
            self._scratch_vocab, self._scratch_spec = vocab, spec_num
            self._table = BestFirstTable.allocate(self._scratch_reqs, self.budget, width, depth, device)
            self.scorer.reserve(self._scratch_reqs, self.budget + 1, device)

    def _build_best_first(self, logits, out, roots, hidden, candidate_ids):
        r = logits.shape[0]
        if out.tokens.shape != (r, self.budget):
            raise ValueError("Best-first output must have shape [requests, budget]")
        table = self._table
        # Publication needs a host upper bound. The exact count, including
        # exhaustion on masked rows, lives in out.num_nodes on device.
        self.num_selected_nodes = min(self.budget, sum(table.capacities))
        if not r:
            return out
        table.populate(self.scorer, logits, roots, hidden, candidate_ids)
        if logits.device.type == "npu":
            from vllm_ascend.ops.triton.spec_decode.tree.mega_tree import (
                build_tree_from_sorted_child_scores,
                finalize_selected_tree_layout_triton,
            )

            build_tree_from_sorted_child_scores(
                table.ids[:r], table.values[:r], table.slots[:r], out, child_counts=table.child_counts[:r]
            )
            finalize_selected_tree_layout_triton(out)
            return out
        return _select_best_first_cpu(table, out)

    def build(
        self,
        draft_logits,
        out: TreeLayout,
        *,
        root_token_ids,
        draft_hidden=None,
        draft_candidate_ids=None,
    ):
        r, depth, vocab = draft_logits.shape
        self._ensure_scratch(r, vocab, depth, draft_logits.device)
        return self._build_best_first(draft_logits, out, root_token_ids, draft_hidden, draft_candidate_ids)


def _select_best_first_cpu(table, out):
    """CPU reference using the FP32 paths computed during transition packing."""
    if table.ids.device.type != "cpu":
        raise ValueError("Best-first requires an NPU or CPU tensors")
    out.tokens.fill_(-1)
    out.parents.fill_(-1)
    out.depths.zero_()
    out.first_child.fill_(-1)
    out.next_sibling.fill_(-1)
    out.visibility.zero_()
    rows, budget = out.tokens.shape
    for r in range(rows):
        pending = []
        node, depth, slot = 0, 0, 0
        while node < budget:
            if depth < len(table.capacities):
                for rank in range(int(table.child_counts[r, depth, slot])):
                    child = int(table.slots[r, depth, slot, rank])
                    score = float(table.paths[r, depth, child])
                    heappush(pending, (-score, node, rank, depth, child))
            if not pending:
                break
            _, parent, _, level, slot = heappop(pending)
            depth = level + 1
            out.tokens[r, node] = table.ids[r, level, slot]
            out.parents[r, node] = parent
            out.depths[r, node] = depth
            if parent:
                out.visibility[r, node].copy_(out.visibility[r, parent - 1])
            out.visibility[r, node, node] = True
            node += 1
            out.next_sibling[r, node] = out.first_child[r, parent]
            out.first_child[r, parent] = node
        out.num_nodes[r] = node
    return out
