# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host batch geometry. Never infer query counts from NPU tensor contents."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TreeShape:
    """Separate draft depth K, root-excluded storage B and published nodes S.

    Node 0 is the accepted root; token/parent/depth storage contains nodes
    1..B. S is a host shape supplied by the builder, never a device readback.
    The drafter's query width is model-owned: anchor/shift-label handling must
    not be inferred from the target verification capacity.
    """

    depth: int
    budget: int
    topk: int

    def __post_init__(self) -> None:
        if self.depth < 1 or self.budget < self.depth or self.topk < 1:
            raise ValueError("Tree dimensions require depth >= 1, budget >= depth and topk >= 1")

    @property
    def target_query_len(self) -> int:
        """Maximum target rows per request, including its accepted root."""
        return 1 + self.budget

    def validate_selected_nodes(self, count: int) -> int:
        """Validate the builder's host publication width against target capacity."""
        if not 0 <= count < self.target_query_len:
            raise ValueError(f"Selected tree nodes {count} exceed capacity {self.target_query_len - 1}")
        return count


@dataclass(frozen=True)
class TreeMixedBatch:
    starts: tuple[int, ...]
    drafts: tuple[int, ...]
    linear_lengths: tuple[int, ...]

    @property
    def mixed(self):
        return any(self.linear_lengths)

    @classmethod
    def from_batch(cls, batch, budget):
        n = batch.num_reqs
        starts = tuple(map(int, batch.query_start_loc_np[: n + 1]))
        drafts = tuple(map(int, batch.num_draft_tokens_per_req[:n]))
        if n <= 0 or len(starts) != n + 1 or len(drafts) != n or starts[0] != 0 or starts[-1] != batch.num_tokens:
            raise ValueError("Invalid tree batch extents")
        phases = getattr(batch, "is_prefilling_np", None)
        if phases is not None and len(phases) < n:
            raise ValueError("Missing tree request phases")
        linear_lengths = []
        for i, (start, end, count) in enumerate(zip(starts, starts[1:], drafts)):
            size = end - start
            prompt = phases is not None and phases[i]
            if size <= 0 or count < 0 or count > budget or (count and not prompt and size != count + 1):
                raise ValueError("Expected one root and a topological draft prefix")
            if prompt:
                # A prompt tail can include placeholder drafts. Never publish
                # them as real prompt history or follow a reused slot's parents.
                remaining = int(batch.prefill_len_np[i]) - int(batch.num_computed_prefill_tokens_np[i])
                if remaining <= 0:
                    raise ValueError("Empty prompt phase in tree verification")
                linear_lengths.append(min(size, remaining))
            else:
                linear_lengths.append(0 if count else size)
        return cls(starts, drafts, tuple(linear_lengths))
