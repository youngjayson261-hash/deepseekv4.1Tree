# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Describe real cache planes, scratch lane geometry, and per-step tree binding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class LaneLayout:
    """Physical scratch geometry. No request or scheduler owns a tail page."""

    rows: int
    width: int

    def __post_init__(self):
        if not 1 <= self.width <= 64 or self.rows % self.stride:
            raise ValueError("Tree lanes must fit within one storage page")

    @property
    def stride(self):
        return max(16, 1 << (self.width - 1).bit_length())

    def pages(self, requests):
        return (requests * self.stride + self.rows - 1) // self.rows

    def address(self, request):
        return divmod(request * self.stride, self.rows)


@dataclass(frozen=True)
class A5PlaneScratch:
    req_pages: torch.Tensor
    req_lane_offsets: torch.Tensor
    req_pages_cpu: tuple[int, ...]
    req_lane_offsets_cpu: tuple[int, ...]
    lane_stride: int
    storage_block_size: int
    pages_used: int


def allocate_a5_scratch_plane(plan, cache, storage_block_size, scratch_base):
    import torch

    layout = LaneLayout(storage_block_size, plan["width"])
    count = plan["n_req"]
    key = (storage_block_size, scratch_base)
    allocs = plan.setdefault("allocations", {})
    if scratch_base + layout.pages(count) > cache.shape[0]:
        raise ValueError("Tree scratch would exceed the physical cache")
    if key not in allocs:
        offsets = tuple(layout.address(i) for i in range(count))
        pages = tuple(scratch_base + p for p, _ in offsets)
        lanes = tuple(lane for _, lane in offsets)
        rows = torch.arange(count, dtype=torch.int32, device=cache.device) * layout.stride
        allocs[key] = A5PlaneScratch(
            rows // layout.rows + scratch_base,
            rows % layout.rows,
            pages,
            lanes,
            layout.stride,
            storage_block_size,
            layout.pages(count),
        )
    return allocs[key]


def build_a5_verify_block_table(
    block_table: torch.Tensor,
    alloc: A5PlaneScratch,
    n_req: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build [n_req, W + 1] block table with history pages in 0..W-1 and scratch page at W."""
    import torch

    w = int(block_table.shape[1])
    if out is None:
        out = torch.empty((n_req, w + 1), dtype=torch.int32, device=block_table.device)
    out[:, :w].copy_(block_table[:n_req])
    out[:, w].copy_(alloc.req_pages)
    return out


def attach_tree_plan(plan, metadata):
    """Share one per-step tree plan across the target's metadata groups."""
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41Metadata

    for value in metadata.values():
        if isinstance(value, AscendDSAV41Metadata):
            value.tree_plan = plan


@dataclass(frozen=True)
class CachePlane:
    tensor: object
    table: object
    ratio: int
    rows: int
    scratch_base: int
    folded: bool = False

    def descriptor(self, req, page, lane, start):
        x, table = self.tensor, self.table
        if table.stride(1) != 1 or table.element_size() != 4 or not self.scratch_base <= page < x.shape[0]:
            raise ValueError("Invalid tree page or block table")
        size = x.element_size()
        row_bytes = x[0, 0].numel() * size
        if (
            not x[0, 0].is_contiguous()
            or x.shape[1] * (8 if self.folded else 1) != self.rows
            or x.stride(1) * size < row_bytes
        ):
            raise ValueError("Unsupported packed cache stride")
        # Point directly at this request: a sliced table can have trailing padding.
        return (
            x.data_ptr(),
            x.stride(1) * size,
            row_bytes,
            self.rows,
            table.data_ptr() + req * table.stride(0) * 4,
            table.shape[1],
            self.ratio,
            x.stride(0) * size,
            req,
            page,
            lane,
            start,
        )
