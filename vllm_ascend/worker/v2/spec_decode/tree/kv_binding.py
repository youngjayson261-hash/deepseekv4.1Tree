# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Describe a real cache plane including its offset and physical strides."""

from dataclasses import dataclass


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
