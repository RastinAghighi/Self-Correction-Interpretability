"""Compact sets of token positions (M1, D-145).

A :class:`PositionSet` is a canonical list of half-open ranges ``[start, end)`` of non-negative integers: sorted,
non-empty, non-overlapping and non-adjacent. Every set has exactly one canonical form, so equality, hashing and
serialization are deterministic, and an all-token capture of a 32,768-token trace is one range rather than 32,768
integers.

Positions are *logical* coordinates (full-sequence indices into ``prompt_token_ids + generated_token_ids``) unless
a field says otherwise. Physical batch, padded-tensor and KV-cache coordinates are never stored in a PositionSet.
"""

from __future__ import annotations

from typing import Iterable, Iterator

from pydantic import model_validator

from .base import ContractModel
from .common import NonNegStrictInt
from ..storage.ids import content_digest


class PositionSet(ContractModel):
    ranges: list[tuple[NonNegStrictInt, NonNegStrictInt]] = []

    @model_validator(mode="after")
    def _canonical(self) -> "PositionSet":
        previous_end = -1
        for start, end in self.ranges:
            if start >= end:
                raise ValueError(f"range [{start}, {end}) is empty or reversed")
            if start <= previous_end:
                raise ValueError("ranges must be sorted, disjoint and non-adjacent (canonical form); "
                                 "build sets with PositionSet.of(...) or PositionSet.span(...)")
            previous_end = end
        return self

    # -- construction ---------------------------------------------------------------------------------------------
    @classmethod
    def empty(cls) -> "PositionSet":
        return cls(ranges=[])

    @classmethod
    def span(cls, start: int, end: int) -> "PositionSet":
        """All positions ``start <= p < end`` (empty when ``end <= start``)."""
        return cls(ranges=[(start, end)] if end > start else [])

    @classmethod
    def of(cls, positions: Iterable[int]) -> "PositionSet":
        values = sorted(set(int(p) for p in positions))
        if any(p < 0 for p in values):
            raise ValueError("positions must be non-negative")
        return cls(ranges=_merge((p, p + 1) for p in values))

    @classmethod
    def from_ranges(cls, ranges: Iterable[tuple[int, int]]) -> "PositionSet":
        """Canonicalize arbitrary (possibly overlapping or adjacent) half-open ranges."""
        return cls(ranges=_merge(r for r in ranges if r[1] > r[0]))

    # -- queries --------------------------------------------------------------------------------------------------
    @property
    def count(self) -> int:
        return sum(end - start for start, end in self.ranges)

    @property
    def is_empty(self) -> bool:
        return not self.ranges

    @property
    def max(self) -> int:
        if not self.ranges:
            raise ValueError("empty position set has no maximum")
        return self.ranges[-1][1] - 1

    def __contains__(self, position: object) -> bool:
        if not isinstance(position, int):
            return False
        return any(start <= position < end for start, end in self.ranges)

    def iter_positions(self) -> Iterator[int]:
        # Not __iter__: pydantic models iterate over their fields.
        for start, end in self.ranges:
            yield from range(start, end)

    def positions(self) -> list[int]:
        return list(self.iter_positions())

    def digest(self) -> str:
        return content_digest({"ranges": [list(r) for r in self.ranges]})

    # -- algebra --------------------------------------------------------------------------------------------------
    def union(self, other: "PositionSet") -> "PositionSet":
        return PositionSet(ranges=_merge([*self.ranges, *other.ranges]))

    def intersection(self, other: "PositionSet") -> "PositionSet":
        out, i, j = [], 0, 0
        a, b = self.ranges, other.ranges
        while i < len(a) and j < len(b):
            start, end = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
            if start < end:
                out.append((start, end))
            if a[i][1] < b[j][1]:
                i += 1
            else:
                j += 1
        return PositionSet(ranges=_merge(out))

    def difference(self, other: "PositionSet") -> "PositionSet":
        out = []
        for start, end in self.ranges:
            cursor = start
            for o_start, o_end in other.ranges:
                if o_end <= cursor or o_start >= end:
                    continue
                if o_start > cursor:
                    out.append((cursor, o_start))
                cursor = max(cursor, o_end)
                if cursor >= end:
                    break
            if cursor < end:
                out.append((cursor, end))
        return PositionSet(ranges=_merge(out))

    def issubset(self, other: "PositionSet") -> bool:
        return self.difference(other).is_empty

    def isdisjoint(self, other: "PositionSet") -> bool:
        return self.intersection(other).is_empty


def _merge(ranges: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for start, end in sorted((int(s), int(e)) for s, e in ranges):
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return [(s, e) for s, e in out]
