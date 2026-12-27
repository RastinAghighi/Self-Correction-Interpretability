"""Prospective activation-position selections of one accepted trace (M6-D3; D-248, D-260).

An :class:`AnchorSetRecord` is event-independent: it depends only on the original ids, the detector (or interval)
identity and the processed-token accounting - never on annotated events, labels or outcomes. Anchors are
generated-only coordinates ``p`` (the activation that processed generated token ``p``); the full-sequence coordinate
of the same activation is ``prompt_token_count + p``. Emitted-but-unprocessed positions are listed separately and
are never anchors (D-146).
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field, JsonValue, model_validator

from ..storage.ids import artifact_id
from .base import ContractModel, Record, register_record
from .common import NonNegStrictInt, Sha256Hex
from .positions import PositionSet


class SelectorRef(ContractModel):
    kind: Literal["causal_boundary", "fixed_interval", "every_token"]
    selector_id: str = Field(min_length=1)
    selector_version: str = Field(min_length=1)
    params: dict[str, JsonValue] = {}


def anchor_set_id(trace_id: str, trace_sha256: str, selector: SelectorRef) -> str:
    return artifact_id("anchor_set", {"trace": trace_id, "trace_sha256": trace_sha256,
                                      "selector": selector.model_dump(mode="json")})


@register_record
class AnchorSetRecord(Record):
    schema_name: Literal["anchor_set"] = "anchor_set"
    schema_version: Literal[1] = 1

    anchor_set_id: str = Field(pattern=r"^anchset_[0-9a-f]{24}$")
    trace_id: str = Field(pattern=r"^rtrace_[0-9a-f]{24}$")
    trace_sha256: Sha256Hex
    selector: SelectorRef
    status: Literal["verified", "alignment_unverified", "processed_tokens_unknown"]
    detail: str = ""
    anchors: PositionSet                                  # generated-only coordinates
    prompt_token_count: NonNegStrictInt
    generated_token_count: NonNegStrictInt
    processed_generated_tokens: Optional[NonNegStrictInt] = None
    excluded_emitted_unprocessed: PositionSet
    details: dict[str, JsonValue] = {}
    workload: dict[str, JsonValue] = {}
    measured_seconds: Optional[float] = None              # measured detector time (informational, not identity)

    @model_validator(mode="after")
    def _check(self) -> "AnchorSetRecord":
        if self.anchor_set_id != anchor_set_id(self.trace_id, self.trace_sha256, self.selector):
            raise ValueError("anchor_set_id is derived from the trace, its digest and the selector")
        if self.status != "verified" and not self.anchors.is_empty:
            raise ValueError("only a verified selection has anchors (abstain otherwise)")
        if not self.anchors.is_empty:
            if self.processed_generated_tokens is None or self.anchors.max >= self.processed_generated_tokens:
                raise ValueError("anchors need an original activation: p < processed_generated_tokens (D-146)")
        if not self.anchors.isdisjoint(self.excluded_emitted_unprocessed):
            raise ValueError("an emitted-but-unprocessed position is never an anchor")
        return self
