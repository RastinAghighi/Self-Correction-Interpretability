"""Human calibration rounds (Stage 5C, D-122).

A :class:`CalibrationRound` records one round on one rubric version: the shared items, the independent submissions
(by id), agreement measured on them, disagreement counts by category, participant feedback and rubric change
proposals. A rubric change creates a *new* rubric version, and the proposal records which version it produced.
Rounds never edit submissions.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import Field, JsonValue, field_validator, model_validator

from .base import ContractModel, Record, register_record
from .common import NonNegStrictInt, RecordProvenance, Sha256Hex


class ParticipantFeedback(ContractModel):
    participant_id: str = Field(pattern=r"^[A-Za-z0-9_.:-]{1,64}$")
    item_id: Optional[str] = None
    category: Literal["unclear_definition", "missing_case", "conflicting_rules", "interface", "example_request",
                      "workload", "other"]
    text: str = Field(min_length=1)


class RubricChangeProposal(ContractModel):
    proposal_id: str = Field(pattern=r"^rc[0-9]+$")
    description: str = Field(min_length=1)
    motivated_by: list[str] = Field(min_length=1)      # disagreement categories, adjudication ids, feedback refs
    decision: Literal["pending", "accepted", "rejected"]
    resulting_version: Optional[str] = None

    @model_validator(mode="after")
    def _check(self) -> "RubricChangeProposal":
        if (self.decision == "accepted") != (self.resulting_version is not None):
            raise ValueError("an accepted proposal names the new rubric version it produced (and only then)")
        return self


@register_record
class CalibrationRound(Record):
    schema_name: Literal["calibration_round"] = "calibration_round"
    schema_version: Literal[1] = 1

    round_id: str = Field(pattern=r"^cal_[0-9a-f]{24}$")
    round_index: NonNegStrictInt
    rubric_version: str = Field(min_length=1)
    rubric_sha256: Sha256Hex
    plan_id: str = Field(min_length=1)
    item_ids: list[str] = Field(min_length=1)
    submission_ids: list[str] = []
    agreement: dict[str, JsonValue] = {}
    disagreement_counts: dict[str, NonNegStrictInt] = {}
    feedback: list[ParticipantFeedback] = []
    rubric_change_proposals: list[RubricChangeProposal] = []
    status: Literal["open", "closed"]
    closed_at: Optional[datetime] = None
    provenance: RecordProvenance

    @field_validator("closed_at")
    @classmethod
    def _ts(cls, v: Optional[datetime]) -> Optional[datetime]:
        if v is not None and (v.tzinfo is None or v.utcoffset() is None):
            raise ValueError("timestamps must be timezone-aware")
        return v

    @model_validator(mode="after")
    def _check(self) -> "CalibrationRound":
        if (self.status == "closed") != (self.closed_at is not None):
            raise ValueError("closed_at is set exactly for closed rounds")
        if self.status == "closed" and (not self.submission_ids or not self.agreement):
            raise ValueError("a closed round records its submissions and measured agreement")
        if any(p.resulting_version == self.rubric_version for p in self.rubric_change_proposals):
            raise ValueError("an accepted change must produce a new rubric version, not edit the current one")
        return self
