"""Candidate probe labels (P1-P5, D-074/D-098) derived deterministically from a validated :class:`TraceAnnotation`.

A :class:`ProbeLabelSet` holds, for one annotated trace, the trace-level population assignment (collection quotas)
and per-anchor candidate labels (event-level probe training).

Causal convention (D-099, corrected Stage 5A patch): a candidate names the **activation position** ``p``
(``activation_token``, generated coordinates; full-sequence ``prompt_len + p``). The activation at ``p`` has
processed tokens ``0..p`` *including* ``p``. A prospective positive therefore requires the earliest plausible onset
of every target to lie strictly after ``p`` and inside the horizon: ``p < target_onset_token <= p + h``. These
invariants are checked here, not only in the derivation code.

``window_status`` distinguishes a fully observed horizon, a horizon closed by natural termination, and artificial
truncation before the horizon (``censored``, never negative).
"""

from __future__ import annotations

from typing import Annotated, Literal, Optional, Union

from pydantic import Field, JsonValue, StringConstraints, model_validator

from .base import ContractModel, Record, register_record
from .common import AnnotationId, NonNegStrictInt, PosStrictInt, ProblemId, RecordProvenance, Sha256Hex, TraceId

ProbeTask = Literal["P1", "P2", "P3", "P4", "P5"]
PROSPECTIVE_TASKS = frozenset({"P1", "P3", "P4", "P5"})
LabelState = Literal["positive", "negative", "ineligible", "uncertain", "censored", "unresolved"]
WindowStatus = Literal["fully_observed", "closed_by_natural_termination", "truncated_before_horizon"]
QuotaClass = Literal[
    "successful_correction", "error_without_correction", "directly_correct", "unsuccessful_correction",
    "harmful_revision_auxiliary", "uncertain", "censored", "excluded", "not_derivable",
]
ErrorResolution = Literal[
    "repaired_direct", "repaired_alternative", "partially_repaired", "failed_repair", "unresolved", "censored",
    "uncertain",
]


class TracePopulation(ContractModel):
    quota_class: QuotaClass
    positive_subtypes: list[Literal["direct_repair", "alternative_recovery"]] = []
    auxiliary: list[Literal["harmful_revision"]] = []
    error_resolution: dict[str, ErrorResolution] = {}   # per committed error event id
    policy_id: str = Field(min_length=1)
    reasons: list[str] = []

    @model_validator(mode="after")
    def _check(self) -> "TracePopulation":
        if (self.quota_class == "successful_correction") != bool(self.positive_subtypes):
            raise ValueError("positive subtypes are given exactly for successful_correction traces")
        if self.quota_class == "harmful_revision_auxiliary" and "harmful_revision" not in self.auxiliary:
            raise ValueError("the harmful-revision population needs the harmful_revision auxiliary flag")
        return self


class ProbeLabelCandidate(ContractModel):
    task: ProbeTask
    analysis: Literal["prospective", "concurrent"]
    activation_token: NonNegStrictInt              # activation at p has processed generated tokens 0..p
    full_activation_token: NonNegStrictInt
    state: LabelState
    reason: str = ""
    horizon_tokens: Optional[PosStrictInt] = None
    window_status: Optional[WindowStatus] = None
    target_event_ids: list[str] = []
    target_onset_token: Optional[NonNegStrictInt] = None   # earliest plausible onset of the named targets
    subtype: dict[str, JsonValue] = {}

    @model_validator(mode="after")
    def _check(self) -> "ProbeLabelCandidate":
        prospective = self.task in PROSPECTIVE_TASKS
        if (self.analysis == "prospective") != prospective:
            raise ValueError(f"{self.task} is {'prospective' if prospective else 'concurrent'}")
        if prospective != (self.horizon_tokens is not None):
            raise ValueError("prospective candidates (only) carry an explicit horizon")
        if prospective != (self.window_status is not None):
            raise ValueError("prospective candidates (only) carry a window_status")
        if self.state == "positive" and not self.target_event_ids:
            raise ValueError("positive candidates name their target event(s)")
        p = self.activation_token
        if self.state == "positive" and prospective:
            if self.target_onset_token is None or self.target_onset_token <= p:
                raise ValueError("leakage: a prospective target must begin strictly after the activation position")
            if self.target_onset_token > p + self.horizon_tokens:  # type: ignore[operator]
                raise ValueError("a prospective target must begin inside the horizon")
        if self.state == "negative" and prospective and self.window_status == "truncated_before_horizon":
            raise ValueError("a horizon truncated before its end cannot yield a negative (censor it)")
        if self.state == "censored" and self.window_status != "truncated_before_horizon":
            raise ValueError("censoring applies only to horizons truncated before their end")
        if self.state in ("negative", "censored", "unresolved") and self.target_onset_token is not None:
            raise ValueError(f"{self.state} candidates do not reference a target onset")
        if self.state in ("ineligible", "uncertain", "censored", "unresolved") and not self.reason:
            raise ValueError(f"{self.state} candidates need a reason")
        return self


@register_record
class ProbeLabelSet(Record):
    """Schema v1 (unreleased; corrected in place during Stage 5A before any record was persisted)."""

    schema_name: Literal["probe_label_set"] = "probe_label_set"
    schema_version: Literal[1] = 1

    label_set_id: str = Field(pattern=r"^plset_[0-9a-f]{24}$")
    annotation_id: AnnotationId
    trace_id: Union[TraceId, Annotated[str, StringConstraints(pattern=r"^rtrace_[0-9a-f]{24}$")]]
    problem_id: Optional[ProblemId] = None          # M6: revised ReasoningTrace label sets carry none (D-259)
    group_id: str = Field(min_length=1)
    dataset_split: Optional[str] = None
    experiment_id: Optional[str] = None
    derivation_version: str = Field(min_length=1)
    config_digest: Sha256Hex
    derivation_status: Literal["derived", "not_derivable", "unresolved_alignment"]
    status_reason: Optional[str] = None
    requires_review: bool
    generated_token_count: NonNegStrictInt
    prompt_token_count: PosStrictInt
    population: TracePopulation
    candidates: list[ProbeLabelCandidate] = []
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "ProbeLabelSet":
        if self.trace_id.startswith("rtrace_") != (self.problem_id is None):
            raise ValueError("a legacy label set names its problem; a revised ReasoningTrace label set does not")
        if self.derivation_status != "derived":
            if self.candidates or not self.status_reason:
                raise ValueError("an underived label set has no candidates and states why")
        seen = set()
        for c in self.candidates:
            key = (c.task, c.activation_token, c.horizon_tokens)
            if key in seen:
                raise ValueError(f"duplicate candidate {key}")
            seen.add(key)
            if c.activation_token >= self.generated_token_count:
                raise ValueError("activation positions must index a generated token")
            if c.full_activation_token != self.prompt_token_count + c.activation_token:
                raise ValueError("full_activation_token must equal prompt length + activation position")
        return self
