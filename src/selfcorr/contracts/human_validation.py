"""Stage 5B human-validation records: candidate screening, samples, assignment plans, independent human submissions
and adjudication (D-104, D-111 ... D-116).

* :class:`CandidateScreening` holds *selection signals*, never labels (``is_ground_truth`` is always ``False``).
* :class:`SampleSet` keeps the three sampling purposes apart. Probability designs carry an inclusion probability
  for every item; non-probability designs (enrichment, active development) carry none, so none can be invented.
* :class:`AssignmentPlan` records assignment counts and unique-item counts separately per purpose.
* :class:`HumanAnnotationSubmission` wraps one participant's independent :class:`TraceAnnotation` (judge
  ``backend_kind == "human"``) together with timing metadata and a content hash; stores never overwrite it.
* :class:`AdjudicationRecord` references the original submissions by id and hash, lists the detected
  disagreements and their evidence-based resolutions, and holds a *separate* adjudicated annotation. Unresolved
  cases keep no definitive annotation.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal, Optional, Union

from pydantic import Field, JsonValue, field_validator, model_validator

from .base import ContractModel, Record, register_record
from .common import NonNegStrictInt, ProblemId, RecordProvenance, Sha256Hex, TraceId
from .reasoning_source import SourceKind
from .semantic_annotation import SemanticAnnotation
from .trace_annotation import RevisedTraceId, TraceAnnotation

# Either a token-aligned trace annotation or a char-only semantic annotation (Stage 5C, D-119); discriminated by
# schema_name, so Stage 5B records (always trace annotations) parse unchanged.
AnyAnnotation = Annotated[Union[TraceAnnotation, SemanticAnnotation], Field(discriminator="schema_name")]

ParticipantId = str
SamplingPurpose = Literal["natural_distribution", "rare_event_enrichment", "active_development"]
SamplingDesign = Literal["simple_random", "stratified_random", "enrichment", "active_ranked", "active_diverse"]
PROBABILITY_DESIGNS = frozenset({"simple_random", "stratified_random"})
AssignmentPurpose = Literal["calibration", "reliability", "development", "acceptance", "rare_event_audit"]
CandidateCategory = Literal[
    "successful_direct_repair", "successful_alternative_recovery", "failed_correction_attempt", "harmful_revision",
    "implicit_recognition", "propagated_error", "rejected_exploratory_hypothesis", "multiple_independent_errors",
    "truncated_trace", "long_distance_correction",
]
_PID = r"^[A-Za-z0-9_.:-]{1,64}$"


def _aware(value: Optional[datetime]) -> Optional[datetime]:
    if value is not None and (value.tzinfo is None or value.utcoffset() is None):
        raise ValueError("timestamps must be timezone-aware")
    return value


# ------------------------------------------------------------------------------------------------ screening


class ScreeningSignal(ContractModel):
    signal_id: str = Field(pattern=r"^s[0-9]+$")
    family: Literal["metadata", "correction_cue", "expression", "symbolic", "judge", "judge_disagreement",
                    "distance", "exploration_cue"]
    name: str = Field(min_length=1)
    value: JsonValue = None
    char_start: Optional[NonNegStrictInt] = None
    char_end: Optional[NonNegStrictInt] = None
    detail: str = ""


class CandidateFlag(ContractModel):
    category: CandidateCategory
    signal_ids: list[str] = Field(min_length=1)
    sources: list[Literal["deterministic", "judge"]] = Field(min_length=1)


@register_record
class CandidateScreening(Record):
    schema_name: Literal["candidate_screening"] = "candidate_screening"
    schema_version: Literal[1] = 1

    screening_id: str = Field(pattern=r"^scr_[0-9a-f]{24}$")
    trace_id: TraceId
    problem_id: ProblemId
    group_id: Optional[str] = None
    source_kind: SourceKind
    screening_version: str = Field(min_length=1)
    config_digest: Sha256Hex
    judge_annotation_ids: list[str] = []
    signals: list[ScreeningSignal] = []
    candidates: list[CandidateFlag] = []
    is_ground_truth: Literal[False] = False
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "CandidateScreening":
        ids = [s.signal_id for s in self.signals]
        if len(set(ids)) != len(ids):
            raise ValueError("signal ids must be unique")
        for c in self.candidates:
            if set(c.signal_ids) - set(ids):
                raise ValueError(f"candidate {c.category} cites unknown signals")
        if self.source_kind == "external":
            raise ValueError("candidate screening runs on generation traces, not external records")
        return self


# ------------------------------------------------------------------------------------------------ samples


class SampleItem(ContractModel):
    unit_id: str = Field(min_length=1)            # trace id
    problem_id: Optional[str] = None
    group_id: str = Field(min_length=1)
    source_kind: SourceKind
    stratum: Optional[str] = None
    inclusion_probability: Optional[float] = Field(default=None, gt=0, le=1)
    selection_reasons: list[str] = []
    rank: NonNegStrictInt


@register_record
class SampleSet(Record):
    schema_name: Literal["sample_set"] = "sample_set"
    schema_version: Literal[1] = 1

    sample_id: str = Field(pattern=r"^smp_[0-9a-f]{24}$")
    purpose: SamplingPurpose
    design: SamplingDesign
    seed: NonNegStrictInt
    frame_size: NonNegStrictInt
    frame_digest: Sha256Hex
    stratum_frame_sizes: dict[str, NonNegStrictInt] = {}
    stratum_sample_sizes: dict[str, NonNegStrictInt] = {}
    excluded_groups_digest: Optional[Sha256Hex] = None
    excluded_group_count: NonNegStrictInt = 0
    diversity_embedder: Optional[dict[str, JsonValue]] = None
    items: list[SampleItem] = []
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "SampleSet":
        probability = self.design in PROBABILITY_DESIGNS
        if probability != (self.purpose == "natural_distribution"):
            raise ValueError("natural-distribution samples use a probability design, and only they do")
        for it in self.items:
            if probability and it.inclusion_probability is None:
                raise ValueError("probability samples need an inclusion probability for every item")
            if not probability and it.inclusion_probability is not None:
                raise ValueError("non-probability samples carry no inclusion probabilities (none can be defined)")
            if not probability and not it.selection_reasons:
                raise ValueError("non-probability sample items must record why they were selected")
        if len({it.unit_id for it in self.items}) != len(self.items):
            raise ValueError("a unit appears twice in one sample")
        if probability and self.design == "stratified_random":
            for it in self.items:
                n, big_n = self.stratum_sample_sizes.get(it.stratum or ""), self.stratum_frame_sizes.get(it.stratum or "")
                if not n or not big_n or abs(it.inclusion_probability - n / big_n) > 1e-12:  # type: ignore[operator]
                    raise ValueError("stratified inclusion probabilities must equal n_h / N_h")
        if len({it.source_kind for it in self.items}) > 1:
            raise ValueError("one sample never mixes natural, intervention and external sources")
        return self


# ------------------------------------------------------------------------------------------------ assignment


class Assignment(ContractModel):
    assignment_id: str = Field(pattern=r"^asg_[0-9a-f]{24}$")
    participant_id: str = Field(pattern=_PID)
    purpose: AssignmentPurpose
    item_id: str = Field(min_length=1)            # trace id
    group_id: str = Field(min_length=1)
    position: NonNegStrictInt                     # order within the participant's queue


class PurposeSummary(ContractModel):
    mode: Literal["shared", "paired"]
    per_participant: NonNegStrictInt
    assignments: NonNegStrictInt
    unique_items: NonNegStrictInt
    annotators_per_item: NonNegStrictInt


@register_record
class AssignmentPlan(Record):
    schema_name: Literal["assignment_plan"] = "assignment_plan"
    schema_version: Literal[1] = 1

    plan_id: str = Field(pattern=r"^aplan_[0-9a-f]{24}$")
    config_digest: Sha256Hex
    seed: NonNegStrictInt
    participants: list[str] = Field(min_length=1)
    planning_budget_per_participant: Optional[NonNegStrictInt] = None   # provisional planning number only
    rubric_version: str = Field(min_length=1)
    summary: dict[AssignmentPurpose, PurposeSummary]
    assignments: list[Assignment]
    warnings: list[str] = []
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "AssignmentPlan":
        ids = [a.assignment_id for a in self.assignments]
        if len(set(ids)) != len(ids):
            raise ValueError("assignment ids must be unique")
        if len(set(self.participants)) != len(self.participants):
            raise ValueError("participant ids must be unique")
        seen = set()
        for a in self.assignments:
            if a.participant_id not in self.participants:
                raise ValueError(f"unknown participant {a.participant_id}")
            key = (a.participant_id, a.item_id)
            if key in seen:
                raise ValueError(f"{a.participant_id} is assigned item {a.item_id} twice")
            seen.add(key)
        for purpose, s in self.summary.items():
            mine = [a for a in self.assignments if a.purpose == purpose]
            if len(mine) != s.assignments or len({a.item_id for a in mine}) != s.unique_items:
                raise ValueError(f"{purpose}: summary counts do not match the assignments")
        return self

    def for_participant(self, participant_id: str) -> list[Assignment]:
        return sorted((a for a in self.assignments if a.participant_id == participant_id), key=lambda a: a.position)


# ------------------------------------------------------------------------------------------------ human annotation


class HumanEventFlag(ContractModel):
    event_id: str
    code: Literal["annotator_uncertain", "onset_uncertain", "boundary_uncertain"]
    detail: str = ""


class HumanResponse(ContractModel):
    """Backend-independent import format for one independent human answer to one task. ``output`` uses the judge
    response schema (segment number + exact quotation + occurrence; never offsets)."""

    task_id: str = Field(pattern=r"^htask_[0-9a-f]{24}$")
    participant_id: str = Field(pattern=_PID)
    rubric_version: str = Field(min_length=1)
    started_at: Optional[datetime] = None
    submitted_at: datetime
    active_seconds: Optional[float] = Field(default=None, ge=0)
    output: dict[str, JsonValue]
    event_flags: list[HumanEventFlag] = []
    comments: str = ""
    interface: Literal["native_json", "label_studio"] = "native_json"

    @field_validator("started_at", "submitted_at")
    @classmethod
    def _ts(cls, value: Optional[datetime]) -> Optional[datetime]:
        return _aware(value)


@register_record
class HumanAnnotationSubmission(Record):
    schema_name: Literal["human_annotation_submission"] = "human_annotation_submission"
    schema_version: Literal[1] = 1

    submission_id: str = Field(pattern=r"^hsub_[0-9a-f]{24}$")
    assignment_id: str = Field(pattern=r"^asg_[0-9a-f]{24}$")
    plan_id: str = Field(pattern=r"^aplan_[0-9a-f]{24}$")
    participant_id: str = Field(pattern=_PID)
    purpose: AssignmentPurpose
    task_id: str = Field(pattern=r"^htask_[0-9a-f]{24}$")
    source_kind: SourceKind
    started_at: Optional[datetime] = None
    submitted_at: datetime
    active_seconds: Optional[float] = Field(default=None, ge=0)
    interface: Literal["native_json", "label_studio"]
    comments: str = ""
    annotation: AnyAnnotation
    annotation_sha256: Sha256Hex
    provenance: RecordProvenance

    @field_validator("started_at", "submitted_at")
    @classmethod
    def _ts(cls, value: Optional[datetime]) -> Optional[datetime]:
        return _aware(value)

    @model_validator(mode="after")
    def _check(self) -> "HumanAnnotationSubmission":
        from ..storage.ids import content_digest

        j = self.annotation.judge
        if j.backend_kind != "human" or j.annotator_id != self.participant_id:
            raise ValueError("a submission holds the participant's own human annotation")
        if content_digest(self.annotation.to_dict()) != self.annotation_sha256:
            raise ValueError("annotation_sha256 does not match the annotation")
        if self.started_at is not None and self.started_at > self.submitted_at:
            raise ValueError("started_at is after submitted_at")
        return self


# ------------------------------------------------------------------------------------------------ adjudication


DisagreementCategory = Literal[
    "status", "event_missing", "kind", "commitment", "evidence_boundary", "relation", "error_resolution",
    "final_reference", "event_uncertainty",
]


class Disagreement(ContractModel):
    disagreement_id: str = Field(pattern=r"^d[0-9]+$")
    category: DisagreementCategory
    dimension: Optional[Literal["validity", "behavior", "outcome", "trace"]] = None
    detail: str = Field(min_length=1)
    refs: dict[str, list[str]] = {}               # submission_id -> event ids involved


class Resolution(ContractModel):
    disagreement_id: str
    decision: Literal["adopt_one", "merge", "new_judgement", "mark_uncertain", "unresolved"]
    adopted_submission_id: Optional[str] = None
    reviewer_comment: str = ""
    mathematical_justification: str = ""

    @model_validator(mode="after")
    def _check(self) -> "Resolution":
        if self.decision != "unresolved" and not self.mathematical_justification.strip():
            raise ValueError(f"{self.disagreement_id}: a decision needs an evidence-based mathematical justification")
        if (self.decision == "adopt_one") != (self.adopted_submission_id is not None):
            raise ValueError(f"{self.disagreement_id}: adopted_submission_id goes exactly with 'adopt_one'")
        return self


class SubmissionRef(ContractModel):
    submission_id: str = Field(pattern=r"^hsub_[0-9a-f]{24}$")
    participant_id: str
    annotation_id: str
    annotation_sha256: Sha256Hex


@register_record
class AdjudicationRecord(Record):
    schema_name: Literal["annotation_adjudication"] = "annotation_adjudication"
    schema_version: Literal[1] = 1

    adjudication_id: str = Field(pattern=r"^adj_[0-9a-f]{24}$")
    trace_id: Optional[Union[TraceId, RevisedTraceId]] = None   # natural / intervention / revised (M6) trace ...
    external_record_id: Optional[str] = None         # ... or external record (exactly one is set)
    plan_id: str
    submissions: list[SubmissionRef] = Field(min_length=2)
    disagreements: list[Disagreement] = []
    resolutions: list[Resolution] = []
    outcome: Literal["no_disagreement", "resolved", "partially_resolved", "unresolved"]
    adjudicated_annotation: Optional[AnyAnnotation] = None
    adjudicators: list[str] = Field(min_length=1)
    rubric_version: str = Field(min_length=1)
    rubric_change_refs: list[str] = []
    started_at: Optional[datetime] = None
    completed_at: datetime
    active_seconds: Optional[float] = Field(default=None, ge=0)
    provenance: RecordProvenance

    @field_validator("started_at", "completed_at")
    @classmethod
    def _ts(cls, value: Optional[datetime]) -> Optional[datetime]:
        return _aware(value)

    @property
    def subject_id(self) -> str:
        return self.trace_id or self.external_record_id  # type: ignore[return-value]

    @model_validator(mode="after")
    def _check(self) -> "AdjudicationRecord":
        if (self.trace_id is None) == (self.external_record_id is None):
            raise ValueError("an adjudication names exactly one subject: trace_id or external_record_id")
        dis = {d.disagreement_id for d in self.disagreements}
        res = {r.disagreement_id: r for r in self.resolutions}
        if len(res) != len(self.resolutions) or set(res) - dis:
            raise ValueError("resolutions must reference distinct, detected disagreements")
        unresolved = {d for d in dis if d not in res or res[d].decision == "unresolved"}
        expected = ("no_disagreement" if not dis else "unresolved" if unresolved == dis
                    else "partially_resolved" if unresolved else "resolved")
        if self.outcome != expected:
            raise ValueError(f"outcome must be {expected!r} for these resolutions")
        ann = self.adjudicated_annotation
        if self.outcome == "unresolved" and ann is not None:
            raise ValueError("an unresolved adjudication keeps no definitive annotation")
        if self.outcome in ("resolved", "no_disagreement") and (ann is None or ann.review_status != "adjudicated"):
            raise ValueError("a resolved adjudication holds an annotation with review_status 'adjudicated'")
        if self.outcome == "partially_resolved" and ann is not None and ann.review_status != "disputed":
            raise ValueError("a partially resolved adjudication may only hold a 'disputed' annotation")
        if ann is not None:
            if ann.subject_id != self.subject_id:
                raise ValueError("the adjudicated annotation belongs to another trace")
            if ann.annotation_id in {s.annotation_id for s in self.submissions}:
                raise ValueError("the adjudicated annotation must be a new record, not an original submission")
            if ann.judge.backend_kind != "human":
                raise ValueError("adjudicated annotations are human judgements")
        if len({s.participant_id for s in self.submissions}) != len(self.submissions):
            raise ValueError("adjudication compares submissions from distinct participants")
        return self
