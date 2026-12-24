"""Research-unit records of M6 (D-249..D-253, D-257): task eligibility, research populations, the natural SAE
reservoir, collection rounds and stopping, unresolved-candidate review, and missingness reports.

None of these records carries a production parameter: empirical thresholds, quotas, sizes and horizons are
supplied by the caller and recorded; every policy identity says whether it is provisional.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import Field, JsonValue, field_validator, model_serializer, model_validator

from ..storage.ids import artifact_id, content_digest
from .base import ContractModel, Record, register_record
from .common import NonNegStrictInt, PosStrictInt, RecordProvenance, Sha256Hex
from .positions import PositionSet
from .purpose import ExecutionIdentity, check_execution_scope, omit_unset_execution

RT = r"^rtrace_[0-9a-f]{24}$"


def _aware(v):
    if v is not None and (v.tzinfo is None or v.utcoffset() is None):
        raise ValueError("timestamps must be timezone-aware")
    return v


class PolicyRef(ContractModel):
    policy_id: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    provisional: bool
    params: dict[str, JsonValue] = {}

    @property
    def key(self) -> str:
        return f"{self.policy_id}/{self.policy_version}"


# ------------------------------------------------------------------------------------------------ eligibility

EligibilityScope = Literal["primary", "auxiliary_partial", "semantic_only", "pending_annotation",
                           "not_annotated", "not_eligible", "activation_unverified"]
# M6.2 (D-272): availability evidence kinds. Only a CURRENT verification checkpoint (or the explicitly synthetic
# fixture stand-in, test namespace only) establishes activation availability; a historical storage record is
# provenance, never current availability.
VERIFIED_BASES = ("verified_current", "retained_subset", "synthetic_fixture")
# M6.2 (D-273): annotation request state of a trace without a selected annotation (a consequential input)
ANNOTATION_STATES = ("selected", "pending", "not_requested", "failed", "deferred", "abstained", "unresolved")
CELL_STATES = ("positive", "negative", "censored", "ineligible", "uncertain", "unresolved", "activation_unavailable")


class PositionEvidence(ContractModel):
    """The semantic label evidence of one anchor, kept independently of activation availability (M6.1, D-265):
    the derived state, window status, named target events and onset, negative/positive subtype and reason."""

    position: NonNegStrictInt
    semantic_state: Literal["positive", "negative", "censored", "ineligible", "uncertain", "unresolved"]
    convention_state: Literal["positive", "negative", "censored", "ineligible", "uncertain", "unresolved"]
    available: bool
    # M6.2 (D-272): verified (current checkpoint) / unverified (historical record only) / unavailable
    availability: Optional[Literal["verified", "unverified", "unavailable"]] = None
    window_status: Optional[str] = None
    target_event_ids: list[str] = []
    target_onset_token: Optional[NonNegStrictInt] = None
    subtype: dict[str, JsonValue] = {}
    reason: str = ""


class TaskCell(ContractModel):
    """Generated-only activation positions of one task (and horizon) by state. ``activation_unavailable``: the
    label is defined but the original activation is not stored in every required layer - never a negative.
    ``unavailable_by_state`` keeps the semantic state of every unavailable position and ``evidence`` the per-anchor
    label evidence (M6.1, D-265): availability never erases a label."""

    task: Literal["P1", "P2", "P3", "P4", "P5"]
    horizon_tokens: Optional[PosStrictInt] = None
    positive: PositionSet = PositionSet()
    negative: PositionSet = PositionSet()
    censored: PositionSet = PositionSet()
    ineligible: PositionSet = PositionSet()
    uncertain: PositionSet = PositionSet()
    unresolved: PositionSet = PositionSet()
    activation_unavailable: PositionSet = PositionSet()
    unavailable_by_state: dict[str, PositionSet] = {}
    evidence: list[PositionEvidence] = []

    @model_validator(mode="after")
    def _check(self) -> "TaskCell":
        sets = [getattr(self, s) for s in CELL_STATES]
        for i, a in enumerate(sets):
            for b in sets[i + 1:]:
                if not a.isdisjoint(b):
                    raise ValueError(f"{self.task}: a position has exactly one state")
        if self.unavailable_by_state:
            u = PositionSet.empty()
            for k, v in self.unavailable_by_state.items():
                if k not in CELL_STATES[:-1] or not u.isdisjoint(v):
                    raise ValueError(f"{self.task}: unavailable positions keep exactly one semantic state")
                u = u.union(v)
            if u != self.activation_unavailable:
                raise ValueError(f"{self.task}: every unavailable position keeps its semantic state")
        if self.evidence:
            pos = [e.position for e in self.evidence]
            if pos != sorted(set(pos)):
                raise ValueError(f"{self.task}: one evidence entry per anchor, in position order")
            for e in self.evidence:
                placed = e.convention_state if e.available else "activation_unavailable"
                if e.position not in getattr(self, placed):
                    raise ValueError(f"{self.task}: evidence of position {e.position} disagrees with its state")
        return self

    def count(self, state: str) -> int:
        return getattr(self, state).count


ELIGIBILITY_INPUTS = ("trace_sha256", "annotation_selection_id", "annotation_version_id", "annotation_sha256",
                      "anchor_set_id", "label_config_digest", "storage_record_id", "verification_id",
                      "capture_manifest_id", "capture_status", "logical_content_sha256", "availability_basis",
                      "required_layers",
                      # M6.2 (D-272, D-273): verification checkpoint, annotation request state and its evidence,
                      # the selection's acceptance basis and the resulting scope are consequential inputs
                      "verified_at", "annotation_state", "annotation_evidence_sha256", "annotation_acceptance_basis",
                      "scope")


def task_eligibility_id(trace_id: str, inputs: dict) -> str:
    return artifact_id("task_eligibility", {"trace": trace_id, "inputs": inputs})


def eligibility_inputs(rec) -> dict:
    """The identity inputs of an eligibility record (or of the keyword dict a record is built from)."""
    get = rec.get if isinstance(rec, dict) else (lambda k: getattr(rec, k))
    out = {}
    for k in ELIGIBILITY_INPUTS:
        v = get(k)
        out[k] = v.isoformat() if isinstance(v, datetime) else v
    out["termination"] = get("termination_convention").model_dump(mode="json")
    execution = rec.get("execution") if isinstance(rec, dict) else rec.execution
    if execution is not None:                          # TV-I2.1; earlier ids are unchanged
        out["execution"] = execution.model_dump(mode="json")
    return out


@register_record
class TaskEligibilityRecord(Record):
    schema_name: Literal["task_eligibility"] = "task_eligibility"
    schema_version: Literal[1] = 1

    eligibility_id: str = Field(pattern=r"^telig_[0-9a-f]{24}$")
    trace_id: str = Field(pattern=RT)
    trace_sha256: Sha256Hex
    leakage_group_id: str = Field(min_length=1)
    canonical_question_id: str = Field(min_length=1)
    research_role: str = Field(min_length=1)
    scope: EligibilityScope
    reason: str = ""
    annotation_selection_id: Optional[str] = None
    annotation_version_id: Optional[str] = None
    anchor_set_id: Optional[str] = None
    label_config_digest: Sha256Hex
    termination_convention: PolicyRef
    storage_record_id: Optional[str] = None
    verification_id: Optional[str] = None
    required_layers: list[NonNegStrictInt]
    # M6.1 (D-265): exact annotation content, capture and storage identity, and the kind of availability evidence
    annotation_sha256: Optional[Sha256Hex] = None
    capture_manifest_id: Optional[str] = None
    capture_status: Optional[str] = None
    logical_content_sha256: Optional[Sha256Hex] = None
    availability_basis: Literal["verified_current", "historical_storage_record", "retained_subset",
                                "synthetic_fixture", "none"] = "none"
    # M6.2 (D-272): the verification checkpoint this record relies on (point-in-time; what was verified and when)
    verified_at: Optional[datetime] = None
    # M6.2 (D-273): annotation request state, its durable evidence (request / attempt ids) and acceptance basis
    annotation_state: Literal["selected", "pending", "not_requested", "failed", "deferred", "abstained",
                              "unresolved"] = "not_requested"
    annotation_evidence_sha256: Optional[Sha256Hex] = None
    annotation_acceptance_basis: Optional[str] = None
    quota_class: Optional[str] = None
    requires_review: bool = False
    cells: list[TaskCell] = []
    execution: Optional[ExecutionIdentity] = None       # TV-I2.1: of the trace's collection assignment
    provenance: RecordProvenance

    _omit = model_serializer(mode="wrap")(omit_unset_execution)

    @model_validator(mode="after")
    def _check(self) -> "TaskEligibilityRecord":
        check_execution_scope(self.execution, self.provenance)
        if self.eligibility_id != task_eligibility_id(self.trace_id, eligibility_inputs(self)):
            raise ValueError("eligibility_id is derived from every input it depends on")
        if self.scope in ("pending_annotation", "not_annotated", "not_eligible", "semantic_only",
                          "activation_unverified") and any(c.positive.count or c.negative.count for c in self.cells):
            raise ValueError(f"a {self.scope} trace contributes no activation-level positive or negative")
        verified = self.availability_basis in VERIFIED_BASES and self.verification_id is not None
        if self.scope == "primary" and not (verified and self.verified_at is not None):
            raise ValueError("primary activation eligibility requires a current verification checkpoint (a "
                             "historical storage record alone never establishes current availability)")
        if not verified and any(c.positive.count or c.negative.count for c in self.cells):
            raise ValueError("activation-level positives and negatives require verified activation availability")
        if self.annotation_acceptance_basis is not None and (
                self.annotation_acceptance_basis != "unvalidated_fixture" or not self.provenance.synthetic):
            raise ValueError("the only judge-acceptance basis is the synthetic unvalidated fixture (D-281); it is "
                             "never scientific evidence")
        if self.availability_basis == "synthetic_fixture" and not self.provenance.synthetic:
            raise ValueError("synthetic fixture availability exists only in synthetic test records")
        if (self.annotation_version_id is None) != (self.annotation_state != "selected"):
            raise ValueError("annotation_state is 'selected' exactly when a selected annotation version is bound")
        if self.scope == "pending_annotation" and self.annotation_state != "pending":
            raise ValueError("pending_annotation scope requires an outstanding (pending) annotation request")
        if self.scope != "primary" and not self.reason:
            raise ValueError("a non-primary eligibility states why")
        keys = [(c.task, c.horizon_tokens) for c in self.cells]
        if len(keys) != len(set(keys)):
            raise ValueError("each task/horizon appears once")
        return self

    def cell(self, task: str, horizon: Optional[int] = None) -> Optional[TaskCell]:
        return next((c for c in self.cells if c.task == task and c.horizon_tokens == horizon), None)


# ------------------------------------------------------------------------------------------------ populations

PopulationKind = Literal["natural_training", "natural_calibration", "natural_final_evaluation",
                         "balanced_final_evaluation", "development_validation", "trace_balanced_training",
                         "oversampled_training"]
POPULATION_ROLE = {"natural_training": ("training", "natural_training_reservoir"),
                   "trace_balanced_training": ("training", "natural_training_reservoir"),
                   "oversampled_training": ("training",),
                   "natural_calibration": ("natural_calibration",),
                   "natural_final_evaluation": ("natural_final_evaluation",),
                   "balanced_final_evaluation": ("natural_final_evaluation",),
                   "development_validation": ("development_validation",)}


class PopulationMember(ContractModel):
    trace_id: str = Field(pattern=RT)
    canonical_question_id: str
    leakage_group_id: str
    eligibility_id: str = Field(pattern=r"^telig_[0-9a-f]{24}$")
    weight: Optional[float] = None


def population_digest(members) -> str:
    return content_digest([m.model_dump(mode="json") for m in sorted(members, key=lambda m: m.trace_id)])


@register_record
class ResearchPopulationRecord(Record):
    schema_name: Literal["research_population"] = "research_population"
    schema_version: Literal[1] = 1

    population_id: str = Field(pattern=r"^rpop_[0-9a-f]{24}$")
    kind: PopulationKind
    task: Optional[str] = None
    horizon_tokens: Optional[PosStrictInt] = None
    role_manifest_id: str = Field(min_length=1)
    dedup_release_id: str = Field(min_length=1)
    annotation_selection_id: str = Field(pattern=r"^annsel_[0-9a-f]{24}$")
    policy: PolicyRef
    members: list[PopulationMember]
    membership_sha256: Sha256Hex
    derived_population_id: Optional[str] = None     # a balanced final evaluation names its DerivedEvaluationPopulation
    parent_population_id: Optional[str] = None
    independent_of_parent: Optional[bool] = None
    counts: dict[str, JsonValue] = {}
    frozen_at: datetime
    provenance: RecordProvenance

    _ts = field_validator("frozen_at")(_aware)

    @model_validator(mode="after")
    def _check(self) -> "ResearchPopulationRecord":
        if self.membership_sha256 != population_digest(self.members):
            raise ValueError("membership_sha256 does not match the members")
        ids = [m.trace_id for m in self.members]
        if len(ids) != len(set(ids)):
            raise ValueError("a trace appears once in a population")
        if self.kind == "balanced_final_evaluation":
            if not (self.derived_population_id and self.parent_population_id and self.independent_of_parent is False):
                raise ValueError("a balanced final evaluation is a nested, non-independent subset of a natural final "
                                 "evaluation and names its derived-population record (D-162)")
        if self.population_id != artifact_id("research_population", {
                "kind": self.kind, "task": self.task, "h": self.horizon_tokens, "manifest": self.role_manifest_id,
                "selection": self.annotation_selection_id, "policy": self.policy.model_dump(mode="json"),
                "members": self.membership_sha256}):
            raise ValueError("population_id is derived from its definition and membership")
        return self


# ------------------------------------------------------------------------------------------------ SAE reservoir


class ReservoirEntry(ContractModel):
    trace_id: str = Field(pattern=RT)
    position: NonNegStrictInt                        # generated-only coordinate
    key: str                                         # priority (lower is selected); hex for exact ordering


class ReservoirMember(ContractModel):
    """M6.3 (D-286): the exact original activation evidence of one SAMPLED trace of a token reservoir - its accepted
    trace, capture manifest, ORIGINAL storage record, verification checkpoint and prompt-coordinate offset (stored
    coordinates are ``prompt_token_count + generated position``). Publication validates its protection against it."""
    trace_id: str = Field(pattern=RT)
    trace_sha256: str = ""
    assignment_id: str = ""
    capture_manifest_id: str = Field(pattern=r"^cap_[0-9a-f]{24}$")
    storage_record_id: str = Field(pattern=r"^astor_[0-9a-f]{24}$")      # the ORIGINAL storage record
    verification_id: str = Field(pattern=r"^cverif_[0-9a-f]{24}$")
    verification_method: str = Field(min_length=1)
    prompt_token_count: NonNegStrictInt


@register_record
class SaeReservoirRecord(Record):
    schema_name: Literal["sae_reservoir"] = "sae_reservoir"
    schema_version: Literal[1] = 1

    reservoir_id: str = Field(pattern=r"^saeres_[0-9a-f]{24}$")
    variant: Literal["token_uniform_bottom_k", "trace_balanced_es"]
    capacity: PosStrictInt
    salt: str = Field(min_length=1)
    layers: list[NonNegStrictInt] = Field(min_length=1)
    source_roles: list[str]
    population_policy: PolicyRef
    entries: list[ReservoirEntry]
    entries_sha256: Sha256Hex
    candidates_seen: NonNegStrictInt
    traces_seen: NonNegStrictInt
    algorithm_version: str = "v1"
    sampling_unit: Literal["token_position"] = "token_position"
    frame_sha256: Sha256Hex                          # identity of the training-only natural sampling frame
    frame_traces: NonNegStrictInt
    unavailable_positions: NonNegStrictInt           # processed positions without an original in every layer
    traces_without_available_positions: list[str] = []
    inclusion_probability: Optional[float] = None    # known only for the token-uniform design (capacity / N)
    inclusion_note: str = ""
    # M6.3 (D-286): exact evidence of every sampled trace (draft M6 schema, amended in place)
    members: list[ReservoirMember] = []
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "SaeReservoirRecord":
        ids = [m.trace_id for m in self.members]
        if ids != sorted(set(ids)) or set(ids) != {e.trace_id for e in self.entries}:
            raise ValueError("members name each sampled trace exactly once (sorted by trace id)")
        if len(self.entries) > self.capacity:
            raise ValueError("a reservoir never exceeds its capacity")
        if [e.key for e in self.entries] != sorted(e.key for e in self.entries):
            raise ValueError("entries are sorted by priority")
        forbidden = set(self.source_roles) - {"training", "natural_training_reservoir"}
        if forbidden:
            raise ValueError(f"the SAE reservoir draws only from training roles, not {sorted(forbidden)}")
        if self.entries_sha256 != content_digest([e.model_dump(mode="json") for e in self.entries]):
            raise ValueError("entries_sha256 mismatch")
        return self


class CoreMember(Record):
    """One complete trace of the bounded core (M6.2, D-279): every processed position, every candidate layer."""

    trace_id: str
    key: str = Field(pattern=r"^[0-9a-f]{64}$")      # sha256(salt | core | trace): uniform, outcome-blind priority
    capture_manifest_id: str = Field(min_length=1)
    storage_record_id: str = Field(min_length=1)
    verification_id: str = Field(min_length=1)
    processed_positions: PosStrictInt


@register_record
class CompleteTraceCoreRecord(Record):
    """Bounded complete-trace research core (M6.2, D-279). Sampling unit: TRACE. Uniform bottom-k over distinct
    eligible traces (naturally terminated; every processed position verified in every candidate layer). Independent
    of the token reservoir; overlap permitted. Inclusion probability = min(1, capacity / eligible traces)."""

    schema_name: Literal["complete_trace_core"] = "complete_trace_core"
    schema_version: Literal[1] = 1

    core_id: str = Field(pattern=r"^ctcore_[0-9a-f]{24}$")
    capacity: PosStrictInt
    salt: str = Field(min_length=1)
    layers: list[NonNegStrictInt] = Field(min_length=1)
    sampling_unit: Literal["trace"] = "trace"
    algorithm_version: str = "ctcore-bottom-k/1"
    frame_definition_id: str
    frame_sha256: Sha256Hex
    lifecycle_exposure_sha256: Sha256Hex
    members: list[CoreMember]
    members_sha256: Sha256Hex
    frame_traces: NonNegStrictInt
    eligible_traces: NonNegStrictInt
    counts: dict[str, NonNegStrictInt]             # frame accounting, including every exclusion reason
    exclusions: dict[str, list[str]]               # reason -> trace ids (not eligible for the core)
    inclusion_probability: Optional[float] = None
    inclusion_note: str = ""
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "CompleteTraceCoreRecord":
        if len(self.members) > self.capacity:
            raise ValueError("the core never exceeds its capacity")
        if [m.key for m in self.members] != sorted(m.key for m in self.members):
            raise ValueError("core members are sorted by priority")
        if len({m.trace_id for m in self.members}) != len(self.members):
            raise ValueError("a trace appears in the core at most once")
        if self.members_sha256 != content_digest([m.model_dump(mode="json") for m in self.members]):
            raise ValueError("members_sha256 mismatch")
        if len(self.members) != min(self.capacity, self.eligible_traces):
            raise ValueError("the core holds min(capacity, eligible traces) members")
        expected = min(1.0, self.capacity / self.eligible_traces) if self.eligible_traces else None
        if self.inclusion_probability != expected:
            raise ValueError("inclusion probability is min(1, capacity / eligible traces)")
        return self


# ------------------------------------------------------------------------------------------------ rounds

StopReason = Literal["adequacy_met", "assignments_exhausted", "budget_exhausted", "storage_reservation_exhausted",
                     "annotation_backlog_limit", "owner_pause", "integrity_failure", "configuration_missing",
                     "round_incomplete"]


class AdequacyCell(ContractModel):
    task: str
    horizon_tokens: Optional[int] = None
    traces_with_positive: NonNegStrictInt
    traces_with_negative: NonNegStrictInt
    positive_positions: NonNegStrictInt
    negative_positions: NonNegStrictInt
    pending_traces: NonNegStrictInt                  # pending annotation: never counted as negative
    unavailable_positions: NonNegStrictInt
    leakage_groups_with_positive: NonNegStrictInt
    # M6.1 (D-268): distinct denominators (questions, groups, traces, events, subtypes, anchors, available vectors)
    leakage_groups_with_negative: NonNegStrictInt = 0
    questions_with_positive: NonNegStrictInt = 0
    questions_with_negative: NonNegStrictInt = 0
    primary_traces: NonNegStrictInt = 0
    positive_events: NonNegStrictInt = 0             # distinct (trace, target event) pairs behind positives
    negative_subtypes: dict[str, NonNegStrictInt] = {}
    anchors: NonNegStrictInt = 0                     # anchors with any state in primary traces
    available_positions: NonNegStrictInt = 0         # anchors whose activation exists in every required layer
    threshold: Optional[dict[str, JsonValue]] = None
    met: Optional[bool] = None                       # None when no threshold is configured (no default)


@register_record
class CollectionRoundRecord(Record):
    schema_name: Literal["collection_round"] = "collection_round"
    schema_version: Literal[1] = 1

    round_id: str = Field(pattern=r"^cround_[0-9a-f]{24}$")
    protocol_id: str
    round_index: NonNegStrictInt
    previous_round_id: Optional[str] = None
    assignment_ids: list[str]
    admitted: NonNegStrictInt
    accepted: NonNegStrictInt
    pending_annotation: NonNegStrictInt
    reservations: dict[str, JsonValue] = {}
    outstanding: dict[str, NonNegStrictInt] = {}      # M6.1: admitted work not yet complete (blocks adequacy)
    population: dict[str, JsonValue] = {}             # denominators (questions, groups, attempts, traces, roles)
    adequacy: list[AdequacyCell] = []
    adequacy_policy: Optional[PolicyRef] = None
    decision: Literal["continue", "stop", "pause"]
    stop_reason: Optional[StopReason] = None
    detail: str = ""
    decided_at: datetime
    provenance: RecordProvenance
    # M6.2 (D-275, D-276): admission rounds publish an intent first and admit new work; reconciliation rounds admit
    # nothing (they record a recovery, reconciliation, pause, block or stop). Both bind the controller identity and
    # the operational bound in force.
    round_kind: Literal["admission", "reconciliation"] = "admission"
    identity_id: Optional[str] = None
    bound_bytes: Optional[NonNegStrictInt] = None

    _ts = field_validator("decided_at")(_aware)

    @model_validator(mode="after")
    def _check(self) -> "CollectionRoundRecord":
        if self.round_kind == "reconciliation" and (self.assignment_ids or self.admitted):
            raise ValueError("a reconciliation round admits no new work")
        if (self.decision == "continue") != (self.stop_reason is None):
            raise ValueError("stop and pause decisions (only) state their reason")
        if self.stop_reason == "adequacy_met" and (not self.adequacy or not all(c.met for c in self.adequacy)):
            raise ValueError("adequacy_met requires a configured threshold met in every cell")
        if self.stop_reason == "adequacy_met" and any(self.outstanding.values()):
            raise ValueError("an incomplete round (outstanding admitted work) cannot establish adequacy")
        return self


# ------------------------------------------------------------------------------------------------ unresolved review


@register_record
class UnresolvedReviewRecord(Record):
    schema_name: Literal["unresolved_review"] = "unresolved_review"
    schema_version: Literal[1] = 1

    review_id: str = Field(pattern=r"^urev_[0-9a-f]{24}$")
    # M6.2 (D-278): an unresolved generation completion whose attempt -> trace mapping is ambiguous is reviewed by
    # its attempt identity (trace_id None, ambiguity recorded); every other review names its trace
    trace_id: Optional[str] = Field(default=None, pattern=RT)
    attempt_id: Optional[str] = None
    annotation_version_id: Optional[str] = None
    origin: Literal["judge_unresolved", "judge_escalated", "alignment_unverified", "conflicting_versions",
                    "label_unresolved", "label_uncertain", "generation_unresolved_completion"]
    state: Literal["open", "resolved", "withdrawn"]
    resolution: Optional[Literal["adjudicated_version", "excluded", "kept_unresolved", "deferred"]] = None
    evidence_refs: list[str] = Field(min_length=1)    # the ORIGINAL conflicting evidence (never rewritten)
    policy: PolicyRef                                 # the applicable resolution procedure and evidence requirements
    reviewer: Optional[str] = None                    # pseudonymous reviewer id of a resolution
    disposition: Optional[str] = None                 # resulting disposition (recorded, never manufactured evidence)
    resolution_version_id: Optional[str] = None
    previous_review_id: Optional[str] = None
    retention_obligation_id: Optional[str] = None
    resolution_evidence: list[str] = []               # M6.2 (D-277): documented evidence of an exclusion
    # M6.3 (D-284): the review LIFECYCLE this record belongs to (the first open review's id; a reopening of a
    # candidate kept unresolved continues its lifecycle) - the unresolved-candidate protection is bound to it, so two
    # distinct reviews never share a protection either could close. ``reopens_review_id`` names the kept_unresolved
    # record an open review continues. Draft M6 schema, amended in place (never published outside the test namespace).
    lifecycle_id: Optional[str] = Field(default=None, pattern=r"^urev_[0-9a-f]{24}$")
    reopens_review_id: Optional[str] = Field(default=None, pattern=r"^urev_[0-9a-f]{24}$")
    at: datetime
    note: str = ""
    provenance: RecordProvenance

    _ts = field_validator("at")(_aware)

    @model_validator(mode="after")
    def _check(self) -> "UnresolvedReviewRecord":
        if self.trace_id is None and not (self.origin == "generation_unresolved_completion" and self.attempt_id):
            raise ValueError("only an unresolved generation completion (named by its attempt) lacks a trace id")
        if self.origin == "generation_unresolved_completion" and not self.attempt_id:
            raise ValueError("an unresolved generation review names its attempt")
        if self.resolution == "excluded" and not self.resolution_evidence:
            raise ValueError("an exclusion records its documented evidence")
        if (self.state == "resolved") != (self.resolution is not None):
            raise ValueError("a resolved review (only) records its resolution")
        if self.resolution == "adjudicated_version" and not self.resolution_version_id:
            raise ValueError("an adjudicated resolution names the new annotation version")
        if self.state != "open" and not self.previous_review_id:
            raise ValueError("a resolution follows an open review record")
        if self.state == "resolved" and not (self.reviewer and self.disposition):
            raise ValueError("a resolution records the reviewer decision and the resulting disposition")
        if self.reopens_review_id is not None and self.state != "open":
            raise ValueError("only an open review reopens a candidate kept unresolved")
        if self.state == "open" and self.reopens_review_id is None and self.lifecycle_id not in (None,
                                                                                                 self.review_id):
            raise ValueError("a first open review starts its own lifecycle (lifecycle_id is its review id)")
        if self.origin == "generation_unresolved_completion" and self.resolution == "adjudicated_version":
            raise ValueError("an unresolved generation completion is never resolved into an annotation version; no "
                             "completion evidence is manufactured or accepted automatically")
        return self


# ------------------------------------------------------------------------------------------------ missingness


MISSINGNESS_STAGES = (
    "assigned", "generation_accepted", "generation_planned", "generation_unresolved", "generation_failed",
    "generation_deferred", "capture_complete", "capture_incomplete", "capture_failed", "capture_interrupted",
    "capture_unknown", "activation_complete", "activation_partial", "activation_absent", "storage_failed",
    "annotation_annotated", "annotation_pending", "annotation_abstained", "annotation_failed", "annotation_deferred",
    "annotation_uncertain", "alignment_unverified", "selection_conflict", "selection_basis_unverified",
    "eligible_primary", "eligible_auxiliary", "excluded_scientific", "excluded_sampling", "not_eligible",
    "positions_censored", "positions_uncertain", "positions_unresolved", "positions_ineligible",
    "positions_activation_unavailable", "activation_unavailable_layer",
    "retention_released_authorized")             # reserved: never produced in M6 (no release)


class MissingnessCell(ContractModel):
    # M6.1 (D-271): distinct outcomes (planned / unresolved / failed / deferred generation; capture vs storage;
    # uncertainty, unresolved, censoring and abstention; scientific vs sampling exclusion; authorized disposition)
    stage: Literal[MISSINGNESS_STAGES]  # type: ignore[valid-type]
    research_role: str
    count: NonNegStrictInt
    trace_ids_sha256: Sha256Hex
    unit: Literal["assignments", "traces", "questions", "leakage_groups", "positions", "events"] = "traces"
    task: Optional[str] = None
    horizon_tokens: Optional[int] = None
    layer: Optional[int] = None
    evidence_sha256: Optional[Sha256Hex] = None      # digest of the evidence references behind the count
    # M6.2 (D-283): explicit evidence availability ("unavailable": no evidence references were supplied)
    evidence_status: Optional[Literal["recorded", "unavailable"]] = None

    @model_validator(mode="after")
    def _check_evidence(self) -> "MissingnessCell":
        if self.evidence_status is not None and (self.evidence_status == "recorded") != (
                self.evidence_sha256 is not None):
            raise ValueError("evidence_status is 'recorded' exactly when an evidence digest is present")
        return self


@register_record
class MissingnessReport(Record):
    schema_name: Literal["missingness_report"] = "missingness_report"
    schema_version: Literal[1] = 1

    report_id: str = Field(pattern=r"^mrep_[0-9a-f]{24}$")
    protocol_id: str
    annotation_selection_id: Optional[str] = None
    cells: list[MissingnessCell]
    by_quota_class: dict[str, dict[str, int]] = {}
    notes: list[str] = []
    created_at: datetime
    provenance: RecordProvenance

    _ts = field_validator("created_at")(_aware)
