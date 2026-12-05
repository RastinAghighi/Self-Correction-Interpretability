"""Research-role assignment contracts (M1; D-137, D-138).

Research roles say which *experimental population* a leakage group serves. They are assigned per leakage group,
before generation (outcome-blind), in a :class:`RoleAssignmentManifest` that references exactly one deduplication
release (Q5). The manifest is versioned: a later version (e.g. an adaptive collection round) must preserve every
frozen evaluation assignment of its predecessor.

Relationship to the annotation lifecycle (D-120, D-161): ``LifecycleRole`` (calibration, judge development,
independent acceptance, …) partitions items for *judge evaluation*; research roles partition questions for the
*classifier corpus and natural populations*. They stay two separate dimensions. A group's lifecycle exposure is
established from authoritative, versioned :class:`~selfcorr.contracts.annotation_lifecycle.EvaluationPartition`
records bound to the manifest (``lifecycle_evidence``), never from a user-populated list alone, and is checked at
leakage-group level by :func:`check_lifecycle_compatibility` (:func:`lifecycle_compatibility` holds the approved
policy). Compatibility never establishes scientific eligibility.

Role compatibility (D-138, D-162): within one leakage group only training and the natural training activation
reservoir may coexist. A balanced final evaluation may instead be a *derived, predefined subset* of a frozen natural
final evaluation (:class:`DerivedEvaluationPopulation`), recorded as overlapping and never as an independent
replication; fully independent, group-disjoint balanced and natural evaluations remain supported.

Manifest identity binds the complete assignment content (roles, members, lifecycle exposure, protection, selection
basis, assignment version), the allocation policy, the predecessor and the bound lifecycle evidence.
"""

from __future__ import annotations

import re
from typing import Literal, Optional, Sequence

from pydantic import Field, model_validator

from ..errors import SchemaError
from ..storage.ids import artifact_id, content_digest
from datetime import datetime

from .annotation_lifecycle import DEVELOPMENT_ROLES, EvaluationPartition, LifecycleRole
from .base import ContractModel, Record, register_record
from .common import NonNegStrictInt, PosStrictInt, RecordProvenance, Sha256Hex, StrictBool
from .pool import CQ_PATTERN, DREL_PATTERN, LG_PATTERN, DedupReleaseManifest, LeakageGroup

ResearchRole = Literal[
    "training",
    "development_validation",
    "balanced_final_evaluation",
    "natural_calibration",
    "natural_final_evaluation",
    "natural_training_reservoir",
    "independent_confirmation",
    "protected_external_evaluation",
    "excluded",
]
RESEARCH_ROLES: tuple[str, ...] = ResearchRole.__args__  # type: ignore[attr-defined]

# Approved compatible overlap (one group may serve both roles and share traces and activation artifacts).
COMPATIBLE_ROLE_PAIRS: frozenset[frozenset[str]] = frozenset({frozenset({"training", "natural_training_reservoir"})})
# Roles that may receive adaptive-collection (training-only) assignments.
TRAINING_COLLECTION_ROLES = frozenset({"training", "natural_training_reservoir"})
# Assignments in these roles are frozen: no later manifest version may change them.
FROZEN_ROLES = frozenset({"balanced_final_evaluation", "natural_final_evaluation", "independent_confirmation",
                          "protected_external_evaluation"})
# Natural populations must be selected before any reasoning outcome is observed.
NATURAL_ROLES = frozenset({"natural_calibration", "natural_final_evaluation", "natural_training_reservoir"})
# Independent final classifier evaluation populations.
FINAL_EVALUATION_ROLES = frozenset({"balanced_final_evaluation", "natural_final_evaluation", "independent_confirmation"})
ROLE_MF_PATTERN = r"^rolemf_[0-9a-f]{24}$"
DPOP_PATTERN = r"^dpop_[0-9a-f]{24}$"

# -- annotation lifecycle compatibility (D-161) -----------------------------------------------------------------------
# Statuses: "compatible_pending_eligibility" (allowed; scientific eligibility and annotation quality are still
# required separately), "prohibited", "undecided" (no recorded decision: compatibility stays unestablished).
LifecycleCompatibility = Literal["compatible_pending_eligibility", "prohibited", "undecided"]
JUDGE_EVALUATION_LIFECYCLE_ROLES = frozenset({"independent_acceptance", "rare_event_challenge"})


def lifecycle_compatibility(lifecycle_role: str, research_role: str) -> str:
    """Approved policy (D-161). Context-dependent pairs without a recorded decision are ``undecided``."""
    if lifecycle_role == "excluded" or research_role == "excluded":
        return "compatible_pending_eligibility"
    if lifecycle_role == "protected_diagnostic":
        return "compatible_pending_eligibility" if research_role == "protected_external_evaluation" else "prohibited"
    if lifecycle_role in DEVELOPMENT_ROLES:
        if research_role == "training":
            return "compatible_pending_eligibility"     # reuse allowed if eligible; development history kept
        if research_role in FINAL_EVALUATION_ROLES or research_role == "protected_external_evaluation":
            return "prohibited"                         # never in independent final classifier evaluation
        return "undecided"                              # development validation, calibration, SAE reservoir
    if lifecycle_role == "independent_acceptance":
        if research_role in ("training", "natural_training_reservoir"):
            return "prohibited"                         # protected from classifier and SAE training by default
        return "undecided"
    if lifecycle_role == "rare_event_challenge":
        # A frozen judge-evaluation role (not development): no recorded decision for classifier populations.
        return "undecided"
    return "undecided"  # pragma: no cover - every LifecycleRole is handled above


def roles_compatible(a: str, b: str) -> bool:
    return a == b or frozenset({a, b}) in COMPATIBLE_ROLE_PAIRS


class RoleAssignment(ContractModel):
    leakage_group_id: str = Field(pattern=LG_PATTERN)
    canonical_question_ids: list[str] = Field(min_length=1)
    roles: list[ResearchRole] = Field(min_length=1)
    lifecycle_roles: list[LifecycleRole] = []
    protected: StrictBool
    selection_basis: Literal["outcome_blind", "outcome_dependent"]
    assigned_in_version: PosStrictInt

    @model_validator(mode="after")
    def _check(self) -> "RoleAssignment":
        if any(not re.fullmatch(CQ_PATTERN, q) for q in self.canonical_question_ids):
            raise ValueError("canonical_question_ids must be canonical question identifiers")
        if len(set(self.canonical_question_ids)) != len(self.canonical_question_ids):
            raise ValueError("duplicate canonical question in one assignment")
        if len(set(self.roles)) != len(self.roles):
            raise ValueError("duplicate role")
        if len(set(self.lifecycle_roles)) != len(self.lifecycle_roles) or "excluded" in self.lifecycle_roles:
            raise ValueError("lifecycle_roles lists each exposure once ('excluded' is no exposure)")
        for lr in self.lifecycle_roles:
            for rr in self.roles:
                if lifecycle_compatibility(lr, rr) == "prohibited":
                    raise ValueError(f"lifecycle exposure {lr!r} is incompatible with research role {rr!r} (D-161)")
        for i, a in enumerate(self.roles):
            for b in self.roles[i + 1:]:
                if not roles_compatible(a, b):
                    raise ValueError(f"roles {a!r} and {b!r} are incompatible within one leakage group")
        if "excluded" in self.roles and len(self.roles) > 1:
            raise ValueError("'excluded' cannot be combined with other roles")
        if self.protected and set(self.roles) - {"protected_external_evaluation", "excluded"}:
            raise ValueError("a protected group may only be protected_external_evaluation or excluded")
        if not self.protected and "protected_external_evaluation" in self.roles:
            raise ValueError("protected_external_evaluation is reserved for protected groups")
        if set(self.roles) & NATURAL_ROLES and self.selection_basis != "outcome_blind":
            raise ValueError("natural populations must be selected independently of observed reasoning outcomes")
        if self.selection_basis != "outcome_blind":
            raise ValueError("research roles are assigned before generation (outcome-blind, D-137)")
        return self

    @property
    def frozen(self) -> bool:
        return bool(set(self.roles) & FROZEN_ROLES)


class AllocationPolicyRef(ContractModel):
    policy_id: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    method: Literal["seeded_group_hash", "stratified_seeded_group_hash", "explicit_list", "test_fixture"]
    stratification_keys: list[str] = []
    seed: Optional[NonNegStrictInt] = None
    config_sha256: Optional[Sha256Hex] = None

    @model_validator(mode="after")
    def _check(self) -> "AllocationPolicyRef":
        if self.method in ("seeded_group_hash", "stratified_seeded_group_hash") and self.seed is None:
            raise ValueError("a seeded allocation records its seed")
        if (self.method == "stratified_seeded_group_hash") != bool(self.stratification_keys):
            raise ValueError("stratification keys are given exactly for stratified allocation")
        return self


def _assignment_payload(a: RoleAssignment, *, include_lifecycle: bool = True) -> dict:
    data = a.model_dump(mode="json")
    data["canonical_question_ids"] = sorted(data["canonical_question_ids"])
    data["roles"] = sorted(data["roles"])
    data["lifecycle_roles"] = sorted(data["lifecycle_roles"])
    if not include_lifecycle:
        del data["lifecycle_roles"]
    return data


def frozen_assignment_digest(assignments: Sequence[RoleAssignment]) -> str:
    """Immutable part of every frozen assignment (members, roles, protection, selection basis, assigned version).
    Lifecycle exposure is excluded on purpose: a later, newly recorded exposure is history, not a rewrite; it is
    bound into the manifest identity and checked by :func:`check_lifecycle_compatibility`."""
    frozen = sorted((_assignment_payload(a, include_lifecycle=False) for a in assignments if a.frozen),
                    key=lambda x: x["leakage_group_id"])
    return content_digest({"frozen": frozen})


class LifecycleEvidenceRef(ContractModel):
    """A versioned reference to the authoritative lifecycle partition consulted for this manifest."""

    partition_id: str = Field(min_length=1)
    partition_sha256: Sha256Hex                         # content digest of the EvaluationPartition record


def partition_digest(partition: EvaluationPartition) -> str:
    return content_digest(partition.to_dict())


def role_manifest_id(dedup_release_id: str, version: int, policy: AllocationPolicyRef,
                     assignments: Sequence[RoleAssignment], *, previous_manifest_id: Optional[str] = None,
                     lifecycle_evidence: Sequence[LifecycleEvidenceRef] = (), validation_state: str = "draft") -> str:
    """Content-derived: binds every scientifically consequential field (M1.1)."""
    rows = sorted((_assignment_payload(a) for a in assignments), key=lambda x: x["leakage_group_id"])
    return artifact_id("role_manifest", {
        "release": dedup_release_id, "version": version, "previous": previous_manifest_id,
        "policy": policy.model_dump(mode="json"), "assignments": rows, "validation_state": validation_state,
        "lifecycle_evidence": sorted([e.partition_id, e.partition_sha256] for e in lifecycle_evidence)})


@register_record
class RoleAssignmentManifest(Record):
    schema_name: Literal["role_assignment_manifest"] = "role_assignment_manifest"
    schema_version: Literal[1] = 1

    manifest_id: str = Field(pattern=ROLE_MF_PATTERN)
    dedup_release_id: str = Field(pattern=DREL_PATTERN)
    version: PosStrictInt
    previous_manifest_id: Optional[str] = Field(default=None, pattern=ROLE_MF_PATTERN)
    policy: AllocationPolicyRef
    assignments: list[RoleAssignment] = Field(min_length=1)
    frozen_assignments_sha256: Sha256Hex
    validation_state: Literal["draft", "validated", "rejected"]
    lifecycle_evidence: list[LifecycleEvidenceRef] = []   # empty = no authoritative lifecycle evidence bound
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "RoleAssignmentManifest":
        if (self.version == 1) != (self.previous_manifest_id is None):
            raise ValueError("version 1 has no predecessor; later versions name theirs")
        groups = [a.leakage_group_id for a in self.assignments]
        if len(groups) != len(set(groups)):
            raise ValueError("a leakage group is assigned once per manifest (roles are per group, never split)")
        seen: dict[str, str] = {}
        for a in self.assignments:
            for q in a.canonical_question_ids:
                if q in seen:
                    raise ValueError(f"{q} assigned under two leakage groups ({seen[q]}, {a.leakage_group_id})")
                seen[q] = a.leakage_group_id
            if a.assigned_in_version > self.version:
                raise ValueError("an assignment cannot come from a later manifest version")
        if self.frozen_assignments_sha256 != frozen_assignment_digest(self.assignments):
            raise ValueError("frozen_assignments_sha256 does not match the frozen assignments")
        refs = [e.partition_id for e in self.lifecycle_evidence]
        if len(refs) != len(set(refs)):
            raise ValueError("each lifecycle partition is referenced once")
        expected = role_manifest_id(self.dedup_release_id, self.version, self.policy, self.assignments,
                                    previous_manifest_id=self.previous_manifest_id,
                                    lifecycle_evidence=self.lifecycle_evidence, validation_state=self.validation_state)
        if self.manifest_id != expected:
            raise ValueError(f"manifest_id must be derived from the manifest content ({expected})")
        if self.policy.method == "test_fixture" and self.provenance.namespace == "scientific":
            raise ValueError("test-fixture allocation is confined to the test namespace")
        return self

    def roles_of(self, canonical_question_id: str) -> tuple[str, ...]:
        a = self.assignment_of(canonical_question_id)
        return tuple(a.roles) if a is not None else ()

    def assignment_of(self, canonical_question_id: str) -> Optional[RoleAssignment]:
        for a in self.assignments:
            if canonical_question_id in a.canonical_question_ids:
                return a
        return None

    def group(self, leakage_group_id: str) -> Optional[RoleAssignment]:
        return next((a for a in self.assignments if a.leakage_group_id == leakage_group_id), None)


# -- cross-record validators ----------------------------------------------------------------------------------------


def check_manifest_against_release(manifest: RoleAssignmentManifest, release: DedupReleaseManifest,
                                   groups: Sequence[LeakageGroup]) -> None:
    """The manifest references this release; every group of the release is assigned exactly once with its exact
    members; protection matches the group; a scientific manifest needs a complete validated scientific release."""
    if manifest.dedup_release_id != release.release_id:
        raise SchemaError(f"{manifest.manifest_id} references release {manifest.dedup_release_id}, "
                          f"not {release.release_id}")
    if manifest.provenance.namespace == "scientific" and not release.is_complete_scientific_release:
        raise SchemaError("a scientific role assignment needs a complete, validated scientific dedup release")
    by_group = {g.leakage_group_id: g for g in groups}
    if any(g.dedup_release_id != release.release_id for g in groups):
        raise SchemaError("groups from another release were supplied")
    assigned = {a.leakage_group_id: a for a in manifest.assignments}
    unknown = sorted(set(assigned) - set(by_group))
    missing = sorted(set(by_group) - set(assigned))
    if unknown or missing:
        raise SchemaError(f"assignment coverage differs from the release: unknown groups {unknown}, "
                          f"unassigned groups {missing}")
    for gid, a in assigned.items():
        g = by_group[gid]
        if sorted(a.canonical_question_ids) != g.members:
            raise SchemaError(f"{gid}: assignment members differ from the leakage group (a group is never split)")
        if a.protected != g.protected:
            raise SchemaError(f"{gid}: assignment protection differs from the group")


def check_frozen_assignments_preserved(previous: RoleAssignmentManifest, current: RoleAssignmentManifest) -> None:
    """A later manifest version (e.g. an adaptive round) keeps the release, chains to its predecessor, leaves every
    frozen evaluation assignment unchanged (members, roles, protection, selection basis, assigned version) and never
    removes recorded lifecycle exposure; no group may move into or out of a frozen role. Newly recorded exposure is
    allowed (history) but must pass :func:`check_lifecycle_compatibility` again."""
    if current.dedup_release_id != previous.dedup_release_id:
        raise SchemaError("a new manifest version must reference the same dedup release")
    if current.previous_manifest_id != previous.manifest_id or current.version != previous.version + 1:
        raise SchemaError("manifest versions must chain (previous_manifest_id, version + 1)")
    old = {a.leakage_group_id: a for a in previous.assignments}
    new = {a.leakage_group_id: a for a in current.assignments}
    for gid in sorted(set(old) - set(new)):
        raise SchemaError(f"{gid}: a group cannot disappear from a later manifest version")
    for gid, a in old.items():
        b = new[gid]
        if a.frozen and _assignment_payload(a, include_lifecycle=False) != _assignment_payload(b, include_lifecycle=False):
            raise SchemaError(f"{gid}: frozen evaluation assignment {sorted(a.roles)} was changed")
        if b.frozen and not a.frozen:
            raise SchemaError(f"{gid}: a group cannot become a frozen evaluation group in a later version")
        if set(a.lifecycle_roles) - set(b.lifecycle_roles):
            raise SchemaError(f"{gid}: recorded lifecycle exposure {sorted(a.lifecycle_roles)} cannot be removed")
        if a.protected != b.protected:
            raise SchemaError(f"{gid}: protection status cannot change for the same release")
    for gid in set(new) - set(old):
        raise SchemaError(f"{gid}: a later version cannot add groups the release did not assign before")


def check_lifecycle_compatibility(manifest: RoleAssignmentManifest,
                                  partitions: Sequence[EvaluationPartition]) -> dict:
    """Group-level lifecycle compatibility from authoritative evidence (D-161).

    Raises :class:`SchemaError` for prohibited combinations (from evidence or declarations), for declarations that
    differ from the evidence, and for tampered evidence. Returns a report whose ``established`` is True only when the
    bound evidence is complete, attributable to the release's leakage groups and contains no undecided pair.
    Compatibility never establishes scientific eligibility or annotation quality."""
    blockers: list[str] = []
    refs = {e.partition_id: e.partition_sha256 for e in manifest.lifecycle_evidence}
    supplied = {p.partition_id: p for p in partitions}
    if not refs:
        blockers.append("no authoritative lifecycle evidence is bound to the manifest")
    for pid, digest in refs.items():
        p = supplied.get(pid)
        if p is None:
            blockers.append(f"bound lifecycle partition {pid} was not supplied")
        elif partition_digest(p) != digest:
            raise SchemaError(f"lifecycle partition {pid} differs from the version bound to the manifest "
                              "(record the new exposure in a new manifest version and revalidate)")
    unbound = sorted(set(supplied) - set(refs))
    if unbound:
        blockers.append(f"lifecycle partitions {unbound} are not bound to this manifest version: revalidation needed")
    by_group = {a.leakage_group_id: a for a in manifest.assignments}
    group_of_question = {q: a.leakage_group_id for a in manifest.assignments for q in a.canonical_question_ids}
    exposure: dict[str, set[str]] = {g: set() for g in by_group}
    for pid in refs:
        p = supplied.get(pid)
        if p is None:
            continue
        release_bound = p.near_duplicate_protection == "final_dedup_release" and \
            p.dedup_release_id == manifest.dedup_release_id
        for e in p.entries:
            if e.role == "excluded":
                continue
            gid = e.duplicate_group_id if (release_bound and e.duplicate_group_id in by_group) else \
                group_of_question.get(e.source_ids.get("canonical_question_id", ""))
            if gid is None:
                blockers.append(f"lifecycle item {e.item_id} ({e.role}) cannot be attributed to a leakage group of "
                                f"release {manifest.dedup_release_id}")
                continue
            exposure[gid].add(e.role)
    evidence_complete = bool(refs) and not blockers
    groups: dict[str, dict] = {}
    for gid, a in by_group.items():
        declared = set(a.lifecycle_roles)
        seen = declared | exposure[gid]
        statuses = {f"{lr}/{rr}": lifecycle_compatibility(lr, rr) for lr in sorted(seen) for rr in sorted(a.roles)}
        bad = [k for k, v in statuses.items() if v == "prohibited"]
        if bad:
            raise SchemaError(f"{gid}: lifecycle exposure incompatible with research roles {bad} (enforced for every "
                              "member of the leakage group)")
        if evidence_complete and declared != exposure[gid]:
            raise SchemaError(f"{gid}: declared lifecycle roles {sorted(declared)} differ from the authoritative "
                              f"evidence {sorted(exposure[gid])}")
        undecided = [k for k, v in statuses.items() if v == "undecided"]
        if undecided:
            blockers.append(f"{gid}: no recorded decision for {undecided}")
        groups[gid] = {"lifecycle_exposure": sorted(seen), "research_roles": sorted(a.roles), "pairs": statuses}
    return {"established": not blockers, "blockers": blockers, "groups": groups,
            "scientific_eligibility": "not_established_by_lifecycle_compatibility"}


ORDINARY_RESEARCH_EXEMPT = frozenset({"excluded", "protected_external_evaluation"})


def check_pool_eligibility(manifest: RoleAssignmentManifest, questions: Sequence) -> None:
    """M2.1 (C1, D-184): every member of a group assigned an ordinary research role must be a canonical question with
    ``pool_status == "eligible"`` in the referenced release. Quarantined (e.g. unresolved reference disagreement),
    pending and excluded members make the whole leakage group unavailable for ordinary research roles (an eligible
    member cannot conceal an ineligible sibling). Only ``excluded`` and, for protected groups,
    ``protected_external_evaluation`` are exempt; that assignment does not establish downstream evaluation
    requirements (reference correctness, final-evaluation eligibility) for its members."""
    status = {q.canonical_question_id: q.pool_status for q in questions}
    for a in manifest.assignments:
        ordinary = set(a.roles) - ORDINARY_RESEARCH_EXEMPT
        if not ordinary:
            continue
        bad = sorted(f"{q}={status.get(q, 'unknown')}" for q in a.canonical_question_ids if status.get(q) != "eligible")
        if bad:
            raise SchemaError(f"{a.leakage_group_id}: roles {sorted(ordinary)} assigned to a group with ineligible "
                              f"members {bad} (D-184)")


def check_role_isolation(manifest: RoleAssignmentManifest, groups: Sequence[LeakageGroup]) -> None:
    """No leakage group is split across assignments (questions of one group under several assignments)."""
    owner = {m: g.leakage_group_id for g in groups for m in g.members}
    for a in manifest.assignments:
        for q in a.canonical_question_ids:
            if owner.get(q) != a.leakage_group_id:
                raise SchemaError(f"{q} belongs to leakage group {owner.get(q)} but is assigned under "
                                  f"{a.leakage_group_id}")


# -- derived evaluation populations (D-162) --------------------------------------------------------------------------

PERMITTED_SELECTION_INPUTS = frozenset({"annotation_class_labels", "trace_population", "leakage_group_id",
                                        "stratification_metadata", "random_seed"})
FORBIDDEN_SELECTION_INPUTS = frozenset({"classifier_predictions", "classifier_scores", "classifier_errors",
                                        "classifier_performance", "intervention_outcomes", "steering_outcomes"})
LABEL_INPUTS = frozenset({"annotation_class_labels", "trace_population"})


class DerivedSelectionPolicy(ContractModel):
    """A subset-selection policy fixed before membership is selected. Annotation-derived class labels may balance
    classes; classifier outputs or performance and intervention outcomes may never choose examples."""

    policy_id: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    selection_inputs: list[str] = Field(min_length=1)
    label_source: Optional[str] = None               # annotation methodology / rubric / label-policy version
    seed: Optional[NonNegStrictInt] = None
    frozen_at: datetime

    @model_validator(mode="after")
    def _check(self) -> "DerivedSelectionPolicy":
        if self.frozen_at.tzinfo is None or self.frozen_at.utcoffset() is None:
            raise ValueError("timestamps must be timezone-aware")
        forbidden = sorted(set(self.selection_inputs) & FORBIDDEN_SELECTION_INPUTS)
        if forbidden:
            raise ValueError(f"selection inputs {forbidden} depend on classifier or intervention results (D-162)")
        unknown = sorted(set(self.selection_inputs) - PERMITTED_SELECTION_INPUTS)
        if unknown:
            raise ValueError(f"unknown selection inputs {unknown}; permitted {sorted(PERMITTED_SELECTION_INPUTS)}")
        if len(set(self.selection_inputs)) != len(self.selection_inputs):
            raise ValueError("duplicate selection input")
        if set(self.selection_inputs) & LABEL_INPUTS and not self.label_source:
            raise ValueError("annotation-derived labels name their annotation version / label source")
        if "random_seed" in self.selection_inputs and self.seed is None:
            raise ValueError("a seeded selection records its seed")
        return self


class DerivedMember(ContractModel):
    canonical_question_id: str = Field(pattern=CQ_PATTERN)
    leakage_group_id: str = Field(pattern=LG_PATTERN)
    trace_ids: list[str] = []                       # trace/event-level sampling inside the selected question


def derived_population_id(parent_manifest_id: str, parent_version: int, dedup_release_id: str,
                          policy: DerivedSelectionPolicy) -> str:
    return artifact_id("derived_population", {"parent": parent_manifest_id, "version": parent_version,
                                              "release": dedup_release_id, "policy": policy.model_dump(mode="json")})


def membership_digest(members: Sequence[DerivedMember]) -> str:
    rows = sorted([m.canonical_question_id, m.leakage_group_id, sorted(m.trace_ids)] for m in members)
    return content_digest({"members": rows})


@register_record
class DerivedEvaluationPopulation(Record):
    """A balanced final evaluation derived as a predefined subset of a frozen natural final evaluation (D-162).

    Stages: ``policy_frozen`` (definition only, before annotation-based selection) and ``membership_frozen``
    (selected members with a membership digest). Overlapping evaluations are never independent replications."""

    schema_name: Literal["derived_evaluation_population"] = "derived_evaluation_population"
    schema_version: Literal[1] = 1

    population_id: str = Field(pattern=DPOP_PATTERN)
    derived_role: Literal["balanced_final_evaluation"] = "balanced_final_evaluation"
    parent_role: Literal["natural_final_evaluation"] = "natural_final_evaluation"
    relationship: Literal["nested_subset_of_parent"] = "nested_subset_of_parent"
    independent_of_parent: Literal[False] = False
    parent_manifest_id: str = Field(pattern=ROLE_MF_PATTERN)
    parent_manifest_version: PosStrictInt
    dedup_release_id: str = Field(pattern=DREL_PATTERN)
    selection_policy: DerivedSelectionPolicy
    stage: Literal["policy_frozen", "membership_frozen"]
    members: list[DerivedMember] = []
    membership_sha256: Optional[Sha256Hex] = None
    membership_frozen_at: Optional[datetime] = None
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "DerivedEvaluationPopulation":
        if self.population_id != derived_population_id(self.parent_manifest_id, self.parent_manifest_version,
                                                        self.dedup_release_id, self.selection_policy):
            raise ValueError("population_id must be derived from the parent manifest, release and policy")
        if self.stage == "policy_frozen":
            if self.members or self.membership_sha256 or self.membership_frozen_at:
                raise ValueError("a policy-stage population has no membership yet")
        else:
            if not self.members or self.membership_sha256 is None or self.membership_frozen_at is None:
                raise ValueError("a frozen membership lists members, its digest and its freezing time")
            if self.membership_sha256 != membership_digest(self.members):
                raise ValueError("membership_sha256 does not match the members")
            if self.membership_frozen_at < self.selection_policy.frozen_at:
                raise ValueError("membership cannot be selected before its policy was frozen")
            qs = [m.canonical_question_id for m in self.members]
            if len(qs) != len(set(qs)):
                raise ValueError("a question appears twice in the derived population")
        return self


def check_derived_population(population: DerivedEvaluationPopulation, parent: RoleAssignmentManifest) -> None:
    """Every member belongs to the parent natural final evaluation of the exact parent manifest version and release;
    a subset of a group's questions is allowed. Training and calibration are excluded by role compatibility."""
    if population.parent_manifest_id != parent.manifest_id or population.parent_manifest_version != parent.version:
        raise SchemaError("derived population references a different parent manifest or version")
    if population.dedup_release_id != parent.dedup_release_id:
        raise SchemaError("derived population references a different dedup release")
    for m in population.members:
        a = parent.assignment_of(m.canonical_question_id)
        if a is None or a.leakage_group_id != m.leakage_group_id:
            raise SchemaError(f"{m.canonical_question_id} is not a member of the parent population in group "
                              f"{m.leakage_group_id}")
        if "natural_final_evaluation" not in a.roles or not a.frozen:
            raise SchemaError(f"{m.canonical_question_id}: parent group roles {sorted(a.roles)} are not the frozen "
                              "natural final evaluation")


def check_derived_membership_unchanged(earlier: DerivedEvaluationPopulation,
                                       later: DerivedEvaluationPopulation) -> None:
    if earlier.population_id != later.population_id:
        raise SchemaError("different derived populations")
    if earlier.stage == "membership_frozen" and (later.stage != "membership_frozen"
                                                 or later.membership_sha256 != earlier.membership_sha256):
        raise SchemaError("a frozen derived membership cannot change")
