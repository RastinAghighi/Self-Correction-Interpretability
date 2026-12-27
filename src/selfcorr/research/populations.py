"""Research populations over task eligibility (M6-D5; D-250).

* every member's research role must be one of the population kind's roles (fail closed); a trace of a frozen
  evaluation role can never enter a training population, nor training traces an evaluation population;
* annotation-lifecycle exposure (D-161), established from authoritative ``EvaluationPartition`` records via
  :func:`lifecycle_exposure_from_partitions` and supplied explicitly: annotation-development groups never enter a
  final evaluation; independent judge-acceptance groups never enter classifier or SAE training; an unknown lifecycle
  role fails closed;
* natural populations are the eligible traces as collected (no outcome-based selection);
* ``trace_balanced_training`` weights each member trace equally (the per-position weights inside a trace sum to 1,
  as :func:`~selfcorr.annotation.labels.trace_balanced_weights`);
* the BALANCED FINAL EVALUATION is a nested, non-independent subset of the frozen natural final evaluation: its
  policy (selection inputs limited to annotation class labels, leakage group and seed; quotas supplied by the caller)
  is frozen BEFORE membership is drawn, membership is drawn by seeded hash order inside each class, and it is
  recorded both as the existing :class:`~selfcorr.contracts.roles.DerivedEvaluationPopulation` and as a research
  population naming it. Classifier outputs never enter (the contract refuses them, D-162). Pending annotations are
  not a class.

M6.1 (D-266):

* lifecycle compatibility REUSES the approved pair policy :func:`~selfcorr.contracts.roles.lifecycle_compatibility`
  for the research role the population uses: a ``prohibited`` or ``undecided`` pair refuses the member (the M6
  simplified rule admitted undecided pairs such as rare-event-challenge groups in training);
* exposure is a :class:`LifecycleExposure` bound to ONE role manifest: built from the manifest's bound partitions
  through :func:`~selfcorr.contracts.roles.check_lifecycle_compatibility` (evidence that is missing, unbound or not
  attributable refuses - missing evidence is never read as "no exposure"), or an explicitly labelled
  ``unvalidated_fixture_assertion`` for offline fixtures, which every population records;
* every member is validated against that manifest (its group, research role and canonical question) and one
  accepted trace per canonical question; one annotation selection per population;
* the balanced final evaluation's complete DEFINITION (exact parent population and its membership, annotation
  selection, task/horizon, class quotas, label source, seed) is frozen into the policy stage before selection;
  membership drawing recomputes the definition and refuses any difference, so one frozen policy cannot authorize a
  different definition. Quotas remain caller-supplied (no numeric defaults).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Mapping, Optional, Sequence

from ..contracts.common import RecordProvenance
from ..contracts.purpose import require_population_scope
from ..contracts.research import (POPULATION_ROLE, PolicyRef, PopulationMember, ResearchPopulationRecord,
                                  TaskEligibilityRecord, population_digest)
from ..contracts.annotation_lifecycle import DEVELOPMENT_ROLES
from ..contracts.roles import (DerivedEvaluationPopulation, DerivedMember, DerivedSelectionPolicy,
                               check_derived_population, check_lifecycle_compatibility, derived_population_id,
                               lifecycle_compatibility, membership_digest)
from ..errors import ConfigError, SafetyGateError
from ..storage.ids import artifact_id, content_digest


class PopulationRefused(SafetyGateError):
    pass


TRAINING_KINDS = frozenset({"natural_training", "trace_balanced_training", "oversampled_training"})
FINAL_EVALUATION_KINDS = frozenset({"natural_final_evaluation", "balanced_final_evaluation"})
ACCEPTANCE_PROTECTED = frozenset({"independent_acceptance", "protected_diagnostic"})
KNOWN_LIFECYCLE = frozenset(DEVELOPMENT_ROLES | {"independent_acceptance", "rare_event_challenge",
                                                 "protected_diagnostic", "excluded"})


USAGE_ROLE = {"natural_training": "training", "trace_balanced_training": "training",
              "oversampled_training": "training", "sae_reservoir": "natural_training_reservoir",
              "natural_calibration": "natural_calibration", "natural_final_evaluation": "natural_final_evaluation",
              "balanced_final_evaluation": "balanced_final_evaluation",
              "development_validation": "development_validation"}


@dataclass(frozen=True)
class LifecycleExposure:
    """Lifecycle exposure of every leakage group of ONE role manifest. ``groups[g]`` is the established exposure
    (an empty set is established ABSENCE of exposure); a group missing from ``groups`` is not part of the manifest."""

    manifest_id: str
    dedup_release_id: str
    basis: str                                    # "authoritative_partitions" | "unvalidated_fixture_assertion"
    groups: Mapping[str, frozenset]
    group_roles: Mapping[str, frozenset]
    group_questions: Mapping[str, frozenset]
    evidence: tuple = ()
    reason: str = ""

    @property
    def digest(self) -> str:
        return content_digest({"manifest": self.manifest_id, "basis": self.basis, "evidence": list(self.evidence),
                               "groups": {g: sorted(v) for g, v in sorted(self.groups.items())}})

    @property
    def scientific(self) -> bool:
        return self.basis == "authoritative_partitions"

    @classmethod
    def from_manifest(cls, manifest, partitions: Sequence) -> "LifecycleExposure":
        """Authoritative exposure through the M1.1 check. Prohibited or tampered evidence raises there; incomplete,
        unbound or unattributable evidence refuses here (undecided pairs are judged per population usage)."""
        rep = check_lifecycle_compatibility(manifest, partitions)
        evidence_blockers = [b for b in rep["blockers"] if "no recorded decision" not in b]
        if evidence_blockers:
            raise PopulationRefused("lifecycle exposure is not established: " + "; ".join(evidence_blockers))
        return cls(manifest_id=manifest.manifest_id, dedup_release_id=manifest.dedup_release_id,
                   basis="authoritative_partitions",
                   groups={g: frozenset(v["lifecycle_exposure"]) for g, v in rep["groups"].items()},
                   group_roles={a.leakage_group_id: frozenset(a.roles) for a in manifest.assignments},
                   group_questions={a.leakage_group_id: frozenset(a.canonical_question_ids)
                                    for a in manifest.assignments},
                   evidence=tuple(sorted((e.partition_id, e.partition_sha256) for e in manifest.lifecycle_evidence)))

    @classmethod
    def unvalidated_fixture(cls, manifest, *, reason: str,
                            exposure: Optional[Mapping[str, set]] = None) -> "LifecycleExposure":
        """An explicitly UNVALIDATED assertion for offline fixtures (no authoritative partitions exist). Recorded in
        every population built with it; never scientific evidence. Declared manifest exposure is kept."""
        if not reason:
            raise ConfigError("an unvalidated lifecycle assertion states why")
        groups = {a.leakage_group_id: frozenset(a.lifecycle_roles) | frozenset((exposure or {}).get(
            a.leakage_group_id, ())) for a in manifest.assignments}
        unknown = sorted(set(exposure or {}) - set(groups))
        if unknown:
            raise PopulationRefused(f"asserted exposure names groups outside the manifest: {unknown}")
        return cls(manifest_id=manifest.manifest_id, dedup_release_id=manifest.dedup_release_id,
                   basis="unvalidated_fixture_assertion", groups=groups,
                   group_roles={a.leakage_group_id: frozenset(a.roles) for a in manifest.assignments},
                   group_questions={a.leakage_group_id: frozenset(a.canonical_question_ids)
                                    for a in manifest.assignments}, reason=reason)


def lifecycle_exposure_from_partitions(partitions: Sequence, group_of: Mapping[str, str]) -> dict[str, set[str]]:
    """leakage group -> lifecycle roles its items were exposed to, from authoritative ``EvaluationPartition``
    records. ``group_of`` maps a partition item's problem-group key to the leakage group (bound by the caller)."""
    out: dict[str, set[str]] = {}
    for part in partitions:
        for e in part.entries:
            g = group_of.get(e.problem_group)
            if g is None:
                raise PopulationRefused(f"partition group {e.problem_group} has no bound leakage group: compatibility "
                                        "is unestablished")
            out.setdefault(g, set()).add(e.role)
    return out


def check_lifecycle(kind: str, eligibilities: Sequence, exposure: LifecycleExposure) -> None:
    """D-161 group-level lifecycle compatibility for the research role ``kind`` uses (approved pair policy);
    ``prohibited`` and ``undecided`` both refuse; unknown roles and groups fail closed."""
    if not isinstance(exposure, LifecycleExposure):
        raise PopulationRefused("lifecycle exposure must be a LifecycleExposure bound to the role manifest (a bare "
                                "mapping cannot distinguish missing evidence from established absence)")
    usage = USAGE_ROLE[kind]
    for e in eligibilities:
        g = e.leakage_group_id
        if g not in exposure.groups:
            raise PopulationRefused(f"{g}: not a leakage group of role manifest {exposure.manifest_id}; its lifecycle "
                                    "exposure is unestablished")
        roles = set(exposure.groups[g])
        unknown = roles - KNOWN_LIFECYCLE
        if unknown:
            raise PopulationRefused(f"{g}: unknown lifecycle roles {sorted(unknown)} (fail closed)")
        for lr in sorted(roles):
            status = lifecycle_compatibility(lr, usage)
            if status == "prohibited":
                what = ("annotation-development exposure never enters independent final evaluation"
                        if lr in DEVELOPMENT_ROLES else
                        "independent judge-acceptance groups stay protected from classifier and SAE training"
                        if lr in ACCEPTANCE_PROTECTED else "prohibited")
                raise PopulationRefused(f"{g}: lifecycle {lr!r} with {usage!r} is prohibited: {what} (D-161)")
            if status != "compatible_pending_eligibility":
                raise PopulationRefused(f"{g}: lifecycle {lr!r} with {usage!r} is {status}: no recorded owner "
                                        "decision, compatibility is unestablished (D-161)")


def check_membership(eligibilities: Sequence, exposure: LifecycleExposure, *, role_manifest_id: str,
                     dedup_release_id: Optional[str] = None) -> None:
    """Every member belongs to the manifest: its group, research role and canonical question; one accepted trace
    per canonical question."""
    if role_manifest_id != exposure.manifest_id:
        raise PopulationRefused(f"population names manifest {role_manifest_id} but its lifecycle exposure is bound "
                                f"to {exposure.manifest_id}")
    if dedup_release_id is not None and dedup_release_id != exposure.dedup_release_id:
        raise PopulationRefused("population and role manifest name different deduplication releases")
    seen: dict = {}
    for e in eligibilities:
        g = e.leakage_group_id
        if g not in exposure.group_roles:
            raise PopulationRefused(f"{e.trace_id}: leakage group {g} is not in role manifest {exposure.manifest_id}")
        if e.research_role not in exposure.group_roles[g]:
            raise PopulationRefused(f"{e.trace_id}: research role {e.research_role} is not assigned to {g}")
        if e.canonical_question_id not in exposure.group_questions[g]:
            raise PopulationRefused(f"{e.trace_id}: question {e.canonical_question_id} is not a member of {g}")
        other = seen.setdefault(e.canonical_question_id, e.trace_id)
        if other != e.trace_id:
            raise PopulationRefused(f"{e.canonical_question_id}: two accepted traces ({other}, {e.trace_id}); one "
                                    "accepted trace per canonical question")


def _check_roles(kind: str, eligibilities: Sequence[TaskEligibilityRecord]) -> None:
    allowed = POPULATION_ROLE[kind]
    bad = sorted({e.research_role for e in eligibilities if e.research_role not in allowed})
    if bad:
        raise PopulationRefused(f"{kind} admits roles {list(allowed)} only; got traces of {bad}")


POPULATION_SCOPES = ("primary", "auxiliary_partial")


def _eligible(e: TaskEligibilityRecord, task: Optional[str], horizon: Optional[int], scopes) -> bool:
    bad = sorted(set(scopes) - set(POPULATION_SCOPES))
    if bad:                                          # M6.2 (D-272): never unverified / pending / semantic-only
        raise PopulationRefused(f"population scopes are {list(POPULATION_SCOPES)}, not {bad}")
    if e.scope not in scopes:
        return False
    if e.availability_basis not in ("verified_current", "retained_subset", "synthetic_fixture"):
        return False
    if task is None:
        return True
    c = e.cell(task, horizon)
    return c is not None and (c.positive.count + c.negative.count) > 0


def _record(kind, task, horizon, eligibilities, members, *, role_manifest_id, dedup_release_id, selection_id, policy,
            provenance, frozen_at, counts, **extra) -> ResearchPopulationRecord:
    sha = population_digest(members)
    pid = artifact_id("research_population", {"kind": kind, "task": task, "h": horizon, "manifest": role_manifest_id,
                                              "selection": selection_id, "policy": policy.model_dump(mode="json"),
                                              "members": sha})
    return ResearchPopulationRecord(population_id=pid, kind=kind, task=task, horizon_tokens=horizon,
                                    role_manifest_id=role_manifest_id, dedup_release_id=dedup_release_id,
                                    annotation_selection_id=selection_id, policy=policy, members=members,
                                    membership_sha256=sha, counts=counts, frozen_at=frozen_at,
                                    provenance=provenance, **extra)


def _selection_of(eligibilities) -> str:
    sels = {e.annotation_selection_id for e in eligibilities if e.annotation_selection_id}
    if len(sels) != 1:
        raise PopulationRefused(f"a population is built from ONE frozen annotation selection; got {sorted(sels)}")
    return sels.pop()


def natural_population(kind: str, eligibilities: Sequence[TaskEligibilityRecord], *, task: Optional[str] = None,
                       horizon: Optional[int] = None, role_manifest_id: str, dedup_release_id: str,
                       provenance: RecordProvenance, lifecycle_exposure: Mapping[str, set],
                       scopes=("primary",), frozen_at: Optional[datetime] = None) -> ResearchPopulationRecord:
    """``lifecycle_exposure`` is required (see :func:`lifecycle_exposure_from_partitions`)."""
    from .readiness import require_m6_operation

    require_m6_operation("offline_eligibility_and_populations", namespace=provenance.namespace,
                         synthetic=provenance.synthetic)
    if kind not in POPULATION_ROLE or kind == "balanced_final_evaluation":
        raise ConfigError(f"natural_population builds natural kinds, not {kind!r}")
    if kind == "oversampled_training":
        raise ConfigError("oversampled training needs an explicit owner-approved oversampling policy (none exists)")
    require_population_scope(eligibilities, provenance, what="eligibility")
    _check_roles(kind, eligibilities)
    _check_unique(eligibilities)
    check_membership(eligibilities, lifecycle_exposure if isinstance(lifecycle_exposure, LifecycleExposure)
                     else _refuse_mapping(), role_manifest_id=role_manifest_id, dedup_release_id=dedup_release_id)
    check_lifecycle(kind, eligibilities, lifecycle_exposure)
    chosen = [e for e in eligibilities if _eligible(e, task, horizon, scopes)]
    sel = _selection_of(chosen or eligibilities)
    w = (lambda e: 1.0) if kind == "trace_balanced_training" else (lambda e: None)
    members = [PopulationMember(trace_id=e.trace_id, canonical_question_id=e.canonical_question_id,
                                leakage_group_id=e.leakage_group_id, eligibility_id=e.eligibility_id, weight=w(e))
               for e in sorted(chosen, key=lambda e: e.trace_id)]
    counts = {"eligible_traces": len(members), "considered": len(eligibilities),
              "excluded_by_scope": sum(1 for e in eligibilities if e.scope not in scopes),
              "pending_annotation": sum(1 for e in eligibilities if e.scope == "pending_annotation")}
    if task is not None:
        counts["positive_positions"] = sum(e.cell(task, horizon).positive.count for e in chosen)
        counts["negative_positions"] = sum(e.cell(task, horizon).negative.count for e in chosen)
    policy = PolicyRef(policy_id=f"natural-{kind}", policy_version="v1-provisional", provisional=True,
                       params={"scopes": list(scopes), "lifecycle_basis": lifecycle_exposure.basis,
                               "lifecycle_exposure_sha256": lifecycle_exposure.digest})
    return _record(kind, task, horizon, eligibilities, members, role_manifest_id=role_manifest_id,
                   dedup_release_id=dedup_release_id, selection_id=sel, policy=policy, provenance=provenance,
                   frozen_at=frozen_at or datetime.now(timezone.utc), counts=counts)


def _refuse_mapping():
    raise PopulationRefused("lifecycle exposure must be a LifecycleExposure bound to the role manifest (a bare "
                            "mapping cannot distinguish missing evidence from established absence)")


def _check_unique(eligibilities) -> None:
    ids = [e.trace_id for e in eligibilities]
    if len(ids) != len(set(ids)):
        raise PopulationRefused("a trace appears more than once (one eligibility version per trace and population)")


def balanced_definition(*, parent_population: ResearchPopulationRecord, quotas: Mapping[str, int],
                        label_source: str, seed: int) -> dict:
    """The complete balanced-selection definition frozen before selection."""
    if not quotas or any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in quotas.values()):
        raise ConfigError("class quotas must be supplied explicitly as positive integers (no default; the owner "
                          "sets them)")
    return {"parent_population_id": parent_population.population_id,
            "parent_membership_sha256": parent_population.membership_sha256,
            "annotation_selection_id": parent_population.annotation_selection_id,
            "task": parent_population.task, "horizon_tokens": parent_population.horizon_tokens,
            "quotas": dict(sorted(quotas.items())), "label_source": label_source, "seed": seed,
            "selection_inputs": ["annotation_class_labels", "leakage_group_id", "random_seed"]}


def freeze_balanced_policy(*, parent_manifest, parent_population: ResearchPopulationRecord,
                           quotas: Mapping[str, int], label_source: str, seed: int, policy_id: str,
                           policy_version: str, provenance: RecordProvenance, frozen_at: Optional[datetime] = None
                           ) -> DerivedEvaluationPopulation:
    """Stage 1: the derived balanced evaluation's policy AND its complete definition (exact parent, annotation
    selection, quotas), frozen before any annotation-based selection. The definition digest is part of the frozen
    policy version, hence of the derived population id."""
    from .readiness import require_m6_operation

    require_m6_operation("offline_eligibility_and_populations", namespace=provenance.namespace,
                         synthetic=provenance.synthetic)
    if parent_population.kind != "natural_final_evaluation":
        raise PopulationRefused("the balanced final evaluation is nested in a natural final evaluation population")
    if parent_population.role_manifest_id != parent_manifest.manifest_id:
        raise PopulationRefused("the parent population was built from another role manifest")
    d = content_digest(balanced_definition(parent_population=parent_population, quotas=quotas,
                                           label_source=label_source, seed=seed))
    pol = DerivedSelectionPolicy(policy_id=policy_id, policy_version=f"{policy_version}+def.{d[:24]}",
                                 selection_inputs=["annotation_class_labels", "leakage_group_id", "random_seed"],
                                 label_source=label_source, seed=seed, frozen_at=frozen_at or datetime.now(timezone.utc))
    return DerivedEvaluationPopulation(
        population_id=derived_population_id(parent_manifest.manifest_id, parent_manifest.version,
                                            parent_manifest.dedup_release_id, pol),
        parent_manifest_id=parent_manifest.manifest_id, parent_manifest_version=parent_manifest.version,
        dedup_release_id=parent_manifest.dedup_release_id, selection_policy=pol, stage="policy_frozen",
        provenance=provenance)


def _order(seed: int, policy: str, trace_id: str) -> str:
    return hashlib.sha256(f"{seed}\x1f{policy}\x1f{trace_id}".encode()).hexdigest()


def balanced_final_evaluation(policy_stage: DerivedEvaluationPopulation, parent_population: ResearchPopulationRecord,
                              eligibilities: Sequence[TaskEligibilityRecord], *, parent_manifest,
                              quotas: Mapping[str, int], provenance: RecordProvenance,
                              lifecycle_exposure: LifecycleExposure, frozen_at: Optional[datetime] = None
                              ) -> tuple[DerivedEvaluationPopulation, ResearchPopulationRecord]:
    """Stage 2: draw the nested balanced subset of the natural final evaluation (one trace per question). The
    definition (parent, selection, quotas, label source, seed) must be exactly the frozen one."""
    from .readiness import require_m6_operation

    require_m6_operation("offline_eligibility_and_populations", namespace=provenance.namespace,
                         synthetic=provenance.synthetic)
    if parent_population.kind != "natural_final_evaluation":
        raise PopulationRefused("the balanced final evaluation is nested in a natural final evaluation population")
    if policy_stage.stage != "policy_frozen":
        raise PopulationRefused("membership is drawn from a policy-stage derived population")
    pol = policy_stage.selection_policy
    d = content_digest(balanced_definition(parent_population=parent_population, quotas=quotas,
                                           label_source=pol.label_source, seed=pol.seed))
    if not pol.policy_version.endswith(f"+def.{d[:24]}"):
        raise PopulationRefused("the balanced-selection definition (parent population, annotation selection, quotas, "
                                "label source or seed) differs from the one frozen in the policy stage")
    if policy_stage.parent_manifest_id != parent_manifest.manifest_id:
        raise PopulationRefused("the policy stage was frozen against another role manifest")
    by_id = {e.eligibility_id: e for e in eligibilities}
    members = [by_id[m.eligibility_id] for m in parent_population.members if m.eligibility_id in by_id]
    if len(members) != len(parent_population.members):
        raise PopulationRefused("eligibility records of the parent population are missing")
    require_population_scope(members, provenance, what="eligibility")
    if any(e.annotation_selection_id != parent_population.annotation_selection_id for e in members):
        raise PopulationRefused("a member's eligibility uses another annotation selection than the parent")
    check_membership(members, lifecycle_exposure, role_manifest_id=parent_population.role_manifest_id,
                     dedup_release_id=parent_population.dedup_release_id)
    check_lifecycle("balanced_final_evaluation", members, lifecycle_exposure)
    key = f"{pol.policy_id}/{pol.policy_version}"
    chosen: list[TaskEligibilityRecord] = []
    shortfall = {}
    seen_q: set = set()
    for cls, n in sorted(quotas.items()):
        pool = sorted((e for e in members if e.quota_class == cls), key=lambda e: _order(pol.seed, key, e.trace_id))
        take = []
        for e in pool:
            if len(take) == n:
                break
            if e.canonical_question_id in seen_q:
                continue
            take.append(e)
            seen_q.add(e.canonical_question_id)
        if len(take) < n:
            shortfall[cls] = n - len(take)
        chosen += take
    at = frozen_at or datetime.now(timezone.utc)
    dmembers = [DerivedMember(canonical_question_id=e.canonical_question_id, leakage_group_id=e.leakage_group_id,
                              trace_ids=[e.trace_id]) for e in sorted(chosen, key=lambda e: e.canonical_question_id)]
    derived = DerivedEvaluationPopulation(**{**policy_stage.model_dump(exclude={"stage", "members",
                                                                                "membership_sha256",
                                                                                "membership_frozen_at"}),
                                             "selection_policy": pol},
                                          stage="membership_frozen", members=dmembers,
                                          membership_sha256=membership_digest(dmembers), membership_frozen_at=at)
    check_derived_population(derived, parent_manifest)
    pm = [PopulationMember(trace_id=e.trace_id, canonical_question_id=e.canonical_question_id,
                           leakage_group_id=e.leakage_group_id, eligibility_id=e.eligibility_id)
          for e in sorted(chosen, key=lambda e: e.trace_id)]
    policy = PolicyRef(policy_id=pol.policy_id, policy_version=pol.policy_version, provisional=True,
                       params={"quotas": dict(sorted(quotas.items())), "seed": pol.seed,
                               "selection_inputs": list(pol.selection_inputs), "definition_sha256": d,
                               "lifecycle_basis": lifecycle_exposure.basis,
                               "lifecycle_exposure_sha256": lifecycle_exposure.digest})
    rec = _record("balanced_final_evaluation", parent_population.task, parent_population.horizon_tokens,
                  members, pm, role_manifest_id=parent_population.role_manifest_id,
                  dedup_release_id=parent_population.dedup_release_id,
                  selection_id=parent_population.annotation_selection_id, policy=policy, provenance=provenance,
                  frozen_at=at, counts={"selected": len(pm), "shortfall": shortfall},
                  derived_population_id=derived.population_id, parent_population_id=parent_population.population_id,
                  independent_of_parent=False)
    return derived, rec
