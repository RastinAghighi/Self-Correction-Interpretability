"""Outcome-blind, group-level research-role allocation and its validated runtime boundary (M2.6).

Allocation input is only the validated release structure (leakage groups, canonical-question counts, protection,
pool status), authoritative lifecycle evidence and an explicit allocation request (policy, seed, requested sizes,
fill order). Nothing about reasoning outcomes exists at this point, so the allocation is outcome-blind by
construction; every assignment records ``selection_basis: outcome_blind``.

Rules enforced here and re-checked by the contract validators at the boundary:

* a leakage group is the isolation unit: it is assigned once, never split; incompatible roles never share a group;
* protected groups only ever receive ``protected_external_evaluation``;
* groups with unresolved (``pending_review``) evidence are ``excluded`` (their structure may still change);
* lifecycle exposure comes from authoritative :class:`EvaluationPartition` records named by a partition index; a role
  is offered to a group only if every exposure/role pair is ``compatible_pending_eligibility`` (prohibited and
  undecided pairs are never assigned, D-161);
* frozen evaluation assignments of a previous manifest version are carried over unchanged, and no group becomes
  frozen in a later version (D-137);
* training and the natural training reservoir may overlap (D-138/D-162), optionally;
* requested sizes are targets in canonical questions; groups are never split to meet them, and requested vs achieved
  sizes, shortfalls and unassigned groups are reported (never silently redefined).

Production allocation sizes, method, stratification and the evaluation design stay unset (D-160): only ``test``
configurations confined to the test namespace (or an approved configuration, which does not exist) can drive
:func:`allocate_roles` through the CLI. The nested balanced-evaluation *subset selection* is not implemented here; the
:class:`~selfcorr.contracts.roles.DerivedEvaluationPopulation` contract keeps that future linkage (Stage 7).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from ..contracts.annotation_lifecycle import EvaluationPartition
from ..contracts.roles import (FROZEN_ROLES, AllocationPolicyRef, LifecycleEvidenceRef, RoleAssignmentManifest,
                               check_pool_eligibility,
                               check_frozen_assignments_preserved, check_lifecycle_compatibility,
                               check_manifest_against_release, check_role_isolation, frozen_assignment_digest,
                               lifecycle_compatibility, partition_digest, role_manifest_id)
from ..data.store import atomic_write_json, sha256_file
from ..dedup.release import ReleaseBundle, load_release
from ..errors import ConfigError, SafetyGateError, SchemaError

DEFAULT_FILL_ORDER = ("natural_final_evaluation", "balanced_final_evaluation", "independent_confirmation",
                      "natural_calibration", "development_validation", "training")
ALLOCATABLE = frozenset(DEFAULT_FILL_ORDER) | {"natural_training_reservoir"}


class RoleAssignmentError(SafetyGateError):
    """A role manifest failed the runtime validation boundary; nothing was published."""


@dataclass
class LifecycleEvidence:
    """Authoritative lifecycle evidence: the partitions *and* the index that declares which partitions exist.

    Without an index, or when a declared partition is missing, has a different digest, or an undeclared partition is
    supplied, compatibility is unestablished (fail closed). A caller cannot establish compatibility by leaving out a
    known partition: the index names it."""

    partitions: list[EvaluationPartition] = field(default_factory=list)
    index: Optional[dict[str, str]] = None           # partition_id -> sha256 (partition_digest)

    def problems(self) -> list[str]:
        out = []
        if self.index is None:
            out.append("no authoritative lifecycle partition index supplied")
            return out
        got = {p.partition_id: partition_digest(p) for p in self.partitions}
        for pid, digest in sorted(self.index.items()):
            if pid not in got:
                out.append(f"required lifecycle partition {pid} was not supplied")
            elif got[pid] != digest:
                out.append(f"lifecycle partition {pid} differs from the indexed version")
        extra = sorted(set(got) - set(self.index))
        if extra:
            out.append(f"lifecycle partitions {extra} are not in the authoritative index")
        return out


@dataclass
class AllocationRequest:
    policy: AllocationPolicyRef
    requested_sizes: dict[str, Optional[int]]        # canonical questions per role; None = role not allocated
    fill_order: tuple[str, ...] = DEFAULT_FILL_ORDER
    reservoir_from_training: bool = True             # compatible overlap (D-138); False = separate groups

    def __post_init__(self) -> None:
        unknown = set(self.requested_sizes) - ALLOCATABLE
        if unknown:
            raise ConfigError(f"requested sizes for non-allocatable roles {sorted(unknown)} (protected external "
                              "evaluation follows protection, excluded is not a target)")
        if set(self.fill_order) - (ALLOCATABLE - {"natural_training_reservoir"}) or \
                len(set(self.fill_order)) != len(self.fill_order):
            raise ConfigError("fill_order lists allocatable primary roles once each")
        if self.policy.seed is None:
            raise ConfigError("an outcome-blind allocation records its seed")


@dataclass
class AllocationResult:
    manifest: RoleAssignmentManifest
    report: dict


def _group_exposure(bundle: ReleaseBundle, evidence: LifecycleEvidence) -> tuple[dict[str, set[str]], list[str]]:
    """Exposure per leakage group, attributed with the same rules as ``check_lifecycle_compatibility``."""
    group_of_q = {q.canonical_question_id: q.leakage_group_id for q in bundle.questions}
    groups = {g.leakage_group_id for g in bundle.groups}
    exposure: dict[str, set[str]] = {g: set() for g in groups}
    problems: list[str] = []
    rid = bundle.manifest.release_id
    for p in evidence.partitions:
        bound = p.near_duplicate_protection == "final_dedup_release" and p.dedup_release_id == rid
        for e in p.entries:
            if e.role == "excluded":
                continue
            gid = e.duplicate_group_id if (bound and e.duplicate_group_id in groups) else \
                group_of_q.get(e.source_ids.get("canonical_question_id", ""))
            if gid is None:
                problems.append(f"lifecycle item {e.item_id} ({e.role}) cannot be attributed to a leakage group of "
                                f"release {rid}")
                continue
            exposure[gid].add(e.role)
    return exposure, problems


def _allowed(role: str, exposure: set[str]) -> bool:
    return all(lifecycle_compatibility(lr, role) == "compatible_pending_eligibility" for lr in exposure)


def _order_key(seed: int, policy_id: str, group_id: str) -> str:
    return hashlib.sha256(f"{seed}|{policy_id}|{group_id}".encode()).hexdigest()


def allocate_roles(bundle: ReleaseBundle, request: AllocationRequest, *, lifecycle: LifecycleEvidence,
                   provenance: dict, previous: Optional[RoleAssignmentManifest] = None) -> AllocationResult:
    """Deterministic for identical release, request, lifecycle evidence, provenance and predecessor."""
    bundle.validate()                                 # never allocate over an unvalidated release
    by_q = {q.canonical_question_id: q for q in bundle.questions}
    exposure, attribution_problems = _group_exposure(bundle, lifecycle)
    seed, pid = request.policy.seed, request.policy.policy_id
    version = 1 if previous is None else previous.version + 1
    prev = {a.leakage_group_id: a for a in previous.assignments} if previous else {}
    requested = {r: v for r, v in request.requested_sizes.items() if v is not None}
    achieved = {r: 0 for r in ALLOCATABLE}
    rows: dict[str, dict] = {}
    unassigned, pending_excluded, protected_groups, lifecycle_limited = [], [], [], []
    ineligible_excluded: dict[str, list[str]] = {}
    protected_limitations: dict[str, list[str]] = {}
    # carry over frozen assignments unchanged (they also consume capacity)
    for gid, a in prev.items():
        if a.frozen:
            rows[gid] = a.model_dump(mode="json")   # frozen fields unchanged; newly recorded exposure is history
            rows[gid]["lifecycle_roles"] = sorted(set(a.lifecycle_roles) | exposure.get(gid, set()))
            for r in a.roles:
                if r in achieved:
                    achieved[r] += len(a.canonical_question_ids)
    ordered = sorted(bundle.groups, key=lambda g: _order_key(seed, pid, g.leakage_group_id))
    for g in ordered:
        gid, size = g.leakage_group_id, len(g.members)
        if gid in rows:
            continue
        lifecycle_roles = sorted(exposure[gid] | (set(prev[gid].lifecycle_roles) if gid in prev else set()))
        base = {"leakage_group_id": gid, "canonical_question_ids": list(g.members), "lifecycle_roles": lifecycle_roles,
                "protected": g.protected, "selection_basis": "outcome_blind", "assigned_in_version": version}
        if g.protected:
            rows[gid] = {**base, "roles": ["protected_external_evaluation"]}
            protected_groups.append(gid)
            limits = sorted(f"{q}: {by_q[q].pool_status}, references {by_q[q].references.agreement}"
                            for q in g.members if by_q[q].references.agreement not in ("single_claim",
                                                                                        "verified_agreement",
                                                                                        "independently_resolved"))
            if limits:
                protected_limitations[gid] = limits      # reference/evaluation requirements still apply (D-184)
            continue
        statuses = sorted({by_q[q].pool_status for q in g.members} - {"eligible"})
        if statuses:                                     # any non-eligible member: the whole group (C1, D-184)
            rows[gid] = {**base, "roles": ["excluded"]}
            ineligible_excluded[gid] = statuses
            if "pending_review" in statuses:
                pending_excluded.append(gid)
            continue
        chosen = None
        for role in request.fill_order:
            if previous is not None and role in FROZEN_ROLES:
                continue                              # a later version never creates frozen evaluation groups
            if role not in requested or achieved[role] + size > requested[role]:
                continue
            if not _allowed(role, set(lifecycle_roles)):
                lifecycle_limited.append(gid)
                continue
            chosen = role
            break
        if chosen is None:
            rows[gid] = {**base, "roles": ["excluded"]}
            unassigned.append(gid)
            continue
        roles = [chosen]
        achieved[chosen] += size
        if chosen == "training" and request.reservoir_from_training and "natural_training_reservoir" in requested \
                and achieved["natural_training_reservoir"] + size <= requested["natural_training_reservoir"] \
                and _allowed("natural_training_reservoir", set(lifecycle_roles)):
            roles.append("natural_training_reservoir")
            achieved["natural_training_reservoir"] += size
        rows[gid] = {**base, "roles": sorted(roles)}
    if not request.reservoir_from_training and "natural_training_reservoir" in requested:
        for gid in [g for g in unassigned]:
            size = len(rows[gid]["canonical_question_ids"])
            if achieved["natural_training_reservoir"] + size <= requested["natural_training_reservoir"] and \
                    _allowed("natural_training_reservoir", set(rows[gid]["lifecycle_roles"])) and previous is None:
                rows[gid]["roles"] = ["natural_training_reservoir"]
                achieved["natural_training_reservoir"] += size
                unassigned.remove(gid)

    refs = [LifecycleEvidenceRef(partition_id=p.partition_id, partition_sha256=partition_digest(p))
            for p in sorted(lifecycle.partitions, key=lambda p: p.partition_id)]
    assignments = [rows[g.leakage_group_id] for g in sorted(bundle.groups, key=lambda g: g.leakage_group_id)]
    from ..contracts.roles import RoleAssignment

    parsed = [RoleAssignment.model_validate(a) for a in assignments]
    problems = lifecycle.problems() + attribution_problems
    state = "draft"
    data = {"dedup_release_id": bundle.manifest.release_id, "version": version,
            "previous_manifest_id": previous.manifest_id if previous else None,
            "policy": request.policy.model_dump(mode="json"), "assignments": assignments,
            "frozen_assignments_sha256": frozen_assignment_digest(parsed), "validation_state": state,
            "lifecycle_evidence": [r.model_dump(mode="json") for r in refs], "provenance": provenance}

    def build(st: str) -> RoleAssignmentManifest:
        mid = role_manifest_id(bundle.manifest.release_id, version, request.policy, parsed,
                               previous_manifest_id=data["previous_manifest_id"], lifecycle_evidence=refs,
                               validation_state=st)
        return RoleAssignmentManifest.model_validate({**data, "validation_state": st, "manifest_id": mid})

    manifest = build("draft")
    report = validate_role_assignment(manifest, bundle, lifecycle, previous=previous)
    if report["established"] and not problems:
        manifest = build("validated")
        report = validate_role_assignment(manifest, bundle, lifecycle, previous=previous)
    deviations = {r: {"requested": requested.get(r), "achieved": achieved[r],
                      "shortfall": (requested[r] - achieved[r]) if r in requested else None}
                  for r in sorted(ALLOCATABLE) if r in requested or achieved[r]}
    report.update({
        "policy": request.policy.model_dump(mode="json"), "fill_order": list(request.fill_order),
        "reservoir_from_training": request.reservoir_from_training, "unit": "canonical_questions",
        "requested": requested, "achieved": {r: v for r, v in achieved.items() if v}, "deviations": deviations,
        "unassigned_groups": sorted(unassigned), "pending_review_groups_excluded": sorted(pending_excluded),
        "ineligible_groups_excluded": dict(sorted(ineligible_excluded.items())),
        "protected_group_member_limitations": dict(sorted(protected_limitations.items())),
        "protected_groups": sorted(protected_groups), "lifecycle_limited_groups": sorted(set(lifecycle_limited)),
        "groups_never_split": True, "selection_basis": "outcome_blind",
        "validation_state": manifest.validation_state, "manifest_id": manifest.manifest_id,
        "evidence_problems": problems + report.get("evidence_problems", []),
        "provisional_note": "allocation sizes, method, stratification and evaluation design are unset (D-160); "
                            "this allocation is valid only for its explicit configuration",
    })
    return AllocationResult(manifest, report)


def validate_role_assignment(manifest: RoleAssignmentManifest, bundle: ReleaseBundle, lifecycle: LifecycleEvidence,
                             *, previous: Optional[RoleAssignmentManifest] = None) -> dict:
    """The role-assignment runtime boundary: release validity, coverage and isolation, protection, pool eligibility of
    every member of every ordinary research group (M2.1, D-184), frozen preservation across versions within one
    release (D-183), previously bound lifecycle evidence, and group-level lifecycle compatibility from authoritative
    evidence. Structural violations raise :class:`RoleAssignmentError`; missing or incomplete lifecycle evidence leaves
    compatibility unestablished (``established: False``), and a manifest that nevertheless claims ``validated`` is
    rejected."""
    try:
        bundle.validate()
        check_manifest_against_release(manifest, bundle.manifest, bundle.groups)
        check_role_isolation(manifest, bundle.groups)
        check_pool_eligibility(manifest, bundle.questions)
        if previous is not None:
            if previous.dedup_release_id != manifest.dedup_release_id:
                raise SchemaError(f"manifest version {manifest.version} continues {previous.manifest_id} from release "
                                  f"{previous.dedup_release_id} under release {manifest.dedup_release_id}: unsupported "
                                  "cross-release continuation (needs a validated migration, D-183)")
            check_frozen_assignments_preserved(previous, manifest)
            dropped = sorted({e.partition_id for e in previous.lifecycle_evidence} -
                             {e.partition_id for e in manifest.lifecycle_evidence})
            if dropped:
                raise SchemaError(f"lifecycle partitions {dropped} bound to the previous version were omitted")
        elif manifest.version != 1:
            raise SchemaError("a later manifest version must be validated against its predecessor")
        lc = check_lifecycle_compatibility(manifest, lifecycle.partitions)
    except (SchemaError, ValueError) as exc:
        raise RoleAssignmentError(f"role assignment rejected at the runtime boundary: {exc}") from exc
    evidence_problems = lifecycle.problems()
    established = lc["established"] and not evidence_problems
    if manifest.validation_state == "validated" and not established:
        raise RoleAssignmentError(f"{manifest.manifest_id} claims 'validated' but lifecycle compatibility is not "
                                  f"established from the supplied authoritative evidence: "
                                  f"{(evidence_problems + lc['blockers'])[:5]}")
    return {"established": established, "lifecycle": lc, "evidence_problems": evidence_problems,
            "release_id": bundle.manifest.release_id, "release_complete": bundle.manifest.completeness == "complete"}


def publish_role_manifest(result: "AllocationResult | RoleAssignmentManifest", root: Path, *, release: ReleaseBundle,
                          lifecycle: LifecycleEvidence, previous: Optional[RoleAssignmentManifest] = None) -> Path:
    """Publish ``<root>/<manifest id>.json`` with its boundary report (M2.1, C2).

    The publication boundary validates the manifest itself, independently of how it was produced: it receives the
    validated release, the authoritative lifecycle evidence (with its index) and the predecessor (required for
    versions > 1) and runs :func:`validate_role_assignment`. An asserted ``validated`` state, a success flag or an
    allocation report is never trusted. Files are written to a staging directory and renamed; an existing identical
    publication is idempotent, a different one is a conflict and is never overwritten."""
    import json
    import shutil

    manifest = result.manifest if isinstance(result, AllocationResult) else result
    if not isinstance(manifest, RoleAssignmentManifest):
        raise RoleAssignmentError("publication needs a RoleAssignmentManifest")
    if not isinstance(release, ReleaseBundle):
        raise RoleAssignmentError("publication needs the validated release the manifest references")
    report = validate_role_assignment(manifest, release, lifecycle, previous=previous)
    allocation = result.report if isinstance(result, AllocationResult) else None
    record = {"boundary_report": report, "allocation_report": allocation,
              "note": "allocation_report is informational; boundary_report was recomputed at publication"}
    root = Path(root)
    path = root / f"{manifest.manifest_id}.json"
    body = json.dumps(manifest.to_dict(), indent=2, sort_keys=True, default=str)
    if path.exists():
        if path.read_text(encoding="utf-8") != body:
            raise RoleAssignmentError(f"{path}: a different manifest is already published under this identity")
        return path
    staging = root / f".{manifest.manifest_id}.partial"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    (staging / "manifest.json").write_text(body, encoding="utf-8")
    atomic_write_json(staging / "report.json", record)
    os.replace(staging / "report.json", root / f"{manifest.manifest_id}.report.json")
    os.replace(staging / "manifest.json", path)      # the manifest becomes visible last
    shutil.rmtree(staging)
    return path


def load_role_manifest(path: Path, release_dir: Path, lifecycle: LifecycleEvidence, *,
                       previous: Optional[RoleAssignmentManifest] = None) -> tuple[RoleAssignmentManifest, dict]:
    """Read a published manifest and re-run the complete boundary against its (re-validated) release."""
    path = Path(path)
    try:
        manifest = RoleAssignmentManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise RoleAssignmentError(f"{path}: not a valid role-assignment manifest: {exc}") from exc
    if path.name != f"{manifest.manifest_id}.json":
        raise RoleAssignmentError(f"{path}: file name does not match the manifest identity {manifest.manifest_id}")
    bundle = load_release(release_dir)
    return manifest, validate_role_assignment(manifest, bundle, lifecycle, previous=previous)


def load_lifecycle_evidence(directory: Optional[Path], index_path: Optional[Path]) -> LifecycleEvidence:
    """Every ``*.json`` EvaluationPartition in ``directory`` plus the partition index (``{"partitions": {id: sha}}``).
    Either may be absent; absence leaves compatibility unestablished."""
    parts: list[EvaluationPartition] = []
    if directory is not None:
        for p in sorted(Path(directory).glob("*.json")):
            parts.append(EvaluationPartition.model_validate_json(p.read_text(encoding="utf-8")))
    index = None
    if index_path is not None:
        data = json.loads(Path(index_path).read_text(encoding="utf-8"))
        if data.get("schema") != "lifecycle_partition_index":
            raise ConfigError(f"{index_path}: not a lifecycle_partition_index")
        index = dict(data["partitions"])
    return LifecycleEvidence(parts, index)


def write_lifecycle_index(partitions: Sequence[EvaluationPartition], path: Path) -> dict:
    data = {"schema": "lifecycle_partition_index", "schema_version": 1,
            "partitions": {p.partition_id: partition_digest(p) for p in partitions}}
    atomic_write_json(Path(path), data)
    return data


def request_from_config(cfg, *, namespace: str) -> AllocationRequest:
    """Allocation request from a research-roles configuration. Drafts and test configurations outside the test
    namespace are refused (``require_executable``); every required value must be set."""
    from ..config.target_schema import require_executable

    require_executable(cfg, namespace=namespace)  # type: ignore[arg-type]
    a = cfg.allocation
    policy = AllocationPolicyRef(policy_id=a.policy_id, policy_version="1",
                                 method="test_fixture" if cfg.config_status == "test" else a.method,
                                 seed=a.seed, stratification_keys=list(a.stratification_keys or []),
                                 config_sha256=None)
    sizes = {r: (None if v is None else int(v)) for r, v in a.role_sizes.items()
             if r not in ("protected_external_evaluation", "excluded")}
    return AllocationRequest(policy=policy, requested_sizes=sizes)


def manifest_digest(path: Path) -> str:
    return sha256_file(Path(path))

