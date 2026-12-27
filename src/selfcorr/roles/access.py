"""Validated master-pool access for downstream consumers (M2.1; the boundary M3 generation will use).

:class:`ValidatedMasterPool` binds one validated deduplication release to one validated research-role manifest of
that release and exposes only what a consumer needs: identities, roles, the exact selected canonical wording and its
provenance. Consumers depend on this interface, not on :class:`~selfcorr.dedup.release.ReleaseBundle` or the release
file layout, so a future sharded, indexed or streamed release backend can replace the current one without rewriting
generation-assignment construction.

Guarantees (each checked when the pool is opened, through the complete release and role-assignment boundaries):

* the release passed checksums, the schema-defined artifact inventory and the complete cross-record validator;
* the manifest references exactly this release, covers every leakage group once, passed isolation, pool-eligibility,
  frozen-preservation (with its predecessor) and lifecycle checks, and is ``validated`` with compatibility
  established from authoritative evidence;
* ordinary research roles (training, development validation, calibration, evaluations, reservoir) yield only eligible
  members of unprotected groups; protected groups are reachable only through ``protected_external_evaluation``, which
  does not by itself establish reference correctness or final-evaluation eligibility of each member.

**Immutability (M2.1 final review):** contract records are pydantic models with ``frozen=True`` (attribute assignment
is refused) but their list fields (``RoleAssignment.roles``, ``CanonicalQuestion.members``, ...) can be mutated in
place. The pool therefore never keeps the caller's objects: it re-parses an isolated snapshot of the bundle and
manifest, validates *that snapshot*, builds every :class:`PoolQuestion` view (tuple-valued) once, and retains only
those views and identity strings. Later mutation of the supplied objects cannot change what the pool serves.

**Memory (current backend):** the release is fully materialized in memory (``backend = "in_memory_materialized"``):
iteration is over already-loaded records. This interface does *not* make release loading bounded-memory; it only
decouples consumers from the representation (production scaling is a mandatory checkpoint item, D-185).
"""

from __future__ import annotations

from dataclasses import dataclass
import copy
from pathlib import Path
from typing import Iterator, Optional

from ..contracts.roles import RESEARCH_ROLES, RoleAssignmentManifest
from ..dedup.release import ReleaseBundle, load_release
from .assignment import LifecycleEvidence, RoleAssignmentError, validate_role_assignment

ORDINARY_ROLES = frozenset(RESEARCH_ROLES) - {"excluded", "protected_external_evaluation"}


@dataclass(frozen=True)
class PoolQuestion:
    """Consumer view of one canonical question under one validated role manifest."""

    canonical_question_id: str
    leakage_group_id: str
    roles: tuple[str, ...]
    wording_text: Optional[str]                 # exact original text of the selected member (never synthesized)
    wording_sha256: str
    wording_source_record_id: str
    wording_selection_rule_id: str              # provisional fixture policy until approved (D-179)
    source_datasets: tuple[str, ...]
    source_record_ids: tuple[str, ...]
    protected: bool
    pool_status: str
    reference_agreement: str
    release_id: str
    manifest_id: str


def _snapshot(bundle: ReleaseBundle, manifest: RoleAssignmentManifest) -> tuple[ReleaseBundle, RoleAssignmentManifest]:
    """Isolated, re-parsed copies (no shared mutable containers with the caller's objects)."""
    rebuild = lambda r: type(r).model_validate_json(r.model_dump_json())  # noqa: E731
    snap = ReleaseBundle(rebuild(bundle.manifest), [rebuild(q) for q in bundle.questions],
                         [rebuild(g) for g in bundle.groups], [rebuild(r) for r in bundle.relationships],
                         copy.deepcopy(bundle.diagnostics), copy.deepcopy(bundle.verification_log))
    return snap, rebuild(manifest)


class ValidatedMasterPool:
    backend = "in_memory_materialized"

    def __init__(self, views: dict, by_role: dict, identity: dict, report: Optional[dict] = None,
                 _token: object = None):
        if _token is not _OPEN:
            raise RoleAssignmentError("open a ValidatedMasterPool through open() or from_validated()")
        self._views: dict[str, PoolQuestion] = views              # frozen, tuple-valued views only
        self._by_role: dict[str, tuple[str, ...]] = by_role      # role -> sorted canonical ids
        self._identity = identity
        self.report = report

    # -- construction (always through the validation boundaries) ----------------------------------------------------

    @classmethod
    def open(cls, release_dir: Path, manifest_path: Path, lifecycle: LifecycleEvidence, *,
             previous: Optional[RoleAssignmentManifest] = None) -> "ValidatedMasterPool":
        bundle = load_release(Path(release_dir))
        try:
            manifest = RoleAssignmentManifest.model_validate_json(Path(manifest_path).read_text(encoding="utf-8"))
        except ValueError as exc:
            raise RoleAssignmentError(f"{manifest_path}: not a valid role-assignment manifest: {exc}") from exc
        return cls.from_validated(bundle, manifest, lifecycle, previous=previous)

    @classmethod
    def from_validated(cls, bundle: ReleaseBundle, manifest: RoleAssignmentManifest, lifecycle: LifecycleEvidence,
                       *, previous: Optional[RoleAssignmentManifest] = None) -> "ValidatedMasterPool":
        if not isinstance(bundle, ReleaseBundle) or not isinstance(manifest, RoleAssignmentManifest):
            raise RoleAssignmentError("a validated master pool needs a release bundle and a role manifest")
        bundle, manifest = _snapshot(bundle, manifest)          # validate exactly what will be served
        report = validate_role_assignment(manifest, bundle, lifecycle, previous=previous)   # re-validates the release
        if manifest.validation_state != "validated" or not report["established"]:
            raise RoleAssignmentError(f"{manifest.manifest_id} is not a validated role manifest with established "
                                      "lifecycle compatibility; it cannot be used as a master-pool access boundary")
        release_id, manifest_id = bundle.manifest.release_id, manifest.manifest_id
        assignment = {q: a for a in manifest.assignments for q in a.canonical_question_ids}
        views: dict[str, PoolQuestion] = {}
        by_role: dict[str, list[str]] = {}
        for q in sorted(bundle.questions, key=lambda x: x.canonical_question_id):
            a = assignment.get(q.canonical_question_id)
            member = next(m for m in q.members if m.source_record_id == q.wording.source_record_id)
            view = PoolQuestion(
                canonical_question_id=q.canonical_question_id, leakage_group_id=q.leakage_group_id,
                roles=tuple(sorted(a.roles)) if a else (), wording_text=member.question_text,
                wording_sha256=q.wording.question_sha256, wording_source_record_id=q.wording.source_record_id,
                wording_selection_rule_id=q.wording.selection_rule_id,
                source_datasets=tuple(sorted({m.dataset_id for m in q.members})),
                source_record_ids=tuple(sorted(m.source_record_id for m in q.members)),
                protected=a.protected if a else q.protected_overlap, pool_status=q.pool_status,
                reference_agreement=q.references.agreement, release_id=release_id, manifest_id=manifest_id)
            for role in view.roles:
                if role in ORDINARY_ROLES and (view.protected or view.pool_status != "eligible"):
                    raise RoleAssignmentError(f"{view.canonical_question_id}: ineligible or protected question "
                                              f"under ordinary role {role!r}")       # defence in depth
                by_role.setdefault(role, []).append(view.canonical_question_id)
            views[view.canonical_question_id] = view
        identity = {"release_id": release_id, "manifest_id": manifest_id,
                    "release_kind": bundle.manifest.release_kind}
        return cls(views, {r: tuple(ids) for r, ids in by_role.items()}, identity, copy.deepcopy(report),
                   _token=_OPEN)

    # -- identity -----------------------------------------------------------------------------------------------------

    @property
    def release_id(self) -> str:
        return self._identity["release_id"]

    @property
    def manifest_id(self) -> str:
        return self._identity["manifest_id"]

    @property
    def release_kind(self) -> str:
        return self._identity["release_kind"]

    # -- access (served from the snapshot views only) ------------------------------------------------------------------

    def question(self, canonical_question_id: str) -> PoolQuestion:
        if canonical_question_id not in self._views:
            raise KeyError(f"{canonical_question_id} is not a canonical question of release {self.release_id}")
        return self._views[canonical_question_id]

    def roles_of(self, canonical_question_id: str) -> tuple[str, ...]:
        return self.question(canonical_question_id).roles

    def iter_questions(self, role: str) -> Iterator[PoolQuestion]:
        """Questions assigned ``role``, in deterministic canonical-identifier order. Ordinary research roles yield
        only eligible members of unprotected groups (checked when the snapshot was built)."""
        if role not in RESEARCH_ROLES or role == "excluded":
            raise RoleAssignmentError(f"unknown or non-consumable role {role!r}")
        for cq_id in self._by_role.get(role, ()):
            yield self._views[cq_id]

    def count(self, role: str) -> int:
        return len(self._by_role.get(role, ()))


_OPEN = object()
