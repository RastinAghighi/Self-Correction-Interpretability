"""Master-pool release construction, transactional publication and validated loading (M2; D-137, D-166).

The release boundary always runs the complete cross-record validator
(:func:`~selfcorr.contracts.pool.check_dedup_release`, which composes ``check_canonical_question_evidence`` and
``check_leakage_group``): when a release is assembled, before anything is written, and every time a published release
is read. No caller can obtain a release object that skipped it.

Release states (reported by :func:`release_state`):

* ``synthetic_fixture``       - test-namespace/synthetic output (always ``infrastructure_test``);
* ``awaiting_verification``   - incomplete because required relationship verification is pending;
* ``incomplete``              - incomplete for other reasons (missing sources, references, policies, ...);
* ``failed_validation``       - the validator rejected the content (nothing is published; see
  :class:`ReleaseValidationError`);
* ``validated_structural``    - complete and structurally validated, but not scientifically approved;
* ``scientifically_approved`` - additionally ready and authorized under ``global_dedup_release`` with trusted owner
  authorization. Unreachable here: M8 can verify a signed owner approval, but no production owner identity is
  enrolled and scientific publication is refused, so no release reaches it.

A structurally valid artifact is never a scientifically approved release, and a historical slot-era cleaned manifest
marked ``final`` is not a :class:`~selfcorr.contracts.pool.DedupReleaseManifest` and cannot be loaded here.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from ..contracts.base import Record
from ..contracts.io import read_jsonl, write_jsonl
from ..contracts.pool import (CanonicalQuestion, DedupReleaseManifest, LeakageGroup, PopulationDigest,
                              ProtectedScreening, QuestionRelationship, SourceInventoryEntry, check_dedup_release,
                              dedup_release_id, population_content_digest, population_digest)
from ..data.store import atomic_write_json, sha256_file
from ..errors import SafetyGateError, SchemaError
from .master_pool import MasterPool

RELEASE_FILES = {"canonical_questions": ("canonical_questions.jsonl", CanonicalQuestion),
                 "leakage_groups": ("leakage_groups.jsonl", LeakageGroup),
                 "relationships": ("relationships.jsonl", QuestionRelationship)}
MANIFEST_FILE = "release_manifest.json"
INDEX_FILE = "files.json"
LOG_FILE = "verification_log.jsonl"
DIAGNOSTICS_FILE = "diagnostics.json"
# M8 (D-338): signed approvals can be verified (selfcorr.authorization), but no production owner identity is enrolled and
# no scientific operation is executed at this checkpoint. A later, separately approved change turns this on.
TRUSTED_AUTHORIZATION_AVAILABLE = False


class ReleaseValidationError(SafetyGateError):
    """The release content failed the complete cross-record validation; nothing was published."""


@dataclass
class ReleaseBundle:
    manifest: DedupReleaseManifest
    questions: list[CanonicalQuestion]
    groups: list[LeakageGroup]
    relationships: list[QuestionRelationship]
    diagnostics: dict = field(default_factory=dict)
    verification_log: list[dict] = field(default_factory=list)

    def validate(self) -> None:
        check_dedup_release(self.manifest, self.questions, self.groups, self.relationships)


def _digest(records: Sequence[Record], ids: Sequence[str]) -> PopulationDigest:
    return PopulationDigest(count=len(ids), ids_sha256=population_digest(ids),
                            content_sha256=population_content_digest(records))


def _rebind(records: Sequence[Record], release_id: str) -> list:
    return [type(r).model_validate({**r.model_dump(mode="json"), "dedup_release_id": release_id}) for r in records]


def assemble_release(pool: MasterPool, *, inventory: Sequence[SourceInventoryEntry], engine_id: str,
                     dedup_config_sha256: str, provenance: dict, release_kind: str, blockers: Sequence[str],
                     protected_screening_status: str, protected_datasets: Sequence[str],
                     details: Optional[dict] = None) -> ReleaseBundle:
    """Bind the pool records to a content-derived release identity and validate the whole release.

    ``blockers`` make the release incomplete; unresolved (pending-review) questions are added automatically. A
    release is ``validated`` only when complete and accepted by the complete validator; any validator failure raises
    :class:`ReleaseValidationError` (state ``failed_validation``)."""
    unresolved = sorted(q.canonical_question_id for q in pool.questions if q.pool_status == "pending_review")
    all_blockers = list(dict.fromkeys(blockers))
    if unresolved:
        all_blockers.append(f"{len(unresolved)} canonical questions await verification or review (pending_review)")
    q_ids = [q.canonical_question_id for q in pool.questions]
    g_ids = [g.leakage_group_id for g in pool.groups]
    r_ids = [r.relationship_id for r in pool.relationships]
    qd, gd, rd = _digest(pool.questions, q_ids), _digest(pool.groups, g_ids), _digest(pool.relationships, r_ids)
    inv = list(inventory)
    rid = dedup_release_id(engine_id, dedup_config_sha256, inv, qd, gd, rd)
    questions, groups = _rebind(pool.questions, rid), _rebind(pool.groups, rid)
    counts: dict[str, int] = {}
    for q in questions:
        counts[q.references.agreement] = counts.get(q.references.agreement, 0) + 1
    complete = not all_blockers
    overlap = sum(1 for q in questions if q.protected_overlap)

    def manifest(state: str) -> DedupReleaseManifest:
        return DedupReleaseManifest.model_validate({
            "release_id": rid, "release_kind": release_kind, "completeness": "complete" if complete else "incomplete",
            "validation_state": state, "engine_id": engine_id, "dedup_config_sha256": dedup_config_sha256,
            "source_inventory": [s.model_dump(mode="json") for s in inv],
            "canonical_questions": qd.model_dump(mode="json"), "leakage_groups": gd.model_dump(mode="json"),
            "relationships": rd.model_dump(mode="json"),
            "protected_screening": ProtectedScreening(status=protected_screening_status,
                                                      protected_datasets=sorted(protected_datasets),
                                                      overlapping_canonical_questions=overlap).model_dump(mode="json"),
            "reference_status_counts": counts,
            "unresolved_records": {"count": len(unresolved), "ids_sha256": population_digest(unresolved)},
            "blockers": all_blockers, "details": details or {}, "provenance": provenance})

    try:
        draft = manifest("draft")
        bundle = ReleaseBundle(draft, questions, groups, list(pool.relationships), pool.diagnostics,
                               pool.verification_log)
        bundle.validate()
    except (SchemaError, ValueError) as exc:
        raise ReleaseValidationError(f"master-pool release failed validation (failed_validation): {exc}") from exc
    if complete:
        bundle.manifest = manifest("validated")
        bundle.validate()
    return bundle


class ReleaseConflictError(ReleaseValidationError):
    """A different (or corrupted) release already occupies the destination; nothing is overwritten."""


INDEX_SCHEMA, INDEX_VERSION = "master_pool_release_files", 2
# The artifact inventory is fixed by the release schema, not by whatever a caller lists in the index (M2.1, C5).
REQUIRED_ARTIFACTS: dict[str, bool] = {            # name -> carries a record count
    RELEASE_FILES["canonical_questions"][0]: True, RELEASE_FILES["leakage_groups"][0]: True,
    RELEASE_FILES["relationships"][0]: True, LOG_FILE: True, DIAGNOSTICS_FILE: False, MANIFEST_FILE: False}
STAGING_SUFFIX = ".partial"


def _safe_artifact_name(name: object) -> bool:
    """A plain file name inside the release directory: no separators, no traversal, not absolute, no drive."""
    return isinstance(name, str) and bool(name) and name == Path(name).name and name not in (".", "..") \
        and "/" not in name and "\\" not in name and ":" not in name and not Path(name).is_absolute()


def _count_lines(path: Path) -> int:
    with open(path, "rb") as fh:
        return sum(1 for line in fh if line.strip())


def _write_artifacts(bundle: ReleaseBundle, target: Path) -> None:
    target.mkdir(parents=True)
    files: dict[str, dict] = {}
    for key, records in (("canonical_questions", bundle.questions), ("leakage_groups", bundle.groups),
                         ("relationships", bundle.relationships)):
        name = RELEASE_FILES[key][0]
        write_jsonl(target / name, records)
        files[name] = {"sha256": sha256_file(target / name), "records": len(records)}
    with open(target / LOG_FILE, "w", encoding="utf-8", newline="\n") as fh:
        for row in bundle.verification_log:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    files[LOG_FILE] = {"sha256": sha256_file(target / LOG_FILE), "records": len(bundle.verification_log)}
    atomic_write_json(target / DIAGNOSTICS_FILE, bundle.diagnostics)
    files[DIAGNOSTICS_FILE] = {"sha256": sha256_file(target / DIAGNOSTICS_FILE)}
    atomic_write_json(target / MANIFEST_FILE, bundle.manifest.to_dict())
    files[MANIFEST_FILE] = {"sha256": sha256_file(target / MANIFEST_FILE)}
    atomic_write_json(target / INDEX_FILE, {"schema": INDEX_SCHEMA, "schema_version": INDEX_VERSION,
                                             "release_id": bundle.manifest.release_id,
                                             "namespace": bundle.manifest.provenance.namespace, "files": files})


def publish_release(bundle: ReleaseBundle, root: Path, *, _fail_before_commit: bool = False) -> Path:
    """Transactional local publication: artifacts are written to ``<id>.partial``, checksummed, read back through the
    internal staged validator and only then renamed into place. A staging directory is never a release (M2.1, C4).

    If the destination exists: an identical committed release is an idempotent success; a different, corrupted or
    incompatible one raises :class:`ReleaseConflictError` and is never overwritten (C5)."""
    bundle.validate()
    root = Path(root)
    final = root / bundle.manifest.release_id
    partial = root / (bundle.manifest.release_id + STAGING_SUFFIX)
    if partial.exists():
        shutil.rmtree(partial)       # our own leftover from an interrupted publication (never a release)
    _write_artifacts(bundle, partial)
    try:
        _read_validated(partial)     # read-back validation before the release becomes visible
        if final.exists():
            try:
                existing = load_release(final)
            except ReleaseValidationError as exc:
                raise ReleaseConflictError(f"{final}: an existing release with this identity is corrupted or "
                                           f"incompatible; it is preserved, not overwritten ({exc})") from exc
            new_index = json.loads((partial / INDEX_FILE).read_text(encoding="utf-8"))
            old_index = json.loads((final / INDEX_FILE).read_text(encoding="utf-8"))
            if existing.manifest != bundle.manifest or new_index != old_index:
                raise ReleaseConflictError(f"{final}: a different artifact is already published under this release "
                                           "identity; it is preserved, not overwritten")
            shutil.rmtree(partial)
            return final             # idempotent: the identical artifact is already committed
        if _fail_before_commit:
            raise RuntimeError("simulated interruption before the atomic publication step")
        partial.rename(final)
    except ReleaseValidationError:
        if partial.exists():
            shutil.rmtree(partial)
        raise
    return final


def _read_validated(directory: Path) -> ReleaseBundle:
    """Internal: complete integrity and content validation of a release directory, committed or staged."""
    directory = Path(directory)
    index_path = directory / INDEX_FILE
    if not index_path.is_file() or not (directory / MANIFEST_FILE).is_file():
        raise ReleaseValidationError(f"{directory}: not a master-pool release (missing {INDEX_FILE}/{MANIFEST_FILE}); "
                                     "historical cleaned-dataset manifests are not DedupReleaseManifest records")
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ReleaseValidationError(f"{directory}: unreadable file index ({exc})") from exc
    if not isinstance(index, dict) or index.get("schema") != INDEX_SCHEMA or index.get("schema_version") != INDEX_VERSION:
        raise ReleaseValidationError(f"{directory}: unsupported release index schema "
                                     f"{index.get('schema') if isinstance(index, dict) else None!r} "
                                     f"v{index.get('schema_version') if isinstance(index, dict) else None!r}")
    files = index.get("files")
    if not isinstance(files, dict):
        raise ReleaseValidationError(f"{directory}: release index has no file inventory")
    unsafe = sorted(str(n) for n in files if not _safe_artifact_name(n))
    if unsafe:
        raise ReleaseValidationError(f"{directory}: unsafe artifact paths in the index {unsafe}")
    missing, unknown = sorted(set(REQUIRED_ARTIFACTS) - set(files)), sorted(set(files) - set(REQUIRED_ARTIFACTS))
    if missing or unknown:
        raise ReleaseValidationError(f"{directory}: index inventory differs from the release schema "
                                     f"(missing {missing}, unknown {unknown})")
    for name, counted in REQUIRED_ARTIFACTS.items():
        meta = files[name]
        sha = meta.get("sha256") if isinstance(meta, dict) else None
        if not (isinstance(sha, str) and len(sha) == 64 and all(c in "0123456789abcdef" for c in sha)):
            raise ReleaseValidationError(f"{directory}: {name} has no valid sha256 in the index")
        if counted and not (isinstance(meta.get("records"), int) and meta["records"] >= 0):
            raise ReleaseValidationError(f"{directory}: {name} has no valid record count in the index")
        path = directory / name
        if not path.is_file() or sha256_file(path) != sha:
            raise ReleaseValidationError(f"{directory}: {name} is missing or does not match its checksum")
        if counted and _count_lines(path) != meta["records"]:
            raise ReleaseValidationError(f"{directory}: {name} holds {_count_lines(path)} records, index says "
                                         f"{meta['records']}")
    try:
        manifest = DedupReleaseManifest.model_validate_json((directory / MANIFEST_FILE).read_text(encoding="utf-8"))
        if manifest.release_id != index.get("release_id"):
            raise SchemaError("file index belongs to another release")
        if manifest.provenance.namespace != index.get("namespace"):
            raise SchemaError("file index namespace differs from the release manifest")
        for key, digest in (("canonical_questions", manifest.canonical_questions),
                            ("leakage_groups", manifest.leakage_groups), ("relationships", manifest.relationships)):
            if files[RELEASE_FILES[key][0]]["records"] != digest.count:
                raise SchemaError(f"{key}: index count {files[RELEASE_FILES[key][0]]['records']} != manifest count "
                                  f"{digest.count}")
        recs = {k: list(read_jsonl(directory / name, expected=model)) for k, (name, model) in RELEASE_FILES.items()}
        bundle = ReleaseBundle(manifest, recs["canonical_questions"], recs["leakage_groups"], recs["relationships"],
                               json.loads((directory / DIAGNOSTICS_FILE).read_text(encoding="utf-8")),
                               [json.loads(x) for x in (directory / LOG_FILE).read_text(encoding="utf-8").splitlines()
                                if x.strip()])
        bundle.validate()
    except (SchemaError, ValueError) as exc:
        raise ReleaseValidationError(f"{directory}: release failed validation: {exc}") from exc
    return bundle


def load_release(directory: Path) -> ReleaseBundle:
    """Public loader of *committed* releases: rejects staging directories even when their contents and index are
    complete (C4), then verifies the schema-defined artifact inventory, safe paths, checksums and counts (C5), and
    runs the complete cross-record validator. Raises :class:`ReleaseValidationError` on any problem."""
    directory = Path(directory)
    if directory.name.endswith(STAGING_SUFFIX):
        raise ReleaseValidationError(f"{directory}: unpublished staging directory (partial publication), not a "
                                     "committed release")
    return _read_validated(directory)


def release_state(bundle: ReleaseBundle, *, readiness: Optional[Any] = None) -> dict:
    """Separate structural state from scientific approval. ``readiness`` is an ``OperationReadinessReport`` for
    ``global_dedup_release`` (optional); even a ready and authorized report is not approval in M2."""
    m = bundle.manifest
    pending = m.unresolved_records.count
    if m.release_kind == "infrastructure_test" or m.provenance.synthetic or m.provenance.namespace != "scientific":
        structural = "synthetic_fixture" if m.provenance.synthetic else "infrastructure_test"
    elif m.completeness != "complete":
        structural = "awaiting_verification" if pending else "incomplete"
    else:
        structural = "validated_structural" if m.validation_state == "validated" else "incomplete"
    approved = bool(readiness is not None and getattr(readiness, "scientifically_ready", False)
                    and getattr(readiness, "authorized_for_execution", False) and TRUSTED_AUTHORIZATION_AVAILABLE
                    and m.is_complete_scientific_release)
    blockers = list(m.blockers) + list((m.details or {}).get("scientific_blockers", []))
    if not TRUSTED_AUTHORIZATION_AVAILABLE:
        blockers.append("scientific approval needs a trusted owner approval; no production owner identity is enrolled (M8)")
    return {"release_id": m.release_id, "release_kind": m.release_kind, "completeness": m.completeness,
            "validation_state": m.validation_state, "structural_state": structural,
            "state": "scientifically_approved" if approved else structural,
            "scientifically_approved": approved, "pending_review_questions": pending, "blockers": blockers}
