"""Transactional natural collection: authoritative protocol history, attempts, completion evidence, acceptance and
resume (M3.3, M3.7, corrected in M3.1; D-141, D-144, D-146, D-157, D-183, D-187 to D-205).

Storage domain (M3.1 C1, D-199)
-------------------------------
A :class:`CollectionAuthority` is one local directory tree with a random, unforgeable-by-accident identity
(``authority.json``). A collection protocol is bound to exactly one authority (``storage_authority_id`` in the
protocol, part of its digest), and every execution run of that protocol reads and writes the ONE protocol history in
that authority::

    <authority>/authority.json                      authority identity (written once)
    <authority>/protocols/<proto_...>/               the authoritative history of one collection protocol
        protocol.json                                protocol + execution identity binding (written once)
        protocol.lock                                single-writer lock for the whole protocol history
        assignments/<coll_...>.json                  immutable CollectionAssignment records (one per question)
        attempts/<att_...>/<n>-<status>.json         one immutable GenerationAttempt record per lifecycle state
        traces/<rtrace_...>.json                     immutable ReasoningTrace (exclusive atomic publication)
        completions/<att_...>.json                   completion evidence: the authoritative trace digest
        accepted/<key>.json                          acceptance marker per (protocol, canonical question)
        runs/<run_id>/run.json                       one record per execution invocation (subordinate)
        compute/<cmeas_...>.json                     ComputeMeasurement records
        quarantine/                                  partial/abandoned files moved aside, never deleted

An execution run never owns scientific history: a new run id (or a new process) resumes the same protocol history,
and a protocol bound to authority A is refused under any other root (its id differs). Different authorities cannot
coordinate without a distributed authority; cross-authority execution and authority transfer are unsupported (fail
closed) and not implemented.

Attempt lifecycle (M3.1 C3, D-201)
----------------------------------
Assignments are processed in predetermined candidate order in bounded physical batches (``executor.batch_size``);
only the batch about to execute is prepared (rendered, validated) and recorded:

* no record: assigned, not yet planned;
* ``planned``: prepared for a physical batch, not dispatched - known NOT started. A planned-only attempt is reused by
  the next invocation (same attempt number); it never consumes a retry;
* ``running``: dispatched to model execution. Physical execution start is not established by this record: a crash
  between it and the first forward cannot be distinguished from a crash during the forward. Recovery records it as
  ``failed_technical(process_interrupted)`` with ``execution_start: uncertain``, never as a measured model failure;
* ``failed_technical``: objective failure with origin; ``completed``: trace + completion evidence exist.

Completion and acceptance (M3.1 C4-C6, D-195, D-202)
----------------------------------------------------
Publication order of a successful attempt: trace (exclusive, read back) -> completion record (binds the trace's
sha256 computed from the in-memory bytes before writing) -> unified acceptance validation
(:func:`check_generation_acceptance`) -> acceptance marker -> ``completed`` attempt record -> measurements. Recovery
and final verification apply the SAME validator. A trace file without completion evidence, or whose bytes differ
from the completion digest, is never accepted: the attempt is left *unresolved* (preserved, not retried, owner
decision). Acceptance follows ``first-compliant-integrity-validated-attempt/1``: the first attempt that satisfies the
predetermined execution, completion and integrity conditions; independent of answer correctness, self-correction,
labels, length or classifier performance (D-195). A generation whose observation failed (D-198) is recorded
``completed`` with acceptance ``not_decided`` and is neither accepted nor regenerated (capture-failure policy: M4).

M4 (D-208 to D-218): original activation capture and independent generation acceptance
--------------------------------------------------------------------------------------
With an executor that captures (``TransformersExecutor(capture=...)``), the declared capture plan is part of the
execution identity and of every attempt record, and a completed generation publishes, in order: trace (lists its
capture manifest and states the capture outcome) -> capture manifest (``captures/<cap_...>.json``: policy-relative
coverage, missing coordinates, failure evidence) -> completion record v2 (binds the trace digest AND the manifest
digest, the observation outcome and the capture status) -> unified acceptance -> marker -> ``completed`` record.

D-208 refines the D-198 M3.1 behaviour: a completed, compliant, integrity-validated generation whose observation
outcome is ``isolated_failure`` (only explicitly classified capture-only failures that left every model forward
completed, D-209) IS accepted - it consumes the question's natural generation and keeps its incomplete/failed
capture status; nothing is regenerated. An observation outcome ``failed`` (unclassified: generation integrity not
established) keeps the M3.1 behaviour: ``completed`` + ``not_decided``, preserved, never accepted automatically,
never regenerated. A version-1 completion record (M3.1) is never reinterpreted as an isolated failure. Capture
failures before a completed generation stay ``failed_technical(capture_failure)`` and are never retried
automatically (D-211). Activation tensors are held in process memory only (D-212); the store records evidence.

Publication guarantees (C6): immutable records are published by ``os.link`` of a fully written, fsynced temporary
file (atomic visibility, exclusive creation). Where hard links are unavailable publication fails closed - there is no
weaker fallback. Guarantee scope: atomic visibility to concurrent readers and process-crash recovery on one local
filesystem. Not established: persistence after OS failure or power loss (directory entries are not fsynced),
network/distributed filesystems, multi-host concurrency.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from ..contracts.capture import (ISOLATED_FAILURE_RULES, CaptureManifest, TRACE_CAPTURE_STATE, capture_manifest_id,
                                 check_manifest_against_attempt, check_manifest_against_trace,
                                 failure_forward_problems, forward_session)
from ..contracts.collection import (AttemptAcceptance, CollectionAssignment, ExecutionRecord, GenerationAttempt,
                                    RetryDeclaration, TechnicalFailure, check_attempt_history,
                                    check_protocol_release_binding, check_single_accepted_generation,
                                    generation_attempt_id)
from ..contracts.common import RecordProvenance
from ..contracts.compute import ComputeMeasurement
from ..contracts.reasoning_trace import ReasoningTrace, TraceBinding, TraceView, reasoning_trace_id
from ..errors import ConfigError, SafetyGateError, SchemaError
from ..storage.ids import artifact_id, canonical_json, content_digest
from .assignments import CollectionProtocol, check_assignment_against_pool, validate_assignments
from .engine import (ScriptedExecutor, SequenceOutcome, SequenceRequest, TransformersExecutor, ViewRecord,
                     expected_views, failure_reason)

ACCEPTANCE_POLICY = "first-compliant-integrity-validated-attempt/1"     # D-195 (owner decision D2)
PUBLICATION = "hardlink-exclusive-atomic/1"
_STATES = ("planned", "running", "failed_technical", "completed")
# D-198 (owner decision D5): whether a capture/observation failure may be retried is decided in M4; until then such
# an attempt is recorded and waits for that policy, never retried automatically.
NO_AUTOMATIC_RETRY = frozenset({"capture_failure"})
_AUTH_ID = "cauth_"
_MARKER_KEYS = {"kind", "version", "protocol_id", "canonical_question_id", "assignment_id", "attempt_id", "trace_id",
                "trace_sha256", "completion_sha256", "policy"}
_COMPLETION_KEYS = {"kind", "version", "protocol_id", "canonical_question_id", "assignment_id", "attempt_id",
                    "attempt_number", "trace_id", "trace_sha256", "emitted_generated_tokens",
                    "processed_generated_tokens", "termination", "prompt_token_sha256", "generated_token_sha256",
                    "observation", "observation_failure_origin", "run_id", "batch_id", "session_id"}
# M4 completion record v2: also binds the capture manifest (digest of its published bytes) and the capture outcome.
_COMPLETION_KEYS_V2 = _COMPLETION_KEYS | {"capture_plan_sha256", "capture_manifest_id", "capture_manifest_sha256",
                                         "capture_status"}
_OBSERVATION = {1: ("not_observed", "complete", "failed"),
                2: ("not_observed", "complete", "isolated_failure", "failed")}


class StoreIntegrityError(SafetyGateError):
    """A stored record or trace is inconsistent; the run refuses to continue rather than guess."""


class PublicationUnsupported(StoreIntegrityError):
    """The filesystem lacks the primitive needed for exclusive atomic publication (fail closed)."""


class AcceptanceError(StoreIntegrityError):
    def __init__(self, attempt_id: str, problems: Sequence[str]):
        super().__init__(f"{attempt_id}: acceptance validation failed:\n  - " + "\n  - ".join(problems))
        self.problems = list(problems)


# -- file primitives ---------------------------------------------------------------------------------------------------


def _bytes(data: Any) -> bytes:
    return (canonical_json(data) + "\n").encode("utf-8")


def _write_tmp(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    with os.fdopen(fd, "wb") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    return tmp


def atomic_replace(path: Path, data: Any) -> str:
    """Atomically (re)write a NON-authoritative note (quarantine reasons only); returns the sha256 written."""
    payload = _bytes(data)
    tmp = _write_tmp(path, payload)
    try:
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return hashlib.sha256(payload).hexdigest()


def create_exclusive(path: Path, data: Any) -> bool:
    """Publish an immutable record: complete content becomes visible atomically and only if ``path`` does not exist
    (``os.link`` of a fully written, fsynced temporary file in the same directory). Identical existing content is
    idempotent (returns False); different content raises. Without hard links publication fails closed
    (:class:`PublicationUnsupported`) - a partially written destination can never appear."""
    return create_exclusive_bytes(path, _bytes(data))


def create_exclusive_bytes(path: Path, payload: bytes, *, before_link: Optional[Callable[[], None]] = None) -> bool:
    """:func:`create_exclusive` for an already serialized canonical payload (published byte for byte, so a caller can
    digest exactly the bytes it published). ``before_link`` is a test-only fault seam between the fsynced temporary
    file and the link."""
    tmp = _write_tmp(path, payload)
    try:
        if before_link is not None:
            before_link()
        try:
            os.link(tmp, path)            # atomic, exclusive; fails if the target exists (POSIX and NTFS)
            return True
        except FileExistsError:
            pass
        except OSError as exc:
            raise PublicationUnsupported(f"{path}: exclusive atomic publication needs hard links on this filesystem "
                                         f"({type(exc).__name__}: {exc}); refusing to publish without them") from exc
    finally:
        Path(tmp).unlink(missing_ok=True)
    if path.read_bytes() != payload:
        raise StoreIntegrityError(f"{path} already exists with different content; immutable records are never "
                                  "overwritten")
    return False


def probe_publication(directory: Path) -> None:
    """Fail closed before any authoritative record is written if the filesystem cannot publish exclusively."""
    probe = directory / f".publication-probe-{uuid.uuid4().hex}"
    try:
        create_exclusive(probe, {"probe": True})
    finally:
        probe.unlink(missing_ok=True)


def sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def token_ids_sha256(ids: Sequence[int]) -> str:
    return hashlib.sha256(canonical_json([int(t) for t in ids]).encode("utf-8")).hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# -- the authority and the protocol-scoped store ------------------------------------------------------------------------


class CollectionAuthority:
    """The supported authoritative storage domain: one local directory tree. ``create=True`` initializes a new
    authority (random id; probes exclusive publication first)."""

    def __init__(self, root: Path, *, create: bool = False):
        self.root = Path(root)
        path = self.root / "authority.json"
        if not path.exists():
            if not create:
                raise ConfigError(f"{self.root} is not a collection authority (no authority.json)")
            self.root.mkdir(parents=True, exist_ok=True)
            probe_publication(self.root)
            create_exclusive(path, {"kind": "natural_collection_authority", "version": 1,
                                    "authority_id": _AUTH_ID + uuid.uuid4().hex, "publication": PUBLICATION,
                                    "created_at": _now()})
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            ok = (data.get("kind") == "natural_collection_authority" and data.get("version") == 1 and
                  isinstance(data.get("authority_id"), str) and data["authority_id"].startswith(_AUTH_ID) and
                  len(data["authority_id"]) == len(_AUTH_ID) + 32)
        except (ValueError, OSError):
            ok = False
        if not ok:
            raise StoreIntegrityError(f"{path}: malformed collection-authority record")
        self.authority_id: str = data["authority_id"]

    def protocol_dir(self, protocol_id: str) -> Path:
        key = hashlib.sha256(protocol_id.encode("utf-8")).hexdigest()[:24]
        return self.root / "protocols" / f"proto_{key}"

    def protocol_store(self, protocol_id: str) -> "NaturalCollectionStore":
        return NaturalCollectionStore(self, protocol_id)


@dataclass
class AssignmentState:
    assignment: CollectionAssignment
    attempts: list[GenerationAttempt]            # latest record of each attempt, by attempt number
    accepted_attempt_id: Optional[str]

    @property
    def last(self) -> Optional[GenerationAttempt]:
        return self.attempts[-1] if self.attempts else None


class NaturalCollectionStore:
    """The authoritative history of ONE collection protocol inside one :class:`CollectionAuthority`."""

    def __init__(self, authority: CollectionAuthority, protocol_id: str):
        if not isinstance(authority, CollectionAuthority):
            raise ConfigError("a collection store is opened through its CollectionAuthority")
        self.authority, self.protocol_id = authority, protocol_id
        self.root = authority.protocol_dir(protocol_id)

    # layout
    def _p(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    def acceptance_key(self, protocol_id: str, canonical_question_id: str) -> str:
        return hashlib.sha256(f"{protocol_id}\x1f{canonical_question_id}".encode("utf-8")).hexdigest()[:32]

    # lock: one writer per protocol history (local filesystem, cooperating processes)
    def acquire(self, *, break_lock: bool = False) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        lock = self._p("protocol.lock")
        if break_lock:
            lock.unlink(missing_ok=True)
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise ConfigError(f"{lock} exists: another process may be writing this protocol history (or a crash "
                              "left it); pass break_lock only if no other process uses it") from None
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"pid": os.getpid(), "at": _now()}))

    def release(self) -> None:
        self._p("protocol.lock").unlink(missing_ok=True)

    # protocol binding and execution identity
    def open_protocol(self, protocol: CollectionProtocol, identity: dict) -> bool:
        """Bind (first use) or verify (resume) the protocol and its execution identity. Returns True on resume."""
        path = self._p("protocol.json")
        data = {"kind": "natural_collection_protocol_binding", "version": 1, "protocol_id": protocol.protocol_id,
                "protocol_digest": protocol.digest, "protocol": protocol.model_dump(mode="json"),
                "storage_authority_id": self.authority.authority_id, "execution_identity": identity}
        if path.exists():
            stored = self._binding()
            diff = sorted(k for k in set(stored["execution_identity"]) | set(identity)
                          if stored["execution_identity"].get(k) != identity.get(k))
            if stored["protocol_digest"] != protocol.digest:
                diff.insert(0, "protocol_digest")
            if diff:
                raise StoreIntegrityError(f"{self.root}: cannot resume protocol {protocol.protocol_id} under a "
                                          f"different identity ({diff}); the history is preserved - a changed "
                                          "protocol, release, model, prompt, engine or configuration is a new "
                                          "protocol")
            return True
        self.root.mkdir(parents=True, exist_ok=True)
        create_exclusive(path, data)
        return False

    def _binding(self) -> dict:
        path = self._p("protocol.json")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise StoreIntegrityError(f"{path}: unreadable protocol binding ({exc})") from None
        if data.get("kind") != "natural_collection_protocol_binding" or data.get("protocol_id") != self.protocol_id \
                or data.get("storage_authority_id") != self.authority.authority_id:
            raise StoreIntegrityError(f"{path}: protocol binding belongs to another protocol or authority")
        return data

    def protocol(self) -> CollectionProtocol:
        p = CollectionProtocol.model_validate(self._binding()["protocol"])
        if p.digest != self._binding()["protocol_digest"]:
            raise StoreIntegrityError(f"{self.root}: stored protocol does not match its digest")
        return p

    def identity(self) -> dict:
        return dict(self._binding()["execution_identity"])

    # execution runs (subordinate invocations; never independent histories)
    def open_run(self, run_id: str, identity_digest: str) -> None:
        if not run_id or "/" in run_id or "\\" in run_id or run_id.startswith("."):
            raise ConfigError(f"invalid run id {run_id!r}")
        path = self._p("runs", run_id, "run.json")
        if path.exists():
            raise ConfigError(f"execution run {run_id!r} already exists in this protocol history; run ids are unique")
        create_exclusive(path, {"kind": "natural_collection_execution_run", "version": 1, "run_id": run_id,
                                "protocol_id": self.protocol_id, "identity_digest": identity_digest,
                                "pid": os.getpid(), "started_at": _now()})

    def runs(self) -> list[str]:
        d = self._p("runs")
        return sorted(p.name for p in d.iterdir() if (p / "run.json").exists()) if d.is_dir() else []

    # M6 (D-256): a history opened once through the indexed store is written only through it, so no writer can add
    # evidence that its index (and its question claims) would not describe
    _indexed_writer = False

    def _guard_indexed(self) -> None:
        if not self._indexed_writer and self._p("indexed.json").exists():
            raise StoreIntegrityError(f"{self.root}: this protocol history is indexed (M6, D-256); write it only "
                                      "through IndexedCollectionStore")

    # M6 run-scope hooks: the plain store keeps the M3-M5 behaviour (every assignment recovered and audited per run)
    def collection_scope(self, given: Sequence[CollectionAssignment]) -> list[CollectionAssignment]:
        return self.assignments()

    def final_audit(self, pool=None, *, render: Optional[Callable] = None,
                    scope: Sequence[CollectionAssignment] = ()) -> dict:
        return verify_store(self, pool, render=render)

    # assignments
    def put_assignment(self, a: CollectionAssignment) -> None:
        self._guard_indexed()
        if a.protocol_id != self.protocol_id:
            raise StoreIntegrityError(f"{a.assignment_id} belongs to protocol {a.protocol_id}, not {self.protocol_id}")
        for other in self.assignments():
            if other.canonical_question_id == a.canonical_question_id and other.assignment_id != a.assignment_id:
                raise StoreIntegrityError(
                    f"{a.canonical_question_id} already has assignment {other.assignment_id} in protocol "
                    f"{self.protocol_id}; another round, role or run cannot open a second natural-generation "
                    "history for the same question (D-141, D-199)")
        create_exclusive(self._p("assignments", f"{a.assignment_id}.json"), a.to_dict())

    def assignments(self) -> list[CollectionAssignment]:
        out = []
        for p in sorted(self._p("assignments").glob("coll_*.json")):
            a = CollectionAssignment.from_dict(json.loads(p.read_text(encoding="utf-8")))
            if p.stem != a.assignment_id:
                raise StoreIntegrityError(f"{p}: file name and assignment id disagree")
            out.append(a)
        return out

    # attempts
    def put_attempt(self, att: GenerationAttempt) -> None:
        self._guard_indexed()
        n = _STATES.index(att.status)
        create_exclusive(self._p("attempts", att.attempt_id, f"{n}-{att.status}.json"), att.to_dict())

    def attempt_records(self, attempt_id: str) -> list[GenerationAttempt]:
        d = self._p("attempts", attempt_id)
        recs = []
        for p in sorted(d.glob("*.json")) if d.is_dir() else []:
            r = GenerationAttempt.from_dict(json.loads(p.read_text(encoding="utf-8")))
            if p.name != f"{_STATES.index(r.status)}-{r.status}.json":
                raise StoreIntegrityError(f"{p}: file name and lifecycle state disagree")
            recs.append(r)
        for r in recs:
            if r.attempt_id != attempt_id:
                raise StoreIntegrityError(f"{d}: holds a record of {r.attempt_id}")
        finals = [r for r in recs if r.status in ("failed_technical", "completed")]
        if len(finals) > 1:
            raise StoreIntegrityError(f"{attempt_id}: both failed and completed")
        if recs and len({r.execution.seed for r in recs}) != 1:
            raise StoreIntegrityError(f"{attempt_id}: lifecycle records disagree on the seed")
        return recs

    def record(self, attempt_id: str, status: str) -> Optional[GenerationAttempt]:
        return next((r for r in self.attempt_records(attempt_id) if r.status == status), None)

    def latest_attempt(self, attempt_id: str) -> Optional[GenerationAttempt]:
        recs = self.attempt_records(attempt_id)
        return max(recs, key=lambda r: _STATES.index(r.status)) if recs else None

    def history(self, a: CollectionAssignment) -> list[GenerationAttempt]:
        out, n = [], 1
        while (rec := self.latest_attempt(generation_attempt_id(a.assignment_id, n))) is not None:
            out.append(rec)
            n += 1
        return out

    # traces (immutable)
    def trace_path(self, attempt_id: str) -> Path:
        return self._p("traces", f"{reasoning_trace_id(attempt_id)}.json")

    def publish_trace(self, trace: ReasoningTrace) -> str:
        """Publish exclusively and read back; returns the sha256 of the bytes as produced in memory."""
        path = self._p("traces", f"{trace.trace_id}.json")
        payload = _bytes(trace.to_dict())
        expected = hashlib.sha256(payload).hexdigest()
        if not create_exclusive(path, trace.to_dict()):
            raise StoreIntegrityError(f"{path} exists: one trace per attempt is published once")
        if sha256_bytes(path) != expected or self.parse_trace(path.read_bytes(), trace.binding.attempt_id) != trace:
            raise StoreIntegrityError(f"{path}: read-back differs from the published trace")
        return expected

    @staticmethod
    def parse_trace(data: bytes, attempt_id: str) -> ReasoningTrace:
        trace = ReasoningTrace.from_dict(json.loads(data.decode("utf-8")))
        if trace.binding is None or trace.binding.attempt_id != attempt_id:
            raise SchemaError(f"trace {trace.trace_id} is bound to another attempt")
        return trace

    def read_trace(self, attempt_id: str) -> tuple[ReasoningTrace, str]:
        """Parse a stored trace and the sha256 of its CURRENT bytes (not evidence of the original content: compare
        it with the completion record)."""
        data = self.trace_path(attempt_id).read_bytes()
        return self.parse_trace(data, attempt_id), hashlib.sha256(data).hexdigest()

    # completion evidence (immutable; binds the authoritative trace digest)
    def completion_path(self, attempt_id: str) -> Path:
        return self._p("completions", f"{attempt_id}.json")

    def publish_completion(self, record: dict) -> str:
        self._guard_indexed()
        _check_completion_shape(record, record.get("attempt_id", ""))
        create_exclusive(self.completion_path(record["attempt_id"]), record)
        return hashlib.sha256(_bytes(record)).hexdigest()

    def read_completion(self, attempt_id: str) -> Optional[tuple[dict, str]]:
        path = self.completion_path(attempt_id)
        if not path.exists():
            return None
        data = path.read_bytes()
        try:
            rec = json.loads(data.decode("utf-8"))
        except ValueError as exc:
            raise StoreIntegrityError(f"{path}: malformed completion record ({exc})") from None
        _check_completion_shape(rec, attempt_id)
        return rec, hashlib.sha256(data).hexdigest()

    # capture manifests (immutable JSON evidence; the tensors themselves are never stored here, D-212)
    def capture_path(self, manifest_id: str) -> Path:
        return self._p("captures", f"{manifest_id}.json")

    def publish_capture_manifest(self, m: CaptureManifest) -> str:
        payload = _bytes(m.to_dict())
        if not create_exclusive(self.capture_path(m.capture_manifest_id), m.to_dict()):
            raise StoreIntegrityError(f"{m.capture_manifest_id} exists: a capture manifest is published once")
        return hashlib.sha256(payload).hexdigest()

    def read_capture_manifest(self, manifest_id: str) -> Optional[tuple[CaptureManifest, str]]:
        path = self.capture_path(manifest_id)
        if not path.exists():
            return None
        data = path.read_bytes()
        try:
            m = CaptureManifest.from_dict(json.loads(data.decode("utf-8")))
        except (ValueError, SchemaError) as exc:
            raise StoreIntegrityError(f"{path}: unreadable capture manifest ({exc})") from None
        if m.capture_manifest_id != manifest_id:
            raise StoreIntegrityError(f"{path}: file name and manifest id disagree")
        return m, hashlib.sha256(data).hexdigest()

    # acceptance markers (validated, never trusted by existence)
    def marker_path(self, protocol_id: str, cq: str) -> Path:
        return self._p("accepted", f"{self.acceptance_key(protocol_id, cq)}.json")

    def read_marker(self, protocol_id: str, cq: str) -> Optional[dict]:
        p = self.marker_path(protocol_id, cq)
        if not p.exists():
            return None
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise StoreIntegrityError(f"{p}: malformed acceptance marker ({exc}); it neither establishes acceptance "
                                      "nor authorizes regeneration (owner decision required)") from None
        if not isinstance(m, dict) or set(m) != _MARKER_KEYS or m.get("kind") != "natural_generation_acceptance" \
                or m.get("version") != 1 or m.get("policy") != ACCEPTANCE_POLICY:
            raise StoreIntegrityError(f"{p}: malformed acceptance marker; it neither establishes acceptance nor "
                                      "authorizes regeneration (owner decision required)")
        if (m["protocol_id"], m["canonical_question_id"]) != (protocol_id, cq):
            raise StoreIntegrityError(f"{p}: acceptance marker names another protocol or question")
        return m

    def publish_marker(self, marker: dict) -> None:
        self._guard_indexed()
        path = self.marker_path(marker["protocol_id"], marker["canonical_question_id"])
        if path.exists():
            existing = self.read_marker(marker["protocol_id"], marker["canonical_question_id"])
            if existing != marker:
                raise StoreIntegrityError(f"{marker['canonical_question_id']}: already accepted "
                                          f"{existing.get('attempt_id')}; a second natural generation is never "
                                          "accepted and an accepted marker is never replaced (D-141)")
            return
        create_exclusive(path, marker)

    # quarantine (move aside, never delete)
    def quarantine(self, path: Path, reason: str) -> Path:
        dest = self._p("quarantine", f"{int(time.time() * 1e6)}-{path.name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), dest)
        atomic_replace(dest.with_suffix(dest.suffix + ".reason.json"), {"original": str(path), "reason": reason})
        return dest

    def sweep_temporaries(self) -> list[str]:
        """Move abandoned publication temporaries (never authoritative) to quarantine. Holder of the lock only."""
        moved = []
        if not self.root.is_dir():
            return moved
        for p in sorted(self.root.rglob(".*.tmp")):
            if "quarantine" in p.relative_to(self.root).parts:
                continue
            moved.append(str(self.quarantine(p, "abandoned publication temporary (never committed)")))
        return moved

    # measurements
    def put_measurement(self, m: ComputeMeasurement) -> None:
        create_exclusive(self._p("compute", f"{m.measurement_id}.json"), m.to_dict())

    def measurements(self) -> list[ComputeMeasurement]:
        return [ComputeMeasurement.from_dict(json.loads(p.read_text(encoding="utf-8")))
                for p in sorted(self._p("compute").glob("cmeas_*.json"))]

    # derived state
    def state(self, a: CollectionAssignment) -> AssignmentState:
        marker = self.read_marker(a.protocol_id, a.canonical_question_id)
        if marker is not None and marker["assignment_id"] != a.assignment_id:
            raise StoreIntegrityError(f"{a.canonical_question_id}: acceptance marker names another assignment")
        return AssignmentState(a, self.history(a), marker["attempt_id"] if marker else None)

    def all_attempts(self) -> list[GenerationAttempt]:
        out = []
        d = self._p("attempts")
        for sub in sorted(d.iterdir()) if d.is_dir() else []:
            rec = self.latest_attempt(sub.name)
            if rec is not None:
                out.append(rec)
        return out

    def traces(self) -> list[ReasoningTrace]:
        return [ReasoningTrace.from_dict(json.loads(p.read_text(encoding="utf-8")))
                for p in sorted(self._p("traces").glob("rtrace_*.json"))]


def _check_completion_shape(rec: Any, attempt_id: str) -> None:
    """Version 1 (M3.1) and version 2 (M4: capture binding) completion records; each with its exact key set."""
    version = rec.get("version") if isinstance(rec, dict) else None
    keys = {1: _COMPLETION_KEYS, 2: _COMPLETION_KEYS_V2}.get(version)
    if keys is None or set(rec) != keys or rec.get("kind") != "natural_generation_completion" or \
            rec.get("attempt_id") != attempt_id or rec.get("observation") not in _OBSERVATION[version]:
        raise StoreIntegrityError(f"{attempt_id}: malformed completion record")
    if version == 2:
        # a v2 record always binds the plan; the manifest (id, digest, status together) may be absent only when the
        # observation failed so that no consistent manifest could be built (M4.1: previously this raised and
        # crashed the collection instead of preserving the completed generation as unresolved)
        binding = (rec["capture_manifest_id"], rec["capture_manifest_sha256"], rec["capture_status"])
        if rec["capture_plan_sha256"] is None or (None in binding and binding != (None, None, None)) or                 (binding == (None, None, None) and rec["observation"] != "failed"):
            raise StoreIntegrityError(f"{attempt_id}: malformed completion record (capture binding)")


# -- the collection environment ----------------------------------------------------------------------------------------


@dataclass
class CollectionEnvironment:
    """Everything that defines the execution identity of a protocol history."""

    protocol: CollectionProtocol
    pool: Any                                  # ValidatedMasterPool
    executor: Any                              # engine.TransformersExecutor | engine.ScriptedExecutor
    render: Callable[[str], tuple[tuple[int, ...], str]]    # question text -> (prompt ids, prompt text)
    decode: Callable[[Sequence[int]], str]
    provenance: RecordProvenance
    prompt_template_sha256: str
    config_sha256: Optional[str] = None
    library_versions: Optional[dict] = None
    observe_attempt: Optional[Callable[[str], None]] = None     # test instrumentation hook (called per dispatch)

    def identity(self) -> dict:
        p, ex = self.protocol, self.executor
        return {"kind": "natural_collection_execution_identity", "version": 2, "protocol_id": p.protocol_id,
                "protocol_digest": p.digest, "dedup_release_id": p.dedup_release_id,
                "role_manifest_id": p.role_manifest_id, "release_kind": p.release_kind,
                "storage_authority_id": p.storage_authority_id,
                "model_id": ex.model_id, "model_revision": ex.model_revision,
                "tokenizer_revision": ex.tokenizer_revision, "prompt_template_id": p.generation_policy.prompt_template_id,
                "prompt_template_sha256": self.prompt_template_sha256, "engine": ex.engine, "backend": ex.backend,
                "precision": ex.precision, "device": ex.device, "batch_size": ex.batch_size,
                "attn_implementation": ex.attn_implementation, "eos_token_ids": sorted(int(t) for t in ex.eos_ids),
                "config_sha256": self.config_sha256, "namespace": self.provenance.namespace,
                "synthetic": self.provenance.synthetic, **_capture_identity(ex)}


def _capture_identity(ex) -> dict:
    """M4: the declared capture plan is part of the execution identity (absent - not None - without capture, so
    M3 identities are unchanged). M4.1 C6: so are the limits of the sink actually constructed - they determine when
    capacity failures occur and hence the missingness mechanism. The plan digest stays policy-specific; the resource
    limits are bound separately, never folded into it."""
    plan = getattr(ex, "capture_plan_sha256", None)
    if plan is None:
        return {}
    limits = ex.capture_sink_limits
    out = {"capture_plan_sha256": plan, "capture_policy_id": ex.capture_policy_id,
           "capture_sink_max_vectors": limits["max_vectors"], "capture_sink_max_bytes": limits["max_bytes"]}
    storage = getattr(ex, "capture_storage_identity", None)
    if storage is not None:                 # M5: only when storage is used (M4 identities unchanged)
        out.update(capture_storage_config_sha256=storage["config_sha256"],
                   capture_storage_format=storage["store_format"])
    return out


def _check_environment(env: CollectionEnvironment, store: NaturalCollectionStore) -> None:
    p, ex = env.protocol, env.executor
    pol = p.generation_policy
    problems = []
    if not isinstance(ex, (TransformersExecutor, ScriptedExecutor)):
        problems.append(f"unsupported executor {type(ex).__name__} (only the engine and the scripted fixture)")
    if store.protocol_id != p.protocol_id:
        problems.append(f"store holds protocol {store.protocol_id}, not {p.protocol_id}")
    if p.storage_authority_id is None:
        problems.append("the protocol is not bound to an authoritative collection store (storage_authority_id)")
    elif p.storage_authority_id != store.authority.authority_id:
        problems.append(f"protocol {p.protocol_id} is bound to authority {p.storage_authority_id}; this store is "
                        f"{store.authority.authority_id} - redirecting a protocol's history to another storage root "
                        "is unsupported (D-199)")
    if (pool_id := (env.pool.release_id, env.pool.manifest_id)) != (p.dedup_release_id, p.role_manifest_id):
        problems.append(f"pool {pool_id} is not the protocol's release/manifest (D-183)")
    if pol.backend != ex.backend:
        problems.append(f"policy backend {pol.backend} != executor backend {ex.backend}")
    if pol.execution_engine is not None and pol.execution_engine != ex.engine:
        problems.append(f"policy engine {pol.execution_engine} != executor engine {ex.engine}")
    if (pol.model_id, pol.model_revision, pol.tokenizer_revision) != (ex.model_id, ex.model_revision,
                                                                       ex.tokenizer_revision):
        problems.append("executor model/tokenizer identity differs from the generation policy")
    if pol.prompt_template_sha256 is not None and pol.prompt_template_sha256 != env.prompt_template_sha256:
        problems.append("prompt template digest differs from the generation policy")
    if env.provenance.namespace != "test" or not env.provenance.synthetic:
        problems.append("M3 writes only synthetic test-namespace collection records")
    capturing = getattr(ex, "capture_plan_sha256", None) is not None
    if capturing and not isinstance(ex, TransformersExecutor):
        problems.append("original activation capture runs only in the Transformers engine")
    if pol.capture_policy_id != (ex.capture_policy_id if capturing else None):
        problems.append(f"generation policy declares capture policy {pol.capture_policy_id!r} but the executor "
                        f"captures {getattr(ex, 'capture_policy_id', None) if capturing else None!r} (the capture "
                        "plan is fixed before execution, D-213)")
    if problems:
        raise SafetyGateError("collection environment refused:\n  - " + "\n  - ".join(problems))


# -- record builders ---------------------------------------------------------------------------------------------------


def _retry_policy_id(a: CollectionAssignment) -> str:
    return f"technical-retry/limit={a.technical_retry_limit}"


def _retry_allowed(a: CollectionAssignment, attempts: Sequence[GenerationAttempt]) -> bool:
    return a.technical_retry_limit is not None and len(attempts) <= a.technical_retry_limit


def _execution(env: CollectionEnvironment, a: CollectionAssignment, n: int, *, batch_row: Optional[int] = None,
               batch_size: Optional[int] = None, extra: Optional[dict] = None) -> ExecutionRecord:
    p, ex = env.protocol, env.executor
    sp = p.seed_policy
    return ExecutionRecord(
        backend=ex.backend, device=ex.device, precision=ex.precision, attn_implementation=ex.attn_implementation,
        batch_size=batch_size or ex.batch_size, batch_row=batch_row,
        seed=sp.seed_for(protocol_id=p.protocol_id, assignment_id=a.assignment_id, attempt_number=n),
        rng_scope="per_question_stream",
        rng_stream_id=sp.stream_id(protocol_id=p.protocol_id, assignment_id=a.assignment_id, attempt_number=n),
        library_versions=dict(env.library_versions or {}),
        extra={"engine": ex.engine, "seed_policy": f"{sp.policy_id}/{sp.policy_version}",
               "seed_retry_mode": sp.retry_mode, **(extra or {})})


def _attempt(env: CollectionEnvironment, a: CollectionAssignment, n: int, status: str, *,
             previous: Optional[GenerationAttempt] = None, execution: Optional[ExecutionRecord] = None,
             extra: Optional[dict] = None, **fields) -> GenerationAttempt:
    retry = None
    if n > 1:
        if previous is None or previous.failure is None:   # pragma: no cover - guarded by the caller
            raise SchemaError("a retry follows a recorded technical failure")
        retry = RetryDeclaration(previous_attempt_id=previous.attempt_id, reason=previous.failure,
                                 retry_policy_id=_retry_policy_id(a))
    pol = a.generation_policy
    plan = getattr(env.executor, "capture_plan_sha256", None)
    if plan is not None:
        fields.setdefault("capture_policy_id", env.executor.capture_policy_id)
        fields.setdefault("capture_plan_sha256", plan)
    return GenerationAttempt(attempt_id=generation_attempt_id(a.assignment_id, n), assignment_id=a.assignment_id,
                             canonical_question_id=a.canonical_question_id, attempt_number=n, retry=retry,
                             model_revision=pol.model_revision, tokenizer_revision=pol.tokenizer_revision,
                             execution=execution or _execution(env, a, n, extra=extra), status=status,
                             provenance=env.provenance, **fields)


def _trace_views(views: Sequence[ViewRecord]) -> list[TraceView]:
    return [TraceView(view_id="standard" if v.kind == "standard_boundary" else "extended", kind=v.kind,
                      generated_token_end=v.generated_token_end, processed_generated_tokens=v.processed_at_boundary,
                      termination=v.termination, right_censored=v.right_censored,
                      processed_after_boundary=v.processed_after_boundary) for v in views]


def _effective_sampling(pol) -> dict:
    return {"temperature": pol.sampling.temperature, "top_p": pol.sampling.top_p, "top_k": pol.sampling.top_k,
            "min_p": None, "repetition_penalty": 1.0, "max_new_tokens": pol.sampling.max_new_tokens,
            "standard_boundary_tokens": pol.standard_boundary_tokens,
            "extended_boundary_tokens": pol.extended_boundary_tokens}


def _standard(pol) -> int:
    return pol.standard_boundary_tokens or pol.sampling.max_new_tokens


def build_trace(env: CollectionEnvironment, a: CollectionAssignment, att: GenerationAttempt,
                outcome: SequenceOutcome, prompt_text: str,
                capture: Optional[CaptureManifest] = None, capture_unknown: bool = False) -> ReasoningTrace:
    pol, ex = a.generation_policy, env.executor
    if outcome.generation_kind != "natural":
        raise SchemaError(f"{att.attempt_id}: a {outcome.generation_kind} execution is no natural generation")
    q = env.pool.question(a.canonical_question_id)
    n, processed = outcome.emitted_generated_tokens, outcome.processed_generated_tokens
    terminal = ("no_generated_tokens" if n == 0 else "processed_in_active_trajectory" if processed == n
                else "emitted_not_processed")
    return ReasoningTrace(
        trace_id=reasoning_trace_id(att.attempt_id), trace_origin="revised_pipeline",
        binding=TraceBinding(canonical_question_id=a.canonical_question_id, leakage_group_id=a.leakage_group_id,
                             collection_assignment_id=a.assignment_id, attempt_id=att.attempt_id,
                             research_role=a.research_role, role_manifest_id=a.role_manifest_id,
                             dedup_release_id=a.dedup_release_id),
        problem_id=q.wording_source_record_id, generation_kind="natural", model_id=pol.model_id,
        model_revision=pol.model_revision, tokenizer_revision=pol.tokenizer_revision,
        prompt_template_id=pol.prompt_template_id, prompt_template_sha256=env.prompt_template_sha256,
        prompt_text=prompt_text, prompt_token_ids=list(outcome.prompt_token_ids),
        generated_token_ids=list(outcome.generated_token_ids), generated_text=env.decode(outcome.generated_token_ids),
        sampling=pol.sampling, effective_sampling=_effective_sampling(pol),
        seed=outcome.seed, effective_seed=outcome.seed, seed_scope="per_question_stream", backend=ex.backend,
        precision=ex.precision, device=ex.device, batch_size=outcome.batch_size, generation_length=n,
        termination=outcome.termination, eos_emitted=outcome.termination == "eos",
        truncated=outcome.termination == "max_new_tokens",
        # batch timings are shared by every sequence of the physical batch: never per-trace runtime (D-205)
        runtime_seconds=None,
        library_versions=dict(env.library_versions or {}),
        synthetic_fixture_id="m3-scripted" if ex.backend == "scripted_fixture" else None,
        processed_generated_tokens=processed, terminal_token=terminal, views=_trace_views(outcome.views),
        activation_capture=("unknown" if capture_unknown else "not_captured" if capture is None
                            else TRACE_CAPTURE_STATE[capture.capture_status]),
        capture_manifest_ids=[capture.capture_manifest_id] if capture is not None else [],
        provenance=env.provenance)


# -- unified acceptance validation (C4) -------------------------------------------------------------------------------


@dataclass
class AcceptanceEvidence:
    trace: ReasoningTrace
    trace_sha256: str
    completion: dict
    completion_sha256: str
    attempt: GenerationAttempt


def check_generation_acceptance(store: NaturalCollectionStore, a: CollectionAssignment, attempt_id: str, *,
                                pool=None, render: Optional[Callable] = None,
                                marker: Optional[dict] = None) -> AcceptanceEvidence:
    """THE acceptance validator, used by normal acceptance, recovery, resume and final verification.

    Checks, against the authoritative protocol history: protocol/release/manifest binding and the pool views
    (pool-view equivalent of ``check_assignment_against_manifest``); attempt history and first-compliant order
    (``check_attempt_history``; every earlier attempt failed technically; no later attempt); the seed and retry
    policies; completion evidence and the trace's bytes against its authoritative digest; trace identity and binding;
    model, tokenizer, backend, engine, precision and namespace identity; the exact expected prompt (digest fixed at
    planning; re-rendered from the canonical wording when ``render`` is given; never by retokenizing the generation);
    sampling; termination, caps, emitted/processed accounting and standard/extended views; observation outcome; and
    the acceptance marker when given. Missing identity is never a wildcard. Raises :class:`AcceptanceError` listing
    every problem. Structural provenance only: it does not re-execute the model."""
    problems: list[str] = []

    def need(cond: bool, msg: str) -> None:
        if not cond:
            problems.append(msg)

    proto, ident = store.protocol(), store.identity()
    pol = proto.generation_policy
    # protocol, release, manifest
    need(a.protocol_id == proto.protocol_id == store.protocol_id, "assignment belongs to another protocol")
    need(a.generation_policy == pol, "assignment generation policy differs from the protocol")
    need((a.dedup_release_id, a.role_manifest_id) == (proto.dedup_release_id, proto.role_manifest_id),
         "assignment release/manifest differs from the protocol binding (D-183)")
    need(a.execution == proto.execution, "assignment purpose or input origin differs from the protocol (TV-I2.1)")
    need(a.research_role in proto.roles, f"role {a.research_role} is not collected by the protocol")
    need(a.technical_retry_limit == proto.technical_retry_limit, "assignment retry limit differs from the protocol")
    try:
        check_protocol_release_binding([a])
        if pool is not None:
            check_assignment_against_pool(a, pool)
    except SchemaError as exc:
        problems.append(str(exc))
    # attempt history and first-compliant order
    history = store.history(a)
    try:
        check_attempt_history(a, history)
    except SchemaError as exc:
        problems.append(str(exc))
    att = next((h for h in history if h.attempt_id == attempt_id), None)
    if att is None:
        raise AcceptanceError(attempt_id, problems + ["no attempt record"])
    need(history[-1].attempt_id == attempt_id, "a later attempt exists: only the first compliant attempt is accepted")
    need(all(h.status == "failed_technical" for h in history if h.attempt_number < att.attempt_number),
         "an earlier attempt did not fail technically (first compliant attempt)")
    need(att.status in ("running", "completed"), f"attempt status {att.status} cannot be accepted")
    planned = store.record(attempt_id, "planned")
    need(planned is not None, "no planned record (expected prompt and seed were never fixed)")
    sp = proto.seed_policy
    seed = sp.seed_for(protocol_id=proto.protocol_id, assignment_id=a.assignment_id, attempt_number=att.attempt_number)
    stream = sp.stream_id(protocol_id=proto.protocol_id, assignment_id=a.assignment_id,
                          attempt_number=att.attempt_number)
    for rec in store.attempt_records(attempt_id):
        e = rec.execution
        need(e.seed == seed and e.rng_stream_id == stream and e.rng_scope == "per_question_stream",
             f"{rec.status} record: seed or RNG stream differs from the seed policy")
        need(e.backend == ident["backend"] == pol.backend, f"{rec.status} record: backend differs")
        need(e.extra.get("engine") == ident["engine"], f"{rec.status} record: execution engine differs")
        need(e.extra.get("seed_policy") == f"{sp.policy_id}/{sp.policy_version}" and
             e.extra.get("seed_retry_mode") == sp.retry_mode, f"{rec.status} record: seed policy differs")
    if pol.execution_engine is not None:
        need(ident["engine"] == pol.execution_engine, "execution engine differs from the generation policy")
    if att.attempt_number > 1:
        need(att.retry is not None and att.retry.retry_policy_id == _retry_policy_id(a),
             "retry declaration does not cite the protocol's retry policy")
    # completion evidence and artifact integrity
    comp_pair = store.read_completion(attempt_id)
    if comp_pair is None:
        raise AcceptanceError(attempt_id, problems + ["no completion evidence: a trace file alone is never a "
                                                      "completed execution"])
    comp, comp_sha = comp_pair
    tid = reasoning_trace_id(attempt_id)
    need((comp["protocol_id"], comp["canonical_question_id"], comp["assignment_id"], comp["attempt_number"],
          comp["trace_id"]) == (proto.protocol_id, a.canonical_question_id, a.assignment_id, att.attempt_number, tid),
         "completion record names another protocol, question, assignment, attempt or trace")
    # D-208: an established isolated capture-only failure does not block acceptance; an unclassified observation
    # failure (generation integrity not established) does, and a v1 (M3.1) record is never reinterpreted
    acceptable = ("not_observed", "complete") if comp["version"] == 1 else ("not_observed", "complete",
                                                                            "isolated_failure")
    need(comp["observation"] in acceptable,
         f"observation {comp['observation']} ({comp['observation_failure_origin']}): generation integrity is not "
         "established by an unclassified observation failure; preserved, never accepted automatically (D-208)")
    path = store.trace_path(attempt_id)
    if not path.exists():
        raise AcceptanceError(attempt_id, problems + ["trace artifact missing"])
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != comp["trace_sha256"]:
        raise AcceptanceError(attempt_id, problems + [f"trace bytes ({actual[:12]}) differ from the authoritative "
                                                      f"completion digest ({comp['trace_sha256'][:12]})"])
    try:
        trace = store.parse_trace(data, attempt_id)
    except (ValueError, SchemaError) as exc:
        raise AcceptanceError(attempt_id, problems + [f"trace unreadable: {exc}"]) from None
    # trace identity and binding
    b = trace.binding
    need(trace.trace_id == tid and trace.trace_origin == "revised_pipeline" and trace.generation_kind == "natural",
         "trace identity/origin/kind")
    need((b.canonical_question_id, b.leakage_group_id, b.collection_assignment_id, b.attempt_id, b.research_role,
          b.role_manifest_id, b.dedup_release_id) ==
         (a.canonical_question_id, a.leakage_group_id, a.assignment_id, attempt_id, a.research_role,
          a.role_manifest_id, a.dedup_release_id), "trace binding differs from the assignment/attempt")
    need((trace.model_id, trace.model_revision, trace.tokenizer_revision) ==
         (pol.model_id, pol.model_revision, pol.tokenizer_revision) ==
         (ident["model_id"], ident["model_revision"], ident["tokenizer_revision"]),
         "model/tokenizer identity or revision differs")
    need((att.model_revision, att.tokenizer_revision) == (pol.model_revision, pol.tokenizer_revision),
         "attempt model/tokenizer revision differs")
    need((trace.backend, trace.precision, trace.device) == (ident["backend"], ident["precision"], ident["device"]),
         "backend/precision/device differs from the execution identity")
    need((trace.provenance.namespace, trace.provenance.synthetic) == (ident["namespace"], ident["synthetic"]),
         "trace namespace/synthetic marking differs")
    # exact prompt
    need(trace.prompt_template_id == pol.prompt_template_id, "prompt template id differs")
    need(trace.prompt_template_sha256 == ident["prompt_template_sha256"] and
         (pol.prompt_template_sha256 is None or pol.prompt_template_sha256 == trace.prompt_template_sha256),
         "prompt template digest differs")
    prompt_sha = token_ids_sha256(trace.prompt_token_ids)
    if planned is not None:
        need(planned.execution.extra.get("prompt_token_sha256") == prompt_sha == comp["prompt_token_sha256"],
             "prompt token ids differ from the expected prompt fixed at planning")
        if pool is not None:
            q = pool.question(a.canonical_question_id)
            need(q.wording_text is not None and
                 planned.execution.extra.get("question_wording_sha256") == text_sha256(q.wording_text),
                 "canonical representative wording differs from the one planned")
            if render is not None and q.wording_text is not None:
                need(list(render(q.wording_text)[0]) == list(trace.prompt_token_ids),
                     "re-rendered expected prompt differs from the recorded prompt token ids")
    # sampling and seed
    need(trace.sampling == pol.sampling and trace.effective_sampling == _effective_sampling(pol),
         "sampling configuration differs from the generation policy")
    need(trace.seed == trace.effective_seed == seed and trace.seed_scope == "per_question_stream",
         "trace seed differs from the assigned seed")
    # termination, caps, accounting, views
    gen = list(trace.generated_token_ids)
    n, cap, std = len(gen), pol.sampling.max_new_tokens, _standard(pol)
    eos = set(ident["eos_token_ids"])
    need(trace.generation_length == n == comp["emitted_generated_tokens"], "emitted token count differs")
    need(trace.termination in ("eos", "max_new_tokens") and trace.termination == comp["termination"],
         "termination is not a completed natural termination")
    if trace.termination == "eos":
        need(n >= 1 and gen[-1] in eos and not any(t in eos for t in gen[:-1]) and n <= cap,
             "EOS termination does not match the generated ids")
    elif trace.termination == "max_new_tokens":
        need(n == cap and not any(t in eos for t in gen), "cap termination does not match the generation cap")
    need(trace.eos_emitted == (trace.termination == "eos") and trace.truncated == (trace.termination ==
                                                                                    "max_new_tokens"),
         "eos/truncation flags contradict the termination")
    need(trace.processed_generated_tokens == max(n - 1, 0) == comp["processed_generated_tokens"],
         "processed generated tokens must be emitted - 1 (terminal token emitted, not processed)")
    need(n <= std or pol.extended_boundary_tokens is not None, "generation exceeds the standard boundary without a "
                                                               "preassigned extension")
    need(comp["generated_token_sha256"] == token_ids_sha256(gen), "generated ids differ from the completion record")
    if trace.termination in ("eos", "max_new_tokens"):
        need(trace.views == _trace_views(expected_views(n, trace.termination, std)),
             "standard/extended views contradict the boundaries and the token accounting")
    if att.status == "completed":
        need((att.termination, att.emitted_generated_tokens, att.processed_generated_tokens, att.trace_id) ==
             (trace.termination, n, trace.processed_generated_tokens, tid), "completed record differs from the trace")
        need(att.execution.extra.get("trace_sha256") == comp["trace_sha256"], "completed record digest differs")
    _check_capture_evidence(store, ident, comp, trace, att, planned, need)
    if marker is not None:
        need((marker["assignment_id"], marker["attempt_id"], marker["trace_id"], marker["trace_sha256"],
              marker["completion_sha256"]) == (a.assignment_id, attempt_id, tid, comp["trace_sha256"], comp_sha),
             "acceptance marker does not reference this integrity-bound completed execution")
    if problems:
        raise AcceptanceError(attempt_id, problems)
    return AcceptanceEvidence(trace, comp["trace_sha256"], comp, comp_sha, att)


def _check_capture_evidence(store: NaturalCollectionStore, ident: dict, comp: dict, trace: ReasoningTrace,
                            att: GenerationAttempt, planned: Optional[GenerationAttempt], need) -> None:
    """Capture part of the unified validator (M4): the declared plan, the published manifest bytes against the
    completion digest, the manifest against the trace and attempt, and the observation outcome against the
    manifest's coverage and failure evidence. Capture completeness is checked for consistency only: an incomplete
    or failed capture does not block acceptance (D-208), and nothing here establishes storage or eligibility."""
    plan = ident.get("capture_plan_sha256")
    v2 = comp["version"] == 2
    if plan is None:
        need(trace.activation_capture == "not_captured" and not trace.capture_manifest_ids,
             "trace claims a capture the execution identity did not declare")
        need(not v2 or (comp["capture_manifest_id"] is None and comp["capture_status"] is None),
             "completion binds a capture the execution identity did not declare")
        need(comp["observation"] != "isolated_failure", "isolated capture failure without a declared capture")
        return
    if not v2:
        need(False, "a capturing execution needs a version-2 completion record binding its capture manifest")
        return
    need(comp["capture_plan_sha256"] == plan, "completion capture plan differs from the execution identity")
    for rec in [r for r in (planned, att) if r is not None]:
        need((rec.capture_plan_sha256, rec.capture_policy_id) == (plan, ident.get("capture_policy_id")),
             f"{rec.status} record: capture plan differs from the plan declared before execution")
    cid = capture_manifest_id(trace.trace_id, att.attempt_id, "original_generation", "natural", None, None, plan)
    if comp["observation"] == "failed" and comp["capture_manifest_id"] is None:
        return                                     # capture evidence unusable: already a blocking problem above
    need(comp["capture_manifest_id"] == cid, "completion names another capture manifest")
    try:
        pair = store.read_capture_manifest(cid)
    except StoreIntegrityError as exc:
        need(False, str(exc))
        return
    if pair is None:
        need(False, "capture manifest missing")
        return
    m, sha = pair
    need(sha == comp["capture_manifest_sha256"], f"capture manifest bytes ({sha[:12]}) differ from the "
                                                 f"authoritative completion digest")
    need(m.capture_status == comp["capture_status"], "completion capture status differs from the manifest")
    need(m.details.get("observation") == comp["observation"], "manifest observation differs from the completion")
    try:
        check_manifest_against_trace(m, trace)
        if att.status == "completed":
            check_manifest_against_attempt(m, att)
    except SchemaError as exc:
        need(False, f"capture manifest: {exc}")
    # M4.1 C6: the manifest records the limits of the sink that actually ran; they must be the bound ones
    bounds = m.details.get("sink_bounds")
    need(bounds == {"max_vectors": ident.get("capture_sink_max_vectors"),
                    "max_bytes": ident.get("capture_sink_max_bytes")},
         f"capture sink limits {bounds} differ from the execution identity")
    # M4.1 C4: the recorded evidence must itself establish the outcome - never a self-declared flag
    session = m.details.get("session_id")
    need(session is not None and session == comp.get("session_id"),
         "capture manifest session differs from the completion's session")
    for i, f in enumerate(m.observation_failures):
        if f.forward_id is not None:
            need(forward_session(f.forward_id) == session,
                 f"observation failure {i} names a forward of another session")
    unexplained = sorted({c.layer for c in m.layers for f in c.failures if f.observation_failure is None})
    obs = comp["observation"]
    if obs == "complete":
        need(m.capture_status in ("complete", "not_applicable") and not m.observation_failures,
             "a complete observation needs complete policy-relative coverage and no recorded failure")
    elif obs == "isolated_failure":
        need(bool(m.observation_failures) and
             all(f.classification == "isolated_capture_only" and f.reason in ISOLATED_FAILURE_RULES and
                 f.stage in ISOLATED_FAILURE_RULES[f.reason][0] and f.model_forward_completed is True
                 for f in m.observation_failures),
             "an isolated capture failure is established only by failures the shared isolation rules classify as "
             "capture-only, with every model forward completed (D-209, M4.1 C4)")
    elif obs == "not_observed":
        need(False, "a capturing execution reported no observation")
    need(not unexplained or obs == "failed",
         f"missing coordinates without attributed failure evidence at layers {unexplained}")
    # forward attribution (M4.1 C4; strengthened in M5 for the deferred case B) - checked after the outcome rules,
    # so a self-declared outcome is reported against the shared isolation rules first
    for problem in failure_forward_problems(m):
        need(False, f"capture failure attribution: {problem}")


# -- compute accounting (D-205) -----------------------------------------------------------------------------------------


def _measure(env, subject_kind: str, subject_id: str, metric: str, value: Optional[float], unit: str, scope: str, *,
             timing: Optional[str] = None) -> ComputeMeasurement:
    q = "unknown" if value is None else "measured"
    mid = artifact_id("compute_measurement", {"subject": [subject_kind, subject_id], "metric": metric,
                                              "scope": "inference_time", "measurement_scope": scope})
    return ComputeMeasurement(measurement_id=mid, cost_scope="inference_time", subject_kind=subject_kind,
                              subject_id=subject_id, metric=metric, quantity=q, value=value, unit=unit,
                              measurement_scope=scope, timing_method=timing if value is not None else None,
                              observed_at=datetime.now(timezone.utc), provenance=env.provenance)


def compute_measurements(env, att: GenerationAttempt, outcome: SequenceOutcome, batch_id: str) -> list:
    """Per-attempt: exact token counts (individually attributable, measured). Per-attempt timings are ``unknown``:
    the only measured times belong to the shared physical batch (:func:`batch_measurements`)."""
    prompt = len(outcome.prompt_token_ids)
    shared = f"not individually attributable: shared physical batch {batch_id} (see its run-scoped measurement)"
    a = att.attempt_id
    return [
        _measure(env, "generation_attempt", a, "generated_tokens", outcome.emitted_generated_tokens, "tokens",
                 "emitted generated tokens"),
        _measure(env, "generation_attempt", a, "processed_tokens", prompt + outcome.processed_generated_tokens,
                 "tokens", "prompt tokens (prefill) + generated tokens fed back (decode); excludes padding"),
        _measure(env, "generation_attempt", a, "excluded_computation", outcome.inactive_row_forwards, "forwards",
                 "post-termination inactive-row forwards (rows are removed from the batch at termination)"),
        _measure(env, "generation_attempt", a, "prefill_duration", None, "seconds", shared),
        _measure(env, "generation_attempt", a, "decode_duration", None, "seconds", shared),
    ]


def batch_measurements(env, batch_id: str, outcomes: Sequence[SequenceOutcome]) -> list:
    """One measured prefill and decode wall time per physical batch (``subject_kind='run'``, ``subject_id`` = batch).
    Summing these gives actual execution time; per-attempt timings are never measured and never summed."""
    timed = [o for o in outcomes if o.decode_seconds is not None]
    prefill = timed[0].prefill_seconds if timed else None
    decode = max(o.decode_seconds for o in timed) if timed else None
    scope = (f"whole physical batch {batch_id}: {len(outcomes)} sequences "
             f"({', '.join(sorted(o.sequence_id for o in outcomes))}); one shared measurement")
    return [_measure(env, "run", batch_id, "prefill_duration", prefill, "seconds", scope, timing="perf_counter"),
            _measure(env, "run", batch_id, "decode_duration", decode, "seconds", scope, timing="perf_counter")]


# -- the collection runner -----------------------------------------------------------------------------------------------


@dataclass
class CollectionReport:
    assignments: int
    accepted: int
    failed_awaiting_policy: list[str]
    attempts_executed: int
    recovered: list[str]
    resumed: bool
    run_id: str = ""
    unresolved: list[str] = field(default_factory=list)          # completed/uncertain evidence awaiting the owner
    deferred_capture: list[str] = field(default_factory=list)    # unclassified observation failure (D-198/D-208)
    batches: list[list[str]] = field(default_factory=list)
    # M4: accepted generations whose capture is not complete (isolated capture-only failure; D-208), and the
    # in-process capture results of this invocation (activations.capture.SequenceCapture; never serialized, D-212)
    accepted_capture_incomplete: list[str] = field(default_factory=list)
    captures: dict = field(default_factory=dict)
    # M5: trace-level activation storage outcome per attempt (separate records bound to the capture evidence; the
    # completion and acceptance records are never modified) and storage problems that left no record
    storage: dict = field(default_factory=dict)
    storage_problems: list[str] = field(default_factory=list)
    # M6.2 (D-278): the STRUCTURED identity of every unresolved entry (attempt, assignment, canonical question,
    # protocol, attempt number) with its diagnostic text kept verbatim; ``unresolved`` stays the M3-M5 text list
    unresolved_attempts: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "captures"}


def _previous(store: NaturalCollectionStore, a: CollectionAssignment, att: GenerationAttempt):
    if att.attempt_number == 1:
        return None
    return store.latest_attempt(generation_attempt_id(a.assignment_id, att.attempt_number - 1))


def _fail(store, env, a, att: GenerationAttempt, reason: str, detail: str, extra: dict) -> GenerationAttempt:
    failed = _attempt(env, a, att.attempt_number, "failed_technical", previous=_previous(store, a, att),
                      failure=TechnicalFailure(reason_code=reason, detail=detail[:2000]), extra=extra)
    store.put_attempt(failed)
    return failed


def _completion_record(a, att, trace, sha, *, observation: str, origin: Optional[str], run_id: Optional[str],
                       batch_id: Optional[str], session_id: Optional[str], capture: Optional[dict] = None) -> dict:
    """Version 1 without capture (M3.1 record, unchanged); version 2 when the execution captures (M4)."""
    rec = _completion_v1(a, att, trace, sha, observation=observation, origin=origin, run_id=run_id,
                         batch_id=batch_id, session_id=session_id)
    if capture is not None:
        rec.update(version=2, **capture)
    return rec


def _completion_v1(a, att, trace, sha, *, observation: str, origin: Optional[str], run_id: Optional[str],
                   batch_id: Optional[str], session_id: Optional[str]) -> dict:
    return {"kind": "natural_generation_completion", "version": 1, "protocol_id": a.protocol_id,
            "canonical_question_id": a.canonical_question_id, "assignment_id": a.assignment_id,
            "attempt_id": att.attempt_id, "attempt_number": att.attempt_number, "trace_id": trace.trace_id,
            "trace_sha256": sha, "emitted_generated_tokens": trace.generation_length,
            "processed_generated_tokens": trace.processed_generated_tokens, "termination": trace.termination,
            "prompt_token_sha256": token_ids_sha256(trace.prompt_token_ids),
            "generated_token_sha256": token_ids_sha256(trace.generated_token_ids), "observation": observation,
            "observation_failure_origin": origin, "run_id": run_id, "batch_id": batch_id, "session_id": session_id}


def _complete_record(env, store, a, att, ev_trace, comp: dict, accepted: bool,
                     outcome: Optional[SequenceOutcome]) -> GenerationAttempt:
    extra = {"trace_sha256": comp["trace_sha256"], "run_id": comp["run_id"], "batch_id": comp["batch_id"],
             "observation": comp["observation"]}
    if comp["version"] == 2 and comp["capture_manifest_id"] is not None:
        extra.update(capture_status=comp["capture_status"], capture_manifest_sha256=comp["capture_manifest_sha256"])
    if outcome is not None:
        extra.update(padding_columns=outcome.padding_columns, decode_forwards=outcome.decode_forwards,
                     prefill_forwards=outcome.prefill_forwards, rng_draws=outcome.rng_draws,
                     rng_state_digest=outcome.rng_state_digest, session_id=outcome.session_id)
    acceptance = (AttemptAcceptance(status="accepted", policy_id=ACCEPTANCE_POLICY) if accepted
                  else AttemptAcceptance(status="not_decided"))
    done = _attempt(env, a, att.attempt_number, "completed", previous=_previous(store, a, att),
                    execution=_execution(env, a, att.attempt_number,
                                         batch_row=outcome.batch_row if outcome else None,
                                         batch_size=outcome.batch_size if outcome else None, extra=extra),
                    termination=ev_trace.termination, emitted_generated_tokens=ev_trace.generation_length,
                    processed_generated_tokens=ev_trace.processed_generated_tokens, trace_id=ev_trace.trace_id,
                    acceptance=acceptance, capture_manifest_ids=list(ev_trace.capture_manifest_ids))
    store.put_attempt(done)
    return done


def _accept(store: NaturalCollectionStore, env: CollectionEnvironment, a: CollectionAssignment,
            att: GenerationAttempt, outcome: Optional[SequenceOutcome]) -> None:
    """Unified validation -> acceptance marker -> completed(accepted) record. Idempotent."""
    ev = check_generation_acceptance(store, a, att.attempt_id, pool=env.pool, render=env.render)
    marker = {"kind": "natural_generation_acceptance", "version": 1, "protocol_id": a.protocol_id,
              "canonical_question_id": a.canonical_question_id, "assignment_id": a.assignment_id,
              "attempt_id": att.attempt_id, "trace_id": ev.trace.trace_id, "trace_sha256": ev.trace_sha256,
              "completion_sha256": ev.completion_sha256, "policy": ACCEPTANCE_POLICY}
    store.publish_marker(marker)
    if store.record(att.attempt_id, "completed") is None:
        _complete_record(env, store, a, att, ev.trace, ev.completion, True, outcome)


def recover(store: NaturalCollectionStore, env: CollectionEnvironment, a: CollectionAssignment) -> Optional[str]:
    """Bring one assignment to a consistent state after an interruption (see the module docstring). Returns a
    description of what was found or done, prefixed ``unresolved:`` / ``deferred:`` when owner action is needed."""
    st = store.state(a)
    last = st.last
    if st.accepted_attempt_id is not None:
        marker = store.read_marker(a.protocol_id, a.canonical_question_id)
        try:
            check_generation_acceptance(store, a, st.accepted_attempt_id, pool=env.pool, render=env.render,
                                        marker=marker)
        except AcceptanceError as exc:
            raise StoreIntegrityError(f"{a.canonical_question_id}: the accepted generation {st.accepted_attempt_id} "
                                      f"no longer validates; it is preserved and never silently regenerated (owner "
                                      f"decision required): {exc}") from None
        if store.record(st.accepted_attempt_id, "completed") is None:
            att = store.latest_attempt(st.accepted_attempt_id)
            _accept(store, env, a, att, None)
            return f"{st.accepted_attempt_id}: completed record written from the verified accepted generation"
        return None
    if last is None:
        return None
    if last.status == "planned":
        return f"{last.attempt_id}: planned, never dispatched (known not started; reused, no retry consumed)"
    if last.status == "failed_technical":
        return None
    if last.status == "completed":
        if last.acceptance.status == "accepted":
            raise StoreIntegrityError(f"{last.attempt_id}: accepted record without a valid acceptance marker")
        comp = store.read_completion(last.attempt_id)
        if comp is not None and comp[0]["observation"] == "failed":
            return (f"deferred: {last.attempt_id}: generation completed, unclassified observation failure "
                    "(generation integrity not established; D-198, D-208)")
        raise StoreIntegrityError(f"{last.attempt_id}: completed without acceptance or a deferral reason")
    # running (dispatched)
    try:
        comp = store.read_completion(last.attempt_id)
    except StoreIntegrityError as exc:
        return f"unresolved: {last.attempt_id}: completion evidence unreadable ({exc})"
    if comp is not None:
        if comp[0]["observation"] == "failed":
            try:
                ev_trace, _ = store.read_trace(last.attempt_id)
                if hashlib.sha256(store.trace_path(last.attempt_id).read_bytes()).hexdigest() != comp[0][
                        "trace_sha256"]:
                    raise StoreIntegrityError("digest")
            except (OSError, ValueError, SchemaError, StoreIntegrityError):
                return f"unresolved: {last.attempt_id}: completion evidence and trace disagree"
            _complete_record(env, store, a, last, ev_trace, comp[0], False, None)
            return (f"deferred: {last.attempt_id}: generation completed, unclassified observation failure "
                    "(generation integrity not established; D-198, D-208)")
        try:
            _accept(store, env, a, last, None)
        except AcceptanceError as exc:
            return f"unresolved: {last.attempt_id}: completion evidence does not validate ({exc.problems[0]})"
        return f"{last.attempt_id}: integrity-bound completed execution accepted after interruption"
    if store.trace_path(last.attempt_id).exists():
        return (f"unresolved: {last.attempt_id}: trace present without completion evidence (preserved; never "
                "accepted, never silently replaced)")
    _fail(store, env, a, last, "process_interrupted",
          "dispatched to execution; interrupted before an outcome was recorded (physical execution start not "
          "established)", {"execution_start": "uncertain", "failure_origin": "execution"})
    return f"{last.attempt_id}: dispatched, interrupted; failed_technical(process_interrupted, start uncertain)"


def _capture_manifest(env, a: CollectionAssignment, att: GenerationAttempt,
                      o: SequenceOutcome) -> tuple[Optional[CaptureManifest], str, Optional[str]]:
    """Build and validate the capture manifest of a completed generation. Returns (manifest, observation outcome,
    problem). The expected set comes from the declared policy and the engine's accounting, never from what was
    observed. An inconsistent capture (integrity validation fails, or a 'complete' observation with unexplained
    missing coordinates) is an unclassified observation failure: the generation is preserved and not accepted."""
    ex = env.executor
    if getattr(ex, "capture_plan_sha256", None) is None:
        return None, o.observation, None
    from ..activations.capture import CaptureIntegrityError, build_capture_manifest, validate_capture

    if o.capture is None:
        return None, "failed", "no capture result for a capturing execution"
    if o.capture.plan_sha256 != ex.capture_plan_sha256:
        return None, "failed", "capture executed another plan"
    pol = a.generation_policy
    try:
        m = build_capture_manifest(o.capture, attempt_id=att.attempt_id, model_id=pol.model_id,
                                   model_revision=pol.model_revision, tokenizer_revision=pol.tokenizer_revision,
                                   prompt_token_count=len(o.prompt_token_ids), emitted=o.emitted_generated_tokens,
                                   processed=o.processed_generated_tokens, views=o.views, provenance=env.provenance)
        validate_capture(o.capture, m, assignment_id=a.assignment_id)
    except (CaptureIntegrityError, SchemaError, ValueError) as exc:
        return None, "failed", f"capture integrity: {str(exc)[:500]}"
    observation = o.observation
    if observation == "complete" and (m.capture_status not in ("complete", "not_applicable") or
                                      m.observation_failures):
        observation = "failed"
    if m.details.get("observation") != observation:
        m = CaptureManifest.model_validate({**m.to_dict(), "details": {**m.details, "observation": observation}})
    return m, observation, None


def _first_failure_origin(o: SequenceOutcome) -> Optional[str]:
    if o.capture is None or not o.capture.failures:
        return None
    stage = o.capture.failures[0]["stage"]
    return {"hook": "observer_hook", "after_forward": "observer_after_forward", "finalization":
            "observer_after_forward", "before_forward": "observer_before_forward", "cleanup": "observer_close",
            "attach": "observer_attach", "model_forward": "model_forward"}.get(stage)


def _failure_evidence(o: Optional[SequenceOutcome]) -> dict:
    """Failure evidence kept in a failed attempt record (D-214): partial counts and exact partial ids (never a
    completed generation or a trace) and the capture evidence of the interrupted execution."""
    if o is None:
        return {}
    out: dict = {}
    if o.emitted_before_failure is not None:
        out["partial_generation"] = {"emitted_before_failure": o.emitted_before_failure,
                                     "processed_before_failure": o.processed_before_failure,
                                     "generated_token_ids": list(o.partial_generated_token_ids),
                                     "note": "interrupted execution; not a completed generation"}
    if o.capture is not None:
        out["capture_evidence"] = o.capture.evidence()
    return out


def capture_measurements(env, batch_id: str, sessions: Sequence[dict]) -> list:
    """Measured capture overhead of one physical batch (hook + finalization wall time, shared by the batch; D-205)
    and in-process sink consumption. Never divided into per-question costs."""
    if not sessions:
        return []
    seconds = sum(s["hook_seconds"] + s["finalize_seconds"] for s in sessions)
    held = max(s["sink_peak_bytes"] for s in sessions)
    scope = (f"whole physical batch {batch_id}: capture hook + finalization time in "
             f"{', '.join(s['session_id'] for s in sessions)}; one shared measurement")
    out = [_measure(env, "run", batch_id, "activation_capture_overhead", seconds, "seconds", scope,
                    timing="perf_counter"),
           _measure(env, "run", batch_id, "storage_consumption", float(held), "bytes",
                    f"peak in-process capture sink bytes after batch {batch_id} (process memory, not durable)")]
    last = sessions[-1]
    if "sink_storage_physical_bytes_written" in last:          # M5 storage-backed sink (cumulative counters)
        written = float(last["sink_storage_physical_bytes_written"])
        wsec = float(last["sink_storage_write_seconds"])
        cum = f"cumulative for the executor's storage-backed sink up to batch {batch_id}"
        out += [_measure(env, "run", batch_id, "storage_consumption", written, "bytes",
                         f"durable activation bytes written (physical, encoded): {cum}"),
                _measure(env, "run", batch_id, "storage_write_throughput", written / wsec if wsec > 0 else None,
                         "bytes_per_second", f"physical bytes / write+fsync wall time: {cum}",
                         timing="perf_counter"),
                _measure(env, "run", batch_id, "activation_transfer_overhead",
                         float(last["sink_storage_transfer_seconds"] + last["sink_storage_wait_seconds"]), "seconds",
                         f"transfer + backpressure wait time on the generation thread: {cum}",
                         timing="perf_counter")]
    return out


def finalize_activation_storage(env, attempt_id: str, *, manifest: Optional[CaptureManifest] = None,
                                manifest_sha256: Optional[str] = None, capture=None) -> Optional[dict]:
    """M5 (D-230): publish the trace-level activation storage record of one attempt AFTER its generation records
    (completion, acceptance or deferral, or failure). It is a separate record bound to the capture evidence (the
    capture manifest digest, or the interrupted attempt's capture evidence digest); storage never rewrites or blocks
    the generation records. Returns a summary, or None when the executor does not store activations."""
    ex = env.executor
    sink = getattr(ex, "capture_sink", None)
    if getattr(ex, "capture_storage", None) is None or sink is None:
        return None
    if manifest is not None:
        rec = sink.finalize_completed(manifest, manifest_sha256, env.provenance)
    else:
        rec = sink.finalize_interrupted(attempt_id, capture.evidence(), capture.hidden_size, env.provenance)
    return {"storage_record_id": rec.storage_record_id, "capture_manifest_id": rec.capture_manifest_id,
            "storage_status": rec.storage_status, "evidence": rec.capture_evidence.kind,
            "storage_failures": len(rec.storage_failures)}


def _store_activations(env, attempt_id: str, out: dict, problems: list, **kw) -> None:
    """Storage finalization never changes a generation outcome: a failure here is reported (the committed blocks
    stay in the store for recovery) and the attempt's generation records are untouched."""
    from ..activations.store.backend import ActivationStoreError

    try:
        res = finalize_activation_storage(env, attempt_id, **kw)
    except (ActivationStoreError, OSError, SchemaError) as exc:
        problems.append(f"{attempt_id}: activation storage record not published ({type(exc).__name__}: {exc})")
        return
    if res is not None:
        out[attempt_id] = res


def _new_run_id() -> str:
    return f"run-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}-{uuid.uuid4().hex[:8]}"


def run_collection(store: NaturalCollectionStore, env: CollectionEnvironment,
                   assignments: Sequence[CollectionAssignment], *, max_new_attempts: Optional[int] = None,
                   break_lock: bool = False, run_id: Optional[str] = None) -> CollectionReport:
    """Execute (or resume) natural collection for ``assignments`` within the protocol's authoritative history.
    Every check below runs before any record is written or any model is executed."""
    _check_environment(env, store)
    from .readiness import require_generation_operation

    ex = env.executor
    require_generation_operation(
        "offline_scripted_generation" if ex.backend == "scripted_fixture" else "offline_tiny_model_generation",
        namespace=env.provenance.namespace, synthetic=env.provenance.synthetic, release_kind=env.pool.release_kind,
        backend=ex.backend, pretrained=bool(ex.model_revision or ex.tokenizer_revision))
    ex.authorize()                                   # controlled fixture construction (C2), before any record
    validate_assignments(assignments, env.pool)
    if any(a.protocol_id != env.protocol.protocol_id or a.generation_policy != env.protocol.generation_policy
           or a.execution != env.protocol.execution for a in assignments):
        raise SafetyGateError("assignments belong to another protocol, generation policy or execution purpose")
    run_id = run_id or _new_run_id()
    store.acquire(break_lock=break_lock)
    try:
        identity = env.identity()
        resumed = store.open_protocol(env.protocol, identity)
        store.open_run(run_id, content_digest(identity))
        store.sweep_temporaries()
        for a in assignments:
            store.put_assignment(a)
        # plain store: every assignment of the history (M3-M5 behaviour); indexed store (M6, D-256): the given ones
        # plus every assignment with open (unaccepted) attempt history, found by indexed lookup
        stored = store.collection_scope(assignments)
        validate_assignments(stored, env.pool)                  # D-183 on every load and resume
        notes = [r for a in stored if (r := recover(store, env, a))]
        recovered = [r for r in notes if not r.startswith(("unresolved:", "deferred:"))]
        unresolved = [r for r in notes if r.startswith("unresolved:")]
        deferred = [r for r in notes if r.startswith("deferred:")]
        queue: list[tuple[CollectionAssignment, int, Optional[GenerationAttempt], bool]] = []
        awaiting: list[str] = []
        report_captures: dict = {}
        report_captures_incomplete: list[str] = []
        storage_out: dict = {}
        storage_problems: list[str] = []
        blocked = {r.split(":")[1].strip() for r in unresolved + deferred}
        accepted = 0
        for a in stored:
            st = store.state(a)
            if st.accepted_attempt_id is not None:
                accepted += 1
                continue
            last = st.last
            if last is None:
                queue.append((a, 1, None, False))
            elif last.attempt_id in blocked or last.status in ("running", "completed"):
                continue
            elif last.status == "planned":                    # known not started: same attempt, no retry consumed
                queue.append((a, last.attempt_number, _previous(store, a, last), True))
            elif last.failure.reason_code in NO_AUTOMATIC_RETRY:
                awaiting.append(a.assignment_id)
            elif _retry_allowed(a, st.attempts):
                queue.append((a, last.attempt_number + 1, last, False))
            else:
                awaiting.append(a.assignment_id)
        queue.sort(key=lambda t: t[0].ordering.position)      # predetermined candidate order
        budget = max_new_attempts
        executed, batches = 0, []
        bs = max(1, int(ex.batch_size))
        while queue and (budget is None or budget > 0):
            take = bs if budget is None else min(bs, budget)
            chunk, queue = queue[:take], queue[take:]
            # prepare ONLY this physical batch: render, validate, build requests (nothing recorded on failure)
            prepared = []
            for a, n, prev, reuse in chunk:
                q = env.pool.question(a.canonical_question_id)
                if q.wording_text is None:
                    raise SchemaError(f"{q.canonical_question_id}: no original wording text to render")
                ids, text = env.render(q.wording_text)
                pol = a.generation_policy
                seed = env.protocol.seed_policy.seed_for(protocol_id=a.protocol_id, assignment_id=a.assignment_id,
                                                         attempt_number=n)
                req = SequenceRequest(generation_attempt_id(a.assignment_id, n), a.assignment_id, tuple(ids),
                                      pol.sampling, _standard(pol), seed)
                prepared.append((a, n, prev, reuse, req, text, q.wording_text))
            if len({(r[4].sampling, r[4].standard_boundary) for r in prepared}) != 1:
                raise SafetyGateError("a physical batch mixes generation policies")
            batch_id = "xbatch_" + hashlib.sha256("\x1f".join([run_id] + [r[4].sequence_id for r in prepared])
                                                  .encode("utf-8")).hexdigest()[:24]
            running: dict[str, tuple] = {}
            for a, n, prev, reuse, req, text, wording in prepared:
                if not reuse:
                    store.put_attempt(_attempt(env, a, n, "planned", previous=prev, extra={
                        "prompt_token_sha256": token_ids_sha256(req.prompt_token_ids),
                        "question_wording_sha256": text_sha256(wording),
                        "prompt_template_sha256": env.prompt_template_sha256,
                        "standard_boundary": req.standard_boundary, "cap": req.sampling.max_new_tokens}))
            for a, n, prev, reuse, req, text, wording in prepared:
                r = _attempt(env, a, n, "running", previous=prev, extra={
                    "run_id": run_id, "batch_id": batch_id,
                    "execution_start": "dispatched (physical start not established until an outcome is recorded)"})
                store.put_attempt(r)
                running[req.sequence_id] = (a, r, text)
            if env.observe_attempt:
                for sid in running:
                    env.observe_attempt(sid)
            executed += len(prepared)
            batches.append([req.sequence_id for *_, req, _t, _w in prepared])
            if budget is not None:
                budget -= len(prepared)
            cm_before = len(getattr(ex, "capture_measurements", []))
            try:
                outcomes = {o.sequence_id: o for o in ex.execute([p[4] for p in prepared])}
                batch_error = None
            except Exception as exc:  # noqa: BLE001 - the whole physical batch failed; later batches are unaffected
                outcomes, batch_error = {}, exc
            for o in batch_measurements(env, batch_id, list(outcomes.values())) if outcomes else []:
                store.put_measurement(o)
            for o in capture_measurements(env, batch_id, getattr(ex, "capture_measurements", [])[cm_before:]):
                store.put_measurement(o)
            for sid, (a, r, text) in running.items():
                o = outcomes.get(sid)
                if o is None or o.termination == "error":
                    reason = (o.failure_reason if o else None) or (failure_reason(batch_error) if batch_error
                                                                   else "runtime_exception")
                    detail = (o.error if o else None) or (f"{type(batch_error).__name__}: {batch_error}"
                                                          if batch_error else "no outcome returned")
                    failed = _fail(store, env, a, r, reason, detail, {
                        "run_id": run_id, "batch_id": batch_id,
                        "failure_origin": (o.failure_origin if o else "execution"),
                        "execution_start": "reported_by_executor" if o else "uncertain",
                        **_failure_evidence(o)})
                    if o is not None and o.capture is not None:
                        report_captures[r.attempt_id] = o.capture
                        _store_activations(env, r.attempt_id, storage_out, storage_problems, capture=o.capture)
                    if reason in NO_AUTOMATIC_RETRY:
                        awaiting.append(a.assignment_id)
                    elif _retry_allowed(a, store.history(a)):
                        queue.append((a, r.attempt_number + 1, failed, False))
                    else:
                        awaiting.append(a.assignment_id)
                    continue
                manifest, observation, cap_problem = _capture_manifest(env, a, r, o)
                if o.capture is not None:
                    report_captures[r.attempt_id] = o.capture
                try:
                    trace = build_trace(env, a, r, o, text, manifest, capture_unknown=cap_problem is not None)
                    sha = store.publish_trace(trace)
                except PublicationUnsupported:
                    raise
                except (OSError, StoreIntegrityError) as exc:
                    p = store.trace_path(r.attempt_id)
                    if p.exists():
                        store.quarantine(p, f"trace publication failed in process: {exc}")
                    failed = _fail(store, env, a, r, "storage_write_failure", str(exc),
                                   {"run_id": run_id, "batch_id": batch_id, "execution_start": "completed_in_memory"})
                    if _retry_allowed(a, store.history(a)):
                        queue.append((a, r.attempt_number + 1, failed, False))
                    else:
                        awaiting.append(a.assignment_id)
                    continue
                capture_binding = None
                if getattr(ex, "capture_plan_sha256", None) is not None:
                    try:
                        msha = store.publish_capture_manifest(manifest) if manifest is not None else None
                    except PublicationUnsupported:
                        raise
                    except (OSError, StoreIntegrityError) as exc:
                        # the trace is published; without completion evidence the attempt stays unresolved
                        # (preserved, never accepted, never regenerated; D-208, D-211)
                        unresolved.append(f"unresolved: {r.attempt_id}: capture manifest publication failed ({exc})")
                        continue
                    capture_binding = {"capture_plan_sha256": ex.capture_plan_sha256,
                                       "capture_manifest_id": manifest.capture_manifest_id if manifest else None,
                                       "capture_manifest_sha256": msha,
                                       "capture_status": manifest.capture_status if manifest else None}
                origin = o.failure_origin or _first_failure_origin(o)
                comp = _completion_record(a, r, trace, sha, observation=observation, origin=origin,
                                          run_id=run_id, batch_id=batch_id, session_id=o.session_id,
                                          capture=capture_binding)
                store.publish_completion(comp)
                if observation == "failed":   # D-198/D-208: integrity not established: preserved, not accepted
                    done = _complete_record(env, store, a, r, trace, comp, False, o)
                    deferred.append(f"deferred: {done.attempt_id}: generation completed, unclassified observation "
                                    f"failure ({origin}{'; ' + cap_problem if cap_problem else ''})")
                else:
                    try:
                        _accept(store, env, a, r, o)
                    except AcceptanceError as exc:
                        # evidence that does not establish acceptance: preserved, unresolved (the same validator
                        # runs at recovery, resume and audit); never accepted, never regenerated (D-208, D-211)
                        unresolved.append(f"unresolved: {r.attempt_id}: completion evidence does not validate "
                                          f"({exc.problems[0]})")
                        continue
                    accepted += 1
                    if manifest is not None and manifest.capture_status != "complete" and \
                            observation == "isolated_failure":
                        report_captures_incomplete.append(f"{r.attempt_id}: accepted; capture "
                                                          f"{manifest.capture_status} (isolated capture-only failure)")
                done = store.record(r.attempt_id, "completed")
                for m in compute_measurements(env, done, o, batch_id):
                    store.put_measurement(m)
                if manifest is not None and capture_binding is not None:
                    _store_activations(env, r.attempt_id, storage_out, storage_problems, manifest=manifest,
                                       manifest_sha256=capture_binding["capture_manifest_sha256"])
            if queue:
                queue.sort(key=lambda t: t[0].ordering.position)
        store.final_audit(env.pool, render=env.render, scope=stored)
        return CollectionReport(len(stored), accepted, sorted(set(awaiting)), executed, recovered, resumed, run_id,
                                unresolved, deferred, batches, report_captures_incomplete, report_captures,
                                storage_out, storage_problems,
                                unresolved_attempts=_unresolved_identity(store, stored, unresolved))
    finally:
        store.release()


def _unresolved_identity(store: NaturalCollectionStore, stored: Sequence[CollectionAssignment],
                         unresolved: Sequence[str]) -> list[dict]:
    """Structured identity of the ``unresolved: <attempt_id>: <diagnostic>`` entries (M6.2, D-278), resolved through
    the store's attempt history - never by guessing from the text alone. An entry whose attempt is not in the history
    of exactly one stored assignment is kept with ``assignment_id`` None (ambiguous; owner review)."""
    owners: dict = {}
    wanted = set()
    for u in unresolved:
        parts = u.split(":", 2)
        if len(parts) == 3:
            wanted.add(parts[1].strip())
    if wanted:
        for a in stored:
            for att in store.history(a):
                if att.attempt_id in wanted:
                    owners.setdefault(att.attempt_id, []).append((a, att))
    out = []
    for u in unresolved:
        parts = u.split(":", 2)
        att_id = parts[1].strip() if len(parts) == 3 else None
        hits = owners.get(att_id, [])
        a, att = hits[0] if len(hits) == 1 else (None, None)
        out.append({"attempt_id": att_id, "assignment_id": a.assignment_id if a else None,
                    "canonical_question_id": a.canonical_question_id if a else None,
                    "protocol_id": a.protocol_id if a else None,
                    "attempt_number": att.attempt_number if att else None,
                    "diagnostic": parts[2].strip() if len(parts) == 3 else u, "entry": u,
                    "ambiguous": len(hits) != 1})
    return out


def verify_store(store: NaturalCollectionStore, pool=None, *, render: Optional[Callable] = None) -> dict:
    """Final audit of the authoritative protocol history with the SAME acceptance validator: protocol binding,
    release binding, attempt histories, single acceptance per question, and every accepted generation against its
    completion evidence and marker. Unresolved and deferred attempts are listed, never accepted."""
    proto = store.protocol()
    assignments = store.assignments()
    validate_assignments(assignments, pool)
    for a in assignments:
        if a.protocol_id != proto.protocol_id or a.generation_policy != proto.generation_policy:
            raise StoreIntegrityError(f"{a.assignment_id}: does not belong to the bound protocol")
    attempts = store.all_attempts()
    by_assignment: dict[str, list[GenerationAttempt]] = {}
    for att in attempts:
        by_assignment.setdefault(att.assignment_id, []).append(att)
    known = {a.assignment_id for a in assignments}
    if set(by_assignment) - known:
        raise StoreIntegrityError(f"attempts of unknown assignments: {sorted(set(by_assignment) - known)}")
    for a in assignments:
        check_attempt_history(a, by_assignment.get(a.assignment_id, []))
    check_single_accepted_generation(assignments, attempts)
    accepted, digests, open_items, captures = 0, [], [], {}
    for a in assignments:
        marker = store.read_marker(a.protocol_id, a.canonical_question_id)
        acc = [x for x in by_assignment.get(a.assignment_id, []) if x.acceptance.status == "accepted"]
        if (marker is None) != (not acc) or (marker and acc and marker["attempt_id"] != acc[0].attempt_id):
            raise StoreIntegrityError(f"{a.assignment_id}: acceptance marker and attempt records disagree")
        if marker is not None:
            if marker["assignment_id"] != a.assignment_id:
                raise StoreIntegrityError(f"{a.canonical_question_id}: marker names another assignment")
            ev = check_generation_acceptance(store, a, marker["attempt_id"], pool=pool, render=render, marker=marker)
            if ev.completion["version"] == 2 and ev.completion["capture_manifest_id"] is not None:
                captures[marker["attempt_id"]] = {"capture_status": ev.completion["capture_status"],
                                                  "observation": ev.completion["observation"]}
            accepted += 1
            digests.append(marker["trace_sha256"])
            continue
        hist = sorted(by_assignment.get(a.assignment_id, []), key=lambda x: x.attempt_number)
        if hist and hist[-1].status in ("running", "completed"):
            open_items.append(hist[-1].attempt_id)
    temporaries = [str(p) for p in store.root.rglob(".*.tmp") if "quarantine" not in p.parts]
    return {"protocol_id": proto.protocol_id, "storage_authority_id": store.authority.authority_id,
            "assignments": len(assignments), "attempts": len(attempts), "accepted": accepted,
            "unresolved_or_deferred": sorted(open_items), "uncommitted_temporaries": sorted(temporaries),
            "runs": store.runs(), "pool_checked": pool is not None, "digest": content_digest(sorted(digests)),
            "accepted_captures": captures}
