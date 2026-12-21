"""Indexed authoritative collection store (M6-A, M6-D11; resolves the D-206 prerequisite, D-256, D-258).

:class:`IndexedCollectionStore` is the same ONE authoritative protocol history as :class:`NaturalCollectionStore`
(same directory layout, same immutable records, same unified acceptance validator), plus:

* **question claims** - ``claims/<key>.json``, created exclusively BEFORE an assignment record. A claim binds one
  canonical question to one assignment id; a second assignment for the question is refused by the filesystem, not by
  a scan and not by the index. A missing or stale index row can therefore never admit a duplicate generation;
* a **rebuildable SQLite index** (:class:`~selfcorr.storage.evidence_index.EvidenceIndex`) of assignments, claims,
  attempt lifecycle records, completion records and acceptance markers, each row bound to the SHA-256 of its evidence
  bytes and written with the intent -> evidence -> apply protocol (crash-safe; reconciled on the next session);
* ``indexed.json`` - written once when a history becomes indexed; from then on the plain store refuses to write it.

Insertion is O(1) filesystem operations plus O(log N) index work; lookups are indexed; a collection run recovers and
audits only the assignments in its scope (the given ones plus those with open history), and
:func:`audit_indexed_store` audits the whole history in bounded batches. Nothing here changes acceptance,
first-compliant order, retries or capture/storage semantics.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, Iterator, Optional, Sequence

from ..contracts.collection import CollectionAssignment, GenerationAttempt, check_attempt_history
from ..errors import ConfigError
from ..storage.evidence_index import Entry, EvidenceIndex, IndexInconsistent, scandir_files
from .assignments import validate_assignments
from .natural import (_STATES, AcceptanceError, CollectionAuthority, NaturalCollectionStore, StoreIntegrityError,
                      _bytes, check_generation_acceptance, create_exclusive)

INDEXED_FORMAT = "indexed-collection-history/1"
CLAIM_KIND = "question_assignment_claim"


class IndexedCollectionStore(NaturalCollectionStore):
    _indexed_writer = True

    def __init__(self, authority: CollectionAuthority, protocol_id: str, *, fault: Optional[Callable] = None):
        super().__init__(authority, protocol_id)
        self.index: Optional[EvidenceIndex] = None
        self.fault = fault                           # test seam for the publication protocol
        self.session_report: dict = {}
        self._locked = False

    # -- session ----------------------------------------------------------------------------------------------------
    @property
    def indexed(self) -> bool:
        return self._p("indexed.json").exists()

    def open_index(self) -> EvidenceIndex:
        if self.index is None:
            self.index = EvidenceIndex(self.root, self._p("index", "collection_index.sqlite"))
        return self.index

    def acquire(self, *, break_lock: bool = False, repair_index: bool = False) -> None:
        """Lock, then open the index session (D-264): reconcile an unclean session, rebuild a lost index from the
        evidence, otherwise verify it bidirectionally. An inconsistent index (missing, stale, alias or phantom row)
        refuses the lock unless ``repair_index`` explicitly rebuilds it; claims are evidence and survive a rebuild."""
        super().acquire(break_lock=break_lock)
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            if not self.indexed:
                self.enable_index()
            idx = self.open_index()
            self.session_report = idx.open_session(self.enumerate_evidence, repair=repair_index)
            self._locked = True
        except BaseException:
            if self.index is not None:
                self.index.close()
                self.index = None
            super().release()
            raise

    def release(self) -> None:
        if self.index is not None:
            if self._locked:
                self.index.end_session()
            self.index.close()
            self.index = None
        self._locked = False
        super().release()

    def enable_index(self) -> dict:
        """Make this history indexed (lock holder only). A legacy (M3-M5) history is migrated by ONE streaming pass:
        a claim is created for every existing assignment (two assignments of one question are refused as an
        integrity violation), then ``indexed.json`` is published and the index is built from the evidence."""
        claimed = 0
        for p in scandir_files(self._p("assignments")):
            a = CollectionAssignment.from_dict(json.loads(p.read_text(encoding="utf-8")))
            if p.stem != a.assignment_id:
                raise StoreIntegrityError(f"{p}: file name and assignment id disagree")
            self._claim(a, check_only=False)
            claimed += 1
        create_exclusive(self._p("indexed.json"), {"kind": "indexed_collection_history", "format": INDEXED_FORMAT,
                                                   "protocol_id": self.protocol_id,
                                                   "storage_authority_id": self.authority.authority_id})
        idx = self.open_index()
        n = self.rebuild_index()
        idx.set_meta("built", "migration" if claimed else "new")
        return {"claimed": claimed, "rows": n}

    # -- claims -----------------------------------------------------------------------------------------------------
    def claim_path(self, cq: str) -> Path:
        key = hashlib.sha256((self.protocol_id + "\x1f" + cq).encode("utf-8")).hexdigest()[:32]
        return self._p("claims", f"{key}.json")

    def _claim_payload(self, a: CollectionAssignment) -> dict:
        return {"kind": CLAIM_KIND, "version": 1, "protocol_id": self.protocol_id,
                "canonical_question_id": a.canonical_question_id, "assignment_id": a.assignment_id,
                "assignment_sha256": hashlib.sha256(_bytes(a.to_dict())).hexdigest()}

    def read_claim(self, cq: str) -> Optional[dict]:
        p = self.claim_path(cq)
        if not p.exists():
            return None
        c = json.loads(p.read_text(encoding="utf-8"))
        if c.get("kind") != CLAIM_KIND or c.get("canonical_question_id") != cq or \
                c.get("protocol_id") != self.protocol_id:
            raise StoreIntegrityError(f"{p}: malformed question claim; it neither admits nor refuses (owner review)")
        return c

    def _claim(self, a: CollectionAssignment, *, check_only: bool) -> None:
        existing = self.read_claim(a.canonical_question_id)
        payload = self._claim_payload(a)
        if existing is not None:
            if existing != payload:
                raise StoreIntegrityError(
                    f"{a.canonical_question_id} is already claimed by assignment {existing.get('assignment_id')} in "
                    f"protocol {self.protocol_id}; another round, role or run cannot open a second natural-generation "
                    "history for the same question (D-141, D-199)")
            return
        if check_only:
            return
        rel = self.claim_path(a.canonical_question_id).relative_to(self.root).as_posix()
        e = Entry("claim", a.canonical_question_id, rel, hashlib.sha256(_bytes(payload)).hexdigest(), None,
                  a.assignment_id)
        if self.index is None:              # migration before the index exists: evidence only, indexed by rebuild
            create_exclusive(self.claim_path(a.canonical_question_id), payload)
        else:
            self.index.publish(e, lambda: create_exclusive(self.claim_path(a.canonical_question_id), payload),
                               fault=self._fault("claim"))

    def _fault(self, what: str):
        if self.fault is None:
            return None
        return lambda stage: self.fault(what, stage)

    # -- writes (intent -> evidence -> apply) ---------------------------------------------------------------------------
    def _idx(self) -> EvidenceIndex:
        """Writes: the lock holder's reconciled index only."""
        if self.index is None or not self._locked:
            raise ConfigError("the indexed store is written only by the lock holder (acquire first)")
        return self.index

    def _ridx(self) -> EvidenceIndex:
        """Reads: a reader without the lock uses the index only when no publication is pending (fail closed)."""
        if self._locked and self.index is not None:
            return self.index
        if not self.indexed:
            raise ConfigError(f"{self.root}: not an indexed history")
        idx = self.open_index()
        if idx.pending_intents():
            raise IndexInconsistent(["pending publication intents: the history is being written or a writer "
                                     "crashed; the lock holder reconciles before indexed reads"])
        return idx

    def put_assignment(self, a: CollectionAssignment) -> None:
        if a.protocol_id != self.protocol_id:
            raise StoreIntegrityError(f"{a.assignment_id} belongs to protocol {a.protocol_id}, not {self.protocol_id}")
        idx = self._idx()
        self._claim(a, check_only=False)               # filesystem uniqueness; no scan of other assignments
        path = self._p("assignments", f"{a.assignment_id}.json")
        payload = _bytes(a.to_dict())
        e = Entry("assignment", a.assignment_id, path.relative_to(self.root).as_posix(),
                  hashlib.sha256(payload).hexdigest(), a.ordering.position, a.canonical_question_id, a.research_role,
                  a.leakage_group_id)
        if path.exists() and idx.get("assignment", a.assignment_id) is not None:
            if path.read_bytes() != payload:
                raise StoreIntegrityError(f"{path} exists with different content")
            return                                      # idempotent: identical assignment already recorded
        idx.publish(e, lambda: create_exclusive(path, a.to_dict()), fault=self._fault("assignment"))

    def put_attempt(self, att: GenerationAttempt) -> None:
        n = _STATES.index(att.status)
        path = self._p("attempts", att.attempt_id, f"{n}-{att.status}.json")
        payload = _bytes(att.to_dict())
        e = Entry("attempt", f"{att.attempt_id}/{att.status}", path.relative_to(self.root).as_posix(),
                  hashlib.sha256(payload).hexdigest(), att.attempt_number * 10 + n, att.assignment_id,
                  att.attempt_id, att.status)
        self._idx().publish(e, lambda: create_exclusive(path, att.to_dict()), fault=self._fault("attempt"))

    def publish_completion(self, record: dict) -> str:
        from .natural import _check_completion_shape

        _check_completion_shape(record, record.get("attempt_id", ""))
        path = self.completion_path(record["attempt_id"])
        sha = hashlib.sha256(_bytes(record)).hexdigest()
        e = Entry("completion", record["attempt_id"], path.relative_to(self.root).as_posix(), sha, None,
                  record["assignment_id"], record["observation"])
        self._idx().publish(e, lambda: create_exclusive(path, record), fault=self._fault("completion"))
        return sha

    def publish_marker(self, marker: dict) -> None:
        path = self.marker_path(marker["protocol_id"], marker["canonical_question_id"])
        if path.exists():
            existing = self.read_marker(marker["protocol_id"], marker["canonical_question_id"])
            if existing != marker:
                raise StoreIntegrityError(f"{marker['canonical_question_id']}: already accepted "
                                          f"{existing.get('attempt_id')}; a second natural generation is never "
                                          "accepted and an accepted marker is never replaced (D-141)")
        e = Entry("marker", marker["canonical_question_id"], path.relative_to(self.root).as_posix(),
                  hashlib.sha256(_bytes(marker)).hexdigest(), None, marker["assignment_id"], marker["attempt_id"])
        self._idx().publish(e, lambda: create_exclusive(path, marker), fault=self._fault("marker"))

    # -- indexed reads ---------------------------------------------------------------------------------------------------
    def _load_assignment(self, e: Entry) -> CollectionAssignment:
        path = self.root / e.relpath
        self._ridx().ops["evidence_reads"] += 1
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != e.sha256:
            raise IndexInconsistent([f"assignment {e.key}: evidence differs from the indexed digest"])
        return CollectionAssignment.from_dict(json.loads(data.decode("utf-8")))

    def assignment(self, assignment_id: str) -> Optional[CollectionAssignment]:
        e = self._ridx().get("assignment", assignment_id)
        return self._load_assignment(e) if e is not None else None

    def assignment_for_question(self, cq: str) -> Optional[CollectionAssignment]:
        """Indexed lookup. The CLAIM decides: an index miss with an existing claim is reported as inconsistent."""
        rows = self._ridx().by("assignment", "g1", cq)
        claim = self.read_claim(cq)
        if not rows:
            if claim is not None and self._p("assignments", f"{claim['assignment_id']}.json").exists():
                raise IndexInconsistent([f"{cq}: claimed and recorded assignment {claim['assignment_id']} has no "
                                         "index row (stale index; rebuild before use)"])
            return None
        if len(rows) > 1 or claim is None or claim["assignment_id"] != rows[0].key:
            raise IndexInconsistent([f"{cq}: index and question claim disagree"])
        return self._load_assignment(rows[0])

    def iter_assignments(self, *, batch: int = 512) -> Iterator[CollectionAssignment]:
        for e in self._ridx().iter_kind("assignment", batch=batch):
            yield self._load_assignment(e)

    def assignments(self) -> list[CollectionAssignment]:
        return list(self.iter_assignments())

    def open_assignment_ids(self) -> list[str]:
        """Assignments with attempt history but no acceptance marker (failed, planned, running, completed-unaccepted,
        unresolved or deferred): an indexed query, not a scan of the history."""
        rows = self._ridx().query(
            "SELECT DISTINCT g1 FROM entries WHERE kind='attempt' AND g1 NOT IN "
            "(SELECT g1 FROM entries WHERE kind='marker') ORDER BY g1")
        return [r[0] for r in rows]

    def collection_scope(self, given: Sequence[CollectionAssignment]) -> list[CollectionAssignment]:
        out = {a.assignment_id: a for a in given}
        for aid in self.open_assignment_ids():
            if aid not in out:
                a = self.assignment(aid)
                if a is None:
                    raise IndexInconsistent([f"attempts of unknown assignment {aid}"])
                out[aid] = a
        for a in given:                              # every given assignment must be the recorded one
            rec = self.assignment(a.assignment_id)
            if rec is None or rec != a:
                raise StoreIntegrityError(f"{a.assignment_id}: not recorded identically in this history")
        return sorted(out.values(), key=lambda a: (a.ordering.position, a.assignment_id))

    def counts(self) -> dict:
        """Indexed population counts (no evidence reads)."""
        idx = self._ridx()
        q = idx.query
        return {"assignments": idx.count("assignment"), "claims": idx.count("claim"),
                "accepted": idx.count("marker"), "completions": idx.count("completion"),
                "attempts": q("SELECT COUNT(DISTINCT g2) FROM entries WHERE kind='attempt'")[0][0],
                "attempt_records": idx.count("attempt"),
                "failed_technical": q("SELECT COUNT(*) FROM entries WHERE kind='attempt' AND g3='failed_technical'")[0][0],
                "open": len(self.open_assignment_ids())}

    # -- evidence enumeration, verification and rebuild ------------------------------------------------------------------
    def enumerate_evidence(self) -> Iterator[Entry]:
        """Stream every indexed kind of evidence from the filesystem (the authority)."""
        root = self.root
        for p in scandir_files(self._p("assignments")):
            data = p.read_bytes()
            a = CollectionAssignment.from_dict(json.loads(data.decode("utf-8")))
            if p.stem != a.assignment_id:
                raise StoreIntegrityError(f"{p}: file name and assignment id disagree")
            yield Entry("assignment", a.assignment_id, p.relative_to(root).as_posix(), hashlib.sha256(data).hexdigest(),
                        a.ordering.position, a.canonical_question_id, a.research_role, a.leakage_group_id)
        for p in scandir_files(self._p("claims")):
            data = p.read_bytes()
            c = json.loads(data.decode("utf-8"))
            if c.get("kind") != CLAIM_KIND or self.claim_path(c.get("canonical_question_id", "")) != p:
                raise StoreIntegrityError(f"{p}: malformed or misplaced question claim")
            yield Entry("claim", c["canonical_question_id"], p.relative_to(root).as_posix(),
                        hashlib.sha256(data).hexdigest(), None, c["assignment_id"])
        adir = self._p("attempts")
        if adir.is_dir():
            import os

            with os.scandir(adir) as it:
                for de in it:
                    if not de.is_dir():
                        continue
                    for p in scandir_files(Path(de.path)):
                        data = p.read_bytes()
                        r = GenerationAttempt.from_dict(json.loads(data.decode("utf-8")))
                        n = _STATES.index(r.status)
                        if p.name != f"{n}-{r.status}.json" or r.attempt_id != de.name:
                            raise StoreIntegrityError(f"{p}: misplaced attempt record")
                        yield Entry("attempt", f"{r.attempt_id}/{r.status}", p.relative_to(root).as_posix(),
                                    hashlib.sha256(data).hexdigest(), r.attempt_number * 10 + n, r.assignment_id,
                                    r.attempt_id, r.status)
        for p in scandir_files(self._p("completions")):
            data = p.read_bytes()
            c = json.loads(data.decode("utf-8"))
            if self.completion_path(c.get("attempt_id", "")) != p:
                raise StoreIntegrityError(f"{p}: misplaced completion record")
            yield Entry("completion", c["attempt_id"], p.relative_to(root).as_posix(),
                        hashlib.sha256(data).hexdigest(), None, c["assignment_id"], c["observation"])
        for p in scandir_files(self._p("accepted")):
            data = p.read_bytes()
            m = json.loads(data.decode("utf-8"))
            if self.marker_path(m.get("protocol_id", self.protocol_id), m.get("canonical_question_id", "")) != p:
                raise StoreIntegrityError(f"{p}: misplaced acceptance marker")
            yield Entry("marker", m["canonical_question_id"], p.relative_to(root).as_posix(),
                        hashlib.sha256(data).hexdigest(), None, m["assignment_id"], m["attempt_id"])

    def rebuild_index(self) -> int:
        """Rebuild every row from the evidence (the scientific history is never changed)."""
        idx = self.open_index()
        n = idx.rebuild_from(self.enumerate_evidence)
        idx.set_meta("built", "rebuild")
        return n

    def verify_index(self, *, check_bytes: bool = True) -> dict:
        return self.open_index().verify(self.enumerate_evidence, check_bytes=check_bytes)

    def final_audit(self, pool=None, *, render: Optional[Callable] = None,
                    scope: Sequence[CollectionAssignment] = ()) -> dict:
        return audit_assignments(self, list(scope), pool, render=render)


def audit_assignments(store: IndexedCollectionStore, assignments: Sequence[CollectionAssignment], pool=None, *,
                      render: Optional[Callable] = None) -> dict:
    """The verify_store checks for a bounded set of assignments: binding, attempt history, claim, marker/attempt
    agreement and the unified acceptance validator for every accepted generation."""
    proto = store.protocol()
    validate_assignments(list(assignments), pool)
    accepted, open_items, digests = 0, [], []
    for a in assignments:
        if a.protocol_id != proto.protocol_id or a.generation_policy != proto.generation_policy:
            raise StoreIntegrityError(f"{a.assignment_id}: does not belong to the bound protocol")
        claim = store.read_claim(a.canonical_question_id)
        if claim is None or claim["assignment_id"] != a.assignment_id:
            raise StoreIntegrityError(f"{a.canonical_question_id}: no question claim for {a.assignment_id}")
        hist = store.history(a)
        check_attempt_history(a, hist)
        marker = store.read_marker(a.protocol_id, a.canonical_question_id)
        acc = [x for x in hist if x.acceptance.status == "accepted"]
        if (marker is None) != (not acc) or (marker and acc and marker["attempt_id"] != acc[0].attempt_id) or \
                len(acc) > 1:
            raise StoreIntegrityError(f"{a.assignment_id}: acceptance marker and attempt records disagree")
        if marker is not None:
            try:
                check_generation_acceptance(store, a, marker["attempt_id"], pool=pool, render=render, marker=marker)
            except AcceptanceError as exc:
                raise StoreIntegrityError(f"{a.assignment_id}: accepted generation no longer validates: {exc}") from None
            accepted += 1
            digests.append(marker["trace_sha256"])
        elif hist and hist[-1].status in ("running", "completed"):
            open_items.append(hist[-1].attempt_id)
    return {"protocol_id": proto.protocol_id, "assignments_audited": len(assignments), "accepted": accepted,
            "unresolved_or_deferred": sorted(open_items)}


def audit_indexed_store(store: IndexedCollectionStore, pool=None, *, render: Optional[Callable] = None,
                        batch: int = 256, verify_index: bool = True) -> dict:
    """Whole-history audit in bounded batches (metadata memory bounded by ``batch``), plus the two-way index
    verification. Equivalent in coverage to ``verify_store`` without materializing every record."""
    totals = {"assignments_audited": 0, "accepted": 0, "unresolved_or_deferred": [], "batches": 0}
    chunk: list[CollectionAssignment] = []
    seen_cq: set = set()

    def flush():
        if chunk:
            r = audit_assignments(store, chunk, pool, render=render)
            totals["assignments_audited"] += r["assignments_audited"]
            totals["accepted"] += r["accepted"]
            totals["unresolved_or_deferred"] += r["unresolved_or_deferred"]
            totals["batches"] += 1
            chunk.clear()

    for a in store.iter_assignments(batch=batch):
        if a.canonical_question_id in seen_cq:
            raise StoreIntegrityError(f"{a.canonical_question_id}: two assignments in one protocol history")
        seen_cq.add(a.canonical_question_id)   # one short id per question (identity check, not a record copy)
        chunk.append(a)
        if len(chunk) >= batch:
            flush()
    flush()
    if verify_index:
        totals["index"] = store.verify_index()
    return totals


def indexed_store(authority: CollectionAuthority, protocol_id: str, **kw) -> IndexedCollectionStore:
    return IndexedCollectionStore(authority, protocol_id, **kw)
