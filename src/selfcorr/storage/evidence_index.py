"""Rebuildable SQLite index over immutable filesystem evidence (M6-A; D-206 resolution, D-256, D-258).

The filesystem records remain the ONE authoritative history (D-199, D-202). This module adds a derived, persistent
lookup structure so that insertion, lookup, resume and audit no longer re-read whole histories. The index never
authorizes anything by itself:

* uniqueness that matters scientifically (one assignment per canonical question, one acceptance per question) is
  enforced by exclusive creation of filesystem evidence, never by the presence or absence of an index row;
* every row stores the SHA-256 of the evidence bytes it describes; a row whose file is missing or differs is a
  detected inconsistency (fail closed), and a file without a row is detected by verification;
* the index can be deleted and rebuilt from the evidence at any time without changing the scientific history.

Publication / reconciliation protocol (one writer per history, cooperating processes, one local filesystem):

1. **intent**: one SQLite transaction records (kind, key, relative path, payload digest) as *pending*;
2. **evidence**: the caller publishes the immutable file (exclusive hard-link creation);
3. **apply**: one SQLite transaction inserts (or checks) the row and deletes the intent.

A crash after 1 leaves a pending intent without a file (reconciliation drops it); after 2 a pending intent with a
file (reconciliation verifies the bytes against the intent digest and applies it; a different digest is a conflict);
during 3 SQLite either committed or not (re-applied idempotently). A lost acknowledgement is harmless: publication is
idempotent for identical content and the row check compares digests. Any session that did not close cleanly is
reconciled before use. Guarantee scope: process crashes on one local filesystem; not OS crashes or power loss
(directory entries are not fsynced, D-231/D-239), not network filesystems, not concurrent writers.

M6.1 (D-264) - completeness is BIDIRECTIONAL and canonical. Every evidence file has exactly one canonical identity
(kind, key and indexing fields derived by the owning store from the file content, never from the row); a row is
valid only if it is the canonical derivation of an existing evidence file. :meth:`verify` therefore detects
missing rows, stale rows, alias rows (a second key naming the same evidence), phantom rows (no evidence), two evidence
files claiming one identity, and pending intents, using a disk-backed temporary table (bounded memory). A relative
path is unique across all rows. :meth:`open_session` is the one entry used by every indexed store: it reconciles an
unclean session, rebuilds a LOST index (no ``built`` marker) from the evidence and otherwise verifies the index
completely before any decision is made from it; an inconsistent index fails closed until an explicit rebuild. The
cost is one streaming pass over the evidence per session open (never per insertion).
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional

from ..errors import SafetyGateError

INDEX_FORMAT = "selfcorr-evidence-index/1"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS entries (
    kind TEXT NOT NULL, key TEXT NOT NULL, relpath TEXT NOT NULL, sha256 TEXT NOT NULL,
    sortkey INTEGER, g1 TEXT, g2 TEXT, g3 TEXT, PRIMARY KEY (kind, key));
CREATE INDEX IF NOT EXISTS entries_g1 ON entries (kind, g1);
CREATE INDEX IF NOT EXISTS entries_g2 ON entries (kind, g2);
CREATE INDEX IF NOT EXISTS entries_g3 ON entries (kind, g3);
CREATE INDEX IF NOT EXISTS entries_sort ON entries (kind, sortkey, key);
CREATE INDEX IF NOT EXISTS entries_path ON entries (relpath);
CREATE UNIQUE INDEX IF NOT EXISTS entries_relpath_unique ON entries (relpath);
CREATE TABLE IF NOT EXISTS intents (
    id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, key TEXT NOT NULL, relpath TEXT NOT NULL,
    sha256 TEXT NOT NULL, sortkey INTEGER, g1 TEXT, g2 TEXT, g3 TEXT);
"""


class IndexInconsistent(SafetyGateError):
    """The index disagrees with the authoritative evidence; nothing is decided from it until it is rebuilt."""

    def __init__(self, problems: list[str]):
        head = problems[:20]
        more = f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else ""
        super().__init__("evidence index inconsistent with the authoritative records:\n  - " + "\n  - ".join(head)
                         + more)
        self.problems = problems


@dataclass(frozen=True)
class Entry:
    kind: str
    key: str
    relpath: str
    sha256: str
    sortkey: Optional[int] = None
    g1: Optional[str] = None
    g2: Optional[str] = None
    g3: Optional[str] = None


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class EvidenceIndex:
    """SQLite index of one evidence root. ``ops`` counts SQL statements, evidence reads and directory listings so
    scalability tests can assert that an operation does not scan the history."""

    def __init__(self, root: Path, db_path: Path):
        self.root = Path(root)
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ops: Counter = Counter()
        self._db = sqlite3.connect(str(self.db_path), isolation_level=None, timeout=30)
        self._db.execute("PRAGMA journal_mode=DELETE")
        self._db.execute("PRAGMA synchronous=FULL")
        try:
            self._db.executescript(_SCHEMA)
        except sqlite3.IntegrityError:
            self._db.close()
            raise IndexInconsistent([f"{self.db_path}: two index rows name the same evidence file (alias rows); "
                                     "rebuild the index from the evidence"]) from None
        if self.meta("format") is None:
            self.set_meta("format", INDEX_FORMAT)
        elif self.meta("format") != INDEX_FORMAT:
            raise IndexInconsistent([f"{self.db_path}: unsupported index format {self.meta('format')!r}"])

    # -- plumbing -------------------------------------------------------------------------------------------------
    def close(self) -> None:
        self._db.close()

    def _q(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        self.ops["sql"] += 1
        return self._db.execute(sql, args)

    @contextmanager
    def _tx(self):
        self._q("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._q("ROLLBACK")
            raise
        self._q("COMMIT")

    def meta(self, k: str) -> Optional[str]:
        row = self._q("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
        return row[0] if row else None

    def set_meta(self, k: str, v: str) -> None:
        self._q("INSERT OR REPLACE INTO meta (k, v) VALUES (?, ?)", (k, v))

    # -- sessions ---------------------------------------------------------------------------------------------------
    def begin_session(self) -> bool:
        """Mark the index in use. Returns True when the previous session did not close cleanly (reconcile first)."""
        unclean = self.meta("session") not in (None, "closed")
        self.set_meta("session", "open:" + uuid.uuid4().hex)
        return unclean

    def end_session(self) -> None:
        if self.pending_intents():
            return                                   # leave it marked open: the next session reconciles
        self.set_meta("session", "closed")

    # -- publication protocol ------------------------------------------------------------------------------------------
    def publish(self, entry: Entry, write: Callable[[], object], *, fault: Optional[Callable[[str], None]] = None
                ) -> None:
        """intent -> ``write()`` (publishes the immutable evidence) -> apply. ``fault`` is a test seam called with
        ``after_intent`` / ``after_evidence`` / ``after_apply``."""
        with self._tx():
            self._q("INSERT INTO intents (kind, key, relpath, sha256, sortkey, g1, g2, g3) VALUES (?,?,?,?,?,?,?,?)",
                    (entry.kind, entry.key, entry.relpath, entry.sha256, entry.sortkey, entry.g1, entry.g2, entry.g3))
            iid = self._q("SELECT last_insert_rowid()").fetchone()[0]
        if fault:
            fault("after_intent")
        write()
        if fault:
            fault("after_evidence")
        with self._tx():
            self._apply(entry)
            self._q("DELETE FROM intents WHERE id=?", (iid,))
        if fault:
            fault("after_apply")

    def _apply(self, e: Entry) -> None:
        row = self._q("SELECT relpath, sha256, sortkey, g1, g2, g3 FROM entries WHERE kind=? AND key=?",
                      (e.kind, e.key)).fetchone()
        if row is not None:
            if tuple(row) != (e.relpath, e.sha256, e.sortkey, e.g1, e.g2, e.g3):
                raise IndexInconsistent([f"{e.kind}/{e.key}: index row names {row[0]} ({row[1][:12]}) but the "
                                         f"evidence is {e.relpath} ({e.sha256[:12]}) or its indexing fields differ"])
            return
        other = self._q("SELECT kind, key FROM entries WHERE relpath=?", (e.relpath,)).fetchone()
        if other is not None:
            raise IndexInconsistent([f"{e.kind}/{e.key}: evidence {e.relpath} is already indexed as "
                                     f"{other[0]}/{other[1]} (one evidence file has one canonical identity)"])
        self._q("INSERT INTO entries (kind, key, relpath, sha256, sortkey, g1, g2, g3) VALUES (?,?,?,?,?,?,?,?)",
                (e.kind, e.key, e.relpath, e.sha256, e.sortkey, e.g1, e.g2, e.g3))

    def pending_intents(self) -> list[Entry]:
        rows = self._q("SELECT kind, key, relpath, sha256, sortkey, g1, g2, g3 FROM intents ORDER BY id").fetchall()
        return [Entry(*r) for r in rows]

    def reconcile(self) -> dict:
        """Apply or drop pending intents against the evidence (see the module docstring)."""
        applied, dropped, conflicts = [], [], []
        rows = self._q("SELECT id, kind, key, relpath, sha256, sortkey, g1, g2, g3 FROM intents ORDER BY id").fetchall()
        for iid, *rest in rows:
            e = Entry(*rest)
            path = self.root / e.relpath
            self.ops["evidence_reads"] += 1
            if not path.exists():
                with self._tx():
                    self._q("DELETE FROM intents WHERE id=?", (iid,))
                dropped.append(f"{e.kind}/{e.key}")
                continue
            actual = sha256_file(path)
            if actual != e.sha256:
                conflicts.append(f"{e.kind}/{e.key}: evidence bytes ({actual[:12]}) differ from the intent "
                                 f"({e.sha256[:12]})")
                continue
            with self._tx():
                self._apply(e)
                self._q("DELETE FROM intents WHERE id=?", (iid,))
            applied.append(f"{e.kind}/{e.key}")
        if conflicts:
            raise IndexInconsistent(conflicts)
        return {"applied": applied, "dropped": dropped}

    # -- lookups ----------------------------------------------------------------------------------------------------
    def get(self, kind: str, key: str) -> Optional[Entry]:
        row = self._q("SELECT kind, key, relpath, sha256, sortkey, g1, g2, g3 FROM entries WHERE kind=? AND key=?",
                      (kind, key)).fetchone()
        return Entry(*row) if row else None

    def by(self, kind: str, column: str, value: str) -> list[Entry]:
        if column not in ("g1", "g2", "g3"):
            raise ValueError(column)
        rows = self._q(f"SELECT kind, key, relpath, sha256, sortkey, g1, g2, g3 FROM entries WHERE kind=? AND "
                       f"{column}=? ORDER BY sortkey, key", (kind, value)).fetchall()
        return [Entry(*r) for r in rows]

    def iter_kind(self, kind: str, *, batch: int = 512) -> Iterator[Entry]:
        """Keyset-paginated iteration in (sortkey, key) order; bounded memory."""
        last: tuple = (-(1 << 62), "")
        while True:
            rows = self._q("SELECT kind, key, relpath, sha256, sortkey, g1, g2, g3 FROM entries WHERE kind=? AND "
                           "(COALESCE(sortkey, -1), key) > (?, ?) ORDER BY COALESCE(sortkey, -1), key LIMIT ?",
                           (kind, last[0], last[1], batch)).fetchall()
            if not rows:
                return
            for r in rows:
                yield Entry(*r)
            r = rows[-1]
            last = (r[4] if r[4] is not None else -1, r[1])

    def count(self, kind: str) -> int:
        return self._q("SELECT COUNT(*) FROM entries WHERE kind=?", (kind,)).fetchone()[0]

    def query(self, sql: str, args: tuple = ()) -> list[tuple]:
        """Read-only helper for indexed aggregate queries (SELECT only)."""
        if not sql.lstrip().upper().startswith("SELECT"):
            raise ValueError("read-only queries only")
        return self._q(sql, args).fetchall()

    # -- verification and rebuild --------------------------------------------------------------------------------------
    def verify(self, enumerate_evidence: Callable[[], Iterable[Entry]], *, check_bytes: bool = True,
               max_problems: int = 1000) -> dict:
        """Streaming, bounded-memory BIDIRECTIONAL comparison (D-264). Forward: every canonical evidence item has
        exactly one equal row (identity, path, digest and every indexing field) and no two evidence items claim one
        identity. Reverse: every row is matched by exactly one canonical evidence item - alias, phantom and stale
        rows are reported with what the filesystem holds at their path. Matched identities are tracked in a
        disk-backed temporary table, never in process memory. Raises :class:`IndexInconsistent`.

        ``check_bytes`` is retained for interface compatibility: the forward pass always compares the digest the
        owning store computed from the evidence bytes."""
        problems: list[str] = []
        seen = 0
        self._q("CREATE TEMP TABLE IF NOT EXISTS _verified (kind TEXT NOT NULL, key TEXT NOT NULL, "
                "PRIMARY KEY (kind, key))")
        self._q("DELETE FROM _verified")
        try:
            self._q("BEGIN")
            try:
                for e in enumerate_evidence():
                    seen += 1
                    try:
                        self._q("INSERT INTO _verified (kind, key) VALUES (?, ?)", (e.kind, e.key))
                    except sqlite3.IntegrityError:
                        problems.append(f"{e.kind}/{e.key}: two evidence items claim this identity "
                                        f"(second: {e.relpath}); conflicting evidence needs owner review")
                        continue
                    row = self.get(e.kind, e.key)
                    if row is None:
                        problems.append(f"{e.kind}/{e.key}: evidence {e.relpath} has no index row")
                    elif (row.relpath, row.sha256, row.sortkey, row.g1, row.g2, row.g3) != (
                            e.relpath, e.sha256, e.sortkey, e.g1, e.g2, e.g3):
                        problems.append(f"{e.kind}/{e.key}: index row differs from the evidence")
                    if len(problems) >= max_problems:
                        break
                rows = self._q("SELECT COUNT(*) FROM entries").fetchone()[0]
                unmatched = self._q(
                    "SELECT e.kind, e.key, e.relpath, e.sha256 FROM entries e LEFT JOIN _verified v "
                    "ON v.kind = e.kind AND v.key = e.key WHERE v.key IS NULL ORDER BY e.rowid LIMIT ?",
                    (max(0, max_problems - len(problems)),)).fetchall()
            finally:
                self._q("COMMIT")
        finally:
            self._q("DELETE FROM _verified")
        for kind, key, rel, sha in unmatched:
            path = self.root / rel
            self.ops["evidence_reads"] += 1
            if not path.exists():
                problems.append(f"{kind}/{key}: index row names missing evidence {rel} (phantom row)")
            else:
                actual = sha256_file(path)
                what = "the same bytes" if actual == sha else "different bytes"
                problems.append(f"{kind}/{key}: index row is not the canonical identity of {rel} ({what}; alias or "
                                "stale row)")
        if self.pending_intents():
            problems.append("pending publication intents: reconcile before verification")
        if problems:
            raise IndexInconsistent(problems)
        return {"evidence_items": seen, "index_rows": rows}

    def rebuild_from(self, enumerate_evidence: Callable[[], Iterable[Entry]]) -> int:
        """Replace every row from the evidence (the evidence itself is never touched). Two evidence files claiming
        one identity, or one file indexed twice, abort the rebuild (owner review)."""
        n = 0
        with self._tx():
            self._q("DELETE FROM entries")
            self._q("DELETE FROM intents")
            for e in enumerate_evidence():
                if self.get(e.kind, e.key) is not None:
                    raise IndexInconsistent([f"{e.kind}/{e.key}: two evidence items claim this identity "
                                             f"(second: {e.relpath}); conflicting evidence needs owner review"])
                self._apply(e)
                n += 1
            self.set_meta("rebuilt", str(n))
            self.set_meta("built", "rebuild")
        return n

    def open_session(self, enumerate_evidence: Callable[[], Iterable[Entry]], *, repair: bool = False) -> dict:
        """The single session entry of every indexed store (D-264): reconcile an unclean previous session, rebuild a
        lost index, otherwise verify completely. An inconsistent index raises :class:`IndexInconsistent` (the
        session is left closed) unless ``repair`` explicitly asks for a rebuild from the authoritative evidence;
        the report names what was found and done."""
        unclean = self.begin_session()
        rep: dict = {"unclean_previous_session": unclean, "reconciled": None}
        try:
            if unclean:
                rep["reconciled"] = self.reconcile()
            if self.meta("built") is None:
                rep["rebuilt_rows"] = self.rebuild_from(enumerate_evidence)
                rep["rebuild_reason"] = "index_missing"
                return rep
            try:
                rep["verified"] = self.verify(enumerate_evidence)
            except IndexInconsistent as exc:
                if not repair:
                    raise
                rep["inconsistencies"] = exc.problems[:50]
                rep["rebuilt_rows"] = self.rebuild_from(enumerate_evidence)
                rep["rebuild_reason"] = "explicit_repair"
                rep["verified"] = self.verify(enumerate_evidence)
            return rep
        except BaseException:
            self.end_session()
            raise


def json_sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def scandir_files(d: Path, suffix: str = ".json") -> Iterator[Path]:
    """Streaming directory listing (no full materialization), skipping publication temporaries."""
    if not d.is_dir():
        return
    with os.scandir(d) as it:
        for de in it:
            if de.is_file() and de.name.endswith(suffix) and not de.name.startswith("."):
                yield Path(de.path)
