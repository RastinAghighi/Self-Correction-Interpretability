"""The state of one V0 run: a single SQLite file with resumable units and sealed stages.

What makes a completed stage believable is not its flag. Three things have to agree whenever a stage is used:

1. **units** - every stage writes its rows together with a unit entry (rows, digest) in one transaction. The list of units that must exist follows
   from the populations of earlier stages, never from the unit table itself;
2. **the seal** - rows and SHA-256 of every table of the stage in primary-key order, bound to the seals of the stages before it;
3. **the seal file** - the same seals in ``seals.json`` beside the database, written after the commit.

An interrupted stage has no seal and continues with its missing units. A changed, missing, added or duplicated row, and a stage that is only
marked as finished, are refused. Whoever can rewrite the database *and* the seal file can still forge both; against that stand the checks of the
populations (:mod:`.audit`) and of the release, which are computed from the inventory and from the published records.

**Storage assumptions.** One writer (an operating-system lock on ``.lock``), many readers. Journal mode WAL with ``synchronous=FULL``: a committed
transaction survives a crash of the process and, on a disk that honours flushes, a loss of power. WAL needs shared memory, so the directory
has to be on a local file system; paths that are recognizably on a network file system are refused. A finished run is checkpointed into the one file.
Published releases do not depend on any of this: they are plain files that are renamed into place."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence
from urllib.parse import quote

from ...authorization.ledger import LedgerRefused, _os_lock
from ...data.store import atomic_write_json
from ...errors import SafetyGateError, SchemaError
from ...storage.ids import content_digest

STATE_VERSION = "gd-v0-state-v1"
DB, SEALS, LOCK = "state.sqlite", "seals.json", ".lock"
BATCH = 5000
NETWORK_TYPES = frozenset({"nfs", "nfs4", "cifs", "smb", "smb2", "smb3", "smbfs", "9p", "afs", "ceph", "glusterfs", "fuse.glusterfs", "fuse.sshfs",
                           "lustre", "gpfs", "beegfs", "fuse.juicefs", "fuse.mfs", "moosefs"})


class StateError(SchemaError):
    """The stored state is not what its own records and the populations say."""


class StateBusy(StateError):
    """Another process holds the database; nothing was written."""


def network_file_system(path: Path) -> Optional[str]:
    """The network file system that holds ``path`` if it can be recognized. ``None`` says only that none was recognized."""
    p = str(Path(path).resolve())
    if os.name == "nt":
        import ctypes

        if p.startswith("\\\\"):
            return "UNC path"
        return "mapped network drive" if ctypes.windll.kernel32.GetDriveTypeW(p[:3]) == 4 else None
    try:
        mounts = [line.split() for line in Path("/proc/mounts").read_text(encoding="utf-8").splitlines()]
    except OSError:
        return None
    inside = [(m[1], m[2]) for m in mounts if len(m) > 2 and (p == m[1] or p.startswith(m[1].rstrip("/") + "/"))]
    kind = max(inside, key=lambda m: len(m[0]), default=("", ""))[1]
    return kind if kind in NETWORK_TYPES else None


def rows_digest(rows: Iterable[Sequence]) -> tuple[int, str]:
    """(count, SHA-256) of rows in the order in which they come. Constant memory."""
    h, n = hashlib.sha256(), 0
    for r in rows:
        h.update(json.dumps(list(r), ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n")
        n += 1
    return n, h.hexdigest()


def batches(rows: Iterable, size: int = BATCH) -> Iterator[list]:
    part: list = []
    for r in rows:
        part.append(r)
        if len(part) >= size:
            yield part
            part = []
    if part:
        yield part


SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS unit (stage TEXT, unit TEXT, key TEXT, rows INTEGER, sha TEXT, PRIMARY KEY (stage, unit)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS stage (stage TEXT PRIMARY KEY, key TEXT, seal TEXT NOT NULL) WITHOUT ROWID;
"""


def read_only(path: Path) -> str:
    """The SQLite URI of a database that is only read. A ``#``, ``?`` or ``%`` in the name of a directory is a part of the name."""
    return f"file:{quote(Path(path).resolve().as_posix())}?mode=ro"


def holds_state(root: Path) -> bool:
    """Is there a state? A directory in which the creation of one was interrupted holds none, and the creation can be repeated."""
    path = Path(root) / DB
    if not path.is_file():
        return False
    try:
        with closing(sqlite3.connect(read_only(path), uri=True)) as db:
            return db.execute("SELECT 1 FROM meta WHERE k = 'identity'").fetchone() is not None
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc):
            return False
        raise StateError(f"{root}: the database cannot be read ({exc})") from exc
    except sqlite3.DatabaseError:
        return True                                                              # damaged: never written over


class State:
    """``tables``: stage -> {table: ORDER BY columns}. The order of the mapping is the order of the stages."""

    def __init__(self, root: Path, identity: Mapping[str, Any], tables: Mapping[str, Mapping[str, str]], schema: str, *, create: bool = False,
                 writer: bool = True):
        self.root, self.tables, self.writer = Path(root), {k: dict(v) for k, v in tables.items()}, writer
        path = self.root / DB
        if create:
            if holds_state(self.root):
                raise SafetyGateError(f"{self.root}: a state exists already; continue it")
            if kind := network_file_system(self.root if self.root.exists() else self.root.parent):
                raise SafetyGateError(f"{self.root} is on a network file system ({kind}); the state needs a local one")
            self.root.mkdir(parents=True, exist_ok=True)
        elif not path.is_file():
            raise StateError(f"{self.root}: no state here")
        self._checked: dict[str, str] = {}
        self._lock = _os_lock(self.root / LOCK, wait_seconds=0.0, busy=f"{self.root}: another process is writing this state") if writer else None
        if self._lock is not None:
            try:
                self._lock.__enter__()
            except LedgerRefused as exc:
                self._lock = None
                raise SafetyGateError(str(exc)) from None
        try:
            self.db = sqlite3.connect(str(path) if writer else read_only(path), uri=not writer, timeout=30, isolation_level=None)
            self.db.executescript("PRAGMA temp_store=FILE; PRAGMA cache_size=-65536;")
            if writer:
                self.db.executescript("PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;" + SCHEMA + schema)
            self.identity = {"version": STATE_VERSION, **identity}
            want = json.dumps(self.identity, sort_keys=True)
            row = self.db.execute("SELECT v FROM meta WHERE k = 'identity'").fetchone()
            if row is None and create:
                self.db.execute("INSERT INTO meta VALUES ('identity', ?)", (want,))
            elif row is None or row[0] != want:
                raise StateError(f"{self.root}: this state belongs to another inventory, configuration or implementation")
            if writer and set(self._file()) - {s for s in self.tables if self.done(s)}:                 # the process ended between taking stages back and writing the seal file
                atomic_write_json(self.root / SEALS, {k: v for k, v in self._file().items() if k in self.tables and self.done(k)})
        except BaseException as exc:
            self.close()
            if isinstance(exc, sqlite3.DatabaseError):
                raise StateError(f"{self.root}: the database cannot be read ({exc})") from exc
            raise

    # -- life ------------------------------------------------------------------------------------------------------------------------------------

    def close(self) -> None:
        if db := getattr(self, "db", None):
            try:
                if self.writer:
                    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error:
                pass
            db.close()
            self.db = None                                                       # type: ignore[assignment]
        if self._lock is not None:
            self._lock.__exit__(None, None, None)
            self._lock = None

    def __enter__(self) -> "State":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            self.db.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise StateBusy(f"another process is writing the database ({exc}); nothing was changed, repeat the step") from exc
        try:
            yield self.db
            self.db.execute("COMMIT")                                            # a refused COMMIT leaves the transaction open: it is taken back like any other failure
        except BaseException:
            if self.db.in_transaction:
                self.db.execute("ROLLBACK")
            raise

    def _reader(self) -> sqlite3.Connection:
        """A connection of its own. An unfinished query keeps its connection at an old state of the database; on a new one nothing is unfinished."""
        return sqlite3.connect(read_only(self.root / DB), uri=True, timeout=30, isolation_level=None)

    @contextmanager
    def snapshot(self) -> Iterator[None]:
        """Everything read inside is one state of the database, the one at the beginning of the block, whatever another connection commits meanwhile. It is read through a new connection,
        which cannot write and keeps nobody else from writing (WAL)."""
        if self.db.in_transaction:
            raise StateError("a snapshot cannot begin inside a transaction: it would not see what is not committed yet")
        mine = self.db
        with closing(self._reader()) as self.db:
            try:
                self.db.execute("BEGIN")
                yield
            finally:
                self.db = mine

    @contextmanager
    def watched(self) -> Iterator[Callable[[], None]]:
        """Yields a function that reserves the database for the rest of the block, and refuses if anybody has written to it since the block began. From then on no other connection
        can write, so that what is committed elsewhere inside the block rests on the state that was looked at. The reservation is an empty transaction: it changes nothing, waits for
        nobody, and ends with its connection, however the block ends. It needs a database that can be written; the version of a database can be compared on one connection only."""
        with closing(sqlite3.connect((self.root / DB).resolve().as_uri() + "?mode=rw", uri=True, timeout=0, isolation_level=None)) as db:
            version = lambda: db.execute("PRAGMA data_version").fetchone()[0]    # noqa: E731
            before = version()

            def reserve() -> None:
                try:
                    db.execute("BEGIN IMMEDIATE")
                    db.execute("DELETE FROM meta WHERE 0")                       # no row; but on a file that sqlite could open for reading only, BEGIN succeeds and reserves nothing
                except sqlite3.OperationalError as exc:
                    raise StateBusy(f"the run cannot be reserved for the submission ({exc}); nothing was sent, repeat the submission") from exc
                if version() != before:                                          # only now: before the reservation the answer could be outdated at once
                    raise StateError("the run was changed while its permissions were checked; nothing was sent, repeat the submission")

            yield reserve

    def stream(self, sql: str, args: Sequence = ()) -> Iterator[tuple]:
        """Rows from a cursor of its own, so that writing in between does not disturb it."""
        cur = self.db.cursor()
        cur.arraysize = 1000
        yield from cur.execute(sql, args)

    # -- units -----------------------------------------------------------------------------------------------------------------------------------

    def units(self, stage: str) -> dict[str, tuple[str, int, str]]:
        return {u: (k, n, s) for u, k, n, s in self.db.execute("SELECT unit, key, rows, sha FROM unit WHERE stage = ? ORDER BY unit", (stage,))}

    def put_unit(self, db: sqlite3.Connection, stage: str, unit: str, key: str, rows: int, sha: str) -> None:
        """Inside the transaction that writes the rows of the unit."""
        db.execute("INSERT INTO unit VALUES (?, ?, ?, ?, ?)", (stage, unit, key, rows, sha))

    def pending(self, stage: str, expected: Mapping[str, str]) -> list[str]:
        """Units still to be done. A finished unit that nobody expects, or with another key, is refused: it cannot be told apart from a foreign one."""
        have = self.units(stage)
        if foreign := sorted(u for u in have if expected.get(u) != have[u][0]):
            raise StateError(f"{stage}: {len(foreign)} stored units do not belong to this stage, for example {foreign[0]}")
        return [u for u in expected if u not in have]

    def check_units(self, stage: str, rows_of: Callable[[str], Iterable[Sequence]]) -> None:
        """Compare what a stage stored unit by unit with the units' own entries: rows that changed before the stage was sealed are found here."""
        for u, (_, n, sha) in self.units(stage).items():
            if rows_digest(rows_of(u)) != (n, sha):
                raise StateError(f"{stage}: the rows of the unit {u} are not the ones that were committed with it")

    # -- seals -----------------------------------------------------------------------------------------------------------------------------------

    def _file(self) -> dict:
        p = self.root / SEALS
        try:
            return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
        except ValueError as exc:
            raise StateError(f"{p}: unreadable") from exc

    def _content(self, stage: str) -> dict:
        out = {}
        for table, order in self.tables[stage].items():
            n, sha = rows_digest(self.stream(f"SELECT * FROM {table} ORDER BY {order}"))
            out[table] = {"rows": n, "sha256": sha}
        n, sha = rows_digest(self.stream("SELECT unit, key, rows, sha FROM unit WHERE stage = ? ORDER BY unit", (stage,)))
        return {**out, "unit": {"rows": n, "sha256": sha}}

    def _before(self, stage: str) -> dict[str, str]:
        names = list(self.tables)
        return {s: self.seal_of(s)["sha256"] for s in names[:names.index(stage)]}

    def seal_of(self, stage: str) -> dict:
        row = self.db.execute("SELECT seal FROM stage WHERE stage = ?", (stage,)).fetchone()
        if row is None:
            raise StateError(f"the stage {stage} is not finished")
        return json.loads(row[0])

    def done(self, stage: str) -> bool:
        return self.db.execute("SELECT 1 FROM stage WHERE stage = ?", (stage,)).fetchone() is not None

    def seal(self, stage: str, key: str, detail: Optional[Mapping[str, Any]] = None, *, expected_units: Optional[Mapping[str, str]] = None) -> dict:
        """Close a stage. ``expected_units``: all units that its input populations require."""
        if expected_units is not None and (left := self.pending(stage, expected_units)):
            raise StateError(f"{stage}: {len(left)} units are missing, for example {left[0]}")
        body = {"stage": stage, "key": key, "content": self._content(stage), "before": self._before(stage), "detail": dict(detail or {})}
        body["sha256"] = content_digest(body)
        with self.transaction() as db:
            db.execute("INSERT INTO stage VALUES (?, ?, ?)", (stage, key, json.dumps(body, sort_keys=True)))
        atomic_write_json(self.root / SEALS, {**self._file(), stage: body})
        self._checked[stage] = body["sha256"]
        return body

    def require(self, stage: str, key: Optional[str] = None, *, deep: bool = True) -> dict:
        """The seal of a finished stage after its contents were compared with it (once per process)."""
        s = self.seal_of(stage)
        if self.db.execute("SELECT key FROM stage WHERE stage = ?", (stage,)).fetchone()[0] != s["key"] or s["stage"] != stage:
            raise StateError(f"{stage}: the entry of the stage does not fit its seal")
        if key is not None and s["key"] != key:
            raise StateError(f"{stage}: finished with other inputs or settings")
        if s["sha256"] != content_digest({k: v for k, v in s.items() if k != "sha256"}) or s["before"] != self._before(stage):
            raise StateError(f"{stage}: the seal does not fit its contents or the stages before it")
        outside = self._file().get(stage)
        if outside is None and self.writer and list(self.tables).index(stage) == max(i for i, x in enumerate(self.tables) if self.done(x)):
            outside = s if self._content(stage) == s["content"] else None         # the process ended between the commit and the seal file: only the last stage can be in this state
            if outside is not None:
                atomic_write_json(self.root / SEALS, {**self._file(), stage: s})
        if outside != s:
            raise StateError(f"{stage}: the database calls it finished, the seal file does not confirm it")
        if deep and self._checked.get(stage) != s["sha256"]:
            now = self._content(stage)
            if now != s["content"]:
                bad = [t for t in s["content"] if now.get(t) != s["content"][t]]
                raise StateError(f"{stage}: the stored rows of {', '.join(bad)} are not the ones that were sealed")
            self._checked[stage] = s["sha256"]
        return s

    def forget(self, *stages: str) -> None:
        """The next ``require`` reads these stages again (all without a name), whatever was checked before in this process."""
        for s in stages or tuple(self._checked):
            self._checked.pop(s, None)

    def require_all(self, last: str) -> None:
        """Every stage up to this one against its seal: a step rests on all of them, not only on the one before it. After ``forget`` nothing that was checked before counts."""
        names = list(self.tables)
        for s in names[:names.index(last) + 1]:
            self.require(s)

    def verify(self) -> dict:
        """Every finished stage, read again completely."""
        self._checked.clear()
        if self.db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise StateError("the database file is damaged")
        done = [s for s in self.tables if self.done(s)]
        if done != list(self.tables)[:len(done)]:
            raise StateError("a stage is finished although an earlier one is not")
        if extra := sorted(set(self._file()) - set(done)):
            raise StateError(f"the seal file names stages that the database does not have: {extra}. If a step was interrupted while it took stages back, the next step that writes repairs this")
        return {s: self.require(s) for s in done}

    def reopen(self, stage: str) -> list[str]:
        """Take back this stage and all later ones, rows included (new evidence or another setting for the same inputs). Earlier stages stay."""
        names = list(self.tables)
        later = names[names.index(stage):]
        with self.transaction() as db:
            for s in later:
                for table in self.tables[s]:
                    db.execute(f"DELETE FROM {table}")
                db.execute("DELETE FROM stage WHERE stage = ?", (s,))
                db.execute("DELETE FROM unit WHERE stage = ?", (s,))
        atomic_write_json(self.root / SEALS, {k: v for k, v in self._file().items() if k not in later})
        for s in later:
            self._checked.pop(s, None)
        return later
