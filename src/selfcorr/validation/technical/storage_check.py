"""Whether one filesystem does what the accounting and the evidence rest on (TV-1-P4; ES10-ES14, PI11).

Every check calls the production function itself, in a new directory of its own on the filesystem that is asked about. No research
file is opened or changed. Three statements stay apart, and none implies the next: this filesystem behaves so for this process now
(:func:`check_storage`); that it also does so for processes that end or compete (``thorough``); and that records survive the
replacement of the machine, which only a marker shows that ANOTHER machine finds unchanged (:func:`leave_marker`, :func:`verify_marker`)."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, NamedTuple

from ...errors import SafetyGateError, SelfCorrError

SCOPE = "this directory's filesystem, from this machine and process, now; no statement about another machine, a power loss or another filesystem"


EPHEMERAL = ("overlay", "overlayfs", "aufs", "tmpfs", "ramfs", "devtmpfs")


class StorageCheck(NamedTuple):
    filesystem: dict[str, Any]
    results: dict[str, str]                            # "pass" or what happened instead

    @property
    def problems(self) -> list[str]:
        return [f"{k}: {v}" for k, v in self.results.items() if v != "pass"]

    def record(self) -> dict[str, Any]:
        return {"document": "tv-storage-check/1", "filesystem": self.filesystem, "results": self.results, "compatible": not self.problems,
                "scope": SCOPE, "replacement_of_the_machine": "not shown by this check", "at": datetime.now(timezone.utc).isoformat()}


class _Ended(BaseException):
    """Stands for the end of a process inside a check."""


def filesystem_identity(place: Path) -> dict[str, Any]:
    """What the operating system says about the filesystem below ``place``. An unknown entry is ``None``."""
    place = Path(place).resolve()
    usage = shutil.disk_usage(place)
    out: dict[str, Any] = {"device": os.stat(place).st_dev, "type": None, "source_sha256": None, "options": None, "total_bytes": usage.total, "free_bytes": usage.free}
    try:
        if os.name == "nt":
            import ctypes

            name, flags = ctypes.create_unicode_buffer(64), ctypes.c_ulong()
            if ctypes.windll.kernel32.GetVolumeInformationW(ctypes.c_wchar_p(place.anchor), None, 0, None, None, ctypes.byref(flags), name, 64):
                out["type"] = name.value
        else:
            best = ""
            for line in Path("/proc/self/mountinfo").read_text(encoding="utf-8").splitlines():
                left, _, right = line.partition(" - ")
                mount, options, tail = left.split()[4].replace("\\040", " "), left.split()[5], right.split()
                if place.is_relative_to(mount) and len(mount) >= len(best):
                    best = mount                       # the address of a network share is told apart, not told
                    out |= {"type": tail[0], "source_sha256": hashlib.sha256(tail[1].encode()).hexdigest(), "options": options}
    except (OSError, IndexError, ValueError):
        pass
    return out


def _checks(d: Path) -> dict[str, Callable[[], None]]:
    """Name -> a function that raises where the filesystem does not do it."""
    from ...activations.store import LocalActivationStore
    from ...authorization.ledger import LedgerRefused, _os_lock
    from ...generation.natural import StoreIntegrityError, create_exclusive, create_exclusive_bytes
    from .results import ResultStore

    record, path = {"check": "storage", "n": 1}, d / "record.json"

    def need(ok: bool, what: str) -> None:
        if not ok:
            raise SafetyGateError(what)

    def refused(kind: type, ask: Callable[[], Any], what: str) -> None:
        try:
            ask()
        except kind:
            return
        raise SafetyGateError(what)

    def publication() -> None:
        need(create_exclusive(path, record) is True, "the first publication did not create the record")
        need(not [p for p in d.iterdir() if p.name.startswith(".record")], "a temporary name was left")

    def identical() -> None:
        need(create_exclusive(path, record) is False, "an identical record was published twice")

    def conflicting() -> None:
        before = path.read_bytes()
        refused(StoreIntegrityError, lambda: create_exclusive(path, {**record, "n": 2}), "a conflicting record was accepted")
        need(path.read_bytes() == before, "a conflicting record changed the first one")

    def interrupted() -> None:
        def end() -> None:
            raise _Ended

        target = d / "interrupted.json"
        try:
            create_exclusive_bytes(target, b"x" * 65_536, before_link=end)
        except _Ended:
            pass
        need(not target.exists(), "an interrupted write is visible under its final name")
        need(create_exclusive_bytes(target, b"y" * 65_536) and target.read_bytes() == b"y" * 65_536, "it could not be written afterwards")

    def locking() -> None:
        lock = d / "lock"

        def second() -> None:
            with _os_lock(lock, wait_seconds=0.0, busy="busy"):
                pass

        with _os_lock(lock, wait_seconds=0.0, busy="busy"):
            refused(LedgerRefused, second, "a lock was given twice")
        second()                                       # and it is free again

    key, results = "op-" + "0" * 24, ResultStore(d / "results")
    payload = ResultStore.serialize(key, {"check": "storage"})

    def reopening() -> None:
        store = LocalActivationStore(d / "store", create=True)
        shard = store.open_staging_shard(LocalActivationStore.new_shard_id())
        shard.append(b"z" * 65_536)
        shard.fsync()
        need(shard.read_back(0, 65_536) == b"z" * 65_536, "a staged block is read back differently")
        shard.close()
        need(LocalActivationStore(d / "store").store_id == store.store_id, "a store is another one when it is opened again")
        sha = results.stage(key, payload)
        results.publish(key, sha, len(payload))
        need(ResultStore(d / "results").require(key, sha).content["check"] == "storage", "a committed result is another one when it is read again")

    def damage() -> None:
        sha, p = hashlib.sha256(payload).hexdigest(), results.directory(key) / "result.json"
        raw = bytearray(p.read_bytes())
        raw[len(raw) // 2] ^= 1
        p.unlink()
        p.write_bytes(raw)
        refused(SelfCorrError, lambda: ResultStore(d / "results").require(key, sha), "a damaged result was accepted")

    def capacity() -> None:
        u = shutil.disk_usage(d)
        need(0 < u.free <= u.total, "no plausible capacity is reported")

    return {"temporary write, synchronization and exclusive publication": publication, "identical publication": identical,
            "conflicting publication": conflicting, "exclusive lock": locking, "interrupted write": interrupted, "reopening committed records": reopening,
            "detection of damage": damage, "capacity": capacity}


_CHILD = """
import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from selfcorr.authorization.ledger import LedgerRefused, _os_lock
from selfcorr.generation.natural import create_exclusive_bytes
d, act = Path(sys.argv[2]), sys.argv[3]
if act == "publish":
    print("created" if create_exclusive_bytes(d / "race.json", b"same") else "there", flush=True)
elif act == "end":
    create_exclusive_bytes(d / "ended.json", b"half", before_link=lambda: os._exit(9))
elif act == "contend":
    try:
        with _os_lock(d / "between", wait_seconds=0.0, busy="busy"): print("given", flush=True)
    except LedgerRefused: print("busy", flush=True)
else:
    with _os_lock(d / "held", wait_seconds=0.0, busy="busy"): os._exit(9)
"""


def _processes(d: Path) -> dict[str, Callable[[], None]]:
    from ...authorization.ledger import _os_lock
    from ...generation.natural import create_exclusive_bytes

    def child(act: str) -> subprocess.Popen:
        return subprocess.Popen([sys.executable, "-c", _CHILD, str(Path(__file__).resolve().parents[3]), str(d), act], stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, text=True)

    def told(p: subprocess.Popen) -> tuple[int, str]:
        try:
            out = p.communicate(timeout=60)[0]
        except subprocess.TimeoutExpired:
            p.kill()
            p.communicate()
            raise SafetyGateError("a process of the check did not end") from None
        return p.returncode, out.strip()

    def need(ok: bool, what: str) -> None:
        if not ok:
            raise SafetyGateError(what)

    def race() -> None:
        got = sorted(told(p)[1] for p in [child("publish") for _ in range(4)])
        need(got == ["created", "there", "there", "there"], f"four processes published one record as {got}")

    def ended() -> None:
        need(told(child("end"))[0] == 9 and not (d / "ended.json").exists(), "the end of a process left a record under its final name")
        need(create_exclusive_bytes(d / "ended.json", b"whole"), "the record could not be written after the end of a process")

    def contention() -> None:
        with _os_lock(d / "between", wait_seconds=0.0, busy="busy"):
            need(told(child("contend")) == (0, "busy"), "another process got a lock that is held")
        need(told(child("contend")) == (0, "given"), "a free lock was refused")

    def released() -> None:
        need(told(child("hold"))[0] == 9, "the process of the check did not run")
        with _os_lock(d / "held", wait_seconds=5.0, busy="busy"):
            pass

    return {"publication by competing processes": race, "end of a process while it writes": ended, "lock between processes": contention,
            "lock after the end of its process": released}


def check_storage(place: Path, *, thorough: bool = False, lasting: bool = False) -> StorageCheck:
    """Run the checks below ``place`` in a new directory, which is removed afterwards. Nothing raises: what fails is the result.
    ``lasting``: also refuse a filesystem that is known to end with its machine, or whose type nobody can tell (ES14)."""
    place = Path(place)
    if not place.is_dir():
        return StorageCheck({}, {"the directory": "it does not exist"})
    d, results = place / f".tv-storage-check-{uuid.uuid4().hex[:12]}", {}
    try:
        identity = filesystem_identity(place)
        d.mkdir()
    except OSError as exc:
        return StorageCheck({}, {"the directory": f"no check is possible: {type(exc).__name__}"})
    if lasting and identity["type"] in (None, *EPHEMERAL):
        results["outliving the machine"] = f"a filesystem of type {identity['type']} is no place for records that have to last"
    try:
        for name, ask in ({**_checks(d), **(_processes(d) if thorough else {})}).items():
            try:
                ask()
                results[name] = "pass"
            except Exception as exc:  # noqa: BLE001 - whatever the filesystem does instead is the finding
                results[name] = f"{type(exc).__name__}: {str(exc).replace(str(d), '<check>')[:200]}"
        if os.stat(d).st_dev != identity["device"]:
            results["one filesystem"] = "the directory lies on another device than its parent"
    finally:
        shutil.rmtree(d, ignore_errors=True)
    if d.exists():
        results["removal"] = "the directory of the check could not be removed"
    return StorageCheck(identity, results)


# -- the replacement of a machine -----------------------------------------------------------------------------------------------------


def machine_digest() -> str:
    """Tells two machines apart without naming either."""
    boot = Path("/proc/sys/kernel/random/boot_id")
    name = f"{platform.node()}|{boot.read_text() if boot.is_file() else uuid.getnode()}"
    return hashlib.sha256(name.encode()).hexdigest()


def leave_marker(place: Path) -> Path:
    """A record that a later machine looks for. It never replaces one."""
    from ...generation.natural import create_exclusive

    out = Path(place) / f"tv-storage-marker-{uuid.uuid4().hex[:12]}.json"
    create_exclusive(out, {"document": "tv-storage-marker/1", "machine_sha256": machine_digest(), "content": hashlib.sha256(os.urandom(32)).hexdigest(),
                           "at": datetime.now(timezone.utc).isoformat()})
    return out


def verify_marker(marker: Path, sha256: str) -> dict[str, Any]:
    """Whether the marker with this digest is still there, and whether another machine finds it. Only then does it say anything about
    a replacement, and only about records that were complete before it."""
    import json

    try:
        raw = Path(marker).read_bytes()
        data = json.loads(raw)
        same, other = hashlib.sha256(raw).hexdigest() == sha256, data["machine_sha256"] != machine_digest()
    except (OSError, ValueError, KeyError, TypeError):
        same = other = False
    return {"document": "tv-storage-marker-check/1", "unchanged": same, "another_machine": other,
            "shows": "a complete record survived the replacement of the machine" if same and other else
            "nothing about a replacement: the same machine looked" if same else "the marker is missing or changed", "filesystem": filesystem_identity(
                Path(marker).parent) if Path(marker).parent.is_dir() else {}}


def digest_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
