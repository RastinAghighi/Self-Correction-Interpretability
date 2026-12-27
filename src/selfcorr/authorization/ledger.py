"""Cumulative accounting of one owner-authorized execution (M8; D-339; corrected M8.1, D-346, D-347).

An approval covers a WHOLE execution, so its limits must survive batches, rounds, interruptions and resumptions. The
ledger is the durable record of what has been charged against them (each file created exclusively, never rewritten):

* ``execution.json``       - the one plan this directory accounts for;
* ``session-NNNNNN.open`` / ``.closed`` - one process at a time; an open session left behind is an interruption;
* ``reserve-NNNNNN.json``  - the most a piece of work may consume, written BEFORE the work;
* ``settle-NNNNNN.json``   - what it actually consumed, with the evidence for that figure.

``remaining = limit - settled - reserved but not settled``. A reservation whose outcome is unknown (for example after
a crash) therefore stays charged in full until it is settled from durable evidence; it is never dropped or repeated.
Nothing returns budget for data that could be deleted later. The approval is verified again - signature, expiry and
revocation - whenever the ledger is constructed and opened, before every reservation and before any collection.

**One ledger per execution (D-346).** The first launch registers the execution, its plan and its accounting directory
below :attr:`~.trust.TrustConfiguration.accounting_root`, which no caller chooses. Every later launch must present the
same plan and the same directory (another path to the same directory is the same directory). A registered execution
whose records are gone, and records nobody registered, are refused: use that cannot be established is not zero.

**One current session (D-347).** Every change is made under an operating-system lock and only by the newest session. A
superseded session can neither reserve, start work, settle nor close anything. A round holds a second lock while it
runs (:meth:`ExecutionLedger.working`), so an execution is taken over only from a process that is not executing. Both
locks end with their process.

**Accounting without authorization (D-347).** ``accounting_only=True`` opens the ledger of an expired or revoked
approval for settling finished work. Such a session can reserve and start nothing; unresolved work stays charged.

Single authority: one machine and one trusted accounting location. There is no distributed locking, and durability is
that of exclusive file publication after process termination, not of an OS crash or power loss.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator, Mapping, Optional

from ..contracts.execution_plan import LIMIT_DIMENSIONS, ExecutionPlan, SignedApproval
from ..contracts.operation_readiness import OperationContext
from ..errors import SafetyGateError
from .trust import TrustConfiguration
from .verify import AuthorizationRefused, context_problems, verify_approval


class LedgerRefused(SafetyGateError):
    """The ledger is inconsistent, in use, or belongs to another execution."""


class BudgetExhausted(LedgerRefused):
    def __init__(self, message: str, dimension: str):
        super().__init__(message)
        self.dimension = dimension


@contextmanager
def _os_lock(path: Path, *, wait_seconds: float, busy: str) -> Iterator[None]:
    """An exclusive lock of the operating system on ``path``; released when the process ends, however it ends."""
    with open(path, "a+b") as f:
        def lock(on: bool) -> None:
            if os.name == "nt":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK if on else msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(f.fileno(), (fcntl.LOCK_EX | fcntl.LOCK_NB) if on else fcntl.LOCK_UN)

        deadline = time.monotonic() + wait_seconds
        while True:
            try:
                lock(True)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise LedgerRefused(busy) from None
                time.sleep(0.02)
        try:
            yield
        finally:
            lock(False)


def _amounts(values: Mapping[str, int], what: str) -> dict[str, int]:
    unknown = sorted(set(values) - set(LIMIT_DIMENSIONS))
    if unknown:
        raise LedgerRefused(f"{what}: unknown resource dimensions {unknown}")
    for k, v in values.items():
        if not isinstance(v, int) or isinstance(v, bool) or v < 0:
            raise LedgerRefused(f"{what}: {k} must be a non-negative integer, not {v!r}")
    return {k: int(values.get(k, 0)) for k in LIMIT_DIMENSIONS}


class ExecutionLedger:
    """Open with :meth:`open`; use as a context manager. ``fault`` is a test seam (``after_reserve``,
    ``before_settle``)."""

    #: The purpose this ledger executes under the production identity (:func:`.verify.verify_approval`).
    production_purpose = "scientific"

    def __init__(self, root: Path, approval: SignedApproval, trust: Optional[TrustConfiguration],
                 context: OperationContext, *, clock: Optional[Callable[[], datetime]] = None,
                 fault: Optional[Callable[[str], None]] = None, accounting_only: bool = False):
        self.root, self.approval, self.trust, self.context = Path(root), approval, trust, context
        self._clock, self._fault, self.accounting_only = clock, fault, bool(accounting_only)
        self.plan: ExecutionPlan = self._verify()
        self._session: Optional[int] = None
        self.interrupted_session: Optional[int] = None

    # -- approval
    def _verify(self) -> ExecutionPlan:
        plan = verify_approval(self.approval, self.trust, now=self._clock() if self._clock else None,
                               completed_work_only=self.accounting_only,
                               production_purpose=self.production_purpose)
        diff = context_problems(plan, self.context)
        if diff:
            raise AuthorizationRefused([f"the approved plan does not cover this execution: {x}" for x in diff])
        return plan

    def authorization_problems(self) -> list[str]:
        """Why no new work may start now (empty: the approval is valid at this moment)."""
        if self.accounting_only:
            return ["this session only accounts for finished work; it starts nothing"]
        try:
            self._verify()
        except AuthorizationRefused as exc:
            return list(exc.problems)
        except SafetyGateError as exc:                 # e.g. an unreadable revocation list
            return [str(exc)]
        return []

    # -- the one registered ledger of this execution
    @property
    def registry(self) -> Path:
        """This execution's directory in the trusted accounting location (chosen by no caller)."""
        return self.trust.accounting_root / self.plan.execution_id

    def _registration(self) -> Optional[dict]:
        p = self.registry / "registration.json"
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data["execution_id"] == self.plan.execution_id and \
                    isinstance(data["directory"], str) and isinstance(data["accounting_id"], str):
                return data
        except (OSError, ValueError, KeyError):
            pass
        raise LedgerRefused(f"the registration of {self.plan.execution_id} is unreadable; owner review required")

    def _establish(self) -> None:
        """Find or create the authoritative records of this execution (under the lock)."""
        from ..generation.natural import create_exclusive

        ident = {"kind": "authorized_execution", "version": 2, "plan_id": self.plan.plan_id,
                 "execution_id": self.plan.execution_id, "limits": self.plan.limits.amounts()}
        local = self.root / "execution.json"
        found = None
        if local.exists():
            try:
                found = json.loads(local.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raise LedgerRefused("execution.json is unreadable; owner review required") from None
            if {k: v for k, v in found.items() if k != "accounting_id"} != ident:
                raise LedgerRefused(f"this directory accounts for execution {found.get('execution_id')!r} under plan "
                                    f"{found.get('plan_id')!r}; an approval is never reused for another execution, "
                                    "and a changed plan needs its own approval and accounting")
        reg = self._registration()
        if reg is None:
            if self.root.is_dir() and any(self.root.iterdir()):
                raise LedgerRefused("accounting records without an execution identity; owner review required"
                                    if found is None else "accounting records of an execution that is not registered "
                                    "in the trusted accounting location; its use cannot be established")
            if self.accounting_only:
                raise LedgerRefused(f"execution {self.plan.execution_id} was never started: nothing to account for")
            self.root.mkdir(parents=True, exist_ok=True)
            reg = {"plan_id": self.plan.plan_id, "execution_id": self.plan.execution_id,
                   "directory": str(self.root.resolve()), "accounting_id": uuid.uuid4().hex}
            create_exclusive(self.registry / "registration.json", reg)
        if reg.get("plan_id") != self.plan.plan_id:
            raise LedgerRefused(f"execution {self.plan.execution_id} is registered under plan {reg.get('plan_id')!r}; "
                                "an approval is never reused for another execution, and a changed plan neither inherits "
                                "nor resets its accounting")
        home, ready = Path(reg["directory"]), self.registry / "initialized"
        if ready.exists() and not (home / "execution.json").is_file():
            raise LedgerRefused(f"execution {self.plan.execution_id} is registered, but its accounting records are "
                                "missing; cumulative use cannot be established (restore them; they are never "
                                "recreated)")
        if not (self.root.is_dir() and home.is_dir() and os.path.samefile(self.root, home)):
            if found is None and self.root.is_dir() and any(self.root.iterdir()):
                raise LedgerRefused("accounting records without an execution identity; owner review required")
            raise LedgerRefused(f"execution {self.plan.execution_id} already has its accounting in another directory; "
                                "one approval has one cumulative ledger")
        if not ready.exists():                         # first launch, or one interrupted before any work was possible
            if found is None:
                self._publish("execution.json", {**ident, "accounting_id": reg["accounting_id"]})
            ready.touch()
        elif found is None or found.get("accounting_id") != reg["accounting_id"]:
            raise LedgerRefused("these accounting records are not the registered ones; owner review required")
        self.root = home

    # -- files
    def _publish(self, name: str, payload: dict) -> None:
        from ..generation.natural import create_exclusive

        create_exclusive(self.root / name, payload)

    def _read(self, p: Path) -> dict:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise LedgerRefused(f"{p.name}: unreadable accounting record; owner review required") from None
        if not isinstance(data, dict) or data.get("plan_id") != self.plan.plan_id:
            raise LedgerRefused(f"{p.name}: accounting record of another plan; owner review required")
        return data

    def _numbered(self, kind: str) -> dict[int, dict]:
        out = {}
        for p in sorted(self.root.glob(f"{kind}-*.json")):
            d = self._read(p)
            n = d.get("number")
            if p.name != f"{kind}-{n:06d}.json" if isinstance(n, int) else True:
                raise LedgerRefused(f"{p.name}: misplaced accounting record; owner review required")
            out[n] = d
        return out

    def _load(self) -> tuple[dict[int, dict], dict[int, dict]]:
        reserved, settled = self._numbered("reserve"), self._numbered("settle")
        # the registry keeps the numbers of all reservations: a removed last record is noticed as well
        known = {int(p.name[8:14]) for p in self.registry.glob("reserve-*")}
        if sorted(reserved) != list(range(len(reserved))) or known - set(reserved):
            raise LedgerRefused("a reservation record is missing; cumulative use cannot be established")
        if set(settled) - set(reserved):
            raise LedgerRefused("a settlement without its reservation; owner review required")
        keys = [d["key"] for d in reserved.values()]
        if len(keys) != len(set(keys)):
            raise LedgerRefused("one piece of work was reserved twice; owner review required")
        for d in (*reserved.values(), *settled.values()):
            _amounts(d["amounts"], f"record {d['number']}")
        return reserved, settled

    # -- sessions
    def open(self, *, take_over: Optional[str] = None) -> "ExecutionLedger":
        """Start or resume this execution. A second launch while a session is open is refused; ``take_over`` states
        how the caller knows the earlier process has ended (e.g. it was observed to terminate). The approval is
        verified again now: a ledger constructed before a revocation or expiry does not open after it."""
        if self._session is not None:
            raise LedgerRefused("this ledger is already open")
        self._verify()
        self.registry.mkdir(parents=True, exist_ok=True)
        with self._locked(), self._not_executing():
            self._establish()
            return self._open_session(take_over)

    def _locked(self):
        return _os_lock(self.registry / "accounting.lock", wait_seconds=30.0,
                        busy="the accounting of this execution is in use by another process")

    def _not_executing(self):
        return _os_lock(self.registry / "work.lock", wait_seconds=0.0,
                        busy=f"execution {self.plan.execution_id} already has an open session that is executing right "
                             "now; it can be taken over only after that process has ended")

    def _sessions(self) -> list[int]:
        return sorted(int(x.name[8:14]) for x in self.root.glob("session-*.open"))

    def _open_session(self, take_over: Optional[str]) -> "ExecutionLedger":
        opened = self._sessions()
        if opened and self.plan.resume_policy == "no_resume" and not self.accounting_only:
            raise LedgerRefused("this plan does not permit resuming the execution")
        unclosed = [n for n in opened if not (self.root / f"session-{n:06d}.closed").exists()]
        taken = {self._read(self.root / f"session-{n:06d}.open").get("took_over") for n in opened}
        live = [n for n in unclosed if n not in taken]
        if live and not take_over:
            raise LedgerRefused(f"execution {self.plan.execution_id} already has an open session: it is running, or "
                                "was interrupted (state how that is known to take it over)")
        n = len(opened)
        # exclusive: of two simultaneous launches exactly one creates this session
        try:
            with open(self.root / f"session-{n:06d}.open", "x", encoding="utf-8") as f:
                json.dump({"plan_id": self.plan.plan_id, "number": n, "took_over": live[-1] if live else None,
                           "reason": take_over, "accounting_only": self.accounting_only,
                           "at": datetime.now(timezone.utc).isoformat()}, f)
        except FileExistsError:
            raise LedgerRefused("another launch of this execution started at the same time") from None
        self._session, self.interrupted_session = n, live[-1] if live else None
        self._load()
        return self

    def close(self) -> None:
        """End this session. A session that was superseded has nothing left to end and touches no record."""
        if self._session is not None:
            with self._locked():
                if self._sessions()[-1:] == [self._session]:
                    (self.root / f"session-{self._session:06d}.closed").touch(exist_ok=False)
                self._session = None

    def __enter__(self) -> "ExecutionLedger":
        return self if self._session is not None else self.open()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _live(self) -> None:
        if self._session is None:
            raise LedgerRefused("the ledger is not open")

    @contextmanager
    def _changing(self) -> Iterator[None]:
        """Every change of the accounting: one process at a time, and only the current session."""
        self._live()
        with self._locked():
            newest = self._sessions()[-1:]
            if newest != [self._session]:
                raise LedgerRefused(f"session {self._session} was superseded by session "
                                    f"{newest[0] if newest else '(unknown)'}: it may not reserve, start, settle or "
                                    "close anything")
            yield

    @contextmanager
    def working(self) -> Iterator[None]:
        """Held while a round executes: only the current session starts work, and nobody takes over meanwhile."""
        self._live()
        with self._not_executing():
            with self._changing():
                pass
            yield

    # -- accounting
    def usage(self) -> dict[str, dict[str, int]]:
        """Per dimension: the limit, settled use, outstanding reservations and what remains (never below zero)."""
        reserved, settled = self._load()
        limits = self.plan.limits.amounts()
        out = {}
        for k in LIMIT_DIMENSIONS:
            used = sum(d["amounts"].get(k, 0) for d in settled.values())
            held = sum(d["amounts"].get(k, 0) for n, d in reserved.items() if n not in settled)
            out[k] = {"limit": limits[k], "settled": used, "outstanding": held,
                      "remaining": max(0, limits[k] - used - held), "over_limit": max(0, used + held - limits[k])}
        return out

    def remaining(self, dimension: str) -> int:
        return self.usage()[dimension]["remaining"]

    def outstanding(self) -> dict[str, dict]:
        """Work whose outcome is not settled: key -> reserved amounts."""
        reserved, settled = self._load()
        return {d["key"]: dict(d["amounts"]) for n, d in reserved.items() if n not in settled}

    def reserve(self, key: str, amounts: Mapping[str, int]) -> bool:
        """Charge the most ``key`` may consume before it starts. True if newly reserved, False if the identical
        reservation already exists (a resumed piece of work is not charged twice). Both need a currently valid
        approval: a reservation made earlier does not authorize starting its work now."""
        with self._changing():
            return self._reserve(key, amounts)

    def _reserve(self, key: str, amounts: Mapping[str, int], detail: Optional[dict] = None) -> bool:
        want = _amounts(amounts, key)
        if self.accounting_only:
            raise AuthorizationRefused(self.authorization_problems())
        self._verify()                             # expiry and revocation apply to work not yet started
        reserved, _ = self._load()
        for d in reserved.values():
            if d["key"] == key:
                if _amounts(d["amounts"], key) != want:
                    raise LedgerRefused(f"{key}: already reserved with other amounts; accounting is never rewritten")
                return False
        for k, u in self.usage().items():
            if want[k] > u["remaining"]:
                raise BudgetExhausted(f"{key}: {want[k]} {k} requested, {u['remaining']} of {u['limit']} remain "
                                      f"({u['settled']} used, {u['outstanding']} outstanding); nothing was admitted",
                                      k)
        n = len(reserved)
        self._publish(f"reserve-{n:06d}.json", {"plan_id": self.plan.plan_id, "number": n, "key": key,
                                                "session": self._session, "amounts": want,
                                                **({} if detail is None else {"detail": detail})})
        for i in range(n + 1):                     # also repairs the mark of a launch interrupted right here
            (self.registry / f"reserve-{i:06d}").touch()
        if self._fault:
            self._fault("after_reserve")
        return True

    def settle(self, key: str, actual: Mapping[str, int], *, evidence: str) -> None:
        """Replace the reservation of ``key`` by its actual use, established by ``evidence``. Use above the
        reservation is recorded as it is, never hidden. Settling does not need a valid approval: completed work is
        always accounted for, also after expiry or revocation."""
        with self._changing():
            self._settle(key, actual, evidence)

    def _settle(self, key: str, actual: Mapping[str, int], evidence: str, detail: Optional[dict] = None) -> None:
        if not evidence:
            raise LedgerRefused(f"{key}: a settlement names the evidence for the amounts")
        got = _amounts(actual, key)
        reserved, settled = self._load()
        n = next((i for i, d in reserved.items() if d["key"] == key), None)
        if n is None:
            raise LedgerRefused(f"{key}: settled without a reservation")
        if n in settled:
            if _amounts(settled[n]["amounts"], key) != got:
                raise LedgerRefused(f"{key}: already settled with other amounts; accounting is never rewritten")
            if detail is not None and settled[n].get("detail") != detail:
                raise LedgerRefused(f"{key}: already settled with another outcome; accounting is never rewritten")
            return
        if self._fault:
            self._fault("before_settle")
        self._publish(f"settle-{n:06d}.json", {"plan_id": self.plan.plan_id, "number": n, "key": key,
                                               "session": self._session, "amounts": got, "evidence": evidence,
                                               **({} if detail is None else {"detail": detail})})

    def baseline(self, name: str, value: int) -> int:
        """The value of a measured quantity before this execution consumed any of it: fixed before the first
        reservation, afterwards only read (use is then the measured difference, never a caller's figure)."""
        p = self.root / f"baseline-{name}.json"
        if p.exists():
            return int(self._read(p)["value"])
        with self._changing():
            if self._load()[0]:
                raise LedgerRefused(f"no {name} baseline was recorded before the first reservation; use cannot be "
                                    "established")
            self._publish(p.name, {"plan_id": self.plan.plan_id, "name": name, "value": int(value)})
        return int(value)

    def overruns(self) -> dict[str, dict[str, int]]:
        """Settled work that used more than was reserved for it: key -> dimension -> excess. The assumption behind the
        reservations was then wrong, so it must not be used for further admissions."""
        reserved, settled = self._load()
        out = {}
        for n, d in settled.items():
            over = {k: v - reserved[n]["amounts"].get(k, 0) for k, v in d["amounts"].items()
                    if v > reserved[n]["amounts"].get(k, 0)}
            if over:
                out[d["key"]] = over
        return out
