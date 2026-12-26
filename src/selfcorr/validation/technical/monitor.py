"""What an execution knows about its own resources while it runs, and when it has to stop (TV-I2.2; RCX11-RCX17;
corrected in TV-I2.2.1, R1 and R4, and in TV-I2.3, R7).

:class:`HostMonitor` reads what the operating system really offers: a monotonic clock, free storage and free memory.
Everything that needs the provider of the machine is ``None``: allocated time, billed money, an armed external shutdown
and interruption notices, so :func:`missing_safeguards` blocks every execution that has only this monitor.
:class:`~.provider.RunpodMonitor` (TV-1-P4) adds them for one provider. Offline tests use a simulated provider from the test
support, which only a synthetic identity accepts.

:class:`OperationGuard` decides on host clocks and never waits for the device. It cannot interrupt a running kernel: it
refuses a forward that may not finish in time, stops between two forwards, and is asked once more before the work of an
operation counts as finished. Whatever admission requires of the provider is required again at every poll."""

from __future__ import annotations

import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal, NamedTuple, Optional

from pydantic import Field

from ...contracts.base import ContractModel
from ...errors import SafetyGateError


class InfrastructureEvent(ContractModel):
    """A notice of the provider or the machine that something outside the work interrupted it. The category alone is a
    word; this says which event, when, who reported it, and WHAT it interrupted: the rented allocation, and the sessions
    (:func:`session_name`) whose process it hit. One event may name several. A notice without them stays readable, but
    it can be attributed to nothing."""

    kind: Literal["hardware_fault", "process_interrupted", "infrastructure_timeout"]
    event_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    at: datetime
    detail: str = Field(min_length=1)
    allocation_id: Optional[str] = Field(default=None, min_length=1)
    affected: tuple[str, ...] = ()


def session_name(execution_id: str, session: int) -> str:
    """How a notice names the process of one session of one signed execution."""
    return f"{execution_id}/{session:06d}"


class Readings(NamedTuple):
    """``None``: nobody measures it here. It is never read as zero."""

    allocated_seconds: Optional[int]                   # of the rented machine, idle time included
    billed_minor_units: Optional[int]
    storage_free_bytes: Optional[int]
    host_memory_free_bytes: Optional[int]
    device_memory_free_bytes: Optional[int]
    external_shutdown_armed: Optional[bool]            # the machine ends without this process at a known time
    seconds_until_shutdown: Optional[int]


REQUIRED = ("allocated_seconds", "billed_minor_units", "storage_free_bytes", "host_memory_free_bytes",
            "device_memory_free_bytes", "external_shutdown_armed", "seconds_until_shutdown")


class HostMonitor:
    """The readings this machine gives without any provider."""

    simulated = False

    def __init__(self, storage: Path):
        self.storage = Path(storage)

    def clock(self) -> float:
        return time.monotonic()

    def now(self) -> datetime:
        return datetime.now(timezone.utc)

    def read(self) -> Readings:
        return Readings(None, None, shutil.disk_usage(self.storage).free, _free_host_memory(), None, None, None)

    def allocation(self) -> Optional[str]:
        return None                                    # nobody identifies the rented machine

    def events(self) -> Optional[list[InfrastructureEvent]]:
        return None                                    # no source of interruption notices exists


def _free_host_memory() -> Optional[int]:
    if os.name == "nt":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), *[
                (n, ctypes.c_ulonglong) for n in ("total", "avail", "ptotal", "pavail", "vtotal", "vavail", "ext")]]

        s = Status(length=ctypes.sizeof(Status))
        return int(s.avail) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)) else None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def reading_problems(r: Readings, events, allocation: Optional[str]) -> list[str]:
    """What is absent, invalid or not armed in one reading. Admission and every poll of a running operation ask this."""
    out = [f"no source for {k}" for k in REQUIRED if getattr(r, k) is None]
    out += [f"invalid {k}: {v!r}" for k, v in r._asdict().items() if k != "external_shutdown_armed" and v is not None and (
        type(v) is not int or v < 0)]
    if r.external_shutdown_armed is not None and r.external_shutdown_armed is not True:
        out.append("the external shutdown is not armed")
    if events is None:
        out.append(NO_NOTICES)
    if not allocation:
        out.append("no source for the identity of the allocation")
    return out


NO_BILL, NO_NOTICES = "no source for billed_minor_units", "no source of interruption notices"


class Terms(NamedTuple):
    """Which sources may be silent (TV-1-P4; PM6, PM12). Silent is not wrong: an invalid or failing one always refuses. Nobody but
    :func:`~.resources.terms_of` and the ledger of a researcher-controlled launch gives anything but :data:`STRICT`."""

    calculated_bill: bool = False
    without_notices: bool = False


STRICT = Terms()


class Lifecycle(NamedTuple):
    """What a provider says about one life of a rented machine, beside the readings."""

    scope: str                                         # what is billed together: the machine through all its lives
    started_at: datetime
    shutdown_at: Optional[datetime]
    hourly_minor_units: Optional[int]


class Observation(NamedTuple):
    """One look at the machine (TV-1-P2.1, R1). Whoever decides or accounts looks once and uses this for all of it: a second
    look may find another machine, another bill or nothing."""

    readings: Readings
    allocation: Optional[str]                          # whose figures these are; ``None``: nobody can say
    problems: tuple[str, ...]                          # what admission and every poll refuse
    lifecycle: Optional[Lifecycle] = None              # only from a monitor that knows it
    price: Optional[tuple[str, int]] = None            # (Pod, minor units an hour) where the same answer gives no valid beginning

    def known(self, name: str) -> Optional[int]:
        """The figure, or ``None`` where it is absent or no count. Never zero for something that nobody knows."""
        value = getattr(self.readings, name)
        return value if type(value) is int and value >= 0 and self.allocation else None

    def against(self, terms: Terms = STRICT) -> list[str]:
        """What refuses under ``terms``."""
        silent = ({NO_BILL} if terms.calculated_bill else set()) | ({NO_NOTICES} if terms.without_notices else set())
        return [p for p in self.problems if p not in silent]


def observe(monitor) -> Observation:
    """The readings and the machine they are about. Each source is asked once and by itself: one that fails is absent and blocks
    every execution, but takes no figure of another one with it (TV-1-P2.2, R3).

    The look is bounded: identity, readings, notices, identity. A monitor with ``look`` gives everything about the machine from ONE answer
    of its provider instead (TV-1-P5, PB15): its identity, its figures and what stands against work on it belong together, and nothing
    of the answer is left out (TV-1-P4.1, R1). Refused or not, what the figures are about is known then."""
    problems: list[str] = []

    def ask(source: str, what: str, kind: Optional[type] = None):
        try:
            value = getattr(monitor, source)()
            if kind is not None and not isinstance(value, kind):
                raise TypeError(f"{type(value).__name__} instead of {kind.__name__}")
            return value
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{what} cannot be read: {type(exc).__name__}: {exc}")
            return None

    if hasattr(monitor, "look"):
        one = ask("look", "the monitor", Observation) or Observation(Readings(*[None] * len(Readings._fields)), None, ())
        problems += reading_problems(one.readings, ask("events", "the source of interruption notices"), one.allocation) + list(one.problems)
        return Observation(one.readings, one.allocation, tuple(problems), one.lifecycle, one.price)
    machine = "the identity of the allocation"
    before = ask("allocation", machine)
    r = ask("read", "the monitor", Readings) or Readings(*[None] * len(Readings._fields))
    events, after = ask("events", "the source of interruption notices"), ask("allocation", machine)
    problems += reading_problems(r, events, after)
    if before != after:
        problems.append(f"the allocation changed from {before} to {after} while it was read")
    return Observation(r, (after or None) if before == after else None, tuple(problems))


def missing_safeguards(monitor, *, synthetic: bool, seen: Optional[Observation] = None, terms: Terms = STRICT) -> list[str]:
    """What stands against an execution with this monitor. Under the production identity only :class:`HostMonitor` and the
    reviewed monitor of the provider with its reviewed binding are believed: a class of somebody else could report anything.
    ``seen``: the look that the caller already took."""
    if not synthetic and type(monitor) is not HostMonitor:
        from .provider import reviewed

        if not reviewed(monitor):
            return ["only the reviewed monitor reports resources under the production identity"]
    return (seen or observe(monitor)).against(terms)


StopReason = Literal["owner_stop", "authorization_ended", "resource_ceiling", "execution_time_limit"]


class ExecutionStopped(SafetyGateError):
    """Stopped on purpose. ``failure`` is a class that no automatic retry accepts."""

    def __init__(self, failure: StopReason, message: str):
        super().__init__(message)
        self.failure = failure


class OperationBound(NamedTuple):
    """The most one operation may take. The time is a limit that is enforced, not an estimate of throughput."""

    seconds: int
    storage_bytes: int
    host_memory_bytes: int
    device_memory_bytes: int


SHUTDOWN_MARGIN_SECONDS = 120                          # to publish and settle after the last forward


class OperationGuard:
    """``permitted`` returns why no work may go on (an expired approval, an owner stop). It, the readings and the
    external shutdown are asked at both ends and every ``every_seconds`` in between; the time limit before every forward.
    ``consumed`` compares what the provider reports with the signed limits (TV-1-P2.1, R2); it gets the observation of the
    poll, the seconds that are about to begin and whether the work has ended.
    A guard that stopped once stays stopped, whatever a later reading says."""

    def __init__(self, monitor, bound: OperationBound, permitted: Callable[[], Optional[tuple[StopReason, str]]], *,
                 every_seconds: float = 5.0, margin_seconds: int = SHUTDOWN_MARGIN_SECONDS,
                 consumed: Optional[Callable[[Observation, int, bool], Optional[str]]] = None, terms: Terms = STRICT):
        self.terms = terms
        self.monitor, self.bound, self._permitted, self.every = monitor, bound, permitted, every_seconds
        self._consumed = consumed
        self.margin = max(margin_seconds, SHUTDOWN_MARGIN_SECONDS)
        self.started: Optional[float] = None
        self.stopped: Optional[ExecutionStopped] = None
        self.checked_at: Optional[datetime] = None     # the last poll that found nothing
        self._allocation: Optional[str] = None
        self._asked = 0.0
        self.checks = 0

    def _stop(self, failure: StopReason, message: str) -> None:
        exc = ExecutionStopped(failure, message)
        if self.stopped is None:                       # the first reason stays the reason
            self.stopped = exc
        raise exc

    def _ask(self, outstanding: float, *, ended: bool = False) -> None:
        """``outstanding``: seconds of work that may still follow."""
        self.checks += 1
        now, why = self.monitor.now(), self._permitted()
        if why is not None:
            self._stop(*why)
        b = self.bound
        seen = observe(self.monitor)
        r, allocation = seen.readings, seen.allocation
        # first, so that a known overrun is kept even if another source is gone
        exceeded = None if self._consumed is None else self._consumed(seen, self.bound.seconds if self.started is None else 0, ended)
        gone = seen.against(self.terms)
        if gone:
            self._stop("resource_ceiling", "a required safeguard is gone: " + "; ".join([*gone, *([exceeded] if exceeded else [])]))
        if exceeded is not None:
            self._stop("resource_ceiling", exceeded)
        if self._allocation not in (None, allocation):
            self._stop("resource_ceiling", f"the allocation is now {allocation}, the work began on {self._allocation}")
        self._allocation = allocation
        assert r.seconds_until_shutdown is not None
        if r.seconds_until_shutdown < outstanding + self.margin:
            self._stop("resource_ceiling", f"{r.seconds_until_shutdown} s until the external shutdown, up to {outstanding:.0f} s "
                                           f"of work and {self.margin} s to publish")
        if self.started is None:
            for name, have, need in (("storage", r.storage_free_bytes, b.storage_bytes),
                                     ("host memory", r.host_memory_free_bytes, b.host_memory_bytes),
                                     ("device memory", r.device_memory_free_bytes, b.device_memory_bytes)):
                if have is None or have < need:
                    self._stop("resource_ceiling", f"{name}: {have} bytes free, up to {need} needed")
        self.checked_at = now

    def before(self) -> None:
        """Nothing starts that may not finish."""
        if self.started is not None or self.stopped is not None:
            raise SafetyGateError("a guard watches one operation")
        self._ask(self.bound.seconds)
        self.started = self._asked = self.monitor.clock()

    def during(self, need_seconds: float = 0.0) -> None:
        """Before a forward that takes at most ``need_seconds`` at the approved floor of speed. Usually one comparison of
        host clocks. A forward cannot be interrupted, so it starts only if it fits into what is left."""
        now = self._fits(need_seconds)
        if self.stopped is not None:
            raise self.stopped
        assert self.started is not None
        if now - self._asked >= self.every:
            self._asked = now
            self._ask(self.bound.seconds - (now - self.started))
            self._fits(need_seconds)                   # the poll itself took time (TV-I2.3, R7)

    def _fits(self, need_seconds: float) -> float:
        """The clock, read now. Stops where a forward of ``need_seconds`` may not start any more."""
        assert self.started is not None
        now = self.monitor.clock()
        spent = now - self.started
        if spent >= self.bound.seconds or spent + need_seconds > self.bound.seconds:
            self._stop("execution_time_limit", f"{spent:.1f} s used and up to {need_seconds:.1f} s for the next forward, at most "
                                               f"{self.bound.seconds} were approved for this operation")
        return now

    def complete(self) -> Optional[ExecutionStopped]:
        """Whether the work that just ended counts: the time limit, and every safeguard whatever the last poll said.
        ``None``, or why the operation was stopped. Evidence may be published either way, no forward may follow."""
        if self.stopped is None and self.started is not None:
            try:
                self._ended("the work")
                self._ask(0, ended=True)
                self._ended("the last check")          # its time is charged to the operation like all other (R7)
            except ExecutionStopped:
                pass
        return self.stopped

    def _ended(self, what: str) -> None:
        assert self.started is not None
        spent = self.monitor.clock() - self.started
        if spent > self.bound.seconds:
            self._stop("execution_time_limit", f"{what} ended after {spent:.1f} s, at most {self.bound.seconds} were approved for "
                                               "this operation")

    @property
    def seconds(self) -> int:
        """Whole seconds used, rounded up: a started second is charged."""
        return 0 if self.started is None else int(-(-(self.monitor.clock() - self.started) // 1))
