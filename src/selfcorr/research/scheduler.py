"""Bounded cooperative scheduling for one local authority (M6-D9; D-254, D-261).

Three things stay distinct: physical GPU execution batches (the generation executor's batch size), scientific
collection rounds (:mod:`selfcorr.research.rounds`) and annotation / processing batches (this module). Scientific
order never depends on physical completion order: items are admitted in their predetermined order and results are
*delivered* in that order through a reorder buffer bounded by ``max_in_flight``.

* ``sequential`` - the reference: one item at a time in order;
* ``threaded`` - bounded asynchronous execution: at most ``max_in_flight`` items are admitted (submitted) at once,
  the input iterator is consumed lazily (no unbounded queue, no unbounded futures), and admission first asks the
  caller's ``reserve`` hook for resources (disk, annotation backlog, storage backlog); a refused reservation PAUSES
  admission safely - nothing is dropped, shortened or silently skipped, and the unadmitted remainder is reported.

A worker exception is recorded for its item (never retried here, never converted into a scientific outcome). The
single writer is the calling thread: ``on_result`` runs only in the caller's thread, in scientific order. No
distributed or multi-host execution is implemented.
"""

from __future__ import annotations

import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Literal, Optional

from ..errors import ConfigError


@dataclass
class ItemOutcome:
    index: int
    key: str
    status: Literal["done", "error"]
    value: Any = None
    error: Optional[str] = None
    seconds: float = 0.0


@dataclass
class SchedulerReport:
    mode: str
    max_in_flight: int
    admitted: int = 0
    delivered: int = 0
    errors: list[str] = field(default_factory=list)
    paused: Optional[str] = None                     # reason admission stopped before the input was exhausted
    unadmitted_next_key: Optional[str] = None        # first item not admitted (resume point)
    peak_in_flight: int = 0
    peak_reorder_buffer: int = 0
    elapsed_seconds: float = 0.0

    @property
    def exhausted(self) -> bool:
        return self.paused is None


Reserve = Callable[[str], Optional[str]]             # returns None (granted) or a refusal reason
Release = Callable[[str], None]


class BoundedScheduler:
    def __init__(self, *, mode: Literal["sequential", "threaded"] = "sequential", max_in_flight: int = 1,
                 reserve: Optional[Reserve] = None, release: Optional[Release] = None):
        if mode not in ("sequential", "threaded"):
            raise ConfigError(f"unknown scheduling mode {mode!r}")
        if not isinstance(max_in_flight, int) or max_in_flight < 1:
            raise ConfigError("max_in_flight is a positive bound (no unbounded admission)")
        if mode == "sequential" and max_in_flight != 1:
            raise ConfigError("the sequential reference admits exactly one item at a time")
        self.mode, self.max_in_flight = mode, max_in_flight
        self.reserve, self.release = reserve, release

    def run(self, items: Iterable[tuple[str, Any]], work: Callable[[Any], Any],
            on_result: Callable[[ItemOutcome], None], *, should_pause: Optional[Callable[[], Optional[str]]] = None
            ) -> SchedulerReport:
        """``items`` yields (key, payload) in scientific order; ``work(payload)`` may run in a worker thread."""
        rep = SchedulerReport(self.mode, self.max_in_flight)
        t0 = time.perf_counter()
        it: Iterator = iter(enumerate(items))
        if self.mode == "sequential":
            self._sequential(it, work, on_result, should_pause, rep)
        else:
            self._threaded(it, work, on_result, should_pause, rep)
        rep.elapsed_seconds = time.perf_counter() - t0
        return rep

    def _admit(self, key: str, should_pause, rep: SchedulerReport) -> bool:
        reason = should_pause() if should_pause else None
        if reason is None and self.reserve is not None:
            reason = self.reserve(key)
        if reason is not None:
            rep.paused, rep.unadmitted_next_key = reason, key
            return False
        rep.admitted += 1
        return True

    def _finish(self, out: ItemOutcome, on_result, rep: SchedulerReport) -> None:
        try:
            on_result(out)
        finally:
            if self.release is not None:
                self.release(out.key)
        rep.delivered += 1
        if out.status == "error":
            rep.errors.append(f"{out.key}: {out.error}")

    @staticmethod
    def _call(work, i: int, key: str, payload) -> ItemOutcome:
        t = time.perf_counter()
        try:
            return ItemOutcome(i, key, "done", work(payload), seconds=time.perf_counter() - t)
        except Exception as exc:  # noqa: BLE001 - recorded per item, never retried here
            return ItemOutcome(i, key, "error", error=f"{type(exc).__name__}: {exc}"[:1000],
                               seconds=time.perf_counter() - t)

    def _sequential(self, it, work, on_result, should_pause, rep) -> None:
        for i, (key, payload) in it:
            if not self._admit(key, should_pause, rep):
                return
            rep.peak_in_flight = 1
            self._finish(self._call(work, i, key, payload), on_result, rep)

    def _threaded(self, it, work, on_result, should_pause, rep) -> None:
        pending: dict[Future, int] = {}
        ready: dict[int, ItemOutcome] = {}
        next_deliver = 0
        exhausted = False
        with ThreadPoolExecutor(max_workers=self.max_in_flight) as pool:
            while True:
                # admit up to the bound (in-flight + undelivered results never exceed max_in_flight)
                while not exhausted and rep.paused is None and len(pending) + len(ready) < self.max_in_flight:
                    try:
                        i, (key, payload) = next(it)
                    except StopIteration:
                        exhausted = True
                        break
                    if not self._admit(key, should_pause, rep):
                        break
                    pending[pool.submit(self._call, work, i, key, payload)] = i
                    rep.peak_in_flight = max(rep.peak_in_flight, len(pending))
                if not pending and not ready:
                    return
                if pending:
                    done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
                    for f in done:
                        out = f.result()
                        ready[pending.pop(f)] = out
                rep.peak_reorder_buffer = max(rep.peak_reorder_buffer, len(ready))
                while next_deliver in ready:           # deliver in scientific order only
                    self._finish(ready.pop(next_deliver), on_result, rep)
                    next_deliver += 1
                if (exhausted or rep.paused is not None) and not pending:
                    while next_deliver in ready:
                        self._finish(ready.pop(next_deliver), on_result, rep)
                        next_deliver += 1
                    if not ready:
                        return


@dataclass
class ResourceLedger:
    """Explicit reservations before admitting work (M6-D9). Each resource has a bound; a reservation that would
    exceed any bound is refused with a reason (the caller pauses). In-flight commitments are visible.

    M6.1 (D-268): ``used`` is OUTSTANDING (transient) use - reservations of admitted, unfinished work; ``committed``
    is PERSISTENT use that outlives the work (e.g. stored activation bytes). :meth:`commit` converts a reservation
    into persistent use of its actual size; :meth:`release` frees only what was never persisted. The bound applies to
    committed + outstanding, and committed use can be restored from durable state (``committed=``)."""

    bounds: dict[str, int]
    per_item: dict[str, int]
    used: dict[str, int] = field(default_factory=dict)
    held: dict[str, dict[str, int]] = field(default_factory=dict)
    peak: dict[str, int] = field(default_factory=dict)
    committed: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        for k, v in {**self.bounds, **self.per_item}.items():
            if not isinstance(v, int) or v < 0:
                raise ConfigError(f"resource {k}: bounds and per-item costs are non-negative integers")
        missing = set(self.per_item) - set(self.bounds)
        if missing:
            raise ConfigError(f"per-item costs for unbounded resources {sorted(missing)}")
        for k, v in self.committed.items():
            if k not in self.bounds or not isinstance(v, int) or v < 0:
                raise ConfigError(f"resource {k}: committed use is a non-negative integer of a bounded resource")

    def _total(self, r: str) -> int:
        return self.committed.get(r, 0) + self.used.get(r, 0)

    def reserve(self, key: str) -> Optional[str]:
        if key in self.held:
            return f"{key}: already holds a reservation"
        for r, cost in self.per_item.items():
            if self._total(r) + cost > self.bounds[r]:
                return (f"resource_exhausted:{r} (committed {self.committed.get(r, 0)} + outstanding "
                        f"{self.used.get(r, 0)} + {cost} > bound {self.bounds[r]}); admission paused, nothing dropped")
        for r, cost in self.per_item.items():
            self.used[r] = self.used.get(r, 0) + cost
            self.peak[r] = max(self.peak.get(r, 0), self._total(r))
        self.held[key] = dict(self.per_item)
        return None

    def can_reserve(self) -> bool:
        return all(self._total(r) + c <= self.bounds[r] for r, c in self.per_item.items())

    def commit(self, key: str, actual: dict[str, int]) -> None:
        """The work of ``key`` persisted ``actual`` units: its reservation becomes persistent use of that size
        (which may exceed the estimate - it is recorded, never hidden)."""
        if key not in self.held:
            raise ConfigError(f"{key}: commit without an outstanding reservation")
        for r, v in actual.items():
            if r not in self.bounds or not isinstance(v, int) or v < 0:
                raise ConfigError(f"{key}: committed {r} must be a non-negative integer of a bounded resource")
        for r, cost in self.held.pop(key).items():
            self.used[r] -= cost
        for r, v in actual.items():
            self.committed[r] = self.committed.get(r, 0) + v
            self.peak[r] = max(self.peak.get(r, 0), self._total(r))

    def release(self, key: str) -> None:
        """Free an outstanding reservation whose work persisted nothing (failed, abandoned). Committed use is never
        released here."""
        for r, cost in self.held.pop(key, {}).items():
            self.used[r] -= cost

    def commitments(self) -> dict:
        return {"in_use": dict(self.used), "outstanding": dict(self.used), "committed": dict(self.committed),
                "bounds": dict(self.bounds), "holders": sorted(self.held), "peak": dict(self.peak)}
