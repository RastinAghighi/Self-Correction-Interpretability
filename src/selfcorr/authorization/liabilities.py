"""What rented machines and storage cost while nobody was looking (TV-1-P4; PM6-PM9, PM17, ES15).

The records of ``consumption/`` say when a machine began, until when it can have run and what a volume costs. This module derives
from them, and from the time of now, what has to be charged beyond the figures that a provider reported. It is pure: it reads no
clock, asks nobody and writes nothing, so a restart derives the same.

* A machine that is not observed any more counts as running until its end is established: until it was seen or stated to have ended,
  until the same Pod began again, or until its armed shutdown with the guaranteed delay. A supervised shutdown (TV-1-P5) has no guaranteed
  delay and ends nothing by passing. Without any of these it runs until now.
* The disk of a stopped Pod is charged between and after its lives until the Pod is released.
* A persistent volume is charged once, by its own id, from the day it exists, whichever machines used it.
* An hourly price that the provider stated belongs to the life of the Pod about which it was said (TV-1-P5.1). The highest one counts for all of
  that life: when a price changed is not known, and a later lower one is no evidence about earlier hours. It is a price and no bill.
* A Pod without an accelerator that prepares files (TV-1-P6) costs its own stated price, from its beginning, and uses no GPU seconds. That is
  said once, with the first record about the Pod, holds for all its lives, and no execution begins on such a Pod.

These are bounds, not observations. Evidence of an end replaces a bound; it never takes back what a provider reported."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Mapping, NamedTuple, Optional, Sequence

from ..errors import SchemaError

VOLUME, STOPPED = "volume:", "#stopped"
UNCONFIRMED = "the confirmation that the bill is final"
MONTH_SECONDS = 28 * 86_400                            # the shortest month, so a monthly price is never spread too thin
MACHINE_FIELDS = {"scope", "started_at", "bounded_until", "ended_at", "released_at", "stopped_minor_units_per_hour"}
# since TV-1-P5.1; a record without them observed no price. The last two only where a minimum or an increment is billed: its longest extra time
PRICE_FIELDS = {"observed_minor_units_per_hour", "beside_minor_units_per_hour", "extra_seconds", "quoted_minor_units_per_hour"}
NO_ACCELERATOR = "without_accelerator"                 # since TV-1-P6; only ever ``True``, and then the record states a price
NOT_ACCELERATED = "this Pod is recorded as a machine without an accelerator; nothing is executed on it"
VOLUME_FIELDS = {"since", "minor_units_per_month", "released_at"}      # and "used_by" since TV-1-P5
SHARED = "shared"


def _up(a: int, b: int) -> int:
    return -(-a // b)


def _time(x: Any) -> Optional[datetime]:
    if x is None:
        return None
    t = datetime.fromisoformat(x)
    if t.tzinfo is None:
        raise SchemaError("a time without its zone")
    return t


def whole_seconds(a: datetime, b: datetime) -> int:
    """From ``a`` to ``b``; a started second counts."""
    return max(_up(int((b - a) / timedelta(microseconds=1)), 1_000_000), 0)


class Machine(NamedTuple):
    """One life of one Pod. ``scope`` is what the provider bills: the Pod through all its lives."""

    scope: str
    started_at: datetime
    bounded_until: Optional[datetime]                  # the armed shutdown with its guaranteed delay; ``None``: nothing bounds it
    ended_at: Optional[datetime]
    released_at: Optional[datetime]
    stopped_rate: Optional[int]
    fixed: Optional[int]
    observed_seconds: int
    observed_bill: Optional[int]
    observed_rate: Optional[int] = None                # the highest hourly price that the provider stated about this life
    beside: int = 0                                    # what its quotation bills for an hour beside that price
    extra: int = 0                                     # seconds of a minimum or a started increment, whose quoted price lies in ``fixed``
    quoted: int = 0


class Volume(NamedTuple):
    since: datetime
    per_month: int
    released_at: Optional[datetime]
    observed_bill: Optional[int]
    used_by: Optional[str] = None                      # SHARED or one phase; ``None``: nobody said it. What was stated first stands


def _least(*x: Optional[datetime]) -> Optional[datetime]:
    return min((t for t in x if t is not None), default=None)


def _most(*x: Optional[int]) -> Optional[int]:
    return max((v for v in x if v is not None), default=None)


class Liabilities:
    """Everything that the records say about machines with a known beginning and about volumes. Records of earlier formats
    hold neither and mean what they meant."""

    def __init__(self, records: Sequence[Mapping[str, Any]] = ()):
        self.machines: dict[str, Machine] = {}
        self.volumes: dict[str, Volume] = {}
        self.final: dict[str, str] = {}                # scope or volume -> what the researcher relied on for its final bill
        self.prices: dict[str, int] = {}              # Pod -> the highest price that an answer without a beginning stated about it
        self.unaccelerated: set[str] = set()          # Pods that prepare files and have no accelerator
        self._plain: set[str] = set()                  # Pods that a record charged, timed or priced before anybody said what they are
        self._billed: set[str] = set()                 # scopes with a bill that was seen since their last life began
        bills: dict[str, int] = {}                     # the highest so far of each scope
        for d in records:
            key, m, v = d["allocation_id"], d.get("machine"), d.get("volume")
            try:
                if m is not None:
                    self._machine(key, d, m)
                if v is not None:
                    self._volume(key, d, v)
                if d.get("price") is not None:
                    self._price(d["price"])
                scope, bill = self.scope(key), d["billed_minor_units"]
                if bill is not None:
                    self._billed.add(scope)
                    if bill > bills.get(scope, -1):    # more than what was called final: the account is open again (TV-1-P4.1, D3)
                        bills[scope] = bill
                        self.final.pop(scope, None)
                if d.get("final_reference"):
                    self.final[scope] = str(d["final_reference"])
                if v is None and not self.without_accelerator(key):
                    self._plain |= {scope, key.split("@")[0], *([d["price"]["scope"]] if d.get("price") is not None else ())}
            except (KeyError, TypeError, ValueError) as exc:
                raise SchemaError(f"{key}: a malformed record of a machine or a volume ({type(exc).__name__})") from None

    def _machine(self, key: str, d: Mapping[str, Any], m: Mapping[str, Any]) -> None:
        if set(m) - PRICE_FIELDS - {NO_ACCELERATOR} != MACHINE_FIELDS or not isinstance(m["scope"], str) or not m["scope"] or any(
                k in m and (type(m[k]) is not int or m[k] < 0) for k in PRICE_FIELDS):
            raise ValueError("fields")
        if NO_ACCELERATOR in m:
            if m[NO_ACCELERATOR] is not True or not m.get("observed_minor_units_per_hour"):
                raise ValueError("fields")
            if m["scope"] not in self.unaccelerated and (self.lives(m["scope"]) or {m["scope"], key, key.split("@")[0]} & self._plain):       # what counted as a GPU never becomes something cheaper
                raise ValueError("other hardware")
            self.unaccelerated.add(m["scope"])
        old, start = self.machines.get(key), _time(m["started_at"])
        if start is None or (old is not None and (old.started_at, old.scope) != (start, m["scope"])):
            raise ValueError("another beginning")
        if old is None:                                # another life: what was final is not, and an old bill does not cover it
            self.final.pop(m["scope"], None)
            self._billed.discard(m["scope"])
        seen = max(old.observed_seconds if old else 0, d["allocated_seconds"] or 0)
        if old is not None and old.ended_at is not None and start + timedelta(seconds=seen) > old.ended_at + timedelta(seconds=1):
            self.final.pop(m["scope"], None)           # it was seen running after the end that the final account rested on

        def believed(*ends: Optional[datetime]) -> Optional[datetime]:       # an end before a time at which it was seen running is refuted
            return _least(*(t for t in ends if t is not None and t + timedelta(seconds=1) >= start + timedelta(seconds=seen)))

        self.machines[key] = Machine(
            m["scope"], start, _time(m["bounded_until"]),                                            # the latest: a removed shutdown bounds nothing
            believed(old and old.ended_at, _time(m["ended_at"])), believed(old and old.released_at, _time(m["released_at"])),
            _most(old and old.stopped_rate, m["stopped_minor_units_per_hour"]), _most(old and old.fixed, d["fixed_minor_units"]),
            seen, _most(old and old.observed_bill, d["billed_minor_units"]),
            _most(old and old.observed_rate, m.get("observed_minor_units_per_hour")), max(old.beside if old else 0, m.get("beside_minor_units_per_hour", 0)),
            max(old.extra if old else 0, m.get("extra_seconds", 0)), max(old.quoted if old else 0, m.get("quoted_minor_units_per_hour", 0)))

    def _price(self, p: Mapping[str, Any]) -> None:
        """An answer that named the Pod and its price, and no valid beginning: of which life it speaks is unknown, so it counts for every one."""
        if set(p) != {"scope", "observed_minor_units_per_hour"} or not isinstance(p["scope"], str) or not p["scope"] or type(
                p["observed_minor_units_per_hour"]) is not int or p["observed_minor_units_per_hour"] < 0:
            raise ValueError("fields")
        self.prices[p["scope"]] = max(p["observed_minor_units_per_hour"], self.prices.get(p["scope"], 0))

    def _volume(self, key: str, d: Mapping[str, Any], v: Mapping[str, Any]) -> None:
        if set(v) - {"used_by"} != VOLUME_FIELDS or not isinstance(v.get("used_by"), (str, type(None))) or not key.startswith(VOLUME) or type(v["minor_units_per_month"]) is not int or v["minor_units_per_month"] < 0:
            raise ValueError("fields")
        old, since = self.volumes.get(key), _time(v["since"])
        if since is None:
            raise ValueError("no beginning")
        self.volumes[key] = Volume(min(since, old.since) if old else since, max(v["minor_units_per_month"], old.per_month if old else 0),
                                   _time(v["released_at"]), _most(old and old.observed_bill, d["billed_minor_units"]),
                                   old.used_by if old and old.used_by else v.get("used_by"))

    # -- derived
    def scope(self, allocation: str) -> str:
        m = self.machines.get(allocation)
        return allocation if m is None else m.scope

    def without_accelerator(self, allocation: Optional[str]) -> bool:
        """Whether this life, or the Pod that its id names, was recorded as a machine that cannot execute anything here."""
        return allocation is not None and bool({self.scope(allocation), allocation.split("@")[0]} & self.unaccelerated)

    def observed_rate(self, allocation: str) -> Optional[int]:
        """The highest price of an hour that anybody can defend for this machine from what the provider said, or ``None``: it said nothing.
        A life without a price of its own gets the highest one that was stated about another life of the same Pod."""
        m = self.machines.get(allocation)
        if m is None:
            return self.prices.get(allocation.split("@")[0])
        own = _most(m.observed_rate, self.prices.get(m.scope))
        if own is None:
            own = _most(*(self.machines[k].observed_rate for k in self.lives(m.scope)))
        return None if own is None else own + m.beside

    def fixed(self, allocation: str, rate: Optional[int]) -> Optional[int]:
        """The charges beside the hours; the time of a minimum or an increment has the price of an hour that was observed, not the quoted one."""
        m = self.machines.get(allocation)
        return None if m is None or m.fixed is None else m.fixed + _up(m.extra * max(rate or 0, m.quoted), 3600) - _up(m.extra * m.quoted, 3600)

    def seen_without_a_statement(self, pod: str) -> bool:
        """Whether a record already charged, timed or priced this Pod as a machine like any other. It then stays one."""
        return bool(self.lives(pod)) or pod in self._plain

    def lives(self, scope: str) -> list[str]:
        return sorted((k for k, m in self.machines.items() if m.scope == scope), key=lambda k: self.machines[k].started_at)

    def released(self, scope: str) -> Optional[datetime]:
        """When the Pod was given up for good. A release before a later life, or before a time at which it was seen, is refuted."""
        mine = [self.machines[k] for k in self.lives(scope)]
        seen = max(m.started_at + timedelta(seconds=m.observed_seconds) for m in mine)
        return _least(*(m.released_at for m in mine if m.released_at is not None and m.released_at + timedelta(seconds=1) >= seen))

    def end(self, allocation: str, now: datetime) -> datetime:
        """The latest time until which this machine can have run, as far as anybody can say now. Never before what was observed."""
        m, mine = self.machines[allocation], self.lives(self.machines[allocation].scope)
        after = mine[mine.index(allocation) + 1:]
        known = _least(m.ended_at, self.released(m.scope), m.bounded_until, now, *(self.machines[k].started_at for k in after[:1]))
        assert known is not None
        return max(known, m.started_at + timedelta(seconds=m.observed_seconds))

    def seconds(self, allocation: str, now: datetime) -> int:
        """Of a machine that nobody observes now. An unknown machine adds nothing here."""
        m = self.machines.get(allocation)
        return 0 if m is None else whole_seconds(m.started_at, self.end(allocation, now))

    def storage(self, now: datetime, current: Optional[str] = None) -> dict[str, tuple[str, int]]:
        """name -> (what bills it, minor units): volumes, and disks of Pods while they are stopped. ``current`` runs now."""
        out = {}
        for k, v in self.volumes.items():
            hours = _up(whole_seconds(v.since, _least(v.released_at, now) or now), 3600)             # a started hour counts
            out[k] = (k, _up(hours * 3600 * v.per_month, MONTH_SECONDS))
        for scope in sorted({m.scope for m in self.machines.values()}):
            rate, idle = self._stopped(scope, now, current)
            if rate and idle:
                out[scope + STOPPED] = (scope, _up(idle * rate, 3600))
        return out

    def _stopped(self, scope: str, now: datetime, current: Optional[str]) -> tuple[Optional[int], int]:
        """(price of an hour of the stopped machine's disk, seconds for which it was stopped)."""
        mine, idle = self.lives(scope), 0
        for k, following in zip(mine, [*mine[1:], None]):
            if following is not None or k != current:
                until = self.machines[following].started_at if following else _least(self.released(scope), now)
                idle += whole_seconds(self.end(k, now), until or now)
        return _most(*(self.machines[k].stopped_rate for k in mine)), idle

    def unpriced(self, now: datetime, current: Optional[str] = None) -> list[str]:
        """Pods whose disk costs something that nobody stated. Unknown is not zero, so no work follows before it is."""
        return [f"what the disk of the stopped {s} costs is unknown; reconcile it with its hourly price" for s in sorted(
            {m.scope for m in self.machines.values()}) if (x := self._stopped(s, now, current))[0] is None and x[1]]

    def unreleased(self, scope: str) -> list[str]:
        """What is not known about the end of its cost. A missing bill is another question."""
        return [x for x in self.outstanding(scope) if x not in ("a bill", UNCONFIRMED)]

    def outstanding(self, scope: str) -> list[str]:
        """What a final account of this Pod or volume still lacks. A bill that arrived is not final by arriving: how late a provider
        completes one is not established, so a person says so and names what was relied on."""
        if scope in self.volumes:
            v = self.volumes[scope]
            out = [x for x, no in (("its release", v.released_at is None), ("a bill", v.observed_bill is None)) if no]
        else:
            mine = [self.machines[k] for k in self.lives(scope)]
            idle = any(m.stopped_rate is None or m.stopped_rate > 0 for m in mine)
            out = [x for x, no in (
                ("the end of its last life", mine[-1].ended_at is None and self.released(scope) is None),
                ("the release of its disk", idle and self.released(scope) is None),
                ("a bill", scope not in self._billed)) if no]
        return out + ([] if scope in self.final else [UNCONFIRMED])
