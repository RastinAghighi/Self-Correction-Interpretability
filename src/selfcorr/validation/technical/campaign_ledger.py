"""The durable accounting of one technical campaign (TV-I2.2; RCX1-RCX24, RT1-RT10; corrected in TV-I2.2.1, R2-R6).

:class:`~selfcorr.authorization.ledger.ExecutionLedger` accounts for ONE owner-signed execution. A campaign has several:
each stage needs its own signature, and none of them may forget what the others used. :class:`CampaignLedger` is that
ledger with a campaign around it, below the trusted accounting location that no caller chooses:

* ``campaign-<id>/campaign.json``       - the configuration, once and for all;
* ``campaign-<id>/member-NNNNNN.json``  - every signed plan that took part, in order;
* ``campaign-<id>/event-NNNNNN.json``   - every reservation and settlement of every member, with its digest;
* ``campaign-<id>/observation-*.json``  - interruptions as this ledger found them, each once;
* ``campaign-<id>/reference-*.json``    - finished reference forwards that may be reused, each by its identity;
* ``technical/<execution>/commit-NNNNNN.json`` - what the session that executed reservation NNNNNN produced;
* ``campaign-<id>/owner-stop``          - while it exists, nothing starts.

The history is read from there and from the member ledgers, compared, and replayed by the rules of :mod:`.budget`. No
argument supplies or shortens it. One physical operation (a batch, or the references of one sequence) is one
reservation with a separate state for each of its logical units, so a partly failed batch gives nothing back to the rows
that finished.

**What an execution produced (TV-I2.2.1).** Results and tensors lie outside this location and can be replaced there. They
count only through a record in here that the executing session wrote before it published them: a commitment names the
exact bytes of one result, its payloads, the outcome and use of every unit and the facts of every generated sequence; a
reference completion names one forward, its unit and the digest of its tensors. No other session can write either, and
finding a file never creates one. Settlements of TV-I2.2 have no commitment. They keep their charge and stay readable,
but they establish nothing further.

Deleting the whole accounting location destroys the evidence of use; that is the owner's directory, and its protection
is the assumption this rests on."""

from __future__ import annotations

import hashlib
import json
import re
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Mapping, NamedTuple, Optional, Sequence

from ...authorization.ledger import ExecutionLedger, LedgerRefused, _os_lock
from ...authorization.verify import AuthorizationRefused
from ...contracts.execution_plan import LIMIT_DIMENSIONS, SignedApproval
from ...errors import SchemaError
from ...storage.ids import canonical_json, content_digest
from .budget import (TRANSIENT_FAILURES, ZERO, Amounts, PhaseLimit, UnitAttempt, attempt_id, attempt_problems, balances,
                     history_problems, shortfalls, total)
from .campaign import CampaignConfiguration
from .monitor import InfrastructureEvent, missing_safeguards, session_name
from .reference import REFERENCE_ORIGIN, STORAGE_EVENTS, ReferenceIdentity, ReferenceWork
from .work import LogicalUnit, PlannedWork, RealizedSequence, distinct_questions

CAMPAIGN_ID = re.compile(r"^tvc-[a-z0-9][a-z0-9-]{2,40}$")
NONE = ReferenceWork(0, 0)


class CampaignRefused(LedgerRefused):
    """The campaign is inconsistent, or the work is not admitted."""


class UnitRequest(NamedTuple):
    """One unit of an operation with its conservative bound. Counts of questions and attempts are derived."""

    unit: LogicalUnit
    bound: Amounts
    references: ReferenceWork = NONE


class UnitResult(NamedTuple):
    """``consumed`` parts that nobody established stay ``None`` and keep their reservation."""

    state: Literal["completed", "failed"]
    consumed: Amounts
    references: ReferenceWork = NONE
    failure: Optional[str] = None
    failure_evidence_sha256: Optional[str] = None


class Operation(NamedTuple):
    key: str
    attempts: tuple[UnitAttempt, ...]
    references: tuple[ReferenceWork, ...]


def _sha(record: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(record).encode("utf-8")).hexdigest()


COMMITMENT, REFERENCE, OBSERVATION = "tv-commitment/1", "tv-reference/1", "tv-observation/2"
LATEST = "9999-12-31T23:59:59.999999+00:00"            # as long as a time of the monitor gets
FACTS = {"attempt_id", "case_id", "run_index", "sequence_index", "sequence_id", "prompt_tokens", "prompt_sha256",
         "emitted_tokens", "emitted_sha256", "processed", "logical_sha256", "cap", "standard_boundary", "termination", "capture_id",
         "boundaries", "events"}


def record_bytes(record: Mapping[str, Any]) -> int:
    """Exactly what :func:`~selfcorr.generation.natural.create_exclusive` writes for it."""
    from ...generation.natural import _bytes

    return len(_bytes(record))


def settlement_of(op: Operation, results: Sequence[UnitResult]) -> list[dict[str, Any]]:
    """The outcome of every unit as a result and its commitment state it."""
    return [{"attempt_id": a.attempt_id, "state": r.state, "failure": r.failure, "consumed": r.consumed.model_dump(mode="json"),
             "references": list(r.references)} for a, r in zip(op.attempts, results, strict=True)]


def results_of(settlement: Sequence[Mapping[str, Any]], sha256: str) -> list[UnitResult]:
    return [UnitResult(x["state"], Amounts.model_validate(x["consumed"]), ReferenceWork(*x["references"]), x["failure"],
                       sha256 if x["failure"] else None) for x in settlement]


def cause_of(observation: Mapping[str, Any]) -> str:
    """The failure class that the recorded facts of an interruption support. A notice counts only if it names the
    allocation and the session of the operation and falls into the time in which the operation can have run and is not
    known to have gone on. Notices that contradict each other establish nothing."""
    if observation["owner_stop"]:
        return "owner_stop"
    after, until = map(datetime.fromisoformat, observation["interval"])
    notices = [InfrastructureEvent.model_validate(n) for n in observation["notices"]]
    session = session_name(observation["execution_id"], observation["reserved_in_session"])
    if observation["uncommitted_result"]:              # it had an outcome, and nobody can say which
        return "runtime_exception"
    worked = datetime.fromisoformat(observation["progressed_at"])
    fit = [n for n in notices if observation["allocation_id"] and n.allocation_id == observation["allocation_id"] and
           session in n.affected and after < n.at <= until and worked <= n.at]
    if len({n.kind for n in fit}) != 1 or any(n.event_id == m.event_id and n != m for n in fit for m in notices):
        return "runtime_exception"
    return fit[0].kind


class CampaignLedger(ExecutionLedger):
    """``authority`` is a :class:`~selfcorr.generation.authority.TechnicalAuthority`; its signed plan names the campaign,
    the configuration and the technical plan in ``policies``."""

    production_purpose = "technical_validation"

    def __init__(self, authority, configuration: CampaignConfiguration, work: PlannedWork, *, monitor,
                 phases: Sequence[PhaseLimit] = (), fault: Optional[Callable[[str], None]] = None,
                 accounting_only: bool = False):
        from ...generation.authority import TechnicalAuthority

        if type(authority) is not TechnicalAuthority:
            raise AuthorizationRefused(["a campaign needs its technical authority"])
        accounting_only = accounting_only or authority.accounting_only
        self.authority, self.monitor, self.work = authority, monitor, work
        self.configuration = CampaignConfiguration.model_validate(configuration.model_dump(mode="json"))
        self.phases = tuple(PhaseLimit.model_validate(p.model_dump(mode="json")) for p in phases)
        trust = authority.trust()
        super().__init__(trust.accounting_root / "technical" / authority.approval.plan.execution_id, authority.approval,
                         trust, authority.context, clock=authority.now, fault=fault, accounting_only=accounting_only)
        want = {"campaign_configuration_sha256": self.configuration.sha256,
                "technical_plan_sha256": self.configuration.plan_sha256}
        problems = [f"the signed plan names another {k}" for k, v in want.items() if self.plan.policies.get(k) != v]
        self.campaign_id = self.plan.policies.get("campaign_id", "")
        if not CAMPAIGN_ID.fullmatch(self.campaign_id):
            problems.append("the signed plan names no campaign")
        named = {self.configuration.plan_sha256, self.configuration.supplement_sha256,
                 self.configuration.calibration_sha256} - {None}
        if work.checkpoint_seed is None:
            problems.append("the work does not state the frozen checkpoint seed")
        if work.sources != named:
            problems.append("the work is not that of the campaign configuration")
        if problems:
            raise AuthorizationRefused(problems)
        self._events: list[dict] = []
        self._units: dict[str, dict[int, UnitAttempt]] = {}
        self._refs: dict[str, ReferenceWork] = {}      # attempt id -> charged reference work
        self._realized: list[RealizedSequence] = []
        self._unverified: list[RealizedSequence] = []  # of records before TV-I2.2.1: history, never evidence
        self._results: dict[str, tuple[str, str]] = {}  # committed AND settled result -> (execution, operation)
        self._commits: dict[tuple[str, str], dict] = {}
        self._legacy: set[tuple[str, str]] = set()     # settled with a result before commitments existed
        self.recorded_bytes = 0                        # what this object wrote here
        self._overhead = ZERO
        self._cache: dict[tuple[str, int, int], dict] = {}

    # -- places
    @property
    def campaign_root(self) -> Path:
        return self.trust.accounting_root / f"campaign-{self.campaign_id}"

    def _campaign_lock(self):
        return _os_lock(self.campaign_root / "campaign.lock", wait_seconds=30.0,
                        busy="the accounting of this campaign is in use by another execution")

    @property
    def session(self) -> Optional[int]:
        return self._session

    def _put(self, path: Path, content: dict) -> None:
        from ...generation.natural import create_exclusive

        if create_exclusive(path, content):
            self.recorded_bytes += record_bytes(content)

    def _publish(self, name: str, payload: dict) -> None:
        self._put(self.root / name, payload)

    def _hit(self, name: str) -> None:
        if self._fault:
            self._fault(name)

    @contextmanager
    def _changing(self) -> Iterator[None]:
        with super()._changing(), self._campaign_lock():
            yield

    def _read(self, p: Path) -> dict:
        """Records never change, so an unchanged file is parsed once per session."""
        try:
            s = p.stat()
        except OSError:
            raise LedgerRefused(f"{p.name}: unreadable accounting record; owner review required") from None
        key = (str(p), s.st_mtime_ns, s.st_size)
        if key not in self._cache:
            self._cache[key] = super()._read(p)
        return self._cache[key]

    def stop_reason(self) -> Optional[tuple[Any, str]]:
        """For the guard of a running operation."""
        if (self.campaign_root / "owner-stop").exists():
            return "owner_stop", "the owner stopped the campaign"
        why = self.authorization_problems()
        return ("authorization_ended", "; ".join(why)) if why else None

    # -- opening
    def open(self, *, take_over: Optional[str] = None) -> "CampaignLedger":
        if self._session is not None:
            raise LedgerRefused("this ledger is already open")
        self._verify()
        self.campaign_root.mkdir(parents=True, exist_ok=True)
        with self._campaign_lock():
            self._found_campaign()
        super().open(take_over=take_over)
        try:
            with self._campaign_lock():
                self._join()
                self._repair()
                self._replay()
        except BaseException:
            super().close()
            raise
        return self

    def _found_campaign(self) -> None:
        home, content = self.campaign_root / "campaign.json", {
            "campaign_id": self.campaign_id, "configuration": self.configuration.model_dump(mode="json"),
            "configuration_sha256": self.configuration.sha256,
            "phases": [p.model_dump(mode="json") for p in self.phases]}
        members = {self._plain(p).get("execution_id") for p in self.trust.accounting_root.glob("campaign-*/member-*.json")}
        orphans = sorted({p.parent.name for p in (self.trust.accounting_root / "technical").glob("*/reserve-*.json")} - members)
        if orphans:                                    # use that no campaign counts, whichever execution opens now
            raise CampaignRefused(f"technical executions without a campaign: {orphans[:3]}; cumulative use cannot be "
                                  "established")
        if home.exists():
            if self._plain(home) != content:
                raise CampaignRefused(f"campaign {self.campaign_id} is registered with another configuration; changed "
                                      "plans or limits never continue it (RT10)")
            return
        for other in sorted(self.trust.accounting_root.glob("campaign-*/campaign.json")):
            found = self._plain(other)
            if found.get("configuration", {}).get("plan_sha256") == self.configuration.plan_sha256:
                raise CampaignRefused(f"the technical plan already belongs to campaign {found.get('campaign_id')}; "
                                      "another name gives no new budget")
        if any(self.campaign_root.glob("event-*.json")) or any(self.campaign_root.glob("member-*.json")):
            raise CampaignRefused("campaign records without their configuration; owner review required")
        self._put(home, content)

    @staticmethod
    def _plain(p: Path) -> dict:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise CampaignRefused(f"{p.name}: unreadable campaign record; owner review required") from None
        if not isinstance(data, dict):
            raise CampaignRefused(f"{p.name}: malformed campaign record; owner review required")
        return data

    def _series(self, kind: str) -> list[dict]:
        out = []
        for n, p in enumerate(sorted(self.campaign_root.glob(f"{kind}-*.json"))):
            d = self._plain(p)
            if p.name != f"{kind}-{n:06d}.json" or d.get("number") != n:
                raise CampaignRefused(f"a campaign {kind} is missing or misplaced at {p.name}; cumulative use cannot be "
                                      "established")
            out.append(d)
        return out

    def _members(self) -> dict[str, dict]:
        out = {}
        for d in self._series("member"):
            plan = SignedApproval.model_validate(d["approval"]).plan
            if plan.execution_id in out:
                raise CampaignRefused("one execution joined the campaign twice; owner review required")
            out[plan.execution_id] = d
        return out

    def _join(self) -> None:
        members, mine = self._members(), self.plan.execution_id
        if mine in members:
            if members[mine]["plan_id"] != self.plan.plan_id:
                raise CampaignRefused("this execution joined the campaign under another plan")
            return
        if self._load()[0]:
            raise CampaignRefused("an execution with earlier use never joined the campaign; owner review required")
        n = len(members)
        self._put(self.campaign_root / f"member-{n:06d}.json", {
            "number": n, "execution_id": mine, "plan_id": self.plan.plan_id,
            "approval": self.approval.model_dump(mode="json")})

    def _records_of(self, execution_id: str) -> dict[tuple[str, int], dict]:
        """Reservations and settlements of one member, read from its own directory."""
        root = self.trust.accounting_root / "technical" / execution_id
        out = {}
        for kind in ("reserve", "settle"):
            for p in sorted(root.glob(f"{kind}-*.json")):
                out[(kind, int(p.stem.rpartition("-")[2]))] = self._cached(p)
        for mark in (self.trust.accounting_root / execution_id).glob("reserve-*"):
            if ("reserve", int(mark.name[8:14])) not in out:
                raise CampaignRefused(f"{execution_id}: a reservation record is missing; cumulative use cannot be established")
        return out

    def _cached(self, p: Path) -> dict:
        s = p.stat()
        key = (str(p), s.st_mtime_ns, s.st_size)
        if key not in self._cache:
            self._cache[key] = self._plain(p)
        return self._cache[key]

    def _repair(self) -> None:
        """A process may have ended between a record and its event. The record counts; its event is added."""
        known = {(e["execution_id"], e["kind"], e["record"]) for e in self._series("event")}
        for execution in self._members():
            for (kind, n), d in sorted(self._records_of(execution).items(), key=lambda x: (x[0][1], x[0][0])):
                if (execution, kind, n) not in known:
                    self._event(execution, kind, n, d)

    def _event(self, execution: str, kind: str, record: int, content: dict) -> None:
        n = len(list(self.campaign_root.glob("event-*.json")))
        self._put(self.campaign_root / f"event-{n:06d}.json", {
            "number": n, "execution_id": execution, "kind": kind, "record": record, "sha256": _sha(content)})

    # -- commitments
    def _commits_of(self, execution_id: str, records: Mapping[tuple[str, int], dict]) -> dict[tuple[str, str], dict]:
        out = {}
        for p in sorted((self.trust.accounting_root / "technical" / execution_id).glob("commit-*.json")):
            d = self._cached(p)
            reserve = records.get(("reserve", d.get("number")))                                      # type: ignore[arg-type]
            problems = ["no reservation"] if reserve is None else self._commitment_problems(d, reserve, execution_id)
            if p.name != f"commit-{d.get('number', -1):06d}.json" or problems:
                raise CampaignRefused(f"{execution_id} {p.name}: this commitment contradicts the accounting ("
                                      f"{'; '.join(problems) or 'misplaced'}); owner review required")
            out[(execution_id, d["key"])] = d
        return out

    def _commitment_problems(self, d: Mapping[str, Any], reserve: Mapping[str, Any], execution_id: str) -> list[str]:
        """Why ``d`` is no commitment to the outcome of exactly this reservation."""
        try:
            attempts = [UnitAttempt.model_validate(u) for u in reserve["detail"]["units"]]
            want = {"format": COMMITMENT, "plan_id": reserve["plan_id"], "number": reserve["number"], "key": reserve["key"],
                    "session": reserve["session"], "campaign_id": self.campaign_id, "execution_id": execution_id,
                    "execution_plan_sha256": attempts[0].execution_plan_sha256, "reservation_sha256": _sha(reserve)}
            out = [f"other {k}" for k, v in want.items() if d.get(k) != v]
            sha = d["result"]["sha256"]
            if not re.fullmatch("[0-9a-f]{64}", sha) or type(d["result"]["bytes"]) is not int:
                out.append("no result")
            if [x["attempt_id"] for x in d["settlement"]] != [a.attempt_id for a in attempts]:
                return out + ["other attempts, or another order"]
            for a, r in zip(attempts, results_of(d["settlement"], sha)):
                self._final(a, r)                      # the form of a finished attempt
                if r.failure in TRANSIENT_FAILURES:
                    out.append("an infrastructure interruption is never the statement of an execution")
            by, names = {a.attempt_id: (a, x["state"]) for a, x in zip(attempts, d["settlement"])}, []
            for f in d["sequences"]:
                a, state = by.get(f["attempt_id"], (None, ""))
                names.append(f["attempt_id"])
                slot = None if a is None else (a.unit.slot.case_id, a.unit.slot.run_index, a.unit.slot.sequence_index)
                if set(f) != FACTS or state != "completed" or slot != (f["case_id"], f["run_index"], f["sequence_index"]):
                    out.append("facts of a sequence that this operation did not complete")
                elif f["termination"] not in ("eos", "max_new_tokens") or (
                        f["termination"] == "max_new_tokens" and f["emitted_tokens"] != f["cap"]):
                    out.append("impossible end of a sequence")
                elif f["processed"] != max(f["emitted_tokens"] - 1, 0) or f["emitted_tokens"] > f["cap"] or \
                        [k for k, _ in f["boundaries"]] != list(STORAGE_EVENTS) or any(
                            v != sorted(set(v)) or not all(0 < i < f["processed"] for i in v) for _, v in f["boundaries"]):
                    out.append("impossible facts of a sequence")
            if len(set(names)) != len(names):
                out.append("facts of one sequence twice")
            return out
        except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
            return [f"malformed: {type(exc).__name__}"]

    def _reservation(self, op: Operation) -> dict:
        d = next((d for d in self._load()[0].values() if d["key"] == op.key), None)
        if d is None or [a.model_dump(mode="json") for a in op.attempts] != d["detail"]["units"]:
            raise CampaignRefused(f"{op.key} was never admitted")
        return d

    def commitment_of(self, op: Operation) -> Optional[dict]:
        """The commitment of the session that executed ``op`` (a copy), or ``None``."""
        d = self._commits.get((self.plan.execution_id, op.key))
        return None if d is None else json.loads(json.dumps(d))

    def commitment(self, op: Operation, results: Sequence[UnitResult], *, result_sha256: str, result_bytes: int,
                   payloads: Sequence[Mapping[str, Any]] = (), sequences: Sequence[Mapping[str, Any]] = (),
                   at: Optional[str] = None) -> dict:
        """The record that :meth:`commit` would write. Nothing is written here."""
        d = self._reservation(op)
        return json.loads(canonical_json({
            "format": COMMITMENT, "plan_id": d["plan_id"], "number": d["number"], "key": op.key, "session": self._session,
            "campaign_id": self.campaign_id, "execution_id": self.plan.execution_id,
            "execution_plan_sha256": op.attempts[0].execution_plan_sha256, "reservation_sha256": _sha(d),
            "result": {"sha256": result_sha256, "bytes": result_bytes}, "payloads": [dict(p) for p in payloads],
            "settlement": settlement_of(op, results), "sequences": [dict(s) for s in sequences],
            "at": at or self.monitor.now().isoformat()}))

    def closing_bytes(self, op: Operation, record: Mapping[str, Any]) -> tuple[int, int]:
        """(exact size of the commitment, upper bound for the settlement and its event). The settlement is built as it
        will be; only its time and three numbers are not known, and they are taken as long as their form permits."""
        sha = record["result"]["sha256"]
        use, detail = self._settlement(op, results_of(record["settlement"], sha), record, None, LATEST)
        settle = {"plan_id": record["plan_id"], "number": record["number"], "key": op.key, "session": 999_999,
                  "amounts": use.model_dump(), "evidence": f"result {sha}", "detail": detail}
        event = {"number": 999_999, "execution_id": self.plan.execution_id, "kind": "settle", "record": 999_999, "sha256": "0" * 64}
        return record_bytes(record), record_bytes(settle) + record_bytes(event)

    def commit(self, op: Operation, record: Mapping[str, Any]) -> None:
        """Bind what this session produced for its own open operation, durably and once, BEFORE it is published. A
        session that finds a result, recovers or took over cannot do this."""
        with self._changing():
            d, record = self._reservation(op), json.loads(canonical_json(record))
            if d["session"] != self._session:
                raise CampaignRefused(f"{op.key}: only the session that executed an operation commits its result")
            problems = self._commitment_problems(record, d, self.plan.execution_id)
            if problems:
                raise CampaignRefused(f"{op.key}: no commitment to this operation: " + "; ".join(problems))
            old = self._commits.get((self.plan.execution_id, op.key))
            if old is not None:
                if {**old, "at": None} != {**record, "at": None}:
                    raise CampaignRefused(f"{op.key}: already committed with another outcome")
                return
            if d["number"] in self._load()[1]:
                raise CampaignRefused(f"{op.key}: already settled")
            self._hit("before_commit")
            self._publish(f"commit-{d['number']:06d}.json", record)
            self._commits[(self.plan.execution_id, op.key)] = record
            self._hit("after_commit")

    def evidence_of(self, sha256: Optional[str]) -> Optional[dict]:
        """The commitment behind a result that settled an operation of this campaign (a copy). ``None``: whatever a file
        with that digest says, it is evidence of nothing."""
        where = self._results.get(sha256 or "")
        return None if where is None else json.loads(json.dumps(self._commits[where]))

    # -- finished reference forwards
    def commit_reference(self, attempt: str, key: str, entry: Mapping[str, Any]) -> None:
        """One finished forward of an admitted unit of this session. It stays valid if the rest of its operation fails,
        because the unit was charged for it either way."""
        with self._changing():
            mine = next((e for e in reversed(self._events) if e["kind"] == "reserve" and "units" in e["detail"] and any(
                u["attempt_id"] == attempt for u in e["detail"]["units"])), None)
            if mine is None or (mine["execution_id"], mine["session"]) != (self.plan.execution_id, self._session) or any(
                    e["kind"] == "settle" and (e["execution_id"], e["key"]) == (mine["execution_id"], mine["key"])
                    for e in self._events):
                raise CampaignRefused(f"{attempt}: a reference is completed by the running operation that was admitted for it")
            record = json.loads(canonical_json({
                "format": REFERENCE, "key": key, **entry, "attempt_id": attempt, "operation": mine["key"],
                "execution_id": self.plan.execution_id, "session": self._session, "campaign_id": self.campaign_id,
                "at": self.monitor.now().isoformat()}))
            problems = self._reference_problems(record, key)
            path = self.campaign_root / f"reference-{key}.json"
            if problems or path.exists():
                raise CampaignRefused(f"{attempt}: no completed reference: {'; '.join(problems) or 'it exists already'}")
            self._hit("before_reference")
            self._put(path, record)
            self._hit("after_reference")

    def _reference_problems(self, d: Mapping[str, Any], key: str) -> list[str]:
        """The record against its own name and against the accounting of the unit that is said to have produced it."""
        try:
            identity = ReferenceIdentity.model_validate(d["identity"])
            a = next((a for m in self._units.values() for a in m.values() if a.attempt_id == d["attempt_id"]), None)
            if a is None:
                return ["its attempt was never admitted"]
            want = {"format": (d["format"], REFERENCE), "campaign": (d["campaign_id"], self.campaign_id), "name": (d["key"], key),
                    "identity": (content_digest(identity.model_dump(mode="json", exclude={"input_binding"})), key),
                    "origin": (d["origin"], REFERENCE_ORIGIN), "method": ({d["method"], identity.method}, {a.unit.slot.method}),
                    "positions": (d["positions"], [identity.prefix_tokens - 1]),
                    "input": (identity.input_ids_sha256, a.unit.input_sha256),
                    "configuration": (identity.configuration_sha256, a.unit.configuration_sha256),
                    "charge": (self._refs[a.attempt_id], (1, identity.prefix_tokens))}
            out = [f"other {k}" for k, (x, y) in want.items() if x != y]
            return out if re.fullmatch("[0-9a-f]{64}", d["sha256"]) else [*out, "no tensors"]
        except (KeyError, TypeError, ValueError) as exc:
            return [f"malformed: {type(exc).__name__}"]

    def reference(self, key: str) -> Optional[dict]:
        """The completion of one reference forward, checked against the unit that was charged for it."""
        path = self.campaign_root / f"reference-{key}.json"
        if not path.exists():
            return None
        d = self._cached(path)
        problems = self._reference_problems(d, key)
        if problems:                                   # perhaps of another execution that is newer than this replay
            with self._campaign_lock():
                self._fresh()
            problems = self._reference_problems(d, key)
        if problems:
            raise CampaignRefused(f"{path.name}: this completion contradicts the accounting: " + "; ".join(problems))
        return json.loads(json.dumps(d))

    # -- the history
    def _replay(self) -> None:
        """Everything again from the records of every member; then the pure rules over all of it."""
        self._events, self._units, self._refs, self._realized, self._unverified = [], {}, {}, [], []
        self._results, self._commits, self._legacy, self._overhead = {}, {}, set(), ZERO
        members = self._members()
        records = {k: self._records_of(k) for k in members}
        for k in members:
            self._commits.update(self._commits_of(k, records[k]))
        seen = set()
        for e in self._series("event"):
            key = (e["kind"], e["record"])
            d = records.get(e["execution_id"], {}).get(key)
            if d is None or _sha(d) != e["sha256"] or (e["execution_id"], *key) in seen:
                raise CampaignRefused(f"event {e['number']}: its record is missing, changed or repeated; cumulative use "
                                      "cannot be established")
            seen.add((e["execution_id"], *key))
            self._apply(e["execution_id"], e["kind"], d)
        if len(seen) != sum(map(len, records.values())):
            raise CampaignRefused("an accounting record without its campaign event; owner review required")
        try:
            problems = history_problems(self.attempts, self.work, [*self._realized, *(
                r for r in self._unverified if r not in self._realized)])
        except SchemaError as exc:
            problems = [str(exc)]
        if problems:
            raise CampaignRefused("the campaign history is not valid: " + "; ".join(problems[:5]))

    def _apply(self, execution: str, kind: str, d: dict) -> None:
        self._events.append({"execution_id": execution, "kind": kind, **d})
        detail = d.get("detail")
        if not isinstance(detail, dict):
            raise CampaignRefused(f"{d.get('key')}: a campaign record without its units")
        if "overhead" in detail:                       # machine time that belongs to no unit
            if kind == "reserve":
                self._overhead = self._overhead + Amounts(**d["amounts"])
            else:
                before = next(x["amounts"] for x in self._events if x["kind"] == "reserve" and x["key"] == d["key"] and
                              x["execution_id"] == execution)
                self._overhead = Amounts(**{k: getattr(self._overhead, k) - before.get(k, 0) + d["amounts"].get(k, 0)
                                            for k in LIMIT_DIMENSIONS})
            return
        for raw, work in zip(detail["units"], detail["references"], strict=True):
            a = UnitAttempt.model_validate(raw)
            mine = self._units.setdefault(a.unit.unit_id, {})
            old = mine.get(a.number)
            if (kind == "reserve") != (old is None) or (old is not None and old.state != "reserved"):
                raise CampaignRefused(f"{a.attempt_id}: recorded out of order")
            if old is not None and (old.unit, old.reserved, old.execution_plan_sha256) != (a.unit, a.reserved,
                                                                                           a.execution_plan_sha256):
                raise CampaignRefused(f"{a.attempt_id}: settled as other work than was reserved")
            mine[a.number], self._refs[a.attempt_id] = a, ReferenceWork(*work)
        real = [RealizedSequence.model_validate(x) for x in detail.get("realized", ())]
        if real and "established_by" not in detail:    # TV-I2.2 did not record which result established them
            self._unverified += [x for x in real if x not in self._unverified]
        elif real:
            problems = self._realized_problems(real, detail["established_by"])
            if problems:
                raise CampaignRefused(f"{d['key']}: " + "; ".join(problems))
            self._realized += [x for x in real if x not in self._realized]
        if kind == "settle":
            self._bind(execution, d["key"], detail)

    def _bind(self, execution: str, key: str, detail: Mapping[str, Any]) -> None:
        """A settlement against the commitment it was made from."""
        c, done = self._commits.get((execution, key)), any(u["state"] == "completed" for u in detail["units"])
        if "commitment_sha256" not in detail:          # TV-I2.2: the charge counts, the result proves nothing more
            if c is not None:
                raise CampaignRefused(f"{key}: a commitment that its settlement does not name")
            if detail.get("result_sha256"):
                self._legacy.add((execution, key))
            return
        if c is None:
            released = [u for u in detail["units"] for k, v in u["reserved"].items() if k not in ("generation_attempts", "questions")
                        and v is not None and (u["consumed"] or {}).get(k) is not None and u["consumed"][k] < v]
            if done or released or detail["commitment_sha256"] or detail["result_sha256"] or not detail["observation"]:
                raise CampaignRefused(f"{key}: settled with an outcome that its execution never committed to")
            return
        said = [(x["state"], x["failure"], x["consumed"], x["references"] if x["state"] == "completed" else None)
                for x in c["settlement"]]
        kept = [(u["state"], u["failure"], {**u["consumed"], "generation_attempts": None, "questions": None},
                 r if u["state"] == "completed" else None) for u, r in zip(detail["units"], detail["references"])]
        said = [(s, f, {**u, "generation_attempts": None, "questions": None}, r) for s, f, u, r in said]
        if (detail["commitment_sha256"], detail["result_sha256"]) != (_sha(c), c["result"]["sha256"]) or said != kept:
            raise CampaignRefused(f"{key}: settled with another outcome than its execution committed to")
        self._results[c["result"]["sha256"]] = (execution, key)

    def _realized_problems(self, realized: Sequence[RealizedSequence], established_by: Optional[str]) -> list[str]:
        """Every realized sequence against the facts that the generating execution committed to: the planned source case,
        its first run, the same sequence, its processed length, storage boundaries and events."""
        where = self._results.get(established_by or "")
        if where is None:
            return ["realized sequences come from a durable result that its execution committed to and this campaign settled"]
        facts, out = {(f["case_id"], f["run_index"], f["sequence_index"]): f for f in self._commits[where]["sequences"]}, []
        for r in realized:
            source = self.work.source_of(r.case_id)
            f = None if source is None else facts.get((source[0], 0, r.sequence_index))
            if source is None or f is None or f["capture_id"] is None:
                out.append(f"{r.case_id} sequence {r.sequence_index}: that result did not generate its source")
                continue
            n = min(r.cap - 1, f["processed"])
            want = {"cap": r.cap == f["cap"] or r.cap in source[1], "processed length": r.processed == n,
                    "storage boundaries": r.model_dump(mode="json")["boundaries"] == [
                        [k, [i for i in v if i < n]] for k, v in f["boundaries"]],
                    "events": r.model_dump(mode="json")["events"] == ([] if source[1] else f["events"])}
            out += [f"{r.case_id} sequence {r.sequence_index}: another {k} than was committed" for k, ok in want.items() if not ok]
        return out

    @property
    def attempts(self) -> tuple[UnitAttempt, ...]:
        """Every attempt of the campaign; the original of a retry comes before it."""
        return tuple(m[n] for m in self._units.values() for n in sorted(m))

    def history(self) -> tuple[dict, ...]:
        """Every reservation and settlement in the order of the campaign (copies)."""
        with self._campaign_lock():
            self._fresh()
        return tuple(json.loads(json.dumps(e)) for e in self._events)

    def first_failure(self, unit: LogicalUnit) -> Optional[str]:
        first = self._units.get(unit.unit_id, {}).get(1)
        return None if first is None else first.failure

    @property
    def references_charged(self) -> tuple[ReferenceWork, ReferenceWork]:
        """(first attempts, retries)."""
        out = [NONE, NONE]
        for a in self.attempts:
            out[a.number - 1] = out[a.number - 1] + self._refs[a.attempt_id]
        return out[0], out[1]

    @property
    def overhead(self) -> Amounts:
        return self._overhead

    def _fresh(self) -> None:
        """Another execution of the campaign may have recorded something since."""
        if len(list(self.campaign_root.glob("event-*.json"))) != len(self._events):
            self._repair()
            self._replay()

    # -- admission
    def admission_problems(self, requests: Sequence[UnitRequest], *, realized: Sequence[RealizedSequence] = (),
                           established_by: Optional[str] = None) -> list[str]:
        """Why these units must not start together now. Nothing is recorded."""
        why = self.stop_reason()
        if why is not None:
            return [why[1]]
        out = missing_safeguards(self.monitor, synthetic=self.authority.synthetic)
        if self.overruns():
            out.append(f"work used more than its bound: {sorted(self.overruns())}; the bounds are no longer believed")
        if not requests or len({r.unit.unit_id for r in requests}) != len(requests):
            return out + ["an operation has distinct units"]
        if any(r.unit.slot.campaign_id != self.campaign_id for r in requests):
            out.append("a unit of another campaign")
        given = [RealizedSequence.model_validate(r.model_dump(mode="json")) for r in realized]
        if given:                                      # also if they are known: another result does not establish them
            out += self._realized_problems(given, established_by)
        known = [*self._realized, *(r for r in given if r not in self._realized)]
        allocation, configuration = self.configuration.allocation, self.configuration
        for r in requests:                             # planned slot, unchanged content, permitted attempt
            mine = [self._units.get(r.unit.unit_id, {})[n] for n in sorted(self._units.get(r.unit.unit_id, {}))]
            out += attempt_problems(r.unit, r.bound, mine, allocation, self.work, (), known)
            if min(r.references) < 0 or bool(r.references.forwards) != (r.unit.slot.method in (
                    "isolated_prefix", "complete_causal", "changed_suffix", "hidden_states")):
                out.append(f"{r.unit.slot.case_id}: the reference work does not fit the method")
        if out:
            return list(dict.fromkeys(out))
        # all of them together against everything the campaign used
        attempts = self.attempts
        primary, reserve = balances(allocation, attempts) if attempts else (None, None)
        asked = {a.unit.question_id for a in attempts} - {None}
        for name, retry, balance, limit in (("primary", False, primary, allocation.primary),
                                            ("retry reserve", True, reserve, allocation.retry_reserve)):
            mine = [r for r in requests if bool(self._units.get(r.unit.unit_id)) == retry]
            if not mine:
                continue
            need = self._sum(mine, asked)
            if retry:
                need = need.model_copy(update={"questions": 0})
            left = limit if balance is None else balance.remaining
            if not retry:
                left = Amounts(**{k: None if getattr(left, k) is None else max(0, getattr(left, k) - getattr(
                    self._overhead, k)) for k in LIMIT_DIMENSIONS})
            out += [f"{name}: {x}" for x in shortfalls(need, left)]
        for p in self.phases:
            mine, before = [r for r in requests if r.unit.slot.case_id in p.case_ids], [
                a for a in attempts if a.unit.slot.case_id in p.case_ids]
            if mine:
                q = {a.unit.question_id for a in before} - {None}
                used = total(a.charge for a in before).model_copy(update={"questions": len(q)})
                out += [f"phase {p.name}: {x}" for x in shortfalls(self._sum(mine, q) + used, p.limits)]
        if self.phases:
            out += [f"{r.unit.slot.case_id}: no phase limit names this case" for r in requests
                    if not any(r.unit.slot.case_id in p.case_ids for p in self.phases)]
        first, again = self.references_charged
        new = [sum((r.references for r in requests if bool(self._units.get(r.unit.unit_id)) == retry), NONE)
               for retry in (False, True)]
        base = ReferenceWork(configuration.reference_forwards, configuration.reference_tokens)
        for name, have, limit in (("references", first + new[0], base),
                                  ("references with retries", first + again + new[0] + new[1], configuration.reference_limit)):
            if have.forwards > limit.forwards or have.tokens > limit.tokens:
                out.append(f"{name}: {tuple(have)} forwards and tokens, at most {tuple(limit)}")
        return out

    @staticmethod
    def _sum(requests: Sequence[UnitRequest], known: set) -> Amounts:
        need = total(r.bound.model_copy(update={"generation_attempts": r.unit.generation_attempts, "questions": 0})
                     for r in requests)
        return need.model_copy(update={"questions": distinct_questions((r.unit for r in requests), known)})

    def admit(self, requests: Sequence[UnitRequest], *, execution_plan_sha256: str,
              realized: Sequence[RealizedSequence] = (), established_by: Optional[str] = None) -> Operation:
        """Reserve the complete bound of one operation, durably, before it starts."""
        with self._changing():
            self._fresh()
            problems = self.admission_problems(requests, realized=realized, established_by=established_by)
            if self.plan.policies.get("technical_execution_sha256") != execution_plan_sha256:
                problems.append("the execution document is not the signed one")
            if problems:
                raise CampaignRefused("not admitted: " + "; ".join(problems))
            attempts = []
            for r in requests:
                n = 1 + len(self._units.get(r.unit.unit_id, {}))
                attempts.append(UnitAttempt(
                    unit=r.unit, execution_plan_sha256=execution_plan_sha256, number=n, state="reserved",
                    attempt_id=attempt_id(r.unit, n), retries_attempt_id=attempt_id(r.unit, 1) if n == 2 else None,
                    reserved=r.bound.model_copy(update={"generation_attempts": r.unit.generation_attempts, "questions": 0})))
            asked = {a.unit.question_id for a in self.attempts} - {None}
            need = total(a.reserved for a in attempts).model_copy(update={
                "questions": distinct_questions((a.unit for a in attempts), asked)})
            op = Operation("op-" + content_digest(sorted(a.attempt_id for a in attempts))[:24], tuple(attempts),
                           tuple(ReferenceWork(*r.references) for r in requests))
            detail = {"units": [a.model_dump(mode="json") for a in attempts], "references": [list(r) for r in op.references],
                      "realized": [r.model_dump(mode="json") for r in realized], "established_by": established_by if realized else
                      None, "allocation_id": self.monitor.allocation(), "at": self.monitor.now().isoformat()}
            self._reserve(op.key, need.model_dump(), detail)
            self._record_event("reserve", op.key)
            return op

    def _record_event(self, kind: str, key: str) -> None:
        n, d = next((n, d) for n, d in self._load()[kind == "settle"].items() if d["key"] == key)
        self._event(self.plan.execution_id, kind, n, d)
        self._apply(self.plan.execution_id, kind, d)

    # -- settlement
    def settle_operation(self, op: Operation, results: Sequence[UnitResult], *, evidence: str,
                         result_sha256: Optional[str] = None) -> tuple[UnitAttempt, ...]:
        """Final states of all units of ``op``. A unit whose use is not completely known keeps its reservation. With a
        result, the outcome is the committed one; without a commitment there is none to state. A category of an
        infrastructure interruption is refused here: it comes only from :meth:`recover` or :meth:`interrupted`, where
        this ledger itself holds the evidence."""
        if any(r.failure in TRANSIENT_FAILURES for r in results):
            raise CampaignRefused("a caller cannot declare an infrastructure interruption; the ledger establishes it")
        c = self._commits.get((self.plan.execution_id, op.key))
        if c is None:
            raise CampaignRefused(f"{op.key}: its execution committed to no result, so nothing is complete or released")
        if (result_sha256 != c["result"]["sha256"] or settlement_of(op, results) != c["settlement"]):
            raise CampaignRefused(f"{op.key}: another outcome than its execution committed to")
        return self._settle_units(op, results, evidence, c)

    @staticmethod
    def _final(a: UnitAttempt, r: UnitResult) -> UnitAttempt:
        return UnitAttempt.model_validate({
            **a.model_dump(mode="json"), "state": r.state, "failure": r.failure,
            "failure_evidence_sha256": r.failure_evidence_sha256, "consumed": r.consumed.model_copy(update={
                "generation_attempts": a.unit.generation_attempts, "questions": 0}).model_dump(mode="json")})

    def _settlement(self, op: Operation, results: Sequence[UnitResult], commitment: Optional[Mapping[str, Any]],
                    observation: Optional[str], at: str) -> tuple[Amounts, dict[str, Any]]:
        """(charge, detail) of the settlement record."""
        done = [self._final(a, r) for a, r in zip(op.attempts, results, strict=True)]
        use = total(a.charge for a in done).model_copy(update={"questions": self._reservation(op)["amounts"]["questions"]})
        return use, {"units": [a.model_dump(mode="json") for a in done], "references": [
            list(r.references if r.state == "completed" else b) for r, b in zip(results, op.references)],
            "result_sha256": commitment["result"]["sha256"] if commitment else None,
            "commitment_sha256": _sha(commitment) if commitment else None, "observation": observation, "at": at}

    def _settle_units(self, op: Operation, results, evidence, commitment=None, observation=None) -> tuple[UnitAttempt, ...]:
        if len(results) != len(op.attempts):
            raise CampaignRefused("every unit of the operation has one result")
        with self._changing():
            self._fresh()
            now = tuple(self._units.get(a.unit.unit_id, {}).get(a.number) for a in op.attempts)
            if any(x is None for x in now):
                raise CampaignRefused(f"{op.key} was never admitted")
            done = [self._final(a, r) for a, r in zip(op.attempts, results)]
            if all(x is not None and x.state != "reserved" for x in now):
                if list(now) != done:
                    raise CampaignRefused(f"{op.key}: already settled with another outcome; accounting is never rewritten")
                return tuple(done)
            use, detail = self._settlement(op, results, commitment, observation, self.monitor.now().isoformat())
            self._settle(op.key, use.model_dump(), evidence, detail)
            self._hit("after_settle")
            self._record_event("settle", op.key)
            return tuple(done)

    # -- machine time that belongs to no unit
    def reserve_overhead(self, name: str, *, gpu_seconds: int, money_minor_units: int) -> str:
        """Loading, inspection and idle time of this session. It is paid from the primary allocation."""
        with self._changing():
            self._fresh()
            why = self.stop_reason()
            problems = [why[1]] if why else missing_safeguards(self.monitor, synthetic=self.authority.synthetic)
            need = ZERO.model_copy(update={"gpu_seconds": gpu_seconds, "money_minor_units": money_minor_units})
            left = balances(self.configuration.allocation, self.attempts)[0].remaining
            left = Amounts(**{k: None if getattr(left, k) is None else max(0, getattr(left, k) - getattr(self._overhead, k))
                              for k in LIMIT_DIMENSIONS})
            problems += shortfalls(need, left)
            if problems:
                raise CampaignRefused("not admitted: " + "; ".join(problems))
            key = f"overhead-{self._session:06d}-{name}"
            if self._reserve(key, need.model_dump(), {"overhead": name, "at": self.monitor.now().isoformat()}):
                self._record_event("reserve", key)
            return key

    def settle_overhead(self, key: str, *, gpu_seconds: int, money_minor_units: int, evidence: str) -> None:
        with self._changing():
            self._fresh()
            self._settle(key, {"gpu_seconds": gpu_seconds, "money_minor_units": money_minor_units}, evidence,
                         {"overhead": key})
            if not any(e["kind"] == "settle" and e["key"] == key and e["execution_id"] == self.plan.execution_id
                       for e in self._events):
                self._record_event("settle", key)

    # -- interruptions
    def open_operations(self) -> list[Operation]:
        """Admitted by this execution and without a recorded outcome."""
        out = []
        settled = {e["key"] for e in self._events if e["kind"] == "settle" and e["execution_id"] == self.plan.execution_id}
        for e in self._events:
            if e["kind"] == "reserve" and e["execution_id"] == self.plan.execution_id and e["key"] not in settled and \
                    "units" in e["detail"]:
                out.append(Operation(e["key"], tuple(map(UnitAttempt.model_validate, e["detail"]["units"])),
                                     tuple(ReferenceWork(*r) for r in e["detail"]["references"])))
        return out

    def _reserved(self, op: Operation) -> dict:
        reserve = next((e for e in self._events if e["kind"] == "reserve" and e["key"] == op.key and
                        e["execution_id"] == self.plan.execution_id), None)
        if reserve is None or op not in self.open_operations():
            raise CampaignRefused(f"{op.key} is no open operation of this execution")
        return reserve

    def _observe(self, op: Operation, progressed_at: Optional[datetime] = None, uncommitted: bool = False,
                 used: Optional[Sequence[Amounts]] = None) -> tuple[str, str, Optional[list[Amounts]]]:
        """(failure class, digest of the stored observation, use beyond the reservation) for an operation that ended without an outcome. What
        this ledger saw is only that a process ended. An eligible interruption also needs a notice of the provider about
        this session, from the time in which the operation can have run (:func:`cause_of`); without one the cause is
        unknown, and unknown is not transient.

        That time begins with the reservation; a notice from before the last evidence that the work went on does not
        explain its end. It ends when the approved time of the operation ends. How late somebody recovers it changes nothing. An observation is made once;
        whoever recovers after another interruption reads it."""
        with self._changing():
            reserve, path = self._reserved(op), self.campaign_root / f"observation-{op.key}.json"
            if path.exists():
                record = self._plain(path)
                problems = self._observation_problems(record, reserve)
                if problems:
                    raise CampaignRefused(f"{path.name}: this observation contradicts the accounting: " + "; ".join(problems) +
                                          "; owner review required")
                return record["classified_as"], _sha(record), self._used(record)
            begun, now, told = datetime.fromisoformat(reserve["detail"]["at"]), self.monitor.now(), self.monitor.events() or ()
            went_on = [datetime.fromisoformat(d["at"]) for p in self.campaign_root.glob("reference-*.json")
                       if (d := self._cached(p)).get("operation") == op.key and d.get("execution_id") == self.plan.execution_id]
            until = min(now, begun + timedelta(seconds=reserve["amounts"]["gpu_seconds"]))
            record = {"format": OBSERVATION, "operation": op.key, "execution_id": self.plan.execution_id,
                      "reservation_sha256": self._reservation_sha(op), "reserved_in_session": reserve["session"],
                      "observed_in_session": self._session, "interrupted_session": self.interrupted_session,
                      "allocation_id": reserve["detail"].get("allocation_id"), "reserved_at": begun.isoformat(),
                      "interval": [begun.isoformat(), until.isoformat()],
                      "progressed_at": max([begun, *went_on, *([progressed_at] if progressed_at else [])]).isoformat(),
                      "uncommitted_result": uncommitted,
                      "used": None if used is None else [x.model_dump(mode="json") for x in used],
                      "owner_stop": (self.campaign_root / "owner-stop").exists(),
                      "notices": [n.model_dump(mode="json") for n in sorted(
                          (e for e in told if e.event_id in {x.event_id for x in told if begun < x.at <= now}),
                          key=lambda e: (e.at, e.event_id))]}
            record["classified_as"] = cause_of(record)
            self._hit("before_observation")
            self._put(path, record)
            self._hit("after_observation")
            return record["classified_as"], _sha(record), used if used is None else list(used)

    @staticmethod
    def _used(record: Mapping[str, Any]) -> Optional[list[Amounts]]:
        return None if record.get("used") is None else [Amounts.model_validate(x) for x in record["used"]]

    def _reservation_sha(self, op: Operation) -> str:
        return _sha(self._reservation(op))

    def _observation_problems(self, d: Mapping[str, Any], reserve: Mapping[str, Any]) -> list[str]:
        """An existing observation against the reservation it speaks about and against its own facts."""
        try:
            want = {"operation": reserve["key"], "execution_id": self.plan.execution_id, "reserved_in_session": reserve["session"],
                    "reserved_at": datetime.fromisoformat(reserve["detail"]["at"]).isoformat()}
            if d.get("format") == OBSERVATION:
                n = next(n for n, r in self._load()[0].items() if r["key"] == reserve["key"])
                want |= {"reservation_sha256": _sha(self._load()[0][n]), "allocation_id": reserve["detail"].get("allocation_id"),
                         "classified_as": cause_of(d)}
                after, until = map(datetime.fromisoformat, d["interval"])
                begun = datetime.fromisoformat(reserve["detail"]["at"])
                if after != begun or until > begun + timedelta(seconds=reserve["amounts"]["gpu_seconds"]):
                    return ["another interval than the operation had"]
            elif d["classified_as"] in TRANSIENT_FAILURES:
                return ["it was made before notices had to name what they interrupted"]
            return [f"other {k}" for k, v in want.items() if d.get(k) != v]
        except (KeyError, TypeError, ValueError) as exc:
            return [f"malformed: {type(exc).__name__}"]

    def recover(self, op: Operation, published: Optional[str] = None, *, uncommitted: bool = False) -> tuple[UnitAttempt, ...]:
        """Settle an operation whose process ended. ``published`` is the digest of the result that the caller found and
        verified. If the execution committed to exactly that result, its committed outcome is the outcome (continuation,
        never repeated). A committed result that is not there keeps the reservation; so does a result without a
        commitment. Without either, every unit failed for the reason :meth:`_observe` finds and keeps its full
        reservation as its charge. ``uncommitted``: a result without a commitment was found. It proves nothing, but then
        nobody may repeat the work by himself either."""
        if self._reserved(op)["session"] == self._session:
            raise CampaignRefused("an operation of the running session is settled by its own outcome")
        c = self._commits.get((self.plan.execution_id, op.key))
        if (None if c is None else c["result"]["sha256"]) != published:
            raise CampaignRefused(f"{op.key}: " + ("nobody committed to the result that was found" if c is None else
                                                   "only the result that its execution committed to completes it"))
        if c is not None:
            return self._settle_units(op, results_of(c["settlement"], c["result"]["sha256"]), f"result {published}", c)
        return self._interruption(op, None, None, uncommitted)

    def interrupted(self, op: Operation, *, progressed_at: Optional[datetime] = None,
                    used: Optional[Sequence[Amounts]] = None) -> tuple[UnitAttempt, ...]:
        """The same for an operation of this session that raised an unknown exception: it counts as an interruption
        only if the provider reported one after ``progressed_at``, when the work was last known to go on. ``used``
        states consumption beyond the reservation; everything that is not stated keeps its reservation."""
        self._reserved(op)
        if (self.plan.execution_id, op.key) in self._commits:
            raise CampaignRefused(f"{op.key}: its outcome is committed")
        return self._interruption(op, progressed_at, used)

    def _interruption(self, op, progressed_at, used, uncommitted=False) -> tuple[UnitAttempt, ...]:
        kind, digest, used = self._observe(op, progressed_at, uncommitted, used)
        nothing = [Amounts()] * len(op.attempts)       # nobody knows what was used: the reservation stays charged
        return self._settle_units(op, [UnitResult("failed", a, NONE, kind, digest) for a in used or nothing],
                                  f"recovery of {op.key}", None, digest)

    def next_step(self, unit: LogicalUnit) -> str:
        """What another execution of ``unit`` would be: these five are never confused."""
        mine = self._units.get(unit.unit_id, {})
        if not mine:
            return "new assignment" if unit.slot.run_index == 0 else "approved repetition"
        last = mine[max(mine)]
        if last.state == "reserved":
            return "continuation of an operation without a recorded outcome"
        if last.state == "completed":
            return "refused: complete"
        if len(mine) == 1 and last.failure in TRANSIENT_FAILURES:
            return "automatic retry"
        return "refused: needs an owner decision"

    def report(self) -> dict[str, Any]:
        primary, reserve = balances(self.configuration.allocation, self.attempts)
        first, again = self.references_charged
        return {"campaign_id": self.campaign_id, "configuration_sha256": self.configuration.sha256,
                "events": len(self._events), "attempts": len(self.attempts),
                "states": {s: sum(a.state == s for a in self.attempts) for s in ("reserved", "completed", "failed")},
                "primary": primary.model_dump(mode="json"), "retry_reserve": reserve.model_dump(mode="json"),
                "overhead": self._overhead.model_dump(mode="json"), "results_without_commitment": len(self._legacy),
                "references": {"first": list(first), "retries": list(again), "limit": list(self.configuration.reference_limit)}}
