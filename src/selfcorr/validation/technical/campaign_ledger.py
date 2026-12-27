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

**Phases, metadata and paid time (TV-1-P2).** Under a :class:`~.resources.ResourcePolicy` the signed plan names the policy
and ONE phase. Every record of that execution, its session overhead included, is charged to this phase and to the campaign,
from the primary pool or, for an admitted retry, from the retry pool. Metadata is a part of the reserved storage and has
pools of its own; its amounts stand in the ``detail`` of the same records, so there is no second ledger. What an allocation
of a machine cost before a session began is charged with that session. Without a policy everything means what it meant;
then a synthetic identity is needed, because an allowance that nothing enforced admits no real work.

**Rented machines (TV-1-P4).** A researcher-controlled launch may name :class:`~.resources.ProviderAccounting` with the complete
quotation of one allocation. Then a missing live bill is replaced by the calculated price and a missing notice feed is accepted,
because no attempt of such an execution is ever repeated automatically. What the provider bills together is one scope: the lives of
one Pod share its bill, so of the sum of their calculated prices and that bill the higher counts. Machines that nobody sees any
more, their disks and the persistent volume are charged as :mod:`~selfcorr.authorization.liabilities` bounds them.

**Shared infrastructure (TV-1-P5).** Under a :class:`~.resources.SupervisedPolicy` a volume that several phases use is charged to an allowance
of its own inside the primary money of the campaign, once and for its whole life, and no phase pays for it. A volume of one phase is
charged to that phase. The allowance is no additional money: what it holds is not available to the execution.

**Two governances (TV-1-P3).** The location is that of the authority: the machine-wide one, or the workspace of a researcher.
Nothing below depends on which one it is. A campaign belongs to one of them for good (``execution_mode`` in its
configuration record), its members are all of that kind, and the other one refuses the same technical plan.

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
from ...authorization.liabilities import NOT_ACCELERATED, SHARED, STOPPED, Liabilities
from ...authorization.researcher import FIGURES, ResearcherWorkspace, other_history_problems, record_consumption
from ...authorization.verify import AuthorizationRefused
from ...contracts.execution_plan import LIMIT_DIMENSIONS, RESEARCHER, read_approval
from ...errors import SchemaError
from ...storage.ids import canonical_json, content_digest
from .budget import (TRANSIENT_FAILURES, ZERO, Amounts, PhaseLimit, UnitAttempt, attempt_id, attempt_problems, balances,
                     history_problems, shortfalls, total)
from .campaign import CampaignConfiguration
from .monitor import STRICT, InfrastructureEvent, Observation, Readings, missing_safeguards, observe, session_name
from .metadata import held, session_bytes
from .reference import REFERENCE_ORIGIN, STORAGE_EVENTS, ReferenceIdentity, ReferenceWork
from .resources import (EXPOSED, REASON_CHARACTERS, RECOVERY_SESSIONS, Ahead, AllocationQuote, OperationLimits, PriceQuote,
                        ResourcePolicy, SupervisedPolicy, SupervisedQuote, accounting_of, allocation_problems, approved_identities, earlier_accounting, exposure_of, fits, machine_terms, observed_rate, quote_problems, read_policy,
                        read_quote, session_record_bytes, shared_allowance, shutdown_problems, terms_of, volume_terms)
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
    metadata: Optional[int] = None                     # of ``bound.storage_bytes``; required under a resource policy


class UnitResult(NamedTuple):
    """``consumed`` parts that nobody established stay ``None`` and keep their reservation."""

    state: Literal["completed", "failed"]
    consumed: Amounts
    references: ReferenceWork = NONE
    failure: Optional[str] = None
    failure_evidence_sha256: Optional[str] = None
    metadata: Optional[int] = None


class Operation(NamedTuple):
    key: str
    attempts: tuple[UnitAttempt, ...]
    references: tuple[ReferenceWork, ...]
    metadata: tuple[int, ...] = ()                     # reserved for each unit; empty without a resource policy


class _Row(NamedTuple):
    """One machine, disk or volume against its charges."""

    scope: str
    seconds: int                                       # beyond the charges
    price: int                                         # calculated, ``ahead`` included
    charged: int
    bill: int                                          # of the whole scope, as it was reported for this part
    ahead: int

    @property
    def cost(self) -> int:
        return max(self.price, self.charged)


class Overhead(NamedTuple):
    """Machine time of one session that belongs to no unit. ``phase`` is ``None`` where the record names none."""

    phase: Optional[str]
    amounts: Amounts
    metadata: int
    allocation: Optional[str]


def _highest(table: dict[str, tuple[int, int]], allocation: str, seconds: Optional[int], money: Optional[int]) -> None:
    have = table.get(allocation, (0, 0))
    table[allocation] = (max(have[0], seconds or 0), max(have[1], money or 0))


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
             "references": list(r.references), **({"metadata": r.metadata} if op.metadata else {})}
            for a, r in zip(op.attempts, results, strict=True)]


def results_of(settlement: Sequence[Mapping[str, Any]], sha256: str) -> list[UnitResult]:
    return [UnitResult(x["state"], Amounts.model_validate(x["consumed"]), ReferenceWork(*x["references"]), x["failure"],
                       sha256 if x["failure"] else None, x.get("metadata")) for x in settlement]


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
                 accounting_only: bool = False, policy: Optional[ResourcePolicy] = None, quote: Optional[PriceQuote] = None):
        from ...generation.authority import TechnicalAuthority

        if type(authority) is not TechnicalAuthority:
            raise AuthorizationRefused(["a campaign needs its technical authority"])
        accounting_only = accounting_only or authority.accounting_only
        self.authority, self.monitor, self.work = authority, monitor, work
        self.configuration = CampaignConfiguration.model_validate(configuration.model_dump(mode="json"))
        self.phases = tuple(PhaseLimit.model_validate(p.model_dump(mode="json")) for p in phases)
        self.policy = None if policy is None else read_policy(policy)
        self.quote = None if quote is None else read_quote(quote)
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
        problems += self._policy_problems() + self._accounting_problems()
        if problems:
            raise AuthorizationRefused(problems)
        self.terms = terms_of(self.quote) if self._rented else STRICT      # which sources may be silent (TV-1-P4)
        self._liabilities = Liabilities()
        self._current: Optional[str] = None            # the allocation that this process looked at last
        self._executed: dict[str, str] = {}            # attempt id -> execution
        self._without_retries: set[str] = set()        # executions whose attempts are never repeated automatically
        self._events: list[dict] = []
        self._units: dict[str, dict[int, UnitAttempt]] = {}
        self._refs: dict[str, ReferenceWork] = {}      # attempt id -> charged reference work
        self._realized: list[RealizedSequence] = []
        self._unverified: list[RealizedSequence] = []  # of records before TV-I2.2.1: history, never evidence
        self._results: dict[str, tuple[str, str]] = {}  # committed AND settled result -> (execution, operation)
        self._commits: dict[tuple[str, str], dict] = {}
        self._legacy: set[tuple[str, str]] = set()     # settled with a result before commitments existed
        self.recorded_bytes = 0                        # what this object wrote here
        self._overheads: dict[tuple[str, str], Overhead] = {}
        self._metadata: dict[str, tuple[int, int]] = {}   # attempt id -> (reserved, charged)
        self._allocated: dict[str, Optional[str]] = {}    # attempt id -> allocation of the machine
        self._reported: dict[str, tuple[int, int]] = {}   # allocation -> highest (seconds, bill) in the records
        self._seen: dict[str, tuple[int, int]] = {}       # the same with what this process was told since
        self._rates: dict[str, int] = {}                  # allocation or Pod -> highest hourly price that this process was told
        self.administrative_roots: tuple[Path, ...] = ()  # results of the administration outside this location
        self.room: Optional[Callable[[str, int], None]] = None  # meter of the running operation
        self._cache: dict[tuple[str, int, int], dict] = {}

    def _policy_problems(self) -> list[str]:
        """The policy against what the owner signed. The signature names its digest and the phase; no caller does."""
        named, phase = self.plan.policies.get("resource_policy_sha256"), self.plan.policies.get("campaign_phase")
        if self.policy is None:
            if named is not None:
                return ["the signed plan names a resource policy that was not given"]
            return [] if self.authority.synthetic else [
                "no enforced resource policy: a provisional metadata allowance and campaign totals admit no real work"]
        out = self.policy.nesting_problems(self.configuration)
        if named != self.policy.sha256:
            out.append("the signed plan names another resource policy")
        if phase != self.policy.phase.name:
            out.append(f"the signed plan is for phase {phase!r}; the approved limits are those of {self.policy.phase.name!r}")
        if self.phases:
            out.append("a resource policy states the limits of its phase; no others are added")
        price = self.plan.policies.get("price_quote_sha256")
        if (None if self.quote is None else self.quote.sha256) != price:
            out.append("the signed plan names another price quotation")
        if self.authority.mode is not None and not self.authority.synthetic:
            # an owner's signature could cover other figures; a researcher starts what was approved and changes no limit
            for name, got, want in zip(("campaign configuration", "resource policy"), (self.configuration.sha256, self.policy.sha256),
                                       approved_identities()):
                if got != want:
                    out.append(f"another {name} than the approved one: a researcher-controlled launch sets no limits")
        return out

    @property
    def _rented(self) -> bool:
        return self.plan.policies.get("provider_accounting_sha256") is not None

    def _accounting_problems(self) -> list[str]:
        """The amended accounting and the quotation of one allocation belong together, and to a launch of a researcher only."""
        p, complete = self.plan.policies, isinstance(self.quote, AllocationQuote)
        if not self._rented and not complete and "automatic_retries" not in p:
            return []
        out = [] if self.authority.mode == RESEARCHER else ["only a researcher-controlled launch accounts for a machine by its calculated price"]
        if not complete or self.policy is None:
            out.append("the calculated price of a machine needs the complete quotation of its allocation and a resource policy")
        if isinstance(self.quote, SupervisedQuote) and not isinstance(self.policy, SupervisedPolicy):
            out.append("a supervised shutdown needs the limits that were approved for it")
        accounting = accounting_of(self.quote)
        old = earlier_accounting(self.quote) if self.authority.accounting_only else None              # its account can be finished, nothing can begin
        named = [x.sha256 for x in (accounting, old) if x is not None]
        if accounting is None or p.get("provider_accounting_sha256") not in named or p.get("automatic_retries") != "disabled":
            out.append("the launch does not name the approved accounting of a rented machine with automatic retries disabled")
        return out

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
            self._may_open(take_over)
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
            "phases": [p.model_dump(mode="json") for p in self.phases],
            **({} if self.policy is None else {"resource_policy": self.policy.model_dump(mode="json"),
                                               "resource_policy_sha256": self.policy.sha256}),
            **({} if self.authority.mode is None else {"execution_mode": self.authority.mode})}
        elsewhere = other_history_problems(self.trust, self.configuration.plan_sha256)
        if elsewhere:
            raise CampaignRefused("; ".join(elsewhere))
        researcher = self.trust if isinstance(self.trust, ResearcherWorkspace) else None
        members = {self._plain(p).get("execution_id") for p in self.trust.accounting_root.glob("campaign-*/member-*.json")}
        orphans = sorted({p.parent.name for p in (self.trust.accounting_root / "technical").glob("*/reserve-*.json")} - members)
        if orphans:                                    # use that no campaign counts, whichever execution opens now
            raise CampaignRefused(f"technical executions without a campaign: {orphans[:3]}; cumulative use cannot be "
                                  "established")
        if home.exists():
            if self._plain(home) != content:
                raise CampaignRefused(f"campaign {self.campaign_id} is registered with another configuration; changed "
                                      "plans or limits never continue it (RT10)")
            if researcher is not None:
                researcher.remember_campaign(self.campaign_id)
            return
        if researcher is not None and researcher.lost_campaign(self.campaign_id):
            raise CampaignRefused(f"campaign {self.campaign_id} was accounted for here before and its records are gone; "
                                  "cumulative use cannot be established")
        for other in sorted(self.trust.accounting_root.glob("campaign-*/campaign.json")):
            found = self._plain(other)
            if found.get("configuration", {}).get("plan_sha256") == self.configuration.plan_sha256:
                raise CampaignRefused(f"the technical plan already belongs to campaign {found.get('campaign_id')}; "
                                      "another name gives no new budget")
        if any(self.campaign_root.glob("event-*.json")) or any(self.campaign_root.glob("member-*.json")):
            raise CampaignRefused("campaign records without their configuration; owner review required")
        self._put(home, content)
        if researcher is not None:
            researcher.remember_campaign(self.campaign_id)

    # -- administrative records (M1, M9, M11, M12)
    def administrative(self) -> int:
        """Bytes that no operation and no session reserved: measured, so no restart forgets them."""
        roots = [self.campaign_root / "campaign.json", *self.campaign_root.glob("member-*.json"), *self.administrative_roots]
        for k in {self.plan.execution_id, *self._members()}:
            home = self.trust.accounting_root / "technical" / k
            roots += [home / "execution.json", *home.glob("session-*.open"), self.trust.accounting_root / k / "registration.json"]
        if isinstance(self.trust, ResearcherWorkspace):
            roots += self.trust.administrative_paths()
        return held(roots).metadata

    def _administrative_problem(self, more: int, what: str, *, finishing: bool = False) -> Optional[str]:
        assert self.policy is not None
        share = self.policy.phase.administrative_bytes
        kept = 0 if finishing else RECOVERY_SESSIONS * session_record_bytes()
        have = self.administrative()
        if have + more + kept <= share:
            return None
        return f"administrative metadata: {what} needs {more} bytes, {have} are used and {kept} kept for recovery, at most {share}"

    def unused_metadata(self, roots: Sequence[Path]) -> int:
        """Reserved or charged metadata that lies on no disk yet: room for a recovery, which gets no reservation of its own.
        ``roots`` hold everything outside this location; each file counts once."""
        homes = [self.trust.accounting_root / "technical" / k for k in {self.plan.execution_id, *self._members()}]
        there = held([self.campaign_root, *homes, *(self.trust.accounting_root / h.name / "registration.json" for h in homes),
                      *roots, *self.administrative_roots]).metadata
        return sum(v[1] for v in self._metadata.values()) + sum(o.metadata for o in self._overheads.values()) - (
            there - self.administrative())

    def admit_administrative(self, n: int, what: str) -> None:
        """Before a report, a comparison or a decision is kept. Without a policy nothing is bounded here."""
        problem = None if self.policy is None else self._administrative_problem(n, what)
        if problem:
            raise CampaignRefused(problem)

    def _may_open(self, take_over: Optional[str]) -> None:
        """A session record is written before anything is replayed, so its room is established first. What is kept for
        recovery opens sessions that finish earlier work; whether they may start any is decided at each admission."""
        if self.policy is None:
            return
        if take_over is not None and len(take_over) > REASON_CHARACTERS:
            raise CampaignRefused(f"a session states its reason in at most {REASON_CHARACTERS} characters")
        new = session_record_bytes()
        if self.plan.execution_id not in self._members():
            new += record_bytes({"number": 999_999, "execution_id": self.plan.execution_id, "plan_id": self.plan.plan_id,
                                 "approval": self.approval.model_dump(mode="json")}) + 2 * 4096
        problem = self._administrative_problem(new, "another session", finishing=self.accounting_only or take_over is not None)
        if problem:
            raise CampaignRefused(problem)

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
            approval = read_approval(d["approval"])
            if type(approval) is not type(self.approval):
                raise CampaignRefused("a member of this campaign was authorized under the other governance; owner review required")
            plan = approval.plan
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
            if "reported" in d:
                machine, *told = d["reported"]
                if machine != reserve["detail"].get("allocation_id") or len(told) != 2 or any(type(x) is not int or x < 0 for x in told):
                    out.append("no report about its machine")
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
        machine = self._allocated.get(op.attempts[0].attempt_id)
        told, known = self._seen.get(machine or "", (0, 0)), self._reported.get(machine or "", (0, 0))
        # The settlement returns what was not used, perhaps by another process that never saw this machine. A report that the
        # reservation covered so far is therefore in the same record that makes the return possible (TV-1-P3.1).
        reported = {} if self.policy is None or (told[0] <= known[0] and told[1] <= known[1]) else {"reported": [machine, *told]}
        return json.loads(canonical_json({
            "format": COMMITMENT, "plan_id": d["plan_id"], "number": d["number"], "key": op.key, "session": self._session,
            "campaign_id": self.campaign_id, "execution_id": self.plan.execution_id,
            "execution_plan_sha256": op.attempts[0].execution_plan_sha256, "reservation_sha256": _sha(d),
            "result": {"sha256": result_sha256, "bytes": result_bytes}, "payloads": [dict(p) for p in payloads],
            "settlement": settlement_of(op, results), "sequences": [dict(s) for s in sequences], **reported,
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
                if {**old, "at": None, "reported": None} != {**record, "at": None, "reported": None}:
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
            if self.room is not None:                  # TV-1-P2: its bytes are inside the reservation of the operation
                self.room("reference completion", record_bytes(record))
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
        self._results, self._commits, self._legacy = {}, {}, set()
        self._overheads, self._metadata, self._allocated, self._reported = {}, {}, {}, {}
        self._requested()
        self._executed = {}
        members = self._members()
        self._without_retries = {k for k, d in members.items() if read_approval(d["approval"]).plan.policies.get("automatic_retries") == "disabled"}
        records = {k: self._records_of(k) for k in members}
        for k in members:
            self._commits.update(found := self._commits_of(k, records[k]))
            for machine, *told in (d["reported"] for d in found.values() if "reported" in d):
                _highest(self._reported, machine, *told)
                _highest(self._seen, machine, *told)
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
            amounts = Amounts(**{k: d["amounts"].get(k, 0) for k in LIMIT_DIMENSIONS})
            if kind == "reserve":
                if self.policy is not None and (detail.get("phase"), type(detail.get("metadata"))) != (self.policy.phase.name, int):
                    raise CampaignRefused(f"{d['key']}: session overhead without its phase and its metadata")
                self._overheads[(execution, d["key"])] = Overhead(
                    detail.get("phase"), amounts, detail.get("metadata", 0), detail.get("allocation_id"))
                if detail.get("observed"):             # what the provider had reported in all, whatever is settled later
                    _highest(self._reported, detail["allocation_id"], *detail["observed"])
                    _highest(self._seen, detail["allocation_id"], *detail["observed"])
            else:                                      # the metadata stays charged as it was reserved
                self._overheads[(execution, d["key"])] = self._overheads[(execution, d["key"])]._replace(amounts=amounts)
            return
        metadata = detail.get("metadata") or [None] * len(detail["units"])
        if self.policy is not None and any(type(m) is not int for m in metadata):
            raise CampaignRefused(f"{d['key']}: a record without its metadata; it was made without the enforced limits")
        for raw, m in zip(detail["units"], metadata, strict=True):
            if m is not None:
                k = raw["attempt_id"]
                self._metadata[k] = (m, m) if kind == "reserve" else (self._metadata.get(k, (m, m))[0], m)
            if kind == "reserve":
                self._allocated[raw["attempt_id"]], self._executed[raw["attempt_id"]] = detail.get("allocation_id"), execution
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
            released += [u for u in detail["units"] if self._metadata.get(u["attempt_id"], (0, 0))[1] < self._metadata.get(
                u["attempt_id"], (0, 0))[0]]
            if done or released or detail["commitment_sha256"] or detail["result_sha256"] or not detail["observation"]:
                raise CampaignRefused(f"{key}: settled with an outcome that its execution never committed to")
            return
        said = [(x["state"], x["failure"], x["consumed"], x["references"] if x["state"] == "completed" else None)
                for x in c["settlement"]]
        kept = [(u["state"], u["failure"], {**u["consumed"], "generation_attempts": None, "questions": None},
                 r if u["state"] == "completed" else None) for u, r in zip(detail["units"], detail["references"])]
        said = [(s, f, {**u, "generation_attempts": None, "questions": None}, r) for s, f, u, r in said]
        if self._metadata and [self._metadata[x["attempt_id"]][0] if x.get("metadata") is None else x["metadata"] for x in c["settlement"]
                               if x["attempt_id"] in self._metadata] != [self._metadata[u["attempt_id"]][1] for u in detail["units"]
                                                                         if u["attempt_id"] in self._metadata]:
            raise CampaignRefused(f"{key}: settled with other metadata than its execution committed to")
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
        return total(o.amounts for o in self._overheads.values()) + self._uncovered()

    def overhead_of(self, phase: str) -> Amounts:
        """Session overhead that ``phase`` has to answer for. A record of before TV-1-P2 names no phase: nobody knows
        which one it was, so none may ignore it."""
        return total(o.amounts for o in self._overheads.values() if o.phase in (None, phase)) + self._uncovered()

    def phase_use(self, phase, retry: Optional[bool] = None, *, ahead: Optional[tuple[str, int]] = None
                  ) -> tuple[Amounts, ReferenceWork, int]:
        """(amounts, reference work, metadata) charged to a phase: reservations that nobody settled, unknown use and the
        overhead of its sessions included, and what a provider reported beyond them. ``retry``: one pool; ``None``: both
        together. ``ahead``: see :meth:`_uncovered`."""
        mine = [a for a in self.attempts if a.unit.slot.case_id in phase.case_ids and (retry is None or (a.number == 2) == retry)]
        over = [] if retry else [o for o in self._overheads.values() if o.phase in (None, phase.name)]
        used = total([*(a.charge for a in mine), *(o.amounts for o in over), *([] if retry else [self._uncovered(ahead)])])
        asked = {a.unit.question_id for a in mine if a.number == 1} - {None}
        return (used.model_copy(update={"questions": len(asked)}), sum((self._refs[a.attempt_id] for a in mine), NONE),
                sum(self._metadata.get(a.attempt_id, (0, 0))[1] for a in mine) + sum(o.metadata for o in over))

    def allocation_charges(self, allocation: Optional[str], *, without: Optional[tuple[str, str]] = None) -> Amounts:
        """Everything charged for work and sessions on one allocation of a machine."""
        return total([*(a.charge for a in self.attempts if allocation and self._allocated.get(a.attempt_id) == allocation), *(
            o.amounts for k, o in self._overheads.items() if allocation and o.allocation == allocation and k != without)])

    def _uncovered(self, ahead: Optional[tuple[str, int]] = None, *, only: Optional[str] = None, plain: bool = False) -> Amounts:
        """What providers reported beyond everything charged on the same allocation (TV-1-P2.1), without shared infrastructure that has an
        allowance of its own (:meth:`infrastructure`). Of a report and the charges
        for the same machine the higher one counts, never both, so a settlement that returns a part of its reservation cannot
        take a report back. ``ahead``: (allocation, seconds) of work that begins now, or an ``Ahead``; ``only``: one allocation. Empty without a
        policy. Everything that a provider bills together is compared together (TV-1-P4).
        ``plain``: of ``only`` itself just what was observed, which is all that may be written down as a charge."""
        if self.policy is None:
            return ZERO
        rows = self._rows(ahead, plain=only if plain else None)
        if only is not None:
            return ZERO if only not in rows else ZERO.model_copy(update={
                "gpu_seconds": rows[only].seconds, "money_minor_units": max(self._own(rows, only) - rows[only].charged, 0)})
        money = 0
        apart = self._apart(rows)
        for scope in {r.scope for r in rows.values()} - apart:
            mine = [r for r in rows.values() if r.scope == scope]
            money += max(sum(r.cost for r in mine), max(r.bill for r in mine) + sum(r.ahead for r in mine)) - sum(r.charged for r in mine)
        return ZERO.model_copy(update={"gpu_seconds": sum(r.seconds for r in rows.values()), "money_minor_units": money})

    def _rows(self, ahead: Optional[tuple[str, int]] = None, *, plain: Optional[str] = None) -> dict[str, _Row]:
        """Every machine, disk and volume with a cost, those that nobody observes any more as :mod:`.liabilities` bounds them.
        ``plain``: a machine of which only the observed time is asked for."""
        until = ahead.until if isinstance(ahead, Ahead) else None
        out, now = {}, max(until or self.monitor.now(), self.monitor.now()) if self._liabilities.machines or self._liabilities.volumes else None
        storage = {} if now is None else self._liabilities.storage(now, self._current)
        for k in sorted({*self._seen, *self._liabilities.machines, *storage}):
            (s, m), charged = self._seen.get(k, (0, 0)), self.allocation_charges(k)
            have = charged.money_minor_units or 0
            if k in self._liabilities.volumes or k in storage:
                scope, price = storage[k]
                out[k] = _Row(scope, 0, price, have, m, 0)
                continue
            if now is not None and k not in (self._current, plain):
                s = max(s, self._liabilities.seconds(k, now))
            more = ahead[1] if ahead and ahead[0] == k else 0
            price = (self._price(s, k) + self._price(more, k) if until is None else self._price(s + more, k)) + self._fixed(k)
            seconds = 0 if self._liabilities.without_accelerator(k) else s + more                      # money only (TV-1-P6)
            out[k] = _Row(self._liabilities.scope(k), max(seconds - (charged.gpu_seconds or 0), 0), price, have, m, self._price(more, k))
        return out

    def _apart(self, rows: Mapping[str, _Row]) -> set[str]:
        """The volumes among ``rows`` that no phase pays for."""
        return {k for k in rows if k in self._liabilities.volumes and self._liabilities.volumes[k].used_by == SHARED} if shared_allowance(self.policy) else set()

    def infrastructure(self, ahead: Optional[tuple[str, int]] = None) -> int:
        """What shared volumes have cost, or will have cost when ``ahead`` has passed: the higher of price and bill of each one."""
        rows = {} if not shared_allowance(self.policy) else self._rows(ahead)
        return sum(max(rows[k].cost, rows[k].bill) for k in self._apart(rows))

    @staticmethod
    def _own(rows: Mapping[str, _Row], k: str) -> int:
        """What ``k`` costs of its scope: its own price, or what the common bill leaves for it, whichever is higher."""
        r = rows[k]
        mine = {x: y for x, y in rows.items() if y.scope == r.scope}
        return max(r.price, max(y.bill for y in mine.values()) + r.ahead - sum(y.cost for x, y in mine.items() if x != k))

    def _fixed(self, allocation: str) -> int:
        """The charges beside the hours. Those of an earlier machine are the ones that its own quotation named."""
        known = self._liabilities.machines.get(allocation)
        now = 0 if self.quote is None or self.quote.unknown else self.quote.surcharge_at(self._rate(allocation) or 0)
        if known is None or known.fixed is None:
            return now
        ours, then = not isinstance(self.quote, AllocationQuote) or self.quote.allocation_id == allocation, self._liabilities.fixed(allocation, self._rate(allocation)) or 0
        return max(then, now) if ours and allocation == self._current else then

    def _price(self, seconds: int, allocation: Optional[str] = None) -> int:
        """The approved ceiling, or for the hours of ``allocation`` the higher price that its provider stated (TV-1-P5.1, FO12). The ceiling is
        the price of an H200; a Pod without an accelerator costs the price that was stated about it (TV-1-P6)."""
        assert self.policy is not None
        if self._liabilities.without_accelerator(allocation) and (rate := self._rate(allocation)):
            return -(-seconds * rate // 3600)
        return self.policy.profile.limits.money(seconds, self._rate(allocation))

    def _rate(self, allocation: Optional[str]) -> Optional[int]:
        """The highest hourly price that was ever stated about this machine, in the records or to this process. A later lower one takes nothing back."""
        if allocation is None:
            return None
        return max((x for x in (self._liabilities.observed_rate(allocation), self._rates.get(allocation), self._rates.get(self._liabilities.scope(
            allocation))) if x is not None), default=None)

    def _note(self, seen: Observation) -> None:
        """Remember the highest figures of an allocation. A figure that nobody knows adds nothing and removes nothing."""
        if self.policy is not None and seen.price is not None:
            self._keep_price(*seen.price)
        if self.policy is not None and seen.allocation:
            _highest(self._seen, seen.allocation, seen.known("allocated_seconds") or 0, seen.known("billed_minor_units") or 0)
            if seen.lifecycle is not None:
                self._current, rate = seen.allocation, observed_rate(self.quote, seen)
                if rate is not None:
                    self._rates[seen.allocation] = max(rate, self._rates.get(seen.allocation, 0))
                self._keep_machine(seen)

    def _keep_price(self, pod: str, rate: int) -> None:
        """An answer that gives the price of a Pod and no valid beginning: it counts for every life of this Pod (TV-1-P5.1). It is written also
        below the ceiling, which has to cover the storage that is billed beside it as well."""
        ours = self.quote if isinstance(self.quote, AllocationQuote) and self.quote.allocation_id.split("@")[0] == pod else None
        beside = max([(ours and ours.storage_minor_units_per_hour) or 0, *(m.beside for m in self._liabilities.machines.values() if m.scope == pod)])
        known, self._rates[pod] = self._liabilities.prices.get(pod, 0), max(rate + beside, self._rates.get(pod, 0))
        if rate > known and isinstance(self.trust, ResearcherWorkspace):
            record_consumption(self.trust.directory, plan_sha256=self.configuration.plan_sha256, allocation_id=pod, figures=dict.fromkeys(FIGURES),
                               at=self.monitor.now(), price={"scope": pod, "observed_minor_units_per_hour": rate}, campaign_id=self.campaign_id,
                               observed_by=self.plan.execution_id)
            self._requested()

    def _keep_machine(self, seen: Observation) -> None:
        """When a machine began, until when it can run and what an hour costs, before anybody loses sight of it: also one that appeared while
        this process ran, a shutdown that was moved or removed, and a price above everything that is counted already."""
        about, known = machine_terms(self.quote, self.policy.phase, seen), self._liabilities.machines.get(seen.allocation or "")          # type: ignore[union-attr]
        if about is None or not isinstance(self.trust, ResearcherWorkspace):
            return
        until = about["bounded_until"] and datetime.fromisoformat(about["bounded_until"])
        rate, ceiling = observed_rate(self.quote, seen) or 0, self.policy.profile.limits.money_minor_units_per_hour                          # type: ignore[union-attr]
        quoted = ceiling if self.quote is None or self.quote.unknown else min(self.quote.rate, ceiling)
        counted = max(quoted, self._liabilities.observed_rate(seen.allocation or "") or 0)
        if known is not None and known.bounded_until == until and rate <= counted:
            return
        record_consumption(self.trust.directory, plan_sha256=self.configuration.plan_sha256, allocation_id=str(seen.allocation), figures={
            "allocated_seconds": seen.known("allocated_seconds"), "billed_minor_units": seen.known("billed_minor_units"), "fixed_minor_units": None},
            at=self.monitor.now(), machine=about, campaign_id=self.campaign_id, observed_by=self.plan.execution_id)
        self._requested()

    def _machine_problems(self, seen: Observation) -> list[str]:
        """The quotation against the machine that was just seen."""
        return ([NOT_ACCELERATED] if self._liabilities.without_accelerator(seen.allocation) else []) + (allocation_problems(self.quote, seen, self.monitor.now()) if self._rented else []) + (
            self._liabilities.unpriced(self.monitor.now(), self._current) if self._liabilities.machines else []) + self._volume_problems() + (
            self._exposure_problems(seen))

    def _volume_problems(self) -> list[str]:
        """Who pays for a volume was said when it was first recorded; another word later would move its cost (TV-1-P5, FO8)."""
        v = volume_terms(self.quote) if self._rented else None
        known = None if v is None else self._liabilities.volumes.get(v[0])
        if v is None or known is None or v[1].get("used_by") in (None, known.used_by):
            return []
        return [f"{v[0]} is recorded as used by {known.used_by}; the quotation says {v[1]['used_by']}"]

    def unsafe(self, seen: Observation) -> list[str]:
        """All that is wrong with a rented machine in one look, for a look that reserves nothing (TV-1-P4.1, R1)."""
        return seen.against(self.terms) + self._machine_problems(seen) if self._rented and self.policy is not None else []

    def _exposure_problems(self, seen: Observation) -> list[str]:
        """Whether the limits also hold if this process ends now and only the independent shutdown is left (TV-1-P4.1, D4). The machine is
        looked at as if it had run until then: of its time and everything charged on it the higher counts, so a reservation that
        lies inside this time is not added to it. Other machines, disks and volumes cost what they will have cost by then. It is a
        condition and no charge: nothing of it is written down."""
        ahead = exposure_of(self.quote, seen) if self._rented and self.policy is not None else None
        if ahead is None:
            return []
        self._note(seen)
        whole = (seen.known("allocated_seconds") or 0) + ahead.seconds                    # beside the highest time that any look found
        ahead = ahead._replace(seconds=max(whole - self._seen[ahead.allocation][0], 0))
        return [f"{EXPOSED}, {ahead.seconds} s would follow: {x}" for x in self._exceeded(ahead)]

    def _exceeded(self, ahead: Optional[tuple[str, int]] = None, *, ended: bool = True) -> list[str]:
        """Signed limits on time and money that the charges and the reports are above. Before further work the time that is kept
        for the shutdown has to be free too; work that has ended may have used a limit exactly."""
        assert self.policy is not None
        phase, out = self.policy.phase, []
        extra, dimensions = self._uncovered(ahead), ("gpu_seconds", "money_minor_units")
        kept = {"gpu_seconds": phase.protected_seconds, "money_minor_units": self._price(phase.protected_seconds, self._current)}
        for retry, name in ((False, "primary"), (True, "retry")):
            used, limit = self.phase_use(phase, retry, ahead=ahead)[0], phase.pool(retry).amounts
            campaign = self.configuration.allocation.retry_reserve if retry else self.configuration.allocation.primary
            apart = 0 if retry else shared_allowance(self.policy)                                    # its money is not that of the execution
            whole = total([*(a.charge for a in self.attempts if (a.number == 2) == retry), *([] if retry else [
                *(o.amounts for o in self._overheads.values()), extra])])
            for k in dimensions:
                keep = 0 if ended or retry or not getattr(extra, k) else kept[k]
                if getattr(used, k) + keep > getattr(limit, k):
                    out.append(f"phase {phase.name}, {name}: {k}: {getattr(used, k)} used" + (
                        f" and {keep} kept for the shutdown" if keep else "") + f", at most {getattr(limit, k)}")
                most = (getattr(campaign, k) or 0) - (apart if k == "money_minor_units" else 0)
                if getattr(whole, k) > most:
                    out.append(f"campaign, {name}: {k}: {getattr(whole, k)} used, at most {most}")
        if shared_allowance(self.policy) and (cost := self.infrastructure(ahead)) > shared_allowance(self.policy):
            out.append(f"shared infrastructure: money_minor_units: {cost} used, at most {shared_allowance(self.policy)}")
        signed = self.usage()
        for k in dimensions:
            used_here = signed[k]["settled"] + signed[k]["outstanding"] + getattr(extra, k)
            if used_here > signed[k]["limit"]:
                out.append(f"signed execution: {k}: {used_here} used, at most {signed[k]['limit']}")
        return out

    def consumption_problem(self, seen: Observation, starting: int = 0, ended: bool = False) -> Optional[str]:
        """For the guard of a running operation and before a model is loaded: why the provider's own figures end the work.
        ``starting``: seconds that begin now; ``ended``: the work is done and only has to be within the limits. What no charge
        covers is written down at once, before anybody can end this process. Without a policy nothing is compared."""
        if self.policy is None:
            return None
        self._note(seen)
        mine = self._overheads.get((self.plan.execution_id, f"overhead-{self._session:06d}-session"))
        if mine is None:
            self._remember_now()
            return "the machine time of this session was never reserved"
        if seen.allocation and mine.allocation != seen.allocation:
            self._remember_now()
            return f"the allocation is now {seen.allocation}, the session was reserved on {mine.allocation}"
        ahead = (mine.allocation, starting) if mine.allocation else None
        problems = self._exceeded(ahead, ended=ended)
        self._remember_now()
        other = self._machine_problems(seen)
        if other:
            return "the machine or its price is not what was quoted: " + "; ".join([*other, *problems])
        if problems:
            return "the provider reports consumption beyond the approved limits: " + "; ".join(problems)
        return None

    def _unwritten(self) -> list[str]:
        """Allocations that cost more than everything charged on them, as far as no record says so yet. The fixed charges of the
        quotation are due from the first look at a machine, also while its clock is at zero."""
        out = []
        for allocation, (s, m) in self._seen.items():
            if allocation in self._liabilities.volumes:                                              # its records are those of the consumption
                continue
            more, (rs, rm) = self._uncovered(only=allocation, plain=True), self._reported.get(allocation, (0, 0))
            if (more.gpu_seconds or more.money_minor_units) and (allocation not in self._reported or s > rs or m > rm):
                out.append(allocation)
        return out

    def _remember(self, seen: Observation) -> None:
        """What a machine is known to have cost stays charged whatever is decided about the work, also if only its time or only its
        bill is known: nobody can rely on seeing the same machine again (TV-1-P2.3, R4). The caller holds the accounting."""
        if self.policy is not None:
            self._note(seen)
            self._keep_reports()

    def _reserve_or_remember(self, key: str, need: Amounts, detail: dict, seen: Observation) -> bool:
        """The signed limits refuse here, after every other check. That is a refusal like the others."""
        try:
            return self._reserve(key, need.model_dump(), detail)
        except (LedgerRefused, AuthorizationRefused):
            self._remember(seen)
            raise

    def _remember_now(self) -> None:
        if self._unwritten():                          # nothing is locked or written while the charges cover the reports
            with self._changing():
                self._fresh()
                self._keep_reports()

    def remember_consumption(self, seen: Observation, *, refused: bool) -> None:
        """For a caller that looked before any session exists. If it begins nothing, the figures are written down now; otherwise
        the next decision knows them, also if the provider has become silent by then."""
        if self.policy is not None:
            self._note(seen)
            if refused:
                self._remember_now()

    def _keep(self, seen: Observation) -> None:
        """Write down what a provider reported and nothing covers. The caller holds the accounting (:meth:`_changing`), which cannot
        be taken twice. Without a valid approval nothing new can be reserved; then the settlement of the session carries it,
        and no other work starts either."""
        try:
            self._charge(seen, "reported by the provider")
        except AuthorizationRefused:
            pass

    def _fresh(self) -> None:
        """Another execution of the campaign may have recorded something since."""
        if len(list(self.campaign_root.glob("event-*.json"))) != len(self._events):
            self._repair()
            self._replay()
        else:
            self._requested()

    def _requested(self) -> None:
        """What machines had cost when a researcher requested an execution, also where it was refused before any ledger existed
        (TV-1-P3.1). It is a report like those of a session: of it and the charges on the same allocation the higher counts."""
        if self.policy is None or not isinstance(self.trust, ResearcherWorkspace):
            return
        records = self.trust.consumption(self.configuration.plan_sha256)
        self._liabilities = Liabilities(records)
        for d in records:
            if d.get("price") is not None and not any(d[k] for k in FIGURES):
                continue                               # what an hour costs, and no consumption
            seconds, bill, fixed = (d[k] or 0 for k in ("allocated_seconds", "billed_minor_units", "fixed_minor_units"))
            for table in (self._reported, self._seen):  # the fixed charges are those of the quotation of then
                _highest(table, d["allocation_id"], seconds, max(bill, self._price(seconds) + fixed) if fixed and "machine" not in d else bill)

    # -- admission
    def admission_problems(self, requests: Sequence[UnitRequest], *, realized: Sequence[RealizedSequence] = (),
                           established_by: Optional[str] = None) -> list[str]:
        """Why these units must not start together now. Nothing is recorded."""
        return self._admission_problems(requests, realized, established_by, observe(self.monitor))

    def _admission_problems(self, requests: Sequence[UnitRequest], realized: Sequence[RealizedSequence],
                            established_by: Optional[str], seen: Observation) -> list[str]:
        why = self.stop_reason()
        if why is not None:
            return [why[1]]
        out = missing_safeguards(self.monitor, synthetic=self.authority.synthetic, seen=seen, terms=self.terms) + self._machine_problems(seen)
        out += [f"{r.unit.slot.case_id}: automatic retries are disabled; another attempt needs an owner decision" for r in requests
                if not self._repeatable(r.unit)]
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
                left = self._after_overhead(left)
            out += [f"{name}: {x}" for x in shortfalls(need, left)]
        for p in self.phases:
            mine, before = [r for r in requests if r.unit.slot.case_id in p.case_ids], [
                a for a in attempts if a.unit.slot.case_id in p.case_ids]
            if mine:
                q = {a.unit.question_id for a in before} - {None}
                used = (total(a.charge for a in before) + self.overhead_of(p.name)).model_copy(update={"questions": len(q)})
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
        return out + self._pool_problems(requests, seen)

    def _after_overhead(self, left: Amounts) -> Amounts:
        over = self.overhead + ZERO.model_copy(update={"money_minor_units": shared_allowance(self.policy)})
        return Amounts(**{k: None if getattr(left, k) is None else max(0, getattr(left, k) - getattr(over, k)) for k in LIMIT_DIMENSIONS})

    def _pool_problems(self, requests: Sequence[UnitRequest], seen: Observation) -> list[str]:
        """The phase and the metadata: charged, outstanding, new and what is kept for finishing, against each limit. The room
        for the end of an operation lies inside its own reservation, so an outstanding one protects itself."""
        if self.policy is None:
            return []
        phase, out = self.policy.phase, []
        self._note(seen)
        mine = self._overheads.get((self.plan.execution_id, f"overhead-{self._session:06d}-session"))
        if mine is None:
            out.append("the machine time of this session was never reserved")
        elif mine.allocation != seen.allocation:
            out.append(f"the allocation is now {seen.allocation}, the session was reserved on {mine.allocation}")
        out += [f"{r.unit.slot.case_id}: not a case of {phase.name}" for r in requests if r.unit.slot.case_id not in phase.case_ids]
        out += [f"{r.unit.slot.case_id}: no metadata bound inside its storage" for r in requests if type(r.metadata) is not int or
                not 0 <= r.metadata <= (r.bound.storage_bytes or 0)]
        over = [k for k, (kept, used) in self._metadata.items() if used > kept]
        if over:
            out.append(f"operations wrote more metadata than their bound: {sorted(over)[:3]}; the bounds are no longer believed")
        problem = self._administrative_problem(0, "the campaign")
        out += [problem] if problem else []
        out += [f"known consumption is above a limit: {x}" for x in self._exceeded()]
        if out:
            return out
        asked = {a.unit.question_id for a in self.attempts} - {None}
        for retry in (False, True):
            mine = [r for r in requests if bool(self._units.get(r.unit.unit_id)) == retry]
            if mine:
                need = self._sum(mine, asked).model_copy(update={"questions": 0} if retry else {})
                out += self._pool(need, sum((r.references for r in mine), NONE), sum(r.metadata or 0 for r in mine), retry)
        return out

    def _pool(self, need: Amounts, references: ReferenceWork, metadata: int, retry: bool) -> list[str]:
        assert self.policy is not None
        phase, name = self.policy.phase, "retry" if retry else "primary"
        pool, (used, refs, meta) = phase.pool(retry), self.phase_use(phase, retry)
        kept = ZERO if retry else ZERO.model_copy(update={
            "gpu_seconds": phase.protected_seconds, "money_minor_units": self._price(phase.protected_seconds, self._current),
            "storage_bytes": phase.administrative_bytes})
        whole, share = need + used + kept, 0 if retry else phase.administrative_bytes
        out = fits(f"phase {phase.name}, {name}", {k: getattr(whole, k) for k in LIMIT_DIMENSIONS} | {
            "reference_forwards": refs.forwards + references.forwards, "reference_tokens": refs.tokens + references.tokens,
            "metadata_bytes": meta + metadata + share}, pool.amounts.model_dump() | {
                "reference_forwards": pool.reference_forwards, "reference_tokens": pool.reference_tokens, "metadata_bytes": pool.metadata_bytes})
        everywhere = sum(self._metadata.get(a.attempt_id, (0, 0))[1] for a in self.attempts if (a.number == 2) == retry) + (
            0 if retry else sum(o.metadata for o in self._overheads.values()))
        out += fits(f"campaign, {name}", {"metadata_bytes": everywhere + metadata + share}, {
            "metadata_bytes": self.policy.metadata_limit(retry)})
        return [str(x) for x in out]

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
            seen = observe(self.monitor)
            problems = self._admission_problems(requests, realized, established_by, seen)
            if self.plan.policies.get("technical_execution_sha256") != execution_plan_sha256:
                problems.append("the execution document is not the signed one")
            if problems:
                self._remember(seen)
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
                           tuple(ReferenceWork(*r.references) for r in requests),
                           () if self.policy is None else tuple(int(r.metadata or 0) for r in requests))
            detail = {"units": [a.model_dump(mode="json") for a in attempts], "references": [list(r) for r in op.references],
                      "realized": [r.model_dump(mode="json") for r in realized], "established_by": established_by if realized else
                      None, "allocation_id": seen.allocation, "at": self.monitor.now().isoformat(),
                      **({"metadata": list(op.metadata)} if op.metadata else {})}
            self._reserve_or_remember(op.key, need, detail, seen)
            self._record_event("reserve", op.key)
            self._remember(seen)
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
            "commitment_sha256": _sha(commitment) if commitment else None, "observation": observation, "at": at,
            **({"metadata": [m if r.metadata is None else r.metadata for m, r in zip(op.metadata, results)]} if op.metadata else {})}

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
            self._keep_reports()
            return tuple(done)

    def _keep_reports(self) -> None:
        """Write down every report that no charge covers and no record states, for instance because a settlement returned the part of
        its reservation that covered it."""
        for allocation in self._unwritten():
            self._keep(Observation(Readings(*self._seen[allocation], None, None, None, None, None), allocation, ()))

    # -- machine time that belongs to no unit
    def _phase_of(self, phase: Optional[str]) -> Optional[str]:
        """The phase that a new overhead belongs to. Under a policy the owner signed it."""
        if self.policy is not None:
            known = [self.policy.phase.name]
        else:
            known = [p.name for p in self.phases]
        if phase is None and len(known) == 1:
            return known[0]
        if known and phase not in known:
            raise CampaignRefused(f"not admitted: session overhead belongs to one phase of {known}, not to {phase!r}")
        return phase if known else None

    def _outside(self, seen: Observation) -> Amounts:
        """What the machine cost so far beyond everything charged for it: provisioning, idle time between sessions, fees. A
        clock and a bill are compared with all charges on the same allocation, so no interval counts twice. ``seen`` is the
        look that the caller judged; nothing is read again (TV-1-P2.1, R1). A figure that it lacks is not zero: the highest known
        one counts, and the caller has to refuse what depends on the missing one."""
        assert seen.allocation is not None
        self._note(seen)
        return self._uncovered(only=seen.allocation, plain=True)

    def _charge(self, seen: Observation, evidence: str) -> Amounts:
        """Record what ``seen`` shows beyond all charges on its allocation, also above a limit: what the signed limits still hold
        is reserved, the settlement states all of it. The highest figures stand beside it. Again, it finds only the
        difference. The record pays for its own bytes, not the operation that happens to run."""
        outside = self._outside(seen)
        if not (outside.gpu_seconds or outside.money_minor_units):
            return outside
        assert seen.allocation is not None
        metadata, mark = session_bytes(), self.recorded_bytes
        need = outside + ZERO.model_copy(update={"storage_bytes": metadata})
        key, left = f"overhead-{self._session:06d}-allocation-{len(self._overheads)}", self.usage()
        if self._reserve(key, {k: min(v or 0, left[k]["remaining"]) for k, v in need.model_dump().items()}, {
                "overhead": "allocation", "at": self.monitor.now().isoformat(), "phase": self._phase_of(None), "metadata": metadata,
                "allocation_id": seen.allocation, "observed": list(self._seen[seen.allocation])}):
            self._record_event("reserve", key)
        self._settle(key, need.model_dump(), evidence, {"overhead": key})
        self._record_event("settle", key)
        self.recorded_bytes = mark
        return outside

    def reserve_overhead(self, name: str, *, gpu_seconds: int, money_minor_units: int, phase: Optional[str] = None) -> str:
        """Loading, inspection and idle time of this session, before any of it. It is paid from the primary allocation of the
        campaign and of its phase; a restart, another document or another name of a session pays again."""
        with self._changing():
            self._fresh()
            why = self.stop_reason()
            phase, seen = self._phase_of(phase), observe(self.monitor)
            problems = [why[1]] if why else missing_safeguards(self.monitor, synthetic=self.authority.synthetic, seen=seen, terms=self.terms)
            if self._rented and self.policy is not None and not why:
                problems += shutdown_problems(self.quote, self.policy.phase) + self._machine_problems(seen)
            need = new = ZERO.model_copy(update={"gpu_seconds": gpu_seconds, "money_minor_units": money_minor_units})
            detail = {"overhead": name, "at": self.monitor.now().isoformat()}
            if phase is not None:
                detail["phase"] = phase
            if self.policy is not None and not problems:
                limits: OperationLimits = self.policy.profile.limits
                problems += quote_problems(self.quote, limits, self.policy.phase, synthetic=self.authority.synthetic,
                                           currency=self.configuration.allocation.currency)
                problem = self._administrative_problem(0, "the campaign")
                problems += [problem] if problem else []
                if self.overruns():
                    problems.append(f"work used more than its bound: {sorted(self.overruns())}; the bounds are no longer believed")
                if not problems:
                    allocation, metadata = seen.allocation, session_bytes()
                    outside = self._outside(seen)
                    need = need + outside + ZERO.model_copy(update={"storage_bytes": metadata})
                    detail |= {"metadata": metadata, "allocation_id": allocation, "outside": {
                        k: getattr(outside, k) for k in ("gpu_seconds", "money_minor_units")}}
                    problems += [f"known consumption is above a limit: {x}" for x in self._exceeded()]
                    mine = self._uncovered(only=allocation)          # in the charges already, as reported; once is enough
                    new = need.model_copy(update={k: getattr(need, k) - getattr(mine, k) for k in ("gpu_seconds", "money_minor_units")})
                    problems += self._pool(new, NONE, metadata, False)
            problems += shortfalls(new, self._after_overhead(balances(self.configuration.allocation, self.attempts)[0].remaining))
            for p in self.phases:
                if p.name == phase:
                    used, _, _ = self.phase_use(p)
                    problems += [f"phase {p.name}: {x}" for x in shortfalls(new + used, p.limits)]
            if problems:
                self._remember(seen)                   # no session begins; what the machine cost stays a fact
                raise CampaignRefused("not admitted: " + "; ".join(problems))
            key = f"overhead-{self._session:06d}-{name}"
            if self._reserve_or_remember(key, need, detail, seen):
                self._record_event("reserve", key)
            return key

    def charge_allocation(self, evidence: str) -> Amounts:
        """What the machine cost after the last charge: idle time, the shutdown, a bill that arrives late. It has happened, so
        it is recorded also where it exceeds a limit, and then nothing further is admitted. Called again, it finds only the
        difference; the time that is kept for the shutdown is there for this. A clock or a bill that nobody can read is
        unknown, not zero: the other one is recorded, and the call is refused because the account is not complete."""
        if self.policy is None or self.quote is None:
            raise CampaignRefused("only a campaign with a resource policy and a quotation accounts for a machine")
        with self._changing():
            self._fresh()
            seen = observe(self.monitor)
            unknown = [k for k in ("allocated_seconds", "billed_minor_units") if seen.known(k) is None]
            if len(unknown) == 2:
                self._note(seen)                       # a price can be known where time and bill are not
            outside = self._charge(seen, evidence) if len(unknown) < 2 else ZERO
            if self.terms.calculated_bill and not seen.against(self.terms):
                unknown = [k for k in unknown if k != "billed_minor_units"]      # charged by its price; the reconciliation stays outstanding
            if unknown:
                raise CampaignRefused(f"no source for {' and '.join(unknown)} of allocation {seen.allocation}: the account is not complete; "
                                      f"recorded: {outside.gpu_seconds} s, {outside.money_minor_units} minor units")
            return outside

    def settle_overhead(self, key: str, *, gpu_seconds: int, money_minor_units: int, evidence: str) -> None:
        with self._changing():
            self._fresh()
            use = {"gpu_seconds": gpu_seconds, "money_minor_units": money_minor_units}
            if self.policy is not None:
                if any(d["key"] == key for d in self._load()[1].values()):
                    return                             # the bill may have grown since; the next session charges the difference
                use = self._session_use(key, **use)
            self._settle(key, use, evidence, {"overhead": key})
            if not any(e["kind"] == "settle" and e["key"] == key and e["execution_id"] == self.plan.execution_id
                       for e in self._events):
                self._record_event("settle", key)
            self._keep_reports()                       # the look may have shown another machine

    def _session_use(self, key: str, gpu_seconds: int, money_minor_units: int) -> dict[str, int]:
        """With what lay before the session, and never less than clock and bill of the allocation say. A clock or a bill that
        nobody can read any more is unknown: the reservation stays charged."""
        d = next((d for d in self._load()[0].values() if d["key"] == key), None)
        if d is None:
            raise LedgerRefused(f"{key}: settled without a reservation")
        seen, allocation = observe(self.monitor), d["detail"]["allocation_id"]
        self._note(seen)
        rows = self._rows(plain=allocation)
        highest = self._seen.get(allocation, (0, 0))[0], self._own(rows, allocation) if allocation in rows else 0
        rest = self.allocation_charges(allocation, without=(self.plan.execution_id, key))
        # what was written down since the reservation is a part of the same time, not an addition to it (TV-1-P2.3, S5)
        early = total(o.amounts for (e, k), o in self._overheads.items() if e == self.plan.execution_id and o.allocation == allocation and
                      k.startswith(f"overhead-{d['session']:06d}-allocation-") and self._number(k) > d["number"])
        out = {"storage_bytes": d["amounts"]["storage_bytes"]}
        for i, (k, own, name) in enumerate((("gpu_seconds", gpu_seconds, "allocated_seconds"),
                                            ("money_minor_units", money_minor_units, "billed_minor_units"))):
            known = seen.allocation == allocation and seen.known(name) is not None
            out[k] = max(own + d["detail"]["outside"][k] - (getattr(early, k) or 0), highest[i] - (getattr(rest, k) or 0),
                         0 if known else d["amounts"][k])
        return out

    def _number(self, key: str) -> int:
        return next(n for n, d in self._load()[0].items() if d["key"] == key)

    # -- interruptions
    def open_operations(self) -> list[Operation]:
        """Admitted by this execution and without a recorded outcome."""
        out = []
        settled = {e["key"] for e in self._events if e["kind"] == "settle" and e["execution_id"] == self.plan.execution_id}
        for e in self._events:
            if e["kind"] == "reserve" and e["execution_id"] == self.plan.execution_id and e["key"] not in settled and \
                    "units" in e["detail"]:
                out.append(Operation(e["key"], tuple(map(UnitAttempt.model_validate, e["detail"]["units"])),
                                     tuple(ReferenceWork(*r) for r in e["detail"]["references"]), tuple(e["detail"].get("metadata") or ())))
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
            begun, now = datetime.fromisoformat(reserve["detail"]["at"]), self.monitor.now()
            try:
                told = self.monitor.events() or ()
            except Exception:  # noqa: BLE001
                if reserve["session"] != self._session:
                    raise                              # a recovery loses nothing by waiting for the source
                told = ()                              # only this process knows what was used and when the work last went on (TV-1-P2.2, S2)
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

    def _repeatable(self, unit: LogicalUnit) -> bool:
        """Whether an automatic retry is enabled at all: neither the launch of the first attempt nor this one disabled it. A first
        attempt is no retry."""
        first = self._units.get(unit.unit_id, {}).get(1)
        return first is None or not {self._executed[first.attempt_id], self.plan.execution_id} & self._without_retries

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
        if len(mine) == 1 and last.failure in TRANSIENT_FAILURES and self._repeatable(unit):
            return "automatic retry"
        return "refused: needs an owner decision"

    def report(self) -> dict[str, Any]:
        primary, reserve = balances(self.configuration.allocation, self.attempts)
        first, again = self.references_charged
        return {"campaign_id": self.campaign_id, "configuration_sha256": self.configuration.sha256,
                "events": len(self._events), "attempts": len(self.attempts),
                "states": {s: sum(a.state == s for a in self.attempts) for s in ("reserved", "completed", "failed")},
                "primary": primary.model_dump(mode="json"), "retry_reserve": reserve.model_dump(mode="json"),
                "overhead": self.overhead.model_dump(mode="json"), "results_without_commitment": len(self._legacy),
                "references": {"first": list(first), "retries": list(again), "limit": list(self.configuration.reference_limit)},
                **({} if self.policy is None else {"resources": self.resources()}),
                **({} if not (self._liabilities.machines or self._liabilities.volumes) else {"expenditure": self.expenditure()})}

    def expenditure(self) -> dict[str, Any]:
        """Calculated beside observed for everything that a provider bills together (PM7, PM9). ``retained`` is what counts."""
        rows, out = self._rows(), {}
        for scope in sorted({r.scope for r in rows.values()}):
            mine = {k: r for k, r in rows.items() if r.scope == scope}
            bill = max(r.bill for r in mine.values())
            known = self._liabilities.lives(scope) or scope in self._liabilities.volumes
            lacks = self._liabilities.outstanding(scope) if known else ["a known beginning"]
            out[scope] = {"parts": {k: {"calculated_minor_units": r.price, "charged_minor_units": r.charged} for k, r in sorted(mine.items())},
                          "calculated_minor_units": sum(r.price for r in mine.values()), "charged_minor_units": sum(r.charged for r in mine.values()), "observed_minor_units": bill or None,
                          "retained_minor_units": max(sum(r.cost for r in mine.values()), bill),
                          "basis": "observed bill" if bill > sum(r.cost for r in mine.values()) else "calculated price and reservations",
                          "reconciliation": "confirmed" if not lacks else "outstanding", "lacks": lacks,
                          "not_released": self._liabilities.unreleased(scope) if known else lacks,
                          "relied_on": self._liabilities.final.get(scope)}
            if scope not in self._liabilities.volumes:
                ceiling = self.policy.profile.limits.money_minor_units_per_hour if self.policy is not None else 0
                if self._liabilities.without_accelerator(scope):                                     # the ceiling of an H200 says nothing about it
                    ceiling = 0
                out[scope]["price_per_hour"] = {k: {"approved_ceiling": ceiling, "observed": self._rate(k), "counted": max(ceiling, self._rate(k) or 0)}
                                                for k in sorted(mine) if not k.endswith(STOPPED)}
            if scope in self._liabilities.volumes:
                out[scope]["paid_by"] = "shared infrastructure" if scope in self._apart(rows) else (
                    self._liabilities.volumes[scope].used_by or (self.policy.phase.name if self.policy is not None else None))
        accounting = accounting_of(self.quote)
        return {"accounting_sha256": None if accounting is None else accounting.sha256, "scopes": out, "outstanding": sorted(k for k, v in out.items() if v["lacks"])}

    def resources(self) -> dict[str, Any]:
        """The phase and the metadata by pool: limit, charged, of that outstanding, kept for finishing, available."""
        assert self.policy is not None
        phase, out = self.policy.phase, {}
        open_ = {a.attempt_id for a in self.attempts if a.state == "reserved"}
        for retry, name in ((False, "primary"), (True, "retry")):
            pool, (used, refs, meta) = phase.pool(retry), self.phase_use(phase, retry)
            kept = 0 if retry else phase.administrative_bytes
            held_open = sum(v[0] for k, v in self._metadata.items() if k in open_ and any(
                a.attempt_id == k and (a.number == 2) == retry for a in self.attempts))
            out[name] = {"limits": pool.amounts.model_dump(mode="json"), "charged": used.model_dump(mode="json"),
                         "references": {"limit": list(pool.references), "charged": list(refs)},
                         "metadata": {"limit": pool.metadata_bytes, "charged": meta, "of_that_outstanding": held_open, "kept": kept,
                                      "available": max(pool.metadata_bytes - meta - kept, 0), "overrun": max(meta + kept - pool.metadata_bytes, 0)}}
        return {"phase": phase.name, "policy_sha256": self.policy.sha256, "pools": out, "administrative_bytes": self.administrative(),
                "administrative_limit": phase.administrative_bytes,
                "overhead": self.overhead_of(phase.name).model_dump(mode="json"), "sessions": len(self._overheads),
                **({} if not shared_allowance(self.policy) else {"shared_infrastructure": {
                    "limit_minor_units": shared_allowance(self.policy), "charged_minor_units": self.infrastructure()}})}
