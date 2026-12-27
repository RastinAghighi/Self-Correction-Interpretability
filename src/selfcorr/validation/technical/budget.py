"""Allocations, retry units and pure accounting for a technical campaign (TV-I2.1; RT1-RT10, RCX foundation).

Corrected before the first runner: attempts are counted per slot of the frozen plan (:mod:`.work`), generation attempts
and questions are derived instead of stated, and only the approved dimensions follow the 90/10 rule.

The dimensions are the seven that owner-signed plans limit. ``None`` is UNRESOLVED everywhere: it is never zero and
never unlimited, and nothing with an unresolved bound can be admitted. Nothing here measures, reserves, bills or
stops anything; a later runner has to apply these rules to a durable ledger.

The earlier planning estimates contain no retry. They keep that meaning and their identities;
:class:`RetryAwareEstimate` is a separate figure beside them."""

from __future__ import annotations

from typing import Iterable, Literal, Optional, Sequence

from pydantic import Field, model_validator

from ...contracts.base import ContractModel
from ...contracts.common import NonNegStrictInt, PosStrictInt, Sha256Hex
from ...contracts.execution_plan import LIMIT_DIMENSIONS, PlanLimits
from ...errors import SafetyGateError, SchemaError
from ...storage.ids import content_digest
from .accounting import ResourceBasis, execution_ceiling
from .reference import ReferenceWork
from .work import LogicalUnit, PlannedWork, RealizedSequence, distinct_questions

GIB = 2**30


class Amounts(ContractModel):
    """One value per authorized dimension. A sum with an unresolved part is unresolved."""

    questions: Optional[NonNegStrictInt] = None
    generation_attempts: Optional[NonNegStrictInt] = None
    generated_tokens: Optional[NonNegStrictInt] = None
    storage_bytes: Optional[NonNegStrictInt] = None
    gpu_seconds: Optional[NonNegStrictInt] = None
    external_calls: Optional[NonNegStrictInt] = None
    money_minor_units: Optional[NonNegStrictInt] = None

    @property
    def unresolved(self) -> list[str]:
        return [k for k in LIMIT_DIMENSIONS if getattr(self, k) is None]

    def __add__(self, other: "Amounts") -> "Amounts":
        return Amounts(**{k: None if None in (a := (getattr(self, k), getattr(other, k))) else sum(a)
                          for k in LIMIT_DIMENSIONS})

    def limits(self, currency: Optional[str]) -> PlanLimits:
        """The form an owner-signed plan needs; refused while anything is unresolved."""
        if self.unresolved:
            raise SafetyGateError(f"unresolved amounts are no limits: {self.unresolved}")
        return PlanLimits(**self.model_dump(), currency=currency if self.money_minor_units else None)


assert tuple(Amounts.model_fields) == LIMIT_DIMENSIONS
ZERO = Amounts(**{k: 0 for k in LIMIT_DIMENSIONS})


def total(items: Iterable[Amounts]) -> Amounts:
    out = ZERO
    for x in items:
        out = out + x
    return out


def shortfalls(need: Amounts, available: Amounts) -> list[str]:
    """Why ``need`` does not fit. An unresolved need never fits; an unresolved limit admits exactly nothing."""
    out = []
    for k in LIMIT_DIMENSIONS:
        n, a = getattr(need, k), getattr(available, k)
        if n is None:
            out.append(f"{k}: the bound is unresolved")
        elif a is None and n:
            out.append(f"{k}: the limit is unresolved")
        elif a is not None and n > a:
            out.append(f"{k}: {n} needed, {a} available")
    return out


# 90% primary, 10% retry reserve (RCX3). Questions and generation attempts are counts with their own approval: a retry
# repeats a question it was given and is one more attempt, so a percentage says nothing about them.
SPLIT_90_10 = ("generated_tokens", "storage_bytes", "gpu_seconds", "money_minor_units")


class CampaignAllocation(ContractModel):
    """The primary allocation and the ONE retry reserve that all phases and references share (RT8)."""

    primary: Amounts
    retry_reserve: Amounts
    currency: Optional[str] = None

    @model_validator(mode="after")
    def _check(self) -> "CampaignAllocation":
        for k in LIMIT_DIMENSIONS:
            a, r = getattr(self.primary, k), getattr(self.retry_reserve, k)
            if (a is None) != (r is None):
                raise ValueError(f"{k}: primary allocation and reserve are resolved together")
            if k in SPLIT_90_10 and a is not None and 9 * r != a:           # 10% of the total, so 9 to 1; no rounding is hidden
                raise ValueError(f"{k}: the reserve is 10% of the total allocation")
        if self.primary.external_calls or self.retry_reserve.external_calls:
            raise ValueError("no external inference or judge call is approved")
        if self.retry_reserve.questions:
            raise ValueError("a retry repeats its question; the reserve holds none")
        if bool(self.primary.money_minor_units) != (self.currency is not None):
            raise ValueError("a monetary allocation names its currency, and only then")
        return self

    @property
    def total(self) -> Amounts:
        return self.primary + self.retry_reserve

    @property
    def sha256(self) -> str:
        return content_digest(self.model_dump(mode="json"))


# Approved with TV-I2. Questions and attempts have no approved campaign figure: they stay unresolved and admit nothing.
CAMPAIGN = CampaignAllocation(
    primary=Amounts(generated_tokens=900_000, storage_bytes=450 * GIB, gpu_seconds=18 * 3600, external_calls=0,
                    money_minor_units=13_500),
    retry_reserve=Amounts(generated_tokens=100_000, storage_bytes=50 * GIB, gpu_seconds=2 * 3600, external_calls=0,
                          money_minor_units=1_500), currency="USD")

class PhaseLimit(ContractModel):
    """What one phase or operation may use at most, retries included. It narrows the campaign and adds nothing to it."""

    name: str = Field(min_length=1)
    case_ids: tuple[str, ...] = Field(min_length=1)
    limits: Amounts


# -- work, by what it is ----------------------------------------------------------------------------------------------

WorkKind = Literal["natural_prompt_tokens", "controlled_context_tokens", "sampled_tokens", "controlled_feed_tokens",
                   "reference_tokens", "reference_forwards", "dense_capture_bytes", "cumulative_written_bytes",
                   "retained_bytes", "temporary_peak_bytes", "live_peak_bytes"]
# What a kind of work is charged to. Written bytes are cumulative and never given back; a peak is a condition on the
# device, not consumption. Everything that is charged to nothing still costs GPU time and stays visible.
CHARGED_TO: dict[str, Optional[str]] = {
    "natural_prompt_tokens": None, "controlled_context_tokens": None, "sampled_tokens": "generated_tokens",
    "controlled_feed_tokens": "generated_tokens", "reference_tokens": None, "reference_forwards": None,
    "dense_capture_bytes": None, "cumulative_written_bytes": "storage_bytes", "retained_bytes": None,
    "temporary_peak_bytes": None, "live_peak_bytes": None}
PEAKS = ("temporary_peak_bytes", "live_peak_bytes")
FIGURES = ("planned", "conservative_bound", "reserved", "consumed")


class Work(ContractModel):
    """One figure about one kind of work; ``None`` when nobody established it."""

    kind: WorkKind
    figure: Literal["planned", "conservative_bound", "reserved", "consumed"]
    value: Optional[NonNegStrictInt]
    source: str = Field(min_length=1)


def combine(items: Sequence[Work]) -> dict[str, Optional[int]]:
    """Per kind; sums for cumulative work, the maximum for peaks. Figures of different meaning are never mixed."""
    if len({w.figure for w in items}) > 1:
        raise SchemaError("planned, bounded, reserved and consumed work are not added up")
    out: dict[str, Optional[int]] = {}
    for w in items:
        if w.kind not in out:
            out[w.kind] = w.value
        elif out[w.kind] is None or w.value is None:
            out[w.kind] = None
        else:
            out[w.kind] = max(out[w.kind], w.value) if w.kind in PEAKS else out[w.kind] + w.value    # type: ignore[operator]
    return out


def charged(items: Sequence[Work], **known: Optional[int]) -> Amounts:
    """The authorized dimensions of these items. A dimension without any item is unresolved unless ``known`` says."""
    work, out = combine(items), dict(known)
    for dim in {d for d in CHARGED_TO.values() if d}:
        parts = [v for k, v in work.items() if CHARGED_TO[k] == dim]
        if parts:
            if dim in known:
                raise SchemaError(f"{dim} is given twice")
            out[dim] = None if None in parts else sum(parts)                                         # type: ignore[arg-type]
    return Amounts(**out)


# -- logical units and attempts ------------------------------------------------------------------------------------------

# Documented infrastructure interruptions that leave the work itself unquestioned (RT2). Everything else needs the owner:
# memory exhaustion and unknown exceptions are not shown to be transient, and capture, storage and checksum failures
# concern integrity (RT3).
TRANSIENT_FAILURES = ("hardware_fault", "process_interrupted", "infrastructure_timeout")
FailureClass = Literal["hardware_fault", "process_interrupted", "infrastructure_timeout", "out_of_memory",
                       "runtime_exception", "capture_failure", "storage_write_failure", "checksum_failure",
                       "context_limit_misconfiguration", "numerical", "scientific", "integrity", "evidence",
                       # TV-I2.2: an execution that was stopped on purpose is no interruption of the infrastructure
                       "owner_stop", "authorization_ended", "resource_ceiling", "execution_time_limit"]


def attempt_id(unit: LogicalUnit, number: int) -> str:
    """Bound to the slot, to everything computed there, and to the number."""
    return "tatt_" + content_digest({"unit": unit.unit_id, "provenance": unit.provenance_sha256, "attempt": number})[:24]


class UnitAttempt(ContractModel):
    """The state of one physical attempt. ``reserved`` is the conservative bound it was admitted with; ``consumed``
    replaces it in the accounting only once it is completely known. Whether it was a generation attempt follows from
    the unit, and questions are counted once per campaign from the units, so neither can be understated here."""

    schema_version: Literal[2] = 2
    unit: LogicalUnit
    execution_plan_sha256: Sha256Hex                   # the PretrainedExecutionPlan it ran under
    number: PosStrictInt
    attempt_id: str
    retries_attempt_id: Optional[str] = None
    state: Literal["reserved", "failed", "completed"]
    failure: Optional[FailureClass] = None
    failure_evidence_sha256: Optional[Sha256Hex] = None
    reserved: Amounts
    consumed: Optional[Amounts] = None

    @model_validator(mode="after")
    def _check(self) -> "UnitAttempt":
        if self.number > 2:
            raise ValueError("one automatic retry at most; further attempts are an owner decision (RT1, RT10)")
        if self.attempt_id != attempt_id(self.unit, self.number):
            raise ValueError("attempt_id is derived from the logical unit and the attempt number")
        if self.retries_attempt_id != (attempt_id(self.unit, 1) if self.number == 2 else None):
            raise ValueError("a retry, and only a retry, names the original attempt")
        for v in (self.failure, self.failure_evidence_sha256):       # each by itself: half a failure is none
            if (self.state == "failed") != (v is not None):
                raise ValueError("a failed attempt, and only that, keeps its failure class and evidence")
        if (self.state == "reserved") != (self.consumed is None):
            raise ValueError("a finished attempt reports what it consumed, unresolved parts as such")
        n = self.unit.generation_attempts
        if self.reserved.generation_attempts != n or (self.consumed is not None and
                                                      self.consumed.generation_attempts not in (None, n)):
            raise ValueError(f"this unit counts as {n} generation attempts, whatever its outcome")
        if self.reserved.questions != 0 or (self.consumed is not None and self.consumed.questions not in (None, 0)):
            raise ValueError("questions are counted from the units, never stated by an attempt")
        return self

    @property
    def charge(self) -> Amounts:
        """Consumption where it is known and the reservation where it is not (RT7)."""
        if self.consumed is None:
            return self.reserved
        return Amounts(**{k: getattr(self.reserved if getattr(self.consumed, k) is None else self.consumed, k)
                          for k in LIMIT_DIMENSIONS})


class Balance(ContractModel):
    outstanding: Amounts                               # reservations of attempts that have not finished
    charged: Amounts                                   # everything, the outstanding reservations included
    remaining: Amounts                                 # unresolved where the limit or a charge is
    overdrawn: tuple[str, ...]


def _history(attempts: Sequence[UnitAttempt]) -> dict[str, dict[int, UnitAttempt]]:
    """Attempts by unit, from an append-only history of one campaign. Everything that could shorten it or make used work
    look new is refused: duplicates, gaps, a retry before its original, and other content at the same slot."""
    out: dict[str, dict[int, UnitAttempt]] = {}
    for a in attempts:
        a = UnitAttempt.model_validate(a.model_dump(mode="json"))
        unit = a.unit.unit_id
        mine = out.setdefault(unit, {})
        first = mine.get(1)
        if first is not None and first.unit != a.unit:
            raise SchemaError(f"{unit}: other plan, input, seed or configuration at a slot that was already attempted "
                              "(RT6, RT10)")
        if a.number in mine:
            raise SchemaError(f"{a.attempt_id} is recorded twice")
        if a.number == 2:
            if first is None:
                raise SchemaError(f"{unit}: a retry without its original attempt before it")
            if first.state != "failed" or first.failure not in TRANSIENT_FAILURES:
                raise SchemaError(f"{unit}: retried although the original attempt had no transient failure")
        mine[a.number] = a
    if len({m[1].unit.slot.campaign_id for m in out.values()}) > 1:
        raise SchemaError("the history mixes campaigns")
    return out


def _used(attempts: Sequence[UnitAttempt], *, reserved: bool = False) -> Amounts:
    """The sum, with every distinct question counted once and never for a retry."""
    known = total(a.reserved if reserved else a.charge for a in attempts)
    return known.model_copy(update={"questions": distinct_questions(a.unit for a in attempts if a.number == 1)})


def history_problems(attempts: Sequence[UnitAttempt], work: PlannedWork,
                     realized: Sequence[RealizedSequence] = ()) -> list[str]:
    """Why a replayed history does not consist of planned work of ``work``. A malformed history raises."""
    return [p for mine in _history(attempts).values() for p in work.problems(mine[1].unit, realized)]


def balances(allocation: CampaignAllocation, attempts: Sequence[UnitAttempt]) -> tuple[Balance, Balance]:
    """(primary, retry reserve) over the whole campaign. First attempts, failed ones included, use the primary
    allocation; retries use the shared reserve. Neither pays for the other."""
    known = [a for mine in _history(attempts).values() for a in mine.values()]

    def of(limit: Amounts, mine: list[UnitAttempt]) -> Balance:
        used, left, over = _used(mine), {}, []
        for k in LIMIT_DIMENSIONS:
            n, u = getattr(limit, k), getattr(used, k)
            left[k] = None if n is None or u is None else max(n - u, 0)
            if n is not None and u is not None and u > n:
                over.append(k)
        return Balance(outstanding=_used([a for a in mine if a.state == "reserved"], reserved=True), charged=used,
                       remaining=Amounts(**left), overdrawn=tuple(over))

    return (of(allocation.primary, [a for a in known if a.number == 1]),
            of(allocation.retry_reserve, [a for a in known if a.number == 2]))


def _need(unit: LogicalUnit, bound: Amounts, before: Sequence[UnitAttempt]) -> Amounts:
    """``bound`` with the derived counts: one attempt if the unit generates, one question if it is new here."""
    seen = {a.unit.question_id for a in before} - {None}
    return bound.model_copy(update={"generation_attempts": unit.generation_attempts,
                                    "questions": distinct_questions([unit], seen)})                    # type: ignore[arg-type]


def _phase_problems(unit: LogicalUnit, bound: Amounts, attempts: Sequence[UnitAttempt],
                    phases: Sequence[PhaseLimit]) -> list[str]:
    case, out = unit.slot.case_id, []
    own = [p for p in phases if case in p.case_ids]
    if phases and not own:
        return [f"{case}: no phase limit names this case"]
    for p in own:
        mine = [a for a in attempts if a.unit.slot.case_id in p.case_ids]
        out += [f"phase {p.name}: {x}" for x in shortfalls(_need(unit, bound, mine) + _used(mine), p.limits)]
    return out


def attempt_problems(unit: LogicalUnit, bound: Amounts, attempts: Sequence[UnitAttempt],
                     allocation: CampaignAllocation, work: PlannedWork, phases: Sequence[PhaseLimit] = (),
                     realized: Sequence[RealizedSequence] = ()) -> list[str]:
    """Why the next attempt of ``unit`` must not be admitted. ``bound`` is its complete conservative bound; the counts
    of attempts and questions are derived, and a different statement about them is a problem. This is a necessary
    condition: an empty answer is no authorization."""
    unit = LogicalUnit.model_validate(unit.model_dump(mode="json"))
    history = _history(attempts)
    mine = history.get(unit.unit_id, {})
    primary, reserve = balances(allocation, attempts)
    out = [f"overdrawn: {k}" for k in (*primary.overdrawn, *reserve.overdrawn)]
    out += work.problems(unit, realized) + [f"history: {p}" for p in history_problems(attempts, work, realized)]
    if any(m[1].unit.slot.campaign_id != unit.slot.campaign_id for m in history.values()):
        out.append("the history belongs to another campaign")
    if bound.generation_attempts not in (None, unit.generation_attempts):
        out.append(f"the unit counts as {unit.generation_attempts} generation attempts, not {bound.generation_attempts}")
    if bound.questions not in (None, 0):
        out.append("questions are counted from the units, never stated by a caller")
    out += _phase_problems(unit, bound, attempts, phases)
    need = _need(unit, bound, attempts)
    if 1 in mine and mine[1].unit != unit:
        out.append("other plan, input, seed or configuration at a slot that was already attempted (RT6, RT10)")
    if 2 in mine:
        return out + ["the unit already had its automatic retry; another one needs the owner (RT1, RT10)"]
    if 1 not in mine:
        return out + shortfalls(need, primary.remaining)
    first = mine[1]
    if first.state == "reserved":
        out.append("the original attempt has no recorded outcome")
    elif first.state == "completed":
        out.append("the unit is complete; a finished execution is never repeated")
    elif first.failure not in TRANSIENT_FAILURES:
        out.append(f"{first.failure} is no documented transient infrastructure failure (RT2, RT3)")
    return out + [f"retry reserve: {x}" for x in shortfalls(need, reserve.remaining)]


# -- estimates ----------------------------------------------------------------------------------------------------------------


class RetryAwareEstimate(ContractModel):
    """A successor figure beside an estimate without retries, which is named and unchanged. The reference ceiling
    follows from the units that may be repeated and how often, not from a percentage: every one may be repeated once,
    so the ceiling is twice the work. How much of that can happen is decided by GPU time in the shared reserve."""

    without_retries_basis_sha256: Sha256Hex
    basis: ResourceBasis
    generated_tokens: NonNegStrictInt
    generated_tokens_with_retries: NonNegStrictInt
    reference_ceiling: tuple[NonNegStrictInt, NonNegStrictInt]                  # forwards, tokens
    reference_ceiling_with_retries: tuple[NonNegStrictInt, NonNegStrictInt]
    unresolved: tuple[str, ...]


def retry_aware(basis: ResourceBasis, *, generated_tokens: int, reference_ceiling: ReferenceWork,
                allocation: CampaignAllocation = CAMPAIGN) -> RetryAwareEstimate:
    """The same work with at most one automatic retry per unit. Retried tokens cannot exceed the reserve."""
    if basis.retry_allowance is not None:
        raise SchemaError("the given estimate already states a retry allowance")
    reserve = allocation.retry_reserve.generated_tokens
    if reserve is None:
        raise SchemaError("the token reserve is unresolved")
    after = ResourceBasis.model_validate({**basis.model_dump(mode="json"), "retry_allowance": 1})
    top = execution_ceiling(reference_ceiling, repetitions=1, retries=1)
    assert top is not None
    return RetryAwareEstimate(
        without_retries_basis_sha256=basis.sha256, basis=after, generated_tokens=generated_tokens,
        generated_tokens_with_retries=generated_tokens + min(generated_tokens, reserve),
        reference_ceiling=tuple(reference_ceiling), reference_ceiling_with_retries=tuple(top),
        unresolved=("gpu_seconds", "money_minor_units", "peak_device_bytes", "metadata_bytes", "units that fail"))
