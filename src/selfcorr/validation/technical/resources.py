"""Which resources one phase may use, and how one operation of it is bounded (TV-1-P2; D1 option C, D2 option C).

:class:`ResourcePolicy` is a versioned SUCCESSOR beside :class:`~.campaign.CampaignConfiguration`. That one keeps its
content and its digest, and its "provisional allowance" of metadata keeps meaning exactly that. The policy names it as its
predecessor and adds what it did not have: pools for metadata, limits of one phase with their own retry share, and the
operating profile of that phase. The metadata lies inside the storage, the phase inside the campaign; nothing is added.

Approved limits are a configuration. They are no signature, no measurement and no permission: an owner-signed plan has to
name the digest of the policy and the phase, and the ledger applies both. The rate floors are assumptions that admission
rests on, never observed speed. The hourly price is the most that may be paid, never a quotation."""

from __future__ import annotations

import json
import math
from typing import Any, Literal, Mapping, NamedTuple, Optional, Sequence

from pydantic import Field, model_validator

from ...contracts.base import ContractModel
from ...contracts.common import NonNegStrictInt, PosStrictInt, Sha256Hex
from ...errors import SchemaError
from ...storage.ids import content_digest
from .budget import GIB, Amounts
from .campaign import CampaignConfiguration
from .reference import ReferenceWork

SHUTDOWN_SECONDS = 120                                 # what the guard keeps free; the same time is kept in the phase budget


class OperationLimits(ContractModel):
    """What the owner approves one operation to take at most. The rates are FLOORS below which an operation is stopped,
    not measured throughput: nothing here predicts performance, so a first run does not wait for its own result."""

    version: str = "tv-operation-limits/1"
    session_seconds: PosStrictInt                      # loading, checks and idle time of one session, beside all operations
    base_seconds: PosStrictInt
    decode_steps_per_second_floor: PosStrictInt
    context_tokens_per_second_floor: PosStrictInt
    money_minor_units_per_hour: NonNegStrictInt
    metadata_bytes_per_sequence: PosStrictInt          # an allowance; more is an overrun that stops the campaign
    validator_host_bytes: PosStrictInt                 # original logits and final states held while generating
    reference_host_bytes: PosStrictInt                 # selected states of one reference forward
    temporary_disk_bytes: PosStrictInt                 # one spilled complete forward
    host_memory_bytes: PosStrictInt                    # free before an operation starts
    device_memory_bytes: PosStrictInt

    def seconds(self, *, steps: int = 0, tokens: int = 0) -> int:
        return self.base_seconds + math.ceil(steps / self.decode_steps_per_second_floor) + math.ceil(
            tokens / self.context_tokens_per_second_floor)

    def forward_seconds(self, rows: int, columns: int) -> float:
        """The longest that one forward may take at these floors: a decode step, or a prefill or reference by its
        columns. :meth:`seconds` of an operation covers the sum over all its forwards."""
        return 1 / self.decode_steps_per_second_floor if columns == 1 else rows * columns / self.context_tokens_per_second_floor

    def money(self, seconds: int) -> int:
        return math.ceil(seconds * self.money_minor_units_per_hour / 3600)

    def bind(self, configuration: CampaignConfiguration) -> str:
        """``resource_allocation_sha256`` of an execution document without a resource policy."""
        return content_digest({"campaign": configuration.sha256, "operation": self.model_dump(mode="json")})


class Pool(ContractModel):
    """First attempts and all ordinary overhead use the primary pool, admitted retries the other. Neither pays for the other."""

    amounts: Amounts
    reference_forwards: NonNegStrictInt
    reference_tokens: NonNegStrictInt
    metadata_bytes: PosStrictInt                       # inside ``amounts.storage_bytes``

    @model_validator(mode="after")
    def _check(self) -> "Pool":
        if self.amounts.unresolved:
            raise ValueError(f"unresolved limits: {self.amounts.unresolved}")
        if self.metadata_bytes > (self.amounts.storage_bytes or 0):
            raise ValueError("metadata lies inside the storage of its pool")
        return self

    @property
    def references(self) -> ReferenceWork:
        return ReferenceWork(self.reference_forwards, self.reference_tokens)


class PhaseAllocation(ContractModel):
    """The most that one phase uses. An upper limit: that something stays below it admits nothing by itself."""

    name: str = Field(min_length=1)
    case_ids: tuple[str, ...] = Field(min_length=1)
    primary: Pool
    retry_reserve: Pool
    administrative_bytes: PosStrictInt                 # of the primary metadata: sessions, registration, comparisons, reports
    protected_seconds: NonNegStrictInt = SHUTDOWN_SECONDS  # of the primary time: kept for the end of the machine

    @model_validator(mode="after")
    def _check(self) -> "PhaseAllocation":
        if len(set(self.case_ids)) != len(self.case_ids):
            raise ValueError("a case is named once")
        if self.retry_reserve.amounts.questions:
            raise ValueError("a retry repeats its question; the reserve holds none")
        if self.administrative_bytes >= self.primary.metadata_bytes or \
                self.protected_seconds >= (self.primary.amounts.gpu_seconds or 0):
            raise ValueError("what is kept for the administration and the shutdown leaves nothing for work")
        return self

    def pool(self, retry: bool) -> Pool:
        return self.retry_reserve if retry else self.primary


class OperationProfile(ContractModel):
    """How one session and one operation of a phase are bounded (OL1-OL16). Its existence admits nothing."""

    version: Literal["tv-operation-profile/1"] = "tv-operation-profile/1"
    limits: OperationLimits
    host_free_before_loading_bytes: PosStrictInt
    device_free_before_loading_bytes: PosStrictInt
    workspace_free_before_execution_bytes: PosStrictInt    # has to be free; it is no permission to fill it
    preferred_host_memory_bytes: PosStrictInt              # a wish about the machine, never a condition
    poll_seconds: PosStrictInt = 5
    shutdown_margin_seconds: PosStrictInt = SHUTDOWN_SECONDS
    external_termination: Literal["required, independent of this process"] = "required, independent of this process"
    rates: Literal["assumptions of admission; not measured"] = "assumptions of admission; not measured"
    price: Literal["a ceiling; no quotation"] = "a ceiling; no quotation"

    @model_validator(mode="after")
    def _check(self) -> "OperationProfile":
        x = self.limits
        if self.host_free_before_loading_bytes < x.host_memory_bytes or self.device_free_before_loading_bytes < x.device_memory_bytes:
            raise ValueError("loading needs at least what is free afterwards")
        return self


class ScopeBinding(ContractModel):
    """Everything the approval was given for. Machine, files and implementation are observed later and are bound by the
    signed execution document; they are listed in :data:`OBSERVED_LATER` and never declared here."""

    fixture_sha256: Sha256Hex
    technical_plan_sha256: Sha256Hex
    numerical_policy_sha256: Sha256Hex
    reference_policy_sha256: Sha256Hex
    model_id: str = Field(min_length=1)
    model_revision: str = Field(min_length=1)
    tokenizer_revision: str = Field(min_length=1)
    architecture_sha256: Sha256Hex
    precision: Literal["bf16", "fp32"]
    attention_backends: tuple[str, ...] = Field(min_length=1)
    capture_config_sha256: Sha256Hex
    storage_config_sha256: Sha256Hex
    metadata_method: str = Field(min_length=1)
    max_prompt_tokens: PosStrictInt
    max_generated_positions: PosStrictInt
    max_batch_rows: PosStrictInt


OBSERVED_LATER = ("model and tokenizer file digests", "implementation commit", "software identity", "device and its memory",
                  "price quotation", "identity of the allocation")


class ResourcePolicy(ContractModel):
    version: Literal["tv-campaign-resources/1"] = "tv-campaign-resources/1"
    status: Literal["approved limits; no signature and no permission"] = "approved limits; no signature and no permission"
    predecessor_sha256: Sha256Hex                      # the campaign configuration, unchanged
    reason: Literal["TV-1-P2 D1-C and D2-C: enforced metadata pools and limits of one phase"] = \
        "TV-1-P2 D1-C and D2-C: enforced metadata pools and limits of one phase"
    metadata_primary_bytes: PosStrictInt
    metadata_retry_bytes: PosStrictInt
    metadata_status: Literal["enforced limit inside the storage limit"] = "enforced limit inside the storage limit"
    phase: PhaseAllocation
    profile: OperationProfile
    scope: ScopeBinding

    @property
    def sha256(self) -> str:
        return content_digest(self.model_dump(mode="json"))

    def bind(self, limits: OperationLimits) -> str:
        """``resource_allocation_sha256`` of an execution document under this policy."""
        return content_digest({"policy": self.sha256, "operation": limits.model_dump(mode="json")})

    def metadata_limit(self, retry: bool) -> int:
        return self.metadata_retry_bytes if retry else self.metadata_primary_bytes

    def nesting_problems(self, c: CampaignConfiguration) -> list[str]:
        """The phase and the metadata against the campaign they lie in."""
        out = [] if self.predecessor_sha256 == c.sha256 else ["the policy belongs to another campaign configuration"]
        if self.metadata_primary_bytes + self.metadata_retry_bytes > c.metadata_allowance_bytes:
            out.append("the metadata pools are more than the campaign set aside for metadata")
        p = self.phase
        for name, mine, whole, metadata in (("primary", p.primary, c.allocation.primary, self.metadata_primary_bytes),
                                            ("retry", p.retry_reserve, c.allocation.retry_reserve, self.metadata_retry_bytes)):
            out += [f"{name} {k}: {v} of the phase, {getattr(whole, k)} of the campaign" for k, v in mine.amounts.model_dump().items()
                    if k in type(whole).model_fields and v > (getattr(whole, k) or 0)]
            if mine.metadata_bytes > metadata or metadata > (whole.storage_bytes or 0):
                out.append(f"{name} metadata: it does not lie inside the campaign")
        if p.primary.reference_forwards > c.reference_forwards or p.primary.reference_tokens > c.reference_tokens:
            out.append("references: more than the campaign")
        return out

    def scope_problems(self, document, *, fixture_sha256: str, plan, storage_sha256: str, phase: str) -> list[str]:
        """Why this approval does not cover the document. A changed dependency makes it stale (OL3, OL18)."""
        s, w = self.scope, document.workload
        want = {"fixture": (fixture_sha256, s.fixture_sha256), "technical plan": (document.technical_plan_sha256, s.technical_plan_sha256),
                "numerical policy": (document.numerical_policy_sha256, s.numerical_policy_sha256),
                "reference policy": (document.reference_policy_sha256, s.reference_policy_sha256),
                "model": (document.model_id, s.model_id), "model revision": (document.model_revision, s.model_revision),
                "tokenizer revision": (document.tokenizer_revision, s.tokenizer_revision),
                "architecture": (document.architecture_sha256, s.architecture_sha256), "precision": (document.precision, s.precision),
                "capture configuration": (document.capture_config_sha256, s.capture_config_sha256),
                "storage configuration": (storage_sha256, s.storage_config_sha256), "phase": (phase, self.phase.name),
                "metadata method": (METADATA_METHOD, s.metadata_method)}
        out = [f"another {k} than the approved one" for k, (got, must) in want.items() if got != must]
        if document.environment.attention_backend not in s.attention_backends:
            out.append(f"attention {document.environment.attention_backend!r} is not approved for this phase")
        for name, got, most in (("prompt", w.natural_prompt_tokens + w.controlled_context_tokens, s.max_prompt_tokens),
                                ("generated positions", w.generated_positions, s.max_generated_positions),
                                ("batch rows", w.batch_rows, s.max_batch_rows)):
            if got > most:
                out.append(f"{name}: {got}, at most {most} are approved for this phase")
        planned = {c.case_id for c in plan.cases if c.phase == self.phase.name}
        if planned != set(self.phase.case_ids):
            out.append(f"the approved cases are not the cases of {self.phase.name}")
        out += [f"{c}: not a case of {self.phase.name}" for c in document.case_ids if c not in self.phase.case_ids]
        return out


METADATA_METHOD = "tv-metadata/1"                      # the sizes and multiplicities of :mod:`.metadata`


# -- before anything is loaded ----------------------------------------------------------------------------------------------


def loading_problems(profile: OperationProfile, readings, *, device_memory_bytes: Optional[int] = None) -> list[str]:
    """Why no model is loaded now (OL12, OL13, OL16). ``None`` is unknown and never enough."""
    out = []
    for name, have, need in (("host memory", readings.host_memory_free_bytes, profile.host_free_before_loading_bytes),
                             ("device memory", readings.device_memory_free_bytes, profile.device_free_before_loading_bytes),
                             ("workspace", readings.storage_free_bytes, profile.workspace_free_before_execution_bytes)):
        if type(have) is not int or have < need:
            out.append(f"{name}: {have} bytes free before loading, {need} are required")
    if device_memory_bytes is not None and device_memory_bytes < profile.device_free_before_loading_bytes:
        out.append(f"device memory: the device has {device_memory_bytes} bytes, {profile.device_free_before_loading_bytes} are required")
    return out


# -- price ------------------------------------------------------------------------------------------------------------------


class PriceQuote(ContractModel):
    """What a provider charges, in minor units and whole seconds. ``None`` is not known, and an unknown charge blocks.
    ``simulated`` quotations are accepted by a synthetic identity only."""

    version: Literal["tv-price-quote/1"] = "tv-price-quote/1"
    simulated: bool
    provider: str = Field(min_length=1)
    currency: str = Field(min_length=3, max_length=3)
    hourly_minor_units: Optional[NonNegStrictInt] = None
    storage_minor_units_per_hour: Optional[NonNegStrictInt] = None
    billing_increment_seconds: Optional[PosStrictInt] = None
    minimum_seconds: Optional[NonNegStrictInt] = None
    startup_minor_units: Optional[NonNegStrictInt] = None
    transfer_minor_units: Optional[NonNegStrictInt] = None
    shutdown_minor_units: Optional[NonNegStrictInt] = None
    commitment_minor_units: Optional[NonNegStrictInt] = None

    @property
    def sha256(self) -> str:
        return content_digest(self.model_dump(mode="json"))

    @property
    def unknown(self) -> list[str]:
        return [k for k, v in self if v is None]

    @property
    def rate(self) -> int:
        return (self.hourly_minor_units or 0) + (self.storage_minor_units_per_hour or 0)

    @property
    def fixed(self) -> int:
        return sum(getattr(self, k) or 0 for k in ("startup_minor_units", "transfer_minor_units", "shutdown_minor_units",
                                                   "commitment_minor_units"))

    def cost(self, seconds: int) -> int:
        """The bill for one allocation of ``seconds``, every rounding against the project."""
        if self.unknown:
            raise SchemaError(f"no cost follows from unknown charges: {self.unknown}")
        step = self.billing_increment_seconds or 1
        billed = max(-(-seconds // step) * step, self.minimum_seconds or 0)
        return self.fixed + -(-billed * self.rate // 3600)

    @property
    def surcharge(self) -> int:
        """The most by which :meth:`cost` exceeds the linear price of any duration. Charged once for each allocation."""
        extra = max((self.billing_increment_seconds or 1) - 1, self.minimum_seconds or 0)
        return self.fixed + -(-extra * self.rate // 3600)


def quote_problems(quote: Optional[PriceQuote], limits: OperationLimits, phase: PhaseAllocation, *, synthetic: bool,
                   currency: Optional[str]) -> list[str]:
    """Why a machine at this price must not be used (OL8, OL9)."""
    if quote is None:
        return ["no price quotation"]
    q = PriceQuote.model_validate(quote.model_dump(mode="json"))
    out = [f"unknown charge: {k}" for k in q.unknown]
    if q.simulated and not synthetic:
        out.append("a simulated quotation is no price")
    if q.currency != currency:
        out.append(f"quoted in {q.currency}, limited in {currency}")
    if q.rate > limits.money_minor_units_per_hour:
        out.append(f"{q.rate} per hour, at most {limits.money_minor_units_per_hour} are approved")
    if not out and q.surcharge > (phase.primary.amounts.money_minor_units or 0):
        out.append(f"fixed and minimum charges of {q.surcharge} exceed the primary budget of {phase.name}")
    return out


# -- the approved figures ---------------------------------------------------------------------------------------------------

METADATA_PRIMARY, METADATA_RETRY = 9 * GIB, 1 * GIB
_SMOKE_METADATA = GIB * 9 // 10                        # rounded down; the retry pool gets the rest
SMOKE_LIMITS = OperationLimits(
    session_seconds=300, base_seconds=10, decode_steps_per_second_floor=4, context_tokens_per_second_floor=128,
    money_minor_units_per_hour=800, metadata_bytes_per_sequence=524_288, validator_host_bytes=256 << 20,
    reference_host_bytes=512 << 20, temporary_disk_bytes=GIB, host_memory_bytes=32 * GIB, device_memory_bytes=32 * GIB)
SMOKE_PROFILE = OperationProfile(
    limits=SMOKE_LIMITS, host_free_before_loading_bytes=48 * GIB, device_free_before_loading_bytes=64 * GIB,
    workspace_free_before_execution_bytes=16 * GIB, preferred_host_memory_bytes=64 * GIB)


def smoke_allocation(case_ids: Sequence[str]) -> PhaseAllocation:
    """The approved limits of TV-1. They leave the approved work as it is."""
    return PhaseAllocation(
        name="TV-1", case_ids=tuple(case_ids), administrative_bytes=16 << 20,
        primary=Pool(amounts=Amounts(questions=4, generation_attempts=22, generated_tokens=580, storage_bytes=6 * GIB,
                                     gpu_seconds=1800, external_calls=0, money_minor_units=700),
                     reference_forwards=128, reference_tokens=21_276, metadata_bytes=_SMOKE_METADATA),
        retry_reserve=Pool(amounts=Amounts(questions=0, generation_attempts=22, generated_tokens=580, storage_bytes=2 * GIB,
                                           gpu_seconds=900, external_calls=0, money_minor_units=300),
                           reference_forwards=128, reference_tokens=21_276, metadata_bytes=GIB - _SMOKE_METADATA))


def approved_resources(m, plan, configuration: CampaignConfiguration) -> ResourcePolicy:
    """The policy of the real TV-1. The counts among the approved figures have to be those of the frozen plan; a figure
    that does not fit is a contradiction to report, and neither the work nor the limit is changed."""
    from ...activations.store.sink import CaptureStorageConfig
    from ...config.registry import Registry
    from . import numerics as N
    from .inspection import smoke_cases, smoke_references
    from .preflight import architecture_digest
    from .runner import dense_policy

    cases = smoke_cases(plan)
    counted = [c for c in cases if c.counted]
    phase = smoke_allocation([c.case_id for c in cases])
    refs, p = smoke_references(plan), phase.primary
    told = {"questions": (p.amounts.questions, sum(c.group == "natural" for c in counted)),
            "generation attempts": (p.amounts.generation_attempts, sum(c.sequences * c.runs for c in counted)),
            "generated tokens": (p.amounts.generated_tokens, sum(c.sampled_tokens * c.runs for c in counted)),
            "reference work": (p.references, refs["conservative"])}
    wrong = [f"{k}: {a} approved, {b} planned" for k, (a, b) in told.items() if a != b]
    model = Registry.load().model(m.subject_model)
    if wrong or model.architecture is None or model.revision is None or model.tokenizer_revision is None:
        raise SchemaError("the approved limits of TV-1 do not describe the planned smoke: " + ("; ".join(wrong) or "no pinned model"))
    out = ResourcePolicy(
        predecessor_sha256=configuration.sha256, metadata_primary_bytes=METADATA_PRIMARY, metadata_retry_bytes=METADATA_RETRY,
        phase=phase, profile=SMOKE_PROFILE, scope=ScopeBinding(
            fixture_sha256=m.manifest_sha256, technical_plan_sha256=plan.plan_sha256, numerical_policy_sha256=N.LIMITS.sha256,
            reference_policy_sha256=plan.checkpoint_policy_sha256, model_id=m.subject_model, model_revision=model.revision,
            tokenizer_revision=model.tokenizer_revision, architecture_sha256=architecture_digest(
                model.architecture.model_dump(mode="json")), precision="bf16", attention_backends=("eager", "sdpa"),
            capture_config_sha256=content_digest(dense_policy().model_dump(mode="json")),
            storage_config_sha256=CaptureStorageConfig.provisional_offline().digest(), metadata_method=METADATA_METHOD,
            max_prompt_tokens=max(c.natural_prompt_tokens for c in counted), max_generated_positions=max(
                c.sampled_tokens for c in counted), max_batch_rows=1))
    problems = out.nesting_problems(configuration)
    if problems:
        raise SchemaError("; ".join(problems))
    return out


def approved_identities() -> tuple[str, str]:
    """(campaign configuration, resource policy) that the owner approved, derived again from the frozen files."""
    from .campaign import approved_campaign
    from .fixture import load_manifest
    from .plan import build_plan
    from .reference import HYBRID
    from .supplement import load_supplement

    m = load_manifest()
    plan = build_plan(m, reference_policy=HYBRID)
    configuration, _ = approved_campaign(m, plan, load_supplement(m))
    return configuration.sha256, approved_resources(m, plan, configuration).sha256


# -- records of sessions ------------------------------------------------------------------------------------------------------

REASON_CHARACTERS = 200                                # how a caller says why it takes over; it is written before any budget check
RECOVERY_SESSIONS = 8                                  # kept inside the administrative share for sessions that only finish


def session_record_bytes(plan_id: str = "xplan_" + "0" * 24) -> int:
    """The largest ``session-NNNNNN.open`` as :class:`~selfcorr.authorization.ledger.ExecutionLedger` writes it."""
    return len(json.dumps({"plan_id": plan_id, "number": 999_999, "took_over": 999_999, "reason": "\U0010ffff" * REASON_CHARACTERS,
                           "accounting_only": False, "at": "9999-12-31T23:59:59.999999+00:00"}))


class Shortage(NamedTuple):
    """One limit that a request would exceed."""

    where: str
    resource: str
    needed: int
    limit: int

    def __str__(self) -> str:
        return f"{self.where}: {self.resource}: {self.needed} needed with everything charged and kept, at most {self.limit}"


def fits(where: str, parts: Mapping[str, Any], limits: Mapping[str, Any]) -> list[Shortage]:
    return [Shortage(where, k, int(v), int(limits[k])) for k, v in parts.items() if v > limits[k]]
