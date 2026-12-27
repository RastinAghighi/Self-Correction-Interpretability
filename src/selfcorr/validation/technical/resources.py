"""Which resources one phase may use, and how one operation of it is bounded (TV-1-P2; D1 option C, D2 option C).

:class:`ResourcePolicy` is a versioned SUCCESSOR beside :class:`~.campaign.CampaignConfiguration`. That one keeps its
content and its digest, and its "provisional allowance" of metadata keeps meaning exactly that. The policy names it as its
predecessor and adds what it did not have: pools for metadata, limits of one phase with their own retry share, and the
operating profile of that phase. The metadata lies inside the storage, the phase inside the campaign; nothing is added.

:class:`SupervisedPolicy` (TV-1-P5) is the successor of that one: more primary time for TV-1, and a part of the primary money of the
campaign that only storage shared between phases may use. The first version stays readable and keeps its digest.

Approved limits are a configuration. They are no signature, no measurement and no permission: an owner-signed plan has to
name the digest of the policy and the phase, and the ledger applies both. The rate floors are assumptions that admission
rests on, never observed speed. The hourly price is the most that may be paid, never a quotation."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from typing import Any, Literal, Mapping, NamedTuple, Optional, Sequence

from pydantic import AwareDatetime, Field, model_validator

from ...authorization.liabilities import VOLUME, whole_seconds
from ...contracts.base import ContractModel
from ...contracts.common import NonNegStrictInt, PosStrictInt, Sha256Hex
from ...errors import SchemaError
from ...storage.ids import content_digest
from .budget import GIB, Amounts
from .campaign import CampaignConfiguration
from .monitor import STRICT, Observation, Terms
from .reference import ReferenceWork

SHUTDOWN_SECONDS = 120                                 # what the guard keeps free to publish; also the longest delay that a provider may guarantee
PLANNING_SECONDS = 300                                 # what a supervised shutdown is PLANNED to take (TV-1-P5, SD12); nobody guarantees it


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

    def money(self, seconds: int, observed_rate: Optional[int] = None) -> int:
        """The calculated price: at the approved ceiling, or at the hourly price that the provider stated if that is higher (TV-1-P5.1, FO12)."""
        return -(-seconds * max(self.money_minor_units_per_hour, observed_rate or 0) // 3600)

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


class InfrastructureAllowance(ContractModel):
    """What storage that several phases share may cost, taken out of the primary money of the campaign (TV-1-P5, FO3)."""

    money_minor_units: PosStrictInt
    basis: Literal["inside the primary money of the campaign; for infrastructure shared between phases only"] = \
        "inside the primary money of the campaign; for infrastructure shared between phases only"


class SupervisedPolicy(ResourcePolicy):
    """The successor for a supervised TV-1. Campaign configuration, work, thresholds, retry share and profile are those of the first."""

    version: Literal["tv-campaign-resources/2"] = "tv-campaign-resources/2"                          # type: ignore[assignment]
    reason: Literal["TV-1-P5 SD9, SD12, FO3: supervised shutdown, primary time of TV-1 and shared infrastructure"] = \
        "TV-1-P5 SD9, SD12, FO3: supervised shutdown, primary time of TV-1 and shared infrastructure"        # type: ignore[assignment]
    infrastructure: InfrastructureAllowance

    def nesting_problems(self, c: CampaignConfiguration) -> list[str]:
        out, whole = super().nesting_problems(c), c.allocation.primary.money_minor_units or 0
        if self.infrastructure.money_minor_units + (self.phase.primary.amounts.money_minor_units or 0) > whole:
            out.append("the phase and the shared infrastructure are more than the primary money of the campaign")
        return out


def read_policy(data: Any) -> ResourcePolicy:
    """A policy of either version from its content; the version is stated in it."""
    data = data.model_dump(mode="json") if isinstance(data, ResourcePolicy) else data
    if not isinstance(data, Mapping):
        raise SchemaError("a resource policy is an object")
    return (SupervisedPolicy if data.get("version") == "tv-campaign-resources/2" else ResourcePolicy).model_validate(data)


def shared_allowance(policy: Optional[ResourcePolicy]) -> int:
    """Primary money of the campaign that only shared infrastructure may use; 0 under a policy that sets none aside."""
    return policy.infrastructure.money_minor_units if isinstance(policy, SupervisedPolicy) else 0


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
        return self.surcharge_at(self.rate)

    def surcharge_at(self, rate: int) -> int:
        """The same where an hour costs ``rate``: a started increment and a minimum have the price that is charged, not the quoted one."""
        return self.fixed + -(-self.extra_seconds * max(rate, self.rate) // 3600)

    @property
    def extra_seconds(self) -> int:
        return max((self.billing_increment_seconds or 1) - 1, self.minimum_seconds or 0)


class PersistentVolume(ContractModel):
    """Storage that outlives every machine and costs money also while none runs (ES8, ES15). ``None`` is not known and blocks."""

    volume_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    size_gb: PosStrictInt
    minor_units_per_month: Optional[NonNegStrictInt] = None    # of the whole volume, rounded up
    billed_since: Optional[AwareDatetime] = None               # when it was created; never "now" because nobody knows


GUARANTEED, TYPICAL = "guaranteed by the provider", "typical; no guarantee"


class AllocationQuote(PriceQuote):
    """The complete price of ONE rented machine and of what stays when it stops (TV-1-P4; PF7, PM4, PM5, PM16). Everything that
    is charged is named, rounded against the project; a charge that does not apply is stated as 0 by whoever read the offer."""

    version: Literal["tv-price-quote/2"] = "tv-price-quote/2"                                        # type: ignore[assignment]
    instance: Literal["one on-demand H200, secure cloud"]      # no other configuration and no interruptible one was approved
    evidence: str = Field(min_length=1, max_length=400)        # where the figures were read; no credential
    allocation_id: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}@\S{1,64}$")   # unknown before a machine exists
    quoted_at: AwareDatetime
    valid_until: AwareDatetime
    stopped_minor_units_per_hour: Optional[NonNegStrictInt] = None     # what the disk of the stopped machine costs until it is released
    other_minor_units: Optional[NonNegStrictInt] = None                # taxes, fees and everything else, in all
    volume: Optional[PersistentVolume] = None
    shutdown_latency_seconds: Optional[PosStrictInt] = None
    shutdown_latency_basis: Optional[Literal["guaranteed by the provider", "typical; no guarantee"]] = None

    @model_validator(mode="after")
    def _times(self) -> "AllocationQuote":
        if self.valid_until <= self.quoted_at:
            raise ValueError("a quotation ends after it was made")
        return self

    @property
    def unknown(self) -> list[str]:
        """Charges only. What is missing about the machine or its shutdown is asked by :func:`shutdown_problems` and
        :func:`allocation_problems`; it is no price."""
        out = [k for k, v in self if v is None and (k.endswith(("_units", "_per_hour", "_seconds")) or k == "volume") and
               not k.startswith("shutdown_latency")]
        return out + ([] if self.volume is None else [f"volume.{k}" for k, v in self.volume if v is None])

    @property
    def fixed(self) -> int:
        return super().fixed + (self.other_minor_units or 0)


SHARED = "shared"                                      # a volume that several phases use


class CampaignVolume(PersistentVolume):
    """A volume with who uses it (FO6, FO7): one phase, or several, and then it is paid from the allowance for shared infrastructure."""

    used_by: str = Field(pattern=r"^(shared|TV-[0-9R])$")


class SupervisedQuote(AllocationQuote):
    """The quotation of one Pod whose shutdown the researcher supervises (TV-1-P5, SD1-SD3, SD12). The provider stops the Pod at a scheduled
    time; how long that takes is planned with a fixed allowance and guaranteed by nobody, so the allowance never bounds what is owed."""

    version: Literal["tv-price-quote/3"] = "tv-price-quote/3"                                        # type: ignore[assignment]
    provider: Literal["Runpod", "simulated Runpod"]                                                  # type: ignore[assignment]
    volume: Optional[CampaignVolume] = None                                                          # type: ignore[assignment]
    shutdown_arrangement: Literal["scheduled by the provider, supervised by the researcher; no guaranteed delay"]
    shutdown_planning_seconds: Literal[300]

    @model_validator(mode="after")
    def _supervised(self) -> "SupervisedQuote":
        if self.shutdown_latency_seconds is not None or self.shutdown_latency_basis is not None:
            raise ValueError("a supervised shutdown has a planning allowance and no guaranteed delay; a guaranteed one is the other form")
        if self.simulated != (self.provider == "simulated Runpod"):
            raise ValueError("a simulated provider is named as one")
        return self


def read_quote(data: Any) -> PriceQuote:
    """A quotation of any form from its content. The form is stated in it; an unknown one is refused."""
    data = data.model_dump(mode="json") if isinstance(data, PriceQuote) else data
    if not isinstance(data, Mapping):
        raise SchemaError("a quotation is an object")
    kind = {"tv-price-quote/2": AllocationQuote, "tv-price-quote/3": SupervisedQuote}.get(str(data.get("version")), PriceQuote)
    return kind.model_validate(data)


class ProviderAccounting(ContractModel):
    """Version 2 (TV-1-P4.1, D4) adds the limit on the exposure until the independent shutdown. The amendment of TV-1-P4 to how a rented machine is accounted for, beside :class:`ResourcePolicy`, whose content, limits
    and digest it leaves alone. It applies only to a researcher-controlled launch that names it, with an :class:`AllocationQuote`."""

    version: Literal["tv-provider-accounting/2"] = "tv-provider-accounting/2"
    bill: Literal["the higher of calculated price and observed bill for one scope; without a bill the calculated one"] = \
        "the higher of calculated price and observed bill for one scope; without a bill the calculated one"
    calculated: Literal["time at the approved ceiling rate, with every fixed charge, increment and minimum"] = \
        "time at the approved ceiling rate, with every fixed charge, increment and minimum"
    time: Literal["required; identity and beginning of the machine are never assumed"] = "required; identity and beginning of the machine are never assumed"
    unobserved: Literal["running until its end is established or its guaranteed shutdown"] = "running until its end is established or its guaranteed shutdown"
    storage: Literal["a volume once by its id from its creation; the disk of a stopped machine until its release"] = \
        "a volume once by its id from its creation; the disk of a stopped machine until its release"
    month_seconds: Literal[2_419_200] = 2_419_200
    notices: Literal["may be unavailable, because automatic retries are disabled"] = "may be unavailable, because automatic retries are disabled"
    automatic_retries: Literal["disabled"] = "disabled"
    shutdown: Literal["armed, independent, unlocked, no restart, with a guaranteed delay inside the time kept for it"] = \
        "armed, independent, unlocked, no restart, with a guaranteed delay inside the time kept for it"
    exposure: Literal["until the scheduled shutdown with its guaranteed delay, inside every remaining limit on time and money"] = \
        "until the scheduled shutdown with its guaranteed delay, inside every remaining limit on time and money"
    reconciliation: Literal["outstanding until a person confirms the final bill; it never lowers a charge"] = \
        "outstanding until a person confirms the final bill; it never lowers a charge"

    @property
    def sha256(self) -> str:
        return content_digest(self.model_dump(mode="json"))


EARLIER_ACCOUNTING = ProviderAccounting()


class SupervisedAccounting(ProviderAccounting):
    """Version 3 (TV-1-P5): the same accounting for a supervised shutdown. Version 2 stays in force for a guaranteed one."""

    version: Literal["tv-provider-accounting/3"] = "tv-provider-accounting/3"                        # type: ignore[assignment]
    unobserved: Literal["running until evidence of its end; a scheduled shutdown that has passed ends nothing"] = \
        "running until evidence of its end; a scheduled shutdown that has passed ends nothing"       # type: ignore[assignment]
    storage: Literal["a volume once by its id from its creation, paid by the shared allowance or by its phase; the disk of a stopped machine until its release"] = \
        "a volume once by its id from its creation, paid by the shared allowance or by its phase; the disk of a stopped machine until its release"      # type: ignore[assignment]
    shutdown: Literal["scheduled by the provider, independent, unlocked, no restart, supervised by the researcher; 300 s are planned for it and guaranteed by nobody"] = \
        "scheduled by the provider, independent, unlocked, no restart, supervised by the researcher; 300 s are planned for it and guaranteed by nobody"  # type: ignore[assignment]
    exposure: Literal["until the scheduled shutdown and the planning allowance, inside every remaining limit on time and money"] = \
        "until the scheduled shutdown and the planning allowance, inside every remaining limit on time and money"                                       # type: ignore[assignment]


EARLIER_SUPERVISED_ACCOUNTING = SupervisedAccounting()


OBSERVED_PRICE = "time at the approved ceiling rate, or at the highest hourly price that the provider stated about the machine if that is higher, with every fixed charge, increment and minimum"


class ObservedPriceAccounting(ProviderAccounting):
    """Version 4 (TV-1-P5.1): version 2, and a higher price that was observed stays in the calculation, whatever refused the work."""

    version: Literal["tv-provider-accounting/4"] = "tv-provider-accounting/4"                        # type: ignore[assignment]
    calculated: Literal["time at the approved ceiling rate, or at the highest hourly price that the provider stated about the machine if that is higher, with every fixed charge, increment and minimum"] = OBSERVED_PRICE  # type: ignore[assignment]


class SupervisedObservedPriceAccounting(SupervisedAccounting):
    """Version 5 (TV-1-P5.1): version 3 with the same correction."""

    version: Literal["tv-provider-accounting/5"] = "tv-provider-accounting/5"                        # type: ignore[assignment]
    calculated: Literal["time at the approved ceiling rate, or at the highest hourly price that the provider stated about the machine if that is higher, with every fixed charge, increment and minimum"] = OBSERVED_PRICE  # type: ignore[assignment]


PROVIDER_ACCOUNTING, SUPERVISED_ACCOUNTING = ObservedPriceAccounting(), SupervisedObservedPriceAccounting()


def accounting_of(quote: Optional[PriceQuote]) -> Optional[ProviderAccounting]:
    """The accounting that belongs to a quotation; ``None`` for one that is not about one allocation."""
    if isinstance(quote, SupervisedQuote):
        return SUPERVISED_ACCOUNTING
    return PROVIDER_ACCOUNTING if isinstance(quote, AllocationQuote) else None


def earlier_accounting(quote: Optional[PriceQuote]) -> Optional[ProviderAccounting]:
    """What a launch before TV-1-P5.1 names. New work does not begin under it; the account of such a launch can still be finished."""
    if isinstance(quote, SupervisedQuote):
        return EARLIER_SUPERVISED_ACCOUNTING
    return EARLIER_ACCOUNTING if isinstance(quote, AllocationQuote) else None


def terms_of(quote: Optional[PriceQuote]) -> Terms:
    """Which sources may be silent under this quotation. The strict rule for every other one."""
    return Terms(True, True) if isinstance(quote, AllocationQuote) and not quote.unknown else STRICT


def longest_guarantee(phase: PhaseAllocation) -> int:
    """The most that a guaranteed delay may be. More time that is kept for a supervised shutdown does not raise it (SD4)."""
    return min(phase.protected_seconds, SHUTDOWN_SECONDS)


def shutdown_problems(quote: Optional[PriceQuote], phase: PhaseAllocation) -> list[str]:
    """Whether the delay of the external shutdown is known well enough, which can be asked before anything is rented (PM16). For a
    supervised one the question is whether the phase keeps the time that is planned for it."""
    if not isinstance(quote, AllocationQuote):
        return []
    if isinstance(quote, SupervisedQuote):
        return ([] if phase.name == "TV-1" else [f"a supervised shutdown is approved for TV-1, not for {phase.name}"]) + (
            [] if quote.shutdown_planning_seconds <= phase.protected_seconds else [
                f"{quote.shutdown_planning_seconds} s are planned for a supervised shutdown, and {phase.protected_seconds} s are kept for it"])
    delay = quote.shutdown_latency_seconds
    if delay is None or quote.shutdown_latency_basis is None:
        return ["no bound for the delay of the external shutdown"]
    if quote.shutdown_latency_basis != GUARANTEED:
        return [f"a typical shutdown delay of {delay} s is no bound; the provider has to guarantee one"]
    return [] if delay <= longest_guarantee(phase) else [
        f"the external shutdown may take {delay} s, and {longest_guarantee(phase)} s are kept for it"]


def shutdown_delay(quote: Optional[PriceQuote]) -> Optional[int]:
    """Seconds after the scheduled shutdown for which the machine is planned to cost money: guaranteed, or the planning allowance."""
    if isinstance(quote, SupervisedQuote):
        return quote.shutdown_planning_seconds
    return quote.shutdown_latency_seconds if isinstance(quote, AllocationQuote) else None


class Ahead(NamedTuple):
    """Time of one machine that is not used yet. ``until``: everything else that costs money is looked at as it will be then."""

    allocation: str
    seconds: int
    until: Optional[datetime] = None


def exposure_of(quote: Optional[PriceQuote], seen: Observation) -> Optional[Ahead]:
    """What follows if this process ends now and only the independent shutdown is left (TV-1-P4.1, D4): the machine runs until its
    scheduled shutdown and the delay of it (:func:`shutdown_delay`). ``seconds`` begin after the time that was observed, so no second counts twice.
    ``None``: nothing bounds it, which :func:`shutdown_problems` and the look itself refuse."""
    x, delay = seen.lifecycle, shutdown_delay(quote)
    if delay is None or x is None or x.shutdown_at is None or not seen.allocation:
        return None
    end = x.shutdown_at + timedelta(seconds=delay)
    return Ahead(seen.allocation, max(whole_seconds(x.started_at, end) - (seen.known("allocated_seconds") or 0), 0), end)


def observed_rate(quote: Optional[PriceQuote], seen: Observation) -> Optional[int]:
    """What an hour of the observed machine costs by the word of the provider, with the storage that its quotation bills beside it."""
    x = seen.lifecycle
    if x is None or x.hourly_minor_units is None:
        return None
    ours = isinstance(quote, AllocationQuote) and quote.allocation_id == seen.allocation
    return x.hourly_minor_units + ((quote.storage_minor_units_per_hour or 0) if ours and quote is not None else 0)


EXPOSED = "the independent shutdown is too far away; if this process ended now"


def exposure_problems(quote: Optional[PriceQuote], limits: OperationLimits, phase: PhaseAllocation, seen: Observation) -> list[str]:
    """The exposure of this machine alone against the phase, before a ledger exists. The ledger adds everything else that was used."""
    ahead = exposure_of(quote, seen)
    if ahead is None or quote is None or quote.unknown:
        return []
    used, bill, pool = seen.known("allocated_seconds") or 0, seen.known("billed_minor_units") or 0, phase.primary.amounts
    rate = observed_rate(quote, seen)
    money = max(limits.money(used + ahead.seconds, rate) + quote.surcharge_at(rate or 0), bill + limits.money(ahead.seconds, rate))
    return [f"{EXPOSED}: {name}: {need} until it has taken effect, at most {most} for {phase.name}" for name, need, most in (
        ("gpu_seconds", used + ahead.seconds, pool.gpu_seconds or 0), ("money_minor_units", money, pool.money_minor_units or 0)) if need > most]


def allocation_problems(quote: Optional[PriceQuote], seen: Observation, now: datetime) -> list[str]:
    """Whether the quotation is about the machine that was just looked at, and still in force (PM4, PM10)."""
    if not isinstance(quote, AllocationQuote):
        return []
    out = [] if quote.quoted_at <= now else ["the quotation is dated in the future"]
    if now >= quote.valid_until:
        out.append("the quotation has expired")
    if quote.volume is not None and quote.volume.billed_since is not None and quote.volume.billed_since > now:
        out.append("the volume of the quotation begins in the future")
    if quote.allocation_id is None:
        out.append(f"the quotation names no allocation; the one here is {seen.allocation}")
    elif seen.allocation is not None and seen.allocation != quote.allocation_id:
        out.append(f"the quotation is for allocation {quote.allocation_id}, this is {seen.allocation}")
    if seen.lifecycle is None:
        out.append("nobody states when this allocation began and what it costs")
    elif seen.lifecycle.hourly_minor_units is None:
        out.append("the provider states no hourly price of this allocation")
    elif seen.lifecycle.hourly_minor_units > (quote.hourly_minor_units or 0):
        out.append(f"the provider charges {seen.lifecycle.hourly_minor_units} per hour, {quote.hourly_minor_units} were quoted")
    return out


def machine_terms(quote: Optional[PriceQuote], phase: PhaseAllocation, seen: Observation) -> Optional[dict[str, Any]]:
    """What a record of consumption keeps about the machine, so that its cost can be bounded when nobody can see it any more. A
    shutdown that is not armed, or whose delay nobody guarantees, bounds nothing; so a supervised one never does (TV-1-P5, SD17)."""
    x = seen.lifecycle
    if x is None or seen.allocation is None:
        return None
    mine = quote if isinstance(quote, AllocationQuote) and quote.allocation_id == seen.allocation else None
    bounded = mine is not None and not isinstance(mine, SupervisedQuote) and not shutdown_problems(mine, phase) and x.shutdown_at is not None and seen.readings.external_shutdown_armed is True
    until = x.shutdown_at + timedelta(seconds=mine.shutdown_latency_seconds or 0) if bounded else None                    # type: ignore[union-attr,operator]
    return {"scope": x.scope, "started_at": x.started_at.isoformat(), "bounded_until": None if until is None else until.isoformat(), "ended_at": None,
            "released_at": None, "stopped_minor_units_per_hour": None if mine is None else mine.stopped_minor_units_per_hour,
            **({} if x.hourly_minor_units is None else {"observed_minor_units_per_hour": x.hourly_minor_units}),
            **({} if mine is None else quoted_terms(mine))}


def quoted_terms(quote: PriceQuote) -> dict[str, int]:
    """What the quotation adds to an observed hourly price: storage that is billed beside it, and time that is billed without being used."""
    extra = {"extra_seconds": quote.extra_seconds, "quoted_minor_units_per_hour": quote.rate} if quote.extra_seconds else {}
    return {**({"beside_minor_units_per_hour": quote.storage_minor_units_per_hour} if quote.storage_minor_units_per_hour else {}), **extra}


def volume_terms(quote: Optional[PriceQuote]) -> Optional[tuple[str, dict[str, Any]]]:
    """(its name in the accounting, what a record keeps about it)."""
    v = quote.volume if isinstance(quote, AllocationQuote) else None
    if v is None or v.billed_since is None or v.minor_units_per_month is None:
        return None
    return VOLUME + v.volume_id, {"since": v.billed_since.isoformat(), "minor_units_per_month": v.minor_units_per_month, "released_at": None,
                                  **({"used_by": v.used_by} if isinstance(v, CampaignVolume) else {})}


def quote_problems(quote: Optional[PriceQuote], limits: OperationLimits, phase: PhaseAllocation, *, synthetic: bool,
                   currency: Optional[str]) -> list[str]:
    """Why a machine at this price must not be used (OL8, OL9)."""
    if quote is None:
        return ["no price quotation"]
    q = read_quote(quote)
    out = [f"unknown charge: {k}" for k in q.unknown]
    if q.simulated and not synthetic:
        out.append("a simulated quotation is no price")
    if q.currency != currency:
        out.append(f"quoted in {q.currency}, limited in {currency}")
    if q.rate > limits.money_minor_units_per_hour:
        out.append(f"{q.rate} per hour, at most {limits.money_minor_units_per_hour} are approved")
    if isinstance(q, SupervisedQuote) and q.volume is not None and q.volume.used_by not in (SHARED, phase.name):
        out.append(f"the volume is quoted for {q.volume.used_by}, and this is {phase.name}; what several phases use is {SHARED}")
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
    """The limits of TV-1 as TV-1-P2 approved them. They leave the approved work as it is."""
    return PhaseAllocation(
        name="TV-1", case_ids=tuple(case_ids), administrative_bytes=16 << 20,
        primary=Pool(amounts=Amounts(questions=4, generation_attempts=22, generated_tokens=580, storage_bytes=6 * GIB,
                                     gpu_seconds=1800, external_calls=0, money_minor_units=700),
                     reference_forwards=128, reference_tokens=21_276, metadata_bytes=_SMOKE_METADATA),
        retry_reserve=Pool(amounts=Amounts(questions=0, generation_attempts=22, generated_tokens=580, storage_bytes=2 * GIB,
                                           gpu_seconds=900, external_calls=0, money_minor_units=300),
                           reference_forwards=128, reference_tokens=21_276, metadata_bytes=GIB - _SMOKE_METADATA))


SHARED_INFRASTRUCTURE = 1_000                          # of the 13,500 primary cents of the campaign; 12,500 remain for the execution
SUPERVISED_SECONDS = 2_700


def supervised_allocation(case_ids: Sequence[str]) -> PhaseAllocation:
    """The same with what TV-1-P5 changed: the primary time (SD9) and the time kept for the shutdown (SD12). Nothing else."""
    old = smoke_allocation(case_ids)
    amounts = old.primary.amounts.model_copy(update={"gpu_seconds": SUPERVISED_SECONDS})
    return PhaseAllocation.model_validate({**old.model_dump(), "protected_seconds": PLANNING_SECONDS,
                                           "primary": {**old.primary.model_dump(), "amounts": amounts.model_dump()}})


def approved_resources(m, plan, configuration: CampaignConfiguration, *, first_version: bool = False) -> ResourcePolicy:
    """The policy of the real TV-1. ``first_version``: the one of TV-1-P2, which no execution uses any more. The counts among the approved figures have to be those of the frozen plan; a figure
    that does not fit is a contradiction to report, and neither the work nor the limit is changed."""
    from ...activations.store.sink import CaptureStorageConfig
    from ...config.registry import Registry
    from . import numerics as N
    from .inspection import smoke_cases, smoke_references
    from .preflight import architecture_digest
    from .runner import dense_policy

    cases = smoke_cases(plan)
    counted = [c for c in cases if c.counted]
    phase = (smoke_allocation if first_version else supervised_allocation)([c.case_id for c in cases])
    refs, p = smoke_references(plan), phase.primary
    told = {"questions": (p.amounts.questions, sum(c.group == "natural" for c in counted)),
            "generation attempts": (p.amounts.generation_attempts, sum(c.sequences * c.runs for c in counted)),
            "generated tokens": (p.amounts.generated_tokens, sum(c.sampled_tokens * c.runs for c in counted)),
            "reference work": (p.references, refs["conservative"])}
    wrong = [f"{k}: {a} approved, {b} planned" for k, (a, b) in told.items() if a != b]
    model = Registry.load().model(m.subject_model)
    if wrong or model.architecture is None or model.revision is None or model.tokenizer_revision is None:
        raise SchemaError("the approved limits of TV-1 do not describe the planned smoke: " + ("; ".join(wrong) or "no pinned model"))
    kind, more = (ResourcePolicy, {}) if first_version else (
        SupervisedPolicy, {"infrastructure": InfrastructureAllowance(money_minor_units=SHARED_INFRASTRUCTURE)})
    out = kind(
        **more, predecessor_sha256=configuration.sha256, metadata_primary_bytes=METADATA_PRIMARY, metadata_retry_bytes=METADATA_RETRY,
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
