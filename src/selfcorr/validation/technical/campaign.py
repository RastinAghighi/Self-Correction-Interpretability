"""The approved TV-I2.2 campaign limits, derived from the frozen planning artifacts and checked against them.

A versioned SUCCESSOR of :data:`~.budget.CAMPAIGN`, which keeps its content and digest: that one left questions and
generation attempts unresolved and still describes the planning without retries. The figures below are the owner's
approval of 2026-12; the counts among them are accepted only if the plan, the supplement and the calibration give the
same numbers. Approved limits are a configuration. They are no signature, admit nothing and start nothing."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import model_validator

from ...contracts.base import ContractModel
from ...contracts.common import NonNegStrictInt, PosStrictInt, Sha256Hex
from ...errors import SchemaError
from ...storage.ids import content_digest
from .accounting import execution_ceiling, scenarios
from .budget import CAMPAIGN, GIB, Amounts, CampaignAllocation
from .calibration import EquivalenceCalibration, build_calibration
from .fixture import FixtureManifest
from .plan import METADATA_PLANNING_ALLOWANCE, TechnicalPlan
from .reference import HYBRID, HybridReferencePolicy, ReferenceWork
from .supplement import LongDecodeSupplement
from .work import PlannedWork

APPROVED = CampaignAllocation(
    primary=Amounts(questions=32, generation_attempts=668, generated_tokens=900_000, storage_bytes=450 * GIB,
                    gpu_seconds=18 * 3600, external_calls=0, money_minor_units=13_500),
    # 668 is the number of units that COULD each be retried once, never a number of planned experiments
    retry_reserve=Amounts(questions=0, generation_attempts=668, generated_tokens=100_000, storage_bytes=50 * GIB,
                          gpu_seconds=2 * 3600, external_calls=0, money_minor_units=1_500), currency="USD")


class CampaignConfiguration(ContractModel):
    version: Literal["tv-campaign/2"] = "tv-campaign/2"
    status: Literal["approved limits; no signature and no permission"] = "approved limits; no signature and no permission"
    predecessor_sha256: Sha256Hex
    scope: Literal["one selected required and target plan, its supplement and its calibration"] = \
        "one selected required and target plan, its supplement and its calibration"
    plan_sha256: Sha256Hex
    supplement_sha256: Optional[Sha256Hex]
    calibration_sha256: Optional[Sha256Hex]
    allocation: CampaignAllocation
    # one physical execution of every reference unit under the conservative ceiling, and with one retry of each
    reference_forwards: NonNegStrictInt
    reference_tokens: NonNegStrictInt
    reference_forwards_with_retries: NonNegStrictInt
    reference_tokens_with_retries: NonNegStrictInt
    metadata_allowance_bytes: PosStrictInt = METADATA_PLANNING_ALLOWANCE
    metadata_status: Literal["provisional allowance inside the storage limit; no verified bound"] = \
        "provisional allowance inside the storage limit; no verified bound"

    @model_validator(mode="after")
    def _check(self) -> "CampaignConfiguration":
        if self.allocation.total.unresolved:
            raise ValueError(f"unresolved campaign limits: {self.allocation.total.unresolved}")
        if self.metadata_allowance_bytes > (self.allocation.total.storage_bytes or 0):
            raise ValueError("the metadata allowance lies inside the storage limit")
        return self

    @property
    def sha256(self) -> str:
        return content_digest(self.model_dump(mode="json"))

    @property
    def reference_limit(self) -> ReferenceWork:
        return ReferenceWork(self.reference_forwards_with_retries, self.reference_tokens_with_retries)


def configure(plan: TechnicalPlan, supplement: Optional[LongDecodeSupplement], calibration: Optional[
              EquivalenceCalibration], references: ReferenceWork, *, allocation: CampaignAllocation = APPROVED,
              supplement_policy: HybridReferencePolicy = HYBRID) -> CampaignConfiguration:
    """Binds ``allocation`` to exactly these artifacts. The counts are derived from the slots; a different approved
    count is a contradiction and never corrected in either direction."""
    counts = PlannedWork(plan, supplement, calibration, supplement_policy=supplement_policy).counts()
    problems = [f"{name}: {got} approved, {want} planned" for name, got, want in (
        ("questions", allocation.primary.questions, counts.questions),
        ("generation attempts", allocation.primary.generation_attempts, counts.generation_attempts),
        ("retry attempts", allocation.retry_reserve.generation_attempts, counts.retry_attempts)) if got != want]
    if problems:
        raise SchemaError("the approved limits do not describe this work: " + "; ".join(problems))
    top = execution_ceiling(references, repetitions=1, retries=1)
    assert top is not None
    return CampaignConfiguration(
        predecessor_sha256=CAMPAIGN.sha256, plan_sha256=plan.plan_sha256, allocation=allocation,
        supplement_sha256=supplement.supplement_sha256 if supplement else None,
        calibration_sha256=calibration.sha256 if calibration else None, reference_forwards=references.forwards,
        reference_tokens=references.tokens, reference_forwards_with_retries=top.forwards,
        reference_tokens_with_retries=top.tokens)


def approved_campaign(m: FixtureManifest, plan: TechnicalPlan, supplement: LongDecodeSupplement
                      ) -> tuple[CampaignConfiguration, EquivalenceCalibration]:
    """The campaign the owner's figures belong to: every one of them is recomputed here."""
    name = "hybrid with both calibrations" if plan.reference_policy else "isolated with both calibrations"
    row, calibration = scenarios(m, supplement)["rows"][name], build_calibration(plan)
    generated = row["sampled_tokens"] + row["controlled_incremental_tokens"]
    if generated > APPROVED.primary.generated_tokens or \
            row["stored_payload_bound_bytes"] + METADATA_PLANNING_ALLOWANCE > APPROVED.primary.storage_bytes:
        raise SchemaError("the planned work without retries does not fit the primary allocation")
    return configure(plan, supplement, calibration, ReferenceWork(
        row["reference_forwards_ceiling"], row["reference_tokens_ceiling"])), calibration
