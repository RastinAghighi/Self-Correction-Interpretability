"""Owner-signed execution plans and evidence decisions (M8; D-327, D-328, D-338).

An :class:`ExecutionPlan` is the bounded proposal the project owner reviews ONCE: what runs, with which reviewed
implementation, configuration and models, over which release, how much at most, until when, and what a resumption may
do. :func:`signing_text` renders it as deterministic, readable text - that text is what the owner reads and signs, so
nothing can differ between what was reviewed and what is verified. The signature is a detached OpenSSH signature
(``ssh-keygen -Y sign``); this package only ever verifies (:mod:`selfcorr.authorization`).

An :class:`EvidenceDecision` is the other thing only the owner can sign: resolving a recorded failure against named
passing evidence, or accepting that evidence obtained with one implementation still holds for another.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Mapping, Optional

from pydantic import Field, ValidationInfo, field_validator, model_validator

from ..storage.ids import artifact_id, canonical_json, content_digest
from .base import ContractModel, Record, register_record
from .common import NonNegStrictInt
from .operation_readiness import (DEPENDENCY_FIELDS, OPERATION_GATES, EvidenceBinding, InfrastructureTrack,
                                  Operation)

PLAN_NAMESPACE = "selfcorr-execution-plan-v1"           # OpenSSH signature namespaces: a signature for one purpose
DECISION_NAMESPACE = "selfcorr-evidence-decision-v1"    # can never be presented for the other
LIMIT_DIMENSIONS = ("questions", "generation_attempts", "generated_tokens", "storage_bytes", "gpu_seconds",
                    "external_calls", "money_minor_units")
_COMPUTE = "compute_plan_id"


def _aware(v: datetime) -> datetime:
    if v.tzinfo is None or v.utcoffset() is None:
        raise ValueError("timestamps must be timezone-aware")
    return v


class PlanLimits(ContractModel):
    """Cumulative limits of the WHOLE execution, over every round and resumption. All are stated explicitly: zero
    means none is allowed, and there is no "unlimited"."""

    questions: NonNegStrictInt
    generation_attempts: NonNegStrictInt
    generated_tokens: NonNegStrictInt
    storage_bytes: NonNegStrictInt
    gpu_seconds: NonNegStrictInt
    external_calls: NonNegStrictInt
    money_minor_units: NonNegStrictInt
    currency: Optional[str] = None

    @model_validator(mode="after")
    def _check(self) -> "PlanLimits":
        if (self.money_minor_units > 0) != (self.currency is not None):
            raise ValueError("a monetary limit names its currency, and only then")
        return self

    def amounts(self) -> dict[str, int]:
        return {k: getattr(self, k) for k in LIMIT_DIMENSIONS}


def _identifier(kind: str, record: Record, field: str) -> str:
    return artifact_id(kind, {"content": content_digest(record.model_dump(mode="json", exclude={field}))})


@register_record
class ExecutionPlan(Record):
    schema_name: Literal["execution_plan"] = "execution_plan"
    schema_version: Literal[1] = 1

    plan_id: str = Field(pattern=r"^xplan_[0-9a-f]{24}$")
    purpose: Literal["scientific", "synthetic_test"]
    title: str = Field(min_length=1)
    execution_id: str = Field(pattern=r"^exec-[a-z0-9][a-z0-9-]{2,63}$")    # one execution, never reused
    operation: Operation
    infrastructure_track: InfrastructureTrack
    scope: str = Field(min_length=1)                    # equals OperationContext.execution_scope
    scientific_scope: str = Field(min_length=1)         # what the run may and may not be used for, in words
    implementation_version: str = Field(min_length=1)   # reviewed implementation identity
    bound: EvidenceBinding
    dependencies: dict[str, str] = {}
    thresholds: dict[str, float] = {}
    policies: dict[str, str] = {}
    limits: PlanLimits
    resume_policy: Literal["same_execution_within_remaining_budget", "no_resume"]
    valid_from: datetime
    expires_at: datetime
    proposed_at: datetime

    _ts = field_validator("valid_from", "expires_at", "proposed_at")(_aware)

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo) -> "ExecutionPlan":
        spec = OPERATION_GATES[self.operation]
        if self.purpose == "scientific" and not spec.scientific:
            raise ValueError(f"{self.operation} is an engineering operation; it is not authorized for science")
        missing = [f for f in spec.required_bindings if getattr(self.bound, f) is None]
        if missing:
            raise ValueError(f"the plan leaves required bindings open: {missing}")
        unknown = sorted(set(self.dependencies) - set(DEPENDENCY_FIELDS))
        if unknown:
            raise ValueError(f"unknown dependencies {unknown}")
        if self.expires_at <= self.valid_from:
            raise ValueError("a plan expires after it becomes valid")
        if not (info.context or {}).get(_COMPUTE) and self.plan_id != _identifier("execution_plan", self, "plan_id"):
            raise ValueError("plan_id must be derived from the complete plan content")
        return self


@register_record
class EvidenceDecision(Record):
    schema_name: Literal["evidence_decision"] = "evidence_decision"
    schema_version: Literal[1] = 1

    reconciliation_id: str = Field(pattern=r"^xrec_[0-9a-f]{24}$")
    purpose: Literal["scientific", "synthetic_test"]
    kind: Literal["resolve_failure", "accept_implementation_equivalence"]
    operation: Operation
    explanation: str = Field(min_length=1)
    report_ref: str = Field(min_length=1)
    decided_at: datetime
    failed_evidence_id: Optional[str] = Field(default=None, pattern=r"^gev_[0-9a-f]{24}$")
    relied_on_evidence_id: Optional[str] = Field(default=None, pattern=r"^gev_[0-9a-f]{24}$")
    from_implementation: Optional[str] = None
    to_implementation: Optional[str] = None

    _ts = field_validator("decided_at")(_aware)

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo) -> "EvidenceDecision":
        failure = self.failed_evidence_id is not None and self.relied_on_evidence_id is not None
        equivalence = self.from_implementation is not None and self.to_implementation is not None
        if failure == equivalence or failure != (self.kind == "resolve_failure"):
            raise ValueError("resolve_failure names the failed and the relied-on evidence; "
                             "accept_implementation_equivalence names both implementations")
        if failure and self.failed_evidence_id == self.relied_on_evidence_id:
            raise ValueError("a failure is not resolved by itself")
        if not (info.context or {}).get(_COMPUTE) and \
                self.reconciliation_id != _identifier("evidence_decision", self, "reconciliation_id"):
            raise ValueError("reconciliation_id must be derived from the complete decision content")
        return self


class SignedApproval(ContractModel):
    """A plan and the owner's detached signature over :func:`signing_text` of exactly that plan."""

    plan: ExecutionPlan
    signature: str = Field(min_length=1)


class SignedReconciliation(ContractModel):
    decision: EvidenceDecision
    signature: str = Field(min_length=1)


def build_plan(**data: Any) -> ExecutionPlan:
    draft = ExecutionPlan.model_validate({**data, "plan_id": "xplan_" + "0" * 24}, context={_COMPUTE: True})
    return ExecutionPlan.model_validate({**draft.model_dump(mode="json"),
                                         "plan_id": _identifier("execution_plan", draft, "plan_id")})


def build_decision(**data: Any) -> EvidenceDecision:
    draft = EvidenceDecision.model_validate({**data, "reconciliation_id": "xrec_" + "0" * 24},
                                            context={_COMPUTE: True})
    return EvidenceDecision.model_validate({**draft.model_dump(mode="json"), "reconciliation_id": _identifier(
        "evidence_decision", draft, "reconciliation_id")})


def _lines(data: Mapping[str, Any], prefix: str = "") -> list[str]:
    out = []
    for k in sorted(data):
        v = data[k]
        if isinstance(v, Mapping):
            out += _lines(v, f"{prefix}{k}.") if v else [f"  {prefix}{k}: (none)"]
        else:
            # json-encoded: a line break or look-alike label inside a value cannot fake another line
            out.append(f"  {prefix}{k}: {canonical_json(v)}")
    return out


def signing_text(record: Record) -> str:
    """Deterministic, complete, readable rendering of a plan or decision (LF line ends, trailing newline)."""
    if isinstance(record, ExecutionPlan):
        head = [f"SELFCORR EXECUTION PLAN {record.plan_id}",
                "Signing this text approves ONE execution of the operation below, within these cumulative limits.",
                "Batches, rounds and permitted resumptions need no further approval; any change needs a new plan."]
    elif isinstance(record, EvidenceDecision):
        head = [f"SELFCORR EVIDENCE DECISION {record.reconciliation_id}",
                "Signing this text records an owner decision about existing evidence. It authorizes no execution."]
    else:
        raise TypeError("only execution plans and evidence decisions are signed")
    return "\n".join([*head, "", *_lines(record.model_dump(mode="json")), ""])
