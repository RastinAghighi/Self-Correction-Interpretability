"""Owner-signed execution plans and evidence decisions (M8; D-327, D-328, D-338).

An :class:`ExecutionPlan` is the bounded proposal the project owner reviews ONCE: what runs, with which reviewed
implementation, configuration and models, over which release, how much at most, until when, and what a resumption may
do. :func:`signing_text` renders it as deterministic, readable text - that text is what the owner reads and signs, so
nothing can differ between what was reviewed and what is verified. The signature is a detached OpenSSH signature
(``ssh-keygen -Y sign``); this package only ever verifies (:mod:`selfcorr.authorization`).

An :class:`EvidenceDecision` is the other thing only the owner can sign: resolving a recorded failure against named
passing evidence, or accepting that evidence obtained with one implementation still holds for another.

TV-I2.3 adds the owner decisions of technical validation (:data:`TECHNICAL_DECISIONS`) to the same record, signature
and verification. Each names its :class:`DecisionSubject`; a record without one keeps its exact content and id. None of
them approves an execution, and none can stand in for another kind.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Mapping, Optional

from pydantic import Field, ValidationInfo, field_validator, model_serializer, model_validator

from ..storage.ids import artifact_id, canonical_json, content_digest
from .base import ContractModel, Record, register_record
from .common import NonNegStrictInt, Sha256Hex
from .operation_readiness import (DEPENDENCY_FIELDS, OPERATION_GATES, EvidenceBinding, InfrastructureTrack,
                                  Operation)

PLAN_NAMESPACE = "selfcorr-execution-plan-v1"           # OpenSSH signature namespaces: a signature for one purpose
DECISION_NAMESPACE = "selfcorr-evidence-decision-v1"    # can never be presented for the other
LIMIT_DIMENSIONS = ("questions", "generation_attempts", "generated_tokens", "storage_bytes", "gpu_seconds",
                    "external_calls", "money_minor_units")
_COMPUTE = "compute_plan_id"
# TV-I2.1: what a technical validation plan may name. No trust configuration verifies such a plan yet, so it authorizes
# nothing; the separate authorization path is a later increment.
TECHNICAL_OPERATIONS = ("bounded_pretrained_generation_validation", "bounded_pretrained_validation",
                        "original_activation_capture", "execution_configuration_validation")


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
    purpose: Literal["scientific", "synthetic_test", "technical_validation"]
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
        if self.purpose == "technical_validation" and self.operation not in TECHNICAL_OPERATIONS:
            raise ValueError(f"{self.operation} is no bounded validation operation {TECHNICAL_OPERATIONS}")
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


TECHNICAL_DECISIONS = ("approve_criteria", "review_calibration", "dispose_finding", "approve_reference_method",
                       "accept_qualification")
# How an open finding may be disposed of (Q16, IR14); a failed record is settled by ``resolve_failure`` (D-328)
DISPOSITION_ROUTES = ("frozen_methodology", "corrective_implementation", "scope_exclusion", "methodology_amendment",
                      "completed_retry")


class DecisionSubject(ContractModel):
    """Exactly what a technical decision is about. A receiver derives every value again and compares; the owner's text
    is never taken as a fact about the evidence."""

    version: Literal["tv-decision/1"] = "tv-decision/1"
    subject_id: str = Field(min_length=1)               # incident, or digest of the criteria, calibration or verdict
    outcome: Literal["approved", "rejected"]
    campaign_id: Optional[str] = Field(default=None, min_length=1)
    technical_plan_sha256: Sha256Hex
    configuration_sha256: Optional[Sha256Hex] = None    # None only for criteria, which precede every configuration
    numerical_policy_sha256: Sha256Hex
    reference_policy_sha256: Sha256Hex
    procedure_sha256: Sha256Hex
    scope: tuple[str, ...] = Field(min_length=1)
    evidence: tuple[str, ...] = ()                      # digests of the committed results it is about
    route: Optional[Literal[DISPOSITION_ROUTES]] = None                          # type: ignore[valid-type]
    replacement: tuple[str, ...] = ()                   # digests of the committed results it relies on

    @model_validator(mode="after")
    def _check(self) -> "DecisionSubject":
        for k in ("scope", "evidence", "replacement"):
            v = getattr(self, k)
            if list(v) != sorted(set(v)) or any(not x.strip() for x in v):
                raise ValueError(f"{k}: named once, in order, and never blank")
        if set(self.evidence) & set(self.replacement):
            raise ValueError("a finding is not resolved by itself")
        return self


@register_record
class EvidenceDecision(Record):
    schema_name: Literal["evidence_decision"] = "evidence_decision"
    schema_version: Literal[1] = 1

    reconciliation_id: str = Field(pattern=r"^xrec_[0-9a-f]{24}$")
    purpose: Literal["scientific", "synthetic_test", "technical_validation"]
    kind: Literal["resolve_failure", "accept_implementation_equivalence", "approve_criteria", "review_calibration",
                  "dispose_finding", "approve_reference_method", "accept_qualification"]
    operation: Operation
    explanation: str = Field(min_length=1)
    report_ref: str = Field(min_length=1)
    decided_at: datetime
    failed_evidence_id: Optional[str] = Field(default=None, pattern=r"^gev_[0-9a-f]{24}$")
    relied_on_evidence_id: Optional[str] = Field(default=None, pattern=r"^gev_[0-9a-f]{24}$")
    from_implementation: Optional[str] = None
    to_implementation: Optional[str] = None
    subject: Optional[DecisionSubject] = None           # TV-I2.3; absent in every earlier record

    _ts = field_validator("decided_at")(_aware)

    @model_serializer(mode="wrap")
    def _omit(self, handler) -> dict[str, Any]:
        data = handler(self)
        if data.get("subject", 0) is None:
            del data["subject"]
        return data

    def _technical(self) -> None:
        s, corrected = self.subject, (self.from_implementation, self.to_implementation)
        if s is None or self.failed_evidence_id is not None or self.relied_on_evidence_id is not None:
            raise ValueError(f"{self.kind} names its subject, and no gate evidence")
        if self.purpose == "scientific":
            raise ValueError("a technical decision permits nothing scientific and is not signed for it")
        if not self.explanation.strip() or not self.report_ref.strip():
            raise ValueError("a decision states its justification and its report")
        if (s.route is not None) != (self.kind == "dispose_finding"):
            raise ValueError("a disposition, and nothing else, names its route")
        if (s.configuration_sha256 is None) != (self.kind == "approve_criteria"):
            raise ValueError("every decision after the criteria names the configuration it was made for")
        if (None not in corrected) != (s.route == "corrective_implementation") or (
                None in corrected and corrected != (None, None)) or (corrected[0] is not None and
                                                                      corrected[0] == corrected[1]):
            raise ValueError("a corrective implementation, and nothing else, names two different implementations")
        needs = s.route not in (None, "scope_exclusion")
        if needs != bool(s.replacement):
            raise ValueError("every route except a scope exclusion names its replacement evidence")
        if self.kind != "approve_criteria" and not s.evidence:
            raise ValueError("a decision about evidence names it")

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo) -> "EvidenceDecision":
        if self.kind in TECHNICAL_DECISIONS:
            self._technical()
        else:
            self._stage6()
        if not (info.context or {}).get(_COMPUTE) and \
                self.reconciliation_id != _identifier("evidence_decision", self, "reconciliation_id"):
            raise ValueError("reconciliation_id must be derived from the complete decision content")
        return self

    def _stage6(self) -> None:
        if self.subject is not None or self.purpose == "technical_validation":
            raise ValueError(f"{self.kind} is decided about gate evidence, not about a technical subject")
        failure = self.failed_evidence_id is not None and self.relied_on_evidence_id is not None
        equivalence = self.from_implementation is not None and self.to_implementation is not None
        if failure == equivalence or failure != (self.kind == "resolve_failure"):
            raise ValueError("resolve_failure names the failed and the relied-on evidence; "
                             "accept_implementation_equivalence names both implementations")
        if failure and self.failed_evidence_id == self.relied_on_evidence_id:
            raise ValueError("a failure is not resolved by itself")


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
