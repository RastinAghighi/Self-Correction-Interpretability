"""Durable technical incidents, retention categories and the evidence of one sequence (TV-I2.1 foundation).

An offline :class:`~.evidence.Incident` names no evidence, so a verified decision (D-328) had nothing to be compared
with. :class:`TechnicalIncident` names the exact failed :class:`GateEvidence`. Only :func:`incident_state` answers
whether it is settled, and only through :func:`~selfcorr.authorization.verify.verified_reconciliations`: the owner
signed a decision about THAT failure and a passing record of the same operation and requirement. Text, an id, a newer
success or a diagnostic severity settles nothing.

Nothing is qualified here, no gate accepts these records, and nothing deletes anything."""

from __future__ import annotations

from typing import Literal, NamedTuple, Optional, Sequence, get_args

from pydantic import Field, StrictInt, ValidationInfo, model_validator

from ...contracts.base import ContractModel, Record, register_record
from ...contracts.common import NonNegStrictInt, RecordProvenance, Sha256Hex
from ...contracts.operation_readiness import GateEvidence, Operation
from ...contracts.purpose import ExecutionIdentity, check_execution_scope, scope_of
from ...errors import SafetyGateError, SchemaError
from ...storage.ids import artifact_id, content_digest
from .budget import Amounts
from .evidence import INCIDENTS, SEVERITY_ACTIONS
from .reference import METHODS, REFERENCE_ORIGIN, HybridCoverage, ReferenceIdentity, SelectionBasis

GEV = r"^gev_[0-9a-f]{24}$"
# What the incident says about the evidence. Only a failure has a failing record; the others are open questions that a
# decision about a failure cannot answer. "inapplicable" and "diagnostic" block only through a blocking rule.
Disposition = Literal["failure", "investigation", "undefined", "incomplete", "blocked", "missing", "inapplicable",
                      "diagnostic"]
_COMPUTE = "compute_incident_id"


class Coordinate(ContractModel):
    sequence_id: str = Field(min_length=1)
    layer: Optional[NonNegStrictInt] = None            # None: every layer, or a quantity without one
    position: Optional[NonNegStrictInt] = None         # logical position


class Scope(ContractModel):
    """What the incident affects. An unresolved scope is everything: isolation is never assumed."""

    resolved: bool
    cells: tuple[str, ...] = ()
    basis: str = ""                                    # why nothing else is affected

    @model_validator(mode="after")
    def _check(self) -> "Scope":
        if self.resolved != bool(self.cells and self.basis.strip()):
            raise ValueError("a resolved scope names its cells and why others are unaffected; an unresolved one neither")
        return self

    def covers(self, cell: str) -> bool:
        return not self.resolved or cell in self.cells


@register_record
class TechnicalIncident(Record):
    schema_name: Literal["technical_incident"] = "technical_incident"
    schema_version: Literal[1] = 1

    incident_id: str = Field(pattern=r"^tinc_[0-9a-f]{24}$")
    execution: ExecutionIdentity
    category: Literal[tuple(INCIDENTS)]                                 # type: ignore[valid-type]
    severity: Literal[0, 1, 2, 3]
    disposition: Disposition
    summary: str = Field(min_length=1)
    blocking_rule: Optional[str] = Field(default=None, min_length=1)
    execution_plan_sha256: Sha256Hex
    technical_plan_sha256: Sha256Hex
    unit_id: Optional[str] = Field(default=None, pattern=r"^tunit_[0-9a-f]{24}$")
    attempt_id: Optional[str] = Field(default=None, pattern=r"^tatt_[0-9a-f]{24}$")
    assignment_id: Optional[str] = Field(default=None, pattern=r"^coll_[0-9a-f]{24}$")
    operation: Operation
    requirement_id: str = Field(min_length=1)
    failed_evidence_id: Optional[str] = Field(default=None, pattern=GEV)
    scope: Scope
    configuration_sha256: Sha256Hex
    numerical_policy_sha256: Sha256Hex
    reference_policy_sha256: Sha256Hex
    dependencies: tuple[tuple[str, str], ...] = ()
    coordinates: tuple[Coordinate, ...] = ()
    consumed: Amounts
    diagnostics_sha256: tuple[Sha256Hex, ...] = ()
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo) -> "TechnicalIncident":
        check_execution_scope(self.execution, self.provenance)
        if self.execution.purpose == "scientific_collection":
            raise ValueError("a technical incident belongs to a technical or synthetic execution")
        if (self.disposition == "failure") != (self.failed_evidence_id is not None):
            raise ValueError("a failure names its failed evidence, and nothing else does")
        if self.disposition == "failure" and self.severity == 3 and self.blocking_rule is None:
            raise ValueError("failed evidence is no mere diagnostic: it names the rule that blocks")
        if (self.attempt_id is None) != (self.unit_id is None):
            raise ValueError("an attempt is named together with its logical unit")
        names = [k for k, _ in self.dependencies]
        if names != sorted(set(names)):
            raise ValueError("dependencies are listed once, in order")
        if not (info.context or {}).get(_COMPUTE) and self.incident_id != _incident_id(self):
            raise ValueError("incident_id is derived from the complete incident content")
        return self

    @property
    def action(self) -> str:
        return SEVERITY_ACTIONS[self.severity]

    @property
    def blocks(self) -> bool:
        """R7: what it blocks by itself. Every failure and every open question does, whatever the severity says."""
        return self.severity < 3 or self.blocking_rule is not None or self.disposition not in (
            "inapplicable", "diagnostic")


def _incident_id(i: TechnicalIncident) -> str:
    return artifact_id("technical_incident", {"content": content_digest(i.model_dump(
        mode="json", exclude={"incident_id", "provenance"}))})


def build_incident(**data) -> TechnicalIncident:
    draft = TechnicalIncident.model_validate({**data, "incident_id": "tinc_" + "0" * 24}, context={_COMPUTE: True})
    return TechnicalIncident.model_validate({**draft.model_dump(mode="json"), "incident_id": _incident_id(draft)})


class IncidentState(NamedTuple):
    state: Literal["open", "resolved_by_verified_decision", "not_blocking"]
    decision_id: Optional[str]
    corrective_evidence_id: Optional[str]
    reasons: list[str]                                 # why it is not settled


def incident_state(incident: TechnicalIncident, evidence: Sequence[GateEvidence], decisions: Sequence = (),
                   trust=None, *, now=None) -> IncidentState:
    """The state that the supplied records support. The incident itself is never rewritten or removed."""
    from ...authorization.verify import verified_reconciliations

    incident = TechnicalIncident.model_validate(incident.model_dump(mode="json"))
    records = [GateEvidence.model_validate(e.model_dump(mode="json")) for e in evidence]
    if not incident.blocks:
        return IncidentState("not_blocking", None, None, [])
    if incident.disposition != "failure":
        return IncidentState("open", None, None, [f"{incident.disposition}: there is no failed evidence that a "
                                                  "decision could settle"])
    failed = next((e for e in records if e.evidence_id == incident.failed_evidence_id), None)
    if failed is None:
        return IncidentState("open", None, None, ["the failed evidence was not supplied"])
    why = []
    if failed.status != "failed" or (failed.operation, failed.requirement_id) != (
            incident.operation, incident.requirement_id):
        why.append("the named evidence is no failure of this operation and requirement")
    if scope_of(failed) != scope_of(incident):
        why.append("the named evidence belongs to another namespace")
    if why:
        return IncidentState("open", None, None, why)
    settled, _, refused = verified_reconciliations(decisions, trust, records, now=now)
    d = settled.get(failed.evidence_id)
    if d is None:
        return IncidentState("open", None, None, refused or ["no owner-signed decision about this failure"])
    relied = next(e for e in records if e.evidence_id == d.relied_on_evidence_id)
    if scope_of(relied) != scope_of(incident):
        return IncidentState("open", None, None, ["the corrective evidence belongs to another namespace"])
    return IncidentState("resolved_by_verified_decision", d.reconciliation_id, relied.evidence_id, [])


# -- retention ---------------------------------------------------------------------------------------------------------------------

RETENTION = {"A": "mandatory durable evidence", "B": "diagnostic evidence", "C": "temporary computation artifact"}
RETENTION_OF = {
    "assignment": "A", "attempt": "A", "trace": "A", "capture_manifest": "A", "original_activations": "A",
    "storage_record": "A", "gate_evidence": "A", "incident": "A", "failure_evidence": "A", "owner_decision": "A",
    "execution_plan": "A", "resource_history": "A", "sequence_evidence": "A", "comparison_summary": "A",
    "profiling_trace": "B", "debug_log": "B", "extended_comparison_dump": "B",
    "reference_activations": "C", "reference_logits": "C", "staging_shard": "C"}


def retention_category(kind: str, *, failed: bool = False) -> str:
    """An unknown kind is mandatory evidence, and so is everything that belongs to a failure. The category permits no
    deletion: the retention obligations of original activations are unchanged and nothing is removed automatically."""
    return "A" if failed else RETENTION_OF.get(kind, "A")


# -- one sequence ---------------------------------------------------------------------------------------------------------------------


class ReferenceArtifact(ContractModel):
    """A recomputed state. It says how it was made and from which input, and never stands in for an original."""

    origin: Literal["technical_reference_never_an_original"] = REFERENCE_ORIGIN                    # type: ignore[assignment]
    execution: ExecutionIdentity
    identity: ReferenceIdentity
    produced_by_attempt: str = Field(pattern=r"^tatt_[0-9a-f]{24}$")

    @model_validator(mode="after")
    def _check(self) -> "ReferenceArtifact":
        if self.execution.input_origin != "reference_computation":
            raise ValueError("a reference artifact comes from a reference computation")
        if self.identity.input_ids_sha256 is None:
            raise ValueError("a produced reference knows the exact ids it read")
        return self


Pair = Literal["A-B", "A-C", "B-C"]                    # cached, isolated prefix, complete causal


class DirectComparison(ContractModel):
    pair: Pair
    index: StrictInt
    outcome: Literal["verified", "investigate", "failed", "missing"]


class SequenceEvidence(ContractModel):
    """What was shown about one sequence of one attempt: obligations derived from the authoritative basis, the hybrid
    coverage judged from them, and the direct comparisons wherever the isolated prefix is required. It qualifies
    nothing, it says nothing about independent configurations, and the candidate policy stays unqualified."""

    execution: ExecutionIdentity
    execution_plan_sha256: Sha256Hex
    attempt_id: str = Field(pattern=r"^tatt_[0-9a-f]{24}$")
    numerical_policy_sha256: Sha256Hex
    configuration_sha256: Sha256Hex
    basis: SelectionBasis                              # realized length, storage boundaries and events
    coverage: HybridCoverage
    comparisons: tuple[DirectComparison, ...] = ()
    independent_configurations: tuple[Sha256Hex, ...] = ()
    qualification: Literal["none"] = "none"

    @model_validator(mode="after")
    def _check(self) -> "SequenceEvidence":
        try:
            self.coverage.check_basis(self.basis)
        except SchemaError as exc:
            raise ValueError(str(exc)) from None
        keys = [(c.pair, c.index) for c in self.comparisons]
        if keys != sorted(set(keys)):
            raise ValueError("a direct comparison is listed once, in order")
        if set(keys) - self._pairs():
            raise ValueError("a direct comparison where no obligation asks for it")
        if self.configuration_sha256 in self.independent_configurations:
            raise ValueError("a configuration does not confirm itself independently")
        return self

    def _pairs(self) -> set[tuple[str, int]]:
        required = self.basis.selection()["required"]
        return {("A-C", r["index"]) for r in required} | {
            (p, r["index"]) for r in required if "isolated_prefix" in r["methods"] for p in ("A-B", "B-C")}

    @property
    def outstanding(self) -> list[str]:
        """Every obligation without a verified outcome, single methods and direct pairs alike. An empty list says that
        no obligation is open, not that the evidence is good: extra observations may have failed. See :meth:`blockers`."""
        done = {(c.pair, c.index): c.outcome for c in self.comparisons}
        rows = {r.index: r.outcomes for r in self.coverage.rows}
        out = [f"{m} {r['index']}: {rows[r['index']][m]}" for r in self.basis.selection()["required"]
               for m in METHODS if m in r["methods"] and rows[r["index"]][m] != "verified"]
        return out + [f"{p} {i}: {done.get((p, i), 'missing')}" for p, i in sorted(self._pairs())
                      if done.get((p, i)) != "verified"]

    def receive(self, authoritative: SelectionBasis) -> "SequenceEvidence":
        """What a receiver calls with the basis IT took from the execution and the store. The record is judged again
        from its content, and its own basis is not believed."""
        again = SequenceEvidence.model_validate(self.model_dump(mode="json"))
        again.coverage.check_basis(authoritative)
        return again

    def blockers(self, authoritative: SelectionBasis) -> list[str]:
        """Everything that stands against using this record as successful evidence, derived again from its content and
        the receiver's basis. Failed evidence stays receivable and reportable; it is only never successful."""
        try:
            e = self.receive(authoritative)
        except (SchemaError, ValueError) as exc:
            return ["not the evidence of this execution: " + " ".join(str(exc).split())]
        # "not_applicable": nothing was required, so nothing was verified
        out = [] if e.coverage.status == "complete" else [f"coverage: {e.coverage.status}"]
        # problems of required methods, rejected and additional observations; then the open direct pairs
        return out + list(e.coverage.problems) + [x for x in e.outstanding if x.split()[0] in get_args(Pair)]

    def require_successful(self, authoritative: SelectionBasis) -> "SequenceEvidence":
        """The only way to consume this record as success. It still qualifies nothing (``qualification`` is none)."""
        problems = self.blockers(authoritative)
        if problems:
            raise SafetyGateError("no successful evidence: " + "; ".join(problems))
        return self.receive(authoritative)
