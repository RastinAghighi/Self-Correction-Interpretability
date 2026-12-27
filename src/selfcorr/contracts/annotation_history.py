"""Immutable annotation history for accepted revised-pipeline traces (M6-D1; D-246, D-259).

Generation and annotation are independent lifecycles. An accepted ``ReasoningTrace`` is never regenerated because
its annotation failed, abstained, was deferred or is still pending. Each annotation outcome is a separate immutable
:class:`AnnotationVersionRecord`; a correction is a NEW version that names the one it supersedes. A scientific
dataset release names its authoritative versions explicitly in an :class:`AnnotationSelectionRecord`; a later
correction produces a new selection and never mutates a frozen one.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field, JsonValue, model_validator

from ..storage.ids import artifact_id, content_digest
from .base import ContractModel, Record, register_record
from .common import RecordProvenance, Sha256Hex
from .trace_annotation import RevisedAnnotationSubject

VERSION_SOURCES = ("automated_judge", "human_adjudication")
DecisionState = Literal["accepted", "escalated", "abstained", "unresolved", "failed"]


def annotation_request_id(trace_id: str, trace_sha256: str, config_digest: str, reference_condition: str,
                          inputs_sha256: Optional[str] = None) -> str:
    payload = {"trace": trace_id, "trace_sha256": trace_sha256, "config": config_digest,
               "reference_condition": reference_condition}
    if inputs_sha256 is not None:                      # M6.1 (D-270): the exact judge inputs
        payload["inputs"] = inputs_sha256
    return artifact_id("annotation_request", payload)


@register_record
class AnnotationRequestRecord(Record):
    schema_name: Literal["annotation_request"] = "annotation_request"
    schema_version: Literal[1] = 1

    request_id: str = Field(pattern=r"^annreq_[0-9a-f]{24}$")
    trace_id: str = Field(pattern=r"^rtrace_[0-9a-f]{24}$")
    subject: RevisedAnnotationSubject
    config_digest: Sha256Hex
    reference_condition: Literal["reference_free", "answer_guided", "solution_guided"]
    rubric_version: str = Field(min_length=1)
    judge: dict[str, JsonValue]
    # M6.1 (D-270): digest of the exact judge inputs - problem wording shown, final-answer verification, reference
    # material and judge configuration
    inputs_sha256: Optional[Sha256Hex] = None
    inputs: dict[str, JsonValue] = {}
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "AnnotationRequestRecord":
        if self.request_id != annotation_request_id(self.trace_id, self.subject.trace_sha256, self.config_digest,
                                                    self.reference_condition, self.inputs_sha256):
            raise ValueError("request_id is derived from the trace, its digest, the configuration, the condition and "
                             "the exact inputs")
        if self.inputs and content_digest(self.inputs) != self.inputs_sha256:
            raise ValueError("inputs_sha256 must be the digest of the recorded inputs")
        return self


def annotation_attempt_id(request_id: str, attempt_number: int) -> str:
    return artifact_id("annotation_attempt", {"request": request_id, "n": attempt_number})


@register_record
class AnnotationAttemptRecord(Record):
    """One durable attempt on a request (M6.1, D-270): every outcome - recorded, pending reply, invalid output or
    worker failure - is published, never kept only in memory."""

    schema_name: Literal["annotation_attempt"] = "annotation_attempt"
    schema_version: Literal[1] = 1

    attempt_id: str = Field(pattern=r"^annatt_[0-9a-f]{24}$")
    request_id: str = Field(pattern=r"^annreq_[0-9a-f]{24}$")
    trace_id: str = Field(pattern=r"^rtrace_[0-9a-f]{24}$")
    attempt_number: int = Field(ge=1)
    outcome: Literal["recorded", "pending_reply", "invalid_output", "worker_error"]
    status: Optional[str] = None
    annotation_version_id: Optional[str] = Field(default=None, pattern=r"^annver_[0-9a-f]{24}$")
    detail: str = ""
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "AnnotationAttemptRecord":
        if self.attempt_id != annotation_attempt_id(self.request_id, self.attempt_number):
            raise ValueError("attempt_id is derived from the request and the attempt number")
        if (self.outcome == "recorded") != (self.annotation_version_id is not None):
            raise ValueError("a recorded attempt (only) names its annotation version")
        if self.outcome == "worker_error" and not self.detail:
            raise ValueError("a worker failure states its error")
        return self


def annotation_version_id(trace_id: str, source: str, basis_id: str, annotation_sha256: str,
                          supersedes: Optional[str]) -> str:
    return artifact_id("annotation_version", {"trace": trace_id, "source": source, "basis": basis_id,
                                              "annotation": annotation_sha256, "supersedes": supersedes})


@register_record
class AnnotationVersionRecord(Record):
    schema_name: Literal["annotation_version"] = "annotation_version"
    schema_version: Literal[1] = 1

    annotation_version_id: str = Field(pattern=r"^annver_[0-9a-f]{24}$")
    trace_id: str = Field(pattern=r"^rtrace_[0-9a-f]{24}$")
    subject: RevisedAnnotationSubject
    source: Literal["automated_judge", "human_adjudication"]
    basis_id: str = Field(min_length=1)                 # annotation request id, or adjudication id
    status: Literal["annotated", "abstained", "failed", "deferred"]
    annotation: dict[str, JsonValue]                   # the validated TraceAnnotation (canonical dict)
    annotation_sha256: Sha256Hex
    config_digest: Optional[Sha256Hex] = None          # automated-judge configuration (frozen config digest)
    reference_condition: Optional[str] = None
    escalation_state: Optional[DecisionState] = None
    supersedes: Optional[str] = Field(default=None, pattern=r"^annver_[0-9a-f]{24}$")
    supersession_reason: Optional[str] = None
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "AnnotationVersionRecord":
        if self.annotation_sha256 != content_digest(self.annotation):
            raise ValueError("annotation_sha256 must be the digest of the annotation content")
        if self.annotation_version_id != annotation_version_id(self.trace_id, self.source, self.basis_id,
                                                               self.annotation_sha256, self.supersedes):
            raise ValueError("annotation_version_id is derived from its content and supersession")
        if (self.supersedes is None) != (self.supersession_reason is None):
            raise ValueError("a superseding version states the version it supersedes and why")
        if self.annotation.get("trace_id") != self.trace_id or self.annotation.get("status") != self.status:
            raise ValueError("the version's trace and status are those of its annotation")
        if self.annotation.get("revised_subject") != self.subject.model_dump(mode="json"):
            raise ValueError("the annotation binds a different revised subject")
        if self.source == "automated_judge" and (self.config_digest is None or self.reference_condition is None):
            raise ValueError("an automated-judge version binds its configuration and reference condition")
        return self


class SelectionEntry(ContractModel):
    trace_id: str = Field(pattern=r"^rtrace_[0-9a-f]{24}$")
    annotation_version_id: str = Field(pattern=r"^annver_[0-9a-f]{24}$")
    annotation_sha256: Sha256Hex
    source: Literal["automated_judge", "human_adjudication"]


class SelectionGap(ContractModel):
    trace_id: str = Field(pattern=r"^rtrace_[0-9a-f]{24}$")
    reason: Literal["no_annotation", "pending", "not_annotated", "conflicting_versions", "not_accepted_by_policy",
                    "basis_unverified"]
    detail: str = ""


@register_record
class AnnotationSelectionRecord(Record):
    """The authoritative annotation version of each trace for ONE scientific dataset release (frozen)."""

    schema_name: Literal["annotation_selection"] = "annotation_selection"
    schema_version: Literal[1] = 1

    selection_id: str = Field(pattern=r"^annsel_[0-9a-f]{24}$")
    release_label: str = Field(min_length=1)
    policy_id: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    entries: list[SelectionEntry] = []
    gaps: list[SelectionGap] = []
    entries_sha256: Sha256Hex
    previous_selection_id: Optional[str] = Field(default=None, pattern=r"^annsel_[0-9a-f]{24}$")
    # M6.1 (D-270): the judge-acceptance basis of automated versions ("unvalidated_fixture" is explicit, never
    # scientific evidence) and the accepted configuration digests
    acceptance_basis: Literal["frozen_judge_acceptance", "unvalidated_fixture"] = "unvalidated_fixture"
    acceptance_ref: Optional[str] = None
    accepted_config_digests: list[str] = []
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "AnnotationSelectionRecord":
        ids = [e.trace_id for e in self.entries] + [g.trace_id for g in self.gaps]
        if len(ids) != len(set(ids)):
            raise ValueError("each trace appears once (selected or listed as a gap)")
        if [e.trace_id for e in self.entries] != sorted(e.trace_id for e in self.entries):
            raise ValueError("entries are sorted by trace id")
        if self.entries_sha256 != selection_digest(self.entries, self.gaps):
            raise ValueError("entries_sha256 must be the digest of the entries and gaps")
        if self.selection_id != selection_record_id(self.release_label, f"{self.policy_id}/{self.policy_version}",
                                                    self.entries_sha256, self.previous_selection_id,
                                                    self.acceptance_basis, self.acceptance_ref,
                                                    self.accepted_config_digests):
            raise ValueError("selection_id is derived from label, policy, entries and predecessor")
        # M6.2 (D-281): no authoritative judge acceptance-result workflow exists yet, so no selection may claim frozen
        # acceptance (also on deserialization); the explicit fixture basis exists only in synthetic test records and
        # is never scientific evidence
        if self.acceptance_basis == "frozen_judge_acceptance":
            raise ValueError("frozen judge acceptance is refused: no authoritative Stage 5 acceptance-result evidence "
                             "exists to verify it (missing dependency, D-281)")
        if self.acceptance_basis == "unvalidated_fixture" and not self.provenance.synthetic:
            raise ValueError("an unvalidated_fixture acceptance basis exists only in synthetic test records; it is "
                             "never exportable as scientific evidence")
        return self

    def version_for(self, trace_id: str) -> Optional[str]:
        return next((e.annotation_version_id for e in self.entries if e.trace_id == trace_id), None)


def selection_record_id(label, policy, entries_sha256, previous, basis, ref, digests) -> str:
    payload = {"label": label, "policy": policy, "entries": entries_sha256, "previous": previous}
    if basis != "unvalidated_fixture" or ref is not None or digests:
        payload["acceptance"] = {"basis": basis, "ref": ref, "configs": sorted(digests)}
    return artifact_id("annotation_selection", payload)


def selection_digest(entries, gaps) -> str:
    return content_digest({"entries": [e.model_dump(mode="json") for e in entries],
                           "gaps": [g.model_dump(mode="json") for g in sorted(gaps, key=lambda g: g.trace_id)]})
