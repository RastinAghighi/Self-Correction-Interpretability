"""Annotation records: linked error/correction events in one trace, plus the trace-level class.

The contract encodes only what follows from the class *definitions* in the specification:

* a successful self-correction needs a demonstrable error that is later resolved; it says nothing about the final
  answer (which may still be wrong because of a different error);
* "directly correct" means no error events and a verified-correct final answer.

Policies that are OPEN (mixed events, ambiguous events, truncated traces) are not decided here. A definite class
that depends on such a policy must cite it through ``label_policy_id``; otherwise the trace must stay
``uncertain``.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field, model_validator

from .base import ContractModel, Record, register_record
from .common import AnnotationId, Hex40, NonNegStrictInt, RecordProvenance, Sha256Hex, StrictBool, TraceId

TraceClass = Literal[
    "successful_correction",
    "error_without_correction",
    "directly_correct",
    "unsuccessful_correction",
    "uncertain",
    "excluded",
]
DEFINITE_CLASSES = frozenset(
    {"successful_correction", "error_without_correction", "directly_correct", "unsuccessful_correction"}
)
NEGATIVE_CLASSES = frozenset({"error_without_correction", "directly_correct", "unsuccessful_correction"})
EventOutcome = Literal[
    "corrected",
    "attempt_failed",
    "recognized_not_attempted",
    "not_recognized",
    "correct_to_incorrect",
    "uncertain",
]


class TextSpan(ContractModel):
    """Evidence span. Character offsets index ``generated_text``; token offsets index ``generated_token_ids``.
    Both are half-open ``[start, end)``."""

    char_start: NonNegStrictInt
    char_end: NonNegStrictInt
    token_start: Optional[NonNegStrictInt] = None
    token_end: Optional[NonNegStrictInt] = None
    text: Optional[str] = None

    @model_validator(mode="after")
    def _check(self) -> "TextSpan":
        if self.char_end < self.char_start:
            raise ValueError("char_end must be >= char_start")
        if (self.token_start is None) != (self.token_end is None):
            raise ValueError("token_start and token_end must be given together")
        if self.token_start is not None and self.token_end < self.token_start:  # type: ignore[operator]
            raise ValueError("token_end must be >= token_start")
        if self.text is not None and len(self.text) != self.char_end - self.char_start:
            raise ValueError("span text length must equal char_end - char_start")
        return self


class CorrectionEvent(ContractModel):
    event_id: str = Field(min_length=1, max_length=64)
    error: TextSpan
    error_kind: Optional[str] = None
    revised_from: Optional[TextSpan] = None
    recognition: Optional[TextSpan] = None
    correction_attempt: Optional[TextSpan] = None
    correction_success: Optional[TextSpan] = None
    outcome: EventOutcome
    confidence: Optional[float] = Field(default=None, ge=0, le=1)
    uncertainty_notes: str = ""

    @model_validator(mode="after")
    def _check(self) -> "CorrectionEvent":
        present = {
            "recognition": self.recognition is not None,
            "correction_attempt": self.correction_attempt is not None,
            "correction_success": self.correction_success is not None,
        }
        required = {
            "corrected": {"correction_attempt": True, "correction_success": True},
            "attempt_failed": {"correction_attempt": True, "correction_success": False},
            "recognized_not_attempted": {"recognition": True, "correction_attempt": False, "correction_success": False},
            "not_recognized": {"recognition": False, "correction_attempt": False, "correction_success": False},
            "correct_to_incorrect": {"correction_success": False},
            "uncertain": {},
        }[self.outcome]
        wrong = [name for name, must in required.items() if present[name] != must]
        if wrong:
            raise ValueError(f"outcome {self.outcome!r} is inconsistent with the presence of {wrong}")
        if (self.outcome == "correct_to_incorrect") != (self.revised_from is not None):
            raise ValueError("revised_from (the originally correct content) is given exactly for correct_to_incorrect")
        if self.revised_from is not None and self.revised_from.char_start > self.error.char_start:
            raise ValueError("revised_from must start before the erroneous revision")
        # Evidence must follow causal order: error <= recognition <= attempt <= success (by start offset).
        chain = [self.error, self.recognition, self.correction_attempt, self.correction_success]
        starts = [span.char_start for span in chain if span is not None]
        if starts != sorted(starts):
            raise ValueError("evidence spans must be ordered error <= recognition <= attempt <= success")
        return self

    def spans(self) -> list[TextSpan]:
        return [
            s
            for s in (self.revised_from, self.error, self.recognition, self.correction_attempt, self.correction_success)
            if s is not None
        ]


class JudgeProvenance(ContractModel):
    kind: Literal["llm_judge", "human", "rule", "mock"]
    model_id: Optional[str] = None
    model_revision: Optional[Hex40] = None
    prompt_template_id: Optional[str] = None
    prompt_sha256: Optional[Sha256Hex] = None
    raw_response_sha256: Optional[Sha256Hex] = None
    annotator_pseudonym: Optional[str] = None

    @model_validator(mode="after")
    def _check(self) -> "JudgeProvenance":
        if self.kind == "llm_judge":
            missing = [n for n in ("model_id", "model_revision", "prompt_template_id", "prompt_sha256") if getattr(self, n) is None]
            if missing:
                raise ValueError(f"llm_judge provenance requires {missing}")
        if self.kind == "human" and not self.annotator_pseudonym:
            raise ValueError("human annotation requires an annotator_pseudonym (never a real name)")
        return self


class FinalAnswerCheck(ContractModel):
    correct: Optional[StrictBool]
    method: Literal["math_verify", "exact_match", "task_scorer", "unit_tests", "mock", "not_run"]
    verifier_version: Optional[str] = None
    extracted_answer: Optional[str] = None
    reference_answer: Optional[str] = None

    @model_validator(mode="after")
    def _check(self) -> "FinalAnswerCheck":
        if self.method == "not_run" and self.correct is not None:
            raise ValueError("correct must be null when the final-answer check was not run")
        return self


@register_record
class AnnotationRecord(Record):
    schema_name: Literal["annotation"] = "annotation"
    schema_version: Literal[1] = 1

    annotation_id: AnnotationId
    trace_id: TraceId
    annotation_guideline_version: str = Field(min_length=1)
    events: list[CorrectionEvent] = []
    final_answer: FinalAnswerCheck
    trace_class: TraceClass
    trace_truncated: StrictBool
    label_policy_id: Optional[str] = None
    uncertainty: Optional[float] = Field(default=None, ge=0, le=1)
    review_status: Literal["unreviewed", "auto_accepted", "needs_review", "human_reviewed", "disputed"]
    judge: JudgeProvenance
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "AnnotationRecord":
        ids = [e.event_id for e in self.events]
        if len(ids) != len(set(ids)):
            raise ValueError("event_id values must be unique within an annotation")
        outcomes = [e.outcome for e in self.events]
        cls = self.trace_class
        has = set(outcomes).__contains__

        if cls == "successful_correction" and not has("corrected"):
            raise ValueError("successful_correction requires at least one event with outcome 'corrected'")
        if cls == "unsuccessful_correction":
            if not (has("attempt_failed") or has("correct_to_incorrect")):
                raise ValueError("unsuccessful_correction requires an 'attempt_failed' or 'correct_to_incorrect' event")
            if has("corrected"):
                raise ValueError("unsuccessful_correction cannot contain a 'corrected' event (mixed trace)")
        if cls == "error_without_correction":
            if not (has("not_recognized") or has("recognized_not_attempted")):
                raise ValueError("error_without_correction requires an unrecognized or unaddressed error event")
            if has("corrected") or has("attempt_failed"):
                raise ValueError("error_without_correction cannot contain correction attempts (mixed trace)")
        if cls == "directly_correct":
            if self.events:
                raise ValueError("directly_correct traces have no error events")
            if self.final_answer.correct is not True:
                raise ValueError("directly_correct requires a verified-correct final answer")

        # OPEN policies (D-014): mixed or uncertain events and truncated traces need an explicit policy citation
        # before they can carry a definite class.
        if cls in DEFINITE_CLASSES and self.label_policy_id is None:
            if "uncertain" in outcomes:
                raise ValueError("a definite class with an 'uncertain' event requires label_policy_id")
            if cls == "successful_correction" and any(o != "corrected" for o in outcomes):
                raise ValueError("successful_correction mixed with other error events requires label_policy_id")
            if self.trace_truncated and cls in NEGATIVE_CLASSES:
                raise ValueError("a truncated trace cannot be mapped to a negative class without label_policy_id")

        if self.judge.kind == "mock" and not self.provenance.synthetic:
            raise ValueError("mock-judged annotations must be marked synthetic")
        if self.final_answer.method == "mock" and not self.provenance.synthetic:
            raise ValueError("mock final-answer checks must be marked synthetic")
        return self
