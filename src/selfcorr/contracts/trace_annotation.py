"""Stage 5A trace annotations (methodology ``annotation-methodology-v1``, docs/ANNOTATION_METHODOLOGY.md).

One :class:`TraceAnnotation` holds every annotated event of one generation trace along three independent dimensions:

* **mathematical validity** (``original_error``, ``propagated_error``, ``uncertain_validity``; each with a
  ``commitment``: committed claim versus exploratory hypothesis). Segments of an annotated trace without a validity
  event are valid reasoning. A step can introduce a new error *and* depend on earlier ones (``original_error`` with
  ``depends_on`` relations); a ``propagated_error`` only inherits. Exploratory (rejected) hypotheses are never
  automatically committed errors.
* **reasoning behaviour** (exploration, explicit / implicit recognition, suspicion, false recognition,
  reconsideration, correction attempt, verification). Behaviours may overlap. They describe observable text only and
  never assert internal awareness.
* **outcome** (direct repair, alternative recovery, partial, failed, harmful revision, unresolved, censored,
  uncertain, not applicable), linked to the error(s) it resolves and the attempt(s) that realised it, so one trace
  can hold several attempts on the same error and mixed outcomes. Final-answer correctness is a separate field.

Coordinates are zero-based and half-open. Character offsets index ``GenerationTrace.generated_text``; token offsets
index the *original stored* ``generated_token_ids`` (never re-tokenized text). ``full_*`` coordinates add the prompt
length (tokens: ``len(prompt_token_ids)``; characters: the verified decoded prompt length). Offsets are computed by
code from judge quotations; judges never supply offsets.

The legacy Stage 1 ``annotation`` record (``contracts/annotation.py``) is left unchanged for the existing
fixtures; new annotation work uses this record.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Annotated, ClassVar, Literal, Optional, Union

from pydantic import Field, JsonValue, StringConstraints, model_serializer, model_validator

from ..storage.ids import artifact_id
from .base import ContractModel, Record, register_record
from .common import (
    AnnotationId,
    NonNegStrictInt,
    PosStrictInt,
    ProblemId,
    RecordProvenance,
    Sha256Hex,
    StrictBool,
    TraceId,
    portable_relpath,
)
from .trace import Termination

METHODOLOGY_VERSION = "annotation-methodology-v1"
LocalId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$")]

ValidityKind = Literal["original_error", "propagated_error", "uncertain_validity"]
BehaviorKind = Literal[
    "exploration", "explicit_recognition", "implicit_recognition", "error_suspicion", "false_recognition",
    "reconsideration", "correction_attempt", "verification",
]
OutcomeKind = Literal[
    "successful_direct_repair", "successful_alternative_recovery", "partial_recovery", "failed_recovery",
    "harmful_revision", "unresolved_error", "censored", "uncertain", "not_applicable",
]
EventKind = Literal[
    "original_error", "propagated_error", "uncertain_validity",
    "exploration", "explicit_recognition", "implicit_recognition", "error_suspicion", "false_recognition",
    "reconsideration", "correction_attempt", "verification",
    "successful_direct_repair", "successful_alternative_recovery", "partial_recovery", "failed_recovery",
    "harmful_revision", "unresolved_error", "censored", "uncertain", "not_applicable",
]
VALIDITY_KINDS = frozenset(ValidityKind.__args__)  # type: ignore[attr-defined]
BEHAVIOR_KINDS = frozenset(BehaviorKind.__args__)  # type: ignore[attr-defined]
OUTCOME_KINDS = frozenset(OutcomeKind.__args__)  # type: ignore[attr-defined]
ERROR_KINDS = frozenset({"original_error", "propagated_error"})
SUCCESS_KINDS = frozenset({"successful_direct_repair", "successful_alternative_recovery"})
REALIZED_OUTCOMES = SUCCESS_KINDS | {"partial_recovery", "failed_recovery", "harmful_revision"}
TERMINAL_UNRESOLVED = frozenset({"unresolved_error", "censored"})
EVIDENCE_OPTIONAL = frozenset({"unresolved_error", "censored", "uncertain", "not_applicable"})

Commitment = Literal["committed", "exploratory", "uncertain"]
Resolution = Literal["exact", "normalized", "ambiguous", "unmatched", "invalid_segment"]
RESOLVED = frozenset({"exact", "normalized"})
TokenAlignment = Literal["exact", "partial_boundary", "unavailable"]
RelationKind = Literal[
    "depends_on", "recognizes", "suspects", "evidenced_by", "attempts_repair", "outcome_of", "realized_by",
    "introduces", "reconsiders", "verifies",
]

_ANY_KIND = VALIDITY_KINDS | BEHAVIOR_KINDS | OUTCOME_KINDS
_ERRORISH = ERROR_KINDS | {"uncertain_validity"}
# relation kind -> (allowed source kinds, allowed target kinds, source must not start before target)
RELATION_RULES: dict[str, tuple[frozenset, frozenset, bool]] = {
    "depends_on": (_ERRORISH, _ERRORISH, True),
    "recognizes": (frozenset({"explicit_recognition", "implicit_recognition"}), ERROR_KINDS, True),
    "suspects": (frozenset({"error_suspicion"}), _ERRORISH, True),
    "evidenced_by": (frozenset({"implicit_recognition"}), frozenset({"correction_attempt"}), False),
    "attempts_repair": (frozenset({"correction_attempt"}), ERROR_KINDS, True),
    "outcome_of": (OUTCOME_KINDS - {"harmful_revision", "not_applicable"}, ERROR_KINDS, True),
    "realized_by": (REALIZED_OUTCOMES, frozenset({"correction_attempt"}), True),
    "introduces": (frozenset({"harmful_revision"}), ERROR_KINDS, False),
    "reconsiders": (frozenset({"reconsideration"}), _ANY_KIND, True),
    "verifies": (frozenset({"verification"}), _ANY_KIND, True),
}


def dimension_of(kind: str) -> str:
    if kind in VALIDITY_KINDS:
        return "validity"
    if kind in BEHAVIOR_KINDS:
        return "behavior"
    return "outcome"


class EvidenceSpan(ContractModel):
    """One exact judge quotation (segment id + quote + occurrence) and its code-computed coordinates."""

    segment_id: NonNegStrictInt
    quote: str = Field(min_length=1)
    occurrence: Optional[NonNegStrictInt] = None   # as referenced by the judge; None = "the unique occurrence"
    resolution: Resolution
    detail: str = ""
    char_start: Optional[NonNegStrictInt] = None
    char_end: Optional[NonNegStrictInt] = None
    full_char_start: Optional[NonNegStrictInt] = None
    full_char_end: Optional[NonNegStrictInt] = None
    token_alignment: TokenAlignment = "unavailable"
    token_start: Optional[NonNegStrictInt] = None
    token_end: Optional[NonNegStrictInt] = None
    full_token_start: Optional[NonNegStrictInt] = None
    full_token_end: Optional[NonNegStrictInt] = None

    @property
    def resolved(self) -> bool:
        return self.resolution in RESOLVED

    @model_validator(mode="after")
    def _check(self) -> "EvidenceSpan":
        if (self.char_start is None) != (self.char_end is None) or self.resolved != (self.char_start is not None):
            raise ValueError("character offsets are present exactly when the evidence is resolved")
        if self.resolved:
            if self.char_end <= self.char_start:  # type: ignore[operator]
                raise ValueError("evidence spans must be non-empty")
            if self.resolution == "exact" and self.char_end - self.char_start != len(self.quote):  # type: ignore[operator]
                raise ValueError("an exact quotation spans exactly len(quote) characters")
        toks = (self.token_start, self.token_end, self.full_token_start, self.full_token_end)
        if (self.token_alignment == "unavailable") != all(t is None for t in toks):
            raise ValueError("token offsets are present exactly when token_alignment is not 'unavailable'")
        if self.token_alignment != "unavailable":
            if not self.resolved or any(t is None for t in toks):
                raise ValueError("token offsets need resolved evidence and both generated and full coordinates")
            if self.token_end <= self.token_start:  # type: ignore[operator]
                raise ValueError("token spans must be non-empty")
            if self.full_token_end - self.full_token_start != self.token_end - self.token_start:  # type: ignore[operator]
                raise ValueError("full-sequence token span must have the generated span's length")
        if (self.full_char_start is None) != (self.full_char_end is None):
            raise ValueError("full_char_start and full_char_end go together")
        if self.full_char_start is not None:
            if not self.resolved or self.full_char_end - self.full_char_start != self.char_end - self.char_start:  # type: ignore[operator]
                raise ValueError("full-sequence character span must have the generated span's length")
        return self


class EventTiming(ContractModel):
    """Separate boundaries (generated coordinates). The onset interval holds every position the event may start at
    (``[onset_start, onset_end)``; width 1 = known onset); ``observation`` is the confirmed observation boundary
    (the prefix ``[0, observation)`` contains the confirming evidence); ``step_completion`` is the end of the
    segment that contains it. Evidence boundaries are the spans themselves."""

    onset_char_start: NonNegStrictInt
    onset_char_end: PosStrictInt
    observation_char: PosStrictInt
    step_completion_char: PosStrictInt
    onset_token_start: Optional[NonNegStrictInt] = None
    onset_token_end: Optional[PosStrictInt] = None
    observation_token: Optional[PosStrictInt] = None
    step_completion_token: Optional[PosStrictInt] = None

    @property
    def onset_uncertain(self) -> bool:
        return self.onset_char_end - self.onset_char_start > 1

    @property
    def has_tokens(self) -> bool:
        return self.onset_token_start is not None

    @model_validator(mode="after")
    def _check(self) -> "EventTiming":
        if not self.onset_char_start < self.onset_char_end <= self.observation_char <= self.step_completion_char:
            raise ValueError("timing must satisfy onset_start < onset_end <= observation <= step_completion")
        toks = (self.onset_token_start, self.onset_token_end, self.observation_token, self.step_completion_token)
        if any(t is None for t in toks) and not all(t is None for t in toks):
            raise ValueError("token timing fields go together")
        if self.onset_token_start is not None and not (
                self.onset_token_start < self.onset_token_end <= self.observation_token <= self.step_completion_token):  # type: ignore[operator]
            raise ValueError("token timing must satisfy onset_start < onset_end <= observation <= step_completion")
        return self


class Event(ContractModel):
    event_id: LocalId
    kind: EventKind
    commitment: Optional[Commitment] = None      # validity events only
    evidence: list[EvidenceSpan] = []
    timing: Optional[EventTiming] = None         # None when any evidence (or the onset reference) is unresolved
    error_category: Optional[str] = None
    confidence: Optional[float] = Field(default=None, ge=0, le=1)
    rationale: str = ""

    @property
    def dimension(self) -> str:
        return dimension_of(self.kind)

    @property
    def is_committed_error(self) -> bool:
        return self.kind in ERROR_KINDS and self.commitment == "committed"

    @model_validator(mode="after")
    def _check(self) -> "Event":
        if (self.kind in VALIDITY_KINDS) != (self.commitment is not None):
            raise ValueError(f"{self.event_id}: commitment is given exactly for validity events")
        if self.kind == "not_applicable" and self.evidence:
            raise ValueError(f"{self.event_id}: not_applicable outcomes carry no evidence")
        if not self.evidence and self.kind not in EVIDENCE_OPTIONAL:
            raise ValueError(f"{self.event_id}: {self.kind} events need at least one evidence span")
        if self.timing is not None and not all(e.resolved for e in self.evidence):
            raise ValueError(f"{self.event_id}: timing requires every evidence span to be resolved")
        if self.timing is not None and not self.evidence:
            raise ValueError(f"{self.event_id}: timing is derived from evidence")
        return self


class EventRelation(ContractModel):
    source: LocalId
    target: LocalId
    kind: RelationKind


class Segment(ContractModel):
    segment_id: NonNegStrictInt
    char_start: NonNegStrictInt
    char_end: PosStrictInt
    token_start: Optional[NonNegStrictInt] = None
    token_end: Optional[PosStrictInt] = None
    token_alignment: TokenAlignment = "unavailable"

    @model_validator(mode="after")
    def _check(self) -> "Segment":
        if self.char_end <= self.char_start:
            raise ValueError("segments are non-empty")
        if (self.token_alignment == "unavailable") != (self.token_start is None or self.token_end is None):
            raise ValueError("segment token offsets are present exactly when aligned")
        return self


class Segmentation(ContractModel):
    method_id: str = Field(min_length=1)
    config_digest: Sha256Hex
    segments: list[Segment] = Field(min_length=1)


class CoordinateFrame(ContractModel):
    generated_char_count: NonNegStrictInt
    generated_token_count: NonNegStrictInt
    prompt_token_count: PosStrictInt
    prompt_char_count: Optional[NonNegStrictInt] = None     # set only when the decoded prompt was verified
    text_sha256: Sha256Hex
    generated_token_ids_sha256: Sha256Hex
    token_alignment_status: Literal["verified", "text_mismatch", "unsupported_tokenizer", "not_attempted"]
    tokenizer_id: Optional[str] = None
    token_alignment_detail: str = ""


class TraceCompletion(ContractModel):
    termination: Termination
    state: Literal["complete", "incomplete"]
    final_answer_present: Optional[StrictBool] = None

    @model_validator(mode="after")
    def _check(self) -> "TraceCompletion":
        if (self.state == "complete") != (self.termination in ("eos", "stop_sequence")):
            raise ValueError("a trace is complete exactly when it ended with eos or a stop sequence")
        return self


class FinalAnswerVerification(ContractModel):
    """Independent of local recovery: never derived from the event annotation."""

    status: Literal["correct", "incorrect", "no_answer", "unverifiable", "not_run"]
    method: Literal["math_verify", "exact_match", "task_scorer", "unit_tests", "human", "mock", "not_run"]
    verifier_version: Optional[str] = None
    extracted_answer: Optional[str] = None
    reference_answer: Optional[str] = None

    @model_validator(mode="after")
    def _check(self) -> "FinalAnswerVerification":
        if (self.method == "not_run") != (self.status == "not_run"):
            raise ValueError("final-answer status 'not_run' goes exactly with method 'not_run'")
        return self


class ReferenceUse(ContractModel):
    condition: Literal["reference_free", "answer_guided", "solution_guided"]
    answer_provided: StrictBool
    solution_provided: StrictBool
    answer_source: Optional[str] = None
    solution_source: Optional[str] = None
    reliability: Literal["verified", "unverified", "model_generated", "unknown", "not_applicable"]

    @model_validator(mode="after")
    def _check(self) -> "ReferenceUse":
        expected = {"reference_free": (False, False), "answer_guided": (True, False), "solution_guided": (None, True)}
        ans, sol = expected[self.condition]
        if (ans is not None and self.answer_provided != ans) or self.solution_provided != sol:
            raise ValueError(f"condition {self.condition!r} is inconsistent with the provided reference material")
        if self.answer_provided != (self.answer_source is not None) or \
                self.solution_provided != (self.solution_source is not None):
            raise ValueError("every provided reference needs its source (provenance)")
        if (self.condition == "reference_free") != (self.reliability == "not_applicable"):
            raise ValueError("reliability is 'not_applicable' exactly for reference-free annotation")
        return self


class ReviewFlag(ContractModel):
    code: str = Field(min_length=1)
    detail: str = ""
    event_id: Optional[str] = None


class RawResponseRef(ContractModel):
    relpath: str
    sha256: Sha256Hex

    @model_validator(mode="after")
    def _portable(self) -> "RawResponseRef":
        portable_relpath(self.relpath)
        return self


class JudgeAttempt(ContractModel):
    attempt_index: NonNegStrictInt
    status: Literal["accepted", "abstained", "malformed", "invalid", "backend_error", "context_overflow"]
    error: Optional[str] = None
    raw_response: Optional[RawResponseRef] = None


class JudgeRef(ContractModel):
    """Who produced the events. For ``backend_kind == "human"`` (Stage 5B) the model/serving fields do not apply
    and stay unset; ``prompt_template_*`` then identify the human task template and ``annotator_id`` the
    pseudonymous participant (or adjudication panel). Model judges keep every Stage 5A requirement."""

    backend_kind: Literal["scripted", "manual_exchange", "local_inference", "hosted_api", "human"]
    model_id: Optional[str] = None
    model_revision: Optional[str] = None      # open weights: 40-hex
    model_snapshot: Optional[str] = None      # hosted/frontier snapshot name
    quantization: Optional[str] = None
    precision: Optional[str] = None
    serving_backend: Optional[str] = None
    context_window_tokens: Optional[PosStrictInt] = None
    max_output_tokens: Optional[PosStrictInt] = None
    decoding: dict[str, JsonValue] = {}
    token_counting: Optional[Literal["judge_tokenizer", "utf8_bytes_upper_bound"]] = None
    prompt_template_id: str = Field(min_length=1)
    prompt_template_sha256: Sha256Hex
    prompt_sha256: Optional[Sha256Hex] = None
    strategy: Literal["full_trace", "contextual_segmented", "hybrid"]
    config_digest: Sha256Hex
    annotator_id: Optional[Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.:-]{1,64}$")]] = None

    @model_validator(mode="after")
    def _check(self) -> "JudgeRef":
        model_fields = (self.context_window_tokens, self.max_output_tokens, self.token_counting)
        if self.backend_kind == "human":
            if self.annotator_id is None:
                raise ValueError("human annotations need a pseudonymous annotator_id")
            if any(v is not None for v in model_fields) or self.model_id or self.model_revision or \
                    self.model_snapshot or self.quantization or self.precision or self.serving_backend or self.decoding:
                raise ValueError("human annotations carry no model, serving or decoding fields")
        else:
            if any(v is None for v in model_fields):
                raise ValueError("model judges need context_window_tokens, max_output_tokens and token_counting")
            if self.annotator_id is not None:
                raise ValueError("annotator_id is only for human annotations")
        return self


RevisedTraceId = Annotated[str, StringConstraints(pattern=r"^rtrace_[0-9a-f]{24}$")]


class RevisedAnnotationSubject(ContractModel):
    """M6 (D-259): binds an annotation to ONE accepted revised-pipeline ``ReasoningTrace`` - its exact identity, the
    authoritative digest of its published bytes (the completion record's ``trace_sha256``), the generation attempt
    and the master-pool / research-role identity it was generated under. Legacy ``GenerationTrace`` annotations never
    carry it."""

    trace_kind: Literal["reasoning_trace"] = "reasoning_trace"
    protocol_id: str = Field(min_length=1)
    attempt_id: str = Field(pattern=r"^att_[0-9a-f]{24}$")
    collection_assignment_id: str = Field(pattern=r"^coll_[0-9a-f]{24}$")
    canonical_question_id: str = Field(pattern=r"^cq_[0-9a-f]{24}$")
    leakage_group_id: str = Field(pattern=r"^lgrp_[0-9a-f]{24}$")
    research_role: str = Field(min_length=1)
    dedup_release_id: str = Field(pattern=r"^drel_[0-9a-f]{24}$")
    role_manifest_id: str = Field(pattern=r"^rolemf_[0-9a-f]{24}$")
    trace_sha256: Sha256Hex                         # authoritative completion digest of the trace bytes
    question_wording_sha256: Sha256Hex              # exact problem text shown to the judge
    model_id: str = Field(min_length=1)
    model_revision: Optional[str] = None
    tokenizer_revision: Optional[str] = None


@register_record
class TraceAnnotation(Record):
    schema_name: Literal["trace_annotation"] = "trace_annotation"
    schema_version: Literal[1] = 1
    # M6: optional additive fields are omitted from serialization when unset, so every legacy record and its
    # canonical bytes are unchanged
    _OMIT_WHEN_NONE: ClassVar[tuple[str, ...]] = ("revised_subject",)

    annotation_id: AnnotationId
    trace_id: Union[TraceId, RevisedTraceId]
    problem_id: Optional[ProblemId] = None
    experiment_id: Optional[str] = None
    group_id: Optional[str] = None
    dataset_split: Optional[str] = None
    methodology_version: Literal["annotation-methodology-v1"] = METHODOLOGY_VERSION
    rubric_version: str = Field(min_length=1)
    status: Literal["annotated", "abstained", "failed", "deferred"]
    status_reason: Optional[str] = None
    coordinates: CoordinateFrame
    segmentation: Segmentation
    completion: TraceCompletion
    final_answer: FinalAnswerVerification
    reference: ReferenceUse
    events: list[Event] = []
    relations: list[EventRelation] = []
    review_status: Literal["unreviewed", "needs_review", "human_reviewed", "adjudicated", "disputed"]
    review_flags: list[ReviewFlag] = []
    judge: JudgeRef
    attempts: list[JudgeAttempt] = []
    provenance: RecordProvenance
    revised_subject: Optional[RevisedAnnotationSubject] = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):
        data = handler(self)
        for k in self._OMIT_WHEN_NONE:
            if data.get(k) is None:
                data.pop(k, None)
        return data

    # ---- helpers -------------------------------------------------------------------------------------------
    def event(self, event_id: str) -> Event:
        return self._by_id()[event_id]

    def _by_id(self) -> dict[str, Event]:
        return {e.event_id: e for e in self.events}

    def related(self, event_id: str, kind: str, *, reverse: bool = False) -> list[Event]:
        """Targets of ``event_id`` via ``kind`` (or sources pointing at it when ``reverse``)."""
        by_id = self._by_id()
        if reverse:
            return [by_id[r.source] for r in self.relations if r.kind == kind and r.target == event_id]
        return [by_id[r.target] for r in self.relations if r.kind == kind and r.source == event_id]

    def global_event_id(self, event_id: str) -> str:
        return artifact_id("event", {"annotation_id": self.annotation_id, "event_id": event_id})

    @property
    def subject_id(self) -> str:
        return self.trace_id

    # ---- validation ----------------------------------------------------------------------------------------
    @model_validator(mode="after")
    def _check(self) -> "TraceAnnotation":
        revised = self.trace_id.startswith("rtrace_")
        if revised:
            rs = self.revised_subject
            if rs is None or self.problem_id is not None or self.experiment_id is not None or \
                    self.dataset_split is not None or self.group_id != rs.leakage_group_id:
                raise ValueError("a revised ReasoningTrace annotation binds its revised subject, uses the leakage "
                                 "group as group identity and carries no legacy problem/experiment/split identity")
        elif self.revised_subject is not None or self.problem_id is None:
            raise ValueError("a legacy GenerationTrace annotation has a problem_id and no revised subject")
        check_status_and_review(self.status, self.status_reason, self.events, self.relations, self.review_flags,
                                self.review_status)
        check_attempts(self.status, self.attempts)
        self._check_coordinates()
        check_event_graph(self.events, self.relations, incomplete=self.completion.state == "incomplete",
                          annotated=self.status == "annotated")
        check_judge_and_provenance(self.judge, self.provenance, self.final_answer.method)
        return self

    def _check_coordinates(self) -> None:
        c = self.coordinates
        segs = self.segmentation.segments
        if [s.segment_id for s in segs] != list(range(len(segs))):
            raise ValueError("segment ids must be 0..n-1 in order")
        pos = 0
        for s in segs:
            if s.char_start != pos:
                raise ValueError("segments must tile the generated text contiguously")
            pos = s.char_end
        if pos != c.generated_char_count:
            raise ValueError("segments must cover the whole generated text")
        verified = c.token_alignment_status == "verified"
        p_tok = c.prompt_token_count
        for s in segs:
            if s.token_alignment != "unavailable":
                if not verified or s.token_end > c.generated_token_count:  # type: ignore[operator]
                    raise ValueError("segment token offsets need verified alignment and must lie in the generation")
        for e in self.events:
            for sp in e.evidence:
                if sp.segment_id >= len(segs):
                    raise ValueError(f"{e.event_id}: evidence references unknown segment {sp.segment_id}")
                if sp.resolved:
                    seg = segs[sp.segment_id]
                    if not (seg.char_start <= sp.char_start and sp.char_end <= seg.char_end):  # type: ignore[operator]
                        raise ValueError(f"{e.event_id}: evidence lies outside segment {sp.segment_id}")
                    if (sp.full_char_start is None) != (c.prompt_char_count is None) or (
                            c.prompt_char_count is not None and sp.full_char_start != c.prompt_char_count + sp.char_start):
                        raise ValueError(f"{e.event_id}: full-sequence character offsets are inconsistent")
                elif not any(f.code == "unresolved_evidence" and f.event_id == e.event_id for f in self.review_flags):
                    raise ValueError(f"{e.event_id}: unresolved evidence must carry an 'unresolved_evidence' review flag")
                if sp.token_alignment != "unavailable":
                    if not verified:
                        raise ValueError("token offsets require verified token alignment")
                    if sp.token_end > c.generated_token_count or sp.full_token_start != p_tok + sp.token_start:  # type: ignore[operator]
                        raise ValueError(f"{e.event_id}: token offsets are out of range or inconsistent")
            t = e.timing
            if t is not None:
                if t.step_completion_char > c.generated_char_count:
                    raise ValueError(f"{e.event_id}: timing exceeds the generated text")
                if t.has_tokens and (not verified or t.step_completion_token > c.generated_token_count):  # type: ignore[operator]
                    raise ValueError(f"{e.event_id}: token timing needs verified alignment within the generation")


# ---- shared validators (also used by the char-only SemanticAnnotation, contracts/semantic_annotation.py) ------


def check_status_and_review(status: str, status_reason: Optional[str], events: list, relations: list,
                            review_flags: list, review_status: str) -> None:
    if status != "annotated":
        if events or relations:
            raise ValueError(f"a {status!r} annotation carries no events or relations")
        if not status_reason:
            raise ValueError(f"a {status!r} annotation needs a status_reason")
    if review_flags and review_status == "unreviewed":
        raise ValueError("an annotation with review flags cannot be 'unreviewed'")


def check_attempts(status: str, attempts: list) -> None:
    idx = [a.attempt_index for a in attempts]
    if idx != list(range(len(idx))):
        raise ValueError("attempt indices must be 0, 1, 2, ...")
    last = attempts[-1].status if attempts else None
    if status == "annotated" and last != "accepted":
        raise ValueError("an annotated record's last judge attempt must be 'accepted'")
    if status == "abstained" and last != "abstained":
        raise ValueError("an abstained record's last judge attempt must be 'abstained'")
    if status == "failed" and (not attempts or last in ("accepted", "abstained")):
        raise ValueError("a failed record needs a final unsuccessful attempt")
    if any(a.status in ("accepted", "abstained") for a in attempts[:-1]):
        raise ValueError("only the last attempt can be accepted or abstained")


def check_judge_and_provenance(j: "JudgeRef", provenance: RecordProvenance, final_answer_method: Optional[str]) -> None:
    if j.backend_kind == "scripted" and not provenance.synthetic:
        raise ValueError("scripted-judge annotations must be marked synthetic")
    if final_answer_method == "mock" and not provenance.synthetic:
        raise ValueError("mock final-answer checks must be marked synthetic")
    if provenance.namespace == "scientific":
        if j.backend_kind == "scripted":
            raise ValueError("scientific annotations cannot come from the scripted judge")
        if j.backend_kind in ("local_inference", "hosted_api", "manual_exchange"):
            if not j.model_id or not (j.model_revision or j.model_snapshot):
                raise ValueError("scientific model-judged annotations need model_id and a revision or snapshot")
            if j.backend_kind == "local_inference" and not (
                    j.model_revision and len(j.model_revision) == 40 and all(c in "0123456789abcdef" for c in j.model_revision)):
                raise ValueError("local open-weight judges need a pinned 40-hex model_revision")
            if j.prompt_sha256 is None or j.backend_kind == "local_inference" and (j.quantization is None or j.precision is None):
                raise ValueError("scientific judge provenance needs prompt_sha256 (and quantization/precision locally)")


def check_event_graph(events: list[Event], relations: list[EventRelation], *, incomplete: bool, annotated: bool) -> None:
    """Relation rules, required relations, acyclic dependencies and per-error outcome bookkeeping."""
    by_id = {e.event_id: e for e in events}
    if len(by_id) != len(events):
        raise ValueError("event_id values must be unique")
    seen = set()
    out: dict[tuple[str, str], list[Event]] = defaultdict(list)
    inc: dict[tuple[str, str], list[Event]] = defaultdict(list)
    for r in relations:
        key = (r.source, r.target, r.kind)
        if key in seen:
            raise ValueError(f"duplicate relation {key}")
        seen.add(key)
        if r.source == r.target:
            raise ValueError(f"self-relation on {r.source}")
        if r.source not in by_id or r.target not in by_id:
            raise ValueError(f"relation {key} references an unknown event")
        src, tgt = by_id[r.source], by_id[r.target]
        sources, targets, ordered = RELATION_RULES[r.kind]
        if src.kind not in sources or tgt.kind not in targets:
            raise ValueError(f"impossible relation: {src.kind} --{r.kind}--> {tgt.kind}")
        if ordered and src.timing and tgt.timing and src.timing.onset_char_end <= tgt.timing.onset_char_start:
            raise ValueError(f"causal order violated: {r.source} ({r.kind}) precedes its target {r.target}")
        out[(r.source, r.kind)].append(tgt)
        inc[(r.target, r.kind)].append(src)
    _check_acyclic(relations)

    for e in events:
        k, eid = e.kind, e.event_id
        need = {
            "propagated_error": ["depends_on"],
            "explicit_recognition": ["recognizes"],
            "implicit_recognition": ["recognizes", "evidenced_by"],
            "error_suspicion": ["suspects"],
            "harmful_revision": ["introduces", "realized_by"],
        }.get(k, [])
        if k in OUTCOME_KINDS - {"harmful_revision", "not_applicable"}:
            need = ["outcome_of"]
        if k in REALIZED_OUTCOMES - {"harmful_revision"}:
            need = need + ["realized_by"]
        missing = [n for n in need if not out[(eid, n)]]
        if missing:
            raise ValueError(f"{eid}: {k} requires relation(s) {missing}")
        if k in TERMINAL_UNRESOLVED and out[(eid, "realized_by")]:
            raise ValueError(f"{eid}: {k} cannot be realised by a correction attempt")
        if k == "censored" and not incomplete:
            raise ValueError(f"{eid}: 'censored' outcomes exist only in incomplete traces")
        if k == "not_applicable" and (out[(eid, "outcome_of")] or inc[(eid, "outcome_of")]):
            raise ValueError(f"{eid}: not_applicable outcomes have no relations")

    # Per committed error: outcome bookkeeping must be explicit and non-contradictory.
    for e in events:
        if e.kind not in ERROR_KINDS:
            continue
        outcomes = [o.kind for o in inc[(e.event_id, "outcome_of")]]
        if e.commitment == "committed" and annotated and not outcomes:
            raise ValueError(f"{e.event_id}: every committed error needs an explicit outcome event")
        terminal = [o for o in outcomes if o in TERMINAL_UNRESOLVED]
        if len(terminal) > 1:
            raise ValueError(f"{e.event_id}: contradictory terminal outcomes {terminal}")
        if terminal and any(o in SUCCESS_KINDS for o in outcomes):
            raise ValueError(f"{e.event_id}: an error cannot be both {terminal[0]} and successfully repaired")


def _check_acyclic(relations: list[EventRelation]) -> None:
    graph: dict[str, list[str]] = defaultdict(list)
    for r in relations:
        if r.kind == "depends_on":
            graph[r.source].append(r.target)
    state: dict[str, int] = {}

    def visit(n: str) -> None:
        state[n] = 1
        for m in graph[n]:
            if state.get(m) == 1:
                raise ValueError(f"cyclic depends_on relations through {n} and {m}")
            if m not in state:
                visit(m)
        state[n] = 2

    for n in list(graph):
        if n not in state:
            visit(n)


def annotation_id_for(trace_id: str, config_digest: str) -> str:
    return artifact_id("annotation", {"trace_id": trace_id, "annotation_config_digest": config_digest})
