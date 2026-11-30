"""Semantic (character-level) annotations — Stage 5C, D-119.

Separates four things that :class:`~selfcorr.contracts.trace_annotation.TraceAnnotation` binds together:

1. **semantic annotation** of the original reasoning text (all three dimensions, events and relations, validated by
   the *same* shared rules as ``TraceAnnotation``: ``check_event_graph`` etc.);
2. **character-level evidence localization** (``EvidenceSpan`` character offsets into the stored text);
3. **optional original-token alignment**, which a ``SemanticAnnotation`` never has: every token field must be
   unset, and there is nothing to fabricate for external text;
4. **eligibility for activation extraction / probe training**, which is always ``False`` here
   (``annotation/eligibility.py``); only a ``TraceAnnotation`` of a natural DeepSeek trace with verified token
   alignment can be eligible.

Subjects: external records (PRM800K, ProcessBench, ReasoningFlow) annotated by humans or judges, and token-free
*views* of trace annotations (:func:`semantic_view`) so that evaluation treats every source uniformly. The
Stage 5A contracts are unchanged; ``TraceAnnotation`` keeps its strict token-coordinate validation.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field, model_validator

from .base import ContractModel, Record, register_record
from .common import AnnotationId, NonNegStrictInt, PosStrictInt, RecordProvenance, Sha256Hex
from .reasoning_source import ReasoningSource
from .trace_annotation import (
    METHODOLOGY_VERSION,
    Event,
    EventRelation,
    FinalAnswerVerification,
    JudgeAttempt,
    JudgeRef,
    ReferenceUse,
    ReviewFlag,
    TraceAnnotation,
    check_attempts,
    check_event_graph,
    check_judge_and_provenance,
    check_status_and_review,
)


class CharSegment(ContractModel):
    segment_id: NonNegStrictInt
    char_start: NonNegStrictInt
    char_end: PosStrictInt
    source_segment_id: Optional[str] = None


class CharSegmentation(ContractModel):
    method_id: str = Field(min_length=1)            # "paragraph-sentence-v1" or "source:<resource>"
    origin: Literal["selfcorr", "source"]
    config_digest: Optional[Sha256Hex] = None
    segments: list[CharSegment] = Field(min_length=1)


@register_record
class SemanticAnnotation(Record):
    schema_name: Literal["semantic_annotation"] = "semantic_annotation"
    schema_version: Literal[1] = 1

    annotation_id: AnnotationId
    subject: ReasoningSource
    problem_id: Optional[str] = None
    group_id: Optional[str] = None                 # duplicate / problem group used for leakage control
    methodology_version: Literal["annotation-methodology-v1"] = METHODOLOGY_VERSION
    rubric_version: str = Field(min_length=1)
    status: Literal["annotated", "abstained", "failed", "deferred"]
    status_reason: Optional[str] = None
    text_sha256: Sha256Hex
    text_char_count: NonNegStrictInt
    segmentation: CharSegmentation
    completion: Literal["complete", "incomplete", "unknown"]
    final_answer: Optional[FinalAnswerVerification] = None
    reference: ReferenceUse
    events: list[Event] = []
    relations: list[EventRelation] = []
    review_status: Literal["unreviewed", "needs_review", "human_reviewed", "adjudicated", "disputed"]
    review_flags: list[ReviewFlag] = []
    judge: JudgeRef
    attempts: list[JudgeAttempt] = []
    derived_from_annotation_id: Optional[AnnotationId] = None   # set for token-free views of a TraceAnnotation
    token_coordinates: Literal["none"] = "none"
    activation_eligible: Literal[False] = False
    provenance: RecordProvenance

    @property
    def subject_id(self) -> str:
        return self.subject.trace_id or self.subject.external_record_id  # type: ignore[return-value]

    def event(self, event_id: str) -> Event:
        return {e.event_id: e for e in self.events}[event_id]

    def related(self, event_id: str, kind: str, *, reverse: bool = False) -> list[Event]:
        by_id = {e.event_id: e for e in self.events}
        if reverse:
            return [by_id[r.source] for r in self.relations if r.kind == kind and r.target == event_id]
        return [by_id[r.target] for r in self.relations if r.kind == kind and r.source == event_id]

    @model_validator(mode="after")
    def _check(self) -> "SemanticAnnotation":
        check_status_and_review(self.status, self.status_reason, self.events, self.relations, self.review_flags,
                                self.review_status)
        check_attempts(self.status, self.attempts)
        segs = self.segmentation.segments
        if [s.segment_id for s in segs] != list(range(len(segs))):
            raise ValueError("segment ids must be 0..n-1 in order")
        pos = 0
        for s in segs:
            if s.char_start < pos or s.char_end <= s.char_start or s.char_end > self.text_char_count:
                raise ValueError(f"segment {s.segment_id} is out of order, empty or outside the text")
            pos = s.char_end
        for e in self.events:
            for sp in e.evidence:
                if sp.token_alignment != "unavailable" or sp.full_char_start is not None:
                    raise ValueError(f"{e.event_id}: semantic annotations carry no token or full-sequence coordinates")
                if sp.segment_id >= len(segs):
                    raise ValueError(f"{e.event_id}: evidence references unknown segment {sp.segment_id}")
                if sp.resolved:
                    seg = segs[sp.segment_id]
                    if not (seg.char_start <= sp.char_start and sp.char_end <= seg.char_end):  # type: ignore[operator]
                        raise ValueError(f"{e.event_id}: evidence lies outside segment {sp.segment_id}")
                elif not any(f.code == "unresolved_evidence" and f.event_id == e.event_id for f in self.review_flags):
                    raise ValueError(f"{e.event_id}: unresolved evidence must carry an 'unresolved_evidence' review flag")
            if e.timing is not None:
                if e.timing.has_tokens:
                    raise ValueError(f"{e.event_id}: semantic annotations carry no token timing")
                if e.timing.step_completion_char > self.text_char_count:
                    raise ValueError(f"{e.event_id}: timing exceeds the text")
        check_event_graph(self.events, self.relations, incomplete=self.completion == "incomplete",
                          annotated=self.status == "annotated")
        check_judge_and_provenance(self.judge, self.provenance, self.final_answer.method if self.final_answer else None)
        return self


def _strip_tokens(event: Event) -> dict:
    d = event.model_dump(mode="json")
    for sp in d["evidence"]:
        sp.update(token_alignment="unavailable", token_start=None, token_end=None, full_token_start=None,
                  full_token_end=None, full_char_start=None, full_char_end=None)
    if d["timing"] is not None:
        d["timing"].update(onset_token_start=None, onset_token_end=None, observation_token=None,
                           step_completion_token=None)
    return d


def semantic_view(ann: TraceAnnotation, source: ReasoningSource) -> SemanticAnnotation:
    """Token-free view of a trace annotation for uniform evaluation. The original record is untouched; the view
    is never activation-eligible and keeps a pointer to it."""
    if source.trace_id != ann.trace_id:
        raise ValueError("the reasoning source names a different trace")
    from ..storage.ids import artifact_id

    return SemanticAnnotation.model_validate({
        "annotation_id": artifact_id("annotation", {"semantic_view_of": ann.annotation_id}),
        "subject": source.model_dump(mode="json"), "problem_id": ann.problem_id, "group_id": ann.group_id,
        "rubric_version": ann.rubric_version, "status": ann.status, "status_reason": ann.status_reason,
        "text_sha256": ann.coordinates.text_sha256, "text_char_count": ann.coordinates.generated_char_count,
        "segmentation": {"method_id": ann.segmentation.method_id, "origin": "selfcorr",
                         "config_digest": ann.segmentation.config_digest,
                         "segments": [{"segment_id": s.segment_id, "char_start": s.char_start, "char_end": s.char_end}
                                      for s in ann.segmentation.segments]},
        "completion": ann.completion.state, "final_answer": ann.final_answer.model_dump(mode="json"),
        "reference": ann.reference.model_dump(mode="json"), "events": [_strip_tokens(e) for e in ann.events],
        "relations": [r.model_dump() for r in ann.relations], "review_status": ann.review_status,
        "review_flags": [f.model_dump() for f in ann.review_flags], "judge": ann.judge.model_dump(mode="json"),
        "attempts": [a.model_dump(mode="json") for a in ann.attempts], "derived_from_annotation_id": ann.annotation_id,
        "provenance": ann.provenance.model_dump(mode="json")})
