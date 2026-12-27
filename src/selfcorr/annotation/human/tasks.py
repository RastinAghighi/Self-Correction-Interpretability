"""Backend-independent human annotation tasks: blind export, response import and validation (D-115).

A :class:`HumanTask` shows exactly what an annotator may see: the original problem, the *complete* reasoning trace
as numbered segments (the Stage 5A ``paragraph-sentence-v1`` view, which tiles the text exactly), the permitted
reference material for the configured condition, the rubric version and instructions. It never contains judge
output, screening signals or candidate categories, sampling purpose or selection reasons, other annotators' answers,
adjudicated labels, the trace id, or intervention metadata (:func:`assert_blind` checks every exported payload).
Text that an intervention inserted into the trace stays visible: hiding it would change the annotated text.

Responses use the judge response schema (segment number + exact quotation + occurrence index; never offsets), so
evidence resolution, token alignment and the :class:`TraceAnnotation` contract are shared with model judges
(``annotation.pipeline.events_from_output``). Invalid human responses are rejected with the contract error; they are
never repaired.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Union

from pydantic import Field, JsonValue, ValidationError

from ...contracts.base import ContractModel
from ...contracts.common import RecordProvenance
from ...contracts.external_annotation import ExternalAnnotationRecord
from ...contracts.human_validation import Assignment, AssignmentPlan, HumanAnnotationSubmission, HumanResponse
from ...contracts.reasoning_source import ReasoningSource
from ...contracts.semantic_annotation import SemanticAnnotation
from ...contracts.trace import GenerationTrace
from ...contracts.trace_annotation import FinalAnswerVerification, TraceAnnotation, annotation_id_for
from ...errors import ConfigError, IndependenceError, SchemaError
from ...storage.ids import artifact_id, content_digest
from ..alignment import ByteLevelAdapter, TokenAlignmentMap, align_tokens, sha256_ids, sha256_text
from ..judges import MalformedResponse, ReferenceMaterial, parse_response, select_reference
from ..pipeline import _segments_payload, events_from_output
from ..segmentation import SegmentationConfig, TextSegment, segment_text

TASK_TEMPLATE_ID = "human-annotation-task-v1"
TASK_INSTRUCTIONS = """Annotate the numbered reasoning segments using the development rubric (docs/rubrics/, version shown below).
Work independently: do not discuss items or look at any other annotation before you submit.
Annotate three independent dimensions (mathematical validity, reasoning behaviour, outcome) and link events with
relations. For every piece of evidence give the segment number and the exact quoted text (and the zero-based
occurrence if the quote repeats inside that segment). An event may cite several separate quotes.
Mark uncertainty explicitly (uncertain_validity, commitment "uncertain", outcome "uncertain", or an
annotator_uncertain flag) instead of forcing a definite label. Abstain, with a reason, if you cannot annotate.
Judge each step on its own mathematical validity; alternative valid methods are not errors.
"""
FORBIDDEN_KEYS = frozenset({
    "judge", "judges", "judge_output", "judge_annotations", "screening", "signals", "candidates", "candidate",
    "selection_reasons", "purpose", "stratum", "inclusion_probability", "other_annotations", "annotations",
    "adjudication", "adjudicated", "adjudicated_annotation", "population", "quota_class", "intervention",
    "condition", "intervention_condition", "experiment_id", "trace_id", "source_kind", "final_answer",
    "events", "relations",
})


def task_template_sha256() -> str:
    return hashlib.sha256(TASK_INSTRUCTIONS.encode("utf-8")).hexdigest()


class TaskSegment(ContractModel):
    segment_id: int = Field(ge=0)
    text: str


class HumanTask(ContractModel):
    task_id: str = Field(pattern=r"^htask_[0-9a-f]{24}$")
    task_template_id: str = TASK_TEMPLATE_ID
    rubric_version: str
    instructions: str
    problem: str
    reference: dict[str, JsonValue]
    segments: list[TaskSegment]
    text_sha256: str


def assert_blind(payload: Any, path: str = "$") -> None:
    """Refuse any exported key that could reveal judge, screening, sampling, other-annotator, adjudication or
    intervention information."""
    if isinstance(payload, Mapping):
        for k, v in payload.items():
            if k in FORBIDDEN_KEYS:
                raise IndependenceError(f"blind task payload exposes {path}.{k}")
            assert_blind(v, f"{path}.{k}")
    elif isinstance(payload, (list, tuple)):
        for i, v in enumerate(payload):
            assert_blind(v, f"{path}[{i}]")


def task_id_for(assignment: Assignment) -> str:
    return artifact_id("human_task", {"assignment_id": assignment.assignment_id})


class TaskConfig(ContractModel):
    rubric_version: str
    reference_condition: str = "reference_free"
    segmentation: SegmentationConfig = SegmentationConfig()

    def digest(self) -> str:
        return content_digest({"config": self.model_dump(mode="json"), "template": task_template_sha256()})


def _shown_reference(condition: str, reference: Optional[ReferenceMaterial]) -> dict:
    ref = select_reference(condition, reference)
    shown = {k: ref[k] for k in ("answer", "solution") if ref.get(k) is not None}
    if shown:
        shown["reliability"] = ref["reliability"]
    return shown


def build_task(assignment: Assignment, trace: GenerationTrace, *, problem_text: str, config: TaskConfig,
               reference: Optional[ReferenceMaterial] = None) -> HumanTask:
    if assignment.item_id != trace.trace_id:
        raise ConfigError("assignment and trace do not match")
    segs = segment_text(trace.generated_text, config.segmentation)
    task = HumanTask(task_id=task_id_for(assignment), rubric_version=config.rubric_version,
                     instructions=TASK_INSTRUCTIONS, problem=problem_text,
                     reference=_shown_reference(config.reference_condition, reference),
                     segments=[TaskSegment(segment_id=s.segment_id, text=s.text) for s in segs],
                     text_sha256=sha256_text(trace.generated_text))
    assert_blind(task.model_dump(mode="json"))
    return task


def external_reference(record: ExternalAnnotationRecord) -> Optional[ReferenceMaterial]:
    """Reference material distributed with an external record (shown only under a guided condition)."""
    if record.reference_answer is None and record.reference_solution is None:
        return None
    return ReferenceMaterial(answer=record.reference_answer, answer_source=record.reference_source,
                             solution=record.reference_solution,
                             solution_source=record.reference_source if record.reference_solution else None,
                             reliability="unverified")


def external_segments(record: ExternalAnnotationRecord) -> list[TextSegment]:
    """The source segmentation as annotation segments (offsets into ``reasoning_text``; joined-step separators
    lie between segments and are never part of a quote)."""
    return [TextSegment(s.index, s.char_start, s.char_end, record.segment_text(s.index)) for s in record.segments]


def build_external_task(assignment: Assignment, record: ExternalAnnotationRecord, *, config: TaskConfig) -> HumanTask:
    if assignment.item_id != record.external_record_id:
        raise ConfigError("assignment and external record do not match")
    task = HumanTask(task_id=task_id_for(assignment), rubric_version=config.rubric_version,
                     instructions=TASK_INSTRUCTIONS, problem=record.problem_text,
                     reference=_shown_reference(config.reference_condition, external_reference(record)),
                     segments=[TaskSegment(segment_id=s.segment_id, text=s.text) for s in external_segments(record)],
                     text_sha256=sha256_text(record.reasoning_text))
    assert_blind(task.model_dump(mode="json"))
    return task


def export_tasks(plan: AssignmentPlan, participant_id: str, traces: Mapping[str, GenerationTrace],
                 problems: Mapping[str, str], *, config: TaskConfig,
                 references: Optional[Mapping[str, ReferenceMaterial]] = None,
                 external: Optional[Mapping[str, ExternalAnnotationRecord]] = None) -> list[dict]:
    """One participant's queue, in plan order, as blind JSON-ready dicts (natural/intervention traces and
    external records)."""
    out = []
    for a in plan.for_participant(participant_id):
        if external and a.item_id in external:
            task = build_external_task(a, external[a.item_id], config=config)
        else:
            t = traces[a.item_id]
            task = build_task(a, t, problem_text=problems[t.problem_id], config=config,
                              reference=(references or {}).get(t.problem_id))
        out.append(task.model_dump(mode="json"))
    return out


@dataclass
class ItemContext:
    trace: GenerationTrace
    source: ReasoningSource
    final_answer: FinalAnswerVerification
    reference: Optional[ReferenceMaterial] = None

    @property
    def subject_id(self) -> str:
        return self.trace.trace_id


@dataclass
class ExternalItemContext:
    """An external record annotated semantically (char-level; no token coordinates exist or are fabricated)."""

    record: ExternalAnnotationRecord
    final_answer: Optional[FinalAnswerVerification] = None
    reference: Optional[ReferenceMaterial] = None

    @property
    def source(self) -> ReasoningSource:
        return ReasoningSource(source_kind="external", external_record_id=self.record.external_record_id)

    @property
    def subject_id(self) -> str:
        return self.record.external_record_id


AnyItem = Union[ItemContext, ExternalItemContext]


def human_judge_ref(participant_id: str, config: TaskConfig, assignment_id: str) -> dict:
    return {"backend_kind": "human", "prompt_template_id": TASK_TEMPLATE_ID,
            "prompt_template_sha256": task_template_sha256(), "strategy": "full_trace",
            "config_digest": content_digest({"task": config.digest(), "assignment": assignment_id}),
            "annotator_id": participant_id}


def _parse(response_output: Mapping[str, Any], rubric_version: str):
    import json

    try:
        return parse_response(json.dumps(dict(response_output)), rubric_version)
    except MalformedResponse as exc:
        raise SchemaError(f"invalid human response: {exc}") from exc


def _events_and_flags(out, text, segs, amap, prompt_tokens, ref, event_flags):
    flags: list[dict] = []
    if amap.status in ("text_mismatch", "unsupported_tokenizer"):
        flags.append({"code": "token_alignment_" + amap.status, "detail": amap.detail})
    if ref["reliability"] in ("unverified", "model_generated", "unknown"):
        flags.append({"code": "unreliable_reference", "detail": f"reference reliability {ref['reliability']}"})
    if out.abstain is not None:
        events, relations, ev_flags, status, reason, attempt = [], [], [], "abstained", out.abstain.reason, "abstained"
    else:
        events, relations, ev_flags = events_from_output(out, text, segs, amap, prompt_tokens)
        status, reason, attempt = "annotated", None, "accepted"
    ids = {e["event_id"] for e in events}
    for f in event_flags:
        if f["event_id"] not in ids:
            raise SchemaError(f"event flag for unknown event {f['event_id']}")
        flags.append({"code": f["code"], "event_id": f["event_id"], "detail": f.get("detail", "")})
    return events, relations, flags + ev_flags, status, reason, attempt


def _reference_use(condition: str, ref: dict) -> dict:
    return {"condition": condition, "answer_provided": ref["answer"] is not None,
            "solution_provided": ref["solution"] is not None, "answer_source": ref["answer_source"],
            "solution_source": ref["solution_source"], "reliability": ref["reliability"]}


def build_human_annotation(response_output: Mapping[str, Any], *, item: AnyItem, config: TaskConfig,
                           annotator_id: str, identity: str, provenance: RecordProvenance,
                           event_flags: list[dict] = (), adapter: Optional[ByteLevelAdapter] = None,
                           review_status: Optional[str] = None) -> Union[TraceAnnotation, SemanticAnnotation]:
    """Validate a human (or adjudicated) response against its subject. Generation traces give a token-aligned
    :class:`TraceAnnotation`; external records give a char-only :class:`SemanticAnnotation`."""
    if isinstance(item, ExternalItemContext):
        return _build_semantic(response_output, item=item, config=config, annotator_id=annotator_id,
                               identity=identity, provenance=provenance, event_flags=event_flags,
                               review_status=review_status)
    trace = item.trace
    out = _parse(response_output, config.rubric_version)
    segs = segment_text(trace.generated_text, config.segmentation)
    amap = align_tokens(trace.generated_token_ids, trace.generated_text, adapter, prompt_ids=trace.prompt_token_ids,
                        prompt_text=trace.prompt_text)
    ref = select_reference(config.reference_condition, item.reference)
    judge = human_judge_ref(annotator_id, config, identity)
    events, relations, all_flags, status, reason, attempt = _events_and_flags(
        out, trace.generated_text, segs, amap, len(trace.prompt_token_ids), ref, event_flags)
    data = {
        "annotation_id": annotation_id_for(trace.trace_id, judge["config_digest"]),
        "trace_id": trace.trace_id, "problem_id": trace.problem_id, "experiment_id": trace.experiment_id,
        "group_id": trace.duplicate_group_id, "dataset_split": trace.dataset_split,
        "rubric_version": config.rubric_version, "status": status, "status_reason": reason,
        "coordinates": {
            "generated_char_count": len(trace.generated_text), "generated_token_count": trace.generation_length,
            "prompt_token_count": len(trace.prompt_token_ids), "prompt_char_count": amap.prompt_char_count,
            "text_sha256": sha256_text(trace.generated_text), "generated_token_ids_sha256": sha256_ids(trace.generated_token_ids),
            "token_alignment_status": amap.status, "tokenizer_id": amap.tokenizer_id, "token_alignment_detail": amap.detail},
        "segmentation": {"method_id": config.segmentation.method_id, "config_digest": config.segmentation.digest(),
                         "segments": _segments_payload(segs, amap)},
        "completion": {"termination": trace.termination,
                       "state": "complete" if trace.termination in ("eos", "stop_sequence") else "incomplete"},
        "final_answer": item.final_answer.model_dump(mode="json"),
        "reference": _reference_use(config.reference_condition, ref),
        "events": events, "relations": relations,
        "review_status": review_status or ("needs_review" if all_flags or status != "annotated" else "human_reviewed"),
        "review_flags": all_flags, "judge": judge,
        "attempts": [{"attempt_index": 0, "status": attempt}],
        "provenance": provenance.model_dump(mode="json"),
    }
    if getattr(trace, "revised_subject", None) is not None:      # M6 (D-259): accepted revised ReasoningTrace
        data["revised_subject"] = trace.revised_subject.model_dump(mode="json")
    try:
        return TraceAnnotation.model_validate(data)
    except ValidationError as exc:
        raise SchemaError(f"human annotation violates the annotation contract: {exc}") from exc


def _build_semantic(response_output, *, item: ExternalItemContext, config: TaskConfig, annotator_id: str,
                    identity: str, provenance: RecordProvenance, event_flags, review_status) -> SemanticAnnotation:
    rec = item.record
    out = _parse(response_output, config.rubric_version)
    segs = external_segments(rec)
    amap = TokenAlignmentMap("not_attempted", "external text: no original token ids exist", None)
    ref = select_reference(config.reference_condition, item.reference or external_reference(rec))
    judge = human_judge_ref(annotator_id, config, identity)
    events, relations, all_flags, status, reason, attempt = _events_and_flags(
        out, rec.reasoning_text, segs, amap, 0, ref, event_flags)
    data = {
        "annotation_id": annotation_id_for_subject(rec.external_record_id, judge["config_digest"]),
        "subject": item.source.model_dump(mode="json"), "problem_id": rec.source_problem_id,
        "group_id": rec.problem_group_key, "rubric_version": config.rubric_version, "status": status,
        "status_reason": reason, "text_sha256": sha256_text(rec.reasoning_text),
        "text_char_count": len(rec.reasoning_text),
        "segmentation": {"method_id": f"source:{rec.source.resource}", "origin": "source",
                         "segments": [{"segment_id": s.segment_id, "char_start": s.char_start, "char_end": s.char_end,
                                       "source_segment_id": rec.segments[s.segment_id].source_segment_id}
                                      for s in segs]},
        "completion": "unknown", "final_answer": item.final_answer.model_dump(mode="json") if item.final_answer else None,
        "reference": _reference_use(config.reference_condition, ref), "events": events, "relations": relations,
        "review_status": review_status or ("needs_review" if all_flags or status != "annotated" else "human_reviewed"),
        "review_flags": all_flags, "judge": judge, "attempts": [{"attempt_index": 0, "status": attempt}],
        "provenance": provenance.model_dump(mode="json"),
    }
    try:
        return SemanticAnnotation.model_validate(data)
    except ValidationError as exc:
        raise SchemaError(f"semantic annotation violates the annotation contract: {exc}") from exc


def annotation_id_for_subject(subject_id: str, config_digest: str) -> str:
    return artifact_id("annotation", {"subject_id": subject_id, "annotation_config_digest": config_digest})


def submission_from_response(response: HumanResponse, *, plan: AssignmentPlan, item: AnyItem, config: TaskConfig,
                             provenance: RecordProvenance, adapter: Optional[ByteLevelAdapter] = None
                             ) -> HumanAnnotationSubmission:
    by_task = {task_id_for(a): a for a in plan.assignments}
    a = by_task.get(response.task_id)
    if a is None:
        raise SchemaError(f"response for unknown task {response.task_id}")
    if a.participant_id != response.participant_id:
        raise IndependenceError(f"task {response.task_id} is assigned to another participant")
    if response.rubric_version != plan.rubric_version or config.rubric_version != plan.rubric_version:
        raise SchemaError("response, task configuration and plan rubric versions differ")
    if item.subject_id != a.item_id:
        raise ConfigError("item context does not match the assignment")
    ann = build_human_annotation(response.output, item=item, config=config, annotator_id=a.participant_id,
                                 identity=a.assignment_id, provenance=provenance,
                                 event_flags=[f.model_dump() for f in response.event_flags], adapter=adapter)
    ann_dict = ann.to_dict()
    return HumanAnnotationSubmission.model_validate({
        "submission_id": artifact_id("submission", {"assignment_id": a.assignment_id}),
        "assignment_id": a.assignment_id, "plan_id": plan.plan_id, "participant_id": a.participant_id,
        "purpose": a.purpose, "task_id": response.task_id, "source_kind": item.source.source_kind,
        "started_at": response.started_at, "submitted_at": response.submitted_at,
        "active_seconds": response.active_seconds, "interface": response.interface, "comments": response.comments,
        "annotation": ann_dict, "annotation_sha256": content_digest(ann_dict),
        "provenance": provenance.model_dump(mode="json")})
