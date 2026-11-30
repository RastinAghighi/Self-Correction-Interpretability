"""Model-judge annotation of external records → :class:`SemanticAnnotation` (Stage 5C, D-119, D-124).

Mirrors ``pipeline.annotate_trace`` (same prompt templates, strict parsing, bounded retries, abstention,
deferral on context overflow, content-addressed raw responses) but over the record's *source* segmentation and
without any token alignment: external text has no original token ids, and none are fabricated.
"""

from __future__ import annotations

from typing import Optional

from pydantic import ValidationError

from ...contracts.common import RecordProvenance
from ...contracts.external_annotation import ExternalAnnotationRecord
from ...contracts.reasoning_source import ReasoningSource
from ...contracts.semantic_annotation import SemanticAnnotation
from ...errors import ConfigError
from ..alignment import TokenAlignmentMap, sha256_text
from ..human.tasks import annotation_id_for_subject, external_reference, external_segments
from ..judges import (
    AnnotationBackend,
    AnnotationRunConfig,
    MalformedResponse,
    MissingReference,
    ReferenceMaterial,
    TokenCounter,
    build_request,
    parse_response,
    select_reference,
    template_sha256,
)
from ..pipeline import RawResponseStore, events_from_output

NO_TOKENS = TokenAlignmentMap("not_attempted", "external text: no original token ids exist", None)


def annotate_external(record: ExternalAnnotationRecord, *, config: AnnotationRunConfig, backend: AnnotationBackend,
                      raw_store: RawResponseStore, provenance: RecordProvenance,
                      reference: Optional[ReferenceMaterial] = None,
                      count_tokens: Optional[TokenCounter] = None) -> Optional[SemanticAnnotation]:
    """Returns the record, or None while a manual-exchange response is pending."""
    config.require_implemented()
    if config.judge.backend_kind != backend.kind:
        raise ConfigError(f"judge config says {config.judge.backend_kind!r} but the backend is {backend.kind!r}")
    segs = external_segments(record)
    digest = config.digest()
    j = config.judge
    base = {
        "annotation_id": annotation_id_for_subject(record.external_record_id, digest),
        "subject": ReasoningSource(source_kind="external", external_record_id=record.external_record_id).model_dump(mode="json"),
        "problem_id": record.source_problem_id, "group_id": record.problem_group_key,
        "rubric_version": config.rubric_version, "text_sha256": sha256_text(record.reasoning_text),
        "text_char_count": len(record.reasoning_text),
        "segmentation": {"method_id": f"source:{record.source.resource}", "origin": "source",
                         "segments": [{"segment_id": s.segment_id, "char_start": s.char_start, "char_end": s.char_end,
                                       "source_segment_id": record.segments[s.segment_id].source_segment_id} for s in segs]},
        "completion": "unknown",
        "reference": {"condition": "reference_free", "answer_provided": False, "solution_provided": False,
                      "reliability": "not_applicable"},
        "judge": {**j.model_dump(mode="json"), "prompt_template_id": config.prompt_template_id,
                  "prompt_template_sha256": template_sha256(config.prompt_template_id), "strategy": config.strategy,
                  "config_digest": digest},
        "provenance": provenance.model_dump(mode="json"),
    }

    def finish(status, reason, events, relations, flags, attempts, strict=True):
        data = {**base, "status": status, "status_reason": reason, "events": events, "relations": relations,
                "review_flags": flags, "attempts": attempts,
                "review_status": "needs_review" if (flags or status != "annotated") else "unreviewed"}
        try:
            return SemanticAnnotation.model_validate(data)
        except ValidationError:
            if strict:
                raise
            return None

    try:
        ref = select_reference(config.reference_condition, reference or external_reference(record))
    except MissingReference as exc:
        return finish("deferred", str(exc), [], [], [], [])
    base["reference"] = {"condition": config.reference_condition, "answer_provided": ref["answer"] is not None,
                         "solution_provided": ref["solution"] is not None, "answer_source": ref["answer_source"],
                         "solution_source": ref["solution_source"], "reliability": ref["reliability"]}
    flags = [{"code": "unreliable_reference", "detail": f"reference reliability {ref['reliability']}"}] \
        if ref["reliability"] in ("unverified", "model_generated", "unknown") else []
    request = build_request(trace_id=record.external_record_id, problem=record.problem_text, segments=segs,
                            config=config, reference=ref, count_tokens=count_tokens)
    base["judge"]["prompt_sha256"] = request.prompt_sha256
    if not request.fits:
        err = f"{request.prompt_tokens} prompt tokens > budget {request.budget_tokens}"
        return finish("deferred", "context_overflow: " + err, [], [], flags,
                      [{"attempt_index": 0, "status": "context_overflow", "error": err}])
    attempts: list[dict] = []
    for k in range(config.max_attempts):
        reply = backend.submit(request, k)
        if reply.status == "pending":
            return None
        if reply.status == "error":
            attempts.append({"attempt_index": k, "status": "backend_error", "error": reply.error})
            continue
        raw = raw_store.put(reply.text or "")
        try:
            out = parse_response(reply.text or "", config.rubric_version)
        except MalformedResponse as exc:
            attempts.append({"attempt_index": k, "status": "malformed", "error": str(exc)[:500], "raw_response": raw})
            continue
        if out.abstain is not None:
            attempts.append({"attempt_index": k, "status": "abstained", "raw_response": raw})
            return finish("abstained", out.abstain.reason, [], [], flags, attempts)
        try:
            events, relations, ev_flags = events_from_output(out, record.reasoning_text, segs, NO_TOKENS, 0)
        except ValueError as exc:
            attempts.append({"attempt_index": k, "status": "invalid", "error": str(exc)[:500], "raw_response": raw})
            continue
        rec = finish("annotated", None, events, relations, flags + ev_flags,
                     attempts + [{"attempt_index": k, "status": "accepted", "raw_response": raw}], strict=False)
        if rec is not None:
            return rec
        attempts.append({"attempt_index": k, "status": "invalid", "error": "contract violation", "raw_response": raw})
    return finish("failed", f"no valid response after {config.max_attempts} attempt(s)", [], [], flags, attempts)
