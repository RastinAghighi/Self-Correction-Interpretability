"""Annotate stored generation traces: segmentation -> request -> judge (bounded retries) -> evidence resolution ->
token alignment -> validated :class:`TraceAnnotation`, with a resumable, append-only run store.

Failure handling is explicit:

* a missing required reference, or a request over the judge's context budget, yields a ``deferred`` record
  (nothing is truncated or silently downgraded);
* malformed or contract-violating responses are retried up to ``max_attempts``; then a ``failed`` record;
* judge abstention yields an ``abstained`` record;
* unmatched or ambiguous quotations are kept with ``resolution`` set, the event's timing is left unset and the
  record is flagged ``needs_review`` (never repaired by guessing);
* a ``pending`` manual-exchange reply produces no record, so a later run resumes the trace.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

from pydantic import ValidationError

from ..contracts.common import RecordProvenance
from ..contracts.trace import GenerationTrace
from ..contracts.trace_annotation import FinalAnswerVerification, TraceAnnotation, annotation_id_for
from ..errors import ConfigError, SchemaError
from .alignment import ByteLevelAdapter, TokenAlignmentMap, align_tokens, resolve_quote, sha256_ids, sha256_text
from .judges import (
    AnnotationBackend,
    AnnotationRequest,
    AnnotationRunConfig,
    JudgeOutput,
    MalformedResponse,
    MissingReference,
    ReferenceMaterial,
    TokenCounter,
    build_request,
    parse_response,
    select_reference,
    template_sha256,
)
from .segmentation import TextSegment, segment_text

# ------------------------------------------------------------------------------------------------ raw responses


class RawResponseStore:
    """Content-addressed raw judge replies: ``<root>/raw/<sha256>.txt`` (write-once)."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def put(self, text: str) -> dict:
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        rel = f"raw/{sha}.txt"
        path = self.root / rel
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            # M6 (D-261): a unique temporary name per writer - concurrent annotation workers may store the same
            # content-addressed reply at once; a shared "<sha>.tmp" raced (PermissionError on Windows)
            tmp = path.with_name(f"{sha}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp")
            tmp.write_text(text, encoding="utf-8", newline="")
            try:
                os.replace(tmp, path)
            except PermissionError:
                if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                    raise
                tmp.unlink()                     # an identical reply was published concurrently: keep that one
        return {"relpath": rel, "sha256": sha}

    def get(self, ref: dict) -> str:
        text = (self.root / ref["relpath"]).read_text(encoding="utf-8")
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != ref["sha256"]:
            raise SchemaError(f"raw response {ref['relpath']} does not match its sha256")
        return text


# ------------------------------------------------------------------------------------------------ building blocks


def _segments_payload(segments: Sequence[TextSegment], amap: TokenAlignmentMap) -> list[dict]:
    out = []
    for s in segments:
        d = {"segment_id": s.segment_id, "char_start": s.char_start, "char_end": s.char_end}
        if amap.verified:
            ts, te, kind = amap.span(s.char_start, s.char_end)
            d.update(token_start=ts, token_end=te, token_alignment=kind)
        out.append(d)
    return out


def _evidence(text: str, segments: Sequence[TextSegment], amap: TokenAlignmentMap, prompt_tokens: int, ref) -> dict:
    r = resolve_quote(text, segments, ref.segment, ref.quote, ref.occurrence)
    d = {"segment_id": ref.segment, "quote": ref.quote, "occurrence": ref.occurrence, "resolution": r.resolution,
         "detail": r.detail}
    if r.char_start is not None:
        d.update(char_start=r.char_start, char_end=r.char_end)
        if amap.prompt_char_count is not None:
            d.update(full_char_start=amap.prompt_char_count + r.char_start,
                     full_char_end=amap.prompt_char_count + r.char_end)
        if amap.verified:
            ts, te, kind = amap.span(r.char_start, r.char_end)
            d.update(token_alignment=kind, token_start=ts, token_end=te, full_token_start=prompt_tokens + ts,
                     full_token_end=prompt_tokens + te)
    return d


def _timing(spans: list[dict], onset_from: Optional[dict], confirmed_by: int, segments: Sequence[TextSegment],
            amap: TokenAlignmentMap) -> Optional[dict]:
    if not spans or any(s.get("char_start") is None for s in spans):
        return None
    if onset_from is not None and onset_from.get("char_start") is None:
        return None
    first = min(s["char_start"] for s in spans)
    earliest = min(first, onset_from["char_start"]) if onset_from else first
    observation = spans[confirmed_by]["char_end"]
    seg = next(s for s in segments if s.char_start < observation <= s.char_end)
    t = {"onset_char_start": earliest, "onset_char_end": first + 1, "observation_char": observation,
         "step_completion_char": seg.char_end}
    if amap.verified:
        t.update(onset_token_start=amap.first_token_at(earliest), onset_token_end=amap.first_token_at(first) + 1,
                 observation_token=amap.prefix_tokens(observation), step_completion_token=amap.prefix_tokens(seg.char_end))
    return t


def events_from_output(out: JudgeOutput, text: str, segments: Sequence[TextSegment], amap: TokenAlignmentMap,
                       prompt_tokens: int) -> tuple[list[dict], list[dict], list[dict]]:
    """Judge output -> (events, relations, review_flags) as raw dicts for the record."""
    events, flags = [], []
    for ev in out.events:
        spans = [_evidence(text, segments, amap, prompt_tokens, ref) for ref in ev.evidence]
        onset = _evidence(text, segments, amap, prompt_tokens, ev.onset_from) if ev.onset_from else None
        bad = [s for s in spans + ([onset] if onset else []) if s.get("char_start") is None]
        for s in bad:
            flags.append({"code": "unresolved_evidence", "event_id": ev.id,
                          "detail": f"{s['resolution']}: segment {s['segment_id']} quote {s['quote']!r} {s['detail']}"})
        for s in spans:
            if s["resolution"] == "normalized":
                flags.append({"code": "normalized_evidence", "event_id": ev.id, "detail": s["detail"]})
        events.append({
            "event_id": ev.id, "kind": ev.kind, "commitment": ev.commitment, "evidence": spans,
            "timing": None if bad else _timing(spans, onset, ev.confirmed_by or 0, segments, amap),
            "error_category": ev.error_category, "confidence": ev.confidence, "rationale": ev.rationale,
        })
    relations = [r.model_dump() for r in out.relations]
    return events, relations, flags


@dataclass
class AnnotationContext:
    """Per-trace inputs that do not come from the trace itself."""

    problem_text: str
    final_answer: FinalAnswerVerification
    reference: Optional[ReferenceMaterial] = None


@dataclass
class AnnotateResult:
    status: str                       # annotated | abstained | failed | deferred | pending
    record: Optional[TraceAnnotation] = None
    request: Optional[AnnotationRequest] = None
    detail: str = ""


def annotate_trace(trace: GenerationTrace, ctx: AnnotationContext, *, config: AnnotationRunConfig,
                   backend: AnnotationBackend, raw_store: RawResponseStore, provenance: RecordProvenance,
                   adapter: Optional[ByteLevelAdapter] = None, count_tokens: Optional[TokenCounter] = None
                   ) -> AnnotateResult:
    config.require_implemented()
    if config.judge.backend_kind != backend.kind:
        raise ConfigError(f"judge config says {config.judge.backend_kind!r} but the backend is {backend.kind!r}")
    text = trace.generated_text
    segments = segment_text(text, config.segmentation)
    amap = align_tokens(trace.generated_token_ids, text, adapter, prompt_ids=trace.prompt_token_ids,
                        prompt_text=trace.prompt_text)
    digest = config.digest()
    base = _base_record(trace, ctx, config, segments, amap, provenance, digest)
    flags: list[dict] = []
    if amap.status in ("text_mismatch", "unsupported_tokenizer"):
        flags.append({"code": "token_alignment_" + amap.status, "detail": amap.detail})

    try:
        ref = select_reference(config.reference_condition, ctx.reference)
    except MissingReference as exc:
        return _finish(base, "deferred", str(exc), [], [], flags, [], None)
    base["reference"] = {"condition": config.reference_condition, "answer_provided": ref["answer"] is not None,
                         "solution_provided": ref["solution"] is not None, "answer_source": ref["answer_source"],
                         "solution_source": ref["solution_source"], "reliability": ref["reliability"]}
    if ref["reliability"] in ("unverified", "model_generated", "unknown"):
        flags.append({"code": "unreliable_reference", "detail": f"reference reliability {ref['reliability']}"})

    request = build_request(trace_id=trace.trace_id, problem=ctx.problem_text, segments=segments, config=config,
                            reference=ref, count_tokens=count_tokens)
    base["judge"]["prompt_sha256"] = request.prompt_sha256
    if not request.fits:
        attempts = [{"attempt_index": 0, "status": "context_overflow",
                     "error": f"{request.prompt_tokens} prompt tokens > budget {request.budget_tokens}"}]
        return _finish(base, "deferred", "context_overflow: " + attempts[0]["error"], [], [], flags, attempts, request)

    attempts: list[dict] = []
    for k in range(config.max_attempts):
        reply = backend.submit(request, k)
        if reply.status == "pending":
            return AnnotateResult("pending", request=request, detail="awaiting an external response")
        if reply.status == "error":
            attempts.append({"attempt_index": k, "status": "backend_error", "error": reply.error})
            continue
        raw_ref = raw_store.put(reply.text or "")
        try:
            out = parse_response(reply.text or "", config.rubric_version)
        except MalformedResponse as exc:
            attempts.append({"attempt_index": k, "status": "malformed", "error": str(exc)[:500], "raw_response": raw_ref})
            continue
        if out.abstain is not None:
            attempts.append({"attempt_index": k, "status": "abstained", "raw_response": raw_ref})
            return _finish(base, "abstained", out.abstain.reason, [], [], flags, attempts, request)
        try:
            events, relations, ev_flags = events_from_output(out, text, segments, amap, len(trace.prompt_token_ids))
        except ValueError as exc:
            attempts.append({"attempt_index": k, "status": "invalid", "error": str(exc)[:500], "raw_response": raw_ref})
            continue
        attempt = {"attempt_index": k, "status": "accepted", "raw_response": raw_ref}
        result = _finish(base, "annotated", None, events, relations, flags + ev_flags, attempts + [attempt], request,
                         strict=False)
        if result.record is not None:
            return result
        attempts.append({"attempt_index": k, "status": "invalid", "error": result.detail[:500], "raw_response": raw_ref})
    return _finish(base, "failed", f"no valid response after {config.max_attempts} attempt(s)", [], [], flags,
                   attempts, request)


def _base_record(trace, ctx, config, segments, amap, provenance, digest) -> dict:
    j = config.judge
    return {
        "annotation_id": annotation_id_for(trace.trace_id, digest),
        "trace_id": trace.trace_id, "problem_id": trace.problem_id, "experiment_id": trace.experiment_id,
        "group_id": trace.duplicate_group_id, "dataset_split": trace.dataset_split,
        "rubric_version": config.rubric_version,
        "coordinates": {
            "generated_char_count": len(trace.generated_text), "generated_token_count": trace.generation_length,
            "prompt_token_count": len(trace.prompt_token_ids), "prompt_char_count": amap.prompt_char_count,
            "text_sha256": sha256_text(trace.generated_text),
            "generated_token_ids_sha256": sha256_ids(trace.generated_token_ids),
            "token_alignment_status": amap.status, "tokenizer_id": amap.tokenizer_id,
            "token_alignment_detail": amap.detail,
        },
        "segmentation": {"method_id": config.segmentation.method_id, "config_digest": config.segmentation.digest(),
                         "segments": _segments_payload(segments, amap)},
        "completion": {"termination": trace.termination,
                       "state": "complete" if trace.termination in ("eos", "stop_sequence") else "incomplete"},
        "final_answer": ctx.final_answer.model_dump(mode="json"),
        "reference": {"condition": "reference_free", "answer_provided": False, "solution_provided": False,
                      "reliability": "not_applicable"},
        "judge": {**j.model_dump(mode="json"), "prompt_template_id": config.prompt_template_id,
                  "prompt_template_sha256": template_sha256(config.prompt_template_id), "strategy": config.strategy,
                  "config_digest": digest},
        "provenance": provenance.model_dump(mode="json"),
        # M6 (D-259): a revised ReasoningTrace subject binds its exact accepted-trace identity
        **({"revised_subject": trace.revised_subject.model_dump(mode="json")}
           if getattr(trace, "revised_subject", None) is not None else {}),
    }


def _finish(base, status, reason, events, relations, flags, attempts, request, *, strict=True) -> AnnotateResult:
    if status == "deferred" and base["reference"]["condition"] != "reference_free" and not base["reference"]["answer_provided"] \
            and not base["reference"]["solution_provided"]:
        pass
    data = {**base, "status": status, "status_reason": reason, "events": events, "relations": relations,
            "review_flags": flags, "attempts": attempts,
            "review_status": "needs_review" if (flags or status in ("failed", "deferred", "abstained")) else "unreviewed"}
    try:
        rec = TraceAnnotation.model_validate(data)
    except ValidationError as exc:
        if strict:
            raise SchemaError(f"could not build a valid {status} annotation record: {exc}") from exc
        return AnnotateResult("invalid", request=request, detail=str(exc))
    return AnnotateResult(status, rec, request)


def validate_against_trace(ann: TraceAnnotation, trace: GenerationTrace) -> None:
    """Cross-record checks the annotation cannot do alone (hashes, quotes, segment tiling)."""
    problems = []
    if ann.trace_id != trace.trace_id or ann.problem_id != trace.problem_id:
        problems.append("trace/problem id mismatch")
    c = ann.coordinates
    if c.text_sha256 != sha256_text(trace.generated_text) or c.generated_char_count != len(trace.generated_text):
        problems.append("generated_text differs from the annotated text")
    if c.generated_token_ids_sha256 != sha256_ids(trace.generated_token_ids) or \
            c.generated_token_count != trace.generation_length or c.prompt_token_count != len(trace.prompt_token_ids):
        problems.append("token ids differ from the annotated ids")
    if ann.group_id != trace.duplicate_group_id or ann.dataset_split != trace.dataset_split:
        problems.append("group/split identity differs from the trace")
    for e in ann.events:
        for sp in e.evidence:
            if sp.resolution == "exact" and trace.generated_text[sp.char_start:sp.char_end] != sp.quote:
                problems.append(f"{e.event_id}: evidence offsets do not reproduce the quotation")
    if problems:
        raise SchemaError("annotation does not match its trace: " + "; ".join(problems))


# ------------------------------------------------------------------------------------------------ resumable runs


class AnnotationRunStore:
    """``<root>/run.json`` (config + digest), ``<root>/annotations.jsonl`` (append-only), ``<root>/raw/``.

    Resuming with a different configuration is refused. A torn final line (crash mid-write) is ignored on load and
    reported; any other corrupt line is an error."""

    def __init__(self, root: Path, config: AnnotationRunConfig):
        self.root, self.config = Path(root), config
        self.raw = RawResponseStore(self.root)
        meta = self.root / "run.json"
        digest = config.digest()
        if meta.exists():
            stored = json.loads(meta.read_text(encoding="utf-8"))
            if stored.get("config_digest") != digest:
                raise ConfigError(f"{self.root} holds a run with a different annotation configuration")
        else:
            self.root.mkdir(parents=True, exist_ok=True)
            meta.write_text(json.dumps({"config_digest": digest, "config": config.model_dump(mode="json")},
                                       indent=2, sort_keys=True), encoding="utf-8")
        self.path = self.root / "annotations.jsonl"
        self.torn_tail = False

    def load(self) -> dict[str, TraceAnnotation]:
        out: dict[str, TraceAnnotation] = {}
        if not self.path.exists():
            return out
        raw = self.path.read_text(encoding="utf-8")
        lines = raw.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        elif lines:  # last line has no newline: torn write
            self.torn_tail = True
            lines.pop()
        for n, line in enumerate(lines, 1):
            try:
                rec = TraceAnnotation.from_json(line)
            except SchemaError as exc:
                raise SchemaError(f"{self.path}:{n}: {exc}") from exc
            out[rec.trace_id] = rec
        return out

    def append(self, record: TraceAnnotation) -> None:
        if self.torn_tail:
            raise SchemaError(f"{self.path} ends with a torn line; repair it before appending")
        with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(record.to_json() + "\n")
            fh.flush()
            os.fsync(fh.fileno())


@dataclass
class RunSummary:
    counts: dict[str, int] = field(default_factory=dict)
    pending_requests: list[str] = field(default_factory=list)

    def add(self, status: str) -> None:
        self.counts[status] = self.counts.get(status, 0) + 1


def run_annotation(items: Iterable[tuple[GenerationTrace, AnnotationContext]], store: AnnotationRunStore, *,
                   backend: AnnotationBackend, provenance: RecordProvenance,
                   adapter: Optional[ByteLevelAdapter] = None, count_tokens: Optional[TokenCounter] = None,
                   retry_terminal: frozenset[str] = frozenset()) -> RunSummary:
    """Annotate every trace without a stored record (or whose stored status is in ``retry_terminal``)."""
    done = store.load()
    summary = RunSummary()
    for trace, ctx in items:
        prev = done.get(trace.trace_id)
        if prev is not None and prev.status not in retry_terminal:
            summary.add("skipped_existing")
            continue
        res = annotate_trace(trace, ctx, config=store.config, backend=backend, raw_store=store.raw,
                             provenance=provenance, adapter=adapter, count_tokens=count_tokens)
        summary.add(res.status)
        if res.record is not None:
            validate_against_trace(res.record, trace)
            store.append(res.record)
        elif res.request is not None:
            summary.pending_requests.append(res.request.request_id)
    return summary
