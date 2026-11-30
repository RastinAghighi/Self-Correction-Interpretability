"""Experimental long-context annotation strategies (Stage 5C, D-125). None is validated; production stays unset.

* ``full_trace`` delegates to the Stage 5A pipeline unchanged.
* ``contextual_segmented``: the trace is processed in windows of consecutive segments (global numbering, optional
  overlap). Each window request carries a **ledger** of the events annotated so far (stable global ids ``g1``,
  ``g2``, … with their quotes), so a correction in a late window can link to an error from an early window
  (``outcome_of`` / ``attempts_repair`` / ``recognizes`` → ``gN``). Events proposed again in an overlap region are
  **reconciled**: same kind and overlapping evidence are merged into the existing global event, and evidence is
  unioned, so noncontiguous evidence is preserved.
* ``hybrid``: first a global pass over an explicit *outline* of the complete trace (each segment cut at
  ``outline_chars``, with omission markers recorded, never quotable), then the segmented windows with the global
  proposals in context. Proposals not confirmed by any window event are logged and flagged for review
  (``unconfirmed_global_proposal``); they never become annotation events by themselves.

The final annotation is resolved against the **complete original trace** (exact quotes, original token ids) and
validated by the same :class:`TraceAnnotation` contract as full-trace annotation. Nothing is truncated: a window
(or outline) that does not fit the judge budget defers the trace (``context_overflow``). Every request's actual
context (segment ids, ledger ids, global view, prompt hash, token count) is recorded in an
:class:`AnnotationRequestLog`.

Known limitations:
- Relations between events in different windows exist only if the later window's judge links to the ledger.
- Reconciliation uses evidence overlap and kind only, so near-duplicate proposals with disjoint quotes stay separate.
- The outline omits text by design; global proposals must be confirmed locally.
- No experiment has compared these strategies with human annotations yet.
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal, Optional

from pydantic import Field, ValidationError

from ...contracts.base import ContractModel, Record, register_record
from ...contracts.common import RecordProvenance
from ...contracts.trace import GenerationTrace
from ...contracts.trace_annotation import TraceAnnotation
from ...errors import ConfigError
from ...storage.ids import content_digest
from ..alignment import ByteLevelAdapter, align_tokens, resolve_quote
from ..judges import (
    PROMPT_TEMPLATES,
    AnnotationBackend,
    AnnotationRequest,
    AnnotationRunConfig,
    JudgeOutput,
    MalformedResponse,
    MissingReference,
    TokenCounter,
    UnsupportedAnnotationConfig,
    parse_response,
    select_reference,
    utf8_bytes_upper_bound,
)
from ..pipeline import AnnotationContext, RawResponseStore, _base_record, _finish, annotate_trace, events_from_output
from ..segmentation import TextSegment, render_numbered, segment_text

STRATEGY_VERSION = "long-context-strategies-v1"
WINDOW_TEMPLATE, GLOBAL_TEMPLATE = "selfcorr-annotation-window-dev-v1", "selfcorr-annotation-global-dev-v1"


class WindowConfig(ContractModel):
    version: str = STRATEGY_VERSION
    max_window_segments: int = Field(ge=1)
    overlap_segments: int = Field(default=0, ge=0)
    outline_chars: int = Field(default=120, ge=10)

    def digest(self) -> str:
        return content_digest(self.model_dump(mode="json"))


class RequestRecord(ContractModel):
    request_id: str
    kind: Literal["window", "global"]
    segment_ids: list[int]
    ledger_event_ids: list[str] = []
    global_view: Literal["none", "outline", "proposals"] = "none"
    outline_omitted_chars: int = 0
    prompt_sha256: str
    prompt_tokens: int
    budget_tokens: int
    status: Literal["accepted", "abstained", "malformed", "backend_error", "context_overflow", "pending"]
    raw_response_sha256: Optional[str] = None
    detail: str = ""


@register_record
class AnnotationRequestLog(Record):
    schema_name: Literal["annotation_request_log"] = "annotation_request_log"
    schema_version: Literal[1] = 1

    annotation_id: str
    trace_id: str
    strategy: Literal["contextual_segmented", "hybrid"]
    window_config_digest: str
    requests: list[RequestRecord]
    reconciliation: list[dict] = []
    unconfirmed_global_proposals: list[dict] = []
    provenance: RecordProvenance


def plan_windows(n_segments: int, cfg: WindowConfig) -> list[list[int]]:
    if cfg.overlap_segments >= cfg.max_window_segments:
        raise ConfigError("overlap must be smaller than the window")
    out, start = [], 0
    while start < n_segments:
        end = min(n_segments, start + cfg.max_window_segments)
        out.append(list(range(start, end)))
        if end == n_segments:
            break
        start = end - cfg.overlap_segments
    return out


def _ledger_text(ledger: list[dict]) -> str:
    if not ledger:
        return "(none)"
    return "\n".join(f"{e['id']}: {e['kind']}" + (f" ({e['commitment']})" if e.get("commitment") else "") + " — "
                     + "; ".join(f"segment {q['segment']}: {q['quote']!r}" for q in e["evidence"]) for e in ledger)


def _outline(segs: list[TextSegment], k: int) -> tuple[str, int]:
    lines, omitted = [], 0
    for s in segs:
        if len(s.text) > k:
            omitted += len(s.text) - k
            lines.append(f'<segment id="{s.segment_id}">{s.text[:k]}[… {len(s.text) - k} characters omitted in outline]</segment>')
        else:
            lines.append(f'<segment id="{s.segment_id}">{s.text}</segment>')
    return "\n".join(lines), omitted


def _spans(text, segs, evidence) -> list[tuple[int, int]]:
    out = []
    for q in evidence:
        r = resolve_quote(text, segs, q["segment"], q["quote"], q.get("occurrence"))
        if r.char_start is not None:
            out.append((r.char_start, r.char_end))
    return out


def _overlaps(a, b) -> bool:
    return any(min(x2, y2) > max(x1, y1) for x1, x2 in a for y1, y2 in b)


def annotate_long_context(trace: GenerationTrace, ctx: AnnotationContext, *, config: AnnotationRunConfig,
                          window: WindowConfig, backend: AnnotationBackend, raw_store: RawResponseStore,
                          provenance: RecordProvenance, adapter: Optional[ByteLevelAdapter] = None,
                          count_tokens: Optional[TokenCounter] = None, experimental: bool = False
                          ) -> tuple[Optional[TraceAnnotation], Optional[AnnotationRequestLog]]:
    if config.strategy == "full_trace":
        res = annotate_trace(trace, ctx, config=config, backend=backend, raw_store=raw_store, provenance=provenance,
                             adapter=adapter, count_tokens=count_tokens)
        return res.record, None
    if not experimental:
        raise UnsupportedAnnotationConfig(f"{config.strategy} is experimental (D-125); pass experimental=True")
    if config.judge.backend_kind != backend.kind:
        raise ConfigError(f"judge config says {config.judge.backend_kind!r} but the backend is {backend.kind!r}")
    hybrid = config.strategy == "hybrid"
    text = trace.generated_text
    segs = segment_text(text, config.segmentation)
    amap = align_tokens(trace.generated_token_ids, text, adapter, prompt_ids=trace.prompt_token_ids,
                        prompt_text=trace.prompt_text)
    digest = content_digest({"run": config.digest(), "window": window.digest()})
    base = _base_record(trace, ctx, config, segs, amap, provenance, digest)
    base["judge"]["prompt_template_id"] = WINDOW_TEMPLATE
    base["judge"]["prompt_template_sha256"] = hashlib.sha256(PROMPT_TEMPLATES[WINDOW_TEMPLATE].encode()).hexdigest()
    flags: list[dict] = []
    if amap.status in ("text_mismatch", "unsupported_tokenizer"):
        flags.append({"code": "token_alignment_" + amap.status, "detail": amap.detail})
    try:
        ref = select_reference(config.reference_condition, ctx.reference)
    except MissingReference as exc:
        return _finish(base, "deferred", str(exc), [], [], flags, [], None).record, None
    base["reference"] = {"condition": config.reference_condition, "answer_provided": ref["answer"] is not None,
                         "solution_provided": ref["solution"] is not None, "answer_source": ref["answer_source"],
                         "solution_source": ref["solution_source"], "reliability": ref["reliability"]}
    counter = count_tokens if config.judge.token_counting == "judge_tokenizer" else utf8_bytes_upper_bound
    if counter is None:
        raise ConfigError("token_counting 'judge_tokenizer' needs count_tokens")
    budget = config.judge.context_window_tokens - config.judge.max_output_tokens
    ref_lines = []
    if ref.get("answer") is not None:
        ref_lines.append(f"[Reference answer] (source: {ref['answer_source']}; reliability: {ref['reliability']})\n{ref['answer']}")
    if ref.get("solution") is not None:
        ref_lines.append(f"[Reference solution] (source: {ref['solution_source']}; reliability: {ref['reliability']})\n{ref['solution']}")
    common = {"reference_block": "Reference material is provided for orientation only; alternative valid methods "
                                 "are not errors.\n" if ref_lines else "",
              "rubric_version": config.rubric_version, "problem": ctx.problem_text,
              "reference_material": ("\n".join(ref_lines) + "\n") if ref_lines else ""}
    requests: list[RequestRecord] = []
    prompt_shas: list[str] = []

    def call(kind: str, prompt: str, seg_ids: list[int], **meta) -> tuple[Optional[JudgeOutput], RequestRecord]:
        sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        prompt_shas.append(sha)
        tokens = int(counter(prompt))
        rid = "areq_" + content_digest({"trace": trace.trace_id, "prompt": sha, "cfg": digest})[:24]
        rec = dict(request_id=rid, kind=kind, segment_ids=seg_ids, prompt_sha256=sha, prompt_tokens=tokens,
                   budget_tokens=budget, **meta)
        if tokens > budget:
            r = RequestRecord(status="context_overflow", detail=f"{tokens} > {budget}", **rec)
            requests.append(r)
            return None, r
        req = AnnotationRequest(rid, trace.trace_id, prompt, sha, tokens, budget, digest)
        for k in range(config.max_attempts):
            reply = backend.submit(req, k)
            if reply.status == "pending":
                r = RequestRecord(status="pending", **rec)
                requests.append(r)
                return None, r
            if reply.status == "error":
                continue
            raw = raw_store.put(reply.text or "")
            try:
                out = parse_response(reply.text or "", config.rubric_version)
            except MalformedResponse as exc:
                last = RequestRecord(status="malformed", raw_response_sha256=raw["sha256"], detail=str(exc)[:200], **rec)
                continue
            r = RequestRecord(status="abstained" if out.abstain else "accepted", raw_response_sha256=raw["sha256"], **rec)
            requests.append(r)
            return out, r
        r = locals().get("last") or RequestRecord(status="backend_error", **rec)
        requests.append(r)
        return None, r

    proposals: list[dict] = []
    global_view = "none"
    if hybrid:
        outline, omitted = _outline(segs, window.outline_chars)
        prompt = PROMPT_TEMPLATES[GLOBAL_TEMPLATE].format(
            window_info=f"all {len(segs)} segments", outline_chars=window.outline_chars, segments=outline, **common)
        out, r = call("global", prompt, list(range(len(segs))), global_view="outline", outline_omitted_chars=omitted)
        if r.status in ("context_overflow", "pending"):
            return _stop(base, r, flags, requests, trace, window, provenance, config)
        if out is not None and out.abstain is None:
            proposals = [{"kind": e.kind, "segments": sorted({q.segment for q in e.evidence})} for e in out.events]
            global_view = "proposals"

    ledger: list[dict] = []
    relations: set[tuple[str, str, str]] = set()
    reconciliation: list[dict] = []
    for wi, ids in enumerate(plan_windows(len(segs), window)):
        wsegs = [segs[i] for i in ids]
        ginfo = ""
        if proposals:
            ginfo = "Global-pass proposals to confirm or reject from the text: " + "; ".join(
                f"{p['kind']} in segment(s) {p['segments']}" for p in proposals) + "."
        prompt = PROMPT_TEMPLATES[WINDOW_TEMPLATE].format(
            window_info=f"window {wi + 1}, segments {ids[0]}-{ids[-1]} of 0-{len(segs) - 1}", global_info=ginfo,
            ledger=_ledger_text(ledger), global_view="", segments=render_numbered(wsegs), **common)
        out, r = call("window", prompt, ids, ledger_event_ids=[e["id"] for e in ledger], global_view=global_view)
        if r.status in ("context_overflow", "pending"):
            return _stop(base, r, flags, requests, trace, window, provenance, config)
        if out is None or out.abstain is not None:
            continue
        local_to_global: dict[str, str] = {}
        known = {e["id"] for e in ledger}
        for ev in out.events:
            evidence = [q.model_dump() for q in ev.evidence]
            spans = _spans(text, segs, evidence)
            dup = next((g for g in ledger if g["kind"] == ev.kind and spans and _overlaps(spans, g["_spans"])), None)
            if dup is not None:
                for q in evidence:
                    if q not in dup["evidence"]:
                        dup["evidence"].append(q)
                dup["_spans"] = _spans(text, segs, dup["evidence"])
                local_to_global[ev.id] = dup["id"]
                reconciliation.append({"window": wi, "local_id": ev.id, "merged_into": dup["id"], "kind": ev.kind})
                continue
            gid = f"g{len(ledger) + 1}"
            local_to_global[ev.id] = gid
            ledger.append({"id": gid, "kind": ev.kind, "commitment": ev.commitment, "evidence": evidence,
                           "onset_from": ev.onset_from.model_dump() if ev.onset_from else None,
                           "confirmed_by": ev.confirmed_by, "error_category": ev.error_category,
                           "confidence": ev.confidence, "rationale": ev.rationale, "_spans": spans})
        for rel in out.relations:
            src = local_to_global.get(rel.source) or (rel.source if rel.source in known else None)
            tgt = local_to_global.get(rel.target) or (rel.target if rel.target in known else None)
            if src is None or tgt is None:
                flags.append({"code": "dangling_window_relation",
                              "detail": f"window {wi}: {rel.source} --{rel.kind}--> {rel.target}"})
                continue
            if src != tgt:
                relations.add((src, tgt, rel.kind))

    unconfirmed = [p for p in proposals
                   if not any(g["kind"] == p["kind"] and set(p["segments"]) & {q["segment"] for q in g["evidence"]}
                              for g in ledger)]
    for p in unconfirmed:
        flags.append({"code": "unconfirmed_global_proposal", "detail": f"{p['kind']} in segments {p['segments']}"})
    combined = JudgeOutput.model_validate({
        "rubric_version": config.rubric_version,
        "events": [{k: v for k, v in e.items() if k != "_spans"} for e in ledger],
        "relations": [{"source": s, "target": t, "kind": k} for s, t, k in sorted(relations)]})
    base["judge"]["prompt_sha256"] = content_digest(prompt_shas)
    try:
        events, rels, ev_flags = events_from_output(combined, text, segs, amap, len(trace.prompt_token_ids))
    except ValueError as exc:
        flags.append({"code": "reconciliation_failed", "detail": str(exc)[:300]})
        events, rels, ev_flags = None, None, []
    attempt = {"attempt_index": 0, "status": "accepted",
               "raw_response": {"relpath": "raw/" + requests[-1].raw_response_sha256 + ".txt",
                                "sha256": requests[-1].raw_response_sha256} if requests and requests[-1].raw_response_sha256 else None}
    result = None
    if events is not None:
        result = _finish(base, "annotated", None, events, rels, flags + ev_flags, [attempt], None, strict=False).record
    if result is None:
        result = _finish(base, "failed", "combined window annotations violate the annotation contract", [], [], flags,
                         [{"attempt_index": 0, "status": "invalid", "error": "window reconciliation produced an invalid annotation"}],
                         None).record
    log = AnnotationRequestLog.model_validate({
        "annotation_id": result.annotation_id, "trace_id": trace.trace_id, "strategy": config.strategy,
        "window_config_digest": window.digest(), "requests": [r.model_dump() for r in requests],
        "reconciliation": reconciliation, "unconfirmed_global_proposals": unconfirmed,
        "provenance": provenance.model_dump(mode="json")})
    return result, log


def _stop(base, r: RequestRecord, flags, requests, trace, window, provenance, config):
    if r.status == "pending":
        return None, None
    rec = _finish(base, "deferred", f"context_overflow in {r.kind} request: {r.detail}", [], [], flags,
                  [{"attempt_index": 0, "status": "context_overflow", "error": r.detail}], None).record
    log = AnnotationRequestLog.model_validate({
        "annotation_id": rec.annotation_id, "trace_id": trace.trace_id, "strategy": config.strategy,
        "window_config_digest": window.digest(), "requests": [x.model_dump() for x in requests],
        "provenance": provenance.model_dump(mode="json")})
    return rec, log


def request_log_json(log: AnnotationRequestLog) -> str:
    return json.dumps(log.to_dict(), indent=2, sort_keys=True)
