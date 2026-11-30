"""Stage 5C experimental long-context strategies: an early error repaired much later across windows (ledger
relations with stable global ids), overlap reconciliation, recorded request contexts, no truncation, and hybrid
global proposals that are flagged, never silently adopted."""

from __future__ import annotations

import json
import re

import pytest

from selfcorr.annotation.judges import BackendReply, UnsupportedAnnotationConfig
from selfcorr.annotation.judging.strategies import AnnotationRequestLog, WindowConfig, annotate_long_context, plan_windows
from selfcorr.annotation.labels import assign_population
from selfcorr.annotation.pipeline import AnnotationContext, RawResponseStore, validate_against_trace
from selfcorr.errors import ConfigError
from selfcorr.testing.annotation_fixtures import MOCK_CORRECT, ev, judge_json, provenance_record, q, rel, run_config, synthetic_trace, toy_vocab

FILLER = "".join(f"Next we record intermediate fact number {i} about the setup. " for i in range(1, 9))
TEXT = "We compute 13 × 3 = 36. " + FILLER + "Going back to the first product, 13 × 3 = 39, not 36. So the answer is 39."
V = toy_vocab()
P = provenance_record()


class PromptBackend:
    """Scripted backend that answers by request content (window number or global pass)."""

    kind = "scripted"

    def __init__(self, answers):
        self.answers, self.prompts = answers, []

    def submit(self, request, attempt):
        self.prompts.append(request.prompt)
        if "GLOBAL pass" in request.prompt:
            return BackendReply("ok", self.answers.get("global", judge_json()))
        m = re.search(r"window (\d+), segments", request.prompt)
        if m is None:                                                         # full-trace request
            return BackendReply("ok", self.answers.get("full", judge_json()))
        return BackendReply("ok", self.answers.get(int(m.group(1)), judge_json()))


def _cfg(strategy, **judge):
    return run_config(strategy=strategy, judge={"context_window_tokens": 200_000, **judge})


def _run(strategy, answers, tmp_path, window=WindowConfig(max_window_segments=4, overlap_segments=1), **judge):
    trace = synthetic_trace(TEXT, V.encode(TEXT))
    backend = PromptBackend(answers)
    ann, log = annotate_long_context(trace, AnnotationContext("What is 13 × 3?", MOCK_CORRECT), config=_cfg(strategy, **judge),
                                     window=window, backend=backend, raw_store=RawResponseStore(tmp_path), provenance=P,
                                     adapter=V.adapter, experimental=True)
    return trace, ann, log, backend


def _last_window(n_segments, window):
    return len(plan_windows(n_segments, window))


ANSWERS = {
    1: judge_json([ev("e1", "original_error", q(0, "13 × 3 = 36")), ev("v1", "verification", q(3, "fact number 3"))]),
    2: judge_json([ev("v9", "verification", q(3, "fact number 3"))]),           # same event again in the overlap
}


def _late(n):  # the correction lives in the last window and links to the ledger id g1
    return judge_json([ev("r1", "explicit_recognition", q(n - 2, "Going back to the first product,")),
                       ev("a1", "correction_attempt", q(n - 2, "13 × 3 = 39")),
                       ev("o1", "successful_direct_repair", q(n - 2, "13 × 3 = 39, not 36."))],
                      [rel("r1", "g1", "recognizes"), rel("a1", "g1", "attempts_repair"), rel("o1", "g1", "outcome_of"),
                       rel("o1", "a1", "realized_by")])


def test_early_error_late_correction_across_windows(tmp_path):
    from selfcorr.annotation.segmentation import segment_text

    n = len(segment_text(TEXT))
    wcfg = WindowConfig(max_window_segments=4, overlap_segments=1)
    answers = {**ANSWERS, _last_window(n, wcfg): _late(n)}
    trace, ann, log, backend = _run("contextual_segmented", answers, tmp_path, wcfg)
    assert ann.status == "annotated" and ann.judge.strategy == "contextual_segmented"
    validate_against_trace(ann, trace)
    kinds = {e.event_id: e.kind for e in ann.events}
    err = next(k for k, v in kinds.items() if v == "original_error")
    succ = next(k for k, v in kinds.items() if v == "successful_direct_repair")
    assert any(r.source == succ and r.target == err and r.kind == "outcome_of" for r in ann.relations)
    assert ann.event(err).evidence[0].char_start < 30 and ann.event(succ).evidence[0].char_start > 400  # long distance
    assert assign_population(ann, include_incomplete=False).quota_class == "successful_correction"
    assert sum(v == "verification" for v in kinds.values()) == 1                # overlap duplicate reconciled
    assert log.reconciliation == [{"window": 1, "local_id": "v9", "merged_into": "g2", "kind": "verification"}]
    assert [r.kind for r in log.requests] == ["window"] * len(plan_windows(n, wcfg))
    assert log.requests[-1].ledger_event_ids[:2] == ["g1", "g2"]
    assert "g1: original_error" in backend.prompts[-1]                          # actual context provided, recorded
    assert all(r.segment_ids for r in log.requests) and AnnotationRequestLog.from_json(log.to_json()) == log


def test_windows_never_truncate(tmp_path):
    trace, ann, log, _ = _run("contextual_segmented", ANSWERS, tmp_path, context_window_tokens=900, max_output_tokens=100)
    assert ann.status == "deferred" and "context_overflow" in ann.status_reason
    assert log.requests[-1].status == "context_overflow" and log.requests[-1].prompt_tokens > log.requests[-1].budget_tokens


def test_hybrid_global_proposals_are_flagged_not_adopted(tmp_path):
    from selfcorr.annotation.segmentation import segment_text

    n = len(segment_text(TEXT))
    wcfg = WindowConfig(max_window_segments=4, overlap_segments=1, outline_chars=20)
    answers = {**ANSWERS, _last_window(n, wcfg): _late(n),
               "global": judge_json([ev("p1", "original_error", q(0, "13 × 3 = 36")),
                                     ev("p2", "harmful_revision", q(5, "fact number 5")), ev("p3", "original_error", q(5, "fact"))],
                                    [])}
    trace, ann, log, backend = _run("hybrid", answers, tmp_path, wcfg)
    assert log.requests[0].kind == "global" and log.requests[0].global_view == "outline"
    assert log.requests[0].outline_omitted_chars > 0
    assert "characters omitted in outline" in backend.prompts[0]
    assert "Global-pass proposals" in backend.prompts[1]
    assert {p["kind"] for p in log.unconfirmed_global_proposals} == {"harmful_revision", "original_error"}
    assert any(f.code == "unconfirmed_global_proposal" for f in ann.review_flags) and ann.review_status == "needs_review"
    assert not any(e.kind == "harmful_revision" for e in ann.events)            # proposals never become events


def test_strategies_are_experimental_and_windows_plan_deterministically(tmp_path):
    trace = synthetic_trace(TEXT, V.encode(TEXT))
    with pytest.raises(UnsupportedAnnotationConfig, match="experimental"):
        annotate_long_context(trace, AnnotationContext("q", MOCK_CORRECT), config=_cfg("hybrid"),
                              window=WindowConfig(max_window_segments=3), backend=PromptBackend({}),
                              raw_store=RawResponseStore(tmp_path), provenance=P)
    assert plan_windows(7, WindowConfig(max_window_segments=3, overlap_segments=1)) == [[0, 1, 2], [2, 3, 4], [4, 5, 6]]
    with pytest.raises(ConfigError):
        plan_windows(5, WindowConfig(max_window_segments=2, overlap_segments=2))
    full, log = annotate_long_context(trace, AnnotationContext("q", MOCK_CORRECT), config=_cfg("full_trace"),
                                      window=WindowConfig(max_window_segments=3), backend=PromptBackend({}),
                                      raw_store=RawResponseStore(tmp_path / "f"), provenance=P, adapter=V.adapter)
    assert log is None and full is not None                                     # full trace = Stage 5A pipeline
    json.dumps(full.to_dict())
