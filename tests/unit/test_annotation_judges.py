"""Stage 5A judge interfaces: structured responses, bounded retries, context budgets, reference conditions,
manual exchange, resumability and provenance."""

from __future__ import annotations

import json

import pytest

from selfcorr.annotation.judges import (
    JudgeConfig,
    ManualExchangeBackend,
    ModelInferenceBackend,
    ReferenceMaterial,
    ScriptedJudgeBackend,
    UnsupportedAnnotationConfig,
    parse_response,
    MalformedResponse,
)
from selfcorr.annotation.pipeline import (
    AnnotationContext,
    AnnotationRunStore,
    RawResponseStore,
    annotate_trace,
    run_annotation,
)
from selfcorr.errors import ConfigError, SchemaError
from selfcorr.testing.annotation_fixtures import (
    MOCK_CORRECT,
    RUBRIC,
    annotate_text,
    ev,
    judge_json,
    provenance_record,
    q,
    rel,
    run_config,
    synthetic_trace,
    toy_vocab,
)

TEXT = "We compute 3 + 4 = 8. Wait, 3 + 4 = 7, not 8. So the answer is 7."
GOOD = judge_json([ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("a1", "correction_attempt", q(1, "3 + 4 = 7")),
                   ev("o1", "successful_direct_repair", q(1, "3 + 4 = 7, not 8."))],
                  [rel("a1", "e1", "attempts_repair"), rel("o1", "e1", "outcome_of"), rel("o1", "a1", "realized_by")])


def test_strict_response_parsing():
    assert parse_response("```json\n" + GOOD + "\n```", RUBRIC).events[0].kind == "original_error"
    for bad, why in [("not json", "single JSON object"), ("[1]", "JSON object"),
                     (GOOD.replace('"quote"', '"char_start": 3, "quote"', 1), "schema"),  # judges never give offsets
                     (judge_json(rubric="other"), "rubric_version"),
                     (json.dumps({"rubric_version": RUBRIC, "abstain": {"reason": "x"},
                                  "events": [ev("e1", "exploration", q(0, "We"))]}), "schema"),
                     (GOOD.replace('"original_error"', '"typo_error"'), "schema")]:
        with pytest.raises(MalformedResponse, match=why):
            parse_response(bad, RUBRIC)


def test_malformed_responses_are_retried_and_bounded(tmp_path):
    res, _ = annotate_text(TEXT, response=["{oops", GOOD], raw_root=tmp_path)
    assert res.status == "annotated" and [a.status for a in res.record.attempts] == ["malformed", "accepted"]
    store = RawResponseStore(tmp_path)
    assert store.get(res.record.attempts[0].raw_response.model_dump()) == "{oops"
    res, _ = annotate_text(TEXT, response=["{", "[]", "x", GOOD], raw_root=tmp_path)
    assert res.status == "failed" and len(res.record.attempts) == 3 and res.record.review_status == "needs_review"
    res, _ = annotate_text(TEXT, response=[], raw_root=tmp_path)
    assert res.status == "failed" and res.record.attempts[0].status == "backend_error"


def test_abstention_and_context_overflow(tmp_path):
    res, _ = annotate_text(TEXT, response=judge_json(abstain="trace is unreadable"))
    assert res.status == "abstained" and res.record.status_reason == "trace is unreadable" and not res.record.events
    small = run_config(judge={"context_window_tokens": 600, "max_output_tokens": 500})
    v = toy_vocab()
    trace = synthetic_trace(TEXT, v.encode(TEXT))
    backend = ScriptedJudgeBackend({trace.trace_id: GOOD})
    out = annotate_trace(trace, AnnotationContext("Q", MOCK_CORRECT), config=small, backend=backend,
                         raw_store=RawResponseStore(tmp_path), provenance=provenance_record(), adapter=v.adapter)
    assert out.status == "deferred" and out.record.status_reason.startswith("context_overflow")
    assert backend.calls == []  # nothing was sent, nothing was truncated
    tok_counted = run_config(judge={"token_counting": "judge_tokenizer"})
    with pytest.raises(ConfigError, match="count_tokens"):
        annotate_trace(trace, AnnotationContext("Q", MOCK_CORRECT), config=tok_counted, backend=backend,
                       raw_store=RawResponseStore(tmp_path), provenance=provenance_record())
    ok = annotate_trace(trace, AnnotationContext("Q", MOCK_CORRECT), config=tok_counted, backend=backend,
                        raw_store=RawResponseStore(tmp_path), provenance=provenance_record(),
                        count_tokens=lambda s: len(s) // 4)
    assert ok.status == "annotated" and ok.record.judge.token_counting == "judge_tokenizer"


def test_reference_conditions_missing_and_unreliable_references():
    guided = run_config(reference_condition="answer_guided")
    res, _ = annotate_text(TEXT, config=guided, response=GOOD)
    assert res.status == "deferred" and "reference answer" in res.record.status_reason
    ref = ReferenceMaterial(answer="7", answer_source="dataset:deepmath_103k", reliability="model_generated")
    res, _ = annotate_text(TEXT, config=guided, response=GOOD, reference=ref)
    rec = res.record
    assert res.status == "annotated" and rec.reference.answer_provided and not rec.reference.solution_provided
    assert rec.reference.reliability == "model_generated" and rec.review_status == "needs_review"
    assert any(f.code == "unreliable_reference" for f in rec.review_flags)
    assert "[Reference answer]" in res.request.prompt and "Alternative valid methods" in res.request.prompt
    sol = run_config(reference_condition="solution_guided")
    res, _ = annotate_text(TEXT, config=sol, response=GOOD, reference=ref)
    assert res.status == "deferred" and "solution" in res.record.status_reason
    free, _ = annotate_text(TEXT, response=GOOD, reference=ref)
    assert "[Reference answer]" not in free.request.prompt and free.record.reference.reliability == "not_applicable"


def test_unsupported_strategies_and_backend_mismatch_fail_explicitly():
    for strategy in ("contextual_segmented", "hybrid"):
        with pytest.raises(UnsupportedAnnotationConfig, match="D-055"):
            annotate_text(TEXT, config=run_config(strategy=strategy), response=GOOD)
    with pytest.raises(ConfigError, match="backend"):
        annotate_text(TEXT, config=run_config(judge={"backend_kind": "manual_exchange"}), response=GOOD)
    with pytest.raises(ValueError, match="prompt template"):
        run_config(prompt_template_id="nope")
    cfg = JudgeConfig(backend_kind="local_inference", context_window_tokens=10, max_output_tokens=1,
                      token_counting="judge_tokenizer")
    with pytest.raises(NotImplementedError):
        ModelInferenceBackend(cfg).generate("x", max_output_tokens=1, decoding={})


def test_manual_exchange_round_trip_and_resumable_runs(tmp_path):
    cfg = run_config(judge={"backend_kind": "manual_exchange", "model_id": "frontier-x",
                            "model_snapshot": "frontier-x-2026-10"})
    v = toy_vocab()
    traces = [synthetic_trace(TEXT, v.encode(TEXT), sample_index=k) for k in range(2)]
    items = [(t, AnnotationContext("What is 3 + 4?", MOCK_CORRECT)) for t in traces]
    store = AnnotationRunStore(tmp_path / "run", cfg)
    backend = ManualExchangeBackend(tmp_path / "exchange", "frontier-x (operator-run)")
    first = run_annotation(items, store, backend=backend, provenance=provenance_record(), adapter=v.adapter)
    assert first.counts == {"pending": 2} and len(first.pending_requests) == 2
    reqs = sorted((tmp_path / "exchange" / "requests").glob("*.json"))
    assert len(reqs) == 2
    payload = json.loads(reqs[0].read_text(encoding="utf-8"))
    assert '<segment id="1">' in payload["prompt"] and payload["response_file"].endswith(".a0.txt")
    (tmp_path / "exchange" / payload["response_file"]).write_text(GOOD, encoding="utf-8")
    second = run_annotation(items, store, backend=backend, provenance=provenance_record(), adapter=v.adapter)
    assert second.counts == {"annotated": 1, "pending": 1}
    third = run_annotation(items, store, backend=backend, provenance=provenance_record(), adapter=v.adapter)
    assert third.counts == {"skipped_existing": 1, "pending": 1}
    loaded = store.load()
    assert len(loaded) == 1
    rec = next(iter(loaded.values()))
    assert rec.judge.backend_kind == "manual_exchange" and rec.judge.model_snapshot == "frontier-x-2026-10"
    assert (tmp_path / "run" / rec.attempts[-1].raw_response.relpath).read_text(encoding="utf-8") == GOOD

    with pytest.raises(ConfigError, match="different annotation configuration"):
        AnnotationRunStore(tmp_path / "run", run_config())
    with open(store.path, "a", encoding="utf-8") as fh:
        fh.write('{"schema_name": "trace_annotation"')  # torn write
    reopened = AnnotationRunStore(tmp_path / "run", cfg)
    assert len(reopened.load()) == 1 and reopened.torn_tail
    with pytest.raises(SchemaError, match="torn"):
        reopened.append(rec)


def test_annotation_ids_are_stable_and_config_sensitive():
    a, _ = annotate_text(TEXT, response=GOOD)
    b2, _ = annotate_text(TEXT, response=GOOD)
    assert a.record.annotation_id == b2.record.annotation_id and a.request.request_id == b2.request.request_id
    c, _ = annotate_text(TEXT, response=GOOD, config=run_config(max_attempts=2))
    assert c.record.annotation_id != a.record.annotation_id
