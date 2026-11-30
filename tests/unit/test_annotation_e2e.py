"""Stage 5A smoke test: Stage 4 generation record -> scripted annotation -> evidence/token alignment ->
validation -> candidate probe labels. Synthetic fixtures and the tiny CPU tokenizer only; the scripted judge output
is hand-written, so this tests the plumbing and downstream interpretation, not judge quality."""

from __future__ import annotations

import pytest

pytest.importorskip("torch", reason="the Stage 4 generation path needs the 'models' extra")
pytest.importorskip("transformers")

from selfcorr.annotation.alignment import hf_byte_level_adapter  # noqa: E402
from selfcorr.annotation.judges import ScriptedJudgeBackend  # noqa: E402
from selfcorr.annotation.labels import derive_labels, load_label_config  # noqa: E402
from selfcorr.annotation.pipeline import AnnotationContext, AnnotationRunStore, run_annotation  # noqa: E402
from selfcorr.contracts.common import SamplingParams  # noqa: E402
from selfcorr.contracts.trace_annotation import FinalAnswerVerification  # noqa: E402
from selfcorr.generation.backends import ScriptedBackend  # noqa: E402
from selfcorr.generation.collection import Budget, CollectionSpec, collect, items_from_fixtures, iter_traces  # noqa: E402
from selfcorr.generation.models import tiny_tokenizer  # noqa: E402
from selfcorr.generation.prompts import load_generation_config, template_sha256  # noqa: E402
from selfcorr.testing.annotation_fixtures import ev, judge_json, provenance_record, q, rel, run_config  # noqa: E402
from selfcorr.testing.reasoning_fixtures import BY_ID, FIXTURE_MAX_NEW_TOKENS  # noqa: E402


def test_generation_record_to_candidate_labels(registry, tmp_path):
    tok = tiny_tokenizer()
    template = load_generation_config()[0].prompt_templates["tiny_test_v1"]
    fixtures = [BY_ID["local_correction"], BY_ID["truncated"]]
    sampling = SamplingParams(temperature=0.6, top_p=0.95, top_k=0, max_new_tokens=FIXTURE_MAX_NEW_TOKENS)
    spec = CollectionSpec(mode="test", namespace="test", synthetic=True, experiment_key="unassigned_fixtures",
                          dataset_id=None, source="fixtures:v1", source_digest="v1", model_id="tiny_llama_4l",
                          model_revision=None, tokenizer_revision=None, template_id="tiny_test_v1",
                          template_sha256=template_sha256("tiny_test_v1", template, tok.chat_template),
                          sampling=sampling, samples_per_question=1, base_seed=0, backend="scripted_fixture",
                          precision="fp32", max_prompt_tokens=256, max_context_tokens=512)
    gen = collect(registry=registry, spec=spec, backend=ScriptedBackend(tok, {f.problem_id: f.text for f in fixtures}),
                  tokenizer=tok, template=template, artifact_root=tmp_path / "gen", max_questions=None, batch_size=2,
                  shard_size=4, max_attempts=1, budget=Budget(), items=items_from_fixtures(fixtures))
    traces = {t.synthetic_fixture_id: t for t in iter_traces(gen.run_dir)}
    local, trunc = traces["local_correction"], traces["truncated"]
    assert local.termination == "eos" and trunc.termination == "max_new_tokens"

    # Segments of "We compute 3 + 4 = 8. Wait, 3 + 4 = 7, not 8. So the answer is \boxed{7}.<eos>"
    responses = {
        local.trace_id: judge_json(
            [ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("r1", "explicit_recognition", q(1, "Wait,")),
             ev("c1", "reconsideration", q(1, "Wait,")), ev("a1", "correction_attempt", q(1, "3 + 4 = 7")),
             ev("o1", "successful_direct_repair", q(1, "3 + 4 = 7, not 8."))],
            [rel("r1", "e1", "recognizes"), rel("c1", "e1", "reconsiders"), rel("a1", "e1", "attempts_repair"),
             rel("o1", "e1", "outcome_of"), rel("o1", "a1", "realized_by")]),
        trunc.trace_id: judge_json([ev("e1", "original_error", q(1, "15 + 27 = 41")), ev("x1", "censored")],
                                   [rel("x1", "e1", "outcome_of")]),
    }
    final = {local.trace_id: FinalAnswerVerification(status="correct", method="mock", extracted_answer="7"),
             trunc.trace_id: FinalAnswerVerification(status="no_answer", method="mock")}
    items = [(t, AnnotationContext(BY_ID[t.synthetic_fixture_id].question, final[t.trace_id])) for t in (local, trunc)]
    store = AnnotationRunStore(tmp_path / "ann", run_config())
    adapter = hf_byte_level_adapter(tok, "tiny_tokenizer")
    summary = run_annotation(items, store, backend=ScriptedJudgeBackend(responses), provenance=provenance_record(),
                             adapter=adapter)
    assert summary.counts == {"annotated": 2}  # run_annotation also validated each record against its trace
    records = store.load()
    rec = records[local.trace_id]
    assert rec.coordinates.token_alignment_status == "verified" and rec.coordinates.prompt_char_count is not None
    for e in rec.events:
        sp = e.evidence[0]
        assert local.generated_text[sp.char_start:sp.char_end] == sp.quote
        assert sp.quote in tok.decode(local.generated_token_ids[sp.token_start:sp.token_end], skip_special_tokens=False)
        assert local.full_token_ids[sp.full_token_start:sp.full_token_end] == \
            local.generated_token_ids[sp.token_start:sp.token_end]
    assert records[trunc.trace_id].completion.state == "incomplete"

    cfg = load_label_config({
        "derivation_version": "probe-label-derivation-v2", "anchors": {"kind": "segment_end"},
        "tasks": [{"task": "P1", "horizons_tokens": [16]}, {"task": "P2"},
                  {"task": "P3", "horizons_tokens": [16], "include_suspicion": False},
                  {"task": "P4", "horizons_tokens": [16]}, {"task": "P5", "horizons_tokens": [16]}],
        "include_incomplete_traces": True})
    ls = derive_labels(rec, cfg, provenance_record(), group_id="grp_fixture_local", dataset_split="train")
    assert ls.population.quota_class == "successful_correction" and ls.derivation_status == "derived"
    first = min(c.activation_token for c in ls.candidates)  # last token of segment 0 (error fully observed)
    states = {c.task: c.state for c in ls.candidates if c.activation_token == first}
    assert states == {"P1": "positive", "P2": "positive", "P3": "positive", "P4": "positive", "P5": "positive"}
    lt = derive_labels(records[trunc.trace_id], cfg, provenance_record(), group_id="grp_fixture_trunc",
                       dataset_split="train")
    assert lt.population.quota_class == "censored"
    assert lt.candidates[-1].state in ("censored", "positive", "ineligible", "uncertain")
    assert not any(c.state == "negative" and c.window_status == "truncated_before_horizon" for c in lt.candidates)
    assert all(c.activation_token < c.target_onset_token for c in ls.candidates
               if c.state == "positive" and c.analysis == "prospective")

    again = run_annotation(items, store, backend=ScriptedJudgeBackend({}), provenance=provenance_record(),
                           adapter=adapter)
    assert again.counts == {"skipped_existing": 2}  # resumable: nothing re-annotated
