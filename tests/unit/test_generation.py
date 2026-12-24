"""Stage 4 generation: real tiny Llama models (PyTorch + Transformers), HF backend, vLLM contract stub, scripted
fixtures, exact trace preservation, collection with resume/recovery, gates and replay."""

from __future__ import annotations

import dataclasses
import json
import types
from contextlib import contextmanager
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="Stage 4 model tests need the 'models' extra (torch)")
transformers = pytest.importorskip("transformers", reason="Stage 4 model tests need the 'models' extra")

from selfcorr.cli import main  # noqa: E402
from selfcorr.config.registry import Registry  # noqa: E402
from selfcorr.contracts.annotation import AnnotationRecord, CorrectionEvent  # noqa: E402
from selfcorr.contracts.common import SamplingParams  # noqa: E402
from selfcorr.contracts.io import write_jsonl  # noqa: E402
from selfcorr.data.store import atomic_write_json, sha256_file  # noqa: E402
from selfcorr.errors import ConfigError, SafetyGateError, StageNotImplementedError  # noqa: E402
from selfcorr.generation.backends import (GenerationRequest, HFTransformersBackend, ScriptedBackend,  # noqa: E402
                                          VLLMBackend)
from selfcorr.generation.collection import (AnnotationQuotaStop, Budget, CollectionSpec, Progress,  # noqa: E402
                                            collect, derive_seed, items_from_cleaned, items_from_fixtures,
                                            iter_traces, run_status)
from selfcorr.generation.models import (GENERATION_SUFFIX, build_tiny_model, decoder_layers,  # noqa: E402
                                        tiny_tokenizer)
from selfcorr.generation.prompts import check_template, load_generation_config, render_prompt, template_sha256  # noqa: E402
from selfcorr.testing import builders as b  # noqa: E402
from selfcorr.testing.reasoning_fixtures import (BY_ID, FIXTURE_MAX_NEW_TOKENS, FIXTURES,  # noqa: E402
                                                 fixture_metadata, with_token_spans)

SAMPLING = SamplingParams(temperature=0.6, top_p=0.95, top_k=0, max_new_tokens=12)


@pytest.fixture(scope="module")
def tok():
    return tiny_tokenizer()


@pytest.fixture(scope="module")
def model4(registry, tok):
    return build_tiny_model(registry.model("tiny_llama_4l"), tok)


@pytest.fixture(scope="module")
def template():
    cfg, _ = load_generation_config()
    return cfg.prompt_templates["tiny_test_v1"]


def _prompt(tok, template, q="What is 2 + 3?"):
    return render_prompt(tok, template, q).token_ids


# -- models ---------------------------------------------------------------------------------------------------------


def test_tiny_models_are_real_hf_llama_with_configured_depth(registry, tok):
    m4 = build_tiny_model(registry.model("tiny_llama_4l"), tok)
    m32 = build_tiny_model(registry.model("tiny_llama_32l"), tok)
    assert isinstance(m4, transformers.LlamaForCausalLM) and isinstance(m32, transformers.LlamaForCausalLM)
    assert (len(decoder_layers(m4)), m4.config.hidden_size) == (4, 64)
    assert len(decoder_layers(m32)) == 32
    six = registry.model("tiny_llama_4l").model_copy(update={"architecture": registry.model(
        "tiny_llama_4l").architecture.model_copy(update={"num_hidden_layers": 6})})
    assert len(decoder_layers(build_tiny_model(six, tok))) == 6
    with torch.no_grad():
        out = m32(torch.tensor([[1, 2, 3, 4]]), output_hidden_states=True)
    assert out.logits.shape == (1, 4, 264) and len(out.hidden_states) == 33  # embeddings + 32 resid_post sites
    assert torch.isfinite(out.logits).all()


def test_initialization_is_deterministic_and_seeded(registry, tok):
    cfg = registry.model("tiny_llama_4l")
    a, b2, c = build_tiny_model(cfg, tok), build_tiny_model(cfg, tok), build_tiny_model(cfg, tok, seed=1)
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b2.state_dict().values()))
    assert not all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), c.state_dict().values()))
    before = torch.random.get_rng_state()
    build_tiny_model(cfg, tok)
    assert torch.equal(before, torch.random.get_rng_state())  # the caller's RNG is untouched


def test_test_models_cannot_masquerade_as_research_models(registry, tok):
    with pytest.raises(ConfigError, match="not a locally initialized test model"):
        build_tiny_model(registry.model("deepseek_r1_distill_llama_8b"), tok)


# -- tokenizer and template -----------------------------------------------------------------------------------------


def test_tiny_template_matches_the_deepseek_structure(tok, template):
    report = check_template(tok, template, GENERATION_SUFFIX)
    assert report["ok"], report
    text = "Mixed ünïcødé × \\boxed{7}\n\nend"
    assert tok.decode(tok.encode(text, add_special_tokens=False)) == text  # exact round trip
    ids = _prompt(tok, template)
    direct = tok.apply_chat_template([{"role": "user", "content": template.user_template.replace(
        "{question}", "What is 2 + 3?")}], add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"]
    assert list(ids) == list(direct) and ids[0] == tok.bos_token_id and list(ids).count(tok.bos_token_id) == 1


def test_template_check_fails_on_a_wrong_suffix(tok, template):
    assert check_template(tok, template, "<｜Assistant｜>")["ok"] is False


# -- HF backend -----------------------------------------------------------------------------------------------------


def test_hf_backend_preserves_prompts_and_reproduces_seeds(model4, tok, template):
    be = HFTransformersBackend(model4, tok, precision="fp32")
    p = _prompt(tok, template)
    r1, r2, r3 = be.generate([GenerationRequest("a", p, SAMPLING, 11), GenerationRequest("b", p, SAMPLING, 11),
                              GenerationRequest("c", p, SAMPLING, 12)])
    assert r1.generated_token_ids == r2.generated_token_ids != r3.generated_token_ids
    assert (r1.effective_seed, r1.seed_scope) == (11, "request")
    eff = r1.effective_sampling
    assert (eff["do_sample"], eff["temperature"], eff["top_p"], eff["top_k"], eff["max_new_tokens"]) == \
        (True, 0.6, 0.95, 0, 12)
    # the same seed through transformers directly gives the same ids (no reconstruction, no re-tokenization)
    torch.manual_seed(11)
    direct = model4.generate(input_ids=torch.tensor([p]), attention_mask=torch.ones(1, len(p), dtype=torch.long),
                             generation_config=be._config(SAMPLING))
    assert direct[0, len(p):].tolist()[:len(r1.generated_token_ids)] == r1.generated_token_ids


def test_hub_generation_config_cannot_override_requested_sampling(registry, tok, template):
    m = build_tiny_model(registry.model("tiny_llama_4l"), tok)
    m.generation_config.temperature, m.generation_config.top_k = 1.7, 50
    res = HFTransformersBackend(m, tok, precision="fp32").generate(
        [GenerationRequest("x", _prompt(tok, template), SAMPLING, 1)])[0]
    assert res.effective_sampling["temperature"] == 0.6 and res.effective_sampling["top_k"] == 0


def test_left_padded_batches_match_unbatched_greedy(model4, tok, template):
    greedy = SamplingParams(temperature=0.0, top_p=1.0, top_k=0, max_new_tokens=8)
    reqs = [GenerationRequest(f"r{i}", _prompt(tok, template, q), greedy, 0)
            for i, q in enumerate(["What is 2 + 3?", "Compute 17 times 23 and simplify."])]
    single = HFTransformersBackend(model4, tok, precision="fp32").generate(reqs)
    batched = HFTransformersBackend(model4, tok, precision="fp32", batch_size=2).generate(reqs)
    assert [r.request_id for r in batched] == ["r0", "r1"] and batched[0].seed_scope == "batch"
    assert [r.generated_token_ids for r in single] == [r.generated_token_ids for r in batched]


def test_eos_and_truncation(registry, tok, template):
    m = build_tiny_model(registry.model("tiny_llama_4l"), tok)
    greedy = SamplingParams(temperature=0.0, top_p=1.0, top_k=0, max_new_tokens=6)
    p = _prompt(tok, template)
    base = HFTransformersBackend(m, tok, precision="fp32").generate([GenerationRequest("t", p, greedy, 0)])[0]
    assert base.termination == "max_new_tokens" and len(base.generated_token_ids) == 6 and not base.eos_emitted
    stop = base.generated_token_ids[2]
    m.generation_config.eos_token_id = stop  # make an observed token the EOS
    res = HFTransformersBackend(m, tok, precision="fp32").generate([GenerationRequest("t", p, greedy, 0)])[0]
    first = base.generated_token_ids.index(stop)
    assert res.termination == "eos" and res.eos_emitted and res.generated_token_ids == base.generated_token_ids[:first + 1]


def test_context_limit_is_enforced_before_generation(model4, tok, template):
    be = HFTransformersBackend(model4, tok, precision="fp32", max_context_tokens=64)
    with pytest.raises(ConfigError, match="exceeds the context limit"):
        be.generate([GenerationRequest("x", _prompt(tok, template), SAMPLING, 0)])
    with pytest.raises(ConfigError, match="non-negative ints"):
        be.generate([GenerationRequest("x", (1, 2.0, 3), SAMPLING, 0)])


def test_generation_errors_become_error_results(model4, tok, template):
    @contextmanager
    def boom(model, layout):
        raise RuntimeError("injected failure")
        yield  # pragma: no cover

    res = HFTransformersBackend(model4, tok, precision="fp32", intervention=boom).generate(
        [GenerationRequest("x", _prompt(tok, template), SAMPLING, 0)])[0]
    assert res.termination == "error" and "injected failure" in res.error and res.generated_token_ids == []


def test_intervention_seam_sees_row_layout_and_hooks_run(model4, tok, template):
    seen, calls = {}, []

    @contextmanager
    def probe(model, layout):
        seen["layout"] = layout
        handle = decoder_layers(model)[2].register_forward_hook(lambda mod, inp, out: calls.append(1))
        try:
            yield
        finally:
            handle.remove()

    reqs = [GenerationRequest("long", _prompt(tok, template, "A much longer question about numbers?"), SAMPLING, 0),
            GenerationRequest("short", _prompt(tok, template, "Hi?"), SAMPLING, 0)]
    HFTransformersBackend(model4, tok, precision="fp32", batch_size=2, intervention=probe).generate(reqs)
    lay = seen["layout"]
    assert lay.request_ids == ("long", "short") and lay.pad_offsets[0] == 0 and lay.pad_offsets[1] > 0
    assert lay.generated_position(1, 0) == lay.padded_prompt_length and len(calls) >= 1
    assert not decoder_layers(model4)[2]._forward_hooks  # removed afterwards


def test_saved_tokens_replay_exactly(registry, tok, template):
    """Teacher-forced replay of the stored sequence reproduces greedy generation token by token (32 layers)."""
    m = build_tiny_model(registry.model("tiny_llama_32l"), tok)
    greedy = SamplingParams(temperature=0.0, top_p=1.0, top_k=0, max_new_tokens=10)
    p = _prompt(tok, template)
    res = HFTransformersBackend(m, tok, precision="fp32").generate([GenerationRequest("r", p, greedy, 0)])[0]
    full = list(p) + res.generated_token_ids
    with torch.no_grad():
        out = m(torch.tensor([full]), output_hidden_states=True)
    predicted = out.logits[0, len(p) - 1:len(full) - 1].argmax(-1).tolist()
    assert predicted == res.generated_token_ids
    assert len(out.hidden_states) == 33 and out.hidden_states[32].shape[1] == len(full)


# -- vLLM contract (stub of the v0.33.0 API; real execution needs Linux + CUDA) -------------------------------------


def _vllm_stub(outputs_for, engine_tokenizer=None):
    calls = {}
    engine_tokenizer = engine_tokenizer if engine_tokenizer is not None else tiny_tokenizer()

    class SamplingParamsStub:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class LLMStub:
        def __init__(self, **kw):
            calls["engine"] = kw

        def get_tokenizer(self):
            return engine_tokenizer

        def generate(self, prompts, params, use_tqdm=True):
            calls["prompts"], calls["params"] = prompts, params
            return [outputs_for(p, s) for p, s in zip(prompts, params)]

    mod = types.SimpleNamespace(LLM=LLMStub, SamplingParams=SamplingParamsStub, __version__="0.33.0-stub",
                                inputs=types.SimpleNamespace(TokensPrompt=lambda **kw: dict(kw)))
    return mod, calls


def _out(prompt_ids, ids, finish, stop=None, text="t"):
    return types.SimpleNamespace(prompt_token_ids=prompt_ids, outputs=[
        types.SimpleNamespace(token_ids=ids, text=text, finish_reason=finish, stop_reason=stop)])


def test_vllm_backend_contract():
    scripted = iter([("stop", None, [5, 6, 258]), ("length", None, [7] * 12), ("stop", 99, [8, 99])])

    def outputs_for(prompt, params):
        finish, stop, ids = next(scripted)
        return _out(prompt["prompt_token_ids"], ids, finish, stop)

    mod, calls = _vllm_stub(outputs_for)
    be = VLLMBackend(model="deepseek-ai/DeepSeek-R1-Distill-Llama-8B", revision="6a" * 20, tokenizer_revision="6a" * 20,
                     max_model_len=36864, vllm_module=mod, reference_tokenizer=tiny_tokenizer())
    reqs = [GenerationRequest(f"r{i}", (1, 2, 3 + i), SAMPLING, 1000 + i) for i in range(3)]
    res = be.generate(reqs)
    assert calls["engine"]["revision"] == "6a" * 20 and calls["engine"]["max_model_len"] == 36864
    assert [p["prompt_token_ids"] for p in calls["prompts"]] == [[1, 2, 3], [1, 2, 4], [1, 2, 5]]
    assert [s.seed for s in calls["params"]] == [1000, 1001, 1002]
    s0 = calls["params"][0]
    assert (s0.temperature, s0.top_p, s0.top_k, s0.max_tokens, s0.skip_special_tokens, s0.n) == \
        (0.6, 0.95, 0, 12, False, 1)
    assert [r.termination for r in res] == ["eos", "max_new_tokens", "stop_sequence"]
    assert res[0].generated_token_ids == [5, 6, 258] and res[0].seed_scope == "request"


def test_vllm_prompt_mismatch_is_an_error_and_interventions_are_refused():
    mod, _ = _vllm_stub(lambda p, s: _out([9, 9], [1], "stop"))
    be = VLLMBackend(model="m", revision="a" * 40, tokenizer_revision="a" * 40, max_model_len=64, vllm_module=mod,
                     reference_tokenizer=tiny_tokenizer())
    assert be.generate([GenerationRequest("x", (1, 2), SAMPLING, 0)])[0].termination == "error"
    with pytest.raises(SafetyGateError, match="not supported on the vLLM backend"):
        VLLMBackend(model="m", revision="a" * 40, tokenizer_revision="a" * 40, max_model_len=64, vllm_module=mod,
                    intervention=lambda m, l: None)


# -- fixtures -------------------------------------------------------------------------------------------------------


def test_reasoning_fixtures_cover_every_category_and_validate(tok):
    assert {f.category for f in FIXTURES} == {
        "directly_correct", "incorrect_without_correction", "recognized_error_without_attempt",
        "successful_local_correction", "unsuccessful_correction_attempt", "correction_then_different_error",
        "correct_to_incorrect_revision", "multiple_correction_events", "reconsideration_without_error",
        "correction_without_reconsideration_vocabulary", "truncated_reasoning"}
    for f in FIXTURES:
        events = with_token_spans(f, tok)
        ids = tok.encode(f.text, add_special_tokens=False)
        for ev in events:
            CorrectionEvent.model_validate(ev)
            for role in ("error", "recognition", "correction_attempt", "correction_success", "revised_from"):
                if role in ev:
                    span = ev[role]
                    assert f.text[span["char_start"]:span["char_end"]] == span["text"]
                    assert span["text"] in tok.decode(ids[span["token_start"]:span["token_end"]])
        assert f.expected["synthetic"] is True and f.expected["n_events"] == len(events)
        cls = f.expected["trace_class"]
        if cls != "uncertain":  # definite classes must satisfy the annotation contract's own rules
            AnnotationRecord.model_validate(b.annotation_dict(
                trace_class=cls, events=[{k: v for k, v in e.items()} for e in f.events],
                final_answer={"correct": f.expected["final_answer_correct"], "method": "mock"}))
    assert BY_ID["reconsideration_no_error"].events == [] and BY_ID["reconsideration_no_error"].reconsideration_spans
    assert BY_ID["silent_correction"].reconsideration_spans == []
    assert len(BY_ID["truncated"].text.encode()) > FIXTURE_MAX_NEW_TOKENS >= max(
        len(f.text.encode()) + 1 for f in FIXTURES if f.fixture_id != "truncated")
    assert fixture_metadata(FIXTURES[0], tok)["synthetic"] is True


# -- collection -----------------------------------------------------------------------------------------------------


def _spec(tok, template, *, backend="hf_transformers", samples=2, namespace="test", synthetic=True, **over):
    data = dict(mode="test", namespace=namespace, synthetic=synthetic, experiment_key="unassigned_fixtures",
                dataset_id=None, source="fixtures:v1", source_digest="v1", model_id="tiny_llama_4l",
                model_revision=None, tokenizer_revision=None, template_id="tiny_test_v1",
                template_sha256=template_sha256("tiny_test_v1", template, tok.chat_template), sampling=SAMPLING,
                samples_per_question=samples, base_seed=0, backend=backend, precision="fp32", max_prompt_tokens=256,
                max_context_tokens=512)
    data.update(over)
    return CollectionSpec(**data)


def _collect(registry, tok, template, backend, root, spec=None, **kw):
    kw.setdefault("budget", Budget())
    kw.setdefault("items", items_from_fixtures(FIXTURES[:4]))
    return collect(registry=registry, spec=spec or _spec(tok, template), backend=backend, tokenizer=tok,
                   template=template, artifact_root=root, max_questions=kw.pop("max_questions", None),
                   batch_size=kw.pop("batch_size", 2), shard_size=kw.pop("shard_size", 3), max_attempts=3, **kw)


def _ids(run_dir):
    return {t.trace_id: t.generated_token_ids for t in iter_traces(run_dir)}


def test_traces_preserve_everything_and_ids_are_stable(registry, model4, tok, template, tmp_path):
    be = HFTransformersBackend(model4, tok, precision="fp32")
    r = _collect(registry, tok, template, be, tmp_path / "a")
    traces = list(iter_traces(r.run_dir))
    assert r.completed == 8 and len({t.trace_id for t in traces}) == 8
    t = traces[0]
    assert list(t.prompt_token_ids) == list(_prompt(tok, template, BY_ID[t.synthetic_fixture_id].question))
    assert t.prompt_text.endswith(GENERATION_SUFFIX) and t.effective_seed == t.seed and t.seed.bit_length() <= 63
    assert (t.model_id, t.backend, t.precision, t.device, t.provenance.synthetic) == \
        ("tiny_llama_4l", "hf_transformers", "fp32", "cpu", True)
    assert t.library_versions["torch"].startswith("2.14") and t.prompt_template_sha256
    assert t.generated_text == tok.decode(t.generated_token_ids, skip_special_tokens=False)
    assert {(x.problem_id, x.sample_index) for x in traces} == {(i.problem_id, k) for i in
                                                                 items_from_fixtures(FIXTURES[:4]) for k in range(2)}
    again = _collect(registry, tok, template, be, tmp_path / "b")
    assert _ids(again.run_dir) == _ids(r.run_dir)  # stable trace ids and identical tokens across runs


def test_interrupted_runs_resume_without_duplicates(registry, model4, tok, template, tmp_path):
    be = HFTransformersBackend(model4, tok, precision="fp32")
    ref = _collect(registry, tok, template, be, tmp_path / "ref")
    with pytest.raises(RuntimeError, match="simulated crash"):
        _collect(registry, tok, template, be, tmp_path / "run", batch_size=2, shard_size=4, crash_after_batches=3)
    with pytest.raises(ConfigError, match="--resume"):
        _collect(registry, tok, template, be, tmp_path / "run")
    run_dir = next((tmp_path / "run").glob("*/*/generation/*"))
    assert not (run_dir / "run.lock").exists()  # an exception releases the lock
    (run_dir / "run.lock").write_text("{}", encoding="utf-8")  # a killed process leaves it behind
    with pytest.raises(ConfigError, match="run.lock"):  # never two writers
        _collect(registry, tok, template, be, tmp_path / "run", resume=True)
    r = _collect(registry, tok, template, be, tmp_path / "run", resume=True, break_lock=True)
    traces = list(iter_traces(r.run_dir))
    assert r.completed == 8 and len(traces) == 8 and _ids(r.run_dir) == _ids(ref.run_dir)
    assert _collect(registry, tok, template, be, tmp_path / "run", resume=True).new_traces == 0


def test_budget_stop_and_pool_expansion(registry, model4, tok, template, tmp_path):
    be = HFTransformersBackend(model4, tok, precision="fp32")
    first = _collect(registry, tok, template, be, tmp_path, budget=Budget(max_traces=3), max_questions=2)
    assert first.stop_reason == "max_traces 3 reached" and first.completed == 3
    more = _collect(registry, tok, template, be, tmp_path, resume=True, max_questions=4)  # expand the pool
    assert more.run_dir == first.run_dir and more.completed == 8 and more.new_traces == 5


def test_corrupt_orphan_and_stale_outputs_are_recovered(registry, model4, tok, template, tmp_path):
    be = HFTransformersBackend(model4, tok, precision="fp32")
    r = _collect(registry, tok, template, be, tmp_path, shard_size=2)
    state = json.loads((r.run_dir / "run.json").read_text())
    corrupt = r.run_dir / state["shards"][0]["relpath"]
    corrupt.write_text(corrupt.read_text(encoding="utf-8") + "{broken\n", encoding="utf-8")
    orphan = state["shards"].pop()  # crash between shard write and registration
    import sqlite3

    conn = sqlite3.connect(str(r.run_dir / "index.sqlite"))
    conn.execute("DELETE FROM attempts WHERE shard = ?", (orphan["relpath"],))
    conn.commit()
    conn.close()
    atomic_write_json(r.run_dir / "run.json", state)
    (r.run_dir / "traces" / ".part-99999.jsonl.abc.tmp").write_text("partial", encoding="utf-8")
    with pytest.raises(SafetyGateError, match="checksum mismatch"):
        list(iter_traces(r.run_dir))
    again = _collect(registry, tok, template, be, tmp_path, resume=True, shard_size=2)
    log = " ".join(again.recovery_log)
    assert "quarantined corrupt shard" in log and "adopted unregistered shard" in log and "temporary file" in log
    assert again.completed == 8 and len({t.trace_id for t in iter_traces(again.run_dir)}) == 8
    assert _ids(again.run_dir) == _ids(_collect(registry, tok, template, be, tmp_path / "clean").run_dir)
    assert len(run_status(again.run_dir)["quarantined"]) == 2


def test_failures_are_preserved_and_retried(registry, tok, template, tmp_path):
    flaky = ScriptedBackend(tok, {f.problem_id: f.text for f in FIXTURES[1:4]})  # first fixture has no script
    spec = _spec(tok, template, backend="scripted_fixture", samples=1,
                 sampling=SamplingParams(temperature=0.6, top_p=0.95, top_k=0, max_new_tokens=128))
    r = _collect(registry, tok, template, flaky, tmp_path, spec=spec)
    assert (r.completed, r.errors, r.remaining) == (3, 1, 1)
    failed = list(iter_traces(r.run_dir, include_failures=True))
    assert any(t.termination == "error" and "no script" in t.error for t in failed)
    for _ in range(3):
        r = _collect(registry, tok, template, flaky, tmp_path, spec=spec, resume=True)
    assert r.errors == 3 and r.new_traces == 0  # max_attempts reached: no endless retries, all attempts kept


def test_truncated_fixture_is_stored_as_truncated_not_labelled(registry, tok, template, tmp_path):
    spec = _spec(tok, template, backend="scripted_fixture", samples=1,
                 sampling=SamplingParams(temperature=0.6, top_p=0.95, top_k=0, max_new_tokens=FIXTURE_MAX_NEW_TOKENS))
    be = ScriptedBackend(tok, {f.problem_id: f.text for f in FIXTURES})
    r = _collect(registry, tok, template, be, tmp_path, spec=spec, items=items_from_fixtures(FIXTURES))
    by_fixture = {t.synthetic_fixture_id: t for t in iter_traces(r.run_dir)}
    trunc = by_fixture["truncated"]
    assert trunc.truncated and trunc.termination == "max_new_tokens" and trunc.generation_length == 128
    assert all(t.termination == "eos" for fid, t in by_fixture.items() if fid != "truncated")
    assert by_fixture["local_correction"].generated_text.startswith(BY_ID["local_correction"].text)
    assert all(t.backend == "scripted_fixture" and t.provenance.synthetic for t in by_fixture.values())


def test_context_and_prompt_budgets(registry, model4, tok, template, tmp_path):
    be = HFTransformersBackend(model4, tok, precision="fp32")
    with pytest.raises(SafetyGateError, match="exceeds the serving context"):
        _collect(registry, tok, template, be, tmp_path, spec=_spec(tok, template, max_context_tokens=200))
    r = _collect(registry, tok, template, be, tmp_path / "p", spec=_spec(tok, template, max_prompt_tokens=90))
    assert r.skipped > 0 and run_status(r.run_dir)["skipped_problems"] == r.skipped


def test_scientific_generation_refuses_scripted_or_synthetic(registry, tok, template, tmp_path):
    be = ScriptedBackend(tok, {})
    with pytest.raises(SafetyGateError, match="scripted fixtures or synthetic"):
        _collect(registry, tok, template, be, tmp_path,
                 spec=_spec(tok, template, backend="scripted_fixture", namespace="scientific", synthetic=False))


def _cleaned_dir(tmp_path, registry, *, release="final", clearance="cleared"):
    rev = registry.datasets["deepmath_103k"].source.revision
    recs = [b.make_problem(source_revision=rev, original_row_id=str(i), question=f"What is {i} + 1?",
                           duplicate_group_id=f"dg_{i:016x}", split="train", generation_clearance=clearance,
                           eligibility={"status": "accepted"}) for i in range(3)]
    d = tmp_path / "cleaned" / "deepmath_103k"
    write_jsonl(d / "shards" / "part-00000.jsonl", recs)
    (d / "exclusions.jsonl").write_text("", encoding="utf-8")
    shard = d / "shards" / "part-00000.jsonl"
    atomic_write_json(d / "manifest.json", {
        "dataset_id": "deepmath_103k", "run_id": "dedup-x", "release_id": "dedup-x-jabc", "release": release,
        "release_blockers": [] if release == "final" else ["fixture"], "records": 3, "splits": {"train": 3},
        "exclusions_sha256": sha256_file(d / "exclusions.jsonl"),
        "shards": [{"relpath": "shards/part-00000.jsonl", "sha256": sha256_file(shard), "records": 3}]})
    return d


def test_generation_requires_cleared_records_from_a_release(registry, tmp_path):
    infra = _cleaned_dir(tmp_path / "a", registry, release="infrastructure_test")
    with pytest.raises(SafetyGateError, match="infrastructure-test"):
        items_from_cleaned(infra, registry, allow_infrastructure_test=False)
    items = items_from_cleaned(infra, registry, allow_infrastructure_test=True)
    assert len(items) == 3 and items[0].dataset_split == "train" and items[0].duplicate_group_id.startswith("dg_")
    final = _cleaned_dir(tmp_path / "b", registry)
    assert len(items_from_cleaned(final, registry, allow_infrastructure_test=False)) == 3


def test_seeds_and_annotation_stopping_interface(registry):
    s = {derive_seed(0, f"slot_0{e}", "problem_x", k) for e in range(1, 8) for k in range(4)}
    assert len(s) == 28 and all(0 <= x < 2 ** 63 for x in s)
    # M2: per-experiment quotas (10,000/10,000) are retired (D-139); the pooled planning target is not a stopping
    # threshold, so no stopping target can be derived from the registry (annotation-aware stopping is M6, D-160).
    with pytest.raises(ConfigError, match="retired"):
        AnnotationQuotaStop.from_registry(registry)
    stop = AnnotationQuotaStop(positives_target=1, negatives_target=1)
    with pytest.raises(StageNotImplementedError, match="annotation"):
        stop.reason(Progress(0, 0, 0, 0, 0.0))


# -- CLI ------------------------------------------------------------------------------------------------------------


def _cli(capsys, *argv):
    capsys.readouterr()
    code = main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_cli_smoke_fixtures_status_inspect_plan(capsys, tmp_path):
    root = str(tmp_path / "art")
    code, out, _ = _cli(capsys, "generate", "smoke", "--artifact-root", root, "--model", "tiny_llama_32l")
    smoke = json.loads(out)
    assert code == 0 and smoke["layers"] == 32 and smoke["same_seed_reproduces"] and smoke["template_check_ok"]
    code, out, _ = _cli(capsys, "generate", "fixtures", "--artifact-root", root)
    fx = json.loads(out)
    assert code == 0 and fx["completed"] == 11 and Path(fx["metadata"]).is_file()
    code, out, _ = _cli(capsys, "generate", "run", "--artifact-root", root, "--samples-per-question", "2",
                        "--max-questions", "2", "--max-new-tokens", "8")
    assert code == 0 and json.loads(out)["completed"] == 4
    code, out, _ = _cli(capsys, "generate", "plan", "--artifact-root", root, "--samples-per-question", "2",
                        "--max-questions", "3", "--max-new-tokens", "8")
    plan = json.loads(out)
    assert code == 0 and plan["planned_traces"] == 6 and plan["existing_run"]["completed_traces"] == 4
    code, out, _ = _cli(capsys, "generate", "status", "--artifact-root", root)
    assert code == 0 and len(json.loads(out)["runs"]) == 2
    code, out, _ = _cli(capsys, "generate", "inspect", "--run", fx["run_dir"], "--limit", "2")
    assert code == 0 and json.loads(out)["traces"][0]["synthetic"] is True


def test_cli_safety_gates(capsys, tmp_path):
    root = str(tmp_path / "art")
    code, _, err = _cli(capsys, "generate", "run", "--artifact-root", root, "--model", "deepseek_r1_distill_llama_8b")
    assert code == 3 and "forbids research model weights" in err
    code, _, err = _cli(capsys, "generate", "run", "--artifact-root", root, "--mode", "pilot")
    # M3 migration (D-187): legacy per-dataset pilot/full generation is retired before any source is read
    # (previously: "needs a cleaned dataset"); it never falls back to fixtures either way.
    assert code == 3 and "legacy per-dataset pilot/full generation is retired" in err
    code, _, err = _cli(capsys, "generate", "run", "--artifact-root", root, "--mode", "pilot", "--model", "tiny_llama_4l")
    assert code == 3 and "requires real research models" in err
    code, _, err = _cli(capsys, "generate", "run", "--artifact-root", root, "--backend", "vllm")
    assert code == 3 and "without vLLM" in err
    code, _, err = _cli(capsys, "generate", "run", "--artifact-root", root, "--mode", "pilot",
                        "--model", "deepseek_r1_distill_llama_8b", "--backend", "scripted_fixture")
    assert code == 3 and "never uses scripted fixtures" in err
