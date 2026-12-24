"""M4 integrated offline collection with original activation capture (D-208 to D-218) on the random-weight tiny
model: independent generation acceptance (D1), conditional continuation (D2), partial preservation (D3), no
capture-related regeneration (D4), policy-relative completeness (D6) and missingness evidence (D7).

Faults are INJECTED where marked; the generation itself is actual tiny-model execution. Nothing here establishes
pretrained-model correctness, GPU safety, throughput or scientific eligibility.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
transformers = pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

import selfcorr.testing.generation_fixtures as gf
from selfcorr.activations.capture import CaptureConfig, validate_capture
from selfcorr.activations.missingness import capture_missingness_evidence, summarize
from selfcorr.config.registry import Registry
from selfcorr.contracts.capture import primary_sweep_status
from selfcorr.contracts.collection import generation_attempt_id
from selfcorr.contracts.common import RecordProvenance
from selfcorr.contracts.reasoning_trace import primary_corpus_blockers
from selfcorr.errors import SafetyGateError
from selfcorr.generation.assignments import build_assignments
from selfcorr.generation.engine import ENGINE, TransformersExecutor
from selfcorr.generation.models import build_tiny_model, load_research_model, tiny_tokenizer
from selfcorr.generation.natural import (AcceptanceError, NaturalCollectionStore, StoreIntegrityError,
                                         check_generation_acceptance, run_collection, verify_store)
from selfcorr.generation.readiness import require_generation_operation

PROV = RecordProvenance(**gf.PROV)
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 0, "max_new_tokens": 6}


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    return gf.fixture_pool(tmp_path_factory.mktemp("m4pool"))


@pytest.fixture(scope="module")
def tok():
    return tiny_tokenizer()


def _setup(pool, tok, root, *, protocol_id="m4", config=None, batch_size=2, n=None, policy=None, model=None):
    config = config or CaptureConfig(policy=policy or gf.capture_policy())
    proto = gf.test_protocol(pool, backend="hf_transformers", engine=ENGINE, sampling=SAMPLING,
                             protocol_id=protocol_id, capture_policy_id=config.policy.policy_id)
    env = gf.tiny_environment(pool, proto, tokenizer=tok, batch_size=batch_size, capture=config, model=model)
    store = gf.store_for(root, env)
    asg = build_assignments(pool, env.protocol, PROV)
    return env, store, asg[:n] if n else asg


def _no_tensor_files(store: NaturalCollectionStore):
    return not [p for p in store.root.rglob("*") if p.suffix in (".pt", ".bin", ".safetensors", ".npy", ".npz",
                                                                  ".zarr")]


# -- normal capture ----------------------------------------------------------------------------------------------------


def test_complete_capture_is_bound_to_trace_attempt_and_completion(pool, tok, tmp_path):
    env, store, asg = _setup(pool, tok, tmp_path / "a")
    rep = run_collection(store, env, asg)
    assert rep.accepted == len(asg) and not rep.deferred_capture and not rep.accepted_capture_incomplete
    v = verify_store(store, pool, render=env.render)
    assert {x["capture_status"] for x in v["accepted_captures"].values()} == {"complete"}
    ident = store.identity()
    assert ident["capture_plan_sha256"] == env.executor.capture_plan_sha256
    for a in asg:
        (att,) = store.history(a)
        comp, _ = store.read_completion(att.attempt_id)
        trace, _ = store.read_trace(att.attempt_id)
        m, _ = store.read_capture_manifest(comp["capture_manifest_id"])
        assert comp["version"] == 2 and comp["observation"] == "complete" and comp["capture_status"] == "complete"
        assert trace.schema_version == 2 and trace.activation_capture == "captured"
        assert trace.capture_manifest_ids == att.capture_manifest_ids == [m.capture_manifest_id]
        assert att.capture_plan_sha256 == m.capture_plan_sha256 == ident["capture_plan_sha256"]
        assert m.expected_positions.count == trace.processed_generated_tokens
        assert m.details["storage"] == "in_process_only"
        validate_capture(rep.captures[att.attempt_id], m)          # in-process vectors match the durable record
    assert _no_tensor_files(store)                                 # durable records are evidence, not tensors
    assert "captures" not in rep.to_dict()
    metrics = {(m.metric, m.subject_kind) for m in store.measurements()}
    assert ("activation_capture_overhead", "run") in metrics and ("storage_consumption", "run") in metrics


# -- D1/D2/D3: isolated capture failure -> accepted, incomplete capture preserved, never regenerated -------------------


def test_isolated_capture_failure_generation_is_accepted_and_never_regenerated(pool, tok, tmp_path):
    env, store, asg = _setup(pool, tok, tmp_path / "a", config=CaptureConfig(policy=gf.capture_policy(),
                                                                             max_vectors=50))
    rep = run_collection(store, env, asg)
    assert rep.accepted == len(asg) and not rep.failed_awaiting_policy and not rep.deferred_capture
    assert rep.accepted_capture_incomplete
    states = {}
    for a in asg:
        (att,) = store.history(a)
        comp, _ = store.read_completion(att.attempt_id)
        trace, _ = store.read_trace(att.attempt_id)
        m, _ = store.read_capture_manifest(comp["capture_manifest_id"])
        states[att.attempt_id] = (comp["observation"], m.capture_status, trace.activation_capture)
        if comp["observation"] == "isolated_failure":
            assert att.acceptance.status == "accepted" and m.capture_status in ("incomplete", "failed")
            assert all(f.classification == "isolated_capture_only" for f in m.observation_failures)
            assert trace.activation_capture in ("partially_captured", "capture_failed")
            assert trace.generated_text and trace.generated_token_ids               # intact reasoning text
            assert not primary_sweep_status(m, Registry.load().model("tiny_llama_4l"))["satisfies_primary_sweep"]
            assert any("original activation capture is" in b for b in primary_corpus_blockers(trace))
            if m.capture_status == "failed":
                assert m.captured_dtype is None and m.dtype_source == "not_observed"
    assert {s[1] for s in states.values()} >= {"complete", "incomplete", "failed"}
    again = run_collection(store, env, asg)                     # the questions' natural generations are consumed
    assert again.attempts_executed == 0 and again.accepted == len(asg)
    assert all(len(store.history(a)) == 1 for a in asg)


# -- D4: capture failure before completion -> failed_technical, no automatic retry --------------------------------


def test_unclassified_capture_failure_interrupts_and_is_never_retried(pool, tok, tmp_path):
    env, store, asg = _setup(pool, tok, tmp_path / "a", n=4)
    sink, calls = env.executor.capture_sink, {"n": 0}
    orig = sink.stage

    def stage(*args, **kw):                                     # INJECTED unclassified failure inside the hook
        calls["n"] += 1
        if calls["n"] == 9:
            raise RuntimeError("injected copy failure")
        return orig(*args, **kw)
    sink.stage = stage
    rep = run_collection(store, env, asg)
    failed = [a for a in asg if store.history(a)[0].status == "failed_technical"]
    assert len(failed) == 2 and rep.accepted == 2
    assert sorted(rep.failed_awaiting_policy) == sorted(a.assignment_id for a in failed)
    for a in failed:
        (att,) = store.history(a)
        e = att.execution.extra
        assert att.failure.reason_code == "capture_failure" and e["failure_origin"] == "observer_hook"
        assert not store.trace_path(att.attempt_id).exists()   # an interrupted generation is never a trace
        assert e["partial_generation"]["note"].startswith("interrupted")
        assert e["capture_evidence"]["failures"][0]["classification"] == "unclassified"
        assert att.capture_plan_sha256 == env.executor.capture_plan_sha256
    again = run_collection(store, env, asg)
    assert again.attempts_executed == 0 and sorted(again.failed_awaiting_policy) == sorted(
        a.assignment_id for a in failed)
    rows = capture_missingness_evidence(store)
    s = summarize(rows)
    assert s["attempts"] == 4 and s["capture_failure_attempts"] == 2 and s["accepted"] == 2
    frow = next(r for r in rows if r["status"] == "failed_technical")
    assert frow["capture_status"] is None and frow["expected_coordinates"] is None     # unknown, never zero
    assert frow["leakage_group_id"] and frow["research_role"] and frow["partial_generation"]


def test_unclassified_observation_failure_after_completion_is_preserved_not_accepted(pool, tok, tmp_path):
    env, store, asg = _setup(pool, tok, tmp_path / "a", n=2)
    orig_close = env.executor.capture_sink.close_session

    def close_session(sid):                                    # INJECTED cleanup failure (unclassified)
        orig_close(sid)
        raise RuntimeError("injected cleanup failure")
    env.executor.capture_sink.close_session = close_session
    rep = run_collection(store, env, asg)
    assert rep.accepted == 0 and len(rep.deferred_capture) == 2 and not rep.failed_awaiting_policy
    for a in asg:
        (att,) = store.history(a)
        comp, _ = store.read_completion(att.attempt_id)
        assert att.status == "completed" and att.acceptance.status == "not_decided"
        assert comp["observation"] == "failed" and comp["observation_failure_origin"] == "observer_close"
        with pytest.raises(AcceptanceError, match="not established"):
            check_generation_acceptance(store, a, att.attempt_id, pool=pool, render=env.render)
    env.executor.capture_sink.close_session = orig_close
    again = run_collection(store, env, asg)
    assert again.attempts_executed == 0 and len(again.deferred_capture) == 2 and again.accepted == 0


# -- equivalent acceptance at normal completion and recovery ---------------------------------------------------------


def test_recovery_accepts_an_isolated_failure_with_the_same_validator(pool, tok, tmp_path):
    cfg = CaptureConfig(policy=gf.capture_policy(), max_vectors=30)
    env, store, asg = _setup(pool, tok, tmp_path / "a", config=cfg, n=4)
    real = NaturalCollectionStore.publish_marker
    calls = {"n": 0}

    def die(self, marker):                                     # INJECTED crash between completion and acceptance
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt("simulated crash")
        return real(self, marker)
    NaturalCollectionStore.publish_marker = die
    try:
        with pytest.raises(KeyboardInterrupt):
            run_collection(store, env, asg)
    finally:
        NaturalCollectionStore.publish_marker = real
    rep = run_collection(store, env, asg)
    assert any("accepted after interruption" in r for r in rep.recovered)
    # the crash interrupted the second batch: its first attempt completed (completion evidence, no marker) and
    # is accepted by recovery; its second had no recorded outcome -> process_interrupted (start uncertain), a
    # non-capture technical failure that the protocol's retry policy re-executes (M3.1 behaviour, unchanged)
    assert rep.accepted == 4 and rep.attempts_executed == 1
    retried = [a for a in asg if len(store.history(a)) == 2]
    assert len(retried) == 1 and store.history(retried[0])[0].failure.reason_code == "process_interrupted"
    v = verify_store(store, pool, render=env.render)
    assert v["accepted"] == 4 and "isolated_failure" in {x["observation"] for x in v["accepted_captures"].values()}


# -- tampering and historical records ----------------------------------------------------------------------------------


@pytest.mark.parametrize("damage", ["manifest_bytes", "manifest_missing", "completion_status"])
def test_capture_evidence_tampering_is_rejected(damage, pool, tok, tmp_path):
    env, store, asg = _setup(pool, tok, tmp_path / "a", n=2)
    run_collection(store, env, asg)
    att = store.history(asg[0])[0]
    comp, _ = store.read_completion(att.attempt_id)
    mp = store.capture_path(comp["capture_manifest_id"])
    if damage == "manifest_bytes":
        data = json.loads(mp.read_text(encoding="utf-8"))
        data["details"]["missing_coordinates"] = 0
        data["details"]["note"] = "edited"
        mp.write_text(json.dumps(data), encoding="utf-8")
    elif damage == "manifest_missing":
        mp.unlink()
    else:
        cp = store.completion_path(att.attempt_id)
        rec = json.loads(cp.read_text(encoding="utf-8"))
        rec["capture_status"] = "incomplete"
        cp.write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(StoreIntegrityError):
        verify_store(store, pool, render=env.render)


def test_m31_unresolved_records_are_never_reinterpreted(pool, tok, tmp_path):
    """A version-1 completion with a failed observation stays unresolved; forging a v2 'isolated' record in place is
    an integrity failure, never an acceptance."""

    class _CloseFails:
        def before_forward(self, ctx): pass
        def after_forward(self, ctx): pass
        def close(self, summary): raise RuntimeError("injected")

    proto = gf.test_protocol(pool, backend="hf_transformers", engine=ENGINE, sampling=SAMPLING, protocol_id="hist")
    env = gf.tiny_environment(pool, proto, tokenizer=tok, batch_size=1, observer_factory=_CloseFails)
    store = gf.store_for(tmp_path / "a", env)
    asg = build_assignments(pool, env.protocol, PROV)[:1]
    rep = run_collection(store, env, asg)
    (att,) = store.history(asg[0])
    comp, _ = store.read_completion(att.attempt_id)
    assert comp["version"] == 1 and comp["observation"] == "failed" and rep.deferred_capture
    with pytest.raises(AcceptanceError):
        check_generation_acceptance(store, asg[0], att.attempt_id, pool=pool)
    forged = {**comp, "version": 2, "observation": "isolated_failure", "capture_plan_sha256": None,
              "capture_manifest_id": None, "capture_manifest_sha256": None, "capture_status": None}
    store.completion_path(att.attempt_id).write_text(json.dumps(forged), encoding="utf-8")
    # M4.1: a v2 completion must bind the capture plan, so the forged record (plan None) is now refused earlier as
    # a malformed record; either way it is an integrity failure, never an acceptance
    with pytest.raises(StoreIntegrityError, match="malformed completion record|without acceptance or a deferral"):
        run_collection(store, env, asg)
    with pytest.raises((AcceptanceError, StoreIntegrityError)):     # refused when the record is read (M4.1)
        check_generation_acceptance(store, asg[0], att.attempt_id, pool=pool)
    assert store.read_marker(asg[0].protocol_id, asg[0].canonical_question_id) is None


# -- plan binding, capture-disabled M3 behaviour ------------------------------------------------------------------------


def test_capture_plan_is_fixed_before_execution(pool, tok, tmp_path):
    cfg = CaptureConfig(policy=gf.capture_policy())
    proto = gf.test_protocol(pool, backend="hf_transformers", engine=ENGINE, sampling=SAMPLING, protocol_id="plan",
                             capture_policy_id="another-policy")
    env = gf.tiny_environment(pool, proto, tokenizer=tok, capture=cfg)
    store = gf.store_for(tmp_path / "a", env)
    with pytest.raises(SafetyGateError, match="capture policy"):
        run_collection(store, env, build_assignments(pool, env.protocol, PROV)[:1])
    assert not (store.root / "attempts").exists()
    env2, store2, asg = _setup(pool, tok, tmp_path / "b", n=1)
    run_collection(store2, env2, asg)
    # M4.1 C6 (updated): this test previously asserted that a different max_vectors leaves the execution identity
    # unchanged. Sink limits determine when capacity failures occur (the missingness mechanism), so they are now
    # bound to the identity while the plan digest stays policy-specific; see test_m4_1_collection_corrections.py.
    cfg2 = CaptureConfig(policy=gf.capture_policy(), max_vectors=7)
    env3 = gf.tiny_environment(pool, env2.protocol, tokenizer=tok, capture=cfg2, batch_size=2)
    assert env3.identity()["capture_plan_sha256"] == env2.identity()["capture_plan_sha256"]
    assert env3.identity() != env2.identity() and env3.identity()["capture_sink_max_vectors"] == 7
    pol_layers = gf.capture_policy(layers=[0, 1])
    env4 = gf.tiny_environment(pool, env2.protocol.model_copy(update={"generation_policy": env2.protocol
                                                                       .generation_policy.model_copy(update={
                                                                           "capture_policy_id": pol_layers.policy_id})}),
                               tokenizer=tok, capture=CaptureConfig(policy=pol_layers), batch_size=2)
    assert env4.identity()["capture_plan_sha256"] != env2.identity()["capture_plan_sha256"]


def test_capture_disabled_collection_keeps_m3_records(pool, tok, tmp_path):
    proto = gf.test_protocol(pool, backend="hf_transformers", engine=ENGINE, sampling=SAMPLING, protocol_id="m3")
    env = gf.tiny_environment(pool, proto, tokenizer=tok, batch_size=2)
    store = gf.store_for(tmp_path / "a", env)
    asg = build_assignments(pool, env.protocol, PROV)[:2]
    assert run_collection(store, env, asg).accepted == 2
    assert "capture_plan_sha256" not in store.identity()
    for a in asg:
        (att,) = store.history(a)
        comp, _ = store.read_completion(att.attempt_id)
        trace, _ = store.read_trace(att.attempt_id)
        assert comp["version"] == 1 and trace.activation_capture == "not_captured" and not att.capture_manifest_ids
        assert att.capture_plan_sha256 is None
    assert not (store.root / "captures").exists()


# -- safety -----------------------------------------------------------------------------------------------------------


def test_capture_entry_points_never_bypass_execution_authorization(tok, monkeypatch):
    spy = []
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        lambda *a, **k: spy.append(a) or (_ for _ in ()).throw(AssertionError("loaded")))
    cfg = CaptureConfig(policy=gf.capture_policy())
    rogue = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=264, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, pad_token_id=tok.pad_token_id))
    with pytest.raises(SafetyGateError):
        TransformersExecutor(rogue, tok, precision="fp32", model_id="x", model_revision=None, tokenizer_revision=None,
                             capture=cfg)
    fixture = build_tiny_model(Registry.load().model("tiny_llama_4l"), tok)
    fixture.config._name_or_path = "deepseek-ai/some-model"           # relabelled as pretrained
    with pytest.raises(SafetyGateError):
        TransformersExecutor(fixture, tok, precision="fp32", model_id="x", model_revision=None,
                             tokenizer_revision=None, capture=cfg)
    reg = Registry.load()
    with pytest.raises(SafetyGateError):
        load_research_model(reg.model("deepseek_r1_distill_llama_8b"), reg.profile("pilot"), device="cpu",
                            operation="original_activation_capture")
    with pytest.raises(SafetyGateError, match="original_activation_capture refused"):
        require_generation_operation("original_activation_capture", namespace="scientific", synthetic=False,
                                     release_kind="scientific", backend="hf_transformers", pretrained=True)
    assert spy == []


def test_fixture_captures_never_claim_a_scientific_corpus(pool, tok, tmp_path):
    env, store, asg = _setup(pool, tok, tmp_path / "a", n=1)
    run_collection(store, env, asg)
    att = store.history(asg[0])[0]
    trace, _ = store.read_trace(att.attempt_id)
    m, _ = store.read_capture_manifest(att.capture_manifest_ids[0])
    assert m.provenance.namespace == "test" and m.provenance.synthetic
    assert "not a scientific-namespace record" in primary_corpus_blockers(trace)
    assert generation_attempt_id(asg[0].assignment_id, 1) == att.attempt_id
