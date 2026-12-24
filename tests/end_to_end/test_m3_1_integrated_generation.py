"""Integrated corrected M3 fixture (M3.1 brief §27): validated synthetic release -> ValidatedMasterPool ->
protocol-bound assignments -> authoritative protocol storage -> bounded physical batches -> attempt lifecycle ->
scripted and tiny-model natural generation -> per-question RNG, row removal, exact accounting, standard/extended
views with live continuation and forward-time phase metadata -> integrity-bound completion -> unified acceptance ->
one accepted generation -> resume without duplication -> verified protocol history. Deliberately invalid variants are
rejected at the actual runtime boundaries.

Synthetic, CPU-only, random-weight: engineering evidence only, never evidence about the pinned subject model. No
activation is captured or stored.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.contracts.common import RecordProvenance
from selfcorr.contracts.collection import generation_attempt_id
from selfcorr.errors import SafetyGateError
from selfcorr.generation.assignments import build_assignments
from selfcorr.generation.engine import (ENGINE, DecodingSession, RecordingObserver, ScriptedExecutor,
                                        SequenceRequest)
from selfcorr.generation.models import tiny_tokenizer
from selfcorr.generation.natural import (AcceptanceError, CollectionAuthority, StoreIntegrityError,
                                         check_generation_acceptance, create_exclusive, run_collection,
                                         sha256_bytes, verify_store)
from selfcorr.generation.readiness import readiness_overview
from selfcorr.testing import generation_fixtures as gf

PROV = RecordProvenance(**gf.PROV)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("m31e2e")
    pool = gf.fixture_pool(root / "pool")                                  # 1-2: committed release -> pool
    return root, pool, tiny_tokenizer()


def test_integrated_corrected_generation(world):
    from selfcorr.config.registry import Registry
    from selfcorr.generation.models import build_tiny_model

    root, pool, tok = world
    assert pool.release_kind == "infrastructure_test"
    authority = CollectionAuthority(root / "authority", create=True)       # 4: authoritative protocol storage
    proto = gf.test_protocol(pool, backend="hf_transformers", engine=ENGINE, standard=8, extended=14,
                             protocol_id="m31-e2e", authority_id=authority.authority_id)
    asg = build_assignments(pool, proto, PROV)                              # 3: protocol-bound assignments
    model = build_tiny_model(Registry.load().model("tiny_llama_4l"), tok)  # 8: authorized tiny fixture
    observers = []

    def factory():
        observers.append(RecordingObserver())
        return observers[-1]

    env = gf.tiny_environment(pool, proto, model=model, tokenizer=tok, batch_size=3, observer_factory=factory)
    store = authority.protocol_store(proto.protocol_id)
    rep = run_collection(store, env, asg, run_id="run-a", max_new_attempts=4)      # 5-6: bounded batches
    assert rep.batches == [rep.batches[0], rep.batches[1]] and [len(b) for b in rep.batches] == [3, 1]
    rep2 = run_collection(store, env, asg, run_id="run-b")                          # 18: another invocation
    assert rep2.resumed and rep.accepted + rep2.attempts_executed == len(asg) == rep2.accepted
    traces = {t.binding.canonical_question_id: t for t in store.traces()}
    assert len(traces) == len(asg)
    for t in traces.values():
        n = t.generation_length
        assert t.processed_generated_tokens == n - 1 and t.terminal_token == "emitted_not_processed"   # 11
        assert t.activation_capture == "not_captured" and t.runtime_seconds is None
        if n > 8:                                                                   # 12-13: views
            assert [v.kind for v in t.views] == ["standard_boundary", "extended"]
            assert t.views[0].processed_after_boundary == 1
    # 9: per-question RNG - solo execution reproduces the batched tokens
    a0 = min(asg, key=lambda a: a.ordering.position)
    t0 = traces[a0.canonical_question_id]
    solo = DecodingSession(model, [SequenceRequest("solo", a0.assignment_id, tuple(t0.prompt_token_ids),
                                                   proto.generation_policy.sampling, 8, t0.seed)],
                           eos_token_ids=[tok.eos_token_id], pad_token_id=tok.pad_token_id)
    solo.run()
    assert solo.outcomes()[0].generated_token_ids == t0.generated_token_ids
    # 10, 14: row removal and forward-time phase metadata from the live observers
    for obs in observers:
        for c in obs.contexts:
            assert [r.batch_row for r in c.rows] == list(range(c.batch_size))
            for r in c.rows:
                if r.phase == "decode":
                    assert r.execution_phase == ("continuation" if r.generated_start >= 7 else "standard")
                    assert r.segment == ("standard" if r.generated_start < 8 else "extended")
        assert obs.aborted == [] and [s.status for s in obs.summaries] == ["completed"]
    # 15-17: integrity-bound completion, unified acceptance, one accepted generation per question
    for a in asg:
        att = generation_attempt_id(a.assignment_id, 1)
        marker = store.read_marker(a.protocol_id, a.canonical_question_id)
        ev = check_generation_acceptance(store, a, att, pool=pool, render=env.render, marker=marker)
        assert ev.completion["trace_sha256"] == marker["trace_sha256"]
    # 19: authoritative protocol history verified
    v = verify_store(store, pool, render=env.render)
    assert v["accepted"] == len(asg) and v["runs"] == ["run-a", "run-b"] and v["unresolved_or_deferred"] == []
    again = run_collection(store, env, asg, run_id="run-c")
    assert again.attempts_executed == 0
    ov = readiness_overview(implementation_version=None)
    assert not any(o["authorized_for_execution"] for o in ov["operations"].values() if o["scientific"])
    # 7: scripted natural generation through the same boundary
    sproto = gf.test_protocol(pool, protocol_id="m31-e2e-scripted", authority_id=authority.authority_id)
    sasg = build_assignments(pool, sproto, PROV)
    senv = gf.tiny_environment(pool, sproto, tokenizer=tok, executor=ScriptedExecutor(
        gf.scripted_scripts(pool, sproto, tok), eos_token_id=tok.eos_token_id, model_id="tiny_llama_4l",
        batch_size=2))
    assert run_collection(authority.protocol_store(sproto.protocol_id), senv, sasg).accepted == len(sasg)


def _digest_consistent(store, att, mutate):
    tp, cp = store.trace_path(att), store.completion_path(att)
    d = json.loads(tp.read_text(encoding="utf-8"))
    mutate(d)
    tp.unlink()
    create_exclusive(tp, d)
    c = json.loads(cp.read_text(encoding="utf-8"))
    c["trace_sha256"] = sha256_bytes(tp)
    cp.unlink()
    create_exclusive(cp, c)


def test_integrated_invalid_variants(world, tmp_path):
    from transformers import LlamaForCausalLM

    from selfcorr.config.registry import Registry
    from selfcorr.generation.models import build_tiny_model

    root, pool, tok = world
    authority = CollectionAuthority(tmp_path / "auth", create=True)
    proto = gf.test_protocol(pool, protocol_id="m31-bad", authority_id=authority.authority_id, retry_limit=2)
    asg = build_assignments(pool, proto, PROV)
    a0 = asg[0]
    first = generation_attempt_id(a0.assignment_id, 1)
    ex = ScriptedExecutor(gf.scripted_scripts(pool, proto, tok), eos_token_id=tok.eos_token_id,
                          model_id="tiny_llama_4l", failures={first: "out_of_memory"})
    env = gf.tiny_environment(pool, proto, executor=ex, tokenizer=tok)
    store = authority.protocol_store(proto.protocol_id)
    run_collection(store, env, asg[:3])
    a1, a2 = asg[1], asg[2]
    att1, att2 = (generation_attempt_id(x.assignment_id, 1) for x in (a1, a2))
    calls = len(ex.calls)
    # duplicate acceptance from another execution invocation (same history) or another storage root (refused)
    assert run_collection(store, env, asg[:3], run_id="again").attempts_executed == 0
    with pytest.raises(SafetyGateError, match="redirecting"):
        run_collection(CollectionAuthority(tmp_path / "other", create=True).protocol_store(proto.protocol_id), env,
                       asg[:3])
    assert len(ex.calls) == calls
    # unsupported direct session with an unauthorized model fixture
    unregistered = LlamaForCausalLM(build_tiny_model(Registry.load().model("tiny_llama_4l"), tok).config)
    with pytest.raises(SafetyGateError, match="only random-weight fixtures"):
        DecodingSession(unregistered, [SequenceRequest("x", "c", (1, 2), proto.generation_policy.sampling, 4, 1)],
                        eos_token_ids=[tok.eos_token_id], pad_token_id=tok.pad_token_id)
    # invalid attempt history / later attempt replacing an earlier compliant attempt (a0: attempt 1 failed, 2 ok)
    with pytest.raises(AcceptanceError, match="cannot be accepted|later attempt"):
        check_generation_acceptance(store, a0, first, pool=pool, render=env.render)
    # changed expected prompt and invalid standard/extended accounting (digest-consistent artifacts)
    _digest_consistent(store, att1, lambda d: d.__setitem__("prompt_token_ids", d["prompt_token_ids"][:-1] + [9]))
    with pytest.raises(AcceptanceError, match="expected prompt"):
        check_generation_acceptance(store, a1, att1, pool=pool, render=env.render)
    _digest_consistent(store, att2, lambda d: d["views"][0].__setitem__("generated_token_end", 1))
    with pytest.raises(AcceptanceError, match="views|unreadable"):
        check_generation_acceptance(store, a2, att2, pool=pool, render=env.render)
    # a corrupted artifact behind a committed marker: the run refuses and nothing is regenerated
    with pytest.raises(StoreIntegrityError, match="never silently regenerated"):
        run_collection(store, env, asg[:3])
    assert len(ex.calls) == calls
    # partial acceptance marker
    m = store.marker_path(a0.protocol_id, a0.canonical_question_id)
    good = m.read_bytes()
    m.write_bytes(good[:10])
    with pytest.raises(StoreIntegrityError, match="malformed acceptance marker"):
        store.state(a0)                      # the state used by recovery, resume and audit refuses it
    m.write_bytes(good)
    # an unbound trace (no completion evidence) is never a completed execution
    a3 = asg[3]
    store2 = CollectionAuthority(tmp_path / "auth2", create=True)
    p2 = proto.model_copy(update={"storage_authority_id": store2.authority_id})
    env2 = gf.tiny_environment(pool, p2, executor=ScriptedExecutor(
        gf.scripted_scripts(pool, proto, tok), eos_token_id=tok.eos_token_id, model_id="tiny_llama_4l"),
        tokenizer=tok)
    s2 = store2.protocol_store(proto.protocol_id)
    run_collection(s2, env2, [a3])
    att3 = generation_attempt_id(a3.assignment_id, 1)
    s2.marker_path(a3.protocol_id, a3.canonical_question_id).unlink()
    (s2.root / "attempts" / att3 / "3-completed.json").unlink()
    s2.completion_path(att3).unlink()
    rep = run_collection(s2, env2, [a3])
    assert rep.accepted == 0 and rep.unresolved and s2.trace_path(att3).exists()
    # an observer failure is never presented as a successful observation
    model = build_tiny_model(Registry.load().model("tiny_llama_4l"), tok)

    class AfterFails(RecordingObserver):
        def after_forward(self, context):
            raise RuntimeError("synthetic observer failure")

    obs = AfterFails()
    s = DecodingSession(model, [SequenceRequest("y", "c", (1, 2, 3), proto.generation_policy.sampling, 4, 2)],
                        eos_token_ids=[tok.eos_token_id], pad_token_id=tok.pad_token_id, observer=obs)
    try:
        s.run()
    except Exception as exc:  # noqa: BLE001
        s.fail(exc)
    s.close()
    (o,) = s.outcomes()
    assert o.observation == "failed" and o.failure_reason == "capture_failure" and obs.contexts == []
    assert obs.aborted and obs.aborted[0][1].model_completed is True
