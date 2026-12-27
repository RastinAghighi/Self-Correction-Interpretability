"""M3.1 corrective regression tests (C1-C8, shared timing attribution, D1-D5 enforcement).

Every test runs offline on the synthetic infrastructure-test pool with scripted fixtures or the random-weight tiny
Llama (CPU). Nothing here is evidence about the pinned subject model. No activation is captured or stored: observers
see metadata only, and failures are injected locally.
"""

from __future__ import annotations

import errno
import json
import shutil
from importlib.util import find_spec

import pytest

if find_spec("torch"):  # tests that use it ask for needs_torch or needs_models
    import torch

from selfcorr.contracts.collection import CollectionAssignment, collection_assignment_id, generation_attempt_id
from selfcorr.contracts.common import RecordProvenance, SamplingParams
from selfcorr.errors import ConfigError, SafetyGateError, SchemaError
from selfcorr.generation import models as gm
from selfcorr.generation import natural as nat
from selfcorr.generation.assignments import build_assignments
from selfcorr.generation.engine import (ENGINE, OFFLINE_WORKLOAD_LIMITS, DecodingSession, RecordingObserver,
                                        ScriptedExecutor, SequenceRequest, TransformersExecutor, expected_views)
from selfcorr.generation.natural import (AcceptanceError, CollectionAuthority, PublicationUnsupported,
                                         StoreIntegrityError, check_generation_acceptance, create_exclusive,
                                         run_collection, verify_store)
from selfcorr.generation.readiness import require_generation_operation

if find_spec("numpy"):  # reached through the dedup engine: tests that use these ask for needs_numpy
    from selfcorr.testing import generation_fixtures as gf

    PROV = RecordProvenance(**gf.PROV)

NO_EOS = [10 ** 6]                     # an id the tiny vocabulary never samples: generation runs to its cap


class Crash(BaseException):
    """Simulated process death (not an Exception: nothing in the pipeline may catch it as a recorded failure)."""


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    return gf.fixture_pool(tmp_path_factory.mktemp("m31pool"))


@pytest.fixture(scope="module")
def tok(needs_models):
    from selfcorr.generation.models import tiny_tokenizer

    return tiny_tokenizer()


def _tiny(tok, seed=None):
    from selfcorr.config.registry import Registry

    return gm.build_tiny_model(Registry.load().model("tiny_llama_4l"), tok, seed=seed)


@pytest.fixture(scope="module")
def tiny(tok):
    return _tiny(tok)


def _prompts(tok, n=3):
    from selfcorr.generation.prompts import load_generation_config, render_prompt

    t = load_generation_config()[0].prompt_templates["tiny_test_v1"]
    qs = ["What is 2 + 3?", "Compute 12 times 15 and explain the steps carefully, one by one.", "Hi?",
          "Add seven and nine."][:n]
    return [render_prompt(tok, t, q).token_ids for q in qs]


def _req(sid, prompt, cap, std, seed):
    return SequenceRequest(sid, "coll_x", tuple(prompt), SamplingParams(temperature=0.6, top_p=0.95, top_k=0,
                                                                        max_new_tokens=cap), std, seed)


def _scripted(pool, proto, tok, *, failures=None, batch_size=1, lengths=None):
    ex = ScriptedExecutor(gf.scripted_scripts(pool, proto, tok, lengths=lengths), eos_token_id=tok.eos_token_id,
                          model_id="tiny_llama_4l", failures=failures, batch_size=batch_size)
    return gf.tiny_environment(pool, proto, executor=ex, tokenizer=tok), ex


def _bound(root, pool, tok, *, protocol_id="m31", batch_size=1, retry_limit=2, failures=None, **kw):
    """Authority at ``root``; protocol bound to it; scripted env; store; assignments."""
    auth = CollectionAuthority(root, create=True)
    proto = gf.test_protocol(pool, protocol_id=protocol_id, retry_limit=retry_limit, authority_id=auth.authority_id,
                             **kw)
    env, ex = _scripted(pool, proto, tok, failures=failures, batch_size=batch_size)
    return auth, proto, env, ex, auth.protocol_store(protocol_id), build_assignments(pool, proto, PROV)


def _counting(model):
    calls = []
    h = model.register_forward_pre_hook(lambda m, a, k: calls.append(1), with_kwargs=True)
    return calls, h


# ============================================================================== C1 protocol-wide acceptance


def test_execution_runs_share_one_authoritative_protocol_history(pool, tok, tmp_path):
    auth, proto, env, ex, store, asg = _bound(tmp_path / "auth", pool, tok)
    r1 = run_collection(store, env, asg, run_id="r1", max_new_attempts=3)
    assert r1.attempts_executed == 3 and r1.accepted == 3 and not r1.resumed
    # a second invocation through a NEW authority/store object (another process) resumes the same history
    store2 = CollectionAuthority(tmp_path / "auth").protocol_store(proto.protocol_id)
    env2, ex2 = _scripted(pool, proto, tok)
    env2.protocol = env.protocol
    r2 = run_collection(store2, env2, asg, run_id="r2")
    assert r2.resumed and r2.attempts_executed == len(asg) - 3 and r2.accepted == len(asg)
    assert len(ex.calls) + len(ex2.calls) == len(asg)                       # no question executed twice
    assert sorted(set(ex.calls) & set(ex2.calls)) == []
    assert store2.runs() == ["r1", "r2"] and store2.root == store.root
    assert len(list((store.root / "accepted").glob("*.json"))) == len(asg)
    # a third run executes nothing; run ids are unique
    assert run_collection(store2, env2, asg, run_id="r3").attempts_executed == 0
    with pytest.raises(ConfigError, match="already exists"):
        run_collection(store2, env2, asg, run_id="r3")


def test_retry_history_persists_across_invocations(pool, tok, tmp_path):
    a0 = None
    auth = CollectionAuthority(tmp_path / "a", create=True)
    proto = gf.test_protocol(pool, protocol_id="retry", retry_limit=1, authority_id=auth.authority_id)
    asg = build_assignments(pool, proto, PROV)
    a0 = min(asg, key=lambda a: a.ordering.position)
    fails = {generation_attempt_id(a0.assignment_id, n): "runtime_exception" for n in (1, 2)}
    env, ex = _scripted(pool, proto, tok, failures=fails)
    store = auth.protocol_store("retry")
    rep = run_collection(store, env, asg, run_id="r1")
    assert rep.failed_awaiting_policy == [a0.assignment_id]
    env2, ex2 = _scripted(pool, proto, tok)                 # healthy executor, new invocation
    rep2 = run_collection(store, env2, asg, run_id="r2")
    assert ex2.calls == [] and rep2.failed_awaiting_policy == [a0.assignment_id]   # the limit is not reset
    assert [h.status for h in store.history(a0)] == ["failed_technical", "failed_technical"]


def test_later_round_or_role_cannot_reopen_an_accepted_question(pool, tok, tmp_path):
    auth, proto, env, ex, store, asg = _bound(tmp_path / "auth", pool, tok)
    run_collection(store, env, asg)
    a = next(x for x in asg if x.research_role == "training")
    data = {**a.to_dict(), "round": {"round_id": "round-1", "kind": "adaptive", "index": 1}}
    data["assignment_id"] = collection_assignment_id(a.protocol_id, a.canonical_question_id, a.role_manifest_id,
                                                     "round-1", research_role=a.research_role,
                                                     generation_policy=a.generation_policy,
                                                     covered_roles=a.covered_roles)
    later = CollectionAssignment.model_validate(data)
    calls = len(ex.calls)
    with pytest.raises(StoreIntegrityError, match="already has assignment"):
        run_collection(store, env, [later])
    assert len(ex.calls) == calls and not (store.root / "assignments" / f"{later.assignment_id}.json").exists()


def test_compatible_roles_share_one_generation(pool, tok, tmp_path):
    auth, proto, env, ex, store, asg = _bound(tmp_path / "auth", pool, tok)
    shared = [a for a in asg if len(a.covered_roles) > 1]
    assert shared and all(set(a.covered_roles) == {"natural_training_reservoir", "training"} for a in shared)
    run_collection(store, env, asg)
    for a in shared:
        assert ex.calls.count(generation_attempt_id(a.assignment_id, 1)) == 1
        assert [h.acceptance.status for h in store.history(a)] == ["accepted"]
    # a reservoir-role assignment for the same question in the same protocol is refused
    a = shared[0]
    data = {**a.to_dict(), "research_role": "natural_training_reservoir", "covered_roles": []}
    data["assignment_id"] = collection_assignment_id(a.protocol_id, a.canonical_question_id, a.role_manifest_id,
                                                     a.round.round_id, research_role="natural_training_reservoir",
                                                     generation_policy=a.generation_policy)
    dup = CollectionAssignment.model_validate(data)
    with pytest.raises((StoreIntegrityError, SchemaError)):
        run_collection(store, env, [dup])


def test_storage_root_redirection_and_unbound_protocols_are_refused(pool, tok, tmp_path):
    auth, proto, env, ex, store, asg = _bound(tmp_path / "A", pool, tok)
    run_collection(store, env, asg[:1])
    other = CollectionAuthority(tmp_path / "B", create=True)
    with pytest.raises(SafetyGateError, match="redirecting a protocol's history"):
        run_collection(other.protocol_store(proto.protocol_id), env, asg)
    assert not (other.root / "protocols").exists()
    # copying only the authority identity file is not an authority with history: still no silent reset of a
    # protocol that is bound elsewhere (different id)
    assert other.authority_id != auth.authority_id
    unbound = gf.test_protocol(pool, protocol_id="unbound")
    env_u, ex_u = _scripted(pool, unbound, tok)
    with pytest.raises(SafetyGateError, match="not bound to an authoritative"):
        run_collection(auth.protocol_store("unbound"), env_u, build_assignments(pool, unbound, PROV))
    assert ex_u.calls == [] and ex.calls == [generation_attempt_id(asg[0].assignment_id, 1)]


def test_single_writer_per_protocol_history(pool, tok, tmp_path):
    auth, proto, env, ex, store, asg = _bound(tmp_path / "auth", pool, tok)
    store.acquire()                                          # another process holds the protocol history
    try:
        with pytest.raises(ConfigError, match="protocol.lock exists"):
            run_collection(CollectionAuthority(tmp_path / "auth").protocol_store(proto.protocol_id), env, asg)
        assert ex.calls == []
    finally:
        store.release()
    assert run_collection(store, env, asg).accepted == len(asg)


def test_independent_protocols_remain_distinguishable(pool, tok, tmp_path):
    auth = CollectionAuthority(tmp_path / "auth", create=True)
    reps = {}
    for pid in ("p-one", "p-two"):
        proto = gf.test_protocol(pool, protocol_id=pid, authority_id=auth.authority_id)
        env, _ = _scripted(pool, proto, tok)
        st = auth.protocol_store(pid)
        reps[pid] = (run_collection(st, env, build_assignments(pool, proto, PROV)), st)
    (r1, s1), (r2, s2) = reps["p-one"], reps["p-two"]
    assert s1.root != s2.root and r1.accepted == r2.accepted > 0
    assert verify_store(s1, pool)["protocol_id"] == "p-one" and verify_store(s2, pool)["protocol_id"] == "p-two"


# ============================================================================== C2 controlled execution


def test_authorized_fixture_and_scripted_execution_remain_available(tiny, tok):
    s = DecodingSession(tiny, [_req("a", _prompts(tok, 1)[0], 6, 6, 1)], eos_token_ids=NO_EOS,
                        pad_token_id=tok.pad_token_id)
    s.run()
    assert s.outcomes()[0].emitted_generated_tokens == 6 and s.outcomes()[0].observation == "not_observed"
    ex = ScriptedExecutor({(1, 2): [5, tok.eos_token_id]}, eos_token_id=tok.eos_token_id, model_id="tiny_llama_4l")
    ex.authorize()


def test_unregistered_or_relabelled_models_are_refused_before_any_forward(tiny, tok):
    from transformers import LlamaForCausalLM

    clone = LlamaForCausalLM(tiny.config).eval()          # same architecture, NOT from the controlled builder
    clone.config._name_or_path = ""                         # cleared metadata establishes nothing
    calls, h = _counting(clone)
    try:
        with pytest.raises(SafetyGateError, match="only random-weight fixtures constructed by build_tiny_model"):
            DecodingSession(clone, [_req("a", _prompts(tok, 1)[0], 4, 4, 1)], eos_token_ids=NO_EOS,
                            pad_token_id=tok.pad_token_id)
        with pytest.raises(SafetyGateError):
            TransformersExecutor(clone, tok, precision="fp32", model_id="tiny_llama_4l", model_revision=None,
                                 tokenizer_revision=None)
    finally:
        h.remove()
    assert calls == []
    # a registered fixture labelled as pretrained is refused by the session itself (not only the executor)
    tiny.config._name_or_path = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
    calls, h = _counting(tiny)
    try:
        with pytest.raises(SafetyGateError, match="pretrained name or path"):
            DecodingSession(tiny, [_req("a", _prompts(tok, 1)[0], 4, 4, 1)], eos_token_ids=NO_EOS,
                            pad_token_id=tok.pad_token_id)
    finally:
        tiny.config._name_or_path = ""
        h.remove()
    assert calls == []


def test_changed_weights_device_and_oversized_fixtures_are_refused(tok, monkeypatch):
    m = _tiny(tok)
    other = _tiny(tok, seed=99)
    m.load_state_dict(other.state_dict())                   # other weights loaded into a registered fixture
    with pytest.raises(SafetyGateError, match="fingerprint"):
        gm.authorize_offline_model(m)
    m2 = _tiny(tok)
    m2.to("meta")                                            # stands in for any non-CPU device
    with pytest.raises(SafetyGateError, match="not an allowed offline device"):
        gm.authorize_offline_model(m2)
    m3 = _tiny(tok)
    monkeypatch.setitem(gm.OFFLINE_FIXTURE_LIMITS, "max_parameters", 1000)
    with pytest.raises(SafetyGateError, match="exceed the offline fixture bounds"):
        gm.authorize_offline_model(m3)
    with pytest.raises(ConfigError, match="exceed the offline fixture bound"):
        _tiny(tok)


def test_workload_bounds_and_scientific_relabelling_are_refused(tiny, tok, pool, tmp_path):
    calls, h = _counting(tiny)
    try:
        big = OFFLINE_WORKLOAD_LIMITS["max_batch_rows"] + 1
        with pytest.raises(SafetyGateError, match="technical bounds"):
            DecodingSession(tiny, [_req(f"s{i}", [1, 2], 4, 4, i) for i in range(big)], eos_token_ids=NO_EOS,
                            pad_token_id=tok.pad_token_id)
        for op in ("offline_tiny_model_generation", "offline_scripted_generation"):
            with pytest.raises(SafetyGateError):
                require_generation_operation(op, namespace="scientific", synthetic=False, release_kind="scientific",
                                             backend="hf_transformers")
        proto = gf.test_protocol(pool, backend="hf_transformers", engine=ENGINE, protocol_id="sci")
        env = gf.tiny_environment(pool, proto, model=tiny, tokenizer=tok)
        from selfcorr.testing import target_builders as tb

        env.provenance = RecordProvenance(**tb.scientific_provenance())
        st = gf.store_for(tmp_path / "sci", env)
        with pytest.raises(SafetyGateError):
            run_collection(st, env, build_assignments(pool, proto, PROV))
        assert not st.root.exists()
    finally:
        h.remove()
    assert calls == []


def test_live_continuation_stays_inside_the_authorized_session(tok):
    m = _tiny(tok)
    s = DecodingSession(m, [_req("a", _prompts(tok, 1)[0], 8, 4, 3)], eos_token_ids=NO_EOS,
                        pad_token_id=tok.pad_token_id)
    s.run(until=4)
    saved = {k: v.clone() for k, v in m.state_dict().items()}
    with torch.no_grad():
        next(m.parameters()).add_(1.0)                       # weights changed between boundary and continuation
    with pytest.raises(SafetyGateError, match="fingerprint"):
        s.run()
    m.load_state_dict(saved)
    s.run()                                                  # restored: the same live execution continues
    assert s.outcomes()[0].emitted_generated_tokens == 8
    s.close()
    with pytest.raises(SafetyGateError, match="cannot run or continue"):
        s.run()


# ============================================================================== C3 lifecycle and bounded batches


def test_only_the_dispatched_physical_batch_is_recorded(pool, tok, tmp_path):
    auth, proto, env, ex, store, asg = _bound(tmp_path / "auth", pool, tok, batch_size=3)
    assert len(asg) > 3
    rendered = []
    real_render = env.render
    env.render = lambda text: (rendered.append(text), real_render(text))[1]

    def crash(requests):
        assert len(requests) <= 3 and len(rendered) == len(requests)       # only this batch was prepared
        raise Crash()

    ex.execute = crash
    with pytest.raises(Crash):
        run_collection(store, env, asg)
    order = sorted(asg, key=lambda a: a.ordering.position)
    recorded = [a for a in order if store.history(a)]
    assert recorded == order[:3]                                          # predetermined order, one batch only
    for a in recorded:
        att = generation_attempt_id(a.assignment_id, 1)
        assert {r.status for r in store.attempt_records(att)} == {"planned", "running"}
    # resume: the dispatched batch is interrupted (start uncertain); later assignments consume no retry
    env2, ex2 = _scripted(pool, env.protocol, tok, batch_size=3)
    env2.protocol = env.protocol
    rep = run_collection(store, env2, asg)
    assert rep.accepted == len(asg)
    for a in order:
        hist = store.history(a)
        if a in recorded:
            assert hist[0].failure.reason_code == "process_interrupted"
            assert hist[0].execution.extra["execution_start"] == "uncertain"
            assert [h.status for h in hist] == ["failed_technical", "completed"]
        else:
            assert [h.status for h in hist] == ["completed"] and hist[0].attempt_number == 1
    assert all(len(b) <= 3 for b in ex2.batches)
    dispatched = [s for b in ex2.batches for s in b]
    pos = {generation_attempt_id(a.assignment_id, n): a.ordering.position for a in asg for n in (1, 2)}
    assert [pos[s] for s in dispatched] == sorted(pos[s] for s in dispatched)   # predetermined order kept


def test_crash_after_planning_reuses_the_unstarted_attempt(pool, tok, tmp_path):
    auth, proto, env, ex, store, asg = _bound(tmp_path / "auth", pool, tok, batch_size=2)
    real = store.put_attempt

    def die_on_running(att):
        if att.status == "running":
            raise Crash()
        real(att)

    store.put_attempt = die_on_running
    with pytest.raises(Crash):
        run_collection(store, env, asg)
    store.put_attempt = real
    planned = [a for a in asg if store.history(a)]
    assert planned and all(store.history(a)[0].status == "planned" for a in planned) and ex.calls == []
    rep = run_collection(store, env, asg)
    assert rep.accepted == len(asg) and any("known not started" in r for r in rep.recovered)
    for a in planned:                                      # same attempt 1, no failure, no retry consumed
        assert [h.status for h in store.history(a)] == ["completed"]


def test_crash_immediately_before_the_first_forward_is_uncertain(pool, tok, tmp_path):
    m = _tiny(tok)
    proto = gf.test_protocol(pool, backend="hf_transformers", engine=ENGINE, protocol_id="tiny-crash", retry_limit=2)
    env = gf.tiny_environment(pool, proto, model=m, tokenizer=tok, batch_size=2)
    store = gf.store_for(tmp_path / "auth", env)
    asg = build_assignments(pool, proto, PROV)[:3]

    def boom(module, args, kwargs):
        raise Crash()

    h = m.register_forward_pre_hook(boom, with_kwargs=True)
    try:
        with pytest.raises(Crash):
            run_collection(store, env, asg)
    finally:
        h.remove()
    rep = run_collection(store, env, asg)
    assert rep.accepted == 3 and len(rep.recovered) == 2
    hists = [store.history(a) for a in asg]
    interrupted = [h for h in hists if len(h) == 2]
    assert len(interrupted) == 2
    for h in interrupted:
        assert h[0].failure.reason_code == "process_interrupted" and \
            h[0].execution.extra["execution_start"] == "uncertain"
    verify_store(store, pool, render=env.render)


def test_a_failed_later_batch_keeps_earlier_completed_work(pool, tok, tmp_path):
    auth, proto, env, ex, store, asg = _bound(tmp_path / "auth", pool, tok, batch_size=2, retry_limit=1)
    real, n = ex.execute, []

    def second_batch_fails(requests):
        n.append(1)
        if len(n) == 2:
            raise RuntimeError("synthetic batch failure")
        return real(requests)

    ex.execute = second_batch_fails
    rep = run_collection(store, env, asg)
    assert rep.accepted == len(asg)
    order = sorted(asg, key=lambda a: a.ordering.position)
    for a in order[:2]:
        done = store.history(a)[-1]
        assert done.acceptance.status == "accepted" and done.execution.extra["batch_id"].startswith("xbatch_")
    for a in order[2:4]:
        hist = store.history(a)
        assert [h.status for h in hist] == ["failed_technical", "completed"]
        assert hist[0].failure.reason_code == "runtime_exception"
    for a in order[4:]:
        assert [h.status for h in store.history(a)] == ["completed"]


# ============================================================================== C4 unified acceptance validation


def _accepted_store(root, pool, tok, **kw):
    auth, proto, env, ex, store, asg = _bound(root, pool, tok, **kw)
    run_collection(store, env, asg[:2])
    return store, env, ex, asg[0], generation_attempt_id(asg[0].assignment_id, 1)


def _consistent_tamper(store, att, mutate):
    """Change the trace AND re-point its completion digest (a digest-consistent but wrong artifact); remove the
    marker and the completed record so the attempt is pending acceptance again."""
    tp = store.trace_path(att)
    data = json.loads(tp.read_text(encoding="utf-8"))
    mutate(data)
    tp.unlink()
    create_exclusive(tp, data)
    cp = store.completion_path(att)
    comp = json.loads(cp.read_text(encoding="utf-8"))
    comp["trace_sha256"] = nat.sha256_bytes(tp)
    cp.unlink()
    create_exclusive(cp, comp)
    rec = store.latest_attempt(att)
    store.marker_path(store.protocol_id, rec.canonical_question_id).unlink(missing_ok=True)
    (store.root / "attempts" / att / "3-completed.json").unlink(missing_ok=True)


def _bind(field, value):
    return lambda d: d["binding"].__setitem__(field, value)


def _set(field, value):
    return lambda d: d.__setitem__(field, value)


TAMPERS = {
    "release": (_bind("dedup_release_id", "drel_" + "1" * 24), "binding differs"),
    "role_manifest": (_bind("role_manifest_id", "rolemf_" + "1" * 24), "binding differs"),
    "canonical_question": (_bind("canonical_question_id", "cq_" + "1" * 24), "binding differs"),
    "assignment": (_bind("collection_assignment_id", "coll_" + "1" * 24), "binding differs"),
    "attempt": (_bind("attempt_id", "att_" + "1" * 24), "trace unreadable"),
    "model_revision": (_set("model_revision", "a" * 40), "model/tokenizer identity"),
    "tokenizer_revision": (_set("tokenizer_revision", "b" * 40), "model/tokenizer identity"),
    "prompt_tokens": (lambda d: d.__setitem__("prompt_token_ids", d["prompt_token_ids"][:-1] + [7]),
                      "expected prompt"),
    "template": (_set("prompt_template_sha256", "0" * 64), "prompt template digest"),
    "sampling": (lambda d: d["sampling"].__setitem__("temperature", 0.7), "sampling configuration"),
    "seed": (lambda d: (d.__setitem__("seed", d["seed"] + 1), d.__setitem__("effective_seed", d["seed"])),
             "assigned seed"),
    "termination": (lambda d: d.update(termination="max_new_tokens", eos_emitted=False, truncated=True),
                    "termination|cap termination|views|unreadable"),
    "standard_cap": (lambda d: d["views"][0].__setitem__("generated_token_end", d["views"][0]
                                                         ["generated_token_end"] - 1), "views|unreadable"),
    "processed_count": (lambda d: d["views"][0].__setitem__("processed_generated_tokens", 0), "views|unreadable"),
    "generated_tokens": (lambda d: d.__setitem__("generated_token_ids", [11] + d["generated_token_ids"][1:]),
                         "generated ids differ"),
    "trace_identity": (_set("trace_id", "rtrace_" + "1" * 24), "trace identity|unreadable"),
}


@pytest.mark.parametrize("case", sorted(TAMPERS))
def test_acceptance_validator_rejects_each_mismatch_at_every_boundary(case, pool, tok, tmp_path):
    store, env, ex, a, att = _accepted_store(tmp_path / "auth", pool, tok)
    mutate, msg = TAMPERS[case]
    _consistent_tamper(store, att, mutate)
    with pytest.raises(AcceptanceError, match=msg):           # direct validator (normal acceptance call)
        check_generation_acceptance(store, a, att, pool=env.pool, render=env.render)
    calls = len(ex.calls)
    rep = run_collection(store, env, [a])                     # recovery boundary: never accepted, never rerun
    assert rep.accepted == 1 and rep.unresolved and len(ex.calls) == calls     # only the untouched question
    assert store.read_marker(a.protocol_id, a.canonical_question_id) is None
    verify = verify_store(store, pool, render=env.render)     # final audit lists it, never counts it
    assert att in verify["unresolved_or_deferred"] and verify["accepted"] == 1


def test_valid_acceptance_recovery_and_verification(pool, tok, tmp_path):
    store, env, ex, a, att = _accepted_store(tmp_path / "auth", pool, tok)
    marker = store.read_marker(a.protocol_id, a.canonical_question_id)
    ev = check_generation_acceptance(store, a, att, pool=pool, render=env.render, marker=marker)
    assert ev.trace_sha256 == marker["trace_sha256"] and ev.completion_sha256 == marker["completion_sha256"]
    assert verify_store(store, pool, render=env.render)["accepted"] == 2


def test_extension_eligibility_and_views_are_checked(pool, tok, tmp_path):
    lengths = None
    auth = CollectionAuthority(tmp_path / "auth", create=True)
    proto = gf.test_protocol(pool, protocol_id="ext", standard=8, extended=14, authority_id=auth.authority_id)
    asg = build_assignments(pool, proto, PROV)
    lengths = {a.canonical_question_id: 12 for a in asg}
    env, ex = _scripted(pool, proto, tok, lengths=lengths)
    store = auth.protocol_store("ext")
    run_collection(store, env, asg[:1])
    att = generation_attempt_id(asg[0].assignment_id, 1)
    t, _ = store.read_trace(att)
    assert [v.kind for v in t.views] == ["standard_boundary", "extended"]
    _consistent_tamper(store, att, lambda d: d.__setitem__("views", d["views"][1:]))
    with pytest.raises(AcceptanceError, match="views|unreadable"):
        check_generation_acceptance(store, asg[0], att, pool=pool, render=env.render)


def test_first_compliant_attempt_cannot_be_replaced_or_skipped(pool, tok, tmp_path):
    auth = CollectionAuthority(tmp_path / "auth", create=True)
    proto = gf.test_protocol(pool, protocol_id="first", retry_limit=2, authority_id=auth.authority_id)
    asg = build_assignments(pool, proto, PROV)[:1]
    a = asg[0]
    first = generation_attempt_id(a.assignment_id, 1)
    env, ex = _scripted(pool, proto, tok, failures={first: "out_of_memory"})
    store = auth.protocol_store("first")
    run_collection(store, env, asg)
    second = generation_attempt_id(a.assignment_id, 2)
    with pytest.raises(AcceptanceError, match="cannot be accepted|later attempt"):
        check_generation_acceptance(store, a, first, pool=pool, render=env.render)
    # forging attempt 1 into an unfinished (running) attempt makes attempt 2 an illegal replacement
    (store.root / "attempts" / first / "2-failed_technical.json").unlink()
    with pytest.raises(AcceptanceError, match="did not fail technically"):
        check_generation_acceptance(store, a, second, pool=pool, render=env.render)
    with pytest.raises((StoreIntegrityError, SchemaError)):
        verify_store(store, pool)


def test_a_plausible_marker_cannot_create_acceptance(pool, tok, tmp_path):
    auth, proto, env, ex, store, asg = _bound(tmp_path / "auth", pool, tok)
    a = asg[0]
    att = generation_attempt_id(a.assignment_id, 1)
    forged = {"kind": "natural_generation_acceptance", "version": 1, "protocol_id": a.protocol_id,
              "canonical_question_id": a.canonical_question_id, "assignment_id": a.assignment_id,
              "attempt_id": att, "trace_id": "rtrace_" + "0" * 24, "trace_sha256": "0" * 64,
              "completion_sha256": "0" * 64, "policy": nat.ACCEPTANCE_POLICY}
    store.root.mkdir(parents=True, exist_ok=True)
    create_exclusive(store.marker_path(a.protocol_id, a.canonical_question_id), forged)
    with pytest.raises(StoreIntegrityError):
        run_collection(store, env, asg)
    assert ex.calls == []


# ============================================================================== C5 completion evidence


def test_recovery_after_completion_before_acceptance(pool, tok, tmp_path):
    auth, proto, env, ex, store, asg = _bound(tmp_path / "auth", pool, tok)
    real = store.publish_marker

    def die(marker):
        raise Crash()

    store.publish_marker = die
    with pytest.raises(Crash):
        run_collection(store, env, asg[:1])
    store.publish_marker = real
    att = generation_attempt_id(asg[0].assignment_id, 1)
    assert store.read_completion(att) is not None and store.latest_attempt(att).status == "running"
    rep = run_collection(store, env, asg[:1])
    assert rep.accepted == 1 and rep.attempts_executed == 0 and len(ex.calls) == 1
    assert run_collection(store, env, asg[:1]).attempts_executed == 0       # accepted: never executed again


@pytest.mark.parametrize("damage", ["no_completion", "altered_tokens", "partial_completion", "other_attempt",
                                    "other_trace"])
def test_completion_evidence_is_authoritative(damage, pool, tok, tmp_path):
    store, env, ex, a, att = _accepted_store(tmp_path / "auth", pool, tok)
    other = generation_attempt_id(store.assignments()[1].assignment_id, 1)
    store.marker_path(a.protocol_id, a.canonical_question_id).unlink()
    (store.root / "attempts" / att / "3-completed.json").unlink()
    cp, tp = store.completion_path(att), store.trace_path(att)
    if damage == "no_completion":
        cp.unlink()
    elif damage == "altered_tokens":                          # structurally valid trace, local checksum recomputed
        d = json.loads(tp.read_text(encoding="utf-8"))
        d["generated_token_ids"][0] = 12
        tp.unlink()
        create_exclusive(tp, d)
        assert store.read_trace(att)[1] == nat.sha256_bytes(tp)        # a fresh checksum is not the original one
    elif damage == "partial_completion":
        data = cp.read_bytes()
        cp.write_bytes(data[: len(data) // 2])
    elif damage == "other_attempt":
        cp.unlink()
        shutil.copy(store.completion_path(other), cp)
    elif damage == "other_trace":
        c = json.loads(cp.read_text(encoding="utf-8"))
        c["trace_id"] = "rtrace_" + "2" * 24
        cp.unlink()
        create_exclusive(cp, c)
    calls = len(ex.calls)
    rep = run_collection(store, env, [a])
    assert rep.accepted == 1 and rep.unresolved and len(ex.calls) == calls     # only the untouched question
    assert tp.exists() and store.read_marker(a.protocol_id, a.canonical_question_id) is None


# ============================================================================== C6 publication


def test_exclusive_publication_is_atomic_idempotent_and_fails_closed(tmp_path, monkeypatch):
    p = tmp_path / "rec.json"
    assert create_exclusive(p, {"a": 1}) is True and create_exclusive(p, {"a": 1}) is False
    with pytest.raises(StoreIntegrityError, match="never overwritten"):
        create_exclusive(p, {"a": 2})

    def no_links(src, dst):
        raise OSError(errno.EPERM, "hard links unsupported")

    monkeypatch.setattr(nat.os, "link", no_links)
    q = tmp_path / "other.json"
    with pytest.raises(PublicationUnsupported):
        create_exclusive(q, {"b": 1})
    assert not q.exists() and not list(tmp_path.glob(".*.tmp"))       # nothing partial, temporary removed
    with pytest.raises(PublicationUnsupported):
        CollectionAuthority(tmp_path / "auth", create=True)            # refused before any authoritative record
    assert not (tmp_path / "auth" / "authority.json").exists()

    def interrupted(src, dst):
        raise Crash()

    monkeypatch.setattr(nat.os, "link", interrupted)
    r = tmp_path / "third.json"
    with pytest.raises(Crash):
        create_exclusive(r, {"c": 1})
    assert not r.exists() and not list(tmp_path.glob(".*.tmp"))


def test_markers_are_validated_not_trusted_by_existence(pool, tok, tmp_path):
    auth, proto, env, ex, store, asg = _bound(tmp_path / "auth", pool, tok)
    run_collection(store, env, asg[:2])
    a0, a1 = asg[0], asg[1]
    m0 = store.marker_path(a0.protocol_id, a0.canonical_question_id)
    good = m0.read_bytes()
    # partial / malformed marker: never acceptance, never permission to regenerate
    m0.write_bytes(good[: len(good) // 2])
    with pytest.raises(StoreIntegrityError, match="malformed acceptance marker"):
        run_collection(store, env, asg[:2])
    m0.write_bytes(b'{"kind": "something else"}')
    with pytest.raises(StoreIntegrityError, match="malformed acceptance marker"):
        verify_store(store, pool)
    m0.write_bytes(good)
    # conflicting marker: a different accepted attempt cannot replace the published one
    marker = store.read_marker(a0.protocol_id, a0.canonical_question_id)
    with pytest.raises(StoreIntegrityError, match="never replaced"):
        store.publish_marker({**marker, "attempt_id": generation_attempt_id(a0.assignment_id, 2)})
    # a marker re-pointed at another question's assignment is rejected by the audit
    m1 = store.marker_path(a1.protocol_id, a1.canonical_question_id)
    other = json.loads(m1.read_text(encoding="utf-8"))
    m0.write_text(json.dumps({**other, "canonical_question_id": a0.canonical_question_id}), encoding="utf-8")
    with pytest.raises(StoreIntegrityError):
        verify_store(store, pool)
    m0.write_bytes(good)
    assert verify_store(store, pool)["accepted"] == 2


def test_abandoned_temporaries_never_count_and_are_swept(pool, tok, tmp_path):
    auth, proto, env, ex, store, asg = _bound(tmp_path / "auth", pool, tok)
    run_collection(store, env, asg[:1])
    a = asg[1]
    tmp = store.marker_path(a.protocol_id, a.canonical_question_id)
    junk = tmp.parent / f".{tmp.name}.abc.tmp"
    junk.write_text('{"kind": "natural_generation_acc', encoding="utf-8")    # interrupted before commit
    assert store.read_marker(a.protocol_id, a.canonical_question_id) is None
    assert verify_store(store, pool)["uncommitted_temporaries"]
    rep = run_collection(store, env, asg[:2])
    assert rep.accepted == 2 and not junk.exists()
    assert verify_store(store, pool)["uncommitted_temporaries"] == []
    assert any(p.name.endswith(".tmp") for p in (store.root / "quarantine").iterdir())


# ============================================================================== C7 observer lifecycle


class _Failing(RecordingObserver):
    def __init__(self, *, before=None, after=None, abort_raises=False, close_raises=False):
        super().__init__()
        self.fail_before, self.fail_after = before, after
        self.abort_raises, self.close_raises = abort_raises, close_raises

    def before_forward(self, context):
        super().before_forward(context)
        if context.forward_index == self.fail_before:
            raise RuntimeError("observer before failed")

    def after_forward(self, context):
        if context.forward_index == self.fail_after:
            raise RuntimeError("observer after failed")
        super().after_forward(context)

    def abort_forward(self, context, failure):
        super().abort_forward(context, failure)
        if self.abort_raises:
            raise RuntimeError("abort handler failed")

    def close(self, summary):
        super().close(summary)
        if self.close_raises:
            raise RuntimeError("cleanup failed")


def _session(tiny, tok, obs, n=2, cap=6):
    reqs = [_req(f"s{i}", p, cap, cap, 10 + i) for i, p in enumerate(_prompts(tok, n))]
    return DecodingSession(tiny, reqs, eos_token_ids=NO_EOS, pad_token_id=tok.pad_token_id, observer=obs)


def _execute(s):
    try:
        s.run()
    except Exception as exc:  # noqa: BLE001 - mirrors TransformersExecutor.execute
        s.fail(exc)
    finally:
        s.close()
    return s.outcomes()


def test_successful_observation_lifecycle(tiny, tok):
    obs = RecordingObserver()
    s = _session(tiny, tok, obs)
    outs = _execute(s)
    assert [c.forward_index for c in obs.contexts] == list(range(len(obs.contexts))) == list(range(6))
    assert len({c.forward_id for c in obs.contexts}) == 6 and all(c.session_id == s.session_id for c in obs.contexts)
    assert obs.aborted == [] and [x.status for x in obs.summaries] == ["completed"]
    assert all(o.observation == "complete" and o.failure_origin is None for o in outs)


@pytest.mark.parametrize("where,origin,reason,model_done", [
    ("model", "model_forward", "runtime_exception", False),
    ("before", "observer_before_forward", "capture_failure", False),
    ("after", "observer_after_forward", "capture_failure", True)])
def test_failed_forward_observation_is_aborted_with_its_origin(where, origin, reason, model_done, tok, monkeypatch):
    m = _tiny(tok)
    obs = _Failing(before=2 if where == "before" else None, after=2 if where == "after" else None)
    model_calls = []
    real = m.forward

    def fwd(*a, **kw):
        model_calls.append(1)
        if where == "model" and len(model_calls) == 3:
            raise RuntimeError("synthetic kernel failure")
        return real(*a, **kw)

    monkeypatch.setattr(m, "forward", fwd)
    s = _session(m, tok, obs)
    outs = _execute(s)
    (ctx, failure), = obs.aborted
    assert ctx.forward_index == failure.forward_index == 2 and failure.origin == origin
    assert failure.model_completed is model_done and failure.forward_id == ctx.forward_id
    assert len(model_calls) == (2 if where == "before" else 3)          # before-failure: the model never ran
    assert [c.forward_index for c in obs.contexts] == [0, 1]             # never presented as completed
    assert all(o.termination == "error" and o.failure_reason == reason and o.failure_origin == origin and
               o.observation == "failed" for o in outs)
    assert obs.summaries[-1].status == "failed" and obs.summaries[-1].completed_forwards == 2
    with pytest.raises(SafetyGateError, match="cannot run or continue"):
        s.run()


def test_secondary_abort_and_cleanup_errors_never_hide_the_original(tok, monkeypatch):
    m = _tiny(tok)
    obs = _Failing(after=1, abort_raises=True, close_raises=True)
    s = _session(m, tok, obs)
    with pytest.raises(Exception) as info:
        s.run()
    assert "observer after failed" in str(info.value.__cause__)
    assert any("abort_forward failed" in n for n in getattr(info.value.__cause__, "__notes__", []))
    s.fail(info.value)
    s.close()
    assert [o.failure_origin for o in s.outcomes()] == ["observer_after_forward"] * 2
    assert any("abort_forward" in e for e in s.secondary_errors) and any("close failed" in e
                                                                         for e in s.secondary_errors)
    # cleanup failure after a SUCCESSFUL generation: the generation stays, the observation is failed
    obs2 = _Failing(close_raises=True)
    outs = _execute(_session(m, tok, obs2))
    assert all(o.termination == "max_new_tokens" and o.emitted_generated_tokens == 6 for o in outs)
    assert all(o.observation == "failed" and o.failure_origin == "observer_close" for o in outs)


def test_collection_preserves_generation_when_observation_fails(pool, tok, tmp_path):
    m = _tiny(tok)
    proto = gf.test_protocol(pool, backend="hf_transformers", engine=ENGINE, protocol_id="obs", retry_limit=2)
    asg = build_assignments(pool, proto, PROV)[:2]
    # (a) cleanup fails after complete generations: completed, NOT accepted, NOT retried (D-198)
    env = gf.tiny_environment(pool, proto, model=m, tokenizer=tok, batch_size=2,
                              observer_factory=lambda: _Failing(close_raises=True))
    store = gf.store_for(tmp_path / "a", env)
    rep = run_collection(store, env, asg)
    assert rep.accepted == 0 and len(rep.deferred_capture) == 2
    for a in asg:
        (h,) = store.history(a)
        assert h.status == "completed" and h.acceptance.status == "not_decided"
        assert store.read_completion(h.attempt_id)[0]["observation"] == "failed"
        assert store.trace_path(h.attempt_id).exists()
    assert run_collection(store, env, asg).attempts_executed == 0
    assert sorted(verify_store(store, pool)["unresolved_or_deferred"]) == sorted(
        generation_attempt_id(a.assignment_id, 1) for a in asg)
    # (b) observation fails mid-generation: failed_technical(capture_failure), awaiting policy, no automatic retry
    proto2 = gf.test_protocol(pool, backend="hf_transformers", engine=ENGINE, protocol_id="obs2", retry_limit=2)
    env2 = gf.tiny_environment(pool, proto2, model=m, tokenizer=tok, batch_size=2,
                               observer_factory=lambda: _Failing(after=1))
    store2 = gf.store_for(tmp_path / "b", env2)
    asg2 = build_assignments(pool, proto2, PROV)[:2]
    rep2 = run_collection(store2, env2, asg2)
    assert rep2.accepted == 0 and sorted(rep2.failed_awaiting_policy) == sorted(a.assignment_id for a in asg2)
    for a in asg2:
        (h,) = store2.history(a)
        assert h.failure.reason_code == "capture_failure"
        assert h.execution.extra["failure_origin"] == "observer_after_forward"


# ============================================================================== C8 forward-time phase


def test_standard_boundary_token_is_logically_standard_but_processed_in_continuation(tiny, tok):
    for stop_at_boundary in (True, False):
        obs = RecordingObserver()
        s = DecodingSession(tiny, [_req("a", _prompts(tok, 1)[0], 7, 4, 5)], eos_token_ids=NO_EOS,
                            pad_token_id=tok.pad_token_id, observer=obs)
        if stop_at_boundary:
            s.run(until=4)
            assert s.processed("a") == 3 and len(s.emitted("a")) == 4      # T4 emitted, not processed
        s.run()
        rows = [c.rows[0] for c in obs.contexts]
        assert (rows[0].phase, rows[0].execution_phase, rows[0].segment) == ("prefill", "prompt_prefill", "prompt")
        decode = {r.generated_start: (r.segment, r.execution_phase) for r in rows[1:]}
        assert decode == {0: ("standard", "standard"), 1: ("standard", "standard"), 2: ("standard", "standard"),
                          3: ("standard", "continuation"),           # T4: standard view, continuation forward
                          4: ("extended", "continuation"), 5: ("extended", "continuation")}
        (o,) = s.outcomes()
        assert [(v.kind, v.processed_at_boundary, v.processed_after_boundary) for v in o.views] == [
            ("standard_boundary", 3, 1), ("extended", 6, 0)]
        assert o.views == expected_views(7, "max_new_tokens", 4)


def test_per_row_phases_with_different_boundaries_and_compaction(tiny, tok):
    p = _prompts(tok, 3)
    # find row b's third token so that it terminates naturally (before its standard boundary) in a batch
    solo = DecodingSession(tiny, [_req("b", p[1], 6, 5, 22)], eos_token_ids=NO_EOS, pad_token_id=tok.pad_token_id)
    solo.run()
    stop = solo.outcomes()[0].generated_token_ids[2]
    reqs = [_req("a", p[0], 6, 3, 21), _req("b", p[1], 6, 5, 22), _req("c", p[2], 6, 6, 23)]
    obs = RecordingObserver()
    s = DecodingSession(tiny, reqs, eos_token_ids=[stop], pad_token_id=tok.pad_token_id, observer=obs)
    s.run()
    seen = {}
    for c in obs.contexts:
        for i, r in enumerate(c.rows):
            assert r.batch_row == i                                          # compacted physical row mapping
            seen.setdefault(r.sequence_id, []).append((r.generated_start, r.segment, r.execution_phase))
    outs = {o.sequence_id: o for o in s.outcomes()}
    std = {"a": 3, "b": 5, "c": 6}
    for sid, items in seen.items():
        n = outs[sid].emitted_generated_tokens
        assert outs[sid].views == expected_views(n, outs[sid].termination, std[sid])
        for k, seg, phase in items[1:]:
            assert seg == ("standard" if k < std[sid] else "extended")
            assert phase == ("continuation" if k >= std[sid] - 1 else "standard")
        assert len(items) - 1 == outs[sid].processed_generated_tokens       # processed accounting preserved
    if outs["b"].termination == "eos" and outs["b"].emitted_generated_tokens <= 5:
        assert all(phase != "continuation" for _, _, phase in seen["b"])  # natural termination: no continuation


# ============================================================================== shared timing attribution


def test_batch_timing_is_one_shared_measurement(pool, tok, tmp_path):
    m = _tiny(tok)
    proto = gf.test_protocol(pool, backend="hf_transformers", engine=ENGINE, protocol_id="timing")
    env = gf.tiny_environment(pool, proto, model=m, tokenizer=tok, batch_size=3)
    store = gf.store_for(tmp_path / "t", env)
    asg = build_assignments(pool, proto, PROV)[:5]
    rep = run_collection(store, env, asg)
    ms = store.measurements()
    batch = [x for x in ms if x.subject_kind == "run"]
    per = [x for x in ms if x.subject_kind == "generation_attempt"]
    assert len(rep.batches) == 2 and len(batch) == 2 * 2                # one prefill + one decode per batch
    assert {x.subject_id for x in batch} == {store.history(a)[-1].execution.extra["batch_id"] for a in asg}
    assert all(x.quantity == "measured" and x.value is not None for x in batch)
    timings = [x for x in per if x.metric in ("prefill_duration", "decode_duration")]
    assert len(timings) == 2 * len(asg) and all(x.quantity == "unknown" and x.value is None for x in timings)
    sessions = {store.history(a)[-1].execution.extra["session_id"] for a in asg}
    assert len(sessions) == 2                                             # 5 outcomes, 2 physical executions
    assert all(t.runtime_seconds is None for t in store.traces())
    # scripted: unknown stays unknown, never zero
    auth, p2, env2, ex2, st2, asg2 = _bound(tmp_path / "s", pool, tok, batch_size=2)
    run_collection(st2, env2, asg2[:2])
    assert all(x.value is None and x.quantity == "unknown" for x in st2.measurements()
               if x.metric.endswith("duration"))
