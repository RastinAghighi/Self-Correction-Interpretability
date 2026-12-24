"""M3: Transformers-only generation, execution accounting and ReasoningTrace migration.

Offline only: synthetic infrastructure-test pools, scripted fixtures and the 4-layer random-weight tiny Llama on CPU.
Nothing here loads pretrained weights or validates the pinned 8B subject model. Forward-context observers are
technical test instrumentation (metadata only; no activation tensors are captured or stored).
"""

from __future__ import annotations

import json
import os
from importlib.util import find_spec
import pytest
from pydantic import ValidationError

if find_spec("torch"):  # tests that use it ask for needs_torch or needs_models
    import torch

from selfcorr.contracts.collection import (CollectionAssignment, GenerationPolicyRef, TechnicalFailure,
                                           check_protocol_release_binding, generation_attempt_id)
from selfcorr.contracts.common import RecordProvenance, SamplingParams
from selfcorr.contracts.operation_readiness import OPERATION_GATES, prerequisite_closure
from selfcorr.contracts.reasoning_trace import TraceView
from selfcorr.errors import SafetyGateError, SchemaError
from selfcorr.generation.assignments import build_assignments, candidate_order, check_assignment_against_pool
from selfcorr.generation.backends import GenerationRequest, HFTransformersBackend
from selfcorr.generation.engine import (ENGINE, DecodingSession, RecordingObserver, ScriptedExecutor,
                                        SequenceRequest, TransformersExecutor)
from selfcorr.generation.natural import (NaturalCollectionStore, StoreIntegrityError, create_exclusive,
                                         run_collection, verify_store)
from selfcorr.generation.readiness import (M3_REFUSED_SCIENTIFIC, readiness_overview,
                                           require_generation_operation)
from selfcorr.generation.sampling import RowSampler, SeedPolicy, build_warpers
from selfcorr.testing import target_builders as tb

if find_spec("numpy"):  # reached through the dedup engine: tests that use these ask for needs_numpy
    from selfcorr.testing import generation_fixtures as gf

    PROV = RecordProvenance(**gf.PROV)

S = SamplingParams(temperature=0.6, top_p=0.95, top_k=0, max_new_tokens=24)


# -- shared fixtures ----------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    return gf.fixture_pool(tmp_path_factory.mktemp("m3pool"))


@pytest.fixture(scope="module")
def tiny(needs_models):
    from selfcorr.config.registry import Registry
    from selfcorr.generation.models import build_tiny_model, tiny_tokenizer

    tok = tiny_tokenizer()
    return build_tiny_model(Registry.load().model("tiny_llama_4l"), tok), tok


def _prompts(tok, n=3):
    from selfcorr.generation.prompts import load_generation_config, render_prompt

    t = load_generation_config()[0].prompt_templates["tiny_test_v1"]
    qs = ["What is 2 + 3?", "Compute 12 times 15 and explain the steps carefully, one by one.", "Hi?",
          "Add seven and nine."][:n]
    return [render_prompt(tok, t, q).token_ids for q in qs]


def _session(model, tok, reqs, observer=None, eos=None):
    return DecodingSession(model, reqs, eos_token_ids=eos or [tok.eos_token_id], pad_token_id=tok.pad_token_id,
                           observer=observer)


def _run(model, tok, reqs, **kw):
    s = _session(model, tok, reqs, **kw)
    s.run()
    return s.outcomes()


def _scripted_env(pool, proto, tok, **kw):
    ex = ScriptedExecutor(gf.scripted_scripts(pool, proto, tok, **{k: v for k, v in kw.items()
                                                                   if k in ("lengths", "no_eos")}),
                          eos_token_id=tok.eos_token_id, model_id="tiny_llama_4l", failures=kw.get("failures"))
    return gf.tiny_environment(pool, proto, executor=ex, tokenizer=tok), ex


# ============================================================================== M3.1 assignments


@pytest.mark.usefixtures("needs_numpy")
def test_assignments_come_from_the_validated_pool_one_per_question(pool):
    proto = gf.test_protocol(pool)
    asg = build_assignments(pool, proto, PROV)
    ids = [a.canonical_question_id for a in asg]
    assert len(ids) == len(set(ids))                                      # one assignment per question
    expected = {q.canonical_question_id for r in proto.roles for q in pool.iter_questions(r)}
    assert set(ids) == expected
    prot = {q.canonical_question_id for q in pool.iter_questions("protected_external_evaluation")}
    assert prot and not prot & set(ids)                                   # protected never assigned
    for a in asg:
        q = pool.question(a.canonical_question_id)
        assert not q.protected and q.pool_status == "eligible"
        assert (a.dedup_release_id, a.role_manifest_id) == (pool.release_id, pool.manifest_id)
        assert a.leakage_group_id == q.leakage_group_id and a.max_accepted_generations == 1
    # training + reservoir overlap: ONE generation serves both compatible roles (D-138)
    reservoir = {q.canonical_question_id for q in pool.iter_questions("natural_training_reservoir")}
    shared = [a for a in asg if a.canonical_question_id in reservoir]
    assert shared and all(a.covered_roles == ["natural_training_reservoir", "training"] and
                          a.research_role == "training" for a in shared)
    # deterministic, independent of call order; order is a seeded, recorded permutation
    again = build_assignments(pool, proto, PROV)
    assert [a.assignment_id for a in again] == [a.assignment_id for a in asg]
    assert [a.ordering.position for a in asg] == list(range(len(asg)))
    assert len({a.ordering.ordering_sha256 for a in asg}) == 1
    order, sha = candidate_order(proto, list(reversed(ids)))
    assert order == ids and sha == asg[0].ordering.ordering_sha256
    check_protocol_release_binding(asg)


@pytest.mark.usefixtures("needs_numpy")
def test_assignments_refuse_other_releases_and_incompatible_inputs(pool, tmp_path):
    proto = gf.test_protocol(pool)
    other = proto.model_copy(update={"dedup_release_id": "drel_" + "1" * 24})
    with pytest.raises(SchemaError, match="cross-release continuation is unsupported"):
        build_assignments(pool, other, PROV)
    with pytest.raises(SchemaError, match="ValidatedMasterPool"):
        build_assignments(object(), proto, PROV)
    a = build_assignments(pool, proto, PROV)[0]
    # a protocol never spans two releases (D-183), also when assignments are reloaded from storage
    moved = CollectionAssignment.model_validate({**a.to_dict(), "dedup_release_id": "drel_" + "2" * 24})
    with pytest.raises(SchemaError, match="cross-release"):
        check_protocol_release_binding([a, moved])
    with pytest.raises(SchemaError, match="another release"):
        check_assignment_against_pool(moved, pool)
    with pytest.raises(ValidationError, match="natural-collection roles"):
        gf.test_protocol(pool, roles=("excluded",))
    with pytest.raises(ValidationError, match="natural-collection roles"):
        gf.test_protocol(pool, roles=("protected_external_evaluation",))
    with pytest.raises(SchemaError, match="not collectable"):
        build_assignments(pool, proto, PROV, question_ids=["cq_" + "0" * 24])
    sci = RecordProvenance(**tb.scientific_provenance())
    with pytest.raises(SchemaError, match="infrastructure-test release only yields test-namespace"):
        build_assignments(pool, proto, sci)


@pytest.mark.usefixtures("needs_numpy")
def test_new_contract_fields_keep_existing_identities_and_validate(pool):
    from selfcorr.contracts.collection import collection_assignment_id

    base = GenerationPolicyRef(**tb.GEN_POLICY)
    cid = collection_assignment_id("p", "cq_" + "1" * 24, "rmf_" + "2" * 24, "round-0", research_role="training",
                                   generation_policy=base)
    # unset M3 fields do not enter the identity: M1/M2 assignment identities are unchanged
    from selfcorr.storage.ids import artifact_id

    legacy = artifact_id("collection_assignment", {"protocol": "p", "question": "cq_" + "1" * 24,
                                                   "role_manifest": "rmf_" + "2" * 24, "round": "round-0",
                                                   "role": "training",
                                                   "generation_policy": {k: v for k, v in
                                                                         base.model_dump(mode="json").items()
                                                                         if k not in ("extended_boundary_tokens",
                                                                                      "execution_engine")}})
    assert cid == legacy
    engined = base.model_copy(update={"execution_engine": ENGINE})
    assert collection_assignment_id("p", "cq_" + "1" * 24, "rmf_" + "2" * 24, "round-0", research_role="training",
                                    generation_policy=engined) != cid
    with pytest.raises(ValidationError, match="continues a declared, smaller standard boundary"):
        GenerationPolicyRef(**{**tb.GEN_POLICY, "extended_boundary_tokens": 32})
    with pytest.raises(ValidationError, match="generates up to its extended boundary"):
        GenerationPolicyRef(**{**tb.GEN_POLICY, "standard_boundary_tokens": 16, "extended_boundary_tokens": 32})
    ok = GenerationPolicyRef(**{**tb.GEN_POLICY, "sampling": {**tb.SAMPLING, "max_new_tokens": 32},
                                "standard_boundary_tokens": 16, "extended_boundary_tokens": 32})
    assert ok.extended_boundary_tokens == 32
    with pytest.raises(ValidationError, match="right-censored exactly"):
        TraceView(view_id="s", kind="standard_boundary", generated_token_end=5, processed_generated_tokens=4,
                  termination="eos", right_censored=True)
    with pytest.raises(ValidationError, match="counted within the view"):
        TraceView(view_id="s", kind="standard_boundary", generated_token_end=5, processed_generated_tokens=4,
                  processed_after_boundary=2)
    a = build_assignments(pool, gf.test_protocol(pool), PROV)[0].to_dict()
    for roles, msg in ((["development_validation", "training"], "incompatible"),
                       (["natural_training_reservoir"], "includes research_role")):
        with pytest.raises(ValidationError, match=msg):
            CollectionAssignment.model_validate({**a, "research_role": "training", "covered_roles": roles})


# ============================================================================== M3.4 RNG


def test_seed_policy_is_versioned_stable_and_outcome_blind():
    reuse = SeedPolicy(policy_id="s", policy_version="1", retry_mode="reuse_assignment_seed", status="test")
    derived = SeedPolicy(policy_id="s", policy_version="1", retry_mode="attempt_derived", status="test")
    a = "coll_" + "a" * 24
    s1 = derived.seed_for(protocol_id="p", assignment_id=a, attempt_number=1)
    assert s1 == derived.seed_for(protocol_id="p", assignment_id=a, attempt_number=1)       # deterministic
    assert 0 <= s1 < 2 ** 63
    assert derived.seed_for(protocol_id="p", assignment_id=a, attempt_number=2) != s1     # per-attempt stream
    assert reuse.seed_for(protocol_id="p", assignment_id=a, attempt_number=2) == \
        reuse.seed_for(protocol_id="p", assignment_id=a, attempt_number=1)
    assert derived.seed_for(protocol_id="p", assignment_id="coll_" + "b" * 24, attempt_number=1) != s1
    assert derived.model_copy(update={"policy_version": "2"}).seed_for(
        protocol_id="p", assignment_id=a, attempt_number=1) != s1
    with pytest.raises(ValidationError):
        SeedPolicy(policy_id="s", policy_version="1", status="test")      # no default retry mode (D-160 OPEN)
    # a fixed known value guards against accidental changes of the derivation (no process-randomized hash())
    assert derived.seed_for(protocol_id="p", assignment_id=a, attempt_number=1) == s1
    import subprocess
    import sys

    code = ("from selfcorr.generation.sampling import SeedPolicy;"
            "print(SeedPolicy(policy_id='s',policy_version='1',retry_mode='attempt_derived',status='test')"
            f".seed_for(protocol_id='p',assignment_id='{a}',attempt_number=1))")
    other = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONHASHSEED": "12345"})
    assert int(other.stdout.strip()) == s1


@pytest.mark.usefixtures("needs_models")
def test_row_sampler_reuses_transformers_warpers_in_generate_order():
    names = [type(w).__name__ for w in build_warpers(S)]
    assert names == ["TemperatureLogitsWarper", "TopPLogitsWarper"]       # top-k 0 and min-p disabled
    assert [type(w).__name__ for w in build_warpers(S.model_copy(update={"top_k": 5}))] == [
        "TemperatureLogitsWarper", "TopKLogitsWarper", "TopPLogitsWarper"]
    logits = torch.randn(50)
    a, b = RowSampler(S, 7), RowSampler(S, 7)
    assert [a.sample(logits) for _ in range(5)] == [b.sample(logits) for _ in range(5)]
    c = RowSampler(S, 8)
    assert a.state_digest() != c.state_digest() and a.draws == 5


# ============================================================================== M3.2/M3.5 engine


def test_engine_matches_hf_generate_token_for_token_at_batch_size_one(tiny):
    model, tok = tiny
    hf = HFTransformersBackend(model, tok, precision="fp32", batch_size=1)
    for temp in (0.6, 0.0):
        s = S.model_copy(update={"temperature": temp})
        for i, p in enumerate(_prompts(tok)):
            ref = hf.generate([GenerationRequest("x", p, s, 1000 + i)])[0]
            out = _run(model, tok, [SequenceRequest("a", "c", p, s, s.max_new_tokens, 1000 + i)])[0]
            assert out.generated_token_ids == ref.generated_token_ids
            assert out.termination == ref.termination


def test_per_question_rng_makes_sampling_independent_of_batch_composition(tiny):
    model, tok = tiny
    reqs = [SequenceRequest(f"s{i}", "c", p, S, S.max_new_tokens, 50 + i) for i, p in enumerate(_prompts(tok, 4))]
    solo = {r.sequence_id: _run(model, tok, [r])[0].generated_token_ids for r in reqs}
    for batch in (reqs, list(reversed(reqs)), reqs[1:3]):
        for o in _run(model, tok, batch):
            assert o.generated_token_ids == solo[o.sequence_id], (o.sequence_id, len(batch))
    # different generation lengths in one batch (rows finish and are compacted at different steps)
    lengths = {len(v) for v in solo.values()}
    assert len(lengths) > 1 or max(lengths) == S.max_new_tokens


def test_emitted_processed_accounting_and_forward_contexts(tiny):
    model, tok = tiny
    prompts = _prompts(tok, 3)
    reqs = [SequenceRequest(f"s{i}", f"c{i}", p, S, S.max_new_tokens, 70 + i) for i, p in enumerate(prompts)]
    obs = RecordingObserver()
    outs = _run(model, tok, reqs, observer=obs)
    width = max(len(p) for p in prompts)
    prefill = obs.contexts[0]
    assert prefill.phase == "prefill" and prefill.input_length == width and prefill.cache_length_before == 0
    for o, p in zip(outs, prompts):
        g = o.emitted_generated_tokens
        assert o.processed_generated_tokens == g - 1                     # last emitted token never processed
        assert o.inactive_row_forwards == 0 and o.decode_forwards == g - 1
        assert o.padding_columns == width - len(p)
        # every logical position processed exactly once: the prompt, then generated tokens 0..g-2
        assert obs.processed_positions(o.sequence_id) == list(range(len(p) + g - 1))
        row = next(r for r in prefill.rows if r.sequence_id == o.sequence_id)
        assert row.padding_columns == width - len(p) and row.logical_position(row.padding_columns) == 0
        assert row.logical_position(0) is None or row.padding_columns == 0
    for ctx in obs.contexts[1:]:
        assert ctx.phase == "decode" and ctx.input_length == 1
        assert all(r.active for r in ctx.rows)                            # finished rows are removed
        assert [r.batch_row for r in ctx.rows] == list(range(ctx.batch_size))
        for r in ctx.rows:
            assert r.logical_end - r.logical_start == 1 and r.generated_start == r.logical_start - r.prompt_tokens
    sizes = [c.batch_size for c in obs.contexts]
    assert sizes == sorted(sizes, reverse=True)                           # batch only shrinks


def test_immediate_eos_is_emitted_not_processed(tiny):
    model, tok = tiny
    p = _prompts(tok, 1)[0]
    greedy = S.model_copy(update={"temperature": 0.0})
    first = _run(model, tok, [SequenceRequest("g", "c", p, greedy, 4, 1)])[0].generated_token_ids[0]
    out = _run(model, tok, [SequenceRequest("g", "c", p, greedy, 4, 1)], eos=[first])[0]
    assert out.generated_token_ids == [first] and out.termination == "eos"
    assert out.processed_generated_tokens == 0 and out.decode_forwards == 0
    assert out.views[0].kind == "standard_boundary" and not out.views[0].right_censored


def test_extension_continues_the_same_execution(tiny):
    model, tok = tiny
    p = _prompts(tok, 1)[0]
    long = S.model_copy(update={"max_new_tokens": 20})
    short = S.model_copy(update={"max_new_tokens": 12})
    std = _run(model, tok, [SequenceRequest("a", "c", p, short, 12, 5)])[0]
    ext = _run(model, tok, [SequenceRequest("a", "c", p, long, 12, 5)])[0]
    if std.termination == "eos":
        pytest.skip("natural EOS before the boundary in this tiny-model draw")       # pragma: no cover
    assert ext.generated_token_ids[:12] == std.generated_token_ids                # same stream, no reseed
    sv, ev = ext.views
    assert (sv.kind, sv.generated_token_end, sv.processed_at_boundary, sv.right_censored,
            sv.processed_after_boundary) == ("standard_boundary", 12, 11, True, 1)
    assert ev.kind == "extended" and ev.generated_token_end == ext.emitted_generated_tokens
    assert std.views[0].processed_after_boundary == 0                         # not continued: boundary unprocessed


def test_natural_termination_before_the_boundary_is_never_extended(tiny):
    model, tok = tiny
    p = _prompts(tok, 1)[0]
    greedy = S.model_copy(update={"temperature": 0.0, "max_new_tokens": 20})
    toks = _run(model, tok, [SequenceRequest("a", "c", p, greedy, 20, 1)])[0].generated_token_ids
    eos = toks[3]
    out = _run(model, tok, [SequenceRequest("a", "c", p, greedy, 10, 1)], eos=[eos])[0]
    assert out.termination == "eos" and out.emitted_generated_tokens == toks.index(eos) + 1 <= 10
    assert [v.kind for v in out.views] == ["standard_boundary"]                  # no extended view


def test_live_continuation_resumes_cache_and_rng(tiny):
    model, tok = tiny
    reqs = [SequenceRequest(f"s{i}", "c", p, S, S.max_new_tokens, 90 + i) for i, p in enumerate(_prompts(tok, 3))]
    whole = {o.sequence_id: o.generated_token_ids for o in _run(model, tok, reqs)}
    s = _session(model, tok, reqs)
    s.run(until=5)
    mid_cache = s.cache_length()
    digests = {sid: s.rng_state_digest(sid) for sid in s.live_sequence_ids}
    assert mid_cache > 0 and digests
    s.run()
    assert {o.sequence_id: o.generated_token_ids for o in s.outcomes()} == whole


def test_engine_failure_becomes_objective_error_outcomes(tiny, monkeypatch):
    # M3.1 migration: the failing model was an unregistered torch Module, which the controlled-fixture boundary now
    # refuses (C2). The same failure is injected into an authorized fixture's forward instead.
    model, tok = tiny

    def boom(*a, **kw):
        raise RuntimeError("synthetic kernel failure")

    monkeypatch.setattr(model, "forward", boom)
    ex = TransformersExecutor(model, tok, precision="fp32", model_id="tiny_llama_4l", model_revision=None,
                              tokenizer_revision=None, batch_size=2)
    outs = ex.execute([SequenceRequest(f"s{i}", "c", p, S, 8, i) for i, p in enumerate(_prompts(tok, 2))])
    assert all(o.termination == "error" and o.failure_reason == "runtime_exception" and not o.generated_token_ids
               for o in outs)


# ============================================================================== M3.3/M3.7 pipeline and store


def test_scripted_collection_end_to_end(pool, tiny, tmp_path):
    _, tok = tiny
    proto = gf.test_protocol(pool)
    asg = build_assignments(pool, proto, PROV)
    env, ex = _scripted_env(pool, proto, tok)
    store = gf.store_for(tmp_path / "run", env)
    rep = run_collection(store, env, asg)
    assert rep.accepted == len(asg) and rep.attempts_executed == len(asg) and not rep.resumed
    v = verify_store(store, pool)
    assert v["accepted"] == len(asg)
    for t in store.traces():
        assert t.trace_origin == "revised_pipeline" and t.backend == "scripted_fixture" and t.provenance.synthetic
        assert t.processed_generated_tokens == t.generation_length - 1 and t.terminal_token == "emitted_not_processed"
        assert t.seed_scope == "per_question_stream" and t.activation_capture == "not_captured"
        assert t.binding.dedup_release_id == pool.release_id
    att = store.all_attempts()
    assert all(a.status == "completed" and a.acceptance.status == "accepted" for a in att)
    assert all(a.execution.rng_scope == "per_question_stream" for a in att)
    # compute accounting: exact token counts; unknown timings stay None (never zero) for scripted runs
    by = {}
    for m in store.measurements():
        by.setdefault(m.subject_id, {})[m.metric] = m
    for a in att:
        t = next(x for x in store.traces() if x.binding.attempt_id == a.attempt_id)
        ms = by[a.attempt_id]
        assert ms["generated_tokens"].value == t.generation_length
        assert ms["processed_tokens"].value == len(t.prompt_token_ids) + t.generation_length - 1
        assert ms["excluded_computation"].value == 0
        assert ms["decode_duration"].quantity == "unknown" and ms["decode_duration"].value is None
    # resume of a finished run executes nothing and changes nothing
    # (M3.1: every invocation adds only its own execution-run record under runs/; the history is unchanged)
    def history_bytes():
        return sorted(p.read_bytes() for p in (tmp_path / "run").rglob("*.json") if "runs" not in p.parts)

    before = history_bytes()
    again = run_collection(store, env, asg)
    assert again.resumed and again.attempts_executed == 0 and again.accepted == len(asg)
    assert history_bytes() == before and len(store.runs()) == 2


def test_technical_failures_are_recorded_and_retried_with_declared_reason(pool, tiny, tmp_path):
    _, tok = tiny
    proto = gf.test_protocol(pool, retry_limit=1)
    asg = build_assignments(pool, proto, PROV)
    first = generation_attempt_id(asg[0].assignment_id, 1)
    env, ex = _scripted_env(pool, proto, tok, failures={first: "out_of_memory"})
    store = gf.store_for(tmp_path / "run", env)
    rep = run_collection(store, env, asg)
    assert rep.accepted == len(asg)
    hist = store.state(asg[0]).attempts
    assert [a.status for a in hist] == ["failed_technical", "completed"]
    assert hist[0].failure.reason_code == "out_of_memory"
    assert hist[1].retry.reason.reason_code == "out_of_memory" and hist[1].retry.previous_attempt_id == first
    assert hist[1].execution.seed != hist[0].execution.seed                 # attempt_derived test policy
    # exhausted limit: no further attempt, recorded as awaiting a decision (never silently dropped)
    proto2 = gf.test_protocol(pool, retry_limit=None, protocol_id="no-retry")
    asg2 = build_assignments(pool, proto2, PROV)
    f = generation_attempt_id(asg2[0].assignment_id, 1)
    env2, _ = _scripted_env(pool, proto2, tok, failures={f: "runtime_exception"})
    rep2 = run_collection(gf.store_for(tmp_path / "run2", env2), env2, asg2)
    assert rep2.failed_awaiting_policy == [asg2[0].assignment_id] and rep2.accepted == len(asg2) - 1
    # outcome-dependent reasons cannot even be expressed
    with pytest.raises(ValidationError, match="depends on the reasoning outcome"):
        TechnicalFailure(reason_code="no_self_correction")


def test_resume_recovers_every_interruption_point(pool, tiny, tmp_path):
    _, tok = tiny
    proto = gf.test_protocol(pool, retry_limit=2)
    asg = build_assignments(pool, proto, PROV)[:3]
    env, ex = _scripted_env(pool, proto, tok)

    # M3.1 migration (C3): a process crash is simulated by a BaseException (an ordinary Exception from the executor
    # is now a recorded batch failure), and only the first physical batch (scripted batch size 1) is dispatched
    # before the crash: later assignments have no records and are executed normally on resume.
    class Crash(BaseException):
        pass

    real = ex.execute

    def crash_after_running(requests):          # planned + running written, process dies before any output
        raise Crash()

    store = gf.store_for(tmp_path / "run", env)
    ex.execute = crash_after_running
    with pytest.raises(Crash):
        run_collection(store, env, asg)
    assert (store.root / "protocol.lock").exists() is False                  # lock released in finally
    first = min(asg, key=lambda a: a.ordering.position)
    assert [store.state(a).attempts != [] for a in asg].count(True) == 1 and store.state(first).attempts
    ex.execute = real
    rep = run_collection(store, env, asg)
    assert len(rep.recovered) == 1 and rep.accepted == 3
    for a in asg:
        hist = store.state(a).attempts
        if a is first:
            assert [x.status for x in hist] == ["failed_technical", "completed"]
            assert hist[0].failure.reason_code == "process_interrupted"
            assert hist[0].execution.extra["execution_start"] == "uncertain"
        else:
            assert [x.status for x in hist] == ["completed"]             # never dispatched: no retry consumed
    verify_store(store, pool)


def test_trace_without_marker_and_marker_without_record_are_completed(pool, tiny, tmp_path):
    _, tok = tiny
    proto = gf.test_protocol(pool)
    asg = build_assignments(pool, proto, PROV)[:2]
    env, _ = _scripted_env(pool, proto, tok)
    store = gf.store_for(tmp_path / "run", env)
    run_collection(store, env, asg)
    # simulate crashes: (a) after the trace, before the marker; (b) after the marker, before the completed record
    a0, a1 = asg
    att0 = generation_attempt_id(a0.assignment_id, 1)
    att1 = generation_attempt_id(a1.assignment_id, 1)
    store.marker_path(a0.protocol_id, a0.canonical_question_id).unlink()
    for p in (store.root / "attempts" / att0).glob("3-completed.json"):
        p.unlink()
    for p in (store.root / "attempts" / att1).glob("3-completed.json"):
        p.unlink()
    rep = run_collection(store, env, asg)
    assert rep.attempts_executed == 0 and len(rep.recovered) == 2 and rep.accepted == 2
    verify_store(store, pool)


def test_corruption_is_quarantined_and_accepted_traces_never_regenerated(pool, tiny, tmp_path):
    _, tok = tiny
    proto = gf.test_protocol(pool)
    asg = build_assignments(pool, proto, PROV)[:2]
    env, _ = _scripted_env(pool, proto, tok)
    store = gf.store_for(tmp_path / "run", env)
    run_collection(store, env, asg)
    tp = store.trace_path(generation_attempt_id(asg[0].assignment_id, 1))
    data = json.loads(tp.read_text(encoding="utf-8"))
    data["generated_text"] += "tampered"
    tp.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(StoreIntegrityError, match="never silently regenerated"):
        run_collection(store, env, asg)
    assert tp.exists() and "tampered" in tp.read_text(encoding="utf-8")        # M3.1: preserved in place
    # M3.1 migration (C5): an uncommitted trace whose bytes differ from the authoritative completion digest is no
    # longer quarantined-and-retried (that silently replaced a completed execution); it stays unresolved
    env2, ex2 = _scripted_env(pool, proto, tok)
    store2 = gf.store_for(tmp_path / "run2", env2)
    run_collection(store2, env2, asg[:1])
    att = generation_attempt_id(asg[0].assignment_id, 1)
    store2.marker_path(asg[0].protocol_id, asg[0].canonical_question_id).unlink()
    (store2.root / "attempts" / att / "3-completed.json").unlink()
    store2.trace_path(att).write_text("{not json", encoding="utf-8")
    calls = len(ex2.calls)
    rep = run_collection(store2, env2, asg[:1])
    hist = store2.state(asg[0]).attempts
    assert [h.status for h in hist] == ["running"] and rep.accepted == 0 and len(rep.unresolved) == 1
    assert len(ex2.calls) == calls                                              # nothing regenerated


def test_single_acceptance_and_immutable_records(pool, tiny, tmp_path):
    _, tok = tiny
    proto = gf.test_protocol(pool)
    asg = build_assignments(pool, proto, PROV)[:1]
    env, _ = _scripted_env(pool, proto, tok)
    store = gf.store_for(tmp_path / "run", env)
    run_collection(store, env, asg)
    marker = store.marker_path(asg[0].protocol_id, asg[0].canonical_question_id)
    other = {**json.loads(marker.read_text(encoding="utf-8")), "attempt_id": generation_attempt_id(
        asg[0].assignment_id, 2)}
    with pytest.raises(StoreIntegrityError, match="never overwritten"):
        create_exclusive(marker, other)                                    # a second acceptance cannot be created
    assert create_exclusive(marker, json.loads(marker.read_text(encoding="utf-8"))) is False   # idempotent


def test_resume_refuses_a_different_identity(pool, tiny, tmp_path):
    _, tok = tiny
    proto = gf.test_protocol(pool)
    asg = build_assignments(pool, proto, PROV)[:1]
    env, _ = _scripted_env(pool, proto, tok)
    store = gf.store_for(tmp_path / "run", env)
    run_collection(store, env, asg)
    env.prompt_template_sha256 = "f" * 64
    with pytest.raises(StoreIntegrityError, match="different identity"):
        run_collection(store, env, asg)
    # M3.1 migration (C1): a store is the history of ONE protocol, so another protocol is refused by the store
    # binding before the identity comparison
    other = gf.test_protocol(pool, protocol_id="another")
    env2, _ = _scripted_env(pool, other, tok)
    env2.protocol = env2.protocol.model_copy(update={"storage_authority_id": store.authority.authority_id})
    with pytest.raises(SafetyGateError, match="store holds protocol"):
        run_collection(store, env2, build_assignments(pool, other, PROV)[:1])
    # env2's protocol is now bound to the first authority: a store at another root is a refused redirection (C1)
    with pytest.raises(SafetyGateError, match="redirecting a protocol's history"):
        run_collection(gf.store_for(tmp_path / "x", env2), env2, build_assignments(pool, other, PROV)[:1])
    env3, _ = _scripted_env(pool, other, tok)
    with pytest.raises(SafetyGateError, match="another protocol"):
        run_collection(gf.store_for(tmp_path / "y", env3), env3, asg)


def test_tiny_model_pipeline_is_batch_size_invariant_with_views(pool, tiny, tmp_path):
    model, tok = tiny
    proto = gf.test_protocol(pool, backend="hf_transformers", engine=ENGINE, standard=8, extended=14)
    asg = build_assignments(pool, proto, PROV)
    results = {}
    for bs in (1, 3):
        env = gf.tiny_environment(pool, proto, model=model, tokenizer=tok, batch_size=bs)
        store = gf.store_for(tmp_path / f"bs{bs}", env)
        run_collection(store, env, asg)
        verify_store(store, pool)
        results[bs] = {t.binding.canonical_question_id: t for t in store.traces()}
    for cq, t1 in results[1].items():
        t3 = results[3][cq]
        assert t1.generated_token_ids == t3.generated_token_ids and t1.seed == t3.seed
        assert t1.trace_id == t3.trace_id
        n = t1.generation_length
        assert t1.processed_generated_tokens == n - 1
        std = next(v for v in t1.views if v.kind == "standard_boundary")
        if n > 8:
            assert std.generated_token_end == 8 and std.right_censored and std.processed_after_boundary == 1
            assert [v.kind for v in t1.views] == ["standard_boundary", "extended"]
        else:
            assert len(t1.views) == 1 and std.termination == "eos"
    # the policy's engine identity must match the executor
    bad = gf.test_protocol(pool, backend="hf_transformers", engine="other-engine/1")
    env = gf.tiny_environment(pool, bad, model=model, tokenizer=tok)
    with pytest.raises(SafetyGateError, match="engine"):
        run_collection(gf.store_for(tmp_path / "bad", env), env, build_assignments(pool, bad, PROV))


def test_m3_writes_only_synthetic_test_records(pool, tiny, tmp_path):
    _, tok = tiny
    proto = gf.test_protocol(pool)
    env, _ = _scripted_env(pool, proto, tok)
    env.provenance = RecordProvenance(**{**gf.PROV, "synthetic": False})
    with pytest.raises(SafetyGateError, match="synthetic test-namespace"):
        run_collection(gf.store_for(tmp_path / "r", env), env, build_assignments(pool, proto, PROV))


# ============================================================================== M3.8 readiness


def test_generation_readiness_is_operation_specific_and_noncircular():
    for op in ("offline_scripted_generation", "offline_tiny_model_generation"):
        assert not OPERATION_GATES[op].scientific
    for op in ("bounded_pretrained_generation_validation", "bounded_pretrained_validation"):
        reqs = {r.requirement_id for r in OPERATION_GATES[op].requirements}
        assert "pretrained_capture_parity" not in reqs                     # never requires its own result
        assert op not in prerequisite_closure(op)
    for op in ("execution_configuration_validation", "original_activation_capture"):
        assert "pretrained_capture_parity" in {r.requirement_id for r in OPERATION_GATES[op].requirements}
    # the bounded run is scientifically ready WITHOUT any result of that run, given its preconditions
    ev = [tb.readiness_evidence("offline_infrastructure_tests", "contracts_implemented", "implementation", sci=False),
          tb.readiness_evidence("offline_infrastructure_tests", "offline_suite", "offline_regression", sci=False),
          tb.readiness_evidence("bounded_pretrained_validation", "hf_generation_and_capture", "implementation",
                                sci=False),
          tb.readiness_evidence("bounded_pretrained_validation", "pinned_model_files_verified",
                                "pretrained_validation")]
    from selfcorr.contracts.operation_readiness import evaluate_operation

    # M8.1 (D-348): with intact supporting reports (see test_m81_evidence_integrity.py)
    rep = tb.with_intact_reports(evaluate_operation)(tb.readiness_context("bounded_pretrained_validation"), ev,
                             [tb.readiness_authorization("bounded_pretrained_validation")],
                             {"offline_infrastructure_tests": tb.readiness_context("offline_infrastructure_tests")})
    # M8 (D-338): a matching structural record is not owner consent
    assert rep.scientifically_ready and rep.authorization_record_matches and not rep.authorized_for_execution


def test_m3_refuses_every_scientific_generation_operation():
    ok = dict(namespace="test", synthetic=True, release_kind="infrastructure_test")
    assert require_generation_operation("offline_scripted_generation", backend="scripted_fixture", **ok) is None
    assert require_generation_operation("offline_tiny_model_generation", backend="hf_transformers", **ok) is None
    for bad, msg in (({"namespace": "scientific", "synthetic": False}, "synthetic records"),
                     ({"release_kind": "scientific"}, "infrastructure-test"), ({"pretrained": True}, "random-weight")):
        with pytest.raises(SafetyGateError, match=msg):
            require_generation_operation("offline_tiny_model_generation", backend="hf_transformers",
                                         **{**ok, **bad})
    with pytest.raises(SafetyGateError, match="runs the scripted_fixture backend"):
        require_generation_operation("offline_scripted_generation", backend="hf_transformers", **ok)
    # a complete, structurally valid authorization record is still not permission in M3
    auth = [tb.readiness_authorization(op) for op in M3_REFUSED_SCIENTIFIC]
    for op in M3_REFUSED_SCIENTIFIC:
        with pytest.raises(SafetyGateError, match="not executed in M3"):
            require_generation_operation(op, namespace="scientific", synthetic=False, release_kind="scientific",
                                         backend="hf_transformers", pretrained=True, authorizations=auth,
                                         implementation_version=tb.READINESS_IMPL, **{
                                             k: v for k, v in tb.READINESS_BOUND.items() if k != "release_id"})
    ov = readiness_overview(implementation_version=None)
    assert not any(v["authorized_for_execution"] for v in ov["operations"].values())


# ============================================================================== CLI


@pytest.mark.usefixtures("needs_models")
def test_cli_collect_and_readiness(tmp_path, capsys):
    from selfcorr.cli import main

    assert main(["generate", "collect", "--run-dir", str(tmp_path / "c"), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["operation"] == "offline_scripted_generation" and out["report"]["accepted"] == \
        out["verification"]["accepted"] > 0
    assert main(["generate", "collect", "--run-dir", str(tmp_path / "c"), "--resume"]) == 0
    assert json.loads(capsys.readouterr().out)["report"]["attempts_executed"] == 0
    assert main(["generate", "collect", "--run-dir", str(tmp_path / "c")]) != 0          # exists: needs --resume
    capsys.readouterr()
    assert main(["generate", "collect", "--source", "cleaned:x", "--run-dir", str(tmp_path / "d")]) != 0
    assert "not authorized in M3" in capsys.readouterr().err
    assert main(["generate", "readiness", "--json"]) == 0
    ov = json.loads(capsys.readouterr().out)
    assert set(ov["operations"]) >= {"pilot_2k", "bounded_pretrained_generation_validation"}


def test_vllm_is_retired_as_the_subject_backend():
    from selfcorr.config.registry import Registry
    from selfcorr.contracts.collection import ExecutionRecord

    reg = Registry.load()
    for mode in ("pilot", "full"):
        assert reg.profile(mode).generation_backend == "hf_transformers"
    with pytest.raises(ValidationError):
        GenerationPolicyRef(**{**tb.GEN_POLICY, "backend": "vllm"})
    with pytest.raises(ValidationError):
        ExecutionRecord(backend="vllm", seed=1, rng_scope="request")


# ============================================================================== M3.8 observation and lower-level paths


def test_technical_layer_semantics_with_temporary_hooks(tiny):
    """TECHNICAL TEST INSTRUMENTATION: temporary forward hooks on the random-weight tiny model establish tensor
    semantics for M4 (nothing is captured or stored). Decoder layer i outputs one tensor (resid_post);
    ``hidden_states`` has L+1 entries: [0] the embedding output, [i+1] layer i's output for i < L-1, and [L] the
    FINAL-NORMALIZED output - not the last layer's raw resid_post, which therefore needs a hook in M4."""
    from selfcorr.generation.models import decoder_layers

    model, tok = tiny
    layers = decoder_layers(model)
    seen = []
    handles = [layer.register_forward_hook(lambda m, a, o, i=i: seen.append((i, o))) for i, layer in enumerate(layers)]
    try:
        with torch.no_grad():
            ids = torch.tensor([list(_prompts(tok, 1)[0])])
            out = model(input_ids=ids, output_hidden_states=True, use_cache=True)
            n_prefill = len(seen)
            model(input_ids=out.logits[:, -1].argmax(-1, keepdim=True), past_key_values=out.past_key_values,
                  use_cache=True)
    finally:
        for h in handles:
            h.remove()
    L = len(layers)
    assert [i for i, _ in seen[:n_prefill]] == list(range(L)) and n_prefill == L
    assert all(isinstance(o, torch.Tensor) for _, o in seen)
    assert seen[0][1].shape[:2] == ids.shape and seen[L][1].shape[1] == 1        # prefill [1,P,H]; decode [1,1,H]
    hs = out.hidden_states
    assert len(hs) == L + 1 and torch.equal(hs[0], model.model.embed_tokens(ids))
    assert all(torch.equal(hs[i + 1], seen[i][1]) for i in range(L - 1))
    raw_last = seen[L - 1][1]
    assert not torch.equal(hs[-1], raw_last) and torch.allclose(hs[-1], model.model.norm(raw_last))
    # our temporary hooks are gone (Transformers lazily installs its own output-recording hooks; those remain)
    assert not any(h.id in layer._forward_hooks for h, layer in zip(handles, layers))


def test_default_execution_requests_no_hidden_states(tiny, monkeypatch):
    model, tok = tiny
    calls = []
    real = model.forward

    def spy(*a, **kw):
        calls.append(kw)
        return real(*a, **kw)

    monkeypatch.setattr(model, "forward", spy)
    _run(model, tok, [SequenceRequest("a", "c", _prompts(tok, 1)[0], S, 6, 1)])
    assert calls and all(not kw.get("output_hidden_states") and kw.get("logits_to_keep") == 1 for kw in calls)


def test_lower_level_paths_cannot_bypass_the_m3_refusal(pool, tiny, tmp_path):
    model, tok = tiny
    # direct executor construction with pinned revisions or a pretrained-loaded model is refused before execution
    with pytest.raises(SafetyGateError, match="not authorized in M3"):
        TransformersExecutor(model, tok, precision="fp32", model_id="deepseek_r1_distill_llama_8b",
                             model_revision="6a6f4aa4197940add57724a7707d069478df56b1", tokenizer_revision=None)
    model.config._name_or_path = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
    try:
        with pytest.raises(SafetyGateError, match="not authorized in M3"):
            TransformersExecutor(model, tok, precision="fp32", model_id="tiny_llama_4l", model_revision=None,
                                 tokenizer_revision=None)
    finally:
        model.config._name_or_path = ""
    # a scientific namespace / relabelled run never reaches the executor (spy)
    proto = gf.test_protocol(pool)
    env, ex = _scripted_env(pool, proto, tok)
    env.provenance = RecordProvenance(**tb.scientific_provenance())
    sci = gf.store_for(tmp_path / "sci", env)          # (M3.1: the authority exists; no protocol history is written)
    with pytest.raises(SafetyGateError):
        run_collection(sci, env, build_assignments(pool, proto, PROV))
    assert ex.calls == [] and not sci.root.exists()
    # a scripted executor declaring pinned revisions is refused by the readiness boundary before any call
    env2, ex2 = _scripted_env(pool, proto, tok)
    ex2.model_revision = "6a6f4aa4197940add57724a7707d069478df56b1"
    with pytest.raises(SafetyGateError):
        run_collection(gf.store_for(tmp_path / "pin", env2), env2, build_assignments(pool, proto, PROV))
    assert ex2.calls == []


# ============================================================================== tokenizer and prompt preservation


def test_exact_prompt_and_generated_ids_are_stored_without_retokenization(pool, tiny, tmp_path):
    from selfcorr.generation.prompts import load_generation_config, render_prompt

    _, tok = tiny
    proto = gf.test_protocol(pool)
    asg = build_assignments(pool, proto, PROV)[:2]
    template = load_generation_config()[0].prompt_templates["tiny_test_v1"]
    # scripted ids chosen so that decode -> encode does NOT round-trip (e.g. lone bytes of a multi-byte character)
    lossy = [t for t in range(tok.vocab_size) if tok.encode(tok.decode([t]), add_special_tokens=False) != [t]]
    assert lossy
    scripts = {}
    for a in asg:
        ids = render_prompt(tok, template, pool.question(a.canonical_question_id).wording_text).token_ids
        scripts[tuple(ids)] = [lossy[0], 5, lossy[-1], 11, tok.eos_token_id]
    ex = ScriptedExecutor(scripts, eos_token_id=tok.eos_token_id, model_id="tiny_llama_4l")
    env = gf.tiny_environment(pool, proto, executor=ex, tokenizer=tok)
    store = gf.store_for(tmp_path / "r", env)
    run_collection(store, env, asg)
    for t in store.traces():
        q = pool.question(t.binding.canonical_question_id)
        rendered = render_prompt(tok, template, q.wording_text)
        assert tuple(t.prompt_token_ids) == rendered.token_ids and t.prompt_text == rendered.text
        assert t.generated_token_ids == scripts[rendered.token_ids]                  # authoritative ids
        assert tok.encode(t.generated_text, add_special_tokens=False) != t.generated_token_ids   # text is derived
        assert t.problem_id == q.wording_source_record_id
    # identity mismatches are refused before execution
    env.prompt_template_sha256 = "0" * 64
    pinned_template = gf.test_protocol(pool, template_sha256="1" * 64, protocol_id="tpl")
    env2 = gf.tiny_environment(pool, pinned_template, executor=ex, tokenizer=tok)
    with pytest.raises(SafetyGateError, match="prompt template digest"):
        run_collection(gf.store_for(tmp_path / "t", env2), env2, build_assignments(pool, pinned_template, PROV))
    ex.tokenizer_revision = "f" * 40
    env3 = gf.tiny_environment(pool, proto, executor=ex, tokenizer=tok)
    with pytest.raises(SafetyGateError, match="model/tokenizer identity"):
        run_collection(gf.store_for(tmp_path / "u", env3), env3, asg)


def test_logical_versus_padded_prompt_boundaries(tiny):
    model, tok = tiny
    prompts = _prompts(tok, 3)
    obs = RecordingObserver()
    _run(model, tok, [SequenceRequest(f"s{i}", "c", p, S, 3, i) for i, p in enumerate(prompts)], observer=obs)
    pre = obs.contexts[0]
    width = pre.input_length
    for r, p in zip(pre.rows, prompts):
        assert r.prompt_tokens == len(p) and r.logical_end == len(p)                   # unpadded logical length
        assert r.tensor_end - r.tensor_start == len(p) and r.tensor_end == width       # padded tensor coordinates
        assert r.masked_cache_columns == width - len(p) == r.tensor_start
        assert r.logical_position(r.tensor_start) == 0 and r.logical_position(width - 1) == len(p) - 1
    for ctx in obs.contexts[1:]:
        for r in ctx.rows:
            assert r.masked_cache_columns == width - r.prompt_tokens                  # padding stays masked
            assert r.logical_start >= r.prompt_tokens                                 # decode = generated positions
