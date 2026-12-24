"""Integrated offline M3 fixture (§26 of the M3 brief): committed synthetic master-pool release -> validated role
manifest -> ValidatedMasterPool -> collection protocol and release binding -> assignments -> attempts -> scripted and
tiny-model Transformers natural generation -> standard/extended views -> ReasoningTrace writing and acceptance ->
resume -> readiness. Deliberately invalid variants are rejected at the actual runtime boundaries.

Synthetic, CPU-only, random-weight models: engineering evidence only, never pinned-model or scientific evidence.
No activation is captured or stored.
"""

from __future__ import annotations

import json
from importlib.util import find_spec

import pytest
from pydantic import ValidationError

from selfcorr.contracts.collection import (CollectionAssignment, GenerationAttempt, TechnicalFailure,
                                           check_attempt_history, check_single_accepted_generation,
                                           generation_attempt_id)
from selfcorr.contracts.common import RecordProvenance
from selfcorr.contracts.reasoning_trace import ReasoningTrace
from selfcorr.errors import SafetyGateError, SchemaError
from selfcorr.generation.assignments import build_assignments, check_assignment_against_pool
from selfcorr.generation.engine import ENGINE, ScriptedExecutor
from selfcorr.generation.models import tiny_tokenizer
from selfcorr.generation.natural import run_collection, verify_store
from selfcorr.generation.readiness import readiness_overview, require_generation_operation
from selfcorr.testing import target_builders as tb

if find_spec("numpy"):  # reached through the dedup engine: tests that use these ask for needs_numpy
    from selfcorr.testing import generation_fixtures as gf

    PROV = RecordProvenance(**gf.PROV)


@pytest.fixture(scope="module")
def world(needs_models, tmp_path_factory):
    root = tmp_path_factory.mktemp("m3e2e")
    pool = gf.fixture_pool(root / "pool")                    # steps 1-3: committed release, manifest, pool
    return root, pool, tiny_tokenizer()


def test_integrated_natural_collection(world):
    root, pool, tok = world
    assert pool.release_kind == "infrastructure_test"
    roles = {r: pool.count(r) for r in ("training", "natural_training_reservoir", "development_validation",
                                         "natural_final_evaluation", "protected_external_evaluation")}
    assert all(roles.values())                                # multiple research roles present

    # 4-5: protocol bound to the release, one assignment per eligible question (reservoir overlap shared)
    scripted_proto = gf.test_protocol(pool)
    asg = build_assignments(pool, scripted_proto, PROV)
    assert len({a.canonical_question_id for a in asg}) == len(asg)
    assert any(a.covered_roles for a in asg)

    # 6-7: scripted natural generation (one script lacks EOS before the cap: right-censored)
    censored = asg[0].canonical_question_id
    ex = ScriptedExecutor(gf.scripted_scripts(pool, scripted_proto, tok, lengths={censored: 40}, no_eos=[censored]),
                          eos_token_id=tok.eos_token_id, model_id="tiny_llama_4l")
    env = gf.tiny_environment(pool, scripted_proto, executor=ex, tokenizer=tok)
    s_store = gf.store_for(root / "scripted", env)
    rep = run_collection(s_store, env, asg)
    assert rep.accepted == len(asg)
    t = next(x for x in s_store.traces() if x.binding.canonical_question_id == censored)
    assert t.termination == "max_new_tokens" and t.truncated and t.views[0].right_censored

    # 8-14: tiny-model Transformers generation, batched with variable-length prompts, standard + extended views
    proto = gf.test_protocol(pool, backend="hf_transformers", engine=ENGINE, standard=8, extended=14,
                             protocol_id="m3-e2e-tiny")
    tasg = build_assignments(pool, proto, PROV)
    from selfcorr.config.registry import Registry
    from selfcorr.generation.models import build_tiny_model

    model = build_tiny_model(Registry.load().model("tiny_llama_4l"), tok)
    by_bs = {}
    for bs in (1, 3):
        tenv = gf.tiny_environment(pool, proto, model=model, tokenizer=tok, batch_size=bs)
        store = gf.store_for(root / f"tiny-bs{bs}", tenv)
        r = run_collection(store, tenv, tasg)
        assert r.accepted == len(tasg)
        by_bs[bs] = (store, {x.binding.canonical_question_id: x for x in store.traces()})
    store, traces = by_bs[3]
    assert {len(x.prompt_token_ids) for x in traces.values()} != {1}            # variable prompt lengths
    for cq, x in traces.items():
        assert x.generated_token_ids == by_bs[1][1][cq].generated_token_ids       # 9: independent sampling state
        assert x.processed_generated_tokens == x.generation_length - 1            # 11: exact accounting
        assert x.terminal_token == "emitted_not_processed" and x.activation_capture == "not_captured"
        kinds = [v.kind for v in x.views]
        assert kinds[0] == "standard_boundary"                                    # 12
        if x.generation_length > 8:                                               # 13-14: continued unfinished
            assert kinds == ["standard_boundary", "extended"] and x.views[0].processed_after_boundary == 1
    # 15-16: traces validated and accepted through the actual writer; full cross-record verification
    v = verify_store(store, pool)
    assert v["accepted"] == len(tasg)
    # 17-18: resume executes nothing; no duplicate accepted generation
    renv = gf.tiny_environment(pool, proto, model=model, tokenizer=tok, batch_size=3)
    renv.protocol = renv.protocol.model_copy(update={"storage_authority_id": store.authority.authority_id})
    again = run_collection(store, renv, tasg)
    assert again.resumed and again.attempts_executed == 0
    check_single_accepted_generation(store.assignments(), store.all_attempts())
    assert len(list((store.root / "accepted").glob("*.json"))) == len(tasg)
    # 19: readiness information
    ov = readiness_overview(implementation_version=None)
    assert not any(o["authorized_for_execution"] for o in ov["operations"].values())


def test_invalid_variants_are_rejected(world, tmp_path):
    root, pool, tok = world
    proto = gf.test_protocol(pool)
    asg = build_assignments(pool, proto, PROV)
    a = asg[0]
    # protected question as training input
    prot = next(iter(pool.iter_questions("protected_external_evaluation")))
    from selfcorr.contracts.collection import collection_assignment_id

    data = {**a.to_dict(), "canonical_question_id": prot.canonical_question_id,
            "leakage_group_id": prot.leakage_group_id, "covered_roles": [], "research_role": "training"}
    data["assignment_id"] = collection_assignment_id(a.protocol_id, prot.canonical_question_id, a.role_manifest_id,
                                                     a.round.round_id, research_role="training",
                                                     generation_policy=a.generation_policy)
    forged = CollectionAssignment.model_validate(data)
    with pytest.raises(SchemaError, match="not assigned role 'training'"):
        check_assignment_against_pool(forged, pool)
    # incompatible release identity
    with pytest.raises(SchemaError, match="cross-release"):
        build_assignments(pool, proto.model_copy(update={"dedup_release_id": "drel_" + "9" * 24}), PROV)
    # invalid attempt history (a failed attempt dropped) and mismatched model provenance
    a1 = GenerationAttempt.model_validate(tb.attempt(a.assignment_id, a.canonical_question_id, 1,
                                                     status="failed_technical", failure="runtime_exception"))
    a3 = GenerationAttempt.model_validate({**tb.attempt(a.assignment_id, a.canonical_question_id, 3,
                                                        retry_reason="runtime_exception"),
                                           "retry": {"previous_attempt_id": generation_attempt_id(a.assignment_id, 2),
                                                     "reason": {"reason_code": "runtime_exception"},
                                                     "retry_policy_id": "x"}})
    with pytest.raises(SchemaError, match="complete and contiguous"):
        check_attempt_history(a, [a1, a3])
    other_rev = GenerationAttempt.model_validate({**tb.attempt(a.assignment_id, a.canonical_question_id, 1),
                                                  "model_revision": "1" * 40})
    with pytest.raises(SchemaError, match="revision differs"):
        check_attempt_history(a, [other_rev])
    # outcome-driven retry
    with pytest.raises(ValidationError, match="depends on the reasoning outcome"):
        TechnicalFailure(reason_code="incorrect_final_answer")
    # duplicate accepted generation
    acc1 = GenerationAttempt.model_validate(tb.attempt(a.assignment_id, a.canonical_question_id, 1, accepted=True))
    with pytest.raises(SchemaError, match="several accepted"):
        check_single_accepted_generation([a], [acc1, acc1.model_copy()])
    # mismatched executor model identity
    ex = ScriptedExecutor({}, eos_token_id=tok.eos_token_id, model_id="another_model")
    with pytest.raises(SafetyGateError, match="model/tokenizer identity"):
        envm = gf.tiny_environment(pool, proto, executor=ex, tokenizer=tok)
        run_collection(gf.store_for(tmp_path / "m", envm), envm, asg)
    assert ex.calls == []
    # incorrect processed-token accounting
    bind = {"canonical_question_id": a.canonical_question_id, "leakage_group_id": a.leakage_group_id,
            "collection_assignment_id": a.assignment_id, "attempt_id": generation_attempt_id(a.assignment_id, 1),
            "research_role": a.research_role, "role_manifest_id": a.role_manifest_id,
            "dedup_release_id": a.dedup_release_id}
    with pytest.raises(ValidationError, match="cannot process more tokens than it contains"):
        ReasoningTrace.model_validate(tb.reasoning_trace(bind, emitted=5, processed=6))
    with pytest.raises(ValidationError, match="contradicts the token accounting"):
        ReasoningTrace.model_validate(tb.reasoning_trace(bind, emitted=5, processed=5,
                                                         terminal_token="emitted_not_processed"))
    # corrupted or partial output never becomes an accepted trace
    env = gf.tiny_environment(pool, proto, executor=ScriptedExecutor(
        gf.scripted_scripts(pool, proto, tok), eos_token_id=tok.eos_token_id, model_id="tiny_llama_4l"),
        tokenizer=tok)
    store = gf.store_for(tmp_path / "c", env)
    run_collection(store, env, asg[:1])
    att_id = generation_attempt_id(a.assignment_id, 1)
    store.marker_path(a.protocol_id, a.canonical_question_id).unlink()
    (store.root / "attempts" / att_id / "3-completed.json").unlink()
    tp = store.trace_path(att_id)
    tp.write_bytes(tp.read_bytes()[: len(tp.read_bytes()) // 2])                 # partial write
    # M3.1 migration (C5): the partial artifact no longer matches its authoritative completion digest; it is
    # preserved and left unresolved (never accepted, never silently regenerated) instead of retried
    rep = run_collection(store, env, asg[:1])
    hist = store.state(a).attempts
    assert [h.status for h in hist] == ["running"] and rep.accepted == 0 and rep.unresolved
    assert tp.exists() and store.read_marker(a.protocol_id, a.canonical_question_id) is None
    # unauthorized scientific execution
    for op in ("pilot_2k", "bulk_natural_generation", "bounded_pretrained_generation_validation"):
        with pytest.raises(SafetyGateError, match="not executed in M3"):
            require_generation_operation(op, namespace="scientific", synthetic=False, release_kind="scientific",
                                         backend="hf_transformers", pretrained=True,
                                         authorizations=[tb.readiness_authorization(op)])


@pytest.mark.usefixtures("needs_numpy")
def test_quarantined_question_is_never_collectable(tmp_path):
    from tests.unit.test_m2_1_corrections import POLICY, PROV as P21, _lc, _mixed_bundle, _named
    from selfcorr.dedup.release import publish_release
    from selfcorr.roles.access import ValidatedMasterPool
    from selfcorr.roles.assignment import AllocationRequest, allocate_roles, publish_role_manifest

    bundle, _ = _mixed_bundle()
    lc = _lc(bundle)
    res = allocate_roles(bundle, AllocationRequest(policy=POLICY, requested_sizes={"training": 6}), lifecycle=lc,
                         provenance=P21)
    pool = ValidatedMasterPool.open(publish_release(bundle, tmp_path / "rel"),
                                    publish_role_manifest(res, tmp_path / "roles", release=bundle, lifecycle=lc), lc)
    quarantined = _named(bundle)["Quarantined question?"].canonical_question_id
    proto = gf.test_protocol(pool, roles=("training",))
    asg = build_assignments(pool, proto, PROV)
    assert asg and quarantined not in {a.canonical_question_id for a in asg}
    with pytest.raises(SchemaError, match="not collectable"):
        build_assignments(pool, proto, PROV, question_ids=[quarantined])
    json.dumps([a.to_dict() for a in asg])
