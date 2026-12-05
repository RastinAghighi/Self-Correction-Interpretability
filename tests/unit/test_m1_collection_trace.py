"""M1 collection assignments, generation attempts, technical retries, the revised ReasoningTrace and the historical
GenerationTrace compatibility path (D-140, D-141, D-144, D-158). Contracts only: nothing generates."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from selfcorr.contracts import GenerationTrace, load_record
from selfcorr.contracts.collection import (CollectionAssignment, GenerationAttempt, check_assignment_against_manifest,
                                           check_attempt_history, check_single_accepted_generation)
from selfcorr.contracts.reasoning_trace import (ReasoningTrace, from_legacy_generation_trace, primary_corpus_blockers,
                                                reasoning_trace_id, require_scientific_binding)
from selfcorr.contracts.roles import RoleAssignmentManifest
from selfcorr.errors import SchemaError
from selfcorr.testing import builders as b
from selfcorr.testing import target_builders as tb

from tests.unit.test_m1_pool_roles import CQ1, CQ3, CQ4, CQP, G1, G34, GP, _release, _standard_assignments


def _setup():
    rel = _release()
    m = RoleAssignmentManifest.model_validate(tb.role_manifest(rel.release_id, _standard_assignments()))
    coll = CollectionAssignment.model_validate(tb.collection(CQ1, G1, "training", m.manifest_id, rel.release_id))
    return rel, m, coll


# -- collection assignments ------------------------------------------------------------------------------------------


def test_collection_assignment_identity_and_manifest_consistency():
    rel, m, coll = _setup()
    check_assignment_against_manifest(coll, m)
    assert coll.assignment_id.startswith("coll_") and coll.max_accepted_generations == 1
    assert load_record(coll.to_dict()) == coll
    final = CollectionAssignment.model_validate(tb.collection(CQ3, G34, "natural_final_evaluation", m.manifest_id,
                                                              rel.release_id))
    check_assignment_against_manifest(final, m)
    wrong_role = CollectionAssignment.model_validate(tb.collection(CQ3, G34, "training", m.manifest_id,
                                                                   rel.release_id))
    with pytest.raises(SchemaError, match="is not assigned role"):
        check_assignment_against_manifest(wrong_role, m)
    with pytest.raises(ValidationError, match="derived from protocol"):
        CollectionAssignment.model_validate({**coll.to_dict(), "assignment_id": "coll_" + "1" * 24})


def test_adaptive_rounds_never_touch_frozen_evaluation_roles():
    rel, m, _ = _setup()
    with pytest.raises(ValidationError, match="adaptive collection rounds"):
        CollectionAssignment.model_validate(tb.collection(CQ3, G34, "natural_final_evaluation", m.manifest_id,
                                                          rel.release_id, round_kind="adaptive", round_index=1))
    ok = CollectionAssignment.model_validate(tb.collection(CQ1, G1, "training", m.manifest_id, rel.release_id,
                                                           round_kind="adaptive", round_index=1))
    assert ok.round.kind == "adaptive"
    with pytest.raises(ValidationError, match="no natural collection"):
        CollectionAssignment.model_validate(tb.collection(CQP, GP, "protected_external_evaluation", m.manifest_id,
                                                          rel.release_id))
    with pytest.raises(ValidationError):  # vLLM is not an approved subject backend
        CollectionAssignment.model_validate(tb.collection(
            CQ1, G1, "training", m.manifest_id, rel.release_id,
            generation_policy={**tb.GEN_POLICY, "backend": "vllm"}))


# -- attempts and retries --------------------------------------------------------------------------------------------


def _att(coll, n, **kw):
    return GenerationAttempt.model_validate(tb.attempt(coll.assignment_id, coll.canonical_question_id, n, **kw))


def test_technical_retries_keep_every_attempt_with_distinct_ids():
    _, _, coll = _setup()
    a1 = _att(coll, 1, status="failed_technical", failure="out_of_memory")
    a2 = _att(coll, 2, status="failed_technical", failure="storage_write_failure", retry_reason="out_of_memory")
    a3 = _att(coll, 3, retry_reason="storage_write_failure", accepted=True)
    check_attempt_history(coll, [a1, a2, a3])
    assert len({a1.attempt_id, a2.attempt_id, a3.attempt_id}) == 3
    assert a3.trace_id == reasoning_trace_id(a3.attempt_id) and a3.trace_id != a3.attempt_id
    assert a1.failure.reason_code == "out_of_memory" and load_record(a1.to_dict()) == a1
    with pytest.raises(SchemaError, match="complete and contiguous"):
        check_attempt_history(coll, [a2, a3])  # the failed first attempt cannot disappear


def test_retry_reasons_must_be_declared_objective_and_technical():
    _, _, coll = _setup()
    data = tb.attempt(coll.assignment_id, CQ1, 2)
    del data["retry"]
    with pytest.raises(ValidationError, match="retry declaration"):
        GenerationAttempt.model_validate(data)
    for outcome in ("no_self_correction", "incorrect_final_answer", "truncated", "judge_disagreement"):
        with pytest.raises(ValidationError, match="depends on the reasoning outcome"):
            _att(coll, 2, retry_reason=outcome)
    with pytest.raises(ValidationError, match="unknown failure reason"):
        _att(coll, 1, status="failed_technical", failure="felt_like_it")


def test_completed_generations_are_never_resampled_and_only_one_is_accepted():
    rel, m, coll = _setup()
    a1 = _att(coll, 1)                                     # completed, maybe without the "desired" behaviour
    a2 = _att(coll, 2, retry_reason="out_of_memory")       # a declared "technical" retry after a success
    with pytest.raises(SchemaError, match="did not fail technically"):
        check_attempt_history(coll, [a1, a2])
    f1 = _att(coll, 1, status="failed_technical", failure="out_of_memory")
    with pytest.raises(SchemaError, match="retry reason must match"):
        check_attempt_history(coll, [f1, _att(coll, 2, retry_reason="hardware_fault")])
    with pytest.raises(ValidationError, match="only a completed attempt"):
        _att(coll, 1, status="failed_technical", accepted=True)
    other = tb.collection(CQ1, G1, "training", m.manifest_id, rel.release_id, round_kind="adaptive", round_index=1)
    coll2 = CollectionAssignment.model_validate(other)
    with pytest.raises(SchemaError, match="several collection assignments"):
        check_single_accepted_generation([coll, coll2], [])
    second_protocol = CollectionAssignment.model_validate(tb.collection(CQ1, G1, "training", m.manifest_id,
                                                                        rel.release_id, protocol="other-protocol"))
    acc1, acc2 = _att(coll, 1, accepted=True), _att(second_protocol, 1, accepted=True)
    check_single_accepted_generation([coll, second_protocol], [acc1, acc2])   # different governing protocols
    dup = GenerationAttempt.model_validate({**_att(coll, 1, accepted=True).to_dict()})
    with pytest.raises(SchemaError, match="several accepted scientific generations"):
        check_single_accepted_generation([coll], [acc1, dup])


# -- revised trace ---------------------------------------------------------------------------------------------------


def _bound_trace(**kw):
    rel, m, coll = _setup()
    att = _att(coll, 1)
    bind = tb.binding(CQ1, G1, coll.assignment_id, att.attempt_id, "training", m.manifest_id, rel.release_id)
    return ReasoningTrace.model_validate(tb.reasoning_trace(bind, **kw))


def test_revised_trace_identities_views_and_token_accounting():
    t = _bound_trace()
    assert t.trace_id.startswith("rtrace_") and t.binding.attempt_id != t.trace_id
    assert t.terminal_token == "emitted_not_processed" and t.processed_generated_tokens == 19
    assert load_record(t.to_dict()) == t
    ext = _bound_trace(views=[{"view_id": "standard", "kind": "standard_boundary", "generated_token_end": 15,
                               "processed_generated_tokens": 14},
                              {"view_id": "extended", "kind": "extended", "generated_token_end": 20,
                               "processed_generated_tokens": 19}])
    assert [v.kind for v in ext.views] == ["standard_boundary", "extended"]
    with pytest.raises(ValidationError, match="cannot end before"):
        _bound_trace(views=[{"view_id": "s", "kind": "standard_boundary", "generated_token_end": 15},
                            {"view_id": "e", "kind": "extended", "generated_token_end": 10}])
    with pytest.raises(ValidationError, match="contradicts the token accounting"):
        _bound_trace(terminal_token="processed_in_active_trajectory")
    with pytest.raises(ValidationError, match="derived from its attempt"):
        _bound_trace(trace_id=reasoning_trace_id("att_" + "0" * 24))
    with pytest.raises(ValidationError, match="not an approved subject-model backend"):
        _bound_trace(backend="vllm", precision="bf16")
    with pytest.raises(ValidationError, match="reference their intervention provenance"):
        _bound_trace(generation_kind="intervention")


def test_scientific_natural_traces_must_capture_original_activations():
    with pytest.raises(ValidationError, match="captures original activations simultaneously"):
        _bound_trace(model_revision="a" * 40, tokenizer_revision="a" * 40, provenance=b.scientific_provenance())


# -- historical compatibility ---------------------------------------------------------------------------------------


def _legacy(**kw):
    return b.make_trace(**kw)


def test_historical_v1_and_v2_traces_remain_readable_unchanged():
    t = _legacy()
    assert GenerationTrace.from_dict(t.to_dict()) == t and t.schema_version == 2
    v1 = {k: v for k, v in t.to_dict().items() if k not in ("eos_emitted",)}
    v1["schema_version"] = 1
    assert load_record(v1).generated_token_ids == t.generated_token_ids


def test_migration_preserves_identity_and_tokens_without_fabricating_provenance():
    t = _legacy(experiment_id="slot_01", dataset_id="deepmath_103k", dataset_split="train",
                duplicate_group_id="dg_" + "0" * 16)
    r = from_legacy_generation_trace(t)
    assert r.trace_id == t.trace_id and r.prompt_token_ids == t.prompt_token_ids
    assert r.generated_token_ids == t.generated_token_ids and r.provenance == t.provenance
    assert r.binding is None and r.trace_origin == "legacy_migration"
    assert r.generation_kind == "unknown" and r.activation_capture == "unknown" and r.capture_manifest_ids == []
    assert r.processed_generated_tokens is None and r.terminal_token == "unknown"
    # a historical split is carried as history, never as a research-role assignment
    assert r.legacy_context.dataset_split == "train" and r.legacy_context.experiment_id == "slot_01"
    assert from_legacy_generation_trace(t) == r and from_legacy_generation_trace(t).to_json() == r.to_json()
    assert load_record(r.to_dict()) == r


def test_migrated_traces_gain_no_scientific_eligibility():
    r = from_legacy_generation_trace(_legacy())
    blockers = primary_corpus_blockers(r)
    assert any("historical trace" in x for x in blockers) and any("capture is unknown" in x for x in blockers)
    with pytest.raises(SchemaError, match="needs canonical question"):
        require_scientific_binding(r, "classifier training")
    for fabricated in ({"activation_capture": "captured", "capture_manifest_ids": ["cap_" + "0" * 24]},
                       {"binding": tb.binding(CQ1, G1, "coll_" + "0" * 24, "att_" + "0" * 24, "training",
                                              "rolemf_" + "0" * 24, "drel_" + "0" * 24)}):
        with pytest.raises(ValidationError):
            ReasoningTrace.model_validate({**r.to_dict(), **fabricated})


def test_bound_scientific_trace_has_no_contract_blockers():
    rel, m, coll = _setup()
    att = _att(coll, 1)
    bind = tb.binding(CQ1, G1, coll.assignment_id, att.attempt_id, "training", m.manifest_id, rel.release_id)
    t = ReasoningTrace.model_validate(tb.reasoning_trace(
        bind, model_revision="a" * 40, tokenizer_revision="a" * 40, precision="bf16",
        captures=["cap_" + "0" * 24], provenance=b.scientific_provenance()))
    assert primary_corpus_blockers(t) == [] and require_scientific_binding(t, "x").attempt_id == att.attempt_id


def test_existing_generation_writer_still_writes_v2_and_refuses_scientific_runs(registry, tmp_path):
    pytest.importorskip("torch")
    from selfcorr.errors import SafetyGateError
    from selfcorr.generation.backends import ScriptedBackend
    from selfcorr.generation.collection import Budget, collect, items_from_fixtures
    from selfcorr.generation.models import tiny_tokenizer
    from selfcorr.generation.prompts import load_generation_config
    from selfcorr.testing.reasoning_fixtures import FIXTURES

    from tests.unit.test_generation import _spec

    tok = tiny_tokenizer()
    cfg, _ = load_generation_config()
    template = cfg.prompt_templates["tiny_test_v1"]
    spec = _spec(tok, template, backend="hf_transformers", namespace="scientific", synthetic=False)

    class _Backend:
        name = "hf_transformers"

    with pytest.raises(SafetyGateError, match="legacy slot-based writer is disabled"):
        collect(registry=registry, spec=spec, items=items_from_fixtures(FIXTURES[:1]), backend=_Backend(),
                tokenizer=tok, template=template, artifact_root=tmp_path, max_questions=None, batch_size=1,
                shard_size=1, max_attempts=1, budget=Budget())
    assert not any(tmp_path.iterdir())   # refused before anything was written
    assert ScriptedBackend.name == "scripted_fixture"
