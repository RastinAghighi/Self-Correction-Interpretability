"""M1 capture, activation index and completeness contracts (D-144..D-148, owner safeguard: completeness relative to
the declared capture policy). Contract representations and invariant checks only - no model runs, no tensors."""

from __future__ import annotations

from fractions import Fraction

import pytest
from pydantic import ValidationError

from selfcorr.contracts import load_record
from selfcorr.contracts.capture import (ActivationIndex, CaptureManifest, ScientificEligibilityAssessment,
                                        eligibility_assessment_id,
                                        StoredEncoding, activation_coordinate, activation_status,
                                        check_index_against_manifest, check_manifest_against_attempt,
                                        check_manifest_against_context, check_manifest_against_model,
                                        check_manifest_against_trace, check_no_duplicate_coordinates, completeness,
                                        resolve_training_positions)
from selfcorr.contracts.collection import GenerationAttempt
from selfcorr.contracts.intervention import InterventionCaptureContext, intervention_context_id
from selfcorr.contracts.positions import PositionSet
from selfcorr.contracts.reasoning_trace import ReasoningTrace, from_legacy_generation_trace
from selfcorr.errors import SchemaError
from selfcorr.storage.ids import artifact_id
from selfcorr.testing import builders as b
from selfcorr.testing import target_builders as tb

TRACE = "rtrace_" + "a" * 24
ATT = "att_" + "b" * 24
P = 4                     # prompt tokens: logical positions 0..3; generated token g sits at P + g


def _m(**kw) -> CaptureManifest:
    kw.setdefault("trace_id", TRACE)
    kw.setdefault("attempt_id", ATT)
    return CaptureManifest.model_validate(tb.manifest(**kw))


def _interval_positions():
    return PositionSet.of(P + g for g in (19, 39, 59, 79, 99))


# -- position sets ---------------------------------------------------------------------------------------------------


def test_position_sets_are_canonical_and_compact():
    s = PositionSet.of([5, 1, 2, 3, 9, 10])
    assert s.ranges == [(1, 4), (5, 6), (9, 11)] and s.count == 6 and 3 in s and 4 not in s
    assert PositionSet.span(0, 32768).ranges == [(0, 32768)]
    assert s.union(PositionSet.of([4])).ranges == [(1, 6), (9, 11)]
    assert s.difference(PositionSet.span(2, 10)).positions() == [1, 10]
    assert s.intersection(PositionSet.span(2, 10)).positions() == [2, 3, 5, 9]
    assert PositionSet.of([1, 2]).issubset(s) and PositionSet.of([4]).isdisjoint(s)
    with pytest.raises(ValidationError, match="canonical"):
        PositionSet(ranges=[(0, 2), (2, 4)])
    with pytest.raises(ValidationError, match="empty or reversed"):
        PositionSet(ranges=[(3, 3)])
    assert PositionSet.model_validate(s.model_dump(mode="json")) == s and s.digest() == PositionSet.of(
        s.positions()).digest()


# -- 1..5: policies and completeness ---------------------------------------------------------------------------------


def test_case01_every_token_capture_complete():
    m = _m()   # 100 emitted, 99 processed generated tokens, all layers
    assert m.expected_positions == PositionSet.span(P, P + 99) and m.capture_status == "complete"
    c = completeness(m)
    assert c["aggregate"] == 1 and all(v == 1 for v in c["per_layer"].values())
    assert load_record(m.to_dict()) == m


def test_case02_fixed_interval_capture_complete():
    pol = tb.policy("fixed_interval")
    m = _m(pol=pol, emitted=101, processed=100)   # 100 processed reasoning tokens: generated indices 0..99
    assert m.expected_positions == _interval_positions()
    assert completeness(m)["aggregate"] == 1    # the other 95 positions were not selected, not missing


def test_case03_fixed_interval_with_one_unexpectedly_missing_position():
    pol = tb.policy("fixed_interval")
    exp = _interval_positions()
    lost = PositionSet.of([P + 59])
    captured = {L: exp for L in range(4)}
    captured[2] = exp.difference(lost)
    m = _m(pol=pol, emitted=101, processed=100, captured=captured,
           failures={2: [(lost, "storage_write_failure")]})
    c = completeness(m)
    assert m.capture_status == "incomplete" and c["per_layer"][2] == Fraction(4, 5)
    assert c["per_layer"][0] == 1 and c["aggregate"] == Fraction(19, 20)
    assert c["expected_coordinates"] == 20 and c["captured_coordinates"] == 19
    with pytest.raises(ValidationError, match="captured or has a declared failure"):
        _m(pol=pol, emitted=101, processed=100, captured=captured)    # silent gap


def test_case04_causal_boundary_capture_with_supplied_boundaries():
    pol = tb.policy("causal_step_boundary")
    bounds = PositionSet.of([P + 7, P + 31, P + 64])
    m = _m(pol=pol, expected=bounds)
    assert m.capture_status == "complete" and m.selection_record_ref
    with pytest.raises(ValidationError, match="selection record"):
        _m(pol=pol, expected=bounds, selection_record_ref=None)
    with pytest.raises(ValidationError, match="inside the policy scope"):
        _m(pol=pol, expected=PositionSet.of([P + 99]))    # the terminal emitted token was never processed


def test_case05_all_token_capture_serves_a_sparser_training_policy_without_copies():
    m = _m()
    train = tb.policy("fixed_interval", purpose="training_selection")
    assert train.purpose != m.policy.purpose
    requested = PositionSet.of(P + g for g in range(19, 100, 20))
    out = resolve_training_positions(m, 0, requested)
    assert out["available"] == PositionSet.of(P + g for g in (19, 39, 59, 79)) and \
        out["not_processed"] == PositionSet.of([P + 99])
    sparse = _m(pol=tb.policy("fixed_interval", interval_tokens=40, interval_offset=19))
    out = resolve_training_positions(sparse, 0, requested)
    # an eligible anchor can be unavailable because the physical policy did not select it: not "missing"
    assert out["not_selected_by_capture_policy"] == PositionSet.of([P + 39, P + 79])
    assert out["unexpectedly_missing"].is_empty


# -- 6..8: emitted vs processed, post-termination, padding -----------------------------------------------------------


def test_case06_terminal_emitted_token_is_explicit_and_not_a_failure():
    m = _m(emitted=2000, processed=1999)
    assert m.expected_positions.count == 1999 and m.capture_status == "complete"
    term = [e for e in m.exclusions if e.reason == "emitted_not_processed"]
    assert term[0].logical_positions == PositionSet.of([P + 1999])
    with pytest.raises(ValidationError, match="must be recorded explicitly"):
        _m(emitted=2000, processed=1999, exclusions=[])


def test_case07_post_termination_computation_is_excluded_and_accounted():
    exc = [{"reason": "emitted_not_processed", "logical_positions": PositionSet.of([P + 99]).model_dump()},
           {"reason": "post_termination_inactive_row", "logical_positions": PositionSet.of([P + 99]).model_dump(),
            "physical_computations": 37}]
    m = _m(exclusions=exc)
    assert m.expected_positions.count == 99 and P + 99 not in m.expected_positions
    with pytest.raises(ValidationError, match="record how many forwards"):
        _m(exclusions=[exc[0], {**exc[1], "physical_computations": None}])
    with pytest.raises(ValidationError, match="overlap the expected capture set|outside the active trajectory"):
        _m(exclusions=[exc[0], {**exc[1], "logical_positions": PositionSet.of([P + 10]).model_dump()}])
    with pytest.raises(ValidationError, match="never expected|outside the expected set"):
        _m(expected=PositionSet.span(P, P + 100))   # the computed terminal token cannot join the expected set


def test_case08_padding_is_excluded_and_never_captured():
    pad = {"reason": "artificial_padding", "physical_computations": 512}
    m = _m(exclusions=[{"reason": "emitted_not_processed",
                        "logical_positions": PositionSet.of([P + 99]).model_dump()}, pad])
    assert any(e.reason == "artificial_padding" and e.logical_positions.is_empty for e in m.exclusions)
    with pytest.raises(ValidationError, match="no logical position"):
        _m(exclusions=[{**pad, "logical_positions": PositionSet.of([0]).model_dump()}])
    bad = {L: PositionSet.span(P, P + 99).union(PositionSet.of([P + 150])) for L in range(4)}
    with pytest.raises(ValidationError, match="outside the expected set"):
        _m(captured=bad)


# -- 9..13: coordinates and plans -------------------------------------------------------------------------------------


def test_case09_incorrect_layer_index():
    with pytest.raises(ValidationError, match="out of range"):
        _m(pol=tb.policy(layers=[0, 4]))
    from selfcorr.config.registry import Registry

    reg = Registry.load()
    m = _m()
    check_manifest_against_model(m, reg.model("tiny_llama_4l"))
    with pytest.raises(SchemaError, match="dimensions"):
        check_manifest_against_model(_m(num_layers=32, hidden=4096), reg.model("tiny_llama_4l"))
    with pytest.raises(SchemaError, match="is not captured"):
        activation_coordinate(m, 7, P)


def test_case10_invalid_logical_position():
    m = _m()
    with pytest.raises(SchemaError, match="was not captured"):
        activation_coordinate(m, 0, P + 99)       # emitted, never processed
    c = activation_coordinate(m, 1, P + 5, physical={"batch_row": 3, "tensor_position": P + 17})
    assert (c.phase, c.generated_position) == ("decode", 5)
    prompt_policy = tb.policy(scope="prompt_and_generated_processed")
    pm = _m(pol=prompt_policy)
    assert activation_coordinate(pm, 0, 1).phase == "prefill"
    # physical coordinates are provenance only: they do not change the scientific identity
    same = activation_coordinate(m, 1, P + 5, physical={"batch_row": 0, "tensor_position": P + 5})
    assert c.coordinate_id == same.coordinate_id


def test_case11_duplicate_coordinates_are_rejected_unless_contexts_differ():
    half = tb.policy("explicit_positions", policy_id="half")
    a = _m(pol=half, expected=PositionSet.span(P, P + 60))
    other = tb.policy("explicit_positions", policy_id="half-2")
    b2 = _m(pol=other, expected=PositionSet.span(P + 50, P + 99))
    with pytest.raises(SchemaError, match="duplicate activation coordinates"):
        check_no_duplicate_coordinates([a, b2])
    c = _m(pol=other, expected=PositionSet.span(P + 60, P + 99))
    check_no_duplicate_coordinates([a, c])
    m = _m()
    blocks = [tb.index(m)["blocks"][0], {**tb.index(m)["blocks"][0], "block_id": "dup"}]
    with pytest.raises(ValidationError, match="same logical coordinate"):
        ActivationIndex.model_validate(tb.index(m, blocks=blocks))


def test_case12_inconsistent_expected_and_captured_counts():
    with pytest.raises(ValidationError, match="contradicts the coverage"):
        _m(capture_status="complete", captured={L: PositionSet.span(P, P + 98) for L in range(4)},
           failures={L: [(PositionSet.of([P + 98]), "x")] for L in range(4)})
    with pytest.raises(ValidationError, match="both captured and failed"):
        _m(failures={0: [(PositionSet.of([P + 3]), "x")]})
    with pytest.raises(ValidationError, match="every expected layer"):
        _m(captured={L: PositionSet.span(P, P + 99) for L in range(4)}, layers=[])


def test_case13_expected_set_cannot_be_redefined_after_capture():
    pol = tb.policy("fixed_interval")
    # dropping the failed position from the expected set of a deterministic policy is detected
    with pytest.raises(ValidationError, match="cannot be redefined"):
        _m(pol=pol, emitted=101, processed=100, expected=_interval_positions().difference(PositionSet.of([P + 59])))
    # switching to a sparser policy after the fact is detected against the plan fixed in the attempt
    original = _m(pol=pol, emitted=101, processed=100)
    att = GenerationAttempt.model_validate(tb.attempt(
        "coll_" + "c" * 24, "cq_" + "d" * 24, plan=(pol.policy_id, original.capture_plan_sha256),
        captures=[original.capture_manifest_id], emitted=101, processed=100))
    sparser = tb.policy("fixed_interval", interval_tokens=40)
    disguised = _m(pol=sparser, emitted=101, processed=100, attempt_id=att.attempt_id, trace_id=att.trace_id)
    honest = _m(pol=pol, emitted=101, processed=100, attempt_id=att.attempt_id, trace_id=att.trace_id)
    att = GenerationAttempt.model_validate({**att.to_dict(), "capture_manifest_ids": [honest.capture_manifest_id,
                                                                                      disguised.capture_manifest_id]})
    check_manifest_against_attempt(honest, att)
    with pytest.raises(SchemaError, match="differs from the plan declared before execution"):
        check_manifest_against_attempt(disguised, att)
    with pytest.raises(ValidationError, match="capture_plan_sha256"):
        CaptureManifest.model_validate({**honest.to_dict(), "policy": sparser.model_dump(mode="json")})


# -- 14..17: independent dimensions ----------------------------------------------------------------------------------


def _eligibility(m, status, reasons=()):
    return ScientificEligibilityAssessment(
        assessment_id=eligibility_assessment_id(m.capture_manifest_id, "elig-v1", status, {}),
        capture_manifest_id=m.capture_manifest_id, status=status, reasons=list(reasons), policy_id="elig-v1",
        provenance=b.provenance())


def test_case14_complete_capture_with_failed_storage_integrity():
    m = _m()
    idx = ActivationIndex.model_validate(tb.index(m, integrity="corrupted", publication="published", blocks=[
        {**blk, "integrity": "corrupted"} for blk in tb.index(m)["blocks"]]))
    check_index_against_manifest(idx, m)
    assert activation_status(m, idx) == {"capture_completeness": "complete", "storage_integrity": "corrupted",
                                         "publication": "published", "activation_origin": "original_generation",
                                         "scientific_eligibility": "unknown"}
    with pytest.raises(ValidationError, match="makes the index corrupted|verified blocks"):
        ActivationIndex.model_validate(tb.index(m, integrity="verified", blocks=[
            {**blk, "integrity": "corrupted"} for blk in tb.index(m)["blocks"]]))


def test_case15_incomplete_capture_with_intact_storage():
    lost = PositionSet.of([P + 3])
    m = _m(captured={0: PositionSet.span(P, P + 99).difference(lost), 1: PositionSet.span(P, P + 99),
                     2: PositionSet.span(P, P + 99), 3: PositionSet.span(P, P + 99)},
           failures={0: [(lost, "capture_failure")]})
    idx = ActivationIndex.model_validate(tb.index(m))
    check_index_against_manifest(idx, m)
    st = activation_status(m, idx)
    assert st["capture_completeness"] == "incomplete" and st["storage_integrity"] == "verified"
    stored_more = tb.index(m)
    stored_more["blocks"][0]["positions"] = PositionSet.span(P, P + 99).model_dump()
    stored_more["blocks"][0]["shape"] = [99, 64]
    with pytest.raises(SchemaError, match="stored coordinates differ"):
        check_index_against_manifest(ActivationIndex.model_validate(tb.index(m, blocks=stored_more["blocks"])), m)


def test_case16_complete_capture_with_unknown_eligibility():
    m = _m()
    assert activation_status(m)["scientific_eligibility"] == "unknown"
    assert activation_status(m)["storage_integrity"] == "not_stored"


def test_case17_complete_capture_known_ineligible():
    m = _m()
    st = activation_status(m, ActivationIndex.model_validate(tb.index(m)),
                           _eligibility(m, "ineligible", ["annotation abstained"]))
    assert (st["capture_completeness"], st["storage_integrity"], st["scientific_eligibility"]) == \
        ("complete", "verified", "ineligible")
    with pytest.raises(ValidationError, match="state why"):
        _eligibility(m, "ineligible")


# -- 18..20: provenance, dtype, empty ----------------------------------------------------------------------------------


def test_case18_reconstructed_activations_cannot_be_declared_original():
    replay = _m(origin="replay", point="replay", attempt_id=None)
    assert replay.activation_origin == "replay"
    with pytest.raises(ValidationError, match="cannot have capture point"):
        CaptureManifest.model_validate({**replay.to_dict(), "activation_origin": "original_generation"})
    with pytest.raises(ValidationError, match="capture point 'replay'"):
        _m(origin="replay", point="natural", attempt_id=None)
    with pytest.raises(ValidationError, match="name their generation attempt"):
        _m(attempt_id=None)
    with pytest.raises(ValidationError, match="never assumed from the weight dtype"):
        _m(dtype_source="declared")
    legacy = from_legacy_generation_trace(b.make_trace())
    orig = _m(trace_id=legacy.trace_id, prompt=len(legacy.prompt_token_ids), emitted=legacy.generation_length,
              processed=legacy.generation_length - 1)
    with pytest.raises(SchemaError, match="revised-pipeline trace|original-capture accounting cannot be checked"):
        check_manifest_against_trace(orig, legacy)
    m = _m()
    with pytest.raises(SchemaError, match="disagree on identity or origin"):
        check_index_against_manifest(ActivationIndex.model_validate(
            tb.index(m, activation_origin="replay", encoding={"logical_dtype": "bfloat16",
                                                               "container_dtype": "float32",
                                                               "conversion": "numeric_cast"})), m)


def test_case19_native_dtype_and_representation():
    m = _m()
    bits = StoredEncoding(logical_dtype="bfloat16", container_dtype="uint16", conversion="bit_reinterpretation")
    assert bits.lossless and bits.preserves_native_bits
    ActivationIndex.model_validate(tb.index(m, encoding=bits.model_dump()))
    widened = StoredEncoding(logical_dtype="bfloat16", container_dtype="float32", conversion="numeric_cast")
    assert widened.lossless and not widened.preserves_native_bits     # value-exact but not the native dtype
    narrowed = StoredEncoding(logical_dtype="float32", container_dtype="bfloat16", conversion="numeric_cast")
    assert not narrowed.lossless
    with pytest.raises(ValidationError, match="native dtype bits"):
        ActivationIndex.model_validate(tb.index(m, encoding=widened.model_dump()))
    with pytest.raises(ValidationError, match="same bit width"):
        StoredEncoding(logical_dtype="bfloat16", container_dtype="uint32", conversion="bit_reinterpretation")
    fp32 = ActivationIndex.model_validate(tb.index(m, encoding={"logical_dtype": "float32",
                                                                "container_dtype": "float32", "conversion": "none"}))
    with pytest.raises(SchemaError, match="differs from the captured dtype"):
        check_index_against_manifest(fp32, m)


def test_case20_empty_expected_set_is_not_a_100_percent_success():
    m = _m(emitted=1, processed=0)       # nothing processed in the generated scope
    c = completeness(m)
    assert m.capture_status == "not_applicable" and c["aggregate"] is None and c["expected_coordinates"] == 0
    with pytest.raises(ValidationError, match="contradicts the coverage"):
        _m(emitted=1, processed=0, capture_status="complete")


# -- cross-record: trace, attempt, intervention context --------------------------------------------------------------


def test_capture_manifest_against_bound_trace_and_intervention_context():
    from tests.unit.test_m1_collection_trace import _setup

    rel, man, coll = _setup()
    from selfcorr.contracts.collection import generation_attempt_id

    att_id = generation_attempt_id(coll.assignment_id, 1)
    m = _m(trace_id=tb.reasoning_trace_id(att_id), attempt_id=att_id, emitted=20, processed=19)
    bind = tb.binding("cq_" + "e" * 24, "lgrp_" + "f" * 24, coll.assignment_id, att_id, "training", man.manifest_id,
                      rel.release_id)
    trace = ReasoningTrace.model_validate(tb.reasoning_trace(bind, captures=[m.capture_manifest_id]))
    check_manifest_against_trace(m, trace)
    with pytest.raises(SchemaError, match="token counts"):
        check_manifest_against_trace(_m(trace_id=trace.trace_id, attempt_id=att_id, emitted=21, processed=20), trace)
    op = {"application_index": 0, "operation_id": "add-dir", "operation_kind": "residual_addition",
          "artifact_id": "dir_" + "0" * 24, "artifact_kind": "contrastive_direction", "layer": 2,
          "logical_positions": PositionSet.span(P + 10, P + 20).model_dump(), "strength": 4.0}
    op1 = {**op, "application_index": 1, "operation_id": "ablate", "operation_kind": "directional_ablation",
           "artifact_kind": "probe_coefficient_direction", "strength": None}
    from selfcorr.contracts.intervention import InterventionOperation

    ops = [InterventionOperation(**op), InterventionOperation(**op1)]
    ctx = InterventionCaptureContext(
        context_id=intervention_context_id(att_id, ops), attempt_id=att_id, execution_kind="intervention",
        operations=ops, capture_points=[{"capture_point": "pre_intervention", "application_index": 1, "layer": 2}],
        provenance=b.provenance())
    assert [o.operation_id for o in ctx.prior_operations(1)] == ["add-dir"] and not ctx.is_unaffected_before(1)
    pre = _m(trace_id=trace.trace_id, attempt_id=att_id, emitted=20, processed=19, point="pre_intervention",
             intervention_context_id=ctx.context_id, capture_application_index=1)
    check_manifest_against_context(pre, ctx)
    with pytest.raises(SchemaError, match="does not declare this capture point"):
        check_manifest_against_context(_m(trace_id=trace.trace_id, attempt_id=att_id, emitted=20, processed=19,
                                          point="post_intervention", intervention_context_id=ctx.context_id,
                                          capture_application_index=1), ctx)
    with pytest.raises(ValidationError, match="name their context"):
        _m(point="pre_intervention")
    with pytest.raises(ValidationError, match="natural execution has no operations"):
        InterventionCaptureContext(context_id=intervention_context_id(att_id, ops), attempt_id=att_id,
                                   execution_kind="natural", operations=ops, provenance=b.provenance())
    assert load_record(ctx.to_dict()) == ctx
