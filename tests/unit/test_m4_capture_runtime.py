"""M4 original activation capture on actual random-weight tiny models (D-208 to D-214).

Kinds of evidence, kept distinct:
* ACTUAL TENSOR comparisons - captured vectors against the test's own independent hooks on the same decoder blocks
  during the same execution (bitwise) and against a separate cache-free recompute (numerical, tiny-CPU tolerance);
* SCRIPTED / derived metadata - manifests, coverage and view accounting built from the engine's real accounting.
No pretrained weights, downloads or GPUs; tolerances here are fixture tolerances, not production tolerances.
"""

from __future__ import annotations

from importlib.util import find_spec

import pytest

if find_spec("torch"):  # tests that use it ask for needs_torch or needs_models
    import torch

from selfcorr.activations.capture import (CaptureConfig, OriginalActivationCapture, UnsupportedCapturePolicy,
                                          position_selected, validate_capture)
from selfcorr.config.registry import Registry
from selfcorr.contracts.capture import (completeness, primary_sweep_status, resolve_training_positions,
                                        select_positions)
from selfcorr.contracts.positions import PositionSet
from selfcorr.generation.engine import ObserverHookError

if find_spec("numpy"):  # reached through the dedup engine: tests that use these ask for needs_numpy
    from selfcorr.testing.capture_fixtures import (IndependentDecoderRecorder, decoder_hook_count, manifest_for,
                                                   recompute_hidden_states, requests, run_capture, run_session, tiny)
    from selfcorr.testing.generation_fixtures import capture_policy

ATOL = 1e-5      # cached vs cache-free fp32 recompute on a tiny CPU fixture (not a production tolerance)


@pytest.fixture(scope="module")
def m4(needs_models):
    return tiny("tiny_llama_4l")


def _never_emitted(model, tok, reqs) -> list[int]:
    """An EOS id that the reference run never emits (so the generation runs to its cap)."""
    ref = run_session(model, tok, reqs, eos=[tok.eos_token_id])
    used = {t for o in ref.outcomes for t in o.generated_token_ids}
    return [next(t for t in range(model.config.vocab_size) if t not in used and t != tok.pad_token_id)]


def _check_against_recorder(run, rec):
    """Bitwise: every captured vector IS the decoder-block output at its recorded forward, row and column."""
    n = 0
    for o in run.outcomes:
        for c in o.capture.coordinates():
            ref = rec.outputs[(c.forward_index, c.layer)][c.batch_row, c.tensor_column]
            assert torch.equal(o.capture.vector(c.layer, c.logical_position), ref), c
            n += 1
    return n


def _check_against_recompute(model, o, *, layers=None):
    """Numerical: captured (layer, logical position) equals the cache-free reference of the SAME sequence."""
    hs = recompute_hidden_states(model, o)
    last = model.config.num_hidden_layers - 1
    for c in o.capture.coordinates():
        if layers is not None and c.layer not in layers:
            continue
        v = o.capture.vector(c.layer, c.logical_position)
        if c.layer < last:
            assert torch.allclose(v, hs[c.layer + 1][c.logical_position], atol=ATOL), c
        else:
            # hidden_states[-1] is post-final-norm: the capture is the raw block output BEFORE model.model.norm
            with torch.inference_mode():
                normed = model.model.norm(v.unsqueeze(0))[0]
            assert torch.allclose(normed, hs[-1][c.logical_position], atol=ATOL), c
            assert not torch.allclose(v, hs[-1][c.logical_position], atol=1e-3), "post-norm state captured"


# -- normal original capture ------------------------------------------------------------------------------------------


def test_single_row_capture_is_the_actual_decoder_output_at_exact_coordinates(m4):
    model, tok = m4
    reqs = requests([[5, 6, 7, 8, 9, 10]], cap=8)
    obs = OriginalActivationCapture(CaptureConfig(policy=capture_policy()))
    with IndependentDecoderRecorder(model, obs) as rec:
        run = run_session(model, tok, reqs, observer=obs)
    o = run.outcome(0)
    P, Gp = 6, o.processed_generated_tokens
    assert o.observation == "complete" and o.capture.observed_dtype == "float32"
    for L in range(4):
        assert o.capture.captured_positions(L) == PositionSet.span(P, P + Gp)
    assert _check_against_recorder(run, rec) == 4 * Gp
    _check_against_recompute(model, o)
    for c in o.capture.coordinates():          # state at p predicts token p+1: generated index k sits at P + k
        assert c.generated_index == c.logical_position - P and c.phase == "decode"
        assert c.forward_index == c.generated_index + 1 and c.batch_row == c.cache_row == 0
    m = manifest_for(o)
    validate_capture(o.capture, m)
    assert m.capture_status == "complete" and m.captured_dtype == "float32" and m.dtype_source == "observed_tensor"
    assert m.schema_version == 2 and not m.observation_failures


def test_prompt6_eos_example_positions_6_7_8_and_unprocessed_eos(m4):
    """The approved example: prompt length 6, generated T1 T2 T3 EOS -> captured positions 6, 7, 8 only."""
    model, tok = m4
    reqs = requests([[11, 12, 13, 14, 15, 16]], cap=12)
    ref = run_session(model, tok, reqs, eos=_never_emitted(model, tok, reqs))
    t = ref.outcome(0).generated_token_ids
    assert t[3] not in t[:3], "fixture assumption: the 4th token is new"
    run = run_capture(model, tok, reqs, eos=[t[3]])
    o = run.outcome(0)
    assert o.generated_token_ids == t[:4] and o.termination == "eos" and o.processed_generated_tokens == 3
    for L in range(4):
        assert o.capture.captured_positions(L).positions() == [6, 7, 8]
    m = manifest_for(o)
    assert [e.reason for e in m.exclusions] == ["emitted_not_processed"]
    assert m.exclusions[0].logical_positions.positions() == [9]
    assert 9 not in m.expected_positions and m.capture_status == "complete"


def test_variable_prompts_early_terminations_and_cache_compaction(m4):
    model, tok = m4
    prompts = [[20 + i for i in range(n)] for n in (3, 7, 5, 9)]
    reqs = requests(prompts, cap=10)
    ref = run_session(model, tok, reqs, eos=_never_emitted(model, tok, reqs))
    eos = [ref.outcome(0).generated_token_ids[1], ref.outcome(2).generated_token_ids[3]]
    obs = OriginalActivationCapture(CaptureConfig(policy=capture_policy()))
    with IndependentDecoderRecorder(model, obs) as rec:
        run = run_session(model, tok, reqs, observer=obs, eos=eos)
    early = [o for o in run.outcomes if o.termination == "eos" and o.emitted_generated_tokens < 10]
    assert len(early) >= 2
    shifted = [o for o in run.outcomes if len({e["batch_row"] for e in o.capture.forwards}) > 1]
    assert shifted, "compaction moved at least one surviving row to another physical row"
    _check_against_recorder(run, rec)
    for o in run.outcomes:
        P, Gp = len(o.prompt_token_ids), o.processed_generated_tokens
        # never inferred from the initial batch index: each forward's own row; no post-termination forwards
        assert len(o.capture.forwards) == 1 + Gp
        assert sum(len(v) for v in o.capture.captured_keys.values()) == 4 * Gp
        for L in range(4):
            assert o.capture.captured_positions(L) == PositionSet.span(P, P + Gp)
        _check_against_recompute(model, o)
        validate_capture(o.capture, manifest_for(o))
    for e in shifted[0].capture.forwards[1:]:
        c = [x for x in shifted[0].capture.coordinates() if x.forward_index == e["forward_index"]][0]
        assert (c.batch_row, c.cache_row) == (e["batch_row"], e["cache_row"])


@pytest.mark.usefixtures("needs_models")
def test_32_layer_fixture_captures_every_block_and_raw_final_output_before_final_norm():
    model, tok = tiny("tiny_llama_32l")
    assert model.config.num_hidden_layers == 32 and model.config.hidden_size == 32
    reqs = requests([[40, 41, 42, 43], [50, 51]], cap=6)
    obs = OriginalActivationCapture(CaptureConfig(policy=capture_policy()))
    with IndependentDecoderRecorder(model, obs) as rec:
        run = run_session(model, tok, reqs, observer=obs)
    _check_against_recorder(run, rec)
    for o in run.outcomes:
        assert sorted(o.capture.captured_keys) == list(range(32))
        _check_against_recompute(model, o)
        m = manifest_for(o, model_id="tiny_llama_32l")
        validate_capture(o.capture, m)
        assert m.num_layers == 32 and m.hidden_size == 32 and m.expected_layers == list(range(32))
        status = primary_sweep_status(m, Registry.load().model("tiny_llama_32l"))
        assert status["satisfies_primary_sweep"], status     # contract-level only: a fixture, never a corpus


def test_prompt_capture_is_optional_scoped_and_excludes_padding(m4):
    model, tok = m4
    reqs = requests([[30, 31, 32], [33, 34, 35, 36, 37, 38]], cap=5)
    default = run_capture(model, tok, reqs)
    for o in default.outcomes:
        assert all(c.logical_position >= len(o.prompt_token_ids) for c in o.capture.coordinates())
    pol = capture_policy(scope="prompt_and_generated_processed")
    run = run_capture(model, tok, reqs, policy=pol)
    o = run.outcome(0)                       # 3-token prompt: 3 padding columns in the batch prefill
    P = 3
    assert o.capture.padding_columns == 3
    assert o.capture.captured_positions(0) == PositionSet.span(0, P + o.processed_generated_tokens)
    for c in o.capture.coordinates():
        if c.phase == "prefill":
            assert c.tensor_column == 3 + c.logical_position and c.segment == "prompt"
            assert c.execution_phase == "prompt_prefill"
    _check_against_recompute(model, o)
    m = manifest_for(o)
    assert any(e.reason == "artificial_padding" and e.logical_positions.is_empty for e in m.exclusions)
    validate_capture(o.capture, m)


def test_capture_is_an_observational_no_op(m4):
    model, tok = m4
    reqs = requests([[60, 61, 62], [63, 64, 65, 66, 67]], cap=9)
    plain = run_session(model, tok, reqs)
    cap = run_capture(model, tok, reqs)
    for a, b in zip(plain.outcomes, cap.outcomes):
        assert a.generated_token_ids == b.generated_token_ids
        assert a.rng_state_digest == b.rng_state_digest and a.rng_draws == b.rng_draws
        assert (a.processed_generated_tokens, a.decode_forwards, a.views) == \
            (b.processed_generated_tokens, b.decode_forwards, b.views)
        assert a.observation == "not_observed" and b.observation == "complete"


# -- position and policy semantics ------------------------------------------------------------------------------------


def test_immediate_eos_is_a_legitimately_empty_scope_without_fabricated_dtype(m4):
    model, tok = m4
    reqs = requests([[70, 71, 72, 73]], cap=6)
    first = run_session(model, tok, reqs).outcome(0).generated_token_ids[0]
    o = run_capture(model, tok, reqs, eos=[first]).outcome(0)
    assert o.generated_token_ids == [first] and o.processed_generated_tokens == 0
    assert o.observation == "complete" and not o.capture.captured_keys
    m = manifest_for(o)
    assert m.capture_status == "not_applicable" and m.expected_positions.is_empty
    assert m.captured_dtype is None and m.dtype_source == "not_observed"     # never fabricated
    assert completeness(m)["aggregate"] is None
    assert m.exclusions[0].reason == "emitted_not_processed" and m.exclusions[0].logical_positions.positions() == [4]


def test_generation_cap_leaves_the_last_emitted_token_unprocessed(m4):
    model, tok = m4
    reqs = requests([[80, 81, 82]], cap=5)
    o = run_capture(model, tok, reqs, eos=_never_emitted(model, tok, reqs)).outcome(0)
    assert o.termination == "max_new_tokens" and o.processed_generated_tokens == 4
    assert o.capture.captured_positions(3) == PositionSet.span(3, 7)
    assert o.views[0].right_censored


def test_standard_boundary_token_is_captured_once_in_the_continuation_phase(m4):
    model, tok = m4
    reqs = requests([[90, 91, 92, 93]], cap=6, standard=3)
    eos = _never_emitted(model, tok, reqs)
    o = run_capture(model, tok, reqs, eos=eos).outcome(0)
    P = 4
    assert o.emitted_generated_tokens == 6 and [v.kind for v in o.views] == ["standard_boundary", "extended"]
    by_pos = {}
    for c in o.capture.coordinates():
        by_pos.setdefault(c.logical_position, set()).add((c.segment, c.execution_phase))
        assert len([x for x in o.capture.coordinates() if (x.layer, x.logical_position) ==
                    (c.layer, c.logical_position)]) == 1
    assert by_pos[P] == by_pos[P + 1] == {("standard", "standard")}
    assert by_pos[P + 2] == {("standard", "continuation")}          # logical standard, processed after boundary
    assert by_pos[P + 3] == by_pos[P + 4] == {("extended", "continuation")}
    vc = manifest_for(o).details["view_coverage"]
    assert vc["standard"]["processed_at_boundary"] == 2 and vc["standard"]["processed_after_boundary"] == 1
    assert vc["standard"]["captured_all_layers_before_boundary"] == 2
    assert vc["standard"]["captured_all_layers_after_boundary"] == 1
    assert vc["standard"]["after_boundary_execution_phases"] == ["continuation"]
    _check_against_recompute(model, o)


def test_fixed_interval_selection_and_unselected_versus_missing(m4):
    model, tok = m4
    reqs = requests([[100, 101, 102]], cap=10)
    pol = capture_policy("fixed_interval")
    o = run_capture(model, tok, reqs, policy=pol, eos=_never_emitted(model, tok, reqs)).outcome(0)
    expected = select_positions(pol, 3, o.processed_generated_tokens)
    assert expected.positions() == [3, 6, 9]
    m = manifest_for(o)
    assert m.capture_status == "complete" and all(not c.failures for c in m.layers)
    assert m.details["unselected_positions"] == 9 - 3
    split = resolve_training_positions(m, 0, PositionSet.span(3, 13))     # through the terminal token (12)
    assert split["available"].positions() == [3, 6, 9] and split["unexpectedly_missing"].is_empty
    assert split["not_selected_by_capture_policy"].count == 6 and split["not_processed"].positions() == [12]


def test_specialized_layer_selection_is_declared_and_not_a_primary_sweep(m4):
    model, tok = m4
    pol = capture_policy(layers=[0, 2])
    run = run_capture(model, tok, requests([[110, 111, 112]], cap=5), policy=pol)
    o = run.outcome(0)
    assert sorted(o.capture.captured_keys) == [0, 2]
    m = manifest_for(o)
    assert m.expected_layers == [0, 2] and m.policy.scientific_scope == "specialized"
    status = primary_sweep_status(m, Registry.load().model("tiny_llama_4l"))
    assert not status["satisfies_primary_sweep"]
    assert any("not primary_layer_sweep" in r for r in status["reasons"])


@pytest.mark.usefixtures("needs_numpy")
def test_prefix_only_selection_agrees_with_the_contract_selection():
    for pol in (capture_policy(), capture_policy("fixed_interval"),
                capture_policy("fixed_interval", interval_tokens=4, interval_offset=2),
                capture_policy(scope="prompt_and_generated_processed")):
        for P in (1, 5):
            for Gp in (0, 1, 7, 13):
                sel = [p for p in range(P + Gp) if position_selected(pol, P, p)]
                assert sel == select_positions(pol, P, Gp).positions()


@pytest.mark.usefixtures("needs_numpy")
def test_unexecutable_policies_fail_closed():
    for kind in ("causal_step_boundary", "explicit_positions"):
        with pytest.raises(UnsupportedCapturePolicy):
            CaptureConfig(policy=capture_policy(kind, boundary_detector_id="x") if kind == "causal_step_boundary"
                          else capture_policy(kind))
    with pytest.raises(UnsupportedCapturePolicy):
        CaptureConfig(policy=capture_policy(purpose="training_selection", scientific_scope="unspecified"))
    with pytest.raises(UnsupportedCapturePolicy):
        CaptureConfig(policy=capture_policy(layers=[0, 9])).layers(4)


def test_hooks_are_removed_and_a_stale_hook_fails_closed(m4):
    model, tok = m4
    before = decoder_hook_count(model)
    run = run_capture(model, tok, requests([[120, 121, 122]], cap=4))
    obs = run.observer
    assert decoder_hook_count(model) == before and obs.attached_hooks == 0
    stats = obs.sink.stats()
    with torch.inference_mode():
        model(input_ids=torch.tensor([[1, 2, 3]]))             # later executions never reach the closed capture
    assert obs.sink.stats() == stats
    stale = obs._hook(0)
    with pytest.raises(ObserverHookError):
        stale(None, (), torch.zeros(1, 1, model.config.hidden_size))
    assert obs._failures[-1].reason == "sink_state_error" and obs._failures[-1].classification == "unclassified"
