"""M4 failure-aware observation lifecycle (D-208, D-209, D-211, D-212) and integrity fault injection.

INJECTED FAULTS are marked as such: they wrap or replace a sink/observer method or mutate in-process capture
metadata to simulate a failure; the model and the generation are the actual tiny-model execution.
"""

from __future__ import annotations

import dataclasses

import pytest

torch = pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.activations.capture import (BoundedCaptureSink, CaptureConfig, CaptureIntegrityError,
                                          OriginalActivationCapture, owned_copy, tensor_sha256, validate_capture)
from selfcorr.contracts.capture import CaptureManifest
from selfcorr.errors import SafetyGateError
from selfcorr.testing.capture_fixtures import (decoder_hook_count, manifest_for, recompute_hidden_states, requests,
                                               run_capture, run_session, tiny)
from selfcorr.testing.generation_fixtures import capture_policy


@pytest.fixture(scope="module")
def m4():
    return tiny("tiny_llama_4l")


def _eos_never(model, tok, reqs):
    ref = run_session(model, tok, reqs)
    used = {t for o in ref.outcomes for t in o.generated_token_ids}
    return [next(t for t in range(model.config.vocab_size) if t not in used and t != tok.pad_token_id)], ref


def _observer(**sink_kw):
    cfg = CaptureConfig(policy=capture_policy(), **{k: v for k, v in sink_kw.items() if k.startswith("max_")})
    sink = BoundedCaptureSink(max_vectors=cfg.max_vectors, max_bytes=cfg.max_bytes, reject=sink_kw.get("reject"))
    return OriginalActivationCapture(cfg, sink=sink)


# -- isolated capture-only failures: generation continues unchanged ---------------------------------------------------


def test_sink_capacity_exhaustion_is_explicit_isolated_and_generation_is_unaffected(m4):
    model, tok = m4
    reqs = requests([[5, 6, 7]], cap=8)
    eos, plain = _eos_never(model, tok, reqs)
    plain = run_session(model, tok, reqs, eos=eos)
    obs = _observer(max_vectors=10)             # 4 layers: forwards 1, 2 fit (8); forward 3 fails at layer 2
    run = run_session(model, tok, reqs, observer=obs, eos=eos)
    o, p = run.outcome(0), plain.outcome(0)
    assert o.generated_token_ids == p.generated_token_ids and o.rng_state_digest == p.rng_state_digest
    assert o.termination == "max_new_tokens" and o.observation == "isolated_failure"
    assert obs.sink.vectors == 10 and obs.sink.stats()["peak_vectors"] <= 10      # never exceeded, never dropped
    assert {L: o.capture.captured_positions(L).positions() for L in range(4)} == {0: [3, 4, 5], 1: [3, 4, 5],
                                                                                  2: [3, 4], 3: [3, 4]}
    m = manifest_for(o)
    validate_capture(o.capture, m)
    assert m.capture_status == "incomplete" and m.captured_dtype == "float32"
    (f,) = m.observation_failures
    assert (f.classification, f.stage, f.reason, f.component_disabled) == \
        ("isolated_capture_only", "hook", "sink_capacity_exhausted", "capture")
    assert f.model_forward_completed is True and f.forward_index == 3 and f.execution_phases == ["standard"]
    assert f.layers == [0, 1, 2, 3] and f.positions.positions() == [5, 6, 7, 8, 9]
    missing = {c.layer: [(x.positions.positions(), x.reason) for x in c.failures] for c in m.layers}
    assert missing[2][0][0] == [5, 6, 7, 8, 9] and "sink_capacity_exhausted" in missing[2][0][1]
    assert missing[0][0][0] == [6, 7, 8, 9]                      # earlier valid captures preserved exactly


def test_isolated_layer_failure_disables_only_that_layer(m4):
    model, tok = m4
    reqs = requests([[8, 9, 10, 11]], cap=6)
    eos, _ = _eos_never(model, tok, reqs)
    obs = _observer(reject=lambda c: c.layer == 1 and c.generated_index == 2)     # INJECTED sink rejection
    o = run_session(model, tok, reqs, observer=obs, eos=eos).outcome(0)
    assert o.observation == "isolated_failure"
    P, Gp = 4, o.processed_generated_tokens
    for L in (0, 2, 3):
        assert o.capture.captured_positions(L).count == Gp
    assert o.capture.captured_positions(1).positions() == [P, P + 1]
    m = manifest_for(o)
    (f,) = m.observation_failures
    assert f.reason == "sink_write_rejected" and f.component_disabled == "layer" and f.layers == [1]
    validate_capture(o.capture, m)


def test_staged_copy_modified_before_finalization_is_quarantined(m4):
    """INJECTED aliasing: a staged copy changes between staging and finalization (detected by checksum)."""
    model, tok = m4
    reqs = requests([[12, 13, 14]], cap=6)
    eos, plain = _eos_never(model, tok, reqs)
    obs = _observer()
    orig = obs.after_forward

    def after(ctx):
        if ctx.forward_index == 2:
            next(iter(obs.sink._staged[ctx.forward_id].values())).tensor.add_(1.0)
        return orig(ctx)
    obs.after_forward = after
    o = run_session(model, tok, reqs, observer=obs, eos=eos).outcome(0)
    assert o.generated_token_ids == run_session(model, tok, reqs, eos=eos).outcome(0).generated_token_ids
    assert o.observation == "isolated_failure"
    m = manifest_for(o)
    (f,) = m.observation_failures
    assert (f.stage, f.reason, f.quarantined_coordinates) == ("finalization", "staged_data_modified", 4)
    assert o.capture.captured_positions(0).positions() == [3]       # forward 1 kept; 2.. quarantined / disabled
    assert obs.sink.stats()["quarantined"] == 4 and not obs.sink.verify()


# M4.1 C1: the former tests here asserted that a missing or duplicate decoder-hook invocation is an isolated
# capture-only failure (staging_validation_failed). That blanket isolation was unsafe - the runtime cannot show that
# the anomaly originated only in observation - and the owner review required it to be unclassified. The replacement
# tests (unclassified, generation interrupted, earlier captures preserved, no regeneration) are in
# tests/unit/test_m4_1_corrections.py and tests/end_to_end/test_m4_1_collection_corrections.py.


# -- unclassified failures: fail closed (M3 guarantees preserved) -------------------------------------------------------


def test_capture_failure_before_any_model_forward(m4, monkeypatch):
    model, tok = m4
    before = decoder_hook_count(model)
    obs = OriginalActivationCapture(CaptureConfig(policy=capture_policy(layers=[0, 9])))   # layer 9 > 4 layers
    run = run_session(model, tok, requests([[1, 2, 3]], cap=4), observer=obs, catch=True)
    o = run.outcome(0)
    assert o.termination == "error" and o.failure_reason == "capture_failure"
    assert o.failure_origin == "observer_attach" and o.observation == "failed"
    assert run.session.completed_forwards == 0 and run.summary.failures[0].origin == "observer_attach"
    assert o.emitted_before_failure == 0 and decoder_hook_count(model) == before
    # incorrect capture point: modules that are not the model's decoder blocks are refused at attach
    import selfcorr.generation.models as models
    monkeypatch.setattr(models, "decoder_layers", lambda m: [b.mlp for b in m.model.layers])
    run = run_session(model, tok, requests([[1, 2, 3]], cap=4), catch=True,
                      observer=OriginalActivationCapture(CaptureConfig(policy=capture_policy())))
    assert run.outcome(0).failure_origin == "observer_attach" and "decoder block" in run.outcome(0).error


def test_hook_exception_interrupts_the_forward_and_fails_closed(m4):
    model, tok = m4
    reqs = requests([[23, 24, 25]], cap=8)
    eos, plain = _eos_never(model, tok, reqs)
    obs = _observer()
    orig, calls = obs.sink.stage, {"n": 0}

    def stage(*a, **k):                                          # INJECTED unclassified failure inside the hook
        calls["n"] += 1
        if calls["n"] == 10:                                     # forward 3, layer 1
            raise RuntimeError("injected device error")
        return orig(*a, **k)
    obs.sink.stage = stage
    run = run_session(model, tok, reqs, observer=obs, eos=eos, catch=True)
    o = run.outcome(0)
    assert o.termination == "error" and o.failure_reason == "capture_failure" and o.failure_origin == "observer_hook"
    (ff,) = run.summary.failures
    assert ff.origin == "observer_hook" and ff.model_completed is False and ff.forward_index == 3
    assert o.generated_token_ids == [] and o.emitted_before_failure == 3 and o.processed_before_failure == 2
    assert o.partial_generated_token_ids == plain.outcome(0).generated_token_ids[:3]     # evidence, not a trace
    assert o.capture.captured_positions(0).positions() == [3, 4]            # earlier finalized vectors preserved
    assert obs.sink.stats()["quarantined"] == 1 and decoder_hook_count(model) == 0
    f = obs._failures[0]
    assert (f.classification, f.stage, f.model_forward_completed) == ("unclassified", "hook", False)


def test_model_forward_failure_is_not_a_capture_failure(m4):
    model, tok = m4
    obs = _observer()
    count = {"n": 0}

    def boom(module, args):                                      # INJECTED model failure (not an observer hook)
        count["n"] += 1
        if count["n"] == 3:
            raise RuntimeError("injected model failure")
    h = model.model.layers[2].register_forward_pre_hook(boom)
    try:
        run = run_session(model, tok, requests([[26, 27, 28]], cap=6), observer=obs, catch=True)
    finally:
        h.remove()
    o = run.outcome(0)
    assert o.failure_reason == "runtime_exception" and o.failure_origin == "model_forward"
    assert obs._failures[0].stage == "model_forward" and obs._failures[0].reason == "model_forward_failed"
    assert obs.sink.stats()["quarantined"] == 2                  # layers 0-1 staged in the interrupted forward


def test_unclassified_after_forward_failure_keeps_m3_fail_closed_semantics(m4):
    model, tok = m4
    obs = _observer()
    orig = obs.sink.commit

    def commit(fid):                                             # INJECTED arbitrary finalization exception
        if fid.endswith("#2"):
            raise RuntimeError("injected finalization error")
        return orig(fid)
    obs.sink.commit = commit
    run = run_session(model, tok, requests([[29, 30, 31]], cap=6), observer=obs, catch=True)
    o = run.outcome(0)
    assert o.termination == "error" and o.failure_origin == "observer_after_forward"
    assert run.summary.failures[0].model_completed is True
    assert o.capture.captured_positions(0).positions() == [3]


def test_cleanup_failure_downgrades_observation_and_keeps_the_generation(m4):
    model, tok = m4
    obs = _observer()
    orig_attach = obs.attach

    def attach(m, sid):
        orig_attach(m, sid)
        h = obs._handles[1]
        real = h.remove
        h.remove = lambda: (_ for _ in ()).throw(RuntimeError("injected removal failure"))   # INJECTED
        h._real_remove = real
    obs.attach = attach
    run = run_session(model, tok, requests([[32, 33, 34]], cap=5), observer=obs)
    o = run.outcome(0)
    assert o.termination != "error" and o.generated_token_ids
    assert o.observation == "failed" and o.failure_origin == "observer_close"
    assert any("observer close failed" in e for e in run.summary.secondary_errors)
    (h,) = obs.unremoved_hooks
    assert decoder_hook_count(model) == 1                       # leaked hook is recorded...
    with pytest.raises(Exception):
        with torch.inference_mode():
            model(input_ids=torch.tensor([[1, 2]]))               # ...and fails closed if ever invoked
    h._real_remove()
    assert decoder_hook_count(model) == 0


def test_secondary_abort_error_never_hides_the_original_failure(m4):
    model, tok = m4
    obs = _observer()
    orig = obs.sink.stage

    def stage(*a, **k):
        raise RuntimeError("original failure")                   # INJECTED
    obs.sink.stage = stage
    obs.sink.quarantine = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("secondary abort failure"))
    run = run_session(model, tok, requests([[35, 36, 37]], cap=4), observer=obs, catch=True)
    o = run.outcome(0)
    assert o.failure_origin == "observer_hook" and "original failure" in str(run.error.__cause__.__cause__)
    assert any("secondary abort failure" in e for e in run.summary.secondary_errors)
    assert run.summary.failures[0].origin == "observer_hook"


# -- tensor ownership ------------------------------------------------------------------------------------------------


def test_captured_tensors_are_owned_copies(m4):
    src = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    row = src[1]                                                 # a slice shares storage with its base
    copy = owned_copy(row)
    assert copy.untyped_storage().data_ptr() != src.untyped_storage().data_ptr()
    src.add_(100)
    assert torch.equal(copy, torch.tensor([4.0, 5.0, 6.0, 7.0]))
    model, tok = m4
    o = run_capture(model, tok, requests([[38, 39, 40]], cap=4)).outcome(0)
    v = o.capture.vector(0, 3)
    v.zero_()                                                    # callers receive clones, never the stored tensor
    assert not torch.equal(o.capture.vector(0, 3), v) and not o.capture.sink.verify()
    key = o.capture.captured_keys[0][0]
    assert o.capture.sink.entry_meta(key)[2] == tensor_sha256(o.capture.vector(0, 3))


def test_released_sink_has_no_activations_and_refuses_reads(m4):
    model, tok = m4
    o = run_capture(model, tok, requests([[41, 42, 43]], cap=4)).outcome(0)
    o.capture.sink.release()
    assert o.capture.sink.stats()["vectors"] == 0
    with pytest.raises(Exception):
        o.capture.vector(0, 3)


# -- integrity fault injection against the manifest --------------------------------------------------------------------


@pytest.fixture()
def good(m4):
    model, tok = m4
    reqs = requests([[44, 45, 46], [47, 48, 49, 50, 51]], cap=6)
    eos, _ = _eos_never(model, tok, reqs)
    ref = run_session(model, tok, reqs, eos=eos)
    run = run_capture(model, tok, reqs, eos=[ref.outcome(0).generated_token_ids[1]],
                      policy=capture_policy(scope="prompt_and_generated_processed"))
    o = max(run.outcomes, key=lambda x: len(x.capture.forwards))
    other = min(run.outcomes, key=lambda x: len(x.capture.forwards))
    return model, o, other, manifest_for(o)


def _mutate(o, key, **changes):
    e = o.capture.sink._finalized[key]
    old = (e.coord, e.tensor, e.sha256, e.dtype)
    if changes:
        coord_changes = {k: v for k, v in changes.items() if k in {f.name for f in dataclasses.fields(e.coord)}}
        e.coord = dataclasses.replace(e.coord, **coord_changes)
        if "tensor" in changes:
            e.tensor, e.sha256 = changes["tensor"], tensor_sha256(changes["tensor"])
        if "dtype" in changes:
            e.dtype = changes["dtype"]
    return lambda: setattr(e, "coord", old[0]) or setattr(e, "tensor", old[1]) or \
        setattr(e, "sha256", old[2]) or setattr(e, "dtype", old[3])


@pytest.mark.parametrize("fault,expect", [
    ({"layer": 3}, "metadata disagree"),
    ({"logical_position": "+1"}, "not processed by forward"),
    ({"batch_row": 1}, "after compaction"),
    ({"forward_index": 999}, "stale or foreign"),
    ({"attempt_id": "att_" + "f" * 24}, "cross-attempt"),
    ({"dtype": "bfloat16"}, "dtype"),
    ({"tensor": "short"}, "shape"),
])
def test_metadata_faults_are_detected(good, fault, expect):
    model, o, _other, m = good
    validate_capture(o.capture, m)
    key = [k for k in o.capture.captured_keys[1] if o.capture.sink.entry_meta(k)[0].phase == "decode"][-1]
    if fault.get("logical_position") == "+1":
        fault = {"logical_position": o.capture.sink.entry_meta(key)[0].logical_position + 1}
    if fault.get("tensor") == "short":
        fault = {"tensor": o.capture.vector(1, key[4])[:-1].clone()}
    restore = _mutate(o, key, **fault)
    try:
        with pytest.raises(CaptureIntegrityError, match=expect):
            validate_capture(o.capture, m)
    finally:
        restore()
    validate_capture(o.capture, m)


def test_padding_represented_as_primary_data_is_detected(good):
    _model, _o, other, _m = good
    m = manifest_for(other)
    assert other.capture.padding_columns > 0
    key = [k for k in other.capture.captured_keys[0] if other.capture.sink.entry_meta(k)[0].phase == "prefill"][0]
    restore = _mutate(other, key, tensor_column=0)
    try:
        with pytest.raises(CaptureIntegrityError, match="padding"):
            validate_capture(other.capture, m)
    finally:
        restore()


def test_duplicate_missing_cross_trace_plan_and_false_completeness_faults(good):
    _model, o, other, m = good
    cap = o.capture
    L0 = cap.captured_keys[0]
    cap.captured_keys[0] = L0 + [L0[0]]                             # duplicate coordinate
    with pytest.raises(CaptureIntegrityError, match="duplicate"):
        validate_capture(cap, m)
    cap.captured_keys[0] = L0[:-1]                                  # missing expected coordinate
    with pytest.raises(CaptureIntegrityError, match="false completeness"):
        validate_capture(cap, m)
    cap.captured_keys[0] = L0 + [other.capture.captured_keys[0][0]]  # contamination from another attempt
    with pytest.raises(CaptureIntegrityError, match="cross-attempt"):
        validate_capture(cap, m)
    cap.captured_keys[0] = L0
    with pytest.raises(CaptureIntegrityError, match="trace/attempt"):
        validate_capture(cap, manifest_for(other))                  # cross-trace binding
    with pytest.raises(CaptureIntegrityError, match="plan"):
        validate_capture(dataclasses.replace(cap, plan_sha256="0" * 64), m)
    # false completeness: a manifest cannot claim complete coverage with a declared failure removed
    data = m.to_dict()
    data["layers"][0]["captured"] = {"ranges": []}
    with pytest.raises(ValueError):
        CaptureManifest.model_validate(data)
    validate_capture(cap, m)


def test_post_norm_substitution_needs_an_independent_reference(good):
    """Metadata validation cannot see a numerically substituted tensor; the independent recompute does."""
    model, o, _other, m = good
    last = model.config.num_hidden_layers - 1
    key = [k for k in o.capture.captured_keys[last] if o.capture.sink.entry_meta(k)[0].phase == "decode"][0]
    pos = key[4]
    raw = o.capture.vector(last, pos)
    with torch.inference_mode():
        normed = model.model.norm(raw.unsqueeze(0))[0].clone()
    restore = _mutate(o, key, tensor=normed)
    try:
        validate_capture(o.capture, m)                            # structurally indistinguishable
        hs = recompute_hidden_states(model, o)
        v = o.capture.vector(last, pos)
        with torch.inference_mode():
            renormed = model.model.norm(v.unsqueeze(0))[0]
        assert not torch.allclose(renormed, hs[-1][pos], atol=1e-5)   # reference detects the substitution
    finally:
        restore()


def test_capture_observer_refuses_an_unauthorized_model():
    from transformers import LlamaConfig, LlamaForCausalLM

    rogue = LlamaForCausalLM(LlamaConfig(vocab_size=264, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                         num_attention_heads=2, num_key_value_heads=1))
    obs = OriginalActivationCapture(CaptureConfig(policy=capture_policy()))
    with pytest.raises(SafetyGateError):
        obs.attach(rogue, "xsess_test")
    assert decoder_hook_count(rogue) == 0 and obs.attached_hooks == 0
