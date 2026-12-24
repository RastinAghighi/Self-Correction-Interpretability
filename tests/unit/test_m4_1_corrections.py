"""M4.1 independent-review corrections C1-C5 (unit level; C6 and the collection-level parts of C1, C4.3 and C5 are in
tests/end_to_end/test_m4_1_collection_corrections.py).

INJECTED faults are marked; the model and generation are actual random-weight tiny CPU executions.
"""

from __future__ import annotations

import dataclasses
import json
from importlib.util import find_spec

import pytest
from pydantic import ValidationError

if find_spec("torch"):  # tests that use it ask for needs_torch or needs_models
    import torch

from selfcorr.activations.capture import (BoundedCaptureSink, CaptureConfig, CaptureIntegrityError,
                                          OriginalActivationCapture, SinkCapacityExceeded, SinkWriteRejected,
                                          StagedDataModified, tensor_sha256, validate_capture)
from selfcorr.contracts.capture import (ISOLATED_FAILURE_RULES, ISOLATED_REASONS, CaptureManifest,
                                        ObservationFailureRecord, failure_forward_problems)
from selfcorr.contracts.positions import PositionSet
from selfcorr.errors import SafetyGateError
from selfcorr.generation.engine import TransformersExecutor

if find_spec("numpy"):  # reached through the dedup engine: tests that use these ask for needs_numpy
    from selfcorr.testing.capture_fixtures import manifest_for, requests, run_capture, run_session, tiny
    from selfcorr.testing.generation_fixtures import capture_policy


@pytest.fixture(scope="module")
def m4(needs_models):
    return tiny("tiny_llama_4l")


def _eos_never(model, tok, reqs):
    ref = run_session(model, tok, reqs)
    used = {t for o in ref.outcomes for t in o.generated_token_ids}
    return [next(t for t in range(model.config.vocab_size) if t not in used and t != tok.pad_token_id)]


def _observer(**kw):
    cfg = CaptureConfig(policy=kw.pop("policy", None) or capture_policy(),
                        **{k: kw.pop(k) for k in list(kw) if k.startswith("max_")})
    return OriginalActivationCapture(cfg, sink=BoundedCaptureSink(max_vectors=cfg.max_vectors,
                                                                 max_bytes=cfg.max_bytes, reject=kw.get("reject")))


def _assert_unclassified_anomaly(run, forward_index):
    for o in run.outcomes:
        assert o.termination == "error" and o.failure_reason == "capture_failure"
        assert o.failure_origin == "observer_after_forward" and o.observation == "failed"
        assert o.generated_token_ids == []                       # an interrupted generation is never a trace
        fs = [f for f in o.capture.failures if f["reason"] == "decoder_invocation_anomaly"]
        assert len(fs) == 1 and len(o.capture.failures) == 1     # recorded once (not again by abort_forward)
        f = fs[0]
        assert (f["classification"], f["stage"], f["forward_index"]) == ("unclassified", "after_forward",
                                                                         forward_index)
        assert f["model_forward_completed"] is True and f["component_disabled"] == "none"
    (ff,) = run.summary.failures
    assert ff.origin == "observer_after_forward" and ff.forward_index == forward_index


# == C1: unexplained decoder invocation anomalies are unclassified =====================================================


def test_c1_duplicate_observer_invocation_fails_closed(m4):
    model, tok = m4
    obs = _observer()
    orig_attach = obs.attach

    def attach(model_, sid):                                     # INJECTED: layer 2 observer fires twice per forward
        orig_attach(model_, sid)
        obs._handles.append(model_.model.layers[2].register_forward_hook(obs._hook(2)))
    obs.attach = attach
    run = run_session(model, tok, requests([[20, 21, 22]], cap=4), observer=obs, catch=True)
    _assert_unclassified_anomaly(run, 0)
    assert "fired 2 times" in run.outcome(0).capture.failures[0]["error"]


def test_c1_missing_observer_invocation_preserves_earlier_captures(m4):
    model, tok = m4
    reqs = requests([[15, 16, 17], [18, 19]], cap=5)
    obs = _observer()
    orig = obs.after_forward

    def after(ctx):
        out = orig(ctx)
        if ctx.forward_index == 1:
            obs._handles[0].remove()                             # INJECTED: the layer-0 observer disappears
        return out
    obs.after_forward = after
    run = run_session(model, tok, reqs, observer=obs, catch=True)
    _assert_unclassified_anomaly(run, 2)
    for o in run.outcomes:
        P = len(o.prompt_token_ids)
        f = o.capture.failures[0]
        assert {L: o.capture.captured_positions(L).positions() for L in range(4)} == {L: [P] for L in range(4)}
        assert f["quarantined"] == {1: [P + 1], 2: [P + 1], 3: [P + 1]}     # staged in the anomalous forward
        assert f["missing"] == {L: [P + 1] for L in range(4)}
        assert o.emitted_before_failure == 2 and o.processed_before_failure == 1
        ev = o.capture.evidence()
        assert ev["processed_positions"] == PositionSet.span(0, P + 1).model_dump(mode="json")
        assert ev["unresolved_positions"] == PositionSet.span(P + 1, P + 2).model_dump(mode="json")
    assert obs.sink.stats()["finalized"] == 8 and not obs.sink.verify()


def _swap_layers_at(model, forward_index, blocks_fn):
    """INJECTED execution anomaly: for one model call, the model runs a different list of decoder blocks; the model
    forward itself returns normally."""
    calls = {"n": 0}
    real = model.model.layers

    def pre(module, args, kwargs):
        if calls["n"] == forward_index:
            module.model.layers = torch.nn.ModuleList(blocks_fn(list(real)))
        calls["n"] += 1

    def post(module, args, kwargs, output):
        module.model.layers = real
    return [model.register_forward_pre_hook(pre, with_kwargs=True),
            model.register_forward_hook(post, with_kwargs=True)], real


@pytest.mark.parametrize("variant,blocks_fn", [
    ("skipped_block", lambda b: b[:3]),                          # decoder block 3 never executes
    ("repeated_block", lambda b: [b[0], b[1], b[1], b[2]]),      # block 1 twice (cache index reuse), block 3 never
])
def test_c1_actual_decoder_block_execution_anomaly_is_not_accepted(m4, variant, blocks_fn):
    model, tok = m4
    reqs = requests([[23, 24, 25]], cap=6)
    handles, real = _swap_layers_at(model, 2, blocks_fn)
    try:
        run = run_session(model, tok, reqs, observer=_observer(), catch=True)
    finally:
        for h in handles:
            h.remove()
        model.model.layers = real
    o = run.outcome(0)
    # model.forward RETURNED normally in both variants; only the invocation check reveals the non-compliant execution
    _assert_unclassified_anomaly(run, 2)
    assert ("3: 0" in o.capture.failures[0]["error"]) if variant == "skipped_block" else         ("layer 1 hook fired 2 times" in o.capture.failures[0]["error"])
    P = 3
    assert {L: o.capture.captured_positions(L).positions() for L in range(4)} == {L: [P] for L in range(4)}


def test_c1_invocation_check_continues_after_capture_was_disabled(m4):
    """Capacity exhaustion disables the capture (isolated); a LATER invocation anomaly must still fail closed."""
    model, tok = m4
    reqs = requests([[26, 27, 28]], cap=8)
    eos = _eos_never(model, tok, reqs)
    obs = _observer(max_vectors=6)                               # forward 1 fits (4), forward 2 exhausts at layer 2
    orig = obs.after_forward

    def after(ctx):
        out = orig(ctx)
        if ctx.forward_index == 3:
            obs._handles[2].remove()                             # INJECTED: after capture was disabled
        return out
    obs.after_forward = after
    run = run_session(model, tok, reqs, observer=obs, eos=eos, catch=True)
    o = run.outcome(0)
    assert o.termination == "error" and o.failure_origin == "observer_after_forward" and o.observation == "failed"
    assert [f["reason"] for f in o.capture.failures] == ["sink_capacity_exhausted", "decoder_invocation_anomaly"]
    assert o.capture.failures[1]["forward_index"] == 4


def test_c1_staged_copy_mutation_stays_isolated_because_it_is_confined_to_the_sink(m4):
    model, tok = m4
    reqs = requests([[12, 13, 14]], cap=6)
    eos = _eos_never(model, tok, reqs)
    obs = _observer()
    orig = obs.after_forward

    def after(ctx):
        if ctx.forward_index == 2:                               # INJECTED: the sink's own copy is modified
            next(iter(obs.sink._staged[ctx.forward_id].values())).tensor.add_(1.0)
        return orig(ctx)
    obs.after_forward = after
    o = run_session(model, tok, reqs, observer=obs, eos=eos).outcome(0)
    assert o.observation == "isolated_failure" and o.termination != "error"
    m = manifest_for(o)
    (f,) = m.observation_failures
    assert (f.classification, f.reason, f.stage) == ("isolated_capture_only", "staged_data_modified", "finalization")
    assert [x.layer for x in f.quarantined] == [0, 1, 2, 3] and f.quarantined_coordinates == 4
    validate_capture(o.capture, m)


# == C2: the capture plan is frozen at the execution boundary ==========================================================


@pytest.mark.usefixtures("needs_numpy")
def test_c2_mutating_the_original_layer_list_has_no_effect():
    layers = [0, 2]
    pol = capture_policy(layers=layers)
    cfg = CaptureConfig(policy=pol)
    plan = cfg.plan_sha256(4, 64)
    layers.append(3)
    pol.layers.append(3)                                         # the caller's own policy object (nested list)
    assert cfg.layers(4) == [0, 2] and cfg.selection.layers == (0, 2) and cfg.plan_sha256(4, 64) == plan
    exposed = cfg.policy
    exposed.layers.append(3)                                     # an exposed copy, not the bound snapshot
    assert cfg.policy.layers == [0, 2] and cfg.plan_sha256(4, 64) == plan
    for name, value in (("max_vectors", 1), ("_policy_json", "{}"), ("policy", pol)):
        with pytest.raises(AttributeError):
            setattr(cfg, name, value)


def test_c2_mutation_after_executor_construction_never_reaches_execution(m4):
    model, tok = m4
    pol = capture_policy(layers=[0, 2])
    ex = TransformersExecutor(model, tok, precision="fp32", model_id="tiny_llama_4l", model_revision=None,
                              tokenizer_revision=None, capture=CaptureConfig(policy=pol))
    plan = ex.capture_plan_sha256
    pol.layers.append(3)                                         # INJECTED: caller mutates its policy after binding
    ex.capture.policy.layers.append(1)                           # INJECTED: and an object exposed by the executor
    for name in ("capture", "capture_plan_sha256", "capture_policy_id", "capture_sink"):
        with pytest.raises(AttributeError):
            setattr(ex, name, None)
    (o,) = ex.execute(requests([[30, 31, 32]], cap=3))
    assert ex.capture_plan_sha256 == plan == o.capture.plan_sha256
    assert sorted(o.capture.captured_keys) == [0, 2] and o.capture.layers == [0, 2]


def test_c2_a_changed_effective_plan_is_refused_before_any_forward(m4):
    model, tok = m4
    ex = TransformersExecutor(model, tok, precision="fp32", model_id="tiny_llama_4l", model_revision=None,
                              tokenizer_revision=None, capture=CaptureConfig(policy=capture_policy(layers=[0, 2])))
    forwards = []
    h = model.register_forward_pre_hook(lambda *a: forwards.append(1))
    try:
        other = CaptureConfig(policy=capture_policy(layers=[1]))
        object.__setattr__(ex.capture, "_policy_json", other._policy_json)   # INJECTED: bypasses immutability
        with pytest.raises(SafetyGateError, match="bound before execution"):
            ex.execute(requests([[30, 31, 32]], cap=3))
        # the observer itself also refuses a plan that differs from the bound one, before hooks or forwards
        obs = OriginalActivationCapture(CaptureConfig(policy=capture_policy()), expected_plan_sha256="0" * 64)
        run = run_session(model, tok, requests([[30, 31, 32]], cap=3), observer=obs, catch=True)
        assert run.outcome(0).failure_origin == "observer_attach" and "bound before execution" in run.outcome(0).error
    finally:
        h.remove()
    assert forwards == [] and obs.attached_hooks == 0


# == C3: every consequential coordinate is cross-checked ===============================================================


@pytest.fixture()
def good(m4):
    model, tok = m4
    reqs = requests([[44, 45, 46], [47, 48, 49, 50, 51]], cap=6)
    run = run_capture(model, tok, reqs, eos=_eos_never(model, tok, reqs),
                      policy=capture_policy(scope="prompt_and_generated_processed"))
    o = run.outcome(1)
    return o, manifest_for(o)


def _mutate(o, key, **changes):
    e = o.capture.sink._finalized[key]
    old = e.coord
    e.coord = dataclasses.replace(e.coord, **changes)
    return lambda: setattr(e, "coord", old)


@pytest.mark.parametrize("field,value,expect", [
    ("generated_index", "+1", "generated index"),
    ("generated_index", "prompt-none", "generated index"),
    ("assignment_id", "coll_" + "f" * 24, "assignment"),
    ("cache_column", "+1", "cache column"),
    ("phase", "flip", "phase"),
])
def test_c3_structurally_valid_tensor_with_corrupted_identity_is_rejected(good, field, value, expect):
    o, m = good
    validate_capture(o.capture, m, assignment_id=o.capture.assignment_id)
    keys = o.capture.captured_keys[1]
    if value == "prompt-none":
        key = [k for k in keys if o.capture.sink.entry_meta(k)[0].phase == "prefill"][0]
        value = 0                                                # a prompt position must have no generated index
    else:
        key = [k for k in keys if o.capture.sink.entry_meta(k)[0].phase == "decode"][-1]
        c = o.capture.sink.entry_meta(key)[0]
        if value == "+1":
            value = getattr(c, field) + 1
        elif value == "flip":
            value = "prefill"
    restore = _mutate(o, key, **{field: value})
    try:
        with pytest.raises(CaptureIntegrityError, match=expect):
            validate_capture(o.capture, m)
    finally:
        restore()
    validate_capture(o.capture, m)


def test_c3_attempt_assignment_prompt_length_and_accounting_are_bound(good):
    o, m = good
    with pytest.raises(CaptureIntegrityError, match="assignment"):
        validate_capture(o.capture, m, assignment_id="coll_" + "e" * 24)
    assert m.prompt_token_count == len(o.prompt_token_ids) == o.capture.prompt_tokens
    # the forwards the capture observed must account for exactly the manifest's processed tokens
    fwd = o.capture.forwards
    o.capture.forwards = fwd[:-1]
    try:
        with pytest.raises(CaptureIntegrityError, match="processed-token accounting|not a completed forward"):
            validate_capture(o.capture, m)
    finally:
        o.capture.forwards = fwd
    pt = o.capture.prompt_tokens
    o.capture.prompt_tokens = pt + 1
    try:
        with pytest.raises(CaptureIntegrityError, match="prompt length"):
            validate_capture(o.capture, m)
    finally:
        o.capture.prompt_tokens = pt
    validate_capture(o.capture, m)


# == C4: one shared isolation policy; exact attribution ================================================================


def test_c4_runtime_contract_and_acceptance_share_one_isolation_policy():
    from selfcorr.activations import capture as cap_mod

    assert cap_mod.ISOLATED_REASONS is ISOLATED_REASONS == frozenset(ISOLATED_FAILURE_RULES)
    assert {SinkCapacityExceeded.reason, SinkWriteRejected.reason, StagedDataModified.reason} == ISOLATED_REASONS
    assert "staging_validation_failed" not in ISOLATED_REASONS and "decoder_invocation_anomaly" not in ISOLATED_REASONS


_ISO = dict(classification="isolated_capture_only", stage="hook", reason="sink_capacity_exhausted",
            forward_id="xsess_a#3", forward_index=3, model_forward_completed=True, component_disabled="capture",
            layers=[2], positions=PositionSet.span(5, 6), missing=[{"layer": 2, "positions": PositionSet.span(5, 6)}])


@pytest.mark.parametrize("bad", [
    {"stage": "model_forward", "reason": "model_forward_failed"},                # the reviewer's example
    {"stage": "model_forward", "reason": "model_forward_failed", "classification": "unclassified",
     "component_disabled": "none"},                                            # model failed: not completed
    {"reason": "staging_validation_failed"},                                    # no longer isolated (C1)
    {"reason": "decoder_invocation_anomaly", "stage": "after_forward"},
    {"reason": "something_new"},                                                # unknown isolated reason
    {"reason": "staged_data_modified"},                                         # wrong stage for that reason
    {"reason": "sink_write_rejected"},                                          # disables a layer, not the capture
    {"forward_id": None, "forward_index": None},                                # in-forward failure without forward
    {"forward_id": "xsess_a#4"},                                                # id/index disagree
    {"forward_id": "no-index"},
    {"stage": "after_forward"},
    {"classification": "unclassified"},                                         # unclassified never disables
    {"missing": [], "layers": [], "positions": PositionSet()},                  # isolated but explains nothing
])
def test_c4_contradictory_failure_records_are_rejected(bad):
    ObservationFailureRecord(**_ISO)
    with pytest.raises(ValidationError):
        ObservationFailureRecord(**{**_ISO, **bad})


def test_c4_layer_disabling_failure_is_scoped_to_one_layer():
    rec = {**_ISO, "reason": "sink_write_rejected", "component_disabled": "layer"}
    ObservationFailureRecord(**rec)
    with pytest.raises(ValidationError, match="exactly one layer"):
        ObservationFailureRecord(**{**rec, "layers": [1, 2], "missing": [
            {"layer": 1, "positions": PositionSet.span(5, 6)}, {"layer": 2, "positions": PositionSet.span(5, 6)}]})


@pytest.fixture()
def capacity_manifest(m4):
    model, tok = m4
    reqs = requests([[5, 6, 7]], cap=8)
    obs = _observer(max_vectors=10)
    o = run_session(model, tok, reqs, observer=obs, eos=_eos_never(model, tok, reqs)).outcome(0)
    m = manifest_for(o)
    validate_capture(o.capture, m)
    assert not failure_forward_problems(m)
    return o, m


def _edit(m, fn):
    data = json.loads(m.to_json())
    fn(data)
    return data


def test_c4_attribution_is_exact_per_layer_not_a_product_of_unions(capacity_manifest):
    _o, m = capacity_manifest
    (f,) = m.observation_failures
    assert [(x.layer, x.positions.positions()) for x in f.missing] == \
        [(0, [6, 7, 8, 9]), (1, [6, 7, 8, 9]), (2, [5, 6, 7, 8, 9]), (3, [5, 6, 7, 8, 9])]
    # the union (layers 0-3 x positions 5-9) would claim layer 0/1 position 5, which was finalized
    assert f.layers == [0, 1, 2, 3] and f.positions.positions() == [5, 6, 7, 8, 9]
    cov = {c.layer: c for c in m.layers}
    assert 5 in cov[0].captured.positions() and all(cf.observation_failure == 0 for c in m.layers
                                                     for cf in c.failures)

    def product(d):                              # claim the Cartesian product in the record's scope
        d["observation_failures"][0]["missing"] = [{"layer": L, "positions": {"ranges": [[5, 10]]}}
                                                   for L in range(4)]
    with pytest.raises(ValidationError, match="scope differs"):
        CaptureManifest.model_validate(_edit(m, product))


@pytest.mark.parametrize("damage,expect", [
    ("dangling_reference", "does not exist"),
    ("reason_mismatch", "differs from observation failure"),
    ("unreferenced_missing", "reference no observation failure"),
    ("claims_finalized", "captured and failed|scope differs"),
    ("double_attribution", "attributed twice"),
])
def test_c4_inconsistent_attribution_is_rejected_by_the_contract(capacity_manifest, damage, expect):
    _o, m = capacity_manifest

    def fn(d):
        L2 = d["layers"][2]["failures"][0]
        if damage == "dangling_reference":
            L2["observation_failure"] = 5
        elif damage == "reason_mismatch":
            L2["reason"] = "sink_write_rejected"
        elif damage == "unreferenced_missing":
            L2["observation_failure"] = None
        elif damage == "claims_finalized":
            d["layers"][0]["failures"][0]["positions"] = {"ranges": [[5, 10]]}
        elif damage == "double_attribution":
            d["layers"][2]["failures"].append(dict(L2))
    with pytest.raises(ValidationError, match=expect):
        CaptureManifest.model_validate(_edit(m, fn))


def test_c4_disabled_component_and_forward_attribution_are_checked(capacity_manifest):
    _o, m = capacity_manifest

    def captured_after_disable(d):               # layer 0 position 7 "captured" after capture was disabled
        d["layers"][0]["captured"] = {"ranges": [[3, 6], [7, 8]]}
        d["layers"][0]["failures"][0]["positions"] = {"ranges": [[6, 7], [8, 10]]}
        d["observation_failures"][0]["missing"][0]["positions"] = {"ranges": [[6, 7], [8, 10]]}
    bad = CaptureManifest.model_validate(_edit(m, captured_after_disable))    # contract-valid in isolation...
    assert any("captured after failure 0 disabled" in p for p in failure_forward_problems(bad))   # ...not here

    def earlier_forward(d):                      # the failure (forward 3) claims position 4 (forward 2)
        d["layers"][3]["captured"] = {"ranges": [[3, 4]]}
        d["layers"][3]["failures"][0]["positions"] = {"ranges": [[4, 10]]}
        d["observation_failures"][0]["missing"][3]["positions"] = {"ranges": [[4, 10]]}
        d["observation_failures"][0]["positions"] = {"ranges": [[4, 10]]}
        d["capture_status"] = "incomplete"
    bad = CaptureManifest.model_validate(_edit(m, earlier_forward))
    assert any("of earlier forwards" in p for p in failure_forward_problems(bad))


def test_c4_a_failure_that_affected_no_expected_coordinate_is_legitimate(m4):
    model, tok = m4
    o = run_capture(model, tok, requests([[1, 2, 3]], cap=3)).outcome(0)
    m = manifest_for(o)
    rec = ObservationFailureRecord(classification="unclassified", stage="cleanup", reason="hook_removal_failed")
    ok = CaptureManifest.model_validate({**json.loads(m.to_json()), "observation_failures": [
        rec.model_dump(mode="json")]})
    assert ok.capture_status == "complete" and not failure_forward_problems(ok)


# == C5: interrupted attempts keep detailed evidence ===================================================================


def test_c5_interrupted_attempt_evidence_is_per_layer_and_json_durable(m4):
    model, tok = m4
    obs = _observer()
    orig, calls = obs.sink.stage, {"n": 0}

    def stage(*a, **k):                                          # INJECTED: unclassified failure at forward 2 layer 1
        calls["n"] += 1
        if calls["n"] == 6:
            raise RuntimeError("injected")
        return orig(*a, **k)
    obs.sink.stage = stage
    o = run_session(model, tok, requests([[60, 61, 62, 63]], cap=6), observer=obs, catch=True).outcome(0)
    ev = json.loads(json.dumps(o.capture.evidence()))           # survives JSON (the attempt record)
    obs.sink.release()                                           # no in-process object needed afterwards
    ps = PositionSet.model_validate
    assert {L: ps(v).positions() for L, v in ev["captured_by_layer"].items()} == {str(L): [4] for L in range(4)}
    (f,) = ev["failures"]
    assert f["classification"] == "unclassified" and f["stage"] == "hook" and f["forward_index"] == 2
    assert {L: ps(v).positions() for L, v in f["missing_by_layer"].items()} == {str(L): [5] for L in range(4)}
    assert {L: ps(v).positions() for L, v in f["quarantined_by_layer"].items()} == {"0": [5]}
    assert ps(ev["processed_positions"]).positions() == list(range(5))
    assert ps(ev["unresolved_positions"]).positions() == [5]       # attempted, never assumed processed
    assert ev["unresolved_forwards"][0]["status"].startswith("aborted")


# == latent M4 defect found during C4 testing: completion binding without a manifest ===================================


def test_v2_completion_binds_the_plan_and_omits_the_manifest_only_for_a_failed_observation():
    from selfcorr.generation.natural import StoreIntegrityError, _check_completion_shape

    att = "att_" + "b" * 24
    base = {"kind": "natural_generation_completion", "version": 2, "protocol_id": "p", "canonical_question_id": "c",
            "assignment_id": "a", "attempt_id": att, "attempt_number": 1, "trace_id": "t", "trace_sha256": "x",
            "emitted_generated_tokens": 1, "processed_generated_tokens": 0, "termination": "eos",
            "prompt_token_sha256": "y", "generated_token_sha256": "z", "observation": "failed",
            "observation_failure_origin": None, "run_id": None, "batch_id": None, "session_id": None,
            "capture_plan_sha256": "p" * 64, "capture_manifest_id": None, "capture_manifest_sha256": None,
            "capture_status": None}
    _check_completion_shape(base, att)                           # no consistent manifest could be built
    for bad in ({"observation": "isolated_failure"}, {"observation": "complete"}, {"capture_plan_sha256": None},
                {"capture_manifest_id": "cap_" + "0" * 24}, {"capture_status": "failed"}):
        with pytest.raises(StoreIntegrityError):
            _check_completion_shape({**base, **bad}, att)
