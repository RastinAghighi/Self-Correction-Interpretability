"""M4 contract evolution (D-210): CaptureManifest v2 (observed dtype only when observed; structured observation-
failure evidence), ReasoningTrace v2 (truthful capture outcome), completion record v2, historical compatibility."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from selfcorr.contracts.capture import (CaptureManifest, ObservationFailureRecord, ActivationIndex,
                                        capture_validation_pending, check_index_against_manifest,
                                        check_manifest_against_trace)
from selfcorr.contracts.positions import PositionSet
from selfcorr.contracts.reasoning_trace import ReasoningTrace, from_legacy_generation_trace
from selfcorr.errors import SchemaError
from selfcorr.generation.natural import StoreIntegrityError, _check_completion_shape
from selfcorr.testing import target_builders as tb

TRACE_ID = "rtrace_" + "a" * 24
ATT = "att_" + "b" * 24


def _m(**over):
    return tb.manifest(trace_id=TRACE_ID, attempt_id=ATT, **over)


def _all_missing(prompt=4, processed=9):
    exp = PositionSet.span(prompt, prompt + processed)
    return {"captured": {L: PositionSet.empty() for L in range(4)},
            "failures": {L: [(exp, "sink_capacity_exhausted (observation failure 0)")] for L in range(4)}}


def test_v1_manifest_records_upgrade_unchanged():
    v1 = {**_m(), "schema_version": 1, "schema_name": "capture_manifest"}
    m = CaptureManifest.from_dict(v1)
    assert m.schema_version == 2 and m.captured_dtype == "bfloat16" and m.observation_failures == []
    assert CaptureManifest.from_dict(m.to_dict()) == m


def test_dtype_is_absent_only_when_nothing_was_observed():
    failed = _m(emitted=10, processed=9, **_all_missing(), captured_dtype=None, dtype_source="not_observed")
    m = CaptureManifest.model_validate(failed)
    assert m.capture_status == "failed" and m.captured_dtype is None
    assert "no eligible tensor was observed (no captured dtype)" in capture_validation_pending(m)
    empty = CaptureManifest.model_validate(_m(emitted=1, processed=0, captured_dtype=None,
                                               dtype_source="not_observed"))
    assert empty.capture_status == "not_applicable"
    with pytest.raises(ValidationError, match="observed tensor dtype is required"):
        CaptureManifest.model_validate(_m(captured_dtype=None, dtype_source="not_observed"))
    with pytest.raises(ValidationError, match="absent exactly when"):
        CaptureManifest.model_validate(_m(emitted=10, processed=9, **_all_missing(), captured_dtype=None))
    with pytest.raises(ValidationError, match="absent exactly when"):
        CaptureManifest.model_validate(_m(dtype_source="not_observed"))
    with pytest.raises(ValidationError, match="observed from the tensor"):
        CaptureManifest.model_validate(_m(dtype_source="declared"))
    with pytest.raises(SchemaError, match="observed no tensor"):
        check_index_against_manifest(ActivationIndex.model_validate(tb.index(CaptureManifest.model_validate(_m()))),
                                     m)


def test_observation_failure_records_are_structured_and_scoped():
    """Updated in M4.1 (C4): records carry their exact per-layer scope; ``layers``/``positions`` are its unions; an
    isolated record must match the shared isolation rules (the former version accepted any reason and any
    component for an isolated record whose model forward completed)."""
    scope = [{"layer": 1, "positions": PositionSet.span(10, 12)}, {"layer": 2, "positions": PositionSet.span(11, 12)}]
    iso = dict(classification="isolated_capture_only", stage="hook", reason="sink_capacity_exhausted",
               forward_id="xsess_x#3", forward_index=3, model_forward_completed=True, component_disabled="capture",
               layers=[1, 2], positions=PositionSet.span(10, 12), missing=scope)
    ObservationFailureRecord(**iso)
    for bad in ({"model_forward_completed": False}, {"stage": "cleanup"}, {"stage": "attach"},
                {"forward_index": None}, {"layers": [2, 1]}, {"layers": [1]}, {"positions": PositionSet.span(10, 13)},
                {"forward_id": "xsess_x#4"}, {"missing": [], "layers": [], "positions": PositionSet()},
                {"component_disabled": "layer"}):
        with pytest.raises(ValidationError):
            ObservationFailureRecord(**{**iso, **bad})
    ObservationFailureRecord(classification="unclassified", stage="cleanup", reason="hook_removal_failed")


def _trace(**over):
    bind = tb.binding("cq_" + "1" * 24, "lgrp_" + "2" * 24, "coll_" + "3" * 24, ATT, "training",
                      "rolemf_" + "4" * 24, "drel_" + "5" * 24)
    return tb.reasoning_trace(bind, **over)


def test_reasoning_trace_v2_states_and_v1_upgrade():
    v1 = {**_trace(), "schema_version": 1, "schema_name": "reasoning_trace"}
    t = ReasoningTrace.from_dict(v1)
    assert t.schema_version == 2 and t.activation_capture == "not_captured"
    cap = "cap_" + "6" * 24
    for state in ("captured", "partially_captured", "capture_failed", "no_expected_coordinates"):
        ReasoningTrace.model_validate({**_trace(), "activation_capture": state, "capture_manifest_ids": [cap]})
        with pytest.raises(ValidationError, match="exactly when"):
            ReasoningTrace.model_validate({**_trace(), "activation_capture": state})
    with pytest.raises(ValidationError, match="exactly when"):
        ReasoningTrace.model_validate({**_trace(), "capture_manifest_ids": [cap]})


def test_scientific_natural_trace_needs_an_attempted_capture_but_not_a_complete_one():
    from selfcorr.testing import builders as b

    base = {**_trace(), "model_revision": "a" * 40, "tokenizer_revision": "b" * 40,
            "provenance": b.scientific_provenance()}
    ReasoningTrace.model_validate({**base, "activation_capture": "capture_failed",
                                   "capture_manifest_ids": ["cap_" + "6" * 24]})
    with pytest.raises(ValidationError, match="simultaneously"):
        ReasoningTrace.model_validate(base)


def test_trace_capture_state_must_match_the_manifest():
    exp = PositionSet.span(4, 23)
    half = {L: PositionSet.span(4, 10) for L in range(4)}
    fails = {L: [(PositionSet.span(10, 23), "sink_capacity_exhausted (observation failure 0)")] for L in range(4)}
    from selfcorr.contracts.reasoning_trace import reasoning_trace_id
    tid = reasoning_trace_id(ATT)
    data = tb.manifest(trace_id=tid, attempt_id=ATT, emitted=20, processed=19, captured=half, failures=fails)
    m = CaptureManifest.model_validate(data)
    assert m.capture_status == "incomplete" and exp == m.expected_positions
    base = {**_trace(), "capture_manifest_ids": [m.capture_manifest_id]}
    check_manifest_against_trace(m, ReasoningTrace.model_validate({**base, "activation_capture":
                                                                  "partially_captured"}))
    with pytest.raises(SchemaError, match="never presented as captured"):
        check_manifest_against_trace(m, ReasoningTrace.model_validate({**base, "activation_capture": "captured"}))


def test_legacy_traces_never_claim_capture_states():
    from selfcorr.testing import builders as b

    legacy = from_legacy_generation_trace(b.make_trace())
    for state in ("partially_captured", "capture_failed", "no_expected_coordinates"):
        with pytest.raises(ValidationError):
            ReasoningTrace.model_validate({**legacy.to_dict(), "activation_capture": state})


def test_completion_record_versions():
    v1 = {"kind": "natural_generation_completion", "version": 1, "protocol_id": "p", "canonical_question_id": "c",
          "assignment_id": "a", "attempt_id": ATT, "attempt_number": 1, "trace_id": TRACE_ID, "trace_sha256": "x",
          "emitted_generated_tokens": 1, "processed_generated_tokens": 0, "termination": "eos",
          "prompt_token_sha256": "y", "generated_token_sha256": "z", "observation": "failed",
          "observation_failure_origin": None, "run_id": None, "batch_id": None, "session_id": None}
    _check_completion_shape(v1, ATT)
    with pytest.raises(StoreIntegrityError):                   # v1 never carries the M4 outcome
        _check_completion_shape({**v1, "observation": "isolated_failure"}, ATT)
    v2 = {**v1, "version": 2, "observation": "isolated_failure", "capture_plan_sha256": "p" * 64,
          "capture_manifest_id": "cap_" + "0" * 24, "capture_manifest_sha256": "m" * 64, "capture_status": "failed"}
    _check_completion_shape(v2, ATT)
    for bad in ({"capture_manifest_id": None}, {"version": 3}, {"extra": 1}):
        with pytest.raises(StoreIntegrityError):
            _check_completion_shape({**v2, **bad}, ATT)
    with pytest.raises(StoreIntegrityError):
        _check_completion_shape({k: v for k, v in v2.items() if k != "capture_status"}, ATT)
