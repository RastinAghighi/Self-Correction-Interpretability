"""M1 retention, computational-measurement and operation-readiness contracts (D-149, D-153, D-157, D-158).
Nothing is deleted, measured or authorized for real."""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from pydantic import ValidationError

from selfcorr.contracts import load_record
from selfcorr.contracts.compute import ComputeMeasurement
from selfcorr.contracts.operation_readiness import (INFRASTRUCTURE_STATUS, OPERATION_GATES, EvidenceBinding,
                                                    ExecutionAuthorization, GateEvidence, OperationContext,
                                                    evaluate_operation, prerequisite_closure)
from selfcorr.contracts.retention import RetentionRecord, check_retention_history
from selfcorr.errors import SchemaError
from selfcorr.storage.ids import artifact_id
from selfcorr.testing import builders as b
from selfcorr.testing import target_builders as tb

ART = "aidx_" + "a" * 24
SHA = "9" * 64


def _ret(**kw) -> RetentionRecord:
    return RetentionRecord.model_validate(tb.retention(ART, **kw))


def _decision(did, kind, *, day=10, evidence=()):
    return {"decision_id": did, "kind": kind, "decided_by": "project owner",
            "decided_at": (tb.T0 + timedelta(days=day)).isoformat(), "policy_id": "retention-policy",
            "policy_version": "1", "rationale": "review", "backup_evidence": list(evidence),
            # M1.1: release decisions state their scope (working copy vs last recoverable copy)
            "release_scope": "working_copy" if kind == "release_authorized" else None}


ARCHIVE = {"kind": "verified_archive_copy", "location_ref": "archive:cold/aidx", "copy_sha256": SHA,
           "verified_at": (tb.T0 + timedelta(days=9)).isoformat(), "verified_by": "storage audit"}
REPLAY = {"kind": "replay_capability", "location_ref": "trace:rtrace_x"}


# -- retention ------------------------------------------------------------------------------------------------------


def test_multiple_simultaneous_requirements_and_partial_completion():
    reqs = [tb.requirement("p1", "probe_training:P1", status="satisfied"),
            tb.requirement("p3", "probe_training:P3", status="satisfied"),
            tb.requirement("tmp", "temporal_context"), tb.requirement("sae", "sae_training")]
    r = _ret(requirements=reqs)
    assert [x.requirement_id for x in r.active_requirements] == ["tmp", "sae"] and not r.eligible_for_review
    with pytest.raises(ValidationError, match="are active"):
        _ret(requirements=reqs, decisions=[_decision("d1", "release_authorized", evidence=[ARCHIVE])])
    assert load_record(r.to_dict()) == r


def test_all_requirements_complete_only_permits_review_not_deletion():
    reqs = [tb.requirement(k, p, status="satisfied") for k, p in
            (("p1", "probe_training:P1"), ("p3", "probe_training:P3"), ("tmp", "temporal_context"),
             ("sae", "sae_training"))]
    r = _ret(requirements=reqs)
    assert r.eligible_for_review and not r.release_authorized and not r.deleted and r.current_decision is None
    kept = _ret(requirements=reqs, decisions=[_decision("d1", "retain")])
    assert kept.current_decision.kind == "retain" and not kept.release_authorized
    with pytest.raises(ValidationError, match="explicit release authorization"):
        _ret(requirements=reqs, decisions=[_decision("d1", "retain")],
             deletion={"decision_id": "d1", "status": "executed", "recorded_at": (tb.T0 + timedelta(days=11)).isoformat(),
                       "executed_by": "x"})


def test_release_authorization_needs_verified_backup_and_is_separate_from_deletion():
    reqs = [tb.requirement("p1", "probe_training:P1", status="satisfied")]
    with pytest.raises(ValidationError, match="verified backup or archive evidence"):
        _ret(requirements=reqs, decisions=[_decision("d1", "release_authorized")])
    with pytest.raises(ValidationError, match="not a backup of original activations"):
        _ret(requirements=reqs, decisions=[_decision("d1", "release_authorized", evidence=[REPLAY])])
    with pytest.raises(ValidationError, match="verified backup or archive evidence"):
        _ret(requirements=reqs, decisions=[_decision("d1", "release_authorized",
                                                     evidence=[{**ARCHIVE, "copy_sha256": "0" * 64}])])
    authorized = _ret(requirements=reqs, decisions=[_decision("d1", "release_authorized", evidence=[ARCHIVE])])
    assert authorized.release_authorized and not authorized.deleted      # authorization is not execution
    with pytest.raises(ValidationError, match="irreplaceable"):
        _ret(requirements=reqs, backup_required=False)
    with pytest.raises(ValidationError, match="verified archive evidence"):
        _ret(requirements=reqs, decisions=[_decision("d1", "archive")])


def test_retention_history_is_append_only():
    reqs = [tb.requirement("p1", "probe_training:P1"), tb.requirement("sae", "sae_training")]
    v1 = _ret(requirements=reqs)
    closed = [tb.requirement("p1", "probe_training:P1", status="satisfied"), reqs[1]]
    v2 = _ret(version=2, previous=v1.retention_record_id, requirements=closed)
    check_retention_history(v1, v2)
    v3 = _ret(version=3, previous=v2.retention_record_id, requirements=closed,
              decisions=[_decision("d1", "retain")])
    check_retention_history(v2, v3)
    with pytest.raises(SchemaError, match="was removed"):
        check_retention_history(v2, _ret(version=3, previous=v2.retention_record_id, requirements=closed[1:]))
    reopened = [tb.requirement("p1", "probe_training:P1"), reqs[1]]
    with pytest.raises(SchemaError, match="closed requirement"):
        check_retention_history(v2, _ret(version=3, previous=v2.retention_record_id, requirements=reopened))
    with pytest.raises(SchemaError, match="decisions were altered"):
        check_retention_history(v3, _ret(version=4, previous=v3.retention_record_id, requirements=closed))
    with pytest.raises(SchemaError, match="chain"):
        check_retention_history(v1, _ret(version=3, previous=v1.retention_record_id, requirements=reqs))


# -- compute measurements ---------------------------------------------------------------------------------------------


def _meas(**kw):
    data = {"cost_scope": "inference_time", "subject_kind": "generation_attempt", "subject_id": "att_" + "1" * 24,
            "metric": "prefill_duration", "quantity": "unknown", "value": None, "unit": "seconds",
            "measurement_scope": "prefill forward only", "provenance": b.provenance()}
    data.update(kw)
    data["measurement_id"] = artifact_id("compute_measurement", {
        "subject": [data["subject_kind"], data["subject_id"]], "metric": data["metric"], "scope": data["cost_scope"],
        "measurement_scope": data["measurement_scope"]})
    return ComputeMeasurement.model_validate(data)


def test_unknown_measurements_are_never_zero_and_units_are_checked():
    unknown = _meas()
    assert unknown.value is None and load_record(unknown.to_dict()) == unknown
    with pytest.raises(ValidationError, match="never zero"):
        _meas(value=0.0)
    with pytest.raises(ValidationError, match="timing method"):
        _meas(quantity="measured", value=1.2)
    assert _meas(quantity="measured", value=1.2, timing_method="cuda_event").value == 1.2
    with pytest.raises(ValidationError, match="state their basis"):
        _meas(quantity="estimated", value=3.0)
    with pytest.raises(ValidationError, match="not valid for"):
        _meas(metric="peak_gpu_memory", quantity="measured", value=1.0)
    cost = _meas(metric="monetary_cost", unit="currency", cost_scope="research_development", quantity="estimated",
                 estimation_basis="gpu hours x quoted price",
                 cost={"kind": "estimated", "amount": 12.5, "currency": "USD", "price_source": "quote 2026-12-01"})
    assert cost.cost.currency == "USD"
    with pytest.raises(ValidationError, match="currency and a source"):
        _meas(metric="monetary_cost", unit="currency", quantity="estimated", estimation_basis="x",
              cost={"kind": "estimated", "amount": 1.0})


# -- operation readiness ---------------------------------------------------------------------------------------------

CFG, REV = "c" * 64, "6a6f4aa4197940add57724a7707d069478df56b1"


# M1.1: evidence and authorization identifiers are content-derived and contexts carry the mandatory bindings,
# implementation version and execution scope; the helpers delegate to selfcorr.testing.target_builders.
# M8.1 (D-348): readiness now requires each record's supporting report to exist and be intact. These tests are about
# other rules, so every record gets an intact report; missing and modified reports: test_m81_evidence_integrity.py.
evaluate_operation = tb.with_intact_reports(evaluate_operation)


def _ev(op, req, kind, *, sci=True, track="target_shared_pool", status="passed", bound=None, **kw):
    return tb.readiness_evidence(op, req, kind, sci=sci, track=track, status=status, bound=bound, **kw)


def _auth(op, *, sci=True, track="target_shared_pool", bound=None):
    return tb.readiness_authorization(op, sci=sci, track=track, bound=bound)


def _ctx(op, track="target_shared_pool", **thresholds):
    return tb.readiness_context(op, track, **thresholds)


def _offline_ready():
    ev = [_ev("offline_infrastructure_tests", "contracts_implemented", "implementation", sci=False),
          _ev("offline_infrastructure_tests", "offline_suite", "offline_regression", sci=False)]
    return evaluate_operation(_ctx("offline_infrastructure_tests"), ev)


def test_offline_validation_is_engineering_only_never_scientific_authorization():
    rep = _offline_ready()
    assert rep["ready"] and rep["engineering_validated"] and not rep["scientifically_ready"]
    assert not rep["authorized_for_execution"]
    with pytest.raises(ValidationError, match="engineering operation"):
        _auth("offline_infrastructure_tests")


def _pretrained(evidence, auths=(), track="target_shared_pool"):
    offline = [_ev("offline_infrastructure_tests", "contracts_implemented", "implementation", sci=False, track=track),
               _ev("offline_infrastructure_tests", "offline_suite", "offline_regression", sci=False, track=track)]
    return evaluate_operation(_ctx("bounded_pretrained_validation", track), [*offline, *evidence], auths,
                              {"offline_infrastructure_tests": _ctx("offline_infrastructure_tests", track)})


def test_pretrained_validation_needs_scientific_evidence_and_explicit_authorization():
    # M3 migration (D-192): the scientific precondition is verified pinned model files (pinned_model_files_verified),
    # no longer the run's own capture-parity result (circular before M3).
    impl = _ev("bounded_pretrained_validation", "hf_generation_and_capture", "implementation", sci=False)
    parity = _ev("bounded_pretrained_validation", "pinned_model_files_verified", "pretrained_validation")
    rep = _pretrained([impl])
    assert not rep["ready"] and any("no evidence" in x for x in rep["blockers"])           # missing empirical evidence
    rep = _pretrained([impl, parity])
    assert rep["scientifically_ready"] and not rep["authorized_for_execution"]           # missing authorization
    assert any("authorization" in x for x in rep["blockers"])
    # M8 (D-338): the matching structural record is recognized but never authorizes execution by itself
    rep = _pretrained([impl, parity], [_auth("bounded_pretrained_validation")])
    assert rep["authorization_record_matches"] and not rep["authorized_for_execution"]
    synthetic = _ev("bounded_pretrained_validation", "pinned_model_files_verified", "pretrained_validation", sci=False)
    rep = _pretrained([impl, synthetic])
    assert not rep["ready"] and any("test-namespace or synthetic" in x for x in rep["blockers"])
    assert not _pretrained([impl, parity], [_auth("bounded_pretrained_validation", sci=False)])[
        "authorization_record_matches"]


def test_evidence_must_match_model_and_configuration():
    impl = _ev("bounded_pretrained_validation", "hf_generation_and_capture", "implementation", sci=False)
    other_model = _ev("bounded_pretrained_validation", "pinned_model_files_verified", "pretrained_validation",
                      bound={"config_sha256": CFG, "model_revision": "1" * 40})
    rep = _pretrained([impl, other_model])
    assert not rep["ready"] and any("model_revision" in x for x in rep["blockers"])
    other_cfg = _ev("bounded_pretrained_validation", "pinned_model_files_verified", "pretrained_validation",
                    bound={"config_sha256": "d" * 64, "model_revision": REV})
    assert not _pretrained([impl, other_cfg])["ready"]
    parity = _ev("bounded_pretrained_validation", "pinned_model_files_verified", "pretrained_validation")
    wrong_auth = _auth("bounded_pretrained_validation", bound={"config_sha256": "d" * 64, "model_revision": REV})
    assert not _pretrained([impl, parity], [wrong_auth])["authorization_record_matches"]
    with pytest.raises(ValidationError, match="has no"):
        _ev("bounded_pretrained_validation", "complete_verified_run", "empirical_execution")


def test_legacy_infrastructure_never_obtains_scientific_readiness():
    impl = _ev("bounded_pretrained_validation", "hf_generation_and_capture", "implementation", sci=False,
               track="legacy_slot_architecture")
    parity = _ev("bounded_pretrained_validation", "pinned_model_files_verified", "pretrained_validation",
                 track="legacy_slot_architecture")
    rep = _pretrained([impl, parity], [_auth("bounded_pretrained_validation", track="legacy_slot_architecture")],
                      track="legacy_slot_architecture")
    assert not rep["scientifically_ready"] and not rep["authorized_for_execution"]
    assert any("legacy slot architecture" in x for x in rep["blockers"])
    # legacy evidence cannot satisfy the target track either
    rep = _pretrained([impl, parity])
    assert not rep["ready"] and any("evidence from legacy_slot_architecture" in x for x in rep["blockers"])
    # M2: the slot registry/allocation are retired (historical) and the shared-pool engine is implemented offline;
    # still nothing is empirically or scientifically validated.
    assert set(INFRASTRUCTURE_STATUS.values()) <= {"legacy_operational", "legacy_retired_historical",
                                                   "target_contract_only", "target_offline_implemented",
                                                   "target_not_implemented"}
    assert not any("validated" in v or "scientific" in v for v in INFRASTRUCTURE_STATUS.values())


def test_unset_thresholds_block_and_cannot_be_passed():
    impl = _ev("global_dedup_release", "master_pool_engine", "implementation", sci=False)
    run = _ev("global_dedup_release", "complete_verified_run", "empirical_execution")
    approval = _ev("global_dedup_release", "dedup_thresholds", "methodological_approval")
    ctx = _ctx("global_dedup_release", near_duplicate_threshold=None, semantic_threshold=0.9)
    rep = evaluate_operation(ctx, [impl, run, approval], [_auth("global_dedup_release")],
                             {"offline_infrastructure_tests": _ctx("offline_infrastructure_tests")})
    assert not rep["ready"] and any("thresholds unset" in x for x in rep["blockers"])
    with pytest.raises(ValidationError, match="unset threshold"):
        _ev("global_dedup_release", "complete_verified_run", "empirical_execution",
            thresholds_applied={"near_duplicate_threshold": None})


def test_gates_are_operation_specific():
    for op in ("global_dedup_release", "research_role_assignment", "bounded_pretrained_validation",
               "original_activation_capture", "pilot_2k", "bulk_natural_generation", "supervised_corpus_release",
               "classifier_training"):
        assert not {"sae_training", "steering_evaluation"} & prerequisite_closure(op), op
    assert "steering_evaluation" in prerequisite_closure("sae_training")
    assert "global_dedup_release" in prerequisite_closure("research_role_assignment")
    assert "independent_judge_acceptance" in prerequisite_closure("supervised_corpus_release")
    assert "independent_judge_acceptance" not in prerequisite_closure("bounded_pretrained_validation")
    rep = evaluate_operation(_ctx("research_role_assignment"), [], [], {})
    assert "global_dedup_release" in rep["missing_prerequisites"]
    # M2 added two engineering operations (inventory inspection, synthetic fixture dedup); every other one is
    # scientific and needs explicit authorization.
    # M3 added two offline generation engineering operations (scripted fixtures, random-weight tiny models).
    engineering = {"offline_infrastructure_tests", "dataset_inventory_inspection", "synthetic_fixture_dedup",
                   "offline_scripted_generation", "offline_tiny_model_generation"}
    assert all(g.scientific == (g.operation not in engineering) for g in OPERATION_GATES.values())
