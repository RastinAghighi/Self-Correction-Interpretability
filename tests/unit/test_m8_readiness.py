"""M8 readiness: noncircular validation runs, conflicting evidence, transitive identities (D-334..D-337).

Records are synthetic claims in contract form; nothing here is evidence about a real run."""

from __future__ import annotations

import itertools

import pytest

from selfcorr.contracts.operation_readiness import (OPERATION_GATES, evaluate_operation, prerequisite_closure,
                                                    transitive_identity_conflicts)
from selfcorr.testing import target_builders as tb

# M8.1 (D-348): readiness now requires each record's supporting report to exist and be intact. These tests are about
# other rules, so every record gets an intact report; missing and modified reports: test_m81_evidence_integrity.py.
evaluate_operation = tb.with_intact_reports(evaluate_operation)
BOUND = {**tb.READINESS_BOUND, "inventory_sha256": "1" * 64, "verifier_config_sha256": "2" * 64}
OTHER = {**BOUND, "model_id": "another_model", "model_revision": "1" * 40}
OFFLINE = ("implementation", "offline_regression")
# TV-I2.3: a multi-metric record additionally counts only while its verdict can be derived again from live evidence. That
# rule has its own tests (test_tv_i23_gate.py); here it is replaced, visibly, by a stand-in.
pytestmark = pytest.mark.usefixtures("derivable_qualification")
RUNS = {"execution_configuration_validation": ("multi_metric_numerics", "pilot_2k"),
        "human_annotation_calibration": ("calibration_round", "judge_development"),
        "judge_development": ("development_benchmark", "independent_judge_acceptance"),
        "independent_judge_acceptance": ("acceptance_run", "supervised_corpus_release"),
        "target_storage_validation": ("storage_round_trip", "original_activation_capture")}


def record(op, req, *, status="passed", bound=None, **kw):
    data = {}
    if req.threshold_keys:
        data["thresholds_applied"] = {k: 0.8 for k in req.threshold_keys}
    if req.comparisons:
        data["measurements"] = {c.measurement_key: 0.5 if status == "passed" else 0.9 for c in req.comparisons}
    return tb.readiness_evidence(op, req.requirement_id, req.kind, sci=req.kind not in OFFLINE, status=status,
                                 bound=bound or BOUND, **{**data, **kw})


def req_of(op, rid):
    g = OPERATION_GATES[op]
    return next(r for r in (*g.requirements, *g.results) if r.requirement_id == rid)


def everything(skip=(), bounds=None):
    return [record(g.operation, r, bound=(bounds or {}).get(g.operation)) for g in OPERATION_GATES.values()
            for r in (*g.requirements, *g.results) if r.kind != "authorization"
            and (g.operation, r.requirement_id) not in skip]


def contexts(bounds=None, **over):
    return {op: tb.readiness_context(op, bound=(bounds or {}).get(op, BOUND), **over.get(op, {}), **{
        k: 0.8 for r in (*g.requirements, *g.results) for k in r.threshold_keys}) for op, g in OPERATION_GATES.items()}


@pytest.mark.parametrize("op", sorted(RUNS))
def test_a_validation_run_never_needs_its_own_result_but_every_dependent_does(op):
    rid, dependent = RUNS[op]
    c = contexts()
    assert rid not in {r.requirement_id for r in OPERATION_GATES[op].requirements}
    run = evaluate_operation(c[op], everything(skip={(op, rid)}), (), c)
    assert run.ready and run.result_state == "not_performed" and not run.authorized_for_execution
    after = evaluate_operation(c[dependent], everything(skip={(op, rid)}), (), c)
    assert not after.ready and op in after.missing_prerequisites
    assert any(op in b and "not_performed" in b for b in after.blockers)
    failed = [*everything(skip={(op, rid)}), record(op, req_of(op, rid), status="failed")]
    assert evaluate_operation(c[op], failed, (), c).result_state == "failed"
    assert not evaluate_operation(c[dependent], failed, (), c).ready
    assert evaluate_operation(c[dependent], everything(), (), c).ready


def test_no_operation_depends_on_itself_and_legitimate_prerequisites_are_kept():
    for op, g in OPERATION_GATES.items():
        assert op not in prerequisite_closure(op)
        assert not {r.requirement_id for r in g.results} & {r.requirement_id for r in g.requirements}
    needed = {op: {r.requirement_id for r in g.requirements} for op, g in OPERATION_GATES.items()}
    assert "acceptance_labels" in needed["independent_judge_acceptance"]
    assert "acceptance_thresholds" in needed["independent_judge_acceptance"]
    assert "pretrained_capture_parity" in needed["original_activation_capture"]
    assert "production_readiness_checkpoint" in needed["global_dedup_execution"]                  # D-185
    assert "independent_judge_acceptance" not in prerequisite_closure("pilot_2k")                   # D-281, D-247
    assert "independent_judge_acceptance" in prerequisite_closure("supervised_corpus_release")
    for later in ("sae_training", "steering_evaluation", "final_scientific_evaluation"):
        assert later not in prerequisite_closure("pilot_2k") | prerequisite_closure("classifier_training")


def test_an_unresolved_failure_blocks_whatever_the_order():
    op, rid = "bounded_pretrained_validation", "pinned_model_files_verified"
    c = contexts()
    base = everything(skip={(op, rid)})
    ok, bad = record(op, req_of(op, rid)), record(op, req_of(op, rid), status="failed", procedure="second check")
    reports = [evaluate_operation(c[op], [*base, *p], (), c) for p in itertools.permutations([ok, bad])]
    for r in reports:
        assert not r.ready and r.conflicts == [{"requirement_id": rid, "failed": [bad.evidence_id],
                                                "passed": [ok.evidence_id]}]
    assert reports[0].report_sha256 == reports[1].report_sha256
    newer = record(op, req_of(op, rid), procedure="third check", evidence_date="2026-12-20")
    assert not evaluate_operation(c[op], [*base, ok, bad, newer], (), c).ready      # a newer pass erases nothing
    assert evaluate_operation(c[op], [*base, ok], (), c).ready


def test_a_failure_of_another_context_is_not_a_conflict():
    op, rid = "bounded_pretrained_validation", "pinned_model_files_verified"
    c = contexts()
    elsewhere = record(op, req_of(op, rid), status="failed", bound={**BOUND, "config_sha256": "d" * 64})
    assert evaluate_operation(c[op], [*everything(), elsewhere], (), c).ready


def test_a_conflict_in_a_prerequisite_result_blocks_the_dependent():
    op, rid = "execution_configuration_validation", "multi_metric_numerics"
    c = contexts()
    ev = [*everything(), record(op, req_of(op, rid), status="failed")]
    assert evaluate_operation(c[op], ev, (), c).result_state == "conflicting"
    r = evaluate_operation(c["pilot_2k"], ev, (), c)
    assert not r.ready and any("conflicting" in b for b in r.blockers)


def test_identities_must_agree_through_operations_that_do_not_bind_them():
    upstream = ("bulk_natural_generation", "pilot_2k", "original_activation_capture",
                "execution_configuration_validation", "bounded_pretrained_validation")
    bounds = {op: OTHER for op in upstream}
    c = contexts(bounds)
    # every direct pair agrees: the corpus release between them binds no model at all
    assert "model_id" not in OPERATION_GATES["supervised_corpus_release"].required_bindings
    r = evaluate_operation(c["classifier_training"], everything(bounds=bounds), (), c)
    assert not r.ready
    assert any("subject model_id differs" in b and "bulk_natural_generation" in b for b in r.blockers)
    same = contexts()
    assert evaluate_operation(same["classifier_training"], everything(), (), same).ready


def test_the_annotation_judge_is_not_the_subject_model():
    bounds = {op: OTHER for op in ("judge_development", "independent_judge_acceptance")}
    c = contexts(bounds)
    assert transitive_identity_conflicts(c["classifier_training"], c) == []
    assert evaluate_operation(c["classifier_training"], everything(bounds=bounds), (), c).ready


def test_evidence_of_another_implementation_is_not_transferred():
    c = contexts()
    old = tb.readiness_context("target_storage_validation", bound=BOUND, implementation_version="b" * 40)
    ev = [*everything(skip={("target_storage_validation", r) for r in ("activation_storage", "storage_round_trip")})]
    ev += [record("target_storage_validation", r, implementation_version="b" * 40) for r in (
        req_of("target_storage_validation", "activation_storage"), req_of("target_storage_validation",
                                                                          "storage_round_trip"))]
    r = evaluate_operation(c["original_activation_capture"], ev, (), {**c, "target_storage_validation": old})
    assert not r.ready and any("equivalence" in b for b in r.blockers)


def test_component_identities_are_enforced_only_where_they_matter():
    c = contexts()
    op, rid = "execution_configuration_validation", "batching_numerics"
    fp16 = {"precision": "FP16", "capture_implementation": "m4", "backend": "hf"}
    ev = [*everything(skip={(op, rid)}), record(op, req_of(op, rid), details={"dependencies": fp16})]
    def at(**deps):
        ctx = c[op].model_copy(update={"dependencies": {**fp16, **deps}})
        return evaluate_operation(ctx, ev, (), c)
    assert at().result_state == "passed"
    changed = at(precision="BF16")
    assert changed.result_state == "not_established" and "FP16" in changed.results[0]["reasons"][0]
    assert at(annotation_policy="rubric-v9").result_state == "passed"            # irrelevant to batching
    # M8.1 (D-348): fixtures now state their components, so the silent record is written explicitly
    silent = [*everything(skip={(op, rid)}), record(op, req_of(op, rid), details={"dependencies": {}})]
    assert evaluate_operation(c[op].model_copy(update={"dependencies": fp16}), silent, (), c
                              ).result_state == "not_established"                 # unstated is not equal


def test_modified_evidence_is_never_evaluated():
    c = contexts()
    op = "bounded_pretrained_validation"
    bad = record(op, req_of(op, "pinned_model_files_verified"), status="failed")
    forged = bad.model_copy(update={"status": "passed"})                    # copies skip validation
    with pytest.raises(ValueError, match="modified after"):
        evaluate_operation(c[op], [forged], (), c)


def test_no_entry_point_runs_a_scientific_operation_whatever_is_supplied():
    """The gates, each family's own entry check and the overview agree: with complete synthetic evidence and matching
    structural records, nothing scientific is executable through any of them."""
    from selfcorr.dedup.readiness import require_dedup_operation
    from selfcorr.downstream.readiness import M7_ENGINEERING, require_m7_operation
    from selfcorr.errors import SafetyGateError
    from selfcorr.generation.readiness import require_generation_operation
    from selfcorr.research.readiness import M6_ENGINEERING, require_m6_operation

    c, ev = contexts(), everything()
    scientific = [op for op, g in OPERATION_GATES.items() if g.scientific]
    auth = [tb.readiness_authorization(op, bound=BOUND) for op in scientific]
    assert len(scientific) >= 15 and not {*M6_ENGINEERING, *M7_ENGINEERING} & set(scientific)
    for op in scientific:
        assert not evaluate_operation(c[op], ev, auth, c).authorized_for_execution, op
        for call in (lambda: require_generation_operation(op, namespace="scientific", synthetic=False,
                                                          release_kind="production", backend="hf_transformers",
                                                          evidence=ev, authorizations=auth),
                     lambda: require_dedup_operation(op, config_sha256="1" * 64, implementation_version="x",
                                                     scope="s", evidence=ev, authorizations=auth),
                     lambda: require_m6_operation(op, namespace="scientific", synthetic=False),
                     lambda: require_m7_operation(op, namespace="scientific", synthetic=False)):
            with pytest.raises(SafetyGateError):
                call()
