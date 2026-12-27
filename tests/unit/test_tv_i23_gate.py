"""TV-I2.3: a readiness record of the multi-metric component counts only while its verdict follows again from live evidence
and an owner decision (Q1-Q5, Q18, Q22). Nothing here is replaced by a stand-in."""

from __future__ import annotations

import pytest

from selfcorr.contracts.operation_readiness import (MULTI_METRIC, OPERATION_GATES, POLICY_IDENTITIES, SCALAR, OperationGateSpec,
                                                    evaluate_operation, numerical_component, scope_problems)
from selfcorr.testing import target_builders as tb
from selfcorr.validation.freshness import assess_freshness
from selfcorr.validation.technical import qualification as Q
from selfcorr.validation.technical import reconciliation as RC
from selfcorr.validation.technical.numerics import LIMITS
from tests.unit.test_m8_readiness import contexts, everything, record, req_of

RUN, RESULT, CRITERIA, PILOT = "execution_configuration_validation", "multi_metric_numerics", "multi_metric_criteria", "pilot_2k"


def trust_of(w):
    from selfcorr.authorization.trust import load_synthetic_trust

    return load_synthetic_trust(w.trust)


def records(w, *, q=None, over=None, **result):
    """The two records that describe this campaign as truthfully as a caller could."""
    q = q or w.qualify()
    i = q.identities
    bound = {**tb.READINESS_BOUND, "model_id": i["model"], "model_revision": i["model_revision"], "tokenizer_revision": i["tokenizer_revision"]}
    c = Q.criteria(w.plan, miniature=True)
    a = record(RUN, req_of(RUN, CRITERIA), bound=bound, details={
        "criteria": c, "decision_id": w.criteria.decision.reconciliation_id, "dependencies": {
            "numerical_policy": LIMITS.sha256, "reference_policy": c["reference_policy_sha256"], "measurement_procedure": Q.PROCEDURE_SHA256}})
    b = record(RUN, req_of(RUN, RESULT), bound=bound, implementation_version=i["implementation_commit"], **{**dict(details={
        "verdict_sha256": q.sha256, "dependencies": Q.dependencies_of(q), **(over or {})}), **result})
    return a, b


@pytest.fixture
def accepted(qualified_world):
    log = list(qualified_world.log)
    qualified_world.decide("accept_qualification", Q.acceptance_subject(qualified_world.qualify()))
    yield qualified_world
    qualified_world.log, qualified_world.decisions = log, tuple(log)


def problems(w, ev, sources=None, decisions=None):
    return Q.gate_problems(ev, [w.source()] if sources is None else sources, w.log if decisions is None else decisions, trust_of(w),
                           now=w.provider.now())


def test_a_synthetic_campaign_fails_the_gate_for_being_synthetic_and_for_nothing_else(accepted):
    a, b = records(accepted)
    assert problems(accepted, b) == ["synthetic evidence qualifies nothing"]
    assert problems(accepted, a) == ["a decision under synthetic test trust settles no real requirement"]


@pytest.mark.parametrize("over,word", [
    ({"verdict_sha256": "0" * 64}, "not the recorded one"), ({"dependencies": {}}, "other identities"),
    ({"claimed_cells": ["24x1"]}, "not the recorded one"), ({"claimed_cells": ["512x1"]}, "not the recorded one"),
    ({"verdict_sha256": None}, "not the recorded one")])
def test_what_a_record_states_is_compared_with_the_evidence(accepted, over, word):
    _, b = records(accepted, over=over)
    assert any(word in p for p in problems(accepted, b)), problems(accepted, b)


def test_a_record_of_another_model_or_implementation_is_not_supported(accepted):
    q = accepted.qualify()
    _, b = records(accepted, q=q)
    for change in ({"implementation_version": "d" * 40}, {"bound": b.bound.model_copy(update={"model_id": "another"})},
                   {"bound": b.bound.model_copy(update={"tokenizer_revision": "d" * 40})}):
        assert any("bound to another" in p for p in problems(accepted, b.model_copy(update=change)))


def test_neither_a_record_nor_a_stored_verdict_replaces_live_evidence(accepted):
    a, b = records(accepted)
    assert any("no live evidence" in p for p in problems(accepted, b, sources=[]))
    assert any("no verified owner decision" in p for p in problems(accepted, b, decisions=accepted.log[:-1]))
    assert any("no verified owner decision" in p for p in problems(accepted, a, decisions=[]))
    with pytest.raises(AttributeError):
        problems(accepted, b, sources=[accepted.qualify()])                         # a verdict is no source


def test_a_rejection_of_the_verdict_prevails(accepted):
    _, b = records(accepted)
    accepted.decide("accept_qualification", Q.acceptance_subject(accepted.qualify(), outcome="rejected"))
    assert any("rejected" in p for p in problems(accepted, b))


def test_a_new_incident_or_revocation_makes_the_accepted_verdict_stale(drifted_world):
    """The owner accepted a restricted verdict; then a decision that it contains is revoked."""
    from selfcorr.testing.m8_authorization import revoke

    w, log, f = drifted_world, list(drifted_world.log), drifted_world.trust / "revocations.json"
    old = f.read_bytes()
    try:
        s = w.source()
        i = RC.open_incidents(s, RC.evidence_of(s))[0].incident.incident_id
        d = w.dispose(i, "scope_exclusion")
        q = w.qualify()
        w.decide("accept_qualification", Q.acceptance_subject(q))
        _, b = records(w, q=q)
        assert problems(w, b) == ["synthetic evidence qualifies nothing"]
        revoke(w.trust, decisions=[d.decision.reconciliation_id])
        assert any("not the recorded one" in p for p in problems(w, b))
    finally:
        w.log, w.decisions = log, tuple(log)
        f.write_bytes(old)


# -- the shared evaluation ---------------------------------------------------------------------------------------------------------------------


def world_records(w):
    skip = {(RUN, RESULT), (RUN, CRITERIA)}
    return [*everything(skip=skip), *records(w)]


def test_readiness_and_freshness_apply_the_same_rule(accepted, tmp_path):
    ev, c = world_records(accepted), contexts()
    i = accepted.qualify().identities
    a, b = ev[-2:]
    context = c[RUN].model_copy(update={"bound": b.bound, "implementation_version": i["implementation_commit"], "dependencies": {
        **c[RUN].dependencies, **b.details["dependencies"]}})
    c = {**c, RUN: context}
    tb.write_reports(tmp_path, ev)
    kw = dict(reconciliations=accepted.log, trust=trust_of(accepted), now=accepted.provider.now(), artifact_root=tmp_path,
              qualifications=[accepted.source()])
    r = evaluate_operation(context, ev, (), c, **kw)
    assert r.result_state != "passed" and any("synthetic evidence qualifies nothing" in x for x in r.results[0]["reasons"])
    assert not r.ready and not r.authorized_for_execution
    assert not evaluate_operation(c[PILOT], ev, (), c, **kw).ready
    f = assess_freshness(ev, c, **kw).finding(RESULT, RUN)
    assert f.status != "CURRENT" and any("synthetic evidence" in x.lower() for x in f.reasons), f.reasons


def test_a_historical_scalar_record_opens_no_dependent_operation(tmp_path):
    """Its context is evaluated as before; what depends on the validation is told why it is not enough."""
    ev, c = everything(), contexts()
    tb.write_reports(tmp_path, ev)
    old = c[RUN].model_copy(update={"dependencies": {k: v for k, v in c[RUN].dependencies.items() if k not in POLICY_IDENTITIES}})
    assert (numerical_component(old), numerical_component(c[RUN]), numerical_component(c[PILOT])) == (SCALAR, MULTI_METRIC, None)
    c = {**c, RUN: old}
    r = evaluate_operation(old, ev, (), c, artifact_root=tmp_path)
    assert r.ready and r.result_state == "passed" and [x["requirement_id"] for x in r.results] == ["batching_numerics"]
    p = evaluate_operation(c[PILOT], ev, (), c, artifact_root=tmp_path)
    assert not p.ready and any("one maximum difference" in b for b in p.blockers)


@pytest.mark.parametrize("claimed,ok", [
    ({"qualified_scope": "512x1"}, True), ({"qualified_scope": "512x1,512x2"}, True), ({"qualified_scope": "512x4"}, False),
    ({"qualified_scope": "2048x1"}, False), ({}, False), ({"qualified_scope": "512x1", "execution_environment": "another"}, False)])
def test_a_dependent_stays_inside_the_qualified_scope(claimed, ok):
    have = {"qualified_scope": "512x1,512x2", "execution_environment": "env"}
    assert (not scope_problems({"execution_environment": "env", **claimed}, have)) is ok


def test_criteria_identities_need_a_requirement_that_establishes_them():
    g = OPERATION_GATES[RUN]
    kept = [r.model_dump() for r in g.requirements if r.requirement_id != CRITERIA]
    with pytest.raises(ValueError, match="not established by any requirement"):
        OperationGateSpec.model_validate({**g.model_dump(), "requirements": kept})


def test_the_result_needs_technical_and_real_provenance():
    from selfcorr.testing.builders import provenance, scientific_provenance

    c, rest = contexts(), everything(skip={(RUN, RESULT)})
    for p in (provenance(), scientific_provenance()):
        ev = [*rest, record(RUN, req_of(RUN, RESULT), provenance=p)]
        r = tb.with_intact_reports(evaluate_operation)(c[RUN], ev, (), c)
        assert r.result_state != "passed"


def test_a_technical_record_is_no_research_material(qualified_world):
    """The traces of the campaign offered to the consumers of science."""
    from types import SimpleNamespace as NS

    from selfcorr.downstream.sae import sae_view
    from selfcorr.errors import SafetyGateError
    from selfcorr.research.reservoir import _check_item

    p = qualified_world.assignments(qualified_world.members[0][0]).provenance
    seen = {d.execution for d, _ in qualified_world.members}
    real = {e.model_copy(update={"purpose": "technical_validation"}) for e in seen}                  # what a real campaign would write
    refused = real | {e for e in seen if e.input_origin != "natural_sampled"}
    assert len(refused) == 3
    for e in refused:
        with pytest.raises(SafetyGateError, match="refused as research material"):
            _check_item(NS(trace_id="rtrace_x", execution=e), None, None, p)
    with pytest.raises(SafetyGateError):
        sae_view(NS(provenance={**p, "namespace": "technical"} if isinstance(p, dict) else p.model_copy(update={
            "namespace": "technical"})), [], None, provenance=p)
