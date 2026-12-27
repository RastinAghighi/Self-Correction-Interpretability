"""M8.1 C3 and C4: the report behind evidence, one validity rule everywhere, and criteria set first (D-348, D-349)."""

from __future__ import annotations

import pytest

from selfcorr.contracts.operation_readiness import POLICY_IDENTITIES, evaluate_operation
from selfcorr.testing import m8_authorization as A
from selfcorr.testing import target_builders as tb
from selfcorr.validation.freshness import assess_freshness
from tests.unit.test_m8_readiness import BOUND, contexts, everything, record, req_of

RUN, RID, PILOT = "execution_configuration_validation", "multi_metric_numerics", "pilot_2k"
pytestmark = pytest.mark.usefixtures("derivable_qualification")     # TV-I2.3: see test_m8_readiness.py


@pytest.fixture
def world(tmp_path):
    ev = everything()
    tb.write_reports(tmp_path, ev)
    return tmp_path, ev, contexts()


def one(ev, op=RUN, rid=RID):
    return next(e for e in ev if (e.operation, e.requirement_id) == (op, rid))


def ready(op, ev, c, root, **kw):
    return evaluate_operation(c[op], ev, (), c, artifact_root=root, **kw)


def status(ev, c, root, op=RUN, rid=RID, **kw):
    return assess_freshness(ev, c, artifact_root=root, **kw).finding(rid, op)


def replaced(ev, new):
    return [new if (e.operation, e.requirement_id) == (new.operation, new.requirement_id) else e for e in ev]


def test_intact_evidence_supports_readiness_and_freshness_alike(world):
    root, ev, c = world
    assert ready(PILOT, ev, c, root).ready and status(ev, c, root).status == "CURRENT"
    assert {f.status for f in assess_freshness(ev, c, artifact_root=root).findings} == {"CURRENT"}


@pytest.mark.parametrize("damage,word", [("missing", "missing"), ("modified", "modified"),
                                         ("no_digest", "does not state the digest"),
                                         ("other_requirement", "documents"), ("other_context", "another context")])
def test_an_unusable_report_blocks_its_result_and_every_dependent(world, damage, word):
    root, ev, c = world
    e = one(ev)
    p = root / e.report_ref
    original = p.read_bytes()
    if damage == "missing":
        p.unlink()
    elif damage == "modified":
        p.write_bytes(original + b"edited")
    elif damage == "no_digest":
        ev = replaced(ev, record(RUN, req_of(RUN, RID), report_ref=e.report_ref, details={
            "dependencies": e.details["dependencies"], "report_sha256": None}))
    else:                                             # a genuine, unmodified report - of something else
        other = one(ev, "offline_infrastructure_tests", "offline_suite") if damage == "other_requirement" else \
            record(RUN, req_of(RUN, RID), bound={**BOUND, "model_id": "another_model"})
        tb.write_reports(root, [other])
        ev = replaced(ev, record(RUN, req_of(RUN, RID), report_ref=other.report_ref, details={
            "dependencies": e.details["dependencies"], "report_sha256": other.details["report_sha256"]}))
    run, pilot, f = ready(RUN, ev, c, root), ready(PILOT, ev, c, root), status(ev, c, root)
    assert run.result_state != "passed" and not pilot.ready and RUN in pilot.missing_prerequisites
    assert f.status != "CURRENT" and any(word in x for x in f.reasons), f.reasons
    assert PILOT in f.affected and f.required                               # what to repeat or restore
    # the records alone still look complete, and that is reported separately, never as readiness
    if damage in ("missing", "modified"):
        assert pilot.structurally_ready
        p.write_bytes(original)
        assert ready(PILOT, ev, c, root).ready and status(ev, c, root).status == "CURRENT"
    # an operation that does not depend on it is unaffected
    assert ready("offline_infrastructure_tests", ev, c, root).ready


def test_without_a_report_location_only_the_structure_is_evaluated(world):
    _, ev, c = world
    r = evaluate_operation(c[PILOT], ev, (), c)
    assert r.structurally_ready and not r.ready and any("not checked" in b for b in r.blockers)


def test_a_missing_or_removed_material_dependency_never_restores_applicability(world):
    root, ev, c = world
    deps = c[RUN].dependencies
    changed = {**c, RUN: c[RUN].model_copy(update={"dependencies": {**deps, "precision": "BF16"}})}
    gone = {**c, RUN: c[RUN].model_copy(update={"dependencies": {k: v for k, v in deps.items() if k != "precision"}})}
    for x in (changed, gone):
        assert ready(RUN, ev, x, root).result_state != "passed" and not ready(PILOT, ev, x, root).ready
        assert status(ev, x, root).status != "CURRENT"
    silent = record(RUN, req_of(RUN, RID), details={"dependencies": {
        k: v for k, v in one(ev).details["dependencies"].items() if k != "precision"}})
    tb.write_reports(root, [silent])
    e2 = replaced(ev, silent)
    assert not ready(PILOT, e2, c, root).ready and not ready(PILOT, e2, gone, root).ready      # also when both are silent
    # a component this result does not depend on is irrelevant
    harmless = {**c, RUN: c[RUN].model_copy(update={"dependencies": {**deps, "judge_config": "another"}})}
    assert ready(RUN, ev, harmless, root).result_state == "passed"


def test_reconciliation_relies_only_on_a_usable_pass(world, tmp_path):
    from selfcorr.authorization.trust import load_synthetic_trust

    root, ev, c = world
    owner = A.DisposableSigner(tmp_path / "k")
    trust = load_synthetic_trust(owner.trust_directory(tmp_path / "t"))
    op, rid = "offline_infrastructure_tests", "offline_suite"        # synthetic trust settles offline checks only
    ok, bad = one(ev, op, rid), record(op, req_of(op, rid), status="failed")
    tb.write_reports(root, [bad])
    both, kw = [*ev, bad], dict(trust=trust, now=A.T0 + A.timedelta(days=1))
    sign = [owner.decide(A.failure_decision(bad, ok))]
    assert not ready(PILOT, both, c, root).ready
    assert ready(PILOT, both, c, root, reconciliations=sign, **kw).ready
    (root / ok.report_ref).unlink()                   # the pass the decision relies on is gone
    assert not ready(PILOT, both, c, root, reconciliations=sign, **kw).ready
    assert status(both, c, root, op, rid, reconciliations=sign, **kw).status != "CURRENT"


def test_a_failure_is_not_dismissed_because_its_own_report_is_gone(world):
    root, ev, c = world
    bad = record(RUN, req_of(RUN, RID), status="failed")                     # its report was never written
    assert not ready(PILOT, [*ev, bad], c, root).ready


def test_a_valid_owner_approval_never_replaces_unusable_evidence(world, tmp_path, monkeypatch):
    from selfcorr.authorization import trust as T

    root, ev, c = world
    owner = A.DisposableSigner(tmp_path / "k")
    d = owner.trust_directory(tmp_path / "t", purpose="production")  # a disposable stand-in for the owner's location
    monkeypatch.setattr(T, "production_trust_directory", lambda: d)
    monkeypatch.setattr(T, "_writable", lambda _d: False)
    century = A.timedelta(days=36500)
    plan = A.plan_for(c[PILOT], purpose="scientific", valid_from=A.T0 - century, expires_at=A.T0 + century)
    kw = dict(approvals=[owner.approve(plan)], trust=T.load_production_trust())
    assert ready(PILOT, ev, c, root, **kw).authorized_for_execution
    (root / one(ev).report_ref).unlink()
    r = ready(PILOT, ev, c, root, **kw)
    assert not r.ready and not r.authorized_for_execution


# ------------------------------------------------------------------------------------------------ C4
KEY = "activation_tolerance"


def scalar(c):
    """The validation context of the historical component: it names no policy identity."""
    old = {k: v for k, v in c[RUN].dependencies.items() if k not in POLICY_IDENTITIES}
    return {**c, RUN: c[RUN].model_copy(update={"dependencies": old})}


@pytest.mark.parametrize("tolerance,result,run_ready,dependent", [
    (False, None, False, False), (True, None, True, False), (True, "failed", True, False), (True, "passed", True, True),
    ("changed", "passed", None, False)])
def test_the_tolerance_is_established_before_the_validation(world, tolerance, result, run_ready, dependent):
    """The historical scalar component keeps its rules (D-349), but since TV-I2.3 it establishes nothing for a dependent
    operation; ``dependent`` is what the result alone would have allowed before."""
    root, _, c = world
    RID, c = "batching_numerics", scalar(c)
    skip = {(RUN, RID), (RUN, "numerical_tolerance")}
    ev = everything(skip=skip)
    if tolerance:
        ev.append(record(RUN, req_of(RUN, "numerical_tolerance")))
    if result:
        ev.append(record(RUN, req_of(RUN, RID), status=result))
    value = {False: None, True: 0.8, "changed": 0.7}[tolerance]
    c = {**c, RUN: c[RUN].model_copy(update={"thresholds": {**c[RUN].thresholds, KEY: value}})}
    tb.write_reports(root, ev)
    r = ready(RUN, ev, c, root)
    if run_ready is not None:
        assert r.ready is run_ready
    if tolerance is False:
        assert any("tolerance" in b or "criteria" in b for b in r.blockers)   # no criterion of either version
    if tolerance == "changed":                        # a historical pass under another tolerance is no result
        assert r.result_state != "passed" and not r.ready
    pilot = ready(PILOT, ev, c, root)
    assert (r.ready and r.result_state == "passed") is dependent
    assert not pilot.ready
    if tolerance is not False:                         # a context without any criterion is about the current version
        assert any("no multi-metric qualification" in b for b in pilot.blockers)


@pytest.mark.parametrize("criteria,result,run_ready,dependent", [
    (False, None, False, False), (True, None, True, False), (True, "failed", True, False), (True, "passed", True, True),
    ("changed", "passed", False, False)])
def test_multi_metric_criteria_are_established_before_the_validation(world, criteria, result, run_ready, dependent):
    """The same rule for criteria that are identities (TV-I2.3): policies instead of a number."""
    root, _, c = world
    ev = everything(skip={(RUN, RID), (RUN, "multi_metric_criteria")})
    if criteria:
        ev.append(record(RUN, req_of(RUN, "multi_metric_criteria")))
    if result:
        ev.append(record(RUN, req_of(RUN, RID), status=result))
    if criteria == "changed":
        c = {**c, RUN: c[RUN].model_copy(update={"dependencies": {**c[RUN].dependencies, "numerical_policy": "another"}})}
    tb.write_reports(root, ev)
    r = ready(RUN, ev, c, root)
    assert r.ready is run_ready and ready(PILOT, ev, c, root).ready is dependent
    if criteria == "changed":
        assert r.result_state != "passed"


def test_contradictory_or_misbound_tolerance_approvals_block(world):
    root, _, c = world
    RID, c = "batching_numerics", scalar(c)
    base = everything(skip={(RUN, RID), (RUN, "numerical_tolerance")})
    req = req_of(RUN, "numerical_tolerance")
    good = record(RUN, req)
    other = record(RUN, req, thresholds_applied={KEY: 0.5})
    refused = record(RUN, req, status="failed")
    misbound = record(RUN, req, bound={**BOUND, "model_id": "another_model"})
    tb.write_reports(root, [good, other, refused, misbound])
    assert ready(RUN, [*base, good], c, root).ready
    assert not ready(RUN, [*base, other], c, root).ready                    # approved another number
    assert not ready(RUN, [*base, good, refused], c, root).ready            # contradictory decisions
    assert not ready(RUN, [*base, misbound], c, root).ready
