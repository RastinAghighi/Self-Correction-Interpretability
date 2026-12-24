"""TV-I2.3: incidents are derived, and only a verified decision over sufficient evidence settles one (IR1-IR22, D-328).
SYNTHETIC campaigns, a disposable owner."""

from __future__ import annotations

import contextlib
import json

import pytest

from selfcorr.contracts.execution_plan import TECHNICAL_DECISIONS, DecisionSubject, SignedReconciliation, build_decision
from selfcorr.errors import SafetyGateError, SchemaError
from selfcorr.testing import tv_qualification_world as M
from selfcorr.testing.m8_authorization import DisposableSigner, failure_decision, revoke
from selfcorr.validation.technical import qualification as Q
from selfcorr.validation.technical import reconciliation as RC
from tests.unit.test_tv_i23_qualification import by_id, changed, result_file

NEW = "c" * 40


@pytest.fixture
def owner(request):
    """The decisions and the owner's trust of a shared campaign, restored afterwards."""
    @contextlib.contextmanager
    def of(w):
        log, used, f = list(w.log), w.decisions, w.trust / "revocations.json"
        old = f.read_bytes()
        try:
            yield w
        finally:
            w.log, w.decisions = log, used
            f.write_bytes(old)
    return of


@pytest.fixture(scope="module")
def corrected(failed_world, tmp_path_factory):
    """A successor with a corrected implementation, complete and without a finding, that answers for the failed campaign."""
    return failed_world.successor(tmp_path_factory.mktemp("corrected") / "w", commit=NEW).complete()


@pytest.fixture(scope="module")
def unchanged(drifted_world, tmp_path_factory):
    """A green repetition by the SAME implementation."""
    return drifted_world.successor(tmp_path_factory.mktemp("repeated") / "w").complete()


def states(w, decisions=None):
    from selfcorr.authorization.trust import load_synthetic_trust

    s = w.source()
    return RC.open_incidents(s, RC.evidence_of(s), w.log if decisions is None else decisions, load_synthetic_trust(w.trust),
                             now=w.provider.now())


# -- identity, scope, severity --------------------------------------------------------------------------------------------------------------


def test_incidents_are_the_same_in_every_derivation(drifted_world):
    a, b = states(drifted_world), states(drifted_world, decisions=list(reversed(drifted_world.log)) * 2)
    assert a == b and len(a) == 2 and len({s.incident.incident_id for s in a}) == 2
    for s in a:
        i = s.incident
        assert (i.category, i.disposition, s.state, s.affected.cells) == ("F4", "investigation", "open", ("24x2",))
        assert i.diagnostics_sha256 and i.coordinates and i.numerical_policy_sha256 and s.reasons == ("no verified decision disposes of it",)
    machine, human = RC.incident_report(a)
    rows = json.loads(machine)["incidents"]
    assert [r["incident_id"] for r in rows] == [s.incident.incident_id for s in a] and all(r["incident_id"] in human for r in rows)
    assert "2 open" in human and "Open because" in human


@pytest.mark.parametrize("category,case,cells", [
    ("F4", M.B2, ("24x2",)), ("F8", M.B2, ("24x2",)), ("F4", "solo-batch-qual-24-rows2to2", ()), ("F4", "natural-tv1-ari-2", ()),
    ("F4", "batch-qual-48-b1", ()), ("F6", M.B2, ()), ("F1", M.B2, ()), ("F4", "no-such-case", ())])
def test_isolation_has_to_be_established(qualified_world, category, case, cells):
    """Shared categories and everything that something outside a single cell depends on concern every cell."""
    a = RC.affected(qualified_world.source(), category, case)
    if case == "batch-qual-48-b1":                     # its reference belongs to no batch cell in the plan
        assert a.cells in ((), ("48x1",))
    else:
        assert a.cells == cells
    assert a.basis


# -- what settles nothing ---------------------------------------------------------------------------------------------------------------------


def test_a_later_pass_alone_settles_nothing(unchanged, corrected):
    for w in (unchanged, corrected):
        q = w.qualify()
        assert {i["state"] for i in q.incidents} == {"open"} and "24x2" not in q.verdict.supported_cells
        assert by_id(q)["A5:activation_numerics@24x2"].status == "pass"             # its own evidence is green


def test_a_repetition_without_a_correction_supports_no_route(unchanged, drifted_world):
    for s in states(unchanged):
        for route in RC.ROUTES:
            p = RC.proposal_for(unchanged.source(), s.incident.incident_id, route)
            assert bool(p["problems"]) == (route != "scope_exclusion"), (route, p)
    own = states(drifted_world)[0].incident.incident_id
    for route in ("frozen_methodology", "corrective_implementation", "methodology_amendment", "completed_retry", "resolve_failure"):
        assert RC.proposal_for(drifted_world.source(), own, route)["problems"], route
    with pytest.raises(SchemaError, match="no incident"):
        RC.proposal_for(drifted_world.source(), "tinc_" + "0" * 24, "scope_exclusion")


def test_a_signed_claim_without_the_evidence_changes_nothing(unchanged, owner):
    """The owner signs a corrective implementation that never happened. Authentic, and without effect."""
    with owner(unchanged) as w:
        s = states(w)[0]
        i = s.incident
        base = RC.proposal_for(w.source(), i.incident_id, "scope_exclusion")["subject"]
        w.decide("dispose_finding", base.model_copy(update={"route": "corrective_implementation", "replacement": ("1" * 64,)}),
                 from_implementation="b" * 40, to_implementation=NEW)
        got = next(x for x in states(w) if x.incident.incident_id == i.incident_id)
        assert got.state == "open" and "did not change" in " ".join(got.reasons)


def test_forged_and_foreign_decisions_are_refused_with_a_reason(drifted_world, tmp_path, owner):
    with owner(drifted_world) as w:
        i = states(w)[0].incident.incident_id
        good = w.dispose(i, "scope_exclusion")
        assert next(x for x in states(w) if x.incident.incident_id == i).state == "excluded"
        stranger = DisposableSigner(tmp_path / "k").decide(good.decision)
        altered = SignedReconciliation(decision=build_decision(**{**good.decision.model_dump(
            exclude={"reconciliation_id"}), "explanation": "something else"}), signature=good.signature)
        for bad in (stranger, altered, good.model_copy(update={"signature": "none"})):
            got = next(x for x in states(w, [w.criteria, w.review, bad]) if x.incident.incident_id == i)
            assert got.state == "open" and got.reasons
        assert next(x for x in states(w, [stranger, good]) if x.incident.incident_id == i).state == "excluded"
        revoke(w.trust, decisions=[good.decision.reconciliation_id])
        assert next(x for x in states(w) if x.incident.incident_id == i).state == "open"            # and the record is still there
        assert good in w.log


@pytest.mark.parametrize("change", [
    {"campaign_id": "tvc-another"}, {"configuration_sha256": "2" * 64}, {"numerical_policy_sha256": "2" * 64},
    {"reference_policy_sha256": "2" * 64}, {"procedure_sha256": "2" * 64}, {"scope": ("24x1",)}, {"evidence": ("2" * 64,)},
    {"technical_plan_sha256": "2" * 64}])
def test_a_decision_about_anything_else_has_no_effect(drifted_world, owner, change):
    with owner(drifted_world) as w:
        i = states(w)[0].incident.incident_id
        w.dispose(i, "scope_exclusion", **change)
        got = next(x for x in states(w) if x.incident.incident_id == i)
        assert got.state == "open" and any("another" in r for r in got.reasons), got.reasons


def test_a_rejection_prevails_over_an_approval_in_any_order(drifted_world, owner):
    with owner(drifted_world) as w:
        i = states(w)[0].incident.incident_id
        yes, no = w.dispose(i, "scope_exclusion"), w.dispose(i, "scope_exclusion", outcome="rejected")
        rest = [w.criteria, w.review]
        for order in ([yes, no], [no, yes], [yes, no, yes]):
            assert next(x for x in states(w, [*rest, *order]) if x.incident.incident_id == i).state == "open"


# -- what a decision can do -------------------------------------------------------------------------------------------------------------------


def test_an_excluded_scope_stays_visible_and_unsupported(drifted_world, owner):
    with owner(drifted_world) as w:
        before = w.qualify()
        for s in states(w):
            w.dispose(s.incident.incident_id, "scope_exclusion")
        q = w.qualify()
        assert q.verdict.verdict == "restricted" and {i["state"] for i in q.incidents} == {"excluded"}
        assert "24x2" in q.verdict.unsupported_cells and q.sha256 != before.sha256
        assert [o for o in q.observations] == [o for o in before.observations]                      # nothing is reclassified
        once = q.sha256
        w.log += w.log                                                                              # supplied twice
        assert w.qualify().sha256 == once and w.source().ledger.report() == q.accounting            # grants and resets nothing


def test_a_corrected_implementation_settles_a_failure_through_the_existing_rule(corrected, owner):
    """D-328 end to end: failed evidence, derived passing evidence of the corrected campaign, a signature, and then the
    verdict. Every part that disappears takes the effect with it."""
    with owner(corrected) as w:
        found = states(w)
        assert found and {s.campaign_id for s in found} == {"tvc-synthetic"} and {s.incident.disposition for s in found} == {"failure"}
        p = RC.proposal_for(w.source(), found[0].incident.incident_id, "resolve_failure")
        assert p["failed"].status == "failed" and p["relied_on"].status == "passed" and p["relied_on"].implementation_version == NEW
        # a decision that relies on the failure itself, or on evidence that nobody derived
        for relied in (p["failed"], p["relied_on"].model_copy(update={"evidence_id": "ev_" + "0" * 24})):
            with contextlib.suppress(ValueError):      # refused by the contract, or without effect
                d = w.signer.decide(failure_decision(p["failed"], relied, decided_at=w.provider.now()))
                assert states(w, [*w.log, d])[0].state == "open"
        for s in found:
            w.dispose(s.incident.incident_id, "resolve_failure")
        q = w.qualify()
        assert {i["state"] for i in q.incidents} == {"resolved"} and q.verdict.verdict == "full", q.verdict
        assert all(i["replacement_evidence"] and i["original_evidence"] for i in q.incidents)
        assert "24x2" in q.markdown() and q.predecessors == ("tvc-synthetic",)
        # the original campaign keeps its failure
        assert w.predecessors[0].ledger.report()["states"]["completed"]
        # the evidence that was relied on is gone: the decision stays, its effect does not
        with changed(result_file(w, M.B2), None), pytest.raises((SchemaError, SafetyGateError)):
            w.qualify()
        assert w.qualify().sha256 == q.sha256
        revoke(w.trust, decisions=[d.decision.reconciliation_id for d in w.log if d.decision.kind == "resolve_failure"])
        assert w.qualify().verdict.verdict == "restricted" and {i["state"] for i in w.qualify().incidents} == {"open"}


def test_a_failure_is_not_disposed_of_like_a_question(corrected, owner):
    with owner(corrected) as w:
        i = states(w)[0].incident
        p = RC.proposal_for(w.source(), i.incident_id, "corrective_implementation")
        assert not p["problems"]                                                                    # the evidence would do ...
        w.dispose(i.incident_id, "corrective_implementation")
        got = next(x for x in states(w) if x.incident.incident_id == i.incident_id)
        assert got.state == "open" and any("D-328" in r for r in got.reasons)                       # ... the kind of decision does not


def test_a_predecessor_cannot_be_forgotten(corrected):
    """The successor without its predecessor: with its own accounting root this can only be declared, so the report names
    the predecessors that were considered; in one root an undeclared campaign blocks."""
    alone = corrected.source()._replace(predecessors=())
    assert corrected.qualify(source=alone).predecessors == ()
    root = alone.ledger.trust.accounting_root
    other = next(root.glob("campaign-*")).with_name("campaign-tvc-elsewhere")
    other.mkdir()
    try:
        q = corrected.qualify()
        assert q.verdict.verdict == "none" and any("tvc-elsewhere" in r for r in q.verdict.reasons)
    finally:
        other.rmdir()


def test_a_correction_of_an_open_question(drifted_world, tmp_path):
    """An investigation of the earlier campaign, answered by the same cases under another implementation."""
    w = drifted_world.successor(tmp_path / "w", commit=NEW).complete()
    assert w.qualify().verdict.verdict == "restricted"
    for s in states(w):
        w.dispose(s.incident.incident_id, "corrective_implementation")
    q = w.qualify()
    assert q.verdict.verdict == "full" and {i["route"] for i in q.incidents} == {"corrective_implementation"}
    assert q.identities["implementation_commit"] == NEW
    # retention: closed obligations need the owner's acceptance of exactly this verdict, and nothing is released here
    from selfcorr.authorization.trust import load_synthetic_trust

    plan = lambda: RC.retention_plan(w.source(), decisions=w.log, trust=load_synthetic_trust(w.trust), now=w.provider.now())  # noqa: E731
    assert not plan()["obligations_closed"]
    w.decide("accept_qualification", Q.acceptance_subject(q))
    assert plan()["obligations_closed"] and plan()["releasable_bytes"] == 0         # there were incidents: all of it stays


# -- retention and accounting ------------------------------------------------------------------------------------------------------------------


def test_only_temporary_files_could_ever_be_released_and_none_is(qualified_world, owner):
    from selfcorr.authorization.trust import load_synthetic_trust

    with owner(qualified_world) as w:
        kept = lambda: sorted(p for d in ("results", "store") for p in (w.root / d).rglob("*") if p.is_file())  # noqa: E731
        files = kept()
        plan = lambda: RC.retention_plan(w.source(), decisions=w.log, trust=load_synthetic_trust(w.trust), now=w.provider.now())  # noqa: E731
        assert plan()["releasable_bytes"] == 0
        w.decide("accept_qualification", Q.acceptance_subject(w.qualify()))
        p = plan()
        assert p["obligations_closed"] and p["releasable_bytes"] == p["bytes"]["C"] > 0 == p["released"]
        assert {x["kind"] for x in p["files"] if x["releasable"]} == {"reference_activations"}
        assert all(x["category"] == "A" for x in p["files"] if x["kind"] == "original_activations")
        assert any(x["kind"] == "original_activations" and x["file"].startswith("store/") for x in p["files"])
        assert kept() == files
        a = RC.storage_account(w.source())
        assert a["total_bytes"] == sum(a["held_bytes"].values()) and a["bound"] is None and "G6" in a["note"]
        assert a["volumes"]["dense_capture_bytes"]["bytes"] and a["volumes"]["live_peak_bytes"]["operations_not_established"]


def test_the_history_of_decisions_is_append_only(qualified_world, tmp_path):
    d, root = qualified_world.log[0], tmp_path / "decisions"
    a = RC.keep_decision(root, d)
    assert RC.keep_decision(root, d) == a and RC.kept_decisions(root) == [d]
    RC.keep_decision(root, qualified_world.log[1])
    a.write_bytes(a.read_bytes() + b" ")
    with pytest.raises(Exception):                                                  # noqa: B017 - another content is never replaced
        RC.keep_decision(root, d)
    assert len(RC.kept_decisions(root)) == 2


# -- the decision record itself ------------------------------------------------------------------------------------------------------------------


def test_a_technical_decision_names_one_complete_subject(qualified_world):
    from pydantic import ValidationError

    good = qualified_world.log[0].decision.model_dump(exclude={"reconciliation_id"})
    subject = good["subject"]
    for change in ({"subject": None}, {"kind": "resolve_failure"}, {"kind": "anything"}, {"explanation": " "},
                   {"subject": {**subject, "subject_id": ""}}, {"subject": {**subject, "outcome": "maybe"}},
                   {"subject": {**subject, "route": "scope_exclusion"}}, {"subject": {**subject, "unknown": 1}}):
        with pytest.raises((ValidationError, ValueError, SchemaError)):
            build_decision(**{**good, **change})
    assert set(TECHNICAL_DECISIONS) >= {"approve_criteria", "dispose_finding"} and DecisionSubject.model_validate(subject)


def test_decisions_from_before_keep_their_identity_and_bytes():
    from tests.unit.test_m8_readiness import record, req_of

    op, rid = "offline_infrastructure_tests", "offline_suite"
    d = failure_decision(record(op, req_of(op, rid), status="failed"), record(op, req_of(op, rid)))
    assert "subject" not in d.model_dump(mode="json") and d.schema_version == 1
