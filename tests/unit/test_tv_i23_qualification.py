"""TV-I2.3: the multi-metric verdict is derived from committed evidence, and only from it (Q1-Q24). SYNTHETIC campaigns."""

from __future__ import annotations

import contextlib
import json

import pytest

from selfcorr.errors import SafetyGateError, SchemaError
from selfcorr.testing import tv_qualification_world as M
from selfcorr.testing.m8_authorization import T0, DisposableSigner, revoke
from selfcorr.validation.technical import numerics as N
from selfcorr.validation.technical import plan as P
from selfcorr.validation.technical import qualification as Q
from selfcorr.validation.technical.evidence import BATCH_MATRIX, qualification_scope
from selfcorr.validation.technical.fixture import load_manifest

B2 = M.B2


@contextlib.contextmanager
def changed(path, data):
    """Another content of one file (``None``: no file) for the duration of the block."""
    old = path.read_bytes()
    path.unlink() if data is None else path.write_bytes(data)
    try:
        yield
    finally:
        path.write_bytes(old)


def result_file(w, case_id):
    e = next(x for x in w.source().ledger.history() if x["detail"].get("result_sha256") and any(
        u["unit"]["slot"]["case_id"] == case_id for u in x["detail"]["units"]))
    return w.root / "results" / "operations" / e["key"] / "result.json"


def by_id(q):
    return {c.check_id: c for c in q.checks}


# -- supported scope ------------------------------------------------------------------------------------------------------------------


def test_complete_evidence_supports_exactly_the_planned_scope_and_nothing_real(qualified_world):
    q = qualified_world.qualify()
    assert (q.verdict.verdict, sorted(q.verdict.supported_cells)) == ("full", ["24x1", "24x2", "48x1"])
    assert q.synthetic and q.label == Q.MINIATURE and q.scientific_execution == "NO-GO" and not q.incidents
    assert set(by_id(q)) == {k for k in qualification_scope(qualified_world.plan, miniature=True)}
    assert all(c.synthetic and c.status in ("pass", "inapplicable") for c in q.checks)
    assert q.identities["numerical_policy_sha256"] == N.LIMITS.sha256 and len(q.identities["execution_documents"]) == 5
    assert set(q.uncovered_areas) and q.accounting["states"]["failed"] == 0        # what the miniature never touches is said


def test_a_miniature_plan_is_never_the_frozen_one(qualified_world):
    real = P.build_plan(load_manifest())
    assert qualified_world.plan.plan_sha256 != real.plan_sha256
    assert not {f"{c}x{b}" for c, t in BATCH_MATRIX.items() for b in (*t[0], *t[1])} & set(Q.cells_of(qualified_world.plan))
    with pytest.raises((SchemaError, ValueError)):
        P.check_plan(qualified_world.plan, qualified_world.manifest)                # what a real source has to satisfy first


def test_the_same_evidence_gives_the_same_verdict_and_a_stored_one_proves_nothing(qualified_world):
    w = qualified_world
    a, b = w.qualify(), w.qualify(decisions=list(reversed(w.log)) + w.log)          # order and repetition of the decisions
    assert a.sha256 == b.sha256 and a.machine() == Q.Qualification.model_validate(a.model_dump(mode="json")).machine()
    machine, human = json.loads(a.machine()), a.markdown()
    assert machine["verdict_sha256"] == a.sha256 and machine["label"] in human and "24x2" in human
    forged = a.model_copy(update={"synthetic": False, "label": Q.REAL})
    assert forged.sha256 != a.sha256


@pytest.mark.parametrize("claimed,verdict,cells", [
    (["24x1", "24x2"], "restricted", ["24x1", "24x2"]), (["24x1", "24x1"], "none", []), ([], "none", []),
    (["24x1", "512x1"], "none", []), (["24x1", "24x4"], "none", [])])
def test_a_claim_narrows_and_never_extends(qualified_world, claimed, verdict, cells):
    v = qualified_world.qualify(claimed_cells=claimed).verdict
    assert (v.verdict, sorted(v.supported_cells)) == (verdict, cells)


# -- findings ---------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name,status", [("drifted_world", "investigate"), ("failed_world", "fail")])
def test_one_finding_in_one_cell_restricts_the_support_to_the_others(request, name, status):
    q = request.getfixturevalue(name).qualify()
    assert (q.verdict.verdict, sorted(q.verdict.supported_cells)) == ("restricted", ["24x1", "48x1"])
    assert by_id(q)["A5:activation_numerics@24x2"].status == status and list(q.verdict.unsupported_cells) == ["24x2"]
    mine = [o for o in q.observations if o["case_id"] == B2 and o["kind"] == "numerical"]
    assert mine and all(o["status"] == status and "green" in o["detail"] for o in mine)            # green ones hide nothing
    assert any(x["layer"] is not None and x["zone"] == status for o in mine for t in o["report"].values() for x in t["not_green"])
    assert "Every comparison that is not green" in q.markdown() and all(i["state"] == "open" for i in q.incidents)


@pytest.mark.usefixtures("needs_models")
def test_a_finding_without_established_independence_supports_nothing(tmp_path):
    """The same error in the natural suite: no cell contains it, so every cell depends on it."""
    w = M.MiniatureCampaign(tmp_path / "w")
    w.approve_criteria()
    w.calibrate()
    w.approve_calibration()
    w.stage("qualification-natural", ["natural-tv1-ari-2", "cache-free-tv1-ari-2"], operation=M.QUALIFICATION, origin=M.NATURAL,
            defect=M.numerical_defect(0.05, rows=1))
    w.batch_qualification()
    q = w.qualify()
    assert q.verdict.verdict == "none" and not q.verdict.supported_cells
    assert any(i["cells"] == [] and i["category"] == "F4" for i in q.incidents)
    assert all(by_id(q)[f"A5:activation_numerics@{c}"].status == "pass" for c in ("24x1", "24x2", "48x1"))      # component passes


@pytest.mark.usefixtures("needs_models")
def test_an_unperformed_obligation_is_no_success(tmp_path):
    """Before, between and after the stages: nothing, no review, a missing required cell."""
    w = M.MiniatureCampaign(tmp_path / "w", target_b2=True)
    w.approve_criteria()
    w.calibrate()
    q = w.qualify()
    assert q.verdict.verdict == "none" and by_id(q)["A7:owner_review_after_calibration"].status == "not_run"
    # independent qualification before the review: refused by the runner, with an unverified, wrong or missing review
    with pytest.raises(SafetyGateError, match="review"):
        w.batch_qualification()
    with pytest.raises(SafetyGateError, match="review"):
        w.approve_calibration(evidence=("0" * 64,))
        w.natural_qualification()
    w.review = None
    w.approve_calibration()
    w.members, attempts = w.members[:2], w.source().ledger.report()["attempts"]
    w.stage("natural-again", ["natural-tv1-ari-2", "cache-free-tv1-ari-2"], operation=M.QUALIFICATION, origin=M.NATURAL)
    w.stage("batch-again", ["batch-qual-24-b1", "cache-free-batch-qual-24", "solo-batch-qual-24-rows2to2",
                   "cache-free-batch-qual-24-rows2to2"], operation=M.QUALIFICATION, origin=M.FEED)
    assert w.source().ledger.report()["attempts"] > attempts
    q = w.qualify()
    assert q.verdict.verdict == "none"
    assert any(r.endswith("not_run") for r in q.verdict.reasons), q.verdict.reasons            # the second context


# -- what is not accepted as evidence -------------------------------------------------------------------------------------------------------


def test_changed_or_missing_records_support_nothing(qualified_world):
    w = qualified_world
    good, f = w.qualify().sha256, result_file(w, "natural-tv1-ari-2")
    altered = json.loads(f.read_bytes())
    altered["verification"]["store"]["verified"] += 1
    for data in (json.dumps(altered).encode(), None):
        with changed(f, data), pytest.raises((SchemaError, SafetyGateError)):
            w.qualify()
    assert w.qualify().sha256 == good


def test_a_changed_original_activation_is_found_by_the_repeated_comparison(qualified_world):
    w = qualified_world
    shard = max((w.root / "store" / "shards").glob("*.shard"), key=lambda p: p.stat().st_size)
    data = bytearray(shard.read_bytes())
    data[len(data) // 2] ^= 0x40
    with changed(shard, bytes(data)):
        try:
            assert w.qualify().verdict.verdict == "none"
        except Exception as exc:                                                    # noqa: BLE001 - the store refuses it
            assert type(exc).__name__ in ("ActivationStoreError", "SchemaError", "SafetyGateError"), exc


def test_documents_criteria_and_trust_are_those_of_the_campaign(qualified_world, tmp_path):
    from selfcorr.authorization.trust import load_synthetic_trust

    w, s = qualified_world, qualified_world.source()
    def none(source=s, **kw):
        q = Q.qualify(source, **{**dict(decisions=w.log, trust=load_synthetic_trust(w.trust), now=w.provider.now()), **kw})
        assert q.verdict.verdict == "none" and q.verdict.reasons
        return " ".join(q.verdict.reasons)
    assert "without their document" in none(s._replace(documents=s.documents[1:]))
    assert "belongs to no signed execution" in none(s._replace(documents=(*s.documents, s.documents[0].model_copy(
        update={"case_ids": ("natural-tv1-ari-1",)}))))
    assert "is not verified" in none(decisions=[])
    assert "not approved under the trust" in none(trust=None)
    other = DisposableSigner(tmp_path / "k")
    assert "not approved under the trust" in none(trust=load_synthetic_trust(other.trust_directory(tmp_path / "t")))


def test_another_policy_or_procedure_than_the_approved_one_supports_nothing(qualified_world, monkeypatch):
    monkeypatch.setattr(Q, "PROCEDURE_SHA256", "1" * 64)
    assert "another procedure" in " ".join(qualified_world.qualify().verdict.reasons)
    monkeypatch.undo()
    strict = N.Limits.model_validate({**N.LIMITS.model_dump(), "relative_l2": {**N.LIMITS.model_dump()["relative_l2"], "green": 1e-9}})
    monkeypatch.setattr(N, "LIMITS", strict)
    q = qualified_world.qualify()
    assert q.verdict.verdict == "none" and "another numerical policy" in " ".join(q.verdict.reasons)


@pytest.mark.usefixtures("needs_models")
def test_criteria_approved_after_an_observation_or_revoked_support_nothing(tmp_path):
    from datetime import timedelta

    w = M.MiniatureCampaign(tmp_path / "w")
    w.approve_criteria(at=w.provider.now() + timedelta(seconds=1))
    w.provider.seconds += 2                                                         # signed, but observed from here on
    w.calibrate()
    assert not any("criteria" in r for r in w.qualify().verdict.reasons)
    early = w.criteria.decision
    late = w.signer.decide(M.build_decision(**{**early.model_dump(exclude={"reconciliation_id"}), "decided_at": w.provider.now()}))
    assert late.decision.reconciliation_id != early.reconciliation_id               # no other decision takes its place
    assert any("not verified" in r for r in w.qualify(decisions=[late]).verdict.reasons)
    revoke(w.trust, decisions=[early.reconciliation_id])
    assert any("not verified" in r for r in w.qualify().verdict.reasons)


@pytest.mark.usefixtures("needs_models")
def test_criteria_that_follow_the_first_observation_are_refused(tmp_path, monkeypatch):
    from datetime import timedelta

    w = M.MiniatureCampaign(tmp_path / "w")
    w.approve_criteria(at=w.provider.now() + timedelta(days=1))                     # dated later than the work it should judge
    w.calibrate()
    w.provider.seconds += 2 * 86400
    assert any("after the first observation" in r for r in w.qualify().verdict.reasons)
    assert T0 < w.provider.now()


# -- status rules --------------------------------------------------------------------------------------------------------------------------


def zones(**n):
    return {"A-B": {"comparisons": sum(n.values()), "zones": {"green": 0, "investigate": 0, "undefined": 0, "fail": 0, **n}}}


@pytest.mark.parametrize("n,status", [({"green": 9999}, "pass"), ({"green": 9999, "investigate": 1}, "investigate"),
                                      ({"green": 9999, "undefined": 1}, "undefined"), ({"undefined": 1, "fail": 1}, "fail"), ({}, "not_run")])
def test_the_worst_single_outcome_governs(n, status):
    assert Q._numbers(zones(**n))[0] == status


def test_a_summary_that_contradicts_its_counts_fails():
    bad = zones(green=3)
    bad["A-B"]["comparisons"] = 4
    assert Q._numbers(bad)[0] == "fail"


def test_the_order_of_outcomes_never_lets_one_hide_a_worse_one():
    assert Q.worst_status([]) == "not_run"
    for i, worse in enumerate(Q.ORDER):
        assert all(Q.worst_status([x, worse, x]) == worse for x in Q.ORDER[i:])


def test_a_batch_row_misses_no_part(drifted_world):
    """An activation finding stays one when only distributions are asked for, and the reverse; a cut list counts as both."""
    e = Q.CaseEvidence(s := drifted_world.source(), {k: Q.EvidenceReader(s, d) for k, d in Q._documents(s)[0].items()})
    o = next(x for x in e.found[B2] if x.status == "investigate")
    assert {Q._part(o, "activation"), Q._part(o, "distribution")} >= {"investigate"}
    cut = o._replace(report={k: {**t, "not_green_listed_completely": False, "not_green": []} for k, t in o.report.items()})
    assert Q._part(cut, "distribution") == Q._part(cut, "activation") == "investigate"


@pytest.mark.usefixtures("needs_models")
def test_an_unqualified_hybrid_reference_supports_nothing(tmp_path):
    from selfcorr.testing.tv_execution_world import SyntheticCampaign

    w = SyntheticCampaign(tmp_path / "w", dtype="float32")
    r = w.execution("smoke", ["natural-tv1-ari-1", "cache-free-tv1-ari-1", "complete-causal-tv1-ari-1"])
    r.run_case("natural-tv1-ari-1")
    r.run_case("cache-free-tv1-ari-1")
    s = Q.QualificationSource(ledger=r.ledger, documents=(r.document,), assignments=w.assignments, results=w.root / "results", store=w.store,
                              manifest=w.manifest, plan=w.plan, architecture=w.architecture, supplement=w.supplement,
                              calibration=w.calibration)
    from selfcorr.authorization.trust import load_synthetic_trust

    q = Q.qualify(s, trust=load_synthetic_trust(w.trust), now=w.provider.now())
    text = " ".join(q.verdict.reasons)
    assert q.verdict.verdict == "none" and "unqualified" in text and "qualify no reference method" in text
    ok = [o for o in q.observations if o["case_id"] == "cache-free-tv1-ari-1" and o["kind"] == "numerical"]
    assert ok and all(o["status"] == "pass" and set(o["report"] or ()) == {"A-B", "A-C", "B-C"} for o in ok)     # green, and no method
    r.close()


def test_the_source_hands_over_what_the_campaign_was_signed_for(qualified_world):
    """Every object beside the ledger is only believed as far as something signed names it."""
    w, s = qualified_world, qualified_world.source()
    real = load_manifest()
    fewer = {**s.architecture, "num_hidden_layers": s.architecture["num_hidden_layers"] - 1}
    first = s.documents[0]
    for change, word in (({"architecture": fewer}, "architecture"), ({"plan": P.build_plan(real)}, "plan"),
                         ({"assignments": lambda d: w.assignments(first)}, "assignments")):
        with pytest.raises((SafetyGateError, SchemaError), match=word):
            w.qualify(source=s._replace(**change))


def test_an_earlier_campaign_is_handed_over_completely(failed_world, tmp_path):
    w = failed_world.successor(tmp_path / "w")
    w.approve_criteria()
    w.calibrate()
    s = w.source()
    (old,) = s.predecessors
    cut = s._replace(predecessors=(old._replace(documents=old.documents[:-1]),))
    assert any("earlier campaign" in r and "without their document" in r for r in w.qualify(source=cut).verdict.reasons)
    assert not any("earlier campaign" in r for r in w.qualify(source=s).verdict.reasons)
