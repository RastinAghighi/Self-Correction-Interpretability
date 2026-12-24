"""TV-I2.3: qualification and reconciliation over the real recovery, retry and resource paths (IV8, IV10, IR17, IR18).
Each test runs its own SYNTHETIC miniature campaign."""

from __future__ import annotations

import pytest

pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.authorization.ledger import LedgerRefused
from selfcorr.errors import SafetyGateError
from selfcorr.testing import tv_qualification_world as M
from selfcorr.validation.technical import numerics as N
from selfcorr.validation.technical import qualification as Q
from selfcorr.validation.technical import reader as R
from selfcorr.validation.technical import reconciliation as RC
from selfcorr.validation.technical import runner as X
from selfcorr.validation.technical.campaign_ledger import CampaignRefused
from tests.unit.test_tv_i23_qualification import by_id
from tests.unit.test_tv_i23_reconciliation import NEW, states

BATCH = ["batch-qual-24-b1", "cache-free-batch-qual-24", "solo-batch-qual-24-rows2to2", "cache-free-batch-qual-24-rows2to2",
         "batch-qual-48-b1", "cache-free-batch-qual-48"]


@pytest.fixture
def w(tmp_path):
    """Everything before the batches of the independent qualification."""
    w = M.MiniatureCampaign(tmp_path / "w")
    w.approve_criteria()
    w.calibrate()
    w.approve_calibration()
    w.natural_qualification()
    return w


def resumed(w, name, ids):
    """Another process with the same signed documents."""
    w.members = [x for x in w.members if x[1].approval.plan.execution_id != f"exec-{name}"]
    return w.execution(name, ids, operation=M.QUALIFICATION, origin=M.FEED, take_over="the first process ended")


def test_an_interrupted_operation_qualifies_only_with_its_one_attributed_retry(w):
    w.batch_qualification(skip=[M.B2])
    kw = dict(name="qualification-b2", operation=M.QUALIFICATION, origin=M.FEED)
    w.killed(M.B2, "generated", [M.B2], before=lambda: (setattr(w.provider, "seconds", w.provider.seconds + 1), w.provider.report(
        "process_interrupted", "sim-1")), **kw)
    r = resumed(w, "qualification-b2", [M.B2])
    r.recover()
    r.close()
    q = w.qualify()                                                                 # interrupted, and nothing yet in its place
    assert "24x2" not in q.verdict.supported_cells and {i["category"] for i in q.incidents} == {"F9"}
    before = [i["incident_id"] for i in q.incidents]
    assert RC.proposal_for(w.source(), before[0], "completed_retry")["problems"]
    r = resumed(w, "qualification-b2", [M.B2])
    r.run_case(M.B2)
    with pytest.raises(CampaignRefused):                                            # no second retry
        r.run_case(M.B2)
    r.close()
    q = w.qualify()                                                                 # a retry alone settles no incident
    assert "24x2" not in q.verdict.supported_cells and [i["incident_id"] for i in q.incidents] == before
    used = q.accounting["retry_reserve"]["charged"]["generation_attempts"]
    for i in before:
        w.dispose(i, "completed_retry")
    q = w.qualify()
    assert q.verdict.verdict == "full" and {i["state"] for i in q.incidents} == {"resolved"}
    assert used == 2 == q.accounting["retry_reserve"]["charged"]["generation_attempts"]             # a decision returns nothing
    assert any(o["kind"] == "execution" and o["status"] == "incomplete" for o in q.observations)    # and hides nothing


@pytest.mark.parametrize("point", ["stored", "published"])
def test_a_process_that_ends_around_the_publication_loses_or_multiplies_nothing(w, point):
    """Stored without a published result and without a notice: a failure. Published: continued, and counted once."""
    w.batch_qualification(skip=[M.B2])
    w.killed(M.B2, point, [M.B2], name="qualification-b2", operation=M.QUALIFICATION, origin=M.FEED)
    r = resumed(w, "qualification-b2", [M.B2])
    r.recover()
    assert r.recover() == {}
    r.close()
    q, again = w.qualify(), w.qualify()
    assert q.sha256 == again.sha256
    rows = [o for o in q.observations if o["case_id"] == M.B2 and o["kind"] == "execution"]
    if point == "published":
        assert q.verdict.verdict == "full" and len([o for o in rows if o["status"] == "pass"]) == 2 and not q.incidents
    else:
        assert q.verdict.verdict in ("none", "restricted") and "24x2" not in q.verdict.supported_cells and q.incidents


def test_an_operation_in_progress_is_no_evidence(w):
    w.batch_qualification(skip=[M.B2])
    w.killed(M.B2, "generated", [M.B2], name="qualification-b2", operation=M.QUALIFICATION, origin=M.FEED)
    with pytest.raises(LedgerRefused, match="open session"):                        # it may still be running
        w.qualify()
    resumed(w, "qualification-b2", [M.B2]).close()                                  # known to have ended, not yet recovered
    q = w.qualify()                                                                 # reserved, neither settled nor recovered
    assert "24x2" not in q.verdict.supported_cells and q.accounting["states"]["reserved"]
    assert any(i["category"] == "F11" for i in q.incidents) or by_id(q)["A3:execution_and_termination@24x2"].status != "pass"


@pytest.mark.parametrize("how,category", [("memory", "F8"), ("time", None), ("store", None)])
def test_a_resource_or_storage_failure_is_an_incident_without_a_retry(w, how, category, monkeypatch):
    import torch

    def oom(model):
        def pre(m, a):
            if a[0].shape[0] == 2 if a else False:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        model.model.layers[0].register_forward_pre_hook(pre)

    def late(model):
        def pre(m, a):
            w.provider.seconds += 1000                 # beyond the time of the operation, not of the allocation
        model.model.layers[0].register_forward_pre_hook(pre)

    def store(model):
        real = w.store.verified_block if hasattr(w.store, "verified_block") else None
        monkeypatch.setattr(X, "verify_store", lambda *a, **k: (_ for _ in ()).throw(OSError("disk error")))
        return real

    w.batch_qualification(defect={"memory": oom, "time": late, "store": store}[how], expect=[M.B2])
    monkeypatch.undo()
    q = w.qualify()
    assert "24x2" not in q.verdict.supported_cells and q.incidents
    assert all(i["state"] == "open" and i["disposition"] != "diagnostic" for i in q.incidents)
    assert category is None or {i["category"] for i in q.incidents} == {category}
    r = resumed(w, "qualification-b2", [M.B2])
    with pytest.raises(SafetyGateError):
        r.run_case(M.B2)
    r.close()
    if category == "F8":                               # isolated: the other cells keep their support
        assert (q.verdict.verdict, sorted(q.verdict.supported_cells)) == ("restricted", ["24x1", "48x1"])


def test_the_unchanged_comparison_can_answer_a_wrong_finding(w, monkeypatch):
    """The runner reports an investigation that the stored states do not contain. Neither the evaluation nor the owner
    alone clears it: both the repeated comparison and a decision that names it are needed."""
    real = X.sequence_outcomes
    strict = N.Limits.model_validate({**N.LIMITS.model_dump(), "relative_l2": {**N.LIMITS.model_dump()["relative_l2"], "green": 1e-12}})

    def wrong(*a, **k):
        return real(*a, **{**k, "limits": strict})
    monkeypatch.setattr(X, "sequence_outcomes", wrong)
    w.stage("first", ["batch-qual-24-b1", "cache-free-batch-qual-24"], operation=M.QUALIFICATION, origin=M.FEED)
    monkeypatch.setattr(X, "sequence_outcomes", real)
    w.stage("rest", [*BATCH[2:], M.B2], operation=M.QUALIFICATION, origin=M.FEED)
    q = w.qualify()
    assert q.verdict.verdict == "none" and any("computed again" in o["detail"] for o in q.observations)
    (i,) = q.incidents
    assert i["disposition"] == "investigation"
    w.dispose(i["incident_id"], "frozen_methodology")
    q = w.qualify()
    assert q.verdict.verdict == "full" and q.incidents[0]["route"] == "frozen_methodology" and q.incidents[0]["replacement_evidence"]
    assert any(o["status"] == "investigate" for o in q.observations)                # the original classification is kept
    assert R.CampaignReader is not None


def test_an_amended_policy_needs_approval_and_independent_evidence(drifted_world, tmp_path, monkeypatch):
    """The finding of the earlier campaign under a policy that the owner amended afterwards. The amended criteria judge a
    NEW campaign; the earlier observations are never judged again."""
    data = N.LIMITS.model_dump()
    wide = N.Limits.model_validate({**data, "relative_l2": {**data["relative_l2"], "green": data["relative_l2"]["green"] * 1.5}})
    old = drifted_world.source()
    monkeypatch.setattr(N, "LIMITS", wide)
    w = drifted_world.successor(tmp_path / "w")
    w._frozen()                                                                     # the plan is bound to its limits
    w.complete()
    ids = [s.incident.incident_id for s in states(w)]
    assert ids and all(s.incident.numerical_policy_sha256 != wide.sha256 for s in states(w))
    assert w.qualify().verdict.verdict == "restricted"
    assert RC.proposal_for(w.source(), ids[0], "corrective_implementation")["problems"]
    for i in ids:
        w.dispose(i, "methodology_amendment")
    q = w.qualify()
    assert q.verdict.verdict == "full" and {i["route"] for i in q.incidents} == {"methodology_amendment"}
    # without the approval of the amended criteria the same decisions have no effect
    from selfcorr.authorization.trust import load_synthetic_trust

    got = Q.qualify(w.source(), decisions=[d for d in w.log if d.decision.kind != "approve_criteria"], trust=load_synthetic_trust(w.trust),
                    now=w.provider.now())
    assert got.verdict.verdict == "none" and {i["state"] for i in got.incidents} == {"open"}
    assert old.ledger.campaign_id == "tvc-synthetic"


def test_a_chain_of_campaigns_keeps_every_open_incident(failed_world, tmp_path):
    """A second campaign that corrected nothing, then a third that did: the incidents of both earlier ones are asked for."""
    second = failed_world.successor(tmp_path / "2").complete(defect=M.numerical_defect(0.05))
    third = second.successor(tmp_path / "3", commit=NEW, name="tvc-synthetic-3").complete()
    found = states(third)
    assert {s.campaign_id for s in found} == {"tvc-synthetic", "tvc-synthetic-2"} and {s.state for s in found} == {"open"}
    first = [s for s in found if s.campaign_id == "tvc-synthetic"]
    for s in first:
        third.dispose(s.incident.incident_id, "resolve_failure")
    assert {s.campaign_id for s in states(third) if s.state == "open"} == {"tvc-synthetic-2"}       # no decision covers its neighbour
    assert "24x2" not in third.qualify().verdict.supported_cells


def test_a_repetition_corrects_no_failure_even_with_a_signature(failed_world, tmp_path):
    """Same implementation, same configuration, green this time. The owner signs D-328 over evidence that would do for a
    corrected one; the evaluation derives no such evidence and says why."""
    from selfcorr.testing.m8_authorization import failure_decision

    w = failed_world.successor(tmp_path / "w").complete()
    s = states(w)[0]
    p = RC.proposal_for(w.source(), s.incident.incident_id, "resolve_failure")
    assert any("nothing was corrected" in x for x in p["problems"]) and p["relied_on"] is None
    from selfcorr.contracts.operation_readiness import GateEvidence, content_identifier

    data = {**p["failed"].model_dump(mode="json", exclude={"evidence_id"}), "status": "passed", "report_ref": "somewhere"}
    claimed = GateEvidence.model_validate({**data, "evidence_id": content_identifier(GateEvidence, data)})
    d = w.signer.decide(failure_decision(p["failed"], claimed, decided_at=w.provider.now()))
    got = next(x for x in states(w, [*w.log, d]) if x.incident.incident_id == s.incident.incident_id)
    assert got.state == "open" and any("nothing was corrected" in r for r in got.reasons)


def test_other_limits_do_not_settle_a_failure(failed_world, tmp_path, monkeypatch):
    data = N.LIMITS.model_dump()
    wide = N.Limits.model_validate({**data, "relative_l2": {**data["relative_l2"], "fail": data["relative_l2"]["fail"] * 10}})
    failed_world.source()
    monkeypatch.setattr(N, "LIMITS", wide)
    w = failed_world.successor(tmp_path / "w", commit=NEW)
    w._frozen()
    w.complete()
    for s in states(w):
        assert any("policy changed" in x for x in RC.proposal_for(w.source(), s.incident.incident_id, "resolve_failure")["problems"])
    assert "24x2" not in w.qualify().verdict.supported_cells
