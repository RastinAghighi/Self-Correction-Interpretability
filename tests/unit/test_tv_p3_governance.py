"""TV-1-P3: which record authorizes what. Researcher-controlled, managed and synthetic execution never stand in for each other.
Needs no model. OFFLINE / SYNTHETIC: disposable keys and temporary workspaces."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timedelta, timezone

import pytest

from selfcorr.authorization import researcher as R
from selfcorr.authorization.trust import TrustRefused
from selfcorr.authorization.verify import AuthorizationRefused, verified_decisions, verify_approval
from selfcorr.contracts.execution_plan import (DECISION_STATEMENT, LAUNCH_STATEMENT, RESEARCHER, ResearcherLaunch, SignedApproval,
                                               build_plan)
from selfcorr.contracts.operation_readiness import EvidenceBinding, OperationContext
from selfcorr.testing.m8_authorization import DisposableSigner, plan_for

NOW = datetime(2026, 9, 27, 12, tzinfo=timezone.utc)
MANIFEST = "ab" * 32
CONTEXT = OperationContext(
    operation="bounded_pretrained_validation", infrastructure_track="target_shared_pool", implementation_version="a" * 40, execution_scope="tvc-x: test",
    bound=EvidenceBinding(config_sha256="c" * 64, model_id="tiny_llama_4l", model_revision="a" * 40, tokenizer_revision="a" * 40),
    dependencies={"precision": "fp32", "backend": "hf_transformers"})


def plan(mode=RESEARCHER, purpose="synthetic_test", at=NOW, **over):
    made = plan_for(CONTEXT, execution_id="exec-governance", policies={"manifest_sha256": MANIFEST})
    data = made.model_dump(mode="json", exclude={"plan_id"})
    return build_plan(**{**data, "purpose": purpose, "execution_mode": mode, "proposed_at": at, "valid_from": at, "expires_at": at + timedelta(hours=4), **over})


@pytest.fixture
def ws(tmp_path):
    return R.initialize_workspace(tmp_path / "ws", "test researcher", purpose="synthetic_test")


@pytest.fixture
def signer(tmp_path):
    return DisposableSigner(tmp_path / "key")


def check(item, trust, now=NOW, **kw):
    return verify_approval(item, trust, now=now, production_purpose="technical_validation", **kw)


def test_a_launch_needs_no_key_and_claims_no_consent(ws):
    launch = R.record_launch(ws, plan(), MANIFEST)
    assert check(launch, ws).plan_id == launch.plan.plan_id
    assert launch.statement == LAUNCH_STATEMENT and "signature" not in launch.model_dump()
    assert "no cryptographic consent" in LAUNCH_STATEMENT and "no signature" in DECISION_STATEMENT


def test_a_launch_in_memory_is_none(ws):
    p = plan()
    item = ResearcherLaunch(plan=p, researcher=ws.identity, accounting_id=ws.accounting_id, manifest_sha256=MANIFEST, launched_at=p.valid_from)
    with pytest.raises(AuthorizationRefused, match="never recorded"):
        check(item, ws)


def test_a_changed_recorded_launch_is_none(ws):
    launch = R.record_launch(ws, plan(), MANIFEST)
    p = ws.directory / "launches" / f"{launch.plan.plan_id}.json"
    data = json.loads(p.read_text())
    data["plan"]["limits"]["money_minor_units"] = 99_999
    p.write_text(json.dumps(data))
    with pytest.raises((AuthorizationRefused, ValueError)):
        check(launch, ws)


@pytest.mark.parametrize("now", [NOW - timedelta(seconds=1), NOW + timedelta(hours=5)], ids=["before", "after"])
def test_the_period_of_a_launch(ws, now):
    with pytest.raises(AuthorizationRefused):
        check(R.record_launch(ws, plan(), MANIFEST), ws, now)


@pytest.mark.parametrize("kind", ["plans", "executions"])
def test_a_withdrawn_launch_is_refused(ws, kind):
    launch = R.record_launch(ws, plan(), MANIFEST)
    R.withdraw(ws, kind, launch.plan.plan_id if kind == "plans" else launch.plan.execution_id, "a mistake")
    with pytest.raises(AuthorizationRefused):
        check(launch, ws)


def test_managed_execution_still_needs_a_valid_signature(ws, signer, tmp_path):
    trust_dir = signer.trust_directory(tmp_path / "trust")
    from selfcorr.authorization.trust import load_synthetic_trust

    trust, p = load_synthetic_trust(trust_dir), plan(None)
    good = signer.approve(p)
    assert check(good, trust).plan_id == p.plan_id
    bad = good.model_copy(update={"signature": good.signature.replace("\n", "\nA", 2)})
    launch = R.record_launch(ws, plan(), MANIFEST)
    for item, text in ((bad, "signature"), (launch, "not a signed owner approval"), (signer.approve(plan()), "no managed plan")):
        with pytest.raises(AuthorizationRefused, match=text):
            check(item, trust)
    with pytest.raises(AuthorizationRefused):
        check(good, trust, NOW + timedelta(days=4000))


def test_a_signed_plan_is_no_launch(ws, signer):
    for p in (plan(None), plan()):
        approval = signer.approve(p)
        assert isinstance(approval, SignedApproval)
        with pytest.raises(AuthorizationRefused, match="no recorded launch"):
            check(approval, ws)


def test_a_synthetic_workspace_executes_no_real_plan(ws):
    with pytest.raises(AuthorizationRefused, match="technical_validation plan cannot be verified"):
        check(R.record_launch(ws, plan(purpose="technical_validation"), MANIFEST), ws)


def test_nothing_scientific_accepts_a_launch(ws):
    launch = R.record_launch(ws, plan(), MANIFEST)
    with pytest.raises(AuthorizationRefused, match="nothing scientific"):
        verify_approval(launch, ws, now=NOW)
    with pytest.raises(ValueError):
        plan(purpose="scientific")


def test_a_real_launch_is_recorded_when_it_happens(tmp_path):
    ws = R.initialize_workspace(tmp_path / "real", "test researcher")
    with pytest.raises(TrustRefused, match="when it happens"):
        R.record_launch(ws, plan(purpose="technical_validation"), MANIFEST)


# -- one accounting history


def test_no_real_history_is_established(tmp_path):
    ws = R.initialize_workspace(tmp_path / "real", "test researcher")
    assert R.accounting_anchor() is None
    with pytest.raises(TrustRefused, match="none is created silently"):
        ws.accounting_root


def test_only_the_named_history_counts(tmp_path, monkeypatch):
    a, b = (R.initialize_workspace(tmp_path / k, "test researcher") for k in "ab")
    monkeypatch.setattr(R, "accounting_anchor", lambda: a.accounting_id)
    assert a.accounting_root == a.directory / "accounting"
    with pytest.raises(TrustRefused, match="no new capacity"):
        b.accounting_root
    with pytest.raises(TrustRefused, match="second one"):
        R.initialize_workspace(tmp_path / "c", "test researcher")


@pytest.mark.parametrize("move", [shutil.copytree, shutil.move])
def test_a_copied_or_moved_history_counts_nothing(ws, tmp_path, move):
    move(str(ws.directory), str(tmp_path / "other"))
    with pytest.raises(TrustRefused, match="another place"):
        R.load_workspace(tmp_path / "other")


def test_the_other_governance_gives_no_second_history(tmp_path, monkeypatch):
    ws = R.initialize_workspace(tmp_path / "real", "test researcher")
    managed = tmp_path / "managed"
    (managed / "campaign-tvc-x").mkdir(parents=True)
    monkeypatch.setattr(R.T, "production_accounting_directory", lambda: managed)
    record = managed / "campaign-tvc-x" / "campaign.json"
    record.write_text(json.dumps({"configuration": {"plan_sha256": "d" * 64}}))
    assert R.other_history_problems(ws, "e" * 64) == []
    assert "managed execution already accounts" in R.other_history_problems(ws, "d" * 64)[0]
    record.write_text("{broken")
    assert R.other_history_problems(ws, "e" * 64)

    class Managed:
        purpose = "production"

    assert R.other_history_problems(Managed(), "d" * 64) == []
    monkeypatch.setattr(R, "accounting_anchor", lambda: ws.accounting_id)
    assert "researcher-controlled accounting history" in R.other_history_problems(Managed(), "d" * 64)[0]


# -- decisions


def decide(ws, **over):
    return R.record_decision(ws, **{**dict(
        kind="resolve_failure", operation=CONTEXT.operation, explanation="the cause was found", report_ref="report", now=NOW,
        failed_evidence_id="gev_" + "a" * 24, relied_on_evidence_id="gev_" + "b" * 24), **over})


def test_the_time_and_the_mode_of_a_decision_are_not_chosen(ws):
    for k, v in (("decided_at", NOW), ("purpose", "scientific"), ("execution_mode", None)):
        with pytest.raises(TrustRefused, match="follow from the workspace"):
            decide(ws, **{k: v})


def test_a_superseded_or_withdrawn_decision_is_in_force_no_longer(ws):
    a = decide(ws)
    b = decide(ws, explanation="a better account", supersedes=[a.decision.reconciliation_id])
    assert a.decision.reconciliation_id in ws.revocations()["decisions"]
    R.withdraw(ws, "decisions", b.decision.reconciliation_id, "it was wrong")
    assert {a.decision.reconciliation_id, b.decision.reconciliation_id} <= ws.revocations()["decisions"]
    assert len(ws.decisions()) == 2                              # both stay readable
    with pytest.raises(TrustRefused, match="only a decision of this workspace"):
        decide(ws, explanation="x", supersedes=["rec_" + "0" * 24])


def test_a_damaged_withdrawal_ends_everything(ws):
    launch = R.record_launch(ws, plan(), MANIFEST)
    (ws.directory / "withdrawals" / "x.json").write_text("{}")
    with pytest.raises(TrustRefused, match="malformed"):
        check(launch, ws)


def test_a_decision_counts_only_under_its_own_governance(ws, signer, tmp_path):
    from selfcorr.authorization.trust import load_synthetic_trust
    from selfcorr.authorization.verify import _authentic

    item, trust = decide(ws), load_synthetic_trust(signer.trust_directory(tmp_path / "trust"))
    assert _authentic(item, ws, NOW)[1] is None
    assert "other governance" in _authentic(item, trust, NOW)[1]
    assert verified_decisions([item], ws, now=NOW) == ({}, [])   # a failure decision is no campaign decision


# -- limits, records without a mode, readiness


def test_a_launch_cannot_name_other_limits():
    """An owner's signature could cover other figures. A launch covers the approved ones only."""
    from types import SimpleNamespace as S

    from selfcorr.validation.technical.campaign_ledger import CampaignLedger
    from selfcorr.validation.technical.resources import approved_identities

    configuration, policy = approved_identities()
    assert policy == "4a9ac5888c2b18d62a6cdae59a1899f50393bc9ce9953890006dbb3f11edadb2"      # version 2 (TV-1-P5); version 1 was 6273352f...
    source = CampaignLedger._policy_problems
    fake = lambda c, r: S(authority=S(mode=RESEARCHER, synthetic=False), plan=S(policies={}), quote=None, configuration=S(sha256=c),  # noqa: E731
                          policy=S(sha256=r, nesting_problems=lambda _: [], phase=S(name="TV-1")), phases=())
    told = lambda c, r: [x for x in source(fake(c, r)) if "sets no limits" in x]  # noqa: E731
    assert told(configuration, policy) == [] and len(told("0" * 64, "1" * 64)) == 2


def test_records_without_a_mode_are_unchanged():
    p = plan(None)
    assert "execution_mode" not in p.model_dump(mode="json") and plan().plan_id != p.plan_id
    assert type(p).model_validate(p.model_dump(mode="json")).plan_id == p.plan_id


def test_a_decision_of_a_researcher_supports_no_scientific_kind():
    from selfcorr.contracts.execution_plan import build_decision

    with pytest.raises(ValueError):
        build_decision(kind="resolve_failure", purpose="scientific", execution_mode=RESEARCHER, operation=CONTEXT.operation, explanation="x",
                       report_ref="r", decided_at=NOW, failed_evidence_id="gev_" + "a" * 24, relied_on_evidence_id="gev_" + "b" * 24)


def test_every_open_item_is_classified_and_none_needs_a_later_step():
    from selfcorr.validation.technical import proposal as X

    rows = {r["item"]: r for r in X.researcher_checklist()}
    assert len(X.NEEDS) == 16 and set(rows) == {n.item for n in X.NEEDS} | {X.ACCOUNTING, X.PUBLISHED, X.BINDING}
    assert {r["status"] for r in rows.values()} == set(X.Status.__args__)
    assert rows["owner identity and trust"]["status"] == "managed execution only"
    assert [k for k, r in rows.items() if r["step"] == "D"] == ["signed execution authorization"]      # no result of the smoke before the smoke
    done = {k for k, r in rows.items() if r["status"] == "satisfied offline"}
    assert done == {"metadata bound (G6)", "operation limits", "clear incident record", X.PUBLISHED, "standard storage boundary"}      # the last two: TV-1-P6


def test_a_history_made_for_another_place_counts_only_there(tmp_path):
    there = tmp_path / "there"
    made = R.initialize_workspace(tmp_path / "here", "test researcher", place=R._place(there))
    with pytest.raises(TrustRefused, match="another place"):
        R.load_workspace(tmp_path / "here")
    shutil.copytree(tmp_path / "here", there)
    assert R.load_workspace(there).accounting_id == made.accounting_id
    with pytest.raises(TrustRefused, match="absolute"):
        R.initialize_workspace(tmp_path / "x", "test researcher", place="relative/path")
