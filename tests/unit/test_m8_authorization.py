"""M8 trusted owner authorization: verification, refusals and cumulative accounting (D-327, D-338, D-339).

Every signing identity is generated inside the test's temporary directory."""

from __future__ import annotations

import json
from datetime import timedelta

import pytest

from selfcorr.authorization import trust as T
from selfcorr.authorization import verify as V
from selfcorr.authorization.ledger import BudgetExhausted, ExecutionLedger, LedgerRefused
from selfcorr.contracts.execution_plan import (DECISION_NAMESPACE, ExecutionPlan, SignedApproval, build_plan,
                                               signing_text)
from selfcorr.contracts.operation_readiness import evaluate_operation
from selfcorr.errors import SafetyGateError
from selfcorr.testing import m8_authorization as A
from selfcorr.testing import target_builders as tb
from tests.unit.test_m8_readiness import BOUND, contexts, everything, record, req_of

# M8.1 (D-348): readiness now requires each record's supporting report to exist and be intact. These tests are about
# other rules, so every record gets an intact report; missing and modified reports: test_m81_evidence_integrity.py.
evaluate_operation = tb.with_intact_reports(evaluate_operation)
OP = "bounded_pretrained_validation"
NOW = A.T0 + timedelta(days=1)


def clock():
    return NOW


@pytest.fixture(scope="module")
def signers(tmp_path_factory):
    root = tmp_path_factory.mktemp("signers")
    return A.DisposableSigner(root / "owner"), A.DisposableSigner(root / "other")


@pytest.fixture
def trust(signers, tmp_path):
    return T.load_synthetic_trust(signers[0].trust_directory(tmp_path / "trust"))


@pytest.fixture
def ctx():
    return tb.readiness_context(OP, bound=BOUND)


def test_the_reviewed_text_states_every_field_and_is_deterministic(ctx):
    plan = A.plan_for(ctx, title="two\nlines")
    text = signing_text(plan)
    assert text == signing_text(ExecutionPlan.from_dict(plan.to_dict()))
    for leaf in ("limits.questions: 100", "bound.model_id:", "execution_id:", "resume_policy:", "expires_at:"):
        assert leaf in text
    assert '"two\\nlines"' in text                                     # a value cannot imitate another line


def test_an_authentic_plan_verifies_and_every_alteration_is_refused(signers, trust, ctx, tmp_path):
    owner, other = signers
    plan = A.plan_for(ctx)
    good = owner.approve(plan)
    assert V.verify_approval(good, trust, now=NOW) == plan

    def refused(approval, match, t=trust, now=NOW):
        with pytest.raises(V.AuthorizationRefused, match=match):
            V.verify_approval(approval, t, now=now)

    more = A.plan_for(ctx, limits={"questions": 1000})
    refused(SignedApproval(plan=more, signature=good.signature), "not the trusted owner's signature")
    refused(other.approve(plan), "not the trusted owner's signature")                      # wrong signer
    refused(good, "not the trusted owner's signature",                                     # wrong trust anchor
            T.load_synthetic_trust(other.trust_directory(tmp_path / "t2")))
    refused(owner.approve(plan, DECISION_NAMESPACE), "not the trusted owner's signature")  # signed for another use
    altered = plan.model_copy(update={"scope": "everything"})                              # skips validation
    with pytest.raises(ValueError, match="plan_id"):
        SignedApproval(plan=altered, signature=good.signature)
    refused(good.model_copy(update={"plan": altered}), "not valid")
    refused(good, "missing trust configuration", None)
    refused(tb.readiness_authorization(OP), "not a signed owner approval")                # structural record
    refused(good, "expired", now=plan.expires_at)
    refused(good, "not valid before", now=A.T0 - timedelta(seconds=1))
    A.revoke(trust.directory, plans=[plan.plan_id])
    refused(good, "revoked")
    A.revoke(trust.directory, executions=[plan.execution_id])
    refused(good, "revoked")
    (trust.directory / "revocations.json").write_text("{}", encoding="utf-8")
    with pytest.raises(T.TrustRefused, match="revocation"):
        V.verify_approval(good, trust, now=NOW)


@pytest.mark.parametrize("change", ["operation", "implementation", "config", "model", "release", "scope",
                                    "threshold", "component"])
def test_an_approval_covers_only_what_it_names(signers, trust, ctx, change):
    approval = signers[0].approve(A.plan_for(ctx))
    alt = {"operation": lambda: tb.readiness_context("bounded_pretrained_generation_validation", bound=BOUND),
           "implementation": lambda: tb.readiness_context(OP, bound=BOUND, implementation_version="b" * 40),
           "config": lambda: tb.readiness_context(OP, bound={**BOUND, "config_sha256": "d" * 64}),
           "model": lambda: tb.readiness_context(OP, bound={**BOUND, "model_revision": "1" * 40}),
           "release": lambda: tb.readiness_context(OP, bound={**BOUND, "release_id": "drel_" + "6" * 24}),
           "scope": lambda: tb.readiness_context(OP, bound=BOUND, scope="larger"),
           "threshold": lambda: tb.readiness_context(OP, bound=BOUND, activation_tolerance=0.5),
           "component": lambda: ctx.model_copy(update={"dependencies": {"precision": "BF16"}})}[change]()
    assert V.verify_for_context([approval], trust, ctx, now=NOW)[0]
    verified, authorized, why = V.verify_for_context([approval], trust, alt, now=NOW)
    assert not verified and not authorized and any("does not cover" in x for x in why)


def test_plans_leave_nothing_open(ctx):
    with pytest.raises(ValueError, match="bindings open"):
        A.plan_for(ctx, bound={**BOUND, "tokenizer_revision": None})
    with pytest.raises(ValueError, match="currency"):
        A.plan_for(ctx, limits={"money_minor_units": 5})
    data = A.plan_for(ctx).to_dict()
    del data["limits"]["gpu_seconds"]
    with pytest.raises(ValueError):
        build_plan(**{k: v for k, v in data.items() if k != "plan_id"})
    with pytest.raises(ValueError, match="engineering"):
        A.plan_for(tb.readiness_context("offline_infrastructure_tests"), purpose="scientific")


@pytest.mark.usefixtures("derivable_qualification")                 # TV-I2.3: see test_m8_readiness.py
def test_shared_evaluation_trusts_only_a_verified_production_approval(signers, trust, ctx, tmp_path, monkeypatch):
    owner = signers[0]
    c, ev = contexts(), everything()
    structural = evaluate_operation(c[OP], ev, [tb.readiness_authorization(OP, bound=BOUND)], c)
    assert structural.ready and structural.authorization_record_matches and not structural.authorized_for_execution
    # synthetic approval on a scientific operation: verified as a test document, never an authorization
    r = evaluate_operation(c[OP], ev, (), c, approvals=[owner.approve(A.plan_for(c[OP]))], trust=trust, now=NOW)
    assert r.authorization_verified and not r.authorized_for_execution
    assert any("synthetic test trust" in b for b in r.blockers)
    # a scientific plan needs the production location, which this repository and this test do not have
    sci = A.plan_for(c[OP], purpose="scientific", valid_from=A.T0, expires_at=A.T0 + timedelta(days=36500))
    r = evaluate_operation(c[OP], ev, (), c, approvals=[owner.approve(sci)], trust=trust, now=NOW)
    assert not r.authorization_verified and not r.authorized_for_execution
    with pytest.raises(T.TrustRefused):
        T.load_production_trust()
    # stand-in production directory: refused while this account could replace it ...
    d = owner.trust_directory(tmp_path / "prod", purpose="production")
    monkeypatch.setattr(T, "production_trust_directory", lambda: d)
    with pytest.raises(T.TrustRefused, match="writable by the executing account"):
        T.load_production_trust()
    # ... and only with that condition met does the evaluation report authorization
    monkeypatch.setattr(T, "_writable", lambda _d: False)
    # (T0 is a fixture date: production ignores a caller's clock, so the plan must be valid now)
    prod = T.load_production_trust()
    now_plan = A.plan_for(c[OP], purpose="scientific", valid_from=A.T0 - timedelta(days=36500),
                          expires_at=A.T0 + timedelta(days=36500))
    r = evaluate_operation(c[OP], ev, (), c, approvals=[owner.approve(now_plan)], trust=prod)
    assert r.authorization_verified and r.authorized_for_execution
    # an unready operation is never authorized, however authentic the approval
    r = evaluate_operation(c[OP], [], (), c, approvals=[owner.approve(now_plan)], trust=prod)
    assert not r.ready and not r.authorized_for_execution
    # the runtime entry point still refuses: this checkpoint executes nothing scientific
    from selfcorr.generation.readiness import require_generation_operation

    with pytest.raises(SafetyGateError, match="refused"):
        require_generation_operation(OP, namespace="scientific", synthetic=False, release_kind="scientific",
                                     backend="hf_transformers", pretrained=True, evidence=ev,
                                     implementation_version=tb.READINESS_IMPL,
                                     **{k: v for k, v in tb.READINESS_BOUND.items()})


def test_the_trust_identity_cannot_come_from_the_repository_or_be_ambiguous(signers, tmp_path, monkeypatch):
    owner, other = signers
    d = owner.trust_directory(tmp_path / "t")
    (d / "allowed_signers").write_text(f"{owner.name} {owner.public}\n{owner.name} {other.public}\n", "utf-8")
    with pytest.raises(T.TrustRefused, match="exactly one"):
        T.load_synthetic_trust(d)
    (d / "allowed_signers").write_text(f"* {owner.public}\n", "utf-8")
    with pytest.raises(T.TrustRefused, match="allowed_signers"):
        T.load_synthetic_trust(d)
    with pytest.raises(T.TrustRefused, match="missing trust"):
        T.load_synthetic_trust(tmp_path / "absent")
    monkeypatch.setattr(T, "production_trust_directory", lambda: T._source_checkout() / "docs")
    with pytest.raises(T.TrustRefused, match="outside the source checkout"):
        T.load_production_trust()
    # a synthetic directory is never accepted as production trust, nor the reverse
    with pytest.raises(T.TrustRefused, match="is for"):
        T.load_synthetic_trust(owner.trust_directory(tmp_path / "p", purpose="production"))


@pytest.mark.usefixtures("derivable_qualification")
def test_only_the_owner_reconciles_a_failure_and_history_stays_visible(signers, trust):
    owner, other = signers
    op, rid = "offline_infrastructure_tests", "offline_suite"
    c = contexts()
    ok, bad = record(op, req_of(op, rid)), record(op, req_of(op, rid), status="failed")
    ev = [*everything(skip={(op, rid)}), ok, bad]
    decision = A.failure_decision(bad, ok)
    def run(items, t=trust):
        return evaluate_operation(c[op], ev, (), c, reconciliations=items, trust=t, now=NOW)
    assert not run([]).ready
    r = run([owner.decide(decision)])
    assert r.ready and r.reconciled[0]["failed"] == bad.evidence_id and not r.conflicts
    for items, t, why in (([other.decide(decision)], trust, "unauthorized supersession"),
                          ([owner.decide(decision)], None, "missing trust")):
        r = run(items, t)
        assert not r.ready and any(why in b for b in r.blockers)
    wrong = A.failure_decision(bad, record(op, req_of(op, "contracts_implemented")))
    assert not run([owner.decide(wrong)]).ready
    A.revoke(trust.directory, decisions=[decision.reconciliation_id])
    assert not run([owner.decide(decision)]).ready
    A.revoke(trust.directory)
    # synthetic trust never settles scientific evidence
    sop, srid = "execution_configuration_validation", "multi_metric_numerics"
    s_ok, s_bad = record(sop, req_of(sop, srid)), record(sop, req_of(sop, srid), status="failed")
    r = evaluate_operation(c[sop], [*everything(skip={(sop, srid)}), s_ok, s_bad], (), c, trust=trust, now=NOW,
                           reconciliations=[owner.decide(A.failure_decision(s_bad, s_ok))])
    assert r.result_state == "conflicting" and any("synthetic test trust" in b for b in r.blockers)


# ------------------------------------------------------------------------------------------------ accounting
@pytest.fixture
def world(signers, trust, ctx, tmp_path):
    def ledger(name="run", plan=None, **kw):
        return ExecutionLedger(tmp_path / name, signers[0].approve(plan or A.plan_for(ctx)), trust, ctx,
                               clock=kw.pop("clock", clock), **kw)
    return ledger


def test_limits_are_cumulative_over_rounds_and_resumptions(world):
    with world() as led:
        for i in range(3):
            assert led.reserve(f"round-{i}", {"questions": 20})
            led.settle(f"round-{i}", {"questions": 20}, evidence=f"round record {i}")
        assert led.remaining("questions") == 40                         # authorized 100, admitted 60
    with world() as led:                                                # resumed: no new approval, no new budget
        assert led.remaining("questions") == 40
        with pytest.raises(BudgetExhausted, match="40 of 100 remain") as e:
            led.reserve("round-3", {"questions": 41})
        assert e.value.dimension == "questions" and "round-3" not in led.outstanding()
        led.reserve("round-3", {"questions": 40})
        with pytest.raises(BudgetExhausted):                            # each round alone would have fitted
            led.reserve("round-4", {"questions": 1})
        with pytest.raises(BudgetExhausted):
            led.reserve("paid", {"external_calls": 1})                  # zero means none


def test_unknown_expenditure_stays_charged_until_settled_from_evidence(world):
    led = world().open()
    led.reserve("round-0", {"questions": 30, "generated_tokens": 3000})
    # the process ends here: the session is never closed and the outcome is unknown
    with pytest.raises(LedgerRefused, match="already has an open session"):
        world().open()
    again = world().open(take_over="the first process was observed to terminate")
    assert again.interrupted_session == 0 and again.remaining("questions") == 70
    assert again.reserve("round-0", {"questions": 30, "generated_tokens": 3000}) is False     # not charged twice
    with pytest.raises(LedgerRefused, match="other amounts"):
        again.reserve("round-0", {"questions": 5})
    again.settle("round-0", {"questions": 30, "generated_tokens": 1200}, evidence="collection history")
    again.settle("round-0", {"questions": 30, "generated_tokens": 1200}, evidence="collection history")
    with pytest.raises(LedgerRefused, match="never rewritten"):
        again.settle("round-0", {"questions": 0}, evidence="wishful")
    u = again.usage()
    assert u["questions"]["remaining"] == 70 and u["generated_tokens"]["remaining"] == 98_800
    again.close()
    world().open().close()


def test_use_above_a_reservation_is_recorded_not_hidden(world):
    with world() as led:
        led.reserve("a", {"storage_bytes": 9_000_000})
        led.settle("a", {"storage_bytes": 12_000_000}, evidence="store inventory")
        assert led.usage()["storage_bytes"]["over_limit"] == 2_000_000 and led.remaining("storage_bytes") == 0


def test_expiry_and_revocation_stop_new_work_but_completed_work_is_still_accounted(world, trust, ctx):
    now = [NOW]
    with world(clock=lambda: now[0]) as led:
        led.reserve("a", {"questions": 1})
        A.revoke(trust.directory, executions=["exec-test-001"])
        with pytest.raises(V.AuthorizationRefused, match="revoked"):
            led.reserve("b", {"questions": 1})
        A.revoke(trust.directory)
        now[0] = A.T0 + timedelta(days=31)
        with pytest.raises(V.AuthorizationRefused, match="expired"):
            led.reserve("b", {"questions": 1})
        led.settle("a", {"questions": 1}, evidence="round record")
    with pytest.raises(V.AuthorizationRefused):
        world(clock=lambda: now[0])


def test_an_approval_is_not_reusable_and_a_changed_plan_needs_its_own(world, ctx, trust, signers, tmp_path):
    world().open().close()
    for plan in (A.plan_for(ctx, limits={"questions": 500}), A.plan_for(ctx, execution_id="exec-test-002")):
        with pytest.raises(LedgerRefused, match="never reused"):
            world(plan=plan).open()
    once = A.plan_for(ctx, execution_id="exec-test-003", resume_policy="no_resume")
    world("once", plan=once).open().close()
    with pytest.raises(LedgerRefused, match="does not permit resuming"):
        world("once", plan=once).open()
    other = tb.readiness_context(OP, bound={**BOUND, "config_sha256": "d" * 64})
    with pytest.raises(V.AuthorizationRefused, match="does not cover"):
        ExecutionLedger(tmp_path / "x", signers[0].approve(A.plan_for(ctx)), trust, other, clock=clock)


def test_damaged_accounting_fails_closed(world, tmp_path):
    with world() as led:
        led.reserve("a", {"questions": 1})
        led.reserve("b", {"questions": 1})
        with pytest.raises(LedgerRefused, match="unknown resource"):
            led.reserve("c", {"goodwill": 1})
    (tmp_path / "run" / "reserve-000000.json").unlink()
    with pytest.raises(LedgerRefused, match="missing"):
        world().open()
    (tmp_path / "stray").mkdir()
    (tmp_path / "stray" / "reserve-000000.json").write_text(json.dumps({}), "utf-8")
    with pytest.raises(LedgerRefused, match="without an execution identity"):
        world("stray").open()
