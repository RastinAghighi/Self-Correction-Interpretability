"""TV-I2.2: the durable accounting of a campaign (RCX1-RCX24, RT1-RT10). No model runs here; the operations are planned
units of the frozen plan, and the provider is simulated."""

from __future__ import annotations

import json
import shutil

import pytest

from selfcorr.authorization.ledger import LedgerRefused
from selfcorr.authorization.verify import AuthorizationRefused
from selfcorr.errors import SafetyGateError
from selfcorr.storage.ids import content_digest
from selfcorr.testing import tv_execution_world as W
from selfcorr.testing.m8_authorization import revoke
from selfcorr.validation.technical import campaign as C
from selfcorr.validation.technical.budget import CAMPAIGN, Amounts, PhaseLimit
from selfcorr.validation.technical.campaign_ledger import CampaignLedger, CampaignRefused, UnitRequest, UnitResult
from selfcorr.validation.technical.fixture import load_manifest
from selfcorr.validation.technical.reference import HYBRID, ReferenceWork
from selfcorr.validation.technical.supplement import load_supplement

NATURAL = ["natural-tv1-ari-1", "natural-tv1-alg-1", "natural-tv1-num-1", "natural-tv1-tok-1"]
SCOPE = [*NATURAL, "cache-free-tv1-ari-1", "complete-causal-tv1-ari-1"]
BOUND = Amounts(generated_tokens=32, storage_bytes=1 << 20, gpu_seconds=60, external_calls=0, money_minor_units=10)
USED = Amounts(generated_tokens=20, storage_bytes=1000, gpu_seconds=5, external_calls=0, money_minor_units=1)


@pytest.fixture(scope="module")
def base(needs_models, tmp_path_factory):
    return W.SyntheticCampaign(tmp_path_factory.mktemp("campaign"), dtype="float32")


@pytest.fixture
def world(base, tmp_path):
    """The same frozen content with a fresh owner directory and a fresh provider."""
    base.provider = W.SimulatedProvider()
    base.trust = base.signer.trust_directory(tmp_path / "trust")
    return base


class Session:
    def __init__(self, w, name="acct-main", cases=SCOPE, take_over=None, **kw):
        self.w = w
        self.document, self.authority = w.signed(name, cases, **kw)
        self.plans = w.assignments(self.document)
        self.ledger = w.ledger(self.authority, take_over=take_over)

    def requests(self, *cases, bound=BOUND):
        return [UnitRequest(self.plans.natural(c)[0].unit, bound) for c in cases]

    def admit(self, *cases, bound=BOUND, requests=None):
        return self.ledger.admit(requests or self.requests(*cases, bound=bound),
                                 execution_plan_sha256=self.document.binding_sha256)

    def done(self, op, *states, sequences=()):
        out = [UnitResult(s or "completed", USED) if s in (None, "completed") else UnitResult(
            "failed", USED, failure=s, failure_evidence_sha256="0" * 64) for s in states or [None] * len(op.attempts)]
        return self.settle(op, out, sequences) if not {"hardware_fault"} & set(states) else self.ledger.settle_operation(
            op, out, evidence="test", result_sha256=content_digest(op.key))

    def settle(self, op, out, sequences=()):
        """As the runner does it: the commitment of the executing session, then the settlement with its digest."""
        sha = content_digest(op.key)
        self.ledger.commit(op, self.ledger.commitment(op, out, result_sha256=sha, result_bytes=10, sequences=sequences))
        return self.ledger.settle_operation(op, out, evidence="test", result_sha256=sha)


def killed(s):
    """The process ends here: its session stays open."""
    s.ledger._session = None


# -- configuration -------------------------------------------------------------------------------------------------------------


def test_the_approved_limits_are_a_successor_and_belong_to_exactly_this_work():
    from selfcorr.validation.technical import plan as P

    m = load_manifest()
    plan, s = P.build_plan(m, reference_policy=HYBRID), load_supplement(m)
    c, cal = C.approved_campaign(m, plan, s)
    assert c.sha256 == "3419692fee9a9e39cc3751753d7fe51309738397442c95890194892aa1076085"
    assert cal.sha256 == "ce7e1243f0b699d9819dd4c5cfc3f76bc4e25d87015f260c5d8d43db26c673b1"
    assert c.predecessor_sha256 == CAMPAIGN.sha256 == "d10ef75327237dffe8d315b28bd8f75fe52c6b0600a6167164ad44e844bfa5dc"
    a = c.allocation
    assert (a.total.questions, a.total.generation_attempts, a.total.external_calls, a.total.generated_tokens,
            a.total.storage_bytes, a.total.gpu_seconds, a.total.money_minor_units) == (
        32, 1336, 0, 1_000_000, 500 << 30, 72_000, 15_000)
    assert (a.primary.generation_attempts, a.retry_reserve.generation_attempts, a.retry_reserve.questions) == (668, 668, 0)
    assert (c.reference_forwards, c.reference_tokens) == (28_179, 76_880_787)
    assert c.reference_limit == (56_358, 153_761_574)
    assert cal.work() == (30, 215_764) and len(cal.sequences) == 15
    wrong = a.model_copy(update={"primary": a.primary.model_copy(update={"generation_attempts": 667})})
    with pytest.raises(SafetyGateError.__mro__[1], match="generation attempts: 667 approved, 668 planned"):
        C.configure(plan, s, cal, ReferenceWork(1, 1), allocation=wrong)


# -- admission ------------------------------------------------------------------------------------------------------------------


def test_a_batch_is_one_reservation_and_a_partial_failure_returns_nothing(world):
    s = Session(world)
    op = s.admit(*NATURAL[:3])
    r = s.ledger.report()
    assert (r["events"], r["states"]["reserved"], r["primary"]["outstanding"]["generation_attempts"],
            r["primary"]["outstanding"]["questions"]) == (1, 3, 3, 3)
    assert s.ledger.usage()["generated_tokens"]["outstanding"] == 96
    s.done(op, "completed", "out_of_memory", "completed")
    r = s.ledger.report()
    assert r["states"] == {"reserved": 0, "completed": 2, "failed": 1}
    assert r["primary"]["charged"]["generated_tokens"] == 60 and r["primary"]["charged"]["questions"] == 3
    # neither the finished rows nor the failed one start again, alone, regrouped or together
    for again in (NATURAL[:1], NATURAL[1:2], NATURAL[1:3], NATURAL[:4]):
        with pytest.raises(CampaignRefused, match="complete|never repeated|retried|transient"):
            s.admit(*again)
    assert s.ledger.next_step(s.requests(NATURAL[1])[0].unit) == "refused: needs an owner decision"
    s.done(op, "completed", "out_of_memory", "completed")          # the same settlement twice changes nothing
    assert s.ledger.report() == r
    with pytest.raises(LedgerRefused, match="another outcome"):
        s.done(op, "completed", "completed", "completed")


@pytest.mark.parametrize("change, message", [
    (dict(gpu_seconds=18 * 3600 + 1), "gpu_seconds"), (dict(money_minor_units=13_501), "money"),
    (dict(generated_tokens=900_001), "generated_tokens"), (dict(storage_bytes=(450 << 30) + 1), "storage"),
    (dict(external_calls=1), "external"), (dict(gpu_seconds=None), "gpu_seconds")])
def test_what_does_not_fit_completely_never_starts(world, change, message):
    s = Session(world)
    with pytest.raises((CampaignRefused, LedgerRefused), match=message):
        s.admit(NATURAL[0], bound=BOUND.model_copy(update=change))
    assert s.ledger.report()["events"] == 0 and not s.ledger.outstanding()


def test_units_are_planned_slots_with_unchanged_content(world):
    s = Session(world)
    r = s.requests(NATURAL[0])[0]
    slot = r.unit.slot
    for unit in (r.unit.model_copy(update={"slot": slot.model_copy(update={"case_id": "renamed"})}),
                 r.unit.model_copy(update={"slot": slot.model_copy(update={"run_index": 1})}),
                 r.unit.model_copy(update={"slot": slot.model_copy(update={"campaign_id": "tvc-other"})}),
                 r.unit.model_copy(update={"seed": 1})):
        with pytest.raises(CampaignRefused):
            s.admit(requests=[r._replace(unit=unit)])
    with pytest.raises(CampaignRefused, match="distinct"):
        s.admit(requests=[r, r])
    with pytest.raises(CampaignRefused, match="not the signed one"):
        s.ledger.admit([r], execution_plan_sha256="0" * 64)
    with pytest.raises(CampaignRefused, match="reference work"):
        s.admit(requests=[r._replace(references=ReferenceWork(1, 10))])
    s.done(s.admit(requests=[r]), "out_of_memory")
    changed = r._replace(unit=r.unit.model_copy(update={"configuration_sha256": "1" * 64}))
    with pytest.raises(CampaignRefused):
        s.admit(requests=[changed])                                # a new configuration is no new first attempt


def test_missing_safeguards_an_owner_stop_and_an_overrun_block_new_work(world):
    s = Session(world)
    world.provider.armed = None
    with pytest.raises(CampaignRefused, match="external_shutdown"):
        s.admit(NATURAL[0])
    world.provider.armed = True
    op = s.admit(NATURAL[0])
    (s.ledger.campaign_root / "owner-stop").touch()
    with pytest.raises(CampaignRefused, match="owner stopped"):
        s.admit(NATURAL[1])
    over = USED.model_copy(update={"generated_tokens": 33})        # finished work is accounted for, also above its bound
    s.settle(op, [UnitResult("completed", over)])
    (s.ledger.campaign_root / "owner-stop").unlink()
    with pytest.raises(CampaignRefused, match="more than its bound"):
        s.admit(NATURAL[1])


def test_phase_limits_bind_together_with_the_campaign(world):
    document, authority = world.signed("acct-phase", SCOPE)
    small = Amounts(questions=1, generation_attempts=2, generated_tokens=40, storage_bytes=1 << 30, gpu_seconds=600,
                    external_calls=0, money_minor_units=100)
    ledger = world.ledger(authority, phases=[PhaseLimit(name="smoke", case_ids=tuple(sorted(NATURAL[:2])), limits=small)])
    plans = world.assignments(document)
    r = {c: UnitRequest(plans.natural(c)[0].unit, BOUND) for c in NATURAL}
    assert ledger.admission_problems([r[NATURAL[0]]]) == []
    assert any("phase smoke" in p for p in ledger.admission_problems([r[NATURAL[0]], r[NATURAL[1]]]))
    assert any("no phase limit names" in p for p in ledger.admission_problems([r[NATURAL[2]]]))


# -- several executions of one campaign ---------------------------------------------------------------------------------------


def test_executions_share_one_history_and_none_can_forget_it(world):
    a = Session(world)
    a.done(a.admit(NATURAL[0]))
    a.ledger.close()
    b = Session(world, "acct-second")
    assert b.ledger.report()["states"]["completed"] == 1           # nobody handed it over
    with pytest.raises(CampaignRefused):
        b.admit(NATURAL[0])
    b.done(b.admit(NATURAL[1]))
    b.ledger.close()
    # another name for the campaign gives no second budget for the same plan
    world.campaign_id = "tvc-renamed"
    try:
        with pytest.raises(CampaignRefused, match="already belongs to campaign"):
            Session(world, "acct-renamed")
    finally:
        world.campaign_id = "tvc-synthetic"


def test_a_changed_configuration_or_plan_never_continues_the_campaign(world):
    a = Session(world)
    a.done(a.admit(NATURAL[0]))
    a.ledger.close()
    document, authority = world.signed("acct-other", SCOPE, policies={"campaign_configuration_sha256": "1" * 64})
    with pytest.raises(AuthorizationRefused, match="campaign_configuration"):
        world.ledger(authority)
    bigger = world.configuration.model_copy(update={"reference_tokens": 1, "reference_tokens_with_retries": 2})
    document, authority = world.signed("acct-other", SCOPE, policies={"campaign_configuration_sha256": bigger.sha256})
    with pytest.raises(CampaignRefused, match="another configuration"):
        CampaignLedger(authority, bigger, world.work, monitor=world.provider).open()


@pytest.mark.parametrize("attack", ["withhold last event", "withhold first event", "reorder events", "duplicate event",
                                    "withhold member", "change record", "withhold record", "withhold settlement",
                                    "forget campaign", "foreign record"])
def test_a_shortened_changed_or_reordered_history_is_refused(world, attack):
    a = Session(world)
    a.done(a.admit(NATURAL[0]))
    a.admit(NATURAL[1])
    root, home = a.ledger.campaign_root, a.ledger.root
    a.ledger.close()
    events = sorted(root.glob("event-*.json"))
    assert len(events) == 3
    healed = False
    if attack == "withhold last event":
        events[-1].unlink()
        healed = True                                              # the record itself counts; its event is restored
    elif attack == "withhold first event":
        events[0].unlink()
    elif attack == "reorder events":
        x, y = events[0].read_bytes(), events[1].read_bytes()
        events[0].write_bytes(y)
        events[1].write_bytes(x)
    elif attack == "duplicate event":
        d = json.loads(events[0].read_text())
        (root / "event-000003.json").write_text(json.dumps({**d, "number": 3}))
    elif attack == "withhold member":
        (root / "member-000000.json").unlink()
    elif attack == "change record":
        p = home / "reserve-000001.json"
        d = json.loads(p.read_text())
        d["amounts"]["gpu_seconds"] = 0
        p.write_text(json.dumps(d))
    elif attack == "withhold record":
        (home / "reserve-000001.json").unlink()
    elif attack == "withhold settlement":
        (home / "settle-000000.json").unlink()
    elif attack == "forget campaign":
        shutil.rmtree(root)
    elif attack == "foreign record":
        shutil.copy(home / "reserve-000001.json", home / "reserve-000002.json")
    if healed:
        b = Session(world)
        assert b.ledger.report()["states"] == {"reserved": 1, "completed": 1, "failed": 0}
        return
    for name in ("acct-main", "acct-second"):
        with pytest.raises(LedgerRefused):
            Session(world, name)


# -- interruption, recovery, retry -------------------------------------------------------------------------------------------------


def interrupted(world, *cases, notice=None, stop=False, bound=BOUND):
    s = Session(world)
    op = s.admit(*cases, bound=bound)
    if notice:
        world.provider.seconds += 5
        world.provider.report(notice)
    if stop:
        (s.ledger.campaign_root / "owner-stop").touch()
    killed(s)
    return Session(world, take_over="the test ended the first process"), op


def test_an_unfinished_operation_keeps_its_complete_reservation(world):
    s, op = interrupted(world, NATURAL[0])
    assert s.ledger.open_operations() == [op]
    assert s.ledger.report()["primary"]["outstanding"]["gpu_seconds"] == 60
    assert s.ledger.next_step(op.attempts[0].unit).startswith("continuation")
    done = s.ledger.recover(op)
    assert (done[0].state, done[0].failure) == ("failed", "runtime_exception")     # nobody reported a cause
    r = s.ledger.report()
    assert r["primary"]["charged"]["gpu_seconds"] == 60 and r["primary"]["charged"]["generated_tokens"] == 32
    with pytest.raises(CampaignRefused):
        s.admit(NATURAL[0])
    with pytest.raises(CampaignRefused, match="no open operation"):
        s.ledger.recover(op)                                       # nothing is released a second time


@pytest.mark.parametrize("kind", ["hardware_fault", "process_interrupted", "infrastructure_timeout"])
def test_one_retry_after_a_reported_interruption_and_never_a_second(world, kind):
    s, op = interrupted(world, NATURAL[0], NATURAL[1], notice=kind)
    done = s.ledger.recover(op)
    assert {a.failure for a in done} == {kind} and all(a.failure_evidence_sha256 for a in done)
    seen = json.loads((s.ledger.campaign_root / f"observation-{op.key}.json").read_text())
    assert seen["notices"][0]["source"] == "simulated provider" and seen["classified_as"] == kind
    assert s.ledger.next_step(op.attempts[0].unit) == "automatic retry"
    again = s.admit(NATURAL[0])
    assert again.attempts[0].number == 2 and again.attempts[0].retries_attempt_id == op.attempts[0].attempt_id
    r = s.ledger.report()
    assert r["retry_reserve"]["outstanding"]["generation_attempts"] == 1
    assert r["retry_reserve"]["outstanding"]["questions"] == 0 and r["primary"]["charged"]["questions"] == 2
    world.provider.seconds += 5
    world.provider.report(kind, "sim-2")
    done = s.ledger.interrupted(again)
    assert done[0].failure == kind
    with pytest.raises(CampaignRefused):
        s.admit(NATURAL[0])                                        # a second failure needs the owner
    s.done(s.admit(NATURAL[1]))                                    # the other row still has its one retry
    with pytest.raises(CampaignRefused):
        s.admit(NATURAL[1])


def test_a_retry_that_the_reserve_cannot_pay_is_refused(world):
    big = BOUND.model_copy(update={"gpu_seconds": 2 * 3600 + 1})
    s, op = interrupted(world, NATURAL[0], notice="hardware_fault", bound=big)
    s.ledger.recover(op)
    with pytest.raises(CampaignRefused, match="retry reserve"):
        s.admit(NATURAL[0], bound=big)


def test_a_notice_outside_the_operation_and_an_owner_stop_permit_no_retry(world):
    world.provider.report("hardware_fault", "before")              # reported before the operation began
    world.provider.seconds += 10
    s, op = interrupted(world, NATURAL[0])
    assert s.ledger.recover(op)[0].failure == "runtime_exception"
    s2 = s.admit(NATURAL[1])
    world.provider.seconds += 5
    world.provider.report("hardware_fault", "during")
    (s.ledger.campaign_root / "owner-stop").touch()
    assert s.ledger.interrupted(s2)[0].failure == "owner_stop"
    (s.ledger.campaign_root / "owner-stop").unlink()
    with pytest.raises(CampaignRefused):
        s.admit(NATURAL[1])


def test_a_caller_cannot_declare_an_interruption(world):
    s = Session(world)
    op = s.admit(NATURAL[0])
    with pytest.raises(CampaignRefused, match="cannot declare"):
        s.done(op, "hardware_fault")
    with pytest.raises(CampaignRefused, match="running session"):
        s.ledger.recover(op)
    for never in ("out_of_memory", "integrity", "capture_failure", "checksum_failure", "execution_time_limit"):
        assert never not in ("hardware_fault", "process_interrupted", "infrastructure_timeout")
    s.done(op, "execution_time_limit")
    with pytest.raises(CampaignRefused):
        s.admit(NATURAL[0])


def test_a_committed_result_is_a_continuation_and_not_a_retry(world):
    first = Session(world)
    op = first.admit(NATURAL[0], NATURAL[1])
    out = [UnitResult("completed", USED), UnitResult("failed", USED, failure="out_of_memory", failure_evidence_sha256="a" * 64)]
    first.ledger.commit(op, first.ledger.commitment(op, out, result_sha256="a" * 64, result_bytes=10))
    world.provider.seconds += 5
    world.provider.report("process_interrupted")
    killed(first)
    s = Session(world, take_over="the test ended the first process")
    for found in (None, "b" * 64):                                 # absent, or another file
        with pytest.raises(CampaignRefused, match="only the result that its execution committed to"):
            s.ledger.recover(op, found)
    done = s.ledger.recover(op, "a" * 64)
    assert [a.state for a in done] == ["completed", "failed"] and done[1].failure == "out_of_memory"
    for case in NATURAL[:2]:                                       # the notice does not make the committed failure transient
        with pytest.raises(CampaignRefused):
            s.admit(case)


@pytest.mark.parametrize("point", ["after_reserve", "before_settle"])
def test_a_process_that_ends_inside_the_ledger_loses_no_reservation(world, point):
    class Killed(BaseException):
        pass

    def fault(name):
        if name == point:
            raise Killed

    document, authority = world.signed("acct-main", SCOPE)
    ledger = world.ledger(authority, fault=fault)
    unit = world.assignments(document).natural(NATURAL[0])[0].unit
    with pytest.raises(Killed):
        op = ledger.admit([UnitRequest(unit, BOUND)], execution_plan_sha256=document.binding_sha256)
        ledger.interrupted(op)
    ledger._session = None
    s = Session(world, take_over="the test ended the first process")
    (op,) = s.ledger.open_operations()
    assert s.ledger.report()["primary"]["outstanding"]["gpu_seconds"] == 60
    s.ledger.recover(op)
    with pytest.raises(CampaignRefused):
        s.admit(NATURAL[0])


def test_two_processes_never_share_one_session(world):
    s = Session(world)
    with pytest.raises(LedgerRefused, match="open session"):
        Session(world)
    other = Session(world, take_over="test")
    with pytest.raises(LedgerRefused, match="superseded"):
        s.admit(NATURAL[0])
    other.ledger.close()


def test_finished_work_is_accounted_for_after_the_approval_ended(world):
    s = Session(world)
    op = s.admit(NATURAL[0])
    revoke(world.trust, executions=["exec-acct-main"])
    with pytest.raises((CampaignRefused, SafetyGateError)):
        s.admit(NATURAL[1])
    killed(s)
    document, authority = world.signed("acct-main", SCOPE, accounting_only=True)
    with pytest.raises(AuthorizationRefused):
        authority.check()                                          # it identifies the execution and starts nothing
    ledger = world.ledger(authority, take_over="test")
    assert ledger.recover(op)[0].state == "failed"
    assert ledger.stop_reason()[0] == "authorization_ended"
    ledger.close()


def test_machine_time_outside_every_unit_is_charged_as_well(world):
    s = Session(world)
    key = s.ledger.reserve_overhead("load", gpu_seconds=600, money_minor_units=100)
    assert s.ledger.overhead.gpu_seconds == 600
    left = 18 * 3600 - 600
    with pytest.raises(CampaignRefused, match="gpu_seconds"):
        s.admit(NATURAL[0], bound=BOUND.model_copy(update={"gpu_seconds": left + 1}))
    s.ledger.settle_overhead(key, gpu_seconds=30, money_minor_units=1, evidence="test clock")
    s.ledger.settle_overhead(key, gpu_seconds=30, money_minor_units=1, evidence="test clock")
    s.ledger.close()
    again = Session(world)
    assert again.ledger.overhead.gpu_seconds == 30 and again.ledger.report()["events"] == 2


# -- realized facts and reference units --------------------------------------------------------------------------------------------


def facts_of(attempt, **over):
    """What a generating execution commits to about one sequence of 32 tokens in blocks of 4 rows."""
    slot = attempt.unit.slot
    return {"attempt_id": attempt.attempt_id, "case_id": slot.case_id, "run_index": 0, "sequence_index": slot.sequence_index,
            "sequence_id": attempt.attempt_id, "prompt_tokens": 1, "prompt_sha256": "1" * 64, "emitted_tokens": 32,
            "emitted_sha256": "2" * 64, "processed": 31, "logical_sha256": "3" * 64, "cap": 32, "standard_boundary": 32,
            "termination": "max_new_tokens", "capture_id": "cap", "events": [],
            "boundaries": [["block_transition", [4, 8, 12, 16, 20, 24, 28]], ["shard_transition", []]], **over}


def test_realized_facts_need_a_settled_durable_result(world):
    from selfcorr.validation.technical.work import RealizedSequence

    s = Session(world)
    op = s.admit(NATURAL[0])
    s.done(op, sequences=[facts_of(op.attempts[0])])
    real = RealizedSequence(case_id="cache-free-tv1-ari-1", sequence_index=0, sequence_id="tv1-ari-1",
                            seed=world.manifest.checkpoint_seed, cap=32, processed=31,
                            boundaries=(("block_transition", (4, 8, 12, 16, 20, 24, 28)), ("shard_transition", ())))
    unit = s.plans.reference(case_id="cache-free-tv1-ari-1", method="isolated_prefix", ids=(1, 2), planned_by=world.plan.plan_sha256,
                             coordinate=0)
    r = UnitRequest(unit, BOUND.model_copy(update={"generated_tokens": 0}), ReferenceWork(1, 2))
    ask = dict(execution_plan_sha256=s.document.binding_sha256, realized=[real])
    with pytest.raises(CampaignRefused, match="durable result"):
        s.ledger.admit([r], **ask, established_by="b" * 64)
    settled = next(iter(s.ledger._results))
    for wrong in (dict(seed=1), dict(sequence_id="tv1-ari-2"), dict(cap=33)):
        with pytest.raises(CampaignRefused):
            s.ledger.admit([r], execution_plan_sha256=s.document.binding_sha256, established_by=settled,
                           realized=[real.model_copy(update=wrong)])
    op = s.ledger.admit([r], **ask, established_by=settled)
    assert s.ledger.references_charged[0] == (1, 2) and s.ledger.report()["primary"]["outstanding"]["generation_attempts"] == 0
    assert op.attempts[0].unit.question_id is None
