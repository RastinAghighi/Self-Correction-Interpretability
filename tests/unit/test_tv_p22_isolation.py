"""TV-1-P2.2: a monitoring source that fails blocks the work and takes no figure of another source with it. The expected charges are
written as numbers, none is asked of the code under test. OFFLINE / SYNTHETIC: simulated provider, random-weight model.

The quotation costs 100 cents for an hour, rounded up to a cent: 1,801 s are 51 cents, 100 s are 3."""

from __future__ import annotations

from datetime import timedelta

import pytest

from selfcorr.errors import SelfCorrError
from selfcorr.storage.ids import content_digest
from selfcorr.testing import tv_execution_world as W
from selfcorr.testing.m8_authorization import T0
from selfcorr.validation.technical import monitor as M
from selfcorr.validation.technical import runner as X
from selfcorr.validation.technical.budget import ZERO, Amounts
from selfcorr.validation.technical.campaign_ledger import CampaignRefused, UnitRequest, UnitResult
from tests.unit.test_tv_p21_oracle import History

A, B = "natural-tv1-ari-1", "natural-tv1-alg-1"
BOUND = 66                                             # seconds approved for one operation here; a failed one keeps them all


@pytest.fixture(scope="module")
def base(needs_models, tmp_path_factory):
    return W.SyntheticCampaign(tmp_path_factory.mktemp("p22i"), dtype="float32")


@pytest.fixture
def w(base, tmp_path):
    out = base.fresh(tmp_path)
    out.quote, out.resources = W.QUOTE, W.mini_resources(out, primary={"gpu_seconds": 1800, "money_minor_units": 700})
    out.day = 1
    out.provider.now = lambda: T0 + timedelta(days=out.day, seconds=out.provider.seconds)      # the approvals are judged by it as well
    return out


def failing(kind=TimeoutError):
    def source(*_):
        raise kind("the provider did not answer")
    return source


def working(w, *names):
    """These sources answer again."""
    for name in names or ("events", "read", "allocation"):
        w.provider.__dict__.pop(name, None)


def lacks(w, **values):
    w.provider.read = lambda: W.SimulatedProvider.read(w.provider)._replace(**values)


def opened(w, name="main", session=True, **kw):
    document, authority = w.signed(name, [A, B], **{k: kw.pop(k) for k in ("over", "accounting_only") if k in kw})
    ledger = w.ledger(authority, **kw)
    ledger.document = document
    if session:
        ledger.key = ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=67)
    return ledger


def admit(w, ledger, case=A):
    unit = w.assignments(ledger.document).natural(case)[0].unit
    return ledger.admit([UnitRequest(unit, Amounts(generated_tokens=32, storage_bytes=1 << 20, gpu_seconds=60, external_calls=0,
                                                   money_minor_units=2), metadata=100_000)], execution_plan_sha256=ledger.document.binding_sha256)


def finish(ledger, op, seconds):
    out, sha = [UnitResult("completed", Amounts(generated_tokens=20, storage_bytes=1000, gpu_seconds=seconds, external_calls=0,
                                                money_minor_units=1))], content_digest(op.key)
    ledger.commit(op, ledger.commitment(op, out, result_sha256=sha, result_bytes=1))
    ledger.settle_operation(op, out, evidence="test", result_sha256=sha)


def end(ledger):
    ledger.settle_overhead(ledger.key, gpu_seconds=0, money_minor_units=0, evidence="test")
    ledger.close()


def dies(ledger):
    """The process ends here: nothing is settled, nothing is closed, its memory is gone."""
    ledger._session = None


def on_disk(w, name="main", **kw):
    with opened(w, name, session=False, accounting_only=True, take_over="reader", **kw) as ledger:
        x = ledger.phase_use(w.resources.phase)[0]
    return x.gpu_seconds, x.money_minor_units


def on_paper(ledger, w):
    x = ledger.phase_use(w.resources.phase)[0]
    return x.gpu_seconds, x.money_minor_units


# -- A: every source by itself ---------------------------------------------------------------------------------------------------------

NOTICES = {"none came": lambda p: p.__dict__.update(notices=[]), "one of something else": lambda p: p.report(affected=("another/000000",)),
           "no source": lambda p: p.__dict__.update(notices=None), "timeout": lambda p: p.__dict__.update(events=failing()),
           "other error": lambda p: p.__dict__.update(events=failing(ValueError))}
# what the machine reports: (seconds, cents) -> (seconds, cents) charged for a session that reserved 300 s and 67 cents
FIGURES = {
    "both": (dict(allocated_seconds=1801, billed_minor_units=701), (1801, 701)), "a little": (dict(allocated_seconds=100, billed_minor_units=5), (100, 5)),
    "only time": (dict(allocated_seconds=1801, billed_minor_units=None), (1801, 67)), "only a bill": (dict(allocated_seconds=None, billed_minor_units=701), (300, 701)),
    "neither": (dict(allocated_seconds=None, billed_minor_units=None), (300, 67)), "zero": (dict(allocated_seconds=0, billed_minor_units=0), (0, 0)),
    "zero and nothing": (dict(allocated_seconds=0, billed_minor_units=None), (0, 67)),
    "negative time": (dict(allocated_seconds=-1801, billed_minor_units=701), (300, 701)), "a text as bill": (dict(allocated_seconds=1801, billed_minor_units="701"), (1801, 67)),
    "a fraction": (dict(allocated_seconds=1801.5, billed_minor_units=701), (300, 701)), "a truth value": (dict(allocated_seconds=1801, billed_minor_units=True), (1801, 67)),
    "no reading": (TimeoutError, (300, 67)), "another object": (dict, (300, 67)),
}


@pytest.mark.parametrize("notices", list(NOTICES))
@pytest.mark.parametrize("figures", list(FIGURES))
def test_the_charge_depends_on_the_figures_and_the_permission_on_every_source(w, figures, notices):
    ledger = opened(w)
    report, expected = FIGURES[figures]
    if report is dict:
        w.provider.read = lambda: {"allocated_seconds": 1801, "billed_minor_units": 701}
    elif isinstance(report, dict):
        lacks(w, **report)
    else:
        w.provider.read = failing(report)
    NOTICES[notices](w.provider)
    if figures in ("zero", "a little") and notices in ("none came", "one of something else"):
        finish(ledger, admit(w, ledger), 0)            # the only two in which everything is known, armed and within the limits
        expected = expected[0], max(expected[1], 1)    # the finished work states one cent
    else:
        with pytest.raises(CampaignRefused, match="not admitted"):
            admit(w, ledger)
        assert not ledger.attempts
    end(ledger)
    assert on_disk(w) == expected


# -- B: whose figures they are -----------------------------------------------------------------------------------------------------------


def in_turn(*answers):
    """The identity as it is asked before and after the figures; the last answer stays."""
    left = list(answers)

    def allocation():
        x = left.pop(0) if len(left) > 1 else left[0]
        if isinstance(x, type):
            raise x("the provider did not answer")
        return x
    return allocation


MACHINE = "sim-allocation-1"
IDENTITY = {"stable": (MACHINE,), "missing before": (None, MACHINE), "missing after": (MACHINE, None), "never known": (None,), "empty": ("",),
            "changes": (MACHINE, "sim-allocation-2"), "fails before": (OSError, MACHINE), "fails after": (MACHINE, OSError), "fails": (OSError,)}


@pytest.mark.parametrize("notices", ["none came", "timeout"])
@pytest.mark.parametrize("identity", list(IDENTITY))
def test_figures_are_charged_only_to_a_machine_that_is_certain(w, identity, notices):
    ledger = opened(w)
    w.provider.seconds, w.provider.billed = 1801, 701
    NOTICES[notices](w.provider)
    w.provider.allocation = in_turn(*IDENTITY[identity])
    seen = M.observe(w.provider)
    assert seen.readings[:2] == (1801, 701)            # what was said stays visible
    known = seen.known("allocated_seconds"), seen.known("billed_minor_units")
    assert known == ((1801, 701) if identity == "stable" else (None, None))
    assert bool(seen.problems) == (identity != "stable" or notices == "timeout")
    w.provider.allocation = in_turn(*IDENTITY[identity])
    with pytest.raises(CampaignRefused):
        admit(w, ledger)
    w.provider.allocation = in_turn(*IDENTITY[identity])
    end(ledger)
    assert on_disk(w) == ((1801, 701) if identity == "stable" else (300, 67))
    working(w)                                         # as soon as the machine is certain, its cost is found
    if identity != "stable":
        with opened(w, session=False) as ledger:
            assert ledger.charge_allocation("late").gpu_seconds == 1501
        assert on_disk(w) == (1801, 701)


@pytest.mark.parametrize("broken", [None, "events", "read", "allocation"])
def test_one_look_asks_every_source_once(w, broken):
    asked = {"allocation": 0, "read": 0, "events": 0}
    for name in asked:
        real = getattr(w.provider, name)

        def source(name=name, real=real):
            asked[name] += 1
            if name == broken:
                raise TimeoutError("late")
            return real()

        setattr(w.provider, name, source)
    seen = M.observe(w.provider)
    assert asked == {"allocation": 2, "read": 1, "events": 1}                        # the identity before and after the figures
    assert bool(seen.problems) == (broken is not None)


def test_nothing_but_a_failure_of_a_source_is_caught(w):
    w.provider.events = failing(KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        M.observe(w.provider)


# -- C: when it fails ---------------------------------------------------------------------------------------------------------------------


class Loaded(BaseException):
    pass


def reached(*_, **__):
    raise Loaded


def counted(r, at=None, act=None):
    seen = [0]

    def hook(*_):
        seen[0] += 1
        if seen[0] == at:
            act()

    r.model.register_forward_hook(hook)
    return seen


def test_before_the_reservation(w, monkeypatch):
    monkeypatch.setattr(W.TechnicalRunner, "_load", reached)
    w.provider.seconds, w.provider.billed, w.provider.events = 500, 200, failing()
    with pytest.raises(CampaignRefused, match="interruption notices cannot be read: TimeoutError"):
        w.execution("main", [A, B])
    assert on_disk(w) == (500, 200)                    # no session, and what the machine cost before it


def test_between_the_reservation_and_the_loading(w, monkeypatch):
    monkeypatch.setattr(W.TechnicalRunner, "_load", reached)
    real = W.CampaignLedger.reserve_overhead

    def reserve(self, *a, **k):
        key = real(self, *a, **k)
        w.provider.seconds, w.provider.billed, w.provider.events = 40, 200, failing()
        return key

    monkeypatch.setattr(W.CampaignLedger, "reserve_overhead", reserve)
    with pytest.raises(M.ExecutionStopped, match="no model is loaded.*interruption notices"):
        w.execution("main", [A, B])
    assert on_disk(w) == (40, 200)


def test_at_the_admission_of_an_operation(w):
    r = w.execution("main", [A, B])
    forwards = counted(r)
    w.provider.seconds, w.provider.billed, w.provider.events = 40, 200, failing()
    with pytest.raises((CampaignRefused, X.OperationFailed)):
        r.run_case(A)
    assert forwards == [0] and not r.ledger.attempts
    r.close()
    assert on_disk(w) == (40, 200)


@pytest.mark.parametrize("bill", [200, 1001], ids=["within the limits", "above them"])
def test_at_a_poll_while_the_work_runs(w, bill):
    r = w.execution("main", [A, B])

    def act():
        w.provider.seconds += 6                        # the next forward polls
        w.provider.billed, w.provider.events = bill, failing()

    forwards = counted(r, 3, act)
    with pytest.raises(X.OperationFailed, match="resource_ceiling.*interruption notices"):
        r.run_case(A)
    assert forwards == [3]                             # no other forward was reached
    assert on_paper(r.ledger, w)[1] == bill
    assert not r.successful(A) and r.ledger.next_step(r.ledger.attempts[0].unit) == "refused: needs an owner decision"
    working(w)
    with pytest.raises(SelfCorrError):
        r.run_case(A)                                  # also when the notices are back
    assert forwards == [3] and len(r.ledger.attempts) == 1
    w.provider.events = failing()
    r.close()
    assert on_disk(w) == (BOUND, bill)


def test_at_the_last_check(w):
    r = w.execution("main", [A, B])
    real = r._finish

    def finishing(*a, **k):
        w.provider.seconds, w.provider.billed, w.provider.events = w.provider.seconds + 6, 200, failing()
        return real(*a, **k)

    r._finish = finishing
    assert [s["successful"] for d in r.run_case(A) for s in d.content["sequences"]] == [False]       # its evidence stays, no success
    assert not r.successful(A) and [a.failure for a in r.ledger.attempts] == ["resource_ceiling"]
    r.close()
    assert on_disk(w) == (int(w.provider.seconds), 200)


def test_during_the_settlement_and_the_final_charge(w):
    r = w.execution("main", [A, B])
    r.run_case(A)
    w.provider.seconds, w.provider.billed, w.provider.events = w.provider.seconds + 400, 200, failing()
    r.close()
    seconds = int(w.provider.seconds)
    assert on_disk(w) == (seconds, 200) and r.successful(A)                          # finished work stays finished
    w.provider.seconds, w.provider.billed = seconds + 30, 203
    with opened(w, session=False) as ledger:
        x = ledger.charge_allocation("the shutdown")   # complete without the notices, which it does not need
        assert (x.gpu_seconds, x.money_minor_units) == (30, 3)
        assert ledger.charge_allocation("again") == ZERO
        with pytest.raises(CampaignRefused, match="interruption notices"):
            ledger.reserve_overhead("session", gpu_seconds=1, money_minor_units=1)
    assert on_disk(w) == (seconds + 30, 203)


# -- D: afterwards ------------------------------------------------------------------------------------------------------------------------


def test_an_overrun_stays_known_when_first_the_notices_and_then_everything_goes(w):
    ledger = opened(w)
    w.provider.seconds, w.provider.billed, w.provider.events = 1801, 701, failing()
    assert "1801 used" in ledger.consumption_problem(M.observe(w.provider))
    w.provider.read = w.provider.allocation = failing()
    assert "1801 used" in ledger.consumption_problem(M.observe(w.provider))
    dies(ledger)
    assert on_disk(w) == on_disk(w) == (1801, 701)
    working(w)
    ledger = opened(w, session=False, take_over="ended")
    for _ in range(2):
        with pytest.raises(CampaignRefused, match="1801 used"):
            ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=67)
        assert ledger.charge_allocation("again") == ZERO
    ledger.close()
    assert on_disk(w) == (1801, 701)


def test_a_higher_report_adds_only_the_difference(w):
    ledger = opened(w)
    w.provider.seconds, w.provider.billed = 500, 100
    end(ledger)
    assert on_disk(w) == (500, 100)
    w.provider.events = failing()
    for seconds, bill, more in ((500, 100, (0, 0)), (620, 130, (120, 30)), (620, 130, (0, 0)), (610, 90, (0, 0)), (620, 131, (0, 1))):
        w.provider.seconds, w.provider.billed = seconds, bill
        with opened(w, session=False) as ledger:
            x = ledger.charge_allocation("late")
        assert (x.gpu_seconds, x.money_minor_units) == more
    assert on_disk(w) == (620, 131)


def test_a_settlement_is_repeated_without_an_effect(w):
    ledger = opened(w)
    w.provider.seconds, w.provider.billed, w.provider.events = 1801, 701, failing()
    for bill in (701, 701, 900):                       # what comes later belongs to the next charge
        w.provider.billed = bill
        ledger.settle_overhead(ledger.key, gpu_seconds=0, money_minor_units=0, evidence="test")
        assert (ledger.overhead.gpu_seconds, ledger.overhead.money_minor_units) == (1801, 701)
    assert ledger.charge_allocation("late").money_minor_units == 199
    ledger.close()
    assert on_disk(w) == (1801, 900)


@pytest.mark.parametrize("point", ["after_reserve", "before_settle"])
def test_a_process_that_ends_while_it_records_without_notices(w, point):
    armed = [False]

    def fault(at):
        if armed[0] and at == point:
            raise W.Killed

    ledger = opened(w, fault=fault)
    w.provider.seconds, w.provider.billed, w.provider.events, armed[0] = 1801, 701, failing(), True
    with pytest.raises(W.Killed):
        ledger.consumption_problem(M.observe(w.provider))
    dies(ledger)
    w.provider.read = failing()
    assert on_disk(w) == (1801, 701)


@pytest.mark.parametrize("known", ["both", "only a bill", "only time"])
def test_a_refused_session_records_an_overrun_and_a_complete_account(w, known):
    """One figure alone is charged as well, also below the limits: the machine may never be seen again (TV-1-P2.3, R4)."""
    ledger = opened(w, session=False)
    w.provider.seconds, w.provider.billed, w.provider.events = 500, 200, failing()
    gone = {"both": {}, "only a bill": dict(allocated_seconds=None), "only time": dict(billed_minor_units=None)}[known]
    lacks(w, **gone)
    for _ in range(2):
        with pytest.raises(CampaignRefused):
            ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=67)
        assert (ledger.overhead.gpu_seconds, ledger.overhead.money_minor_units) == {
            "both": (500, 200), "only a bill": (0, 200), "only time": (500, 14)}[known]
    w.provider.seconds, w.provider.billed = 1801, 701
    for _ in range(2):
        with pytest.raises(CampaignRefused):
            ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=67)
    ledger.close()
    assert on_disk(w) == {"both": (1801, 701), "only a bill": (0, 701), "only time": (1801, 51)}[known]


def test_a_recovery_waits_for_the_notices_and_repeats_nothing_without_them(w):
    """Another process may ask again later, so a source that is only late decides nothing; the reservation stays charged."""
    ledger = opened(w)
    op = admit(w, ledger)
    w.provider.seconds = 20
    w.provider.report()
    dies(ledger)
    w.provider.events = failing()
    ledger = opened(w, session=False, take_over="ended")
    with pytest.raises(TimeoutError):
        ledger.recover(op)
    assert ledger.open_operations() == [op] and ledger.next_step(op.attempts[0].unit).startswith("continuation")
    ledger.close()
    assert on_disk(w) == (360, 69)
    working(w)
    with opened(w, session=False) as ledger:           # the notice names this session and its time: an interruption
        assert ledger.recover(op)[0].failure == "process_interrupted"
    assert on_disk(w) == (360, 69)


def test_use_beyond_the_bound_is_kept_when_the_notices_fail(base, tmp_path):
    """Only the process that did the work knows it. Without a policy no clock of the provider would find it again."""
    w = base.fresh(tmp_path)
    r = w.execution("main", [A])

    def act():
        w.provider.seconds, w.provider.events = w.provider.seconds + 500, failing()
        raise RuntimeError("a defect of the work")

    counted(r, 2, act)
    with pytest.raises(X.OperationFailed, match="runtime_exception"):
        r.run_case(A)
    (a,) = r.ledger.attempts
    assert a.charge.gpu_seconds == 500 > a.reserved.gpu_seconds
    r.close()


class WithoutNotices(History):
    """The random histories of TV-1-P2.1 and their account on paper; the notices fail whenever a session ends or a late bill comes."""

    def stop(self, last):
        self.p.events = failing()
        try:
            super().stop(last)
        finally:
            del self.p.events


@pytest.mark.parametrize("seed", range(8))
def test_the_independent_account_agrees_when_the_notices_fail(base, tmp_path, seed):
    h = WithoutNotices(base, tmp_path, seed)
    h.run()
    for machine, (clock, bill) in h.paper.top.items():
        s, c = h.paper.on(machine)
        assert s >= clock and c >= bill
    assert any(x.startswith("stop") for x in h.steps) and "late" in h.steps


# -- approval: no permission, and an honest account ------------------------------------------------------------------------------------------


LONGER = dict(expires_at=T0 + timedelta(days=90))


def expire(w):
    """The approvals of these tests end 30 days after ``T0``. The clock of the machine stays as it is."""
    w.day = 31


def test_an_approval_that_ends_during_an_operation(w):
    r = w.execution("main", [A, B])

    def act():
        w.provider.seconds += 6
        w.provider.billed = 200
        expire(w)

    forwards = counted(r, 3, act)
    with pytest.raises(X.OperationFailed, match="authorization_ended"):
        r.run_case(A)
    for case in (A, B):
        with pytest.raises(SelfCorrError):
            r.run_case(case)
    assert forwards == [3] and [a.failure for a in r.ledger.attempts] == ["authorization_ended"]
    r.close()                                          # to account for finished work needs no approval
    assert on_disk(w) == (BOUND, 200)
    with pytest.raises(SelfCorrError, match="expired"):
        w.execution("main", [A, B])


def overrun_at_the_end_of_the_approval(w, r):
    """The poll finds a valid approval; it ends while the provider answers with 1,001 cents."""
    def act():
        w.provider.seconds += 6

        def read():
            expire(w)
            return W.SimulatedProvider.read(w.provider)._replace(billed_minor_units=1001)
        w.provider.read = read

    forwards = counted(r, 3, act)
    with pytest.raises(X.OperationFailed, match="resource_ceiling.*1001 used"):
        r.run_case(A)
    assert forwards == [3] and not r.successful(A)
    assert not [k for k in r.ledger._overheads if "allocation" in k[1]]              # nothing new may be reserved: only in memory
    assert on_paper(r.ledger, w)[1] == 1001


@pytest.mark.parametrize("then", ["it answers", "it is silent"])
def test_an_approval_that_ends_when_the_overrun_is_seen(w, then):
    r = w.execution("main", [A, B])
    overrun_at_the_end_of_the_approval(w, r)
    if then == "it is silent":
        w.provider.read = w.provider.events = w.provider.allocation = failing()
    r.close()                                          # the settlement of the session carries it
    assert on_disk(w) == ((BOUND, 1001) if then == "it answers" else (300 + BOUND, 1001))


def test_the_same_when_the_process_ends_before_its_settlement(w):
    r = w.execution("main", [A, B])
    overrun_at_the_end_of_the_approval(w, r)
    key = r._key
    dies(r.ledger)
    w.provider.read = w.provider.events = failing()
    # what survives: every reservation of the session, the settled operation and, since TV-1-P3.1, the 1,001 cents: the commitment of the
    # failed operation states them. Until then this line expected 9 + 2, the loss of a known bill, against OL7 and OL9
    with opened(w, session=False, accounting_only=True, take_over="ended") as ledger:
        assert set(ledger.outstanding()) == {key}
        assert on_paper(ledger, w) == (300 + BOUND, 1001)
        with pytest.raises(SelfCorrError):
            ledger.reserve_overhead("session", gpu_seconds=1, money_minor_units=1)
        with pytest.raises(SelfCorrError):
            admit(w, ledger, B)
    # a new approval renews nothing: it cannot start while the provider is silent, nor when it answers
    for _ in range(2):
        with opened(w, "second", session=False, over=LONGER) as ledger:
            with pytest.raises(CampaignRefused):
                ledger.reserve_overhead("session", gpu_seconds=1, money_minor_units=1)
        working(w, "read", "events")
        w.provider.billed = 1001
    assert on_disk(w, "second", over=LONGER) == (300 + BOUND, 1001)


def test_the_ended_session_is_settled_without_an_approval_when_the_provider_answers_again(w):
    r = w.execution("main", [A, B])
    overrun_at_the_end_of_the_approval(w, r)
    key = r._key
    dies(r.ledger)
    working(w, "read")
    w.provider.billed, w.provider.events = 1001, failing()
    for _ in range(2):                                 # and again, without an effect
        with opened(w, session=False, accounting_only=True, take_over="ended") as ledger:
            ledger.settle_overhead(key, gpu_seconds=0, money_minor_units=0, evidence="recovered")
            assert not ledger.outstanding() and ledger.phase_use(w.resources.phase)[0].money_minor_units == 1001
    assert on_disk(w) == (BOUND, 1001)


def test_an_operation_without_an_outcome_keeps_its_reservation_after_the_approval(w):
    ledger = opened(w)
    op = admit(w, ledger)
    dies(ledger)
    expire(w)
    w.provider.seconds, w.provider.billed = 1801, 701
    with opened(w, session=False, accounting_only=True, take_over="ended") as again:
        assert on_paper(again, w) == (360, 69)
        assert again.recover(op)[0].failure == "runtime_exception"                   # nobody knows what it used: its bound stays
        assert on_paper(again, w) == (360, 69)
        with pytest.raises(SelfCorrError):             # a late charge is a new record and needs an approval; it says so
            again.charge_allocation("late")
        again.settle_overhead(ledger.key, gpu_seconds=0, money_minor_units=0, evidence="recovered")
    assert on_disk(w) == (1801, 701)


# -- E: with every source ----------------------------------------------------------------------------------------------------------------------


def test_work_with_every_source_succeeds_and_costs_what_the_machine_says(w):
    r = w.execution("main", [A, B])
    for case in (A, B):
        w.provider.seconds += 20
        r.run_case(case)
        assert r.successful(case)
    w.provider.billed = 90
    r.close()
    assert on_disk(w) == (int(w.provider.seconds), 90) == (40, 90)
