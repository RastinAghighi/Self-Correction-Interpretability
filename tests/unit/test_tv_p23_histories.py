"""TV-1-P2.3: whole histories of machines, refused sessions and ended processes. Expected charges are numbers or come from an account on
paper that shares no code with the ledger. OFFLINE / SYNTHETIC: simulated provider, random-weight model.

Unless a test says otherwise an hour costs 800 cents (300 s: 67, 120 s: 27) and the limits are 1,800 s and 700 cents."""

from __future__ import annotations

import random

import pytest

from selfcorr.errors import SelfCorrError
from selfcorr.testing import tv_execution_world as W
from selfcorr.validation.technical.budget import ZERO
from selfcorr.validation.technical.campaign_ledger import CampaignRefused
from selfcorr.validation.technical.monitor import observe
from tests.unit.test_tv_p21_oracle import Paper
from tests.unit.test_tv_p23_reproductions import dies, on, on_disk, opened, priced, request, session


@pytest.fixture(scope="module")
def base(needs_models, tmp_path_factory):
    return W.SyntheticCampaign(tmp_path_factory.mktemp("p23h"), dtype="float32")


@pytest.fixture
def w(base, tmp_path):
    return priced(base, tmp_path)


def silent(*_):
    raise TimeoutError("the provider did not answer")


def used(w, ledger):
    x = ledger.phase_use(w.resources.phase)[0]
    return x.gpu_seconds, x.money_minor_units


def refused(w, ledger, match=None):
    with pytest.raises(CampaignRefused, match=match):
        session(ledger)
    assert not ledger.outstanding() and not ledger.attempts                          # no session, no operation, no attempt


# -- A: every partial observation ----------------------------------------------------------------------------------------------------------

# (seconds, cents) reported -> (seconds, cents) charged. The price of 1,500 s is 334 cents, of 1,800 s 400, of 1,801 s 401
PARTIAL = {
    "time below": ((1500, None), (1500, 334)), "time at the limit": ((1800, None), (1800, 400)), "time above": ((1801, None), (1801, 401)),
    "bill below": ((None, 650), (0, 650)), "bill at the limit": ((None, 700), (0, 700)), "bill above": ((None, 701), (0, 701)),
    "both, the bill higher": ((1500, 650), (1500, 650)), "both, the price higher": ((1500, 100), (1500, 334)), "neither": ((None, None), (0, 0)),
    "zero time": ((0, None), (0, 0)), "zero bill": ((None, 0), (0, 0)), "text as time": (("1500", 650), (0, 650)),
    "text as bill": ((1500, "650"), (1500, 334)), "negative time": ((-1, 650), (0, 650)), "negative bill": ((1500, -1), (1500, 334)),
}


@pytest.mark.parametrize("notices", ["there", "missing", "failing"])
@pytest.mark.parametrize("case", list(PARTIAL))
def test_every_valid_figure_binds_the_next_machine(w, case, notices):
    (time, bill), (seconds, cents) = PARTIAL[case]
    on(w, "A", 0, 0, None if notices == "missing" else [], allocated_seconds=time, billed_minor_units=bill)
    if notices == "failing":
        w.provider.events = silent
    ledger = opened(w)
    complete = type(time) is int and type(bill) is int and min(time, bill) >= 0
    assert (used(w, ledger)) == (0, 0)
    refused(w, ledger, None if complete else "not admitted")
    assert used(w, ledger) == (seconds, cents)
    dies(ledger)
    assert on_disk(w) == (seconds, cents)
    w.provider.__dict__.pop("events", None)
    on(w, "B")                                         # A is never seen again
    ledger = opened(w, take_over="ended")
    if seconds + 300 + 120 > 1800 or cents + 67 + 27 > 700:
        refused(w, ledger)
        ledger.close()
        assert on_disk(w) == (seconds, cents)
    else:
        session(ledger)
        assert used(w, ledger) == (seconds + 300, cents + 67)                        # nothing twice, nothing lost
        ledger.close()


# -- B: several machines ------------------------------------------------------------------------------------------------------------------------


def look(w, machine, seconds, bill, **missing):
    """A process that is refused on ``machine`` and ends."""
    on(w, machine, seconds, bill, None, **missing)
    ledger = opened(w, take_over="ended")
    refused(w, ledger)
    dies(ledger)


NO_TIME, NO_BILL = dict(allocated_seconds=None), dict(billed_minor_units=None)


def test_partial_bills_of_several_machines_add_up(w):
    look(w, "A", 0, 310, **NO_TIME)
    look(w, "B", 0, 300, **NO_TIME)
    assert on_disk(w) == (0, 610)
    on(w, "C")
    ledger = opened(w, take_over="ended")
    refused(w, ledger, "money_minor_units: 704")       # 310 + 300 + 67 + 27
    ledger.close()


def test_time_of_one_machine_and_the_bill_of_another(w):
    look(w, "A", 900, 0, **NO_BILL)                    # 200 cents at the approved rate
    look(w, "B", 0, 407, **NO_TIME)
    assert on_disk(w) == (900, 607)
    on(w, "C")
    ledger = opened(w, take_over="ended")
    refused(w, ledger, "money_minor_units: 701")       # the time would still fit: 900 + 300 + 120
    ledger.close()


def test_both_limits_count_for_themselves(w):
    look(w, "A", 1381, 0, **NO_BILL)                   # 307 cents
    look(w, "B", 0, 100, **NO_TIME)
    on(w, "C")
    ledger = opened(w, take_over="ended")
    refused(w, ledger, "gpu_seconds: 1801")            # the money would still fit: 407 + 67 + 27
    ledger.close()


@pytest.mark.parametrize("bill, fits", [(606, True), (607, False)])
def test_what_is_left_can_be_used_exactly(w, bill, fits):
    look(w, "A", 0, bill, **NO_TIME)
    on(w, "B")
    ledger = opened(w, take_over="ended")
    if fits:                                           # 606 + 67 + 27 = 700
        session(ledger)
        assert used(w, ledger) == (300, 673)
        on(w, "B", 100, 30)
        ledger.settle_overhead("overhead-000001-session", gpu_seconds=100, money_minor_units=23, evidence="test")
        assert used(w, ledger) == (100, 636)
    else:
        refused(w, ledger, "money_minor_units: 701")
    ledger.close()


@pytest.mark.parametrize("missing", [NO_BILL, NO_TIME, {**NO_BILL, **NO_TIME}, {}], ids=["bill", "time", "both", "notices only"])
def test_the_quoted_fee_of_a_machine_that_just_started(w, missing):
    """Its clock is at zero, but its start costs 25 cents. They stay charged after a restart, once for each machine."""
    w.quote = w.quote.model_copy(update={"startup_minor_units": 25})
    on(w, "A", 0, 0, None, **missing)
    ledger = opened(w)
    for _ in range(2):
        refused(w, ledger)
        assert used(w, ledger) == (0, 25)
    dies(ledger)
    assert on_disk(w) == (0, 25)
    look(w, "A", 90, 45, **missing)                    # 90 s are 20 cents, with the start 45
    assert on_disk(w) == ((0, 25) if len(missing) == 2 else (0, 45) if missing is NO_TIME else (90, 45))
    look(w, "B", 0, 0, **missing)
    assert on_disk(w)[1] == (50 if len(missing) == 2 else 70)


def test_the_first_machine_comes_back(w):
    look(w, "A", 0, 200, **NO_TIME)
    look(w, "B", 0, 100, **NO_TIME)
    look(w, "A", 0, 250, **NO_TIME)
    assert on_disk(w) == (0, 350)
    look(w, "A", 900, 260)                             # complete: 900 s are 200 cents, the bill is higher
    assert on_disk(w) == (900, 360)
    look(w, "A", 1500, 260)                            # and now the price is higher: 334
    assert on_disk(w) == (1500, 434)


# -- C: reconciliation ------------------------------------------------------------------------------------------------------------------------------

STEPS = [((None, 100), (0, 100)), ((None, 100), (0, 100)), ((None, 60), (0, 100)), ((450, None), (450, 100)), ((450, 99), (450, 100)),
         ((900, None), (900, 200)), ((None, 230), (900, 230)), ((None, None), (900, 230)), ((300, 10), (900, 230)), ((901, 231), (901, 231))]


@pytest.mark.parametrize("how", ["refused sessions", "final charges"])
@pytest.mark.parametrize("restart", [False, True])
def test_figures_that_come_and_go(w, how, restart):
    """450 s are 100 cents, 900 s are 200. The highest of each figure counts and each cent once."""
    ledger = opened(w)
    for (time, bill), expected in STEPS:
        on(w, "A", 0, 0, None, allocated_seconds=time, billed_minor_units=bill)
        for _ in range(2):
            if how == "refused sessions":
                refused(w, ledger)
            elif None in (time, bill):
                with pytest.raises(CampaignRefused, match="not complete"):
                    ledger.charge_allocation("test")
            else:
                ledger.charge_allocation("test")
            assert used(w, ledger) == expected
        if restart:
            dies(ledger)
            ledger = opened(w, take_over="ended")
            assert used(w, ledger) == expected
    assert ledger.charge_allocation("again") == ZERO
    ledger.close()
    assert on_disk(w) == (901, 231)


def test_partial_figures_beside_a_reservation_and_a_settled_session(w):
    on(w, "A")
    ledger = opened(w)
    key = session(ledger)
    on(w, "A", 0, 50, None, **NO_TIME)
    with pytest.raises(CampaignRefused):
        ledger.admit(request(w, ledger), execution_plan_sha256=ledger.document.binding_sha256)
    assert used(w, ledger) == (300, 67)                # inside the reservation, which stays
    on(w, "A", 0, 90, None, **NO_TIME)
    with pytest.raises(CampaignRefused):
        ledger.admit(request(w, ledger), execution_plan_sha256=ledger.document.binding_sha256)
    assert used(w, ledger) == (300, 90) and not ledger.attempts
    on(w, "A", 0, 95, None, **NO_TIME)
    ledger.settle_overhead(key, gpu_seconds=40, money_minor_units=9, evidence="test")
    assert used(w, ledger) == (300, 95)                # its time is unknown, so its reservation stays; the bill is known
    on(w, "A", 200, 95)
    assert ledger.charge_allocation("late") == ZERO
    ledger.close()
    assert on_disk(w) == (300, 95)


# -- D: ended processes ------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("figure", ["time", "bill"])
@pytest.mark.parametrize("point, kept", [("before any record", False), ("after_reserve", True), ("before_settle", True)])
def test_a_process_that_ends_while_it_records_a_partial_figure(w, monkeypatch, figure, point, kept):
    armed = [True]

    def fault(at):
        if armed[0] and at == point:
            raise W.Killed

    on(w, "A", *((900, 0) if figure == "time" else (0, 650)), None, **(NO_BILL if figure == "time" else NO_TIME))
    ledger = opened(w, fault=fault)
    if not kept:
        monkeypatch.setattr(type(ledger), "_reserve", lambda *a, **k: (_ for _ in ()).throw(W.Killed()))
    with pytest.raises(W.Killed):
        session(ledger)
    armed[0] = False
    monkeypatch.undo()
    dies(ledger)
    want = (900, 200) if figure == "time" else (0, 650)
    assert on_disk(w) == (want if kept else (0, 0))    # what was only in memory is gone, and nothing was allowed on it
    for _ in range(2):
        ledger = opened(w, take_over="ended")          # the same look again completes the account, once
        with pytest.raises(CampaignRefused):
            session(ledger)
        assert used(w, ledger) == want
        dies(ledger)
    assert on_disk(w) == want
    if figure == "bill":
        on(w, "B")
        with opened(w, "second") as ledger, pytest.raises(CampaignRefused, match="744"):
            session(ledger)


def test_the_sources_go_after_a_partial_figure(w):
    on(w, "A", 0, 650, None, **NO_TIME)
    ledger = opened(w)
    refused(w, ledger)
    w.provider.read = w.provider.events = w.provider.allocation = silent
    refused(w, ledger)
    dies(ledger)
    assert on_disk(w) == (0, 650)
    ledger = opened(w, take_over="ended")
    refused(w, ledger)
    ledger.close()
    assert on_disk(w) == (0, 650)


def test_a_figure_from_before_the_approval_ended(w):
    """Nothing new can be recorded without an approval; then nothing is admitted either, and the figure is only in memory."""
    on(w, "A", 0, 650, None, **NO_TIME)
    with pytest.raises(SelfCorrError):
        opened(w, accounting_only=True)                # nothing was ever started
    opened(w).close()
    with opened(w, accounting_only=True) as ledger:
        with pytest.raises(CampaignRefused):
            session(ledger)
        assert used(w, ledger) == (0, 650)
    assert on_disk(w) == (0, 0)


# -- E: whose figures, and no cost where nothing happened -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("identity", ["missing", "changes", "fails"])
def test_a_partial_figure_without_a_certain_machine_is_charged_to_none(w, identity):
    on(w, "A", 0, 650, None, **NO_TIME)
    names = iter(f"machine-{i}" for i in range(99))
    w.provider.allocation = {"missing": lambda: None, "changes": lambda: next(names), "fails": silent}[identity]
    ledger = opened(w)
    refused(w, ledger, "allocation")
    ledger.close()
    assert on_disk(w) == (0, 0)


def test_polls_inside_the_reservation_write_nothing(w):
    on(w, "A")
    ledger = opened(w)
    session(ledger)
    files = sorted(ledger.root.iterdir())
    for seconds in range(0, 300, 5):
        on(w, "A", seconds, seconds * 800 // 3600)
        assert ledger.consumption_problem(observe(w.provider)) is None
    assert sorted(ledger.root.iterdir()) == files
    ledger.close()


# -- the account on paper ------------------------------------------------------------------------------------------------------------------------------------


LIMIT = 3000, 170                                      # here an hour costs 100 cents: a session 9, the shutdown 4


class Moves:
    """Machines that come, go and return; refused, ended and settled sessions; figures that are missing, lower or late. Each step is
    done by the ledger and on the paper of TV-1-P2.1. The paper also says whether the next session may begin."""

    def __init__(self, base, root, seed):
        self.rng, self.paper, self.steps = random.Random(seed), Paper(), []
        self.w = base.fresh(root)
        self.w.quote, self.w.resources = W.QUOTE, W.mini_resources(self.w, primary=dict(zip(("gpu_seconds", "money_minor_units"), LIMIT)))
        self.true, self.ledger, self.fresh, self.blocked = {m: [0, 0] for m in "ABC"}, None, True, False
        self.held, self.verdicts = 0, []

    def report(self, m):
        """What the provider says about ``m`` now, and what a careful reader may believe of it."""
        lower = 40 if self.rng.random() < 0.15 else 0
        said = [max(x - lower, 0) for x in self.true[m]]
        said = [x if self.rng.random() < 0.7 else self.rng.choice([None, -5, "9"]) for x in said]
        notices = self.rng.random() < 0.8
        on(self.w, m, 0, 0, [] if notices else None, allocated_seconds=said[0], billed_minor_units=said[1])
        known = [x if type(x) is int and x >= 0 else None for x in said]
        self.paper.look(m, *known)
        return known, notices

    def check(self, step):
        self.steps.append(step)
        seconds, cents = self.paper.total("first")
        assert used(self.w, self.ledger) == (seconds, cents), self.steps
        reserved = [d for d in self.ledger.outstanding() if d.endswith("session")]
        assert len(reserved) == self.held, self.steps

    def process(self):
        if self.ledger is None or not self.fresh or self.rng.random() < 0.5:
            if self.ledger is not None:
                dies(self.ledger)
            self.ledger = opened(self.w, take_over="ended")
            self.fresh = True
            self.check("restart")
        return self.ledger

    def ask(self):
        m = self.rng.choice("ABC")
        self.true[m][0] += self.rng.choice([0, 30, 200])
        self.true[m][1] += self.rng.choice([0, 2, 14])
        ledger = self.process()
        known, notices = self.report(m)
        seconds, cents = self.paper.total("first")
        may = None not in known and notices and not self.blocked and seconds + 300 + 120 <= LIMIT[0] and cents + 9 + 4 <= LIMIT[1]
        self.verdicts.append((may, None not in known and notices))
        before = self.paper.missing(m)
        try:
            key = ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=9)
        except CampaignRefused:
            assert not may, self.steps
            self.paper.cover(m)
            self.check(f"refused {m} {known}")
            return
        assert may, self.steps
        line = [m, "first", 300 + before[0], 9 + before[1]]
        self.paper.lines.append(line)
        self.held, self.fresh = self.held + 1, False     # a process has one session
        self.check(f"session {m}")
        self.live(m, key, line, before)

    def live(self, m, key, line, before):
        early = len(self.paper.lines)
        spent = 0
        for _ in range(self.rng.randrange(3)):
            more = self.rng.choice([20, 90, 250])
            spent += more
            self.true[m][0] += more
            self.true[m][1] += self.rng.choice([1, 5, 12])
            self.report(m)
            why = self.ledger.consumption_problem(observe(self.w.provider), ended=True)
            seconds, cents = self.paper.total("first")
            assert bool(why) == (seconds > LIMIT[0] or cents > LIMIT[1]), (why, self.steps)
            self.paper.cover(m)
            self.check(f"poll {m}")
        if self.rng.random() < 0.3:
            dies(self.ledger)                          # its reservation stays for ever
            self.ledger = None
            self.steps.append("dies")
            return
        known, _ = self.report(m)
        s, c = self.paper.on(m, but=line)
        clock, bill = self.paper.top[m]
        written = [sum(x[i] for x in self.paper.lines[early:]) for i in (2, 3)]
        reserved = line[2:]
        line[2:] = [max(spent + before[0] - written[0], clock - s, 0 if known[0] is not None else reserved[0]),
                    max(before[1] - written[1], max(bill, (clock * 100 + 3599) // 3600) - c, 0 if known[1] is not None else reserved[1])]
        self.ledger.settle_overhead(key, gpu_seconds=spent, money_minor_units=0, evidence="paper")
        self.held -= 1
        self.blocked |= line[2] > reserved[0] or line[3] > reserved[1]               # accepted rule: such a bound is not believed again
        self.check(f"settled {m} {known}")

    def late(self):
        m = self.rng.choice("ABC")
        ledger = self.process()
        self.true[m][1] += self.rng.choice([0, 3])
        known, _ = self.report(m)
        for _ in range(2):
            try:
                ledger.charge_allocation("late")
                assert None not in known, self.steps
            except CampaignRefused:
                assert None in known, self.steps
            if known != [None, None]:
                self.paper.cover(m)
            self.check(f"late {m} {known}")

    def run(self):
        for _ in range(20):
            self.ask() if self.rng.random() < 0.75 else self.late()
        dies(self.process())
        assert on_disk(self.w) == self.paper.total("first")


@pytest.fixture(scope="module")
def moves(base, tmp_path_factory):
    out = []
    for seed in range(20):
        h, wrong = Moves(base, tmp_path_factory.mktemp(f"m{seed}"), seed), None
        try:
            h.run()
        except (AssertionError, SelfCorrError) as exc:
            wrong = f"{type(exc).__name__}: {exc}; {h.steps}"
        out.append((h, wrong))
    return out


@pytest.mark.parametrize("seed", range(20))
def test_the_ledger_agrees_with_the_paper_over_machines(moves, seed):
    h, wrong = moves[seed]
    assert wrong is None, wrong
    for m, (clock, bill) in h.paper.top.items():       # every figure that anybody ever saw is paid
        s, c = h.paper.on(m)
        assert s >= clock and c >= bill


def test_these_histories_contain_what_they_are_for(moves):
    steps = [x for h, _ in moves for x in h.steps]
    for what in ("restart", "refused", "session", "poll", "dies", "settled", "late"):
        assert sum(x.startswith(what) for x in steps) >= 10, what
    verdicts = [v for h, _ in moves for v in h.verdicts]
    assert {(True, True), (False, True), (False, False)} <= set(verdicts)            # admitted; refused for want of room; of a source
    ends = [h.paper.total("first") for h, _ in moves]
    assert sum(s + 420 > LIMIT[0] or c + 13 > LIMIT[1] for s, c in ends) >= 3        # nothing is left for another session
