"""TV-1-P2.1: what a provider reports against the signed limits, looked at once, enforced while work runs and kept over
restarts. OFFLINE / SYNTHETIC: simulated provider, random-weight model."""

from __future__ import annotations

import pytest

from selfcorr.errors import SelfCorrError
from selfcorr.storage.ids import content_digest
from selfcorr.testing import tv_execution_world as W
from selfcorr.validation.technical import monitor as M
from selfcorr.validation.technical import runner as X
from selfcorr.validation.technical.budget import ZERO, Amounts
from selfcorr.validation.technical.campaign_ledger import CampaignRefused, Overhead, UnitRequest, UnitResult

A, B = "natural-tv1-ari-1", "natural-tv1-alg-1"
UNKNOWN = {"none": None, "negative": -1, "text": "7", "fraction": 7.5, "truth": True}


@pytest.fixture(scope="module")
def base(needs_models, tmp_path_factory):
    return W.SyntheticCampaign(tmp_path_factory.mktemp("p21e"), dtype="float32")


class Desk:
    """One campaign whose ledger a test drives directly."""

    def __init__(self, base, root, **primary):
        self.w = base.fresh(root)
        self.w.quote = W.QUOTE
        self.w.resources = W.mini_resources(self.w, primary=primary)
        self.p = self.w.provider

    def open(self, name="main", take_over=None, session=True, scope=(A, B), **kw):
        self.document, authority = self.w.signed(name, list(scope))
        self.ledger = self.w.ledger(authority, take_over=take_over, **kw)
        if session:
            self.key = self.ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=9)
        return self.ledger

    def request(self, case=A, seconds=60):
        unit = self.w.assignments(self.document).natural(case)[0].unit
        return UnitRequest(unit, Amounts(generated_tokens=32, storage_bytes=1 << 20, gpu_seconds=seconds, external_calls=0,
                                         money_minor_units=2), metadata=100_000)

    def admit(self, case=A, seconds=60):
        return self.ledger.admit([self.request(case, seconds)], execution_plan_sha256=self.document.binding_sha256)

    def settle(self, op, seconds=5):
        out = [UnitResult("completed", Amounts(generated_tokens=20, storage_bytes=1000, gpu_seconds=seconds, external_calls=0,
                                               money_minor_units=1))]
        sha = content_digest(op.key)
        self.ledger.commit(op, self.ledger.commitment(op, out, result_sha256=sha, result_bytes=1))
        return self.ledger.settle_operation(op, out, evidence="test", result_sha256=sha)

    def close(self, seconds=0):
        self.ledger.settle_overhead(self.key, gpu_seconds=seconds, money_minor_units=0, evidence="test")
        self.ledger.close()

    def used(self, retry=False):
        x = self.ledger.phase_use(self.w.resources.phase, retry)[0]
        return x.gpu_seconds, x.money_minor_units

    def on_disk(self, name="main", scope=(A, B)):
        _, authority = self.w.signed(name, list(scope), accounting_only=True)
        with self.w.ledger(authority, take_over="reader") as ledger:
            x = ledger.phase_use(self.w.resources.phase, False)[0]
        return x.gpu_seconds, x.money_minor_units

    def lacks(self, **values):
        real = type(self.p).read
        self.p.read = lambda: real(self.p)._replace(**values)

    def answers_again(self):
        del self.p.read


@pytest.fixture
def desk(base, tmp_path):
    return Desk(base, tmp_path, gpu_seconds=1000, money_minor_units=700)


# -- A: one look, and unknown is not zero ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["allocated_seconds", "billed_minor_units"])
@pytest.mark.parametrize("value", UNKNOWN.values(), ids=UNKNOWN)
def test_an_unknown_figure_admits_nothing_and_is_never_recorded_as_zero(desk, field, value):
    desk.p.seconds, desk.p.billed = 500, 40
    ledger = desk.open(session=False)
    desk.lacks(**{field: value})
    with pytest.raises(CampaignRefused, match=field):
        ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=9)
    assert not ledger.outstanding()                    # no session; the figure that is known stays charged (TV-1-P2.3, R4)
    assert desk.used() == ((0, 40) if field == "allocated_seconds" else (500, 14))
    with pytest.raises(CampaignRefused, match=f"no source for {field}.*not complete"):
        ledger.charge_allocation("end")                # the figure that is known is recorded, the missing one is named
    assert desk.used() == ((0, 40) if field == "allocated_seconds" else (500, 14))
    desk.answers_again()
    ledger.charge_allocation("end")
    ledger.close()
    assert desk.on_disk() == (500, 40)


def test_a_known_zero_is_a_figure(desk):
    ledger = desk.open(session=False)
    assert ledger.charge_allocation("end") == ZERO
    ledger.close()


def test_nothing_known_at_all_charges_nothing_and_says_so(desk):
    ledger = desk.open(session=False)
    desk.lacks(allocated_seconds=None, billed_minor_units=None)
    with pytest.raises(CampaignRefused, match="allocated_seconds and billed_minor_units"):
        ledger.charge_allocation("end")
    ledger.close()


@pytest.mark.parametrize("identity", [None, "changes"])
def test_a_reading_without_a_certain_machine_is_charged_to_none(desk, identity):
    ledger = desk.open(session=False)
    desk.p.seconds = 400
    if identity is None:
        desk.p.machine = None
    else:
        names = iter(f"machine-{i}" for i in range(99))
        desk.p.allocation = lambda: next(names)
    for call in (lambda: ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=9), lambda: ledger.charge_allocation("end")):
        with pytest.raises(CampaignRefused, match="allocation"):
            call()
    assert desk.used() == (0, 0)
    ledger.close()


def test_one_decision_takes_one_look(desk):
    looks, real = [0], desk.p.read

    def read():
        looks[0] += 1
        return real()

    desk.p.read = read
    ledger = desk.open()
    assert looks == [1]
    op = desk.admit()
    assert looks == [2]
    desk.settle(op)
    assert looks == [2]
    desk.close()
    assert looks == [3]


def test_a_monitor_that_fails_is_an_absent_monitor(desk):
    ledger = desk.open(session=False)

    def broken():
        raise OSError("provider unreachable")

    desk.p.read = broken
    with pytest.raises(CampaignRefused, match="cannot be read: OSError"):
        ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=9)
    ledger.close()


def test_a_late_bill_above_the_signed_limit_is_recorded_once(desk):
    ledger = desk.open()
    desk.close(0)
    desk.open("second", session=False)
    desk.p.billed = 900                                # 700 are signed
    assert desk.ledger.charge_allocation("late bill").money_minor_units == 900
    assert desk.ledger.charge_allocation("late bill") == ZERO
    desk.p.billed = 905
    assert desk.ledger.charge_allocation("late bill").money_minor_units == 5
    with pytest.raises(CampaignRefused, match="money_minor_units: 905 used, at most 700"):
        desk.ledger.reserve_overhead("session", gpu_seconds=1, money_minor_units=1)
    desk.ledger.close()
    assert ledger is not desk.ledger and desk.on_disk("second") == (0, 905)


def test_the_session_keeps_its_reservation_and_an_overrun_when_the_last_reading_is_gone(desk):
    desk.open()
    desk.p.seconds = 1700
    with pytest.raises(CampaignRefused, match="gpu_seconds"):
        desk.admit()                                   # sees 1,700 s of 1,000 s
    desk.lacks(allocated_seconds=None, billed_minor_units=None)
    desk.close(0)
    assert desk.on_disk()[0] == 1700


def test_without_a_policy_an_unreadable_last_bill_keeps_the_money_of_the_session(base, tmp_path):
    w = base.fresh(tmp_path)
    r = w.execution("main", [A])
    w.provider.read = lambda: W.SimulatedProvider.read(w.provider)._replace(billed_minor_units=None)
    r.close()
    assert r.ledger.overhead.money_minor_units == W.LIMITS.money(300) == 9


# -- B: nested limits --------------------------------------------------------------------------------------------------------------


def look(desk, **figures):
    return M.Observation(desk.p.read()._replace(**figures), desk.p.machine, ())


@pytest.mark.parametrize("figure, limit", [("allocated_seconds", 1000), ("billed_minor_units", 700)])
def test_finished_work_may_reach_a_limit_and_not_pass_it(desk, figure, limit):
    ledger = desk.open()
    assert ledger.consumption_problem(look(desk, **{figure: limit}), ended=True) is None
    more = ledger.consumption_problem(look(desk, **{figure: limit + 1}), ended=True)
    assert f"{limit + 1} used, at most {limit}" in more
    assert ledger.consumption_problem(look(desk), ended=True)                 # a lower figure afterwards takes nothing back
    desk.close()


@pytest.mark.parametrize("figure, limit", [("allocated_seconds", 1000 - 120), ("billed_minor_units", 700 - 4)])
def test_running_work_leaves_what_the_shutdown_needs(desk, figure, limit):
    ledger = desk.open()
    assert ledger.consumption_problem(look(desk, **{figure: limit})) is None
    assert "kept for the shutdown" in ledger.consumption_problem(look(desk, **{figure: limit + 1}))
    desk.close()


def test_work_that_would_pass_a_limit_does_not_begin(desk):
    ledger = desk.open()
    assert ledger.consumption_problem(look(desk, allocated_seconds=600), 280) is None
    assert "gpu_seconds" in ledger.consumption_problem(look(desk, allocated_seconds=600), 281)
    desk.close()


def test_a_campaign_can_be_exhausted_while_its_phase_is_not(desk):
    ledger = desk.open()
    limit = ledger.configuration.allocation.primary.gpu_seconds
    have = ledger.overhead.gpu_seconds
    ledger._overheads[("exec-other", "overhead-000000-session")] = Overhead(
        "TV-2", ZERO.model_copy(update={"gpu_seconds": limit - have}), 0, "sim-allocation-0")
    assert ledger.consumption_problem(look(desk, allocated_seconds=have), ended=True) is None
    why = ledger.consumption_problem(look(desk, allocated_seconds=have + 1), ended=True)
    assert f"campaign, primary: gpu_seconds: {limit + 1} used" in why and "phase TV-1" not in why


def test_another_allocation_or_document_renews_nothing(desk):
    desk.p.seconds = 500
    desk.open()
    desk.p.seconds = 600
    desk.close(100)
    assert desk.on_disk() == (600, 17)
    desk.p.machine, desk.p.seconds = "sim-allocation-2", 0
    with pytest.raises(CampaignRefused, match="gpu_seconds"):
        desk.open("second")                            # 600 + 300 + 120 of 1,000
    desk.ledger.close()


def test_sessions_and_operations_on_one_machine_count_its_clock_once(desk):
    for i, case in enumerate((A, B)):
        ledger = desk.open(f"run-{i}")
        op = desk.admit(case)
        assert ledger.consumption_problem(look(desk), 60) is None
        desk.p.seconds += 50
        desk.settle(op, 50)
        desk.p.seconds += 30
        desk.close(30)
    assert desk.on_disk("run-1")[0] == 160 == int(desk.p.seconds)


# -- C: the figures change while the work runs ---------------------------------------------------------------------------------------


def paid(base, root, **limits):
    d = Desk(base, root, **{"gpu_seconds": 1800, "money_minor_units": 700, **limits})
    return d, d.w


OVER = {"money": ("billed", 1001), "time": ("clock", 1801)}


def raise_figure(w, what):
    name, value = OVER[what]
    if name == "billed":
        w.provider.billed = value
    else:
        real = type(w.provider).read
        w.provider.read = lambda: real(w.provider)._replace(allocated_seconds=value)


@pytest.mark.parametrize("what", list(OVER))
@pytest.mark.parametrize("when", ["before the first forward", "at the last check"])
def test_an_overrun_at_either_end_of_an_operation(base, tmp_path, monkeypatch, what, when):
    d, w = paid(base, tmp_path)
    r = w.execution("main", [A])
    forwards, real = [0], X.CampaignLedger.consumption_problem
    r.model.register_forward_hook(lambda *_: forwards.__setitem__(0, forwards[0] + 1))

    def ask(self, seen, starting=0, ended=False):
        if (starting > 0) if when.startswith("before") else ended:
            raise_figure(w, what)
            seen = M.observe(w.provider)
        return real(self, seen, starting, ended)

    monkeypatch.setattr(r.ledger, "consumption_problem", ask.__get__(r.ledger))
    if when.startswith("before"):
        with pytest.raises(X.OperationFailed, match="resource_ceiling"):
            r.run_case(A)
    else:                                              # the evidence of finished work is kept, as a failure
        assert [s["successful"] for d_ in r.run_case(A) for s in d_.content["sequences"]] == [False]
    assert (forwards[0] == 0) == when.startswith("before") and not r.successful(A)
    durable = [o.amounts for k, o in r.ledger._overheads.items() if "allocation" in k[1]]
    assert len(durable) == 1                           # written down before the operation was settled
    attempts = [a for a in r.ledger.attempts if a.unit.slot.case_id == A]
    assert [a.failure for a in attempts] == ["resource_ceiling"]
    with pytest.raises(SelfCorrError):
        r.run_case(A)                                  # no second attempt, by nobody
    assert len(r.ledger.attempts) == 1
    r.close()
    assert d.on_disk(scope=[A])[what == "money"] == OVER[what][1]


@pytest.mark.parametrize("what", list(OVER))
def test_an_overrun_found_at_settlement_leaves_the_finished_result_and_stops_the_rest(base, tmp_path, what):
    d, w = paid(base, tmp_path)
    r = w.execution("main", [A, B])
    r.run_case(A)
    assert r.successful(A)
    raise_figure(w, what)
    with pytest.raises(CampaignRefused, match="above a limit"):
        r.run_case(B)
    r.close()
    assert d.on_disk()[what == "money"] == OVER[what][1]
    with pytest.raises(CampaignRefused):
        w.execution("main", [A, B], take_over="ended")


def test_the_limit_of_the_operation_still_counts_the_time_of_the_comparison(base):
    p = W.SimulatedProvider()

    def slow(seen, starting, ended):
        p.seconds += 0 if starting else 20
        return None

    g = M.OperationGuard(p, M.OperationBound(30, 1, 1, 1), lambda: None, consumed=slow)
    g.before()
    p.seconds += 15
    with pytest.raises(M.ExecutionStopped, match="35.0 s used"):
        g.during(1)


def test_between_polls_no_provider_is_asked(base):
    p, asked = W.SimulatedProvider(), [0]

    def consumed(*_):
        asked[0] += 1

    g = M.OperationGuard(p, M.OperationBound(300, 1, 1, 1), lambda: None, consumed=consumed)
    g.before()
    for _ in range(1000):
        p.seconds += 0.01
        g.during(0.01)
    assert asked[0] <= 1 + 2


# -- D: directly before the loading ------------------------------------------------------------------------------------------------


class Loaded(BaseException):
    pass


def reached(*_, **__):
    raise Loaded


def _set(**kw):
    return lambda w, r: [setattr(w.provider, k, v) for k, v in kw.items()]


def _read(**kw):
    def act(w, _):
        real = type(w.provider).read
        w.provider.read = lambda: real(w.provider)._replace(**kw)
    return act


def _unauthorized(w, ledger):
    ledger.authorization_problems = lambda: ["the approval expired"]


PRELOAD = {
    "disarmed": (_set(armed=False), "not armed"), "unknown arming": (_set(armed=None), "external_shutdown_armed"),
    "unknown deadline": (_set(shutdown_after=None), "seconds_until_shutdown"), "window one short": (_set(shutdown_after=419), "419 s until"),
    "another machine": (_set(machine="sim-allocation-2"), "allocation is now"), "no machine": (_set(machine=None), "identity of the allocation"),
    "no bill": (_read(billed_minor_units=None), "billed_minor_units"), "no clock": (_read(allocated_seconds=None), "allocated_seconds"),
    "bill exhausted": (_set(billed=1001), "money_minor_units"), "clock exhausted": (_read(allocated_seconds=1801), "gpu_seconds"),
    "owner stop": (lambda w, ledger: (ledger.campaign_root / "owner-stop").touch(), "owner stopped"), "approval": (_unauthorized, "expired"),
    "host memory": (_set(host=1), "host"), "device memory": (_set(device=1), "device"), "workspace": (_set(storage=1), "storage|workspace"),
    "notices": (_set(notices=None), "interruption notices"),
}


@pytest.mark.parametrize("name", list(PRELOAD))
def test_nothing_is_loaded_after_a_condition_of_the_reservation_went(base, tmp_path, monkeypatch, name):
    d, w = paid(base, tmp_path)
    act, why = PRELOAD[name]
    monkeypatch.setattr(W.TechnicalRunner, "_load", reached)
    real, made = W.CampaignLedger.reserve_overhead, []

    def reserve(self, *a, **k):
        key = real(self, *a, **k)
        made.append(self)
        act(w, self)
        return key

    monkeypatch.setattr(W.CampaignLedger, "reserve_overhead", reserve)
    with pytest.raises(M.ExecutionStopped, match=f"no model is loaded.*({why})"):
        w.execution("main", [A])
    assert len(made) == 1 and not made[0].outstanding()                       # the session is settled, once
    made[0].close()
    used = d.on_disk(scope=[A])
    assert used[1] == 1001 if name == "bill exhausted" else used[0] == 1801 if name == "clock exhausted" else used[0] <= 300
    if name in ("no clock", "no machine", "another machine"):
        assert used[0] == 300                          # nobody knows its time, so the reservation stays


def test_the_smallest_sufficient_window_loads(base, tmp_path, monkeypatch):
    _, w = paid(base, tmp_path)
    monkeypatch.setattr(W.TechnicalRunner, "_load", reached)
    w.provider.shutdown_after = 300 + 120
    with pytest.raises(Loaded):
        w.execution("main", [A])


# -- E: the process ends ------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("point", ["_settle", "_reserve"])
def test_a_process_that_ends_while_it_records_an_overrun(desk, monkeypatch, point):
    ledger = desk.open()
    desk.p.billed = 1001
    real = getattr(type(ledger), point)

    def ends(self, key, *a, **k):
        if "-allocation-" in key:
            if point == "_reserve":
                real(self, key, *a, **k)
            raise W.Killed
        return real(self, key, *a, **k)

    monkeypatch.setattr(type(ledger), point, ends)
    with pytest.raises(W.Killed):
        ledger.consumption_problem(M.observe(desk.p))
    ledger._session = None
    monkeypatch.undo()
    assert desk.on_disk()[1] == 1001                   # the reservation already names what was reported
    desk.lacks(billed_minor_units=None, allocated_seconds=None)
    with pytest.raises(CampaignRefused):
        desk.open(take_over="ended")
    desk.ledger.close()
    desk.answers_again()
    with pytest.raises(CampaignRefused, match="1001 used"):
        desk.open(take_over="ended")
    desk.ledger.close()
    assert desk.on_disk()[1] == 1001


def test_an_overrun_survives_a_failed_publication_and_a_restart_without_a_provider(base, tmp_path, monkeypatch):
    d, w = paid(base, tmp_path)
    r = w.execution("main", [A])
    real = r.ledger.consumption_problem

    def ask(seen, starting=0, ended=False):
        if ended:
            w.provider.billed = 1001
            seen = M.observe(w.provider)
        return real(seen, starting, ended)

    monkeypatch.setattr(r.ledger, "consumption_problem", ask)

    def ends(*_, **__):
        raise W.Killed

    monkeypatch.setattr(r.ledger, "commit", ends)
    with pytest.raises(W.Killed):
        r.run_case(A)
    r.ledger._session = None
    w.provider.read = lambda: M.Readings(*[None] * 7)
    before = d.on_disk(scope=[A])
    assert before[1] >= 1001
    assert d.on_disk(scope=[A]) == before              # reading it again changes nothing


def test_a_settlement_twice_charges_once(desk):
    ledger = desk.open()
    desk.p.seconds = 20
    for _ in range(3):
        ledger.settle_overhead(desk.key, gpu_seconds=20, money_minor_units=1, evidence="test")
    ledger.close()
    assert desk.on_disk()[0] == 20


def test_a_released_reservation_does_not_release_what_was_reported(desk):
    ledger = desk.open()
    op = desk.admit(A, 400)
    assert ledger.consumption_problem(look(desk, allocated_seconds=690), ended=True) is None      # inside 300 + 400
    desk.lacks(allocated_seconds=None, billed_minor_units=None)
    desk.settle(op, 5)
    assert desk.used()[0] == 690
    desk.close(0)
    assert desk.on_disk()[0] == 690
