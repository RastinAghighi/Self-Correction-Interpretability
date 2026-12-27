"""TV-1-P4.1: an unsafe answer is never lost (R1), and the independent shutdown has to fit into what is left (D4). OFFLINE / SYNTHETIC.

A look asks for the Pod once since TV-1-P5 (PB15; it was three times). Here one answer after the other is the only one that shows a defect,
before a launch, before the loading and while work runs. Expected amounts are written out by hand: 800 cents an hour, so 540 s are 120 cents, 1,680 s are 374 and 1,800 s are 400."""

from __future__ import annotations

import json
from datetime import timedelta
from types import SimpleNamespace

import pytest

import test_tv_p4_accounting as L
import test_tv_p4_workflow as T
from selfcorr.authorization.liabilities import Liabilities
from selfcorr.authorization.researcher import load_workspace
from selfcorr.testing import tv_execution_world as W
from selfcorr.testing import tv_runpod_world as V
from selfcorr.validation.technical import monitor as M
from selfcorr.validation.technical import provider as P
from selfcorr.validation.technical import resources as Q
from selfcorr.validation.technical import sizing as Z
from selfcorr.validation.technical import workflow as WF
from selfcorr.validation.technical.campaign_ledger import CampaignRefused

base, desk, gate = T.base, T.desk, T.gate
books = L.base
ACCOUNT, TERMS = V.quote("podA").allocation_id, M.Terms(True, True)


def only(cloud, n, change, pod="podA"):
    """The ``n``-th answer about the Pod from now on shows ``change``, and no other one does. Returns the counter of these answers."""
    count, sound = [0], dict(cloud.pods[pod])

    def on(kind):
        if kind != "pod":
            return
        count[0] += 1
        cloud.lag, cloud.down, cloud.pods[pod] = 0.0, set(), dict(sound)
        cloud.raw.pop("pod", None)
        if count[0] == n:
            if change == "stale":
                cloud.lag = 31
            elif change == "silent":
                cloud.down = {"pod"}
            elif change == "malformed":
                cloud.raw["pod"] = b"{"
            else:
                cloud.pods[pod].update(change)

    cloud.on_get = on
    return count


CHANGES = {
    "lock": (dict(simLocked=True), "is locked"), "no shutdown": (dict(stopAt=None), "no shutdown is scheduled"),
    "shutdown passed": (dict(stopAt=V.iso(599)), "shutdown has passed"), "restart": (dict(simRestart="ALWAYS"), "started again automatically"),
    "not running": (dict(simState="down"), "not running"), "interruptible": (dict(simSpot=True), "on demand"),
    "two devices": (dict(simGpu={"name": "SIM H200", "count": 2}), "exactly one H200"), "price": (dict(simHourly=8.01), "charges 801 per hour"),
    "no price": (dict(simHourly=-1), "no valid hourly price"), "shutdown moved away": (dict(stopAt=V.iso(1681)), "1801"),
    "another life": (dict(startedAt=V.iso(590)), "the quotation is for allocation"), "stale": ("stale", "stale"), "silent": ("silent", "could not be asked"),
    "malformed": ("malformed", "malformed"), "another Pod": (dict(simId="podB"), "not about the Pod")}


def monitored(tmp_path, **kw):
    host = W.SimulatedProvider()
    host.seconds = 600
    cloud = V.SimulatedRunpod(host.now)
    cloud.pod("podA", 0, 1680, bill=300, **kw)
    return V.monitor(host, cloud, "podA", tmp_path), cloud, host


def refusals(seen, now):
    """What an admission has against one look, before any ledger."""
    limits = SimpleNamespace(money=Q.SMOKE_LIMITS.money)
    phase = Q.smoke_allocation(["x"])
    return seen.against(TERMS) + Q.allocation_problems(V.quote(), seen, now) + Q.exposure_problems(V.quote(), limits, phase, seen)


# -- R1: one look -------------------------------------------------------------------------------------------------------------------------------


def test_the_reproduction_of_the_review_a_lock_in_the_last_answer(tmp_path):
    m, cloud, _ = monitored(tmp_path)
    count = only(cloud, 1, dict(simLocked=True))
    seen = M.observe(m)
    assert count == [1] and seen.allocation == ACCOUNT and seen.readings.external_shutdown_armed is False
    assert "the external shutdown is not armed" in seen.problems and any("is locked" in p for p in seen.problems)


@pytest.mark.parametrize("n", [1])
@pytest.mark.parametrize("name", list(CHANGES))
def test_whichever_answer_shows_it_the_look_refuses_and_keeps_the_cost(tmp_path, name, n):
    change, said = CHANGES[name]
    m, cloud, host = monitored(tmp_path)
    assert refusals(M.observe(m), host.now()) == []    # the sound machine
    cloud.on_get = None
    host.seconds = 600
    only(cloud, n, change)
    seen = M.observe(m)
    assert said in "; ".join(refusals(seen, host.now()))
    phase = Q.smoke_allocation(["x"])
    if name in ("silent", "malformed", "another Pod"):               # nothing was said about this machine, and nothing is made up
        assert (seen.allocation, seen.lifecycle, seen.known("allocated_seconds"), seen.known("billed_minor_units")) == (None,) * 4
        assert Q.machine_terms(V.quote(), phase, seen) is None
    else:                                              # the time and the bill stay with the machine that the same answer named
        start = 590 if name == "another life" else 0
        assert seen.allocation == V.quote("podA", start).allocation_id and seen.known("allocated_seconds") == 600 - start
        assert seen.lifecycle.started_at == V.DAY + timedelta(seconds=start) and seen.known("billed_minor_units") == 300
        bound = Q.machine_terms(V.quote(), phase, seen)["bounded_until"]
        unbounded = name in ("lock", "no shutdown", "shutdown passed", "restart", "another life", "stale")
        assert bound == (None if unbounded else V.iso(1801 if name == "shutdown moved away" else 1800))
    cloud.on_get = None                                # and it is not remembered against a later complete look
    cloud.lag, cloud.down = 0.0, set()
    cloud.raw.clear()
    cloud.pod("podA", 0, 1680, bill=300)
    assert refusals(M.observe(m), host.now()) == []


def test_the_look_is_bounded_and_every_answer_counts(tmp_path):
    m, cloud, _ = monitored(tmp_path)
    M.observe(m)
    assert cloud.asked == ["pod", "bill"]
    M.observe(m)
    assert cloud.asked[2:] == ["pod"]              # the bill is asked for once a minute


def test_a_missing_beginning_is_unknown_in_a_reading_by_itself_too(tmp_path):
    """The look as a whole knows no machine then; the reading alone must not say that it has run for no time either."""
    m, cloud, _ = monitored(tmp_path)
    cloud.pods["podA"]["startedAt"] = None
    assert m.look().readings.allocated_seconds is None
    seen = M.observe(m)
    assert seen.allocation is None and seen.known("allocated_seconds") is None and seen.lifecycle is None


def test_a_silent_provider_leaves_no_earlier_reading_in_force(tmp_path):
    m, cloud, _ = monitored(tmp_path)
    M.observe(m)
    cloud.down = {"pod"}
    seen = M.observe(m)
    assert seen.allocation is None and seen.lifecycle is None and seen.known("allocated_seconds") is None and seen.readings.external_shutdown_armed is None


# -- R1: the complete way to a loaded model -------------------------------------------------------------------------------------------------------


def lookups(desk, file):
    """How often the Pod is looked up from the request to the loading, without the look that settles the session afterwards."""
    desk.on(at=100, bill=10)
    count = only(desk.cloud, 0, {})
    assert desk.run(file)[0] == "loading"
    return count[0] - 1


@pytest.mark.parametrize("name", ["lock", "no shutdown", "restart", "not running", "price", "stale", "silent", "shutdown moved away"])
def test_no_answer_on_the_way_to_the_loading_is_ignored(base, tmp_path, capsys, gate, name):
    """Every single lookup of an admission, a preparation of the loading and a reservation is once the only one that shows the defect."""
    change, said = CHANGES[name]
    first = T.Desk(base, tmp_path / "count", capsys)
    (tmp_path / "count").mkdir()
    total = lookups(first, first.on(at=100, bill=10).prepare())
    assert total == 4                                  # four looks: the request, before the reservation, the reservation, before the loading
    for n in range(1, total + 1):
        root = tmp_path / str(n)
        root.mkdir()
        d = T.Desk(base, root, capsys)
        file = d.on(at=100, bill=10).prepare()
        d.on(at=100, bill=10)
        count = only(d.cloud, n, change)
        code, text = d.run(file)
        assert code == 2 and said in text and count[0] >= n, (n, text[-1500:])
        # what was said before the defect, or with it, is kept; an answer that never came or was too old says nothing by itself
        known = (0, 0) if (name, n) == ("silent", 1) else (0, 100) if (name, n) == ("stale", 1) else (10, 100)
        assert (max(r["billed_minor_units"] or 0 for r in d.records), max(r["allocated_seconds"] or 0 for r in d.records)) == known


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("name", ["lock", "no shutdown", "restart", "not running", "price", "another life", "stale", "silent", "shutdown moved away"])
def test_running_work_stops_at_the_poll_that_saw_it(books, tmp_path, name, n):
    """``n``: the first, second or third poll from now on, each of them one answer."""
    change, said = CHANGES[name]
    if name == "shutdown moved away":                  # the phase of this world has 6,000 s
        change, said = dict(stopAt=V.iso(5881)), "6001"
    if name == "another life":
        change, said = dict(startedAt=V.iso(3)), "the allocation is now"
    o = L.Office(books, tmp_path).on(at=10, bill=1)
    ledger = o.open()
    ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=67)
    guard = M.OperationGuard(o.w.provider, M.OperationBound(200, 1, 1, 1), ledger.stop_reason, consumed=ledger.consumption_problem, terms=ledger.terms)
    guard.before()
    o.host.seconds += 5
    guard.during(1)
    o.host.seconds += 5
    only(o.cloud, n, change)
    for _ in range(n - 1):
        guard.during(1)
        o.host.seconds += 5
    with pytest.raises(M.ExecutionStopped, match=said):
        guard.during(1)
    o.cloud.on_get = None
    o.cloud.pod("podA", 0, 1680, bill=1)
    o.cloud.lag, o.cloud.down = 0.0, set()
    o.host.seconds += 5
    with pytest.raises(M.ExecutionStopped, match=said):          # a later sound look does not take it back
        guard.during(1)
    assert guard.complete() is not None
    ledger.close()


def test_a_lock_in_the_last_answer_ends_a_real_operation(needs_models, base, tmp_path, capsys):
    """The model generates; the answer of a poll shows a lock. The operation fails, no other one starts, and a new process with a sound
    machine finds the failure instead of a clean state."""
    d = T.Desk(base, tmp_path, capsys, primary=None)
    file = d.on(at=0, bill=1).prepare()
    d.on(at=0, bill=1)
    real, seen = M.OperationGuard.during, []

    def during(self, *a, **k):                         # five seconds pass, so this forward is preceded by a poll
        if not seen:
            d.host.seconds += 5
            seen.append(only(d.cloud, 1, dict(simLocked=True)))
        return real(self, *a, **k)

    M.OperationGuard.during = during
    try:
        code, text = d.run(file)
    finally:
        M.OperationGuard.during = real
    out = json.loads(text[text.index('{\n'):text.rindex("}") + 1])
    assert out["stopped"] and "locked" in out["stopped"] and len(out["launches"]) == 1 and list(out["cases"].values()) == ["failed: resource_ceiling"], text
    code, text = d.on(at=60, bill=1).run(file)
    assert code == 2 and "open incident" in text


def test_a_pod_that_began_again_in_the_middle_costs_both_lives_once(desk, gate):
    """It was seen at 600 s, locked, so without a bound. The next look says that it began again at 590 s: 600 s of the old life (an end before
    the last sight of it is not believed) and the time of the new one."""
    file = desk.on(at=600, bill=130, state=dict(simLocked=True)).prepare()
    desk.on(at=600, bill=130, state=dict(simLocked=True))
    T.refused(desk, "is locked", manifest=file)
    mine = [r for r in desk.records if r["allocation_id"] == ACCOUNT]
    assert (mine[-1]["allocated_seconds"], mine[-1]["billed_minor_units"], mine[-1]["machine"]["bounded_until"]) == (600, 130, None)
    desk.on(start=590, stop=1010, at=690, bill=130, own="elsewhere")
    T.refused(desk, "does not run on the Pod")
    parts = _parts(desk)
    assert parts[ACCOUNT] == 134 and parts[V.quote("podA", 590).allocation_id] == 23       # 600 s and 100 s


def _parts(desk):
    x = Liabilities(load_workspace(desk.w.workspace).consumption(desk.w.inputs.configuration.plan_sha256))
    return {k: Q.SMOKE_LIMITS.money(x.seconds(k, desk.host.now())) for k in x.machines}


# -- D4: the exposure ----------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("stop, said", [(1680, None), (1681, "gpu_seconds: 1801"), (86_400, "gpu_seconds: 86520")])
def test_the_latest_shutdown_of_an_unused_phase(desk, gate, stop, said):
    """1,680 + 120 = 1,800 s fit exactly; one second more does not, and neither does a day."""
    desk.on(stop=stop)
    if said is None:
        assert desk.run()[0] == "loading"
        assert not any("1800" in json.dumps(r) for r in desk.records if r["allocated_seconds"])      # an exposure is no consumption
    else:
        assert "if this process ended now" in T.refused(desk, said)


@pytest.mark.parametrize("latency, stop, code", [(1, 1799, "loading"), (1, 1800, 2), (60, 1740, "loading"), (60, 1741, 2)])
def test_the_guaranteed_delay_belongs_to_it(desk, gate, latency, stop, code):
    assert desk.on(stop=stop, quoted=dict(shutdown_latency_seconds=latency)).run()[0] == code


def test_time_that_passed_does_not_change_the_end(desk, gate):
    """At 900 s the same machine has 780 + 120 s left, and 900 are used: 1,800."""
    assert desk.on(at=900).run()[0] == "loading"
    text = desk.on(at=900, stop=1681).run()[1]
    assert "gpu_seconds: 1801" in text


@pytest.mark.parametrize("quoted, bill, stop, said", [
    (dict(startup_minor_units=300), None, 1680, None),                                                  # 400 + 300
    (dict(startup_minor_units=301), None, 1680, "money_minor_units: 701"),
    (dict(minimum_seconds=1350), None, 1680, None),                                                     # 1,350 s are 300
    (dict(minimum_seconds=1355), None, 1680, "money_minor_units: 702"),                                 # 1,355 s are 302
    (dict(billing_increment_seconds=3600), None, 420, "money_minor_units: 920"),                        # up to 3,599 s more are 800
    ({}, 580, 420, None), ({}, 581, 420, "money_minor_units: 701"),                                     # 540 s are 120
    (dict(startup_minor_units=100, other_minor_units=101), 1, 2000, "money_minor_units: 673")])         # the time binds too, see below
def test_the_money_can_bind_first(desk, gate, quoted, bill, stop, said):
    desk.on(quoted=quoted, bill=bill, stop=stop)
    if said is None:
        got = desk.run()
        assert got[0] == "loading", got[1]
    elif stop == 2000:                                 # 2,120 s: 472 + 201 = 673 cents fit, the time does not
        text = T.refused(desk, "gpu_seconds: 2120")
        assert said not in text
    else:
        T.refused(desk, said)


@pytest.mark.parametrize("stop, startup, said", [(3861, 0, "gpu_seconds: 1801"), (3860, 298, "money_minor_units: 701"), (3860, 297, None)])
def test_a_volume_and_an_unseen_machine_cost_until_then_too(desk, gate, stop, startup, said):
    """The other Pod may run until 1,000 + 120 s, so 1,120 of 1,800 are its own: 680 are left, and the new machine may stop 560 s after its beginning.
    1,120 s are 249 cents, 680 s are 152, and the volume begins its second hour at 3,600 s, inside the exposure: 2. So 297 more fit."""
    v = dict(volume=dict(minor_units_per_month=672))
    desk.on(at=10, stop=1000, own="elsewhere", quoted=v)
    T.refused(desk, "does not run on the Pod")
    code, text = desk.on("podB", 3300, stop, quoted={**v, "startup_minor_units": startup}).run()
    assert code == "loading" if said is None else code == 2 and said in text, text


def test_a_schedule_that_moves_stops_the_work(books, tmp_path):
    """The limits are 6,000 s and 1,000 cents. 4,380 + 120 s are exactly 1,000 cents; the time would allow more."""
    o = L.Office(books, tmp_path).on(at=0, stop=4380)
    ledger = o.open()
    ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=67)
    guard = M.OperationGuard(o.w.provider, M.OperationBound(200, 1, 1, 1), ledger.stop_reason, consumed=ledger.consumption_problem, terms=ledger.terms)
    guard.before()
    for _ in range(20):                                # rounding never turns the exact fit into an overrun while time passes
        o.host.seconds += 7
        guard.during(1)
    charged = ledger.report()["overhead"]
    o.cloud.pods["podA"]["stopAt"] = V.iso(4381)
    o.host.seconds += 5
    with pytest.raises(M.ExecutionStopped, match="money_minor_units: 1001"):
        guard.during(1)
    assert ledger.report()["overhead"] == charged and charged["gpu_seconds"] == 300                    # the projection was never charged
    ledger.close()


def test_what_others_used_meanwhile_stops_the_work(books, tmp_path):
    """The exposure was fine; then a late bill of an earlier machine arrives: 600 + 374 (1,680 s) + 27 = 1,000 or more."""
    o = L.Office(books, tmp_path).on(at=0)
    ledger = o.open()
    ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=67)
    unit, op = o.admit()
    o.write("old@0", 60, bill=600)                     # 600 + 400 fit exactly
    with ledger._changing():
        ledger._fresh()
    assert ledger.consumption_problem(M.observe(o.w.provider)) is None
    o.write("old@0", 60, bill=601)
    with ledger._changing():
        ledger._fresh()
    assert "money_minor_units: 1001" in ledger.consumption_problem(M.observe(o.w.provider))
    ledger.close()


def test_a_reservation_inside_the_exposure_is_not_added(books, tmp_path):
    """300 s of the session and 60 of an operation lie before the shutdown: the machine still costs 1,800 s, not 2,160."""
    o = L.Office(books, tmp_path).on(at=0)
    ledger = o.open()
    seen = M.observe(o.w.provider)
    alone = ledger.phase_use(o.w.resources.phase, False, ahead=Q.exposure_of(o.w.quote, seen))[0]
    ledger._note(seen)
    ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=67)
    o.admit()
    both = ledger.phase_use(o.w.resources.phase, False, ahead=Q.exposure_of(o.w.quote, M.observe(o.w.provider)))[0]
    assert both.gpu_seconds == 1800 and both.money_minor_units == 400 and alone.gpu_seconds in (0, 1800)
    ledger.close()


def test_the_new_version_of_the_accounting_is_named():
    assert Q.PROVIDER_ACCOUNTING.version == "tv-provider-accounting/4" and "guaranteed delay" in Q.PROVIDER_ACCOUNTING.exposure


# -- D4: the whole smoke -----------------------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def smoke():
    """The approved smoke from the frozen files: (session, its operations with their conservative seconds), in the order of the workflow."""
    inputs = WF.tv1_inputs()
    seconds: dict[str, list[int]] = {}
    for x in Z.smoke_operations(inputs.plan, inputs.policy.profile.limits):
        seconds.setdefault(x.case_id, []).append(x.seconds_conservative)
    order = WF.schedule(inputs, SimpleNamespace(documents=inputs.documents))
    return inputs, [(name, [(c, s) for c in cases for s in seconds.get(c, ())]) for name, cases in order]


def test_the_smoke_is_the_approved_one(smoke):
    inputs, sessions = smoke
    ops = [s for _, x in sessions for _, s in x]
    assert (len(inputs.cases), len(sessions), len(ops), sum(ops)) == (33, 3, 30, 656)


def walk(books, tmp_path, smoke, setup):
    """Every session and operation takes ALL of its conservative time, on the production ledger and guard with the approved limits of TV-1. The
    machine begins at 0 and stops at 1,680 s. Returns (what was refused, the clock at the end, the operations that finished)."""
    _, sessions = smoke
    o = L.Office(books, tmp_path)
    o.w.resources = W.mini_resources(o.w, administrative=16 << 20, primary=dict(gpu_seconds=1800, money_minor_units=700))
    o.host.seconds, done = setup, 0
    for i, (_, ops) in enumerate(sessions):
        o.on(at=o.host.seconds, name=f"smoke-{i}")
        ledger = o.open()
        try:
            session = ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=67)
            o.host.seconds += 300                      # loading and everything outside the operations
            for n, (_, s) in enumerate(ops):
                key = ledger.reserve_overhead(f"operation-{n}", gpu_seconds=s, money_minor_units=Q.SMOKE_LIMITS.money(s))
                guard = M.OperationGuard(o.w.provider, M.OperationBound(s, 1, 1, 1), ledger.stop_reason, consumed=ledger.consumption_problem, terms=ledger.terms)
                guard.before()
                o.host.seconds += s
                assert guard.complete() is None, guard.stopped
                ledger.settle_overhead(key, gpu_seconds=s, money_minor_units=Q.SMOKE_LIMITS.money(s), evidence="walkthrough")
                done += 1
            ledger.settle_overhead(session, gpu_seconds=300, money_minor_units=67, evidence="walkthrough")
        except (CampaignRefused, M.ExecutionStopped) as exc:
            return str(exc), o.host.seconds, done
        finally:
            ledger.close()
    return None, o.host.seconds, done


@pytest.mark.parametrize("setup, fits", [(0, True), (4, True), (5, False)])
def test_the_whole_smoke_fits_by_four_seconds(books, tmp_path, smoke, setup, fits):
    """setup + 900 + 656 = 1,556 s of work, 120 s to publish before the shutdown, 120 s for the shutdown: 1,796 of 1,800."""
    why, clock, done = walk(books, tmp_path, smoke, setup)
    if fits:
        assert (why, clock, done) == (None, 1556 + setup, 30)
    else:
        assert "until the external shutdown" in why and done == 29
