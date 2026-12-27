"""TV-1-P5.1: a price that was observed is never lost (A-R1), nothing is loaded on an old look (A-R2), and three smaller corrections (A-A1 to A-A3).
OFFLINE / SYNTHETIC: random-weight model, simulated answers of a provider with invented field names. Expected amounts are plain numbers.

800 cents an hour, rounded up: 360 s are 80, 2,340 s are 520, 2,700 s are 600. 2,000 cents an hour: 360 s are 200. TV-1 has 700 cents and 2,700 s."""

from __future__ import annotations

import json
import os
import random
import runpy
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import pytest

import test_tv_p4_accounting as Z
import test_tv_p4_workflow as OLD
import test_tv_p5_artifacts as TA
import test_tv_p5_supervised as T
from selfcorr.authorization import researcher as A
from selfcorr.errors import SafetyGateError
from selfcorr.testing import tv_researcher_command as C
from selfcorr.testing import tv_runpod_world as V
from selfcorr.validation.technical import artifacts as F
from selfcorr.validation.technical import preflight as PF
from selfcorr.validation.technical import provider as P
from selfcorr.validation.technical import resources as Q
from selfcorr.validation.technical import runner as R

base, gate, refused, stopped, desk, files = T.base, T.gate, T.refused, T.stopped, T.desk, TA.world
offices = Z.base                                       # another kind of world: one campaign seen through the ledger
ACCOUNT = T.ACCOUNT


# -- A-R1: the decision about the next machine ------------------------------------------------------------------------------------------------


def gone(desk, at, *more, account=ACCOUNT, now=400, **state):
    """The Pod has ended at ``at`` and is released, as the researcher states."""
    code, text = desk.on(at=now, state={"simState": "down", **state})(
        "reconcile", "--account", account, "--report", "console", "--ended-at", V.iso(at), "--released-at", V.iso(at), *more)
    assert code == 0, text


def test_a_refused_higher_price_counts_when_the_next_machine_is_admitted(desk, gate):
    """360 s at 2,000 are 200, not 80 at the approved 800. With the 520 that the next machine can cost that is 720 of 700."""
    desk.on(at=360, state=dict(simHourly=20.0))
    refused(desk, "charges 2000 per hour, 800 were quoted")
    gone(desk, 360, simHourly=20.0)
    desk.on("podB", 1000, 1000 + 2040)
    stopped(desk, "money_minor_units: 720 used, at most 700")


DEAR = dict(simHourly=20.0)


def tried(desk, at=360, **kw):
    """One request for work on podA; whatever is decided, it was looked at."""
    desk.on(at=at, **kw).run()


# what was seen of podA before it ended at 360 s; the money of that machine and the next one, or None where the next one is admitted
HISTORIES = {
    "at the ceiling": (lambda d: tried(d, own="elsewhere"), {}, None),
    "below the ceiling": (lambda d: tried(d, state=dict(simHourly=5.0)), {}, None),
    "a quoted price below the ceiling": (lambda d: tried(d, state=dict(simHourly=5.0), quoted=dict(hourly_minor_units=500), own="elsewhere"), {}, None),
    "no price": (lambda d: tried(d, state=dict(simHourly=None)), {}, None),
    "above the quotation": (lambda d: tried(d, state=DEAR), {}, 720),
    "above the ceiling by one step": (lambda d: tried(d, state=dict(simHourly=18.1)), {}, 701),                 # 360 s at 1,810 are 181
    "another field malformed": (lambda d: tried(d, state=dict(DEAR, stopAt="soon")), {}, 720),
    "a safeguard is missing": (lambda d: tried(d, state=dict(DEAR, simRestart="ALWAYS")), {}, 720),
    "a stale answer": (lambda d: (d.on(at=360, state=DEAR), setattr(d.cloud, "lag", 31), d.run()), {}, 720),
    "on another machine": (lambda d: tried(d, state=DEAR, own="elsewhere"), {}, 720),
    "higher, then lower": (lambda d: (tried(d, 100, state=DEAR), tried(d, 360)), {}, 720),
    "lower, then higher": (lambda d: (tried(d, 100, own="elsewhere"), tried(d, 360, state=DEAR)), {}, 720),
    "higher, then silence": (lambda d: (tried(d, 100, state=DEAR), tried(d, 360, down=["pod"])), {}, 720),
    "without its beginning, later": (lambda d: (tried(d, 100, own="elsewhere"), tried(d, 360, state=dict(DEAR, startedAt=None))), {}, 720),
    "without its beginning, before": (lambda d: (tried(d, 100, state=dict(DEAR, startedAt=None)), tried(d, 360)), {}, 720),
    "an answer about another Pod": (lambda d: (tried(d, 100, own="elsewhere"), tried(d, 360, state=dict(DEAR, simId="podX"))), {}, None),
    "only in the reconciliation": (lambda d: tried(d, own="elsewhere"), DEAR, 720),
    "only in the reconciliation, without a beginning": (lambda d: tried(d, own="elsewhere"), dict(DEAR, startedAt=None), 720),
    "another quotation afterwards": (lambda d: (tried(d, 100, state=DEAR), tried(d, 360, quoted=dict(evidence="a new page", hourly_minor_units=700))), {}, 720)}


@pytest.mark.parametrize("name", HISTORIES)
def test_what_was_seen_decides_about_the_next_machine(desk, gate, name):
    """360 s cost 80 at the ceiling and 200 at 2,000; the next machine can cost 520."""
    seen, afterwards, want = HISTORIES[name]
    seen(desk)
    gone(desk, 360, **afterwards)
    desk.on("podB", 1000, 1000 + 2040)
    if want is None:
        assert desk.run()[0] == "loading"
    else:
        stopped(desk, f"money_minor_units: {want} used, at most 700")


def test_a_price_with_a_beginning_in_the_future_stays_known(desk, gate):
    """That answer names another life, which nobody can account for yet: both keep the price, and nothing more is admitted."""
    tried(desk, 100, own="elsewhere")
    tried(desk, 360, state=dict(DEAR, startedAt=V.iso(900)))
    assert desk.liabilities.observed_rate(ACCOUNT) == 2000
    gone(desk, 360)
    desk.on("podB", 1000, 1000 + 2040)
    stopped(desk, "money_minor_units")


@pytest.mark.parametrize("bill, want", [(150, 720), (200, 720), (250, 770)])
def test_the_higher_of_price_and_bill_counts_and_never_both(desk, gate, bill, want):
    tried(desk, state=DEAR)
    gone(desk, 360, "--billed-minor-units", bill, "--final")
    desk.on("podB", 1000, 1000 + 2040)
    stopped(desk, f"money_minor_units: {want} used")


@pytest.mark.parametrize("price, counted", [(7.6, 800), (7.9, 830), (8.1, 850)])
def test_a_price_without_a_beginning_has_its_storage_beside_it(offices, tmp_path, price, counted):
    """Found in the review: 790 is below the ceiling of 800 and 790 + 40 for the storage is not. A poll saw it; after a restart it still counts."""
    from selfcorr.validation.technical.monitor import observe

    o = Z.Office(offices, tmp_path, storage_minor_units_per_hour=40, hourly_minor_units=760).on(at=10, simHourly=7.6)
    with o.open() as ledger:
        ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=67)
        o.on(at=1800, simHourly=price, startedAt=None)
        ledger.monitor = o.w.provider
        ledger.consumption_problem(observe(o.w.provider))
        assert max(ledger._rate(ACCOUNT) or 0, 800) == counted
    o.on(at=1800, simHourly=7.6)
    with o.open() as ledger:
        assert max(ledger._rate(ACCOUNT) or 0, 800) == counted and Z.retained(o)["podA"] == Z.cents(1800, counted)


def test_each_life_of_a_pod_has_its_own_price(desk, gate):
    """360 s at 2,000 are 200, 720 s at 800 are 160; the other way round it would be 80 and 400. With 520 that is 880."""
    tried(desk, 360, state=DEAR)
    again = V.quote("podA", 1000).allocation_id
    desk.on("podA", 1000, at=1720, own="elsewhere").run()
    gone(desk, 1720, account=again, now=1800, startedAt=V.iso(1000))
    m = desk.liabilities
    assert (m.observed_rate(ACCOUNT), m.observed_rate(again)) == (2000, 800)
    # the first life can have run until the second one began: 1,000 s at 2,000 are 556. With 160 and 520 that is 1,236
    desk.on("podB", 2000, 2000 + 2040)
    stopped(desk, "money_minor_units: 1236 used")


def test_the_guaranteed_arrangement_keeps_the_price_too(base, tmp_path, capsys, gate):
    """360 s at 4,500 are 450; 1,320 s and the guaranteed 120 are 320. 770 of 700; at the ceiling it would be 400."""
    d = OLD.Desk(base, tmp_path, capsys)
    tried(d, 360, state=dict(simHourly=45.0))
    code, text = d.on(at=400, state={"simState": "down", "simHourly": 45.0})(
        "reconcile", "--account", ACCOUNT, "--report", "console", "--ended-at", V.iso(360), "--released-at", V.iso(360))
    assert code == 0, text
    d.on("podB", 1000, 1000 + 1320)
    code, text = d.run()
    assert code == 2 and "money_minor_units: 770 used, at most 700" in text, text


def test_a_higher_price_while_work_runs_is_kept(needs_models, desk, monkeypatch):
    """It ends the work, it is on disk when the process is gone, and 360 s of this machine are 200 cents afterwards."""
    from selfcorr.validation.technical import monitor as M

    file = desk.on().prepare()
    desk.on(at=0)
    real, seen = M.OperationGuard.during, [0]

    def during(self, *a, **k):
        seen[0] += 1
        if seen[0] == 3:
            desk.host.seconds += 5
            desk.cloud.pods["podA"]["simHourly"] = 20.0
        return real(self, *a, **k)

    monkeypatch.setattr(M.OperationGuard, "during", during)
    code, text = desk.run(file)
    assert code == 1 and "charges 2000 per hour" in text, text[-1500:]
    assert desk.liabilities.machines[ACCOUNT].observed_rate == 2000
    gone(desk, 360)                                    # the price is 800 again
    code, text = desk.on("podB", 1000)("analyze", "--out", desk.root / "a")
    pod = json.loads((desk.root / "a" / "analysis.json").read_text(encoding="utf-8"))["resources"]["expenditure"]["scopes"]["podA"]
    assert code == 1 and pod["retained_minor_units"] == 200                 # and nothing of the settled reservations beside it
    assert pod["price_per_hour"] == {ACCOUNT: {"approved_ceiling": 800, "observed": 2000, "counted": 2000}}


def test_records_before_this_correction_cost_what_they_did(desk, gate):
    old = {"scope": "podA", "started_at": V.iso(0), "bounded_until": None, "ended_at": V.iso(360), "released_at": V.iso(360), "stopped_minor_units_per_hour": 0}
    desk.on().use(ACCOUNT, 360, machine=old)
    desk.on("podB", 1000, 1000 + 2040)
    assert desk.run()[0] == "loading"


@pytest.mark.parametrize("change", [{"observed_minor_units_per_hour": -1}, {"observed_minor_units_per_hour": 1.5}, {"observed_minor_units_per_hour": True}, {"rate": 1}])
def test_a_malformed_price_is_not_written(desk, gate, change):
    old = {"scope": "podA", "started_at": V.iso(0), "bounded_until": None, "ended_at": None, "released_at": None, "stopped_minor_units_per_hour": 0}
    with pytest.raises(Exception, match="malformed"):
        desk.on().use(ACCOUNT, 360, machine={**old, **change})
    with pytest.raises(Exception, match="malformed"):
        desk.on().use("podA", price={"scope": "podA", "observed_minor_units_per_hour": change.get("observed_minor_units_per_hour", -1)})


def test_a_minimum_and_storage_beside_the_price_have_it_too(offices, tmp_path):
    """100 s and a minimum of 60 s at 2,000 + 40 for the storage: ceil(56.7) + ceil(34) = 57 + 34 cents, and 5 for the start."""
    o = Z.Office(offices, tmp_path, minimum_seconds=60, storage_minor_units_per_hour=40, startup_minor_units=5, hourly_minor_units=760).on(at=100, simHourly=20.0)
    about = Q.machine_terms(o.w.quote, o.w.resources.phase, o.w.provider.look())
    o.write(ACCOUNT, 100, fixed=o.w.quote.surcharge, machine={**about, "ended_at": V.iso(100), "released_at": V.iso(100)})
    o.on("podB", 1000)
    with o.open():
        assert Z.retained(o)["podA"] == 57 + 34 + 5


def priced(seed):
    """A random history of the oracle of TV-1-P4 with a price for some observations, and what each life then costs an hour."""
    rng, (pods, volume, records, now) = random.Random(1000 + seed), Z.invent(seed)
    known = {}
    for key, d in records:
        if "machine" in d and "seconds" in d and rng.random() < 0.7:
            rate = rng.choice([300, 800, 801, 1300, 2000, 9999])
            d["machine"] = {**d["machine"], "observed_minor_units_per_hour": rate}
            known.setdefault(key, []).append(rate)
    return pods, volume, records, now, known


@pytest.mark.parametrize("part", range(3))
def test_random_histories_with_prices_cost_what_plain_arithmetic_says(offices, tmp_path, part):
    for seed in range(100 + part * 5, 105 + part * 5):
        office = Z.Office(offices, tmp_path / str(seed)).on("elsewhere")
        pods, volume, records, now, known = priced(seed)
        for key, d in records:
            office.write(key, d.get("seconds"), d.get("bill"), d.get("fixed"), **{k: d[k] for k in ("machine", "volume") if k in d})
        want = Z.paper(pods, volume, now)
        for name, (lives, rate, released, bill) in pods.items():
            total, every = 0, [r for x in lives for r in known.get(f"{name}@{x.start}", [])]
            for i, x in enumerate(lives):
                hour = max([800, *(known.get(f"{name}@{x.start}") or every)])
                total += Z.cents(sum(Z.runs(lives, i, t) for t in range(now)), hour) + x.fixed
            idle = sum(1 for t in range(lives[0].start, now) if not any(Z.runs(lives, i, t) for i in range(len(lives))) and (released is None or t < released))
            want[name] = max(total + Z.cents(idle, rate), bill)
        office.host.seconds = now
        for _ in range(2):
            with office.open() as ledger:
                assert Z.retained(office) == want, f"history {seed}"
                assert ledger._uncovered().money_minor_units == sum(want.values()), f"history {seed}"


A0, B0 = "podA@0", "podB@4000"
# (time, records, cents of podA, of podB, of the volume): written out by hand. A second at 800 an hour costs 2/9 cent, at 2,000 it costs 5/9
STEPS = [
    ("the volume and a first look", 100, [("volume:v", dict(volume=dict(since=V.iso(0), minor_units_per_month=672, released_at=None))),
                                         (A0, dict(seconds=100, machine=Z.machine("podA", 0, rate=90)))], 23, 0, 1),                  # 22.2
    ("a higher price", 200, [(A0, dict(seconds=200, machine={**Z.machine("podA", 0, rate=90), "observed_minor_units_per_hour": 2000}))], 112, 0, 1),   # 111.1
    ("a lower price again", 300, [(A0, dict(seconds=300, machine={**Z.machine("podA", 0, rate=90), "observed_minor_units_per_hour": 800}))], 167, 0, 1),   # 166.7
    ("a bill below the cost", 360, [(A0, dict(seconds=360, bill=150))], 200, 0, 1),
    ("it has ended and its disk stays", 3960, [(A0, dict(machine=Z.machine("podA", 0, ended=360, rate=90)))], 200 + 90, 0, 2),             # an hour at 90
    ("released, and a bill above the cost", 3960, [(A0, dict(bill=300, machine=Z.machine("podA", 0, ended=360, released=3960, rate=90)))], 300, 0, 2),
    ("another machine", 4360, [(B0, dict(seconds=360, fixed=7, machine=Z.machine("podB", 4000)))], 300, 80 + 7, 2),
    ("nobody looks for an hour", 7960, [], 300, 880 + 7, 3),                                                                             # 3,960 s
    ("its end becomes known", 8000, [(B0, dict(machine=Z.machine("podB", 4000, ended=4500, released=4500)))], 300, 112 + 7, 3),               # 111.1
    ("a lower bill afterwards", 9000, [(A0, dict(bill=250))], 300, 119, 3)]


def test_the_ledger_agrees_after_every_step(offices, tmp_path):
    """Costs, bills, a stopped disk and a shared volume of one history; every step is read by a ledger that was opened anew."""
    o = Z.Office(offices, tmp_path).on("elsewhere")
    for name, at, records, a, b, volume in STEPS:
        o.host.seconds = at
        for key, d in records:
            o.write(key, d.get("seconds"), d.get("bill"), d.get("fixed"), **{k: d[k] for k in ("machine", "volume") if k in d})
        with o.open() as ledger:
            got = Z.retained(o)
            assert (got.get("podA", 0), got.get("podB", 0), got["volume:v"]) == (a, b, volume), name
            assert ledger._uncovered().money_minor_units == a + b + volume, name


def test_a_launch_under_the_earlier_accounting_can_be_finished_and_not_continued(offices, tmp_path, monkeypatch):
    from selfcorr.validation.technical import campaign_ledger as L

    named = {"provider_accounting_sha256": Q.EARLIER_ACCOUNTING.sha256, "automatic_retries": "disabled"}
    o = Z.Office(offices, tmp_path, policies=named).on(at=10)
    with monkeypatch.context() as before:              # as the version before this correction began it
        before.setattr(L, "accounting_of", Q.earlier_accounting)
        o.open().reserve_overhead("session", gpu_seconds=300, money_minor_units=67)
        o.ledger.close()
    with pytest.raises(Exception, match="approved accounting of a rented machine"):
        o.open()
    _, authority = o.w.signed("main", [Z.CASE], policies=named, accounting_only=True)
    with L.CampaignLedger(authority, o.w.configuration, o.w.work, monitor=o.w.provider, policy=o.w.resources, quote=o.w.quote).open() as ledger:
        assert ledger.expenditure()["scopes"]["podA"]["retained_minor_units"] >= 67


# -- A-R2: the last look before the weights ----------------------------------------------------------------------------------------------------


class Weights(Exception):
    """The function that reads the weights was reached."""


@pytest.fixture
def slow(monkeypatch, needs_models):
    """``slow(what)``: ``what`` happens while the files of the model are verified for the loading, after every earlier look."""
    import transformers

    state = {"loading": False, "what": None, "verified": 0, "reached": False}
    load, inspect = R.TechnicalRunner._load, PF.inspect_model_files

    def loading(self, *a, **k):
        state["loading"] = True
        return load(self, *a, **k)

    def inspected(*a, **k):
        out = inspect(*a, **k)
        if state["loading"] and state["what"] is not None:
            state["verified"] += 1
            state["what"]()
        return out

    def weights(*a, **k):
        state["reached"] = True
        raise Weights

    monkeypatch.setattr(R.TechnicalRunner, "_load", loading)
    monkeypatch.setattr(PF, "inspect_model_files", inspected)
    monkeypatch.setattr(transformers.LlamaForCausalLM, "from_pretrained", weights)

    def begin(what):
        state["what"] = what
        return state

    return begin


def withdraw(desk):
    launch, = desk.launches
    A.withdraw(A.load_workspace(desk.w.workspace), "plans", launch.stem, "a test")


def owner_stop(desk):
    root, = desk.w.workspace.rglob("campaign-*")
    (root / "owner-stop").write_text("")


CHANGES = {
    "shutdown removed": (lambda d: d.cloud.pods["podA"].update(stopAt=None), "no shutdown is scheduled"),
    "shutdown moved too late": (lambda d: d.cloud.pods["podA"].update(stopAt=V.iso(2401)), "2701"),
    "shutdown too near": (lambda d: d.cloud.pods["podA"].update(stopAt=V.iso(130)), "s until the external shutdown"),
    "session used up": (lambda d: setattr(d.host, "seconds", d.host.seconds + 301), "are used up"),
    "allocation replaced": (lambda d: d.cloud.pods["podA"].update(startedAt=V.iso(5)), "the allocation is now"),
    "price increased": (lambda d: d.cloud.pods["podA"].update(simHourly=20.0), "charges 2000 per hour"),
    "provider silent": (lambda d: d.cloud.down.add("pod"), "could not be asked"),
    "shutdown no longer safe": (lambda d: d.cloud.pods["podA"].update(simLocked=True), "is locked"),
    "device memory gone": (lambda d: setattr(d.host, "device", 1), "memory"),
    "owner stop": (owner_stop, "the owner stopped the campaign"),
    "withdrawn": (withdraw, "the approval was revoked")}


@pytest.mark.parametrize("name", CHANGES)
def test_a_change_during_the_verification_refuses_the_loading(desk, slow, name):
    file = desk.on().prepare()
    desk.on(at=10)
    change, said = CHANGES[name]
    state = slow(lambda: change(desk))
    code, text = desk.run(file)
    assert state["verified"] == 1 and not state["reached"] and code == 2 and "no model is loaded" in text and said in text, text
    if name == "price increased":
        assert desk.liabilities.machines[ACCOUNT].observed_rate == 2000
    if name == "session used up":                      # what was used before the refusal stays used
        desk.on(at=320)("analyze", "--out", desk.root / "a")
        pod = json.loads((desk.root / "a" / "analysis.json").read_text(encoding="utf-8"))["resources"]["expenditure"]["scopes"]["podA"]
        assert pod["calculated_minor_units"] >= 70     # 311 s


def test_the_time_of_the_last_look_counts(desk, slow):
    """200 s of verification leave 100; the answer of the provider takes 101."""
    file = desk.on().prepare()
    desk.on(at=10)

    def answer(kind):
        desk.host.seconds += 101

    def verified():
        desk.host.seconds += 200
        desk.cloud.on_get = answer

    state = slow(verified)
    code, text = desk.run(file)
    assert state["verified"] == 1 and not state["reached"] and code == 2 and "are used up" in text, text


def test_a_quotation_that_ends_during_the_verification_refuses(desk, slow):
    quoted = dict(valid_until=V.iso(311))
    file = desk.on(quoted=quoted).prepare()
    desk.on(at=10, quoted=quoted)
    state = slow(lambda: setattr(desk.host, "seconds", 311.5))
    code, text = desk.run(file)
    assert state["verified"] == 1 and not state["reached"] and code == 2 and "no model is loaded" in text, text


def test_an_unchanged_machine_reaches_the_weights_after_one_more_look(desk, slow):
    file = desk.on().prepare()
    desk.on(at=10)
    asked = []
    state = slow(lambda: (asked.append(len(desk.cloud.asked)), setattr(desk.host, "seconds", desk.host.seconds + 60)))
    try:
        desk.run(file)
    except Weights:
        pass
    assert state["reached"] and state["verified"] == 1 and desk.cloud.asked[asked[0]:][:1] == ["pod"]


def test_only_the_runner_of_this_execution_supervises_a_loading(base, tmp_path):
    w = base.fresh(tmp_path)
    document, authority = w.signed("guard", [Z.CASE])
    observed = w.observe(authority)

    class Yes:
        policy, before_weights = object(), staticmethod(lambda: None)

    Yes.authority = authority
    for bad in (Yes(), object(), R.TechnicalRunner.__new__(R.TechnicalRunner)):
        if isinstance(bad, R.TechnicalRunner):
            bad.authority = object()
        with pytest.raises(SafetyGateError, match="without the supervision"):
            PF.load_verified_model(authority, document, observed, w.model_dir, w.architecture, supervisor=bad)
    real = type("Real", (), {"synthetic": False})()
    with pytest.raises(SafetyGateError, match="only by the runner"):
        PF._supervised(real, None)
    bad = R.TechnicalRunner.__new__(R.TechnicalRunner)
    bad.authority, bad.policy = real, None
    with pytest.raises(SafetyGateError, match="without the supervision"):
        PF._supervised(real, bad)
    for name in ("before_weights", "_before_loading"):     # another method on the object, also inside the look (found in the review)
        bad = R.TechnicalRunner.__new__(R.TechnicalRunner)
        bad.authority, bad.policy = real, object()
        PF._supervised(real, bad)
        setattr(bad, name, lambda **k: None)
        with pytest.raises(SafetyGateError, match="without the supervision"):
            PF._supervised(real, bad)


# -- A-A1: whose facts an inspection reports ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("ids, state", [
    ({"id": "podA"}, "matches"), ({"podId": "podA"}, "matches"), ({"id": "podA", "podId": "podA"}, "matches"), ({}, "unverified"), ({"id": None}, "unverified"),
    ({"id": 7}, "unverified"), ({"id": {"x": "podA"}}, "unverified"), ({"id": "podA", "podId": 7}, "unverified"), ({"name": "podA"}, "unverified"),
    ({"id": "podB"}, None), ({"id": "podA", "podId": "podB"}, None), ({"podId": "PODA"}, None), ({"id": ""}, None)])
def test_an_inspection_attributes_nothing_to_a_pod_that_the_answer_does_not_name(monkeypatch, tmp_path, capsys, ids, state):
    tv, now, asked = C.command(None).__globals__, datetime.now(timezone.utc), []

    class Once:
        def get(self, url):
            asked.append(url)
            return P.Answer(P.parse(json.dumps({**ids, "startedAt": now.isoformat(), "cost": 3.5, "restarts": {"policy": "NEVER"}, "ssh": "sim-hidden"}).encode()), now)

    monkeypatch.setitem(tv, "_transport", lambda mapping: Once())
    code = tv["main"](["inspect-provider", "--pod", "podA", "--out", str(tmp_path / "o")])
    got = capsys.readouterr()
    assert len(asked) == 1 and "sim-hidden" not in got.out + got.err and "podB" not in got.out + got.err
    if state is None:
        assert code == 2 and "not about the Pod" in got.err and not (tmp_path / "o").exists()
        return
    r = json.loads((tmp_path / "o" / "provider.json").read_text(encoding="utf-8"))
    assert r["identity"]["state"] == state and r["permits"] == [] and P.load_binding() is None
    if state == "matches":
        assert code == 0 and r["pod"] == "podA" and r["understood"]["hourly_minor_units"] == 350 and r["fields"]["never_restarts"]["as_required"] is True
    else:
        assert code == 1 and r["pod"] is None and r["understood"] == {} and "UNVERIFIED" in got.err
        assert all(f.get("as_required") is None for f in r["fields"].values()) and r["fields"]["hourly_cost"]["state"] == "present"


# -- A-A2: linked directories ------------------------------------------------------------------------------------------------------------------------


def link(kind, at, to):
    if kind == "junction":
        if sys.platform != "win32":
            pytest.skip("junctions exist on Windows only")
        subprocess.run(["cmd", "/c", "mklink", "/J", str(at), str(to)], check=True, capture_output=True)
    else:
        try:
            os.symlink(to, at, target_is_directory=True)
        except OSError:
            pytest.skip("this account may not create symbolic links")


@pytest.mark.parametrize("kind", ["junction", "symlink"])
@pytest.mark.parametrize("place", ["model", "tokenizer"])
def test_a_linked_directory_is_refused_before_its_link_disappears(files, tmp_path, monkeypatch, capsys, kind, place):
    from selfcorr.validation.technical import workflow as WF

    m = TA.manifest(files)
    dirs = {"model": files.model_dir, "tokenizer": files.tokenizer_dir}
    assert F.verify_files(m, files.model_config, dirs["model"], dirs["tokenizer"], files.manifest.prompt_template)["verified"]
    link(kind, tmp_path / "there", dirs[place])
    dirs[place] = tmp_path / "there"
    r = F.verify_files(m, files.model_config, dirs["model"], dirs["tokenizer"], files.manifest.prompt_template)
    assert not r["verified"] and any(p.startswith(place) and "is a link" in p for p in r["problems"]), r["problems"]
    for d in (dirs[place], dirs[place] / "x" / ".."):
        with pytest.raises(SafetyGateError):
            PF.take_inventory(d)
    seen, tv = {}, runpy.run_path(str(C.COMMAND))       # the command passes the link on as it was named, also for a relative path
    monkeypatch.setattr(WF, "tv1_inputs", lambda **kw: seen.update(kw) or (_ for _ in ()).throw(SafetyGateError("enough")))
    monkeypatch.chdir(tmp_path)
    assert tv["main"](["prepare", "--out", str(tmp_path / "o"), "--phase", "TV-1", f"--{place}-dir", "there"]) == 2
    assert seen[f"{place}_dir"] == tmp_path / "there" and PF.is_link(seen[f"{place}_dir"])


def test_a_mounted_volume_is_no_link(tmp_path, monkeypatch):
    (tmp_path / "f").write_text("x")
    monkeypatch.setattr(os.path, "isjunction", lambda p: str(p) == str(tmp_path), raising=False)        # Windows marks both in this way
    with pytest.raises(SafetyGateError, match="is a link"):
        PF.take_inventory(tmp_path)
    monkeypatch.setattr(os.path, "ismount", lambda p: str(p) == str(tmp_path))
    assert len(PF.take_inventory(tmp_path).files) == 1


# -- A-A3: what the verification measured ----------------------------------------------------------------------------------------------------------------


def test_the_reading_is_measured_in_the_one_pass(tmp_path):
    for name, n in (("a", 3_000_000), ("b", 1_000_000)):
        (tmp_path / name).write_bytes(b"x" * n)
    ticks = iter([10.0, 11.5, 20.0, 20.5])             # 1.5 s and 0.5 s
    meter = PF.ReadMeter(lambda: next(ticks))
    PF.take_inventory(tmp_path, meter)
    r = F.reading(meter)
    assert (r["files"], r["bytes"], r["seconds"], r["megabytes_per_second"]) == (2, 4_000_000, 2.0, 2.0) and next(ticks, None) is None
    assert "network" in r["does_not_show"] and "in memory" in r["does_not_show"]
    nothing = F.reading(PF.ReadMeter())
    assert nothing["bytes"] == 0 and nothing["seconds"] is None and nothing["megabytes_per_second"] is None
    still = PF.ReadMeter(lambda: 5.0)
    PF.take_inventory(tmp_path, still)
    assert F.reading(still)["megabytes_per_second"] is None      # a clock that did not move gives no speed


def test_the_command_reports_the_reading_of_the_model_only(files, monkeypatch, capsys):
    seen, real = [], PF.take_inventory
    monkeypatch.setattr(PF, "take_inventory", lambda root, *a: seen.append(root) or real(root, *a))
    m = TA.manifest(files)
    seen.clear()
    r = F.verify_files(m, files.model_config, files.model_dir, files.tokenizer_dir, files.manifest.prompt_template)
    size = sum(p.stat().st_size for p in files.model_dir.rglob("*") if p.is_file())
    assert r["document"] == "tv-model-verification/2" and r["reading"]["bytes"] == size and r["reading"]["seconds"] > 0
    assert seen.count(files.model_dir) == 1            # no additional pass
    tv = C.command(None).__globals__
    monkeypatch.setattr(F, "verify_files", lambda *a: r)
    tv["main"](["verify-model"])
    out = capsys.readouterr().out
    assert f"{size} bytes in" in out and "MB/s" in out and "does not show the bandwidth" in out
