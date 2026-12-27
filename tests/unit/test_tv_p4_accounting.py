"""TV-1-P4: what rented machines, their disks and a volume cost, against an oracle that shares no code with the accounting; retries,
reconciliation and interruptions. OFFLINE / SYNTHETIC.

The oracle walks through the time second by second and asks for each one whether a machine could have been running or a disk existed. It
knows the history that a test invented, not the records."""

from __future__ import annotations

import json
import random
from datetime import timedelta

import pytest

from selfcorr.authorization import researcher as A
from selfcorr.authorization.liabilities import Liabilities
from selfcorr.authorization.trust import TrustRefused
from selfcorr.errors import SchemaError
from selfcorr.storage.ids import content_digest
from selfcorr.testing import tv_execution_world as W
from selfcorr.testing import tv_runpod_world as V
from selfcorr.testing.tv_researcher_world import ResearcherCampaign
from selfcorr.validation.technical import monitor as M
from selfcorr.validation.technical import provider as P
from selfcorr.validation.technical import resources as Q
from selfcorr.validation.technical.budget import Amounts
from selfcorr.validation.technical.campaign_ledger import CampaignLedger, CampaignRefused, UnitRequest

CASE = "natural-tv1-ari-1"
RENTED = {"provider_accounting_sha256": Q.PROVIDER_ACCOUNTING.sha256, "automatic_retries": "disabled"}


@pytest.fixture(scope="module")
def base(needs_models, tmp_path_factory):
    return ResearcherCampaign(tmp_path_factory.mktemp("p4a"), dtype="float32")


class Notices(P.RunpodMonitor):
    """The adapter with a source of notices, which the real one lacks."""

    def events(self):
        return self.host.notices


class Office:
    """One campaign on simulated Pods, seen through the ledger."""

    def __init__(self, base, root, name="main", policies=RENTED, **quoted):
        self.w, self.policies, self.quoted, self.name = base.fresh(root), policies, quoted, name
        w = self.w
        w.limits = w.limits.model_copy(update={"money_minor_units_per_hour": 800})
        w.resources = W.mini_resources(w, administrative=16 << 20)
        self.host, self.cloud = w.provider, V.SimulatedRunpod(lambda: w.provider.now())
        self.root = root

    def on(self, pod="podA", start=0, stop=None, at=None, bill=None, name=None, policies=None, monitor=Notices, **state):
        self.host.seconds = start if at is None else at
        self.cloud.pod(pod, start, start + V.LATEST_STOP if stop is None else stop, bill=bill, **state)      # D4: not a day away
        self.w.provider = monitor(self.root, V.BINDING, pod, self.cloud, host=self.host, device_free=lambda: self.host.device, own_pod=lambda: pod)
        self.w.quote = V.quote(pod, start, **self.quoted)
        self.document, authority = self.w.signed(name or self.name, [CASE], policies=self.policies if policies is None else policies)
        self.authority = authority
        return self

    def open(self, **kw):
        self.ledger = CampaignLedger(self.authority, self.w.configuration, self.w.work, monitor=self.w.provider, policy=self.w.resources, quote=self.w.quote)
        self.ledger.open(**kw)
        return self.ledger

    @property
    def workspace(self):
        return self.w.root / "researcher"

    def write(self, name, seconds=None, bill=None, fixed=None, **more):
        return A.record_consumption(self.workspace, plan_sha256=self.w.configuration.plan_sha256, allocation_id=name, at=self.host.now(), figures={
            "allocated_seconds": seconds, "billed_minor_units": bill, "fixed_minor_units": fixed}, **more)

    def admit(self):
        unit = self.w.assignments(self.document).natural(CASE)[0].unit
        return unit, self.ledger.admit([UnitRequest(unit, Amounts(generated_tokens=32, storage_bytes=1 << 20, gpu_seconds=60, external_calls=0,
                                                                  money_minor_units=14), metadata=100_000)], execution_plan_sha256=self.document.binding_sha256)


def machine(pod, start, until=None, ended=None, released=None, rate=0):
    return {"scope": pod, "started_at": V.iso(start), "bounded_until": V.iso(until), "ended_at": V.iso(ended), "released_at": V.iso(released),
            "stopped_minor_units_per_hour": rate}


# -- the oracle ---------------------------------------------------------------------------------------------------------------------------


def cents(seconds, rate):
    whole, rest = divmod(seconds * rate, 3600)
    return whole + (rest > 0)


class Life:
    def __init__(self, start, observed, bound, ended, fixed):
        self.start, self.observed, self.bound, self.ended, self.fixed = start, observed, bound, ended, fixed


def runs(lives, i, t):
    """Whether life ``i`` can have run during the second that begins at ``t``."""
    x = lives[i]
    if t < x.start:
        return False
    if t < x.start + x.observed:
        return True
    return not (any(t >= y.start for y in lives[i + 1:]) or (x.bound is not None and t >= x.bound) or (x.ended is not None and t >= x.ended))


def paper(pods, volume, now):
    """scope -> cents, from the invented history alone."""
    out = {}
    for name, (lives, rate, released, bill) in pods.items():
        total = sum(cents(sum(runs(lives, i, t) for t in range(now)), 800) + x.fixed for i, x in enumerate(lives))
        idle = sum(1 for t in range(lives[0].start, now) if not any(runs(lives, i, t) for i in range(len(lives))) and (released is None or t < released))
        out[name] = max(total + cents(idle, rate), bill)
    since, month, gone, bill = volume
    hours = len({(t - since) // 3600 for t in range(since, min(now, gone if gone is not None else now))})
    whole, rest = divmod(hours * 3600 * month, 28 * 24 * 3600)
    out["volume:v"] = max(whole + (rest > 0), bill)
    return out


def invent(seed):
    """A random history, the records it leaves in the order of their time, and its end."""
    rng, now, pods, records = random.Random(seed), 5001 + seed, {}, []
    for n in range(rng.randrange(1, 4)):
        name, lives, rate = f"pod{n}", [], rng.choice([0, 0, 90, 3600])
        t = rng.randrange(0, 3000)
        for k in range(rng.randrange(1, 4)):
            observed, fixed = rng.randrange(0, 900), rng.choice([0, 7])
            bound = rng.choice([None, t + observed + rng.randrange(1, 900)])
            ended = rng.choice([None, t + observed + rng.randrange(0, 700)])
            lives.append(Life(t, observed, bound, ended, fixed))
            key = f"{name}@{t}"
            records.append((t + observed, key, dict(seconds=observed, fixed=fixed, machine=machine(name, t, bound, rate=rate))))
            if rng.random() < 0.3:                     # the same again and an older look change nothing
                records.append((t + observed, key, dict(seconds=observed // 2, machine=machine(name, t, bound, rate=rate))))
            if ended is not None:
                records.append((t + observed + 700, key, dict(machine=machine(name, t, bound, ended, rate=rate))))
            t += observed + 700 + rng.randrange(0, 900)
        bill, released = rng.choice([0, 0, rng.randrange(0, 1500)]), rng.choice([None, t])
        last = f"{name}@{lives[-1].start}"
        x = lives[-1]
        if bill:
            records.append((t, f"{name}@{rng.choice(lives).start}", dict(bill=bill)))
        if released is not None:
            records.append((t, last, dict(machine=machine(name, x.start, x.bound, x.ended, released, rate))))
            x.ended = released if x.ended is None else min(x.ended, released)
        pods[name] = (lives, rate, released, bill)
        now = max(now, t + rng.randrange(1, 4000))
    since, month, gone, bill = rng.randrange(0, 5000), rng.choice([0, 672, 100_000]), rng.choice([None, 6000]), rng.choice([0, 40])
    records += [(since, "volume:v", dict(volume=dict(since=V.iso(since), minor_units_per_month=month, released_at=None)))] * 2
    records.append((now, "volume:v", dict(bill=bill or None, volume=dict(since=V.iso(since), minor_units_per_month=month, released_at=V.iso(gone)))))
    return pods, (since, month, gone, bill), [r[1:] for r in sorted(records, key=lambda r: r[0])], now


def retained(office):
    scopes = office.ledger.expenditure()["scopes"]
    return {k: x["retained_minor_units"] for k, x in scopes.items()}


@pytest.mark.parametrize("part", range(4))
def test_random_histories_cost_what_the_oracle_says(base, tmp_path, part):
    for seed in range(part * 6, part * 6 + 6):
        office = Office(base, tmp_path / str(seed)).on("elsewhere")
        pods, volume, records, now = invent(seed)
        for key, d in records:
            office.write(key, d.get("seconds"), d.get("bill"), d.get("fixed"), **{k: d[k] for k in ("machine", "volume") if k in d})
        office.host.seconds = now
        want = paper(pods, volume, now)
        for _ in range(2):                             # the second time is a restart
            with office.open() as ledger:
                assert retained(office) == want, f"history {seed}"
                assert ledger._uncovered().money_minor_units == sum(want.values()), f"history {seed}"


# -- hand-written amounts --------------------------------------------------------------------------------------------------------------------


def test_one_bill_covers_two_lives_and_nothing_is_added(base, tmp_path):
    o = Office(base, tmp_path).on("elsewhere")
    o.write("p@0", 450, fixed=0, machine=machine("p", 0, ended=450))                                     # 100 cents
    o.write("p@900", 900, fixed=0, machine=machine("p", 900, ended=1800))                                # 200 cents
    o.host.seconds = 5000
    for bill, want in ((None, 300), (250, 300), (330, 330), (310, 330)):
        if bill:
            o.write("p@900", bill=bill)
        with o.open():
            assert retained(o) == {"p": want}
    o.write("q@4000", 90, fixed=0, machine=machine("q", 4000, ended=4090))                               # another machine is added: 20 cents
    with o.open():
        assert sum(retained(o).values()) == 350


def test_the_current_machine_uses_its_own_clock_and_its_own_quotation(base, tmp_path):
    """450 s: 100 cents, and 5 fixed ones of the quotation. The scheduled shutdown bounds it only when nobody looks any more."""
    o = Office(base, tmp_path, startup_minor_units=5, volume=dict(minor_units_per_month=0)).on(at=450)
    with o.open() as ledger:
        ledger._note(M.observe(o.w.provider))
        assert ledger._uncovered().money_minor_units == 105 and ledger._uncovered().gpu_seconds == 450
        o.cloud.bill("podA", 180)
        o.host.seconds = 520                           # a bill is asked for once a minute
        ledger._note(M.observe(o.w.provider))
        assert ledger._uncovered().money_minor_units == 180
        o.cloud.pods["podA"]["stopAt"] = None          # removed while it runs: written down at once
        ledger._note(M.observe(o.w.provider))
    last = json.loads(sorted((o.workspace / "consumption").glob("*.json"))[-1].read_text(encoding="utf-8"))
    assert last["machine"]["bounded_until"] is None


def test_a_session_without_a_bill_is_charged_by_its_price(base, tmp_path):
    o = Office(base, tmp_path).on(at=0)
    ledger = o.open()
    key = ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=67)
    o.host.seconds = 90
    ledger.settle_overhead(key, gpu_seconds=90, money_minor_units=20, evidence="test")
    assert ledger.allocation_charges("podA@20261202T000000.000000Z").gpu_seconds == 90
    assert ledger.allocation_charges("podA@20261202T000000.000000Z").money_minor_units == 67             # no bill: the reservation is kept
    o.host.seconds = 450
    assert ledger.charge_allocation("later").money_minor_units == 33                                     # 450 s are 100
    x = ledger.expenditure()["scopes"]["podA"]
    assert (x["observed_minor_units"], x["retained_minor_units"], x["reconciliation"]) == (None, 100, "outstanding")
    ledger.close()


@pytest.mark.parametrize("record", [
    dict(machine={**machine("p", 0), "started_at": None}), dict(machine={**machine("p", 0), "started_at": "2026-12-02T00:00:00"}),
    dict(machine={**machine("p", 0), "more": 1}), dict(machine=machine("p", 5)), dict(volume=dict(since=V.iso(0), minor_units_per_month=1, released_at=None))])
def test_a_record_that_says_nothing_usable_is_not_written(base, tmp_path, record):
    o = Office(base, tmp_path).on("elsewhere")
    o.write("p@0", 1, machine=machine("p", 0))
    with pytest.raises(SchemaError):
        o.write("p@0", 2, **record)
    path = sorted((o.workspace / "consumption").glob("*.json"))[-1]
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, "machine": {}}), encoding="utf-8")
    with pytest.raises(TrustRefused, match="cumulative use cannot be established"):
        o.open()


def test_evidence_of_an_end_never_beats_what_was_seen():
    d = dict(allocation_id="p@0", allocated_seconds=100, billed_minor_units=None, fixed_minor_units=None, machine=machine("p", 0))
    later = V.DAY + timedelta(seconds=10_000)
    said = {**d, "allocated_seconds": None, "machine": machine("p", 0, ended=50)}
    assert Liabilities([d, said]).seconds("p@0", later) == 10_000         # it was seen running after its "end"
    assert Liabilities([d, {**said, "machine": machine("p", 0, ended=100)}]).seconds("p@0", later) == 100


def looks(*records):
    base = dict(allocated_seconds=None, billed_minor_units=None, fixed_minor_units=None)
    return Liabilities([{**base, **r} for r in records])


def test_a_release_is_refuted_by_a_later_life_or_look():
    """Released at 200 s, and running again at 1,000 s: the disk goes on. 100 an hour from 100 s to 1,000 s and from 2,000 s to 5,600 s: 125."""
    one = dict(allocation_id="p@0", machine=machine("p", 0, 100, ended=100, released=200, rate=100))
    two = dict(allocation_id="p@1000", machine=machine("p", 1000, 2000, rate=100))
    x = looks(one, two)
    assert x.storage(V.DAY + timedelta(seconds=5600))["p#stopped"] == ("p", 125) and "the release of its disk" in x.outstanding("p")
    assert looks(one).storage(V.DAY + timedelta(seconds=5600))["p#stopped"] == ("p", 3)                  # without the later life it holds
    v = dict(since=V.iso(0), minor_units_per_month=672, released_at=None)
    gone, back = ({"allocation_id": "volume:v", "volume": {**v, "released_at": t}} for t in (V.iso(3600), None))
    later = V.DAY + timedelta(hours=10)
    assert looks(gone).storage(later)["volume:v"][1] == 1 and looks(gone, back).storage(later)["volume:v"][1] == 10


def test_what_was_final_is_not_final_for_another_life():
    one = dict(allocation_id="p@0", billed_minor_units=50, final_reference="invoice", machine=machine("p", 0, ended=100, released=100))
    assert looks(one).outstanding("p") == []
    two = dict(allocation_id="p@1000", machine=machine("p", 1000, ended=2000, released=2000))
    assert looks(one, two).outstanding("p") == ["a bill", "the confirmation that the bill is final"]


def test_an_unknown_price_of_a_stopped_disk_blocks(base, tmp_path):
    o = Office(base, tmp_path).on(start=1000)
    o.write("old@0", 10, machine=machine("old", 0, ended=100, rate=None))
    ledger = o.open()
    with pytest.raises(CampaignRefused, match="disk of the stopped old costs is unknown"):
        ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=67)
    ledger.close()
    o.write("old@0", machine=machine("old", 0, ended=100, rate=4))
    with o.open() as ledger:
        ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=67)
        assert retained(o)["old"] == 24                # 100 s are 23, the disk since then is 1


# -- governance: P2 R1 to R4, managed and simple modes ----------------------------------------------------------------------------------------


def test_the_amended_accounting_needs_all_its_parts(base, tmp_path):
    o = Office(base, tmp_path)
    for policies in ({}, {"automatic_retries": "disabled"}, {**RENTED, "provider_accounting_sha256": "0" * 64}, {**RENTED, "automatic_retries": "enabled"}):
        with pytest.raises(Exception, match="approved accounting of a rented machine"):
            o.on(policies=policies, name=f"x{len(policies)}{content_digest(policies)[:4]}").open()
    o.on(name="simple")
    o.w.quote = W.QUOTE.model_copy(update={"hourly_minor_units": 800})
    with pytest.raises(Exception, match="complete quotation"):
        o.open()


def test_only_a_researcher_uses_the_calculated_price(base, tmp_path):
    managed = W.SyntheticCampaign.fresh(base, tmp_path)
    managed.resources = W.mini_resources(managed)
    _, authority = W.SyntheticCampaign.signed(managed, "managed", [CASE], policies=RENTED)
    with pytest.raises(Exception, match="only a researcher-controlled launch"):
        CampaignLedger(authority, managed.configuration, managed.work, monitor=managed.provider, policy=managed.resources, quote=V.quote())


def interrupted(o, *, notice):
    """An operation whose process ended, seen by the next one."""
    ledger = o.open()
    ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=67)
    unit, op = o.admit()
    o.host.seconds += 20
    if notice:
        o.host.machine, o.host.running = "podA@20261202T000000.000000Z", M.session_name(o.authority.approval.plan.execution_id, ledger.session)
        o.host.report()
    else:
        o.host.notices = None                          # nobody tells anything, which is not "nothing happened"
    ledger._session = None
    ledger = o.open(take_over="the process ended")
    return ledger, unit, ledger.recover(op)[0]


def test_silence_about_an_interruption_makes_no_retry(base, tmp_path):
    ledger, unit, attempt = interrupted(Office(base, tmp_path).on(), notice=False)
    assert attempt.state == "failed" and attempt.failure == "runtime_exception" and ledger.next_step(unit) == "refused: needs an owner decision"
    ledger.close()


def test_even_a_proven_interruption_is_not_repeated_automatically(base, tmp_path):
    o = Office(base, tmp_path).on()
    ledger, unit, attempt = interrupted(o, notice=True)
    assert attempt.failure == "process_interrupted"    # an accepted reason, which the managed mode would repeat once
    assert ledger.next_step(unit) == "refused: needs an owner decision"
    ledger.reserve_overhead("again", gpu_seconds=300, money_minor_units=67)
    with pytest.raises(CampaignRefused, match="automatic retries are disabled"):
        o.admit()
    ledger.close()


# -- observations while work runs --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("change, said", [
    (dict(simLocked=True), "locked"), (dict(stopAt=None), "no shutdown"), (dict(simRestart="ALWAYS"), "started again"), (dict(simState="down"), "not running"),
    (dict(startedAt=V.iso(3)), "allocation"), (dict(simHourly=9), "charges 900"), ("silent", "could not be asked"), ("raw", "malformed"), ("bill", "invalid")])
def test_a_change_stops_the_work_at_the_next_poll(base, tmp_path, change, said):
    o = Office(base, tmp_path).on(at=10, bill=1)
    ledger = o.open()
    ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=67)
    guard = M.OperationGuard(o.w.provider, M.OperationBound(200, 1, 1, 1), ledger.stop_reason, consumed=ledger.consumption_problem, terms=ledger.terms)
    guard.before()
    o.host.seconds += 5
    guard.during(1)                                    # a poll that finds nothing
    if change == "silent":
        o.cloud.down = {"pod"}
    elif change == "raw":
        o.cloud.raw["pod"] = b"[1, NaN]"
    elif change == "bill":
        o.cloud.rows["podA"][0]["simAmount"] = -1
    else:
        o.cloud.pods["podA"].update(change)
    o.host.seconds += 70
    for _ in range(2):                                 # and it stays stopped
        with pytest.raises(M.ExecutionStopped, match=said):
            guard.during(1)
    ledger.close()
