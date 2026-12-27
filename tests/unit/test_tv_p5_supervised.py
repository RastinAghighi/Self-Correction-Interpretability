"""TV-1-P5: one supervised H200 allocation through the commands of the researcher. OFFLINE / SYNTHETIC: random-weight model, simulated answers of
a provider with invented field names. The adapter, the ledger, the workflow and the command are the production code.

800 cents an hour, rounded up: 120 s are 27, 300 s are 67, 2,400 s are 534 and 2,700 s are 600. TV-1 has 2,700 s and 700 cents, shared
infrastructure 1,000 cents of its own. Expected amounts are written out by hand."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import test_tv_p4_workflow as T
from selfcorr.authorization.liabilities import Liabilities
from selfcorr.authorization.researcher import load_workspace, record_consumption
from selfcorr.errors import SafetyGateError
from selfcorr.testing import tv_researcher_command as C
from selfcorr.testing import tv_runpod_world as V
from selfcorr.validation.technical import monitor as M
from selfcorr.validation.technical import provider as P
from selfcorr.validation.technical import resources as Q
from selfcorr.validation.technical import runner as R
from selfcorr.validation.technical import workflow as WF

base, gate, refused = T.base, T.gate, T.refused
ROOT = Path(__file__).resolve().parents[2]
ACCOUNT = V.quote("podA").allocation_id


class Desk(T.Desk):
    """The desk of TV-1-P4 under the supervised arrangement."""

    def on(self, pod="podA", start=0, stop=None, primary=None, shared=1000, **kw):
        self.w = C.world(self.root, base=self.base, supervised=True, primary=primary, shared=shared)
        self.cloud, self.host = V.supervise(self.w, pod, start, stop, **kw), self.w.w.provider
        return self

    def use(self, name, seconds=None, bill=None, at=0, **more):
        """What an earlier machine is known to have cost."""
        record_consumption(self.w.workspace, plan_sha256=self.w.inputs.configuration.plan_sha256, allocation_id=name, at=V.DAY + timedelta(seconds=at), figures={
            "allocated_seconds": seconds, "billed_minor_units": bill, "fixed_minor_units": None}, **more)
        return self

    @property
    def liabilities(self):
        return Liabilities(load_workspace(self.w.workspace).consumption(self.w.inputs.configuration.plan_sha256))


def told(text):
    """The first JSON object of an output."""
    return json.JSONDecoder().raw_decode(text[text.index("{"):])[0]


def stopped(desk, *said):
    """Refused before a model is loaded, by the workflow or by the ledger, which knows what earlier machines used."""
    code, text = desk.run()
    assert code == 2 and "is loaded" not in text.replace("no model is loaded", "") and all(x in text for x in said), text
    return text


@pytest.fixture
def desk(base, tmp_path, capsys):
    return Desk(base, tmp_path, capsys)


# -- A: the complete way, each step in a process of its own ----------------------------------------------------------------------------------


def test_prepare_run_analyze_and_reconcile_in_processes_of_their_own(needs_models, tmp_path):
    root, env = tmp_path / "x", {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    volume = {"minor_units_per_month": 672}            # one cent an hour

    def step(*argv, **rented):
        machine = {"machine": "x", "supervised": True, "rented": {"supervised": True, "quoted": {"volume": volume}, **rented}}
        r = subprocess.run([sys.executable, "-m", "selfcorr.testing.tv_researcher_command", str(root), json.dumps(machine),
                            argv[0], "--phase", "TV-1", *map(str, argv[1:])], capture_output=True, text=True, env=env, timeout=600)
        return r.returncode, r.stdout + r.stderr

    file = root / "m" / "run_manifest.json"
    code, text = step("prepare", "--out", file.parent)
    assert code == 0 and "COMPLETE" in text and "a model is loaded" not in text, text
    made = json.loads(file.read_text(encoding="utf-8"))
    assert made["version"] == "tv-run-manifest/3" and made["provisioning"]["on_demand"] is True and set(made["storage"]) == {"output", "workspace"}
    code, text = step("run", "--manifest", file, "--execute", at=60)
    assert code == 0 and text.count("a model is loaded") == 3 and '"stopped": null' in text, text[-2500:]
    assert "SUPERVISED BY YOU" in text and "guaranteed by nobody" in text and "automatic retries are disabled" in text
    code, text = step("analyze", "--out", root / "a", at=5000, down=["pod"])          # long after the scheduled stop, and nobody answers
    a = json.loads((root / "a" / "analysis.json").read_text(encoding="utf-8"))
    assert code == 0 and (a["state"], a["permits"], a["scientific_execution"]) == ("complete", [], "NO-GO")
    assert a["separately"]["execution"] == "complete" and a["separately"]["evidence"] == "valid"
    assert a["separately"]["compute_release"].startswith("not confirmed") and a["separately"]["financial_finality"].startswith("pending")
    scopes = a["resources"]["expenditure"]["scopes"]
    assert scopes["podA"]["observed_minor_units"] is None and scopes["podA"]["calculated_minor_units"] >= 1112 - 1          # 5,000 s: a passed stop ended nothing
    assert scopes["volume:vol1"]["paid_by"] == "shared infrastructure" and scopes["volume:vol1"]["retained_minor_units"] == 2
    code, text = step("reconcile", "--account", ACCOUNT, "--report", "console", "--ended-at", V.iso(2450), "--released-at", V.iso(2460),
                      "--billed-minor-units", "560", "--final", at=5000, state={"simState": "down"})
    assert code == 0 and told(text)["permits"] == [], text
    code, text = step("analyze", "--out", root / "b", at=9000, down=["pod"])
    b = json.loads((root / "b" / "analysis.json").read_text(encoding="utf-8"))
    pod = b["resources"]["expenditure"]["scopes"]["podA"]
    assert (pod["reconciliation"], pod["retained_minor_units"]) == ("confirmed", 560) and b["separately"]["compute_release"] == "confirmed"
    assert b["separately"]["financial_finality"].startswith("pending")               # the volume still exists
    again = step("run", "--manifest", file, "--execute", at=120)
    assert "a model is loaded" not in again[1]         # finished work is not repeated


# -- B: the boundaries of the shutdown -----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("stop, said", [(2400, None), (2401, "gpu_seconds: 2701"), (2700, "gpu_seconds: 3000"), (86_400, "gpu_seconds: 86700")])
def test_the_latest_stop_of_an_unused_allocation(desk, gate, stop, said):
    desk.on(stop=stop)
    assert desk.run()[0] == "loading" if said is None else refused(desk, said)


@pytest.mark.parametrize("used, stop, fits", [(300, 2100, True), (300, 2101, False), (1000, 1400, True), (1000, 1401, False)])
def test_what_an_earlier_machine_used_makes_the_stop_earlier(desk, gate, used, stop, fits):
    """Another Pod, another start, another workspace name: the seconds of the first one stay used."""
    desk.on().use("podOld@x", used)
    desk.on("podB", 100, 100 + stop)
    assert desk.run()[0] == "loading" if fits else stopped(desk, "gpu_seconds: 2701")


@pytest.mark.parametrize("quoted, bill, said", [
    (dict(startup_minor_units=100), None, None), (dict(startup_minor_units=101), None, "money_minor_units: 701"),              # 600 + 100
    ({}, 100, None), ({}, 101, "money_minor_units: 701"), (dict(hourly_minor_units=801), None, "801 per hour")])
def test_the_money_binds_by_one_cent(desk, gate, quoted, bill, said):
    desk.on(quoted=quoted)
    if bill is not None:
        desk.use("podOld@x", bill=bill)
    got = desk.run()
    assert got[0] == "loading" if said is None else got[0] == 2 and said in got[1], got[1]


@pytest.mark.parametrize("moment", ["admission", "reservation", "loading"])
def test_a_stop_that_moves_before_the_loading_refuses(desk, gate, moment):
    """The n-th look of a request is the first one that shows it: the request, the session, its reservation, the last one before the loading."""
    n, count = {"admission": 1, "reservation": 3, "loading": 4}[moment], [0]
    file = desk.on().prepare()
    desk.on(at=10)

    def on(kind):
        count[0] += 1
        if count[0] == n:
            desk.cloud.pods["podA"]["stopAt"] = V.iso(2401)

    desk.cloud.on_get = on
    code, text = desk.run(file)
    assert code == 2 and "2701" in text and count[0] >= n, text


@pytest.mark.parametrize("forwards", [0, 3])
def test_a_stop_that_moves_while_work_runs_ends_it(needs_models, desk, monkeypatch, forwards):
    """Before the first and before a later forward. The operation fails and stays charged; none follows."""
    file = desk.on().prepare()
    desk.on(at=0)
    real, seen = M.OperationGuard.during, [0]

    def during(self, *a, **k):
        if seen[0] == forwards:
            desk.host.seconds += 5
            desk.cloud.pods["podA"]["stopAt"] = V.iso(2401)
        seen[0] += 1
        return real(self, *a, **k)

    monkeypatch.setattr(M.OperationGuard, "during", during)
    code, text = desk.run(file)
    assert code == 1 and "2701" in text and seen[0] == forwards + 1 and "failed: resource_ceiling" in text, text[-1500:]


def test_guaranteed_and_supervised_shutdowns_stay_apart():
    old, new = Q.smoke_allocation(["x"]), Q.supervised_allocation(["x"])
    assert Q.shutdown_problems(V.quote(), old) == Q.shutdown_problems(V.quote(), new) == Q.shutdown_problems(V.supervised_quote(), new) == []
    assert "121 s" in Q.shutdown_problems(V.quote(shutdown_latency_seconds=121), new)[0]             # the longer time that is kept allows no longer guarantee
    assert "300 s are planned" in Q.shutdown_problems(V.supervised_quote(), old)[0]
    assert "approved for TV-1" in Q.shutdown_problems(V.supervised_quote(), new.model_copy(update={"name": "TV-2"}))[0]
    for change in (dict(shutdown_planning_seconds=120), dict(shutdown_latency_seconds=60, shutdown_latency_basis=Q.GUARANTEED), dict(provider="another cloud"),
                   dict(shutdown_arrangement="whatever")):
        with pytest.raises(ValueError):
            V.supervised_quote(**change)


def test_a_supervised_quotation_needs_the_new_limits(desk, gate):
    desk.on()
    desk.w.inputs.policy = Q.ResourcePolicy.model_validate({**desk.w.inputs.policy.model_dump(mode="json", exclude={"infrastructure", "version", "reason"})})
    refused(desk, "a supervised shutdown needs the limits that were approved for it")


# -- C: a stop that passed is no evidence -------------------------------------------------------------------------------------------------------


def test_passing_the_stop_and_the_allowance_ends_no_liability(desk, gate):
    """Seen at 60 s, then nobody answers. At 4,000 s it has cost 4,000 s, not 2,700; at a bill of 950 cents it has cost that."""
    desk.on(at=60, own="elsewhere")
    refused(desk, "does not run on the Pod")
    assert desk.liabilities.machines[ACCOUNT].bounded_until is None
    assert [desk.liabilities.seconds(ACCOUNT, V.DAY + timedelta(seconds=t)) for t in (2400, 2700, 4000)] == [2400, 2700, 4000]
    stopped(desk.on("podB", 4000), "gpu_seconds: 9400")        # 4,000 of the first one, which may still run, so 2,700 more, and 2,700 of this one
    code, text = desk.on("podB", 4000)("reconcile", "--account", ACCOUNT, "--report", "x", "--ended-at", V.iso(2650), "--released-at", V.iso(2650),
                                       "--billed-minor-units", "589", "--final")
    assert code == 0 and "podA" not in told(text)["outstanding"], text
    code, text = desk.on("podB", 4000)("reconcile", "--account", ACCOUNT, "--report", "late", "--billed-minor-units", "950")
    assert code == 0 and "podA" in told(text)["outstanding"], text           # a higher bill opens it again
    stopped(desk.on("podB", 4000), "money_minor_units: 1550")                          # 950 + 600


def test_reconciling_a_running_supervised_pod_gives_it_no_bound(desk, gate):
    desk.on(at=60, own="elsewhere")
    refused(desk, "does not run on the Pod")
    desk.on(at=500)("reconcile", "--account", ACCOUNT, "--report", "x")
    assert desk.liabilities.machines[ACCOUNT].bounded_until is None and desk.liabilities.machines[ACCOUNT].observed_seconds == 500


# -- D and E: money ------------------------------------------------------------------------------------------------------------------------------


def test_the_partition_of_the_approved_money():
    from selfcorr.validation.technical.campaign import approved_campaign
    from selfcorr.validation.technical.fixture import load_manifest
    from selfcorr.validation.technical.plan import build_plan
    from selfcorr.validation.technical.reference import HYBRID
    from selfcorr.validation.technical.supplement import load_supplement

    m = load_manifest()
    plan = build_plan(m, reference_policy=HYBRID)
    c, _ = approved_campaign(m, plan, load_supplement(m))
    new, old = Q.approved_resources(m, plan, c), Q.approved_resources(m, plan, c, first_version=True)
    a = c.allocation
    assert (a.primary.money_minor_units - Q.shared_allowance(new), Q.shared_allowance(new), a.retry_reserve.money_minor_units) == (12_500, 1_000, 1_500)
    assert (a.primary.gpu_seconds, a.retry_reserve.gpu_seconds) == (64_800, 7_200) and new.nesting_problems(c) == []
    assert old.sha256 == "6273352fff2f627326b43bb7e9214d8b4afc078df87f3fa1eb4ab2d689df29f1" and Q.shared_allowance(old) == 0          # still readable
    assert Q.read_policy(json.loads(old.model_dump_json())) == old and Q.read_policy(json.loads(new.model_dump_json())) == new
    x, y = old.model_dump(mode="json"), new.model_dump(mode="json")
    assert {k for k in y if x.get(k) != y[k]} == {"version", "reason", "phase", "infrastructure"}
    assert {k for k in y["phase"] if x["phase"][k] != y["phase"][k]} == {"primary", "protected_seconds"}
    assert {k for k, v in y["phase"]["primary"]["amounts"].items() if x["phase"]["primary"]["amounts"][k] != v} == {"gpu_seconds"}
    too_much = new.model_copy(update={"infrastructure": Q.InfrastructureAllowance(money_minor_units=12_801)})
    assert "more than the primary money" in too_much.nesting_problems(c)[0]


def shared(cents, **more):
    """A volume whose first hour costs ``cents``: 672 hours are the shortest month."""
    return dict(volume=dict(minor_units_per_month=672 * cents, **more))


@pytest.mark.parametrize("cents, used_by, said", [
    (1000, "shared", None), (1001, "shared", "shared infrastructure: money_minor_units: 1001 used, at most 1000"),
    (100, "TV-1", None), (101, "TV-1", "money_minor_units: 701")])                                 # 600 of the exposure and the volume, paid by the phase
def test_who_pays_for_the_volume(desk, gate, cents, used_by, said):
    got = desk.on(at=0, quoted=shared(cents, used_by=used_by)).run()
    assert got[0] == "loading" if said is None else got[0] == 2 and said in got[1], got[1]


def test_a_shared_volume_counts_once_over_machines_and_its_whole_life(desk, gate):
    """One cent an hour from its creation 10 h earlier. Two machines, a stopped time between them: 13 begun hours at 7,300 s, not 26."""
    v = dict(volume=dict(minor_units_per_month=672, billed_since=V.iso(-36_000)))
    refused(desk.on(at=100, stop=500, quoted=v, own="elsewhere"), "does not run on the Pod")
    code, text = desk.on(at=100, stop=500, quoted=v, state=dict(simState="down"))(
        "reconcile", "--account", ACCOUNT, "--report", "x", "--ended-at", V.iso(100), "--released-at", V.iso(100))
    assert code == 0, text
    desk.on("podB", 7300, 8000, quoted=v)
    assert desk.run()[0] == "loading"
    report = desk("analyze")[1]
    assert report.count("volume:vol1") == 1
    x = desk.liabilities
    assert list(x.volumes) == ["volume:vol1"] and x.storage(V.DAY + timedelta(seconds=7300))["volume:vol1"][1] == 13


def test_nobody_moves_the_cost_of_a_volume_with_another_word(desk, gate):
    assert desk.on(quoted=shared(900)).run()[0] == "loading"
    text = desk.on(quoted=shared(900, used_by="TV-1")).run()[1]
    assert desk.liabilities.volumes["volume:vol1"].used_by == "shared" and "recorded as used by shared" in text, text


@pytest.mark.parametrize("bill", [650, 1001])
def test_a_refused_session_keeps_what_the_machine_cost(desk, gate, bill):
    """650 + 67 for a session + 67 for the shutdown are 784, above 700; and the late bill of 1,001 cents. Refused, and never forgotten."""
    desk.on().use("podOld@x", bill=10)
    desk.on().use("podOld@x", bill=bill)
    stopped(desk, str(bill + 600))                     # with the 2,700 s that this machine may still cost
    refused(desk.on("podB", 50, own="elsewhere"), "does not run on the Pod")
    assert max(r["billed_minor_units"] or 0 for r in desk.records) == bill


def test_650_and_67_and_27_are_744(desk, gate):
    """The accepted case: 650 cents billed, a session of 300 s (67) and the 120 s after it (27) are already above 700. A supervised machine
    also has the 300 s of its shutdown before it: the least that it can be refused for is 650 + 160 = 810 (720 s), as 770 is for a guaranteed one."""
    price = lambda s: -(-s * 800 // 3600)  # noqa: E731
    assert (price(300), price(120), 650 + price(300) + price(120)) == (67, 27, 744)
    desk.on().use("podOld@x", bill=650)
    stopped(desk.on("podB", 100, 520), "money_minor_units: 810")
    assert max(r["billed_minor_units"] or 0 for r in desk.records) == 650


@pytest.mark.parametrize("stop, fits", [(2100, True), (2101, False)])
def test_an_interrupted_session_is_taken_over_on_another_pod_within_the_same_time(desk, gate, stop, fits):
    """The process ends after its reservation, before the loading. podA cost 300 s; its successor has 2,400 s and no second."""
    assert desk.on().run()[0] == "loading"
    code, text = desk.on(at=310, state=dict(simState="down"))("reconcile", "--account", ACCOUNT, "--report", "x", "--ended-at", V.iso(300), "--released-at", V.iso(300))
    assert code == 0, text
    code, text = desk.on("podB", 600, 600 + stop).run(None, "--take-over", "the process ended at the gate")
    assert (code == "loading") == fits and (fits or "gpu_seconds: 2701" in text), text


def test_a_stop_that_moves_at_the_settlement_loses_no_result(needs_models, desk, monkeypatch):
    """The work of the first session is done, and the answer changes while it is settled: results and cost stay, no further session begins."""
    from selfcorr.validation.technical.campaign_ledger import CampaignLedger

    file, real, loads = desk.on().prepare(), CampaignLedger.settle_overhead, [0]
    desk.on()
    load = R.TechnicalRunner._load

    def settle(self, *a, **k):
        desk.cloud.pods["podA"]["stopAt"] = V.iso(2401)
        return real(self, *a, **k)

    def loading(self, *a, **k):
        done = load(self, *a, **k)
        loads[0] += 1
        return done

    monkeypatch.setattr(CampaignLedger, "settle_overhead", settle)
    monkeypatch.setattr(R.TechnicalRunner, "_load", loading)
    code, text = desk.run(file)
    assert code == 2 and "no model is loaded" in text and "2701" in text and loads[0] == 1, text[-1500:]
    before = len(list((desk.w.workspace).rglob("*.json")))
    monkeypatch.setattr(CampaignLedger, "settle_overhead", real)
    code, text = desk("analyze")
    assert code == 1 and "natural-tv1-ari-1" in text and "execution: incomplete" in text and "not_run" in text, text[-1500:]
    assert len(list((desk.w.workspace).rglob("*.json"))) >= before


def test_a_machine_whose_own_resources_cannot_be_read_still_costs(desk, gate, monkeypatch):
    desk.on(at=700)
    file = desk.prepare()
    monkeypatch.setattr(desk.host, "read", lambda: 1 / 0)
    refused(desk, "resources of this machine cannot be read", manifest=file)
    assert desk.liabilities.machines[ACCOUNT].observed_seconds == 700


def test_a_volume_that_nobody_called_shared_is_paid_by_the_phase(desk, gate):
    """A guaranteed quotation cannot say who uses its volume (review, R1). 900 cents are above the 700 of TV-1. Saying it later is possible once."""
    def guaranteed(**kw):
        desk.on()
        desk.cloud = V.rent(desk.w, stop=1680, quoted=dict(volume=dict(minor_units_per_month=672 * 900)), **kw)
        return desk

    code, text = guaranteed().run()
    assert code == 2 and "money_minor_units" in text and desk.liabilities.volumes["volume:vol1"].used_by is None, text
    assert desk.on(quoted=shared(900)).run()[0] == "loading" and desk.liabilities.volumes["volume:vol1"].used_by == "shared"


def test_a_volume_of_another_phase_is_no_volume_of_this_one(desk, gate):
    refused(desk.on(quoted=shared(1, used_by="TV-2")), "the volume is quoted for TV-2")


def test_a_release_does_not_wait_for_a_bill(desk, gate):
    """Four questions, and none waits for another (review, R2). The report of a ledger decides, without a run."""
    refused(desk.on(at=60, own="elsewhere"), "does not run on the Pod")
    code, _ = desk.on(at=90, state=dict(simState="down"))("reconcile", "--account", ACCOUNT, "--report", "x", "--ended-at", V.iso(80), "--released-at", V.iso(85))
    x = desk.liabilities
    assert code == 0 and "a bill" in x.outstanding("podA") and x.unreleased("podA") == []
    said = WF._separately({"expenditure": {"scopes": {"podA": {"lacks": x.outstanding("podA"), "not_released": x.unreleased("podA")}}}}, {"a": "pass"}, False)
    assert said["compute_release"] == "confirmed" and said["financial_finality"].startswith("pending")


def test_a_bill_without_a_beginning_is_still_a_bill(desk, gate):
    """The answer is about the right Pod and lacks its start; the bill is 950 cents (review, R7)."""
    desk.on()
    desk.w = C.world(desk.root, base=desk.base, supervised=True)
    desk.cloud, desk.host = V.rent(desk.w, at=30, bill=950), desk.w.w.provider
    file = desk.prepare()
    desk.cloud.pods["podA"]["startedAt"] = None
    code, text = desk.run(file)
    assert code == 2 and max(r["billed_minor_units"] or 0 for r in desk.records) == 950, text


def test_a_manifest_without_its_filesystems_is_not_complete(desk):
    desk.on()
    desk.w.inputs.output = desk.root / "later"
    done = desk.w.prepare()
    assert not done.complete and "have to exist" in done.report["missing"]["storage"]


# -- F, G and H: the provider ----------------------------------------------------------------------------------------------------------------------

UNSAFE = {
    "identity": (dict(simId="podZ"), "not about the Pod"), "no identity": (dict(simId=None), "not about the Pod"), "start": (dict(startedAt=V.iso(20)), "another"),
    "no start": (dict(startedAt=None), "allocation"), "no stop": (dict(stopAt=None), "no shutdown is scheduled"), "stop before start": (dict(stopAt=V.iso(-5)), "before the beginning"),
    "naive stop": (dict(stopAt="2026-12-02T00:10:00"), "shutdown"), "lock": (dict(simLocked=True), "locked"), "no lock": (dict(simLocked=None), "locked"),
    "restart": (dict(simRestart="ON_FAILURE"), "started again"), "price": (dict(simHourly=8.01), "801"), "cumulative price": (dict(simHourly="x"), "price"),
    "hardware": (dict(simGpu={"name": "H100", "count": 1}), "H200"), "two": (dict(simGpu={"name": "SIM H200", "count": 2}), "H200"),
    "cloud": (dict(simCloud="community"), "secure cloud"), "state": (dict(simState="paused"), "not running"), "spot": (dict(simSpot=True), "interruptible"),
    "place": (dict(simPlace="SIM-DC-2"), "another data center than"), "image": (dict(simImage="other"), "another image"), "volume": (dict(simVolume=None), "another network volume")}


@pytest.mark.parametrize("name", list(UNSAFE))
def test_every_unsafe_field_refuses_before_the_loading(desk, gate, name):
    change, said = UNSAFE[name]
    file = desk.on(at=30).prepare()
    refused(desk.on(at=30, state=change), said, manifest=file)


@pytest.mark.parametrize("stated, said", [
    (None, "no provisioning evidence"), (dict(allocation_id="podA@20260101T000000.000000Z"), "another allocation"), (dict(volume_id="vol2"), "volume"),
    (dict(mount=str(ROOT)), "does not lie on the volume"), (dict(simulated=False), "do not belong together"), (dict(stated_at=V.iso(-100)), "before this Pod began"),
    (dict(image="registry.invalid/sim@sha256:" + "b" * 64), "another image")])
def test_the_evidence_of_a_person_is_about_exactly_this_allocation(desk, gate, stated, said):
    text = refused(desk.on(at=30, stated=stated), said)
    assert "provisioning evidence" in text
    if stated is None:                                 # the workflow and the monitor each refuse it by themselves
        assert "no evidence of how this allocation was provisioned" in text and P.NOT_ON_DEMAND in text


def test_on_demand_is_stated_and_never_inferred():
    with pytest.raises(ValueError):
        V.evidence("x", on_demand=False)
    b = V.SUPERVISED.model_dump(mode="json")
    with pytest.raises(ValueError, match="only on_demand"):
        P.RunpodBinding.model_validate({**b, "statements": {k: v for k, v in b["statements"].items() if k != "unlocked"}})


def test_no_bill_is_ever_asked_for_and_one_look_is_one_request(desk, gate):
    assert desk.on().run()[0] == "loading"
    assert desk.cloud.asked and set(desk.cloud.asked) == {"pod"}
    desk.cloud.asked.clear()
    M.observe(desk.w.inputs.monitor)
    assert desk.cloud.asked == ["pod"] and desk.w.inputs.monitor.bill() is None


def test_without_a_bill_and_without_a_complete_price_nothing_starts(desk, gate):
    refused(desk.on(quoted=dict(other_minor_units=None)), "other_minor_units")


def test_a_limit_on_requests_blocks_and_is_not_asked_again(tmp_path):
    host = T.W.SimulatedProvider()
    cloud = V.SimulatedRunpod(host.now)
    cloud.pod("podA", 0, 2400, **V.PLACE)
    real, state = cloud.get, {"limited": True, "limit": None}

    def get(url):
        cloud.asked.append("request")
        if state["limited"]:
            raise P.RateLimited("the provider could not be asked: it answered with status 429", 40)
        return real(url)._replace(limit=state["limit"])

    cloud.get = get
    m = P.RunpodMonitor(tmp_path, V.SUPERVISED, "podA", cloud, host=host, device_free=lambda: 1 << 40, own_pod=lambda: "podA", provisioned=V.evidence(tmp_path))
    assert "status 429" in "; ".join(M.observe(m).problems)
    state["limited"] = False
    host.seconds += 39
    asked = len(cloud.asked)
    assert "not asked again yet" in "; ".join(M.observe(m).problems) and len(cloud.asked) == asked
    host.seconds += 1
    assert M.observe(m).against(M.Terms(True, True)) == []
    state["limit"] = P.RateLimit(remaining=0, reset_seconds=12)
    assert M.observe(m).against(M.Terms(True, True)) == []                            # this answer is good; the next question has to wait
    assert "not asked again yet" in "; ".join(M.observe(m).problems)
    host.seconds += 12
    state["limit"] = P.RateLimit(remaining=5, quota=10, window_seconds=60)              # 10 a minute, and a run asks 12 times
    assert "fewer requests" in "; ".join(M.observe(m).problems)


def test_a_limit_said_with_the_pod_is_not_taken_back_by_the_bill(tmp_path):
    host = T.W.SimulatedProvider()
    cloud = V.SimulatedRunpod(host.now)
    cloud.pod("podA", 0, 1680, bill=1)
    real = cloud.get
    cloud.get = lambda url: real(url)._replace(limit=P.RateLimit(quota=10 if "/pods/" in url else 600, window_seconds=60))
    assert "fewer requests" in "; ".join(M.observe(V.monitor(host, cloud, "podA", tmp_path)).problems)
    assert P.rate_limit(None, "10;w=60") == P.RateLimit(quota=10, window_seconds=60)


def test_an_image_named_by_its_tag_neither_confirms_nor_contradicts():
    same = lambda said: P._same_place("image", said, V.IMAGE)  # noqa: E731
    assert same(V.IMAGE) and same("registry.invalid/sim:24.04") and same("registry.invalid/sim")
    assert not any(map(same, (None, "registry.invalid/other:1", "registry.invalid/sim@sha256:" + "b" * 64)))


class _Response:
    def __init__(self, headers, body=b"{}"):
        self.headers, self.body = headers, body

    def read(self, n):
        return self.body[:n]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None


def test_the_request_and_its_limits(monkeypatch):
    """The production transport with a replaced opener: one GET, one header with the credential, and no text of the provider in an error."""
    import io
    import urllib.error
    import urllib.request

    secret, seen = "sim-" + "k" * 20, []
    monkeypatch.setenv("RUNPOD_API_KEY", secret)
    answer = [_Response({"Date": None, "RateLimit": '"pods";r=3;t=9', "RateLimit-Policy": '"pods";q=60;w=60'})]

    def opened(self, request, *a, **k):
        seen.append(request)
        if isinstance(answer[0], Exception):
            raise answer[0]
        return answer[0]

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", opened)
    t = P.HttpsTransport(P.load_documented())
    got = t.get("https://api.runpod.io/v2/pods/podA")
    assert got.limit == P.RateLimit(3, 9, 60, 60) and (seen[0].get_method(), seen[0].full_url) == ("GET", "https://api.runpod.io/v2/pods/podA")
    assert seen[0].get_header("Authorization") == f"Bearer {secret}"
    for headers, wait in (({"Retry-After": "7"}, 7), ({"RateLimit": '"pods";r=0;t=21'}, 21), ({}, P.LONGEST_WAIT), ({"Retry-After": "Wed, 21 Oct"}, P.LONGEST_WAIT)):
        answer[0] = urllib.error.HTTPError("u", 429, f"text {secret}", headers, io.BytesIO(b"text"))
        n = len(seen)
        with pytest.raises(P.RateLimited) as e:
            t.get("https://api.runpod.io/v2/pods/podA")
        assert e.value.wait == wait and secret not in str(e.value) and "text" not in str(e.value) and len(seen) == n + 1


# -- the documented mapping: PB2, PB21, PB22 ------------------------------------------------------------------------------------------------------------


def test_an_inspection_is_one_request_that_permits_nothing(monkeypatch, tmp_path, capsys):
    tv = C.command(None).__globals__
    now = datetime.now(timezone.utc)
    pod = {"id": "podA", "startedAt": now.isoformat(), "stopAt": None, "cost": 3.5, "locked": False, "restarts": {"policy": "NEVER"}, "env": {"TOKEN": "sim-hidden"},
           "ssh": "sim-hidden", "image": "sim-hidden", "status": "RUNNING"}
    asked = []

    class Once:
        def get(self, url):
            asked.append(url)
            return P.Answer(P.parse(json.dumps(pod).encode()), now)

    monkeypatch.setitem(tv, "_transport", lambda mapping: Once())
    assert tv["main"](["inspect-provider"]) == 0 and asked == [] and '"reviewed_binding": false' in capsys.readouterr().out
    assert tv["main"](["inspect-provider", "--pod", "podA", "--out", str(tmp_path / "o")]) == 0
    out = capsys.readouterr().out
    r = json.loads((tmp_path / "o" / "provider.json").read_text(encoding="utf-8"))
    assert asked == ["https://api.runpod.io/v2/pods/podA"] and r["permits"] == [] and "sim-hidden" not in out and "no verified binding" in r["status"]
    assert r["understood"]["hourly_minor_units"] == 350 and r["fields"]["never_restarts"]["as_required"] is True
    assert r["fields"]["shutdown_at"]["state"] == "missing or null" and r["fields"]["running"]["present_among_the_names_to_look_for"] == {"status": "text"}
    assert P.load_binding() is None                    # nothing was adopted
    with pytest.raises(SafetyGateError, match="no reviewed binding"):
        WF.tv1_inputs(pod="podA")


# -- K, L and M ---------------------------------------------------------------------------------------------------------------------------------------


def test_a_manifest_belongs_to_the_filesystems_that_it_was_prepared_on(desk, gate, monkeypatch):
    file = desk.on().prepare()
    real = WF.filesystem_identity
    monkeypatch.setattr(WF, "filesystem_identity", lambda p: {**real(p), "source_sha256": "f" * 64})
    refused(desk.on(), "not what was prepared: storage", manifest=file)


def test_an_older_manifest_is_read_and_not_executed(desk, gate):
    data = json.loads(desk.on().prepare().read_text(encoding="utf-8"))
    new = WF.RunManifest.model_validate(data)
    old = WF.RunManifest.model_validate({**data, "version": "tv-run-manifest/2", **dict.fromkeys(WF.NEW_IN_3)})
    from selfcorr.storage.ids import content_digest

    before = {k: v for k, v in {**data, "version": "tv-run-manifest/2"}.items() if k not in WF.NEW_IN_3}
    assert old.sha256 == content_digest(before) and WF.RunManifest.model_validate(before).sha256 == old.sha256 != new.sha256      # the digest it always had
    with pytest.raises(ValueError):
        WF.RunManifest.model_validate({**data, "version": "tv-run-manifest/2"})
    file = desk.root / "old.json"
    file.write_text(json.dumps(before), encoding="utf-8")
    refused(desk.on(), "not what was prepared: version", manifest=file)


@pytest.mark.parametrize("act", ["prepare", "analyze", "reconcile", "run"])
def test_nothing_but_an_explicit_execution_loads_or_launches(desk, gate, act):
    file = desk.on().prepare()
    more = {"prepare": (), "analyze": (), "reconcile": ("--account", ACCOUNT, "--report", "x"), "run": ("--manifest", file)}[act]
    code, _ = desk(act, *more)                         # ``gate`` would raise at a loading
    assert desk.launches == [] and code == (0 if act == "prepare" else 1 if act == "analyze" else 2)


def test_synthetic_evidence_opens_no_real_run(tmp_path):
    inputs = WF.tv1_inputs(workspace=tmp_path / "w", output=tmp_path / "o", quote=V.supervised_quote(), provisioned=V.evidence(tmp_path))
    ready = WF.prepare(inputs)
    assert not ready.complete and "simulated evidence" in ready.report["missing"]["provisioning evidence"]
    told = "; ".join(ready.report["admission_now"])
    assert "simulated" in told and ready.report["permits"] == []


# -- where the volume is mounted, for a real plan (CI-1). Nothing here is rented: only the location is judged --------------------------------------


def real_plan(mount, tmp_path, **over):
    """A REAL plan whose evidence says that the volume lies at ``mount``; workspace and output exist."""
    for k in ("w", "o"):
        (tmp_path / k).mkdir(exist_ok=True)
    places = {**dict(workspace=tmp_path / "w", output=tmp_path / "o"), **{k: over.pop(k) for k in ("workspace", "output") if k in over}}
    return WF.tv1_inputs(quote=V.supervised_quote(), provisioned=V.evidence(mount, **{"simulated": False, **over}), **places)


def located(mount, tmp_path, **over):
    """What stands against it as far as allocation, volume and location go."""
    return WF._provisioning_problems(real_plan(mount, tmp_path, **over))


@pytest.fixture
def mounted(tmp_path):
    """The filesystem that really holds ``tmp_path``, found without the code under test."""
    return next(p for p in (tmp_path.resolve(), *tmp_path.resolve().parents) if os.path.ismount(p))


def no_is_mount(monkeypatch):
    """``Path.is_mount`` as Python 3.11 has it on Windows."""
    def is_mount(self):
        raise NotImplementedError("Path.is_mount() is unsupported on this system")
    monkeypatch.setattr(Path, "is_mount", is_mount)


def test_a_real_mount_is_accepted_also_without_path_is_mount(tmp_path, mounted, monkeypatch):
    assert located(mounted, tmp_path) == []
    no_is_mount(monkeypatch)
    assert located(mounted, tmp_path) == []
    test_synthetic_evidence_opens_no_real_run(tmp_path)
    # and a mount says nothing about WHICH volume or allocation it is, or for whom it was invented
    assert "different volumes" in "; ".join(located(mounted, tmp_path, volume_id="vol2"))
    assert "different allocations" in "; ".join(located(mounted, tmp_path, allocation_id="podB@20260101T000000.000000Z"))
    assert "simulated evidence" in "; ".join(located(mounted, tmp_path, simulated=True))


def test_what_is_no_mount_or_cannot_be_asked_refuses(tmp_path, monkeypatch):
    no_is_mount(monkeypatch)
    (tmp_path / "file").write_text("x")
    assert located(tmp_path, tmp_path) == ["nothing is mounted where the evidence says that the volume lies"]       # an ordinary directory
    # output and workspace need not exist below it for the refusal of the place itself
    absent = tmp_path / "absent"
    for place in (absent, tmp_path / "file"):
        first, *_ = located(place, tmp_path, workspace=place / "w", output=place / "o")
        assert "cannot be established" in first
    monkeypatch.setattr(os.path, "ismount", lambda p: True)      # what it says about the root of an absent drive of Windows
    assert "cannot be established" in located(absent, tmp_path, workspace=absent / "w", output=absent / "o")[0]


@pytest.mark.parametrize("error", [NotImplementedError("unsupported"), PermissionError("denied"), OSError("the device is not ready"), ValueError("null")])
@pytest.mark.parametrize("name", ["ismount", "listdir"])
def test_a_failed_inspection_is_a_refusal_and_no_exception(tmp_path, mounted, monkeypatch, name, error):
    def fails(place):
        raise error
    monkeypatch.setattr(os.path if name == "ismount" else os, name, fails)
    assert located(mounted, tmp_path) == [f"it cannot be established that the volume is mounted where the evidence says ({type(error).__name__})"]


def test_workspace_and_output_have_to_lie_on_the_mount(tmp_path, mounted, monkeypatch):
    volume = tmp_path / "volume"
    for k in ("w", "o"):
        (volume / k).mkdir(parents=True)
    monkeypatch.setattr(os.path, "ismount", lambda p: Path(p) == volume)
    inside = dict(workspace=volume / "w", output=volume / "o")
    assert located(volume, tmp_path, **inside) == []
    for k in inside:                                   # beside it, and beside it by way of the volume
        for outside in (tmp_path / "w", volume / ".." / "w"):
            assert located(volume, tmp_path, **{**inside, k: outside}) == [f"the {k} does not lie on the volume of the evidence"]
    # below the mount by name, but on another filesystem, or on one that cannot be asked
    real, inputs = Path.stat, real_plan(volume, tmp_path, **inside)
    for device in (-1, None):
        def stat(self, **kw):
            if self != volume / "o":
                return real(self, **kw)
            if device is None:
                raise PermissionError("denied")
            return type("S", (), {"st_dev": device, "st_mode": real(self).st_mode})()
        with monkeypatch.context() as m:
            m.setattr(Path, "stat", stat)
            assert WF._provisioning_problems(inputs) == ["the output does not lie on the volume of the evidence"]


def test_a_restart_of_the_pod_renews_nothing(desk, gate):
    """900 s of a first start, then the same Pod again: 1,500 + 300 s are left. The manifest of the first start is refused."""
    file = desk.on(at=900, stop=1200).prepare()
    refused(desk.on(at=900, stop=1200, own="elsewhere"), "does not run on the Pod", manifest=file)
    code, text = desk.on(start=900, stop=2401, at=900)("run", "--manifest", file, "--execute")
    assert code == 2 and "not what was prepared" in text
    assert "gpu_seconds: 2701" in desk.on(start=900, stop=2401).run()[1]
    assert desk.on(start=900, stop=2400).run()[0] == "loading"


# -- O: the real phase, prepared without anything -------------------------------------------------------------------------------------------------------


def test_the_real_preparation_names_what_is_missing_and_starts_nothing(tmp_path):
    (tmp_path / "o").mkdir()
    ready = WF.prepare(WF.tv1_inputs(output=tmp_path / "o"))
    r = ready.report
    assert not ready.complete and {"model files", "tokenizer files", "price quotation", "environment", "accounting history", "approval of the criteria",
                                   "provider binding", "provisioning evidence", "machine"} <= set(r["missing"])
    assert "published digests" not in r["missing"]                                                        # recorded in TV-1-P6
    q = r["requirements"]
    assert (q["cases"], q["operations"], q["sampled_tokens"]) == (33, 30, 580) and q["limits"]["primary"]["gpu_seconds"] == 2700
    assert (q["kept_for_the_shutdown_seconds"], q["shutdown_margin_seconds"], q["shared_infrastructure_minor_units"]) == (300, 120, 1000)
    assert ready.manifest.artifact_manifest_sha256 and ready.manifest.version == "tv-run-manifest/3" and r["permits"] == []
