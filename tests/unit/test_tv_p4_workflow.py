"""TV-1-P4: a rented machine through the commands of the researcher. OFFLINE / SYNTHETIC: random-weight model, simulated answers of a provider
with invented field names. The adapter, the ledger, the workflow and the command are the production code.

800 cents an hour: 300 s are 67, the 120 s kept for the shutdown 27. The limits are those of the approved smoke, 700 cents and 1,800 s.
Expected amounts are written out by hand."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from selfcorr.testing import tv_execution_world as W
from selfcorr.testing import tv_researcher_command as C
from selfcorr.testing import tv_runpod_world as V
from selfcorr.validation.technical import provider as P
from selfcorr.validation.technical import runner as R
from selfcorr.validation.technical import workflow as WF
from selfcorr.validation.technical.resources import TYPICAL

ROOT = Path(__file__).resolve().parents[2]
SMOKE = {"money_minor_units": 700, "gpu_seconds": 1800}
REFUSED = "refused before anything was loaded"


class Loaded(Exception):
    """The loading of a model was reached."""


@pytest.fixture(scope="module")
def base(needs_models, tmp_path_factory):
    return W.SyntheticCampaign(tmp_path_factory.mktemp("p4"), dtype="float32")


class Desk:
    """A researcher at the command line of a rented machine. ``on`` is a new process: it knows only what is on disk."""

    def __init__(self, base, root, capsys, primary=SMOKE):
        self.base, self.root, self.capsys, self.primary, self.n = base, root, capsys, primary, 0

    def on(self, pod="podA", start=0, stop=None, **kw):
        self.w = C.world(self.root, base=self.base, primary=self.primary)
        self.cloud, self.host = V.rent(self.w, pod, start, stop, **kw), self.w.w.provider
        return self

    def __call__(self, *argv):
        self.capsys.readouterr()
        code = C.command(self.w.inputs)([argv[0], "--phase", "TV-1", *map(str, argv[1:])])
        got = self.capsys.readouterr()
        return code, got.out + got.err

    def prepare(self):
        self.n += 1
        out = self.root / f"prepared-{self.n}"
        code, text = self("prepare", "--out", out)
        assert code == 0, text
        return out / "run_manifest.json"

    def run(self, manifest=None, *more):
        """(exit code or "loading", text) of one request with a manifest that was prepared for this machine."""
        try:
            return self("run", "--manifest", manifest or self.prepare(), "--execute", *more)
        except Loaded:
            return "loading", ""

    @property
    def records(self):
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((self.w.workspace / "consumption").glob("*.json"))]

    @property
    def launches(self):
        return sorted((self.w.workspace / "launches").glob("xplan_*.json"))


@pytest.fixture
def desk(base, tmp_path, capsys):
    return Desk(base, tmp_path, capsys)


@pytest.fixture
def gate(monkeypatch):
    def stop(*a, **k):
        raise Loaded

    monkeypatch.setattr(R.TechnicalRunner, "_load", stop)


def refused(desk, *said, manifest=None):
    before = len(desk.launches)
    code, text = desk.run(manifest)
    assert code == 2 and REFUSED in text and len(desk.launches) == before, text
    for x in said:
        assert x in text, text
    return text


# -- A and B: the complete sequence, each step in a process of its own ----------------------------------------------------------------


@pytest.mark.parametrize("bill", [30, None], ids=["billed", "no live bill"])
def test_prepare_run_and_analyze_in_three_processes(needs_models, tmp_path, bill):
    root, env = tmp_path / "x", {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}

    def step(*argv, **rented):
        r = subprocess.run([sys.executable, "-m", "selfcorr.testing.tv_researcher_command", str(root), json.dumps({"machine": "x", "rented": {"bill": bill, **rented}}),
                            argv[0], "--phase", "TV-1", *map(str, argv[1:])], capture_output=True, text=True, env=env, timeout=600)
        return r.returncode, r.stdout + r.stderr

    file = root / "m" / "run_manifest.json"
    code, text = step("prepare", "--out", file.parent)
    assert code == 0 and "COMPLETE" in text, text
    code, text = step("run", "--manifest", file, "--execute", at=60)
    assert code == 0 and text.count("a model is loaded") == 3 and "automatic retries are disabled" in text and '"stopped": null' in text, text[-2500:]
    code, text = step("analyze", "--out", root / "a", at=90, down=["pod", "bill"])                       # nobody answers any more
    assert code == 0 and "reconciliation outstanding" in text and "a model is loaded" not in text, text[-2500:]
    a = json.loads((root / "a" / "analysis.json").read_text(encoding="utf-8"))
    assert (a["state"], a["open_incidents"], a["scientific_execution"], a["permits"]) == ("complete", 0, "NO-GO", []) and "SYNTHETIC" in a["banner"]
    pod = a["resources"]["expenditure"]["scopes"]["podA"]
    assert pod["observed_minor_units"] == bill and pod["basis"] == "calculated price and reservations" and pod["retained_minor_units"] >= (bill or 67)
    assert "the end of its last life" in pod["lacks"] and pod["reconciliation"] == "outstanding"
    again = step("run", "--manifest", file, "--execute", at=120)
    assert again[0] == 0 and "a model is loaded" not in again[1]        # finished work is not repeated


# -- C: an unknown price; PM4, PM5, PM16 -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("quoted, said", [
    (dict(startup_minor_units=None), "startup_minor_units"), (dict(other_minor_units=None), "other_minor_units"),
    (dict(stopped_minor_units_per_hour=None), "stopped_minor_units_per_hour"), (dict(volume=dict(minor_units_per_month=None)), "volume"),
    (dict(volume=dict(billed_since=None)), "volume"), (dict(allocation_id=None), "names no allocation"),
    (dict(hourly_minor_units=801), "801"), (dict(valid_until=V.iso(299)), "expires before one session"),
    (dict(shutdown_latency_seconds=None), "no bound for the delay"), (dict(shutdown_latency_seconds=90, shutdown_latency_basis=TYPICAL), "typical shutdown delay of 90 s"),
    (dict(shutdown_latency_seconds=121), "may take 121 s")])
def test_an_incomplete_quotation_loads_nothing(desk, gate, quoted, said):
    desk.on(quoted=quoted)
    refused(desk, said)


# -- G, H: the machine and its shutdown ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("state, said", [
    (dict(simLocked=True), "is locked"), (dict(simLocked=None), "is locked"), (dict(simRestart="ALWAYS"), "started again automatically"),
    (dict(simRestart=None), "started again automatically"), (dict(stopAt=None), "no shutdown is scheduled"), (dict(stopAt="soon"), "no shutdown is scheduled"),
    (dict(stopAt=V.iso(-1)), "shutdown has passed"), (dict(stopAt=V.iso(419)), "s until the external shutdown"), (dict(simState="down"), "not running"),
    (dict(simSpot=True), "on demand"), (dict(simCloud="shared"), "secure cloud"), (dict(simGpu={"name": "SIM H200", "count": 2}), "exactly one H200"),
    (dict(simGpu={"name": "SIM H100", "count": 1}), "exactly one H200"), (dict(simHourly=8.01), "charges 801 per hour"), (dict(simHourly=-1), "hourly price"),
    (dict(simHourly="8"), "hourly price"), (dict(startedAt=None), "beginning"), (dict(startedAt=V.iso(5)), "invalid"), (dict(simId="podB"), "not about the Pod")])
def test_an_unsafe_machine_loads_nothing(desk, gate, state, said):
    file = desk.on(at=0).prepare()
    desk.on(at=0, state=state)
    refused(desk, said, manifest=file)


def test_a_process_elsewhere_and_an_old_answer_are_refused(desk, gate):
    desk.on(own="podB")
    refused(desk, "does not run on the Pod")
    desk.on()
    desk.cloud.lag = 31
    refused(desk, "stale")
    desk.on()
    desk.cloud.raw["pod"] = b'{"simId": "podA", "simId": "podA"}'
    refused(desk, "malformed")
    assert desk.on().run()[0] == "loading"


# -- E and I: silence is accepted only where it was agreed; a wrong answer never --------------------------------------------------------------


@pytest.mark.parametrize("rows, said", [
    ([{"simPod": "podA", "simHour": V.iso(0), "simAmount": -1}], "invalid, future or repeated"),
    ([{"simPod": "podA", "simHour": V.iso(7200), "simAmount": 1}], "invalid, future or repeated"),
    ([{"simPod": "podA", "simHour": V.iso(0), "simAmount": 1}] * 2, "invalid, future or repeated"),
    ([{"simPod": "podB", "simHour": V.iso(0), "simAmount": 1}], "another Pod"), ({"no": "list"}, "malformed")])
def test_a_wrong_bill_is_no_missing_one(desk, gate, rows, said):
    file = desk.on(at=100).prepare()
    desk.on(at=100)
    desk.cloud.rows["podA"] = rows
    refused(desk, said, manifest=file)
    assert desk.records[-1]["allocated_seconds"] == 100 and desk.records[-1]["billed_minor_units"] is None    # the good figure stays


def test_the_simple_quotation_still_needs_bill_and_notices(desk, gate):
    """Every other mode keeps the strict rule: the same machine without the complete quotation is refused."""
    desk.on()
    desk.w.inputs.quote = W.QUOTE.model_copy(update={"hourly_minor_units": 800})
    text = refused(desk, "no source for billed_minor_units", "no source of interruption notices")
    assert "automatic retries are disabled" not in text


# -- D, F, L, N: what earlier machines, disks and volumes cost ---------------------------------------------------------------------------------


@pytest.mark.parametrize("bill, last", [(580, "loading"), (581, "701"), (650, "770")])
def test_the_bill_of_a_refused_machine_binds_its_replacement(desk, gate, bill, last):
    """bill + 120 against 700: the replacement stops 420 s after its beginning, the earliest that leaves room for a session, and may take 120 s
    more (TV-1-P4.1, D4); 540 s are 120 cents. The first Pod ran 60 s (14 cents), less than its bill."""
    desk.on(at=60, bill=bill, state=dict(stopAt=None))
    refused(desk, "no shutdown is scheduled")
    ends(desk, 60)
    code, text = desk.on("podB", 100, 520).run()
    assert code == last if last == "loading" else code == 2 and f"money_minor_units: {last}" in text, text


def ends(desk, end, account=None):
    """The researcher states the end of the machine."""
    account = account or desk.w.inputs.quote.allocation_id
    if account == desk.w.inputs.quote.allocation_id:
        desk.cloud.pods[account.partition("@")[0]]["simState"] = "down"
    code, text = desk("reconcile", "--account", account, "--report", "console, read by hand", "--ended-at", V.iso(end), "--released-at", V.iso(end))
    assert code == 0, text
    return json.loads(text)


@pytest.mark.parametrize("ran, last", [(1260, "loading"), (1261, "1801"), (1500, "2040")])
def test_the_time_of_a_refused_machine_binds_its_replacement(desk, gate, ran, last):
    """ran + 420 + 120 against 1,800 s (TV-1-P4.1, D4)."""
    desk.on(at=ran, state=dict(simLocked=True))
    refused(desk, "locked")
    ends(desk, ran)
    code, text = desk.on("podB", 5000, 5420).run()
    assert code == last if last == "loading" else code == 2 and f"gpu_seconds: {last}" in text, text


def test_a_machine_that_nobody_ended_goes_on_costing(desk, gate):
    """Locked at 100 s and never seen again: nothing bounds it, so when the replacement of 1,400 s has
    stopped at 1,940 s both can have run: 1,940 + 540 = 2,480."""
    desk.on(at=100, state=dict(simLocked=True))
    refused(desk, "locked")
    code, text = desk.on("podB", 1400, 1820).run()
    assert code == 2 and "gpu_seconds: 2480" in text, text
    account = V.quote("podA").allocation_id
    ends(desk, 100, account)
    assert desk.on("podB", 1400, 1820).run()[0] == "loading"


def test_an_armed_shutdown_bounds_a_lost_machine(desk, gate):
    """Until 600 + 120 s, whatever time it is now: 720 + 960 + 120 = 1,800 fits exactly."""
    desk.on(at=10, stop=600, own="elsewhere")
    refused(desk, "does not run on the Pod")
    assert desk.on("podB", 50_000, 50_960).run()[0] == "loading"
    seconds = expenditure(desk)["podA"]["parts"]
    assert seconds[V.quote("podA").allocation_id]["calculated_minor_units"] == 160         # 720 s


def test_a_restarted_pod_is_a_new_machine_and_keeps_its_bill(desk, gate):
    """The same Pod began again at 1,000 s. Its earlier life ended then at the latest, and one bill covers both."""
    desk.on(at=100, bill=610, own="elsewhere")
    old = desk.prepare()
    refused(desk, "does not run on the Pod", manifest=old)
    desk.on(start=1000, bill=610, quoted=dict(allocation_id=V.quote("podA").allocation_id))
    refused(desk, "the quotation is for allocation")
    refused(desk.on(start=1000, bill=610), "not what was prepared", manifest=old)
    code, text = desk.on(start=1000, stop=1420, bill=570).run()          # a lower bill gives nothing back: 610 + 120 = 730
    assert code == 2 and "money_minor_units: 730" in text, text


def expenditure(desk):
    code, text = desk("analyze", "--out", desk.root / f"analysis-{len(list(desk.root.glob('analysis-*')))}")
    last = sorted(desk.root.glob("analysis-*"), key=lambda p: int(p.name.rpartition("-")[2]))[-1]
    return json.loads((last / "analysis.json").read_text(encoding="utf-8"))["resources"]["expenditure"]["scopes"]


def test_a_volume_costs_once_and_also_while_nothing_runs(desk, gate):
    """672 cents for 672 hours: one cent for each begun hour. Two machines and 100 hours without any: 101 cents, not 202."""
    v = dict(volume=dict(minor_units_per_month=672))
    desk.on(at=10, own="elsewhere", stop=600, quoted=v)
    refused(desk, "does not run on the Pod")
    ends(desk, 10)
    desk.on("podB", 100 * 3600, 100 * 3600 + 420, quoted=v)
    assert (got := desk.run())[0] == "loading", got[1]
    desk.on("podB", 100 * 3600, at=100 * 3600, quoted=v)
    x = expenditure(desk)
    assert x["volume:vol1"]["retained_minor_units"] == 100 and x["volume:vol1"]["parts"].keys() == {"volume:vol1"}
    desk.on("podC", 101 * 3600 + 1, quoted=v)
    assert expenditure(desk)["volume:vol1"]["retained_minor_units"] == 102
    # 607 begun hours + 120 for the new machine
    code, text = desk.on("podD", 606 * 3600 + 1, 606 * 3600 + 421, quoted=v).run()
    assert code == 2 and "money_minor_units" in text, text


# -- M: a changed plan ------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("change", ["quote", "machine", "environment", "accounting"])
def test_a_manifest_belongs_to_its_machine_and_its_price(desk, gate, change):
    file = desk.on().prepare()
    if change == "quote":
        desk.on(quoted=dict(other_minor_units=1))
    elif change == "machine":
        desk.on("podB")
    elif change == "environment":
        from selfcorr.validation.technical.environment import load_environment

        desk.on().w.inputs.environment = load_environment()
    else:
        data = json.loads(file.read_text(encoding="utf-8"))
        data["provider_accounting_sha256"] = "0" * 64
        file.write_text(json.dumps(data), encoding="utf-8")
    refused(desk, "not what was prepared", manifest=file)


def test_the_stated_absence_of_a_boundary_removes_no_obligation(desk):
    """ES19: the statement is one field of the manifest. Documents, cases, reference work and requirements are the same without it."""
    stated = WF.prepare(desk.on().w.inputs).manifest.model_dump(mode="json")
    desk.w.inputs.standard_storage_boundary = None
    silent = WF.prepare(desk.w.inputs).manifest.model_dump(mode="json")
    changed = {k for k in stated if stated[k] != silent[k]}
    assert changed == {"standard_storage_boundary"} and stated["documents"] == silent["documents"]
    refused(desk, "standard storage boundary")


# -- J: storage -------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("broken", ["link", "lock"])
def test_a_filesystem_without_a_primitive_is_refused(desk, gate, monkeypatch, broken):
    file = desk.on().prepare()
    if broken == "link":
        def link(*a, **k):
            raise OSError("no hard links here")
        monkeypatch.setattr(os, "link", link)
        code, text = desk.run(file)
        assert code == 2 and "publication" in text and desk.launches == []
    else:
        from selfcorr.authorization import ledger as L
        from contextlib import nullcontext

        monkeypatch.setattr(L, "_os_lock", lambda *a, **k: nullcontext())
        refused(desk, "a lock was given twice", manifest=file)


# -- Q: secrets --------------------------------------------------------------------------------------------------------------------------------


def test_nothing_of_the_provider_or_the_credential_is_repeated(desk, gate, monkeypatch, tmp_path):
    import urllib.request

    monkeypatch.setenv(V.BINDING.credential_variable, V.CREDENTIAL)
    sent = []

    class Opener:
        def open(self, request, timeout):
            sent.append(request.get_header("Authorization"))
            assert request.get_method() == "GET" and timeout == P.TIMEOUT_SECONDS
            raise OSError(f"no route with {V.CREDENTIAL} to {request.full_url}")

    monkeypatch.setattr(urllib.request, "build_opener", lambda *a: Opener())
    with pytest.raises(P.ProviderUnavailable) as e:
        P.HttpsTransport(V.BINDING).get("https://provider.invalid/sim/pods/podA")
    assert sent == [f"Simulated {V.CREDENTIAL}"] and e.value.__context__ is None and e.value.__cause__ is None
    assert V.CREDENTIAL not in str(e.value) and "provider.invalid" not in str(e.value)
    desk.on(state={"leak": V.CREDENTIAL, "simState": V.CREDENTIAL})
    desk.w.inputs.monitor.transport = P.HttpsTransport(V.BINDING)
    text = refused(desk, "could not be asked: OSError")
    desk.on(state={"leak": V.CREDENTIAL, "simState": V.CREDENTIAL})
    text += refused(desk, "not running")
    assert V.CREDENTIAL not in text
    for p in desk.root.rglob("*"):
        assert not p.is_file() or V.CREDENTIAL.encode() not in p.read_bytes(), p
