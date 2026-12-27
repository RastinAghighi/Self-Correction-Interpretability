"""TV-1-P3.1: the workflow of the researcher from the saved manifest to the analysis, through ``main`` of ``scripts/tv.py``. R1: the file
that ``prepare`` writes names its documents in alphabetical order, and that was the order of execution. R2: what a provider reported to a
request that was refused before any ledger existed was forgotten. OFFLINE / SYNTHETIC: random-weight model, simulated provider.

The rate, the session and the limits are those of the approved smoke: 300 s are 67 cents, the 120 s kept for the shutdown are 27, 1,800 s
and 700 cents are the most. Every expected amount below is written out by hand."""

from __future__ import annotations

import itertools
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest

from selfcorr.authorization import researcher as A
from selfcorr.testing import tv_execution_world as W
from selfcorr.testing import tv_researcher_command as C
from selfcorr.validation.technical import runner as R
from selfcorr.validation.technical import workflow as WF

ROOT = Path(__file__).resolve().parents[2]
SMOKE = {"money_minor_units": 700, "gpu_seconds": 1800}
VALIDATION, SDPA, EAGER = "bounded_pretrained_validation / sdpa", "bounded_pretrained_generation_validation / sdpa", "bounded_pretrained_generation_validation / eager"
NEEDED = "natural-tv1-ari-1"


class Loaded(Exception):
    """The loading of a model was reached."""


@pytest.fixture(scope="module")
def base(needs_models, tmp_path_factory):
    return W.SyntheticCampaign(tmp_path_factory.mktemp("p31"), dtype="float32")


class Desk:
    """A researcher at the command line. ``again`` forgets everything except what is on disk."""

    def __init__(self, base, root, capsys, **kw):
        self.base, self.root, self.capsys, self.kw, self.n = base, root, capsys, kw, 0
        self.again()

    def again(self, **machine):
        self.w = C.world(self.root, machine, base=self.base, **self.kw)
        self.later = getattr(self, "later", 0) + 20                  # minutes: the calendar goes on, whatever the clock of a machine says
        p, late = self.w.w.provider, timedelta(minutes=self.later)
        p.now = self.w.inputs.clock = lambda: W.SimulatedProvider.now(p) + late
        return self

    def __call__(self, *argv):
        self.capsys.readouterr()
        code = C.command(self.w.inputs)([argv[0], "--phase", "TV-1", *map(str, argv[1:])])
        got = self.capsys.readouterr()
        return code, got.out + got.err

    def prepare(self):
        self.n += 1
        out = self.root / f"prepared-{self.n}"
        assert self("prepare", "--out", out)[0] == 0
        return out / "run_manifest.json"

    def run(self, manifest, *more):
        return self("run", "--manifest", manifest, "--execute", *more)

    @property
    def recorded(self):
        """(machine, seconds, cents) as they are on disk, read without the code under test."""
        return [(d["allocation_id"], d["allocated_seconds"], d["billed_minor_units"]) for d in (
            json.loads(p.read_text(encoding="utf-8")) for p in sorted((self.w.workspace / "consumption").glob("*.json")))]

    @property
    def launches(self):
        return sorted((self.w.workspace / "launches").glob("xplan_*.json"))


@pytest.fixture
def desk(base, tmp_path, capsys):
    return Desk(base, tmp_path, capsys, primary=SMOKE)


@pytest.fixture
def unloaded(needs_torch, monkeypatch):
    import torch

    monkeypatch.setattr(R.TechnicalRunner, "_load", lambda *a, **k: pytest.fail("a model was loaded"))
    monkeypatch.setattr(torch.nn.Module, "__call__", lambda *a, **k: pytest.fail("a forward was run"))


def executed(w):
    """The cases in the order in which the ledger admitted them, each once, from the durable records."""
    home, out = w.workspace / "accounting", []
    events = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(home.glob("campaign-*/event-*.json"))]
    for e in events:
        if e["kind"] == "reserve":
            d = json.loads((home / "technical" / e["execution_id"] / f"reserve-{e['record']:06d}.json").read_text(encoding="utf-8"))
            out += [u["unit"]["slot"]["case_id"] for u in d["detail"].get("units", ())]
    return list(dict.fromkeys(out))


def result_of(text):
    return json.JSONDecoder().raw_decode(text, text.index('{\n "cases"'))[0]


def figures(report):
    """Everything charged except bytes: records hold paths and ids, whose lengths differ between two directories."""
    def rest(x):
        return {k: rest(v) for k, v in x.items() if k != "storage_bytes"} if isinstance(x, dict) else x

    return {k: rest(report["resources"][k]) for k in ("attempts", "states", "primary", "retry_reserve", "references", "overhead")}


# -- scenario A: prepare, end of the process, run, end of the process, analyze -----------------------------------------------------------


def test_three_processes_prepare_execute_and_analyze(base, needs_models, tmp_path):
    """The real command, a new process for each step, all 34 executed cases, compared with the workflow on the object in memory."""
    root, env = tmp_path / "x", {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}

    def step(*argv):
        r = subprocess.run([sys.executable, "-m", "selfcorr.testing.tv_researcher_command", str(root), '{"machine": "A"}', argv[0], "--phase", "TV-1", *map(
            str, argv[1:])], capture_output=True, text=True, env=env, timeout=600)
        return r.returncode, r.stdout + r.stderr

    code, text = step("prepare", "--out", root / "m")
    assert code == 0 and "synthetic" in text and "COMPLETE" in text and "a model is loaded" not in text
    file = root / "m" / "run_manifest.json"
    assert list(json.loads(file.read_text(encoding="utf-8"))["documents"]) == [EAGER, SDPA, VALIDATION]      # the order that misled
    code, text = step("run", "--manifest", file, "--execute")
    assert code == 0 and "OFFLINE / SYNTHETIC" in text and text.count("a model is loaded") == 3, text[-2000:]
    done = result_of(text)
    assert done["stopped"] is None and len(done["cases"]) == 34 and set(done["cases"].values()) == {"completed"}
    code, text = step("analyze", "--out", root / "a")
    assert code == 0 and "a model is loaded" not in text, text[-2000:]
    a = json.loads((root / "a" / "analysis.json").read_text(encoding="utf-8"))
    assert (a["state"], a["open_incidents"], a["scientific_execution"]) == ("complete", 0, "NO-GO") and "SYNTHETIC" in a["banner"]
    from selfcorr.testing.tv_researcher_world import ResearcherWorld

    m = ResearcherWorld(base, tmp_path / "memory", rate=800)
    direct = m.run()
    b = m.analyze()
    assert direct["cases"] == done["cases"] and b["state"] == "complete" and figures(a) == figures(b)
    assert {k: v["status"] for k, v in a["cases"].items()} == {k: v["status"] for k, v in b["cases"].items()}
    there = type("There", (), {"workspace": root / "workspace"})
    assert executed(there) == executed(m) and executed(m)[0] == NEEDED


# -- scenario B: the order of a file means nothing ----------------------------------------------------------------------------------------


def rewritten(file, name, order=None, **kw):
    data = json.loads(file.read_text(encoding="utf-8"))
    if order is not None:
        data["documents"] = {k: data["documents"][k] for k in order}
    if name == "reversed everywhere":
        turn = lambda x: {k: turn(x[k]) for k in reversed(list(x))} if isinstance(x, dict) else x
        data = turn(data)
    out = file.with_name(re.sub(r"\W", "_", name) + ".json")
    out.write_text(json.dumps(data, **kw), encoding="utf-8")
    return out


def test_every_representation_has_the_same_schedule(base, tmp_path, capsys, unloaded):
    d = Desk(base, tmp_path, capsys)
    file, original = d.prepare(), WF.prepare(d.w.inputs).manifest
    want = WF.schedule(d.w.inputs, original)
    assert [k for k, _ in want] == [VALIDATION, SDPA, EAGER] and want[0][1][0] == NEEDED
    ways = [rewritten(file, f"p{i}", order, indent=i or None) for i, order in enumerate(itertools.permutations([EAGER, SDPA, VALIDATION]))]
    ways += [file, rewritten(file, "reversed everywhere"), rewritten(file, "sorted", sort_keys=True, separators=(",", ":"))]
    for f in ways:
        m = WF.RunManifest.model_validate_json(f.read_text(encoding="utf-8"))
        assert m.sha256 == original.sha256 and WF.schedule(d.w.inputs, m) == want, f.name
        d.w.inputs.documents = {k: d.w.inputs.documents[k] for k in m.documents}         # the inputs of a caller mean as little
        assert WF.schedule(d.w.inputs, m) == want
        code, text = d("run", "--manifest", f)                       # without --execute: admitted, and nothing starts
        assert code == 2 and "ADMITTED" in text and "--execute" in text
    assert d.launches == [] and d.recorded == []


def names(schedule):
    return [c for _, cases in schedule for c in cases]


def test_the_schedule_follows_the_dependencies_and_no_names(base, tmp_path, unloaded):
    """Every case after everything it needs, from any state in which completed work was successful."""
    from selfcorr.testing.tv_researcher_world import ResearcherWorld

    w = ResearcherWorld(base, tmp_path)
    m = w.prepare().manifest
    every = names(WF.schedule(w.inputs, m))
    assert len(every) == len(set(every)) == 34
    for i, c in enumerate(every):
        assert WF._needs(w.inputs, c) <= set(every[:i])
        rest = names(WF.schedule(w.inputs, m, set(every[:i])))
        assert sorted(rest) == sorted(every[i:]) and all(WF._needs(w.inputs, x) <= {*every[:i], *rest[:k]} for k, x in enumerate(rest))
    # other names, and a cut in which two documents need each other: three sessions instead of a refusal
    chain = [NEEDED, "no-capture-tv1-ari-1", "greedy-tv1-ari-1"]
    cut = {"z": [NEEDED, chain[2]], "a": [chain[1]]}
    d = next(iter(m.documents.values()))
    crossed = m.model_copy(update={"documents": {k: d.model_copy(update={"case_ids": tuple(v)}) for k, v in cut.items()}})
    inputs = w.make(plan=w.inputs.plan.model_copy(update={"cases": tuple(c.model_copy(update={"depends_on": (chain[1],)}) if c.case_id == chain[2] else c
                                                                         for c in w.inputs.plan.cases)}))
    for docs in (crossed, crossed.model_copy(update={"documents": dict(reversed(crossed.documents.items()))})):
        assert WF.schedule(inputs, docs) == [("z", [chain[0]]), ("a", [chain[1]]), ("z", [chain[2]])]


def test_a_schedule_that_cannot_be_met_starts_no_session(desk, unloaded):
    """The document with the natural cases is not there, or what it produced was not successful."""
    w = desk.w
    del w.inputs.documents[VALIDATION]
    code, text = desk.run(desk.prepare())
    assert code == 2 and "prerequisites" in text and f"no successful result of {NEEDED}" in text and desk.launches == []
    m = desk.again().w.prepare().manifest
    every = set(names(WF.schedule(desk.w.inputs, m)))
    with pytest.raises(WF.WorkflowRefused, match="no-capture-tv1-ari-1: no successful result of natural-tv1-ari-1"):
        WF.schedule(desk.w.inputs, m, {NEEDED}, set())
    assert WF.schedule(desk.w.inputs, m, every, set()) == []         # finished work is finished, whatever it showed
    first = m.documents[SDPA]
    twice = m.model_copy(update={"documents": {**m.documents, "again": first}})
    with pytest.raises(WF.WorkflowRefused, match="more than one document"):
        WF.schedule(desk.w.inputs, twice)


def test_a_changed_file_is_refused_and_a_continued_one_repeats_nothing(base, tmp_path, capsys, monkeypatch):
    """The process ends between two sessions. The same execution in another file representation goes on where it stopped."""
    d = Desk(base, tmp_path, capsys)
    file, launch = d.prepare(), WF._launch
    data = json.loads(file.read_text(encoding="utf-8"))
    data["documents"][SDPA]["case_ids"] = data["documents"][SDPA]["case_ids"][:-1]
    (bad := file.with_name("changed.json")).write_text(json.dumps(data), encoding="utf-8")
    code, text = d.run(bad)
    assert code == 2 and "not what was prepared" in text and d.launches == []

    def ends(inputs, ws, manifest, name):
        if name != VALIDATION:
            raise W.Killed
        return launch(inputs, ws, manifest, name)

    monkeypatch.setattr(WF, "_launch", ends)
    with pytest.raises(W.Killed):
        d.run(file)
    monkeypatch.setattr(WF, "_launch", launch)
    before = executed(d.w)
    assert len(before) == 20
    code, text = d.again().run(rewritten(file, "turned", [SDPA, VALIDATION, EAGER], indent=7))
    again = result_of(text)
    assert code == 0 and len(again["launches"]) == 2 and len(again["cases"]) == 14 and not set(again["cases"]) & set(before)
    code, _ = d.again()("analyze")
    assert code == 0 and len(d.launches) == 3
    code, text = d.again().run(file)
    assert code == 0 and result_of(text)["launches"] == [] and len(d.launches) == 3


# -- scenarios C and D: what a refused machine cost ------------------------------------------------------------------------------------------

BILL = dict(bill=650, notices=None, allocated_seconds=None)


def asked(d, manifest):
    """One request; whether a session was paid for, and its text. The loading of a model ends it."""
    try:
        code, text = d.run(manifest)
    except Loaded:
        return "loading", ""
    return code, text


@pytest.fixture
def gate(monkeypatch):
    def stop(*a, **k):
        raise Loaded

    monkeypatch.setattr(R.TechnicalRunner, "_load", stop)


@pytest.mark.parametrize("a, known, said", [
    (BILL, (None, 650), "money_minor_units: 744"),
    (dict(seconds=1500, bill=None, billed_minor_units=None), (1500, None), "gpu_seconds: 1920")], ids=["bill", "clock"])
def test_a_refused_machine_and_its_replacement(desk, unloaded, a, known, said):
    """650 + 67 + 27 = 744 of 700 cents; 1,500 + 300 + 120 = 1,920 of 1,800 s. The first machine never comes back."""
    file = desk.prepare()
    assert desk.recorded == []
    code, text = desk.again(machine="A", **a).run(file)
    assert code == 2 and "refused before anything was loaded" in text
    assert desk.recorded == [("A", *known)] and desk.launches == []
    code, text = desk.again(machine="B", bill=0).run(file)
    assert code == 2 and said in text, text
    assert desk.recorded == [("A", *known)]


def test_two_real_processes_on_two_machines(needs_models, tmp_path):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}

    def step(machine, *argv):
        r = subprocess.run([sys.executable, "-m", "selfcorr.testing.tv_researcher_command", str(tmp_path / "x"), json.dumps({"primary": SMOKE, **machine}),
                            argv[0], "--phase", "TV-1", *map(str, argv[1:])], capture_output=True, text=True, env=env, timeout=300)
        assert "a model is loaded" not in r.stdout
        return r.returncode, r.stdout + r.stderr

    file = tmp_path / "x" / "m" / "run_manifest.json"
    assert step({"machine": "A"}, "prepare", "--out", file.parent)[0] == 0
    code, text = step({"machine": "A", **BILL}, "run", "--manifest", file, "--execute")
    assert code == 2 and "refused before anything was loaded" in text
    code, text = step({"machine": "B", "bill": 0}, "run", "--manifest", file, "--execute")
    assert code == 2 and "744" in text


@pytest.mark.parametrize("machines, last", [
    ([606], "loading"), ([607], "701"), ([650], "744"), ([310, 300], "704"), ([310, 296], "loading"), ([310, 297], "701")])
def test_exact_boundaries(desk, gate, machines, last):
    """What the refused machines cost + 67 + 27 against 700. ``loading``: the capacity of a session fits exactly. Whether an operation
    then fits is another question, which the ledger asks for each one."""
    file = desk.prepare()
    for i, bill in enumerate(machines):
        code, text = asked(desk.again(machine=f"A{i}", bill=bill, notices=None), file)
        assert code == 2 and "refused before anything was loaded" in text
    assert sum(x[2] for x in desk.recorded) == sum(machines)
    code, text = asked(desk.again(machine="B", bill=0), file)
    assert code == "loading" if last == "loading" else code == 2 and f"money_minor_units: {last}" in text


def test_the_same_machine_is_never_charged_twice(desk, gate):
    """310, again, less, more, then complete and admitted: 340 in all, and the session beside it."""
    file = desk.prepare()
    for bill in (310, 310, 300, 340, 340):
        assert asked(desk.again(machine="A", bill=bill, notices=None, allocated_seconds=None), file)[0] == 2
    assert desk.recorded == [("A", None, 310), ("A", None, 340)]
    assert asked(desk.again(machine="A", seconds=100, bill=340), file)[0] == "loading"
    assert desk.recorded == [("A", None, 310), ("A", None, 340), ("A", 100, 340)]
    a = WF.analyze(desk.again(machine="B", bill=0).w.inputs)
    charged = a["resources"]["resources"]["pools"]["primary"]["charged"]
    assert (charged["gpu_seconds"], charged["money_minor_units"]) == (100, 340)          # the session ended where it began
    assert asked(desk.again(machine="B", bill=266), file)[0] == "loading"                # 340 + 266 + 67 + 27 = 700
    assert asked(desk.again(machine="B", bill=267), file)[0] == 2


def test_a_reported_cost_survives_the_settlement_of_a_session(desk, gate):
    """A is refused at 400 and then works; its session is charged with what the machine cost, not beside it."""
    file = desk.prepare()
    asked(desk.again(machine="A", seconds=600, bill=400, notices=None), file)
    assert asked(desk.again(machine="A", seconds=600, bill=400), file)[0] == "loading"
    code, text = asked(desk.again(machine="B", bill=207), file)
    assert code == 2 and "money_minor_units: 701" in text


@pytest.mark.parametrize("machine", [None, "changes"])
def test_an_unidentified_machine_is_charged_to_nothing_and_admitted_to_nothing(desk, unloaded, machine):
    file = desk.prepare()
    p = desk.again(machine=machine, bill=650).w.w.provider
    if machine:
        found = iter("XYXYXY")
        p.allocation = lambda: next(found)
    code, text = desk.run(file)
    assert code == 2 and "650 minor units of an unidentified machine are charged to nothing" in text and desk.recorded == []


def test_a_source_that_fails_takes_nothing_with_it_and_is_asked_once(desk, unloaded):
    file = desk.prepare()
    p = desk.again(machine="A", bill=650).w.w.provider
    count = {"read": 0, "events": 0, "allocation": 0}
    read, allocation = p.read, p.allocation

    def broken():
        count["events"] += 1
        raise ConnectionError("no notices")

    p.events = broken
    p.read = lambda: (count.update(read=count["read"] + 1), read())[1]
    p.allocation = lambda: (count.update(allocation=count["allocation"] + 1), allocation())[1]
    code, text = desk.run(file)
    assert code == 2 and "ConnectionError" in text and desk.recorded == [("A", 0, 650)]
    assert count == {"read": 1, "events": 1, "allocation": 2}        # one look: the machine is identified before and after it


EARLY = {
    "no manifest": lambda d: None, "no quotation": lambda d: setattr(d.w.inputs, "quote", None),
    "no model files": lambda d: setattr(d.w.inputs, "model_dir", None), "no output": lambda d: setattr(d.w.inputs, "output", None),
    "another implementation": lambda d: setattr(d.w.inputs, "synthetic_commit", "f" * 40),
    "criteria withdrawn": lambda d: [A.withdraw(ws := A.load_workspace(d.w.workspace), "decisions", x.decision.reconciliation_id, "test")
                                     for x in A.load_workspace(d.w.workspace).decisions()],
    "an error while preparing": lambda d: setattr(d.w.inputs, "phase", "TV-5"),
    "the ledger cannot open": lambda d: (d.w.workspace / "accounting" / "campaign-tvc-synthetic").mkdir() or (
        d.w.workspace / "accounting" / "campaign-tvc-synthetic" / "campaign.json").write_text("{", encoding="utf-8")}


@pytest.mark.parametrize("why", list(EARLY))
def test_every_early_refusal_keeps_the_cost(desk, unloaded, why):
    file = desk.prepare()
    EARLY[why](desk.again(machine="A", bill=650))
    code, _ = desk("run", "--execute") if why == "no manifest" else desk.run(file)
    assert code == 2 and desk.recorded == [("A", 0, 650)]


@pytest.mark.parametrize("bill, end", [(566, "loading"), (567, 2)])
def test_fixed_charges_of_the_first_quotation_stay(desk, gate, bill, end):
    """A costs 40 for its start before its clock runs. B is offered without such a charge: 40 + 566 + 67 + 27 = 700."""
    desk.again(machine="A", bill=0)
    desk.w.inputs.quote = desk.w.w.quote.model_copy(update={"startup_minor_units": 40})
    first = desk.prepare()
    desk.w.w.provider.notices = None
    assert asked(desk, first)[0] == 2 and desk.recorded == [("A", 0, 0)]
    file = desk.again(machine="B", bill=bill).prepare()
    assert asked(desk, file)[0] == end


def told(d, file):
    return d.run(file)[1]


@pytest.mark.parametrize("wrong", [{"currency": "EUR", "startup_minor_units": 65000}, {"startup_minor_units": 600}], ids=["unacceptable", "not reviewed"])
def test_a_wrong_quotation_is_no_consumption(desk, gate, wrong):
    """Nobody reported these charges. What the machine reported stays; the rest is unresolved until the right quotation is there."""
    file = desk.prepare()
    desk.again(machine="A", bill=5)
    desk.w.inputs.quote = desk.w.w.quote.model_copy(update=wrong)
    assert asked(desk, file)[0] == 2 and desk.recorded == [("A", 0, 5)]
    assert "fixed charges of" in told(desk, file)
    kept = json.loads((desk.w.workspace / "consumption" / "000000.json").read_text(encoding="utf-8"))
    assert kept["fixed_minor_units"] is None and kept["unresolved"] == ["fixed_minor_units"]
    assert asked(desk.again(machine="A", bill=5), file)[0] == "loading"


def test_a_copied_workspace_is_no_place_for_a_cost(desk, unloaded):
    """The original would never see it, so nobody may believe that it was accounted for."""
    file, original = desk.prepare(), desk.w.workspace
    copy = desk.root / "copy"
    shutil.copytree(original, copy)
    desk.again(machine="A", bill=650).w.inputs.workspace = copy
    desk.w.w.provider.read = lambda: pytest.fail("the provider was asked")
    code, text = desk.run(file)
    assert code == 2 and "what this machine cost is unresolved" in text and "copy or a moved history" in text and not list((copy / "consumption").iterdir())


@pytest.mark.parametrize("bill, end", [(824, "loading"), (825, 2)])
def test_a_bill_that_a_reservation_covered_survives_the_end_of_the_process(base, tmp_path, capsys, monkeypatch, bill, end):
    """A bills 82 while its first operation runs: exactly what is reserved, so nothing is beyond the charges. The process ends after the
    commitment, which returns a part of the reservation, and B takes over: 82 + 824 + 67 + 27 = 1,000."""
    d = Desk(base, tmp_path, capsys, primary={"money_minor_units": 1000, "gpu_seconds": 6000})
    file, close, load = d.prepare(), R.TechnicalRunner.close, R.TechnicalRunner._load
    d.again(machine="A", bill=0)

    def fault(point):
        if point == "generated":
            d.w.w.provider.billed = 82
        if point == "after_commit":
            raise W.Killed

    d.w.inputs.fault = fault
    monkeypatch.setattr(R.TechnicalRunner, "close", lambda self: setattr(self.ledger, "_session", None))
    with pytest.raises(W.Killed):
        d.run(file)
    monkeypatch.setattr(R.TechnicalRunner, "close", close)
    monkeypatch.setattr(R.TechnicalRunner, "_load", lambda *a, **k: (_ for _ in ()).throw(Loaded()))
    d.again(machine="B", bill=bill)
    try:
        code, text = d.run(file, "--take-over", "the process has ended")
    except Loaded:
        code, text = "loading", ""
    assert code == end and (end == "loading" or "1001" in text), text


@pytest.mark.parametrize("without", ["accounting", "accounting/identity.json", "workspace.json"])
def test_a_part_of_a_copy_says_that_the_cost_is_unresolved(desk, unloaded, without):
    file, copy = desk.prepare(), desk.root / "copy"
    shutil.copytree(desk.w.workspace, copy)
    gone = copy / without
    shutil.rmtree(gone) if gone.is_dir() else gone.write_text("{", encoding="utf-8")
    desk.again(machine="A", bill=650).w.inputs.workspace = copy
    code, text = desk.run(file)
    assert code == 2 and "unresolved consumption: 0 s and 650 minor units on allocation A" in text and "counts nowhere until" in text


def test_a_record_that_is_written_meanwhile_is_not_missing(needs_torch, tmp_path, monkeypatch):
    from datetime import datetime, timezone

    ws = A.initialize_workspace(tmp_path / "ws", "test researcher", purpose="synthetic_test")
    kw = dict(plan_sha256="0" * 64, at=datetime.now(timezone.utc))
    A.record_consumption(ws.directory, allocation_id="A", figures=dict.fromkeys(A.FIGURES, 1), **kw)
    read, once = A.T._json, [1]

    def slow(path):
        if path.parent.name == "consumption" and once:
            once.clear()
            A.record_consumption(ws.directory, allocation_id="B", figures=dict.fromkeys(A.FIGURES, 2), **kw)
        return read(path)

    monkeypatch.setattr(A.T, "_json", slow)
    assert len(ws.consumption("0" * 64)) in (1, 2) and len(ws.consumption("0" * 64)) == 2


def test_a_history_that_cannot_be_used_still_learns_the_cost(desk, unloaded):
    """Damaged while A is asked, restored for B."""
    file, identity = desk.prepare(), desk.w.workspace / "accounting" / "identity.json"
    good = identity.read_bytes()
    desk.again(machine="A", bill=650)
    identity.write_text("{", encoding="utf-8")
    code, text = desk.run(file)
    assert code == 2 and "unresolved consumption: 0 s and 650 minor units on allocation A is written down in" in text
    identity.write_bytes(good)
    code, text = desk.again(machine="B", bill=0).run(file)
    assert code == 2 and "744" in text


def test_what_cannot_be_written_down_stays_unresolved_and_lost_records_refuse(desk, unloaded, monkeypatch):
    file = desk.prepare()
    desk.again(machine="A", bill=650)
    with monkeypatch.context() as m:
        m.setattr(A, "record_consumption", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
        code, text = desk.run(file)
        assert code == 2 and "unresolved consumption: 0 s and 650 minor units on allocation A" in text and "disk full" in text
    assert desk.run(file)[0] == 2 and len(desk.recorded) == 1
    record = desk.w.workspace / "consumption" / "000000.json"
    good = record.read_bytes()
    for bad in (None, good.replace(b"650", b"-65"), good.replace(b'"allocation_id":"A"', b'"allocation_id":null'), b"{"):
        record.unlink()
        if bad is not None:
            assert bad != good
            record.write_bytes(bad)
        code, text = desk.again(machine="B", bill=0).run(file)
        assert code == 2 and ("recorded consumption" in text or "record of consumption" in text or "000000.json" in text), text
        record.write_bytes(good)


def test_without_a_history_the_provider_is_not_asked(desk, unloaded):
    file = desk.prepare()
    desk.w.inputs.workspace = None
    desk.w.w.provider.read = desk.w.w.provider.events = lambda: pytest.fail("the provider was asked, and nobody could keep its answer")
    code, text = desk.run(file)
    assert code == 2 and "what this machine cost is unresolved" in text


# -- scenario E: no side effects ----------------------------------------------------------------------------------------------------------------


def content(place):
    return {p.relative_to(place).as_posix(): p.read_bytes() for p in place.rglob("*") if p.is_file()}


def test_looking_is_free(desk, unloaded):
    """prepare, analyze and run without --execute on a machine that already cost something."""
    file = desk.prepare()
    desk.again(machine="A", bill=650)
    before = content(desk.w.workspace), content(desk.w.output)
    desk.prepare()
    assert desk("run", "--manifest", file)[0] == 2 and desk("run")[0] == 2 and desk("analyze")[0] == 1
    assert (content(desk.w.workspace), content(desk.w.output)) == before


def test_an_analysis_charges_nothing(desk, gate):
    file = desk.prepare()
    asked(desk.again(machine="A", bill=300), file)
    first = WF.analyze(desk.w.inputs)["resources"]
    again = WF.analyze(desk.again(machine="A", bill=600).w.inputs)["resources"]
    assert first["resources"]["pools"] == again["resources"]["pools"] and first["overhead"] == again["overhead"]
    assert desk.recorded == [("A", 0, 300)]


def test_a_real_workspace_without_an_anchor_learns_the_cost_and_a_wrong_one_does_not(needs_torch, tmp_path, monkeypatch):
    """The provider is simulated, so the real mode refuses it in every case; only what is kept differs."""
    a = A.initialize_workspace(tmp_path / "a", "test researcher")
    p = W.SimulatedProvider()
    C.answers(p, "A", bill=650)
    inputs = WF.tv1_inputs(workspace=a.directory)
    inputs.monitor = p
    with pytest.raises(WF.WorkflowRefused, match="only the reviewed monitor"):
        WF.run(inputs, None, execute=True)
    assert [d["billed_minor_units"] for d in a.consumption(inputs.configuration.plan_sha256)] == [650] and a.consumption("0" * 64) == []
    monkeypatch.setattr(A, "accounting_anchor", lambda: "f" * 32)
    C.answers(p, "B", bill=900)
    with pytest.raises(WF.WorkflowRefused, match="was not asked"):
        WF.run(inputs, None, execute=True)
    assert len(a.consumption(inputs.configuration.plan_sha256)) == 1
