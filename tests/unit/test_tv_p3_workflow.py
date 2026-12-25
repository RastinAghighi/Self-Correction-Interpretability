"""TV-1-P3: prepare, explicit launch, analysis. Positive and refused paths through the production workflow on a miniature.
OFFLINE / SYNTHETIC: random-weight model and simulated provider; nothing here validates a real model."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest

from selfcorr.authorization import researcher as A
from selfcorr.testing import tv_execution_world as W
from selfcorr.testing.tv_qualification_world import numerical_defect
from selfcorr.testing.tv_researcher_world import ResearcherWorld, with_defect
from selfcorr.validation.technical import runner as R
from selfcorr.validation.technical import workflow as WF
from selfcorr.validation.technical.execution import PretrainedExecutionPlan

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def base(needs_models, tmp_path_factory):
    return W.SyntheticCampaign(tmp_path_factory.mktemp("p3w"), dtype="float32")


@pytest.fixture
def w(base, tmp_path):
    return ResearcherWorld(base, tmp_path, eager=False)


@pytest.fixture
def untouched(needs_torch, monkeypatch):
    """Fails when a model is loaded or a forward runs."""
    import torch

    monkeypatch.setattr(R.TechnicalRunner, "_load", lambda *a, **k: pytest.fail("a model was loaded"))
    monkeypatch.setattr(torch.nn.Module, "__call__", lambda *a, **k: pytest.fail("a forward was run"))


def nothing_happened(w):
    assert not list((w.workspace / "launches").iterdir())
    assert [p.name for p in (w.workspace / "accounting").iterdir()] == ["identity.json"]
    assert not list(w.output.iterdir())


# -- what starts nothing


def test_import_prepare_and_analyze_start_nothing(w, untouched):
    ready = w.prepare()
    assert ready.complete and ready.report["permits"] == [] and ready.report["admission_now"] == []
    assert w.analyze()["state"] == "incomplete"
    nothing_happened(w)


@pytest.mark.parametrize("execute", [False, 1, "yes", None])
def test_only_an_explicit_start_starts(w, untouched, execute):
    manifest = w.prepare().manifest
    with pytest.raises(WF.NotRequested):
        w.run(manifest, execute=execute)
    nothing_happened(w)


def test_the_preparation_is_reproducible(w):
    assert w.prepare().manifest.sha256 == w.prepare().manifest.sha256


def _gone(w, name):
    setattr(w.inputs, name, None)


CHANGES = {
    "no model files": lambda w: _gone(w, "model_dir"),
    "no tokenizer files": lambda w: _gone(w, "tokenizer_dir"),
    "no quotation": lambda w: _gone(w, "quote"),
    "no storage decision": lambda w: _gone(w, "standard_storage_boundary"),
    "no output": lambda w: _gone(w, "output"),
    "no machine looked at": lambda w: _gone(w, "device"),
    "no workspace": lambda w: _gone(w, "workspace"),
    "another price": lambda w: setattr(w.inputs, "quote", W.QUOTE.model_copy(update={"hourly_minor_units": 99})),
    "a price above the limit": lambda w: setattr(w.inputs, "quote", W.QUOTE.model_copy(update={"hourly_minor_units": 10_000})),
    "another implementation": lambda w: setattr(w.inputs, "synthetic_commit", "f" * 40),
    "another storage configuration": lambda w: setattr(w.inputs, "storage_config", type(w.inputs.storage_config)(block_rows=2, shard_max_bytes=64 << 10)),
    "another resource policy": lambda w: setattr(w.inputs, "policy", W.mini_resources(w.w, primary={"money_minor_units": 100_000})),
    "a removed case": lambda w: w.inputs.documents.update({k: type(d).model_validate(
        {**d.model_dump(mode="json"), "case_ids": list(d.case_ids[:-1])}) for k, d in list(w.inputs.documents.items())[:1]}),
    "shutdown not armed": lambda w: setattr(w.w.provider, "armed", False),
    "shutdown unknown": lambda w: setattr(w.w.provider, "armed", None),
    "no time until the shutdown": lambda w: setattr(w.w.provider, "shutdown_after", 60.0),
    "unknown machine": lambda w: setattr(w.w.provider, "machine", None),
    "no notices": lambda w: setattr(w.w.provider, "notices", None),
    "too little memory": lambda w: setattr(w.w.provider, "host", 1),
}


@pytest.mark.parametrize("change", list(CHANGES))
def test_whatever_is_missing_or_changed_prevents_the_start(w, untouched, change):
    manifest = w.prepare().manifest
    CHANGES[change](w)
    with pytest.raises(WF.WorkflowRefused, match="before anything was loaded"):
        w.run(manifest)
    w.inputs.output = w.output
    nothing_happened(w)


def test_a_changed_model_file_is_found(base, tmp_path, untouched):
    import shutil

    w = ResearcherWorld(base, tmp_path, eager=False)
    manifest = w.prepare().manifest
    copy = tmp_path / "files"
    shutil.copytree(w.inputs.model_dir, copy)
    weights = next(copy.glob("*.safetensors"))
    data = bytearray(weights.read_bytes())
    data[-1] ^= 1
    weights.write_bytes(data)
    w.inputs.model_dir = copy
    with pytest.raises(WF.WorkflowRefused, match="model_files"):
        w.run(manifest)
    nothing_happened(w)


def test_criteria_come_before_the_first_observation(base, tmp_path, untouched):
    w = ResearcherWorld(base, tmp_path, criteria=False, eager=False)
    with pytest.raises(WF.WorkflowRefused, match="approves exactly the current criteria"):
        w.run()
    item = w.approve()
    A.withdraw(A.load_workspace(w.workspace), "decisions", item.decision.reconciliation_id, "withdrawn")
    with pytest.raises(WF.WorkflowRefused, match="approval of the criteria"):
        w.run()
    w.approve(explanation="no", outcome="rejected")
    with pytest.raises(WF.WorkflowRefused, match="rejected"):
        w.run()
    nothing_happened(w)


# -- modes


def test_a_real_workspace_executes_no_synthetic_document_and_the_reverse(w, tmp_path, untouched):
    manifest = w.prepare().manifest
    A.initialize_workspace(tmp_path / "real", "test researcher")
    w.inputs.workspace = tmp_path / "real"
    with pytest.raises(WF.WorkflowRefused, match="accounting"):
        w.run(manifest)
    real = WF.tv1_inputs(workspace=w.workspace)
    assert "does not execute these documents" in WF.prepare(real).report["missing"]["accounting history"]


def test_a_manifest_cannot_change_its_mode(w):
    data = w.prepare().manifest.model_dump(mode="json")
    with pytest.raises(ValueError):
        WF.RunManifest.model_validate({**data, "synthetic": False})
    with pytest.raises(ValueError):
        WF.RunManifest.model_validate({**data, "execution_mode": "managed"})
    k = next(iter(data["documents"]))
    with pytest.raises(ValueError):
        WF.RunManifest.model_validate({**data, "documents": {k: {**data["documents"][k], "execution_mode": None}}})


def test_the_real_phase_is_blocked_here(tmp_path, untouched):
    (tmp_path / "out").mkdir()
    A.initialize_workspace(tmp_path / "ws", "test researcher")
    inputs = WF.tv1_inputs(workspace=tmp_path / "ws", output=tmp_path / "out", standard_storage_boundary=WF.NO_BOUNDARY)
    ready = WF.prepare(inputs)
    assert not ready.complete and all(type(d) is PretrainedExecutionPlan for d in ready.manifest.documents.values())
    q = ready.report["requirements"]
    assert (q["cases"], q["required"], q["target"], q["operations"], q["sampled_tokens"]) == (33, 31, 2, 30, 580)
    p = q["limits"]["primary"]
    assert (p["gpu_seconds"], p["money_minor_units"], p["storage_bytes"], p["metadata_bytes"]) == (1800, 700, 6 << 30, 966_367_641)
    assert {"model files", "tokenizer files", "machine", "price quotation", "accounting history"} <= set(ready.report["missing"])
    with pytest.raises(WF.WorkflowRefused):
        WF.run(inputs, ready.manifest, execute=True)
    assert WF.analyze(inputs)["state"] == "blocked"


def test_a_later_phase_has_no_workflow(w):
    w.inputs.phase = "TV-5"
    with pytest.raises(WF.WorkflowRefused, match="no such phase"):
        WF.prepare(w.inputs)


# -- execution


@pytest.fixture(scope="module")
def completed(base, tmp_path_factory):
    """(world, manifest, what was told before the start, result, analysis) of one complete synthetic run."""
    w = ResearcherWorld(base, tmp_path_factory.mktemp("complete"))
    manifest, said = w.prepare().manifest, []
    return w, manifest, said, w.run(manifest, say=said.append), w.analyze()


def test_the_complete_workflow(completed):
    w, manifest, said, result, a = completed
    assert result["stopped"] is None and set(result["cases"].values()) == {"completed"} and len(result["launches"]) == 3
    for text in ("phase:", "mode:            synthetic", "model:", "cases:", "expenditure:", "hardware:", "output:", "ADMITTED", "OFFLINE / SYNTHETIC"):
        assert text in said[0]
    assert a["state"] == "complete" and a["open_incidents"] == 0 and a["permits"] == [] and a["scientific_execution"] == "NO-GO"
    assert a["qualification"]["verdict"] == "none"               # one synthetic phase qualifies nothing
    assert a["resources"]["primary"]["charged"]["generated_tokens"] == 580
    assert not any(d["cryptographically_verified"] for d in a["decisions"])
    launch = next(p for p in (w.workspace / "launches").glob("xplan_*.json"))
    assert json.loads(launch.read_text(encoding="utf-8"))["manifest_sha256"] == manifest.sha256
    with pytest.raises(WF.WorkflowRefused, match="before the first observation"):
        w.approve(explanation="later")


def test_finished_work_is_never_repeated(completed):
    w, manifest, _, _, before = completed
    launches = len(list((w.workspace / "launches").iterdir()))
    assert w.run(manifest)["launches"] == [] and len(list((w.workspace / "launches").iterdir())) == launches
    after = w.analyze()
    assert {k: after["resources"][k] for k in ("events", "attempts", "primary", "retry_reserve")} == {
        k: before["resources"][k] for k in ("events", "attempts", "primary", "retry_reserve")}


@pytest.mark.parametrize("area", ["results/operations", "results/references", "store/records", "store/indexes", "store/shards", "store/journal"])
def test_changed_evidence_is_never_a_success(completed, area):
    w, manifest = completed[:2]
    for p in (x := [f for f in sorted((w.output / area).rglob("*")) if f.is_file()])[::max(len(x) // 3, 1)]:
        good = p.read_bytes()
        bad = bytearray(good)
        at = next((i for i in range(len(bad) // 2, len(bad)) if p.suffix != ".json" or chr(bad[i]).isdigit()), len(bad) // 2)
        bad[at] ^= 1
        p.write_bytes(bad)
        try:
            assert w.analyze()["state"] == "blocked", p.name
            with pytest.raises(Exception):
                w.run(manifest)
        finally:
            p.write_bytes(good)


def test_a_wrong_result_is_a_failure_that_no_decision_passes(w, monkeypatch):
    with_defect(monkeypatch.setattr, numerical_defect(0.05, rows=1))
    w.run()
    a = w.analyze()
    assert a["state"] in ("failed", "investigation open") and a["open_incidents"] > 0
    with pytest.raises(WF.WorkflowRefused, match="open incident"):
        w.run()
    for route in ("completed_retry", "force_pass"):
        with pytest.raises(Exception):
            WF.decide_incident(w.inputs, a["incidents"][0]["incident_id"], route, explanation="please", report_ref="none")
    assert w.analyze()["open_incidents"] == a["open_incidents"]


@pytest.fixture
def interrupted(w, monkeypatch):
    def fault(point):
        if point == "generated":
            w.w.provider.seconds += 1
            w.w.provider.report("process_interrupted")
            raise W.Killed

    manifest, close = w.prepare().manifest, R.TechnicalRunner.close
    w.inputs.fault = fault
    monkeypatch.setattr(R.TechnicalRunner, "close", lambda self: setattr(self.ledger, "_session", None))      # the process is gone
    with pytest.raises(W.Killed):
        w.run(manifest)
    monkeypatch.setattr(R.TechnicalRunner, "close", close)
    w.inputs.fault = None
    return w, manifest


def test_an_interrupted_run_continues_once_and_stays_charged(interrupted):
    w, manifest = interrupted
    assert w.analyze()["state"] == "incomplete"
    with pytest.raises(WF.WorkflowRefused, match="has an open session"):
        w.run(manifest)
    result = w.run(manifest, take_over="the process was ended by the test")
    assert result["finished_after_interruption"] and result["stopped"] is None
    a = w.analyze()
    assert a["resources"]["states"]["failed"] >= 1 and a["resources"]["retry_reserve"]["charged"]["generated_tokens"] > 0
    assert a["state"] == "investigation open"                    # a later success alone erases no failure
    for i in [i for i in a["incidents"] if i["state"] != "resolved"]:
        WF.decide_incident(w.inputs, i["incident_id"], "completed_retry", explanation="attributed by the provider", report_ref="test")
    assert w.analyze()["open_incidents"] == 0


def test_an_expired_launch_is_accounted_for_and_replaced(interrupted):
    w, manifest = interrupted
    w.w.provider.seconds += 1
    real = w.inputs.clock
    w.inputs.clock = lambda: real() + timedelta(hours=WF.LAUNCH_HOURS + 1)
    result = w.run(manifest, take_over="ended hours ago")
    assert result["finished_after_interruption"] and result["stopped"] is None


def test_a_new_workspace_restores_nothing_for_real_work(needs_torch, tmp_path, monkeypatch):
    a, b = (A.initialize_workspace(tmp_path / k, "test researcher") for k in "ab")
    monkeypatch.setattr(A, "accounting_anchor", lambda: a.accounting_id)
    said = WF.prepare(WF.tv1_inputs(workspace=b.directory)).report["missing"]["accounting history"]
    assert "gives no new capacity" in said


# -- the command


@pytest.mark.parametrize("argv, code, text", [
    (["prepare", "--phase", "TV-1"], 0, "INCOMPLETE, not executable"), (["run", "--phase", "TV-1"], 2, "--execute"),
    (["run", "--phase", "TV-1", "--execute"], 2, "refused before anything was loaded"), (["analyze", "--phase", "TV-1"], 1, "BLOCKED"),
    (["run", "--phase", "TV-1", "--exec"], 2, "unrecognized"), (["prepare", "--phase", "TV-5"], 2, "invalid choice")])
def test_the_command_offline(needs_torch, argv, code, text):
    r = subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / "tv.py"), *argv], capture_output=True, text=True, timeout=120)
    assert r.returncode == code and text in r.stdout + r.stderr, r.stdout + r.stderr


def test_a_real_decision_of_a_researcher_opens_no_gate(needs_torch, tmp_path, monkeypatch):
    """It approves the criteria for this workflow and nothing towards the scientific consumers."""
    from types import SimpleNamespace as S

    from selfcorr.validation.technical import qualification as Q
    from selfcorr.validation.technical.numerics import LIMITS

    ws = A.initialize_workspace(tmp_path / "ws", "test researcher")
    monkeypatch.setattr(A, "accounting_anchor", lambda: ws.accounting_id)
    inputs = WF.tv1_inputs(workspace=ws.directory)
    item = WF.approve_criteria(inputs, explanation="reviewed", report_ref="test")
    assert item.decision.purpose == "technical_validation" and WF.prepare(inputs).manifest.criteria_decision == item.decision.reconciliation_id
    c = Q.criteria(inputs.plan, supplement=inputs.supplement, calibration=inputs.calibration)
    record = S(requirement_id="multi_metric_criteria", details={"criteria": c, "decision_id": item.decision.reconciliation_id, "dependencies": {
        "numerical_policy": LIMITS.sha256, "reference_policy": c["reference_policy_sha256"], "measurement_procedure": Q.PROCEDURE_SHA256}})
    told = Q.gate_problems(record, [], ws.decisions(), ws)
    assert len(told) == 1 and "closes no gate requirement" in told[0]
