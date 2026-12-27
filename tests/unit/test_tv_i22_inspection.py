"""TV-I2.2: the first planned stage as a dry view, and the command line around it. No model is loaded."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from selfcorr.validation.technical import inspection as I
from selfcorr.validation.technical import plan as P
from selfcorr.validation.technical.fixture import load_manifest
from selfcorr.validation.technical.reference import HYBRID
from selfcorr.validation.technical.supplement import load_supplement


@pytest.fixture(scope="module")
def report():
    m = load_manifest()
    return I.inspect_smoke(m, P.build_plan(m, reference_policy=HYBRID), load_supplement(m))


def test_the_smoke_is_exactly_the_planned_calibration_only_stage(report):
    assert report["cases"] == {"required": 31, "target": 2, "total": 33}
    w = report["work"]
    assert (w["sampled_tokens"], w["reference_forwards"], w["reference_tokens"]) == (580, 56, 9430)
    parts = {p.id: p.partition for p in load_manifest().prompts}
    assert report["prompts"] and all(parts[p] == "calibration" for p in report["prompts"])


def test_the_inspection_admits_nothing_and_says_why(report):
    assert report["admitted"] is False
    b = report["blockers"]
    assert b["owner identity"] and b["resource monitoring"]
    assert all(v for v in b["documents"].values()) and all(d["unresolved"] for d in report["documents"].values())
    # RCX23: what blocks the first stage must not itself need a result of that stage
    assert not any("smoke-complete" in x or "TV-1 result" in x for x in b["planning items"])
    text = I.summary(report)
    assert "OFFLINE" in text and "admitted: False" in text


def test_the_command_line_prints_the_view_and_has_no_execution_option(tmp_path):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1"}

    def run(*a):
        return subprocess.run([sys.executable, "scripts/tv_bounded_execution.py", *a], env=env, capture_output=True, text=True,
                              encoding="utf-8", stdin=subprocess.DEVNULL, timeout=100)

    out = tmp_path / "view.json"
    p = run("inspect-tv1", "--out", str(out))
    assert p.returncode == 0, p.stderr[-2000:]
    assert "admitted: False" in p.stdout and json.loads(out.read_text(encoding="utf-8"))["cases"]["total"] == 33
    for bad in (["inspect-tv1", "--execute"], ["demonstrate", "--out", "inside-the-repository"], ["execute"]):
        assert run(*bad).returncode == 2
