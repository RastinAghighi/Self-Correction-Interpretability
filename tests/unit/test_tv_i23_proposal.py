"""TV-I2.3: the TV-1 readiness proposal describes and permits nothing (IV16-IV19)."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from selfcorr.contracts.execution_plan import EvidenceDecision, ExecutionPlan
from selfcorr.errors import SchemaError
from selfcorr.validation.technical import plan as P
from selfcorr.validation.technical import proposal as X
from selfcorr.validation.technical.accounting import admission_items
from selfcorr.validation.technical.execution import PretrainedExecutionPlan
from selfcorr.validation.technical.fixture import load_manifest
from selfcorr.validation.technical.reference import HYBRID
from selfcorr.validation.technical.supplement import load_supplement


@pytest.fixture(scope="module")
def world():
    m = load_manifest()
    plan, s = P.build_plan(m, reference_policy=HYBRID), load_supplement(m)
    return plan, s, X.tv1_proposal(m, plan, s)


def test_the_scope_is_the_planned_smoke(world):
    plan, _, p = world
    assert p["scope"]["cases"] == {"required": 31, "target": 2, "total": 33}
    assert [a["case_id"] for a in p["scope"]["assignments"]] == [c.case_id for c in plan.cases if c.phase == "TV-1"]
    b = p["bounds"]
    assert (b["sampled_tokens"], b["reference_forwards"], b["reference_tokens"], b["stored_positions"]) == (580, 56, 9430, 723)
    assert b["raw_activation_bytes"] == sum(a["raw_activation_bytes"] for a in p["scope"]["assignments"])
    # TV-1-P2: the metadata is bounded, and the planned checkpoints stay apart from what early closure of storage costs
    assert b["metadata_bound_bytes"] == b["metadata"]["metadata_bytes"] < b["metadata"]["primary_limit_bytes"]
    assert {k: tuple(v.values()) for k, v in b["reference_workload"].items()} == {
        "at the planned checkpoints": (56, 9430), "conservative, blocks closed early": (128, 21276),
        "conservative with one conditional retry of each": (256, 42552)}
    assert (b["processed_tokens_at_planned_checkpoints"], b["processed_tokens_at_most"]) == (3851 + 9430, 3851 + 21276)
    assert b["with_one_retry_each"] == {"sampled_tokens": 1160, "reference_forwards": 256, "reference_tokens": 42552, "basis": "conservative"}
    assert b["campaign_limits"]["primary"]["money_minor_units"] + b["campaign_limits"]["retry_reserve"]["money_minor_units"] == 15_000


def test_it_is_not_admitted_and_no_executable_document(world, monkeypatch):
    p = world[2]
    assert (p["status"], p["admitted"], p["executable"], p["permits"]) == ("NOT ADMITTED", False, False, [])
    decided = {n["item"]: n["state"] for n in p["needs"] if n["state"] != "open"}
    assert set(decided) == {"metadata bound (G6)", "operation limits"} and all("awaits the review" in v for v in decided.values())
    assert not set(decided) & set(p["owner_decisions"]) and p["blockers"]["owner identity"]
    assert "admit nothing" in p["resources"]["status"] and "ceiling" in p["resources"]["price_ceiling"]
    for model in (ExecutionPlan, EvidenceDecision, PretrainedExecutionPlan):
        with pytest.raises(ValueError):
            model.model_validate(p)
    # also if every live blocker disappeared, the proposal would admit nothing
    m = load_manifest()
    view = X.inspect_smoke(m, world[0], world[1])
    monkeypatch.setattr(X, "inspect_smoke", lambda *a, **k: {**view, "blockers": {}, "admitted": True})
    assert X.tv1_proposal(m, world[0], world[1])["admitted"] is False


def test_open_items_can_be_closed_in_an_order_and_never_need_themselves(world):
    p, seen = world[2], set()
    for n in p["needs"]:
        assert set(n["needs"]) <= seen and n["evidence"] and n["authority"]
        seen.add(n["item"])
    a, b = X.NEEDS[0], X.NEEDS[1]
    with pytest.raises(SchemaError, match="need each other"):
        X.resolution_order((a._replace(needs=(b.item,)), b))
    with pytest.raises(SchemaError, match="not listed"):
        X.resolution_order((a._replace(needs=("nothing",)),))


def test_measurements_of_the_smoke_are_no_condition_of_it(world):
    plan, s, p = world
    measured = [i.item for i in admission_items(plan, s) if i.status == "open" and i.kind == "measurement"]
    told = {i["item"]: i["before_the_smoke"] for i in p["planning_items"]}
    assert measured and all(told[k] for k in measured)
    assert {q["kind"] for q in p["quantities"]} == set(X.Kind.__args__)


def test_hardware_is_a_candidate_and_nothing_is_claimed_about_it(world):
    h = world[2]["hardware"]
    assert "H200" in h["primary"] and "not provisioned" in h["primary"] and "B300" in h["comparison"]
    assert h["decision_now"]["decision"] == "undecided" and h["sequence"][0].startswith("inference without")


def test_the_command_writes_both_forms_once(tmp_path):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1"}
    run = lambda: subprocess.run([sys.executable, "scripts/tv_bounded_execution.py", "propose-tv1", "--out", str(tmp_path / "p")],  # noqa: E731
                                 env=env, capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL, timeout=100)
    r = run()
    assert r.returncode == 0 and r.stdout.startswith("NOT ADMITTED"), r.stderr[-1500:]
    data = json.loads((tmp_path / "p" / "tv1_proposal.json").read_text(encoding="utf-8"))
    text = (tmp_path / "p" / "tv1_proposal.md").read_text(encoding="utf-8")
    assert data["status"] in text and all(n["item"] in text for n in data["needs"])
    assert run().returncode != 0                                                    # nothing is overwritten
