"""Stage 5C cost accounting (measured vs estimated, nothing invented), intervention token provenance and inserted
cues vs model-generated recognition, and production readiness blockers."""

from __future__ import annotations

import shutil

import pytest
import yaml

from selfcorr.annotation.costs import CostEntry, EnvironmentProfile, UsageRecord, estimate_gpu_cost, summarize
from selfcorr.annotation.interventions import (
    attribute_evidence,
    check_inserted_tokens,
    spontaneous_behavior_events,
    split_by_condition,
)
from selfcorr.annotation.readiness import ProductionBlocked, readiness_report, require_production_ready
from selfcorr.annotation.sources import count_natural_quota, intervention_source, natural_source
from selfcorr.contracts.reasoning_source import InterventionProvenance
from selfcorr.errors import LeakageError, SchemaError
from selfcorr.testing.annotation_fixtures import annotate_text, ev, provenance_record, q, rel, synthetic_trace, toy_vocab

V = toy_vocab()


def test_cost_kinds_are_never_mixed_or_invented():
    with pytest.raises(ValueError, match="source"):
        CostEntry(kind="estimated", amount=1.0)
    with pytest.raises(ValueError, match="amount"):
        CostEntry(kind="unknown", amount=0.0)
    profile = EnvironmentProfile(name="runpod_production", gpu_count=1)
    u = UsageRecord(request_id="r1", subject_id="t", judge_id="j", environment="runpod_production", latency_seconds=36.0)
    assert estimate_gpu_cost(u, profile).kind == "unknown"                    # no sourced price -> unknown
    priced = EnvironmentProfile(name="runpod_production", gpu_count=2, price_per_gpu_hour=1.5, currency="USD",
                                price_source="test fixture price, not a real quote")
    est = estimate_gpu_cost(u, priced)
    assert est.kind == "estimated" and est.amount == pytest.approx(0.03)
    rows = [u.model_copy(update={"cost": est, "outcome": "accepted", "reliable_events": 3, "input_tokens": 100,
                                 "output_tokens": 50, "token_count_kind": "measured"}),
            u.model_copy(update={"request_id": "r2", "cost": est, "outcome": "escalated", "escalations": 1,
                                 "human_seconds": 120.0})]
    s = summarize(rows)["j"]
    assert s["cost_per_accepted"] == {"kind": "estimated", "currency": "USD", "amount": pytest.approx(0.06)}
    assert s["cost_per_reliable_event"]["amount"] == pytest.approx(0.02) and s["escalation_rate"] == 0.5
    mixed = rows + [u.model_copy(update={"request_id": "r3"})]
    assert summarize(mixed)["j"]["cost_per_accepted"] is None                 # an unknown cost blocks per-unit cost
    measured = rows[0].model_copy(update={"request_id": "r4", "cost": CostEntry(kind="measured", amount=1.0, currency="USD",
                                                                                 price_source="invoice INV-test")})
    assert summarize(rows + [measured])["j"]["cost_per_accepted"] is None      # measured and estimated never summed
    with pytest.raises(ValueError, match="token_count_kind"):
        UsageRecord(request_id="r", subject_id="t", judge_id="j", environment="local_cpu", input_tokens=5)


def test_dry_run_benchmark_config_has_no_prices(repo_root):
    cfg = yaml.safe_load((repo_root / "configs/annotation/judge_benchmark.yaml").read_text(encoding="utf-8"))
    for env in cfg["environments"].values():
        prof = EnvironmentProfile(**env)
        assert prof.price_per_gpu_hour is None


TEXT = "We compute 3 + 4 = 8. Wait, 3 + 4 = 7, not 8. So the answer is 7."
INSERT = (22, 27)                                                            # "Wait," inserted by the intervention


def _prov(trace, **kw):
    ids = V.encode(TEXT)
    pre = len(V.encode(TEXT[:INSERT[0]]))
    n = len(V.encode(TEXT[INSERT[0]:INSERT[1]]))
    return InterventionProvenance(intervention_id="iv1", condition="periodic_insertion", method="insert_wait",
                                  inserted_spans=[{"char_start": INSERT[0], "char_end": INSERT[1]}],
                                  inserted_token_spans=[{"token_start": pre, "token_end": pre + n,
                                                         "token_ids": ids[pre:pre + n]}],
                                  generation_budget_tokens=4096, frequency={"every_n_tokens": 16},
                                  model_id="tiny", tokenizer_revision=None, **kw)


def test_inserted_tokens_are_checked_against_stored_ids():
    trace = synthetic_trace(TEXT, V.encode(TEXT))
    prov = _prov(trace)
    check_inserted_tokens(trace, prov)
    bad = prov.model_dump()
    bad["inserted_token_spans"][0]["token_ids"] = [0] * len(bad["inserted_token_spans"][0]["token_ids"])
    with pytest.raises(SchemaError, match="differ from the stored ids"):
        check_inserted_tokens(trace, InterventionProvenance(**bad))
    with pytest.raises(ValueError, match="cover the token span"):
        InterventionProvenance(intervention_id="i", condition="c", method="m",
                               inserted_token_spans=[{"token_start": 0, "token_end": 3, "token_ids": [1]}])


def test_inserted_cues_are_not_spontaneous_recognition(tmp_path):
    res, trace = annotate_text(TEXT, [ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("r1", "explicit_recognition", q(1, "Wait,")),
                                      ev("c1", "reconsideration", q(1, "Wait, 3 + 4")), ev("a1", "correction_attempt", q(1, "3 + 4 = 7")),
                                      ev("o1", "successful_direct_repair", q(1, "3 + 4 = 7, not 8."))],
                               [rel("r1", "e1", "recognizes"), rel("a1", "e1", "attempts_repair"), rel("o1", "e1", "outcome_of"),
                                rel("o1", "a1", "realized_by")], raw_root=tmp_path, vocab=V)
    ann = res.record
    src = intervention_source(trace, _prov(trace))
    attr = attribute_evidence(ann, src.intervention)
    assert attr["r1"] == "inserted_only" and attr["c1"] == "mixed" and attr["a1"] == "model_generated"
    sp = spontaneous_behavior_events(ann, src)
    assert sp == {"model_generated": ["a1"], "mixed_review": ["c1"], "inserted_cue_only": ["r1"]}
    nat = spontaneous_behavior_events(ann, natural_source(trace))
    assert set(nat["model_generated"]) == {"r1", "c1", "a1"}
    groups = split_by_condition([("n", natural_source(trace)), ("i", src)], lambda x: x[1])
    assert set(groups) == {"natural", "intervention:periodic_insertion"}
    from selfcorr.annotation.labels import assign_population

    with pytest.raises(LeakageError, match="intervention"):
        count_natural_quota([(src, assign_population(ann, include_incomplete=False))])


def _config_copy(tmp_path, repo_root, mutate=None):
    cfg = tmp_path / "configs"
    shutil.copytree(repo_root / "configs", cfg)
    (tmp_path / "docs").mkdir()
    shutil.copytree(repo_root / "docs" / "rubrics", tmp_path / "docs" / "rubrics")
    vs = yaml.safe_load((cfg / "annotation/validation_status.yaml").read_text(encoding="utf-8"))
    if mutate:
        mutate(vs["validations"], tmp_path)
    (cfg / "annotation/validation_status.yaml").write_text(yaml.safe_dump(vs), encoding="utf-8")
    return cfg


def test_production_is_blocked_and_implementation_is_not_validation():
    rep = readiness_report(offline_suite={"passed": 10, "failed": 0})
    s = rep["summary"]
    assert s["offline_infrastructure"]["ready"] and not rep["production_annotation_allowed"]
    for level in ("human_calibration", "judge_development", "independent_acceptance", "gpu_deployment",
                  "production_release", "external_resources"):
        assert not s[level]["ready"], level
    assert s["human_calibration"]["implemented"] and not s["human_calibration"]["empirically_validated"]
    assert s["judge_development"]["implemented"] and not s["judge_development"]["decided"]
    for blocker in ("D-138/D-160", "D-069", "D-019", "D-101", "D-104", "D-011/D-105", "D-021/D-023/D-102", "D-055/D-125"):
        assert blocker in rep["blocking_decisions"], blocker
    with pytest.raises(ProductionBlocked):
        require_production_ready(offline_suite={"passed": 10, "failed": 0})
    assert not readiness_report(offline_suite={"passed": 10, "failed": 1})["ready"]["offline_infrastructure"]


def test_synthetic_records_never_satisfy_empirical_gates(tmp_path):
    """Everything the Stage 5C smoke test can produce (closed rounds, adjudications, freeze manifest, acceptance
    runs) is synthetic/test-namespace and must not move any empirical gate."""
    from datetime import datetime, timezone

    from selfcorr.annotation.lifecycle import build_freeze_manifest
    from selfcorr.contracts.calibration import CalibrationRound

    synthetic_round = CalibrationRound.model_validate({
        "round_id": "cal_" + "0" * 24, "round_index": 0, "rubric_version": "rubric-dev-v2", "rubric_sha256": "a" * 64,
        "plan_id": "p", "item_ids": ["x"], "submission_ids": ["s"], "agreement": {"mean_event_f1": 1.0},
        "status": "closed", "closed_at": "2026-12-01T00:00:00+00:00", "provenance": provenance_record().model_dump(mode="json")})
    manifest = build_freeze_manifest({
        "judge": {"architecture": "unified", "components": [{"judge_id": "s", "backend_kind": "scripted"}]},
        "prompt_template_id": "p", "prompt_template_sha256": "a" * 64, "rubric_version": "rubric-dev-v2",
        "rubric_sha256": "b" * 64, "strategy": "full_trace", "reference_condition": "reference_free", "inference": {},
        "evaluation_config_digest": "c" * 64, "acceptance_thresholds": {"x": 0.0}, "escalation_policy_digest": "d" * 64,
        "selected_on": ["judge_development"]}, frozen_at=datetime(2026, 12, 1, tzinfo=timezone.utc), provenance=provenance_record())
    rep = readiness_report(calibration_rounds=[synthetic_round], freeze_manifest=manifest,
                           acceptance_runs=[{"phase": "acceptance", "manifest_id": manifest.manifest_id}])
    st = {c["id"]: c["status"] for lvl in rep["levels"].values() for c in lvl}
    assert st["calibration_round"] != "pass" and st["freeze_manifest"] != "pass" and st["acceptance_run"] != "pass"


def test_claims_without_evidence_are_unsupported(tmp_path, repo_root):
    def claim_everything(v, root):
        for e in v.values():
            e.update(status="passed", date=None, reference=None)
    rep = readiness_report(config_dir=_config_copy(tmp_path / "a", repo_root, claim_everything),
                           offline_suite={"passed": 1, "failed": 0})
    assert "real_deepseek_generation" in rep["unsupported_claims"] and not rep["summary"]["gpu_deployment"]["ready"]

    def cite_missing(v, root):
        for e in v.values():
            e.update(status="passed", date="2026-12-01", reference="docs/NO_SUCH_REPORT.md")
    rep = readiness_report(config_dir=_config_copy(tmp_path / "b", repo_root, cite_missing))
    assert "global_dedup_final_release" in rep["unsupported_claims"]

    def cite_existing(v, root):
        (root / "docs" / "GPU_REPORT.md").write_text("synthetic stand-in report", encoding="utf-8")
        for k in ("deepseek_tokenizer_parity", "real_deepseek_gpu_generation", "vllm_detokenization_parity",
                  "pretrained_replay_parity",
                  "gpu_judge_deployment"):
            v[k].update(status="passed", date="2026-12-01", reference="docs/GPU_REPORT.md")
    rep = readiness_report(config_dir=_config_copy(tmp_path / "c", repo_root, cite_existing))
    assert rep["summary"]["gpu_deployment"]["ready"]                      # an evidenced claim does count ...
    assert not rep["production_annotation_allowed"] and "D-138/D-160" in rep["blocking_decisions"]  # ... decisions still block
    assert "D-001" not in rep["blocking_decisions"]            # M2: the ownership check is retired with the slots
