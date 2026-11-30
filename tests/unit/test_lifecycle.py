"""Stage 5C lifecycle roles: protected-evaluation isolation, problem-group leakage, use gates, protected diagnostic
authorization, frozen manifests and benchmark phase separation."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from selfcorr.annotation.evaluation.benchmark import BenchItem, BenchmarkGrid, run_benchmark
from selfcorr.annotation.evaluation.metrics import EvalConfig, EvalItem
from selfcorr.annotation.external import AdapterContext, processbench
from selfcorr.annotation.external.roles import RolePolicy, assign_roles
from selfcorr.annotation.lifecycle import (
    authorize_protected_diagnostic,
    build_freeze_manifest,
    build_partition,
    group_key,
    items_from_external,
    require_use,
    verify_manifest,
)
from selfcorr.contracts.annotation_lifecycle import EvaluationPartition, FreezeManifest
from selfcorr.errors import LeakageError, SchemaError
from selfcorr.testing import external_fixtures as xf
from selfcorr.testing.annotation_fixtures import provenance_record

P = provenance_record()
T0 = datetime(2026, 12, 3, tzinfo=timezone.utc)


def _items():
    return [
        {"item_id": "dev1", "source_kind": "natural_discovery", "problem_text": "Compute 2 + 2.", "duplicate_group_id": "dg1"},
        {"item_id": "dev2", "source_kind": "natural_discovery", "problem_text": "Compute 3 + 3.", "duplicate_group_id": "dg2"},
        {"item_id": "acc1", "source_kind": "natural_discovery", "problem_text": "Compute 4 + 4.", "duplicate_group_id": "dg3"},
        {"item_id": "prot", "source_kind": "external", "problem_text": "A GSM8K-derived problem.",
         "protected_sources": ["gsm8k"]},
    ]


ROLES = {"dev1": "judge_development", "dev2": "judge_selection", "acc1": "independent_acceptance",
         "prot": "judge_development"}


def _components(**over):
    comp = {"judge": {"architecture": "unified", "components": [{"judge_id": "scripted", "backend_kind": "scripted"}]},
            "prompt_template_id": "selfcorr-annotation-dev-v1", "prompt_template_sha256": "a" * 64,
            "rubric_version": "rubric-dev-v2", "rubric_sha256": "b" * 64, "strategy": "full_trace",
            "reference_condition": "reference_free", "inference": {"temperature": 0.0},
            "evaluation_config_digest": "c" * 64, "acceptance_thresholds": {"committed_error_f1_lower_ci": 0.5},
            "escalation_policy_digest": "d" * 64, "selected_on": ["judge_selection"]}
    comp.update(over)
    return comp


def test_protected_items_are_excluded_whatever_the_intended_role():
    part = build_partition(_items(), ROLES, provenance=P)
    e = {x.item_id: x for x in part.entries}
    assert e["prot"].role == "excluded" and e["prot"].protected
    assert any("protected" in h.detail for h in e["prot"].selection_history)
    assert e["dev1"].problem_group == "dedup:dg1" and e["dev1"].group_key_source == "global_dedup"
    assert e["prot"].group_key_source == "exact_normalized"
    assert part.near_duplicate_protection == "pending_global_dedup"
    with pytest.raises(LeakageError, match="judge_development"):
        require_use(part, ["prot"], "judge_development")


def test_problem_groups_never_span_roles():
    items = _items()[:2] + [{"item_id": "dup", "source_kind": "natural_discovery", "problem_text": "Compute 2 + 2.",
                             "duplicate_group_id": "dg1"}]
    with pytest.raises(LeakageError, match="span lifecycle roles"):
        build_partition(items, {"dev1": "judge_development", "dev2": "judge_selection", "dup": "independent_acceptance"},
                        provenance=P)
    same = build_partition(items, {"dev1": "judge_development", "dev2": "judge_selection", "dup": "judge_development"},
                           provenance=P)
    assert same.role_of("dup") == "judge_development"


def test_use_gates_and_frozen_acceptance():
    part = build_partition(_items(), ROLES, provenance=P)
    require_use(part, ["dev1"], "judge_development")
    with pytest.raises(LeakageError):
        require_use(part, ["dev1"], "judge_selection")                        # development != selection data
    with pytest.raises(LeakageError, match="few_shot"):
        require_use(part, ["acc1"], "few_shot_selection")
    with pytest.raises(LeakageError, match="frozen"):
        require_use(part, ["acc1"], "independent_acceptance")
    m = build_freeze_manifest(_components(), frozen_at=T0, provenance=P)
    require_use(part, ["acc1"], "independent_acceptance", manifest=m)
    with pytest.raises(SchemaError, match="cannot be selected on acceptance"):
        build_freeze_manifest(_components(selected_on=["independent_acceptance"]), frozen_at=T0, provenance=P)


def test_freeze_manifest_detects_changes():
    m = build_freeze_manifest(_components(), frozen_at=T0, provenance=P)
    verify_manifest(m, current=_components())
    with pytest.raises(SchemaError, match="rubric_sha256"):
        verify_manifest(m, current=_components(rubric_sha256="e" * 64))
    with pytest.raises(SchemaError, match="acceptance_thresholds"):
        verify_manifest(m, current=_components(acceptance_thresholds={"committed_error_f1_lower_ci": 0.4}))
    tampered = m.to_dict()
    tampered["components"]["strategy"] = "hybrid"
    with pytest.raises(SchemaError, match="manifest_id"):
        FreezeManifest.from_dict(tampered)
    with pytest.raises(SchemaError):
        build_freeze_manifest(_components(acceptance_thresholds={}), frozen_at=T0, provenance=P)


def test_protected_diagnostic_is_disabled_until_authorized_after_freeze():
    part = build_partition(_items(), ROLES, provenance=P)
    m = build_freeze_manifest(_components(), frozen_at=T0, provenance=P)
    with pytest.raises(LeakageError):
        require_use(part, ["prot"], "protected_diagnostic", manifest=m)
    with pytest.raises(LeakageError, match="not a protected"):
        authorize_protected_diagnostic(part, ["acc1"], manifest=m, authorized_by="owner", authorized_at=T0, note="x")
    diag = authorize_protected_diagnostic(part, ["prot"], manifest=m, authorized_by="repository owner",
                                          authorized_at=T0, note="separately reported diagnostic")
    require_use(diag, ["prot"], "protected_diagnostic", manifest=m)
    other = build_freeze_manifest(_components(inference={"temperature": 0.2}), frozen_at=T0, provenance=P)
    with pytest.raises(LeakageError, match="disabled unless authorized"):
        require_use(diag, ["prot"], "protected_diagnostic", manifest=other)
    data = diag.to_dict()
    data["protected_diagnostic"] = None
    with pytest.raises(SchemaError, match="authorization"):
        EvaluationPartition.from_dict(data)


def test_external_roles_carry_into_the_lifecycle(tmp_path):
    ctx = AdapterContext.create(P)
    recs = list(processbench.iter_records(ctx, xf.write_json(tmp_path / "g.json", xf.processbench_rows()), "gsm8k"))
    pol = RolePolicy(policy_id="t", salt="s", fractions={"calibration": 0.5, "judge_development": 0.5,
                                                          "independent_evaluation": 0.0},
                     protected_overlap="exclude", allowed_domains=["math"])
    items, roles = items_from_external(assign_roles(recs, pol), recs)
    part = build_partition(items, roles, provenance=P)
    assert {e.role for e in part.entries} == {"excluded"} and all(e.protected for e in part.entries)
    assert group_key("Compute 7 - 2.")[0].startswith("exact:")


def test_benchmark_phases_are_isolated():
    part = build_partition(_items(), ROLES, provenance=P)
    from selfcorr.testing.annotation_fixtures import annotate_text

    res, _ = annotate_text("We compute 3 + 4 = 7.")
    ref = res.record
    dev = [BenchItem(item="x", eval_item=EvalItem(item_id="dev1", group_id="dg1", reference=ref, role="judge_development"))]
    grid = BenchmarkGrid(judges=["scripted-a", "scripted-b"], repeats=2)
    out = run_benchmark(grid, dev, lambda cell, rep: (lambda item: ref), phase="exploratory", partition=part,
                        eval_config=EvalConfig(n_boot=10))
    assert len(out["cells"]) == 2 and len(out["cells"][0]["reports"]) == 2 and len(out["comparisons"]) == 1
    acc = [BenchItem(item="x", eval_item=EvalItem(item_id="acc1", group_id="dg3", reference=ref, role="independent_acceptance"))]
    with pytest.raises(LeakageError):
        run_benchmark(grid, acc, lambda c, r: (lambda i: ref), phase="exploratory", partition=part,
                      eval_config=EvalConfig(n_boot=10))
    m = build_freeze_manifest(_components(), frozen_at=T0, provenance=P)
    with pytest.raises(LeakageError, match="exactly one"):
        run_benchmark(grid, acc, lambda c, r: (lambda i: ref), phase="acceptance", partition=part,
                      eval_config=EvalConfig(n_boot=10), manifest=m, current_components=_components())
    one = BenchmarkGrid(judges=["scripted-a"])
    with pytest.raises(SchemaError, match="changed since freeze"):
        run_benchmark(one, acc, lambda c, r: (lambda i: ref), phase="acceptance", partition=part,
                      eval_config=EvalConfig(n_boot=10), manifest=m, current_components=_components(strategy="hybrid"))
    ok = run_benchmark(one, acc, lambda c, r: (lambda i: ref), phase="acceptance", partition=part,
                       eval_config=EvalConfig(n_boot=10), manifest=m, current_components=_components())
    assert ok["manifest_id"] == m.manifest_id and ok["cells"][0]["reports"][0]["report_kind"] == "independent_acceptance"
    with pytest.raises(LeakageError):
        run_benchmark(one, dev, lambda c, r: (lambda i: ref), phase="acceptance", partition=part,
                      eval_config=EvalConfig(n_boot=10), manifest=m, current_components=_components())
