"""Safety gates: no research weights in test mode, no accidental pilot/full execution, no silent fallbacks."""

from __future__ import annotations

import os

import pytest

from selfcorr.config.registry import Registry
from selfcorr.errors import SafetyGateError, StageNotImplementedError
from selfcorr.orchestration.gates import RunRequest, failures, guard_model_load
from selfcorr.orchestration.planner import build_plan, execute


def _plan(registry, repo_root, **request):
    return build_plan(registry, RunRequest(**request), repo_root=repo_root, env={})


def _failed(plan) -> set[str]:
    return {g.name for g in failures(plan.gates)}


def _status(plan, gate: str) -> str:
    return next(g.status for g in plan.gates if g.name == gate)


def test_test_mode_plan_passes_with_tiny_model(registry, repo_root):
    plan = _plan(registry, repo_root, dataset="deepmath", mode="test")
    assert not plan.refused
    assert plan.subject_model.id == "tiny_llama_4l" and plan.annotator_model is None
    assert plan.question_budget == 8
    assert plan.layout.namespace == "test"
    assert _status(plan, "shared_pool_prerequisites") == "warn"   # M2: replaces the retired experiment gate
    assert not any(g.name == "experiment_assignment" for g in plan.gates)
    assert _status(plan, "network") == "pass"


@pytest.mark.parametrize("model_id", ["deepseek_r1_distill_llama_8b", "qwen3_32b", "bge_m3"])
def test_research_weights_cannot_load_under_the_test_profile(registry, model_id):
    with pytest.raises(SafetyGateError, match="forbids research model weights"):
        guard_model_load(registry.models[model_id], registry.profiles["test"])


def test_scientific_profiles_refuse_test_model_substitution(registry):
    for name in ("pilot", "full"):
        with pytest.raises(SafetyGateError, match="refusing to substitute test model"):
            guard_model_load(registry.models["tiny_llama_4l"], registry.profiles[name])


def test_pilot_is_refused_without_every_explicit_precondition(registry, repo_root):
    plan = _plan(registry, repo_root, dataset="deepmath", mode="pilot")
    assert plan.refused
    assert _failed(plan) >= {"authorization", "shared_pool_prerequisites", "persistent_storage", "resource_budget"}


def test_pilot_authorization_alone_is_not_enough_without_the_shared_pool(registry, repo_root, tmp_path):
    # M2: the legacy per-dataset pilot path is refused by the shared-pool prerequisites (D-133/D-137/D-158), not by
    # the retired dataset-ownership gate.
    plan = _plan(registry, repo_root, dataset="deepmath", mode="pilot", authorize_pilot=True,
                 artifact_root=str(tmp_path))
    assert _failed(plan) == {"shared_pool_prerequisites", "resource_budget", "annotation_context"}
    detail = next(g.detail for g in plan.gates if g.name == "shared_pool_prerequisites")
    assert "master-pool release" in detail and "D-133" in detail


def test_full_execution_cannot_be_accidental(registry, repo_root):
    plan = _plan(registry, repo_root, dataset="numina", mode="full")
    assert "authorization" in _failed(plan)
    with pytest.raises(SafetyGateError, match="--authorize-full"):
        execute(plan)


@pytest.fixture
def budgeted_registry(config_copy, mutate_yaml) -> Registry:
    """Hypothetical configuration with explicit full-run budgets and an annotation overhead small enough for the
    judge's 40,960-token limit (4096 + 32768 + 4096). Test-only: it isolates the authorization/storage gates from the
    open long-context decision (D-055). (M2: no experiment slot is assigned any more.)"""
    mutate_yaml(config_copy / "profiles" / "full.yaml",
                lambda d: d["resource_limits"].update(max_wall_clock_hours=10, max_gpu_hours=10, max_storage_gb=100,
                                                      annotation_overhead_tokens=4096))
    return Registry.load(config_copy)


def test_full_authorization_is_explicit_and_never_enough_without_the_shared_pool(budgeted_registry, repo_root, tmp_path):
    # M2: --authorize-full names a scope, not an experiment slot (D-049); an empty scope is still refused.
    missing = _plan(budgeted_registry, repo_root, dataset="deepmath", mode="full", authorize_full="  ",
                    artifact_root=str(tmp_path))
    assert _failed(missing) == {"authorization", "shared_pool_prerequisites"}
    given = _plan(budgeted_registry, repo_root, dataset="deepmath", mode="full", authorize_full="round-1",
                  artifact_root=str(tmp_path))
    # Every other precondition passes, yet the legacy per-dataset full path stays refused (no master-pool release,
    # no role assignment, no revised generation/capture pipeline): no accidental production run is possible.
    assert _failed(given) == {"shared_pool_prerequisites"} and given.refused
    with pytest.raises(SafetyGateError, match="shared_pool_prerequisites"):
        execute(given)


def test_full_requires_explicit_persistent_storage_outside_the_checkout(budgeted_registry, repo_root):
    pool = {"shared_pool_prerequisites"}
    default_root = _plan(budgeted_registry, repo_root, dataset="deepmath", mode="full", authorize_full="round-1")
    assert _failed(default_root) - pool == {"persistent_storage"}
    inside = _plan(budgeted_registry, repo_root, dataset="deepmath", mode="full", authorize_full="round-1",
                   artifact_root=str(repo_root / "artifacts"))
    assert _failed(inside) - pool == {"persistent_storage"}
    from_env = build_plan(budgeted_registry, RunRequest(dataset="deepmath", mode="full", authorize_full="round-1"),
                          repo_root=repo_root, env={"SELFCORR_ARTIFACT_ROOT": str(repo_root.parent / "volume")})
    assert from_env.artifact_root_source == "environment" and _failed(from_env) == pool


@pytest.mark.parametrize("mode", ["test", "pilot", "full"])
@pytest.mark.parametrize("dataset", ["omni_math", "gsm8k", "math500", "matharena", "lemma", "humanevalplus"])
def test_protected_evaluation_data_is_refused_in_every_mode(registry, repo_root, mode, dataset):
    plan = _plan(registry, repo_root, dataset=dataset, mode=mode)
    assert _status(plan, "dataset_role") == "fail"


def test_backup_dataset_needs_deliberate_activation(registry, repo_root):
    assert _status(_plan(registry, repo_root, dataset="omr", mode="test"), "dataset_role") == "warn"
    assert _status(_plan(registry, repo_root, dataset="omr", mode="pilot"), "dataset_role") == "fail"
    assert _status(_plan(registry, repo_root, dataset="omr", mode="pilot", use_backup=True), "dataset_role") == "warn"


def test_resume_needs_a_profile_that_supports_it(registry, repo_root):
    plan = _plan(registry, repo_root, dataset="deepmath", mode="test", resume=True)
    assert _failed(plan) == {"resume"}


def test_procedural_dataset_without_generators(registry, repo_root):
    assert _status(_plan(registry, repo_root, dataset="rgym", mode="test"), "candidate_pool") == "warn"
    assert _status(_plan(registry, repo_root, dataset="rgym", mode="pilot"), "candidate_pool") == "fail"


def test_gated_dataset_is_flagged(registry, repo_root):
    assert _status(_plan(registry, repo_root, dataset="bigmath", mode="test"), "dataset_access") == "warn"


def test_per_experiment_pool_size_is_no_longer_a_gate(budgeted_registry, repo_root):
    # M2: the 50,000-question per-experiment pool (D-004) was superseded by the shared pool (D-139); DeepScaleR's
    # 40,308 rows are no longer flagged against it. Procedural availability is still gated (above).
    plan = _plan(budgeted_registry, repo_root, dataset="deepscaler", mode="full")
    assert _status(plan, "candidate_pool") == "pass" and "40308" in next(
        g.detail for g in plan.gates if g.name == "candidate_pool")


def test_test_mode_execution_stops_explicitly(registry, repo_root, tmp_path):
    plan = _plan(registry, repo_root, dataset="deepmath", mode="test", artifact_root=str(tmp_path))
    with pytest.raises(StageNotImplementedError, match="roadmap stage 2"):  # waits for the dedup gate
        execute(plan)
    assert list(tmp_path.iterdir()) == []  # nothing was written


# -- Stage 1B regressions ----------------------------------------------------------------------------------------


def test_test_mode_execution_actually_enforces_the_network_policy(registry, repo_root, monkeypatch):
    """Regression: the test profile's allow_network=false used to be reported by a gate but not enforced."""
    from selfcorr.testing import guards
    from selfcorr.orchestration.stages import PIPELINE

    for key in guards.OFFLINE_ENV:
        monkeypatch.delenv(key, raising=False)
    outside_depth = guards._DEPTH
    seen = {}

    def runner(stage, plan):
        seen["offline"] = {key: os.environ.get(key) for key in guards.OFFLINE_ENV}
        seen["extra_block"] = guards._DEPTH > outside_depth

    plan = _plan(registry, repo_root, dataset="deepmath", mode="test")
    with pytest.raises(StageNotImplementedError):
        execute(plan, runner=runner)  # validate_configuration runs, then load_problems raises
    assert seen["offline"] == guards.OFFLINE_ENV
    assert seen["extra_block"] is True
    assert all(key not in os.environ for key in guards.OFFLINE_ENV)  # restored afterwards
    assert guards._DEPTH == outside_depth
    assert PIPELINE[0].name == "validate_configuration"


def test_network_block_also_refuses_dns_resolution():
    from selfcorr.testing import guards
    import socket

    with pytest.raises(guards.NetworkBlockedError):
        socket.getaddrinfo("huggingface.co", 443)


def test_generation_context_gate_uses_prompt_plus_generation(registry, repo_root, config_copy, mutate_yaml):
    gate = next(g for g in _plan(registry, repo_root, dataset="deepmath", mode="pilot").gates
                if g.name == "generation_context")
    assert gate.status == "pass" and "4096 + generation 32768 = 36864" in gate.detail and "max_model_len" in gate.detail
    mutate_yaml(config_copy / "profiles" / "pilot.yaml", lambda d: d["resource_limits"].update(max_prompt_tokens=None))
    unknown = _plan(Registry.load(config_copy), repo_root, dataset="deepmath", mode="pilot")
    assert "generation_context" in _failed(unknown)


def test_annotation_context_gate_refuses_traces_the_judge_cannot_hold(registry, repo_root):
    plan = _plan(registry, repo_root, dataset="deepmath", mode="pilot", authorize_pilot=True)
    gate = next(g for g in plan.gates if g.name == "annotation_context")
    assert gate.status == "fail" and "45056" in gate.detail and "40960" in gate.detail and "never truncated" in gate.detail


def test_prompt_plus_generation_beyond_position_limit_is_a_config_error(config_copy, mutate_yaml):
    from selfcorr.errors import ConfigError

    mutate_yaml(config_copy / "profiles" / "full.yaml",
                lambda d: d["resource_limits"].update(max_prompt_tokens=100000))
    with pytest.raises(ConfigError, match="132768 exceeds the subject model's position limit 131072"):
        Registry.load(config_copy)
