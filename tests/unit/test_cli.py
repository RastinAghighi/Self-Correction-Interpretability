"""Command-line interface: help, inspection, validation, dry-run planning and explicit failures."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from selfcorr.cli import main
from selfcorr.contracts import RunManifest, read_json_record


def run(capsys, *argv):
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _subprocess_env(repo_root):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    return env


def test_top_level_help(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    for command in ("list", "show", "validate", "quotas", "plan", "run"):
        assert command in out
    assert "Exit codes" in out


@pytest.mark.parametrize("module_args", [["-m", "selfcorr.run", "--help"], ["-m", "selfcorr", "run", "--help"]])
def test_run_help_through_python_dash_m(repo_root, module_args):
    result = subprocess.run([sys.executable, *module_args], capture_output=True, text=True, timeout=120,
                            env=_subprocess_env(repo_root), cwd=repo_root)
    assert result.returncode == 0, result.stderr
    for flag in ("--dataset", "--mode", "--resume", "--authorize-pilot", "--authorize-full", "--dry-run"):
        assert flag in result.stdout


def test_list_datasets(capsys):
    code, out, _ = run(capsys, "list", "datasets", "--json")
    assert code == 0
    rows = json.loads(out)
    # M2: no experiment column; every registered dataset shows its master-pool admission state instead.
    assert len(rows) == 14 and "experiment" not in rows[0]
    states = {r["id"]: r["pool_admission"] for r in rows}
    assert states["deepmath_103k"] == "candidate" and states["omni_math"] == "protected_evaluation"
    assert "admitted" not in states.values()
    code, out, _ = run(capsys, "list", "datasets", "--role", "classifier_eval", "--json")
    assert [r["id"] for r in json.loads(out)] == ["omni_math"]
    code, out, _ = run(capsys, "list", "datasets")
    assert code == 0 and "candidate" in out and "deepmath_103k" in out


@pytest.mark.parametrize("kind", ["models", "profiles", "stages", "adapters"])
def test_list_other_registries(capsys, kind):
    code, out, _ = run(capsys, "list", kind, "--json")
    assert code == 0 and json.loads(out)


def test_experiment_slots_are_no_longer_listable(capsys):
    # M2 (D-133): experiment slots are not part of the active registry.
    with pytest.raises(SystemExit):
        main(["list", "experiments"])
    with pytest.raises(SystemExit):
        main(["show", "experiment", "slot_01"])


def test_show_resolves_aliases_and_keeps_yaml_field_names(capsys):
    code, out, _ = run(capsys, "show", "dataset", "DeepMath-103K", "--json")
    data = json.loads(out)
    assert code == 0 and data["id"] == "deepmath_103k" and data["fields"]["answer"] == "final_answer"
    code, out, _ = run(capsys, "show", "model", "deepseek_r1_distill_llama_8b")
    assert code == 0 and "6a6f4aa4197940add57724a7707d069478df56b1" in out


def test_validate_and_quotas(capsys):
    code, out, _ = run(capsys, "validate")
    assert code == 0 and out.startswith("OK:") and "no experiment slots (D-133)" in out and "admitted" not in out
    code, out, _ = run(capsys, "validate", "--json")
    summary = json.loads(out)
    assert "experiments" not in summary and summary["architecture"] == "shared_master_pool"
    code, out, _ = run(capsys, "quotas", "--json")
    pooled = json.loads(out)
    # pooled planning: ~140K is a planning estimate, 160 = 32 x 5 base classifiers (D-139, D-150); no quotas
    assert code == 0 and pooled["initial_selected_traces_estimate"] == 140000 and pooled["base_pooled_classifiers"] == 160
    assert pooled["per_experiment_quotas"] is None and "final_corpus_size" in pooled["unset_provisional_parameters"]
    code, out, _ = run(capsys, "quotas", "--historical", "--json")
    hist = json.loads(out)
    # the superseded arithmetic stays readable, labelled historical (D-005: 140,000 / 224)
    assert hist["status"] == "historical_superseded" and hist["aggregate"]["labelled_traces"] == 140000
    assert hist["aggregate"]["layer_classifiers_per_extraction_position"] == 224


def test_plan_test_mode(capsys, tmp_path):
    code, out, _ = run(capsys, "plan", "--dataset", "deepmath", "--mode", "test", "--json", "--artifact-root", str(tmp_path))
    plan = json.loads(out)
    assert code == 0 and plan["dry_run"] and not plan["refused"]
    assert plan["subject_model"]["id"] == "tiny_llama_4l"
    assert list(tmp_path.iterdir()) == []  # planning writes nothing


def test_plan_writes_a_valid_manifest_only_when_asked(capsys, tmp_path):
    target = tmp_path / "plan" / "manifest.json"
    code, out, _ = run(capsys, "plan", "--dataset", "numina", "--mode", "test", "--manifest-out", str(target))
    assert code == 0 and "Planned run manifest written" in out
    manifest = read_json_record(target, expected=RunManifest)
    assert manifest.dataset_id == "numinamath_1_5" and manifest.dry_run


def test_dry_run_is_identical_to_plan(capsys):
    _, plan_out, _ = run(capsys, "plan", "--dataset", "s1", "--mode", "test", "--json")
    code, run_out, _ = run(capsys, "run", "--dataset", "s1", "--mode", "test", "--dry-run", "--json")
    strip = lambda s: {k: v for k, v in json.loads(s).items() if k != "artifact_root"}  # noqa: E731
    assert code == 0 and strip(plan_out) == strip(run_out)


def test_real_test_mode_run_fails_explicitly_and_writes_nothing(capsys, tmp_path):
    code, _, err = run(capsys, "run", "--dataset", "deepmath", "--mode", "test", "--artifact-root", str(tmp_path))
    assert code == 4
    assert "not implemented" in err and "load_problems" in err and "--dry-run" in err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("mode, flag", [("pilot", "--authorize-pilot"), ("full", "--authorize-full")])
def test_gpu_modes_are_refused_without_authorization(capsys, mode, flag):
    code, _, err = run(capsys, "run", "--dataset", "deepmath", "--mode", mode)
    # M2: the refusal no longer cites dataset ownership (D-001) but the missing shared-pool prerequisites.
    assert code == 3 and "refused" in err and flag in err and "shared_pool_prerequisites" in err and "D-133" in err
    assert "D-001" not in err


def test_refused_plan_reports_gates_and_exit_code(capsys):
    code, out, _ = run(capsys, "plan", "--dataset", "deepmath", "--mode", "pilot")
    assert code == 3 and "[FAIL] authorization" in out and "REFUSED" in out


def test_protected_dataset_is_refused(capsys):
    code, _, err = run(capsys, "run", "--dataset", "omnimath", "--mode", "test")
    assert code == 3 and "protected classifier_eval dataset" in err


def test_configuration_errors_exit_with_code_2(capsys, config_copy):
    code, _, err = run(capsys, "plan", "--dataset", "nope", "--mode", "test")
    assert code == 2 and "unknown dataset 'nope'" in err
    (config_copy / "profiles" / "test.yaml").write_text("schema_version: 1\n", encoding="utf-8")
    code, _, err = run(capsys, "validate", "--config-dir", str(config_copy))
    assert code == 2 and "test.yaml" in err


def test_invalid_mode_is_an_argument_error(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["run", "--dataset", "deepmath", "--mode", "production"])
    assert excinfo.value.code == 2


@pytest.mark.parametrize("args", [["show", "model", "deepseek_r1_distill_llama_8b", "--json"],
                                  ["show", "model", "deepseek_r1_distill_llama_8b"]])
def test_non_ascii_config_values_print_under_a_legacy_console_encoding(repo_root, args):
    # Regression (Stage 1B): with a cp1252 stdout (Windows default when redirected) the full-width DeepSeek tokens
    # raised UnicodeEncodeError and the CLI died with a traceback and exit code 1.
    env = _subprocess_env(repo_root)
    env.pop("PYTHONUTF8", None)
    env["PYTHONIOENCODING"] = "cp1252"
    result = subprocess.run([sys.executable, "-m", "selfcorr", *args], capture_output=True, timeout=120, env=env,
                            cwd=repo_root)
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    out = result.stdout.decode("utf-8")
    assert "<｜Assistant｜><think>" in out
    if "--json" in args:
        assert json.loads(out)["chat_template"]["generation_suffix"] == "<｜Assistant｜><think>\n"


def test_module_entry_point_dry_run(repo_root, tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "selfcorr.run", "--dataset", "deepmath", "--mode", "test", "--dry-run", "--json",
         "--artifact-root", str(tmp_path)],
        capture_output=True, text=True, timeout=120, env=_subprocess_env(repo_root), cwd=repo_root,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["dataset"]["id"] == "deepmath_103k"


def test_existing_manifest_is_refused_with_a_cli_level_message(capsys, tmp_path):
    target = tmp_path / "manifest.json"
    assert run(capsys, "plan", "--dataset", "s1", "--mode", "test", "--manifest-out", str(target))[0] == 0
    before = target.read_bytes()
    code, _, err = run(capsys, "plan", "--dataset", "s1", "--mode", "test", "--manifest-out", str(target))
    assert code == 2 and "choose a new --manifest-out path" in err and "overwrite=True" not in err
    assert target.read_bytes() == before
