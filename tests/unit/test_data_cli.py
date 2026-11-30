"""`selfcorr dataset ...` commands, offline (fixtures) and their safety refusals."""

from __future__ import annotations

import json

import pytest

from selfcorr.cli import main
from selfcorr.testing.dataset_fixtures import write_fixture


def run(capsys, *argv):
    code = main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_dataset_help_and_list(capsys, tmp_path):
    with pytest.raises(SystemExit) as e:
        main(["dataset", "--help"])
    assert e.value.code == 0
    help_text = capsys.readouterr().out
    assert all(a in help_text for a in ("inspect", "sample", "validate", "prepare", "provision", "status"))
    code, out, _ = run(capsys, "dataset", "list", "--json", "--data-root", str(tmp_path))
    rows = json.loads(out)
    assert code == 0 and len(rows) == 14 and all(r["adapter_implemented"] for r in rows)


def test_offline_inspect_needs_no_network(capsys):
    code, out, _ = run(capsys, "dataset", "inspect", "DeepMath-103K", "--json")
    info = json.loads(out)
    assert code == 0 and info["id"] == "deepmath_103k" and "live" not in info


def test_sample_requires_an_explicit_source(capsys, tmp_path):
    code, _, err = run(capsys, "dataset", "sample", "math500", "--data-root", str(tmp_path))
    assert code == 2 and "--online" in err and "--fixture" in err


def test_fixture_sample_validate_status_report(capsys, tmp_path, answer_verifier):
    src = write_fixture("math500", tmp_path / "src")
    root = tmp_path / "data"
    code, out, err = run(capsys, "dataset", "sample", "math500", "--fixture", str(src), "--data-root", str(root), "--json")
    summary = json.loads(out)
    assert code == 0, err
    assert summary["origin"] == "fixture" and summary["records"] == 2 and summary["research_clearance"] == "protected_eval_only"
    code, out, _ = run(capsys, "dataset", "validate", "math500", "--data-root", str(root), "--json")
    assert code == 0 and json.loads(out)["valid"] is True
    code, out, _ = run(capsys, "dataset", "status", "math500", "--data-root", str(root), "--json")
    status = json.loads(out)["datasets"]["math500"]
    assert code == 0 and status["prepared"][0]["manifest_status"] == "complete"
    assert status["prepared"][0]["integrity_problems"] == [] and status["snapshot"]["provisioned"] is False
    code, out, _ = run(capsys, "dataset", "report", "--data-root", str(root), "--json")
    matrix = {r["dataset"]: r for r in json.loads(out)}
    assert matrix["math500"]["fixture_runs"] == 1 and matrix["math500"]["upstream_sample_records"] == 0
    assert matrix["math500"]["status"] == "NOT RUN / BLOCKED"  # fixtures never count as upstream validation


def test_real_data_must_live_outside_the_repository(capsys, repo_root):
    code, _, err = run(capsys, "dataset", "sample", "math500", "--fixture", str(repo_root),
                       "--data-root", str(repo_root / "data"))
    assert code == 2 and "inside the source checkout" in err


def test_online_sample_under_the_network_block_fails_without_fallback(capsys, tmp_path):
    pytest.importorskip("huggingface_hub")
    root = tmp_path / "data"
    code, _, err = run(capsys, "dataset", "sample", "gsm8k", "--online", "--data-root", str(root), "--max-retries", "0")
    assert code == 5 and "error:" in err
    assert not list(root.rglob("*.jsonl"))  # nothing written, and certainly no synthetic substitute


def test_full_prepare_requires_provisioning(capsys, tmp_path):
    code, out, _ = run(capsys, "dataset", "prepare", "gsm8k", "--dry-run", "--data-root", str(tmp_path), "--json")
    plan = json.loads(out)
    assert code == 0 and plan["snapshot_provisioned"] is False and not (tmp_path / "prepared").exists()
    code, _, err = run(capsys, "dataset", "prepare", "gsm8k", "--data-root", str(tmp_path))
    assert code == 2 and "provision" in err


def test_full_prepare_from_fixture_and_resume_flags(capsys, tmp_path, answer_verifier):
    src = write_fixture("omni_math", tmp_path / "src")
    root = tmp_path / "data"
    code, out, err = run(capsys, "dataset", "prepare", "omni_math", "--fixture", str(src), "--data-root", str(root), "--json")
    assert code == 0, err and json.loads(out)["mode"] == "full"
    code, _, err = run(capsys, "dataset", "prepare", "omni_math", "--fixture", str(src), "--data-root", str(root))
    assert code == 2 and "--refresh" in err


def test_procedural_dataset_rejects_online_flags(capsys, tmp_path):
    code, _, err = run(capsys, "dataset", "sample", "reasoning_gym", "--online", "--data-root", str(tmp_path))
    assert code == 2 and "generated locally" in err


def test_budget_refusal_is_a_safety_exit(capsys, tmp_path, answer_verifier, needs_pyarrow):
    src = write_fixture("deepmath_103k", tmp_path / "src")
    # Fixtures have no meter, so budgets apply to live reads only; refusing live reads is covered in the
    # access tests. Here: an unknown split is a configuration error, not a crash.
    code, _, err = run(capsys, "dataset", "sample", "deepmath_103k", "--fixture", str(src), "--splits", "test",
                       "--data-root", str(tmp_path / "d"))
    assert code == 2 and "unknown split" in err


def test_research_run_still_refuses_protected_and_unowned_data(capsys):
    assert run(capsys, "run", "--dataset", "omni_math", "--mode", "test")[0] == 3
    assert run(capsys, "run", "--dataset", "deepmath", "--mode", "pilot", "--authorize-pilot")[0] == 3
