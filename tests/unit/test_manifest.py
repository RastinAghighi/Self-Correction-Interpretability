"""Run manifest creation and validation."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from selfcorr.contracts import RunManifest, read_json_record, write_json_record
from selfcorr.errors import SchemaError
from selfcorr.orchestration.gates import RunRequest
from selfcorr.orchestration.planner import build_manifest, build_plan

NOW = datetime(2026, 11, 26, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def test_plan(registry, repo_root, tmp_path):
    return build_plan(registry, RunRequest(dataset="deepmath", mode="test", artifact_root=str(tmp_path)),
                      repo_root=repo_root, env={})


def test_planned_manifest_captures_configuration_and_provenance(test_plan, registry, repo_root):
    manifest = build_manifest(test_plan, registry, dry_run=True, repo_root=repo_root, now=NOW)
    assert manifest.status == "planned" and manifest.dry_run
    assert manifest.run_id.startswith("run_20261126T120000Z_" + registry.config_digest[:8])
    assert manifest.run_relpath == f"test/unassigned_deepmath_103k/runs/{manifest.run_id}"
    assert manifest.config_digest == registry.config_digest
    assert manifest.config_files == dict(registry.file_digests)
    assert manifest.subject_model.id == "tiny_llama_4l" and manifest.annotator_model is None
    assert [s.status for s in manifest.stages][:2] == ["pending", "not_implemented"]
    # M2: no per-experiment targets are recorded; the manifest names the pooled architecture (D-139).
    assert manifest.collection_targets["architecture"] == "shared_master_pool"
    assert manifest.collection_targets["per_experiment_targets"] is None and manifest.experiment_id is None
    assert manifest.environment["packages"]["pydantic"]  # installed in every supported environment
    assert isinstance(manifest.git.available, bool)


def test_manifest_round_trips_through_disk(test_plan, registry, repo_root, tmp_path):
    manifest = build_manifest(test_plan, registry, dry_run=True, repo_root=repo_root, now=NOW)
    path = write_json_record(tmp_path / "manifest.json", manifest)
    assert read_json_record(path, expected=RunManifest) == manifest
    with pytest.raises(FileExistsError):
        write_json_record(path, manifest)


def _variant(manifest: RunManifest, **changes) -> dict:
    data = manifest.to_dict()
    data.update(changes)
    return data


def test_manifest_invariants(test_plan, registry, repo_root):
    manifest = build_manifest(test_plan, registry, dry_run=True, repo_root=repo_root, now=NOW)
    with pytest.raises(SchemaError, match="dry-run manifest can only have status 'planned'"):
        RunManifest.from_dict(_variant(manifest, status="running"))
    failed_gate = [{"name": "authorization", "status": "fail", "detail": "x"}]
    with pytest.raises(SchemaError, match="failed safety gates cannot be running"):
        RunManifest.from_dict(_variant(manifest, status="running", dry_run=False, gates=failed_gate))
    with pytest.raises(SchemaError, match="test runs write to the test namespace"):
        RunManifest.from_dict(_variant(manifest, artifact_namespace="scientific",
                                       run_relpath=manifest.run_relpath.replace("test/", "scientific/", 1)))
    with pytest.raises(SchemaError, match="inside the manifest's artifact namespace"):
        RunManifest.from_dict(_variant(manifest, run_relpath="scientific/x"))


def test_scientific_runs_require_clean_git(registry, repo_root, tmp_path):
    plan = build_plan(registry, RunRequest(dataset="deepmath", mode="pilot", artifact_root=str(tmp_path)),
                      repo_root=repo_root, env={})
    planned = build_manifest(plan, registry, dry_run=True, repo_root=repo_root, now=NOW)
    assert planned.artifact_namespace == "scientific"  # planning a refused pilot is allowed and recorded
    data = _variant(planned, status="running", dry_run=False, gates=[],
                    git={"available": True, "commit": None, "dirty": True, "branch": None})
    with pytest.raises(SchemaError, match="clean, committed checkout"):
        RunManifest.from_dict(data)


def test_tampered_config_file_list_is_detected(test_plan, registry, repo_root):
    """Regression: config_digest was not checked against config_files."""
    manifest = build_manifest(test_plan, registry, dry_run=True, repo_root=repo_root, now=NOW)
    files = dict(manifest.config_files)
    files["datasets/omni_math.yaml"] = "0" * 64
    with pytest.raises(SchemaError, match="config_digest does not match config_files"):
        RunManifest.from_dict(_variant(manifest, config_files=files))
    with pytest.raises(SchemaError, match="does not embed"):
        RunManifest.from_dict(_variant(manifest, run_id="run_20261126T120000Z_00000000_abcdef"))
