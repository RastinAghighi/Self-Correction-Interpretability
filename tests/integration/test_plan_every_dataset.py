"""Integration: every registered dataset is planned in every mode, and every plan yields a valid manifest.

This exercises configuration -> registry -> gates -> planner -> manifest -> disk for all 14 sources. It does not
touch real data (that is the dataset suite: tests/unit/test_data_*.py offline, tests/realdata online).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from selfcorr.config.registry import Registry
from selfcorr.contracts import RunManifest, read_json_record, write_json_record
from selfcorr.orchestration.gates import RunRequest
from selfcorr.orchestration.planner import build_manifest, build_plan

DATASET_IDS = sorted(Registry.load(Path(__file__).resolve().parents[2] / "configs").datasets)
NOW = datetime(2026, 11, 26, tzinfo=timezone.utc)


@pytest.mark.parametrize("mode", ["test", "pilot", "full"])
@pytest.mark.parametrize("dataset_id", DATASET_IDS)
def test_plan_and_manifest_for_every_dataset(registry, repo_root, tmp_path, dataset_id, mode):
    plan = build_plan(registry, RunRequest(dataset=dataset_id, mode=mode, artifact_root=str(tmp_path)),
                      repo_root=repo_root, env={})
    failed = {g.name for g in plan.gates if g.status == "fail"}
    ds = registry.datasets[dataset_id]
    if ds.protected:
        assert "dataset_role" in failed
    elif mode == "test":
        assert not failed, failed
    else:
        # M2: no legacy per-dataset pilot/full run can pass: the shared-pool prerequisites (validated master-pool
        # release, research-role assignment, M3-M6 pipeline) replace the retired ownership gate (D-133, D-158).
        assert "shared_pool_prerequisites" in failed and "authorization" in failed

    manifest = build_manifest(plan, registry, dry_run=True, repo_root=repo_root, now=NOW)
    assert manifest.dataset_id == dataset_id and manifest.mode == mode
    assert manifest.run_relpath.startswith(f"{plan.profile.artifact_namespace}/")
    path = write_json_record(tmp_path / "manifest.json", manifest)
    assert read_json_record(path, expected=RunManifest) == manifest
