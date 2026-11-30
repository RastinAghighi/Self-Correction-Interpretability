"""Stage registry (explicit failure for unimplemented stages) and provenance collection."""

from __future__ import annotations

import getpass
import json
import re
import shutil
import socket
import subprocess

import pytest

from selfcorr.data.adapters import ADAPTERS, get_adapter
from selfcorr.errors import ConfigError, StageNotImplementedError
from selfcorr.orchestration.provenance import environment_info, git_state, package_versions
from selfcorr.orchestration.stages import PIPELINE, ROADMAP, get_stage, require_implemented


def test_only_configuration_validation_is_implemented():
    assert [s.name for s in PIPELINE if s.implemented] == ["validate_configuration"]
    assert require_implemented("validate_configuration").roadmap_stage == 0


@pytest.mark.parametrize("stage", [s for s in PIPELINE if not s.implemented], ids=lambda s: s.name)
def test_unimplemented_stages_fail_with_their_roadmap_stage(stage):
    with pytest.raises(StageNotImplementedError, match=f"roadmap stage {stage.roadmap_stage}: "):
        require_implemented(stage.name)


def test_stage_lookup_and_roadmap():
    assert sorted(ROADMAP) == list(range(1, 14))
    assert all(s.roadmap_stage == 0 or s.roadmap_stage in ROADMAP for s in PIPELINE)
    with pytest.raises(ConfigError, match="unknown pipeline stage"):
        get_stage("train_sae")


def test_every_dataset_has_an_implemented_adapter_of_its_source_kind(registry):
    # Stage 2 replaced the Stage 1 'registered but not implemented' contract.
    for ds in registry.datasets.values():
        adapter = get_adapter(ds.adapter)
        assert ADAPTERS[ds.adapter].implemented and adapter.source_kind == ds.source.kind, ds.id
    with pytest.raises(ConfigError, match="unknown dataset adapter"):
        get_adapter("hf_missing")


def test_git_state_outside_a_repository(tmp_path):
    assert git_state(tmp_path) == {"available": False, "commit": None, "dirty": None, "branch": None}


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_git_state_tracks_commit_and_dirty_flag(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                        "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "f.txt").write_text("a\n", encoding="utf-8")
    git("add", "f.txt")
    git("commit", "-q", "-m", "init")
    clean = git_state(tmp_path)
    assert clean["available"] and re.fullmatch(r"[0-9a-f]{40}", clean["commit"]) and clean["dirty"] is False
    (tmp_path / "f.txt").write_text("b\n", encoding="utf-8")
    assert git_state(tmp_path)["dirty"] is True
    # A subdirectory of a repository is not its own checkout.
    (tmp_path / "sub").mkdir()
    assert git_state(tmp_path / "sub")["available"] is False


def test_environment_info_contains_no_identity():
    info = environment_info()
    assert {"python", "system", "machine", "packages", "selfcorr_version"} <= set(info)
    dumped = json.dumps(info)
    hostname = socket.gethostname()
    if len(hostname) >= 4:
        assert hostname not in dumped
    try:
        user = getpass.getuser()
    except Exception:  # pragma: no cover - no user database
        user = ""
    if len(user) >= 4:
        assert user not in dumped


def test_package_versions_report_missing_packages():
    versions = package_versions(("pydantic", "definitely-not-a-real-package-xyz"))
    assert versions["pydantic"] and versions["definitely-not-a-real-package-xyz"] is None
