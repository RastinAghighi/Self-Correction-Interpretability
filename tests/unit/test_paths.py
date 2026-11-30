"""Cross-platform artifact paths and namespace separation."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

import pytest

from selfcorr.errors import ArtifactPathError
from selfcorr.storage.paths import ArtifactLayout, resolve_artifact_root, to_artifact_relpath


@pytest.mark.parametrize(
    "bad",
    [
        "",
        " test/a",
        "/abs/path",
        "C:/data",
        "c:relative",
        "\\\\server\\share\\x",
        "test\\a\\b",
        "../escape",
        "test/../../escape",
        "test/con",
        "test/NUL.txt",
        "test/trailing.",
        "test/has space",
        "test/colon:stream",
    ],
)
def test_unsafe_or_non_portable_paths_are_rejected(bad):
    with pytest.raises(ArtifactPathError):
        to_artifact_relpath(bad)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("test/a/b.jsonl", "test/a/b.jsonl"),
        ("./test//a/", "test/a"),
        ("scientific/slot_01/runs/run_20261126T000000Z_aaaaaaaa_bbbbbb/traces", None),
    ],
)
def test_portable_paths_are_normalized(raw, expected):
    rel = to_artifact_relpath(raw)
    assert isinstance(rel, PurePosixPath)
    assert str(rel) == (expected or raw)


def test_layout_keeps_namespaces_apart(tmp_path):
    test_layout = ArtifactLayout.for_namespace(tmp_path, "test")
    rel = test_layout.stage_relpath("slot_01", "run_x", "traces")
    assert str(rel) == "test/slot_01/runs/run_x/traces"
    absolute = test_layout.resolve(rel)
    assert absolute == tmp_path.resolve() / "test" / "slot_01" / "runs" / "run_x" / "traces"
    assert test_layout.relative(absolute) == rel
    with pytest.raises(ArtifactPathError, match="outside the 'test' namespace"):
        test_layout.resolve("scientific/slot_01/runs/run_x")
    sci = ArtifactLayout.for_namespace(tmp_path, "scientific")
    with pytest.raises(ArtifactPathError, match="outside the 'scientific' namespace"):
        sci.resolve(rel)


def test_layout_validation(tmp_path):
    with pytest.raises(ArtifactPathError, match="unknown artifact namespace"):
        ArtifactLayout.for_namespace(tmp_path, "scratch")
    layout = ArtifactLayout.for_namespace(tmp_path, "test")
    with pytest.raises(ArtifactPathError, match="unknown stage directory"):
        layout.stage_relpath("slot_01", "run_x", "weights")
    with pytest.raises(ArtifactPathError, match="not inside the artifact root"):
        layout.relative(tmp_path.parent / "elsewhere")


def test_artifact_root_resolution_order(tmp_path):
    default = tmp_path / "default"
    assert resolve_artifact_root(tmp_path / "arg", default=default, env={"SELFCORR_ARTIFACT_ROOT": "x"}) == (
        (tmp_path / "arg").resolve(), "argument")
    env_root = tmp_path / "volume"
    assert resolve_artifact_root(None, default=default, env={"SELFCORR_ARTIFACT_ROOT": str(env_root)}) == (
        env_root.resolve(), "environment")
    assert resolve_artifact_root(None, default=default, env={}) == (default.resolve(), "default")


def test_stored_paths_are_identical_across_platforms(tmp_path):
    # The relative form never depends on the host's separator.
    layout = ArtifactLayout.for_namespace(tmp_path, "test")
    rel = layout.run_relpath("unassigned_deepmath_103k", "run_y")
    assert "\\" not in str(rel) and rel.as_posix() == str(rel)
    assert isinstance(layout.resolve(rel), Path)
