"""The complete V0 workflow in separate processes that share only their files, and a run of a few thousand questions (GD-I2)."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("numpy", reason="the V0 deduplication needs numpy")
pytest.importorskip("torch", reason="the V0 deduplication needs torch")
pytest.importorskip("pyarrow", reason="the synthetic source files are Parquet files")
pytest.importorskip("tokenizers", reason="the characterization measures tokens")


def test_the_demonstration_shows_what_it_claims(tmp_path):
    from selfcorr.testing.v0_demo import demonstrate

    said = demonstrate(tmp_path / "o")
    assert said["checks"] and all(said["checks"].values()) and len(said["checks"]) >= 15
    assert json.loads((tmp_path / "o" / "demonstration.json").read_text(encoding="utf-8"))["checks"] == said["checks"]


def test_a_larger_population_passes_through_real_files_and_databases(tmp_path):
    from selfcorr.testing.v0_scale import measure

    m = measure(2000, 600, tmp_path / "s")
    p = m["release"]["populations"]
    assert m["records"] > 3000 and p["canonical_questions"] == m["canonical_questions"] == p["retained"] + p["exclusions"] and p["relationships"] > 1000
    assert set(m["relationships"]) == {"verified"} and p["gaps"] == p["unresolved"] == 0
