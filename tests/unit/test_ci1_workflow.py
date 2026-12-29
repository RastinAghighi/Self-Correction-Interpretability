"""CI-1: the structure of .github/workflows/cpu-tests.yml. It reads the file only; that GitHub accepts and runs it is shown there."""

from __future__ import annotations

import re

import pytest
import yaml

BOTH = ["ubuntu-latest", "windows-latest"]


@pytest.fixture(scope="module")
def jobs(repo_root):
    text = (repo_root / ".github" / "workflows" / "cpu-tests.yml").read_text(encoding="utf-8")
    return yaml.safe_load(text)["jobs"]


def minutes(job, os):
    """The one form of expression that the file uses: a number, or ``matrix.os == 'X' && N || M``."""
    value = job["timeout-minutes"]
    if type(value) is int:
        return value
    m = re.fullmatch(r"\$\{\{ matrix\.os == '([a-z-]+)' && ([1-9]\d*) \|\| ([1-9]\d*) \}\}", value)
    assert m and m[1] in job["strategy"]["matrix"]["os"], value
    return int(m[2] if os == m[1] else m[3])


def test_every_job_keeps_its_matrix_and_its_limit(jobs):
    assert {k: v["strategy"] for k, v in jobs.items()} == {
        "test": {"fail-fast": False, "matrix": {"os": BOTH, "python": ["3.11", "3.12"]}},
        "data-extras": {"fail-fast": False, "matrix": {"os": BOTH, "python": ["3.12"]}},
        "models": {"fail-fast": False, "matrix": {"os": BOTH}}}
    assert all(v["runs-on"] == "${{ matrix.os }}" and "if" not in v for v in jobs.values())
    assert {(k, os): minutes(v, os) for k, v in jobs.items() for os in BOTH} == {
        ("test", BOTH[0]): 20, ("test", BOTH[1]): 20, ("data-extras", BOTH[0]): 30, ("data-extras", BOTH[1]): 60,
        ("models", BOTH[0]): 60, ("models", BOTH[1]): 120}


def test_every_job_runs_the_whole_suite_offline(jobs):
    runs = {k: [s["run"].strip() for s in v["steps"] if "pytest" in s.get("run", "")] for k, v in jobs.items()}
    twice = ["python -m pytest -q -ra", "python -m pytest -q -ra -p no:cacheprovider"]
    assert runs == {"test": twice, "data-extras": twice, "models": twice[:1]}
    assert any("selfcorr generate smoke --model tiny_llama_32l" in s.get("run", "") for s in jobs["models"]["steps"])
    for k, v in jobs.items():
        assert v["env"] == {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}, k
        assert not any("continue-on-error" in s for s in v["steps"]) and "continue-on-error" not in v
        conditional = [s["name"] for s in v["steps"] if "if" in s]
        assert conditional == {"test": [], "data-extras": ["Install procedural extra (Linux only)"],
                               "models": ["Install CPU torch (Linux CPU wheel index)"]}[k]
