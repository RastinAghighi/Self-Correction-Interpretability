"""Shared fixtures. Every test runs with outbound network blocked and Hugging Face offline mode set, unless it
is marked ``@pytest.mark.network`` (deselected by default in pyproject.toml)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable

import pytest
import yaml

from selfcorr.config.registry import Registry
from selfcorr.testing.guards import OFFLINE_ENV, block_network

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


@pytest.fixture(autouse=True)
def _offline_and_isolated(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    for key, value in OFFLINE_ENV.items():
        monkeypatch.setenv(key, value)
    for key in ("SELFCORR_ARTIFACT_ROOT", "SELFCORR_CONFIG_DIR", "SELFCORR_COLLECTION_TARGETS", "HF_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    if request.node.get_closest_marker("network") is not None:
        yield
    else:
        with block_network():
            yield


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def registry() -> Registry:
    return Registry.load(CONFIG_DIR)


@pytest.fixture
def config_copy(tmp_path: Path) -> Path:
    """A private, mutable copy of the real configuration directory."""
    target = tmp_path / "configs"
    shutil.copytree(CONFIG_DIR, target)
    return target


@pytest.fixture(scope="session")
def answer_verifier():
    """One Math-Verify worker for the whole session (startup imports sympy). Skips if the 'verify' extra is absent."""
    pytest.importorskip("math_verify", reason="answer-validation tests need the 'verify' extra")
    from selfcorr.data.answers import AnswerVerifier

    verifier = AnswerVerifier(timeout_s=10.0)
    yield verifier
    verifier.close()


@pytest.fixture
def needs_pyarrow():
    pytest.importorskip("pyarrow", reason="Parquet fixtures need the 'data' extra")


@pytest.fixture
def mutate_yaml() -> Callable[[Path, Callable[[dict], None]], None]:
    def apply(path: Path, change: Callable[[dict], None]) -> None:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        change(data)
        path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")

    return apply
