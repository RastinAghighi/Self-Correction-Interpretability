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


def _miniature(tmp_path_factory, name: str, defect: float = 0.0):
    from selfcorr.testing import tv_qualification_world as M

    w = M.MiniatureCampaign(tmp_path_factory.mktemp(name) / "w")
    return w.complete(**({"defect": M.numerical_defect(defect)} if defect else {}))


@pytest.fixture(scope="session")
def qualified_world(needs_models, tmp_path_factory):
    """A complete synthetic miniature campaign without a finding. Shared and expensive: tests restore what they change."""
    return _miniature(tmp_path_factory, "qualified")


@pytest.fixture(scope="session")
def drifted_world(needs_models, tmp_path_factory):
    """The same with a small numerical error in the batch of two: open investigations."""
    return _miniature(tmp_path_factory, "drifted", 0.01)


@pytest.fixture(scope="session")
def failed_world(needs_models, tmp_path_factory):
    """The same with a larger one: numerical failures."""
    return _miniature(tmp_path_factory, "failed", 0.05)


@pytest.fixture
def derivable_qualification(monkeypatch):
    """TEST STAND-IN (TV-I2.3) for tests about OTHER readiness rules: every multi-metric record is taken as derivable from
    live evidence. The rule itself has no switch in the source; tests/unit/test_tv_i23_gate.py exercises it."""
    from selfcorr.validation.technical import qualification

    monkeypatch.setattr(qualification, "gate_problems", lambda *a, **k: [])


@pytest.fixture
def needs_pyarrow():
    pytest.importorskip("pyarrow", reason="Parquet fixtures need the 'data' extra")


# For modules that also hold tests without these packages; a module that needs them throughout skips itself at its top.
# Session scope: they are set up before the expensive module fixtures. An installed but broken package is no reason to
# skip: tests/unit/test_logging_and_guards.py fails for it.
@pytest.fixture(scope="session")
def needs_numpy():
    pytest.importorskip("numpy", reason="needs the 'dedup' extra (numpy)")


@pytest.fixture(scope="session")
def needs_torch():
    pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
    pytest.importorskip("numpy", reason="needs the 'dedup' extra (numpy)")       # stored tensors are encoded with it


@pytest.fixture(scope="session")
def needs_models(needs_torch):
    """PyTorch and Transformers: the tiny random-weight model, its tokenizer and everything built on them."""
    pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")


@pytest.fixture
def mutate_yaml() -> Callable[[Path, Callable[[dict], None]], None]:
    def apply(path: Path, change: Callable[[dict], None]) -> None:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        change(data)
        path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")

    return apply
