"""Migration scans: no blocking findings among the files Git would carry, every file categorized, and the scans
detect what they claim to detect (planted samples in a temporary repository)."""

from __future__ import annotations

import importlib.util
import subprocess

import pytest

from tests.unit.test_repo_hygiene import REPO_ROOT


def _module():
    spec = importlib.util.spec_from_file_location("repository_inventory", REPO_ROOT / "scripts" / "repository_inventory.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _in_git_work_tree() -> bool:
    try:
        return subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--is-inside-work-tree"],
                              capture_output=True, text=True).stdout.strip() == "true"
    except OSError:
        return False


@pytest.mark.skipif(not _in_git_work_tree(), reason="not a Git work tree (e.g. a source archive): nothing to inventory")
def test_repository_has_no_blocking_findings():
    inv = _module()
    paths = inv.files()
    findings = inv.scan(paths)
    assert {k: v for k, v in findings.items() if k in inv.BLOCKING} == {}
    cats = inv.categorize(paths)
    assert sum(len(v) for v in cats.values()) == len(paths)
    assert "docs/RESEARCH_DECISIONS.md" in cats["Research decisions"] and cats["CI workflows"]


def test_scans_detect_planted_problems(tmp_path, monkeypatch):
    if subprocess.run(["git", "--version"], capture_output=True).returncode != 0:
        pytest.skip("git unavailable")
    inv = _module()
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / "settings.json").write_text("{}", encoding="utf-8")
    # samples are assembled at run time so this test file itself never matches the scans
    bs, nl = chr(92), chr(10)
    planted = ("path C:" + bs + "Users" + bs + "someone" + bs + "x" + nl + "Co-" + "Authored-By: Bot <noreply@"
               + "anthropic.com>" + nl + "key " + "hf_" + "a" * 34 + nl)
    (tmp_path / "notes.md").write_text(planted, encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"\x00\x01")
    (tmp_path / "run.log").write_text("x", encoding="utf-8")
    monkeypatch.setattr(inv, "ROOT", tmp_path)
    f = inv.scan(inv.files())
    for k in ("agent_config", "personal_absolute_path", "ai_attribution_or_promotion", "secret", "model_or_dataset_file",
              "temporary_artifact"):
        assert f.get(k), k


def test_the_unrelated_local_file_is_never_opened(tmp_path, monkeypatch):
    """TV-I2.3: it is dropped by name before any scan, inventory or digest could read it."""
    from pathlib import Path

    if subprocess.run(["git", "--version"], capture_output=True).returncode != 0:
        pytest.skip("git unavailable")
    spec = importlib.util.spec_from_file_location("release_inventory", REPO_ROOT / "scripts" / "release_inventory.py")
    release = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(release)
    inv, name = _module(), "tatus --short"
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for n in (name, "kept.md"):
        (tmp_path / n).write_text("x", encoding="utf-8")
    touched, before = [], {k: getattr(Path, k) for k in ("read_text", "read_bytes", "stat", "is_file")}
    for k, real in before.items():
        monkeypatch.setattr(Path, k, lambda self, *a, _r=real, **kw: (touched.append(self.name), _r(self, *a, **kw))[1])
    for mod in (inv, release):
        monkeypatch.setattr(mod, "ROOT", tmp_path)
    assert inv.files() == ["kept.md"] and inv.scan(inv.files()) is not None
    assert set(release.working_tree()) == {"kept.md"}
    assert name not in touched and "kept.md" in touched
