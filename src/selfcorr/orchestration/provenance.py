"""Code, environment and configuration provenance for manifests and records."""

from __future__ import annotations

import platform
import re
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Optional

from .. import __version__

TRACKED_PACKAGES = (
    "selfcorr",
    "pydantic",
    "PyYAML",
    "pytest",
    "torch",
    "transformers",
    "accelerate",
    "vllm",
    "datasets",
    "huggingface_hub",
    "tokenizers",
    "math-verify",
    "numpy",
    "scipy",
    "scikit-learn",
    "optuna",
    "datatrove",
    "zarr",
    "reasoning-gym",
)


def _git(repo_root: Path, *args: str) -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(repo_root), *args], capture_output=True, text=True, timeout=15, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def git_state(repo_root: Path) -> dict:
    """Commit, dirty flag and branch of ``repo_root``; ``available=False`` when it is not its own Git work tree."""
    unavailable = {"available": False, "commit": None, "dirty": None, "branch": None}
    toplevel = _git(repo_root, "rev-parse", "--show-toplevel")
    if toplevel is None:
        return unavailable
    try:
        if Path(toplevel).resolve() != Path(repo_root).resolve():
            return unavailable  # an enclosing repository, not this checkout
    except OSError:
        return unavailable
    commit = _git(repo_root, "rev-parse", "--verify", "HEAD")
    if commit is not None and not re.fullmatch(r"[0-9a-f]{40}", commit):
        commit = None
    status = _git(repo_root, "status", "--porcelain")
    branch = _git(repo_root, "rev-parse", "--abbrev-ref", "HEAD") if commit else None
    return {"available": True, "commit": commit, "dirty": None if status is None else bool(status), "branch": branch}


def package_versions(names: tuple[str, ...] = TRACKED_PACKAGES) -> dict[str, Optional[str]]:
    versions: dict[str, Optional[str]] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def environment_info() -> dict:
    """Interpreter and platform facts. Deliberately excludes host names, user names and paths."""
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "selfcorr_version": __version__,
        "packages": package_versions(),
    }
