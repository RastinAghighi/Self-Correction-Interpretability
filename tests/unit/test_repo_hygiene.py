"""Repository hygiene: credentials and large research artifacts must never be committed."""

from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SKIP_DIRS = {".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache", "artifacts", "node_modules", "_checkouts",
             ".mypy_cache", ".ruff_cache", "build", "dist"}
UNRELATED = {"tatus --short"}                          # a local file of the owner that nothing here opens (TV-I2.3)
SOURCE_ROOTS = ("src", "configs", "tests", "docs", "scripts", "third_party", "constraints", "containers", ".github")
REQUIRED_IGNORES = [
    "/artifacts/", "/data/", "/models/", "/hf_cache/", ".cache/",
    "*.safetensors", "*.bin", "*.pt", "*.pth", "*.gguf", "*.npy", "*.npz", "*.zarr/", "*.parquet", "*.arrow",
    ".env", "!.env.example", "credentials*.json", "hf_token*", ".venv/", "venv/", "__pycache__/",
    "third_party/_checkouts/", "*.tmp",
]
FORBIDDEN_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".onnx", ".npy", ".npz", ".h5", ".hdf5",
                      ".parquet", ".arrow", ".pkl", ".pickle"}
MAX_TRACKED_BYTES = 2 * 1024 * 1024
SECRET_PATTERNS = [
    re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile("-----BEGIN " + r"[A-Z ]*PRIVATE KEY-----"),
]


def _ignore_lines() -> list[str]:
    text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]


def _walk(roots=None):
    bases = [REPO_ROOT / r for r in roots] if roots else [REPO_ROOT]
    for base in bases:
        if not base.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info")]
            for name in filenames:
                if name in UNRELATED:
                    continue
                if name.startswith(".env") and name != ".env.example":
                    continue  # local, git-ignored credentials files are expected on developer machines
                yield Path(dirpath) / name


def test_gitignore_covers_weights_data_activations_caches_and_secrets():
    missing = [p for p in REQUIRED_IGNORES if p not in _ignore_lines()]
    assert not missing, f".gitignore lacks {missing}"


def test_unanchored_directory_patterns_do_not_hide_source_directories():
    patterns = [p for p in _ignore_lines() if p.endswith("/") and not p.startswith(("/", "!")) and "/" not in p[:-1]]
    hidden = []
    for root in ("src", "configs", "tests", "docs"):
        for dirpath, dirnames, _ in os.walk(REPO_ROOT / root):
            # Directories that are themselves meant to be ignored are not "source" directories.
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info")]
            for d in dirnames:
                if any(fnmatch.fnmatch(d, p[:-1]) for p in patterns):
                    hidden.append(f"{Path(dirpath, d).relative_to(REPO_ROOT).as_posix()} (pattern matches)")
    assert not hidden, f"source directories would be git-ignored: {hidden}"


def test_env_example_contains_no_values():
    for line in (REPO_ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            key, _, value = line.partition("=")
            assert value.strip() == "", f".env.example must not carry a value for {key}"


def test_no_credentials_in_the_tree():
    offenders = []
    for path in _walk():
        if path.suffix.lower() in FORBIDDEN_SUFFIXES or path.stat().st_size > MAX_TRACKED_BYTES:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for pattern in SECRET_PATTERNS:
            if pattern.search(text):
                offenders.append(f"{path.relative_to(REPO_ROOT).as_posix()}: {pattern.pattern}")
    assert not offenders, f"possible credentials: {offenders}"


def test_no_weights_datasets_or_large_files_in_source_directories():
    offenders = []
    for path in _walk(SOURCE_ROOTS):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            offenders.append(f"{rel} (forbidden type)")
        elif path.stat().st_size > MAX_TRACKED_BYTES:
            offenders.append(f"{rel} ({path.stat().st_size} bytes)")
    assert not offenders, offenders


def test_source_never_bypasses_record_validation():
    """pydantic's model_construct skips every validator (and therefore every research invariant)."""
    offenders = [p.relative_to(REPO_ROOT).as_posix() for p in _walk(("src",)) if p.suffix == ".py"
                 and "model_construct(" in p.read_text(encoding="utf-8")]
    assert not offenders, offenders
