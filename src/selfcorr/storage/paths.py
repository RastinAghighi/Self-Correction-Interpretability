"""Artifact directory conventions and cross-platform path safety.

Artifacts are addressed by *relative POSIX paths* (``scientific/slot_01/runs/<run_id>/traces/part-0000.jsonl``)
inside an artifact root. Relative POSIX paths are stored in records and manifests, so a manifest written on Windows
resolves on the RunPod Linux host and vice versa. The root itself is machine-specific and never hard-coded: it
comes from an explicit argument, ``$SELFCORR_ARTIFACT_ROOT``, or (test/dry-run convenience only) ``./artifacts``.

Namespaces separate test artifacts from scientific artifacts at the top level of the root; nothing produced under
the test profile can be written into the scientific namespace (:meth:`ArtifactLayout.for_namespace`).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal, Optional, Union

from ..errors import ArtifactPathError

ARTIFACT_ROOT_ENV = "SELFCORR_ARTIFACT_ROOT"
NAMESPACES = ("test", "scientific", "technical")       # technical: TV-I2.1, never a source of research material
STAGE_DIRS = (
    "manifests",
    "problems",
    "traces",
    "annotations",
    "activations",
    "probes",
    "directions",
    "evaluations",
    "reports",
    "logs",
    "checkpoints",
)
_WINDOWS_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._@+=-]+$")

RootSource = Literal["argument", "environment", "default"]


def to_artifact_relpath(value: Union[str, PurePosixPath]) -> PurePosixPath:
    """Validate and normalize a relative artifact path.

    Rejects absolute paths (POSIX or Windows), drive letters, UNC paths, ``..`` segments, empty paths, Windows
    reserved device names and characters outside a portable set. Backslashes are rejected rather than guessed at,
    because ``a\\b`` is one file name on Linux and two segments on Windows.
    """
    text = str(value)
    if not text or text.strip() != text:
        raise ArtifactPathError(f"artifact path {text!r} is empty or has surrounding whitespace")
    if "\\" in text:
        raise ArtifactPathError(f"artifact path {text!r} contains a backslash; use '/' separators")
    if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise ArtifactPathError(f"artifact path {text!r} must be relative to the artifact root")
    parts = [p for p in text.split("/") if p not in ("", ".")]
    if not parts:
        raise ArtifactPathError(f"artifact path {text!r} has no segments")
    for part in parts:
        if part == "..":
            raise ArtifactPathError(f"artifact path {text!r} escapes the artifact root")
        if not _SEGMENT_RE.match(part):
            raise ArtifactPathError(f"artifact path segment {part!r} contains non-portable characters")
        if part.split(".")[0].lower() in _WINDOWS_RESERVED:
            raise ArtifactPathError(f"artifact path segment {part!r} is a reserved device name on Windows")
        if part.endswith(".") or part.endswith(" "):
            raise ArtifactPathError(f"artifact path segment {part!r} ends with '.' (invalid on Windows)")
    return PurePosixPath(*parts)


def resolve_artifact_root(explicit: Optional[Union[str, Path]] = None, default: Optional[Path] = None,
                          env: Optional[dict] = None) -> tuple[Path, RootSource]:
    environ = os.environ if env is None else env
    if explicit is not None:
        return Path(explicit).expanduser().resolve(), "argument"
    if environ.get(ARTIFACT_ROOT_ENV):
        return Path(environ[ARTIFACT_ROOT_ENV]).expanduser().resolve(), "environment"
    base = default if default is not None else Path.cwd() / "artifacts"
    return base.resolve(), "default"


def is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


@dataclass(frozen=True)
class ArtifactLayout:
    root: Path
    namespace: str

    def __post_init__(self) -> None:
        if self.namespace not in NAMESPACES:
            raise ArtifactPathError(f"unknown artifact namespace {self.namespace!r}; expected one of {NAMESPACES}")

    @classmethod
    def for_namespace(cls, root: Union[str, Path], namespace: str) -> "ArtifactLayout":
        return cls(Path(root).resolve(), namespace)

    # Relative paths (stored in records and manifests) ---------------------------------------------------------

    def experiment_relpath(self, experiment_key: str) -> PurePosixPath:
        return to_artifact_relpath(f"{self.namespace}/{experiment_key}")

    def run_relpath(self, experiment_key: str, run_id: str) -> PurePosixPath:
        return to_artifact_relpath(f"{self.namespace}/{experiment_key}/runs/{run_id}")

    def stage_relpath(self, experiment_key: str, run_id: str, stage: str) -> PurePosixPath:
        if stage not in STAGE_DIRS:
            raise ArtifactPathError(f"unknown stage directory {stage!r}; expected one of {STAGE_DIRS}")
        return self.run_relpath(experiment_key, run_id) / stage

    # Absolute paths (machine-specific; never stored) --------------------------------------------------------

    def resolve(self, relpath: Union[str, PurePosixPath]) -> Path:
        rel = to_artifact_relpath(relpath)
        if rel.parts[0] != self.namespace:
            raise ArtifactPathError(
                f"artifact path {str(rel)!r} is outside the {self.namespace!r} namespace of this layout"
            )
        path = self.root.joinpath(*rel.parts)
        if not is_within(path, self.root):  # pragma: no cover - defended by to_artifact_relpath
            raise ArtifactPathError(f"{path} escapes the artifact root {self.root}")
        return path

    def relative(self, path: Union[str, Path]) -> PurePosixPath:
        path = Path(path).resolve()
        try:
            rel = path.relative_to(self.root)
        except ValueError:
            raise ArtifactPathError(f"{path} is not inside the artifact root {self.root}") from None
        return to_artifact_relpath(rel.as_posix())
