"""Full dataset provisioning: plan, authorize, download (resumable), verify. Intended for the RunPod volume.

* ``plan_provision`` lists exactly the files the dataset's ``data_files`` patterns select at the pinned revision,
  with sizes and LFS SHA-256 hashes from the Hub API. Metadata only; nothing is downloaded.
* ``execute_provision`` refuses unless explicitly authorized with a byte budget covering the planned total and
  enough free disk. It uses ``huggingface_hub.snapshot_download`` (official, resumable, skips files already
  present) into ``<data root>/snapshots/<dataset>/<revision>/``, then verifies sizes and hashes and writes a
  marker. An already verified snapshot is never downloaded again.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from ..errors import BudgetExceededError, ConfigError, SafetyGateError
from .access import SourceAccess, _hub, with_retries
from .budget import DataBudget, check_free_disk
from .store import atomic_write_json, sha256_file

if TYPE_CHECKING:  # pragma: no cover
    from ..config.schema import DatasetConfig

MARKER = ".selfcorr_snapshot.json"


def snapshot_dir(data_root: Path, ds: "DatasetConfig") -> Path:
    return data_root / "snapshots" / ds.id / ds.source.revision


@dataclass
class ProvisionPlan:
    dataset_id: str
    repo_id: str
    revision: str
    snapshot_dir: str
    files: list[dict] = field(default_factory=list)
    total_bytes: int = 0
    already_verified: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def plan_provision(ds: "DatasetConfig", source: SourceAccess, data_root: Path) -> ProvisionPlan:
    if ds.source.kind != "huggingface":
        raise ConfigError(f"{ds.id} is procedural: nothing to download (items are generated from seeds)")
    selected: dict[str, dict] = {}
    for spec in ds.source.data_files:
        matches = source.match(spec.pattern)
        if not matches:
            raise ConfigError(f"{ds.id}: no files match {spec.pattern!r} at the pinned revision")
        for f in matches:
            selected[f.path] = {"path": f.path, "size": f.size, "sha256": f.sha256, "split": spec.split}
    files = [selected[p] for p in sorted(selected)]
    target = snapshot_dir(data_root, ds)
    plan = ProvisionPlan(ds.id, ds.source.repo_id, ds.source.revision, str(target), files,
                         sum(f["size"] or 0 for f in files))
    plan.already_verified = (target / MARKER).is_file() and not verify_snapshot(target, files)
    return plan


def verify_snapshot(directory: Path, files: list[dict]) -> list[str]:
    problems = []
    for f in files:
        path = directory / f["path"]
        if not path.is_file():
            problems.append(f"missing {f['path']}")
            continue
        if f.get("size") is not None and path.stat().st_size != f["size"]:
            problems.append(f"size mismatch {f['path']}: {path.stat().st_size} != {f['size']}")
            continue
        if f.get("sha256") and sha256_file(path) != f["sha256"]:
            problems.append(f"sha256 mismatch {f['path']}")
    return problems


def snapshot_problems(directory: Path) -> list[str]:
    """The files of a provisioned directory against its marker, from their bytes: a marker that remained proves nothing (GD-P1)."""
    files = (load_marker(directory) or {}).get("files") or []
    return verify_snapshot(directory, [{**f, "sha256": f.get("local_sha256") or f.get("sha256")} for f in files])


def execute_provision(plan: ProvisionPlan, *, authorize: bool, max_download_bytes: Optional[int],
                      budget: DataBudget) -> dict:
    if plan.already_verified:
        return {"status": "already_verified", "snapshot_dir": plan.snapshot_dir, "downloaded_bytes": 0}
    if not authorize:
        raise SafetyGateError(
            f"full download of {plan.dataset_id} ({plan.total_bytes} bytes) needs --authorize-download and "
            "--max-download-gb covering the planned total"
        )
    if max_download_bytes is None or plan.total_bytes > max_download_bytes:
        raise BudgetExceededError(
            f"{plan.dataset_id}: planned {plan.total_bytes} bytes exceed the authorized budget {max_download_bytes}"
        )
    target = Path(plan.snapshot_dir)
    check_free_disk(target, int(plan.total_bytes * 1.1), budget)
    hub, _ = _hub()
    with_retries(
        lambda: hub.snapshot_download(repo_id=plan.repo_id, repo_type="dataset", revision=plan.revision,
                                      allow_patterns=[f["path"] for f in plan.files], local_dir=str(target)),
        budget=budget, repo_id=plan.repo_id, revision=plan.revision,
    )
    problems = verify_snapshot(target, plan.files)
    if problems:
        raise SafetyGateError(f"{plan.dataset_id}: downloaded snapshot failed verification: {problems[:5]}")
    atomic_write_json(target / MARKER, {"repo_id": plan.repo_id, "revision": plan.revision, "files": plan.files,
                                        "verified_at": datetime.now(timezone.utc).isoformat()})
    return {"status": "downloaded_and_verified", "snapshot_dir": str(target), "planned_bytes": plan.total_bytes}


def load_marker(directory: Path) -> Optional[dict]:
    path = directory / MARKER
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
