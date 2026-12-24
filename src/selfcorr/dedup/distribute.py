"""HISTORICAL (slot-era): publish per-dataset cleaned exports to shared storage or a Hugging Face dataset repo, and
fetch one without re-running dedup.

M2: the master-pool engine no longer produces per-dataset cleaned exports (no ownership, no allocation, no split), so
these commands only distribute historical cleaned runs for inspection and the legacy test-mode generation path. A
historical ``final`` label is not a :class:`~selfcorr.contracts.pool.DedupReleaseManifest` and never satisfies the
revised release requirements (D-158). Distribution of master-pool releases is not implemented in M2 (scientific
publication needs authorization).

Layout (identical in a shared directory and in the Hub repo)::

    <dest>/latest.json                      {"run_id": ...}
    <dest>/<run id>/index.json              datasets, record counts, manifest hashes, slot -> dataset
    <dest>/<run id>/<dataset>/manifest.json
    <dest>/<run id>/<dataset>/shards/part-NNNNN.jsonl
    <dest>/<run id>/<dataset>/exclusions.jsonl

Hub uploads need ``--authorize-upload`` and a verified, non-null license for each dataset; repos are created
private. Protected evaluation data is never published (only hash manifests stay in the run directory).

Only a final release (complete scientific run, ``engine.release_status``) is published at the top level and
recorded in ``latest.json``. A partial or test run can be published only with ``infrastructure_test=True``; it goes
under ``infrastructure-test/`` with its own ``latest.json`` and is fetched only with the same flag.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from ..data.store import atomic_write_json
from ..errors import ConfigError, SafetyGateError
from .engine import require_final, runs_root, verify_cleaned, write_cleaned_index

INFRA_PREFIX = "infrastructure-test"


def release_id(run_path: Path) -> str:
    """Published identity: run id + judge fingerprint, so a re-judged run never overwrites earlier copies."""
    state = json.loads((run_path / "run.json").read_text(encoding="utf-8"))
    return state.get("release_id") or run_path.name


def _release_base(run_path: Path, infrastructure_test: bool) -> str:
    """'' for a final release, INFRA_PREFIX for an explicitly allowed infrastructure-test run; refuse otherwise."""
    release = json.loads((run_path / "run.json").read_text(encoding="utf-8")).get("release") or {}
    if release.get("final"):
        return ""
    if not infrastructure_test:
        raise SafetyGateError(f"{run_path.name} is not a final release ({release.get('blockers')}); pass "
                              "--infrastructure-test to publish it under infrastructure-test/ for testing only")
    return INFRA_PREFIX

if TYPE_CHECKING:  # pragma: no cover
    from ..config.registry import Registry


def completed_run(data_root: Path, run_id: Optional[str]) -> Path:
    root = runs_root(data_root)
    if run_id:
        path = root / run_id
    else:
        done = [p.parent for p in sorted(root.glob("*/run.json"))
                if json.loads(p.read_text(encoding="utf-8"))["stages"].get("export") == "done"]
        if not done:
            raise ConfigError(f"no completed dedup run under {root}")
        path = max(done, key=lambda p: json.loads((p / "run.json").read_text(encoding="utf-8"))["created_at"])
    state = json.loads((path / "run.json").read_text(encoding="utf-8")) if (path / "run.json").is_file() else None
    if not state or state["stages"].get("export") != "done":
        raise ConfigError(f"dedup run {path.name} is not complete")
    return path


def license_allows_publication(registry: "Registry", ds_id: str) -> tuple[bool, str]:
    lic = registry.datasets[ds_id].license
    if not lic.verified or not lic.spdx:
        return False, f"license not verified ({lic.spdx!r}); use shared storage instead"
    return True, lic.spdx + (" (non-commercial)" if lic.noncommercial else "") + (" (share-alike)" if lic.share_alike else "")


def _datasets(run_path: Path, wanted: Optional[list[str]]) -> list[str]:
    available = sorted(p.parent.name for p in (run_path / "cleaned").glob("*/manifest.json")
                       if not p.parent.name.endswith(".partial"))
    if wanted:
        unknown = sorted(set(wanted) - set(available))
        if unknown:
            raise ConfigError(f"not in this run's cleaned outputs: {unknown} (available: {available})")
        return sorted(wanted)
    return available


def publish_dir(registry: "Registry", run_path: Path, dest: Path, datasets: Optional[list[str]] = None, *,
                infrastructure_test: bool = False) -> dict:
    run_id = release_id(run_path)
    prefix = _release_base(run_path, infrastructure_test)
    dest = dest / prefix if prefix else dest
    out = {}
    for ds_id in _datasets(run_path, datasets):
        src = run_path / "cleaned" / ds_id
        problems = verify_cleaned(src)
        if problems:
            raise SafetyGateError(f"{ds_id}: refusing to publish a damaged cleaned dataset: {problems[:3]}")
        target = dest / run_id / ds_id
        if target.exists() and not verify_cleaned(target):
            out[ds_id] = "already_published"
            continue
        staging = target.with_name(ds_id + ".partial")
        if staging.exists():
            shutil.rmtree(staging)
        shutil.copytree(src, staging)
        if verify_cleaned(staging):
            raise SafetyGateError(f"{ds_id}: copy to {staging} failed verification")
        if target.exists():
            shutil.rmtree(target)
        staging.rename(target)
        out[ds_id] = "published"
    write_cleaned_index(dest / run_id, run_id, registry)
    atomic_write_json(dest / "latest.json", {"run_id": run_id})
    return {"destination": str(dest), "run_id": run_id, "release": "infrastructure_test" if prefix else "final",
            "datasets": out}


def publish_hub(registry: "Registry", run_path: Path, repo_id: str, *, authorize: bool,
                datasets: Optional[list[str]] = None, private: bool = True,
                infrastructure_test: bool = False) -> dict:  # pragma: no cover - network
    if not authorize:
        raise SafetyGateError("uploading to the Hugging Face Hub needs --authorize-upload")
    prefix = _release_base(run_path, infrastructure_test)
    base = f"{prefix}/" if prefix else ""
    from huggingface_hub import HfApi

    run_id = release_id(run_path)
    chosen, refused = [], {}
    for ds_id in _datasets(run_path, datasets):
        ok, why = license_allows_publication(registry, ds_id)
        if ok:
            chosen.append(ds_id)
        else:
            refused[ds_id] = why
    if not chosen:
        raise SafetyGateError(f"no dataset may be published to the Hub: {refused}")
    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    for ds_id in chosen:
        src = run_path / "cleaned" / ds_id
        problems = verify_cleaned(src)
        if problems:
            raise SafetyGateError(f"{ds_id}: refusing to publish a damaged cleaned dataset: {problems[:3]}")
        api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=str(src), path_in_repo=f"{base}{run_id}/{ds_id}",
                          commit_message=f"{run_id}: cleaned {ds_id}")
    index_dir = run_path / "publish-index"
    index = write_cleaned_index(index_dir, run_id, registry)
    index["datasets"] = {k: v for k, v in index["datasets"].items() if k in chosen}
    atomic_write_json(index_dir / "index.json", index)
    atomic_write_json(index_dir / "latest.json", {"run_id": run_id})
    api.upload_file(path_or_fileobj=str(index_dir / "index.json"), path_in_repo=f"{base}{run_id}/index.json",
                    repo_id=repo_id, repo_type="dataset")
    api.upload_file(path_or_fileobj=str(index_dir / "latest.json"), path_in_repo=f"{base}latest.json",
                    repo_id=repo_id, repo_type="dataset")
    return {"repo_id": repo_id, "run_id": run_id, "published": chosen, "refused": refused, "private": private}


def resolve_dataset(registry: "Registry", dataset: Optional[str]) -> str:
    """Historical cleaned datasets are fetched by dataset id (the ``--slot`` selector was retired with the slot
    architecture in M2, D-133)."""
    if not dataset:
        raise ConfigError("pass --dataset")
    return registry.dataset(dataset).id


def fetch(registry: "Registry", source: str, data_root: Path, dataset_id: str, run_id: Optional[str] = None,
          revision: Optional[str] = None, *, infrastructure_test: bool = False) -> dict:
    """Copy one cleaned dataset from shared storage (a directory) or ``hf:<repo>`` into the local data root.
    Only final releases are fetched unless ``infrastructure_test`` (then from ``infrastructure-test/``)."""
    if source.startswith("hf:"):  # pragma: no cover - network
        return _fetch_hub(source[3:], data_root, dataset_id, run_id, revision, infrastructure_test)
    src_root = Path(source) / INFRA_PREFIX if infrastructure_test else Path(source)
    if run_id is None:
        latest = src_root / "latest.json"
        if not latest.is_file():
            raise ConfigError(f"{latest} not found; pass --run")
        run_id = json.loads(latest.read_text(encoding="utf-8"))["run_id"]
    return _install(src_root / run_id / dataset_id, data_root, run_id, dataset_id, infrastructure_test)


def _install(src: Path, data_root: Path, run_id: str, dataset_id: str, infrastructure_test: bool) -> dict:
    if (src / "manifest.json").is_file():
        require_final(json.loads((src / "manifest.json").read_text(encoding="utf-8")), infrastructure_test, src)
    target = data_root / "cleaned" / run_id / dataset_id
    if target.exists() and not verify_cleaned(target):
        return {"status": "already_present", "path": str(target), "run_id": run_id, "dataset": dataset_id}
    problems = verify_cleaned(src)
    if problems:
        raise SafetyGateError(f"{src}: source failed verification: {problems[:3]}")
    staging = target.with_name(dataset_id + ".partial")
    if staging.exists():
        shutil.rmtree(staging)
    shutil.copytree(src, staging)
    if verify_cleaned(staging):
        raise SafetyGateError(f"{staging}: copy failed verification")
    if target.exists():
        shutil.rmtree(target)
    staging.rename(target)
    man = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    return {"status": "fetched", "path": str(target), "run_id": run_id, "dataset": dataset_id,
            "records": man["records"], "splits": man["splits"], "release": man["release"]}


def _fetch_hub(repo_id: str, data_root: Path, dataset_id: str, run_id: Optional[str],
               revision: Optional[str], infrastructure_test: bool) -> dict:  # pragma: no cover - network
    from huggingface_hub import hf_hub_download, snapshot_download

    base = f"{INFRA_PREFIX}/" if infrastructure_test else ""
    if run_id is None:
        latest = hf_hub_download(repo_id, f"{base}latest.json", repo_type="dataset", revision=revision)
        run_id = json.loads(Path(latest).read_text(encoding="utf-8"))["run_id"]
    staging_root = data_root / ".fetch-staging" / run_id
    snapshot_download(repo_id=repo_id, repo_type="dataset", revision=revision, local_dir=str(staging_root),
                      allow_patterns=[f"{base}{run_id}/{dataset_id}/*", f"{base}{run_id}/{dataset_id}/shards/*"])
    result = _install(staging_root / base / run_id / dataset_id, data_root, run_id, dataset_id, infrastructure_test)
    result["source"] = f"hf:{repo_id}"
    return result
