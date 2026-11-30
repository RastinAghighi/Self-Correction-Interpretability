"""On-disk layout for dataset caches, provisioned snapshots and prepared records.

::

    <data root>/                                   SELFCORR_DATA_ROOT (e.g. the RunPod network volume)
      hf_cache/                                    huggingface_hub cache for snapshot downloads
      snapshots/<dataset>/<revision>/              provisioned upstream files (+ .selfcorr_snapshot.json)
      prepared/<dataset>/<revision[:12]>/<adapter>-v<version>/<run key>/
          shards/part-00000.jsonl                  ProblemRecord JSONL (atomic writes)
          checkpoint.json                          resume state (atomic)
          work.sqlite                              grouping / duplicate tracking (resumable)
          manifest.json                            DatasetManifest, written last
          report.json, report.md                   validation report

The revision and adapter version are part of every path, so caches of different revisions never mix. Nothing in
this module deletes data: ``refresh`` renames the old directory to ``<name>.superseded-<UTC timestamp>``.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from ..config.loader import repo_root_from_package
from ..contracts.base import Record
from ..contracts.io import read_jsonl, write_jsonl
from ..errors import ArtifactPathError, ConfigError
from ..storage.paths import is_within
from .budget import directory_bytes

DATA_ROOT_ENV = "SELFCORR_DATA_ROOT"
MANIFEST = "manifest.json"
CHECKPOINT = "checkpoint.json"


def resolve_data_root(explicit: Optional[str] = None, *, require_outside_repo: bool = False,
                      env: Optional[dict] = None) -> Path:
    environ = os.environ if env is None else env
    raw = explicit or environ.get(DATA_ROOT_ENV)
    if not raw:
        raise ConfigError(
            f"no data root: pass --data-root or set {DATA_ROOT_ENV} (on RunPod: a directory on the network volume)"
        )
    root = Path(raw).expanduser().resolve()
    if require_outside_repo and is_within(root, repo_root_from_package()):
        raise ArtifactPathError(
            f"data root {root} is inside the source checkout; real data must live outside the public repository"
        )
    return root


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(data, fh, indent=2, sort_keys=True, ensure_ascii=False, default=str)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


@dataclass(frozen=True)
class PreparedDir:
    path: Path

    @classmethod
    def for_run(cls, root: Path, dataset_id: str, revision: str, adapter: str, adapter_version: str,
                run_key: str) -> "PreparedDir":
        return cls(root / "prepared" / dataset_id / revision[:12] / f"{adapter}-v{adapter_version}" / run_key)

    @property
    def shards(self) -> Path:
        return self.path / "shards"

    @property
    def manifest(self) -> Path:
        return self.path / MANIFEST

    @property
    def checkpoint(self) -> Path:
        return self.path / CHECKPOINT

    @property
    def work_db(self) -> Path:
        return self.path / "work.sqlite"

    def exists(self) -> bool:
        return self.path.exists() and any(self.path.iterdir())

    def supersede(self) -> Optional[Path]:
        """Rename (never delete) an existing directory so a refresh starts clean."""
        if not self.path.exists():
            return None
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        target = self.path.with_name(f"{self.path.name}.superseded-{stamp}")
        self.path.rename(target)
        return target

    def load_checkpoint(self) -> Optional[dict]:
        if not self.checkpoint.is_file():
            return None
        return json.loads(self.checkpoint.read_text(encoding="utf-8"))

    def save_checkpoint(self, state: dict) -> None:
        atomic_write_json(self.checkpoint, state)

    def stale_temp_files(self) -> list[str]:
        return sorted(p.relative_to(self.path).as_posix() for p in self.path.rglob(".*.tmp"))


class ShardWriter:
    """Buffers records and writes fixed-size JSONL shards atomically; returns shard entries for the manifest."""

    def __init__(self, prepared: PreparedDir, shard_size: int, existing: Iterable[dict] = ()):
        self.prepared = prepared
        self.shard_size = shard_size
        self.entries: list[dict] = list(existing)
        self.buffer: list[Record] = []

    def add(self, record: Record) -> bool:
        """Buffer a record; returns True when a shard was flushed (a safe checkpoint point)."""
        self.buffer.append(record)
        if len(self.buffer) >= self.shard_size:
            self.flush()
            return True
        return False

    def flush(self) -> None:
        if not self.buffer:
            return
        index = len(self.entries)
        rel = f"shards/part-{index:05d}.jsonl"
        path = self.prepared.path / rel
        write_jsonl(path, self.buffer)  # refuses to overwrite: a resumed run never clobbers a finished shard
        self.entries.append({"relpath": rel, "sha256": sha256_file(path), "records": len(self.buffer),
                             "bytes": path.stat().st_size})
        self.buffer = []


def verify_shards(prepared: PreparedDir, entries: Iterable[dict]) -> list[str]:
    """Integrity problems (missing files, checksum or record-count mismatches); empty list = intact."""
    problems = []
    for e in entries:
        path = prepared.path / e["relpath"]
        if not path.is_file():
            problems.append(f"missing shard {e['relpath']}")
            continue
        if sha256_file(path) != e["sha256"]:
            problems.append(f"checksum mismatch in {e['relpath']}")
            continue
        with open(path, "rb") as fh:
            n = sum(1 for line in fh if line.strip())
        if n != e["records"]:
            problems.append(f"{e['relpath']}: {n} records, manifest says {e['records']}")
    return problems


class WorkDB:
    """SQLite work state: idempotent row staging for grouping adapters and first-seen question hashes."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.execute("CREATE TABLE IF NOT EXISTS rows (locator TEXT PRIMARY KEY, grp TEXT, ord INTEGER, payload TEXT)")
        self.conn.execute("CREATE TABLE IF NOT EXISTS seen (qhash TEXT PRIMARY KEY, first_locator TEXT)")
        self.conn.commit()

    def stage(self, locator: str, group: str, order: int, payload: dict) -> None:
        self.conn.execute("INSERT OR IGNORE INTO rows VALUES (?, ?, ?, ?)",
                          (locator, group, order, json.dumps(payload, ensure_ascii=False, default=str)))

    def groups(self):
        cur = self.conn.execute("SELECT grp, payload FROM rows ORDER BY grp, ord")
        current, items = None, []
        for grp, payload in cur:
            if grp != current and items:
                yield current, items
                items = []
            current = grp
            items.append(json.loads(payload))
        if items:
            yield current, items

    def first_seen(self, qhash: str, locator: str) -> bool:
        """True if this locator is the first occurrence of the question hash (stable across resumes)."""
        self.conn.execute("INSERT OR IGNORE INTO seen VALUES (?, ?)", (qhash, locator))
        row = self.conn.execute("SELECT first_locator FROM seen WHERE qhash = ?", (qhash,)).fetchone()
        return row[0] == locator

    def commit(self) -> None:
        self.conn.commit()

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()


def status_of(prepared: PreparedDir) -> dict:
    """Machine-readable cache status for one prepared directory."""
    info: dict[str, Any] = {"path": str(prepared.path), "exists": prepared.path.exists()}
    if not prepared.path.exists():
        return info
    info["bytes"] = directory_bytes(prepared.path)
    info["stale_temp_files"] = prepared.stale_temp_files()
    cp = prepared.load_checkpoint()
    info["checkpoint"] = None if cp is None else {k: cp.get(k) for k in ("unit_index", "row_in_unit", "done")}
    if prepared.manifest.is_file():
        m = json.loads(prepared.manifest.read_text(encoding="utf-8"))
        info["manifest_status"] = m.get("status")
        info["counts"] = m.get("counts")
        info["integrity_problems"] = verify_shards(prepared, m.get("shards", []))
    else:
        info["manifest_status"] = "absent (incomplete or interrupted run; use --resume)"
    return info


def iter_prepared_records(prepared: PreparedDir) -> Iterable[Record]:
    m = json.loads(prepared.manifest.read_text(encoding="utf-8"))
    for e in m.get("shards", []):
        yield from read_jsonl(prepared.path / e["relpath"])


def list_prepared(root: Path, dataset_id: Optional[str] = None) -> list[PreparedDir]:
    base = root / "prepared"
    if dataset_id:
        base = base / dataset_id
    if not base.exists():
        return []
    dirs = {p.parent for name in (MANIFEST, CHECKPOINT) for p in base.rglob(name) if ".superseded-" not in str(p)}
    return [PreparedDir(d) for d in sorted(dirs)]
