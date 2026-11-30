"""Global deduplication across all discovery and protected evaluation datasets (Stage 3).

Stages run in order, each checkpointed under ``<data root>/dedup/<run id>/`` so an interrupted run resumes:

1. ``collect``  - every protected record and every *accepted* discovery record from the latest complete full
   preparation of each dataset goes into ``work.sqlite`` (protection re-derived from the registry).
2. ``exact``    - identical normalized text: the only duplicate evidence accepted without the judge.
3. ``minhash``  - near-duplicate *candidate retrieval* (DataTrove MinHash by default, native for comparison).
4. ``embed``    - dense embeddings per chunk (``embeddings/part-NNNNN.npy``); the model is released afterwards.
5. ``knn``      - semantic *candidate retrieval*: exact top-k cosine search (GPU with torch when available).
6. ``judge``    - the equivalence verifier decides every MinHash and semantic candidate pair (verdicts cached per
   judge fingerprint). Retrieval similarity is never treated as proof of equivalence; auto-accept thresholds exist
   only for infrastructure testing and block a final release.
7. ``resolve``  - union-find over exact edges and judged duplicates. Protected precedence (D-013, LOCKED): every
   discovery member of a cluster containing a protected problem is excluded. Cross-experiment clusters are kept by
   the first dataset in ``allocation_priority``; within a dataset ``keep_one`` or ``group``. Kept problems get a
   ``duplicate_group_id``, a deterministic group-hash research split (80/10/10) and ``generation_clearance=cleared``.
8. ``export``   - one cleaned dataset per discovery dataset, a frozen hash manifest per protected dataset, the full
   list of verification decisions (``verification.jsonl``) and the release status.

Embedding stages can run in separate invocations (``stop_after``) so the embedder, the search and the judge server
never need to share GPU memory. A changed configuration, input or embedder gives a new run id; a changed judge
(model, revision, prompt, decoding, parser) invalidates the cached judge, resolve and export results of the run.

Only ``release_status`` decides whether outputs are the final release; every other run is ``infrastructure_test``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional

import numpy as np
from pydantic import Field

from .. import __version__
from ..config.loader import find_config_dir, parse_config, repo_root_from_package
from ..config.schema import SPLITS, Identifier, StrictModel
from ..contracts.checks import check_problem_against_registry
from ..contracts.io import read_jsonl, write_jsonl
from ..contracts.problem import ProblemRecord
from ..data.adapters import get_adapter
from ..data.quotas import ratio_fractions
from ..data.store import atomic_write_json, list_prepared, sha256_file
from ..errors import ConfigError, SafetyGateError
from ..orchestration.provenance import git_state
from .minhash import (MinHashCfg, backend_spec as minhash_backend_spec, datatrove_candidates, native_candidates,
                      native_params, native_signature)

if TYPE_CHECKING:  # pragma: no cover
    from ..config.registry import Registry
    from .backends import EmbeddingBackend, Verifier

STAGES = ("collect", "exact", "minhash", "embed", "knn", "judge", "resolve", "export")
CLEANED_SCHEMA = "cleaned_dataset"


# -- configuration ------------------------------------------------------------------------------------------------


class Normalization(StrictModel):
    unicode: Literal["NFKC", "NFC", "none"] = "NFKC"
    lowercase: bool = True
    collapse_whitespace: bool = True


class ExactCfg(StrictModel):
    enabled: bool = True


class FileMeta(StrictModel):
    size: int = Field(ge=0)
    sha256: Optional[str] = None     # LFS files, as published by the Hub
    git_sha1: Optional[str] = None   # non-LFS files: Git blob id


class UnverifiedPolicy(StrictModel):
    protected_pair: Literal["duplicate", "distinct"] = "duplicate"
    discovery_pair: Literal["duplicate", "distinct"] = "distinct"


class SemanticCfg(StrictModel):
    enabled: bool = True
    max_chars: int = Field(4000, ge=1)
    chunk_size: int = Field(8192, ge=1)
    top_k: int = Field(10, ge=1)
    candidate_threshold: float = Field(0.85, gt=-1, le=1)
    embedding_model: str = "BAAI/bge-m3"
    embedding_revision: Optional[str] = None
    embedding_files: dict[str, FileMeta] = {}


class VerificationCfg(StrictModel):
    # Retrieval similarity at or above these values is accepted without the judge. null = never (required for a
    # final release: MinHash and embeddings are insensitive to changed numbers, operators and conditions).
    minhash_auto_accept: Optional[float] = Field(None, gt=0, le=1)
    semantic_auto_accept: Optional[float] = Field(None, gt=-1, le=1)
    # Pairs without a definite verdict (no judge, or an unparseable answer) in infrastructure runs only.
    unverified_policy: UnverifiedPolicy = UnverifiedPolicy()


class DedupConfig(StrictModel):
    schema_version: Literal[2]
    status: Literal["provisional", "locked"]
    include_backup_discovery: bool = True
    normalization: Normalization = Normalization()
    exact: ExactCfg = ExactCfg()
    minhash: MinHashCfg = MinHashCfg()
    semantic: SemanticCfg = SemanticCfg()
    verification: VerificationCfg = VerificationCfg()
    within_dataset: Literal["keep_one", "group"] = "keep_one"
    allocation_priority: list[Identifier] = []
    split_salt: str = Field("selfcorr-split-v1", min_length=1)
    shard_size: int = Field(5000, ge=1)


def load_dedup_config(path: Optional[Path] = None) -> tuple[DedupConfig, str]:
    path = Path(path) if path else find_config_dir() / "dedup" / "global.yaml"
    cfg = parse_config(path, DedupConfig)
    if cfg.minhash.native.num_perm % cfg.minhash.native.bands:
        raise ConfigError("minhash.native.num_perm must be divisible by minhash.native.bands")
    for rel, meta in cfg.semantic.embedding_files.items():
        if (meta.sha256 is None) == (meta.git_sha1 is None):
            raise ConfigError(f"semantic.embedding_files.{rel}: give exactly one of sha256 / git_sha1")
    return cfg, sha256_file(path)


def normalize(text: str, cfg: Normalization) -> str:
    if cfg.unicode != "none":
        text = unicodedata.normalize(cfg.unicode, text)
    if cfg.lowercase:
        text = text.lower()
    if cfg.collapse_whitespace:
        text = " ".join(text.split())
    return text


# -- inputs -------------------------------------------------------------------------------------------------------


@dataclass
class DedupInput:
    dataset_id: str
    protected: bool
    prepared_path: Path
    manifest_sha256: str
    origin: str
    namespace: str


def scope_datasets(registry: "Registry", cfg: DedupConfig) -> tuple[list[str], list[str]]:
    roles = {"discovery", "discovery_backup"} if cfg.include_backup_discovery else {"discovery"}
    discovery = sorted(d.id for d in registry.datasets.values() if d.role in roles and not d.protected)
    protected = sorted(registry.collection.protected_evaluation_datasets)
    return discovery, protected


def select_inputs(registry: "Registry", data_root: Path, cfg: DedupConfig, *,
                  allow_missing_discovery: bool = False) -> tuple[list[DedupInput], dict[str, str]]:
    """Latest complete *full* preparation per dataset. Every protected dataset is mandatory (D-013)."""
    discovery, protected = scope_datasets(registry, cfg)
    inputs: list[DedupInput] = []
    missing: dict[str, str] = {}
    for ds_id in protected + discovery:
        ds = registry.datasets[ds_id]
        adapter = get_adapter(ds.adapter)
        runs = []
        for p in list_prepared(data_root, ds_id):
            parts = p.path.relative_to(data_root / "prepared" / ds_id).parts
            if parts[-1] != "full" or parts[-2] != f"{adapter.name}-v{adapter.version}" or not p.manifest.is_file():
                continue
            m = json.loads(p.manifest.read_text(encoding="utf-8"))
            if m.get("status") == "complete" and m.get("revision", "")[:12] == parts[0]:
                runs.append((m.get("created_at", ""), p, m))
        if not runs:
            missing[ds_id] = "no complete full preparation under the data root"
            continue
        _, p, m = max(runs, key=lambda r: r[0])
        inputs.append(DedupInput(ds_id, ds.protected, p.path, sha256_file(p.manifest), m["data_origin"],
                                 m["provenance"]["namespace"]))
    missing_protected = sorted(set(missing) & set(protected))
    if missing_protected:
        raise SafetyGateError(f"global dedup needs every protected evaluation dataset; missing {missing_protected} "
                              "(run `selfcorr dataset prepare-all`)")
    if missing and not allow_missing_discovery:
        raise ConfigError(f"discovery datasets not prepared: {sorted(missing)}; prepare them or pass "
                          "--allow-missing-discovery (recorded in the run; adding them later needs a new run)")
    namespaces = {i.namespace for i in inputs}
    if len(namespaces) > 1:
        raise SafetyGateError(f"inputs mix namespaces {sorted(namespaces)} (fixture/sample data with scientific data)")
    return inputs, missing


# -- run directory ------------------------------------------------------------------------------------------------


def _save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    with os.fdopen(fd, "wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)


class DedupRun:
    def __init__(self, path: Path):
        self.path = path
        self.state_path = path / "run.json"

    @property
    def run_id(self) -> str:
        return self.path.name

    def load(self) -> dict:
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def save(self, state: dict) -> None:
        atomic_write_json(self.state_path, state)

    def db(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path / "work.sqlite"))
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS items (idx INTEGER PRIMARY KEY, problem_id TEXT UNIQUE, dataset TEXT,
                protected INTEGER, norm_sha TEXT, template_group TEXT, question TEXT);
            CREATE TABLE IF NOT EXISTS edges (a INTEGER, b INTEGER, method TEXT, score REAL, PRIMARY KEY (a, b, method));
            CREATE TABLE IF NOT EXISTS candidates (a INTEGER, b INTEGER, method TEXT, score REAL,
                PRIMARY KEY (a, b, method));
            CREATE TABLE IF NOT EXISTS verdicts (judge TEXT, a INTEGER, b INTEGER, verdict TEXT, raw TEXT,
                PRIMARY KEY (judge, a, b));
            CREATE TABLE IF NOT EXISTS decisions (idx INTEGER PRIMARY KEY, cluster TEXT, keep INTEGER, reason TEXT,
                matched TEXT, group_id TEXT, split TEXT);
        """)
        return conn


def runs_root(data_root: Path) -> Path:
    return data_root / "dedup"


def compute_run_id(cfg_sha: str, inputs: list[DedupInput], missing: dict, backends: dict) -> str:
    key = json.dumps({"config": cfg_sha, "inputs": [(i.dataset_id, i.manifest_sha256) for i in inputs],
                      "missing": sorted(missing), "backends": backends}, sort_keys=True)
    return "dedup-" + hashlib.sha256(key.encode()).hexdigest()[:12]


_HEX40 = re.compile(r"^[0-9a-f]{40}$")


def required_discovery_datasets(registry: "Registry") -> tuple[list[str], list[str]]:
    """Discovery datasets a final release must contain, derived from the experiment registry.

    Each slot contributes its assigned dataset or, while ownership is OPEN (D-001), all of its candidate datasets.
    A dataset is replaced only by editing the registry (slot candidates/assignment and dataset role); nothing here
    substitutes one dataset for another, and backup datasets never count towards completeness.
    """
    required: set[str] = set()
    problems: list[str] = []
    for slot in sorted(registry.experiments.values(), key=lambda s: s.id):
        wanted = [slot.dataset] if slot.dataset else list(slot.candidate_datasets)
        if not wanted:
            problems.append(f"{slot.id}: no assigned or candidate dataset")
        required.update(wanted)
    for ds_id in sorted(required):
        ds = registry.datasets.get(ds_id)
        if ds is None or ds.role != "discovery":
            problems.append(f"{ds_id}: required by an experiment slot but not an active discovery dataset")
    return sorted(required), problems


def release_status(registry: "Registry", cfg: DedupConfig, state: dict) -> tuple[bool, list[str]]:
    """Is this run a complete, scientific, fully verified global dedup that may be distributed as the final release?"""
    blockers = []
    if state["namespace"] != "scientific":
        blockers.append(f"inputs are in the {state['namespace']!r} namespace (fixture or sample data)")
    present = {i["dataset"] for i in state["inputs"]}
    required, problems = required_discovery_datasets(registry)
    blockers += problems
    missing = [d for d in required if d not in present]
    if missing:
        blockers.append(f"selected discovery datasets missing from the run: {missing}")
    protected = [d for d in registry.collection.protected_evaluation_datasets if d not in present]
    if protected:
        blockers.append(f"protected evaluation datasets missing: {protected}")
    for name in ("exact", "minhash", "semantic"):
        if not getattr(cfg, name).enabled:
            blockers.append(f"{name} deduplication is disabled")
    emb = (state.get("backends") or {}).get("embedding") or {}
    if cfg.semantic.enabled:
        if emb.get("test_only") or not _HEX40.match(str(emb.get("revision") or "")):
            blockers.append("embedding model is test-only or its revision is not pinned to a 40-hex commit")
        if not emb.get("files_manifest_sha256"):
            blockers.append("embedding weights are not verified against a pinned file manifest (local load required)")
    if cfg.verification.minhash_auto_accept is not None or cfg.verification.semantic_auto_accept is not None:
        blockers.append("auto-accept without the equivalence judge is enabled (verification.*_auto_accept)")
    if state.get("stages", {}).get("judge") != "done":
        blockers.append("equivalence verification (judge stage) has not completed")
    else:
        judge = state.get("judge_backend") or {}
        if judge.get("backend") in (None, "none"):
            blockers.append("equivalence verification is disabled (--verifier none)")
        elif not _HEX40.match(str(judge.get("revision") or "")):
            blockers.append("judge model revision is not pinned to a 40-hex commit (--verifier-revision)")
        stats = (state.get("judge") or {}).get("verdicts", {})
        for key in ("uncertain", "unverified"):
            if stats.get(key):
                blockers.append(f"{stats[key]} candidate pairs have no definite verdict ({key})")
    return not blockers, blockers


def judge_fingerprint(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


# -- union-find ---------------------------------------------------------------------------------------------------


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


# -- engine -------------------------------------------------------------------------------------------------------


@dataclass
class DedupEngine:
    registry: "Registry"
    data_root: Path
    cfg: DedupConfig
    cfg_sha: str
    embedder: Optional["EmbeddingBackend"] = None
    verifier: Optional["Verifier"] = None
    log: Callable[[str], None] = print
    verifier_choice: Optional[str] = None  # "openai" | "none"; required once the judge stage is reached
    stop_after: Optional[str] = None       # stop cleanly after this stage (sequential GPU phases)
    knn_device: Optional[str] = None
    crash_after: Optional[str] = None      # tests: raise after this stage (simulated interruption)
    _items_n: int = field(default=0, init=False)

    # -- setup ------------------------------------------------------------------------------------------------

    def backends_spec(self) -> dict:
        # The judge is not part of the run identity: it may be attached later (sequential GPU phases). It is locked
        # into the run when the judge stage starts.
        return {"embedding": self.embedder.spec() if self.embedder else None,
                "minhash": minhash_backend_spec(self.cfg.minhash) if self.cfg.minhash.enabled else None}

    def judge_identity(self) -> Optional[tuple[dict, str]]:
        """(spec, fingerprint) of the judge chosen for this invocation, or None if no choice was made."""
        if self.verifier is not None:
            spec = self.verifier.spec()
        elif self.verifier_choice == "none":
            spec = {"backend": "none"}
        else:
            return None
        return spec, judge_fingerprint(spec)

    def open_run(self, *, resume: bool, allow_missing_discovery: bool = False) -> DedupRun:
        inputs, missing = select_inputs(self.registry, self.data_root, self.cfg,
                                        allow_missing_discovery=allow_missing_discovery)
        namespace = inputs[0].namespace if inputs else "test"
        scientific = namespace == "scientific"
        if self.cfg.semantic.enabled and self.embedder is None:
            raise ConfigError("semantic dedup is enabled: choose --embedding-backend (or disable it in the config)")
        if scientific and self.embedder is not None and self.embedder.test_only:
            raise SafetyGateError("the hashing embedder is test-only; scientific inputs need a real embedding model")
        git = git_state(repo_root_from_package())
        if scientific and (git["commit"] is None or git["dirty"] is not False):
            raise SafetyGateError("global dedup over scientific inputs requires a clean, committed checkout "
                                  f"(commit={git['commit']}, dirty={git['dirty']})")
        run_id = compute_run_id(self.cfg_sha, inputs, missing, self.backends_spec())
        run = DedupRun(runs_root(self.data_root) / run_id)
        if self.stop_after is not None and self.stop_after not in STAGES:
            raise ConfigError(f"--stop-after must be one of {STAGES}")
        if run.state_path.is_file():
            state = run.load()
            if state.get("stages", {}).get("export") == "done":
                return run
            if not resume:
                raise ConfigError(f"{run.path} exists and is incomplete: pass --resume to continue it")
            return run
        run.path.mkdir(parents=True, exist_ok=True)
        run.save({
            "run_id": run_id, "created_at": datetime.now(timezone.utc).isoformat(), "package_version": __version__,
            "code_commit": git["commit"], "code_dirty": git["dirty"], "config_digest": self.registry.config_digest,
            "dedup_config": self.cfg.model_dump(), "dedup_config_sha256": self.cfg_sha,
            "thresholds_status": self.cfg.status, "namespace": namespace, "synthetic": namespace != "scientific",
            "inputs": [{"dataset": i.dataset_id, "protected": i.protected, "prepared": str(i.prepared_path),
                        "manifest_sha256": i.manifest_sha256, "origin": i.origin} for i in inputs],
            "missing_discovery": missing, "backends": self.backends_spec(), "stages": {},
        })
        state = run.load()
        final, blockers = release_status(self.registry, self.cfg, state)
        state["release"] = {"final": final, "blockers": blockers}
        run.save(state)
        return run

    def run(self, run: DedupRun) -> dict:
        state = run.load()
        conn = run.db()
        try:
            identity = self.judge_identity()
            if identity and state.get("judge_fp") and identity[1] != state["judge_fp"]:
                self._invalidate_judge(run, conn, state, identity[0])
            for stage in STAGES:
                if state["stages"].get(stage) == "done":
                    continue
                self.log(f"[dedup] {run.run_id}: stage {stage}")
                getattr(self, f"_stage_{stage}")(run, conn, state)
                conn.commit()
                state["stages"][stage] = "done"
                run.save(state)
                if self.crash_after == stage:
                    raise RuntimeError(f"simulated interruption after {stage}")
                if self.stop_after == stage:
                    self.log(f"[dedup] stopped after {stage}; continue with --resume")
                    break
        finally:
            conn.close()
        return run.load()

    def _invalidate_judge(self, run: DedupRun, conn: sqlite3.Connection, state: dict, new_spec: dict) -> None:
        """A different judge: drop judge-dependent results (verdicts of the old judge stay, keyed by fingerprint)."""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        target = run.path / "superseded" / f"{stamp}-{state['judge_fp'][:8]}"
        for name in ("cleaned", "protected", "report.json", "verification.jsonl"):
            if (run.path / name).exists():
                target.mkdir(parents=True, exist_ok=True)
                shutil.move(str(run.path / name), str(target / name))
        conn.execute("DELETE FROM edges WHERE method != 'exact'")
        conn.execute("DELETE FROM decisions")
        conn.commit()
        state.setdefault("invalidations", []).append({"at": stamp, "previous_judge": state.get("judge_backend"),
                                                      "new_judge": new_spec, "superseded_outputs": str(target)})
        for key in ("judge", "judge_backend", "judge_fp", "judge_server", "report", "exported", "release_id"):
            state.pop(key, None)
        for stage in ("judge", "resolve", "export"):
            state["stages"].pop(stage, None)
        run.save(state)
        self.log(f"[dedup] judge changed: judge, resolve and export results invalidated (moved to {target})")

    # -- stages -----------------------------------------------------------------------------------------------

    def _stage_collect(self, run: DedupRun, conn: sqlite3.Connection, state: dict) -> None:
        done = set(state.setdefault("collected", []))
        skipped = state.setdefault("not_eligible", {})
        for inp in state["inputs"]:
            ds_id = inp["dataset"]
            if ds_id in done:
                continue
            m = json.loads((Path(inp["prepared"]) / "manifest.json").read_text(encoding="utf-8"))
            n_skip = 0
            for shard in m["shards"]:
                rows = []
                for rec in read_jsonl(Path(inp["prepared"]) / shard["relpath"], expected=ProblemRecord):
                    check_problem_against_registry(rec, self.registry)
                    protected = self.registry.datasets[rec.source_dataset].protected
                    if not protected and (rec.eligibility is None or rec.eligibility.status != "accepted"):
                        n_skip += 1
                        continue
                    norm = normalize(rec.question, self.cfg.normalization)
                    rows.append((rec.problem_id, ds_id, int(protected), hashlib.sha256(norm.encode()).hexdigest(),
                                 rec.template_group_id, rec.question))
                conn.executemany("INSERT OR IGNORE INTO items (problem_id, dataset, protected, norm_sha, "
                                 "template_group, question) VALUES (?, ?, ?, ?, ?, ?)", rows)
            conn.commit()
            skipped[ds_id] = n_skip
            done.add(ds_id)
            state["collected"] = sorted(done)
            run.save(state)

    def _n(self, conn: sqlite3.Connection) -> int:
        return conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]

    def _stage_exact(self, run: DedupRun, conn: sqlite3.Connection, state: dict) -> None:
        if not self.cfg.exact.enabled:
            return
        edges, first, prev = [], None, None
        for idx, sha in conn.execute("SELECT idx, norm_sha FROM items ORDER BY norm_sha, idx"):
            if sha != prev:
                first, prev = idx, sha
            else:
                edges.append((first, idx, "exact", 1.0))
        conn.executemany("INSERT OR IGNORE INTO edges VALUES (?, ?, ?, ?)", edges)

    def _texts(self, conn: sqlite3.Connection, lo: int, hi: int) -> list[str]:
        return [q for (q,) in conn.execute("SELECT question FROM items WHERE idx >= ? AND idx < ? ORDER BY idx", (lo, hi))]

    def _chunks(self, n: int, size: int):
        for c, start in enumerate(range(0, n, size)):
            yield c, start + 1, min(start + size, n) + 1  # idx is 1-based and contiguous

    def _stage_minhash(self, run: DedupRun, conn: sqlite3.Connection, state: dict) -> None:
        mc = self.cfg.minhash
        if not mc.enabled:
            return
        n = self._n(conn)
        conn.execute("DELETE FROM candidates WHERE method LIKE 'minhash_%'")
        if mc.backend == "native":
            nc = mc.native
            a, b = native_params(nc)
            parts = []
            for c, lo, hi in self._chunks(n, nc.chunk_size):
                path = run.path / "minhash" / f"part-{c:05d}.npy"
                if not path.is_file():
                    texts = [normalize(t, self.cfg.normalization) for t in self._texts(conn, lo, hi)]
                    _save_npy(path, np.stack([native_signature(t, a, b, nc.shingle_chars) for t in texts]))
                parts.append(path)
            pairs = native_candidates(np.concatenate([np.load(p) for p in parts]), nc) if parts else []
        else:
            texts = (q for (q,) in conn.execute("SELECT question FROM items ORDER BY idx").fetchall())
            pairs = datatrove_candidates(texts, mc.datatrove, run.path / "minhash_datatrove", n_expected=n) if n else []
        conn.executemany("INSERT OR IGNORE INTO candidates VALUES (?, ?, ?, ?)",
                         [(i + 1, j + 1, f"minhash_{mc.backend}", s) for i, j, s in pairs])

    def _stage_embed(self, run: DedupRun, conn: sqlite3.Connection, state: dict) -> None:
        sc = self.cfg.semantic
        if not sc.enabled:
            return
        for c, lo, hi in self._chunks(self._n(conn), sc.chunk_size):
            path = run.path / "embeddings" / f"part-{c:05d}.npy"
            if not path.is_file():
                texts = [t[: sc.max_chars] for t in self._texts(conn, lo, hi)]
                _save_npy(path, self.embedder.encode(texts).astype(np.float16))  # type: ignore[union-attr]
                self.log(f"[dedup] embedded chunk {c} ({hi - lo} items)")
        close = getattr(self.embedder, "close", None)
        if close is not None:
            close()  # free GPU memory before the search and the judge

    def _stage_knn(self, run: DedupRun, conn: sqlite3.Connection, state: dict) -> None:
        sc = self.cfg.semantic
        if not sc.enabled:
            return
        parts = [run.path / "embeddings" / f"part-{c:05d}.npy" for c, _, _ in self._chunks(self._n(conn), sc.chunk_size)]
        conn.execute("DELETE FROM candidates WHERE method = 'semantic'")
        if parts:
            from .backends import knn_pairs

            emb = np.concatenate([np.load(p) for p in parts]).astype(np.float32)
            pairs = knn_pairs(emb, sc.top_k, sc.candidate_threshold, device=self.knn_device)
            conn.executemany("INSERT INTO candidates VALUES (?, ?, 'semantic', ?)",
                             [(i + 1, j + 1, s) for i, j, s in pairs])

    def _stage_judge(self, run: DedupRun, conn: sqlite3.Connection, state: dict) -> None:
        identity = self.judge_identity()
        if identity is None:
            raise ConfigError("the judge stage needs an explicit choice: --verifier openai (with --verifier-url, "
                              "--verifier-model and --verifier-revision) or --verifier none (infrastructure tests "
                              "only: no final release)")
        spec, fp = identity
        state.update(judge_backend=spec, judge_fp=fp)
        if self.verifier is not None and hasattr(self.verifier, "server_info"):
            state["judge_server"] = self.verifier.server_info()
        run.save(state)
        vc = self.cfg.verification
        conn.execute("DELETE FROM edges WHERE method != 'exact'")
        prot = dict(conn.execute("SELECT idx, protected FROM items"))
        uf = UnionFind(len(prot) + 1)
        for a, b in conn.execute("SELECT a, b FROM edges WHERE method = 'exact'"):
            uf.union(a, b)
        pairs: dict[tuple[int, int], dict[str, float]] = {}
        for a, b, method, score in conn.execute("SELECT a, b, method, score FROM candidates ORDER BY a, b"):
            pairs.setdefault((a, b), {})[method] = score
        counts = {"candidate_pairs": len(pairs), "by_method": {}, "exact_linked": 0, "protected_internal": 0,
                  "auto_accepted": 0, "to_judge": 0}
        for methods in pairs.values():
            for m in methods:
                counts["by_method"][m] = counts["by_method"].get(m, 0) + 1
        pending: list[tuple[int, int]] = []
        auto: list[tuple[int, int, str, float]] = []
        for (a, b), methods in pairs.items():
            if prot[a] and prot[b]:
                counts["protected_internal"] += 1
                continue
            if uf.find(a) == uf.find(b):
                counts["exact_linked"] += 1
                continue
            mh = max((v for k, v in methods.items() if k.startswith("minhash_")), default=None)
            sem = methods.get("semantic")
            if vc.minhash_auto_accept is not None and mh is not None and mh >= vc.minhash_auto_accept:
                auto.append((a, b, "auto_minhash", mh))
            elif vc.semantic_auto_accept is not None and sem is not None and sem >= vc.semantic_auto_accept:
                auto.append((a, b, "auto_semantic", sem))
            else:
                pending.append((a, b))
        counts["auto_accepted"], counts["to_judge"] = len(auto), len(pending)
        conn.executemany("INSERT OR IGNORE INTO edges VALUES (?, ?, ?, ?)", auto)
        done = {(a, b) for a, b in conn.execute("SELECT a, b FROM verdicts WHERE judge = ?", (fp,))}
        todo = [p for p in pending if p not in done]
        if self.verifier is not None:
            batch = 256
            for start in range(0, len(todo), batch):
                chunk = todo[start:start + batch]
                texts = {i: q for i, q in conn.execute(
                    f"SELECT idx, question FROM items WHERE idx IN ({','.join('?' * (2 * len(chunk)))})",
                    [x for a, b in chunk for x in (a, b)])}
                results = self.verifier.verify([(texts[a], texts[b]) for a, b in chunk])
                conn.executemany("INSERT OR REPLACE INTO verdicts VALUES (?, ?, ?, ?, ?)",
                                 [(fp, a, b, v, raw) for (a, b), (v, raw) in zip(chunk, results)])
                conn.commit()
                self.log(f"[dedup] judged {min(start + batch, len(todo))}/{len(todo)} candidate pairs")
        verdicts = {(a, b): v for a, b, v in conn.execute("SELECT a, b, verdict FROM verdicts WHERE judge = ?", (fp,))}
        tally = {"duplicate": 0, "distinct": 0, "uncertain": 0, "unverified": 0}
        policy_applied = 0
        for a, b in pending:
            v = verdicts.get((a, b))
            tally[v or "unverified"] += 1
            if v in (None, "uncertain"):
                policy_applied += 1
                pol = vc.unverified_policy
                v = pol.protected_pair if (prot[a] or prot[b]) else pol.discovery_pair
                method = "policy_duplicate"
            else:
                method = "judged_duplicate"
            if v == "duplicate":
                sc = pairs[(a, b)]
                conn.execute("INSERT OR IGNORE INTO edges VALUES (?, ?, ?, ?)", (a, b, method, max(sc.values())))
        state["judge"] = {"counts": counts, "verdicts": tally, "policy_applied": policy_applied}

    def _stage_resolve(self, run: DedupRun, conn: sqlite3.Connection, state: dict) -> None:
        items = conn.execute("SELECT idx, problem_id, dataset, protected, template_group FROM items ORDER BY idx").fetchall()
        n = len(items)
        uf = UnionFind(n + 1)
        for a, b in conn.execute("SELECT a, b FROM edges"):
            uf.union(a, b)
        clusters: dict[int, list[tuple]] = {}
        for it in items:
            clusters.setdefault(uf.find(it[0]), []).append(it)
        priority = {d: i for i, d in enumerate(self.cfg.allocation_priority)}
        fractions = ratio_fractions(self.registry.collection.split_ratios)
        bounds, acc = [], Fraction(0)
        for split in SPLITS:
            acc += fractions[split]
            bounds.append((acc, split))

        def split_of(key: str) -> str:
            h = int(hashlib.sha256(f"{self.cfg.split_salt}|{key}".encode()).hexdigest()[:15], 16)
            u = Fraction(h, 16 ** 15)
            return next(s for bound, s in bounds if u < bound)

        decisions = []
        for members in clusters.values():
            cid = "cl_" + hashlib.sha256(min(m[1] for m in members).encode()).hexdigest()[:16]
            protected = sorted({m[2] for m in members if m[3]})
            discovery = [m for m in members if not m[3]]
            for m in members:
                if m[3]:
                    decisions.append((m[0], cid, 0, "protected_eval", None, None, None))
            if not discovery:
                continue
            if protected:
                for m in discovery:
                    decisions.append((m[0], cid, 0, "protected_overlap", ",".join(protected), None, None))
                continue
            winner = min({m[2] for m in discovery}, key=lambda d: (priority.get(d, len(priority)), d))
            for m in discovery:
                if m[2] != winner:
                    decisions.append((m[0], cid, 0, "cross_experiment_duplicate", winner, None, None))
            own = sorted((m for m in discovery if m[2] == winner), key=lambda m: m[1])
            group_key = own[0][1]
            group_id = "dg_" + hashlib.sha256(group_key.encode()).hexdigest()[:16]
            for k, m in enumerate(own):
                if k > 0 and self.cfg.within_dataset == "keep_one":
                    decisions.append((m[0], cid, 0, "within_dataset_duplicate", own[0][1], None, None))
                    continue
                split = split_of(m[4] or group_key)
                decisions.append((m[0], cid, 1, None, None, group_id, split))
        conn.execute("DELETE FROM decisions")
        conn.executemany("INSERT INTO decisions VALUES (?, ?, ?, ?, ?, ?, ?)", decisions)
        state["report"] = self._report(conn)

    def _report(self, conn: sqlite3.Connection) -> dict:
        per: dict[str, dict] = {}
        q = """SELECT i.dataset, i.protected, d.keep, d.reason, d.matched, d.split, COUNT(*) FROM items i
               JOIN decisions d ON d.idx = i.idx GROUP BY 1, 2, 3, 4, 5, 6"""
        overlap: dict[str, dict[str, int]] = {}
        cross: dict[str, dict[str, int]] = {}
        for ds, prot, keep, reason, matched, split, cnt in conn.execute(q):
            row = per.setdefault(ds, {"protected": bool(prot), "items": 0, "kept": 0, "excluded": {}, "splits": {}})
            row["items"] += cnt
            if keep:
                row["kept"] += cnt
                row["splits"][split] = row["splits"].get(split, 0) + cnt
            elif reason != "protected_eval":
                row["excluded"][reason] = row["excluded"].get(reason, 0) + cnt
                if reason == "protected_overlap":
                    for p in matched.split(","):
                        overlap.setdefault(ds, {})[p] = overlap.setdefault(ds, {}).get(p, 0) + cnt
                if reason == "cross_experiment_duplicate":
                    cross.setdefault(ds, {})[matched] = cross.setdefault(ds, {}).get(matched, 0) + cnt
        methods = dict(conn.execute("SELECT method, COUNT(*) FROM edges GROUP BY method").fetchall())
        return {"datasets": per, "protected_overlap": overlap, "cross_experiment": cross, "edges": methods}

    def _write_verification(self, run: DedupRun, conn: sqlite3.Connection, state: dict) -> str:
        """Every candidate pair with its retrieval scores, verdict and final decision (reproducibility record)."""
        fp = state.get("judge_fp")
        pid = dict(conn.execute("SELECT idx, problem_id FROM items"))
        pairs: dict[tuple[int, int], dict] = {}
        for a, b, method, score in conn.execute("SELECT a, b, method, score FROM candidates ORDER BY a, b, method"):
            pairs.setdefault((a, b), {})[method] = score
        verdicts = {(a, b): (v, raw) for a, b, v, raw in
                    conn.execute("SELECT a, b, verdict, raw FROM verdicts WHERE judge = ?", (fp,))}
        decided = {}
        for a, b, method in conn.execute("SELECT a, b, method FROM edges WHERE method != 'exact'"):
            decided[(a, b)] = method
        path = run.path / "verification.jsonl"
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            for (a, b), scores in pairs.items():
                v, raw = verdicts.get((a, b), (None, None))
                fh.write(json.dumps({"a": pid[a], "b": pid[b], "retrieval": scores, "verdict": v, "raw": raw,
                                     "duplicate_edge": decided.get((a, b))}, sort_keys=True) + "\n")
        return sha256_file(path)

    def _stage_export(self, run: DedupRun, conn: sqlite3.Connection, state: dict) -> None:
        state["verification_sha256"] = self._write_verification(run, conn, state)
        final, blockers = release_status(self.registry, self.cfg, {**state, "stages": {**state["stages"], "judge": "done"}})
        state["release"] = {"final": final, "blockers": blockers}
        state["release_id"] = f"{run.run_id}-j{(state.get('judge_fp') or 'none')[:8]}"
        run.save(state)
        decided = {pid: (keep, reason, matched, group, split) for pid, keep, reason, matched, group, split in conn.execute(
            "SELECT i.problem_id, d.keep, d.reason, d.matched, d.group_id, d.split FROM items i JOIN decisions d ON d.idx = i.idx")}
        exported = state.setdefault("exported", [])
        for inp in state["inputs"]:
            ds_id = inp["dataset"]
            if ds_id in exported:
                continue
            prepared = Path(inp["prepared"])
            m = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
            if inp["protected"]:
                self._freeze_protected(run, state, inp, m, decided)
            else:
                self._export_discovery(run, state, inp, m, decided)
            exported.append(ds_id)
            run.save(state)
        atomic_write_json(run.path / "report.json", {"run_id": run.run_id, "release_id": state["release_id"],
                                                    **state["report"], "judge": state.get("judge"),
                                                    "verification_sha256": state["verification_sha256"],
                                                    "not_eligible": state.get("not_eligible"),
                                                    "missing_discovery": state["missing_discovery"],
                                                    "thresholds_status": state["thresholds_status"],
                                                    "release": state["release"]})
        write_cleaned_index(run.path / "cleaned", state["release_id"], self.registry)

    def _freeze_protected(self, run: DedupRun, state: dict, inp: dict, m: dict, decided: dict) -> None:
        h, n = hashlib.sha256(), 0
        rows = []
        for shard in m["shards"]:
            for rec in read_jsonl(Path(inp["prepared"]) / shard["relpath"], expected=ProblemRecord):
                rows.append(f"{rec.problem_id}\t{rec.question_sha256}")
        for r in sorted(rows):
            h.update((r + "\n").encode())
            n += 1
        overlapping = state["report"]["protected_overlap"]
        atomic_write_json(run.path / "protected" / inp["dataset"] / "manifest.json", {
            "schema": "protected_eval_freeze", "schema_version": 1, "run_id": run.run_id, "dataset_id": inp["dataset"],
            "records": n, "content_sha256": h.hexdigest(), "source_manifest_sha256": inp["manifest_sha256"],
            "discovery_items_excluded_for_overlap": {d: v.get(inp["dataset"], 0) for d, v in overlapping.items()},
        })

    def _export_discovery(self, run: DedupRun, state: dict, inp: dict, m: dict, decided: dict) -> None:
        ds_id = inp["dataset"]
        ds = self.registry.datasets[ds_id]
        final = run.path / "cleaned" / ds_id
        partial = final.with_name(ds_id + ".partial")
        if partial.exists():
            shutil.rmtree(partial)  # our own incomplete output from an interrupted export
        partial.mkdir(parents=True)
        shards, buf, exclusions = [], [], []
        splits: dict[str, int] = {}

        def flush() -> None:
            if buf:
                rel = f"shards/part-{len(shards):05d}.jsonl"
                write_jsonl(partial / rel, buf)
                shards.append({"relpath": rel, "sha256": sha256_file(partial / rel), "records": len(buf),
                               "bytes": (partial / rel).stat().st_size})
                buf.clear()

        for shard in m["shards"]:
            for rec in read_jsonl(Path(inp["prepared"]) / shard["relpath"], expected=ProblemRecord):
                d = decided.get(rec.problem_id)
                if d is None:  # not eligible for discovery: Stage 2 already reported why
                    continue
                keep, reason, matched, group, split = d
                if not keep:
                    exclusions.append({"problem_id": rec.problem_id, "reason": reason, "matched": matched})
                    continue
                data = rec.model_dump(mode="json")
                data.update(duplicate_group_id=group, split=split, generation_clearance="cleared")
                buf.append(ProblemRecord.model_validate(data))
                splits[split] = splits.get(split, 0) + 1
                if len(buf) >= self.cfg.shard_size:
                    flush()
        flush()
        (partial / "exclusions.jsonl").write_text("".join(json.dumps(e) + "\n" for e in exclusions), encoding="utf-8")
        manifest = {
            "schema": CLEANED_SCHEMA, "schema_version": 2, "run_id": run.run_id, "release_id": state["release_id"],
            "dataset_id": ds_id,
            "created_at": datetime.now(timezone.utc).isoformat(), "namespace": state["namespace"],
            "synthetic": state["synthetic"], "source_revision": ds.source.revision if ds.source.kind == "huggingface" else None,
            "source_manifest_sha256": inp["manifest_sha256"], "dedup_config_sha256": state["dedup_config_sha256"],
            "thresholds_status": state["thresholds_status"], "license": ds.license.model_dump(),
            "release": "final" if state["release"]["final"] else "infrastructure_test",
            "release_blockers": state["release"]["blockers"],
            "provenance": {
                "code_commit": state["code_commit"], "code_dirty": state["code_dirty"],
                "config_digest": state["config_digest"], "dedup_config": state["dedup_config"],
                "embedding": state["backends"].get("embedding"), "minhash": state["backends"].get("minhash"),
                "judge": state.get("judge_backend"), "judge_fingerprint": state.get("judge_fp"),
                "judge_server": state.get("judge_server"), "judge_stats": state.get("judge"),
                "verification_sha256": state["verification_sha256"],
            },
            "records": sum(s["records"] for s in shards), "splits": splits,
            "excluded": {r: sum(1 for e in exclusions if e["reason"] == r) for r in sorted({e["reason"] for e in exclusions})},
            "exclusions_sha256": sha256_file(partial / "exclusions.jsonl"), "shards": shards,
        }
        atomic_write_json(partial / "manifest.json", manifest)
        if final.exists():
            shutil.rmtree(final)  # pragma: no cover - only if a previous export of this same run was half-renamed
        partial.rename(final)


# -- cleaned dataset access ---------------------------------------------------------------------------------------


def write_cleaned_index(cleaned_dir: Path, run_id: str, registry: "Registry") -> dict:
    datasets = {}
    for mpath in sorted(cleaned_dir.glob("*/manifest.json")):
        if mpath.parent.name.endswith(".partial"):
            continue
        man = json.loads(mpath.read_text(encoding="utf-8"))
        datasets[man["dataset_id"]] = {"records": man["records"], "splits": man["splits"], "release": man["release"],
                                       "manifest_sha256": sha256_file(mpath)}
    slots = {s.id: s.dataset for s in registry.experiments.values() if s.dataset}
    index = {"schema": "cleaned_index", "schema_version": 1, "run_id": run_id, "datasets": datasets, "slots": slots}
    atomic_write_json(cleaned_dir / "index.json", index)
    return index


def verify_cleaned(directory: Path) -> list[str]:
    """Integrity problems of one cleaned dataset directory (empty = intact)."""
    mpath = directory / "manifest.json"
    if not mpath.is_file():
        return [f"missing {mpath}"]
    man = json.loads(mpath.read_text(encoding="utf-8"))
    problems = []
    for s in man["shards"]:
        p = directory / s["relpath"]
        if not p.is_file():
            problems.append(f"missing {s['relpath']}")
        elif sha256_file(p) != s["sha256"]:
            problems.append(f"checksum mismatch {s['relpath']}")
    ex = directory / "exclusions.jsonl"
    if not ex.is_file() or sha256_file(ex) != man["exclusions_sha256"]:
        problems.append("exclusions.jsonl missing or modified")
    return problems


def require_final(man: dict, allow_infrastructure_test: bool, where: object) -> None:
    if man.get("release") != "final" and not allow_infrastructure_test:
        raise SafetyGateError(f"{where}: infrastructure-test output, not the final release "
                              f"({man.get('release_blockers')}); pass allow_infrastructure_test / "
                              "--infrastructure-test only for infrastructure testing")


def iter_cleaned(directory: Path, registry: Optional["Registry"] = None, *, allow_infrastructure_test: bool = False):
    """Yield the cleaned, cleared ProblemRecords of one dataset (verifies checksums and the release label first)."""
    problems = verify_cleaned(directory)
    if problems:
        raise SafetyGateError(f"{directory}: cleaned dataset failed verification: {problems[:5]}")
    man = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    require_final(man, allow_infrastructure_test, directory)
    for s in man["shards"]:
        for rec in read_jsonl(directory / s["relpath"], expected=ProblemRecord):
            if registry is not None:
                check_problem_against_registry(rec, registry)
            yield rec


def run_status(data_root: Path) -> list[dict[str, Any]]:
    out = []
    root = runs_root(data_root)
    for state_path in sorted(root.glob("*/run.json")) if root.exists() else []:
        s = json.loads(state_path.read_text(encoding="utf-8"))
        out.append({"run_id": s["run_id"], "path": str(state_path.parent), "namespace": s["namespace"],
                    "stages": s["stages"], "complete": s["stages"].get("export") == "done",
                    "release": s.get("release"), "release_id": s.get("release_id"),
                    "judge_backend": s.get("judge_backend"), "judge": s.get("judge"),
                    "missing_discovery": s["missing_discovery"], "created_at": s["created_at"]})
    return out
