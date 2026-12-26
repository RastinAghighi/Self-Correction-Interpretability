"""Global deduplication of the shared master discovery pool (Stage 3, revised in M2; D-133..D-137).

Stages run in order, each checkpointed under ``<data root>/dedup/<run id>/`` so an interrupted run resumes:

1. ``collect``  - every protected record and every *accepted* record of each inventory source (the latest complete
   full preparation) goes into ``work.sqlite`` with its complete source-membership metadata; protection is
   re-derived from the registry. Collection never admits a source.
2. ``exact``    - byte-identical question text is verified *identity* (one representative per identical text);
   identical *normalized* text (NFKC, lowercase, whitespace) is only a candidate: the normalization is lossy for
   mathematics (``x²``/``x2``, ``x``/``X``). Template groups add candidate pairs.
3. ``minhash``  - near-duplicate candidate retrieval (DataTrove MinHash by default, native for comparison), streamed.
4. ``embed``    - dense embeddings per chunk (``embeddings/part-NNNNN.npy``, float16, checksummed).
5. ``knn``      - semantic candidate retrieval: exact top-k cosine search; on CPU over memory-mapped parts in blocks.
6. ``verify``   - every unique candidate pair (all channels merged, mapped to identical-text representatives) gets a
   two-dimensional verdict - mathematical equivalence and leakage relevance (D-135) - from the relationship
   verifier, reusing compatible verdicts from the cross-run :class:`~.relationships.VerificationCache`.
7. ``release``  - canonical questions (verified-equivalence clusters, every membership kept), leakage groups
   (verified leakage edges between distinct questions), reference sets, protected screening and the content-bound
   :class:`~selfcorr.contracts.pool.DedupReleaseManifest`, validated by the complete cross-record validator and
   published transactionally under ``release/<release id>/``.

There is no allocation step: no dataset owns a question, no cluster keeps "one representative per dataset" and no
research split is assigned here (research roles are a separate, versioned operation, :mod:`selfcorr.roles`). The
retired slot-era outputs (per-dataset ``cleaned/`` exports with ``generation_clearance=cleared`` and an 80/10/10
split) are still *readable* through :func:`iter_cleaned` for historical inspection; nothing produces them any more.

Run identity binds the engine version, the dedup configuration, the master-pool inventory digest, every input's
prepared-manifest digest (and so its source revision), the missing sources and the retrieval backends. A changed
relationship verifier invalidates only the verification and release results (verdicts stay cached per verifier
fingerprint). Scientific-namespace inputs need an explicit, evaluated operation (bounded validation with a matching
authorization; production execution is refused in M2).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, Sequence

import numpy as np
from pydantic import Field

from .. import __version__
from ..config.loader import find_config_dir, parse_config, repo_root_from_package
from ..config.schema import StrictModel
from ..contracts.checks import check_problem_against_registry
from ..contracts.io import read_jsonl
from ..contracts.pool import RetrievalEvidence, SourceInventoryEntry, SourceMembership, VerificationEvidence
from ..contracts.problem import ProblemRecord, question_digest
from ..data.adapters import get_adapter
from ..data.store import atomic_write_json, list_prepared, sha256_file
from ..errors import ConfigError, SafetyGateError
from ..orchestration.provenance import git_state
from .task_context import TASK_CONTEXT_VERSION, assess as assess_task_context
from .minhash import (MinHashCfg, backend_spec as minhash_backend_spec, datatrove_candidates, native_candidates,
                      native_params, native_signature)

if TYPE_CHECKING:  # pragma: no cover
    from ..config.registry import Registry
    from ..config.target_schema import MasterPoolConfig
    from .backends import EmbeddingBackend
    from .master_pool import ReferenceComparator
    from .relationships import RelationshipVerifier

ENGINE_ID = "selfcorr-master-pool-engine-v2"   # v2 (M2.1): task-context identity, verified inputs
STAGES = ("collect", "exact", "minhash", "embed", "knn", "verify", "release")
CLEANED_SCHEMA = "cleaned_dataset"


# -- configuration ------------------------------------------------------------------------------------------------


class Normalization(StrictModel):
    unicode: Literal["NFKC", "NFC", "none"] = "NFKC"
    lowercase: bool = True
    collapse_whitespace: bool = True


class ExactCfg(StrictModel):
    enabled: bool = True
    # M2.1: candidate pairs inside one collision group are streamed into SQLite in batches of this size, so the
    # temporary Python allocation is bounded (the number of pairs in a group of n is still n(n-1)/2).
    insert_batch_size: int = Field(10000, ge=1)


class FileMeta(StrictModel):
    size: int = Field(ge=0)
    sha256: Optional[str] = None     # LFS files, as published by the Hub
    git_sha1: Optional[str] = None   # non-LFS files: Git blob id


class SemanticCfg(StrictModel):
    enabled: bool = True
    max_chars: int = Field(4000, ge=1)
    chunk_size: int = Field(8192, ge=1)
    top_k: int = Field(10, ge=1)
    candidate_threshold: float = Field(0.85, gt=-1, le=1)
    embedding_model: str = "BAAI/bge-m3"
    embedding_revision: Optional[str] = None
    embedding_files: dict[str, FileMeta] = {}


class RelationshipVerificationCfg(StrictModel):
    definition_version: Literal["leakage-relevance-v1"] = "leakage-relevance-v1"
    verify_protected_internal_pairs: bool = False
    batch_size: int = Field(256, ge=1)


class GroupingCfg(StrictModel):
    method_id: str = "verified-edge-connected-components-v1"
    representative_policy: Literal["lowest-source-record-id-v1"] = "lowest-source-record-id-v1"
    exclude_protected_group_members: Literal[True] = True   # approved D5 (D-181): not configurable off


class DiagnosticsCfg(StrictModel):
    large_equivalence_cluster: Optional[int] = Field(None, ge=1)
    large_leakage_group: Optional[int] = Field(None, ge=1)
    many_sources: Optional[int] = Field(None, ge=1)
    high_degree_record: Optional[int] = Field(None, ge=1)


class KnnCfg(StrictModel):
    block_rows: int = Field(4096, ge=1)


class DedupConfig(StrictModel):
    schema_version: Literal[3]
    status: Literal["provisional", "locked"]
    normalization: Normalization = Normalization()
    exact: ExactCfg = ExactCfg()
    minhash: MinHashCfg = MinHashCfg()
    semantic: SemanticCfg = SemanticCfg()
    relationship_verification: RelationshipVerificationCfg = RelationshipVerificationCfg()
    grouping: GroupingCfg = GroupingCfg()
    diagnostics: DiagnosticsCfg = DiagnosticsCfg()
    knn: KnnCfg = KnnCfg()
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
    """Candidate key for exact *retrieval*. Lossy for mathematics: never accepted as verified equivalence."""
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
    revision: str = ""
    records: Optional[int] = None


def scope_datasets(registry: "Registry", pool: "MasterPoolConfig") -> tuple[list[str], list[str]]:
    from .inventory import collection_scope

    return collection_scope(registry, pool)


def select_inputs(registry: "Registry", data_root: Path, pool: "MasterPoolConfig", *,
                  allow_missing_discovery: bool = False, only_discovery: Optional[Sequence[str]] = None,
                  ) -> tuple[list[DedupInput], dict[str, str]]:
    """Latest complete *full* preparation per inventory source. Every protected dataset is mandatory (D-013).
    ``only_discovery`` narrows the discovery sources (never the protected ones) to a profiled inventory."""
    discovery, protected = scope_datasets(registry, pool)
    if only_discovery is not None:
        outside = sorted(set(only_discovery) - set(discovery))
        if outside:
            raise ConfigError(f"not in the scope of the master-pool inventory: {outside}")
        discovery = [d for d in discovery if d in set(only_discovery)]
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
                                 m["provenance"]["namespace"], m.get("revision", ""),
                                 sum(s.get("records", 0) for s in m.get("shards", []))))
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


def source_membership(rec: ProblemRecord, registry: "Registry") -> SourceMembership:
    """The complete provenance of one source record, with protection taken from the registry."""
    ds = registry.datasets[rec.source_dataset]
    return SourceMembership(
        source_record_id=rec.problem_id, dataset_id=rec.source_dataset, dataset_revision=rec.source_revision,
        source_config=rec.source_config, source_split=rec.source_split, original_row_id=rec.original_row_id,
        question_sha256=rec.question_sha256 or question_digest(rec.question), question_text=rec.question,
        reference_answer=rec.reference_answer,
        reference_solution_available=None if rec.reference_solution is None else bool(rec.reference_solution),
        difficulty=rec.difficulty, difficulty_scale=rec.difficulty_scale if rec.difficulty is not None else None,
        domain=list(rec.topic), license=ds.license.spdx,
        answer_verification=rec.answer_check.status if rec.answer_check else None, protected=ds.protected)


def reference_reliability(rec: ProblemRecord) -> str:
    flags = set(rec.eligibility.flags) if rec.eligibility else set()
    return ("model_generated" if "model_generated_reference" in flags else
            "majority_vote" if "reference_is_majority_vote" in flags else "source_reported")


def record_task_context(rec: ProblemRecord, registry: "Registry"):
    return assess_task_context(
        rec.question, adapter=registry.datasets[rec.source_dataset].adapter, metadata=rec.source_metadata,
        answer_kind="choice" if rec.answer_check and rec.answer_check.method == "choice_letter" else None)


def verify_prepared_inputs(state: dict, *, shards: bool) -> list[str]:
    """Problems with the prepared inputs a run was created from (M2.1, C6; empty = consistent).

    Always (cheap, every execution/resume): the manifest still exists, still has the digest bound into the run
    identity, is ``complete``, names the same dataset and revision and the run's namespace, and every listed shard
    file exists. With ``shards=True`` (before a source is collected): every shard checksum and record count, through
    the existing preparation check :func:`selfcorr.data.store.verify_shards`."""
    from types import SimpleNamespace

    from ..data.store import verify_shards

    problems: list[str] = []
    for inp in state["inputs"]:
        ds, prepared = inp["dataset"], Path(inp["prepared"])
        mpath = prepared / "manifest.json"
        if not mpath.is_file():
            problems.append(f"{ds}: prepared manifest missing")
            continue
        if sha256_file(mpath) != inp["manifest_sha256"]:
            problems.append(f"{ds}: prepared manifest changed since the run was created")
            continue
        m = json.loads(mpath.read_text(encoding="utf-8"))
        if m.get("status") != "complete":
            problems.append(f"{ds}: preparation is not complete")
        if m.get("dataset_id", ds) != ds:
            problems.append(f"{ds}: manifest names dataset {m.get('dataset_id')!r}")
        if m.get("revision", "") != inp.get("revision", m.get("revision", "")):
            problems.append(f"{ds}: source revision {m.get('revision')!r} != {inp.get('revision')!r}")
        if (m.get("provenance") or {}).get("namespace") != state["namespace"]:
            problems.append(f"{ds}: prepared namespace {(m.get('provenance') or {}).get('namespace')!r} != run "
                            f"namespace {state['namespace']!r}")
        entries = m.get("shards", [])
        if inp.get("records") is not None and sum(e.get("records", 0) for e in entries) != inp["records"]:
            problems.append(f"{ds}: shard record total differs from the run's recorded count")
        if shards:
            problems += [f"{ds}: {x}" for x in verify_shards(SimpleNamespace(path=prepared), entries)]
        else:
            problems += [f"{ds}: missing shard {e['relpath']}" for e in entries if not (prepared / e["relpath"]).is_file()]
    return problems


# -- run directory ------------------------------------------------------------------------------------------------


def _save_npy(path: Path, arr: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    with os.fdopen(fd, "wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)
    return sha256_file(path)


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
                protected INTEGER, norm_sha TEXT, raw_sha TEXT, template_group TEXT, question TEXT, meta TEXT,
                rep INTEGER, task_sha TEXT, context_complete INTEGER);
            CREATE INDEX IF NOT EXISTS items_raw ON items(raw_sha);
            CREATE TABLE IF NOT EXISTS candidates (a INTEGER, b INTEGER, method TEXT, score REAL,
                PRIMARY KEY (a, b, method));
            CREATE TABLE IF NOT EXISTS rep_pairs (a INTEGER, b INTEGER, method TEXT, score REAL,
                PRIMARY KEY (a, b, method));
            CREATE TABLE IF NOT EXISTS pair_verdicts (fp TEXT, a INTEGER, b INTEGER, verdict TEXT, source TEXT,
                PRIMARY KEY (fp, a, b));
        """)
        return conn


def runs_root(data_root: Path) -> Path:
    return data_root / "dedup"


def compute_run_id(cfg_sha: str, inputs: list[DedupInput], missing: dict, backends: dict, inventory: str) -> str:
    key = json.dumps({"engine": ENGINE_ID, "config": cfg_sha, "inventory": inventory,
                      "inputs": [(i.dataset_id, i.manifest_sha256) for i in inputs],
                      "missing": sorted(missing), "backends": backends}, sort_keys=True)
    return "dedup-" + hashlib.sha256(key.encode()).hexdigest()[:12]


def judge_fingerprint(spec: dict) -> str:
    from .relationships import verifier_fingerprint

    return verifier_fingerprint(spec)


# -- engine -------------------------------------------------------------------------------------------------------


@dataclass
class DedupEngine:
    registry: "Registry"
    data_root: Path
    cfg: DedupConfig
    cfg_sha: str
    pool_cfg: Optional["MasterPoolConfig"] = None
    embedder: Optional["EmbeddingBackend"] = None
    verifier: Optional["RelationshipVerifier"] = None
    log: Callable[[str], None] = print
    verifier_choice: Optional[str] = None  # a backend name or "none"; required once the verify stage is reached
    stop_after: Optional[str] = None       # stop cleanly after this stage (sequential GPU phases)
    knn_device: Optional[str] = None
    crash_after: Optional[str] = None      # tests: raise after this stage (simulated interruption)
    reference_comparator: Optional["ReferenceComparator"] = None
    reference_resolutions: dict = field(default_factory=dict)
    cache_path: Optional[Path] = None      # cross-run verification cache (default <data root>/dedup/verification_cache)
    operation: Optional[str] = None        # scientific inputs: "bounded_dedup_validation" | "global_dedup_execution"
    readiness_evidence: list = field(default_factory=list)
    readiness_authorizations: list = field(default_factory=list)
    readiness_artifacts: Optional[Path] = None      # where the reports named by the evidence are kept (M8.1)
    execution_scope: Optional[str] = None
    fail_verification_after: Optional[int] = None   # tests: simulated verifier failure after N batches

    def __post_init__(self) -> None:
        if self.pool_cfg is None:
            from .inventory import load_pool_config

            self.pool_cfg = load_pool_config(self.registry)

    # -- setup ------------------------------------------------------------------------------------------------

    def backends_spec(self) -> dict:
        # The verifier is not part of the run identity: it may be attached later (sequential GPU phases). It is locked
        # into the run when the verify stage starts.
        return {"embedding": self.embedder.spec() if self.embedder else None,
                "minhash": minhash_backend_spec(self.cfg.minhash) if self.cfg.minhash.enabled else None}

    def judge_identity(self) -> Optional[tuple[dict, str]]:
        """(spec, fingerprint) of the relationship verifier chosen for this invocation, or None if no choice."""
        if self.verifier is not None:
            spec = self.verifier.spec()
        elif self.verifier_choice == "none":
            spec = {"backend": "none"}
        else:
            return None
        return spec, judge_fingerprint(spec)

    def inventory_sha256(self) -> str:
        from .inventory import build_inventory, inventory_digest

        return inventory_digest(build_inventory(self.registry, self.pool_cfg))

    def _authorize_scientific(self, inputs: list[DedupInput], git: dict, inventory: str) -> dict:
        """Scientific inputs: evaluate the explicit operation's gate with mandatory bindings (D-165)."""
        from .readiness import require_dedup_operation

        if self.operation not in ("bounded_dedup_validation", "global_dedup_execution"):
            raise SafetyGateError("scientific-namespace inputs need an explicit operation: bounded_dedup_validation "
                                  "(with a matching execution authorization) or global_dedup_execution (refused in M2)")
        identity = self.judge_identity()
        if identity is None or self.verifier is None:
            raise SafetyGateError("a scientific dedup operation binds its relationship verifier at the start")
        report = require_dedup_operation(
            self.operation, config_sha256=self.cfg_sha, inventory_sha256=inventory,
            verifier_config_sha256=identity[1], implementation_version=git["commit"], scope=self.execution_scope,
            evidence=self.readiness_evidence, authorizations=self.readiness_authorizations,
            artifact_root=self.readiness_artifacts,
            thresholds={"near_duplicate_threshold": self.pool_cfg.dedup.near_duplicate_threshold,  # type: ignore
                        "semantic_threshold": self.pool_cfg.dedup.semantic_threshold})       # type: ignore
        return {"operation": self.operation, "report_sha256": report.report_sha256, "scope": self.execution_scope,
                "authorization_provenance": "structural record only; not owner consent"}

    def open_run(self, *, resume: bool, allow_missing_discovery: bool = False) -> DedupRun:
        inputs, missing = select_inputs(self.registry, self.data_root, self.pool_cfg,  # type: ignore[arg-type]
                                        allow_missing_discovery=allow_missing_discovery)
        namespace = inputs[0].namespace if inputs else "test"
        scientific = namespace == "scientific"
        if self.cfg.semantic.enabled and self.embedder is None:
            raise ConfigError("semantic dedup is enabled: choose --embedding-backend (or disable it in the config)")
        if scientific and self.embedder is not None and self.embedder.test_only:
            raise SafetyGateError("the hashing embedder is test-only; scientific inputs need a real embedding model")
        if scientific and self.verifier is not None and getattr(self.verifier, "test_only", False):
            raise SafetyGateError("a test-only relationship verifier cannot run on scientific inputs")
        git = git_state(repo_root_from_package())
        if scientific and (git["commit"] is None or git["dirty"] is not False):
            raise SafetyGateError("global dedup over scientific inputs requires a clean, committed checkout "
                                  f"(commit={git['commit']}, dirty={git['dirty']})")
        inventory = self.inventory_sha256()
        operation = {"operation": "synthetic_fixture_dedup" if not scientific else None}
        if scientific:
            operation = self._authorize_scientific(inputs, git, inventory)
        run_id = compute_run_id(self.cfg_sha, inputs, missing, self.backends_spec(), inventory)
        run = DedupRun(runs_root(self.data_root) / run_id)
        if self.stop_after is not None and self.stop_after not in STAGES:
            raise ConfigError(f"--stop-after must be one of {STAGES}")
        if run.state_path.is_file():
            state = run.load()
            if state.get("stages", {}).get("release") == "done":
                return run
            if not resume:
                raise ConfigError(f"{run.path} exists and is incomplete: pass --resume to continue it")
            return run
        run.path.mkdir(parents=True, exist_ok=True)
        created = datetime.now(timezone.utc)
        run.save({
            "run_id": run_id, "engine_id": ENGINE_ID, "created_at": created.isoformat(),
            "package_version": __version__, "code_commit": git["commit"], "code_dirty": git["dirty"],
            "config_digest": self.registry.config_digest, "dedup_config": self.cfg.model_dump(),
            "dedup_config_sha256": self.cfg_sha, "thresholds_status": self.cfg.status,
            "pool_config_status": self.pool_cfg.config_status, "inventory_sha256": inventory,  # type: ignore
            "namespace": namespace, "synthetic": namespace != "scientific", "operation": operation,
            "inputs": [{"dataset": i.dataset_id, "protected": i.protected, "prepared": str(i.prepared_path),
                        "manifest_sha256": i.manifest_sha256, "origin": i.origin, "revision": i.revision,
                        "records": i.records} for i in inputs],
            "missing_discovery": missing, "backends": self.backends_spec(), "stages": {}, "metrics": {},
        })
        return run

    def run(self, run: DedupRun) -> dict:
        """Execute or resume a run. The execution boundary is enforced here, not only in :meth:`open_run`: a caller
        holding a :class:`DedupRun` (resume, lower-level entry) is checked before any stage or backend runs."""
        state = run.load()
        if state.get("engine_id") != ENGINE_ID:
            raise ConfigError(f"{run.path} was produced by {state.get('engine_id', 'the slot-era engine')!r}; it is "
                              "historical and cannot be resumed by the master-pool engine")
        self._check_execution_boundary(run, state)
        conn = run.db()
        try:
            self._check_intermediates(run, state)
            identity = self.judge_identity()
            if identity and state.get("judge_fp") and identity[1] != state["judge_fp"]:
                self._invalidate_judge(run, conn, state, identity[0])
            for stage in STAGES:
                if state["stages"].get(stage) == "done":
                    continue
                self.log(f"[dedup] {run.run_id}: stage {stage}")
                t0 = datetime.now(timezone.utc)
                getattr(self, f"_stage_{stage}")(run, conn, state)
                conn.commit()
                state["stages"][stage] = "done"
                state.setdefault("metrics", {}).setdefault("stage_seconds", {})[stage] = round(
                    (datetime.now(timezone.utc) - t0).total_seconds(), 6)
                run.save(state)
                if self.crash_after == stage:
                    raise RuntimeError(f"simulated interruption after {stage}")
                if self.stop_after == stage:
                    self.log(f"[dedup] stopped after {stage}; continue with --resume")
                    break
        finally:
            conn.close()
        return run.load()

    def _check_execution_boundary(self, run: DedupRun, state: dict) -> None:
        """M2.1 (C3, C6): before any stage or backend call -

        * scientific runs are refused (every scientific dedup operation is refused in M2/M2.1, including bounded
          validation; a structurally valid authorization record is not trusted owner consent);
        * the engine must be the one that created the run: same dedup configuration, inventory digest and retrieval
          backends (otherwise a resumed run would execute under an identity it does not have);
        * every prepared input must still be the manifest the run was created with (digest, dataset, revision,
          namespace, completeness); a changed preparation needs a new run."""
        from .readiness import require_dedup_operation

        if state["run_id"] != run.path.name:
            raise SafetyGateError(f"{run.path}: run state names {state['run_id']}, not this directory")
        if state.get("namespace") != "test" or not state.get("synthetic", False):
            op = (state.get("operation") or {}).get("operation")
            if op not in ("bounded_dedup_validation", "global_dedup_execution"):
                op = "global_dedup_execution"     # a scientific run is never evaluated as an engineering operation
            identity = self.judge_identity()
            require_dedup_operation(op, config_sha256=self.cfg_sha, inventory_sha256=state.get("inventory_sha256"),
                                    verifier_config_sha256=identity[1] if identity else None,
                                    implementation_version=state.get("code_commit"), scope=self.execution_scope,
                                    evidence=self.readiness_evidence, authorizations=self.readiness_authorizations,
                                    artifact_root=self.readiness_artifacts)
        problems = []
        if self.cfg_sha != state.get("dedup_config_sha256"):
            problems.append("dedup configuration differs from the run's configuration")
        if self.inventory_sha256() != state.get("inventory_sha256"):
            problems.append("master-pool inventory differs from the run's inventory")
        if json.loads(json.dumps(self.backends_spec(), sort_keys=True)) != state.get("backends"):
            problems.append("retrieval backends differ from the run's backends")
        problems += verify_prepared_inputs(state, shards=False)
        if problems:
            raise SafetyGateError(f"{run.run_id}: cannot execute or resume under this run identity: {problems}; the "
                                  "existing run is preserved - start a new run for changed inputs or configuration")

    def _check_intermediates(self, run: DedupRun, state: dict) -> None:
        """A resumed run never trusts a damaged intermediate: corrupted embedding parts are removed and every stage
        from ``embed`` on is redone (never silently skipped)."""
        parts = state.get("embedding_parts") or {}
        bad = [name for name, sha in parts.items()
               if not (run.path / "embeddings" / name).is_file() or sha256_file(run.path / "embeddings" / name) != sha]
        if bad:
            for name in bad:
                (run.path / "embeddings" / name).unlink(missing_ok=True)
                parts.pop(name, None)
            for stage in STAGES[STAGES.index("embed"):]:
                state["stages"].pop(stage, None)
            state.setdefault("recoveries", []).append({"corrupted_embedding_parts": sorted(bad),
                                                       "redone_from": "embed"})
            run.save(state)
            self.log(f"[dedup] corrupted intermediate embedding parts {bad}: redoing embed and later stages")

    def _invalidate_judge(self, run: DedupRun, conn: sqlite3.Connection, state: dict, new_spec: dict) -> None:
        """A different verifier: drop verifier-dependent results (verdicts of the old verifier stay cached)."""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        target = run.path / "superseded" / f"{stamp}-{state['judge_fp'][:8]}"
        if (run.path / "release").exists():
            target.mkdir(parents=True, exist_ok=True)
            shutil.move(str(run.path / "release"), str(target / "release"))
        state.setdefault("invalidations", []).append({"at": stamp, "previous_judge": state.get("judge_backend"),
                                                      "new_judge": new_spec, "superseded_outputs": str(target)})
        for key in ("verification", "judge_backend", "judge_fp", "judge_server", "release", "release_id"):
            state.pop(key, None)
        for stage in ("verify", "release"):
            state["stages"].pop(stage, None)
        run.save(state)
        self.log(f"[dedup] verifier changed: verification and release results invalidated (moved to {target})")

    # -- stages -----------------------------------------------------------------------------------------------

    def _stage_collect(self, run: DedupRun, conn: sqlite3.Connection, state: dict) -> None:
        done = set(state.setdefault("collected", []))
        skipped = state.setdefault("not_eligible", {})
        for inp in state["inputs"]:
            ds_id = inp["dataset"]
            if ds_id in done:
                continue
            conn.execute("DELETE FROM items WHERE dataset = ?", (ds_id,))   # redo a partially collected source
            problems = verify_prepared_inputs({**state, "inputs": [inp]}, shards=True)   # full shard integrity
            if problems:
                raise SafetyGateError(f"prepared input {ds_id} failed verification: {problems}")
            m = json.loads((Path(inp["prepared"]) / "manifest.json").read_text(encoding="utf-8"))
            n_skip = 0
            for shard in m["shards"]:
                rows = []
                for rec in read_jsonl(Path(inp["prepared"]) / shard["relpath"], expected=ProblemRecord):
                    check_problem_against_registry(rec, self.registry)
                    if rec.source_dataset != ds_id or rec.provenance.namespace != state["namespace"]:
                        raise SafetyGateError(f"{rec.problem_id}: record belongs to {rec.source_dataset!r} in the "
                                              f"{rec.provenance.namespace!r} namespace, not this run's input")
                    protected = self.registry.datasets[rec.source_dataset].protected
                    if not protected and (rec.eligibility is None or rec.eligibility.status != "accepted"):
                        n_skip += 1
                        continue
                    ctx = record_task_context(rec, self.registry)
                    meta = {"membership": source_membership(rec, self.registry).model_dump(mode="json"),
                            "reliability": reference_reliability(rec),
                            "answer_status": rec.answer_check.status if rec.answer_check else None,
                            "task_context": ctx.to_dict()}
                    norm = normalize(rec.question, self.cfg.normalization)
                    rows.append((rec.problem_id, ds_id, int(protected), hashlib.sha256(norm.encode()).hexdigest(),
                                 question_digest(rec.question), rec.template_group_id, rec.question,
                                 json.dumps(meta, sort_keys=True), ctx.task_sha256, int(ctx.complete)))
                conn.executemany("INSERT OR IGNORE INTO items (problem_id, dataset, protected, norm_sha, raw_sha, "
                                 "template_group, question, meta, task_sha, context_complete) "
                                 "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
            conn.commit()
            skipped[ds_id] = n_skip
            done.add(ds_id)
            state["collected"] = sorted(done)
            run.save(state)

    def _n(self, conn: sqlite3.Connection) -> int:
        return conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]

    def _stage_exact(self, run: DedupRun, conn: sqlite3.Connection, state: dict) -> None:
        """Identity and exact candidates (M2.1, D1 / D-177; bounded insertion, C7).

        * identity: records with an identical complete task-defining representation (``task_sha``) and complete
          context share one representative (the smallest idx) - automatic verified equivalence;
        * ``identical_text``: identical displayed text whose task context is incomplete or different - candidate;
        * ``exact_normalized``: identical normalized text, different raw text - candidate (lossy normalization);
        * ``template_group``: one star of candidates per procedural template group.
        Pairs are streamed into SQLite in bounded batches; no collision group is truncated."""
        conn.execute("UPDATE items SET rep = idx")
        conn.execute("""UPDATE items SET rep = (SELECT MIN(i2.idx) FROM items i2 WHERE i2.task_sha = items.task_sha
                        AND i2.context_complete = 1) WHERE context_complete = 1""")
        conn.execute("DELETE FROM candidates WHERE method IN ('exact_normalized', 'identical_text', 'template_group')")
        metrics = state.setdefault("metrics", {})
        metrics["source_records"] = self._n(conn)
        metrics["identity_representatives"] = conn.execute("SELECT COUNT(DISTINCT rep) FROM items").fetchone()[0]
        metrics["identical_text_representatives"] = conn.execute(
            "SELECT COUNT(DISTINCT raw_sha) FROM items").fetchone()[0]
        metrics["records_with_incomplete_task_context"] = conn.execute(
            "SELECT COUNT(*) FROM items WHERE context_complete = 0").fetchone()[0]
        metrics["unique_normalized_fingerprints"] = conn.execute(
            "SELECT COUNT(DISTINCT norm_sha) FROM items").fetchone()[0]
        if not self.cfg.exact.enabled:
            return
        batch = self.cfg.exact.insert_batch_size
        stats = {"inserted": 0, "max_buffer": 0, "batches": 0}

        def insert(pairs) -> None:
            buf = []
            for row in pairs:
                buf.append(row)
                if len(buf) >= batch:
                    stats["max_buffer"] = max(stats["max_buffer"], len(buf))
                    conn.executemany("INSERT OR IGNORE INTO candidates VALUES (?, ?, ?, ?)", buf)
                    stats["inserted"] += len(buf)
                    stats["batches"] += 1
                    buf = []
            if buf:
                stats["max_buffer"] = max(stats["max_buffer"], len(buf))
                conn.executemany("INSERT OR IGNORE INTO candidates VALUES (?, ?, ?, ?)", buf)
                stats["inserted"] += len(buf)
                stats["batches"] += 1

        def groups(key_col: str):
            cur = conn.execute(f"SELECT DISTINCT {key_col}, rep, raw_sha FROM items WHERE {key_col} IS NOT NULL "
                               f"ORDER BY {key_col}, rep, raw_sha").fetchall()   # (key, rep) rows: one per record max
            prev, members = None, []
            for key, rep_idx, raw in cur:
                if key != prev:
                    if len(members) > 1:
                        yield members
                    prev, members = key, []
                if not members or members[-1][0] != rep_idx:
                    members.append((rep_idx, raw))
            if len(members) > 1:
                yield members

        largest = {"normalized": 0, "template": 0}
        for members in groups("norm_sha"):
            largest["normalized"] = max(largest["normalized"], len(members))
            insert((a, b, "identical_text" if ra == rb else "exact_normalized", 1.0)
                   for i, (a, ra) in enumerate(members) for (b, rb) in members[i + 1:])
        for members in groups("template_group"):
            largest["template"] = max(largest["template"], len(members))
            insert((members[0][0], b, "template_group", None) for (b, _) in members[1:])
        metrics["largest_normalized_variant_set"] = largest["normalized"]
        metrics["largest_template_group"] = largest["template"]
        metrics["exact_candidate_insertion"] = {**stats, "batch_size": batch}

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
        caps: dict = {}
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
            pairs = native_candidates(np.concatenate([np.load(p) for p in parts]), nc, caps) if parts else []
        else:
            reader = sqlite3.connect(str(run.path / "work.sqlite"))   # streamed: no full materialization
            try:
                texts = (q for (q,) in reader.execute("SELECT question FROM items ORDER BY idx"))
                pairs = datatrove_candidates(texts, mc.datatrove, run.path / "minhash_datatrove", n_expected=n,
                                             stats=caps) \
                    if n else []
            finally:
                reader.close()
        conn.executemany("INSERT OR IGNORE INTO candidates VALUES (?, ?, ?, ?)",
                         [(i + 1, j + 1, f"minhash_{mc.backend}", s) for i, j, s in pairs])
        # GD-I1: what the group cap of the backend left out is reported with the run
        caps["members_of_capped_groups"] = len(caps.get("members_of_capped_groups", ()))
        if "members_without_signature" in caps:
            caps["members_without_signature"] = len(caps["members_without_signature"])
        state.setdefault("metrics", {})["minhash_group_cap"] = caps

    def _stage_embed(self, run: DedupRun, conn: sqlite3.Connection, state: dict) -> None:
        sc = self.cfg.semantic
        if not sc.enabled:
            return
        parts = state.setdefault("embedding_parts", {})
        for c, lo, hi in self._chunks(self._n(conn), sc.chunk_size):
            path = run.path / "embeddings" / f"part-{c:05d}.npy"
            if not path.is_file() or path.name not in parts:
                texts = [t[: sc.max_chars] for t in self._texts(conn, lo, hi)]
                parts[path.name] = _save_npy(path, self.embedder.encode(texts).astype(np.float16))  # type: ignore
                run.save(state)
                self.log(f"[dedup] embedded chunk {c} ({hi - lo} items)")
        close = getattr(self.embedder, "close", None)
        if close is not None:
            close()  # free GPU memory before the search and the verifier

    def _stage_knn(self, run: DedupRun, conn: sqlite3.Connection, state: dict) -> None:
        sc = self.cfg.semantic
        if not sc.enabled:
            return
        parts = [run.path / "embeddings" / f"part-{c:05d}.npy" for c, _, _ in self._chunks(self._n(conn), sc.chunk_size)]
        conn.execute("DELETE FROM candidates WHERE method = 'semantic'")
        if not parts:
            return
        from .backends import knn_pairs, knn_pairs_blocked

        if self.knn_device and self.knn_device.startswith("cuda"):  # pragma: no cover - GPU path (RunPod)
            pairs = knn_pairs(np.concatenate([np.load(p) for p in parts]), sc.top_k, sc.candidate_threshold,
                              device=self.knn_device)
        else:
            stats: dict = {}
            pairs = knn_pairs_blocked(parts, sc.top_k, sc.candidate_threshold, block_rows=self.cfg.knn.block_rows,
                                      stats=stats)
            state.setdefault("metrics", {})["knn"] = stats
        conn.executemany("INSERT INTO candidates VALUES (?, ?, 'semantic', ?)", [(i + 1, j + 1, s) for i, j, s in pairs])

    def _stage_verify(self, run: DedupRun, conn: sqlite3.Connection, state: dict) -> None:
        from .relationships import VerificationCache, sanitize

        identity = self.judge_identity()
        if identity is None:
            raise ConfigError("the verify stage needs an explicit relationship-verifier choice: --verifier openai "
                              "(with --verifier-url, --verifier-model and --verifier-revision) or --verifier none "
                              "(infrastructure tests only: every candidate pair stays unresolved and blocks release)")
        spec, fp = identity
        state.update(judge_backend=spec, judge_fp=fp)
        if self.verifier is not None and hasattr(self.verifier, "server_info"):
            state["judge_server"] = self.verifier.server_info()
        run.save(state)
        # merge channels and map item pairs to identical-text representatives (one pair identity, all evidence)
        conn.execute("DELETE FROM rep_pairs")
        conn.execute("""INSERT OR REPLACE INTO rep_pairs
            SELECT MIN(ia.rep, ib.rep), MAX(ia.rep, ib.rep), c.method, MAX(c.score) FROM candidates c
            JOIN items ia ON ia.idx = c.a JOIN items ib ON ib.idx = c.b WHERE ia.rep != ib.rep
            GROUP BY MIN(ia.rep, ib.rep), MAX(ia.rep, ib.rep), c.method""")
        m = state.setdefault("metrics", {})
        m["candidate_pairs_by_channel"] = dict(conn.execute(
            "SELECT method, COUNT(*) FROM candidates GROUP BY method").fetchall())
        m["unique_item_candidate_pairs"] = conn.execute(
            "SELECT COUNT(*) FROM (SELECT DISTINCT a, b FROM candidates)").fetchone()[0]
        m["unique_representative_pairs"] = conn.execute(
            "SELECT COUNT(*) FROM (SELECT DISTINCT a, b FROM rep_pairs)").fetchone()[0]
        m["multi_channel_pairs"] = conn.execute(
            "SELECT COUNT(*) FROM (SELECT a, b FROM rep_pairs GROUP BY a, b HAVING COUNT(*) > 1)").fetchone()[0]
        vc = self.cfg.relationship_verification
        prot = dict(conn.execute("SELECT idx, protected FROM items WHERE idx = rep"))
        sha = dict(conn.execute("SELECT idx, raw_sha FROM items WHERE idx = rep"))
        cache = VerificationCache(self.cache_path or (runs_root(self.data_root) / "verification_cache.sqlite"))
        counts = {"required": 0, "not_required_protected_internal": 0, "already_verified_in_run": 0,
                  "cache_hits": 0, "verifier_requests": 0, "no_verifier": 0}
        try:
            batch = vc.batch_size
            last = (0, 0)
            batches = 0
            while True:
                rows = conn.execute("SELECT DISTINCT a, b FROM rep_pairs WHERE (a > ?) OR (a = ? AND b > ?) "
                                    "ORDER BY a, b LIMIT ?", (last[0], last[0], last[1], batch)).fetchall()
                if not rows:
                    break
                last = rows[-1]
                todo = []
                for a, b in rows:
                    if prot[a] and prot[b] and not vc.verify_protected_internal_pairs:
                        counts["not_required_protected_internal"] += 1
                        continue
                    counts["required"] += 1
                    if conn.execute("SELECT 1 FROM pair_verdicts WHERE fp = ? AND a = ? AND b = ?", (fp, a, b)).fetchone():
                        counts["already_verified_in_run"] += 1
                        continue
                    if self.verifier is None:
                        counts["no_verifier"] += 1
                        continue
                    hit = cache.get(fp, sha[a], sha[b], definition_version=vc.definition_version)
                    if hit is not None:
                        counts["cache_hits"] += 1
                        conn.execute("INSERT OR REPLACE INTO pair_verdicts VALUES (?, ?, ?, ?, 'cache')",
                                     (fp, a, b, json.dumps(hit.to_dict(), sort_keys=True)))
                        continue
                    todo.append((a, b))
                if todo:
                    if self.fail_verification_after is not None and batches >= self.fail_verification_after:
                        raise RuntimeError("simulated verifier failure")
                    texts = {i: q for i, q in conn.execute(
                        f"SELECT idx, question FROM items WHERE idx IN ({','.join('?' * (2 * len(todo)))})",
                        [x for a, b in todo for x in (a, b)])}
                    verdicts = self.verifier.verify([(texts[a], texts[b]) for a, b in todo])  # type: ignore[union-attr]
                    if len(verdicts) != len(todo):
                        raise SafetyGateError(f"verifier returned {len(verdicts)} verdicts for {len(todo)} pairs")
                    counts["verifier_requests"] += len(todo)
                    for (a, b), v in zip(todo, verdicts):
                        v = sanitize(v)
                        conn.execute("INSERT OR REPLACE INTO pair_verdicts VALUES (?, ?, ?, ?, 'verifier')",
                                     (fp, a, b, json.dumps(v.to_dict(), sort_keys=True)))
                        cache.put(fp, sha[a], sha[b], v, definition_version=vc.definition_version)
                    batches += 1
                conn.commit()
                cache.commit()
                self.log(f"[dedup] verified through pair {last}")
        finally:
            cache.close()
        states: dict[str, int] = {}
        from .relationships import RelationshipVerdict

        for (v,) in conn.execute("SELECT verdict FROM pair_verdicts WHERE fp = ?", (fp,)):
            st = RelationshipVerdict.from_dict(json.loads(v)).state
            states[st] = states.get(st, 0) + 1
        state["verification"] = {"counts": counts, "verdict_states": states, "verifier_fingerprint": fp}

    def _pool_inputs(self, conn: sqlite3.Connection, fp: Optional[str]):
        from .master_pool import PairEvidence, SourceItem
        from .relationships import RelationshipVerdict

        items = []
        rep_of: dict[int, int] = {}
        pid: dict[int, str] = {}
        prot: dict[int, int] = {}
        for idx, problem_id, protected, meta, rep in conn.execute(
                "SELECT idx, problem_id, protected, meta, rep FROM items ORDER BY idx"):
            m = json.loads(meta)
            items.append(SourceItem(SourceMembership.model_validate(m["membership"]), m.get("answer_status"),
                                    m.get("reliability", "unknown")))
            rep_of[idx], pid[idx], prot[idx] = rep, problem_id, protected
        pairs: dict[tuple[str, str], Any] = {}
        for idx, rep in rep_of.items():
            if idx != rep:
                a, b = sorted((pid[rep], pid[idx]))
                pairs[(a, b)] = PairEvidence(a, b, [RetrievalEvidence(
                    method="other", score=1.0, config_id=f"identical-complete-task-context:{TASK_CONTEXT_VERSION}")],
                    identity=True)
        cid = f"dedup-config:{self.cfg_sha[:16]}"
        vc = self.cfg.relationship_verification
        verdicts = {}
        if fp is not None:
            verdicts = {(a, b): RelationshipVerdict.from_dict(json.loads(v)) for a, b, v in conn.execute(
                "SELECT a, b, verdict FROM pair_verdicts WHERE fp = ?", (fp,))}
        spec = (self.judge_identity() or ({}, None))[0]
        for a, b, method, score in conn.execute("SELECT a, b, method, score FROM rep_pairs ORDER BY a, b, method"):
            ka, kb = sorted((pid[a], pid[b]))
            ev = RetrievalEvidence(method={"exact_normalized": "exact_normalized", "identical_text": "other",
                                           "semantic": "semantic_embedding",
                                           "template_group": "template_group"}.get(method, "minhash"
                                                                                  if method.startswith("minhash")
                                                                                  else "other"),
                                   score=score, config_id=f"{cid}:{method}")
            p = pairs.get((ka, kb))
            if p is None:
                v = verdicts.get((a, b))
                ver = None
                if v is not None:
                    ver = VerificationEvidence(method="equivalence_judge", verifier_id=str(spec.get("model")
                                               or spec.get("adapter") or spec.get("backend")),
                                               verifier_revision=spec.get("revision"), backend=spec.get("backend"),
                                               config_sha256=fp, raw_verdict_ref=f"pair_verdicts:{fp[:16]}:{a}:{b}",
                                               notes=v.explanation[:300])
                required = not (prot[a] and prot[b]) or vc.verify_protected_internal_pairs
                p = PairEvidence(ka, kb, [], verdict=v, verification=ver, required=required)
                pairs[(ka, kb)] = p
            p.retrieval.append(ev)
        return items, list(pairs.values())

    def _stage_release(self, run: DedupRun, conn: sqlite3.Connection, state: dict) -> None:
        from .master_pool import PoolPolicy, build_master_pool
        from .release import assemble_release, publish_release, release_state

        fp = state.get("judge_fp")
        items, pairs = self._pool_inputs(conn, fp)
        prov = {"run_id": "run_" + datetime.fromisoformat(state["created_at"]).strftime("%Y%m%dT%H%M%SZ") + "_" +
                state["run_id"][-8:] + "_" + self.cfg_sha[:6],
                "code_commit": state["code_commit"], "code_dirty": state["code_dirty"],
                "package_version": state["package_version"],
                "config_digest": state["config_digest"], "created_at": state["created_at"],
                "namespace": state["namespace"], "synthetic": state["synthetic"]}
        g, d = self.cfg.grouping, self.cfg.diagnostics
        policy = PoolPolicy(grouping_method_id=g.method_id, representative_policy_id=g.representative_policy,
                            exclude_protected_group_members=g.exclude_protected_group_members,
                            large_equivalence_cluster=d.large_equivalence_cluster,
                            large_leakage_group=d.large_leakage_group, many_sources=d.many_sources,
                            high_degree_record=d.high_degree_record)
        pool = build_master_pool(items, pairs, provenance=prov, policy=policy, comparator=self.reference_comparator,
                                 resolutions=self.reference_resolutions)
        blockers, scientific_blockers = completeness_blockers(self.registry, self.cfg, self.pool_cfg, state)
        if state["namespace"] == "scientific":
            blockers = blockers + scientific_blockers
        inventory = self._release_inventory(state)
        kind = "scientific" if (state["namespace"] == "scientific" and
                                (state.get("operation") or {}).get("operation") == "global_dedup_execution") \
            else "infrastructure_test"
        protected_pending = any(q.protected_overlap and q.pool_status == "pending_review" for q in pool.questions)
        screening = "complete" if not protected_pending else "incomplete"
        if protected_pending:
            blockers = blockers + ["protected-overlap screening is incomplete (unresolved protected relationships)"]
        details = {"scientific_blockers": scientific_blockers, "run_id": run.run_id,
                   "inventory_sha256": state["inventory_sha256"], "verifier": state.get("judge_backend"),
                   "verifier_fingerprint": fp, "grouping_method_id": g.method_id,
                   "representative_policy": g.representative_policy, "operation": state.get("operation"),
                   "reference_comparator": getattr(self.reference_comparator, "method_id", None),
                   "task_context_version": TASK_CONTEXT_VERSION,
                   "protected_internal_verification": "deferred: not required for discovery isolation (D-182); "
                                                      "protected benchmarks are not established as independent"}
        bundle = assemble_release(pool, inventory=inventory, engine_id=ENGINE_ID, dedup_config_sha256=self.cfg_sha,
                                  provenance=prov, release_kind=kind, blockers=blockers,
                                  protected_screening_status=screening,
                                  protected_datasets=list(self.registry.protected_evaluation_datasets),
                                  details=details)
        path = publish_release(bundle, run.path / "release")
        st = release_state(bundle)
        state["release_id"] = bundle.manifest.release_id
        state["release"] = {**st, "path": str(path)}
        state.setdefault("metrics", {})["pool"] = pool.diagnostics
        atomic_write_json(run.path / "report.json", {
            "run_id": run.run_id, "release": state["release"], "metrics": state.get("metrics"),
            "verification": state.get("verification"), "not_eligible": state.get("not_eligible"),
            "missing_discovery": state["missing_discovery"], "thresholds_status": state["thresholds_status"],
            "inventory_sha256": state["inventory_sha256"]})

    def _release_inventory(self, state: dict) -> list[SourceInventoryEntry]:
        from .inventory import admitted_sources

        admitted = set(admitted_sources(self.pool_cfg))  # type: ignore[arg-type]
        out = []
        present = {i["dataset"]: i for i in state["inputs"]}
        listed = {s.dataset_id: s.admission for s in self.pool_cfg.sources}  # type: ignore[union-attr]
        for ds_id, inp in sorted(present.items()):
            role = "protected_evaluation" if inp["protected"] else (
                "discovery_admitted" if ds_id in admitted else f"discovery_{listed.get(ds_id, 'unlisted')}")
            out.append(SourceInventoryEntry(dataset_id=ds_id, dataset_revision=inp["revision"] or None,
                                            dataset_role=role, protected=inp["protected"], included=True,
                                            records=inp.get("records"), prepared_manifest_sha256=inp["manifest_sha256"]))
        for ds_id, why in sorted(state["missing_discovery"].items()):
            out.append(SourceInventoryEntry(dataset_id=ds_id, dataset_role=f"discovery_{listed.get(ds_id, 'unlisted')}",
                                            protected=False, included=False, exclusion_reason=why))
        return out


def completeness_blockers(registry: "Registry", cfg: DedupConfig, pool: "MasterPoolConfig",
                          state: dict) -> tuple[list[str], list[str]]:
    """(completeness blockers, scientific-only blockers). Completeness is derived from the master-pool inventory
    (D-069 revised by D-133): every *admitted* source collected, no unadmitted source included, every protected
    evaluation dataset screened, every retrieval channel enabled. Scientific-only blockers are conditions a fixture
    release may lack (test-only embedder or verifier, unapproved rubric or policies, unset thresholds)."""
    from .inventory import admitted_sources

    blockers, sci = [], []
    present = {i["dataset"] for i in state["inputs"]}
    admitted = admitted_sources(pool)
    if not admitted:
        blockers.append(f"no discovery source is admitted (master-pool configuration status: {pool.config_status})")
    missing = [d for d in admitted if d not in present]
    if missing:
        blockers.append(f"admitted discovery sources missing from the run: {missing}")
    unadmitted = sorted(d for d in present if d not in admitted and not registry.datasets[d].protected)
    if unadmitted:
        blockers.append(f"included sources are not admitted: {unadmitted}")
    protected = [d for d in registry.protected_evaluation_datasets if d not in present]
    if protected:
        blockers.append(f"protected evaluation datasets missing: {protected}")
    for name in ("exact", "minhash", "semantic"):
        if not getattr(cfg, name).enabled:
            blockers.append(f"{name} candidate retrieval is disabled")
    v = state.get("verification") or {}
    if v.get("counts", {}).get("no_verifier"):
        blockers.append(f"{v['counts']['no_verifier']} required candidate pairs were not verified (--verifier none)")
    import re as _re

    emb = (state.get("backends") or {}).get("embedding") or {}
    if cfg.semantic.enabled and (emb.get("test_only") or not _re.fullmatch(r"[0-9a-f]{40}", str(emb.get("revision")))
                                 or not emb.get("files_manifest_sha256")):
        sci.append("embedding model is test-only, unpinned or not loaded from hash-verified local files")
    judge = state.get("judge_backend") or {}
    if judge.get("backend") in (None, "none"):
        sci.append("no relationship verifier (--verifier none)")
    if judge.get("test_only"):
        sci.append("the relationship verifier is test-only")
    inner = judge.get("inner") or {}
    if not _re.fullmatch(r"[0-9a-f]{40}", str(judge.get("revision") or inner.get("revision") or "")):
        sci.append("relationship verifier revision is not pinned to a 40-hex commit")
    if not judge.get("rubric_approved"):
        sci.append("relationship-verification rubric is not approved (D-135 operationalization, D-160)")
    if pool.config_status != "approved":
        sci.append(f"master-pool configuration is {pool.config_status!r}, not approved")
    unset = [k for k, val in pool.dedup.model_dump().items() if val is None]
    if unset:
        sci.append(f"D-008 parameters unset: {unset}")
    sci.append("grouping method and representative policy are provisional candidates (D-135, D-160)")
    if cfg.status != "locked":
        sci.append("dedup retrieval configuration is provisional (D-008)")
    return blockers, sci


# -- historical cleaned dataset access (slot-era exports; read-only) -------------------------------------------------


def write_cleaned_index(cleaned_dir: Path, run_id: str, registry: "Registry") -> dict:
    """Index of historical per-dataset cleaned exports (slot mapping removed with the slot architecture, M2)."""
    datasets = {}
    for mpath in sorted(cleaned_dir.glob("*/manifest.json")):
        if mpath.parent.name.endswith(".partial"):
            continue
        man = json.loads(mpath.read_text(encoding="utf-8"))
        datasets[man["dataset_id"]] = {"records": man["records"], "splits": man["splits"], "release": man["release"],
                                       "manifest_sha256": sha256_file(mpath)}
    index = {"schema": "cleaned_index", "schema_version": 1, "run_id": run_id, "datasets": datasets,
             "architecture": "historical_slot_era"}
    atomic_write_json(cleaned_dir / "index.json", index)
    return index


def verify_cleaned(directory: Path) -> list[str]:
    """Integrity problems of one historical cleaned dataset directory (empty = intact)."""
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
    """Yield the ProblemRecords of one historical (slot-era) cleaned dataset after verifying checksums and the
    historical release label. A historical ``final`` label is *not* a revised master-pool release (D-158)."""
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
                    "engine_id": s.get("engine_id", "slot-era (historical)"), "stages": s["stages"],
                    "complete": s["stages"].get("release") == "done", "release": s.get("release"),
                    "release_id": s.get("release_id"), "judge_backend": s.get("judge_backend"),
                    "verification": s.get("verification"), "missing_discovery": s["missing_discovery"],
                    "created_at": s["created_at"]})
    return out
