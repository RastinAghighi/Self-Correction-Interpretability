"""Generation scheduling, durable storage, checkpointing and resumption.

Run directory ``<artifact root>/<namespace>/<experiment key>/generation/<run key>/``::

    run.json                 spec, shard list (sha256 + counts), invocation history     (atomic rewrite)
    index.sqlite             one row per attempt: trace id, attempt, termination, shard; skipped problems
    traces/part-NNNNN.jsonl  GenerationTrace records that completed (EOS, truncation, stop sequence)
    failures/part-NNNNN.jsonl GenerationTrace records with termination "error" (kept, never discarded)
    quarantine/              shards that failed verification and stale temporary files (moved, not deleted)

* The run key hashes everything that changes a trace (model and tokenizer revision, template hash, sampling,
  samples per question, base seed, source, backend, precision, context). Re-running the same command resumes the
  same run, and a different configuration gets a different run.
* The question pool is not part of the key. Raising ``max_questions`` later extends the same run (expandable pool).
* Work items are (problem, sample index). Each has a stable trace id and a 63-bit seed derived from
  (base seed, experiment key, problem id, sample index), so the seven experiments are independent.
* A trace id with a completed (non-error) trace is never generated again. Errors are retried up to
  ``max_attempts``. Every attempt is stored.
* Shards are written atomically (temporary file + rename) and registered in ``index.sqlite`` and ``run.json`` only
  afterwards. On resume, a listed shard whose checksum fails is quarantined and its traces regenerated, and a valid
  unlisted shard (crash between write and registration) is adopted.
* Truncated traces are stored like any other trace: truncation is recorded, never converted into a label.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Optional, Protocol, Sequence

from .. import __version__
from ..config.loader import repo_root_from_package
from ..contracts.common import SamplingParams
from ..contracts.io import read_jsonl_collect, write_jsonl
from ..contracts.trace import DISCOVERY_SPLITS, GenerationTrace
from ..data.store import atomic_write_json, sha256_file
from ..errors import ConfigError, SafetyGateError, StageNotImplementedError
from ..orchestration.provenance import git_state
from ..storage.ids import new_run_id, trace_id as compute_trace_id
from .backends import GenerationRequest, GenerationResult

if TYPE_CHECKING:  # pragma: no cover
    from ..config.registry import Registry
    from .prompts import PromptTemplate

SEED_BITS = 63


# -- work items -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GenerationItem:
    problem_id: str
    question: str
    dataset_id: Optional[str]
    dataset_revision: Optional[str]
    dataset_split: Optional[str]
    duplicate_group_id: Optional[str]
    synthetic_fixture_id: Optional[str] = None


def items_from_cleaned(directory: Path, registry: "Registry", *, allow_infrastructure_test: bool) -> list[GenerationItem]:
    """Generation-cleared problems of one cleaned dataset (checksums, release label and registry re-checked)."""
    from ..dedup.engine import iter_cleaned

    items = []
    for rec in iter_cleaned(Path(directory), registry, allow_infrastructure_test=allow_infrastructure_test):
        if rec.generation_clearance != "cleared" or rec.split not in DISCOVERY_SPLITS or rec.protected_evaluation:
            raise SafetyGateError(f"{rec.problem_id}: not cleared for generation ({rec.generation_clearance}, "
                                  f"split {rec.split})")
        items.append(GenerationItem(rec.problem_id, rec.question, rec.source_dataset, rec.source_revision,
                                    rec.split, rec.duplicate_group_id))
    return items


def items_from_fixtures(fixtures: Sequence[Any]) -> list[GenerationItem]:
    from ..testing.reasoning_fixtures import FIXTURE_DATASET, FIXTURE_REVISION

    return [GenerationItem(f.problem_id, f.question, FIXTURE_DATASET, FIXTURE_REVISION, None, None, f.fixture_id)
            for f in fixtures]


def derive_seed(base_seed: int, experiment_key: str, problem_id: str, sample_index: int) -> int:
    """Independent 63-bit seed per (experiment, problem, sample). 31-bit seeds collide across millions of traces."""
    digest = hashlib.sha256(f"{int(base_seed)}|{experiment_key}|{problem_id}|{int(sample_index)}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << SEED_BITS) - 1)


# -- spec, budgets, stopping ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CollectionSpec:
    mode: str
    namespace: str
    synthetic: bool
    experiment_key: str
    dataset_id: Optional[str]
    source: str                    # "cleaned:<release id>/<dataset>" or "fixtures:<version>"
    source_digest: str             # cleaned manifest sha256 or fixture version
    model_id: str
    model_revision: Optional[str]
    tokenizer_revision: Optional[str]
    template_id: str
    template_sha256: str
    sampling: SamplingParams
    samples_per_question: int
    base_seed: int
    backend: str
    precision: str
    max_prompt_tokens: int
    max_context_tokens: Optional[int]

    def to_dict(self) -> dict:
        return {**asdict(self), "sampling": self.sampling.model_dump()}

    def run_key(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True)
        return "gen-" + hashlib.sha256(blob.encode()).hexdigest()[:12]


@dataclass
class Budget:
    max_traces: Optional[int] = None             # new traces in this invocation
    max_generated_tokens: Optional[int] = None   # cumulative over the run
    max_wall_clock_seconds: Optional[float] = None


@dataclass
class Progress:
    completed: int
    errors: int
    generated_tokens: int
    new_this_invocation: int
    elapsed_seconds: float


class StopCriterion(Protocol):
    def reason(self, progress: Progress) -> Optional[str]: ...


@dataclass
class BudgetStop:
    budget: Budget

    def reason(self, p: Progress) -> Optional[str]:
        b = self.budget
        if b.max_traces is not None and p.new_this_invocation >= b.max_traces:
            return f"max_traces {b.max_traces} reached"
        if b.max_generated_tokens is not None and p.generated_tokens >= b.max_generated_tokens:
            return f"max_generated_tokens {b.max_generated_tokens} reached"
        if b.max_wall_clock_seconds is not None and p.elapsed_seconds >= b.max_wall_clock_seconds:
            return f"wall clock budget {b.max_wall_clock_seconds}s reached"
        return None


@dataclass
class AnnotationQuotaStop:
    """Interface for annotation-driven stopping (training-role collection only, D-140).

    Not active: annotation-aware collection control is M6. Constructing it is allowed so schedulers can be wired.
    Evaluating it raises until the annotation stage provides counts. M2: the per-experiment quotas (10,000
    positives / 10,000 negatives per experiment, D-005) were retired; the pooled ~140K planning target (D-139) is
    not a stopping threshold, so no target can be derived from the registry.
    """

    positives_target: int
    negatives_target: int

    @classmethod
    def from_registry(cls, registry: "Registry") -> "AnnotationQuotaStop":
        raise ConfigError("per-experiment collection quotas were retired with the slot architecture (D-139); "
                          "annotation-aware stopping parameters are unset (D-160) and the planning estimate is not a "
                          "stopping threshold")

    def reason(self, progress: Progress) -> Optional[str]:
        raise StageNotImplementedError("annotation-driven collection stopping needs the annotation stage")


# -- store ----------------------------------------------------------------------------------------------------------


class GenerationStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.state_path = self.path / "run.json"

    def exists(self) -> bool:
        return self.state_path.is_file()

    def load(self) -> dict:
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def save(self, state: dict) -> None:
        atomic_write_json(self.state_path, state)

    def db(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path / "index.sqlite"))
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS attempts (trace_id TEXT, attempt INTEGER, problem_id TEXT, sample_index INTEGER,
                termination TEXT, generated_tokens INTEGER, shard TEXT, PRIMARY KEY (trace_id, attempt));
            CREATE TABLE IF NOT EXISTS skipped (problem_id TEXT PRIMARY KEY, reason TEXT, prompt_tokens INTEGER);
        """)
        return conn

    # locking: one writer per run directory
    def acquire(self, break_lock: bool = False) -> None:
        lock = self.path / "run.lock"
        if lock.exists() and not break_lock:
            raise ConfigError(f"{lock} exists: another process may be writing this run (or a crash left it); "
                              "pass --break-lock if you are sure no other process uses it")
        lock.write_text(json.dumps({"pid": os.getpid(), "at": datetime.now(timezone.utc).isoformat()}),
                        encoding="utf-8")

    def release(self) -> None:
        (self.path / "run.lock").unlink(missing_ok=True)

    def quarantine(self, rel: str, reason: str, state: dict) -> None:
        src = self.path / rel
        target = self.path / "quarantine" / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}-{src.name}"
        target.parent.mkdir(parents=True, exist_ok=True)
        if src.exists():
            shutil.move(str(src), str(target))
        state.setdefault("quarantined", []).append({"relpath": rel, "moved_to": str(target.relative_to(self.path)),
                                                    "reason": reason})

    def recover(self, conn: sqlite3.Connection, state: dict, spec: dict) -> list[str]:
        """Verify registered shards, adopt valid orphans, quarantine corrupt files. Returns a log of actions."""
        log = []
        for tmp in sorted(self.path.rglob(".*.tmp")):
            rel = tmp.relative_to(self.path).as_posix()
            if not rel.startswith("quarantine/"):
                self.quarantine(rel, "stale temporary file from an interrupted write", state)
                log.append(f"quarantined temporary file {rel}")
        kept = []
        for shard in state["shards"]:
            p = self.path / shard["relpath"]
            if not p.is_file() or sha256_file(p) != shard["sha256"]:
                self.quarantine(shard["relpath"], "missing or checksum mismatch", state)
                conn.execute("DELETE FROM attempts WHERE shard = ?", (shard["relpath"],))
                log.append(f"quarantined corrupt shard {shard['relpath']} (its traces will be regenerated)")
            else:
                kept.append(shard)
        listed = {s["relpath"] for s in kept}
        for kind in ("traces", "failures"):
            for p in sorted((self.path / kind).glob("part-*.jsonl")) if (self.path / kind).exists() else []:
                rel = p.relative_to(self.path).as_posix()
                if rel in listed:
                    continue
                records, errors = read_jsonl_collect(p, expected=GenerationTrace)
                if errors or not records or any(not _belongs(r, spec) for r in records):
                    self.quarantine(rel, f"unregistered shard failed validation ({errors[:1]})", state)
                    log.append(f"quarantined invalid unregistered shard {rel}")
                    continue
                entry = _register(conn, p, rel, records, kind)
                kept.append(entry)
                log.append(f"adopted unregistered shard {rel} ({len(records)} traces)")
        state["shards"] = sorted(kept, key=lambda s: s["relpath"])
        conn.commit()
        return log

    def next_shard(self, state: dict, kind: str) -> str:
        n = state.setdefault("next_shard", {}).get(kind, 0)
        existing = {s["relpath"] for s in state["shards"]}
        while f"{kind}/part-{n:05d}.jsonl" in existing or (self.path / kind / f"part-{n:05d}.jsonl").exists():
            n += 1
        state["next_shard"][kind] = n + 1
        return f"{kind}/part-{n:05d}.jsonl"


def _belongs(t: GenerationTrace, spec: dict) -> bool:
    return (t.model_id == spec["model_id"] and t.prompt_template_id == spec["template_id"]
            and t.model_revision == spec["model_revision"] and t.backend == spec["backend"])


def _register(conn: sqlite3.Connection, path: Path, rel: str, records: list[GenerationTrace], kind: str) -> dict:
    for t in records:
        attempt = conn.execute("SELECT COALESCE(MAX(attempt), -1) + 1 FROM attempts WHERE trace_id = ?",
                               (t.trace_id,)).fetchone()[0]
        conn.execute("INSERT INTO attempts VALUES (?, ?, ?, ?, ?, ?, ?)",
                     (t.trace_id, attempt, t.problem_id, t.sample_index, t.termination, t.generation_length, rel))
    return {"relpath": rel, "kind": kind, "sha256": sha256_file(path), "records": len(records),
            "bytes": path.stat().st_size}


def iter_traces(run_dir: Path, *, include_failures: bool = False) -> Iterator[GenerationTrace]:
    """Registered traces in shard order, after checksum verification."""
    store = GenerationStore(run_dir)
    state = store.load()
    for shard in state["shards"]:
        if shard["kind"] == "failures" and not include_failures:
            continue
        p = store.path / shard["relpath"]
        if sha256_file(p) != shard["sha256"]:
            raise SafetyGateError(f"{p}: checksum mismatch; resume the run to quarantine and regenerate it")
        records, errors = read_jsonl_collect(p, expected=GenerationTrace)
        if errors:  # pragma: no cover - checksum already matched
            raise SafetyGateError(f"{p}: {errors[:3]}")
        yield from records


# -- collection -----------------------------------------------------------------------------------------------------


def run_dir_for(artifact_root: Path, spec: CollectionSpec) -> Path:
    return Path(artifact_root) / spec.namespace / spec.experiment_key / "generation" / spec.run_key()


@dataclass
class CollectionResult:
    run_dir: Path
    stop_reason: str
    completed: int
    errors: int
    skipped: int
    remaining: int
    new_traces: int
    recovery_log: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {**asdict(self), "run_dir": str(self.run_dir)}


def collect(*, registry: "Registry", spec: CollectionSpec, items: Sequence[GenerationItem], backend: Any,
            tokenizer: Any, template: "PromptTemplate", artifact_root: Path, max_questions: Optional[int],
            batch_size: int, shard_size: int, max_attempts: int, budget: Budget,
            stop_criteria: Sequence[StopCriterion] = (), resume: bool = False, break_lock: bool = False,
            crash_after_batches: Optional[int] = None, log: Callable[[str], None] = lambda m: None) -> CollectionResult:
    from .prompts import render_prompt

    if backend.name != spec.backend:
        raise ConfigError(f"backend {backend.name!r} does not match the spec {spec.backend!r}")
    if spec.namespace == "scientific" and (spec.backend == "scripted_fixture" or spec.synthetic):
        raise SafetyGateError("scientific generation cannot use scripted fixtures or synthetic data")
    if spec.max_context_tokens and spec.max_prompt_tokens + spec.sampling.max_new_tokens > spec.max_context_tokens:
        raise SafetyGateError(f"max_prompt_tokens {spec.max_prompt_tokens} + max_new_tokens "
                              f"{spec.sampling.max_new_tokens} exceeds the serving context {spec.max_context_tokens}")
    if spec.namespace == "scientific":
        # M1 migration safeguard (D-158): this legacy writer records no collection assignment or attempt provenance
        # and captures no original activations, which can never be recovered afterwards (D-144). Scientific
        # generation waits for the revised Transformers capture pipeline (M3/M4). Test-namespace runs are unchanged.
        raise SafetyGateError("scientific generation through the legacy slot-based writer is disabled during the "
                              "migration (D-158): it would produce traces without collection/attempt provenance and "
                              "without simultaneous original-activation capture (D-144); see docs/ARCHITECTURE.md")
    git = git_state(repo_root_from_package())
    if spec.namespace == "scientific" and (git["commit"] is None or git["dirty"] is not False):
        raise SafetyGateError(f"scientific generation requires a clean, committed checkout (commit={git['commit']}, "
                              f"dirty={git['dirty']})")
    store = GenerationStore(run_dir_for(artifact_root, spec))
    if store.exists() and not resume:
        raise ConfigError(f"{store.path} already exists: pass --resume to continue it")
    store.path.mkdir(parents=True, exist_ok=True)
    store.acquire(break_lock=break_lock)
    try:
        if store.exists():
            state = store.load()
            if state["spec"] != spec.to_dict():  # pragma: no cover - the run key hashes the spec
                raise ConfigError("run.json spec differs from the requested spec")
        else:
            state = {"spec": spec.to_dict(), "created_at": datetime.now(timezone.utc).isoformat(),
                     "provenance_run_id": new_run_id(registry.config_digest), "code_commit": git["commit"],
                     "code_dirty": git["dirty"], "config_digest": registry.config_digest,
                     "package_version": __version__, "shards": [], "invocations": [], "next_shard": {}}
            store.save(state)
        conn = store.db()
        recovery = store.recover(conn, state, spec.to_dict())
        store.save(state)
        result = _collect_loop(store, conn, state, registry, spec, items, backend, tokenizer, template,
                               max_questions, batch_size, shard_size, max_attempts, budget, stop_criteria,
                               crash_after_batches, git, log, render_prompt)
        result.recovery_log = recovery
        conn.close()
        return result
    finally:
        store.release()


def _collect_loop(store, conn, state, registry, spec, items, backend, tokenizer, template, max_questions,
                  batch_size, shard_size, max_attempts, budget, stop_criteria, crash_after_batches, git, log,
                  render_prompt) -> CollectionResult:
    t0 = time.monotonic()
    invocation = {"started": datetime.now(timezone.utc).isoformat(), "max_questions": max_questions,
                  "budget": asdict(budget)}
    state["invocations"].append(invocation)
    pool = list(items)[: max_questions] if max_questions is not None else list(items)
    done = {tid for (tid,) in conn.execute("SELECT DISTINCT trace_id FROM attempts WHERE termination != 'error'")}
    attempts = dict(conn.execute("SELECT trace_id, COUNT(*) FROM attempts GROUP BY trace_id"))
    queue: list[tuple[GenerationItem, int, Any, str]] = []
    skipped = 0
    for item in pool:
        prompt = render_prompt(tokenizer, template, item.question)
        if len(prompt.token_ids) > spec.max_prompt_tokens:
            conn.execute("INSERT OR REPLACE INTO skipped VALUES (?, ?, ?)",
                         (item.problem_id, "prompt_over_budget", len(prompt.token_ids)))
            skipped += 1
            continue
        for k in range(spec.samples_per_question):
            seed = derive_seed(spec.base_seed, spec.experiment_key, item.problem_id, k)
            tid = compute_trace_id(item.problem_id, spec.model_revision, spec.template_id,
                                   spec.sampling.model_dump(mode="json"), seed, k)
            if tid in done or attempts.get(tid, 0) >= max_attempts:
                continue
            queue.append((item, k, prompt, tid, seed))
    conn.commit()
    provenance = {"run_id": state["provenance_run_id"], "code_commit": git["commit"], "code_dirty": git["dirty"],
                  "package_version": __version__, "config_digest": registry.config_digest,
                  "namespace": spec.namespace, "synthetic": spec.synthetic}
    versions = backend.library_versions()
    buffers: dict[str, list[GenerationTrace]] = {"traces": [], "failures": []}
    new = batches = 0
    stop_reason = "complete"

    def flush() -> None:
        for kind, buf in buffers.items():
            if not buf:
                continue
            rel = store.next_shard(state, kind)
            path = store.path / rel
            write_jsonl(path, buf)  # atomic; refuses to overwrite
            state["shards"].append(_register(conn, path, rel, buf, kind))
            conn.commit()
            store.save(state)
            buf.clear()

    def progress() -> Progress:
        row = conn.execute("SELECT COUNT(DISTINCT CASE WHEN termination != 'error' THEN trace_id END), "
                           "SUM(CASE WHEN termination = 'error' THEN 1 ELSE 0 END), "
                           "COALESCE(SUM(generated_tokens), 0) FROM attempts").fetchone()
        tokens = row[2] + sum(t.generation_length for b in buffers.values() for t in b)
        return Progress(row[0] + len(buffers["traces"]), (row[1] or 0) + len(buffers["failures"]), tokens,
                        new, time.monotonic() - t0)

    criteria = [BudgetStop(budget), *stop_criteria]
    try:
        i = 0
        while i < len(queue):
            reason = next((r for r in (c.reason(progress()) for c in criteria) if r), None)
            if reason:
                stop_reason = reason
                break
            take = batch_size
            if budget.max_traces is not None:
                take = min(take, budget.max_traces - new)
            chunk = queue[i:i + take]
            i += len(chunk)
            requests = [GenerationRequest(tid, tuple(prompt.token_ids), spec.sampling, seed, item.problem_id)
                        for item, k, prompt, tid, seed in chunk]
            results = backend.generate(requests)
            for (item, k, prompt, tid, seed), res in zip(chunk, results):
                trace = _trace(spec, item, k, prompt, tid, seed, res, backend, versions, provenance)
                buffers["failures" if trace.termination == "error" else "traces"].append(trace)
                new += 1
            batches += 1
            if sum(len(b) for b in buffers.values()) >= shard_size:
                flush()
            if crash_after_batches is not None and batches >= crash_after_batches:
                raise RuntimeError(f"simulated crash after {batches} batches (buffered traces are lost)")
        flush()
    except KeyboardInterrupt:  # pragma: no cover - interactive
        flush()
        stop_reason = "interrupted"
        raise
    finally:
        invocation.update(finished=datetime.now(timezone.utc).isoformat(), stop_reason=stop_reason, new_traces=new)
        store.save(state)
    p = progress()
    remaining = sum(1 for _item, _k, _p, tid, _s in queue
                    if not conn.execute("SELECT 1 FROM attempts WHERE trace_id = ? AND termination != 'error'",
                                        (tid,)).fetchone())
    state["status"] = "complete" if remaining == 0 else "partial"
    store.save(state)
    return CollectionResult(store.path, stop_reason, p.completed, p.errors, skipped, remaining, new)


def _trace(spec: CollectionSpec, item: GenerationItem, k: int, prompt: Any, tid: str, seed: int,
           res: GenerationResult, backend: Any, versions: dict, provenance: dict) -> GenerationTrace:
    return GenerationTrace.model_validate({
        "trace_id": tid, "problem_id": item.problem_id, "experiment_id": spec.experiment_key,
        "dataset_id": item.dataset_id, "dataset_revision": item.dataset_revision, "dataset_split": item.dataset_split,
        "duplicate_group_id": item.duplicate_group_id, "model_id": spec.model_id,
        "model_revision": spec.model_revision, "tokenizer_revision": spec.tokenizer_revision,
        "prompt_template_id": spec.template_id, "prompt_template_sha256": spec.template_sha256,
        "prompt_text": prompt.text, "prompt_token_ids": list(prompt.token_ids),
        "generated_token_ids": res.generated_token_ids, "generated_text": res.text,
        "sampling": spec.sampling.model_dump(), "effective_sampling": res.effective_sampling, "seed": seed,
        "effective_seed": res.effective_seed, "seed_scope": res.seed_scope, "sample_index": k,
        "backend": spec.backend, "precision": spec.precision, "device": getattr(backend, "device", None),
        "batch_size": res.batch_size, "max_context_tokens": spec.max_context_tokens,
        "generation_length": len(res.generated_token_ids), "termination": res.termination,
        "eos_emitted": res.eos_emitted, "stop_reason": res.stop_reason,
        "truncated": res.termination in ("max_new_tokens", "context_limit"), "runtime_seconds": res.runtime_seconds,
        "error": res.error, "library_versions": versions, "synthetic_fixture_id": item.synthetic_fixture_id,
        "provenance": {**provenance, "created_at": datetime.now(timezone.utc).isoformat()},
    })


# -- status ---------------------------------------------------------------------------------------------------------


def run_status(run_dir: Path) -> dict:
    store = GenerationStore(run_dir)
    state = store.load()
    conn = store.db()
    try:
        rows = dict(conn.execute("SELECT termination, COUNT(*) FROM attempts GROUP BY termination").fetchall())
        completed = conn.execute("SELECT COUNT(DISTINCT trace_id) FROM attempts WHERE termination != 'error'"
                                 ).fetchone()[0]
        tokens = conn.execute("SELECT COALESCE(SUM(generated_tokens), 0) FROM attempts").fetchone()[0]
        skipped = conn.execute("SELECT COUNT(*) FROM skipped").fetchone()[0]
    finally:
        conn.close()
    return {"run_dir": str(run_dir), "status": state.get("status"), "spec": state["spec"],
            "completed_traces": completed, "attempts_by_termination": rows, "generated_tokens": tokens,
            "skipped_problems": skipped, "shards": len(state["shards"]), "quarantined": state.get("quarantined", []),
            "invocations": state["invocations"], "locked": (store.path / "run.lock").exists()}


def find_runs(artifact_root: Path) -> list[Path]:
    root = Path(artifact_root)
    return sorted(p.parent for p in root.glob("*/*/generation/*/run.json")) if root.exists() else []
