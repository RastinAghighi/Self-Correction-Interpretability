"""Dataset preparation: source rows -> adapter drafts -> answer checks -> eligibility -> problem records.

Two modes share one code path:

* ``sample`` - bounded validation of a live source (or fixtures): per-split row limits, byte budgets planned from
  file metadata before any data is read, optional heavy-column projection, deterministic ``head`` or seeded
  ``spread`` row selection. Records are validation artifacts (``test`` namespace), never research inputs.
* ``full``   - complete preparation from a provisioned snapshot (``SnapshotSource``), streaming one row group at a
  time, checkpointed after every shard so an interrupted run resumes (``resume=True``) without duplicating or
  losing records. Scientific provenance requires a clean committed checkout.

Neither mode assigns research splits or clears discovery data for generation: that is the Stage 3 dedup gate.
"""

from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional

from .. import __version__
from ..config.loader import repo_root_from_package
from ..contracts.dataset_manifest import DatasetManifest
from ..contracts.io import write_json_record
from ..contracts.problem import AnswerCheck, Eligibility, question_digest
from ..errors import BudgetExceededError, ConfigError, SafetyGateError, SourceRevisionError
from ..orchestration.provenance import git_state
from ..storage.ids import new_run_id
from .access import HubSource, SourceAccess
from .adapters import Adapter, Draft, ReasoningGymAdapter, SourceUnit, get_adapter
from .answers import AnswerVerifier, check_reference_answer, conflicting
from .budget import DataBudget, directory_bytes
from .eligibility import decide
from .readers import iter_csv, iter_jsonl, iter_parquet, parquet_layout, text_schema
from .standardize import source_revision_of, to_problem_record
from .store import PreparedDir, ShardWriter, WorkDB, atomic_write_json, sha256_file

if TYPE_CHECKING:  # pragma: no cover
    from ..config.registry import Registry
    from ..config.schema import DatasetConfig


GROUP_CHECKPOINT_ROWS = 10_000


@dataclass
class PrepareRequest:
    dataset: str
    mode: str = "sample"                 # sample | full
    strategy: str = "head"               # head | spread (sample) ; full always reads everything in order
    seed: int = 0
    limit_per_split: Optional[int] = 100
    splits: Optional[list[str]] = None
    resume: bool = False
    refresh: bool = False
    shard_size: int = 5000
    include_heavy_columns: bool = False  # sampling: also read reference traces / large test columns

    def run_key(self) -> str:
        if self.mode == "full":
            return "full"
        key = f"sample-{self.strategy}-n{self.limit_per_split}-s{self.seed}" + ("-heavy" if self.include_heavy_columns else "")
        if self.splits:
            key += "-" + hashlib.sha256(",".join(sorted(self.splits)).encode()).hexdigest()[:8]
        return key


@dataclass
class Stats:
    started: float = field(default_factory=time.time)
    rows_read: collections.Counter = field(default_factory=collections.Counter)
    eligibility: collections.Counter = field(default_factory=collections.Counter)
    reasons: collections.Counter = field(default_factory=collections.Counter)
    flags: collections.Counter = field(default_factory=collections.Counter)
    answer_status: collections.Counter = field(default_factory=collections.Counter)
    answer_kind: collections.Counter = field(default_factory=collections.Counter)
    sources: collections.Counter = field(default_factory=collections.Counter)
    with_topic: int = 0
    with_difficulty: int = 0
    with_solution: int = 0
    duplicates_within_dataset: int = 0
    group_sizes: list[int] = field(default_factory=list)
    schemas: dict = field(default_factory=dict)
    skipped_columns: set = field(default_factory=set)
    row_groups_skipped_for_budget: int = 0
    records: int = 0

    def to_dict(self) -> dict:
        math_present = sum(v for k, v in self.answer_status.items() if k in ("parsed", "unparseable", "timeout", "error"))
        out = {
            "records": self.records,
            "rows_read_per_split": dict(self.rows_read),
            "eligibility": dict(self.eligibility),
            "reasons": dict(self.reasons.most_common()),
            "flags": dict(self.flags.most_common()),
            "answer_status": dict(self.answer_status),
            "answer_kind": dict(self.answer_kind),
            "math_answers_present": math_present,
            "math_parse_success_rate": (round(self.answer_status["parsed"] / math_present, 4) if math_present else None),
            "missing_answers": self.answer_status["missing"],
            "with_topic": self.with_topic,
            "with_difficulty": self.with_difficulty,
            "with_reference_solution": self.with_solution,
            "duplicate_question_text_within_dataset": self.duplicates_within_dataset,
            "protected_source_quarantined": sum(v for k, v in self.reasons.items() if k.startswith("exclusion:")),
            "top_sources": dict(self.sources.most_common(25)),
            "observed_schema": self.schemas,
            "skipped_columns": sorted(self.skipped_columns),
            "row_groups_skipped_for_budget": self.row_groups_skipped_for_budget,
            "elapsed_seconds": round(time.time() - self.started, 2),
        }
        if self.group_sizes:
            gs = self.group_sizes
            out["groups"] = {"count": len(gs), "rows_min": min(gs), "rows_max": max(gs),
                             "rows_mean": round(sum(gs) / len(gs), 3), "multi_row_groups": sum(1 for g in gs if g > 1)}
        return out


# -- provenance --------------------------------------------------------------------------------------------------


def build_provenance(registry: "Registry", origin: str, mode: str, now: datetime) -> dict:
    git = git_state(repo_root_from_package())
    synthetic = origin == "fixture"
    if mode == "full" and origin == "upstream_snapshot":
        if git["commit"] is None or git["dirty"] is not False:
            raise SafetyGateError(
                "full preparation produces scientific records and requires a clean, committed checkout "
                f"(commit={git['commit']}, dirty={git['dirty']})"
            )
        namespace = "scientific"
    else:
        namespace = "test"  # fixtures and bounded validation samples are never research inputs
    return {
        "run_id": new_run_id(registry.config_digest, now),
        "code_commit": git["commit"],
        "code_dirty": git["dirty"],
        "package_version": __version__,
        "config_digest": registry.config_digest,
        "created_at": now.isoformat(),
        "namespace": namespace,
        "synthetic": synthetic,
    }


# -- row iteration ------------------------------------------------------------------------------------------------


def _hf_units(ds: "DatasetConfig", source: SourceAccess, req: PrepareRequest, budget: DataBudget) -> list[SourceUnit]:
    units: list[SourceUnit] = []
    for spec in ds.source.data_files:
        if req.splits and spec.split not in req.splits:
            continue
        files = source.match(spec.pattern)
        if not files:
            raise SourceRevisionError(
                f"{ds.id}: no file matches {spec.pattern!r} for {spec.config}/{spec.split} at revision "
                f"{source_revision_of(ds)[:12]} (layout changed or wrong source)"
            )
        if req.mode == "sample":
            files = files[: budget.max_files]
        units += [SourceUnit(spec.config, spec.split, f.path, spec.format) for f in files]
    if req.splits:
        unknown = set(req.splits) - {u.split for u in units}
        if unknown:
            raise ConfigError(f"{ds.id}: unknown split(s) {sorted(unknown)}; registered: {ds.source.splits}")
    return units


def _parquet_rows(unit: SourceUnit, source: SourceAccess, fh, adapter: Adapter, ds: "DatasetConfig",
                  req: PrepareRequest, quota: Optional[int], stats: Stats) -> Iterator[tuple[str, dict]]:
    pf, layout = parquet_layout(fh)
    stats.schemas.setdefault(f"{unit.split}:{unit.path}", layout.schema)
    meter = source.meter
    # Sampling never reads heavy reference-trace/test columns unless asked: they are recorded as present-but-unread.
    columns: Optional[list[str]] = None
    if req.mode == "sample" and not req.include_heavy_columns:
        heavy = set(adapter.heavy_columns(ds)) & set(layout.columns)
        if heavy:
            columns = [c for c in layout.columns if c not in heavy]
            stats.skipped_columns |= heavy
    groups = list(range(len(layout.row_groups)))
    per_group = quota
    if req.mode == "sample" and req.strategy == "spread" and quota:
        rng = random.Random(f"{req.seed}:{unit.path}")
        order = rng.sample(groups, len(groups))
        k = min(len(groups), max(1, min(10, quota)))
        chosen, planned = [], 0
        for gi in order:  # seeded order; skip row groups that cannot fit (recorded: a disclosed selection bias)
            need = layout.row_groups[gi].bytes_for(columns)
            if meter is not None and planned + need > meter.remaining:
                stats.row_groups_skipped_for_budget += 1
                continue
            chosen.append(gi)
            planned += need
            if len(chosen) == k:
                break
        groups = sorted(chosen)
        per_group = -(-quota // max(1, len(groups)))
    emitted = 0
    for gi in groups:
        g = layout.row_groups[gi]
        if meter is not None:
            needed = g.bytes_for(columns)
            if needed > meter.remaining:
                raise BudgetExceededError(
                    f"{ds.id}: row group {gi} of {unit.path} needs {needed} bytes even without heavy columns; "
                    f"{meter.remaining} left in the budget"
                )
        take = None if per_group is None else min(per_group, (quota - emitted) if quota else per_group)
        for item in iter_parquet(pf, layout, unit.path, row_groups=[gi], columns=columns, max_rows=take):
            yield item
            emitted += 1
        if quota is not None and emitted >= quota:
            return


def _unit_rows(unit: SourceUnit, source: Optional[SourceAccess], adapter: Adapter, ds: "DatasetConfig",
               req: PrepareRequest, quota: Optional[int], stats: Stats) -> Iterator[tuple[str, Any]]:
    if unit.fmt == "procedural":
        assert isinstance(adapter, ReasoningGymAdapter)
        for i, (locator, entry, scorer) in enumerate(adapter.generate(unit, ds)):
            if quota is not None and i >= quota:
                return
            yield locator, (entry, scorer)
        return
    assert source is not None
    # Regression (Stage 2): source files were never closed (ResourceWarnings; leaked handles and connections).
    with source.open(unit.path) as fh:
        if unit.fmt == "parquet":
            yield from _parquet_rows(unit, source, fh, adapter, ds, req, quota, stats)
            return
        reader = iter_jsonl if unit.fmt == "jsonl" else iter_csv
        first: list[dict] = []
        for locator, row in reader(fh, unit.path, max_rows=quota):
            if len(first) < 50:
                first.append(row)
                stats.schemas[f"{unit.split}:{unit.path}"] = text_schema(first)
            yield locator, row


# -- main entry ---------------------------------------------------------------------------------------------------


def prepare(registry: "Registry", req: PrepareRequest, *, source: Optional[SourceAccess], data_root: Path,
            budget: DataBudget, verifier: Optional[AnswerVerifier] = None, now: Optional[datetime] = None,
            crash_after_records: Optional[int] = None) -> DatasetManifest:
    """Prepare one dataset. ``crash_after_records`` simulates an interruption (tests of resume only)."""
    ds = registry.dataset(req.dataset)
    adapter = get_adapter(ds.adapter)
    if req.mode not in ("sample", "full") or req.strategy not in ("head", "spread"):
        raise ConfigError(f"invalid mode/strategy {req.mode}/{req.strategy}")
    if req.mode == "full" and isinstance(source, HubSource):
        raise SafetyGateError("full preparation reads a provisioned snapshot; provision it first (no live full reads)")
    procedural = ds.source.kind == "procedural"
    origin = "procedural" if procedural else source.origin  # type: ignore[union-attr]
    revision = source_revision_of(ds)
    if not procedural:
        if source is None:
            raise ConfigError(f"{ds.id}: a source is required")
        if source.origin != "fixture" and source.revision != revision:
            raise SourceRevisionError(f"{ds.id}: source is at {source.revision}, registry pins {revision}")
    revision_verified = procedural or origin == "fixture"
    if isinstance(source, HubSource):
        source.verify_revision()
        revision_verified = True
    elif origin == "upstream_snapshot":
        revision_verified = True  # SnapshotSource checked its marker; provision verified file hashes

    now = now or datetime.now(timezone.utc)
    prov_origin = "fixture" if origin == "fixture" else ("upstream_snapshot" if origin == "upstream_snapshot" else "sample")
    provenance = build_provenance(registry, prov_origin, req.mode, now)
    prepared = PreparedDir.for_run(data_root, ds.id, revision, adapter.name, adapter.version, req.run_key())
    if prepared.exists():
        if req.refresh:
            prepared.supersede()
        elif not req.resume:
            raise ConfigError(f"{prepared.path} already exists: use --resume to continue it or --refresh to supersede "
                              "it (old data is renamed, never deleted)")
    prepared.path.mkdir(parents=True, exist_ok=True)

    state = prepared.load_checkpoint() if req.resume else None
    if state and state.get("done"):
        raise ConfigError(f"{prepared.path} is already complete; use --refresh to rebuild it")
    stats = Stats()
    if state:
        _restore_stats(stats, state.get("stats", {}))
        provenance = state["provenance"]
    writer = ShardWriter(prepared, req.shard_size, state.get("shards", []) if state else [])
    work = WorkDB(prepared.work_db)
    units = adapter.units(ds, "validation" if req.mode == "sample" else "research") if procedural else \
        _hf_units(ds, source, req, budget)  # type: ignore[arg-type]
    start_unit = state["unit_index"] if state else 0
    start_row = state["row_in_unit"] if state else 0
    finalize_done = state.get("finalize_emitted", 0) if state else 0
    per_split_seen = collections.Counter(state.get("per_split", {})) if state else collections.Counter()
    emitted = {"n": 0}
    position = {"unit": start_unit, "row": start_row, "phase": state.get("phase", "rows") if state else "rows",
                "finalize": finalize_done}
    order = {"n": state.get("order", 0) if state else 0}

    def checkpoint(done: bool = False) -> None:
        work.commit()
        prepared.save_checkpoint({
            "unit_index": position["unit"], "row_in_unit": position["row"], "phase": position["phase"],
            "finalize_emitted": position["finalize"], "per_split": dict(per_split_seen), "order": order["n"],
            "shards": writer.entries, "stats": _stats_state(stats), "provenance": provenance, "done": done,
        })

    def emit(draft: Draft) -> None:
        check = draft.answer_check or check_reference_answer(draft.answer, draft.answer_kind, verifier)
        if "reference_answer_is_list" in draft.flags and check.status not in ("proof", "missing"):
            check = AnswerCheck(status="multiple_candidates", method="math_verify", raw=draft.answer,
                                detail="reference answer is a list of candidates", verifier=check.verifier)
        elif len(draft.answer_candidates) > 1 and check.status == "parsed" and conflicting(draft.answer_candidates, verifier):
            check = AnswerCheck(status="conflicting", method="math_verify", raw=draft.answer,
                                detail=f"{len(draft.answer_candidates)} distinct reference answers in the group",
                                verifier=check.verifier)
        if draft.question and not work.first_seen(question_digest(draft.question), draft.locator):
            draft.flags.append("duplicate_question_text_within_dataset")
            stats.duplicates_within_dataset += 1
        elig = decide(draft, check, ds)
        record = to_problem_record(draft, ds, registry, check=check, eligibility=elig, provenance=provenance,
                                   origin=origin, repo_id=getattr(source, "repo_id", None))
        stats.records += 1
        stats.eligibility[elig.status] += 1
        stats.reasons.update(elig.reasons)
        stats.flags.update(elig.flags)
        stats.answer_status[check.status] += 1
        stats.answer_kind[draft.answer_kind] += 1
        stats.with_topic += bool(record.topic)
        stats.with_difficulty += record.difficulty is not None
        stats.with_solution += record.reference_solution is not None
        src = record.source_metadata.get("source")
        if isinstance(src, str):
            stats.sources[src] += 1
        if writer.add(record):
            checkpoint()
        emitted["n"] += 1
        if crash_after_records is not None and emitted["n"] >= crash_after_records:
            raise RuntimeError("simulated interruption (test hook)")

    try:
        if position["phase"] == "rows":
            for ui in range(start_unit, len(units)):
                unit = units[ui]
                position["unit"], position["row"] = ui, (start_row if ui == start_unit else 0)
                quota = None
                if req.mode == "sample":
                    quota = max(0, (req.limit_per_split or 0) - per_split_seen[unit.split])
                    if quota == 0:
                        continue
                skip = position["row"]
                for n, (locator, payload) in enumerate(_unit_rows(unit, source, adapter, ds, req,
                                                                   None if quota is None else quota + skip, stats)):
                    if n < skip:
                        continue
                    stats.rows_read[str(unit.split)] += 1
                    per_split_seen[unit.split] += 1
                    # Advance BEFORE emitting: a shard flushed while emitting this row checkpoints 'next row = n+1',
                    # so a resume never re-emits a row that is already in a finished shard.
                    position["row"] = n + 1
                    if unit.fmt == "procedural":
                        entry, scorer = payload
                        drafts = [adapter.convert_entry(entry, unit, locator, ds, scorer)]  # type: ignore[attr-defined]
                    else:
                        drafts = adapter.convert(payload, unit, locator, ds)
                    for draft in drafts:
                        key = adapter.group_key(draft) if adapter.groups_rows else None
                        if adapter.groups_rows and key is not None:
                            order["n"] += 1
                            work.stage(locator, key, order["n"], dataclasses.asdict(draft))
                            if order["n"] % GROUP_CHECKPOINT_ROWS == 0:
                                checkpoint()  # staged rows are idempotent (INSERT OR IGNORE), so this is safe
                        else:
                            emit(draft)
            position["phase"], position["unit"], position["row"] = "finalize", len(units), 0
            checkpoint()
        if adapter.groups_rows:
            for gi, (_key, items) in enumerate(work.groups()):
                if gi < position["finalize"]:
                    continue
                drafts = [Draft(**item) for item in items]
                stats.group_sizes.append(len(drafts))
                position["finalize"] = gi + 1
                emit(adapter.merge_group(drafts, ds))
        writer.flush()
        checkpoint(done=True)
    finally:
        work.close()

    manifest = DatasetManifest.model_validate({
        "dataset_id": ds.id, "dataset_role": ds.role, "protected": ds.protected, "adapter": adapter.name,
        "adapter_version": adapter.version, "source_kind": ds.source.kind,
        "repo_id": getattr(source, "repo_id", None) if not procedural else None, "revision": revision,
        "data_origin": origin, "mode": req.mode, "strategy": "all" if req.mode == "full" else req.strategy,
        "seed": req.seed, "limit_per_split": req.limit_per_split if req.mode == "sample" else None,
        "status": "complete",
        "research_clearance": "protected_eval_only" if ds.protected else "not_cleared_pending_dedup",
        "revision_verified": revision_verified, "created_at": now.isoformat(), "shards": writer.entries,
        "counts": dict(stats.eligibility), "splits": {k: v for k, v in stats.rows_read.items()},
        "stats": stats.to_dict(),
        "downloaded_bytes": getattr(getattr(source, "meter", None), "consumed", 0) or 0,
        "requests": getattr(getattr(source, "meter", None), "requests", 0) or 0,
        "skipped_columns": sorted(stats.skipped_columns),
        "dataset_config_sha256": registry.file_digests.get(f"datasets/{ds.id}.yaml"),
        "provenance": provenance,
        "notes": _notes(ds, req, origin),
    })
    write_json_record(prepared.manifest, manifest, overwrite=req.resume)
    write_reports(prepared, manifest, ds)
    return manifest


def _stats_state(stats: Stats) -> dict:
    return {"rows_read": dict(stats.rows_read), "eligibility": dict(stats.eligibility), "reasons": dict(stats.reasons),
            "flags": dict(stats.flags), "answer_status": dict(stats.answer_status),
            "answer_kind": dict(stats.answer_kind), "sources": dict(stats.sources), "with_topic": stats.with_topic,
            "with_difficulty": stats.with_difficulty, "with_solution": stats.with_solution,
            "duplicates": stats.duplicates_within_dataset, "records": stats.records,
            "group_sizes": stats.group_sizes, "skipped_columns": sorted(stats.skipped_columns),
            "schemas": stats.schemas}


def _restore_stats(stats: Stats, s: dict) -> None:
    for name in ("rows_read", "eligibility", "reasons", "flags", "answer_status", "answer_kind", "sources"):
        getattr(stats, name).update(s.get(name, {}))
    stats.with_topic, stats.with_difficulty = s.get("with_topic", 0), s.get("with_difficulty", 0)
    stats.with_solution, stats.duplicates_within_dataset = s.get("with_solution", 0), s.get("duplicates", 0)
    stats.records, stats.group_sizes = s.get("records", 0), list(s.get("group_sizes", []))
    stats.skipped_columns, stats.schemas = set(s.get("skipped_columns", [])), dict(s.get("schemas", {}))


def _notes(ds: "DatasetConfig", req: PrepareRequest, origin: str) -> list[str]:
    notes = []
    if req.mode == "sample":
        notes.append("SAMPLE statistics only: they do not describe the full dataset.")
    if origin == "fixture":
        notes.append("FIXTURE data: synthetic test rows, not upstream data.")
    if not ds.protected:
        notes.append("Not cleared for research generation until the Stage 3 global deduplication gate passes.")
    else:
        notes.append("Protected evaluation data: never discovery or training input.")
    return notes


# -- reports ------------------------------------------------------------------------------------------------------


def write_reports(prepared: PreparedDir, manifest: DatasetManifest, ds: "DatasetConfig") -> None:
    s = manifest.stats
    report = {
        "dataset_id": ds.id, "role": ds.role, "pinned_revision": manifest.revision, "repo_id": manifest.repo_id,
        "data_origin": manifest.data_origin, "mode": manifest.mode, "strategy": manifest.strategy,
        "splits_inspected": manifest.splits, "real_records": 0 if manifest.data_origin == "fixture" else s.get("records"),
        "fixture_records": s.get("records") if manifest.data_origin == "fixture" else 0,
        "eligibility": manifest.counts, "stats": s, "downloaded_bytes": manifest.downloaded_bytes,
        "requests": manifest.requests, "cache_bytes": directory_bytes(prepared.path),
        "license": ds.license.model_dump(mode="json"), "access_gated": getattr(ds.source, "gated", False),
        "research_clearance": manifest.research_clearance, "notes": manifest.notes,
        "known_issues": ds.known_issues, "unresolved": ds.unresolved,
    }
    atomic_write_json(prepared.path / "report.json", report)
    lines = [
        f"# Validation report: {ds.id} ({manifest.mode}, {manifest.data_origin})", "",
        f"- role: {ds.role}; revision `{manifest.revision}`; adapter `{manifest.adapter}` v{manifest.adapter_version}",
        f"- splits read: {manifest.splits}",
        f"- records: {s.get('records')} ({'fixture' if manifest.data_origin == 'fixture' else 'real'}); "
        f"eligibility {manifest.counts}",
        f"- answer status: {s.get('answer_status')}; Math-Verify parse rate {s.get('math_parse_success_rate')}",
        f"- reasons: {s.get('reasons')}",
        f"- protected-source quarantined: {s.get('protected_source_quarantined')}; within-dataset duplicate texts: "
        f"{s.get('duplicate_question_text_within_dataset')}",
        f"- downloaded {manifest.downloaded_bytes} bytes in {manifest.requests} requests; cache {report['cache_bytes']} bytes",
        f"- skipped columns (budget): {manifest.skipped_columns or 'none'}",
        f"- clearance: {manifest.research_clearance}", "",
        *[f"> {n}" for n in manifest.notes],
    ]
    (prepared.path / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
