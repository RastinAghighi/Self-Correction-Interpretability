"""``selfcorr dataset ...`` commands (registered into the main CLI).

Access paths are explicit: ``--online`` (bounded live Hub reads), ``--fixture DIR`` (offline test files), a
provisioned snapshot (``prepare``), or local generation (procedural datasets). Nothing falls back to another path.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Optional

from .config.registry import Registry
from .contracts.checks import check_problem_against_registry
from .contracts.dataset_manifest import DatasetManifest
from .contracts.io import read_json_record, read_jsonl
from .contracts.problem import ProblemRecord
from .errors import ConfigError, SchemaError
from .data.budget import DataBudget, MiB, parse_size

ACTIONS = ("list", "inspect", "sample", "validate", "prepare", "prepare-all", "provision", "status", "report", "parity")


def register(sub, common: argparse.ArgumentParser) -> None:
    p = sub.add_parser("dataset", help="dataset integration: inspect, sample, validate, prepare, provision, status")
    act = p.add_subparsers(dest="dataset_command", required=True, metavar="ACTION")

    root = argparse.ArgumentParser(add_help=False)
    root.add_argument("--data-root", help="data directory outside the repository (default: $SELFCORR_DATA_ROOT)")
    budget = argparse.ArgumentParser(add_help=False)
    budget.add_argument("--max-bytes", default="64MB", help="network byte budget for this command (default 64MB)")
    budget.add_argument("--max-files", type=int, default=8, help="max source files opened per split (sampling)")
    budget.add_argument("--max-retries", type=int, default=2, help="retries per request for transient errors")
    budget.add_argument("--timeout", type=float, default=60.0, help="per-request timeout in seconds")

    act.add_parser("list", parents=[common, root], help="registered datasets, adapters and local cache state")

    p_insp = act.add_parser("inspect", parents=[common, budget], help="registry entry; --online adds live schema")
    p_insp.add_argument("dataset")
    p_insp.add_argument("--online", action="store_true", help="verify the pinned revision and read file footers")

    p_samp = act.add_parser("sample", parents=[common, root, budget], help="bounded retrieval + standardization")
    p_samp.add_argument("dataset")
    src = p_samp.add_mutually_exclusive_group()
    src.add_argument("--online", action="store_true", help="read real rows from the Hub (explicitly authorized)")
    src.add_argument("--fixture", help="read local fixture files instead (offline tests); records marked synthetic")
    p_samp.add_argument("--limit", type=int, default=100, help="rows per split (default 100)")
    p_samp.add_argument("--strategy", choices=("head", "spread"), default="head",
                        help="head = first rows; spread = seeded row groups across files (Parquet only)")
    p_samp.add_argument("--seed", type=int, default=0)
    p_samp.add_argument("--splits", help="comma-separated subset of registered splits")
    p_samp.add_argument("--answer-timeout", type=float, default=5.0, help="seconds per Math-Verify call")
    p_samp.add_argument("--include-heavy-columns", action="store_true",
                        help="also read reference-trace / large test columns (much larger downloads)")
    mode = p_samp.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--refresh", action="store_true", help="supersede an existing sample (renamed, not deleted)")

    p_val = act.add_parser("validate", parents=[common, root], help="re-verify prepared records and checksums")
    p_val.add_argument("dataset")

    p_prep = act.add_parser("prepare", parents=[common, root], help="full preparation from a provisioned snapshot")
    p_prep.add_argument("dataset")
    p_prep.add_argument("--dry-run", action="store_true", help="show what would be processed; write nothing")
    p_prep.add_argument("--fixture", help="prepare from local fixture files (offline tests only)")
    p_prep.add_argument("--shard-size", type=int, default=5000)
    p_prep.add_argument("--answer-timeout", type=float, default=5.0)
    pm = p_prep.add_mutually_exclusive_group()
    pm.add_argument("--resume", action="store_true", help="continue an interrupted preparation")
    pm.add_argument("--refresh", action="store_true", help="supersede an existing preparation (renamed, not deleted)")

    p_all = act.add_parser("prepare-all", parents=[common, root, budget],
                           help="provision (if authorized) and fully prepare every dedup-scope dataset; resumable")
    p_all.add_argument("--fixtures", help="directory with one fixture sub-directory per dataset (offline tests only)")
    p_all.add_argument("--authorize-download", action="store_true", help="download snapshots that are missing")
    p_all.add_argument("--max-total-download-gb", type=float, help="byte budget across all downloads")
    p_all.add_argument("--only", help="comma-separated subset of dataset ids")
    p_all.add_argument("--shard-size", type=int, default=5000)
    p_all.add_argument("--answer-timeout", type=float, default=5.0)

    p_prov = act.add_parser("provision", parents=[common, root, budget], help="plan or perform a full download")
    p_prov.add_argument("dataset")
    p_prov.add_argument("--plan", action="store_true", help="list files and total bytes only (default)")
    p_prov.add_argument("--authorize-download", action="store_true", help="explicitly authorize the full download")
    p_prov.add_argument("--max-download-gb", type=float, help="byte budget for the download; must cover the plan")

    p_stat = act.add_parser("status", parents=[common, root], help="cache, snapshot and preparation status")
    p_stat.add_argument("dataset", nargs="?")

    p_rep = act.add_parser("report", parents=[common, root], help="dataset integration matrix from prepared data")
    p_rep.add_argument("--out", help="also write the markdown matrix to this file")

    p_par = act.add_parser("parity", parents=[common, budget], help="compare a source with its official reference copy")
    p_par.add_argument("dataset")
    p_par.add_argument("--online", action="store_true", required=True)


# -- helpers ------------------------------------------------------------------------------------------------------


def _print(obj: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(obj, indent=2, default=str, ensure_ascii=False))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            print(f"{k:24} {json.dumps(v, default=str, ensure_ascii=False) if isinstance(v, (dict, list)) else v}")
    else:
        print(obj)


def _budget(args) -> DataBudget:
    return DataBudget(max_download_bytes=parse_size(getattr(args, "max_bytes", "64MB")) or 64 * MiB,
                      max_files=getattr(args, "max_files", 8), max_retries=getattr(args, "max_retries", 2),
                      request_timeout_s=getattr(args, "timeout", 60.0))


def _root(args) -> Path:
    from .data.store import resolve_data_root

    return resolve_data_root(getattr(args, "data_root", None), require_outside_repo=True)


def _hub_source(ds, budget: DataBudget):
    from .data.access import HubSource

    return HubSource(ds.source.repo_id, ds.source.revision, budget)


def _verifier(ds, timeout: float):
    """Math-Verify worker only when the dataset has math answers (procedural/code datasets don't need it)."""
    if ds.field_map.answer_kind in ("task_scorer", "unit_tests") and not ds.field_map.answer_kind_rules:
        return None
    from .data.answers import AnswerVerifier

    return AnswerVerifier(timeout_s=timeout)


def _summary(m: DatasetManifest) -> dict:
    s = m.stats
    return {"dataset": m.dataset_id, "origin": m.data_origin, "mode": m.mode, "status": m.status,
            "records": s.get("records"), "eligibility": m.counts, "answer_status": s.get("answer_status"),
            "math_parse_success_rate": s.get("math_parse_success_rate"), "reasons": s.get("reasons"),
            "downloaded_bytes": m.downloaded_bytes, "requests": m.requests, "skipped_columns": m.skipped_columns,
            "research_clearance": m.research_clearance, "elapsed_seconds": s.get("elapsed_seconds")}


# -- actions ------------------------------------------------------------------------------------------------------


def _list(reg: Registry, args) -> int:
    from .data.adapters import ADAPTERS
    from .data.store import list_prepared, resolve_data_root

    root = None
    try:
        root = resolve_data_root(args.data_root)
    except ConfigError:
        pass
    rows = []
    for ds in reg.datasets.values():
        prepared = list_prepared(root, ds.id) if root else []
        rows.append({"id": ds.id, "role": ds.role, "adapter": ds.adapter,
                     "adapter_implemented": ADAPTERS[ds.adapter].implemented, "gated": getattr(ds.source, "gated", False),
                     "noncommercial": ds.license.noncommercial, "prepared_runs": [p.path.name for p in prepared]})
    if args.json:
        _print(rows, True)
        return 0
    print(f"{'id':24} {'role':17} {'adapter':28} {'gated':5} {'NC':3} prepared")
    for r in rows:
        print(f"{r['id']:24} {r['role']:17} {r['adapter']:28} {str(r['gated'])[0]:5} {str(r['noncommercial'])[0]:3} "
              f"{', '.join(r['prepared_runs']) or '-'}")
    if root is None:
        print("(set --data-root or SELFCORR_DATA_ROOT to see local preparation state)")
    return 0


def _inspect(reg: Registry, args) -> int:
    ds = reg.dataset(args.dataset)
    info: dict[str, Any] = {"id": ds.id, "role": ds.role, "protected": ds.protected, "adapter": ds.adapter,
                            "source": ds.source.model_dump(mode="json"), "fields": ds.field_map.model_dump(mode="json"),
                            "license": ds.license.model_dump(mode="json"), "exclusions": [r.id for r in ds.exclusions]}
    if args.online:
        if ds.source.kind != "huggingface":
            raise ConfigError(f"{ds.id} is procedural: nothing to inspect online")
        from .data.readers import parquet_layout

        src = _hub_source(ds, _budget(args))
        info["revision_check"] = src.verify_revision()
        live: dict[str, Any] = {}
        for spec in ds.source.data_files:
            files = src.match(spec.pattern)
            entry: dict[str, Any] = {"files": len(files), "bytes": sum(f.size or 0 for f in files),
                                     "first": files[0].path if files else None}
            if files and spec.format == "parquet":
                try:
                    with src.open(files[0].path) as fh:
                        _, layout = parquet_layout(fh)
                    entry.update(rows_in_first_file=layout.num_rows, row_groups=len(layout.row_groups),
                                 schema=layout.schema,
                                 first_row_group_bytes=layout.row_groups[0].column_bytes if layout.row_groups else {})
                except Exception as exc:  # noqa: BLE001 - reported, e.g. gated access
                    entry["schema_error"] = f"{type(exc).__name__}: {exc}"[:300]
            live[f"{spec.config}/{spec.split}"] = entry
        info["live"] = live
        info["downloaded_bytes"] = src.meter.consumed
    _print(info, args.json)
    return 0


def _sample(reg: Registry, args) -> int:
    from .data.access import FixtureSource
    from .data.pipeline import PrepareRequest, prepare

    ds = reg.dataset(args.dataset)
    root = _root(args)  # safety/config checks first: never let a missing dependency mask them
    budget = _budget(args)
    if ds.source.kind == "procedural":
        source = None
        if args.online or args.fixture:
            raise ConfigError(f"{ds.id} is generated locally; do not pass --online/--fixture")
    elif args.fixture:
        source = FixtureSource(Path(args.fixture))
    elif args.online:
        source = _hub_source(ds, budget)
    else:
        raise ConfigError("choose the data source explicitly: --online (real Hub rows) or --fixture DIR (tests)")
    req = PrepareRequest(dataset=ds.id, mode="sample", strategy=args.strategy, seed=args.seed,
                         limit_per_split=args.limit, splits=args.splits.split(",") if args.splits else None,
                         resume=args.resume, refresh=args.refresh, include_heavy_columns=args.include_heavy_columns)
    verifier = _verifier(ds, args.answer_timeout)
    try:
        manifest = prepare(reg, req, source=source, data_root=root, budget=budget, verifier=verifier)
    finally:
        if verifier is not None:
            verifier.close()
    _print(_summary(manifest), args.json)
    return 0


def validate_prepared(reg: Registry, prepared) -> dict:
    from .data.store import verify_shards

    result: dict[str, Any] = {"path": str(prepared.path), "problems": []}
    try:
        manifest = read_json_record(prepared.manifest, expected=DatasetManifest)
    except (SchemaError, OSError) as exc:
        result["problems"].append(f"manifest: {exc}")
        return result
    result["problems"] += verify_shards(prepared, [s.model_dump() for s in manifest.shards])
    counts: dict[str, int] = {}
    n = 0
    for shard in manifest.shards:
        path = prepared.path / shard.relpath
        if not path.is_file():
            continue
        try:
            shard_records = read_jsonl(path, expected=ProblemRecord)
        except SchemaError as exc:  # report, never crash: validation is exactly for finding bad caches
            result["problems"].append(f"invalid record: {exc}")
            continue
        for rec in shard_records:
            n += 1
            try:
                check_problem_against_registry(rec, reg)  # re-derive protection; cached data is not trusted
            except SchemaError as exc:
                result["problems"].append(str(exc))
            if rec.protected_evaluation and rec.generation_clearance != "protected_eval":
                result["problems"].append(f"{rec.problem_id}: protected record with clearance {rec.generation_clearance}")
            if not rec.protected_evaluation and rec.generation_clearance == "cleared":
                result["problems"].append(f"{rec.problem_id}: cleared before the dedup gate")
            status = rec.eligibility.status if rec.eligibility else "unknown"
            counts[status] = counts.get(status, 0) + 1
    if counts != manifest.counts:
        result["problems"].append(f"eligibility counts {counts} != manifest {manifest.counts}")
    result.update(records=n, counts=counts, origin=manifest.data_origin, mode=manifest.mode)
    return result


def _validate(reg: Registry, args) -> int:
    from .data.store import list_prepared

    ds = reg.dataset(args.dataset)
    runs = [p for p in list_prepared(_root(args), ds.id) if p.manifest.is_file()]
    if not runs:
        raise ConfigError(f"no prepared data for {ds.id} under the data root (run `selfcorr dataset sample` first)")
    results = [validate_prepared(reg, p) for p in runs]
    ok = all(not r["problems"] for r in results)
    _print({"dataset": ds.id, "valid": ok, "runs": results}, args.json)
    return 0 if ok else 2


def _prepare(reg: Registry, args) -> int:
    from .data.access import FixtureSource, SnapshotSource
    from .data.pipeline import PrepareRequest, prepare
    from .data.provision import load_marker, snapshot_dir, snapshot_problems
    from .data.store import PreparedDir, status_of

    ds = reg.dataset(args.dataset)
    root = _root(args)
    if ds.source.kind == "procedural":
        raise ConfigError(f"{ds.id}: full preparation needs the research generator distribution (OPEN, D-045)")
    snap = snapshot_dir(root, ds)
    req = PrepareRequest(dataset=ds.id, mode="full", strategy="head", limit_per_split=None, resume=args.resume,
                         refresh=args.refresh, shard_size=args.shard_size)
    from .data.adapters import get_adapter

    adapter = get_adapter(ds.adapter)
    out = PreparedDir.for_run(root, ds.id, ds.source.revision, adapter.name, adapter.version, req.run_key())
    if args.dry_run:
        plan = {"dataset": ds.id, "snapshot_dir": str(snap), "snapshot_provisioned": load_marker(snap) is not None,
                "fixture": args.fixture, "output_dir": str(out.path), "existing_output": status_of(out),
                "action": "resume" if args.resume else ("refresh" if args.refresh else "new")}
        _print(plan, args.json)
        return 0
    if args.fixture:
        source = FixtureSource(Path(args.fixture))
    else:
        if load_marker(snap) is None:
            raise ConfigError(f"{ds.id} is not provisioned at {snap}; run `selfcorr dataset provision {ds.id} "
                              "--plan` and then authorize the download")
        if problems := snapshot_problems(snap):
            raise SchemaError(f"{ds.id}: the snapshot is no longer what was provisioned: {problems[:3]}")
        source = SnapshotSource(snap, ds.source.repo_id, ds.source.revision)
    verifier = _verifier(ds, args.answer_timeout)
    try:
        manifest = prepare(reg, req, source=source, data_root=root, budget=DataBudget(), verifier=verifier)
    finally:
        if verifier is not None:
            verifier.close()
    _print(_summary(manifest), args.json)
    return 0


def _prepare_all(reg: Registry, args) -> int:
    """One command for every dataset global dedup needs. Complete preparations are skipped, interrupted ones resume.
    Exit 0 when every protected evaluation dataset is ready; blocked discovery datasets are reported, not fatal."""
    from .data.access import FixtureSource, SnapshotSource
    from .data.adapters import get_adapter
    from .data.pipeline import PrepareRequest, prepare
    from .data.provision import execute_provision, load_marker, plan_provision, snapshot_dir, snapshot_problems
    from .data.store import PreparedDir
    from .dedup.engine import scope_datasets
    from .dedup.inventory import load_pool_config
    from .errors import SelfCorrError

    root = _root(args)
    # M2: the dedup scope is the master-pool inventory (every listed, non-excluded registered source) plus every
    # protected evaluation dataset; preparation never admits a source.
    discovery, protected = scope_datasets(reg, load_pool_config(reg))
    wanted = protected + discovery
    if args.only:
        only = [reg.dataset(x).id for x in args.only.split(",")]
        wanted = [d for d in wanted if d in only]
    remaining = int(args.max_total_download_gb * 1024 ** 3) if args.max_total_download_gb else None
    results: dict[str, dict] = {}
    for ds_id in wanted:
        ds = reg.datasets[ds_id]
        try:
            if ds.source.kind == "procedural":
                results[ds_id] = {"status": "blocked", "reason": "procedural generator distribution OPEN (D-045)"}
                continue
            adapter = get_adapter(ds.adapter)
            out = PreparedDir.for_run(root, ds.id, ds.source.revision, adapter.name, adapter.version, "full")
            if out.manifest.is_file() and json.loads(out.manifest.read_text(encoding="utf-8")).get("status") == "complete":
                results[ds_id] = {"status": "already_prepared", "path": str(out.path)}
                continue
            if args.fixtures:
                fx = Path(args.fixtures) / ds_id
                if not fx.is_dir():
                    results[ds_id] = {"status": "blocked", "reason": f"no fixture directory {fx}"}
                    continue
                source = FixtureSource(fx)
            else:
                snap = snapshot_dir(root, ds)
                if load_marker(snap) is None:
                    if not args.authorize_download:
                        results[ds_id] = {"status": "not_provisioned", "reason": "rerun with --authorize-download "
                                          "--max-total-download-gb N"}
                        continue
                    budget = _budget(args)
                    src = _hub_source(ds, budget)
                    src.verify_revision()
                    plan = plan_provision(ds, src, root)
                    execute_provision(plan, authorize=True, max_download_bytes=remaining, budget=budget)
                    if remaining is not None:
                        remaining -= plan.total_bytes
                elif problems := snapshot_problems(snap):
                    raise SchemaError(f"the snapshot is no longer what was provisioned: {problems[:3]}")
                source = SnapshotSource(snap, ds.source.repo_id, ds.source.revision)
            req = PrepareRequest(dataset=ds.id, mode="full", strategy="head", limit_per_split=None,
                                 resume=out.exists(), shard_size=args.shard_size)
            verifier = _verifier(ds, args.answer_timeout)
            try:
                manifest = prepare(reg, req, source=source, data_root=root, budget=DataBudget(), verifier=verifier)
            finally:
                if verifier is not None:
                    verifier.close()
            results[ds_id] = {"status": "prepared", "records": sum(manifest.counts.values()), "counts": manifest.counts}
        except SelfCorrError as exc:
            gated = getattr(ds.source, "gated", False)
            results[ds_id] = {"status": "blocked" if gated else "failed", "error": str(exc)[:500]}
    ready = {"already_prepared", "prepared"}
    protected_missing = [d for d in protected if d in results and results[d]["status"] not in ready]
    failed = [d for d, r in results.items() if r["status"] == "failed"]
    _print({"data_root": str(root), "datasets": results, "protected_missing": protected_missing, "failed": failed},
           args.json)
    return 0 if not protected_missing and not failed else 4


def _provision(reg: Registry, args) -> int:
    from .data.provision import execute_provision, plan_provision

    ds = reg.dataset(args.dataset)
    root = _root(args)
    budget = _budget(args)
    src = _hub_source(ds, budget)
    src.verify_revision()
    plan = plan_provision(ds, src, root)
    if not args.authorize_download:
        _print({"plan": plan.to_dict(), "note": "plan only; nothing downloaded (add --authorize-download "
                                                  "--max-download-gb N to download)"}, args.json)
        return 0
    max_bytes = int(args.max_download_gb * 1024 ** 3) if args.max_download_gb else None
    _print(execute_provision(plan, authorize=True, max_download_bytes=max_bytes, budget=budget), args.json)
    return 0


def _status(reg: Registry, args) -> int:
    from .data.budget import directory_bytes
    from .data.provision import load_marker, snapshot_dir
    from .data.store import list_prepared, status_of

    root = _root(args)
    targets = [reg.dataset(args.dataset)] if args.dataset else list(reg.datasets.values())
    out = {"data_root": str(root), "total_bytes": directory_bytes(root), "datasets": {}}
    for ds in targets:
        entry: dict[str, Any] = {"prepared": [status_of(p) for p in list_prepared(root, ds.id)]}
        if ds.source.kind == "huggingface":
            snap = snapshot_dir(root, ds)
            entry["snapshot"] = {"path": str(snap), "provisioned": load_marker(snap) is not None,
                                 "bytes": directory_bytes(snap)}
        if args.dataset or entry["prepared"] or entry.get("snapshot", {}).get("bytes"):
            out["datasets"][ds.id] = entry
    _print(out, args.json)
    return 0


def build_matrix(reg: Registry, root: Path) -> tuple[list[dict], str]:
    from .data.store import list_prepared

    rows = []
    for ds in reg.datasets.values():
        manifests = []
        for p in list_prepared(root, ds.id):
            if p.manifest.is_file():
                manifests.append(read_json_record(p.manifest, expected=DatasetManifest))
        real = [m for m in manifests if m.data_origin in ("upstream", "upstream_snapshot", "procedural")]
        fixture = [m for m in manifests if m.data_origin == "fixture"]
        best = max(real, key=lambda m: m.stats.get("records", 0), default=None)
        rows.append({
            "dataset": ds.id, "role": ds.role, "adapter": ds.adapter,
            "upstream_sample_records": best.stats.get("records") if best else 0,
            "upstream_eligibility": best.counts if best else {},
            "math_parse_rate": best.stats.get("math_parse_success_rate") if best else None,
            "fixture_runs": len(fixture), "full_runs": sum(1 for m in real if m.mode == "full"),
            "status": "PASS" if best and best.stats.get("records") else "NOT RUN / BLOCKED",
        })
    md = ["| dataset | role | upstream sample records | eligibility | Math-Verify parse rate | full runs | status |",
          "|---|---|---:|---|---:|---:|---|"]
    for r in rows:
        md.append(f"| {r['dataset']} | {r['role']} | {r['upstream_sample_records']} | {r['upstream_eligibility']} | "
                  f"{r['math_parse_rate']} | {r['full_runs']} | {r['status']} |")
    return rows, "\n".join(md) + "\n"


def _report(reg: Registry, args) -> int:
    from .data.store import atomic_write_json

    root = _root(args)
    rows, md = build_matrix(reg, root)
    atomic_write_json(root / "reports" / "integration_matrix.json", rows)
    (root / "reports" / "integration_matrix.md").write_text(md, encoding="utf-8")
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
    _print(rows if args.json else md, args.json)
    return 0


def _parity(reg: Registry, args) -> int:
    """Compare the registered HF port with an official reference copy (e.g. EvalPlus's HumanEval+ release)."""
    from .data.access import fetch_url_bytes
    from .data.readers import iter_parquet, parquet_layout

    ds = reg.dataset(args.dataset)
    ref = ds.parity_reference
    if ref is None:
        raise ConfigError(f"{ds.id} has no parity_reference")
    budget = _budget(args)
    src = _hub_source(ds, budget)
    src.verify_revision()
    port: dict[str, dict] = {}
    cols = [ref.key_field, *ref.compare_fields]
    for spec in ds.source.data_files:
        for f in src.match(spec.pattern):
            with src.open(f.path) as fh:
                pf, layout = parquet_layout(fh)
                for _, row in iter_parquet(pf, layout, f.path, row_groups=range(len(layout.row_groups)), columns=cols):
                    port[str(row[ref.key_field])] = row
    raw = fetch_url_bytes(ref.url, src.meter, budget)
    digest = hashlib.sha256(raw).hexdigest()
    official = {}
    with gzip.open(io.BytesIO(raw), "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                official[str(row[ref.key_field])] = row
    mismatches = {field: sorted(k for k in set(port) & set(official) if port[k].get(field) != official[k].get(field))
                  for field in ref.compare_fields}
    result = {"dataset": ds.id, "reference_url": ref.url, "reference_sha256": digest,
              "pinned_sha256": ref.sha256, "pinned_sha256_matches": (ref.sha256 == digest) if ref.sha256 else None,
              "port_items": len(port), "official_items": len(official),
              "only_in_port": sorted(set(port) - set(official)), "only_in_official": sorted(set(official) - set(port)),
              "mismatch_counts": {k: len(v) for k, v in mismatches.items()},
              "mismatches": {k: v[:20] for k, v in mismatches.items() if v},
              "downloaded_bytes": src.meter.consumed}
    _print(result, args.json)
    return 0


HANDLERS = {"list": _list, "inspect": _inspect, "sample": _sample, "validate": _validate, "prepare": _prepare,
            "prepare-all": _prepare_all, "provision": _provision, "status": _status, "report": _report, "parity": _parity}


def run(reg: Registry, args) -> int:
    return HANDLERS[args.dataset_command](reg, args)
