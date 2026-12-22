"""``selfcorr dedup ...``: the shared master discovery pool (M2).

* ``inventory``        - candidate and protected resource inventory with admission states (local records only);
* ``run``              - run or resume global deduplication into a validated master-pool release;
* ``status``           - list runs and their stage checkpoints;
* ``release``          - load a published release (checksums + complete cross-record validation) and report its state;
* ``assign-roles``     - outcome-blind research-role assignment over a validated release (separate, versioned step);
* ``readiness``        - operation-specific readiness of the deduplication operations;
* ``evaluate-retrieval`` - MinHash retrieval comparison on controlled pairs;
* ``publish`` / ``fetch`` - HISTORICAL: slot-era per-dataset cleaned exports only (nothing new produces them).

Commands that would need unauthorized scientific resources fail closed: scientific-namespace runs need an explicit
operation and authorization; production execution, scientific publication and scientific role assignment are refused
in M2. There is no generic production bypass.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config.registry import Registry

ACTIONS = ("inventory", "run", "status", "release", "assign-roles", "readiness", "publish", "fetch",
           "evaluate-retrieval")


def register(sub, common: argparse.ArgumentParser) -> None:
    p = sub.add_parser("dedup", help="shared master discovery pool: inventory, run, release, roles, readiness")
    act = p.add_subparsers(dest="dedup_command", required=True, metavar="ACTION")
    root = argparse.ArgumentParser(add_help=False)
    root.add_argument("--data-root", help="data directory outside the repository (default: $SELFCORR_DATA_ROOT)")
    pool = argparse.ArgumentParser(add_help=False)
    pool.add_argument("--pool-config", help="master-pool configuration (default: configs/pool/master_pool.yaml)")

    act.add_parser("inventory", parents=[common, pool],
                   help="candidate/protected resource inventory and admission states (no network)")

    r = act.add_parser("run", parents=[common, root, pool], help="run (or resume) global dedup into a master-pool release")
    r.add_argument("--dedup-config", help="dedup config file (default: configs/dedup/global.yaml)")
    r.add_argument("--resume", action="store_true", help="continue an interrupted run with the same inputs")
    r.add_argument("--allow-missing-discovery", action="store_true",
                   help="proceed although some inventory sources are not prepared (recorded; blocks completeness)")
    r.add_argument("--embedding-backend", choices=("sentence-transformers", "openai", "hashing", "none"),
                   default="sentence-transformers")
    r.add_argument("--embedding-model", help="default: semantic.embedding_model in the dedup config (BAAI/bge-m3)")
    r.add_argument("--embedding-revision", help="default: the config's pinned revision when the model is the config's")
    r.add_argument("--embedding-url", help="OpenAI-compatible server base URL (openai backend)")
    r.add_argument("--embedding-batch-size", type=int, default=64)
    r.add_argument("--device", help="torch device for embeddings (default: cuda when available)")
    r.add_argument("--knn-device", help="cuda: full-matrix GPU search; default: bounded CPU search over parts")
    r.add_argument("--stop-after", choices=("collect", "exact", "minhash", "embed", "knn", "verify"),
                   help="stop cleanly after this stage; continue later with --resume (sequential GPU phases)")
    r.add_argument("--verifier", choices=("openai", "openai-equivalence-only", "none"),
                   help="relationship verifier (equivalence + leakage relevance); required once the verify stage is "
                        "reached. none = every candidate stays unresolved (infrastructure tests; blocks release)")
    r.add_argument("--verifier-url", help="OpenAI-compatible chat server base URL, e.g. http://localhost:8000")
    r.add_argument("--verifier-model", help="served model name")
    r.add_argument("--verifier-workers", type=int, default=32)
    r.add_argument("--verifier-extra-body", help='JSON merged into each request, e.g. '
                   '\'{"chat_template_kwargs": {"enable_thinking": false}}\'')
    r.add_argument("--verifier-revision", help="40-hex revision the judge server was started with (recorded in the "
                                               "verifier fingerprint)")
    r.add_argument("--model-cache", help="directory for verified model copies (default: <data root>/models)")
    r.add_argument("--operation", choices=("bounded_dedup_validation", "global_dedup_execution"),
                   help="required for scientific-namespace inputs (production execution is refused in M2)")
    r.add_argument("--authorization", action="append", default=[],
                   help="ExecutionAuthorization record (JSON) for a scientific operation; repeatable")
    r.add_argument("--evidence", action="append", default=[], help="GateEvidence record (JSON); repeatable")
    r.add_argument("--artifact-root", help="directory that holds the reports named by the evidence; "
                   "without it no evidence is verified")
    r.add_argument("--scope", help="execution scope named by the authorization")

    act.add_parser("status", parents=[common, root], help="list dedup runs and their stage checkpoints")

    rel = act.add_parser("release", parents=[common], help="validate a published master-pool release and show its state")
    rel.add_argument("path", help="release directory (<run>/release/<release id>)")

    ar = act.add_parser("assign-roles", parents=[common], help="outcome-blind research-role assignment (separate step)")
    ar.add_argument("--release", required=True, help="validated release directory")
    ar.add_argument("--roles-config", help="research-roles configuration (default: configs/pool/research_roles.yaml)")
    ar.add_argument("--lifecycle-dir", help="directory of authoritative EvaluationPartition JSON records")
    ar.add_argument("--lifecycle-index", help="lifecycle_partition_index JSON naming every authoritative partition")
    ar.add_argument("--previous", help="previous role manifest (later versions must preserve frozen assignments)")
    ar.add_argument("--out", required=True, help="directory for the manifest and its allocation report")

    rd = act.add_parser("readiness", parents=[common, pool], help="operation-specific readiness of dedup operations")
    rd.add_argument("--dedup-config", help="dedup config file (default: configs/dedup/global.yaml)")
    rd.add_argument("--release-id", help="release the publication/assignment gates are evaluated for")
    rd.add_argument("--evidence", action="append", default=[], help="GateEvidence record (JSON); repeatable")
    rd.add_argument("--artifact-root", help="directory that holds the reports named by the evidence; "
                   "without it no evidence is verified")

    act.add_parser("evaluate-retrieval", parents=[common],
                   help="MinHash candidate retrieval (datatrove vs native) on controlled math duplicate pairs")

    pub = act.add_parser("publish", parents=[common, root],
                         help="HISTORICAL: export slot-era cleaned datasets to shared storage or the Hub")
    pub.add_argument("--run", help="run id (default: latest completed slot-era run)")
    dest = pub.add_mutually_exclusive_group(required=True)
    dest.add_argument("--to-dir", help="shared directory, e.g. /workspace/shared/cleaned")
    dest.add_argument("--to-hub", metavar="REPO_ID", help="Hugging Face dataset repo (created private)")
    pub.add_argument("--datasets", help="comma-separated subset (default: all cleaned datasets)")
    pub.add_argument("--authorize-upload", action="store_true", help="required for --to-hub")
    pub.add_argument("--public", action="store_true", help="create the Hub repo public (default private)")
    pub.add_argument("--infrastructure-test", action="store_true",
                     help="allow publishing a partial/test run (goes under infrastructure-test/, never latest.json)")

    f = act.add_parser("fetch", parents=[common, root], help="HISTORICAL: retrieve one slot-era cleaned dataset")
    f.add_argument("--from", dest="source", required=True, help="shared directory or hf:<repo_id>")
    f.add_argument("--dataset", required=True, help="dataset id of a historical cleaned (slot-era) export")
    f.add_argument("--run", help="run id (default: the source's latest.json)")
    f.add_argument("--revision", help="Hub revision (hf: sources)")
    f.add_argument("--infrastructure-test", action="store_true",
                   help="fetch from infrastructure-test/ (partial runs; never for scientific use)")


def _print(obj, as_json: bool) -> None:
    print(json.dumps(obj, indent=2, default=str, ensure_ascii=False))


def _root(args) -> Path:
    from .data.store import resolve_data_root

    return resolve_data_root(getattr(args, "data_root", None), require_outside_repo=True)


def _pool(reg: Registry, args):
    from .dedup.inventory import load_pool_config

    return load_pool_config(reg, Path(args.pool_config) if getattr(args, "pool_config", None) else None)


def _records(paths, model):
    return [model.model_validate_json(Path(p).read_text(encoding="utf-8")) for p in paths]


def _inventory(reg: Registry, args) -> int:
    from .dedup.inventory import inventory_report

    _print(inventory_report(reg, _pool(reg, args)), args.json)
    return 0


def _run(reg: Registry, args) -> int:
    from .contracts.operation_readiness import ExecutionAuthorization, GateEvidence
    from .dedup.backends import make_embedder
    from .dedup.engine import DedupEngine, load_dedup_config
    from .dedup.relationships import make_relationship_verifier

    cfg, cfg_sha = load_dedup_config(Path(args.dedup_config) if args.dedup_config else None)
    model = args.embedding_model or cfg.semantic.embedding_model
    revision = args.embedding_revision or (cfg.semantic.embedding_revision if model == cfg.semantic.embedding_model else None)
    pinned = model == cfg.semantic.embedding_model and revision == cfg.semantic.embedding_revision
    files = {k: v.model_dump(exclude_none=True) for k, v in cfg.semantic.embedding_files.items()} if pinned else None
    root = _root(args)
    embedder = make_embedder(args.embedding_backend, model=model, revision=revision,
                             url=args.embedding_url, batch_size=args.embedding_batch_size, device=args.device,
                             files=files, cache_dir=Path(args.model_cache) if args.model_cache else root / "models")
    verifier = make_relationship_verifier(args.verifier, model=args.verifier_model, url=args.verifier_url,
                                          workers=args.verifier_workers, extra_body=args.verifier_extra_body,
                                          revision=args.verifier_revision)
    engine = DedupEngine(reg, root, cfg, cfg_sha, pool_cfg=_pool(reg, args), embedder=embedder, verifier=verifier,
                         verifier_choice=args.verifier, stop_after=args.stop_after, knn_device=args.knn_device,
                         operation=args.operation, execution_scope=args.scope,
                         readiness_evidence=_records(args.evidence, GateEvidence),
                         readiness_authorizations=_records(args.authorization, ExecutionAuthorization),
                         readiness_artifacts=Path(args.artifact_root) if args.artifact_root else None,
                         log=lambda m: print(m, file=sys.stderr, flush=True))
    run = engine.open_run(resume=args.resume, allow_missing_discovery=args.allow_missing_discovery)
    state = engine.run(run)
    _print({"run_id": state["run_id"], "path": str(run.path), "stages": state["stages"],
            "namespace": state["namespace"], "operation": state.get("operation"),
            "missing_discovery": state["missing_discovery"], "release": state.get("release"),
            "release_id": state.get("release_id"), "verification": state.get("verification"),
            "metrics": state.get("metrics")}, args.json)
    return 0


def _status(reg: Registry, args) -> int:
    from .dedup.engine import run_status

    _print({"runs": run_status(_root(args))}, args.json)
    return 0


def _release(reg: Registry, args) -> int:
    from .dedup.release import load_release, release_state

    bundle = load_release(Path(args.path))
    _print({**release_state(bundle), "diagnostics": bundle.diagnostics}, args.json)
    return 0


def _assign_roles(reg: Registry, args) -> int:
    from .config.loader import parse_config
    from .config.target_schema import ResearchRolesConfig, load_target_configs
    from .contracts.roles import RoleAssignmentManifest
    from .dedup.release import load_release
    from .errors import SafetyGateError
    from .roles.assignment import (allocate_roles, load_lifecycle_evidence, publish_role_manifest,
                                   request_from_config)

    bundle = load_release(Path(args.release))           # complete validation before anything else
    namespace = bundle.manifest.provenance.namespace
    if namespace == "scientific":
        raise SafetyGateError("scientific research-role assignment is not executed in M2 (allocation sizes and "
                              "evaluation design unset, D-160; no production owner identity is enrolled)")
    cfg = parse_config(Path(args.roles_config), ResearchRolesConfig) if args.roles_config else \
        load_target_configs(reg.config_dir)["research_roles"]
    request = request_from_config(cfg, namespace=namespace)   # drafts are refused here
    lifecycle = load_lifecycle_evidence(Path(args.lifecycle_dir) if args.lifecycle_dir else None,
                                        Path(args.lifecycle_index) if args.lifecycle_index else None)
    previous = RoleAssignmentManifest.model_validate_json(Path(args.previous).read_text(encoding="utf-8")) \
        if args.previous else None
    result = allocate_roles(bundle, request, lifecycle=lifecycle, provenance=bundle.manifest.provenance.model_dump(
        mode="json"), previous=previous)
    path = publish_role_manifest(result, Path(args.out), release=bundle, lifecycle=lifecycle, previous=previous)
    _print({"manifest": str(path), **{k: result.report[k] for k in (
        "manifest_id", "validation_state", "established", "requested", "achieved", "deviations",
        "unassigned_groups", "protected_groups", "pending_review_groups_excluded", "evidence_problems")}}, args.json)
    return 0


def _readiness(reg: Registry, args) -> int:
    from .contracts.operation_readiness import GateEvidence
    from .dedup.engine import load_dedup_config
    from .dedup.inventory import build_inventory, inventory_digest
    from .dedup.readiness import readiness_overview
    from .orchestration.provenance import git_state
    from .config.loader import repo_root_from_package

    pool = _pool(reg, args)
    _, cfg_sha = load_dedup_config(Path(args.dedup_config) if args.dedup_config else None)
    _print(readiness_overview(implementation_version=git_state(repo_root_from_package())["commit"],
                              config_sha256=cfg_sha, inventory_sha256=inventory_digest(build_inventory(reg, pool)),
                              release_id=args.release_id,
                              thresholds={"near_duplicate_threshold": pool.dedup.near_duplicate_threshold,
                                          "semantic_threshold": pool.dedup.semantic_threshold},
                              evidence=_records(args.evidence, GateEvidence),
                              artifact_root=Path(args.artifact_root) if args.artifact_root else None), args.json)
    return 0


def _publish(reg: Registry, args) -> int:
    from .dedup.distribute import completed_run, publish_dir, publish_hub

    root = _root(args)
    run_path = completed_run(root, args.run)
    datasets = [reg.dataset(d).id for d in args.datasets.split(",")] if args.datasets else None
    if args.to_dir:
        result = publish_dir(reg, run_path, Path(args.to_dir), datasets, infrastructure_test=args.infrastructure_test)
    else:
        result = publish_hub(reg, run_path, args.to_hub, authorize=args.authorize_upload, datasets=datasets,
                             private=not args.public, infrastructure_test=args.infrastructure_test)
    _print(result, args.json)
    return 0


def _fetch(reg: Registry, args) -> int:
    from .dedup.distribute import fetch, resolve_dataset

    ds_id = resolve_dataset(reg, args.dataset)
    _print(fetch(reg, args.source, _root(args), ds_id, run_id=args.run, revision=args.revision,
                 infrastructure_test=args.infrastructure_test), args.json)
    return 0


def _evaluate_retrieval(reg: Registry, args) -> int:
    from .dedup.engine import load_dedup_config
    from .dedup.retrieval_eval import evaluate

    _print(evaluate(load_dedup_config()[0].minhash), args.json)
    return 0


HANDLERS = {"inventory": _inventory, "run": _run, "status": _status, "release": _release,
            "assign-roles": _assign_roles, "readiness": _readiness, "publish": _publish, "fetch": _fetch,
            "evaluate-retrieval": _evaluate_retrieval}


def run(reg: Registry, args) -> int:
    return HANDLERS[args.dedup_command](reg, args)
