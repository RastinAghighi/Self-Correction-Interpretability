"""``selfcorr dedup ...``: run global deduplication, inspect runs, publish and fetch cleaned datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config.registry import Registry

ACTIONS = ("run", "status", "publish", "fetch", "evaluate-retrieval")


def register(sub, common: argparse.ArgumentParser) -> None:
    p = sub.add_parser("dedup", help="global deduplication: run, status, publish, fetch")
    act = p.add_subparsers(dest="dedup_command", required=True, metavar="ACTION")
    root = argparse.ArgumentParser(add_help=False)
    root.add_argument("--data-root", help="data directory outside the repository (default: $SELFCORR_DATA_ROOT)")

    r = act.add_parser("run", parents=[common, root], help="run (or resume) global dedup over all prepared datasets")
    r.add_argument("--dedup-config", help="dedup config file (default: configs/dedup/global.yaml)")
    r.add_argument("--resume", action="store_true", help="continue an interrupted run with the same inputs")
    r.add_argument("--allow-missing-discovery", action="store_true",
                   help="proceed although some discovery datasets are not prepared (recorded in the run)")
    r.add_argument("--embedding-backend", choices=("sentence-transformers", "openai", "hashing", "none"),
                   default="sentence-transformers")
    r.add_argument("--embedding-model", help="default: semantic.embedding_model in the dedup config (BAAI/bge-m3)")
    r.add_argument("--embedding-revision", help="default: the config's pinned revision when the model is the config's")
    r.add_argument("--embedding-url", help="OpenAI-compatible server base URL (openai backend)")
    r.add_argument("--embedding-batch-size", type=int, default=64)
    r.add_argument("--device", help="torch device for embeddings (default: cuda when available)")
    r.add_argument("--knn-device", help="torch device for the nearest-neighbour search (default: cuda when available)")
    r.add_argument("--stop-after", choices=("collect", "exact", "minhash", "embed", "knn", "judge", "resolve"),
                   help="stop cleanly after this stage; continue later with --resume (sequential GPU phases)")
    r.add_argument("--verifier", choices=("openai", "none"),
                   help="equivalence judge for borderline semantic pairs; required once the judge stage is reached "
                        "(none = conservative policy)")
    r.add_argument("--verifier-url", help="OpenAI-compatible chat server base URL, e.g. http://localhost:8000")
    r.add_argument("--verifier-model", help="served model name, e.g. Qwen/Qwen3-32B")
    r.add_argument("--verifier-workers", type=int, default=32)
    r.add_argument("--verifier-extra-body", help='JSON merged into each request, e.g. '
                   '\'{"chat_template_kwargs": {"enable_thinking": false}}\'')
    r.add_argument("--verifier-revision", help="40-hex revision the judge server was started with (required for a "
                                               "final release; recorded in the judge fingerprint)")
    r.add_argument("--model-cache", help="directory for verified model copies (default: <data root>/models)")

    act.add_parser("status", parents=[common, root], help="list dedup runs and their stage checkpoints")
    act.add_parser("evaluate-retrieval", parents=[common],
                   help="MinHash candidate retrieval (datatrove vs native) on controlled math duplicate pairs")

    pub = act.add_parser("publish", parents=[common, root], help="export cleaned datasets to shared storage or the Hub")
    pub.add_argument("--run", help="run id (default: latest complete run)")
    dest = pub.add_mutually_exclusive_group(required=True)
    dest.add_argument("--to-dir", help="shared directory, e.g. /workspace/shared/cleaned")
    dest.add_argument("--to-hub", metavar="REPO_ID", help="Hugging Face dataset repo (created private)")
    pub.add_argument("--datasets", help="comma-separated subset (default: all cleaned datasets)")
    pub.add_argument("--authorize-upload", action="store_true", help="required for --to-hub")
    pub.add_argument("--public", action="store_true", help="create the Hub repo public (default private)")
    pub.add_argument("--infrastructure-test", action="store_true",
                     help="allow publishing a partial/test run (goes under infrastructure-test/, never latest.json)")

    f = act.add_parser("fetch", parents=[common, root], help="retrieve one cleaned dataset (no dedup needed)")
    f.add_argument("--from", dest="source", required=True, help="shared directory or hf:<repo_id>")
    who = f.add_mutually_exclusive_group(required=True)
    who.add_argument("--dataset")
    who.add_argument("--slot", help="experiment slot, e.g. slot_03 (needs its dataset assignment)")
    f.add_argument("--run", help="run id (default: the source's latest.json)")
    f.add_argument("--revision", help="Hub revision (hf: sources)")
    f.add_argument("--infrastructure-test", action="store_true",
                   help="fetch from infrastructure-test/ (partial runs; never for scientific use)")


def _print(obj, as_json: bool) -> None:
    print(json.dumps(obj, indent=2, default=str, ensure_ascii=False))


def _root(args) -> Path:
    from .data.store import resolve_data_root

    return resolve_data_root(getattr(args, "data_root", None), require_outside_repo=True)


def _run(reg: Registry, args) -> int:
    from .dedup.backends import make_embedder, make_verifier
    from .dedup.engine import DedupEngine, load_dedup_config

    cfg, cfg_sha = load_dedup_config(Path(args.dedup_config) if args.dedup_config else None)
    model = args.embedding_model or cfg.semantic.embedding_model
    revision = args.embedding_revision or (cfg.semantic.embedding_revision if model == cfg.semantic.embedding_model else None)
    pinned = model == cfg.semantic.embedding_model and revision == cfg.semantic.embedding_revision
    files = {k: v.model_dump(exclude_none=True) for k, v in cfg.semantic.embedding_files.items()} if pinned else None
    root = _root(args)
    embedder = make_embedder(args.embedding_backend, model=model, revision=revision,
                             url=args.embedding_url, batch_size=args.embedding_batch_size, device=args.device,
                             files=files, cache_dir=Path(args.model_cache) if args.model_cache else root / "models")
    verifier = make_verifier(args.verifier, model=args.verifier_model, url=args.verifier_url,
                             workers=args.verifier_workers, extra_body=args.verifier_extra_body,
                             revision=args.verifier_revision)
    engine = DedupEngine(reg, root, cfg, cfg_sha, embedder=embedder, verifier=verifier,
                         verifier_choice=args.verifier, stop_after=args.stop_after, knn_device=args.knn_device,
                         log=lambda m: print(m, file=sys.stderr, flush=True))
    run = engine.open_run(resume=args.resume, allow_missing_discovery=args.allow_missing_discovery)
    state = engine.run(run)
    _print({"run_id": state["run_id"], "path": str(run.path), "stages": state["stages"],
            "namespace": state["namespace"], "missing_discovery": state["missing_discovery"],
            "release": state.get("release"), "release_id": state.get("release_id"), "judge": state.get("judge"),
            "report": state.get("report")}, args.json)
    return 0


def _status(reg: Registry, args) -> int:
    from .dedup.engine import run_status

    _print({"runs": run_status(_root(args))}, args.json)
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

    ds_id = resolve_dataset(reg, args.dataset, args.slot)
    _print(fetch(reg, args.source, _root(args), ds_id, run_id=args.run, revision=args.revision,
                 infrastructure_test=args.infrastructure_test), args.json)
    return 0


def _evaluate_retrieval(reg: Registry, args) -> int:
    from .dedup.engine import load_dedup_config
    from .dedup.retrieval_eval import evaluate

    _print(evaluate(load_dedup_config()[0].minhash), args.json)
    return 0


HANDLERS = {"run": _run, "status": _status, "publish": _publish, "fetch": _fetch,
            "evaluate-retrieval": _evaluate_retrieval}


def run(reg: Registry, args) -> int:
    return HANDLERS[args.dedup_command](reg, args)
