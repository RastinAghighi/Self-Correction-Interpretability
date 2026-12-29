"""``selfcorr dedup v0 STEP``: every step is one process and shares nothing with the others but files.

Offline for genuine evidence: ``inventory``, ``plan``, ``design``. Everything else needs a permission that cannot be given yet and stops with exit code 3; it runs on synthetic
inventories with test-only components. No step reads a credential or opens a connection. Exit codes: 0 done, 2 wrong input, 3 refused, 6 stopped on request."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from ...errors import ConfigError, SafetyGateError

STOPPED = 6
REMNANTS = {".lock", "state.sqlite", "state.sqlite-wal", "state.sqlite-shm"}       # of a creation that was interrupted before the state had an identity
RUN_STEPS = ("records", "embed", "search", "recover", "lexical", "pairs", "requests", "prepare", "retire", "submit", "reconcile", "inspect", "import", "resolve", "group", "blockers", "release", "status", "verify")
VERIFYING = ("requests", "prepare", "retire", "submit", "reconcile", "inspect", "import", "resolve")


def register(act: Any, common: argparse.ArgumentParser) -> None:
    p = act.add_parser("v0", help="deduplication of Version 0 at scale: inventory, retrieval, Batch verification, conservative exclusion, release")
    sub = p.add_subparsers(dest="v0_step", required=True, metavar="STEP")

    def step(name: str, text: str) -> argparse.ArgumentParser:
        return sub.add_parser(name, parents=[common], help=text)

    s = step("inventory", "derive the active inventory from the accepted evidence; offline")
    s.add_argument("--scope", help="default: configs/dedup/v0_scope.yaml")
    s.add_argument("--characterization", required=True, help="directory of the accepted characterization; read only")
    s.add_argument("--screening", required=True, help="directory with the exclusion manifests of GD-P3; read only")
    s.add_argument("--data-root", required=True, help="where the files were acquired; read only")
    s.add_argument("--acquisition-inventory", help="a synthetic acquisition inventory (YAML) for synthetic files")
    s.add_argument("--out", required=True, help="new directory outside the repository; private")
    s.add_argument("--expect", metavar="SHA256", help="identity of the approved inventory")
    for name, text in (("plan", "sizes, permissions, open decisions and planning costs; offline"), ("design", "sampling design of the retrieval qualification; offline, runs nothing")):
        s = step(name, text)
        s.add_argument("--inventory", required=True)
        s.add_argument("--config")
        s.add_argument("--permissions")
        s.add_argument("--out", help="also write the report to this new file outside the repository")

    for name in RUN_STEPS:
        s = step(name, {"records": "store the records of the inventory", "embed": "dense vectors of complete inputs", "search": "exhaustive blockwise cosine search, three directions",
                        "recover": "complete the neighborhoods that exceed the capacity", "lexical": "exact, template and MinHash candidates", "pairs": "consolidate the observations",
                        "requests": "what is open, permitted and what it could cost", "prepare": "write request files; sends nothing", "retire": "give up a manifest that was never sent, so that its pairs can be prepared again", "submit": "submit one manifest (a permission of its own)",
                        "reconcile": "ask which batches carry a manifest", "inspect": "read the state of the batches", "import": "import the results of one batch", "resolve": "decide every pair from the evidence",
                        "group": "canonical and leakage groups, conservative exclusion", "blockers": "what refuses the whole release", "release": "build, validate and publish a release",
                        "status": "finished steps", "verify": "read every stored row again and compare it with the seals"}[name])
        s.add_argument("--run", required=True, help="directory of the run, outside the repository")
        s.add_argument("--inventory", required=True, help="directory of the inventory")
        s.add_argument("--config", help="default: configs/dedup/v0_pipeline.yaml")
        if name in ("embed", "search", "recover", "import"):
            s.add_argument("--stop-after", type=int, help="stop in an orderly way after this many units (lines for import)")
        if name == "records":
            s.add_argument("--characterization", required=True)
            s.add_argument("--data-root", required=True)
            s.add_argument("--acquisition-inventory")
        if name == "embed":
            s.add_argument("--fixture-embedder", action="store_true", help="the scripted embedder; synthetic inventories only")
            s.add_argument("--reuse", help="vectors directory of an earlier run; only identical embedding identities apply")
        if name in VERIFYING:
            s.add_argument("--evidence", required=True, help="private directory of the verification evidence; several runs can share it")
            s.add_argument("--campaign", required=True, help="name of the frozen verification campaign")
            s.add_argument("--permissions", help="default: configs/dedup/external_processing.yaml")
        if name in ("submit", "reconcile", "inspect", "import"):
            s.add_argument("--fixture-provider", help="directory of the scripted provider; synthetic inventories only")
        if name == "prepare":
            s.add_argument("--verifier", required=True)
            s.add_argument("--limit", type=int, help="at most this many requests")
        if name in ("submit", "reconcile", "retire"):
            s.add_argument("--manifest", required=True)
        if name == "submit":
            s.add_argument("--authorize-synthetic-test", action="store_true")
        if name == "reconcile":
            s.add_argument("--confirmed-absent", action="store_true", help="a person has made sure that the provider holds no batch of this manifest")
        if name == "import":
            s.add_argument("--batch", required=True)
        if name in ("group", "release"):
            s.add_argument("--created-at", help="time of the provenance (ISO 8601 with zone); default: now")
        if name == "release":
            s.add_argument("--to", required=True, help="directory of the releases, outside the repository")
            s.add_argument("--previous", action="append", default=[], metavar="RELEASE_DIR=EXPOSURE.json", help="every earlier release and what was done with its questions")

    s = step("validate", "read a published release completely and check it")
    s.add_argument("release_dir")
    s.add_argument("--inventory", help="also compare it with its inventory")
    s.add_argument("--require-scientific", action="store_true", help="refuse unless the release is approved for scientific use")
    s = step("compare", "what became of the questions of an earlier release")
    s.add_argument("old")
    s.add_argument("new")
    s = step("expansion", "what an expansion of the scope can reuse and has to reconcile; offline")
    s.add_argument("old")
    s.add_argument("new")
    s = step("pilot", "design of the pilot; draws nothing for a scientific release")
    s.add_argument("release_dir")
    s.add_argument("--inventory", required=True, help="the inventory of the release: it confirms the collections")
    s.add_argument("--questions", type=int, default=2000)
    s.add_argument("--draw", action="store_true", help="synthetic releases only")
    s = step("demonstrate", "the whole workflow on synthetic files in separate processes; offline")
    s.add_argument("--out", required=True, help="new or empty directory outside the repository")


def run(reg: Any, args: Any) -> int:
    from .processing import ImportInterrupted
    from .vectors import Interrupted

    try:
        out = _step(reg, args)
    except (Interrupted, ImportInterrupted) as exc:
        print(f"[v0] {exc}", file=sys.stderr, flush=True)
        return STOPPED
    print(json.dumps(out, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


def _step(reg: Any, args: Any) -> dict:
    name = args.v0_step
    if name == "inventory":
        return _inventory(reg, args)
    if name in ("plan", "design"):
        return _plan(args)
    if name in RUN_STEPS:
        return _run_step(reg, args)
    if name == "demonstrate":
        from ...testing.v0_demo import demonstrate
        from .pipeline import outside_repository

        return demonstrate(outside_repository(Path(args.out)))
    if name == "expansion":
        from .lineage import expansion_plan
        from .scope import Inventory

        return expansion_plan(Inventory(Path(args.old)), Inventory(Path(args.new)))
    from .release import load, require_scientific, status

    if name == "validate":
        from .scope import Inventory

        release = load(Path(args.release_dir), inventory=Inventory(Path(args.inventory)) if args.inventory else None)
        if args.require_scientific:
            require_scientific(release)
        return {**status(release), "compared_with_inventory": bool(args.inventory)}
    if name == "compare":
        from .lineage import compare

        return compare(load(Path(args.old)), load(Path(args.new)))
    from .qualify import pilot_design

    from .scope import Inventory

    return pilot_design(load(Path(args.release_dir), inventory=Inventory(Path(args.inventory))), questions=args.questions, draw=args.draw)


def _config_path(args: Any, given: Any, name: str) -> Path:
    from ...config.loader import find_config_dir

    return Path(given) if given else find_config_dir(getattr(args, "config_dir", None)) / "dedup" / name


def _inventory(reg: Any, args: Any) -> dict:
    from ...data.acquisition import load_plan
    from .pipeline import outside_repository
    from .scope import _json, collections_from_files, load_scope, reconcile

    scope, _ = load_scope(_config_path(args, args.scope, "v0_scope.yaml"))
    plan = load_plan(reg, Path(args.acquisition_inventory) if args.acquisition_inventory else None)
    report = _json(Path(args.characterization) / "report.json")
    out = outside_repository(Path(args.out))
    header = reconcile(scope, Path(args.characterization), Path(args.screening), collections_from_files(reg, plan, Path(args.data_root), scope, report), out, expect=args.expect)
    return {"path": str(out), **{k: header[k] for k in ("evidence", "inventory_sha256", "derivation", "active", "protected", "archived_overlap", "limits")}, "historical_rows": header["historical"]["rows"]}


def _plan(args: Any) -> dict:
    from .config import load_pipeline_config
    from .pipeline import outside_repository, plan, write_report
    from .processing import load_external_processing
    from .qualify import retrieval_design
    from .scope import Inventory

    inventory, cfg = Inventory(Path(args.inventory)), load_pipeline_config(_config_path(args, args.config, "v0_pipeline.yaml"))
    if args.v0_step == "plan":
        out = full = plan(inventory, cfg, load_external_processing(_config_path(args, args.permissions, "external_processing.yaml")), datetime.now(timezone.utc).date())
    else:
        full = retrieval_design(inventory, cfg)                                  # the list of the queries is private and only goes into the file
        out = {**full, "queries": {k: v for k, v in full["queries"].items() if k != "rows"}}
    if args.out:
        write_report(outside_repository(Path(args.out)), full)
    return out


def _run_step(reg: Any, args: Any) -> dict:
    from .config import load_pipeline_config
    from .pipeline import Run, outside_repository
    from .scope import Inventory
    from .state import holds_state

    name = args.v0_step
    inventory, cfg = Inventory(Path(args.inventory)), load_pipeline_config(_config_path(args, args.config, "v0_pipeline.yaml"))
    folder = outside_repository(Path(args.run))
    create = name == "records" and not holds_state(folder) and (not folder.exists() or {p.name for p in folder.iterdir()} <= REMNANTS)
    with Run(folder, inventory, cfg, create=create, writer=name not in ("status", "blockers", "verify"), log=lambda m: print(m, file=sys.stderr, flush=True)) as r:
        if name == "records":
            from ...data.acquisition import load_plan
            from .records import acquired_records

            plan = load_plan(reg, Path(args.acquisition_inventory) if args.acquisition_inventory else None)
            return r.records(acquired_records(inventory, reg, plan, Path(args.data_root), Path(args.characterization)))["detail"]
        if name == "embed":
            if not args.fixture_embedder:
                raise SafetyGateError("the embedding model is not acquired and its use is not authorized; synthetic inventories run with --fixture-embedder")
            from ...testing.v0_world import FamilyEmbedder

            return r.embed(FamilyEmbedder(cfg.embedding.dimension), reuse=Path(args.reuse) if args.reuse else None, stop_after=args.stop_after)["detail"]
        if name == "search":
            return r.search(stop_after=args.stop_after)["detail"]
        if name == "recover":
            return r.recover(stop_after=args.stop_after)["detail"]
        if name in ("lexical", "pairs"):
            return getattr(r, name)()["detail"]
        if name in VERIFYING:
            return _verify(r, args, outside_repository(Path(args.evidence)))
        if name == "group":
            return _group(r, args)
        if name == "blockers":
            return {"blockers": r.blockers()}
        if name == "release":
            return _release(r, args, outside_repository(Path(args.to)))
        if name == "verify":
            r.verify()
        return r.status()


def _now(args: Any) -> str:
    text = args.created_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        ok = datetime.fromisoformat(text).tzinfo is not None
    except ValueError:
        ok = False
    if not ok:
        raise ConfigError("--created-at is an ISO 8601 time with a zone")
    return text


def _verify(r: Any, args: Any, evidence: Path) -> dict:
    from .processing import Evidence, SubmissionAuthorization, load_external_processing

    name = args.v0_step
    provider = None
    if name in ("submit", "reconcile", "inspect", "import"):
        if not args.fixture_provider:
            raise SafetyGateError("no provider can be contacted: an external submission needs approved processing, a qualified verifier, an approved budget and a permission of its own. "
                                  "Synthetic inventories use --fixture-provider")
        from ...testing.v0_world import FakeProvider

        provider = FakeProvider(Path(args.fixture_provider))
    with Evidence(evidence / "evidence.sqlite") as ev:
        v = r.verification(ev, load_external_processing(_config_path(args, args.permissions, "external_processing.yaml")), campaign=args.campaign, today=date.today())
        if name == "requests":
            return v.plan()
        if name == "prepare":
            return v.prepare(args.verifier, limit=args.limit)
        if name == "retire":
            return v.retire(args.manifest)
        if name == "submit":
            return v.submit(args.manifest, provider, authorization=SubmissionAuthorization(manifest=args.manifest, synthetic_test=args.authorize_synthetic_test))
        if name == "reconcile":
            return v.reconcile(args.manifest, provider, confirmed_absent=args.confirmed_absent)
        if name == "inspect":
            return {"batches": v.inspect(provider)}
        if name == "import":
            return v.import_results(args.batch, provider.results(args.batch), per_transaction=1 if args.stop_after else 500, stop_after=args.stop_after)
        return {**v.resolve()["detail"], "spending": v.spending()}        # what was spent is no part of the content identity


def _group(r: Any, args: Any) -> dict:
    from ...data.answers import AnswerVerifier
    from ..references import MathVerifyComparator

    answers = AnswerVerifier()
    try:
        return r.group(MathVerifyComparator(answers), created_at=_now(args))["detail"]["diagnostics"]
    finally:
        answers.close()


def _release(r: Any, args: Any, root: Path) -> dict:
    from .lineage import ExposureRecord
    from .release import load, status

    previous = []
    for item in args.previous:
        folder, _, file = item.partition("=")
        if not file:
            raise ConfigError("--previous has the form RELEASE_DIR=EXPOSURE.json")
        try:
            exposure = ExposureRecord.model_validate_json(Path(file).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError(f"{file}: no readable record of the exposure: {exc}") from exc
        previous.append((load(Path(folder)), exposure))
    release = r.release(root, created_at=_now(args), previous=previous)
    return {"path": str(release.directory), **status(release), "populations": {k: v.count for k, v in release.manifest.populations.items()}, "lineage": release.manifest.lineage.model_dump(mode="json")}
