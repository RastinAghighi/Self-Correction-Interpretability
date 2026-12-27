"""Command-line interface.

    selfcorr list datasets [--role discovery] [--json]
    selfcorr show dataset deepmath
    selfcorr validate
    selfcorr quotas [--historical]
    selfcorr plan --dataset deepmath --mode test [--manifest-out plan.json]
    selfcorr run  --dataset deepmath --mode test --dry-run
    python -m selfcorr.run --dataset deepmath --mode test --dry-run      (same as "selfcorr run")

Exit codes: 0 ok, 2 configuration/data error, 3 refused by a safety gate or budget, 4 stage not implemented,
5 upstream data blocked or unavailable, 6 incomplete (`dedup acquire`, `dedup characterize`: what is missing is named).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from . import __version__
from .config.registry import Registry
from .errors import AccessBlockedError, ConfigError, SafetyGateError, SelfCorrError, StageNotImplementedError
from .logs import configure_logging, get_logger
from .orchestration.planner import MODES, RunPlan, build_manifest, build_plan, execute
from .orchestration.stages import PIPELINE

log = get_logger("cli")

# M2: experiment slots were retired from the active registry (D-133); historical slot files are read only through
# selfcorr.config.historical (``selfcorr quotas --historical`` shows their arithmetic, labelled superseded).
LIST_KINDS = ("datasets", "models", "profiles", "stages", "adapters")
SHOW_KINDS = ("dataset", "model", "profile")


def _common_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config-dir", help="configuration directory (default: the checkout's configs/)")
    common.add_argument("--json", action="store_true", help="machine-readable JSON output")
    common.add_argument("--log-level", default="WARNING", type=str.upper,
                        choices=("DEBUG", "INFO", "WARNING", "ERROR"), help="level for JSON logs on stderr")
    return common


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", required=True, help="dataset id or alias (e.g. deepmath, numina, s1)")
    parser.add_argument("--mode", required=True, choices=MODES, help="runtime profile")
    parser.add_argument("--resume", action="store_true", help="resume an interrupted run (profiles that support it)")
    parser.add_argument("--authorize-pilot", action="store_true", help="explicitly authorize GPU pilot execution")
    parser.add_argument("--authorize-full", metavar="SCOPE",
                        help="explicitly authorize full execution for a named scope (not an experiment slot, D-049)")
    parser.add_argument("--use-backup", action="store_true", help="deliberately activate the backup discovery dataset")
    parser.add_argument("--artifact-root", help="artifact root (default: $SELFCORR_ARTIFACT_ROOT, else ./artifacts)")


def build_parser() -> argparse.ArgumentParser:
    common = _common_parser()
    parser = argparse.ArgumentParser(
        prog="selfcorr",
        description="Self-correction mechanisms research infrastructure (Stage 1: configuration, validation, planning).",
        epilog="Exit codes: 0 ok, 2 configuration error, 3 refused by safety gate or budget, 4 stage not implemented, "
               "5 upstream data blocked or unavailable.",
    )
    parser.add_argument("--version", action="version", version=f"selfcorr {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p_list = sub.add_parser("list", parents=[common], help="list registry entries")
    p_list.add_argument("kind", choices=LIST_KINDS)
    p_list.add_argument("--role", help="filter datasets by role")

    p_show = sub.add_parser("show", parents=[common], help="show one configuration entry")
    p_show.add_argument("kind", choices=SHOW_KINDS)
    p_show.add_argument("id", help="identifier (datasets also accept aliases)")

    sub.add_parser("validate", parents=[common], help="load and cross-validate every configuration file")
    p_quotas = sub.add_parser("quotas", parents=[common],
                              help="show the pooled planning targets (--historical: superseded slot-era quotas)")
    p_quotas.add_argument("--historical", action="store_true",
                          help="show the superseded per-experiment quota arithmetic (D-004/D-005, read-only)")

    p_plan = sub.add_parser("plan", parents=[common], help="dry-run plan for a dataset and mode (never executes)")
    _add_run_arguments(p_plan)
    p_plan.add_argument("--manifest-out", help="write the planned run manifest (JSON) to this path")

    p_run = sub.add_parser("run", parents=[common], help="run the pipeline (Stage 1: gates, then stops)")
    _add_run_arguments(p_run)
    p_run.add_argument("--dry-run", action="store_true", help="plan only; identical to 'selfcorr plan'")

    from . import data_cli

    data_cli.register(sub, common)
    from . import dedup_cli

    dedup_cli.register(sub, common)
    from . import generate_cli

    generate_cli.register(sub, common)
    return parser


# -- rendering ----------------------------------------------------------------------------------------------------


def _print_json(obj) -> None:
    print(json.dumps(obj, indent=2, sort_keys=False, default=str, ensure_ascii=False))


def _cmd_list(reg: Registry, args) -> int:
    if args.kind == "datasets":
        from .dedup.inventory import admission_by_dataset

        admission = admission_by_dataset(reg)
        rows = [ds for ds in reg.datasets.values() if not args.role or ds.role == args.role]
        if args.json:
            _print_json([{"id": d.id, "display_name": d.display_name, "role": d.role, "protected": d.protected,
                          "aliases": d.aliases, "available_rows": d.available_rows(),
                          "pool_admission": admission.get(d.id)} for d in rows])
            return 0
        print(f"{'id':26} {'role':18} {'protected':9} {'rows':>9}  {'pool admission':26}  aliases")
        for d in rows:
            rows_s = "-" if d.available_rows() is None else str(d.available_rows())
            print(f"{d.id:26} {d.role:18} {str(d.protected):9} {rows_s:>9}  {str(admission.get(d.id)):26}  "
                  f"{', '.join(d.aliases)}")
        return 0
    if args.kind == "models":
        items = [{"id": m.id, "role": m.role, "hf_repo": m.hf_repo, "revision": m.revision,
                  "layers": m.num_layers} for m in reg.models.values()]
    elif args.kind == "profiles":
        items = [{"id": p.id, "device": p.device, "namespace": p.artifact_namespace, "subject_model": p.subject_model,
                  "authorization": p.authorization_flag} for p in reg.profiles.values()]
    elif args.kind == "stages":
        items = [{"name": s.name, "roadmap_stage": s.roadmap_stage, "implemented": s.implemented,
                  "description": s.description} for s in PIPELINE]
    else:
        from .data.adapters import ADAPTERS

        items = [{"name": a.name, "source_kind": a.source_kind, "implemented": a.implemented,
                  "description": a.description} for a in ADAPTERS.values()]
    if args.json:
        _print_json(items)
    else:
        for item in items:
            print("  ".join(f"{k}={v}" for k, v in item.items()))
    return 0


def _cmd_show(reg: Registry, args) -> int:
    if args.kind == "dataset":
        obj = reg.dataset(args.id)
    elif args.kind == "model":
        obj = reg.model(args.id)
    else:
        obj = reg.profile(args.id)
    data = obj.model_dump(mode="json", by_alias=True)
    if args.json:
        _print_json(data)
    else:
        import yaml

        print(yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=110), end="")
    return 0


def _cmd_validate(reg: Registry, args) -> int:
    from .dedup.inventory import admission_by_dataset

    admission_counts: dict[str, int] = {}
    for state in admission_by_dataset(reg).values():
        if state is not None:
            admission_counts[state] = admission_counts.get(state, 0) + 1
    summary = {
        "config_dir": str(reg.config_dir),
        "config_digest": reg.config_digest,
        "files": len(reg.file_digests),
        "datasets": {role: [d.id for d in reg.datasets_by_role(role)]
                     for role in ("discovery", "discovery_backup", "classifier_eval", "steering_eval")},
        "models": sorted(reg.models),
        "profiles": sorted(reg.profiles),
        "protected_evaluation_datasets": list(reg.protected_evaluation_datasets),
        "architecture": "shared_master_pool",
        "pool_admission": admission_counts,
        "historical_slot_configuration": "configs/historical/slot_architecture (superseded, not loaded)",
    }
    if args.json:
        _print_json({"valid": True, **summary})
    else:
        print(f"OK: {summary['files']} configuration files are valid and consistent")
        print(f"  config digest: {summary['config_digest']}")
        for role, ids in summary["datasets"].items():
            print(f"  {role:17} {len(ids)}: {', '.join(ids)}")
        counts = ", ".join(f"{k} {v}" for k, v in sorted(admission_counts.items())) or "none"
        print(f"  master pool      shared discovery pool, no experiment slots (D-133); source admission: {counts}")
        print(f"  protected        {', '.join(reg.protected_evaluation_datasets)}")
    return 0


def _cmd_quotas(reg: Registry, args) -> int:
    if args.historical:
        from .config.historical import load_historical_slot_architecture

        hist = load_historical_slot_architecture(reg.config_dir)
        report = hist.quota_report
        data = {
            "status": "historical_superseded", "superseded_by": list(hist.superseded_by), "variant": hist.variant,
            "per_experiment": {"total": report.per_experiment_total, "positive": report.per_experiment_positive,
                               "negative": report.per_experiment_negative},
            "allocations": report.allocations,
            "split_totals": report.split_totals,
            "aggregate": report.aggregate,
        }
        if args.json:
            _print_json(data)
            return 0
        print("HISTORICAL (superseded by D-133/D-139/D-150; not an active target):")
        print(f"{'class':26} {'train':>7} {'validation':>11} {'test':>7} {'total':>7}")
        for cls, row in report.allocations.items():
            print(f"{cls:26} {row['train']:>7} {row['validation']:>11} {row['test']:>7} {sum(row.values()):>7}")
        st = report.split_totals
        print(f"{'total':26} {st['train']:>7} {st['validation']:>11} {st['test']:>7} {report.per_experiment_total:>7}")
        print("aggregate across experiments: " + ", ".join(f"{k}={v}" for k, v in report.aggregate.items()))
        return 0
    from .config.target_schema import check_planning_against_model, load_target_configs

    targets = load_target_configs(reg.config_dir)["collection_targets"]
    layers = reg.models[reg.profiles["full"].subject_model].num_layers
    assert layers is not None
    check_planning_against_model(targets, layers)
    plan = targets.planning
    unset = sorted(k for k, v in targets.provisional.model_dump().items() if v in (None, {}))
    data = {
        "architecture": "shared_master_pool", "config_status": targets.config_status,
        "initial_selected_traces_estimate": plan.initial_selected_traces_estimate,
        "positive_fraction_estimate": plan.positive_fraction_estimate,
        "base_pooled_classifiers": plan.base_pooled_classifiers, "layers": layers, "probe_tasks": plan.probe_tasks,
        "accepted_natural_generations_per_canonical_question":
            plan.accepted_natural_generations_per_canonical_question,
        "per_experiment_quotas": None, "unset_provisional_parameters": unset,
        "note": "planning estimates only: not quotas, caps, thresholds or stopping rules (D-139, D-160)",
    }
    if args.json:
        _print_json(data)
        return 0
    print(f"Pooled planning ({targets.config_status}; planning estimates, not quotas or stopping rules, D-139):")
    print(f"  ~{plan.initial_selected_traces_estimate} selected traces, ~{plan.positive_fraction_estimate:.0%} positive")
    print(f"  {plan.base_pooled_classifiers} base pooled classifiers = {layers} layers x {len(plan.probe_tasks)} tasks")
    print(f"  unset provisional parameters: {len(unset)}")
    return 0


def _render_plan(plan: RunPlan, dry_run: bool) -> str:
    lines = [
        f"Run plan{' (DRY RUN)' if dry_run else ''}: dataset {plan.dataset.id} ({plan.dataset.display_name}), "
        f"mode {plan.profile.mode}",
        "  pool binding     none (legacy per-dataset plan; no master-pool release or role assignment, D-133)",
        f"  profile          {plan.profile.id}: device {plan.profile.device}, namespace {plan.profile.artifact_namespace}",
        f"  subject model    {plan.subject_model.id} ({plan.subject_model.hf_repo or 'random init, test only'})",
        f"  annotation       {plan.annotator_model.id if plan.annotator_model else '-'} via {plan.profile.annotation_backend}",
        f"  questions        {plan.question_budget} (available before exclusions: {plan.available_rows})",
        f"  max new tokens   {plan.profile.resource_limits.max_new_tokens}",
        f"  artifact root    {plan.artifact_root} ({plan.artifact_root_source})",
        "Safety gates:",
    ]
    lines += [f"  [{g.status.upper():4}] {g.name}: {g.detail}" for g in plan.gates]
    lines.append("Pipeline stages:")
    for s in plan.stages:
        state = "ready" if s.implemented else f"NOT IMPLEMENTED (roadmap stage {s.roadmap_stage})"
        lines.append(f"  {s.name:24} {state}")
    if plan.warnings:
        lines.append("Warnings:")
        lines += [f"  - {w}" for w in plan.warnings]
    verdict = "REFUSED by safety gates" if plan.refused else "gates passed"
    lines.append(f"Result: {verdict}; research execution is not implemented in Stage 1.")
    return "\n".join(lines)


def _request(args):
    from .orchestration.gates import RunRequest

    return RunRequest(dataset=args.dataset, mode=args.mode, resume=args.resume, authorize_pilot=args.authorize_pilot,
                      authorize_full=args.authorize_full, use_backup=args.use_backup, artifact_root=args.artifact_root)


def _cmd_plan(reg: Registry, args, dry_run: bool = True) -> int:
    plan = build_plan(reg, _request(args))
    for gate in plan.gates:
        log.info("gate", extra={"gate": gate.name, "status": gate.status, "detail": gate.detail})
    manifest_out = getattr(args, "manifest_out", None)
    if manifest_out:
        from .contracts.io import write_json_record

        if Path(manifest_out).exists():
            raise ConfigError(f"{manifest_out} already exists; artifacts are never overwritten, choose a new "
                              "--manifest-out path")
        manifest = build_manifest(plan, reg, dry_run=True)
        write_json_record(Path(manifest_out), manifest)
        log.info("manifest written", extra={"path": str(manifest_out), "run_id": manifest.run_id})
    if args.json:
        _print_json({"dry_run": True, **plan.to_dict()})
    else:
        print(_render_plan(plan, dry_run=True))
        if manifest_out:
            print(f"Planned run manifest written to {manifest_out}")
    return 3 if plan.refused else 0


def _cmd_run(reg: Registry, args) -> int:
    if args.dry_run:
        return _cmd_plan(reg, args)
    plan = build_plan(reg, _request(args))
    execute(plan)  # raises SafetyGateError or StageNotImplementedError in Stage 1
    return 0  # pragma: no cover - unreachable until a stage beyond validation is implemented


def _cmd_dataset(reg: Registry, args) -> int:
    from . import data_cli

    return data_cli.run(reg, args)


def _cmd_dedup(reg: Registry, args) -> int:
    from . import dedup_cli

    return dedup_cli.run(reg, args)


def _cmd_generate(reg: Registry, args) -> int:
    from . import generate_cli

    return generate_cli.run(reg, args)


COMMANDS = {"list": _cmd_list, "show": _cmd_show, "validate": _cmd_validate, "quotas": _cmd_quotas,
            "plan": _cmd_plan, "run": _cmd_run, "dataset": _cmd_dataset, "dedup": _cmd_dedup,
            "generate": _cmd_generate}


def _force_utf8_streams() -> None:
    """Configs contain non-ASCII text (e.g. DeepSeek's full-width special tokens '<｜Assistant｜>'). On Windows a
    redirected stdout defaults to cp1252, which cannot encode them, so always emit UTF-8."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (ValueError, OSError):  # pragma: no cover - stream already detached/closed
                pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    _force_utf8_streams()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    configure_logging(args.log_level, json_format=True)
    try:
        registry = Registry.load(args.config_dir)
        return COMMANDS[args.command](registry, args)
    except StageNotImplementedError as exc:
        print(f"not implemented: {exc}", file=sys.stderr)
        return exc.exit_code
    except SafetyGateError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return exc.exit_code
    except AccessBlockedError as exc:
        print(f"blocked: {exc}", file=sys.stderr)
        return exc.exit_code
    except SelfCorrError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code
    except FileExistsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
