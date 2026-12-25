"""TV-1-P3: prepare, run and analyze one phase of technical validation under the control of the researcher.

    python scripts/tv.py prepare --phase TV-1 [--out NEW_DIR] [--workspace DIR] [--output DIR] [--model-dir DIR] [--tokenizer-dir DIR]
                                 [--quote FILE] [--no-standard-storage-boundary] [--inspect-machine]
    python scripts/tv.py run --phase TV-1 --manifest FILE --execute [the same locations] [--take-over REASON]
    python scripts/tv.py analyze --phase TV-1 [the same locations] [--out NEW_DIR]
    python scripts/tv.py init-accounting --workspace NEW_DIR --researcher NAME [--place PATH_ON_THE_EXECUTING_MACHINE]
    python scripts/tv.py approve-criteria --phase TV-1 --workspace DIR --explanation TEXT --report REF
    python scripts/tv.py decide --phase TV-1 --incident ID --route ROUTE --explanation TEXT --report REF [the same locations]
    python scripts/tv.py withdraw --workspace DIR --kind plans|executions|decisions --id ID --reason TEXT
    python scripts/tv.py demonstrate --out NEW_DIR

Only ``run`` together with ``--execute`` can start an execution, and it refuses unless everything is there: no command
downloads, provisions, buys or acquires anything. ``--inspect-machine`` asks the accelerator of an already provisioned
machine for its name and memory and is given on purpose. ``demonstrate`` is SYNTHETIC: random weights and a simulated
provider. No option makes a real run synthetic or a synthetic one real. The rules are in
:mod:`selfcorr.validation.technical.workflow`; this file only reads arguments and writes reports."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _write(out: Path, name: str, content: Any) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / name, "x", encoding="utf-8", newline="\n") as f:                                 # never overwrites
        f.write(content if isinstance(content, str) else json.dumps(content, indent=1, sort_keys=True) + "\n")


def _device():
    """Only for --inspect-machine."""
    import torch

    from selfcorr.validation.technical.preflight import accelerator_facts

    return accelerator_facts(torch)


def _inputs(a: argparse.Namespace):
    from selfcorr.validation.technical import workflow as WF
    from selfcorr.validation.technical.resources import PriceQuote

    def place(name: str):
        p = getattr(a, name, None)
        return None if p is None else p.resolve()

    quote = getattr(a, "quote", None)
    return WF.tv1_inputs(
        workspace=place("workspace"), output=place("output"), model_dir=place("model_dir"), tokenizer_dir=place("tokenizer_dir"),
        quote=None if quote is None else PriceQuote.model_validate_json(quote.read_text(encoding="utf-8")),
        standard_storage_boundary=WF.NO_BOUNDARY if getattr(a, "no_standard_storage_boundary", False) else None,
        device=_device if getattr(a, "inspect_machine", False) else None)


def prepare_text(r: dict) -> str:
    q = r["requirements"]
    p = q["limits"]["primary"]
    return "\n".join([
        f"{r['phase']}, {r['mode']}: {'COMPLETE' if r['complete'] else 'INCOMPLETE, not executable'}", f"manifest {r['manifest_sha256']}",
        f"{q['cases']} cases ({q['required']} required, {q['target']} target) in {q['documents']} execution documents, {q['sampled_tokens']} sampled tokens",
        f"at most {p['gpu_seconds']} s, {p['money_minor_units'] / 100:.2f} {q['currency']}, {p['storage_bytes']} bytes; "
        f"{q['maximum_price_per_hour_minor_units'] / 100:.2f} {q['currency']} per hour", "",
        "missing:", *([f"  - {k}: {v}" for k, v in r["missing"].items()] or ["  nothing"]), "",
        "against a start at this moment:", *([f"  - {x}" for x in r["admission_now"] if not x.startswith("unresolved: ")] or ["  nothing"]), "",
        r["note"], ""])


def analysis_text(r: dict) -> str:
    out = [f"{r['phase']}, {r['mode']}: {r['state'].upper()}"]
    for k, c in r["cases"].items():
        out.append(f"  {c['status']:<12} {k}" + ("" if c["status"] == "pass" else f": {c['detail'][:160]}"))
    out += [f"  open incident {i['incident_id']} ({i['case_id']}): {i['summary'][:160]}" for i in r["incidents"] if i["state"] != "resolved"]
    if "resources" in r:
        pools = r["resources"]["primary"], r["resources"]["retry_reserve"]
        out += [f"  {name}: {x['charged']['gpu_seconds']} s and {x['charged']['money_minor_units']} minor units charged; the campaign has "
                f"{x['remaining']['gpu_seconds']} s and {x['remaining']['money_minor_units']} left" for name, x in zip(("primary", "retries"), pools)]
    return "\n".join([*out, *(f"  reason: {x}" for x in r["reasons"]), f"next: {r['next_step']}", ""])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = ap.add_subparsers(dest="command", required=True)

    def command(name: str, *, places: bool = True) -> argparse.ArgumentParser:
        c = sub.add_parser(name, allow_abbrev=False)
        if places:
            c.add_argument("--phase", choices=["TV-1"], required=True)
            for k in ("--workspace", "--output", "--model-dir", "--tokenizer-dir", "--quote"):
                c.add_argument(k, type=Path)
            c.add_argument("--no-standard-storage-boundary", action="store_true", help="states the decision that none applies to this phase")
        return c

    p, r, z = command("prepare"), command("run"), command("analyze")
    p.add_argument("--out", type=Path)
    z.add_argument("--out", type=Path)
    for c in (p, r):
        c.add_argument("--inspect-machine", action="store_true", help="ask the accelerator of an already provisioned machine what it is")
    r.add_argument("--manifest", type=Path)
    r.add_argument("--execute", action="store_true", help="the explicit start; without it nothing begins")
    r.add_argument("--take-over", metavar="REASON", help="how it is known that an interrupted process has ended")
    i = command("init-accounting", places=False)
    i.add_argument("--workspace", type=Path, required=True)
    i.add_argument("--researcher", required=True)
    i.add_argument("--place", help="absolute path where the directory will be used, if that is another machine")
    for c in (command("approve-criteria"), d := command("decide")):
        c.add_argument("--explanation", required=True)
        c.add_argument("--report", required=True)
        c.add_argument("--outcome", choices=["approved", "rejected"], default="approved")
        c.add_argument("--supersedes", nargs="*", default=[])
    d.add_argument("--incident", required=True)
    d.add_argument("--route", required=True)
    u = command("withdraw", places=False)
    u.add_argument("--kind", choices=["plans", "executions", "decisions"], required=True)
    for k in ("--id", "--reason"):
        u.add_argument(k, required=True)
    u.add_argument("--workspace", type=Path, required=True)
    command("demonstrate", places=False).add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    for k in ("out", "output", "workspace"):
        if getattr(a, k, None) is not None and getattr(a, k).resolve().is_relative_to(ROOT):
            ap.error(f"--{k} must be outside the repository")
    from selfcorr.errors import SelfCorrError

    try:
        return _act(a)
    except (SelfCorrError, ValueError, OSError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


def _act(a: argparse.Namespace) -> int:
    from selfcorr.validation.technical import workflow as WF

    if a.command == "demonstrate":
        return demonstrate(a.out)
    if a.command == "init-accounting":
        from selfcorr.authorization.researcher import accounting_anchor_path, initialize_workspace

        ws = initialize_workspace(a.workspace.resolve(), a.researcher, place=a.place)
        print(f"accounting id {ws.accounting_id}\nIt counts only after the owner wrote it into {accounting_anchor_path().relative_to(ROOT).as_posix()} "
              "and committed that file.")
        return 0
    if a.command == "withdraw":
        from selfcorr.authorization.researcher import load_workspace, withdraw

        withdraw(load_workspace(a.workspace), a.kind, a.id, a.reason)
        print(f"withdrawn: {a.id}. It stays readable; only a new launch or decision replaces it")
        return 0
    inputs = _inputs(a)
    if a.command == "prepare":
        done = WF.prepare(inputs)
        print(prepare_text(done.report))
        if a.out is not None:
            _write(a.out, "run_manifest.json", done.manifest.model_dump(mode="json"))
            _write(a.out, "readiness.json", done.report)
            _write(a.out, "readiness.txt", prepare_text(done.report))
        return 0
    if a.command == "run":
        manifest = None if a.manifest is None else WF.RunManifest.model_validate_json(a.manifest.read_text(encoding="utf-8"))
        result = WF.run(inputs, manifest, execute=a.execute, take_over=a.take_over, say=print)
        print(json.dumps(result, indent=1, sort_keys=True))
        return 1 if result["stopped"] else 0
    if a.command == "analyze":
        report = WF.analyze(inputs)
        print(analysis_text(report))
        if a.out is not None:
            _write(a.out, "analysis.json", report)
            _write(a.out, "analysis.txt", analysis_text(report))
        return 0 if report["state"] == "complete" else 1
    kw = dict(explanation=a.explanation, report_ref=a.report, outcome=a.outcome, supersedes=a.supersedes)
    item = WF.approve_criteria(inputs, **kw) if a.command == "approve-criteria" else WF.decide_incident(inputs, a.incident, a.route, **kw)
    print(f"recorded {item.decision.reconciliation_id} ({item.decision.kind}, {a.outcome}) by {item.researcher}; no cryptographic signature")
    return 0


# -- the synthetic demonstration ----------------------------------------------------------------------------------------------------

SIMULATED = ["model weights (random)", "tokenizer (generated)", "implementation commit", "provider clock, bill, notices and shutdown", "price quotation",
             "resource figures (those of a miniature, not the approved ones)", "researcher"]


def demonstrate(out: Path) -> int:
    """Prepare, explicit launch, analysis: a complete run, a refused one, an interrupted and continued one, an open finding."""
    from selfcorr.errors import SelfCorrError
    from selfcorr.testing.tv_execution_world import Killed, SyntheticCampaign
    from selfcorr.testing.tv_qualification_world import numerical_defect
    from selfcorr.testing.tv_researcher_world import ResearcherWorld, with_defect
    from selfcorr.validation.technical import runner as R

    def refused(ask) -> str:
        try:
            ask()
        except SelfCorrError as exc:
            return f"{type(exc).__name__}: {exc}"
        raise SystemExit("a demonstration that must be refused was accepted")

    def saved(ready, place: Path):
        """What a later process reads: the file that ``prepare`` writes, not the object."""
        _write(place, "run_manifest.json", ready.manifest.model_dump(mode="json"))
        return type(ready.manifest).model_validate_json((place / "run_manifest.json").read_text(encoding="utf-8"))

    found: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        base = SyntheticCampaign(root / "base", dtype="float32")

        w = ResearcherWorld(base, root / "complete")
        ready, said = w.prepare(), []
        manifest = saved(ready, root / "complete-manifest")
        no_start = refused(lambda: w.run(manifest, execute=False))
        done = w.run(manifest, say=said.append)
        found["1 complete"] = {"prepared": {k: v for k, v in ready.report.items() if k != "cases"}, "without --execute": no_start,
                               "told before the start": [x.replace(str(root), "<temporary>") for x in said], "run": done, "analysis": w.analyze()}

        b = ResearcherWorld(base, root / "blocked", criteria=False)
        b.w.provider.armed = None
        found["2 refused before loading"] = {"missing": b.prepare().report["missing"], "refusal": refused(b.run), "analysis": b.analyze(),
                                             "launches": len(list((b.workspace / "launches").iterdir()))}

        c = ResearcherWorld(base, root / "interrupted", eager=False)

        def fault(point: str) -> None:
            if point == "generated":
                c.w.provider.seconds += 1
                c.w.provider.report("process_interrupted")
                raise Killed

        c.inputs.fault = fault
        load, close, opened = R.TechnicalRunner._load, R.TechnicalRunner.close, []

        def ended(self) -> None:                       # the process is gone: nothing accounts or closes
            opened.append(self)
            self.ledger._session = None

        R.TechnicalRunner.close = ended                                                               # type: ignore[method-assign]
        manifest = saved(c.prepare(), root / "interrupted-manifest")
        try:
            c.run(manifest)
        except Killed:
            pass
        finally:
            R.TechnicalRunner.close = close                                                           # type: ignore[method-assign]
        c.inputs.fault = None
        found["3 interrupted and continued"] = {"without a reason": refused(lambda: c.run(manifest)),
                                                "continued": c.run(manifest, take_over="demonstration: the process was ended"), "analysis": c.analyze()}

        i = ResearcherWorld(base, root / "finding", eager=False)
        try:
            with_defect(setattr, numerical_defect(0.05, rows=1))
            result = i.run()
        finally:
            R.TechnicalRunner._load = load                                                            # type: ignore[method-assign]
        found["4 investigated instead of accepted"] = {"run": result, "analysis": i.analyze(), "another run": refused(i.run)}
    for name, text in (("workflow.json", {"banner": "OFFLINE / SYNTHETIC", "simulated": SIMULATED, "validation_status": "none: nothing real was validated",
                                          **found}),):
        _write(out, name, text)
    states = {k: v["analysis"]["state"] for k, v in found.items()}
    print("SYNTHETIC: " + "; ".join(f"{k}: {v}" for k, v in states.items()))
    return 0 if states["1 complete"] == "complete" and all(v != "complete" for k, v in states.items() if k[0] in "24") else 1


if __name__ == "__main__":
    sys.exit(main())
