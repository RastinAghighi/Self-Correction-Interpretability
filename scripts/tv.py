"""TV-1-P3: prepare, run and analyze one phase of technical validation under the control of the researcher.

    python scripts/tv.py prepare --phase TV-1 [--out NEW_DIR] [--workspace DIR] [--output DIR] [--model-dir DIR] [--tokenizer-dir DIR]
                                 [--quote FILE] [--pod ID] [--provisioned FILE] [--no-standard-storage-boundary] [--inspect-machine]
    python scripts/tv.py run --phase TV-1 --manifest FILE --execute [the same locations] [--take-over REASON]
    python scripts/tv.py analyze --phase TV-1 [the same locations] [--out NEW_DIR]
    python scripts/tv.py init-accounting --workspace NEW_DIR --researcher NAME [--place PATH_ON_THE_EXECUTING_MACHINE]
    python scripts/tv.py approve-criteria --phase TV-1 --workspace DIR --explanation TEXT --report REF
    python scripts/tv.py decide --phase TV-1 --incident ID --route ROUTE --explanation TEXT --report REF [the same locations]
    python scripts/tv.py withdraw --workspace DIR --kind plans|executions|decisions --id ID --reason TEXT
    python scripts/tv.py check-storage --target DIR [--out NEW_DIR] [--leave-marker | --verify-marker FILE --sha256 DIGEST]
    python scripts/tv.py check-environment [--inspect-machine] [--out NEW_DIR]
    python scripts/tv.py verify-model --model-dir DIR --tokenizer-dir DIR [--out NEW_DIR]
    python scripts/tv.py inspect-provider [--pod ID] [--out NEW_DIR]
    python scripts/tv.py reconcile --phase TV-1 --account ID --report REF [--ended-at TIME] [--released-at TIME]
                                 [--billed-minor-units N] [--stopped-minor-units-per-hour N] [--final] [the same locations]
    python scripts/tv.py open-account --phase TV-1 --workspace DIR --account POD@START --without-accelerator --minor-units-per-hour N --report REF
    python scripts/tv.py open-account --phase TV-1 --workspace DIR --account volume:ID --quote FILE --report REF
    python scripts/tv.py demonstrate --out NEW_DIR

Only ``run`` together with ``--execute`` can start an execution, and it refuses unless everything is there: no command
downloads, provisions, buys or acquires anything. ``--inspect-machine`` asks the accelerator of an already provisioned
machine for its name and memory and is given on purpose. ``--pod`` names the rented machine on which the command runs; it
is only looked at. ``--provisioned`` is what a person saw when that machine was rented. ``verify-model`` compares local files with what
their publisher states and loads nothing. ``inspect-provider`` shows the documented mapping; with ``--pod`` it asks the provider ONCE about
that Pod with a read-only request, for a person to review, and needs its own authorization. ``reconcile`` completes the account of a machine or volume and starts nothing. ``open-account`` begins
the account of the volume, or of a Pod without an accelerator that prepared the files, before any execution was requested. ``demonstrate`` is SYNTHETIC: random weights and a simulated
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
    from selfcorr.validation.technical.resources import read_quote

    def place(name: str):
        p = getattr(a, name, None)
        if p is not None and name in ("model_dir", "tokenizer_dir"):       # a link has to stay visible to the verification (MA5)
            return Path(os.path.abspath(p))
        return None if p is None else p.resolve()

    quote = getattr(a, "quote", None)
    provisioned = getattr(a, "provisioned", None)
    if provisioned is not None:
        from selfcorr.validation.technical.provider import ProvisioningEvidence

        provisioned = ProvisioningEvidence.model_validate_json(provisioned.read_text(encoding="utf-8"))
    return WF.tv1_inputs(
        workspace=place("workspace"), output=place("output"), model_dir=place("model_dir"), tokenizer_dir=place("tokenizer_dir"),
        quote=None if quote is None else read_quote(json.loads(quote.read_text(encoding="utf-8"))),
        standard_storage_boundary=WF.NO_BOUNDARY if getattr(a, "no_standard_storage_boundary", False) else None,
        device=_device if getattr(a, "inspect_machine", False) else None, pod=getattr(a, "pod", None), provisioned=provisioned)


def prepare_text(r: dict) -> str:
    q = r["requirements"]
    p = q["limits"]["primary"]
    return "\n".join([
        f"{r['phase']}, {r['mode']}: {'COMPLETE' if r['complete'] else 'INCOMPLETE, not executable'}", f"manifest {r['manifest_sha256']}",
        f"{q['cases']} cases ({q['required']} required, {q['target']} target) in {q['documents']} execution documents, {q['sampled_tokens']} sampled tokens",
        f"at most {p['gpu_seconds']} s, {p['money_minor_units'] / 100:.2f} {q['currency']}, {p['storage_bytes']} bytes; "
        f"{q['maximum_price_per_hour_minor_units'] / 100:.2f} {q['currency']} per hour",
        f"kept: {q['kept_for_the_shutdown_seconds']} s for the shutdown of the machine, {q['shutdown_margin_seconds']} s before it to publish; "
        f"{q['shared_infrastructure_minor_units'] / 100:.2f} {q['currency']} for storage that phases share, apart from the amount above", "",
        "readiness by kind:", *(f"  {k}: {', '.join(v) or 'none'}" for k, v in r.get("readiness", {}).items()), "",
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
        apart = {"gpu_seconds": 0, "money_minor_units": r["resources"].get("resources", {}).get("shared_infrastructure", {}).get("limit_minor_units", 0)}
        over = {k: (r["resources"]["overhead"][k] or 0) + apart[k] for k in apart}      # sessions, and what only shared infrastructure may use
        out += [f"  {name}: {x['charged']['gpu_seconds']} s and {x['charged']['money_minor_units']} minor units charged; the campaign has "
                f"{max(x['remaining']['gpu_seconds'] - o['gpu_seconds'], 0)} s and {max(x['remaining']['money_minor_units'] - o['money_minor_units'], 0)} left" for name, x, o in zip(("primary", "retries"), pools, (over, dict.fromkeys(over, 0)))]
        for k, x in r["resources"].get("expenditure", {}).get("scopes", {}).items():
            out.append(f"  {k}: calculated {x['calculated_minor_units']}, observed {x['observed_minor_units']}, retained {x['retained_minor_units']} minor "
                       f"units; reconciliation {x['reconciliation']}" + (f" (lacks {', '.join(x['lacks'])})" if x["lacks"] else ""))
    out += [f"  {k.replace('_', ' ')}: {v}" for k, v in r.get("separately", {}).items()]
    return "\n".join([*out, *(f"  reason: {x}" for x in r["reasons"]), f"next: {r['next_step']}", ""])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = ap.add_subparsers(dest="command", required=True)

    def command(name: str, *, places: bool = True) -> argparse.ArgumentParser:
        c = sub.add_parser(name, allow_abbrev=False)
        if places:
            c.add_argument("--phase", choices=["TV-1"], required=True)
            for k in ("--workspace", "--output", "--model-dir", "--tokenizer-dir", "--quote", "--provisioned"):
                c.add_argument(k, type=Path)
            c.add_argument("--pod", metavar="ID", help="the rented machine on which this runs, asked through the reviewed binding")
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
    s = command("check-storage", places=False)
    s.add_argument("--target", type=Path, required=True)
    s.add_argument("--out", type=Path)
    both = s.add_mutually_exclusive_group()
    both.add_argument("--leave-marker", action="store_true", help="leave a record that another machine can look for")
    both.add_argument("--verify-marker", type=Path)
    s.add_argument("--sha256", help="the digest that --leave-marker printed")
    e = command("check-environment", places=False)
    e.add_argument("--inspect-machine", action="store_true")
    e.add_argument("--out", type=Path)
    v = command("verify-model", places=False)
    for k in ("--model-dir", "--tokenizer-dir", "--out"):
        v.add_argument(k, type=Path)
    g = command("inspect-provider", places=False)
    g.add_argument("--pod", metavar="ID", help="ask the provider once about this Pod; needs the credential in its environment variable")
    g.add_argument("--out", type=Path)
    o = command("reconcile")
    for k in ("--account", "--report"):
        o.add_argument(k, required=True)
    for k in ("--ended-at", "--released-at"):
        o.add_argument(k, type=_time, metavar="TIME", help="ISO time with its zone, as a person saw it")
    o.add_argument("--billed-minor-units", type=int)
    o.add_argument("--stopped-minor-units-per-hour", type=int, help="what the disk of the stopped machine costs, if no quotation said it")
    o.add_argument("--final", action="store_true", help="states that the bill is complete, on the basis of --report")
    n = command("open-account")
    for k in ("--account", "--report"):
        n.add_argument(k, required=True)
    n.add_argument("--without-accelerator", action="store_true", help="states that this Pod has no GPU; nothing can ever be executed on it")
    n.add_argument("--minor-units-per-hour", type=int, help="the hourly price of this Pod, rounded up")
    command("demonstrate", places=False).add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.command == "open-account" and a.without_accelerator == a.account.startswith("volume:"):
        ap.error("--without-accelerator is stated for a Pod, and never for a volume; the account of a GPU machine begins with `run --execute`")
    if a.command == "check-storage" and (a.verify_marker is None) != (a.sha256 is None):
        ap.error("--verify-marker and --sha256 belong together")
    for k in ("out", "output", "workspace", "target"):
        if getattr(a, k, None) is not None and getattr(a, k).resolve().is_relative_to(ROOT):
            ap.error(f"--{k} must be outside the repository")
    from selfcorr.errors import SelfCorrError

    try:
        return _act(a)
    except (SelfCorrError, ValueError, OSError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


def _time(text: str):
    from datetime import datetime

    t = datetime.fromisoformat(text)
    if t.tzinfo is None:
        raise argparse.ArgumentTypeError("a time is given with its zone")
    return t


def _storage(a: argparse.Namespace) -> int:
    from selfcorr.validation.technical import storage_check as SC

    if a.verify_marker is not None:
        report = SC.verify_marker(a.verify_marker, a.sha256)
        good = report["unchanged"]
        print(report["shows"])
    else:
        done = SC.check_storage(a.target, thorough=True, lasting=True)
        report, good = done.record(), not done.problems
        print("\n".join([f"filesystem {done.filesystem.get('type')}, {done.filesystem.get('free_bytes')} bytes free", *(
            f"  {'pass' if v == 'pass' else 'FAIL'}  {k}" + ("" if v == "pass" else f": {v}") for k, v in done.results.items()),
            "COMPATIBLE" if good else "INCOMPATIBLE: it must not hold the accounting or the evidence", f"scope: {SC.SCOPE}"]))
        if good and a.leave_marker:
            m = SC.leave_marker(a.target)
            report["marker"] = {"file": m.name, "sha256": SC.digest_of(m)}
            print(f"marker {m}\nsha256 {report['marker']['sha256']}")
    if a.out is not None:
        _write(a.out, "storage.json", report)
    return 0 if good else 1


def _environment(a: argparse.Namespace) -> int:
    from selfcorr.validation.technical import environment as E
    from selfcorr.validation.technical.preflight import cpu_facts, software_identity

    spec, facts = E.load_environment(), _device() if a.inspect_machine else cpu_facts()
    software = software_identity(facts.driver, facts.details)
    problems = E.environment_problems(spec, software, {"device": facts.device})
    print("\n".join([f"specification {spec.sha256}", *(f"  {k}: {v}" for k, v in {**software, "device": facts.device}.items()), "differences and open entries:", *(
        f"  - {x}" for x in problems or ["none"])]))
    if a.out is not None:
        _write(a.out, "environment.json", {"document": "tv-environment-check/1", "specification_sha256": spec.sha256, "software": software, "device": facts.device,
                                           "device_memory_bytes": facts.memory_bytes, "installed": E.installed_packages(spec), "resolved_dependencies": E.resolved_dependencies(),
                                           "problems": problems})
    return 1 if problems else 0


def _model(a: argparse.Namespace) -> int:
    from selfcorr.config.registry import Registry
    from selfcorr.validation.technical import artifacts as F
    from selfcorr.validation.technical.fixture import load_manifest

    m = load_manifest()
    report = F.verify_files(F.load_artifacts(), Registry.load().model(m.subject_model), a.model_dir, a.tokenizer_dir, m.prompt_template)
    print("\n".join([f"{report['repository']} @ {report['revision']}", *(
        f"  {x['state']:<12} {x['role']}: {x['name'] or 'named by the index'}; expected {x['expected_sha256'] or x['expected_git_blob_sha1'] or 'UNRESOLVED'}, "
        f"observed {x['observed_sha256'] or 'nothing'}" for x in report["files"]),
        f"specification of the publisher: {report['specification']}; local files: {report['local'].replace('_', ', ')}", "VERIFIED" if report["verified"] else "NOT VERIFIED", *(
        f"  - {x}" for x in report["problems"])]))
    r = report["reading"]
    if r["files"]:
        print(f"read and hashed {r['files']} model files: {r['bytes']} bytes in {r['seconds']} s, {r['megabytes_per_second'] or 'unknown'} MB/s ({r['unit']})\n"
              f"  this covers {r['covers']}\n  it does not show {r['does_not_show']}")
    if a.out is not None:
        _write(a.out, "model_files.json", report)
    return 0 if report["verified"] else 1


def _transport(mapping):
    """The production request; a test replaces it."""
    from selfcorr.validation.technical.provider import HttpsTransport

    return HttpsTransport(mapping)


def _provider(a: argparse.Namespace) -> int:
    from datetime import datetime, timezone

    from selfcorr.validation.technical import provider as P

    mapping = P.load_documented()
    report = {"document": "tv-provider-mapping/1", "status": "documented, compared with no real answer", "mapping": mapping.model_dump(mode="json"),
              "reviewed_binding": P.load_binding() is not None, "permits": []} if a.pod is None else P.inspect_pod(
        mapping, a.pod, _transport(mapping), lambda: datetime.now(timezone.utc))
    print(json.dumps(report, indent=1, sort_keys=True))
    if a.out is not None:
        _write(a.out, "provider.json", report)
    if a.pod is not None and report["identity"]["state"] != "matches":
        print("UNVERIFIED: the answer does not name the Pod in a recognizable way", file=sys.stderr)
        return 1
    return 0


def _act(a: argparse.Namespace) -> int:
    if a.command in ("check-storage", "check-environment"):
        return _storage(a) if a.command == "check-storage" else _environment(a)
    if a.command in ("verify-model", "inspect-provider"):
        return _model(a) if a.command == "verify-model" else _provider(a)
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
    if a.command == "reconcile":
        done = WF.reconcile(inputs, a.account, report_ref=a.report, ended_at=a.ended_at, released_at=a.released_at,
                            billed_minor_units=a.billed_minor_units, stopped_minor_units_per_hour=a.stopped_minor_units_per_hour, final=a.final)
        print(json.dumps(done, indent=1, sort_keys=True))
        return 0
    if a.command == "open-account":
        print(json.dumps(WF.open_account(inputs, a.account, report_ref=a.report, hourly_minor_units=a.minor_units_per_hour), indent=1, sort_keys=True))
        return 0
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
