"""TV-I2: inspect and propose the TV-1 smoke, or demonstrate execution and qualification on a random-weight model.

    python scripts/tv_bounded_execution.py inspect-tv1 [--out FILE]
    python scripts/tv_bounded_execution.py propose-tv1 --out <new directory outside the repository>
    python scripts/tv_bounded_execution.py demonstrate --out <new directory outside the repository> [--only limits ...]

OFFLINE / SYNTHETIC. ``inspect-tv1`` loads no model and admits nothing: it prints what the first planned stage would run
and what blocks it. ``propose-tv1`` writes the readiness proposal and the metadata
report for review, NOT ADMITTED. ``demonstrate`` uses the production code with a tiny random model that it exports itself, a
disposable signing key and a simulated provider. Neither can start a pretrained execution, and there is no option for it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

SIMULATED = ["model weights (random)", "tokenizer (generated)", "provider clock, bill, notices and shutdown", "signing key",
             "trusted owner directory", "reference work limits of the miniature fixture"]


def _brief(result) -> dict:
    c = result.content
    v = c.get("verification") or {}
    return {"operation": c["operation"], "kind": c["kind"], "regime": c.get("regime"), "result_sha256": result.sha256,
            "sequences": [{k: s.get(k) for k in ("case_id", "run_index", "sequence_index", "successful", "emitted")}
                          for s in c["sequences"]],
            "store": v.get("store"), "execution_problems": v.get("execution"), "blockers": c.get("blockers"),
            "control": c.get("control"), "comparisons": c.get("comparisons"), "suffix": c.get("suffix"),
            "coverage": ((c.get("evidence") or {}).get("coverage") or {}).get("status"), "interruption": c.get("interruption"),
            "failure": c.get("failure"), "reused_forwards": c.get("reused_forwards"), "peak_host_bytes": c.get("peak_host_bytes"),
            "reference_method_status": c.get("reference_method_status")}


def _refused(ask) -> str:
    from selfcorr.errors import SelfCorrError

    try:
        ask()
    except SelfCorrError as exc:
        return f"refused: {type(exc).__name__}: {str(exc)[:300]}"
    raise SystemExit("a demonstration that must be refused was accepted")


def execution(root: Path) -> dict:
    """A-D: the smoke in planned order, then controlled feeds, the long decode in miniature and RP11."""
    from selfcorr.testing.tv_execution_world import SyntheticCampaign

    w = SyntheticCampaign(root, dtype="float32")
    runners = w.run_smoke()
    out = {"A natural and D references": {c: [_brief(x) for x in r.successful(c)] for r in runners for c in r.document.case_ids}}
    ids = ["solo-pad-cal-64", "cache-free-pad-cal-64", "solo-pad-cal-128", "cache-free-pad-cal-128", "padding-cal-half",
           "extension-cal-uninterrupted", "cache-free-extension-cal", "extension-cal-live"]
    r = w.execution("fed", ids, origin="controlled_incremental_feed")
    out["B controlled feeds and C isolated references"] = {c: [_brief(x) for x in r.run_case(c)] for c in ids}
    out["C batch rows against their solo twins"] = [r.compare_twin("padding-cal-half", 0), r.compare_twin("padding-cal-half", 1),
                                                    r.compare_twin("extension-cal-live", 0)]
    r.close()
    r = w.execution("long", [w.supplement.supplement_id], origin="controlled_incremental_feed")
    out["long decode in miniature"] = [_brief(x) for x in r.run_supplement(*w.streams)]
    r.close()
    r = w.execution("rp11", [w.calibration.calibration_id])
    out["RP11, one sequence"] = _brief(r.run_calibration(0, w.prompts["tv1-pro-1"].token_ids))
    r.close()
    out["campaign"] = r.ledger.report()
    return out


def recovery(root: Path) -> dict:
    """E: interruptions, one retry, and what is refused."""
    from selfcorr.testing.tv_execution_world import SyntheticCampaign

    class Killed(BaseException):
        pass

    case, out = "natural-tv1-ari-1", {}

    def world(name):
        return SyntheticCampaign(root / name, dtype="float32")

    def run_and_kill(w, point, notice, **kw):
        def fault(name):
            if name == point:
                w.provider.seconds += 1
                if notice:
                    w.provider.report(notice, f"sim-{len(w.provider.notices) + 1}")
                raise Killed
        r = w.execution("main", [case], fault=fault, **kw)
        r.recover()
        try:
            r.run_case(case)
        except Killed:
            r.ledger._session = None                   # what the end of the process does
        return r.ledger.report()

    w = world("retry")
    first = run_and_kill(w, "generated", "process_interrupted")
    second = run_and_kill(w, "stored", "hardware_fault", take_over="demonstration")
    r = w.execution("main", [case], take_over="demonstration")
    out["interrupted twice"] = {"after the first": first, "after the retry": second, "recovered": r.recover(),
                                "third attempt": _refused(lambda: r.run_case(case)), "final": r.ledger.report()}
    w = world("continued")
    run_and_kill(w, "published", None)
    r = w.execution("main", [case], take_over="demonstration")
    out["ended after publication"] = {"recovered": r.recover(), "again": _refused(lambda: r.run_case(case)),
                                      "final": r.ledger.report()}
    w = world("unknown")
    run_and_kill(w, "generated", None)
    r = w.execution("main", [case], take_over="demonstration")
    out["ended without a provider notice"] = {"recovered": r.recover(), "again": _refused(lambda: r.run_case(case)),
                                              "final": r.ledger.report()}
    return out


def qualification(root: Path) -> dict:
    """TV-I2.3: a labelled miniature plan from approved criteria to derived verdicts: supported, restricted, none, corrected, stale."""
    from selfcorr.testing import tv_qualification_world as M
    from selfcorr.testing.m8_authorization import revoke
    from selfcorr.validation.technical import qualification as Q
    from selfcorr.validation.technical import reconciliation as RC

    def told(w, q):
        states = RC.open_incidents(w.source(), RC.evidence_of(w.source()), w.log, _trust(w), now=w.provider.now())
        return {"verdict": q.verdict.model_dump(mode="json"), "verdict_sha256": q.sha256, "label": q.label,
                "checks": [c.model_dump(mode="json") for c in q.checks if c.status not in ("pass", "inapplicable")],
                "incidents": json.loads(RC.incident_report(states)[0])["incidents"], "accounting": q.accounting}

    out: dict = {}
    w = M.MiniatureCampaign(root / "positive").complete()
    q = w.qualify()
    w.decide("accept_qualification", Q.acceptance_subject(q))
    out["1 supported synthetic scope"] = {**told(w, q), "machine": json.loads(q.machine()), "report": q.markdown(),
                                          "decisions": [d.model_dump(mode="json") for d in w.log], "storage": RC.storage_account(w.source())}
    out["1 supported synthetic scope"]["retention"] = {k: v for k, v in RC.retention_plan(
        w.source(), decisions=w.log, trust=_trust(w), now=w.provider.now()).items() if k != "files"}
    bad = M.MiniatureCampaign(root / "failed").complete(defect=M.numerical_defect(0.05))
    out["2 failed obligation in one cell: restricted"] = told(bad, bad.qualify())
    open_ = M.MiniatureCampaign(root / "open").complete(defect=M.numerical_defect(0.01))
    out["3 open investigation in one cell: restricted"] = told(open_, open_.qualify())
    i = out["3 open investigation in one cell: restricted"]["incidents"][0]["incident_id"]
    invalid = RC.proposal_for(open_.source(), i, "scope_exclusion")["subject"].model_copy(update={"campaign_id": "tvc-another"})
    open_.decide("dispose_finding", invalid)
    out["4 authentic decision about something else"] = told(open_, open_.qualify())
    good = bad.successor(root / "corrected", commit="c" * 40).complete()
    out["5 later pass without a decision"] = told(good, good.qualify())
    for s in RC.open_incidents(good.source(), RC.evidence_of(good.source())):
        good.dispose(s.incident.incident_id, "resolve_failure")
    out["6 corrected implementation and evidence-bound decision"] = {**told(good, good.qualify()),
                                                                     "decisions": [d.model_dump(mode="json") for d in good.log]}
    revoke(good.trust, decisions=[d.decision.reconciliation_id for d in good.log if d.decision.kind == "resolve_failure"])
    out["7 the same decision after its revocation"] = told(good, good.qualify())
    w = M.MiniatureCampaign(root / "shared")
    w.approve_criteria()
    w.calibrate()
    w.approve_calibration()
    w.stage("qualification-natural", ["natural-tv1-ari-2", "cache-free-tv1-ari-2"], operation=M.QUALIFICATION, origin=M.NATURAL,
            defect=M.numerical_defect(0.05, rows=1))
    w.batch_qualification()
    out["8 failure that every cell depends on: none"] = told(w, w.qualify())
    return out


def _trust(w):
    from selfcorr.authorization.trust import load_synthetic_trust

    return load_synthetic_trust(w.trust)


def refusals(root: Path) -> dict:
    """F: nothing loads or runs without its complete authority. G: damaged evidence is found."""
    from datetime import timedelta

    from selfcorr.generation.authority import TechnicalAuthority
    from selfcorr.testing.tv_execution_world import SyntheticCampaign
    from selfcorr.validation.technical import execution as E
    from selfcorr.validation.technical import preflight as F

    case, ref = "natural-tv1-ari-1", "cache-free-tv1-ari-1"
    w = SyntheticCampaign(root, dtype="bfloat16")
    document, authority = w.signed("main", [case, ref, "complete-causal-tv1-ari-1", "natural-tv1-alg-1"])
    observed = w.observe(authority)

    def load(d=document, a=authority, o=observed, where=w.model_dir):
        return F.load_verified_model(a, d, o, where, w.architecture)

    data = document.model_dump(mode="json")
    data = {**data, "version": "tv-execution/1", "execution": {**data["execution"], "purpose": "technical_validation"}}
    real = E.PretrainedExecutionPlan.model_validate(data)
    out = {"F": {
        "no approval": _refused(lambda: load(a=None)),
        "expired approval": _refused(lambda: TechnicalAuthority(
            authority.approval, authority.context, synthetic_trust=w.trust,
            clock=lambda: w.provider.now() + timedelta(days=60)).check()),
        "production identity": _refused(lambda: TechnicalAuthority(authority.approval, authority.context)),
        "synthetic identity on a pretrained document": _refused(lambda: load(d=real)),
        "unresolved environment": _refused(lambda: load(o=None)),
        "another device": _refused(lambda: load(o=observed.model_copy(update={"device": "other"}))),
        "another case list": _refused(lambda: load(d=document.model_copy(update={"case_ids": (case,)}))),
        "a model name instead of verified files": _refused(lambda: load(where=Path("deepseek-ai/DeepSeek-R1-Distill-Llama-8B")))}}
    r = w.execution("main", list(document.case_ids))
    r.run_case(case)
    e = r.establish(case, 0)
    real_establish, r.establish = r.establish, lambda *a, **k: e._replace(kept=[i for i in e.kept if i != 30])
    missing = _brief(r.run_case(ref)[0])
    r.establish = real_establish
    out["G"] = {"a missing original observation": missing, "counted as successful": bool(r.successful(ref)),
                "repeated to replace it": _refused(lambda: r.run_case(ref))}
    p = r.results.directory(e.key) / "result.json"
    p.write_bytes(p.read_bytes() + b" ")
    out["G"]["a changed durable result"] = _refused(lambda: r.establish(case, 0))
    return out


def limits(root: Path) -> dict:
    """TV-1-P2, A-N: the limits of a phase, its sessions, metadata, retries, repairs and provider requirements."""
    from selfcorr.testing import tv_resource_scenarios as Q
    from selfcorr.testing.tv_execution_world import SyntheticCampaign

    base = SyntheticCampaign(root / "base", dtype="float32")
    out = {name: Q.run(base, root, name) for name in Q.SCENARIOS}
    wrong = [k for k, v in out.items() if not (v["as_expected"] and v["conserved_after_a_restart"])]
    if wrong:
        raise SystemExit(f"not as expected: {wrong}")
    return out


DEMONSTRATIONS = {"limits": limits, "execution": execution, "recovery": recovery, "refusals": refusals, "qualification": qualification}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("inspect-tv1")
    a.add_argument("--out", type=Path)
    c = sub.add_parser("propose-tv1", help="the proposal and the metadata report, each for machines and for readers")
    c.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("demonstrate")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--only", nargs="+", choices=sorted(DEMONSTRATIONS), default=list(DEMONSTRATIONS))
    args = ap.parse_args(argv)
    if args.out is not None and args.out.resolve().is_relative_to(ROOT):
        ap.error("the output must be outside the repository")
    if args.command in ("inspect-tv1", "propose-tv1"):
        from selfcorr.validation.technical import plan as P
        from selfcorr.validation.technical.fixture import load_manifest
        from selfcorr.validation.technical.inspection import inspect_smoke, summary
        from selfcorr.validation.technical.reference import HYBRID
        from selfcorr.validation.technical.supplement import load_supplement

        m = load_manifest()
        if args.command == "propose-tv1":
            from selfcorr.validation.technical.proposal import proposal_text, tv1_proposal

            p = tv1_proposal(m, P.build_plan(m, reference_policy=HYBRID), load_supplement(m), storage=ROOT)
            args.out.mkdir(parents=True, exist_ok=True)
            from selfcorr.validation.technical.campaign import approved_campaign
            from selfcorr.validation.technical.resources import approved_resources
            from selfcorr.validation.technical.sizing import metadata_report, metadata_text

            plan, s = P.build_plan(m, reference_policy=HYBRID), load_supplement(m)
            configuration, calibration = approved_campaign(m, plan, s)
            r = metadata_report(plan, s, calibration, approved_resources(m, plan, configuration))
            for name, text in (("tv1_proposal.json", json.dumps(p, indent=1, sort_keys=True) + "\n"), ("tv1_proposal.md", proposal_text(p)),
                               ("tv_metadata_report.json", json.dumps(r, indent=1, sort_keys=True) + "\n"), ("tv_metadata_report.md", metadata_text(r))):
                with open(args.out / name, "x", encoding="utf-8", newline="\n") as f:
                    f.write(text)
            print(f"{p['status']}: {p['scope']['cases']['total']} cases, {len(p['needs'])} open items")
            return 0
        report = inspect_smoke(m, P.build_plan(m, reference_policy=HYBRID), load_supplement(m), storage=ROOT)
        print(summary(report))
        if args.out is not None:
            with open(args.out, "x", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(report, indent=1, sort_keys=True) + "\n")
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            content = DEMONSTRATIONS[name](Path(d) / "w")
        with open(args.out / f"{name}.json", "x", encoding="utf-8", newline="\n") as f:         # never overwrites
            f.write(json.dumps({"banner": "OFFLINE / SYNTHETIC", "simulated": SIMULATED, "what": DEMONSTRATIONS[name].__doc__,
                                **content}, indent=1, sort_keys=True) + "\n")
        print(f"{name}: written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
