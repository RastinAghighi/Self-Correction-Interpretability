"""TV-I1 offline technical validation: plan, coverage matrix, evidence summary and resource reconciliation.

    python scripts/tv_offline_validation.py --out <new directory outside the repository>

OFFLINE / SYNTHETIC. Uses the frozen fixture text, configuration files and a tiny random-weight CPU model. It loads no
pretrained file, opens no connection, sees no GPU and authorizes nothing. The planning files (``hybrid_*`` for the
unqualified reference candidate) are byte-identical between runs. Exit code 0: the offline mechanics passed (never a scientific result).
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _write(path: Path, text: str) -> None:
    with open(path, "x", encoding="utf-8", newline="\n") as f:             # never overwrites
        f.write(text)


def _json(obj) -> str:
    import json

    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path, help="new directory outside the repository")
    out = ap.parse_args(argv).out.resolve()
    if out.is_relative_to(ROOT):
        ap.error("the output directory must be outside the repository")
    if out.exists():
        ap.error("the output directory already exists; earlier evidence is never overwritten")

    from selfcorr.testing.guards import OFFLINE_ENV, block_network
    from selfcorr.testing.tv_fixtures import HIDE_GPU, offline_summary

    os.environ.update({**OFFLINE_ENV, **HIDE_GPU})                         # inherited by any child process
    os.environ.pop("HF_TOKEN", None)
    from selfcorr.testing.tv_reference_fixtures import equivalence_report, nested_regimes
    from selfcorr.validation.technical import BANNER
    from selfcorr.validation.technical.accounting import admission_status, scenarios
    from selfcorr.validation.technical.fixture import load_manifest
    from selfcorr.validation.technical.plan import (admission_blockers, build_plan, check_plan, coverage, reconcile,
                                                    reference_comparison, reference_estimates, resource_notes)
    from selfcorr.validation.technical.reference import CHECKPOINTS, HYBRID
    from selfcorr.validation.technical.supplement import load_supplement, supplement_workload

    def table(estimates):
        return {k: {**e.model_dump(mode="json"), "known_total": e.known_total, "unknown": e.unknown, "fits": e.fits}
                for k, e in estimates.items()}

    def write_plan(prefix: str, plan) -> None:
        """One complete planning set per reference method; the files of the isolated policy keep their names."""
        cover, budget, notes, reference = coverage(plan), reconcile(plan), resource_notes(plan), reference_estimates(plan)
        _write(out / f"{prefix}plan.json", _json(plan.model_dump(mode="json")))
        _write(out / f"{prefix}coverage.json", _json({"label": BANNER, "items": [c.model_dump(mode="json") for c in cover]}))
        rows = [f"| {c.area} | {c.item} | {len(c.planned_cases)} | {', '.join(c.evidence_types)} | "
                f"{'fixtures' if c.offline_evidence else '-'} | not run |" for c in cover]
        _write(out / f"{prefix}coverage.md", "\n".join([
            f"# {BANNER}", "", "| Area | Item | Planned cases | Evidence type | Offline test | Real result |",
            "|---|---|---|---|---|---|", *rows]) + "\n")
        _write(out / f"{prefix}resources.json", _json({
            "label": BANNER, "dimensions": table(budget), "reference_work": table(reference), "notes": notes,
            "blockers": admission_blockers(manifest, plan)}))
        _write(out / f"{prefix}resources.txt", BANNER
               + "\nProvisional planning ceilings; no spending or execution is authorized.\n\n"
               + "\n".join(e.text() for e in budget.values())
               + "\nReference work (no authorization dimension; GPU time depends on it)\n\n"
               + "\n".join(e.text() for e in reference.values())
               + f"\nPrompt work: natural prompts at most {notes['natural_prompt_tokens_bound']} tokens; controlled technical "
                 f"prefixes {notes['controlled_prefix_tokens']} tokens (no natural prompt may be that long)\n"
                 f"Metadata: planning allowance {notes['storage']['metadata_planning_allowance_bytes']} bytes; verified "
                 "bound unknown; the allowance satisfies no admission requirement\n")

    with block_network():
        manifest = load_manifest()
        plan, hybrid = build_plan(manifest), build_plan(manifest, reference_policy=HYBRID)
        for p in (plan, hybrid):
            check_plan(p, manifest)
        comparison, supplement = reference_comparison(manifest), load_supplement(manifest)
        accounting = scenarios(manifest, supplement)
        with tempfile.TemporaryDirectory(prefix="selfcorr-tv-") as tmp:
            summary = offline_summary(Path(tmp) / "store")
            equivalence = equivalence_report(Path(tmp))
            regimes = {t: nested_regimes(Path(tmp) / f"long-{t}", t) for t in ("float32", "bfloat16")}
    out.mkdir(parents=True)
    write_plan("", plan)
    write_plan("hybrid_", hybrid)
    _write(out / "reference_policies.json", _json({"label": BANNER, "policies": {
        "isolated_prefix": {"sha256": CHECKPOINTS.sha256, **CHECKPOINTS.model_dump(mode="json")},
        "hybrid_candidate": {"sha256": HYBRID.sha256, **HYBRID.model_dump(mode="json")}}}))
    _write(out / "reference_comparison.json", _json({"label": BANNER, **comparison}))
    _write(out / "reference_equivalence.json", _json({"label": BANNER, **equivalence}))
    _write(out / "supplement.json", _json({"label": BANNER, "specification": supplement.model_dump(mode="json"),
                                           "workload": supplement_workload(supplement)}))
    _write(out / "supplement_mechanics.json", _json({"label": BANNER, **regimes}))
    _write(out / "resource_accounting.json", _json({"label": BANNER, **accounting}))
    names = [k for k, v in accounting["rows"].items() if v]
    _write(out / "resource_accounting.md", "\n".join([
        f"# {BANNER}", "", "Calculated planning figures; GPU time, cost, peak memory, metadata and retries are unknown.", "",
        "| Quantity | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|",
        *(f"| {q} | " + " | ".join(f"{accounting['rows'][k][q]:,}" for k in names) + " |"
          for q in accounting["rows"][names[0]])]) + "\n")
    _write(out / "admission.json", _json({"label": BANNER, "isolated": admission_status(manifest, plan),
                                          "hybrid": admission_status(manifest, hybrid, supplement)}))
    _write(out / "evidence_summary.json", _json(summary.model_dump(mode="json")))
    _write(out / "evidence_summary.md", summary.markdown())
    print(BANNER)
    print(f"plan {plan.plan_sha256[:16]}: {len(plan.cases)} cases; coordinates {summary.coverage['verified']}/"
          f"{summary.coverage['expected']}; offline mechanics {'pass' if summary.offline_ok else 'NOT PASSED'}")
    print(f"hybrid candidate {hybrid.plan_sha256[:16]} (unqualified): {len(hybrid.cases)} cases; reference mechanics "
          f"{equivalence['mechanics']}")
    long_ok = all(r["mechanics"] == "pass" for r in regimes.values())
    print(f"long-decode supplement {supplement.supplement_sha256[:16]} (proposal): miniature mechanics "
          f"{'pass' if long_ok else 'NOT PASSED'}")
    return 0 if summary.offline_ok and equivalence["mechanics"] == "pass" and long_ok else 1


if __name__ == "__main__":
    sys.exit(main())
