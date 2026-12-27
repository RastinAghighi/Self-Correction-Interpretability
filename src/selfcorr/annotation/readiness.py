"""Machine-readable annotation readiness gates (Stage 5C, D-130; audited in the Stage 5C verification).

Seven levels, each a list of checks. Every check has an **evidence type**:

* ``implementation``: code and configuration exist and the offline suite passes. Synthetic tests can satisfy
  only these checks.
* ``decision``: a scientific choice is recorded (judge, thresholds, strategy, …). It is ``blocked`` while unset.
* ``empirical``: a validation on real data, hardware or people. It needs a ``passed`` entry in
  ``configs/annotation/validation_status.yaml`` **with a date and a reference to an existing report file**, plus
  any scientific-namespace records the check names. A bare ``passed`` without evidence is an
  ``unsupported_claim`` and does not pass.

Per level the report gives ``implemented``, ``decided`` and ``empirically_validated`` separately (``None`` when the
level has no check of that type), and ``ready`` only when none of them is ``False``. Production annotation additionally needs every level to be ready. Records in the
``test`` namespace or marked synthetic never count as evidence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

import yaml

from ..config.loader import find_config_dir

LEVELS = ("offline_infrastructure", "external_resources", "human_calibration", "judge_development",
          "independent_acceptance", "gpu_deployment", "production_release")


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _scientific(records: Sequence[Any]) -> list:
    return [r for r in records if getattr(getattr(r, "provenance", None), "namespace", None) == "scientific"
            and not r.provenance.synthetic]


class _Evidence:
    def __init__(self, entries: dict, repo_root: Path):
        self.entries, self.root = entries, repo_root

    def status(self, key: str) -> tuple[Optional[bool], str]:
        """(passed?, detail): None = not run, False = failed or unsupported claim."""
        e = self.entries.get(key) or {}
        st = e.get("status")
        if st in (None, "not_run"):
            return None, "not run"
        if st != "passed":
            return False, f"status {st}"
        ref, date = e.get("reference"), e.get("date")
        if not ref or not date:
            return False, "unsupported_claim: 'passed' without a date and a report reference"
        path = self.root / str(ref).split("#", 1)[0]
        if not path.is_file():
            return False, f"unsupported_claim: reference {ref} does not exist"
        return True, f"passed {date} ({ref})"


def _chk(cid: str, evidence: str, ok: Optional[bool], detail: str, decision: Optional[str] = None) -> dict:
    if ok is True:
        status = "pass"
    elif evidence == "decision":
        status = "blocked"
    elif ok is None:
        status = "not_run"
    else:
        status = "unsupported_claim" if detail.startswith("unsupported_claim") else "fail"
    return {"id": cid, "evidence": evidence, "status": status, "detail": detail, "decision": decision}


def readiness_report(*, config_dir: Optional[Path] = None, offline_suite: Optional[dict] = None,
                     calibration_rounds: Sequence = (), adjudications: Sequence = (), freeze_manifest=None,
                     acceptance_runs: Sequence[dict] = (), acceptance_reports: Sequence[dict] = ()) -> dict:
    """``acceptance_runs``: outputs of ``run_benchmark(phase="acceptance")``. ``acceptance_reports`` is accepted for
    backward compatibility but is not evidence (a report alone does not say which frozen configuration ran)."""
    cdir = Path(config_dir or find_config_dir())
    ann = cdir / "annotation"
    prod = _yaml(ann / "production.yaml")
    ev = _Evidence(_yaml(ann / "validation_status.yaml").get("validations", {}), cdir.parent)
    annotation_cfg = _yaml(ann / "annotation.yaml")
    hv = _yaml(ann / "human_validation.yaml")
    esc = _yaml(ann / "escalation.yaml")
    levels: dict[str, list[dict]] = {}

    def emp(cid, key, decision=None, extra_ok: Optional[bool] = True, extra_detail=""):
        ok, detail = ev.status(key)
        if ok and extra_ok is not True:
            ok, detail = (None if extra_ok is None else False), f"{detail}; {extra_detail}"
        return _chk(cid, "empirical", ok, detail, decision)

    def dec(cid, value, detail, decision):
        return _chk(cid, "decision", value is not None and value is not False, detail, decision)

    # 1. offline infrastructure (implementation only)
    from .rubrics import RubricDriftError, verify_rubric

    try:
        verify_rubric(hv["rubric_version"], root=cdir.parent)
        rubric = (True, f"{hv['rubric_version']} registered and unchanged")
    except (RubricDriftError, KeyError, OSError) as exc:
        rubric = (False, str(exc))
    suite_ok = None if offline_suite is None else (offline_suite.get("failed", 1) == 0 and offline_suite.get("passed", 0) > 0)
    levels["offline_infrastructure"] = [
        _chk("configs_present", "implementation",
             all((ann / f).exists() for f in ("annotation.yaml", "human_validation.yaml", "external_resources.yaml",
                                              "rubrics.yaml", "production.yaml", "escalation.yaml", "validation_status.yaml")),
             "annotation configuration files"),
        _chk("rubric_registry_intact", "implementation", *rubric),
        _chk("offline_test_suite", "implementation", suite_ok,
             f"reported {offline_suite}" if offline_suite else "pass the offline suite counts as evidence"),
    ]
    # 2. external resources
    levels["external_resources"] = [
        _chk("adapters_implemented", "implementation", True, "PRM800K, ProcessBench, ReasoningFlow adapters; SPARE unavailable"),
        emp("bounded_real_samples", "external_resource_samples"),
        dec("protected_overlap_policy", None, "provisional 'exclude'; diagnostic use is OPEN", "D-112"),
        emp("near_duplicate_protection", "global_dedup_final_release", "D-069"),
    ]
    # 3. human calibration
    rounds = [r for r in _scientific(calibration_rounds) if r.status == "closed"]
    adjs = _scientific(adjudications)
    levels["human_calibration"] = [
        _chk("workflow_implemented", "implementation", True, "assignment, tasks, store, adjudication, browser page"),
        emp("calibration_round", "human_calibration_round", "D-104", extra_ok=bool(rounds) or None,
            extra_detail=f"{len(rounds)} closed scientific calibration round record(s) supplied"),
        emp("adjudication", "human_adjudication", "D-116", extra_ok=bool(adjs) or None,
            extra_detail=f"{len(adjs)} scientific adjudication record(s) supplied"),
        emp("annotation_tool_usability", "annotation_tool_browser_usability", "D-121"),
        dec("rubric_validated", None, f"{hv.get('rubric_version')} is a development rubric", "D-122"),
    ]
    # 4. judge development
    levels["judge_development"] = [
        _chk("benchmark_runner_implemented", "implementation", True, "factorial runner, metrics, statistics"),
        emp("development_benchmark", "judge_development_benchmark", "D-123"),
        emp("judge_reliability_on_development_data", "judge_development_benchmark", "D-105"),
        dec("judge_selected", prod.get("judge"), "production judge unset", "D-011/D-105"),
        dec("escalation_thresholds", prod.get("escalation_thresholds"), "unset", "D-128"),
        dec("random_audit_rate", esc.get("random_audit_rate"), "unset", "D-128"),
    ]
    # 5. independent acceptance
    sci_manifest = freeze_manifest if freeze_manifest is not None and _scientific([freeze_manifest]) else None
    runs = [r for r in acceptance_runs if r.get("phase") == "acceptance" and sci_manifest is not None
            and r.get("manifest_id") == sci_manifest.manifest_id]
    levels["independent_acceptance"] = [
        _chk("freeze_manifest", "empirical", sci_manifest is not None or (None if freeze_manifest is None else False),
             "scientific freeze manifest" if sci_manifest else "no scientific (non-synthetic) freeze manifest"),
        dec("class_specific_thresholds", prod.get("acceptance_thresholds"), "unset", "D-019"),
        emp("acceptance_run", "independent_acceptance", "D-104", extra_ok=bool(runs) or None,
            extra_detail=f"{len(runs)} acceptance run(s) bound to the scientific freeze manifest"),
    ]
    # 6. GPU deployment
    levels["gpu_deployment"] = [
        emp("tokenizer_parity", "deepseek_tokenizer_parity", "D-108"),
        emp("real_deepseek_generation", "real_deepseek_gpu_generation", "D-043"),
        emp("vllm_detokenization_parity", "vllm_detokenization_parity", "D-108"),
        emp("pretrained_replay_parity", "pretrained_replay_parity", "D-090"),
        emp("judge_deployment", "gpu_judge_deployment", "D-105"),
    ]
    # 7. production release
    # M2: the D-001 dataset-ownership check is retired with the slot architecture (D-133). Its place is taken by the
    # research-role allocation decision (D-138/D-160): production annotation of the primary corpus presupposes an
    # approved, outcome-blind role assignment over a validated master-pool release.
    roles_cfg = _yaml(cdir / "pool" / "research_roles.yaml")
    roles_approved = roles_cfg.get("config_status") == "approved" and roles_cfg.get("runtime_status") == "active"
    ld = annotation_cfg.get("label_derivation", {})
    pilot_unset = [k for k, v in (("anchors", ld.get("anchors")), ("include_incomplete_traces", ld.get("include_incomplete_traces")))
                   if v is None] + [f"{t['task']} horizons" for t in ld.get("tasks", []) if "horizons_tokens" in t and t["horizons_tokens"] is None]
    levels["production_release"] = [
        dec("research_role_allocation", roles_approved or None,
            f"research-role allocation is not approved (configs/pool/research_roles.yaml is "
            f"{roles_cfg.get('config_status')!r})", "D-138/D-160"),
        emp("global_dedup_final_release", "global_dedup_final_release", "D-069"),
        dec("long_context_strategy", prod.get("strategy"), "unset", "D-055/D-125"),
        emp("long_context_validated_against_humans", "long_context_strategy_vs_human", "D-125"),
        dec("reference_condition", prod.get("reference_condition"), "unset", "D-101"),
        dec("pilot_parameters", not pilot_unset or None, f"unset: {pilot_unset}", "D-021/D-023/D-102"),
    ]
    summary = {}
    for i, name in enumerate(LEVELS):
        checks = levels[name]

        def all_pass(kind):   # None = the level has no check of this evidence type
            sel = [c for c in checks if c["evidence"] == kind]
            return None if not sel else all(c["status"] == "pass" for c in sel)

        own = {"implemented": all_pass("implementation"), "decided": all_pass("decision"),
               "empirically_validated": all_pass("empirical")}
        own["ready"] = all(v is not False for v in own.values()) and (
            name != "production_release" or all(summary[n]["ready"] for n in LEVELS[:i]))
        summary[name] = own
    return {"report_version": "annotation-readiness-v2", "levels": levels, "summary": summary,
            "ready": {k: v["ready"] for k, v in summary.items()},
            "production_annotation_allowed": summary["production_release"]["ready"],
            "unsupported_claims": [c["id"] for v in levels.values() for c in v if c["status"] == "unsupported_claim"],
            "blocking_decisions": sorted({c["decision"] for v in levels.values() for c in v
                                          if c["status"] != "pass" and c["decision"]})}


class ProductionBlocked(Exception):
    pass


def require_production_ready(**kw) -> dict:
    rep = readiness_report(**kw)
    if not rep["production_annotation_allowed"]:
        raise ProductionBlocked("production annotation is blocked: " + ", ".join(rep["blocking_decisions"]))
    return rep
