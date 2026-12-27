"""The TV-1 smoke as a dry view: what would run, with which bounds, and what blocks it (TV-I2.2).

Read-only. It loads nothing, observes no accelerator, reserves nothing and writes nothing. The blockers are what the
execution path itself answers when it is asked, not a list kept here. Only calibration prompts occur."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

from ...contracts.purpose import ExecutionIdentity
from ...errors import SafetyGateError
from ...storage.ids import content_digest
from . import BANNER
from . import numerics as N
from .accounting import STAGES, admission_items
from .campaign import approved_campaign
from .execution import EnvironmentIdentity, PretrainedExecutionPlan, Workload, authority_problems, execution_problems
from .fixture import FixtureManifest
from .monitor import HostMonitor, missing_safeguards
from .plan import PlannedCase, TechnicalPlan, reference_envelope
from .reference import ReferenceWork
from .supplement import LongDecodeSupplement
from .work import PlannedWork

SMOKE = "TV-1"


def smoke_cases(plan: TechnicalPlan) -> list[PlannedCase]:
    return [c for c in plan.cases if c.phase == SMOKE]


def smoke_references(plan: TechnicalPlan) -> dict[str, ReferenceWork]:
    """Three figures that are never mixed: the planned checkpoints; every prefix, which is what the same obligations cost if
    storage closes blocks early; and that twice, if every reference also had its one conditional retry."""
    regular = sum((ReferenceWork(c.runs * c.reference_forwards, c.runs * c.reference_tokens) for c in smoke_cases(plan) if c.counted),
                  ReferenceWork(0, 0))
    full = sum(reference_envelope(plan, phase=SMOKE).values(), ReferenceWork(0, 0))
    return {"regular": regular, "conservative": full, "conservative_with_one_retry": full + full}


def smoke_documents(m: FixtureManifest, plan: TechnicalPlan) -> dict[str, PretrainedExecutionPlan]:
    """One execution document for each combination that needs its own verified configuration and signature. What only a
    real environment can tell stays unresolved."""
    from ...config.registry import Registry
    from ...generation.prompts import load_generation_config
    from .preflight import architecture_digest
    from .runner import dense_policy

    model = Registry.load().model(m.subject_model)
    if model.architecture is None or model.hf_repo is None or model.revision is None or model.tokenizer_revision is None:
        raise SafetyGateError(f"{m.subject_model} is no pinned pretrained model")
    _, generation = load_generation_config()
    groups: dict[tuple[str, str], list[PlannedCase]] = {}
    for c in smoke_cases(plan):
        if c.operation and c.evidence != "verification" and c.counted:
            groups.setdefault((c.operation, str(c.settings.get("attention", "sdpa"))), []).append(c)
    out = {}
    for (operation, attention), cases in groups.items():
        prompts = max((c.natural_prompt_tokens for c in cases), default=0) or 1
        cap = max((c.sampled_tokens for c in cases), default=0) or 1
        out[f"{operation} / {attention}"] = PretrainedExecutionPlan(
            execution=ExecutionIdentity(purpose="technical_validation", input_origin="natural_sampled"),
            operation=operation, technical_plan_sha256=plan.plan_sha256, case_ids=tuple(sorted(c.case_id for c in cases)),   # type: ignore[arg-type]
            model_id=m.subject_model, model_revision=model.revision, tokenizer_revision=model.tokenizer_revision,
            architecture_sha256=architecture_digest(model.architecture.model_dump(mode="json")),
            generation_config_sha256=generation, capture_config_sha256=content_digest(dense_policy().model_dump(mode="json")),
            numerical_policy_sha256=N.LIMITS.sha256, reference_policy_sha256=plan.checkpoint_policy_sha256,
            workload=Workload(natural_prompt_tokens=prompts, generated_positions=cap, allocated_context=prompts + cap),
            environment=EnvironmentIdentity(attention_backend=attention))
    return out


def inspect_smoke(m: FixtureManifest, plan: TechnicalPlan, supplement: LongDecodeSupplement, *, storage: Path = Path(".")
                  ) -> dict[str, Any]:
    from ...authorization.trust import load_production_trust
    from .preflight import implementation_commit

    cases, (configuration, calibration) = smoke_cases(plan), approved_campaign(m, plan, supplement)
    work = PlannedWork(plan, supplement, calibration, checkpoint_seed=m.checkpoint_seed)
    prompts = sorted({c.case_id.removeprefix("natural-") for c in cases if c.group == "natural"})
    partition = {p.id: p.partition for p in m.prompts}
    held_out = [p for p in prompts if partition[p] != "calibration"]
    if held_out:
        raise SafetyGateError(f"held-out prompts in the smoke: {held_out}")

    def answer(ask) -> list[str]:
        try:
            ask()
        except Exception as exc:  # noqa: BLE001 - the refusal is the answer
            return [str(exc)]
        return []

    documents = smoke_documents(m, plan)
    blockers = {
        "owner identity": answer(load_production_trust),
        "implementation": answer(implementation_commit),
        "resource monitoring": missing_safeguards(HostMonitor(storage), synthetic=False),
        "documents": {k: execution_problems(d, None) + authority_problems(d, None) for k, d in documents.items()},
        "planning items": [f"{i.item}: {i.note}" for i in admission_items(plan, supplement)
                           if i.status == "open" and STAGES[0] in i.blocks]}
    counted = [c for c in cases if c.counted and c.evidence != "verification"]

    def total(field: str, of: Sequence[PlannedCase] = counted) -> int:
        return sum(getattr(c, field) * c.runs for c in of)

    blocked = any(bool(v) for v in blockers.values())
    return {
        "banner": BANNER, "phase": SMOKE, "plan_sha256": plan.plan_sha256, "campaign_configuration_sha256": configuration.sha256,
        "prompts": prompts, "partition": "calibration only; no held-out prompt",
        "cases": {"required": sum(c.requirement == "required" for c in cases), "target": sum(c.requirement == "target" for c in cases),
                  "total": len(cases)},
        "work": {"sampled_tokens": total("sampled_tokens"), "generation_sequences": total("sequences"),
                 "reference_forwards": total("reference_forwards"), "reference_tokens": total("reference_tokens"),
                 "stored_positions": total("stored_positions")},
        "reference_workload": {k: v._asdict() for k, v in smoke_references(plan).items()},
        "assignments": [{
            "case_id": c.case_id, "requirement": c.requirement, "operation": c.operation, "evidence": c.evidence,
            "depends_on": list(c.depends_on), "sequences": c.sequences, "cap": c.sampled_tokens,
            "prompt_tokens_at_most": c.natural_prompt_tokens, "reference_forwards": c.reference_forwards,
            "reference_tokens": c.reference_tokens, "seed": c.settings.get("seed"),
            "obligations": ["same_forward", "storage", "isolated_prefix"] if c.group == "cache_free" else []}
            for c in cases],
        "campaign": {"limits": configuration.allocation.model_dump(mode="json"), "units": work.counts()._asdict()},
        "documents": {k: {"binding_sha256": d.binding_sha256, "cases": len(d.case_ids), "unresolved": d.unresolved}
                      for k, d in documents.items()},
        "blockers": blockers, "admitted": not blocked,
        "note": "an inspection grants nothing; a missing blocker here would still need the owner's signature"}


def summary(report: dict[str, Any], *, limit: Optional[int] = 12) -> str:
    w, c = report["work"], report["cases"]
    lines = [report["banner"], f"{report['phase']}: {c['required']} required + {c['target']} target = {c['total']} cases on "
             f"{', '.join(report['prompts'])}", f"{w['sampled_tokens']} sampled tokens, {w['reference_forwards']} reference "
             f"forwards over {w['reference_tokens']} tokens at the planned checkpoints", "if storage closes blocks early: "
             "{forwards} forwards over {tokens} tokens".format(**report["reference_workload"]["conservative"]), f"admitted: {report['admitted']}"]
    for k, v in report["blockers"].items():
        rows = [f"{d}: {x}" for d, xs in v.items() for x in xs] if isinstance(v, dict) else v
        lines += [f"  [{k}]", *(f"    - {x}" for x in rows[:limit]), *([f"    ... {len(rows) - limit} more"] if limit and
                                                                       len(rows) > limit else [])]
    return "\n".join(lines)
