"""Conservative reference accounting for admission (RC1-RC7), scenario totals and what still blocks which stage.

Blocks that close early no longer make the reference work unbounded: each policy has a finite ceiling, under the
stated :data:`BOUND_ASSUMPTIONS`. That settles one planning question. It admits nothing: every other blocker stands by
itself, and all numbers here are provisional until they are computed again for the final, verified plan.
"""

from __future__ import annotations

from typing import Any, Literal, Optional, Sequence

from ...contracts.base import ContractModel
from ...contracts.common import NonNegStrictInt, Sha256Hex
from ...errors import SafetyGateError, SchemaError
from ...storage.ids import content_digest
from .fixture import FixtureManifest
from .plan import (METADATA_PLANNING_ALLOWANCE, POSITION_BYTES, TechnicalPlan, build_plan, check_plan,
                   complete_forward_memory, equivalence_calibration, reference_envelope)
from .reference import HYBRID, ReferenceWork
from .supplement import LongDecodeSupplement, check_supplement, supplement_workload

BOUND_ASSUMPTIONS = (
    "each distinct prefix of a sequence is recomputed at most once per planned reference run",
    "a reference is reused only for an equal, fully known identity (reuse_problems is empty)",
    "no sequence has a longer prompt or more processed positions than its case plans",
    "every run of a repeated controlled feed has the same token ids",
    "a hybrid case recomputes at most three storage boundaries in isolation and runs one complete forward",
    "a hybrid case has at most two execution-event indices whose place is unknown",
    "no reference is retried")
STAGES = ("TV-1 smoke", "calibration", "TV-4 qualification", "scientific execution")
Stage = Literal["TV-1 smoke", "calibration", "TV-4 qualification", "scientific execution"]
ALL: tuple[Stage, ...] = ("TV-1 smoke", "calibration", "TV-4 qualification", "scientific execution")


def execution_ceiling(once: ReferenceWork, *, repetitions: int, retries: Optional[int]) -> Optional[ReferenceWork]:
    """The ceiling when every forward runs ``repetitions`` times and each run may be retried ``retries`` times.
    ``None`` retries: nobody specified a number, so there is no ceiling (it is not zero)."""
    if type(repetitions) is not int or repetitions < 1 or (retries is not None and (type(retries) is not int or retries < 0)):
        raise SchemaError("repetitions are positive and retries non-negative integers, or not specified")
    if retries is None:
        return None
    n = repetitions * (1 + retries)
    return ReferenceWork(n * once.forwards, n * once.tokens)


# -- the basis of a resource figure (RC6) ------------------------------------------------------------------------------------------


class ResourceBasis(ContractModel):
    """What a resource figure was computed for. ``None``: not established, so the figure is provisional."""

    plan_sha256: Sha256Hex
    fixture_sha256: Sha256Hex
    numerical_policy_sha256: Sha256Hex
    reference_policy_sha256: Sha256Hex
    selected_cases_sha256: Sha256Hex
    multiplicities_sha256: Sha256Hex
    supplement_sha256: Optional[Sha256Hex] = None      # None: the supplement is not part of the figure
    prompt_lengths_sha256: Optional[Sha256Hex] = None
    prefix_composition_sha256: Optional[Sha256Hex] = None
    model_files_sha256: Optional[Sha256Hex] = None
    tokenizer_files_sha256: Optional[Sha256Hex] = None
    execution_configuration_sha256: Optional[Sha256Hex] = None
    reuse_enforced_by: Optional[str] = None            # the runner that applies BOUND_ASSUMPTIONS
    retry_allowance: Optional[NonNegStrictInt] = None
    authorized_plan_id: Optional[str] = None

    @property
    def sha256(self) -> str:
        return content_digest(self.model_dump(mode="json"))

    @property
    def provisional(self) -> list[str]:
        return [k for k, v in self if v is None and k != "supplement_sha256"]


def planning_basis(plan: TechnicalPlan, supplement: Optional[LongDecodeSupplement] = None) -> ResourceBasis:
    return ResourceBasis(
        plan_sha256=plan.plan_sha256, fixture_sha256=plan.fixture_sha256, numerical_policy_sha256=plan.limits_sha256,
        reference_policy_sha256=plan.checkpoint_policy_sha256,
        selected_cases_sha256=content_digest([c.case_id for c in plan.cases if c.counted]),
        multiplicities_sha256=content_digest([[c.case_id, c.warmups, c.repetitions] for c in plan.cases if c.counted]),
        supplement_sha256=supplement.supplement_sha256 if supplement else None)


def basis_problems(priced: ResourceBasis, final: ResourceBasis) -> list[str]:
    """Why a figure computed for ``priced`` cannot support the admission of ``final``."""
    out = [f"stale: {k} changed" for k, v in priced if v != getattr(final, k)]
    return out + [f"provisional: {k} is not established" for k in final.provisional]


def require_current(priced: ResourceBasis, final: ResourceBasis) -> None:
    problems = basis_problems(priced, final)
    if problems:
        raise SafetyGateError("the resource figures have to be computed again: " + "; ".join(problems))


# -- scenarios (RC2) ------------------------------------------------------------------------------------------------------------------

COUNTS = ("natural_prompt_tokens", "controlled_prefix_tokens", "controlled_incremental_tokens", "sampled_tokens",
          "processed_generated_positions", "dense_capture_bytes", "stored_payload_bound_bytes",
          "reference_forwards", "reference_tokens", "reference_forwards_ceiling", "reference_tokens_ceiling",
          "isolated_forwards", "isolated_tokens", "complete_forwards", "complete_tokens", "hidden_state_forwards",
          "hidden_state_tokens")


def _plan_row(plan: TechnicalPlan, tiers: Sequence[str]) -> dict[str, int]:
    cases = [c for c in plan.cases if c.requirement in tiers]

    def total(value, use=lambda c: True) -> int:
        return sum(c.runs * value(c) for c in cases if use(c))

    complete = lambda c: c.settings.get("reference_method") == "complete_causal"             # noqa: E731
    hidden = lambda c: c.group == "hidden_states"                                            # noqa: E731
    single = lambda c: not complete(c) and not hidden(c)                                     # noqa: E731
    ceiling = sum(reference_envelope(plan, tiers).values(), ReferenceWork(0, 0))
    row = {
        "natural_prompt_tokens": total(lambda c: c.natural_prompt_tokens),
        "controlled_prefix_tokens": total(lambda c: c.controlled_prefix_tokens),
        "controlled_incremental_tokens": total(lambda c: c.fed_decode_tokens),
        "sampled_tokens": total(lambda c: c.sampled_tokens),
        "processed_generated_positions": total(lambda c: c.fed_decode_tokens or max(c.sampled_tokens - c.sequences, 0)),
        "dense_capture_bytes": total(lambda c: c.stored_positions * POSITION_BYTES,
                                     lambda c: c.evidence != "storage_technical_payload"),
        "stored_payload_bound_bytes": total(lambda c: c.encoded_bytes),
        "reference_forwards_ceiling": ceiling.forwards, "reference_tokens_ceiling": ceiling.tokens}
    for name, use in (("reference", lambda c: True), ("isolated", single), ("complete", complete),
                      ("hidden_state", hidden)):
        row[f"{name}_forwards"] = total(lambda c: c.reference_forwards, use)
        row[f"{name}_tokens"] = total(lambda c: c.reference_tokens, use)
    return row


def _add(*rows: dict[str, int]) -> dict[str, int]:
    return {k: sum(r.get(k, 0) for r in rows) for k in COUNTS}


def scenarios(m: FixtureManifest, s: LongDecodeSupplement) -> dict[str, Any]:
    """Every scenario from its own source; combined rows are sums. Calculated planning figures, without retries."""
    check_supplement(s, m)
    plans = {"isolated": build_plan(m), "hybrid": build_plan(m, reference_policy=HYBRID)}
    main = ("required", "target")
    base = {k: _add(_plan_row(p, main)) for k, p in plans.items()}
    q = equivalence_calibration(plans["hybrid"])["total"]
    rp11 = _add({"reference_forwards": q["forwards"], "reference_tokens": q["tokens"],                  # type: ignore[index]
                 "reference_forwards_ceiling": q["forwards"], "reference_tokens_ceiling": q["tokens"],  # type: ignore[index]
                 "complete_forwards": q["forwards"], "complete_tokens": q["tokens"]})                   # type: ignore[index]
    w = supplement_workload(s)
    regular, parts, top = w["regular"]["total"], w["regular"]["parts"], w["conservative"]["total"]
    whole = [parts["complete_forwards"], parts["changed_suffix_forwards"]]
    long = _add({
        "controlled_prefix_tokens": w["controlled_prefix_tokens"],
        "controlled_incremental_tokens": w["controlled_incremental_tokens"],
        "processed_generated_positions": w["processed_positions"], "dense_capture_bytes": w["captured_bytes"],
        "stored_payload_bound_bytes": w["stored_payload_bytes"], "reference_forwards": regular["forwards"],
        "reference_tokens": regular["tokens"], "reference_forwards_ceiling": top["forwards"],
        "reference_tokens_ceiling": top["tokens"], "isolated_forwards": parts["isolated_prefixes"]["forwards"],
        "isolated_tokens": parts["isolated_prefixes"]["tokens"], "complete_forwards": sum(x["forwards"] for x in whole),
        "complete_tokens": sum(x["tokens"] for x in whole)})
    rows = {
        "isolated baseline": base["isolated"], "hybrid candidate": base["hybrid"], "RP11 calibration (proposal)": rp11,
        "long-decode supplement (proposal)": long,
        "isolated with both calibrations": _add(base["isolated"], rp11, long),
        "hybrid with both calibrations": _add(base["hybrid"], rp11, long),
        "optional cases, in addition": _add(_plan_row(plans["isolated"], ("optional",))),
        "separately scoped hardware comparison": None}
    a, b = rows["isolated baseline"], rows["hybrid with both calibrations"]
    less = lambda k: round(100 * (1 - b[k] / a[k]), 2)                                        # type: ignore[index]  # noqa: E731
    return {
        "basis": {k: {"sha256": planning_basis(p, s).sha256, "provisional": planning_basis(p, s).provisional}
                  for k, p in plans.items()},
        "rows": rows, "bound_assumptions": list(BOUND_ASSUMPTIONS),
        "notes": {
            "calibrations": "both serve the hybrid candidate; the isolated method alone needs neither",
            "separately scoped hardware comparison": "no case, length or budget is specified; its workload is unknown",
            "ceilings": "for admission; not an expected workload and not a duration",
            "retained_bytes": "no retention or release is planned, so everything stored stays",
            "metadata": f"bound unknown; planning allowance {METADATA_PLANNING_ALLOWANCE} bytes, never a bound",
            "hybrid_net_reduction_percent": {k: less(k) for k in (
                "reference_tokens", "reference_forwards", "reference_tokens_ceiling", "reference_forwards_ceiling")}},
        "unknown_everywhere": {"gpu_seconds": None, "money_minor_units": None, "peak_device_bytes": None,
                               "metadata_bytes": None, "work_of_retries": None},
        "largest_complete_forward_known_bytes": complete_forward_memory(s.starting_context_tokens,
                                                                        s.assigned_caps[-1]).known_total}


# -- admission (RC7) -----------------------------------------------------------------------------------------------------------------


class AdmissionItem(ContractModel):
    item: str
    kind: Literal["planning", "implementation", "measurement", "binding", "authorization", "evidence"]
    status: Literal["bounded", "open"]
    blocks: tuple[Stage, ...]                          # first stages that cannot start without it
    note: str


def admission_items(plan: TechnicalPlan, supplement: Optional[LongDecodeSupplement] = None) -> list[AdmissionItem]:
    """What each stage waits for. A stage never waits for its own result: calibration evidence blocks qualification,
    not the calibration that would produce it."""
    later = ALL[2:]
    rows: list[tuple[str, str, str, tuple[Stage, ...], str]] = [
        ("reference work under early block closure", "planning", "bounded", (),
         "finite ceiling under the stated assumptions; it no longer blocks by itself"),
        ("reference reuse and deduplication enforced at run time", "implementation", "bounded", (),
         "the runner reuses a stored forward only by its complete identity (TV-I2.2, offline)"),
        ("G2 gated pretrained runner", "implementation", "bounded", (),
         "implemented and run offline on random-weight fixtures (TV-I2.2); never run on pretrained files"),
        ("G3 technical-only purpose identity", "implementation", "bounded", (),
         "the runner derives it from the execution document (TV-I2.2)"),
        ("G1 multi-metric qualification gate", "implementation", "bounded", (),
         "derived from committed evidence (TV-I2.3), offline and synthetic only; no real verdict exists"),
        ("reconciliation bound to incident evidence (R7)", "implementation", "bounded", (),
         "derived incidents and evidence-bound decisions (TV-I2.3), with disposable test keys only"),
        ("independent review of the TV-I2 implementation", "authorization", "open", ALL,
         "the items above are implemented and exercised offline only; their acceptance is not this table's"),
        ("GPU time", "measurement", "open", ALL, "an upper limit is approved; no throughput was observed"),
        ("financial cost", "measurement", "open", ALL, "an upper limit is approved; no quoted price"),
        ("provider safeguards", "implementation", "open", ALL,
         "no source of billing, allocation time, external shutdown or interruption notices exists; without one the "
         "ledger admits nothing under the production identity"),
        ("peak device memory", "measurement", "open", ALL,
         "known tensor parts only; the approved free memory (TV-1-P2) protects the smoke, which measures the peak"),
        ("storage metadata bound", "measurement", "open", ALL, "each operation is bounded and the pools are enforced (TV-1-P2); the size of real records was never "
         "measured, and the bound of the whole campaign exceeds its pool"),
        ("real prompt lengths", "binding", "open", ALL, "planned lengths are upper bounds from the text size"),
        ("model and tokenizer files", "binding", "open", ALL, "no file hash was observed"),
        ("composition of the controlled prefixes", "binding", "open", ALL[1:], "to be frozen with verified ids"),
        ("standard boundary", "binding", "open", ALL, "not configured; priced as two indices at an unknown place"),
        ("retry allowance", "binding", "open", ALL, "the campaign ledger applies one automatic retry from the approved reserve; it needs provider notices, and "
         "these figures contain no retry"),
        ("resource figures for the final plan", "binding", "open", ALL, "all present figures are provisional"),
        ("hardware and software environment", "authorization", "open", ALL, "candidates only"),
        ("owner identity", "authorization", "open", ALL, "none is enrolled"),
        ("signed execution authorization", "authorization", "open", ALL, "each stage needs its own"),
        ("owner review after calibration", "authorization", "open", later, "TV-R"),
        ("results of smoke and calibration", "evidence", "open", later, "none exist"),
        ("independent qualification on natural outputs", "evidence", "open", ALL[3:], "none exists"),
        ("scientific readiness gates and pilot authorization", "authorization", "open", ALL[3:], "unchanged")]
    if plan.reference_policy is not None:
        rows.append(("RP11 calibration of the hybrid candidate", "evidence", "open", later,
                     "blocks qualification with the hybrid plan, not the calibration itself"))
    if supplement is not None:
        rows += [("approval of the long-decode supplement", "authorization", "open", ALL[1:2],
                  "a proposal; it concerns only the calibration that uses it"),
                 ("token stream of the supplement", "binding", "open", ALL[1:2],
                  "ids, sufficient length and absence of special tokens need the verified tokenizer")]
    return [AdmissionItem(item=a, kind=b, status=c, blocks=d, note=e) for a, b, c, d, e in rows]         # type: ignore[arg-type]


def admission_status(m: FixtureManifest, plan: TechnicalPlan, supplement: Optional[LongDecodeSupplement] = None
                     ) -> dict[str, Any]:
    check_plan(plan, m)
    items = admission_items(plan, supplement)
    return {"admitted": False, "plan_sha256": plan.plan_sha256, "items": [i.model_dump(mode="json") for i in items],
            "open_by_stage": {s: [i.item for i in items if i.status == "open" and s in i.blocks] for s in STAGES},
            "note": "a planning table; it grants nothing, and an empty column would not either"}
