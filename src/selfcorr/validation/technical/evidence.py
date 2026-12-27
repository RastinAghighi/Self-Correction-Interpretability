"""Offline evidence summary of the technical validation, and how its outcomes map onto the existing contracts.

A summary produced here is synthetic. It holds no :class:`~selfcorr.contracts.operation_readiness.GateEvidence`, it
cannot be turned into one that a scientific gate accepts (gates refuse test-namespace and synthetic records), and it
says so in every rendering. Missing evidence is reported as missing.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Literal, Optional, Sequence

from pydantic import Field, field_validator, model_validator

from ...contracts.base import ContractModel
from ...contracts.common import Sha256Hex
from ...errors import SchemaError
from . import BANNER
from .fixture import FixtureManifest
from .plan import BATCH_MATRIX, TechnicalPlan, check_plan, required_coverage

TechnicalStatus = Literal["pass", "fail", "investigate", "undefined", "incomplete", "blocked", "not_run", "inapplicable"]
# (GateEvidence.status, validation.acceptance outcome). Only a pass maps to a pass; an inapplicable check yields no
# gate evidence at all, and its acceptance outcome needs a reason.
CONTRACT_STATES: dict[str, tuple[Optional[str], str]] = {
    "pass": ("passed", "passed"), "fail": ("failed", "failed"),
    # measured, and neither a pass nor a failure: the acceptance vocabulary has no better word than "blocked" (TV-I2.3)
    "investigate": ("not_run", "blocked"), "undefined": ("failed", "failed"), "incomplete": ("not_run", "not_performed"),
    "blocked": ("not_run", "blocked"), "not_run": ("not_run", "not_performed"), "inapplicable": (None, "not_applicable")}
ACCEPTANCE = {"A1": "environment", "A2": "tokenization", "A3": "generation", "A4": "capture", "A5": "numerics",
              "A6": "storage", "A7": "coverage", "A8": "feasibility"}
EVIDENCE = {"E1": "environment", "E2": "model and tokenizer", "E3": "workload", "E4": "generation and capture",
            "E5": "numerical comparisons", "E6": "storage", "E7": "performance and finance",
            "E8": "acceptance and incidents"}
INCIDENTS = {"F1": "authorization", "F2": "environment", "F3": "scientific integrity", "F4": "numerical qualification",
             "F5": "generation", "F6": "isolated capture", "F7": "storage integrity", "F8": "resource",
             "F9": "external interruption", "F10": "evidence", "F11": "coverage", "F12": "performance"}
SEVERITY_ACTIONS = {0: "stop affected work", 1: "reject or suspend the configuration", 2: "pause for reconciliation",
                    3: "record diagnostics"}


# What every configuration must show (shared), and what each batch/context cell must show for itself.
SHARED = {"A1": ("environment",), "A2": ("model_files", "tokenizer", "prompt_lengths"),
          "A3": ("execution_and_termination", "sampler_replay"), "A4": ("same_forward_bits", "coordinate_inventory"),
          "A5": ("activation_numerics", "distribution_numerics"), "A7": ("natural_suite",)}
PER_CELL = (("A3", "execution_and_termination"), ("A4", "same_forward_bits"), ("A5", "activation_numerics"),
            ("A5", "distribution_numerics"), ("A7", "coverage"), ("A8", "device_memory"))
# area of every planned coverage label; batch cells are handled per cell
LABEL_AREAS = {
    "edge": "A3", "padding": "A3", "removal": "A3", "codec": "A6", "writer": "A6", "retrieval": "A6", "recovery": "A6",
    "storage": "A6", "profile": "A8", "non_interference": "A4", "hf_generate_reference": "A3", "greedy_control": "A3",
    "eager_diagnostic": "A5", "prefill_states": "A4", "cache_free_prefix": "A5", "complete_causal_reference": "A5", "solo_reference": "A5",
    "hidden_states_smoke": "A4", "hidden_states_short": "A4", "hidden_states_medium": "A4",
    "intended_configuration": "A4", "owner_review_after_calibration": "A7"}
INTERNAL_LABELS = ("environment", "model_files", "tokenizer", "prompt_lengths", "natural_suite", "smoke_complete",
                   "extension_reference", "optional_hardware")            # shared checks above, or plan bookkeeping
# The only checks that may be inapplicable, fixed here and not by whoever reports them (D-217: an empty expected set).
INAPPLICABLE = {
    "A4:original_activations:single_emission": "a single emission leaves no processed generated position",
    "A4:original_activations:immediate_eos": "an immediate end of sequence leaves no processed generated position"}


class Incident(ContractModel):
    category: Literal[tuple(INCIDENTS)]                                 # type: ignore[valid-type]
    severity: Literal[0, 1, 2, 3]
    summary: str = Field(min_length=1)
    cells: tuple[str, ...] = ()                        # affected batch/context cells; empty: everything
    blocking_rule: Optional[str] = None                # a rule that blocks whatever the severity says
    resolved_by: Optional[str] = None                  # reported only: a reference is a claim, never a resolution

    @field_validator("resolved_by")
    @classmethod
    def _names_something(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not v.strip():
            raise ValueError("an empty reconciliation reference names nothing")
        return v

    @property
    def action(self) -> str:
        return SEVERITY_ACTIONS[self.severity]

    @property
    def blocks(self) -> bool:
        """A diagnostic severity never lifts a blocking rule, and neither does ``resolved_by``. Only an owner-signed
        decision that was verified against the conflicting evidence resolves a failure (D-328), and that happens in
        the readiness evaluation; nothing here can check such a decision for an incident, so the incident blocks."""
        return self.severity < 3 or self.blocking_rule is not None


class Check(ContractModel):
    check: str = Field(min_length=1)                   # stable name inside its area
    area: Literal[tuple(ACCEPTANCE)]                                    # type: ignore[valid-type]
    status: TechnicalStatus
    cell: Optional[str] = None                         # "<context>x<batch>"; None: shared by every configuration
    detail: str = ""
    synthetic: bool = True                             # an offline fixture; never supports a qualification
    needs_real_run: bool = False                       # nothing offline can establish it

    @property
    def check_id(self) -> str:
        return f"{self.area}:{self.check}" + (f"@{self.cell}" if self.cell else "")

    @model_validator(mode="after")
    def _reason(self) -> "Check":
        if self.needs_real_run and self.status not in ("blocked", "not_run"):
            raise ValueError(f"{self.check}: an offline run cannot report an outcome for it")
        if self.status != "pass" and not self.detail:
            raise ValueError(f"{self.check}: a check that did not pass states why")
        return self


class CheckSpec(ContractModel):
    check_id: str
    area: str
    cell: Optional[str] = None
    requirement: Literal["required", "target", "optional"] = "required"
    inapplicable: Optional[str] = None                 # predetermined reason; the only accepted outcome is then that


def qualification_scope(plan: TechnicalPlan, *, miniature: bool = False) -> dict[str, CheckSpec]:
    """Every check the approved plan implies: the shared checks, one per planned coverage label, and those of each cell.
    A label is as binding as the most binding case that covers it. ``miniature``: a small synthetic plan (TV-I2.3) has
    only the labels of its own cases; everything else that the approved tables name is then outside its claim."""
    by_tier = {tier: {x for c in plan.cases if c.requirement == tier for x in c.covers} for tier in ("required", "target")}
    specs = [CheckSpec(check_id=f"{a}:{name}", area=a) for a, names in SHARED.items() for name in names]
    labels = {x for c in plan.cases for x in c.covers}
    if not miniature:
        labels |= {x for v in required_coverage().values() for x in v}
    unknown = {x for x in labels if x.partition(":")[0] not in {*LABEL_AREAS, *INTERNAL_LABELS, "batch"}}
    if unknown:
        raise SchemaError(f"planned coverage without an acceptance area: {sorted(unknown)}")
    for label in sorted(labels):
        area = LABEL_AREAS.get(label.partition(":")[0])
        if area:
            specs.append(CheckSpec(check_id=f"{area}:{label}", area=area, requirement=next(
                (tier for tier, x in by_tier.items() if label in x), "optional")))
        elif label.startswith("batch:"):
            cell = label.removeprefix("batch:")
            specs += [CheckSpec(check_id=f"{a}:{name}@{cell}", area=a, cell=cell) for a, name in PER_CELL]
    specs += [CheckSpec(check_id=k, area=k[:2], inapplicable=why) for k, why in INAPPLICABLE.items()
              if not miniature or f"edge:{k.rpartition(':')[2]}" in labels]
    out = {s.check_id: s for s in specs}
    if len(out) != len(specs) or (not miniature and {s.area for s in specs} != set(ACCEPTANCE)):
        raise SchemaError("the qualification scope is ambiguous or leaves an acceptance area empty")
    return out


class QualificationVerdict(ContractModel):
    """The rule applied to reported checks. It grants nothing: readiness gates and a signed approval decide."""

    verdict: Literal["full", "restricted", "none"]
    plan_sha256: Sha256Hex
    supported_cells: list[str] = []
    reasons: list[str] = []                            # what blocks everything
    unsupported_cells: dict[str, list[str]] = {}       # planned cell -> why it is not covered
    diagnostics: list[str] = []                        # target or optional checks that did not pass
    authorizes_scientific_operation: Literal[False] = False

    @model_validator(mode="after")
    def _consistent(self) -> "QualificationVerdict":
        cells = self.supported_cells
        if len(set(cells)) != len(cells) or set(cells) & set(self.unsupported_cells):
            raise ValueError("a cell is listed once, as supported or as unsupported")
        if self.verdict == "none" and (cells or not self.reasons):
            raise ValueError("a verdict of none supports no cell and says why")
        if self.verdict != "none" and (self.reasons or not cells):
            raise ValueError(f"a {self.verdict} verdict supports at least one cell and has no blocking reason")
        return self


def qualification(plan: TechnicalPlan, manifest: FixtureManifest, checks: Sequence[Check], *,
                  incidents: Sequence[Incident] = (), claimed_cells: Optional[Sequence[str]] = None
                  ) -> QualificationVerdict:
    """What the reported checks support. Membership comes from the plan, never from the report: each planned check must
    be reported exactly once and nothing else may be. A shared defect blocks everything; a defect of one cell blocks
    that cell and the cells compared with it; a target check that did not pass allows no more than ``restricted``.
    ``full`` needs every required and target cell; optional cells may be missing. ``claimed_cells`` only narrows the
    result: ``None`` is the planned scope, an empty claim supports nothing. A plan with a reference method that is not
    qualified qualifies nothing."""
    check_plan(plan, manifest)
    reasons = ["synthetic checks support no qualification"] if any(c.synthetic for c in checks) else []
    if plan.reference_policy is not None:
        reasons.append(f"the reference method {plan.reference_policy.version} is an {plan.reference_policy.status}")
    needed = {f"{context}x{b}" for context, tiers in BATCH_MATRIX.items() for sizes in tiers[:2] for b in sizes}
    return judge(plan, qualification_scope(plan), checks, needed=needed, reasons=reasons, incidents=incidents,
                 claimed_cells=claimed_cells)


def judge(plan: TechnicalPlan, scope: dict[str, CheckSpec], checks: Sequence[Check], *, needed: set[str],
          reasons: Sequence[str] = (), incidents: Sequence[Incident] = (), claimed_cells: Optional[Sequence[str]] = None
          ) -> QualificationVerdict:
    """The one verdict rule (see :func:`qualification`). ``needed``: the cells that ``full`` asks for; ``reasons``: what
    the caller already found to block everything."""
    incidents = [Incident.model_validate(i.model_dump()) for i in incidents]         # a copied record is checked again
    cells = {s.cell: [] for s in scope.values() if s.cell}              # type: dict[str, list[str]]
    reported: dict[str, list[Check]] = {}
    for c in checks:
        reported.setdefault(c.check_id, []).append(c)
    reasons = [*(f"{k}: not part of the planned scope" for k in sorted(set(reported) - set(scope))), *reasons]
    diagnostics: list[str] = []
    complete = True
    for k, spec in scope.items():
        got = reported.get(k, [])
        if len(got) > 1:
            kinds = sorted({c.status for c in got})
            reasons.append(f"{k}: " + (f"conflicting outcomes {kinds}" if len(kinds) > 1 else "reported twice"))
            continue
        status = got[0].status if got else "missing"
        if status == ("inapplicable" if spec.inapplicable else "pass"):
            continue
        why = f"{k}: {status}" + (" but the plan makes it mandatory" if status == "inapplicable" else "")
        (cells[spec.cell] if spec.cell else reasons if spec.requirement == "required" else diagnostics).append(why)
        complete &= bool(spec.cell) or spec.requirement != "target"
    for i in incidents:
        if i.blocks:
            text = f"{i.category} {INCIDENTS[i.category]}: unresolved" + (
                f" (the reference {i.resolved_by!r} is not verified here)" if i.resolved_by else "")
            known = [c for c in i.cells if c in cells]
            if known and len(known) == len(i.cells):
                for c in known:
                    cells[c].append(text)
            else:
                reasons.append(text)
    broken = {c for c, why in cells.items() if why}
    for cell, why in cells.items():
        base = cell.split("x")[0] + "x1"               # the batch-1 reference of the same context
        if cell != base and base in broken:
            why.append(f"its reference cell {base} is not supported")
    supported = [c for c, why in cells.items() if not why]
    if claimed_cells is not None:
        if isinstance(claimed_cells, str):
            raise SchemaError("claimed cells are a sequence of cell names, not one string")
        claimed = Counter(claimed_cells)
        if set(claimed) - set(supported):
            reasons.append(f"claimed without supporting evidence: {sorted(set(claimed) - set(supported))}")
        if max(claimed.values(), default=0) > 1:
            reasons.append(f"claimed more than once: {sorted(c for c, n in claimed.items() if n > 1)}")
        if not claimed:
            reasons.append("the claimed scope is empty")
        supported = [c for c in supported if c in claimed]
    if not supported:                                  # after every filter
        reasons.append("no planned cell is supported")
    missing = {c: why or ["not claimed"] for c, why in cells.items() if c not in supported}
    if reasons:
        return QualificationVerdict(verdict="none", plan_sha256=plan.plan_sha256, reasons=reasons,
                                    unsupported_cells=missing, diagnostics=diagnostics)
    return QualificationVerdict(verdict="full" if complete and needed <= set(supported) else "restricted",
                                plan_sha256=plan.plan_sha256, supported_cells=supported, unsupported_cells=missing,
                                diagnostics=diagnostics)


# The offline demonstration has its own fixed membership; it can never stand for the scope above.
OFFLINE_CHECKS = {
    "A1:environment isolation": False, "A2:pinned tokenizer and rendered prompts": True,
    "A3:inputs, masks, positions, cache rows and termination": False,
    "A3:middle row removed while two rows continue": False, "A3:independent sampler replay": False,
    "A5:transformed distributions": False, "A4:bitwise same-forward comparison after storage read-back": False,
    "A4:built-in hidden states and raw last block": False, "A5:cached against cache-free prefixes": False,
    "A7:reference work within its declared bound": False, "A7:coverage of expected coordinates": False,
    "A8:throughput, memory and cost": True}            # name -> only a real run can establish it
OFFLINE_FAULTS = frozenset({
    "byte_corruption", "shifted_token", "swapped_layer", "swapped_row", "post_norm_substitution", "padding_as_data",
    "missing_coordinate", "terminal_token_stored", "duplicate_stored_coordinate", "missing_inventory",
    "terminal_token_returned", "reseeded_generator"})


class OfflineSummary(ContractModel):
    schema_name: Literal["technical_validation_offline_summary"] = "technical_validation_offline_summary"
    schema_version: Literal[1] = 1
    label: Literal[BANNER] = BANNER                                     # type: ignore[valid-type]
    namespace: Literal["test"] = "test"
    synthetic: Literal[True] = True
    levels_established: dict[str, Literal["offline fixtures only", "unestablished"]] = {
        "1": "offline fixtures only", "2": "unestablished", "3": "unestablished", "4": "unestablished",
        "5": "unestablished"}
    scientific_execution: Literal["NO-GO"] = "NO-GO"
    eligible_as_original_activations: Literal[False] = False
    fixture_sha256: Sha256Hex
    limits_sha256: Sha256Hex
    plan_sha256: Sha256Hex
    environment: dict[str, Any]
    coverage: dict[str, Any]
    checks: list[Check]
    numerics: dict[str, Any]
    sensitivity: dict[str, bool]                       # injected error -> detected
    acceptance_real: dict[str, Literal["not_run"]] = {k: "not_run" for k in ACCEPTANCE}
    evidence_real: dict[str, Literal["not_run"]] = {k: "not_run" for k in EVIDENCE}
    gates: dict[str, dict[str, Any]]
    blockers: list[str]

    @property
    def offline_ok(self) -> bool:
        """The checking code works on the fixture: exactly the fixed checks and faults were reported, each once. Checks
        that need a real run are reported, never counted here."""
        names = [c.check_id for c in self.checks]
        return sorted(names) == sorted(OFFLINE_CHECKS) and set(self.sensitivity) == OFFLINE_FAULTS and \
            all(self.sensitivity.values()) and all(
                c.synthetic and c.needs_real_run == OFFLINE_CHECKS[c.check_id] and (c.needs_real_run or c.status == "pass")
                for c in self.checks)

    def markdown(self) -> str:
        c = self.coverage
        out = [f"# {self.label}", "", f"Offline mechanics: {'pass' if self.offline_ok else 'NOT PASSED'}. This is a test of "
               "the checking code on a random-weight CPU fixture. It says nothing about the subject model.", "",
               "| Area | Check | Offline status | Detail |", "|---|---|---|---|"]
        out += [f"| {x.area} {ACCEPTANCE[x.area]} | {x.check} | {x.status} | {x.detail} |" for x in self.checks]
        out += ["", f"Coordinates: {c['verified']} of {c['expected']} verified; assigned {c['assigned_tokens']}, emitted "
                f"{c['emitted_tokens']}, processed {c['processed_tokens']} generated tokens.", "",
                "Injected errors: " + ", ".join(f"{k} {'detected' if v else 'MISSED'}" for k, v in
                                                self.sensitivity.items()) + ".", "",
                "Levels: " + "; ".join(f"{k} {v}" for k, v in self.levels_established.items()) + ".", "",
                f"Real acceptance areas A1-A8 and evidence E1-E8: not run. Scientific execution: "
                f"{self.scientific_execution}.", "", "Blockers of any real run:", ""]
        out += [f"- {b}" for b in self.blockers]
        return "\n".join(out) + "\n"
