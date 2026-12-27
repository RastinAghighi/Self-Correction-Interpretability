"""Computational instrumentation semantics (M7-D12; D-298; preserves D-157 and reuses
:class:`~selfcorr.contracts.compute.ComputeMeasurement`).

* **Status.** :class:`Measured` is ``measured``, ``estimated`` (method and assumptions required), ``unknown`` or
  ``not_applicable``; only the first two carry a value - an unknown is never zero. Units, scope, method, environment,
  configuration digest, timing boundary, warm-up and synchronization method, instrumentation mode and provenance are
  explicit. :func:`from_compute_measurement` adapts the existing D-157 records unchanged.
* **Categories.** Research-development expenditure (generation, capture, storage, verification, annotation,
  adjudication, dataset preparation, classifier / SAE / intervention development, research evaluation) is separate
  from inference-time cost (model execution, boundary detection, detector / SAE evaluation, intervention application,
  extra forwards and tokens, transfers, runtime memory). :func:`deployment_overhead` refuses research categories
  (durable research activation capture is never deployment overhead of an online detector).
* **Aggregation.** :func:`aggregate` refuses duplicates, mixed units, mixed categories and mixing ``not_applicable``
  with values; any unknown makes the total unknown; any estimate makes it estimated. Overlapping timers are never
  summed as elapsed wall time: :func:`elapsed_union` measures the union of intervals and :func:`naive_sum` refuses
  overlapping spans.
* **Overhead.** :func:`overhead` derives ``T1 - T0``, ``(T1 - T0) / T0``, ``N1 - N0`` and ``(N1 - N0) / N0`` only for
  compatible conditions (same model / hardware / dtype configuration, population and workload kind); zero or unknown
  denominators are explicit. Fixed-workload profiling isolates direct detector / intervention cost; free-running
  comparisons also include behavioural length changes; the two are never conflated.
* **Future analyses.** :func:`incremental_cost_per_correct` returns a value only for a compatible comparison with a
  positive improvement; zero improvement, regression and cost-saving cases are explicit. :func:`check_compute_matched`
  never infers equal compute from equal tokens or attempts. :class:`ParetoObservation` keeps accuracy and cost
  metrics separate: there is no scalarization and no frontier computation.

Nothing here obtains or invents prices; monetary amounts require a source and date (D-129). CPU fixture timings are
never presented as GPU measurements.

M7.1 (C10, refined D-302 - owner-approved; D-314):

* **D-157 records are preserved** unchanged, and so is their own ``cost_scope`` (kept in ``environment``). The M7
  category is assigned on top: natural research generation, durable capture, transfer, storage and verification are
  research-development; online detection, intervention and additional inference metrics are classified by the purpose
  their record declares (``inference_time`` -> inference category; ``research_development`` -> the corresponding
  development category); a measurement whose purpose cannot be determined from its metric, subject and scope is
  ``unresolved`` - never deployment overhead and never silently research. :func:`deployment_overhead` and
  :func:`overhead` refuse research and unresolved measurements themselves.
* **Monetary evidence** keeps its currency (the unit IS the currency code), price source, estimation basis, hardware,
  scope and subject. Different currencies are never aggregated (no exchange-rate conversion exists here).
* **Additivity.** :func:`aggregate` sums one quantity of one additive unit only; rates, ratios and throughputs
  (``ratio``, ``bytes_per_second``, ``*_per_*``) are refused.
* **Fixed workload.** A ``fixed_workload`` comparison needs the same declared ``workload_id`` in both conditions,
  measured equal generated-token counts and the same timing boundary; equal tokens alone never establish an identical
  workload.
* **Outcomes.** ``0 <= correct <= evaluated``; a paired comparison needs pairing evidence (the same
  ``pairing_sha256``, question membership and counts on both sides) - otherwise the status is ``unpaired`` and no
  ratio is reported.

M7.3 (F1; D-320): :attr:`Measured.aggregation_basis` states what a value totals or averages over
(:data:`AGGREGATION_BASES`: ``population_total`` over the condition's evaluation population, or the arithmetic mean
per question / attempt / batch / token). It is explicit evidence, never inferred from free text, units, equal values,
workload ids or configuration hashes, and ``None`` means *not established* (never a total). D-157 records carry no
such field, so :func:`from_compute_measurement` takes it from the caller. :func:`overhead` compares latency and
generated tokens only between values with the same stated basis, and latencies only with the same measurement scope
(or the same stated timing boundary); no conversion between bases exists.
"""

from __future__ import annotations

from typing import Literal, Mapping, Optional, Sequence

from pydantic import Field, JsonValue, model_validator

from ..contracts.base import ContractModel
from ..errors import SafetyGateError

Status = Literal["measured", "estimated", "unknown", "not_applicable"]
RESEARCH_CATEGORIES = ("natural_generation", "activation_capture", "storage_and_verification", "annotation",
                       "human_adjudication", "dataset_retrieval_and_preparation", "classifier_development",
                       "sae_development", "intervention_development", "research_evaluation")
INFERENCE_CATEGORIES = ("model_execution", "causal_boundary_detection", "detector_evaluation", "sae_evaluation",
                        "intervention_application", "additional_model_forwards", "additional_generated_tokens",
                        "transfer_and_synchronization", "runtime_memory")
UNRESOLVED = "unresolved"                 # purpose not determinable: excluded from deployment accounting
NON_ADDITIVE_UNITS = ("ratio", "bytes_per_second", "interventions_per_token")


# M7.1-R3 (D-319): quantity roles of the D-157 metric names (no general physical-unit system)
TIME_UNITS = ("seconds", "gpu_seconds")
TIME_QUANTITIES = ("wall_clock_latency", "prefill_duration", "decode_duration", "gpu_execution_time",
                   "activation_capture_overhead", "activation_transfer_overhead", "classifier_monitoring_overhead",
                   "temporal_context_overhead", "intervention_overhead", "sae_execution_overhead")
TOKEN_QUANTITY, TOKEN_UNIT = "generated_tokens", "tokens"
PEAK_QUANTITIES = ("peak_cpu_memory", "peak_gpu_memory")       # maxima: never summed or differenced as cost
COST_BASES = ("population_total", "per_question", "per_token", "per_batch", "rate")
AGGREGATION_BASES = COST_BASES + ("per_attempt",)              # M7.3-F1 (D-320): basis of one measured value


def is_additive(unit: str) -> bool:
    return unit not in NON_ADDITIVE_UNITS and "_per_" not in unit


class InstrumentationRefused(SafetyGateError):
    pass


class Measured(ContractModel):
    measurement_key: str = Field(min_length=1)       # identity of THIS measurement (duplicates are refused)
    quantity: str = Field(min_length=1)
    status: Status
    value: Optional[float] = None
    unit: str = Field(min_length=1)
    category: str
    scope: str = Field(min_length=1)
    method: Optional[str] = None                     # e.g. "perf_counter", "counter", "derived", "cuda_event"
    assumptions: list[str] = []
    environment: dict[str, JsonValue] = {}
    config_sha256: Optional[str] = None              # model / hardware / dtype / batch configuration
    timing_boundary: Optional[str] = None
    warmup: Optional[str] = None
    synchronization: Optional[str] = None
    instrumentation: Literal["counter", "timer", "profiler", "derived", "external"] = "counter"
    device_kind: Optional[Literal["cpu", "gpu", "unknown"]] = None
    currency: Optional[str] = None                   # monetary quantities: the unit IS this currency code
    price_source: Optional[str] = None
    estimation_basis: Optional[str] = None
    hardware: Optional[dict[str, JsonValue]] = None
    subject: Optional[str] = None
    aggregation_basis: Optional[Literal[AGGREGATION_BASES]] = None   # type: ignore[valid-type]  # M7.3-F1 (D-320)
    provenance: str = ""

    @model_validator(mode="after")
    def _check(self) -> "Measured":
        if self.category not in RESEARCH_CATEGORIES + INFERENCE_CATEGORIES + (UNRESOLVED,):
            raise ValueError(f"unknown expenditure category {self.category!r}")
        if self.currency is not None and self.unit != self.currency:
            raise ValueError("a monetary quantity's unit is its currency code")
        if self.currency is not None and self.status in ("measured", "estimated") and not self.price_source:
            raise ValueError("a monetary amount states its price source")
        if self.status in ("unknown", "not_applicable") and self.value is not None:
            raise ValueError("unknown and not-applicable quantities carry no value (never zero)")
        if self.status in ("measured", "estimated") and self.value is None:
            raise ValueError("measured and estimated quantities carry a value")
        if self.status == "estimated" and (not self.method or not self.assumptions):
            raise ValueError("an estimate states its method and assumptions")
        if self.status == "measured" and self.instrumentation == "timer" and not self.method:
            raise ValueError("a measured timing states its timing method")
        if self.status == "measured" and self.unit.endswith("seconds") and self.device_kind == "gpu" and \
                self.synchronization is None:
            raise ValueError("a GPU timing states its synchronization method")
        return self

    @property
    def scope_kind(self) -> str:
        if self.category == UNRESOLVED:
            return "unresolved"
        return "research_development" if self.category in RESEARCH_CATEGORIES else "inference_time"


COMPUTE_CATEGORY = {"generated_tokens": "natural_generation", "processed_tokens": "natural_generation",
                    "prefill_duration": "natural_generation", "decode_duration": "natural_generation",
                    "excluded_computation": "natural_generation", "activation_capture_overhead": "activation_capture",
                    "activation_transfer_overhead": "activation_capture", "storage_consumption":
                    "storage_and_verification", "storage_write_throughput": "storage_and_verification",
                    "storage_read_throughput": "storage_and_verification"}


SUBJECT_CATEGORY = {"generation_attempt": "natural_generation", "reasoning_trace": "natural_generation",
                    "capture_manifest": "activation_capture", "activation_index": "storage_and_verification"}


INFERENCE_METRIC_CATEGORY = {"intervention_overhead": "intervention_application",
                             "intervention_frequency": "intervention_application",
                             "classifier_monitoring_overhead": "detector_evaluation",
                             "temporal_context_overhead": "detector_evaluation",
                             "sae_execution_overhead": "sae_evaluation"}
# the same metrics measured for a declared research-development purpose
DEVELOPMENT_METRIC_CATEGORY = {"intervention_overhead": "intervention_development",
                               "intervention_frequency": "intervention_development",
                               "classifier_monitoring_overhead": "classifier_development",
                               "temporal_context_overhead": "classifier_development",
                               "sae_execution_overhead": "sae_development"}
RESEARCH_SUBJECT_CATEGORY = {"annotation_batch": "annotation"}


def from_compute_measurement(cm, *, aggregation_basis: Optional[str] = None) -> Measured:
    """Adapt one existing D-157 ``ComputeMeasurement`` (the record is unchanged; its value, quantity kind, unit,
    scope and timing method are carried over). The M7 expenditure category is assigned by METRIC first: the existing
    collection records label generation, capture and storage measurements ``inference_time`` (the cost was incurred
    while generating), but under D-298 natural research generation, durable activation capture and storage are
    research-development expenditure, never deployment overhead. The original D-157 ``cost_scope`` is kept in
    ``environment["d157_cost_scope"]``; detector / SAE / intervention overhead metrics stay inference-time.

    ``aggregation_basis`` is the caller's explicit statement of what the value aggregates over (M7.3, D-320): the
    D-157 record only describes it in its free-text ``measurement_scope``, which is kept as ``scope`` and never
    parsed. Without it the basis stays unestablished."""
    if cm.metric in INFERENCE_METRIC_CATEGORY:        # classified by the purpose the record declares
        cat = (INFERENCE_METRIC_CATEGORY if cm.cost_scope == "inference_time" else
               DEVELOPMENT_METRIC_CATEGORY)[cm.metric]
    else:
        cat = COMPUTE_CATEGORY.get(cm.metric) or SUBJECT_CATEGORY.get(cm.subject_kind)
    if cat is None:                                   # no metric or subject category: research purpose, or unresolved
        cat = (RESEARCH_SUBJECT_CATEGORY.get(cm.subject_kind, "research_evaluation")
               if cm.cost_scope == "research_development" else UNRESOLVED)
    monetary = cm.metric == "monetary_cost"
    currency = cm.cost.currency if monetary and cm.cost is not None else None
    hw = cm.hardware.model_dump(mode="json") if cm.hardware is not None else None
    return Measured(measurement_key=cm.measurement_id, quantity=cm.metric,
                    status=cm.quantity if not monetary else cm.cost.kind,
                    value=cm.value if not monetary else cm.cost.amount,
                    unit=(currency or "currency") if monetary else cm.unit, category=cat,
                    scope=cm.measurement_scope, method=cm.timing_method or (cm.estimation_basis and "estimated"),
                    assumptions=[cm.estimation_basis] if cm.estimation_basis else [],
                    environment={"d157_cost_scope": cm.cost_scope, "d157_unit": cm.unit},
                    config_sha256=cm.execution_config_sha256,
                    instrumentation="timer" if cm.timing_method else "counter",
                    currency=currency, price_source=cm.cost.price_source if monetary and cm.cost else None,
                    estimation_basis=cm.estimation_basis, hardware=hw, subject=f"{cm.subject_kind}:{cm.subject_id}",
                    aggregation_basis=aggregation_basis,
                    provenance=f"{cm.subject_kind}:{cm.subject_id}")


def counter(key: str, quantity: str, value, unit: str, category: str, scope: str, **kw) -> Measured:
    """A lightweight operational counter; ``None`` becomes an explicit unknown."""
    return Measured(measurement_key=key, quantity=quantity, status="measured" if value is not None else "unknown",
                    value=None if value is None else float(value), unit=unit, category=category, scope=scope,
                    method="counter" if value is not None else None, instrumentation="counter", **kw)


def aggregate(values: Sequence[Measured], *, key: str, quantity: str, scope: str) -> Measured:
    if not values:
        raise InstrumentationRefused("nothing to aggregate")
    keys = [v.measurement_key for v in values]
    if len(set(keys)) != len(keys):
        raise InstrumentationRefused("duplicate accounting: the same measurement appears more than once")
    units, cats = {v.unit for v in values}, {v.category for v in values}
    currencies = {v.currency for v in values if v.currency is not None}
    if len(currencies) > 1 or (currencies and any(v.currency is None and v.status != "unknown" for v in values)):
        raise InstrumentationRefused(f"monetary amounts in different currencies {sorted(currencies)} are never "
                                     "aggregated (no exchange-rate conversion exists)")
    if len(units) != 1:
        raise InstrumentationRefused(f"incompatible units {sorted(units)}")
    if len({v.quantity for v in values}) != 1:
        raise InstrumentationRefused(f"different quantities {sorted({v.quantity for v in values})} are not summed")
    if values[0].quantity in PEAK_QUANTITIES:
        raise InstrumentationRefused(f"{values[0].quantity} is a peak (maximum), never a summed quantity")
    if len(cats) != 1:
        raise InstrumentationRefused(f"incompatible expenditure categories {sorted(cats)}")
    unit, cat = units.pop(), cats.pop()
    if not is_additive(unit):
        raise InstrumentationRefused(f"{unit!r} is a rate or ratio: non-additive quantities are never summed")
    sts = {v.status for v in values}
    keep = dict(currency=currencies.pop() if currencies else None,
                environment={"components": len(values),
                             "price_sources": sorted({v.price_source for v in values if v.price_source}),
                             "estimation_bases": sorted({v.estimation_basis for v in values if v.estimation_basis}),
                             "subjects": sorted({v.subject for v in values if v.subject}),
                             "scopes": sorted({v.scope for v in values}),
                             "hardware": [h for h in {content_key(v.hardware): v.hardware for v in values
                                                      if v.hardware is not None}.values()]})
    if keep["currency"] is not None and unit != keep["currency"]:
        keep["currency"] = None
    if "not_applicable" in sts:
        if sts != {"not_applicable"}:
            raise InstrumentationRefused("not-applicable quantities cannot be combined with values")
        return Measured(measurement_key=key, quantity=quantity, status="not_applicable", unit=unit, category=cat,
                        scope=scope, instrumentation="derived", **keep)
    if "unknown" in sts:
        return Measured(measurement_key=key, quantity=quantity, status="unknown", unit=unit, category=cat,
                        scope=f"{scope} ({sum(v.status == 'unknown' for v in values)} unknown component(s))",
                        instrumentation="derived", **keep)
    total = sum(v.value for v in values)
    price = "; ".join(keep["environment"]["price_sources"]) or None
    if "estimated" in sts:
        return Measured(measurement_key=key, quantity=quantity, status="estimated", value=total, unit=unit,
                        category=cat, scope=scope, method="sum of measured and estimated components",
                        assumptions=sorted({a for v in values for a in v.assumptions}) or ["estimated components"],
                        instrumentation="derived", price_source=price, **keep)
    return Measured(measurement_key=key, quantity=quantity, status="measured", value=total, unit=unit, category=cat,
                    scope=scope, method="sum of measured components", instrumentation="derived", price_source=price,
                    **keep)


def content_key(h) -> str:
    import json

    return json.dumps(h, sort_keys=True)


class TimedSpan(ContractModel):
    name: str
    start_ns: int
    end_ns: int

    @model_validator(mode="after")
    def _check(self) -> "TimedSpan":
        if self.end_ns < self.start_ns:
            raise ValueError("a span ends after it starts")
        return self


def _overlapping(spans: Sequence[TimedSpan]) -> bool:
    s = sorted(spans, key=lambda x: x.start_ns)
    return any(b.start_ns < a.end_ns for a, b in zip(s, s[1:]))


def naive_sum(spans: Sequence[TimedSpan]) -> int:
    if _overlapping(spans):
        raise InstrumentationRefused("overlapping (nested or concurrent) timers cannot be summed as elapsed wall time")
    return sum(x.end_ns - x.start_ns for x in spans)


def elapsed_union(spans: Sequence[TimedSpan]) -> int:
    total, cur_s, cur_e = 0, None, None
    for x in sorted(spans, key=lambda x: x.start_ns):
        if cur_e is None or x.start_ns > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = x.start_ns, x.end_ns
        else:
            cur_e = max(cur_e, x.end_ns)
    return total + (cur_e - cur_s if cur_e is not None else 0)


def deployment_overhead(values: Sequence[Measured]) -> list[Measured]:
    bad = [v.measurement_key for v in values if v.scope_kind == "research_development"]
    if bad:
        raise InstrumentationRefused(f"research-development expenditure {bad} is not deployment overhead (e.g. "
                                     "durable research activation capture)")
    unres = [v.measurement_key for v in values if v.scope_kind == "unresolved"]
    if unres:
        raise InstrumentationRefused(f"measurements {unres} have an unresolved purpose: they stay out of deployment "
                                     "accounting until their purpose is established")
    return list(values)


# ------------------------------------------------------------------------------------------------ overhead


class ConditionMeasurement(ContractModel):
    condition: Literal["baseline", "detector_only", "detector_plus_intervention", "fixed_workload_profile"]
    workload: Literal["free_running", "fixed_workload"]
    workload_id: Optional[str] = None             # identity of the exact input workload (fixed-workload profiling)
    population_id: str
    config_sha256: str
    latency: Measured
    generated_tokens: Measured
    detector_evaluations: Optional[Measured] = None
    intervention_applications: Optional[Measured] = None
    extra_forwards: Optional[Measured] = None


class Derived(ContractModel):
    name: str
    status: Literal["defined", "undefined", "unknown"]
    value: Optional[float] = None
    unit: str
    reason: str = ""


def _diff(name, a: Measured, b: Measured, unit: str, relative: bool) -> Derived:
    if a.status not in ("measured", "estimated") or b.status not in ("measured", "estimated"):
        return Derived(name=name, status="unknown", unit=unit, reason="a component is unknown or not applicable")
    if relative:
        if a.value == 0:
            return Derived(name=name, status="undefined", unit=unit, reason="zero baseline denominator")
        return Derived(name=name, status="defined", value=(b.value - a.value) / a.value, unit=unit,
                       reason="estimated component" if "estimated" in (a.status, b.status) else "")
    return Derived(name=name, status="defined", value=b.value - a.value, unit=unit,
                   reason="estimated component" if "estimated" in (a.status, b.status) else "")


_ROLES = ("latency", "generated_tokens", "detector_evaluations", "intervention_applications", "extra_forwards")
_EXECUTION_FIELDS = ("device_kind", "synchronization", "warmup")


def _role_problems(c: ConditionMeasurement) -> list[str]:
    """Each supplied measurement describes the quantity its role claims (M7.1-R3, D-319)."""
    out = []
    lat, tok = c.latency, c.generated_tokens
    if lat.quantity not in TIME_QUANTITIES or lat.unit not in TIME_UNITS:
        out.append(f"{c.condition} latency is {lat.quantity!r} in {lat.unit!r}, not a time quantity")
    if tok.quantity != TOKEN_QUANTITY or tok.unit != TOKEN_UNIT:
        out.append(f"{c.condition} generated-token count is {tok.quantity!r} in {tok.unit!r}, not generated tokens")
    for role in _ROLES[2:]:
        m = getattr(c, role)
        if m is not None and (not is_additive(m.unit) or m.quantity in PEAK_QUANTITIES or m.unit in TIME_UNITS):
            out.append(f"{c.condition} {role} is {m.quantity!r} in {m.unit!r}, not a count")
    return out


def _execution_evidence(baseline: ConditionMeasurement, treated: ConditionMeasurement) -> tuple[list, list]:
    """Contradictions (refused) and gaps (reported) in the measurement-level execution evidence: an outer
    configuration hash never overrides contradictory evidence inside the measurements (M7.1-R3, D-319)."""
    contra, gaps = [], []
    for c in (baseline, treated):
        ms = [m for m in (getattr(c, r) for r in _ROLES) if m is not None]
        for m in ms:
            if m.config_sha256 is not None and m.config_sha256 != c.config_sha256:
                contra.append(f"{c.condition} {m.quantity}: its execution configuration contradicts the condition's")
        hws = {content_key(m.hardware) for m in ms if m.hardware is not None}
        if len(hws) > 1:
            contra.append(f"{c.condition}: its measurements state different hardware")
    a, b = baseline.latency, treated.latency
    if a.hardware is not None and b.hardware is not None:
        if content_key(a.hardware) != content_key(b.hardware):
            contra.append("the latency measurements state different hardware")
    elif (a.hardware is None) != (b.hardware is None):
        gaps.append("hardware stated for one condition only")
    for f in _EXECUTION_FIELDS:
        x, y = getattr(a, f), getattr(b, f)
        if x is not None and y is not None and x != y:
            contra.append(f"different latency {f} ({x!r} / {y!r})")
        elif (x is None) != (y is None):
            gaps.append(f"latency {f} stated for one condition only")
    return contra, gaps


# bases that cannot describe the role's own quantity (seconds are not a rate; tokens per token say nothing)
_INAPPLICABLE_BASES = {"latency": ("rate",), "generated_tokens": ("rate", "per_token")}


def _aggregation_evidence(baseline: ConditionMeasurement, treated: ConditionMeasurement) -> tuple[list, list]:
    """Contradictions / missing evidence (refused) and gaps (reported) in what the compared values aggregate over
    (M7.3-F1, D-320). A value that is unknown needs no basis: nothing is computed from it."""
    contra, gaps = [], []
    for role in _ROLES:
        x, y = getattr(baseline, role), getattr(treated, role)
        if x is None or y is None:
            continue
        a, b = x.aggregation_basis, y.aggregation_basis
        if a is not None and b is not None and a != b:
            contra.append(f"{role}: different aggregation bases ({a} / {b}); no conversion is inferred")
        if role not in _INAPPLICABLE_BASES:              # optional counters: nothing is derived from them
            if (a is None) != (b is None):
                gaps.append(f"{role} aggregation basis stated for one condition only")
            continue
        for c, m in ((baseline, x), (treated, y)):
            if m.aggregation_basis is None and m.status in ("measured", "estimated"):
                contra.append(f"{c.condition} {role}: aggregation basis not stated (scope {m.scope!r} is free text and "
                              "establishes none)")
            elif m.aggregation_basis in _INAPPLICABLE_BASES[role]:
                contra.append(f"{c.condition} {role}: aggregation basis {m.aggregation_basis} does not apply")
    x, y = baseline.latency, treated.latency
    if x.value is not None and y.value is not None and x.scope != y.scope and (
            x.timing_boundary is None or x.timing_boundary != y.timing_boundary):
        contra.append(f"latency measurement scopes differ ({x.scope!r} / {y.scope!r}) without a shared stated timing "
                      "boundary")
    return contra, gaps


def overhead(baseline: ConditionMeasurement, treated: ConditionMeasurement) -> dict:
    problems = []
    if baseline.condition == treated.condition or treated.condition == "baseline":
        problems.append(f"{baseline.condition} -> {treated.condition} is not a permitted overhead comparison")
    problems += _role_problems(baseline) + _role_problems(treated)
    for role in _ROLES[2:]:
        x, y = getattr(baseline, role), getattr(treated, role)
        if x is not None and y is not None and (x.quantity, x.unit) != (y.quantity, y.unit):
            problems.append(f"{role}: {x.quantity!r} in {x.unit!r} vs {y.quantity!r} in {y.unit!r}")
    if baseline.latency.quantity != treated.latency.quantity:
        problems.append(f"latency quantities differ ({baseline.latency.quantity} / {treated.latency.quantity})")
    contra, gaps = _execution_evidence(baseline, treated)
    problems += contra
    contra, more = _aggregation_evidence(baseline, treated)
    problems += contra
    gaps += more
    if baseline.config_sha256 != treated.config_sha256:
        problems.append("different model / hardware / dtype / batch configuration")
    if baseline.population_id != treated.population_id:
        problems.append("different evaluation populations")
    if baseline.workload != treated.workload:
        problems.append("fixed-workload and free-running measurements are not comparable")
    if baseline.latency.unit != treated.latency.unit:
        problems.append("latency units differ")
    for c in (baseline, treated):
        for m in (c.latency, c.generated_tokens):
            if m.scope_kind != "inference_time":
                problems.append(f"{c.condition} {m.quantity} is {m.scope_kind} expenditure ({m.category}), not "
                                "inference-time cost")
    if baseline.latency.timing_boundary != treated.latency.timing_boundary or \
            baseline.latency.method != treated.latency.method:
        problems.append("different timing boundaries or methods")
    if baseline.workload == treated.workload == "fixed_workload":
        if baseline.workload_id is None or baseline.workload_id != treated.workload_id:
            problems.append("a fixed-workload comparison needs the same declared workload identity (equal token "
                            "counts are not evidence of an identical workload)")
        bt, tt = baseline.generated_tokens, treated.generated_tokens
        if bt.status != "measured" or tt.status != "measured" or bt.value != tt.value:
            problems.append("a fixed workload has measured, identical generated-token counts")
    if problems:
        raise InstrumentationRefused("incompatible overhead comparison: " + "; ".join(problems))
    u = baseline.latency.unit
    out = {"absolute_latency_change": _diff("absolute_latency_change", baseline.latency, treated.latency, u, False),
           "relative_latency_overhead": _diff("relative_latency_overhead", baseline.latency, treated.latency,
                                              "ratio", True),
           "absolute_token_change": _diff("absolute_token_change", baseline.generated_tokens,
                                          treated.generated_tokens, "tokens", False),
           "relative_token_change": _diff("relative_token_change", baseline.generated_tokens,
                                          treated.generated_tokens, "ratio", True)}
    out["execution_evidence"] = {"status": "incomplete" if gaps else "consistent", "gaps": gaps}
    out["interpretation"] = ("direct detector/intervention overhead on an identical workload (no behavioural length "
                             "change)" if baseline.workload == "fixed_workload" else
                             "end-to-end observed overhead: includes behavioural changes in generated length and any "
                             "additional execution; not a direct-overhead measurement")
    return out


# ------------------------------------------------------------------------------------------------ future analyses


class EvaluationOutcome(ContractModel):
    condition: str
    question_ids_sha256: str
    evaluated: int = Field(ge=0)
    correct: int = Field(ge=0)
    cost: Measured
    cost_basis: Optional[Literal[COST_BASES]] = None   # type: ignore[valid-type]  # M7.1-R3: what the cost totals
    paired: bool = False
    pairing_sha256: Optional[str] = None          # evidence binding per-question outcomes of a paired design

    @model_validator(mode="after")
    def _check(self) -> "EvaluationOutcome":
        if self.correct > self.evaluated:
            raise ValueError("correct answers cannot exceed the evaluated questions")
        if self.paired != (self.pairing_sha256 is not None):
            raise ValueError("a paired outcome names its pairing evidence (only)")
        return self


class CostEffectiveness(ContractModel):
    status: Literal["defined", "cost_saving_improvement", "no_improvement", "regression", "unknown", "incompatible",
                    "unpaired"]
    value: Optional[float] = None
    unit: Optional[str] = None
    delta_cost: Optional[float] = None
    delta_correct: Optional[int] = None
    reason: str


def incremental_cost_per_correct(baseline: EvaluationOutcome, treated: EvaluationOutcome) -> CostEffectiveness:
    if baseline.question_ids_sha256 != treated.question_ids_sha256 or baseline.evaluated != treated.evaluated:
        return CostEffectiveness(status="incompatible", reason="different question sets or evaluation counts")
    if baseline.cost.unit != treated.cost.unit or baseline.cost.category != treated.cost.category or \
            baseline.cost.currency != treated.cost.currency:
        return CostEffectiveness(status="incompatible", reason="costs in different units, currencies or categories")
    if not is_additive(baseline.cost.unit):
        return CostEffectiveness(status="incompatible", reason="a rate or ratio is not a cost difference")
    # M7.1-R3 (D-319): the same expenditure quantity, totalled over the paired evaluation population
    if baseline.cost.quantity != treated.cost.quantity:
        return CostEffectiveness(status="incompatible", reason=f"different expenditure quantities "
                                 f"({baseline.cost.quantity} / {treated.cost.quantity}) sharing a unit")
    if baseline.cost.quantity in PEAK_QUANTITIES:
        return CostEffectiveness(status="incompatible", reason="a peak (maximum) is not an expenditure")
    if baseline.cost_basis != treated.cost_basis:
        return CostEffectiveness(status="incompatible", reason=f"different aggregation bases ({baseline.cost_basis} "
                                 f"/ {treated.cost_basis}); no conversion is inferred")
    for o in (baseline, treated):                    # M7.3-F1 (D-320): the cost's own stated basis, when it has one
        if o.cost.aggregation_basis is not None and o.cost.aggregation_basis != o.cost_basis:
            return CostEffectiveness(status="incompatible", reason=f"{o.condition}: the cost states aggregation basis "
                                     f"{o.cost.aggregation_basis}, the outcome {o.cost_basis}")
    if baseline.cost_basis != "population_total":
        return CostEffectiveness(status="incompatible", reason=f"aggregation basis {baseline.cost_basis or 'not stated'}"
                                 ": an incremental cost per additional correct answer needs both costs totalled over "
                                 "the paired evaluation population")
    dc = treated.correct - baseline.correct
    if baseline.cost.status not in ("measured", "estimated") or treated.cost.status not in ("measured", "estimated"):
        return CostEffectiveness(status="unknown", delta_correct=dc, reason="a cost is unknown (never zero)")
    dk = treated.cost.value - baseline.cost.value
    if dc == 0:
        return CostEffectiveness(status="no_improvement", delta_cost=dk, delta_correct=0,
                                 reason="zero improvement: the ratio is undefined")
    if dc < 0:
        return CostEffectiveness(status="regression", delta_cost=dk, delta_correct=dc,
                                 reason="fewer correct answers: never reported as a cost-effectiveness ratio")
    if not (baseline.paired and treated.paired and baseline.pairing_sha256 == treated.pairing_sha256):
        return CostEffectiveness(status="unpaired", delta_cost=dk, delta_correct=dc,
                                 reason="no shared pairing evidence: an incremental cost per additional correct answer "
                                        "is reported only for a paired comparison")
    if dk < 0:
        return CostEffectiveness(status="cost_saving_improvement", delta_cost=dk, delta_correct=dc,
                                 unit=baseline.cost.unit, reason="improvement at lower cost (dominant); no ratio")
    return CostEffectiveness(status="defined", value=dk / dc, unit=f"{baseline.cost.unit} per additional correct",
                             delta_cost=dk, delta_correct=dc, reason="paired (shared pairing evidence)")


class ComputeBudget(ContractModel):
    condition: str
    strategy: Literal["baseline", "longer_reasoning", "independent_attempts", "intervention", "token_insertion",
                      "other_test_time_compute"]
    assigned_tokens: Optional[int] = None
    realized_tokens: Measured
    prompt_tokens: Measured
    attempts: int = Field(ge=1)
    model_forwards: Measured
    additional_operations: Measured
    latency: Measured
    aggregate_resource: Optional[Measured] = None
    config_sha256: str
    population_id: str
    answer_aggregation: Optional[str] = None


def check_compute_matched(a: ComputeBudget, b: ComputeBudget, *, criterion: str) -> dict:
    """Whether two conditions are matched on ONE declared, measured criterion. Equal tokens or equal attempts never
    establish equal compute; every other quantity is reported as not established."""
    if criterion not in ("realized_tokens", "model_forwards", "latency", "aggregate_resource"):
        raise InstrumentationRefused(f"unsupported compute-matching criterion {criterion!r}")
    problems = []
    if a.config_sha256 != b.config_sha256:
        problems.append("different model/hardware configuration")
    if a.population_id != b.population_id:
        problems.append("different evaluation populations")
    x, y = getattr(a, criterion), getattr(b, criterion)
    if x is None or y is None or x.status != "measured" or y.status != "measured" or x.unit != y.unit:
        problems.append(f"{criterion} is not measured in the same unit for both conditions")
    matched = not problems and x.value == y.value
    others = [k for k in ("realized_tokens", "model_forwards", "latency", "aggregate_resource", "additional_operations")
              if k != criterion]
    return {"criterion": criterion, "matched_on_criterion": matched, "problems": problems,
            "not_established": others + (["attempts differ"] if a.attempts != b.attempts else []),
            "note": "matching on one criterion is not equal total compute"}


class ParetoObservation(ContractModel):
    """Separately identified correctness and cost measurements of one condition (no scalar score, no frontier)."""

    condition: str
    population_id: str
    config_sha256: str
    metrics: Mapping[str, Measured]
    statistical_evidence: dict[str, JsonValue] = {}

    @model_validator(mode="after")
    def _check(self) -> "ParetoObservation":
        if any(k != v.quantity for k, v in self.metrics.items()):
            raise ValueError("metrics are keyed by their own quantity")
        return self


def generation_counters(trace, measurements: Sequence = ()) -> list[Measured]:
    """Generation counters for ONE accepted trace from its own accounting plus the existing D-157 measurements
    (shared batch timings stay batch-scoped; per-sequence timings are explicitly unknown)."""
    t = trace.trace if hasattr(trace, "trace") else trace
    if getattr(t, "generation_kind", "natural") == "controlled":
        raise InstrumentationRefused("controlled feeds are not counted as natural generation (TV-I2.1)")
    k = t.trace_id
    P = len(t.prompt_token_ids)
    n, e = t.processed_generated_tokens, t.generation_length
    out = [counter(f"{k}:prompt_tokens", "prompt_tokens", P, "tokens", "natural_generation", "prompt tokens"),
           counter(f"{k}:emitted_tokens", "emitted_generated_tokens", e, "tokens", "natural_generation",
                   "emitted generated tokens"),
           counter(f"{k}:processed_positions", "processed_generated_positions", n, "tokens", "natural_generation",
                   "generated tokens fed back through the model (have an original activation)"),
           counter(f"{k}:model_forwards", "model_forwards", (1 + n) if n is not None else None, "forwards",
                   "natural_generation", "one prefill + one decode forward per processed generated token "
                   "(row-level accounting; the batch shares forwards)"),
           counter(f"{k}:batch_size", "batch_size", t.batch_size, "rows", "natural_generation",
                   "physical batch size of the attempt (unknown when not recorded)"),
           Measured(measurement_key=f"{k}:per_sequence_latency", quantity="end_to_end_duration", status="unknown",
                    unit="seconds", category="natural_generation",
                    scope="not individually attributable: measured per shared physical batch only (D-205)")]
    out += [from_compute_measurement(m) for m in measurements]
    return out


def retrieval_counters(counters, *, key: str) -> list[Measured]:
    """Dataset-consumption counters of a retriever (logical vs physical vs decoded bytes kept apart)."""
    d = counters.as_dict()
    cat = "dataset_retrieval_and_preparation"
    out = [counter(f"{key}:{q}", q, d[q], u, cat, s) for q, u, s in (
        ("requested_coordinates", "coordinates", "requested (row, layer) coordinates"),
        ("retrieved_coordinates", "coordinates", "verified coordinates delivered"),
        ("unavailable_coordinates", "coordinates", "coordinates the evidence reports unavailable"),
        ("failed_coordinates", "coordinates", "coordinates without a successful physical delivery (corrupt block, "
                                              "missing or duplicate delivery)"),
        ("requested_logical_bytes", "bytes", "requested logical activation bytes"),
        ("physical_bytes_read", "bytes", "encoded shard bytes read"),
        ("decoded_bytes", "bytes", "decoded block bytes (whole blocks)"),
        ("blocks_read", "blocks", "verified blocks read"),
        ("block_cache_hits", "blocks", "bounded block-cache reuses"),
        ("peak_live_payload_bytes", "bytes", "peak live activation payload (batch + cache + block)"))]
    ra = counters.read_amplification
    out.append(Measured(measurement_key=f"{key}:read_amplification", quantity="read_amplification",
                        status="measured" if ra is not None else "not_applicable", value=ra, unit="ratio",
                        category=cat, scope="decoded bytes / requested logical bytes", method="derived" if ra is not None
                        else None, instrumentation="derived"))
    out.append(Measured(measurement_key=f"{key}:batch_construction_seconds", quantity="batch_construction_time",
                        status="measured" if counters.timed_seconds is not None else "unknown",
                        value=counters.timed_seconds, unit="seconds", category=cat,
                        scope="retrieval wall time (instrumented runs only)",
                        method="perf_counter" if counters.timed_seconds is not None else None,
                        instrumentation="timer", device_kind="cpu"))
    return out

