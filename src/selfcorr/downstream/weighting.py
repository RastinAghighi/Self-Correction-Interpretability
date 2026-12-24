"""Statistical weighting and evaluation semantics (M7-D5; D-291).

**Trace-balanced Version 0 training** (provisional, D-249): for trace ``t`` with ``n_t`` eligible observations in the
frozen view, ``w(t,i) = 1 / n_t`` and the intended objective is

    L = (1 / T) * SUM_t [ (1 / n_t) * SUM_i loss(t,i) ]

with ``T`` the number of contributing traces. ``n_t`` and ``T`` come from the FROZEN view membership (task, horizon,
eligibility, representation coverage, comparison coverage) - never from a minibatch, all generated tokens, other tasks
or ineligible anchors. :class:`ObjectiveAccumulator` keeps the global denominator across batches and streaming: a
trace split over several batches never receives a unit weight per batch, and per-batch renormalization is never
applied silently.

The target distribution, observation sampling, loss weighting, class weighting and evaluation weighting are different
things. :func:`effective_influence` composes a sampling scheme with a loss weighting and REFUSES double weighting
(uniform-trace-then-within-trace sampling already gives trace-balanced influence in expectation) and every combination
without approved semantics. No class balancing, question-balanced or event-balanced weighting is implemented: they
fail explicitly (event attribution for overlapping events and negative episodes are unapproved, D-159).

Evaluation: position-balanced versus trace-balanced reporting, and for nonlinear metrics a metric over globally
weighted observations versus the mean of per-trace metrics - never assumed equal. Numerators, denominators, included
observations and undefined cases (e.g. a single-class trace has no within-trace AUROC) are kept; an undefined value is
never replaced by zero. An :class:`EvaluationSpec` must be frozen before results; evaluation of final-evaluation
populations is refused in M7, and no primary metric is selected here.

M7.1 (C1, C2.1; D-304, D-305): :func:`evaluate` establishes that the supplied observations are EXACTLY the frozen
view's membership and content (:func:`~selfcorr.downstream.observations.check_view_members`) - equal score keys and
observation ids are not enough - and refuses non-finite scores. :func:`check_weights` recomputes the table of the
view's declared policy from its complete frozen membership and refuses any table that differs in policy, membership,
any numerical weight, per-trace count, observation count or global denominator (a stale, substituted or edited table
cannot pass under an unchanged policy name).
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Literal, Mapping, Optional, Sequence

from pydantic import Field, JsonValue, field_validator, model_validator

from ..contracts.base import ContractModel, Record, register_record
from ..contracts.common import NonNegStrictInt, RecordProvenance
from ..contracts.research import PolicyRef
from ..errors import ConfigError, SafetyGateError
from ..storage.ids import artifact_id
from .readiness import M7_AUTHORIZATION, Authorization, require_m7_operation

TRACE_BALANCED = PolicyRef(policy_id="trace-balanced-weighting", policy_version="v0-provisional", provisional=True,
                           params={"w": "1/n_t", "n_t": "eligible observations of trace t in the frozen view",
                                   "objective": "(1/T) sum_t (1/n_t) sum_i loss(t,i)"})
POSITION_UNIFORM = PolicyRef(policy_id="position-uniform-weighting", policy_version="v0", provisional=True,
                             params={"w": "1", "objective": "(1/N) sum_i loss(i)"})
UNWEIGHTED = PolicyRef(policy_id="unweighted", policy_version="v0", provisional=False,
                       params={"note": "no statistical weights (SAE or descriptive consumption)"})
KNOWN_WEIGHTINGS = {p.key: p for p in (TRACE_BALANCED, POSITION_UNIFORM, UNWEIGHTED)}
UNAPPROVED = ("question_balanced", "event_balanced", "class_balanced", "inverse_class_frequency")


class UnapprovedWeighting(SafetyGateError):
    pass


def check_weighting(policy: PolicyRef) -> None:
    if policy.policy_id.replace("-weighting", "").replace("-", "_") in UNAPPROVED:
        raise UnapprovedWeighting(f"{policy.policy_id}: no approved semantics (event attribution, negative episodes "
                                  "and class weighting are open decisions); refused rather than approximated")
    if KNOWN_WEIGHTINGS.get(policy.key) != policy:
        raise UnapprovedWeighting(f"unknown weighting policy {policy.key}; implemented: {sorted(KNOWN_WEIGHTINGS)}")


class WeightTable(ContractModel):
    policy: PolicyRef
    weights: dict[str, float]                       # observation id -> global weight
    n_by_trace: dict[str, int]
    traces: NonNegStrictInt                         # T
    observations: NonNegStrictInt
    denominator: float                              # T for trace-balanced, N for position-uniform
    membership_sha256: str

    def weight(self, observation_id: str) -> float:
        return self.weights[observation_id]


def weights_for(observations: Sequence, policy: PolicyRef, *, membership_sha256: str) -> WeightTable:
    """Global weights of a frozen view's observations (``observations`` = its complete membership)."""
    from .observations import membership_digest

    check_weighting(policy)
    if membership_digest([o.observation_id for o in observations]) != membership_sha256:
        raise ConfigError("weights are computed over the COMPLETE frozen view membership (digest mismatch)")
    n: dict[str, int] = {}
    for o in observations:
        n[o.trace_id] = n.get(o.trace_id, 0) + 1
    if policy == TRACE_BALANCED:
        w = {o.observation_id: 1.0 / n[o.trace_id] for o in observations}
        den = float(len(n))
    elif policy == POSITION_UNIFORM:
        w = {o.observation_id: 1.0 for o in observations}
        den = float(len(observations))
    else:
        raise UnapprovedWeighting(f"{policy.key} carries no loss weights")
    return WeightTable(policy=policy, weights=w, n_by_trace=dict(sorted(n.items())), traces=len(n),
                       observations=len(observations), denominator=den, membership_sha256=membership_sha256)


def check_weights(table: WeightTable, view, observations: Sequence) -> WeightTable:
    """``table`` must be exactly the weights of ``view``'s declared policy over its complete frozen membership."""
    from .observations import check_view_members

    canon = check_view_members(view, observations)
    if table.policy != view.weighting:
        raise UnapprovedWeighting(f"the weight table uses {table.policy.key}; the view declares {view.weighting.key}")
    expected = weights_for(canon, view.weighting, membership_sha256=view.membership_sha256)
    if table.model_dump(mode="json") != expected.model_dump(mode="json"):
        raise UnapprovedWeighting("the weight table differs from the view's policy over its frozen membership "
                                  "(numerical weights, per-trace counts, observation count or denominator)")
    return expected


def weights_digest(table: Optional[WeightTable]) -> Optional[str]:
    from ..storage.ids import content_digest

    return None if table is None else content_digest(table.model_dump(mode="json"))


class ObjectiveAccumulator:
    """Global weighted objective over a streamed full pass: ``sum_i w_i loss_i / denominator`` with the GLOBAL
    denominator; refuses duplicates, unknown observations and incomplete passes."""

    def __init__(self, table: WeightTable):
        self.table, self.total, self.seen = table, 0.0, set()

    def add(self, observation_ids: Sequence[str], losses: Sequence[float]) -> None:
        if len(observation_ids) != len(losses):
            raise ConfigError("one loss per observation")
        for i, l in zip(observation_ids, losses):
            if i not in self.table.weights:
                raise ConfigError(f"{i} is not a member of the weighted view")
            if i in self.seen:
                raise ConfigError(f"{i} delivered twice (duplicated observation)")
            if not math.isfinite(float(l)):
                raise ConfigError("non-finite loss")
            self.seen.add(i)
            self.total += self.table.weights[i] * float(l)

    @property
    def complete(self) -> bool:
        return len(self.seen) == self.table.observations

    def value(self) -> float:
        if not self.complete:
            raise ConfigError(f"objective over {len(self.seen)}/{self.table.observations} observations: incomplete "
                              "pass (partial progress is not a completed objective)")
        return self.total / self.table.denominator


SamplingScheme = Literal["full_pass", "uniform_observation", "uniform_trace_then_within_trace"]


def effective_influence(sampling: str, weighting: PolicyRef) -> str:
    """Expected per-observation influence of a sampling scheme combined with a loss weighting."""
    check_weighting(weighting)
    table = {("full_pass", TRACE_BALANCED.key): "trace_balanced",
             ("full_pass", POSITION_UNIFORM.key): "position_balanced",
             ("uniform_observation", POSITION_UNIFORM.key): "position_balanced_in_expectation",
             ("uniform_observation", TRACE_BALANCED.key): "trace_balanced_in_expectation",
             ("uniform_trace_then_within_trace", POSITION_UNIFORM.key): "trace_balanced_in_expectation"}
    if (sampling, weighting.key) == ("uniform_trace_then_within_trace", TRACE_BALANCED.key):
        raise UnapprovedWeighting("double weighting: uniform trace then within-trace sampling is already trace-"
                                  "balanced in expectation; an extra 1/n_t loss weight would down-weight long traces "
                                  "twice")
    out = table.get((sampling, weighting.key))
    if out is None:
        raise UnapprovedWeighting(f"no established semantics for sampling {sampling!r} with {weighting.key}")
    return out


# ------------------------------------------------------------------------------------------------ evaluation

Aggregation = Literal["position_balanced", "trace_balanced_global", "mean_of_trace_metrics"]
FINAL_KINDS = ("natural_final_evaluation", "balanced_final_evaluation")


@register_record
class EvaluationSpec(Record):
    """Versioned evaluation declaration, frozen BEFORE results are examined. The metric name is caller-supplied;
    M7 selects no primary scientific metric."""

    schema_name: Literal["evaluation_spec"] = "evaluation_spec"
    schema_version: Literal[1] = 1

    spec_id: str = Field(pattern=r"^devspec_[0-9a-f]{24}$")
    spec_version: str = Field(min_length=1)
    view_id: str = Field(pattern=r"^dview_[0-9a-f]{24}$")
    population_kind: str
    metric: str = Field(min_length=1)
    aggregation: Aggregation
    weighting: PolicyRef
    nested_balanced: bool = False
    frozen_at: datetime
    notes: dict[str, JsonValue] = {}
    authorization: Authorization = M7_AUTHORIZATION
    provenance: RecordProvenance

    @field_validator("frozen_at")
    @classmethod
    def _aware(cls, v):
        if v.tzinfo is None or v.utcoffset() is None:
            raise ValueError("timestamps must be timezone-aware")
        return v

    @model_validator(mode="after")
    def _check(self) -> "EvaluationSpec":
        if self.nested_balanced != (self.population_kind == "balanced_final_evaluation"):
            raise ValueError("nested_balanced is set exactly for the derived balanced final evaluation (D-162)")
        if self.spec_id != spec_id_of(self):
            raise ValueError("spec_id is derived from the declaration")
        return self


def spec_id_of(s) -> str:
    get = s.get if isinstance(s, dict) else (lambda k: getattr(s, k))
    return artifact_id("evaluation_spec", {k: (get(k).model_dump(mode="json") if hasattr(get(k), "model_dump") else
                                               get(k).isoformat() if isinstance(get(k), datetime) else get(k))
                                           for k in ("spec_version", "view_id", "population_kind", "metric",
                                                     "aggregation", "weighting", "nested_balanced", "frozen_at")})


def freeze_evaluation_spec(view, *, metric: str, aggregation: str, spec_version: str, frozen_at: datetime,
                           provenance: RecordProvenance, notes: Optional[dict] = None) -> EvaluationSpec:
    require_m7_operation("offline_downstream_statistics", provenance=provenance)
    w = TRACE_BALANCED if aggregation in ("trace_balanced_global", "mean_of_trace_metrics") else POSITION_UNIFORM
    data = dict(spec_version=spec_version, view_id=view.view_id, population_kind=view.population_kind, metric=metric,
                aggregation=aggregation, weighting=w,
                nested_balanced=view.population_kind == "balanced_final_evaluation", frozen_at=frozen_at)
    return EvaluationSpec(spec_id=spec_id_of(data), notes=notes or {}, provenance=provenance, **data)


class MetricReport(ContractModel):
    spec_id: str
    metric: str
    aggregation: Aggregation
    value: Optional[float]                    # None = undefined (never zero)
    numerator: Optional[float] = None
    denominator: Optional[float] = None
    included_observations: NonNegStrictInt
    included_traces: NonNegStrictInt
    undefined_traces: list[str] = []          # per-trace metric undefined (e.g. one class only)
    reason: str = ""


def _auroc(scores, labels, weights) -> Optional[tuple[float, float]]:
    """Weighted AUROC as (numerator, denominator) of the pairwise concordance (ties 1/2); None if one class."""
    pos = [(s, w) for s, y, w in zip(scores, labels, weights) if y == 1]
    neg = [(s, w) for s, y, w in zip(scores, labels, weights) if y == 0]
    if not pos or not neg:
        return None
    num = sum(wp * wn * (1.0 if sp > sn else 0.5 if sp == sn else 0.0) for sp, wp in pos for sn, wn in neg)
    den = sum(w for _, w in pos) * sum(w for _, w in neg)
    return num, den


def _mean(values, _labels, weights) -> tuple[float, float]:
    return sum(v * w for v, w in zip(values, weights)), float(sum(weights))


METRICS = {"auroc": _auroc, "weighted_mean": _mean}


def evaluate(spec: EvaluationSpec, view, observations: Sequence, scores: Mapping[str, float], *,
             results_examined_at: datetime) -> MetricReport:
    """Aggregate a caller-supplied per-observation score under the frozen spec (offline mathematics only). The
    observations must be exactly the view's frozen membership (any order)."""
    from .observations import check_view_members, revalidated

    spec, view = revalidated(spec), revalidated(view)
    if view.view_id != spec.view_id:
        raise ConfigError("the evaluation spec was frozen for another view")
    if spec.population_kind != view.population_kind:
        raise ConfigError("the evaluation spec names another population kind than its view")
    if spec.population_kind in FINAL_KINDS or view.purpose == "final_evaluation":
        require_m7_operation("final_scientific_evaluation")
    require_m7_operation("offline_downstream_statistics", provenance=spec.provenance)
    if spec.frozen_at > results_examined_at:
        raise SafetyGateError("the evaluation specification must be frozen before results are examined")
    metric = METRICS.get(spec.metric)
    if metric is None:
        raise ConfigError(f"metric {spec.metric!r} has no implemented aggregation semantics; implemented: "
                          f"{sorted(METRICS)}")
    observations = check_view_members(view, observations)
    ids = [o.observation_id for o in observations]
    if set(ids) != set(scores) or len(scores) != len(ids):
        raise ConfigError("scores must cover exactly the view membership")
    if not all(isinstance(scores[i], (int, float)) and not isinstance(scores[i], bool)
               and math.isfinite(float(scores[i])) for i in ids):
        raise ConfigError("non-finite (or non-numeric) evaluation scores are refused, never aggregated")
    by_trace: dict[str, list] = {}
    for o in observations:
        by_trace.setdefault(o.trace_id, []).append(o)
    n = {t: len(v) for t, v in by_trace.items()}
    base = dict(spec_id=spec.spec_id, metric=spec.metric, aggregation=spec.aggregation,
                included_observations=len(ids), included_traces=len(by_trace))
    if spec.aggregation in ("position_balanced", "trace_balanced_global"):
        w = [1.0 if spec.aggregation == "position_balanced" else 1.0 / n[o.trace_id] for o in observations]
        r = metric([scores[o.observation_id] for o in observations], [o.label for o in observations], w)
        if r is None:
            return MetricReport(value=None, reason="metric undefined on the pooled observations", **base)
        return MetricReport(value=r[0] / r[1] if r[1] else None, numerator=r[0], denominator=r[1], **base)
    vals, undefined = [], []
    for t, obs in sorted(by_trace.items()):
        r = metric([scores[o.observation_id] for o in obs], [o.label for o in obs], [1.0] * len(obs))
        if r is None or not r[1]:
            undefined.append(t)
        else:
            vals.append(r[0] / r[1])
    if not vals:
        return MetricReport(value=None, undefined_traces=undefined, reason="undefined for every trace", **base)
    return MetricReport(value=sum(vals) / len(vals), numerator=sum(vals), denominator=float(len(vals)),
                        undefined_traces=undefined,
                        reason=f"mean over {len(vals)} traces with a defined metric; {len(undefined)} undefined "
                               "(excluded and listed, never scored as zero)", **base)
