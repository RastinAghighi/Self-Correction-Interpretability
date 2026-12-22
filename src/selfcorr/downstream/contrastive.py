"""Reproducible training-only contrastive populations (M7-D7; D-293).

A :class:`ContrastivePopulation` freezes positive and negative membership taken from ONE training dataset view of the
task-specific observation set - so task-specific negatives are preserved exactly as eligibility defined them (P3 and
P5 negatives stay conditioned on an active error; nothing is replaced by directly correct traces). It records task,
horizon, annotation selection, population and representation identity, the within-class weighting, the coordinate
space, the sign convention and every exclusion.

Weighted class means are bounded streaming sums in float64 with explicit WITHIN-CLASS weight normalization: within
class ``c`` an observation of trace ``t`` has weight ``1 / n_{t,c}`` (``n_{t,c}`` = class-``c`` observations of
``t``), and ``mean_c = SUM w x / SUM w``. The conventional direction is ``d = mean_positive - mean_negative``; an
empty class, non-finite values or a zero norm are refused (no direction is manufactured).

:func:`balance_diagnostics` reports DESCRIPTIVE per-class distributions of the audit covariates (dataset origin,
questions, leakage groups, traces, positions, events, prefix position, causal progress, subtypes, termination,
effective weights), each labelled prefix-available or retrospective-only, with unknown values counted as unknown.
No imbalance threshold is invented; missing covariates never establish balance; this is not causal identification.
A matching policy, when supplied, may name only prefix-available covariates and is recorded together with the
caller's explicitly matched membership; no matching algorithm is selected here.

M7.1 corrections (C2.3, C7; D-306, D-307):

* The population id covers its COMPLETE content; construction re-checks training eligibility independently and
  records the view's membership and observation-content digests. :func:`contrastive_direction` accepts only a FRESH
  stream of exactly the population's view (view id, membership, representation, transformation artifact - a raw
  stream for an original-space population, the declared artifact for a normalized one), without loss weights (the
  within-class weights are the only weights: nothing is weighted twice), and checks that every positive and negative
  member contributed exactly once.
* Diagnostics expose error categories READABLY: each label-subtype field becomes its own covariate
  (``subtype:<field>``, e.g. ``subtype:active_error_types`` for P2), lists are multi-valued categories counted per
  element (``<none>`` for an empty list, distinct from unknown), with raw and within-class weighted frequencies.
  A dictionary value is summarized by its canonical JSON text, never only by a digest. The diagnostics id covers
  their content and the observation set; :func:`check_reviewable` recomputes the diagnostics from the population and
  observation set and refuses an empty, forged, unrelated or incomplete record.
"""

from __future__ import annotations

import math
from typing import Literal, Optional, Sequence

from pydantic import Field, JsonValue, ValidationInfo, model_validator

from ..contracts.base import ContractModel, Record, register_record
from ..contracts.common import NonNegStrictInt, PosStrictInt, RecordProvenance, Sha256Hex
from ..contracts.research import PolicyRef
import json

from ..errors import SafetyGateError
from ..storage.ids import artifact_id, content_digest
from ._ids import build_record, id_pending, record_content_id
from .observations import (ObservationRefused, membership_digest, require_training, revalidated,
                           view_observations)
from .readiness import M7_AUTHORIZATION, Authorization, require_m7_operation

WITHIN_CLASS_TRACE_BALANCED = PolicyRef(policy_id="within-class-trace-balanced", policy_version="v0-provisional",
                                        provisional=True, params={"w": "1/n_{t,c}", "mean": "sum w x / sum w"})
PREFIX_COVARIATES = frozenset({"dataset_origin", "canonical_question_id", "leakage_group_id", "difficulty",
                               "prefix_position", "causal_progress_anchor_ordinal"})


class ContrastiveRefused(SafetyGateError):
    pass


@register_record
class ContrastivePopulation(Record):
    schema_name: Literal["contrastive_population"] = "contrastive_population"
    schema_version: Literal[1] = 1

    contrastive_id: str = Field(pattern=r"^dcpop_[0-9a-f]{24}$")
    view_id: str
    view_membership_sha256: Sha256Hex
    view_observations_sha256: Sha256Hex
    observation_set_id: str
    population_id: str
    population_kind: str
    annotation_selection_id: str
    task: str
    horizon_tokens: Optional[PosStrictInt] = None
    representation_id: str
    coordinate_space: str                              # "original_resid_post" | "normalized:<dnorm id>"
    normalization_id: Optional[str] = None
    positive_ids: list[str]
    negative_ids: list[str]
    positive_sha256: Sha256Hex
    negative_sha256: Sha256Hex
    counts: dict[str, NonNegStrictInt]
    weighting: PolicyRef
    sign_convention: Literal["positive_minus_negative"] = "positive_minus_negative"
    exclusions: dict[str, NonNegStrictInt]
    matching_policy: Optional[PolicyRef] = None
    matched: bool = False
    verification_ids_sha256: Sha256Hex
    authorization: Authorization = M7_AUTHORIZATION
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo) -> "ContrastivePopulation":
        if not self.positive_ids or not self.negative_ids:
            raise ValueError("both classes are required")
        if set(self.positive_ids) & set(self.negative_ids):
            raise ValueError("a reference is in one class only")
        if self.positive_sha256 != membership_digest(self.positive_ids) or \
                self.negative_sha256 != membership_digest(self.negative_ids):
            raise ValueError("class membership digests mismatch")
        if self.matched != (self.matching_policy is not None):
            raise ValueError("a matched population names its matching policy (only)")
        if self.coordinate_space != ("original_resid_post" if self.normalization_id is None else
                                     f"normalized:{self.normalization_id}"):
            raise ValueError("the coordinate space is the one of the population's transformation artifact")
        if not id_pending(info) and self.contrastive_id != record_content_id(self, "contrastive_id",
                                                                             "contrastive_population"):
            raise ValueError("contrastive_id is derived from the complete population content")
        return self


def build_contrastive_population(view, obs_set, *, provenance: RecordProvenance, comparison=None, normalization=None,
                                 matching_policy: Optional[PolicyRef] = None,
                                 matched_ids: Optional[Sequence[str]] = None) -> ContrastivePopulation:
    require_m7_operation("offline_downstream_statistics", provenance=provenance)
    try:
        view = require_training(view, obs_set)
    except ObservationRefused as exc:
        raise ContrastiveRefused(f"contrastive populations are constructed from training views only: {exc}") from None
    if (normalization is None) != (view.normalization_id is None) or (
            normalization is not None and normalization.normalization_id != view.normalization_id):
        raise ContrastiveRefused("the coordinate space must be the view's (its normalization artifact)")
    obs = view_observations(view, obs_set, comparison)
    if matching_policy is not None:
        crit = set(matching_policy.params.get("criteria", []))
        retro = sorted(crit - PREFIX_COVARIATES)
        if not crit or retro:
            raise ContrastiveRefused(f"matching criteria must be explicit prefix-available covariates; refused "
                                     f"{retro or 'none named'} (retrospective information never matches)")
        if matched_ids is None or not set(matched_ids) <= {o.observation_id for o in obs}:
            raise ContrastiveRefused("a matched population supplies its explicitly matched membership (subset of view)")
        keep = set(matched_ids)
        obs = [o for o in obs if o.observation_id in keep]
    elif matched_ids is not None:
        raise ContrastiveRefused("matched membership without a matching policy")
    pos = [o.observation_id for o in obs if o.label == 1]
    neg = [o.observation_id for o in obs if o.label == 0]
    if not pos or not neg:
        raise ContrastiveRefused(f"an empty class (positives {len(pos)}, negatives {len(neg)}): no contrast is defined")
    data = dict(view_id=view.view_id, view_membership_sha256=view.membership_sha256,
                view_observations_sha256=view.observations_sha256, observation_set_id=obs_set.observation_set_id,
                population_id=view.population_id,
                population_kind=view.population_kind, annotation_selection_id=obs_set.annotation_selection_id,
                task=obs_set.task, horizon_tokens=obs_set.horizon_tokens, representation_id=view.representation_id,
                coordinate_space="original_resid_post" if normalization is None else
                f"normalized:{normalization.normalization_id}", normalization_id=view.normalization_id,
                positive_ids=pos, negative_ids=neg, positive_sha256=membership_digest(pos),
                negative_sha256=membership_digest(neg),
                counts={"positives": len(pos), "negatives": len(neg),
                        "positive_traces": len({o.trace_id for o in obs if o.label == 1}),
                        "negative_traces": len({o.trace_id for o in obs if o.label == 0})},
                weighting=WITHIN_CLASS_TRACE_BALANCED, exclusions=dict(obs_set.exclusions),
                matching_policy=matching_policy, matched=matching_policy is not None,
                verification_ids_sha256=content_digest(sorted({o.verification_id for o in obs})))
    return build_record(ContrastivePopulation, "contrastive_id", "contrastive_population", data, provenance)


def _check_population(pop: ContrastivePopulation, obs_set) -> ContrastivePopulation:
    pop = revalidated(pop)
    if pop.observation_set_id != obs_set.observation_set_id:
        raise ContrastiveRefused("the contrastive population belongs to another observation set")
    known = set(obs_set.by_id())
    if not (set(pop.positive_ids) | set(pop.negative_ids)) <= known:
        raise ContrastiveRefused("the contrastive membership names observations outside its observation set")
    by = obs_set.by_id()
    if any(by[i].label != 1 for i in pop.positive_ids) or any(by[i].label != 0 for i in pop.negative_ids):
        raise ContrastiveRefused("class membership disagrees with the observations' labels")
    return pop


def within_class_weights(pop: ContrastivePopulation, obs_set) -> dict[str, float]:
    by = obs_set.by_id()
    out = {}
    for ids in (pop.positive_ids, pop.negative_ids):
        n: dict = {}
        for i in ids:
            n[by[i].trace_id] = n.get(by[i].trace_id, 0) + 1
        for i in ids:
            out[i] = 1.0 / n[by[i].trace_id]
    return out


@register_record
class ContrastiveDirection(Record):
    schema_name: Literal["contrastive_direction"] = "contrastive_direction"
    schema_version: Literal[1] = 1

    direction_id: str = Field(pattern=r"^dcdir_[0-9a-f]{24}$")
    contrastive_id: str
    population_id: str
    representation_id: str
    layers: list[NonNegStrictInt]
    coordinate_space: str
    sign_convention: Literal["positive_minus_negative"] = "positive_minus_negative"
    vector: list[float]
    positive_mean: list[float]
    negative_mean: list[float]
    l2_norm: float = Field(gt=0)
    class_weight_sums: dict[str, float]
    stream_identity: str
    authorization: Authorization = M7_AUTHORIZATION
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo) -> "ContrastiveDirection":
        if not all(math.isfinite(v) for v in self.vector):
            raise ValueError("non-finite direction")
        if not id_pending(info) and self.direction_id != record_content_id(self, "direction_id", "contrastive_direction"):
            raise ValueError("direction_id is derived from the content")
        return self


def contrastive_direction(pop: ContrastivePopulation, obs_set, stream) -> ContrastiveDirection:
    """Weighted class means over ONE complete pass of ``stream`` (a stream of the population's view, in its
    coordinate space) and ``d = mean_pos - mean_neg``."""
    import torch

    require_m7_operation("offline_downstream_statistics", provenance=pop.provenance)
    pop = _check_population(pop, obs_set)
    if stream.retriever.rep.representation_id != pop.representation_id:
        raise ContrastiveRefused("the stream delivers another representation")
    if stream.view_id != pop.view_id or stream.membership_sha256 != pop.view_membership_sha256:
        raise ContrastiveRefused("the stream is not a stream of the population's own view (another or a "
                                 "dimensionally compatible but unrelated view)")
    if stream.transform_id != pop.normalization_id:
        raise ContrastiveRefused(f"the stream's coordinate space ({stream.transform_id or 'original'}) differs from "
                                 f"the population's ({pop.coordinate_space})")
    if stream.weights is not None:
        raise ContrastiveRefused("contrastive means use their within-class weights only: a stream carrying loss "
                                 "weights would weight observations twice")
    members = set(pop.positive_ids) | set(pop.negative_ids)
    if not members <= set(stream.refs):
        raise ContrastiveRefused("the stream does not cover the contrastive membership")
    stream.require_fresh()
    w = within_class_weights(pop, obs_set)
    seen: set = set()
    pos = set(pop.positive_ids)
    dim = stream.retriever.rep.feature_dim
    S = {1: torch.zeros(dim, dtype=torch.float64), 0: torch.zeros(dim, dtype=torch.float64)}
    W = {1: 0.0, 0: 0.0}
    for b in stream.batches():
        x = b.x.to(torch.float64).reshape(len(b.keys), -1)
        if not torch.isfinite(x).all():
            raise ContrastiveRefused("non-finite activation values")
        for j, k in enumerate(b.keys):
            if k not in members:
                continue
            if k in seen:
                raise ContrastiveRefused(f"{k} delivered twice in one pass")
            seen.add(k)
            c = 1 if k in pos else 0
            S[c] += w[k] * x[j]
            W[c] += w[k]
        del b, x                        # M7.1-R4 (D-318): no consumer reference survives into the next fetch
    stream.require_complete()
    if seen != members:
        raise ContrastiveRefused(f"{len(members - seen)} contrastive member(s) did not contribute: not a complete "
                                 "population pass")
    exp = within_class_weights(pop, obs_set)
    for c, ids in ((1, pop.positive_ids), (0, pop.negative_ids)):
        if not math.isclose(W[c], sum(exp[i] for i in ids), rel_tol=1e-12, abs_tol=1e-12):
            raise ContrastiveRefused("class weight sums differ from the frozen within-class weights")
    if W[1] <= 0 or W[0] <= 0:
        raise ContrastiveRefused("an empty class in the delivered stream")
    mp, mn = S[1] / W[1], S[0] / W[0]
    d = mp - mn
    n = float(d.norm())
    if not math.isfinite(n) or n == 0.0:
        raise ContrastiveRefused("undefined direction (zero or non-finite norm); none is manufactured")
    data = dict(contrastive_id=pop.contrastive_id, population_id=pop.population_id,
                representation_id=pop.representation_id, layers=list(stream.retriever.rep.layers),
                coordinate_space=pop.coordinate_space, vector=d.tolist(), positive_mean=mp.tolist(),
                negative_mean=mn.tolist(), l2_norm=n, class_weight_sums={"positive": W[1], "negative": W[0]},
                stream_identity=stream.identity)
    return build_record(ContrastiveDirection, "direction_id", "contrastive_direction", data, pop.provenance)


# ------------------------------------------------------------------------------------------------ diagnostics


class ClassSummary(ContractModel):
    n: NonNegStrictInt
    unknown: NonNegStrictInt
    weighted_unknown: float = 0.0
    multi_valued: bool = False                       # list values: each element counted (frequencies may sum > n)
    categories: Optional[dict[str, NonNegStrictInt]] = None
    weighted_categories: Optional[dict[str, float]] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    mean: Optional[float] = None
    within_class_weighted_mean: Optional[float] = None


class CovariateSummary(ContractModel):
    name: str
    availability: Literal["prefix", "retrospective", "unavailable", "mixed"]
    positive: ClassSummary
    negative: ClassSummary


@register_record
class BalanceDiagnostics(Record):
    schema_name: Literal["balance_diagnostics"] = "balance_diagnostics"
    schema_version: Literal[1] = 1

    diagnostics_id: str = Field(pattern=r"^dbal_[0-9a-f]{24}$")
    contrastive_id: str = Field(pattern=r"^dcpop_[0-9a-f]{24}$")
    observation_set_id: str = Field(pattern=r"^dobs_[0-9a-f]{24}$")
    structural: dict[str, dict[str, JsonValue]]
    covariates: list[CovariateSummary]
    notes: list[str]
    authorization: Authorization = M7_AUTHORIZATION
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "BalanceDiagnostics":
        if self.diagnostics_id != _diag_id(self):
            raise ValueError("diagnostics_id is derived from the complete diagnostic content")
        return self


def _diag_id(d) -> str:
    get = d.get if isinstance(d, dict) else (lambda k: getattr(d, k))
    covs = [c.model_dump(mode="json") if hasattr(c, "model_dump") else c for c in get("covariates")]
    return artifact_id("balance_diagnostics", {"content": content_digest({
        "contrastive_id": get("contrastive_id"), "observation_set_id": get("observation_set_id"),
        "structural": get("structural"), "covariates": covs, "notes": list(get("notes"))})})


def _category(v) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, dict):                          # readable canonical text (never only a digest)
        return json.dumps(v, sort_keys=True, separators=(",", ":"))
    return json.dumps(v)


def _summary(values, weights) -> ClassSummary:
    known = [(v, w) for v, w in zip(values, weights) if v is not None]
    unknown = len(values) - len(known)
    wunk = sum(w for v, w in zip(values, weights) if v is None)
    if known and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v, _ in known):
        xs = [float(v) for v, _ in known]
        ws = [w for _, w in known]
        return ClassSummary(n=len(values), unknown=unknown, weighted_unknown=wunk, minimum=min(xs), maximum=max(xs),
                            mean=sum(xs) / len(xs),
                            within_class_weighted_mean=sum(x * w for x, w in zip(xs, ws)) / sum(ws))
    multi = any(isinstance(v, list) for v, _ in known)
    cats: dict = {}
    wcats: dict = {}
    for v, w in known:
        items = (v if v else ["<none>"]) if isinstance(v, list) else [v]
        for it in dict.fromkeys(_category(x) for x in items):
            cats[it] = cats.get(it, 0) + 1
            wcats[it] = wcats.get(it, 0.0) + w
    return ClassSummary(n=len(values), unknown=unknown, weighted_unknown=wunk, multi_valued=multi,
                        categories=dict(sorted(cats.items())), weighted_categories=dict(sorted(wcats.items())))


def balance_diagnostics(pop: ContrastivePopulation, obs_set, *, provenance: RecordProvenance) -> BalanceDiagnostics:
    require_m7_operation("offline_downstream_statistics", provenance=provenance)
    obs_set = revalidated(obs_set)
    pop = _check_population(pop, obs_set)
    by = obs_set.by_id()
    meta = {m.observation_id: m for m in obs_set.metadata}
    w = within_class_weights(pop, obs_set)
    classes = {"positive": pop.positive_ids, "negative": pop.negative_ids}
    structural = {}
    for c, ids in classes.items():
        obs = [by[i] for i in ids]
        events = {(o.trace_id, e) for o in obs for e in o.target_event_ids}
        structural[c] = {"positions": len(obs), "traces": len({o.trace_id for o in obs}),
                         "questions": len({o.canonical_question_id for o in obs}),
                         "leakage_groups": len({o.leakage_group_id for o in obs}), "distinct_events": len(events),
                         "effective_weight_sum": sum(w[i] for i in ids)}
    names = list(dict.fromkeys(c.name for m in obs_set.metadata for c in m.covariates))
    covs = []
    for name in names:
        per, avail = {}, set()
        for c, ids in classes.items():
            cv = [meta[i].get(name) for i in ids]
            avail |= {x.availability for x in cv if x is not None and x.availability != "unavailable"}
            per[c] = _summary([x.value if x is not None else None for x in cv], [w[i] for i in ids])
        a = avail.pop() if len(avail) == 1 else ("unavailable" if not avail else "mixed")
        covs.append(CovariateSummary(name=name, availability=a, positive=per["positive"], negative=per["negative"]))
    notes = ["descriptive only: no imbalance threshold is defined and none is applied",
             "unknown counts are unavailable evidence, never evidence of balance",
             "multi-valued categories count each element once per observation: their frequencies can exceed n",
             "retrospective covariates (final length, termination, window status, subtypes, future events) are audit "
             "information only: never features, matching criteria or eligibility conditions",
             "not causal identification"]
    data = dict(contrastive_id=pop.contrastive_id, observation_set_id=obs_set.observation_set_id,
                structural=structural, covariates=covs, notes=notes)
    return BalanceDiagnostics(diagnostics_id=_diag_id(data), provenance=provenance, **data)


def check_reviewable(pop: ContrastivePopulation, diagnostics: Optional[BalanceDiagnostics], obs_set) -> None:
    """A contrastive construction can be declared scientifically reviewed only with ITS complete, intact balance
    diagnostics: they are recomputed from the population and its observation set and must match exactly (the
    review itself, and any interpretation of a direction, remain owner decisions after M8)."""
    if diagnostics is None:
        raise ContrastiveRefused("no balance diagnostics are associated with this contrastive construction")
    try:
        diagnostics = revalidated(diagnostics)
    except ValueError as exc:
        raise ContrastiveRefused(f"the balance diagnostics fail their integrity check: {exc}") from None
    if diagnostics.contrastive_id != pop.contrastive_id or diagnostics.observation_set_id != \
            obs_set.observation_set_id:
        raise ContrastiveRefused("the balance diagnostics belong to another contrastive construction")
    expected = balance_diagnostics(pop, obs_set, provenance=diagnostics.provenance)
    if expected.diagnostics_id != diagnostics.diagnostics_id:
        raise ContrastiveRefused("the balance diagnostics are incomplete or differ from the population's evidence")
