"""Training-only, representation-specific preprocessing (M7-D6; D-292; D-018).

Supported transformations (support is not a normalization comparison, D-159):

* ``identity``;
* ``mean_center``            ``z = x - mu``;
* ``standardize``            ``z = (x - mu) / s`` per dimension (the provisional Version 0 normalization).

Statistics are weighted POPULATION moments over the frozen task-specific training view with its global statistical
weights (trace-balanced by default):

    mu_j  = SUM_i w_i x_ij / SUM_i w_i
    var_j = SUM_i w_i (x_ij - mu_j)^2 / SUM_i w_i

accumulated in float64 by a numerically stable, mergeable streaming update (per batch: weighted mean and centred
second moment; merged with the Chan / West parallel formula), so batch partitions, interleaving and input order agree
with an in-memory reference to floating-point tolerance. Stored activation dtype and bits are never modified; the
float64 output is an explicit downstream computation dtype.

Zero and near-zero variance safeguard (``scale-floor`` v1): the effective scale is
``s_j = max(sqrt(var_j), floor_j)`` with ``floor_j = max(absolute_floor, relative_floor * |mu_j|)``. Both floors are
REQUIRED explicit configuration (no default; fixture values are not scientifically optimal). The relative term guards
dimensions whose variation is below the float rounding scale of a large offset. No dimension is dropped: the artifact
records actual variance, effective scale, floors, floored and exactly-constant dimensions and the policy. Score and
displacement conversions (D-294) use the effective scale actually applied.

Fitting is refused for every non-training view (development validation, calibration, judge acceptance, final
evaluation, protected benchmarks), for members whose research role is not a training role, for an incomplete pass, and
for empty, non-finite or non-positively weighted data. An evaluation consumer applies a frozen artifact
(:func:`apply_normalization`) and can never update it.

M7.1 (C2, D-305, D-306): fitting re-checks training eligibility itself, requires a FRESH stream of exactly the
artifact's view (bound by view id), validates the supplied weights against the view's declared policy and frozen
membership, consumes every member exactly once in its own pass and checks the fitted count and weight sum against the
membership before any artifact exists (an interrupted or failed pass produces none). The artifact records the digest
of the weights actually used. Training statistics apply to compatible held-out views of the SAME representation,
task and horizon (never requiring the training membership); a task- or horizon-specific artifact is never
substituted across tasks or horizons.
"""

from __future__ import annotations

import math
from typing import Literal, Optional

from pydantic import Field, ValidationInfo, model_validator

from ..contracts.base import ContractModel, Record, register_record
from ..contracts.common import NonNegStrictInt, PosStrictInt, RecordProvenance, Sha256Hex
from ..contracts.research import PolicyRef
from ..errors import ConfigError, SafetyGateError
from ._ids import build_record, id_pending, record_content_id
from .readiness import M7_AUTHORIZATION, Authorization, require_m7_operation

from .observations import TRAINING_KINDS, TRAINING_ROLES  # noqa: E402,F401  (re-exported)


class NormalizationRefused(SafetyGateError):
    pass


class SafeguardPolicy(ContractModel):
    policy_id: Literal["scale-floor"] = "scale-floor"
    policy_version: Literal["v1"] = "v1"
    absolute_floor: float = Field(gt=0)
    relative_floor: float = Field(ge=0)
    provisional: bool = True


class WeightedMoments:
    """Mergeable weighted mean / centred second moment per dimension (float64)."""

    def __init__(self, dim: int):
        import torch

        self.dim, self.count, self.weight = dim, 0, 0.0
        self.mean = torch.zeros(dim, dtype=torch.float64)
        self.m2 = torch.zeros(dim, dtype=torch.float64)
        self.lo = torch.full((dim,), float("inf"), dtype=torch.float64)    # exact per-dimension range: a constant
        self.hi = torch.full((dim,), float("-inf"), dtype=torch.float64)   # dimension is detected exactly

    def update(self, x, w) -> None:
        import torch

        x = x.to(torch.float64).reshape(x.shape[0], -1)
        w = w.to(torch.float64)
        if x.shape[1] != self.dim or w.shape != (x.shape[0],):
            raise NormalizationRefused(f"feature shape {list(x.shape)} / weights {list(w.shape)} do not match "
                                       f"dimension {self.dim}")
        if not torch.isfinite(x).all():
            raise NormalizationRefused("non-finite activation values in the training view")
        if not torch.isfinite(w).all() or (w <= 0).any():
            raise NormalizationRefused("statistical weights must be finite and positive")
        wb = float(w.sum())
        mb = (w[:, None] * x).sum(0) / wb
        m2b = (w[:, None] * (x - mb) ** 2).sum(0)
        self.merge_parts(x.shape[0], wb, mb, m2b, x.min(0).values, x.max(0).values)

    def merge_parts(self, n: int, wb: float, mb, m2b, lo=None, hi=None) -> None:
        import torch

        if lo is not None:
            self.lo, self.hi = torch.minimum(self.lo, lo), torch.maximum(self.hi, hi)
        if self.weight == 0.0:
            self.count, self.weight, self.mean, self.m2 = n, wb, mb.clone(), m2b.clone()
            return
        W = self.weight + wb
        delta = mb - self.mean
        self.mean = self.mean + delta * (wb / W)
        self.m2 = self.m2 + m2b + delta ** 2 * (self.weight * wb / W)
        self.count, self.weight = self.count + n, W

    def merge(self, other: "WeightedMoments") -> None:
        if other.weight:
            self.merge_parts(other.count, other.weight, other.mean, other.m2, other.lo, other.hi)

    def variance(self):
        if self.weight <= 0:
            raise NormalizationRefused("empty training population: no statistics")
        v = (self.m2 / self.weight).clamp_min(0.0)
        return v.masked_fill(self.constant, 0.0)       # rounding never makes a constant dimension non-constant

    @property
    def constant(self):
        return self.lo == self.hi


@register_record
class NormalizationArtifact(Record):
    schema_name: Literal["normalization_artifact"] = "normalization_artifact"
    schema_version: Literal[1] = 1

    normalization_id: str = Field(pattern=r"^dnorm_[0-9a-f]{24}$")
    kind: Literal["identity", "mean_center", "standardize"]
    version: Literal["m7-normalization/1"] = "m7-normalization/1"
    view_id: str = Field(pattern=r"^dview_[0-9a-f]{24}$")
    observation_set_id: str
    population_id: str
    population_kind: str
    task: str
    horizon_tokens: Optional[PosStrictInt] = None
    membership_sha256: Sha256Hex
    representation_id: str = Field(pattern=r"^drep_[0-9a-f]{24}$")
    layers: list[NonNegStrictInt]
    feature_dim: PosStrictInt
    source_dtype: str
    weighting: PolicyRef
    weights_sha256: Optional[Sha256Hex] = None            # the table actually used (None for identity)
    moment_semantics: Literal["weighted_population_moments/1"] = "weighted_population_moments/1"
    accumulator_dtype: Literal["float64"] = "float64"
    output_dtype: Literal["float64"] = "float64"
    count: NonNegStrictInt
    sum_weights: float
    mean: list[float]
    variance: list[float]
    effective_scale: list[float]
    floor: list[float]
    floored_dimensions: list[NonNegStrictInt]
    constant_dimensions: list[NonNegStrictInt]
    inactive_dimensions: list[NonNegStrictInt] = []       # always empty for scale-floor v1 (nothing is dropped)
    safeguard: Optional[SafeguardPolicy] = None
    stream_identity: str
    authorization: Authorization = M7_AUTHORIZATION
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo) -> "NormalizationArtifact":
        d = self.feature_dim
        if self.population_kind not in TRAINING_KINDS:
            raise ValueError("normalization statistics come from a training population only")
        if (self.kind == "identity") != (self.weights_sha256 is None):
            raise ValueError("a statistical artifact records the weights it used (identity uses none)")
        if self.kind == "identity":
            if self.mean or self.variance or self.effective_scale:
                raise ValueError("the identity transformation carries no statistics")
        else:
            if not (len(self.mean) == len(self.variance) == len(self.effective_scale) == len(self.floor) == d):
                raise ValueError("one statistic per feature dimension")
            if not all(math.isfinite(v) for v in self.mean + self.variance + self.effective_scale):
                raise ValueError("non-finite statistics")
            if any(s <= 0 for s in self.effective_scale):
                raise ValueError("effective scales are positive")
            if self.kind == "standardize" and self.safeguard is None:
                raise ValueError("standardization records its zero/near-zero variance safeguard")
            if self.kind == "mean_center" and any(s != 1.0 for s in self.effective_scale):
                raise ValueError("mean centering has unit scale")
        if not id_pending(info) and self.normalization_id != record_content_id(self, "normalization_id", "normalization_artifact"):
            raise ValueError("normalization_id is derived from the complete artifact content")
        return self


def fit_normalization(stream, *, view, obs_set, kind: str, provenance: RecordProvenance,
                      safeguard: Optional[SafeguardPolicy] = None, comparison=None) -> NormalizationArtifact:
    """Fit ``kind`` over ONE complete pass of ``stream`` (a raw stream of the frozen TRAINING ``view``, with its
    global weights). A matched layer-comparison view (D-290) is fitted with ITS ``comparison``, which is validated by
    the same authoritative membership path as every other consumer (M7.1-R1, D-315): a view that needs a comparison
    refuses a missing or another one, and a comparison is never ignored for a view that has none."""
    import torch

    from .observations import ObservationRefused, require_training, view_observations
    from .weighting import check_weights, weights_digest

    require_m7_operation("offline_downstream_statistics", provenance=provenance)
    if kind not in ("identity", "mean_center", "standardize"):
        raise ConfigError(f"unsupported transformation {kind!r} (PCA, whitening and learned preprocessing are "
                          "deferred)")
    try:
        view = require_training(view, obs_set)
    except ObservationRefused as exc:
        raise NormalizationRefused(str(exc)) from None
    if view.normalization_id is not None or stream.transform is not None:
        raise NormalizationRefused("statistics are fitted on the raw representation")
    members = view_observations(view, obs_set, comparison)
    if stream.view_id != view.view_id or stream.membership_sha256 != view.membership_sha256 or \
            stream.retriever.rep.representation_id != view.representation_id or \
            set(stream.refs) != {o.observation_id for o in members}:
        raise NormalizationRefused("the stream does not deliver exactly the authorized training view (membership, "
                                   "representation and view identity)")
    bad = sorted({r.research_role for r in stream.refs.values()} - set(TRAINING_ROLES))
    if bad:
        raise NormalizationRefused(f"members of research roles {bad} can never contribute normalization statistics")
    if kind == "standardize" and safeguard is None:
        raise ConfigError("standardization needs an explicit SafeguardPolicy (no default floor)")
    table = None
    if kind != "identity":
        if stream.weights is None:
            raise NormalizationRefused("weighted moments need the view's global statistical weights")
        table = check_weights(stream.weights, view, members)
    stream.require_fresh()
    rep = stream.retriever.rep
    dim = rep.feature_dim
    mom = WeightedMoments(dim)
    seen: set = set()
    for b in stream.batches():
        dup = [k for k in b.keys if k in seen]
        if dup:
            raise NormalizationRefused(f"{dup[0]} delivered twice in one statistical pass")
        seen.update(b.keys)
        if kind != "identity":
            mom.update(b.x, b.weights)
        del b                           # M7.1-R4 (D-318): no consumer reference survives into the next fetch
    c = stream.require_complete()
    if c.total == 0:
        raise NormalizationRefused("empty training view")
    if seen != set(stream.refs) or len(seen) != view.count:
        raise NormalizationRefused(f"the fit consumed {len(seen)} of {view.count} members: not one complete pass")
    if kind != "identity":
        expect_w = sum(table.weights.values())
        if mom.count != view.count or not math.isclose(mom.weight, expect_w, rel_tol=1e-12, abs_tol=1e-12):
            raise NormalizationRefused(f"fitted count {mom.count} / weight sum {mom.weight} differ from the frozen "
                                       f"membership ({view.count} / {expect_w})")
    common = dict(kind=kind, view_id=view.view_id, observation_set_id=obs_set.observation_set_id,
                  population_id=view.population_id, population_kind=view.population_kind, task=obs_set.task,
                  horizon_tokens=obs_set.horizon_tokens, membership_sha256=view.membership_sha256,
                  representation_id=rep.representation_id, layers=list(rep.layers), feature_dim=dim,
                  source_dtype=rep.source_dtype, weighting=view.weighting, stream_identity=stream.identity,
                  weights_sha256=weights_digest(table))
    if kind == "identity":
        data = dict(common, count=len(seen), sum_weights=0.0, mean=[], variance=[], effective_scale=[], floor=[],
                    floored_dimensions=[], constant_dimensions=[], safeguard=None)
    else:
        mu, var = torch.where(mom.constant, mom.lo, mom.mean), mom.variance()   # a constant's mean is exact
        if kind == "mean_center":
            scale = torch.ones(dim, dtype=torch.float64)
            floor = torch.zeros(dim, dtype=torch.float64)
            floored = []
        else:
            floor = torch.clamp_min(safeguard.relative_floor * mu.abs(), safeguard.absolute_floor)
            sd = var.sqrt()
            scale = torch.maximum(sd, floor)
            floored = [int(i) for i in torch.nonzero(sd < floor).flatten()]
        data = dict(common, count=mom.count, sum_weights=mom.weight, mean=mu.tolist(), variance=var.tolist(),
                    effective_scale=scale.tolist(), floor=floor.tolist(), floored_dimensions=floored,
                    constant_dimensions=[int(i) for i in torch.nonzero(var == 0).flatten()],
                    safeguard=safeguard if kind == "standardize" else None)
    return build_record(NormalizationArtifact, "normalization_id", "normalization_artifact", data, provenance)


def apply_normalization(x, art: NormalizationArtifact, *, representation_id: str):
    """Apply a FROZEN artifact to ``[batch, layers, hidden]`` (or ``[batch, features]``) features; float64 out."""
    import torch

    if representation_id != art.representation_id:
        raise NormalizationRefused("the normalization artifact belongs to another representation (layer, model, dtype "
                                   "or feature order)")
    shape = x.shape
    z = x.to(torch.float64).reshape(shape[0], -1)
    if z.shape[1] != art.feature_dim:
        raise NormalizationRefused(f"feature dimension {z.shape[1]} differs from the artifact's {art.feature_dim}")
    if not torch.isfinite(z).all():
        raise NormalizationRefused("non-finite input features")
    if art.kind != "identity":
        z = (z - torch.tensor(art.mean, dtype=torch.float64)) / torch.tensor(art.effective_scale, dtype=torch.float64)
    return z.reshape(shape)
