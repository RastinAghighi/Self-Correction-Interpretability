"""Probe scoring versus intervention coordinates (M7-D8; D-294; D-151).

Probe coefficients, contrastive directions and residual intervention displacements are DIFFERENT mathematical
objects and are never converted with each other's rule.

Diagonal standardization ``z = D^-1 (x - mu)`` with the EFFECTIVE scales ``D = diag(s)`` actually applied
(:mod:`selfcorr.downstream.normalization`, including floored dimensions):

* a linear score ``s(z) = w_z . z + b_z`` equals ``w_x . x + b_x`` with ``w_x = D^-1 w_z`` and
  ``b_x = b_z - w_x . mu`` (:func:`score_to_original`);
* a normalized-space displacement ``delta_z`` is the residual displacement ``delta_x = D delta_z``
  (:func:`displacement_to_original`) - NOT the coefficient rule;
* the general affine identity ``z = A x + c`` -> ``w_x = A^T w_z``, ``b_x = b_z + w_z . c`` is provided only as a
  formula check (:func:`affine_score_conversion`); no learned transform is implemented.

A predictive coefficient does not establish a causal self-correction mechanism. The original-coordinate score
gradient may be recorded as a future steering BASELINE (kind ``probe_score_gradient``) but no steering method,
magnitude, timing or layer is selected and nothing is applied. Controls keep their identities: magnitude-matched
random directions (seed, dimension, coordinate space, reference), opposite directions (same magnitude, reversed
sign) and directional ablation (projection removal, which is not adding a negative direction). SAE objects
(feature activation, encoder direction, decoder vector) are never silently treated as residual displacements.
Combined-layer coefficients keep their per-layer feature slices and are never one single-layer vector.
"""

from __future__ import annotations

import math
from typing import Literal, Optional, Sequence

from pydantic import Field, JsonValue, ValidationInfo, model_validator

from ..contracts.base import Record, register_record
from ..contracts.common import NonNegStrictInt, RecordProvenance
from ..errors import SafetyGateError
from ._ids import build_record, id_pending, record_content_id
from .readiness import M7_AUTHORIZATION, Authorization, require_m7_operation
from .representation import RepresentationSpec


class CoordinateRefused(SafetyGateError):
    pass


def _finite(v: Sequence[float], what: str) -> None:
    if not all(math.isfinite(float(x)) for x in v):
        raise CoordinateRefused(f"non-finite {what}")


@register_record
class LinearScore(Record):
    """A declared linear score (artificial coefficients in M7 tests; no classifier is trained)."""

    schema_name: Literal["linear_score"] = "linear_score"
    schema_version: Literal[1] = 1

    score_id: str = Field(pattern=r"^dscore_[0-9a-f]{24}$")
    space: Literal["normalized", "original"]
    coefficients: list[float] = Field(min_length=1)
    intercept: float
    normalization_id: Optional[str] = Field(default=None, pattern=r"^dnorm_[0-9a-f]{24}$")
    representation_id: str = Field(pattern=r"^drep_[0-9a-f]{24}$")
    layers: list[NonNegStrictInt]
    feature_order: Literal["representation_layer_order/1"] = "representation_layer_order/1"
    origin: Literal["artificial_fixture", "converted"]
    derived_from: Optional[str] = None
    population_id: Optional[str] = None
    authorization: Authorization = M7_AUTHORIZATION
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo) -> "LinearScore":
        _finite(self.coefficients + [self.intercept], "score coefficients")
        if (self.space == "normalized") != (self.normalization_id is not None):
            raise ValueError("a normalized-space score names its normalization artifact (only)")
        if not id_pending(info) and self.score_id != record_content_id(self, "score_id", "linear_score"):
            raise ValueError("score_id is derived from the content")
        return self


def linear_score(coefficients, intercept: float, *, representation: RepresentationSpec, provenance: RecordProvenance,
                 normalization=None, population_id: Optional[str] = None) -> LinearScore:
    require_m7_operation("offline_coordinate_mathematics", provenance=provenance)
    w = [float(x) for x in coefficients]
    if len(w) != representation.feature_dim:
        raise CoordinateRefused(f"{len(w)} coefficients for a {representation.feature_dim}-dimensional representation")
    if normalization is not None and normalization.representation_id != representation.representation_id:
        raise CoordinateRefused("the normalization artifact belongs to another representation")
    data = dict(space="normalized" if normalization is not None else "original", coefficients=w,
                intercept=float(intercept), normalization_id=getattr(normalization, "normalization_id", None),
                representation_id=representation.representation_id, layers=list(representation.layers),
                origin="artificial_fixture", population_id=population_id)
    return build_record(LinearScore, "score_id", "linear_score", data, provenance)


def _stats(norm):
    if norm.kind == "identity":
        return [0.0] * norm.feature_dim, [1.0] * norm.feature_dim
    return norm.mean, norm.effective_scale


def score_to_original(score: LinearScore, norm) -> LinearScore:
    """``w_x = D^-1 w_z``, ``b_x = b_z - w_x . mu`` with the EFFECTIVE scales of ``norm``."""
    require_m7_operation("offline_coordinate_mathematics", provenance=score.provenance)
    if score.space != "normalized":
        raise CoordinateRefused("the score is already in original coordinates")
    if score.normalization_id != norm.normalization_id:
        raise CoordinateRefused("incorrect normalization artifact: the score was defined over another one")
    if score.representation_id != norm.representation_id or score.layers != norm.layers:
        raise CoordinateRefused("incorrect layer or feature ordering between score and normalization")
    mu, s = _stats(norm)
    if len(score.coefficients) != len(s):
        raise CoordinateRefused("dimension mismatch")
    wx = [wz / si for wz, si in zip(score.coefficients, s)]
    bx = score.intercept - sum(a * m for a, m in zip(wx, mu))
    data = dict(space="original", coefficients=wx, intercept=bx, normalization_id=None,
                representation_id=score.representation_id, layers=list(score.layers), origin="converted",
                derived_from=score.score_id, population_id=score.population_id)
    return build_record(LinearScore, "score_id", "linear_score", data, score.provenance)


def evaluate_score(score: LinearScore, features) -> list[float]:
    """``w . f + b`` for each row of ``features`` (already in the score's space), float64."""
    import torch

    f = features.to(torch.float64).reshape(features.shape[0], -1)
    w = torch.tensor(score.coefficients, dtype=torch.float64)
    if f.shape[1] != w.shape[0]:
        raise CoordinateRefused("feature dimension differs from the score")
    return (f @ w + score.intercept).tolist()


def affine_score_conversion(A, c, w_z, b_z):
    """Formula check only: ``z = A x + c`` -> ``(A^T w_z, b_z + w_z . c)``."""
    import torch

    A, c, w_z = (torch.as_tensor(t, dtype=torch.float64) for t in (A, c, w_z))
    return A.T @ w_z, float(b_z) + float(w_z @ c)


# ------------------------------------------------------------------------------------------------ displacements

DisplacementKind = Literal["probe_score_gradient", "contrastive_direction", "sae_decoder_vector", "random_control",
                           "opposite_control", "normalized_space_displacement"]


@register_record
class InterventionDisplacement(Record):
    """A PROPOSED residual-stream displacement in original ``resid_post`` coordinates of ONE layer (never applied in
    M7). Scale and timing identifiers are opaque caller labels; none is selected (D-024)."""

    schema_name: Literal["intervention_displacement"] = "intervention_displacement"
    schema_version: Literal[1] = 1

    displacement_id: str = Field(pattern=r"^ddisp_[0-9a-f]{24}$")
    kind: DisplacementKind
    vector: list[float] = Field(min_length=1)
    l2_norm: float = Field(gt=0)
    norm_convention: Literal["unnormalized", "unit_l2", "matched_l2_to_reference"]
    sign: Literal[1, -1] = 1
    space: Literal["original_resid_post"] = "original_resid_post"
    layer: NonNegStrictInt
    model_id: str
    representation_id: str = Field(pattern=r"^drep_[0-9a-f]{24}$")
    source_artifact_id: Optional[str] = None
    reference_id: Optional[str] = None
    seed: Optional[int] = None
    scale_id: Optional[str] = None
    timing_id: Optional[str] = None
    population_id: Optional[str] = None
    details: dict[str, JsonValue] = {}
    authorization: Authorization = M7_AUTHORIZATION
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo) -> "InterventionDisplacement":
        _finite(self.vector, "displacement")
        n = math.sqrt(sum(v * v for v in self.vector))
        if n == 0 or not math.isclose(n, self.l2_norm, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("l2_norm must equal the vector's (nonzero) norm")
        if self.kind == "random_control" and (self.seed is None or self.reference_id is None):
            raise ValueError("a random control records its seed and reference direction")
        if self.kind == "opposite_control" and (self.sign != -1 or self.reference_id is None):
            raise ValueError("an opposite control reverses the sign of a named reference")
        if not id_pending(info) and self.displacement_id != record_content_id(self, "displacement_id", "intervention_displacement"):
            raise ValueError("displacement_id is derived from the content")
        return self


def _single_layer(rep: RepresentationSpec) -> int:
    if len(rep.layers) != 1:
        raise CoordinateRefused("a combined-layer artifact is never one single-layer intervention vector; split it "
                                "into its layer slices explicitly (representation.split_concatenated)")
    return rep.layers[0]


def _displacement(kind, vec, rep, prov, **kw) -> InterventionDisplacement:
    v = [float(x) for x in vec]
    layer = _single_layer(rep)
    if len(v) != rep.hidden_size:            # M7.1 (C8, D-312): one layer's hidden size exactly
        raise CoordinateRefused(f"a {len(v)}-dimensional vector is not a displacement of the {rep.hidden_size}-"
                                f"dimensional residual stream of layer {layer} (dimension mismatch)")
    _finite(v, "direction")
    n = math.sqrt(sum(x * x for x in v))
    if n == 0:
        raise CoordinateRefused("zero-norm direction: no usable displacement is manufactured")
    data = dict(kind=kind, vector=v, l2_norm=n, layer=layer, model_id=rep.model_id,
                representation_id=rep.representation_id, **kw)
    data.setdefault("norm_convention", "unnormalized")
    return build_record(InterventionDisplacement, "displacement_id", "intervention_displacement", data, prov)


def displacement_to_original(delta_z, norm, *, representation: RepresentationSpec, provenance: RecordProvenance,
                             **labels) -> InterventionDisplacement:
    """``delta_x = D delta_z`` (effective scales). Mean centering and identity have D = I."""
    require_m7_operation("offline_coordinate_mathematics", provenance=provenance)
    if norm.representation_id != representation.representation_id:
        raise CoordinateRefused("incorrect normalization artifact for this representation")
    _mu, s = _stats(norm)
    d = [float(x) for x in delta_z]
    if len(d) != len(s):
        raise CoordinateRefused("dimension mismatch")
    return _displacement("normalized_space_displacement", [a * b for a, b in zip(s, d)], representation, provenance,
                         source_artifact_id=norm.normalization_id, details={"rule": "delta_x = D delta_z"}, **labels)


def score_gradient_displacement(score: LinearScore, *, representation: RepresentationSpec, **labels
                                ) -> InterventionDisplacement:
    """The original-coordinate Euclidean score gradient ``w_x`` as a future steering BASELINE direction. Refuses a
    normalized-space coefficient vector (copying it unchanged into residual space is not justified)."""
    require_m7_operation("offline_coordinate_mathematics", provenance=score.provenance)
    if score.space != "original":
        raise CoordinateRefused("normalized-space coefficients are not residual-space directions: convert the score "
                                "with score_to_original first")
    if score.representation_id != representation.representation_id:
        raise CoordinateRefused("score and representation differ")
    return _displacement("probe_score_gradient", score.coefficients, representation, score.provenance,
                         source_artifact_id=score.score_id,
                         details={"note": "predictive coefficient; no causal mechanism is implied"}, **labels)


def contrastive_displacement(direction, *, representation: RepresentationSpec, **labels) -> InterventionDisplacement:
    require_m7_operation("offline_coordinate_mathematics", provenance=direction.provenance)
    if direction.coordinate_space != "original_resid_post":
        raise CoordinateRefused("a contrastive direction computed in normalized space must be converted with "
                                "displacement_to_original")
    if direction.representation_id != representation.representation_id:
        raise CoordinateRefused("direction and representation differ")
    return _displacement("contrastive_direction", direction.vector, representation, direction.provenance,
                         source_artifact_id=direction.direction_id, population_id=direction.population_id, **labels)


def _check_reference(reference: InterventionDisplacement, representation: RepresentationSpec) -> None:
    """A control keeps its reference's representation, model, layer and dimension (M7.1 C8)."""
    reference = InterventionDisplacement.model_validate(reference.model_dump())
    if reference.representation_id != representation.representation_id or \
            reference.model_id != representation.model_id or reference.layer != _single_layer(representation) or \
            len(reference.vector) != representation.hidden_size:
        raise CoordinateRefused("a control is constructed in its reference's representation, model, layer and "
                                "dimension only")


def random_control(reference: InterventionDisplacement, *, seed: int, representation: RepresentationSpec
                   ) -> InterventionDisplacement:
    """Magnitude-matched random direction (seeded standard normal, rescaled to the reference's L2 norm)."""
    import torch

    require_m7_operation("offline_coordinate_mathematics", provenance=reference.provenance)
    _check_reference(reference, representation)
    g = torch.Generator().manual_seed(int(seed))
    v = torch.randn(len(reference.vector), generator=g, dtype=torch.float64)
    v = v / v.norm() * reference.l2_norm
    return _displacement("random_control", v.tolist(), representation, reference.provenance, seed=int(seed),
                         reference_id=reference.displacement_id, norm_convention="matched_l2_to_reference",
                         details={"distribution": "standard_normal_rescaled", "dimension": len(reference.vector)})


def opposite_control(reference: InterventionDisplacement, *, representation: RepresentationSpec
                     ) -> InterventionDisplacement:
    require_m7_operation("offline_coordinate_mathematics", provenance=reference.provenance)
    _check_reference(reference, representation)
    return _displacement("opposite_control", [-x for x in reference.vector], representation, reference.provenance,
                         sign=-1, reference_id=reference.displacement_id, norm_convention=reference.norm_convention)


def directional_ablation(x, direction: InterventionDisplacement):
    """``x - (x . u) u`` with ``u`` the unit direction (projection removal; semantically distinct from adding
    ``-direction``). Offline mathematics only; nothing is applied to a model."""
    import torch

    u = torch.tensor(direction.vector, dtype=torch.float64)
    if x.shape[-1] != u.numel():
        raise CoordinateRefused(f"activations of width {x.shape[-1]} and a {u.numel()}-dimensional direction differ")
    u = u / u.norm()
    x = x.to(torch.float64)
    return x - (x @ u)[..., None] * u


SaeObjectKind = Literal["feature_activation", "encoder_direction", "decoder_vector", "residual_displacement"]


def sae_decoder_displacement(vector, *, object_kind: str, representation: RepresentationSpec,
                             provenance: RecordProvenance, source_artifact_id: str, **labels) -> InterventionDisplacement:
    """Only an explicitly declared SAE DECODER vector (in residual coordinates) becomes a proposed displacement;
    feature activations and encoder directions are different objects and are refused. No SAE is built here."""
    require_m7_operation("offline_coordinate_mathematics", provenance=provenance)
    if object_kind != "decoder_vector":
        raise CoordinateRefused(f"an SAE {object_kind} is not a residual-stream displacement")
    return _displacement("sae_decoder_vector", vector, representation, provenance,
                         source_artifact_id=source_artifact_id, **labels)
