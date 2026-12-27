"""Pure numerical comparison and three-zone classification (TV-D4 N3-N16).

Inputs keep their native dtype until shape, dtype and bits were compared; metrics are computed in FP64. Nothing is
regularized with an epsilon: a metric that is undefined says so and is never a pass. The limits are PROVISIONAL and
belong to :class:`Limits`, whose digest is frozen before results are opened.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence

from pydantic import Field, FiniteFloat, model_validator

from ...contracts.base import ContractModel
from ...storage.ids import content_digest

Zone = Literal["green", "investigate", "undefined", "fail"]
SEVERITY: dict[str, int] = {"green": 0, "investigate": 1, "undefined": 2, "fail": 3}
ACTIVATION_METRICS = ("relative_l2", "cosine", "normalized_peak")
SUM_TOLERANCE = 1e-9            # FP64 rounding of a normalized distribution; not a comparison tolerance


class Limit(ContractModel):
    green: FiniteFloat                                 # inclusive
    fail: FiniteFloat                                  # failure strictly beyond
    higher_is_better: bool = False

    @model_validator(mode="after")
    def _ordered(self) -> "Limit":
        if (self.green < self.fail) if self.higher_is_better else (self.green > self.fail):
            raise ValueError(f"green {self.green} and failure {self.fail} are reversed")
        return self

    def zone(self, value: Optional[float]) -> Zone:
        if value is None:
            return "undefined"
        if math.isnan(value):
            return "fail"
        sign = -1.0 if self.higher_is_better else 1.0
        if sign * value <= sign * self.green:
            return "green"
        return "fail" if sign * value > sign * self.fail else "investigate"


class Limits(ContractModel):
    """Provisional TV limits.

    ``reference_rms_floor`` (owner decision G4, provisional, to be reviewed during calibration and before independent
    qualification): a positive reference RMS ``||x|| / sqrt(d)`` at or below it needs investigation. It uses the actual
    width ``d``, never replaces a denominator and never softens a worse result."""

    status: Literal["provisional"] = "provisional"
    relative_l2: Limit = Limit(green=0.005, fail=0.02)
    cosine: Limit = Limit(green=0.99998, fail=0.9998, higher_is_better=True)
    normalized_peak: Limit = Limit(green=0.10, fail=0.50)
    raw_tv: Limit = Limit(green=0.005, fail=0.02)
    transformed_tv: Limit = Limit(green=0.01, fail=0.03)
    reference_rms_floor: FiniteFloat = Field(default=1e-8, ge=0)

    @model_validator(mode="after")
    def _domains(self) -> "Limits":
        for name, top in (("relative_l2", None), ("normalized_peak", None), ("raw_tv", 1.0), ("transformed_tv", 1.0)):
            v: Limit = getattr(self, name)
            if v.higher_is_better or min(v.green, v.fail) < 0 or (top is not None and max(v.green, v.fail) > top):
                raise ValueError(f"{name}: an error limit lies in [0, {'inf' if top is None else top}]")
        if not self.cosine.higher_is_better or not -1 <= self.cosine.fail <= self.cosine.green <= 1:
            raise ValueError("cosine: limits lie in [-1, 1] and higher is better")
        return self

    @property
    def sha256(self) -> str:
        return content_digest(self.model_dump(mode="json"))


LIMITS = Limits()


def worst(zones: Iterable[str]) -> Zone:
    """The worst applicable result governs; no applicable result is not a pass."""
    return max(zones, key=SEVERITY.__getitem__, default="undefined")          # type: ignore[return-value]


# -- exact integrity -----------------------------------------------------------------------------------------------------


def same_bits(a, b) -> bool:
    """Bitwise equality of dtype, shape and native bytes. Deliberately not the storage layer's own comparison: the code
    under test must not judge itself (TV-D2 R11)."""
    import torch

    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    raw = [x.detach().cpu().contiguous().flatten().view(torch.uint8).numpy().tobytes() for x in (a, b)]
    return raw[0] == raw[1]


def exact_problem(reference, candidate) -> Optional[str]:
    """None if both tensors have the same dtype, shape and bits; otherwise what differs (exact integrity comes first)."""
    if reference.dtype != candidate.dtype:
        return f"dtype {candidate.dtype} != {reference.dtype}"
    if tuple(reference.shape) != tuple(candidate.shape):
        return f"shape {tuple(candidate.shape)} != {tuple(reference.shape)}"
    return None if same_bits(reference, candidate) else "bits differ"


# -- activations ------------------------------------------------------------------------------------------------------------


class ActivationComparison(ContractModel):
    zone: Zone
    reasons: list[str]
    relative_l2: Optional[float] = None
    cosine: Optional[float] = None
    normalized_peak: Optional[float] = None
    rmse: Optional[float] = None
    max_abs: Optional[float] = None
    norm_drift: Optional[float] = None                 # | ||y|| - ||x|| | / ||x||
    reference_norm: Optional[float] = None
    reference_rms: Optional[float] = None              # reference norm / sqrt(width)
    candidate_norm: Optional[float] = None
    peak_coordinate: Optional[int] = None


def compare_activation(reference, candidate, limits: Limits = LIMITS) -> ActivationComparison:
    """Cross-execution comparison of one activation vector (reference ``x``, candidate ``y``)."""
    import torch

    def bad(zone: Zone, why: str, **kw) -> ActivationComparison:
        return ActivationComparison(zone=zone, reasons=[why], **kw)

    if reference.dtype != candidate.dtype:
        return bad("fail", f"dtype {candidate.dtype} != {reference.dtype}")
    if tuple(reference.shape) != tuple(candidate.shape):
        return bad("fail", f"shape {tuple(candidate.shape)} != {tuple(reference.shape)}")
    if reference.numel() == 0:
        return bad("undefined", "empty input")
    x, y = (t.detach().reshape(-1).to(torch.float64) for t in (reference, candidate))
    if not bool(torch.isfinite(x).all() and torch.isfinite(y).all()):
        return bad("fail", "nonfinite activation")
    d = (x - y).abs()
    nx, ny, nd = float(x.norm()), float(y.norm()), float((x - y).norm())
    peak = int(d.argmax())
    base = dict(rmse=nd / math.sqrt(x.numel()), max_abs=float(d[peak]), reference_norm=nx, candidate_norm=ny,
                reference_rms=nx / math.sqrt(x.numel()), peak_coordinate=peak)
    if nx == 0.0:
        return bad("undefined", "zero reference" + (" and zero candidate" if ny == 0.0 else "")
                   + ": relative metrics are undefined", **base)
    values: dict[str, Optional[float]] = {
        "relative_l2": nd / nx, "normalized_peak": float(d[peak]) / (nx / math.sqrt(x.numel())),
        "cosine": None if ny == 0.0 else max(-1.0, min(1.0, float(torch.dot(x / nx, y / ny))))}
    zones = {k: getattr(limits, k).zone(v) for k, v in values.items()}
    reasons = [f"{k} {'undefined' if values[k] is None else format(values[k], '.6g')}: {z}"
               for k, z in zones.items() if z != "green"]
    zone = worst(zones.values())
    if base["reference_rms"] <= limits.reference_rms_floor:
        reasons.append(f"reference RMS {base['reference_rms']:.6g} is at or below {limits.reference_rms_floor:.3g}")
        zone = worst([zone, "investigate"])
    return ActivationComparison(zone=zone, reasons=reasons, norm_drift=abs(ny - nx) / nx, **values, **base)


# -- distributions -------------------------------------------------------------------------------------------------------


class DistributionComparison(ContractModel):
    kind: Literal["raw", "transformed"]
    zone: Zone
    reasons: list[str]
    total_variation: Optional[float] = None
    js_divergence_bits: Optional[float] = None         # log base 2, 0*log(0) = 0; at most 1
    logit_max_abs: Optional[float] = None              # over tokens finite on both sides
    logit_rmse: Optional[float] = None
    centred_logit_rmse: Optional[float] = None         # after removing each side's mean (a constant shift is harmless)
    centred_logit_max_abs: Optional[float] = None
    top_overlap: dict[str, float] = {}                 # "1", "5", "10" -> shared fraction
    reference_margin: Optional[float] = None           # top-1 minus top-2 logit
    candidate_margin: Optional[float] = None
    changed_support_mass_reference: Optional[float] = None   # probability on tokens only one side keeps
    changed_support_mass_candidate: Optional[float] = None
    support_sizes: Optional[tuple[int, int]] = None


def _probabilities(scores, kind: str) -> tuple[Any, Optional[str]]:
    import torch

    s = scores.detach().reshape(-1).to(torch.float64)
    masked = torch.isneginf(s)
    if kind == "raw" and not bool(torch.isfinite(s).all()):
        return None, "nonfinite raw logits"
    if not bool(torch.isfinite(s[~masked]).all()):
        return None, "NaN or +inf in transformed scores"
    if bool(masked.all()):
        return None, "every token is masked"
    p = torch.softmax(s, dim=0)
    problem = distribution_problem(p)
    return (None, problem) if problem else (p, None)


def distribution_problem(p) -> Optional[str]:
    """Why ``p`` is not a probability distribution (None: it is one)."""
    import torch

    if p.numel() == 0:
        return "empty distribution"
    if not bool(torch.isfinite(p).all()):
        return "nonfinite probability"
    if bool((p < 0).any()):
        return "negative probability"
    if abs(float(p.sum()) - 1.0) > SUM_TOLERANCE:
        return f"probabilities sum to {float(p.sum())!r}"
    return None


def total_variation(p, q) -> float:
    return 0.5 * float((p - q).abs().sum())


def js_divergence(p, q) -> float:
    """Jensen-Shannon divergence in bits. A token without mass on one side contributes 0 to that side's sum."""
    import torch

    m = 0.5 * (p + q)

    def kl(a) -> float:
        keep = a > 0
        return float((a[keep] * torch.log2(a[keep] / m[keep])).sum())

    return max(0.0, 0.5 * kl(p) + 0.5 * kl(q))


def _top(s, k: int) -> list[int]:
    import torch

    return torch.sort(s, descending=True, stable=True).indices[:k].tolist()      # ties: lowest token id first


def compare_distribution(reference, candidate, *, kind: Literal["raw", "transformed"], limits: Limits = LIMITS
                         ) -> DistributionComparison:
    """Compare two score rows over the full aligned vocabulary. ``transformed`` scores use -inf for tokens removed by
    top-p; that is intentional masking, while NaN, +inf or a fully masked row is corruption."""
    import torch

    if tuple(reference.shape) != tuple(candidate.shape):
        return DistributionComparison(kind=kind, zone="fail", reasons=[
            f"vocabulary shape {tuple(candidate.shape)} != {tuple(reference.shape)}"])
    (p, why_p), (q, why_q) = _probabilities(reference, kind), _probabilities(candidate, kind)
    if why_p or why_q:
        return DistributionComparison(kind=kind, zone="fail", reasons=[
            f"{side}: {why}" for side, why in (("reference", why_p), ("candidate", why_q)) if why])
    x, y = (t.detach().reshape(-1).to(torch.float64) for t in (reference, candidate))
    fx, fy = torch.isfinite(x), torch.isfinite(y)
    both = fx & fy
    tv = total_variation(p, q)
    zone = (limits.raw_tv if kind == "raw" else limits.transformed_tv).zone(tv)
    out: dict[str, Any] = {}
    if bool(both.any()):
        d = x[both] - y[both]
        c = (x[both] - x[both].mean()) - (y[both] - y[both].mean())
        out.update(logit_max_abs=float(d.abs().max()), logit_rmse=float((d * d).mean().sqrt()),
                   centred_logit_rmse=float((c * c).mean().sqrt()), centred_logit_max_abs=float(c.abs().max()))
    n = x.numel()

    def margin(s, finite) -> Optional[float]:
        t = torch.sort(s[finite], descending=True).values
        return float(t[0] - t[1]) if t.numel() > 1 else None

    return DistributionComparison(
        kind=kind, zone=zone, reasons=[] if zone == "green" else [f"total variation {tv:.6g}: {zone}"],
        total_variation=tv, js_divergence_bits=js_divergence(p, q), reference_margin=margin(x, fx),
        candidate_margin=margin(y, fy), support_sizes=(int(fx.sum()), int(fy.sum())),
        top_overlap={str(k): len(set(_top(x, k)) & set(_top(y, k))) / min(k, n) for k in (1, 5, 10)},
        changed_support_mass_reference=float(p[fx & ~fy].sum()),
        changed_support_mass_candidate=float(q[fy & ~fx].sum()), **out)


# -- trajectories ---------------------------------------------------------------------------------------------------------


class Divergence(ContractModel):
    """First difference of two generated sequences. States are comparable up to and including ``index - 1``: the
    prefixes are identical there and never afterwards."""

    index: Optional[int]                               # generated index; None: identical
    comparable_generated_tokens: int
    reference_token: Optional[int] = None              # None: that side had already ended
    candidate_token: Optional[int] = None
    rng_state_equal: Optional[bool] = None             # generator state BEFORE the diverging draw


def first_divergence(reference: Sequence[int], candidate: Sequence[int], *, reference_rng: Sequence[str] = (),
                     candidate_rng: Sequence[str] = ()) -> Divergence:
    n = min(len(reference), len(candidate))
    k = next((i for i in range(n) if reference[i] != candidate[i]), None)
    if k is None:
        if len(reference) == len(candidate):
            return Divergence(index=None, comparable_generated_tokens=n)
        k = n
    rng = reference_rng[k] == candidate_rng[k] if k < min(len(reference_rng), len(candidate_rng)) else None
    return Divergence(index=k, comparable_generated_tokens=k, rng_state_equal=rng,
                      reference_token=reference[k] if k < len(reference) else None,
                      candidate_token=candidate[k] if k < len(candidate) else None)


def divergence_zone(d: Divergence, *, aligned_inputs_identical: bool) -> Zone:
    """Identical sampler inputs, generator state and tie rules must give the same token (exact). With different
    numerical configurations a divergence is preserved and investigated, not failed."""
    if d.index is None:
        return "green"
    return "fail" if aligned_inputs_identical else "investigate"


# -- reporting -------------------------------------------------------------------------------------------------------------


def quantile(sorted_values: Sequence[float], q: float) -> Optional[float]:
    """Nearest-rank quantile; None when the sample is too small to contain the tail (n < 1 / (1 - q))."""
    n = len(sorted_values)
    if n < round(1.0 / (1.0 - q)):
        return None
    return sorted_values[min(n, math.ceil(round(q * n, 9))) - 1]


def describe(values: Sequence[float], *, higher_is_better: bool = False) -> dict[str, Any]:
    """Distribution of one metric, with quantiles counted toward its bad side."""
    v = sorted(values, reverse=higher_is_better)
    if not v:
        return {"n": 0}
    mid = len(v) // 2
    return {"n": len(v), "mean": math.fsum(v) / len(v), "median": v[mid] if len(v) % 2 else (v[mid - 1] + v[mid]) / 2,
            "p95": quantile(v, 0.95), "p99": quantile(v, 0.99), "p99.9": quantile(v, 0.999), "worst": v[-1]}


def summarize(rows: Sequence[Mapping[str, Any]], *, metrics: Sequence[str] = ACTIVATION_METRICS,
              strata: Sequence[str] = ("layer", "sequence", "position")) -> dict[str, Any]:
    """Report of individual comparisons. Each row has its coordinates, its metrics and its ``zone``. Averages are
    descriptive; the verdict is the worst row, and every row that is not green is listed."""
    out: dict[str, Any] = {"n": len(rows), "zone": worst(r["zone"] for r in rows), "metrics": {}, "strata": {},
                           "violations": [dict(r) for r in rows if r["zone"] != "green"]}
    for m in metrics:
        good_high = m == "cosine"
        have = [r for r in rows if r.get(m) is not None]
        by: dict[str, list[float]] = {}
        for r in have:
            by.setdefault(str(r["sequence"]), []).append(r[m])
        entry = describe([r[m] for r in have], higher_is_better=good_high)
        entry["undefined"] = len(rows) - len(have)
        if have:
            entry["position_weighted_mean"] = entry["mean"]
            entry["sequence_balanced_mean"] = math.fsum(math.fsum(v) / len(v) for v in by.values()) / len(by)
            w = (min if good_high else max)(have, key=lambda r: r[m])
            entry["worst_at"] = {k: w[k] for k in strata if k in w}
        out["metrics"][m] = entry
    for s in strata:
        groups: dict[str, list[str]] = {}
        for r in rows:
            if s in r:
                groups.setdefault(str(r[s]), []).append(r["zone"])
        out["strata"][s] = {k: {"n": len(z), "worst": worst(z), "not_green": sum(x != "green" for x in z)}
                            for k, z in groups.items()}
    return out
