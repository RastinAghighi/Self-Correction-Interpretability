"""Statistical utilities for annotation evaluation (D-127). Standard library only (no new dependencies).

* Wilson score intervals for class-specific proportions.
* **Cluster (problem-group) bootstrap:** groups are resampled with replacement, so several events or traces from
  the same problem never count as independent evidence.
* Probability-weighted (Hájek) estimates for natural probability samples (weights ``1/π``). Prevalence estimates
  refuse non-probability samples: enriched challenge sets and active-development samples are never representative.
* Paired judge comparison on the same items (group bootstrap of the difference).
* Sample-size planning: proportion half-width with a design effect, and the sample needed to observe rare events.
* A classic prediction-powered inference (PPI) estimator for a population mean (Angelopoulos et al., 2023), with
  its assumptions enforced (unweighted, unclustered, complete labels, simple random labeled subsample). It is a
  population-level estimator only: it never produces or corrects individual labels. ``ppi_py`` was assessed and
  not added (it requires numba, pandas, statsmodels, scikit-learn and gdown); parity with its ``lam=1`` formula is
  tested. PPI++ power tuning, weights and cluster-robust variances are not implemented.
"""

from __future__ import annotations

import math
import random
from statistics import NormalDist
from typing import Callable, Hashable, Optional, Sequence, TypeVar

T = TypeVar("T")
PROBABILITY_PURPOSES = frozenset({"natural_distribution"})


def z_value(confidence: float) -> float:
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie in (0, 1)")
    return NormalDist().inv_cdf(0.5 + confidence / 2)


def wilson_ci(k: int, n: int, confidence: float = 0.95) -> Optional[tuple[float, float]]:
    """Wilson score interval for a binomial proportion. Assumes independent trials: for events or traces that
    share problem groups use :func:`cluster_bootstrap` instead."""
    if n == 0:
        return None
    if not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    z = z_value(confidence)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    lo, hi = max(0.0, centre - half), min(1.0, centre + half)
    return (0.0 if k == 0 else lo), (1.0 if k == n else hi)  # exact at the boundaries


def quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolation sample quantile (Hyndman-Fan type 7, numpy's default) of sorted values."""
    if not sorted_values or not 0 <= q <= 1:
        raise ValueError("need values and 0 <= q <= 1")
    h = (len(sorted_values) - 1) * q
    lo = math.floor(h)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (h - lo) * (sorted_values[hi] - sorted_values[lo])


MIN_GROUPS_FOR_BOOTSTRAP = 10


def cluster_bootstrap(items: Sequence[T], groups: Sequence[Hashable], statistic: Callable[[list[T]], Optional[float]], *,
                      n_boot: int = 2000, seed: int = 0, confidence: float = 0.95) -> dict:
    """Percentile CI of ``statistic`` with problem groups resampled as units (whole groups, with replacement), so
    events or traces of one problem are never treated as independent. Replicates where the statistic is undefined
    are dropped and counted. Warnings are returned (not raised) for few groups and frequent undefined replicates;
    percentile intervals are unreliable in both cases."""
    if len(items) != len(groups):
        raise ValueError("items and groups differ in length")
    by_group: dict[Hashable, list[T]] = {}
    for it, g in zip(items, groups):
        by_group.setdefault(g, []).append(it)
    keys = sorted(by_group, key=repr)
    rng = random.Random(seed)
    est = statistic(list(items)) if items else None
    reps = []
    for _ in range(n_boot if keys else 0):
        sample = [x for k in (rng.choice(keys) for _ in keys) for x in by_group[k]]
        v = statistic(sample)
        if v is not None:
            reps.append(v)
    reps.sort()
    lo_q, hi_q = (1 - confidence) / 2, 1 - (1 - confidence) / 2
    ci = (quantile(reps, lo_q), quantile(reps, hi_q)) if reps else None
    warnings = []
    if len(keys) < MIN_GROUPS_FOR_BOOTSTRAP:
        warnings.append(f"only {len(keys)} problem groups: bootstrap intervals are unreliable")
    if n_boot and (n_boot - len(reps)) / n_boot > 0.05:
        warnings.append(f"{n_boot - len(reps)} of {n_boot} replicates undefined: the interval is conditional on definedness")
    return {"estimate": est, "ci": ci, "confidence": confidence, "n_items": len(items), "n_groups": len(keys),
            "n_boot": n_boot, "undefined_replicates": n_boot - len(reps), "seed": seed,
            "method": "cluster_percentile_bootstrap_type7", "warnings": warnings}


def hajek_mean(values: Sequence[float], inclusion_probabilities: Sequence[float]) -> float:
    """Hajek (ratio) estimator sum(v/pi) / sum(1/pi) with first-order inclusion probabilities."""
    if len(values) != len(inclusion_probabilities) or not values:
        raise ValueError("need one inclusion probability per value")
    if any(not 0 < p <= 1 for p in inclusion_probabilities):
        raise ValueError("inclusion probabilities must lie in (0, 1]")
    if any(v is None for v in values):
        raise ValueError("missing values (e.g. unresolved labels) cannot enter a weighted estimate")
    w = [1 / p for p in inclusion_probabilities]
    return sum(wi * v for wi, v in zip(w, values)) / sum(w)


def prevalence_estimate(values: Sequence[float], inclusion_probabilities: Sequence[Optional[float]],
                        groups: Sequence[Hashable], *, sample_purpose: str, n_boot: int = 2000, seed: int = 0,
                        confidence: float = 0.95, n_excluded_unresolved: int = 0) -> dict:
    """Natural-distribution prevalence: Hajek point estimate, problem-group bootstrap interval.

    Refuses enrichment / development samples, items without inclusion probabilities and missing values. Variance
    approximation: groups are resampled across the whole sample, ignoring strata and the finite-population
    correction (both recorded in the result). Sampled items that were excluded (e.g. unresolved adjudication) make
    the estimate conditional on resolution; their count must be passed and is reported."""
    if sample_purpose not in PROBABILITY_PURPOSES:
        raise ValueError(f"{sample_purpose} samples are not probability samples; they do not estimate prevalence")
    if any(p is None for p in inclusion_probabilities):
        raise ValueError("every item needs its inclusion probability")
    if any(v is None for v in values):
        raise ValueError("missing values (e.g. unresolved labels) must be excluded explicitly and counted")
    items = list(zip(values, inclusion_probabilities))
    out = cluster_bootstrap(items, groups, lambda xs: hajek_mean([v for v, _ in xs], [p for _, p in xs]) if xs else None,
                            n_boot=n_boot, seed=seed, confidence=confidence)
    out.update(estimator="hajek", variance="group bootstrap; ignores strata and finite-population correction",
               n_excluded_unresolved=n_excluded_unresolved)
    if n_excluded_unresolved:
        out["warnings"].append(f"{n_excluded_unresolved} sampled items excluded without a definitive label: the "
                               "estimate is conditional on resolution (possible selection bias)")
    return out


def paired_difference(items: Sequence[T], groups: Sequence[Hashable], metric_a: Callable[[list[T]], Optional[float]],
                      metric_b: Callable[[list[T]], Optional[float]], **kw) -> dict:
    """Difference metric_a - metric_b on the *same* items (paired), with a group bootstrap CI."""
    def diff(xs):
        a, b = metric_a(xs), metric_b(xs)
        return None if a is None or b is None else a - b

    out = cluster_bootstrap(items, groups, diff, **kw)
    out["comparison"] = "paired_difference"
    return out


# ---------------------------------------------------------------------------------------------- planning


def design_effect(mean_cluster_size: float, icc: float) -> float:
    if mean_cluster_size < 1 or not 0 <= icc <= 1:
        raise ValueError("cluster size >= 1 and 0 <= icc <= 1")
    return 1 + (mean_cluster_size - 1) * icc


def n_for_proportion(expected_p: float, half_width: float, *, confidence: float = 0.95,
                     deff: float = 1.0) -> int:
    """Items needed so a Wald interval for a proportion has the given half-width (planning approximation)."""
    if not 0 < expected_p < 1 or not 0 < half_width < 1:
        raise ValueError("0 < p < 1 and 0 < half_width < 1")
    z = z_value(confidence)
    return math.ceil(deff * z * z * expected_p * (1 - expected_p) / (half_width * half_width))


def _p_at_least(n: int, p: float, k: int) -> float:
    """P(X >= k) for X ~ Binomial(n, p), via the complementary CDF sum (exact recurrence)."""
    q = 1 - p
    if q == 0:
        return 1.0 if n >= k else 0.0
    term, cdf = q ** n, 0.0
    for i in range(k):
        if i > 0:
            term *= (n - i + 1) / i * p / q
        cdf += term
    return max(0.0, 1 - cdf)


def n_to_observe(prevalence: float, events: int, *, probability: float = 0.9, max_n: int = 10_000_000) -> int:
    """Smallest n with P(at least ``events`` positives) >= ``probability`` under Binomial(n, prevalence)
    (monotone in n: exponential bracketing, then binary search)."""
    if not 0 < prevalence <= 1 or events < 1 or not 0 < probability < 1:
        raise ValueError("invalid planning inputs")
    lo, hi = events - 1, events
    while _p_at_least(hi, prevalence, events) < probability:
        lo, hi = hi, hi * 2
        if hi > max_n:
            raise ValueError("required n exceeds max_n")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _p_at_least(mid, prevalence, events) >= probability:
            hi = mid
        else:
            lo = mid
    return hi


def plan_sample(expected_p: float, half_width: float, *, confidence: float = 0.95, mean_cluster_size: float = 1.0,
                icc: float = 0.0) -> dict:
    deff = design_effect(mean_cluster_size, icc)
    return {"expected_p": expected_p, "half_width": half_width, "confidence": confidence, "design_effect": deff,
            "n_items": n_for_proportion(expected_p, half_width, confidence=confidence, deff=deff),
            "note": "planning approximation (Wald); not evidence that any budget is sufficient"}


# ---------------------------------------------------------------------------------------------- PPI

PPI_ASSUMPTIONS = (
    "labeled_simple_random",       # the labeled items are a simple random sample of the same population as the unlabeled
    "predictor_fixed_independent",  # f was fixed before seeing these labels (not trained or tuned on them)
    "independent_observations",    # no clustering: one item per problem group, or independence otherwise justified
    "labels_complete",             # every labeled item has a definitive numeric label (no missing / unresolved)
)


def ppi_mean(y_labeled: Sequence[float], f_labeled: Sequence[float], f_unlabeled: Sequence[float], *,
             confidence: float = 0.95, assumptions: Optional[dict] = None, labeled_groups: Optional[Sequence[Hashable]] = None,
             unlabeled_groups: Optional[Sequence[Hashable]] = None, ddof: int = 1) -> dict:
    """Classic prediction-powered estimate of a population mean (Angelopoulos et al., Science 2023), lambda = 1:

        theta_PP = mean(f(X~_i), i <= N) - mean(f(X_j) - Y_j, j <= n)
        Var      = Var(f(X~)) / N + Var(f(X) - Y) / n          (sample variances, ``ddof``)
        CI       = theta_PP +/- z_{1-alpha/2} sqrt(Var)        (asymptotic, CLT)

    This equals ``ppi_py.ppi_mean_ci(..., lam=1)`` except that ``ppi_py`` uses ``ddof=0`` (pass ``ddof=0`` for exact
    parity). ``ppi_py``'s default PPI++ power tuning (lambda estimated from data) is **not** implemented.

    Supported scope, enforced:

    * every assumption in :data:`PPI_ASSUMPTIONS` must be asserted ``True`` by the caller (they cannot be checked
      from the numbers alone);
    * no weights: a weighted / stratified design is refused (there is no weight argument);
    * no clustering: if group ids are given, a repeated group on the labeled side is refused (a cluster-robust
      variance is not implemented); repeated unlabeled groups are reported as a warning;
    * labels must be present and finite (unresolved or uncertain human labels are not imputed);
    * fewer than 2 items per side is refused; fewer than 30 is reported (normal approximation questionable).

    Population level only: the individual predictions and labels are never modified or relabelled.
    """
    a = dict(assumptions or {})
    missing = [k for k in PPI_ASSUMPTIONS if a.get(k) is not True]
    if missing:
        raise ValueError(f"PPI requires explicit confirmation of its assumptions; not confirmed: {missing}")
    n, big_n = len(y_labeled), len(f_unlabeled)
    if n < 2 or big_n < 2 or len(f_labeled) != n:
        raise ValueError("need >= 2 labeled (with predictions) and >= 2 unlabeled items")
    vals = list(y_labeled) + list(f_labeled) + list(f_unlabeled)
    if any(v is None or not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) for v in vals):
        raise ValueError("labels and predictions must be finite numbers (missing or uncertain labels are not supported)")
    warnings = []
    if labeled_groups is not None:
        if len(labeled_groups) != n:
            raise ValueError("one group id per labeled item")
        if len(set(labeled_groups)) != n:
            raise ValueError("clustered labeled observations (repeated problem groups) are not supported by this "
                             "estimator; aggregate to one value per group or use a cluster-robust method")
    if unlabeled_groups is not None and len(set(unlabeled_groups)) != len(unlabeled_groups):
        warnings.append("repeated problem groups among unlabeled items: the imputed-term variance may be understated")
    if n < 30 or big_n < 30:
        warnings.append("small sample: the normal approximation may be poor")
    if ddof not in (0, 1):
        raise ValueError("ddof must be 0 or 1")
    rect = [y - f for y, f in zip(y_labeled, f_labeled)]

    def var(xs):
        m = sum(xs) / len(xs)
        return sum((x - m) ** 2 for x in xs) / (len(xs) - ddof)

    est = sum(f_unlabeled) / big_n + sum(rect) / n
    se = math.sqrt(var(list(f_unlabeled)) / big_n + var(rect) / n)
    z = z_value(confidence)
    return {"estimate": est, "ci": (est - z * se, est + z * se), "se": se, "n_labeled": n, "n_unlabeled": big_n,
            "method": "ppi_classic_lambda1_normal", "ddof": ddof, "warnings": warnings,
            "rectifier_mean": sum(rect) / n, "individual_labels_modified": False}
