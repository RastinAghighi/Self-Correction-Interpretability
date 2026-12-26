"""Statistics of the deduplication evaluation (GD-I1). Standard library only.

* :func:`exact_lower_bound` - exact one-sided Clopper-Pearson lower bound for independent Bernoulli trials;
* :func:`proportion` - numerator, denominator, estimate and, only for independent trials, the bound. Trials that share
  a problem family are never treated as independent: they are collapsed to one trial per family ("every pair of this
  family succeeded"), and the bound then concerns that family-level event;
* :func:`stratified_estimate` - design-weighted proportion of a stratified sample without replacement;
* :func:`against_target` - compares a result with a provisional engineering target. No outcome is a qualification.

Every bound is an individual one: nothing here claims simultaneous confidence for several metrics.
"""

from __future__ import annotations

import math
from typing import Hashable, Mapping, Optional, Sequence

CONFIDENCE = 0.95
NO_SIMULTANEOUS_CLAIM = "individual one-sided bound; no simultaneous confidence across metrics is claimed"


def _upper_tail(k: int, n: int, p: float) -> float:
    """P(X >= k), X ~ Binomial(n, p), summed from its largest term in log space (0 < k <= n, 0 < p < 1)."""
    lp, lq = math.log(p), math.log1p(-p)
    const = math.lgamma(n + 1)

    def log_term(i: int) -> float:
        return const - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq

    # sum the side without the mode, whose terms fall off geometrically
    upper = k > n * p
    i, step = (k, 1) if upper else (k - 1, -1)
    term = math.exp(log_term(i))
    total, ratio = 0.0, p / (1 - p)
    while 0 <= i <= n and term > 0.0:
        total += term
        if term < total * 1e-17:
            break
        term *= ((n - i) / (i + 1) * ratio) if upper else (i / (n - i + 1) / ratio)
        i += step
    return total if upper else 1.0 - total


def exact_lower_bound(successes: int, trials: int, confidence: float = CONFIDENCE) -> Optional[float]:
    """Exact one-sided lower confidence bound of a proportion, ``None`` without trials. For ``successes == trials`` it
    is ``(1 - confidence) ** (1 / trials)``; for no success it is 0."""
    if isinstance(successes, bool) or isinstance(trials, bool) or not 0 <= successes <= trials:
        raise ValueError("need 0 <= successes <= trials")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie in (0, 1)")
    if trials == 0:
        return None
    if successes == 0:
        return 0.0
    alpha = round(1 - confidence, 15)                # 0.05, not 0.050000000000000044
    if successes == trials:
        return alpha ** (1 / trials)
    lo, hi = 0.0, successes / trials
    for _ in range(200):
        mid = (lo + hi) / 2
        if mid in (lo, hi):
            break
        if _upper_tail(successes, trials, mid) < alpha:
            lo = mid
        else:
            hi = mid
    return lo


def trials_for_all_success(bound: float, confidence: float = CONFIDENCE) -> int:
    """Fewest independent trials, all successful, whose lower bound reaches ``bound``."""
    if not 0 < bound < 1:
        raise ValueError("bound must lie in (0, 1)")
    alpha = round(1 - confidence, 15)
    n = max(1, math.ceil(math.log(alpha) / math.log(bound)) - 1)
    while alpha ** (1 / n) < bound:
        n += 1
    return n


def proportion(outcomes: Sequence[bool], families: Optional[Sequence[Hashable]] = None, *,
               independent: bool = True) -> dict:
    """``families``: the underlying problem family of each trial; ``None`` means unknown, so nothing is inferred.
    ``independent=False`` states that not even the families are an independent sample (for example, clustered data)."""
    if families is not None and len(families) != len(outcomes):
        raise ValueError("outcomes and families differ in length")
    n, k = len(outcomes), sum(bool(x) for x in outcomes)
    out: dict = {"successes": k, "trials": n, "estimate": k / n if n else None, "families": None, "lower_bound_95": None,
                 "bound_unit": None}
    if n == 0:
        return {**out, "inference": "not_established", "why": "no trial"}
    if families is None:
        return {**out, "inference": "not_established", "why": "the underlying problem families are unknown"}
    by_family: dict[Hashable, bool] = {}
    for f, ok in zip(families, outcomes):
        by_family[f] = by_family.get(f, True) and bool(ok)
    out["families"] = len(by_family)
    if not independent:
        return {**out, "inference": "not_established", "why": "the trials are not an independent sample"}
    collapsed = len(by_family) < n
    good = sum(by_family.values())
    out.update(lower_bound_95=exact_lower_bound(good, len(by_family)),
               bound_unit="family: every trial of the family succeeded" if collapsed else "trial",
               inference="exact_binomial_individual",
               why=("trials share families, so the bound is about whole families and not about single trials; "
                    if collapsed else "one trial per family; ") + NO_SIMULTANEOUS_CLAIM)
    if collapsed:
        out["family_successes"] = good
    return out


def against_target(result: Mapping, target: float) -> dict:
    """``state``: what the evidence shows about one provisional target. ``qualified`` is always False: a point estimate
    or an individual bound is input to a research decision and never becomes a verdict here."""
    est, low = result.get("estimate"), result.get("lower_bound_95")
    if est is None:
        state = "no_evidence"
    elif est < target:
        state = "below_target"
    elif low is None:
        state = "estimate_meets_target_inference_not_established"
    elif low < target:
        state = "estimate_meets_target_bound_does_not"
    else:
        state = "estimate_and_individual_bound_meet_target"
    needed = trials_for_all_success(target) if 0 < target < 1 else None
    return {"target": target, "state": state, "qualified": False, "families_needed_if_all_succeed": needed}


def confusion(gold: Sequence[str], predicted: Sequence[str]) -> dict:
    table: dict[str, dict[str, int]] = {}
    if len(gold) != len(predicted):
        raise ValueError("gold and predicted differ in length")
    for g, p in zip(gold, predicted):
        row = table.setdefault(g, {})
        row[p] = row.get(p, 0) + 1
    return {g: dict(sorted(r.items())) for g, r in sorted(table.items())}


def stratified_estimate(strata: Sequence[Mapping]) -> dict:
    """Each stratum: ``population`` N_h, ``sampled`` n_h, ``successes`` y_h (simple random sampling without replacement
    inside the stratum). The estimate is sum(N_h * y_h / n_h) / N. A stratum that was not sampled leaves the population
    estimate unestablished: only the covered part is estimated, and that is said. The standard error uses the finite
    population correction; no binomial bound is given for a weighted sample."""
    for s in strata:
        if not 0 <= s["successes"] <= s["sampled"] <= s["population"]:
            raise ValueError(f"impossible stratum {dict(s)}")
    total = sum(s["population"] for s in strata)
    covered = [s for s in strata if s["sampled"] > 0]
    n_cov = sum(s["population"] for s in covered)
    out = {"population": total, "sampled": sum(s["sampled"] for s in strata), "covered_population": n_cov,
           "successes": sum(s["successes"] for s in strata), "estimate": None, "covered_estimate": None,
           "standard_error": None, "method": "stratified expansion estimator without replacement"}
    if not n_cov:
        return {**out, "state": "not_established", "why": "nothing was sampled"}
    est = math.fsum(s["population"] * s["successes"] / s["sampled"] for s in covered) / n_cov
    out["covered_estimate"] = est
    if n_cov < total:
        return {**out, "state": "not_established",
                "why": f"{total - n_cov} records lie in strata without a sampled record"}
    out["estimate"] = est
    if all(s["sampled"] == s["population"] for s in strata):
        return {**out, "standard_error": 0.0, "state": "census", "why": "every record of the frame was measured"}
    if any(s["sampled"] == 1 < s["population"] for s in strata):
        return {**out, "state": "estimated_without_error", "why": "a stratum with one sampled record has no variance estimate"}
    var = 0.0
    for s in strata:
        big, n = s["population"], s["sampled"]
        if n < big:
            p = s["successes"] / n
            var += (big / total) ** 2 * (1 - n / big) * p * (1 - p) / (n - 1)
    if var == 0:
        return {**out, "state": "estimated_without_error",
                "why": "every sampled stratum was all or nothing: a variance of zero would be an artefact of the sample"}
    return {**out, "standard_error": math.sqrt(var), "state": "estimated",
            "why": "design-based standard error; no exact bound is claimed for a weighted sample"}
