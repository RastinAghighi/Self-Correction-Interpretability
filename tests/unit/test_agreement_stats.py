"""Stage 5C agreement and statistics against hand-computed values: kappa, Krippendorff's alpha, specific
agreement, Wilson intervals, problem-group bootstrap, Hájek weighting, paired comparison, planning and PPI."""

from __future__ import annotations

import math

import pytest

from selfcorr.annotation.evaluation.agreement import cohen_kappa, krippendorff_alpha_nominal, raw_agreement, specific_agreement
from selfcorr.annotation.evaluation.stats import (
    cluster_bootstrap,
    design_effect,
    hajek_mean,
    n_for_proportion,
    n_to_observe,
    paired_difference,
    plan_sample,
    ppi_mean,
    prevalence_estimate,
    quantile,
    wilson_ci,
)


def test_cohen_kappa_and_raw_agreement():
    a, b = [1, 1, 0, 0], [1, 0, 0, 0]
    assert raw_agreement(a, b) == 0.75 and cohen_kappa(a, b) == pytest.approx(0.5)
    assert cohen_kappa([1, 1], [1, 1]) is None                         # expected agreement 1: undefined
    assert cohen_kappa([], []) is None


def test_krippendorff_alpha_nominal():
    assert krippendorff_alpha_nominal([[1, 1], [2, 2], [1, 2]]) == pytest.approx(4 / 9)
    assert krippendorff_alpha_nominal([["a", "a", "a"], ["b", "b", None]]) == pytest.approx(1.0)
    assert krippendorff_alpha_nominal([[1], [None, 2]]) is None


def test_specific_agreement():
    a, b = ["e", "e", "n", "n"], ["e", "n", "n", "e"]
    assert specific_agreement(a, b, "e") == pytest.approx(0.5)


def test_wilson_interval():
    lo, hi = wilson_ci(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert wilson_ci(0, 10)[0] == 0.0 and wilson_ci(0, 0) is None


def test_cluster_bootstrap_resamples_whole_groups():
    items = ["a"] + ["b"] * 9
    groups = ["g1"] + ["g2"] * 9
    seen = set()

    def stat(xs):
        seen.add(len(xs))
        return float(len(xs))

    out = cluster_bootstrap(items, groups, stat, n_boot=200, seed=3)
    assert seen <= {2, 10, 18} and out["n_groups"] == 2               # never a partial group
    again = cluster_bootstrap(items, groups, lambda xs: float(len(xs)), n_boot=200, seed=3)
    assert out["ci"] == again["ci"]                                   # seeded and reproducible


def test_probability_weighting_and_prevalence_refusal():
    assert hajek_mean([1, 0], [0.5, 0.25]) == pytest.approx(1 / 3)
    est = prevalence_estimate([1, 0, 1, 0], [0.5, 0.5, 0.25, 0.25], ["a", "b", "c", "d"],
                              sample_purpose="natural_distribution", n_boot=100)
    assert est["estimate"] == pytest.approx(0.5) and est["estimator"] == "hajek"
    with pytest.raises(ValueError, match="not probability samples"):
        prevalence_estimate([1], [None], ["a"], sample_purpose="rare_event_enrichment")
    with pytest.raises(ValueError, match="inclusion probability"):
        prevalence_estimate([1], [None], ["a"], sample_purpose="natural_distribution")


def test_paired_comparison_on_the_same_items():
    idx = list(range(6))
    groups = ["a", "a", "b", "b", "c", "c"]
    same = paired_difference(idx, groups, lambda s: float(len(s)), lambda s: float(len(s)), n_boot=50)
    assert same["estimate"] == 0 and same["ci"] == (0, 0)
    better = paired_difference(idx, groups, lambda s: 1.0, lambda s: 0.5, n_boot=50)
    assert better["estimate"] == 0.5


def test_sample_size_planning():
    assert n_for_proportion(0.5, 0.05) == 385
    assert design_effect(5, 0.1) == pytest.approx(1.4)
    assert n_for_proportion(0.5, 0.05, deff=1.4) == math.ceil(1.4 * 1.959963984540054 ** 2 * 0.25 / 0.0025)
    assert n_to_observe(0.01, 1, probability=0.95) == math.ceil(math.log(0.05) / math.log(0.99))
    plan = plan_sample(0.1, 0.03, mean_cluster_size=4, icc=0.2)
    assert plan["design_effect"] == pytest.approx(1.6) and "not evidence" in plan["note"]


OK = {"labeled_simple_random": True, "predictor_fixed_independent": True, "independent_observations": True,
      "labels_complete": True}


def _ppi_py_lam1(y, yhat, yhat_u, ddof=0, confidence=0.95):
    """Transcription of ppi_py 3d1f0c66 ppi_mean_pointestimate / ppi_mean_ci with lam=1, unit weights:
    est = mean(lam*Yhat_u) + mean(Y - lam*Yhat); se^2 = std(lam*Yhat_u)^2/N + std(Y - lam*Yhat)^2/n (np.std, ddof=0)."""
    import statistics

    n, big_n = len(y), len(yhat_u)
    est = sum(yhat_u) / big_n + sum(a - b for a, b in zip(y, yhat)) / n
    sd = statistics.pstdev if ddof == 0 else statistics.stdev
    se = math.sqrt(sd(yhat_u) ** 2 / big_n + sd([a - b for a, b in zip(y, yhat)]) ** 2 / n)
    z = statistics.NormalDist().inv_cdf(0.5 + confidence / 2)
    return est, (est - z * se, est + z * se)


def test_ppi_matches_reference_formula_and_analytic_cases():
    y, f, fu = [1, 0, 1, 1, 0, 1], [1, 0, 0, 1, 1, 1], [1, 1, 0, 0, 1, 0, 1, 1]
    est, ci = _ppi_py_lam1(y, f, fu, ddof=0)
    ours = ppi_mean(y, f, fu, assumptions=OK, ddof=0)
    assert ours["estimate"] == pytest.approx(est) and ours["ci"] == pytest.approx(ci)
    assert ppi_mean(y, f, fu, assumptions=OK)["ci"][1] > ci[1]               # ddof=1 (default) is slightly wider
    # f == 0 reduces PPI to the classical mean with its CLT interval
    zero = ppi_mean(y, [0] * 6, [0] * 8, assumptions=OK)
    assert zero["estimate"] == pytest.approx(sum(y) / 6)
    import statistics
    assert zero["se"] == pytest.approx(statistics.stdev(y) / math.sqrt(6))
    # a perfect predictor on the labeled items leaves only the imputed term
    perfect = ppi_mean(y, y, fu, assumptions=OK)
    assert perfect["rectifier_mean"] == 0 and perfect["estimate"] == pytest.approx(sum(fu) / 8)
    assert ours["individual_labels_modified"] is False and "small sample" in ours["warnings"][0]


def test_ppi_enforces_its_assumptions():
    y, f, fu = [1, 0, 1], [1, 0, 0], [1, 1, 0, 0]
    with pytest.raises(ValueError, match="not confirmed"):
        ppi_mean(y, f, fu)
    with pytest.raises(ValueError, match="not confirmed"):
        ppi_mean(y, f, fu, assumptions={**OK, "labeled_simple_random": False})
    with pytest.raises(ValueError, match="clustered"):
        ppi_mean(y, f, fu, assumptions=OK, labeled_groups=["g1", "g1", "g2"])
    with pytest.raises(ValueError, match="missing or uncertain"):
        ppi_mean([1, None, 0], f, fu, assumptions=OK)
    with pytest.raises(TypeError):
        ppi_mean(y, f, fu, assumptions=OK, w=[1, 1, 1])                    # no weighted variant exists
    warn = ppi_mean(y, f, fu, assumptions=OK, unlabeled_groups=["a", "a", "b", "c"])["warnings"]
    assert any("repeated problem groups" in w for w in warn)
    with pytest.raises(ValueError):
        ppi_mean([1], [1], [0, 1], assumptions=OK)


def test_ppi_simulation_coverage_and_debiasing():
    """Seeded Monte Carlo: Y ~ Bernoulli(0.3); a biased predictor (90% sensitivity, 20% false-positive rate) has
    mean 0.41, but PPI stays unbiased and covers near the nominal 95%."""
    import random

    rng = random.Random(7)
    p, reps, cover, ests = 0.3, 300, 0, []
    for _ in range(reps):
        def draw(m):
            ys = [1 if rng.random() < p else 0 for _ in range(m)]
            fs = [(1 if rng.random() < 0.9 else 0) if yv else (1 if rng.random() < 0.2 else 0) for yv in ys]
            return ys, fs
        y, f = draw(150)
        _, fu = draw(1500)
        r = ppi_mean(y, f, fu, assumptions=OK)
        ests.append(r["estimate"])
        cover += r["ci"][0] <= p <= r["ci"][1]
    assert abs(sum(ests) / reps - p) < 0.01                                 # unbiased; naive mean(f) would be ~0.41
    assert 0.92 <= cover / reps <= 0.98


def test_type7_quantiles():
    assert quantile([1, 2, 3, 4], 0.5) == 2.5 and quantile([5], 0.3) == 5
    vals = list(range(1, 2001))
    assert quantile(vals, 0.025) == pytest.approx(50.975) and quantile(vals, 0.975) == pytest.approx(1950.025)


def test_cluster_bootstrap_covers_where_item_bootstrap_fails():
    """Seeded simulation with strong problem-group dependence (ICC ~0.8): resampling items as if independent
    under-covers the mean; resampling whole groups does not."""
    import random

    rng = random.Random(11)
    reps, cover_c, cover_i = 80, 0, 0
    for r in range(reps):
        items, groups = [], []
        for g in range(30):
            eff = rng.gauss(0, 1)
            for _ in range(5):
                items.append(eff + rng.gauss(0, 0.5))
                groups.append(g)
        mean = lambda xs: sum(xs) / len(xs)
        c = cluster_bootstrap(items, groups, mean, n_boot=200, seed=r)["ci"]
        i = cluster_bootstrap(items, list(range(len(items))), mean, n_boot=200, seed=r)["ci"]
        cover_c += c[0] <= 0 <= c[1]
        cover_i += i[0] <= 0 <= i[1]
    assert cover_c / reps >= 0.85 and cover_i / reps < cover_c / reps - 0.2


def test_bootstrap_and_prevalence_warnings():
    out = cluster_bootstrap([1.0, 2.0, 3.0], ["a", "b", "c"], lambda xs: sum(xs) / len(xs), n_boot=50)
    assert any("problem groups" in w for w in out["warnings"])
    with pytest.raises(ValueError, match="explicitly"):
        prevalence_estimate([1, None], [0.5, 0.5], ["a", "b"], sample_purpose="natural_distribution")
    est = prevalence_estimate([1, 0], [0.5, 0.5], ["a", "b"], sample_purpose="natural_distribution", n_boot=20,
                              n_excluded_unresolved=3)
    assert est["n_excluded_unresolved"] == 3 and any("selection bias" in w for w in est["warnings"])
    assert "finite-population" in est["variance"]
