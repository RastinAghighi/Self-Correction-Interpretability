"""TV-I1 numerical comparison: hand-computed values, every provisional limit at, just inside and just beyond."""

from __future__ import annotations

import math
from importlib.util import find_spec

import pytest

if find_spec("torch"):  # tests that use it ask for needs_torch or needs_models
    import torch

    F64 = torch.float64

from selfcorr.validation.technical import numerics as N

INF, NAN = float("inf"), float("nan")
LIMIT_VALUES = [("relative_l2", 0.005, 0.02), ("normalized_peak", 0.10, 0.50), ("raw_tv", 0.005, 0.02),
                ("transformed_tv", 0.01, 0.03)]


@pytest.mark.parametrize("name, green, fail", LIMIT_VALUES)
def test_error_limits_at_and_on_both_sides(name, green, fail):
    z = getattr(N.LIMITS, name).zone
    assert [z(0.0), z(math.nextafter(green, 0)), z(green), z(math.nextafter(green, 1)), z(math.nextafter(fail, 0)),
            z(fail), z(math.nextafter(fail, 1))] == ["green"] * 3 + ["investigate"] * 3 + ["fail"]
    assert z(None) == "undefined" and z(NAN) == "fail" and z(INF) == "fail"


def test_cosine_limits_at_and_on_both_sides():
    z = N.LIMITS.cosine.zone
    g, f = 0.99998, 0.9998
    assert [z(1.0), z(math.nextafter(g, 1)), z(g), z(math.nextafter(g, 0)), z(math.nextafter(f, 1)), z(f),
            z(math.nextafter(f, 0)), z(-1.0)] == ["green"] * 3 + ["investigate"] * 3 + ["fail"] * 2


@pytest.mark.usefixtures("needs_torch")
def test_metrics_by_hand_and_independent_gates():
    x, y = torch.tensor([3.0, 4.0], dtype=F64), torch.tensor([3.0, 4.5], dtype=F64)
    c = N.compare_activation(x, y)
    assert c.relative_l2 == pytest.approx(0.1) and c.max_abs == 0.5 and c.rmse == pytest.approx(0.5 / math.sqrt(2))
    assert c.normalized_peak == pytest.approx(0.5 / (5 / math.sqrt(2)))
    assert c.cosine == pytest.approx((9 + 18) / (5 * math.sqrt(29.25))) and c.peak_coordinate == 1
    assert c.norm_drift == pytest.approx(math.sqrt(29.25) / 5 - 1) and c.zone == "fail"
    # a peak in one of many coordinates: small L2 error, peak error judged on its own
    a = torch.ones(4096, dtype=F64)
    b = a.clone()
    b[7] += 0.2
    c = N.compare_activation(a, b)
    assert c.relative_l2 < 0.005 and c.cosine > 0.99998 and c.normalized_peak == pytest.approx(0.2)
    assert c.zone == "investigate" and c.reasons == ["normalized_peak 0.2: investigate"]


@pytest.mark.usefixtures("needs_torch")
def test_comparison_in_fp64_keeps_native_bits_apart():
    x = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    assert N.compare_activation(x, x).zone == "green"
    assert N.compare_activation(x, x.to(torch.float32)).reasons == ["dtype torch.float32 != torch.bfloat16"]
    assert N.exact_problem(x, x.to(torch.float32)).startswith("dtype")
    assert N.exact_problem(torch.tensor([0.0]), torch.tensor([-0.0])) == "bits differ"       # equal value, other bits
    assert N.exact_problem(torch.zeros(2), torch.zeros(3)).startswith("shape")
    assert N.exact_problem(torch.tensor([NAN]), torch.tensor([NAN])) is None


@pytest.mark.usefixtures("needs_torch")
@pytest.mark.parametrize("x, y, zone, why", [
    ([0.0, 0.0], [0.0, 0.0], "undefined", "zero reference and zero candidate"),
    ([0.0, 0.0], [1e-30, 0.0], "undefined", "zero reference"),
    ([1.0, 1.0], [0.0, 0.0], "fail", "relative_l2"), ([], [], "undefined", "empty"),
    ([1.0], [1.0, 2.0], "fail", "shape"), ([1.0, NAN], [1.0, NAN], "fail", "nonfinite"),
    ([1.0, 2.0], [1.0, INF], "fail", "nonfinite")])
def test_degenerate_inputs_are_never_a_pass(x, y, zone, why):
    c = N.compare_activation(torch.tensor(x, dtype=F64), torch.tensor(y, dtype=F64))
    assert c.zone == zone and why in " ".join(c.reasons)


@pytest.mark.usefixtures("needs_torch")
def test_a_zero_candidate_has_no_cosine_and_small_references_stay_visible():
    c = N.compare_activation(torch.ones(2), torch.zeros(2))
    assert c.cosine is None and "cosine undefined" in " ".join(c.reasons) and c.relative_l2 == 1.0
    tiny = torch.full((4,), 1e-20, dtype=F64)
    c = N.compare_activation(tiny, tiny)
    assert c.reference_norm == pytest.approx(2e-20) and c.reference_rms == pytest.approx(1e-20)
    assert c.zone == "investigate" and "reference RMS" in c.reasons[0]       # G4: equal vectors, still not green


def _logits(p):
    return torch.log(torch.tensor(p, dtype=F64))


@pytest.mark.usefixtures("needs_torch")
def test_distribution_metrics_by_hand():
    d = N.compare_distribution(_logits([0.5, 0.25, 0.25]), _logits([0.25, 0.5, 0.25]), kind="raw")
    assert d.total_variation == pytest.approx(0.25) and d.zone == "fail"
    m = 0.375
    want = 0.5 * (0.5 * math.log2(0.5 / m) + 0.25 * math.log2(0.25 / m)) * 2
    assert d.js_divergence_bits == pytest.approx(want) and d.top_overlap == {"1": 0.0, "5": 1.0, "10": 1.0}
    shift = N.compare_distribution(_logits([0.6, 0.4]), _logits([0.6, 0.4]) + 3.0, kind="raw")
    assert shift.zone == "green" and shift.logit_max_abs == pytest.approx(3.0)
    assert shift.centred_logit_max_abs == pytest.approx(0.0, abs=1e-12) and \
        shift.reference_margin == pytest.approx(math.log(1.5))
    apart = N.js_divergence(torch.tensor([1.0, 0.0], dtype=F64), torch.tensor([0.0, 1.0], dtype=F64))
    assert apart == pytest.approx(1.0)                 # disjoint supports: one bit, no infinity from zero mass


@pytest.mark.usefixtures("needs_torch")
def test_masking_is_not_corruption_and_different_supports_are_compared_over_the_full_vocabulary():
    x, y = _logits([0.5, 0.49, 0.01]), _logits([0.5, 0.49, 0.01])
    x[2] = -INF
    d = N.compare_distribution(x, y, kind="transformed")
    assert d.support_sizes == (2, 3) and d.changed_support_mass_candidate == pytest.approx(0.01)
    assert d.total_variation == pytest.approx(0.01) and d.changed_support_mass_reference == 0.0
    assert N.compare_distribution(x, x, kind="raw").zone == "fail"                       # raw logits are never masked
    for bad in ([NAN, 0.0, 0.0], [INF, 0.0, 0.0], [-INF, -INF, -INF]):
        assert N.compare_distribution(y, torch.tensor(bad, dtype=F64), kind="transformed").zone == "fail"
    assert N.compare_distribution(y, y[:2], kind="raw").zone == "fail"
    for p in ([0.5, 0.6], [-0.1, 1.1], [NAN, 1.0], []):
        assert N.distribution_problem(torch.tensor(p, dtype=F64))


def test_first_divergence_ends_the_comparable_prefix_and_keeps_the_generator_context():
    d = N.first_divergence([5, 6, 7, 8], [5, 6, 9, 8], reference_rng="abcd", candidate_rng="abcd")
    assert (d.index, d.comparable_generated_tokens, d.reference_token, d.candidate_token) == (2, 2, 7, 9)
    assert d.rng_state_equal is True
    assert N.divergence_zone(d, aligned_inputs_identical=True) == "fail"
    assert N.divergence_zone(d, aligned_inputs_identical=False) == "investigate"
    ended = N.first_divergence([5, 6], [5, 6, 7])
    assert (ended.index, ended.reference_token, ended.candidate_token) == (2, None, 7)
    assert N.divergence_zone(N.first_divergence([1], [1]), aligned_inputs_identical=True) == "green"


def test_averages_never_hide_a_violation():
    rows = [{"sequence": "long", "layer": 0, "position": i, "zone": "green", "relative_l2": 0.001} for i in range(98)]
    rows += [{"sequence": "short", "layer": 1, "position": 0, "zone": "fail", "relative_l2": 0.05}]
    s = N.summarize(rows, metrics=("relative_l2",))
    m = s["metrics"]["relative_l2"]
    assert s["zone"] == "fail" and m["mean"] < 0.005 and len(s["violations"]) == 1
    assert m["sequence_balanced_mean"] == pytest.approx((0.001 + 0.05) / 2)
    assert m["worst_at"] == {"sequence": "short", "layer": 1, "position": 0} and s["strata"]["layer"]["1"]["worst"] == "fail"
    assert m["p95"] == 0.001 and m["p99"] is None      # 99 values do not contain a 99th percentile tail
    assert N.worst([]) == "undefined" and N.summarize([], metrics=())["zone"] == "undefined"


def test_quantiles_count_toward_the_bad_side():
    v = [i / 100 for i in range(1, 101)]
    assert N.describe(v)["p99"] == 0.99 and N.describe(v)["worst"] == 1.0
    assert N.describe(v, higher_is_better=True)["p99"] == 0.02 and N.describe(v, higher_is_better=True)["worst"] == 0.01
