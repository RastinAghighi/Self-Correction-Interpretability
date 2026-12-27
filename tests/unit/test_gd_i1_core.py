"""GD-I1 without numpy: statistics, sampling, eligibility, challenge partitions, projections and the draft design.

Expected values come from hand calculation or from a second implementation that shares no code with the module."""

from __future__ import annotations

import itertools
import json
import math
import random
from fractions import Fraction

import pytest

from selfcorr.config.loader import load_yaml
from selfcorr.dedup import challenge as ch
from selfcorr.dedup import question_eligibility as qe
from selfcorr.dedup import sampling as sp
from selfcorr.dedup import statistics as st
from selfcorr.dedup.inventory import load_pool_config
from selfcorr.dedup.profile import ProfileConfig, check_inventory, load_profile_config, plan
from selfcorr.dedup.projection import Scenario, derive, pairs_from_degree, project, quantity, remaining_time
from selfcorr.dedup.relationships import RelationshipVerdict
from selfcorr.dedup.task_context import assess
from selfcorr.errors import ConfigError, LeakageError, SafetyGateError, SchemaError
from selfcorr.testing.builders import make_problem

EQ = RelationshipVerdict("equivalent", "leakage_relevant", ("mathematical_equivalence",))
NO = RelationshipVerdict("not_equivalent", "not_leakage_relevant")
LEAK = RelationshipVerdict("not_equivalent", "leakage_relevant", ("shared_problem_specific_derivation",))
OPEN = RelationshipVerdict("uncertain", "uncertain")


# -- statistics ---------------------------------------------------------------------------------------------------------


def _tail(k: int, n: int, p: Fraction) -> Fraction:
    return sum((math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)), Fraction(0))


@pytest.mark.parametrize("k,n", [(1, 1), (1, 2), (3, 4), (5, 6), (8, 9), (1, 40), (20, 40), (39, 40), (57, 60), (2, 60)])
def test_lower_bound_solves_the_exact_binomial_equation(k, n):
    low = st.exact_lower_bound(k, n)
    for p, side in ((Fraction(low) - Fraction(1, 10 ** 9), -1), (Fraction(low) + Fraction(1, 10 ** 9), 1)):
        assert (_tail(k, n, p) - Fraction(1, 20)) * side > 0


def test_lower_bound_closed_forms_and_edges():
    for n in (1, 7, 59, 299, 2995):
        assert st.exact_lower_bound(n, n) == 0.05 ** (1 / n)
    assert st.exact_lower_bound(0, 0) is None and st.exact_lower_bound(0, 30) == 0.0
    assert 0.989 < st.exact_lower_bound(4950, 4960) < 4950 / 4960      # large n stays stable
    for bad in ((3, 2), (-1, 2), (True, 2)):
        with pytest.raises(ValueError):
            st.exact_lower_bound(*bad)
    values = [st.exact_lower_bound(k, 50) for k in range(51)]
    assert values == sorted(values)


def test_required_numbers_of_families():
    assert [st.trials_for_all_success(b) for b in (0.95, 0.98, 0.99, 0.995, 0.999)] == [59, 149, 299, 598, 2995]


def test_variants_of_one_family_are_one_trial_and_unknown_families_support_nothing():
    r = st.proportion([True] * 300, ["same"] * 300)
    assert r["estimate"] == 1.0 and r["families"] == 1 and r["lower_bound_95"] == pytest.approx(0.05)
    r = st.proportion([True, False, True, True], ["a", "a", "b", "c"])
    assert (r["successes"], r["trials"], r["family_successes"], r["families"]) == (3, 4, 2, 3)
    assert r["lower_bound_95"] == st.exact_lower_bound(2, 3) and r["bound_unit"].startswith("family")
    for r in (st.proportion([], []), st.proportion([True] * 500), st.proportion([True] * 500, range(500), independent=False)):
        assert r["lower_bound_95"] is None and r["inference"] == "not_established"


def test_no_result_ever_qualifies():
    perfect = st.proportion([True] * 5000, range(5000))
    states = {st.against_target(x, 0.99)["state"] for x in (
        perfect, st.proportion([True] * 100, range(100)), st.proportion([True] * 100), st.proportion([], []),
        st.proportion([True, False], [1, 2]))}
    assert states == {"estimate_and_individual_bound_meet_target", "estimate_meets_target_bound_does_not",
                      "estimate_meets_target_inference_not_established", "no_evidence", "below_target"}
    assert st.against_target(perfect, 0.99)["qualified"] is False


def test_stratified_estimate_by_hand():
    # N = 100 + 300; 3 of 10 and 12 of 20 -> (100 * .3 + 300 * .6) / 400 = 0.525
    r = st.stratified_estimate([{"population": 100, "sampled": 10, "successes": 3}, {"population": 300, "sampled": 20, "successes": 12}])
    var = (1 / 4) ** 2 * 0.9 * 0.3 * 0.7 / 9 + (3 / 4) ** 2 * (1 - 20 / 300) * 0.6 * 0.4 / 19
    assert r["estimate"] == pytest.approx(0.525) and r["standard_error"] == pytest.approx(math.sqrt(var))
    assert r["successes"] / r["sampled"] == 0.5                         # the unweighted number is another one
    gap = st.stratified_estimate([{"population": 100, "sampled": 10, "successes": 3}, {"population": 5, "sampled": 0, "successes": 0}])
    assert gap["estimate"] is None and gap["state"] == "not_established"
    assert st.stratified_estimate([])["state"] == "not_established"
    assert st.stratified_estimate([{"population": 4, "sampled": 4, "successes": 1}])["state"] == "census"
    nothing = st.stratified_estimate([{"population": 400, "sampled": 10, "successes": 0}])
    assert nothing["estimate"] == 0 and nothing["standard_error"] is None        # zero spread is not zero uncertainty
    with pytest.raises(ValueError):
        st.stratified_estimate([{"population": 2, "sampled": 3, "successes": 0}])


def test_stratified_estimator_is_unbiased_over_every_possible_sample():
    strata = [[1, 0, 0, 1], [1, 1, 0]]
    estimates = [st.stratified_estimate([{"population": 4, "sampled": 2, "successes": sum(a)},
                                         {"population": 3, "sampled": 2, "successes": sum(b)}])["estimate"]
                 for a in itertools.combinations(strata[0], 2) for b in itertools.combinations(strata[1], 2)]
    assert sum(estimates) / len(estimates) == pytest.approx(4 / 7)


# -- sampling -------------------------------------------------------------------------------------------------------------


def _records(n_a=60, n_b=25, n_c=4, protected=5):
    rows = [{"record_id": f"{s}{i:03d}", "dataset_id": s, "protected": False, "participates": i % 10 != 9, "stratum": f"s{i % 3}"}
            for s, n in (("a", n_a), ("b", n_b), ("c", n_c)) for i in range(n)]
    return rows + [{"record_id": f"p{i}", "dataset_id": "z", "protected": True, "participates": True, "stratum": "protected"}
                   for i in range(protected)]


PARAMS = dict(seed=5, sources=["a", "b", "c"], characterization_per_source=10, nested_index_sizes=[10, 30, 500], queries_per_source=6)


def test_design_ignores_input_order_survives_serialization_and_is_nested():
    rows = _records()
    d = sp.build_design(rows, **PARAMS)
    shuffled = rows[:]
    random.Random(1).shuffle(shuffled)
    assert sp.build_design(shuffled, **PARAMS) == d
    stored = json.loads(json.dumps(d))
    assert sp.design_problems(stored, shuffled, **PARAMS) == []
    small, middle, large = (set(i["members"]) for i in d["indexes"])
    assert small < middle < large and [len(small), len(middle)] == [10, 30]
    active = {r["record_id"] for r in rows if r["participates"] and not r["protected"]}
    assert large == active and d["indexes"][2]["state"] == "insufficient_population"
    assert d["indexes"][2]["shortfall"] == 500 - len(active)
    assert d["protected_index"]["members"] == [f"p{i}" for i in range(5)]
    assert sp.build_design(rows, **{**PARAMS, "seed": 6})["design_sha256"] != d["design_sha256"]


def test_small_sources_are_taken_completely_and_never_replaced():
    d = sp.build_design(_records(), **PARAMS)
    c = d["characterization"]["c"]
    assert (c["achieved"], c["shortfall"], c["state"]) == (4, 6, "insufficient_population")
    for s, sample in d["characterization"].items():
        ids = [r["record_id"] for r in sample["rows"]]
        assert len(ids) == len(set(ids)) and all(i.startswith(s) for i in ids)
        assert sum(r["weight"] for r in sample["rows"]) == pytest.approx(sample["frame_size"])
        for h in sample["strata"]:
            assert h["inclusion_probability"] == h["sampled"] / h["population"] and h["sampled"] >= 1
    assert all(i[1:] not in ("009", "019", "029") for s in d["queries"].values() for i in [r["record_id"] for r in s["rows"]])


def test_every_record_is_drawn_with_the_stated_probability():
    ids = [f"r{i}" for i in range(12)]
    counts = dict.fromkeys(ids, 0)
    for seed in range(3000):
        for i in sp.draw_order(ids, seed=seed, purpose="x")[:3]:
            counts[i] += 1
    assert all(abs(c / 3000 - 0.25) < 0.04 for c in counts.values())      # 5 standard errors


def test_allocation_properties():
    rng = random.Random(3)
    for _ in range(300):
        sizes = {f"s{i}": rng.randint(0, 40) for i in range(rng.randint(1, 7))}
        n = rng.randint(0, 120)
        got = sp.allocate(sizes, n)
        assert sum(got.values()) == min(n, sum(sizes.values())) and all(0 <= got[k] <= sizes[k] for k in got)
        if n >= sum(v > 0 for v in sizes.values()):
            assert all(got[k] >= 1 for k, v in sizes.items() if v)
    assert sp.allocate({"a": 90, "b": 10}, 20) == {"a": 18, "b": 2}


def test_altered_designs_foreign_sources_and_outcome_strata_are_refused():
    rows = _records()
    d = sp.build_design(rows, **PARAMS)
    broken = json.loads(json.dumps(d))
    broken["indexes"][1]["members"] = [m for m in broken["indexes"][1]["members"] if m not in broken["indexes"][0]["members"]][:30]
    assert any("not contained" in p for p in sp.design_problems(broken, rows, **PARAMS))
    assert sp.design_problems(d, rows[1:], **PARAMS)
    with pytest.raises(SchemaError):
        sp.build_design(rows + rows[:1], **PARAMS)
    with pytest.raises(SafetyGateError):
        sp.build_design(rows, **{**PARAMS, "sources": ["a", "b"]})
    with pytest.raises(ConfigError):
        sp.build_design(rows, **{**PARAMS, "nested_index_sizes": [30, 10]})
    for key in ("self_correction", "reasoning_length", "meta:solved_percentage", "classifier_score"):
        with pytest.raises(ConfigError, match="never an outcome"):
            sp.check_strata([key])


def test_source_weights():
    assert sp.source_weighted_mean({"a": 10.0, "b": 2.0}, {"a": 100, "b": 300}) == pytest.approx(4.0)
    assert sp.source_weighted_mean({"a": 10.0, "b": None}, {"a": 100, "b": 300}) is None


# -- eligibility ------------------------------------------------------------------------------------------------------------

NUMINA = {"origin": {"basis": "row_field", "field": "synthetic", "accepted": ["False"], "rejected": ["True"]},
          "validity": {"field": "problem_is_valid", "accepted": ["Yes"]},
          "reference": {"basis": "row_field", "field": "solution_is_valid", "accepted": ["Yes"]}}
FORMATS = ["integer", "fraction", "decimal", "expression", "assignment"]


def _assess(question="Compute 6 + 7.", answer="13", status="parsed", rules=NUMINA, meta=None, flags=(), defects=(), registry=None, **kw):
    metadata = {"question_type": "math-word-problem", "problem_is_valid": "Yes", "solution_is_valid": "Yes", "synthetic": False,
                **(meta or {})}
    rec = make_problem(source_dataset="numinamath_1_5", question=question, reference_answer=answer, source_metadata=metadata,
                       question_sha256=qe.question_digest(question), answer_check={"status": status, "method": "math_verify"},
                       eligibility={"status": "quarantined" if defects else "accepted", "reasons": list(defects), "flags": list(flags)})
    return qe.assess_record(rec, assess(question, adapter="hf_qa"), source_rules=rules, supported_formats=FORMATS, **kw)


def test_a_plain_record_is_eligible_but_its_real_prompt_length_stays_unverified():
    a = _assess()
    assert (a.disposition, a.reasons, a.origin, a.reference_basis) == ("eligible", (), "natural", "source_validated")
    assert a.prompt["compliance"] == "unverified" and a.prompt["tokens"] is None
    assert qe.Assessment.from_dict(json.loads(json.dumps(a.to_dict()))) == a


@pytest.mark.parametrize("change,code,disposition", [
    (dict(meta={"synthetic": True}), "synthetic_origin", "excluded"),
    (dict(meta={"synthetic": None}), "origin_unresolved", "pending"),
    (dict(meta={"problem_is_valid": None}), "problem_validity_not_affirmed", "pending"),
    (dict(meta={"problem_is_valid": "Incomplete"}), "incomplete_or_invalid_problem", "excluded"),
    (dict(meta={"question_type": "MCQ"}), "multiple_choice", "excluded"),
    (dict(meta={"question_type": "proof"}), "proof_only", "excluded"),
    (dict(meta={"solution_is_valid": "No"}), "reference_reliability_unestablished", "quarantined"),
    (dict(meta={"solution_is_valid": None}), "reference_reliability_unestablished", "pending"),
    (dict(question="Prove that the sum of two odd numbers is even."), "proof_only", "excluded"),
    (dict(question="Which is prime? (A) 4 (B) 5 (C) 6 (D) 8"), "multiple_choice", "excluded"),
    (dict(question="Find the area. <image>"), "missing_context", "quarantined"),
    (dict(question="Find the area of the triangle in the figure."), "missing_context", "quarantined"),
    (dict(question="What is 6 + 7? Hint: the answer is 13."), "answer_revealing_hint", "excluded"),
    (dict(question="What is 6 + 7? Hint: count upwards."), "hint_in_question", "quarantined"),
    (dict(question="Compute 6 + 7. Think step by step."), "artificial_reasoning_instruction", "excluded"),
    (dict(question="Compute 6 + 7. Only give the final answer."), "artificial_reasoning_instruction", "excluded"),
    (dict(question="(a) Find 6 + 7. (b) Find 9 - 2."), "several_questions_in_one_task", "quarantined"),
    (dict(question="Compute $6 + 7"), "incomplete_or_invalid_problem", "quarantined"),
    (dict(answer="(1, 2)"), "answer_format_not_validated", "pending"),
    (dict(answer="13 apples"), "answer_format_unsupported", "quarantined"),
    (dict(question="Compute sqrt 2 to the nearest hundredth.", answer="1.41"), "answer_format_unsupported", "quarantined"),
    (dict(status="conflicting"), "reference_disagreement", "quarantined"),
    (dict(answer=None, status="missing"), "reference_missing", "excluded"),
    (dict(flags=["model_generated_reference"]), "reference_model_generated", "quarantined"),
    (dict(flags=["reference_is_majority_vote"]), "reference_majority_vote", "quarantined"),
    (dict(rules={}), "origin_unresolved", "pending")])
def test_each_reason(change, code, disposition):
    a = _assess(**change)
    assert code in a.codes and a.disposition == disposition and a.participates


def test_every_reason_is_kept_and_a_record_is_counted_once():
    a = _assess("Prove that <image> holds. Think step by step.", meta={"synthetic": True, "question_type": "proof"}, status="proof", answer="proof")
    assert a.disposition == "excluded" and {"proof_only", "synthetic_origin", "missing_context", "artificial_reasoning_instruction"} <= a.codes
    rows = [a, _assess(), _assess(meta={"synthetic": True}), _assess(meta={"synthetic": None})]
    s = qe.summarize(rows)
    assert s["dispositions"] == {"eligible": 1, "excluded": 2, "quarantined": 0, "pending": 1}
    assert sum(s["reasons"].values()) > s["records_with_a_reason"] == 3
    assert sum(s["reason_combinations"].values()) == sum(s["dispositions"].values()) == 4
    assert s["reason_intersections"]["proof_only & synthetic_origin"] == 1


def test_prompt_budget_is_only_ever_measured_with_a_tokenizer():
    class Words:
        tokenizer_id, synthetic = "words", True

        def count_rendered(self, question):            # GD-I1.1, D3: the budget is that of the rendered input, here two words more
            return len(f"<user> {question} <assistant>".split())

    a = _assess(tokenizer=Words(), max_prompt_tokens=5)
    assert a.disposition == "excluded" and a.prompt["compliance"] == "exceeded_in_synthetic_tokens"
    assert _assess(tokenizer=Words(), max_prompt_tokens=6).prompt["compliance"] == "unverified"
    assert _assess(max_prompt_tokens=1).disposition == "eligible"        # nothing is guessed without a tokenizer


@pytest.mark.parametrize("raw,fmt", [
    ("42", "integer"), ("$-7$", "integer"), ("\\frac{3}{4}", "fraction"), ("3/4", "fraction"), ("0.125", "decimal"),
    ("\\boxed{2\\sqrt{3}}", "expression"), ("\\pi - 2", "expression"), ("\\sin x", "expression"), ("x = 5", "assignment"),
    ("(1, 2)", "tuple"), ("\\left(1, 2, 3\\right)", "tuple"), ("[0, 1)", "interval"), ("(-\\infty, 3)", "interval"), ("\\{1, 2\\}", "set"),
    ("1,000", None), ("40\\%", None), ("5 cm long", None), ("3 or 4", None), ("\\pm 2", None), ("x < 3", None), ("2, 3", None),
    ("x^2 + y^2 = 1", None), ("3.14...", None), ("", None), (None, None), ("\\text{yes it is}", None)])
def test_answer_formats(raw, fmt):
    got, note = qe.answer_format(raw)
    assert got == fmt and (got is not None or note)


def test_image_placeholders_never_give_automatic_identity():
    for q in ("Find x. ![f](f.png)", "Find x. <image>", "Find x. \\includegraphics{f}", "Find x. [asy] draw(); [/asy] <image>"):
        assert not assess(q, adapter="hf_qa").complete
    assert assess("Find x if a < b and b > c.", adapter="hf_qa").complete


# -- challenge ------------------------------------------------------------------------------------------------------------------


def _pair(i, family, category="equivalent", partition="development", a=None, b=None, **kw):
    return ch.ChallengePair(pair_id=f"p{i}", family=family, partition=partition, category=category, construction="x",
                            origin=kw.pop("origin", "controlled"), a=a or f"question {i} left", b=b or f"question {i} right",
                            source_a="s", source_b="t", **kw)


def test_related_families_cannot_cross_the_partitions():
    dev = _pair(1, "f", a="A tank loses x liters per hour. When is it empty?", b="When is the tank empty?")
    same = [_pair(2, "g", partition="acceptance", a=t, b="Something else entirely?") for t in (
        "a TANK loses  x liters per hour. When is it empty?", "A tank loses y liters per hour. When is it empty?",
        "A large tank loses 3 liters per hour. When is it empty?")]
    for p in same:
        assert ch.partition_problems([dev, p])
    assert ch.partition_problems([dev, _pair(3, "f", partition="acceptance", a="Count the primes below 90.", b="How many odd squares exist?")])
    good = ch.ChallengeSet(schema_version=1, challenge_id="c", label_status="synthetic_fixture", pairs=[
        dev, _pair(4, "h", partition="acceptance", a="Count the primes below 90.", b="How many primes are smaller than ninety?")])
    ch.check_partitions(good)
    with pytest.raises(LeakageError):
        ch.check_partitions(good.model_copy(update={"pairs": [dev, same[1]]}))
    # too short for a comparison of words: only the masked form shows the renamed variable and the changed number
    assert ch.partition_problems([_pair(5, "s", a="Solve 3x = 5.", b="Find x."), _pair(6, "t", partition="acceptance", a="Solve 7y = 2.", b="Why?")])


def test_labels_must_fit_their_category():
    assert _pair(1, "f", "leakage_relevant").gold == ("not_equivalent", "leakage_relevant")
    for kw in (dict(category="hard_negative", leakage_relevance="leakage_relevant"), dict(category="ambiguous", equivalence="equivalent",
               leakage_relevance="leakage_relevant"), dict(category="equivalent", protected_a=True, protected_b=True)):
        with pytest.raises(ValueError):
            _pair(1, "f", **kw)


def test_verification_metrics_by_hand():
    cats = ["equivalent"] * 4 + ["leakage_relevant"] * 3 + ["hard_negative"] * 3 + ["ambiguous"]
    pairs = [_pair(i, f"f{i}", c) for i, c in enumerate(cats)]
    bad = RelationshipVerdict("equivalent", "not_leakage_relevant")
    one = RelationshipVerdict("not_equivalent", "not_assessed")
    said = [EQ, EQ, OPEN, NO, LEAK, NO, one, NO, EQ, bad, LEAK]
    m = ch.verification_metrics(pairs, {p.pair_id: v for p, v in zip(pairs, said)})
    e, lk = m["equivalence"], m["leakage"]
    assert (e["precision"]["successes"], e["precision"]["trials"]) == (2, 3)          # one hard negative was called equivalent
    assert (e["recall"]["successes"], e["recall"]["trials"]) == (2, 4)                 # an abstention is a miss
    assert (e["recall_among_resolved"]["successes"], e["recall_among_resolved"]["trials"]) == (2, 3)
    assert (lk["recall"]["successes"], lk["recall"]["trials"]) == (3, 7)
    assert (lk["precision"]["successes"], lk["precision"]["trials"]) == (3, 5)          # the ambiguous pair counts against it
    assert m["verdict_states"] == {"incomplete": 1, "malformed": 1, "uncertain": 1, "verified": 8}
    assert m["confusion"]["equivalence"]["not_equivalent"] == {"equivalent": 1, "not_equivalent": 3, "unresolved": 2}
    assert ch.outcome(one) == ("unresolved", "unresolved")                              # non-equivalence says nothing about leakage
    both = ch.end_to_end_metrics(pairs, {"p0", "p4"}, {p.pair_id: v for p, v in zip(pairs, said)})
    assert both["equivalence_recall"]["successes"] == 1 and both["leakage_recall"]["successes"] == 2


def test_acceptance_is_frozen():
    c = ch.ChallengeSet(schema_version=1, challenge_id="c", label_status="synthetic_fixture", pairs=[_pair(1, "f")])
    base = dict(challenge=c, config_sha256="1" * 64, dedup_config_sha256="4" * 64, verifier={"model": "v"}, escalation=None, embedder={"e": 1})
    first = ch.acceptance_identity(**base)
    ch.check_acceptance(None, first)
    ch.check_acceptance(json.loads(json.dumps(first)), ch.acceptance_identity(**base))
    for change in (dict(config_sha256="2" * 64), dict(dedup_config_sha256="2" * 64), dict(verifier={"model": "w"}), dict(embedder={"e": 2})):
        with pytest.raises(SafetyGateError, match="already used"):
            ch.check_acceptance(first, ch.acceptance_identity(**{**base, **change}))
    with pytest.raises(SafetyGateError, match="damaged"):
        ch.check_acceptance({**first, "config_sha256": "3" * 64}, first)


# -- resources --------------------------------------------------------------------------------------------------------------------


def test_projection_by_hand_and_unknown_inputs_stay_unknown():
    p = project(Scenario(name="s", kind="nominal", questions=1000, average_degree=6, verifier_seconds_per_pair=0.5, embeddings_per_second=10,
                         escalation_fraction=0.1, reusable_fraction=0.5, gpu_price_per_hour=2))
    assert p["candidate_pairs"]["value"] == 3000 and p["remaining_obligations"]["value"] == 1500
    assert p["verifier_requests"]["value"] == pytest.approx(1650)
    assert p["compute_hours"]["value"] == pytest.approx(1650 * 0.5 / 3600 + 100 / 3600)
    assert p["gpu_expenditure"]["value"] == pytest.approx(2 * p["compute_hours"]["value"])
    assert {p[k]["basis"] for k in ("candidate_pairs", "gpu_expenditure")} == {"hypothetical"}
    assert p["storage_expenditure"] == {"value": None, "unit": "currency units", "basis": "unknown", "source": "GB * price * months"}
    empty = project(Scenario(name="e", kind="nominal", questions=10))
    assert empty["candidate_pairs"]["value"] is None and empty["candidate_pairs"]["basis"] == "unknown"
    assert derive(lambda a: a, "x", "s", quantity(3, "x", "measured", "m"))["basis"] == "estimated"
    assert remaining_time([1, 2], 0, 1.0)["basis"] == "unknown" and remaining_time([1, 2], 4, 8.0)["value"] == 4.0


def test_pairs_follow_the_average_degree_of_the_graph_and_not_top_k():
    edges = {(a, b) for a in range(9) for b in range(a + 1, 9) if (a * b) % 3 == 1}
    degree = [sum(x in e for e in edges) for x in range(9)]
    assert pairs_from_degree(9, sum(degree) / 9) == pytest.approx(len(edges))


# -- draft design ---------------------------------------------------------------------------------------------------------------------


def test_the_draft_design_states_the_approved_numbers_and_admits_nothing(registry, repo_root):
    cfg, _ = load_profile_config(repo_root / "configs" / "dedup" / "profile_v0.yaml")
    pool = load_pool_config(registry)
    assert check_inventory(cfg, registry, pool) == []
    p = plan(cfg, registry, pool)
    assert p["inventory"]["historical_rows_total"] == 1_039_545 and p["inventory"]["historical_protected_rows"] == 102_927
    assert set(p["inventory"]["admission_states"].values()) == {"candidate"}
    assert (p["sampling"]["characterization_records"], p["sampling"]["queries_per_index"]) == (6000, 3000)
    assert p["sampling"]["nested_index_sizes"] == [10000, 50000, 200000] and p["retrieval"]["combinations"] == 24
    assert p["targets"]["equivalence_retrieval_recall"]["families_needed_if_all_succeed"] == 299
    assert isinstance(p["projections"], str) and p["projections"].startswith("unknown")
    assert set(cfg.inventory.historical_rows.values()) == {sum(registry.datasets[d].size.published_rows.values())
                                                           for d in cfg.inventory.profiled}


def test_unapproved_statements_and_protected_sources_are_refused(registry, repo_root):
    raw = load_yaml(repo_root / "configs" / "dedup" / "profile_v0.yaml")

    def variant(**kw):
        doc = json.loads(json.dumps(raw))
        for path, value in kw.items():
            node, keys = doc, path.split("__")
            for k in keys[:-1]:
                node = node[k]
            node[keys[-1]] = value
        return doc

    for bad in (variant(eligibility__sources__deepmath_103k__origin={"basis": "source_statement", "note": "said so"}),
                variant(eligibility__tokenizer_id="x"), variant(eligibility__validated_formats=["tuple"]),
                variant(targets__silent_candidate_truncation=1), variant(challenge__acceptance_pairs=1),
                variant(inventory__deferred=["deepmath_103k"]), variant(sampling__strata__deepmath_103k=["reasoning_length"])):
        with pytest.raises((ValueError, ConfigError)):
            ProfileConfig.model_validate(bad)
    doc = json.loads(json.dumps(raw).replace("deepscaler_difficulty", "math500"))
    problems = check_inventory(ProfileConfig.model_validate(doc), registry, load_pool_config(registry))
    assert any("protected" in p for p in problems)


# -- GD-I1.1: the approved decisions in the draft -------------------------------------------------------------------------------------------


def test_the_draft_states_the_approved_decisions(registry, repo_root):
    from selfcorr.dedup.profile import prompt_budget

    cfg, _ = load_profile_config(repo_root / "configs" / "dedup" / "profile_v0.yaml")
    p = plan(cfg, registry, load_pool_config(registry))
    m = registry.model("deepseek_r1_distill_llama_8b")
    assert p["problems"] == [] and p["prompt"]["budget_tokens"] == 4096 and p["prompt"]["measured"] == "complete_rendered_generation_input"      # D3
    assert p["prompt"]["tokenizer"] == {"repository": m.hf_repo, "revision": m.tokenizer_revision, "files_sha256": dict(m.tokenizer_files_sha256)}
    assert p["prompt"]["compliance"].startswith("unverified") and p["prompt"]["special_tokens"] and p["prompt"]["chat_template"]
    assert {s: x["generation_and_pilot"].split(":")[0] for s, x in p["sources"].items()} == {                                                   # D1
        "deepmath_103k": "pending", "deepscaler_difficulty": "pending", "numinamath_1_5": "decided for each record"}
    assert all(x["profiling_and_contamination_analysis"] == "included" and "protected_overlap" in x for x in p["sources"].values())
    assert "only weighted" in p["sampling"]["aggregation"] and p["overlength_protected"]["exception"] == "none is approved"                     # D2, D5
    assert p["formal_qualification"]["qualified"] is False and "no simultaneous" in p["formal_qualification"]["now"]                            # D6
    assert (p["challenge"]["development_pairs"], p["challenge"]["acceptance_pairs"], sum(p["challenge"]["composition"].values())) == (800, 1200, 2000)
    assert set(cfg.eligibility.supported_formats).isdisjoint(qe.VALIDATION_PENDING) and cfg.eligibility.validated_formats == []                 # D4
    wrong = cfg.model_copy(update={"eligibility": cfg.eligibility.model_copy(update={"max_prompt_tokens": None, "prompt_policy": cfg.eligibility.prompt_policy.model_copy(
        update={"prompt_template": "tiny_test_v1"})})})
    assert len(prompt_budget(wrong, registry)[1]) == 2


def test_the_budget_ends_at_exactly_the_last_token():
    class Exact:
        tokenizer_id, synthetic = "exact", True

        def count_rendered(self, question):
            return int(question.split()[1])

    fits, over = (_assess(f"Compute {n} + 7.", tokenizer=Exact(), max_prompt_tokens=4096) for n in (4096, 4097))
    assert fits.disposition == "eligible" and over.codes == {"prompt_budget_exceeded"} and over.participates and over.question_sha256


def test_the_rendered_input_is_what_the_generation_would_send(needs_models):
    """With the tiny tokenizer of the tests: template, chat template and special tokens are part of the length."""
    from selfcorr.generation.models import tiny_tokenizer
    from selfcorr.generation.prompts import load_generation_config, render_prompt

    tok, cfg = tiny_tokenizer(), load_generation_config()[0].prompt_templates["tiny_test_v1"]
    from selfcorr.config.registry import Registry

    suffix = Registry.load().model("deepseek_r1_distill_llama_8b").chat_template.generation_suffix
    c = qe.RenderedPromptCounter(tok, "tiny_test_v1", cfg, tokenizer_id="tiny", synthetic=True, expected_suffix=suffix)
    n = len(render_prompt(tok, cfg, "Compute 6 + 7.").token_ids)
    assert c.count_rendered("Compute 6 + 7.") == n > len(tok.encode("Compute 6 + 7."))
    assert _assess(tokenizer=c, max_prompt_tokens=n).disposition == "eligible" and _assess(tokenizer=c, max_prompt_tokens=n - 1).disposition == "excluded"
    other = cfg.model_copy(update={"user_template": "{question}"})
    assert c.spec() != qe.RenderedPromptCounter(tok, "x", other, tokenizer_id="tiny", synthetic=True, expected_suffix=suffix).spec()
    with pytest.raises(ValueError, match="special tokens"):
        qe.RenderedPromptCounter(tok, "tiny_test_v1", cfg, tokenizer_id="tiny", synthetic=True, expected_suffix="<other>")
