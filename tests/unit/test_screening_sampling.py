"""Stage 5B candidate screening (signals, not labels) and seeded sampling for the three purposes."""

from __future__ import annotations

import pytest

from selfcorr.annotation.sampling import (
    SamplingUnit,
    active_sample,
    check_sample_isolation,
    enrichment_sample,
    probability_sample,
    sample_groups,
)
from selfcorr.annotation.screening import ScreeningConfig, disagreement_score, screen_trace
from selfcorr.annotation.sources import intervention_source, natural_source
from selfcorr.contracts.human_validation import CandidateScreening, SampleSet
from selfcorr.contracts.reasoning_source import InterventionProvenance
from selfcorr.errors import ConfigError, LeakageError, SchemaError
from selfcorr.testing.annotation_fixtures import annotate_text, ev, provenance_record, q, rel, synthetic_trace, toy_vocab

V = toy_vocab()
P = provenance_record()
CFG = ScreeningConfig(long_distance_chars=60)


def _trace(text, row="0", group="grp_a", **kw):
    return synthetic_trace(text, V.encode(text), problem_row=row, group=group, **kw)


def _screen(text, judges=(), **kw):
    t = _trace(text, **kw)
    return screen_trace(t, natural_source(t), config=CFG, provenance=P, judge_annotations=judges)


def _cats(s: CandidateScreening) -> set[str]:
    return {c.category for c in s.candidates}


@pytest.mark.parametrize("text, expected", [
    ("We compute 3 + 4 = 8. Wait, 3 + 4 = 7, not 8. So the answer is 7.", {"successful_direct_repair"}),
    ("We compute 3 + 4 = 8. Then 3 + 4 = 7 gives 7.", {"implicit_recognition"}),
    ("We compute 3 + 4 = 7. Actually 3 + 4 = 8.", {"harmful_revision"}),
    ("We compute 3 + 4 = 8. Wait, 3 + 4 = 9.", {"failed_correction_attempt"}),
    ("We compute 3 + 4 = 8. Then 8 * 2 = 16.", {"propagated_error"}),
    ("So 3 + 4 = 8 and 5 * 2 = 11.", {"multiple_independent_errors"}),
    ("Suppose x = 2. That doesn't work. So x = 3.", {"rejected_exploratory_hypothesis"}),
    ("We get 3 + 4 = 8. Alternatively, count up from 3 to 7.", {"successful_alternative_recovery"}),
])
def test_deterministic_rare_event_signals(text, expected):
    s = _screen(text)
    assert expected <= _cats(s), (_cats(s), [x.name for x in s.signals])
    assert s.is_ground_truth is False
    assert all(c.sources == ["deterministic"] for c in s.candidates)


def test_screening_makes_no_ground_truth_claims():
    # Correction language alone is a cue, not a repair; a correct trace with "wait" yields no repair candidate.
    s = _screen("Wait, let me double-check: 3 + 4 = 7. The answer is 7.")
    assert "successful_direct_repair" not in _cats(s) and any(x.family == "correction_cue" for x in s.signals)
    with pytest.raises(SchemaError):
        CandidateScreening.from_dict({**s.to_dict(), "is_ground_truth": True})


def test_truncation_and_long_distance_signals():
    s = _screen("We compute 3 + 4 = 7 and keep going", termination="max_new_tokens", max_new_tokens=len(
        V.encode("We compute 3 + 4 = 7 and keep going")))
    assert "truncated_trace" in _cats(s)
    far = "We compute 3 + 4 = 8. " + "Then we continue with other details. " * 3 + "Wait, 3 + 4 = 7."
    assert "long_distance_correction" in _cats(_screen(far))
    assert "long_distance_correction" not in _cats(_screen("We compute 3 + 4 = 8. Wait, 3 + 4 = 7."))


def test_judge_signals_and_disagreement(tmp_path):
    text = "We compute 3 + 4 = 8. Wait, 3 + 4 = 7, not 8. So the answer is 7."
    r1, t = annotate_text(text, [ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("a1", "correction_attempt", q(1, "3 + 4 = 7")),
                                 ev("o1", "successful_direct_repair", q(1, "3 + 4 = 7, not 8."))],
                          [rel("a1", "e1", "attempts_repair"), rel("o1", "e1", "outcome_of"), rel("o1", "a1", "realized_by")],
                          vocab=V, raw_root=tmp_path / "a")
    r2, _ = annotate_text(text, [ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("x1", "unresolved_error")],
                          [rel("x1", "e1", "outcome_of")], vocab=V, raw_root=tmp_path / "b",
                          config=None)
    s = screen_trace(t, natural_source(t), config=CFG, provenance=P, judge_annotations=[r1.record, r2.record])
    assert any(c.category == "successful_direct_repair" and "judge" in c.sources for c in s.candidates)
    assert 0 < disagreement_score(s) <= 1
    assert s.judge_annotation_ids == [r1.record.annotation_id, r2.record.annotation_id]
    one = screen_trace(t, natural_source(t), config=CFG, provenance=P, judge_annotations=[r1.record])
    assert disagreement_score(one) == 0.0


def test_screening_is_reproducible_and_versioned():
    a, b = _screen("We compute 3 + 4 = 8. Wait, 3 + 4 = 7."), _screen("We compute 3 + 4 = 8. Wait, 3 + 4 = 7.")
    assert a == b
    t = _trace("We compute 3 + 4 = 8.")
    other = screen_trace(t, natural_source(t), config=ScreeningConfig(), provenance=P)
    assert other.config_digest != CFG.digest() and other.screening_version == "candidate-screening-v1"


def test_intervention_traces_are_screened_with_their_source_kind():
    t = _trace("We compute 3 + 4 = 8. Wait, 3 + 4 = 7.")
    iv = InterventionProvenance(intervention_id="iv1", condition="periodic_insertion", method="insert_wait",
                                inserted_spans=[{"char_start": 22, "char_end": 27}])
    s = screen_trace(t, intervention_source(t, iv), config=CFG, provenance=P)
    assert s.source_kind == "intervention"


# ------------------------------------------------------------------------------------------------ sampling


def _units(n=40, strata=("a", "b")):
    return [SamplingUnit(unit_id=f"u{i:03d}", group_id=f"g{i // 2}", source_kind="natural_discovery",
                         stratum=strata[i % len(strata)]) for i in range(n)]


def test_simple_random_sampling_probabilities_and_reproducibility():
    s1 = probability_sample(_units(), n=10, seed=7, provenance=P)
    s2 = probability_sample(_units(), n=10, seed=7, provenance=P)
    s3 = probability_sample(_units(), n=10, seed=8, provenance=P)
    assert s1 == s2 and [i.unit_id for i in s1.items] != [i.unit_id for i in s3.items]
    assert s1.purpose == "natural_distribution" and s1.frame_size == 40
    assert all(i.inclusion_probability == pytest.approx(10 / 40) for i in s1.items)
    ex = probability_sample(_units(), n=10, seed=7, provenance=P, exclude_groups={"g0", "g1"})
    assert ex.frame_size == 36 and ex.excluded_group_count == 2
    assert all(i.inclusion_probability == pytest.approx(10 / 36) for i in ex.items)
    assert not {"g0", "g1"} & sample_groups([ex])


def test_stratified_sampling_records_n_h_over_N_h():
    units = _units(30, strata=("a", "b", "c"))[:-4]     # unequal strata: a=9, b=9, c=8
    s = probability_sample(units, per_stratum={"a": 3, "c": 4}, seed=1, provenance=P)
    assert s.design == "stratified_random" and s.stratum_frame_sizes == {"a": 9, "b": 9, "c": 8}
    for it in s.items:
        assert it.inclusion_probability == pytest.approx({"a": 3 / 9, "c": 4 / 8}[it.stratum])
    bad = s.to_dict()
    bad["items"][0]["inclusion_probability"] = 0.5
    with pytest.raises(SchemaError, match="n_h / N_h"):
        SampleSet.from_dict(bad)
    with pytest.raises(ConfigError, match="exceeds"):
        probability_sample(units, per_stratum={"a": 99}, seed=1, provenance=P)


def test_mixed_source_frames_are_refused():
    units = _units(4) + [SamplingUnit(unit_id="iv", group_id="gx", source_kind="intervention")]
    with pytest.raises(ConfigError, match="mix"):
        probability_sample(units, n=2, seed=0, provenance=P)


def _screenings():
    texts = ["We compute 3 + 4 = 8. Wait, 3 + 4 = 7.", "We compute 3 + 4 = 7. Actually 3 + 4 = 8.",
             "We compute 3 + 4 = 8. Then 3 + 4 = 7 gives 7.", "So 3 + 4 = 8 and 5 * 2 = 11.",
             "We compute 3 + 4 = 7.", "Suppose x = 2. That doesn't work. So x = 3."]
    return [_screen(t, row=str(i), group=f"grp_{i}") for i, t in enumerate(texts)]


def test_enrichment_is_non_probability_and_records_reasons():
    s = enrichment_sample(_screenings(), per_category={"harmful_revision": 1, "successful_direct_repair": 2,
                                                       "multiple_independent_errors": 1}, seed=3, provenance=P)
    assert s.purpose == "rare_event_enrichment" and s.design == "enrichment"
    assert all(i.inclusion_probability is None for i in s.items)
    assert all(any(r.startswith("candidate:") for r in i.selection_reasons) for i in s.items)
    assert s.stratum_sample_sizes == {"harmful_revision": 1, "successful_direct_repair": 1,
                                      "multiple_independent_errors": 1}   # shortfall visible, nothing invented
    bad = s.to_dict()
    bad["items"][0]["inclusion_probability"] = 0.2
    with pytest.raises(SchemaError, match="non-probability"):
        SampleSet.from_dict(bad)


def test_active_sampling_and_diversity():
    pytest.importorskip("numpy")
    from selfcorr.dedup.backends import HashingEmbedder

    scr = _screenings()
    score = {s.trace_id: float(i % 3) for i, s in enumerate(scr)}
    a = active_sample(scr, n=3, seed=0, provenance=P, score=lambda s: score[s.trace_id])
    assert [score[i.unit_id] for i in a.items] == [2.0, 2.0, 1.0] and a.design == "active_ranked"
    assert all(i.inclusion_probability is None for i in a.items)
    texts = {s.trace_id: f"text {i}" for i, s in enumerate(scr)}
    d = active_sample(scr, n=3, seed=0, provenance=P, embedder=HashingEmbedder(64), texts=texts)
    assert d.design == "active_diverse" and d.diversity_embedder["backend"] == "hashing" and len(d.items) == 3


def test_active_development_never_enters_acceptance():
    scr = _screenings()
    dev = active_sample(scr, n=2, seed=0, provenance=P)
    with pytest.raises(LeakageError):
        check_sample_isolation([dev], [])
    units = [SamplingUnit(unit_id=s.trace_id, group_id=s.group_id, source_kind="natural_discovery") for s in scr]
    leaky = probability_sample(units, n=6, seed=0, provenance=P)
    with pytest.raises(LeakageError, match="overlap"):
        check_sample_isolation([leaky], [dev])
    clean = probability_sample(units, n=4, seed=0, provenance=P, exclude_groups=sample_groups([dev]))
    check_sample_isolation([clean], [dev])
