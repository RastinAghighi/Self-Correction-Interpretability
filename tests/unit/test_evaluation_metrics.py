"""Stage 5C judge-evaluation metrics: one-to-one matching, per-dimension and per-class results, noncontiguous
localization, relations, uncertain/censored labels, coverage (abstention cannot inflate), reproducibility, report
isolation, probability weighting and P1-P5 label agreement."""

from __future__ import annotations

import pytest

from selfcorr.annotation.evaluation.matching import MatchingConfig, match_events, set_iou
from selfcorr.annotation.evaluation.metrics import EvalConfig, EvalItem, evaluate
from selfcorr.errors import LeakageError
from selfcorr.testing.annotation_fixtures import annotate_text, ev, q, rel

TEXT = "We compute 3 + 4 = 8. Wait, 3 + 4 = 7, not 8. So the answer is 7."
REF_EVENTS = [ev("e1", "original_error", q(0, "3 + 4 = 8"), q(1, "not 8")), ev("r1", "explicit_recognition", q(1, "Wait,")),
              ev("c1", "reconsideration", q(1, "Wait,")), ev("a1", "correction_attempt", q(1, "3 + 4 = 7")),
              ev("o1", "successful_direct_repair", q(1, "3 + 4 = 7, not 8."))]
REF_RELS = [rel("r1", "e1", "recognizes"), rel("a1", "e1", "attempts_repair"), rel("o1", "e1", "outcome_of"),
            rel("o1", "a1", "realized_by")]
CFG = EvalConfig(n_boot=50)


def _ann(events, rels, tmp, **kw):
    res, _ = annotate_text(TEXT, events, rels, raw_root=tmp, **kw)
    return res.record


@pytest.fixture
def ref(tmp_path):
    return _ann(REF_EVENTS, REF_RELS, tmp_path / "ref")


def test_matching_is_one_to_one(ref, tmp_path):
    pred = _ann([ev("x1", "original_error", q(0, "3 + 4 = 8")), ev("x2", "original_error", q(0, "4 = 8")),
                 ev("u1", "unresolved_error"), ev("u2", "unresolved_error")],
                [rel("u1", "x1", "outcome_of"), rel("u2", "x2", "outcome_of")], tmp_path / "p")
    m = match_events(ref, pred)
    assert [r for r, _, _ in m.pairs].count("e1") == 1 and len([p for _, p, _ in m.pairs if p in ("x1", "x2")]) == 1
    assert ("e1", "x1") in {(r, p) for r, p, _ in m.pairs}                 # higher IoU wins deterministically
    assert "x2" in m.unmatched_predicted


def test_noncontiguous_iou_and_localization(ref, tmp_path):
    assert set_iou([(0, 4), (10, 14)], [(0, 4)]) == pytest.approx(0.5)
    pred = _ann([ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("o1", "unresolved_error")],
                [rel("o1", "e1", "outcome_of")], tmp_path / "p")
    rep = evaluate([EvalItem("t", "g", ref, pred)], CFG, report_kind="development")
    loc = rep["localization"]
    assert loc["noncontiguous_matched"] == 1 and loc["exact_rate"] == 0.0
    assert 0 < loc["mean_char_iou"] < 1 and loc["token_matched"] == 1 and loc["mean_onset_abs_chars"] == 0


def test_per_dimension_multilabel_and_relations(ref, tmp_path):
    pred = _ann([ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("r1", "explicit_recognition", q(1, "Wait,")),
                 ev("v1", "verification", q(1, "Wait,")), ev("a1", "correction_attempt", q(1, "3 + 4 = 7")),
                 ev("o1", "failed_recovery", q(1, "3 + 4 = 7, not 8."))],
                [rel("r1", "e1", "recognizes"), rel("a1", "e1", "attempts_repair"), rel("o1", "e1", "outcome_of"),
                 rel("o1", "a1", "realized_by")], tmp_path / "p")
    rep = evaluate([EvalItem("t", "g", ref, pred)], CFG, report_kind="development")["all_items"]
    assert rep["validity"]["committed_error_detection"]["f1"] == 1.0
    beh = rep["behavior"]
    assert beh["explicit_recognition"]["f1"] == 1.0 and beh["reconsideration"]["recall"] == 0.0
    assert beh["verification"]["precision"] == 0.0                         # overlapping behaviours scored separately
    out = rep["outcomes"]
    assert out["per_class"]["successful_direct_repair"]["recall"] == 0.0 and out["per_class"]["failed_recovery"]["precision"] == 0.0
    assert out["confusion"]["successful_direct_repair|failed_recovery"] == 1
    rel_ = rep["relations"]
    assert rel_["recognition"]["conditional_accuracy"] == 1.0 and rel_["repair"]["tp"] == 1
    assert rel_["outcome"]["conditional_accuracy"] is None and rel_["outcome"]["fn"] == 1  # o1 unmatched by kind: undefined, not 0


def test_uncertain_and_censored_labels_are_distinct_classes(tmp_path):
    trunc = "We add 15 + 27 = 41. Let me continue checking each digit"
    kw = dict(termination="max_new_tokens", max_new_tokens=len(trunc.encode()))
    ref = annotate_text(trunc, [ev("e1", "original_error", q(0, "15 + 27 = 41")), ev("x1", "censored")],
                        [rel("x1", "e1", "outcome_of")], raw_root=tmp_path / "r", **kw)[0].record
    pred = annotate_text(trunc, [ev("e1", "original_error", q(0, "15 + 27 = 41")), ev("x1", "uncertain")],
                         [rel("x1", "e1", "outcome_of")], raw_root=tmp_path / "p", **kw)[0].record
    rep = evaluate([EvalItem("t", "g", ref, pred)], CFG, report_kind="development")
    assert rep["all_items"]["outcomes"]["confusion"] == {"censored|uncertain": 1}
    assert rep["populations"]["confusion"] == {"excluded|excluded": 1}
    rep2 = evaluate([EvalItem("t", "g", ref, pred)], CFG.model_copy(update={"include_incomplete_traces": True}),
                    report_kind="development")
    assert rep2["populations"]["confusion"] == {"censored|uncertain": 1}


def test_abstention_cannot_inflate_all_items_metrics(ref, tmp_path):
    good = _ann(REF_EVENTS, REF_RELS, tmp_path / "g")
    abst = annotate_text(TEXT, response='{"rubric_version": "rubric-dev-v1", "abstain": {"reason": "hard"}, '
                                        '"events": [], "relations": []}', raw_root=tmp_path / "a")[0].record
    items = [EvalItem("t1", "g1", ref, good), EvalItem("t2", "g2", ref, abst), EvalItem("t3", "g3", ref, None)]
    rep = evaluate(items, CFG, report_kind="development")
    sel, allr = rep["answered_only"], rep["all_items"]
    assert sel["validity"]["committed_error_detection"]["recall"] == 1.0
    assert allr["validity"]["committed_error_detection"]["recall"] == pytest.approx(1 / 3)
    cov = rep["coverage"]
    assert cov["completion_rate"] == pytest.approx(1 / 3) and cov["abstention_rate"] == pytest.approx(1 / 3)
    assert cov["not_run_rate"] == pytest.approx(1 / 3)


def test_directly_correct_false_alarms_and_validity_confusion(tmp_path):
    clean = annotate_text("We compute 3 + 4 = 7. So the answer is 7.", [], [], raw_root=tmp_path / "c")[0].record
    fp = annotate_text("We compute 3 + 4 = 7. So the answer is 7.",
                       [ev("e1", "propagated_error", q(0, "3 + 4 = 7")), ev("e0", "original_error", q(1, "So the answer is 7.")),
                        ev("u1", "unresolved_error"), ev("u0", "unresolved_error")],
                       [rel("e1", "e0", "depends_on"), rel("u1", "e1", "outcome_of"), rel("u0", "e0", "outcome_of")],
                       raw_root=tmp_path / "f")
    assert fp[0].status == "invalid" or fp[0].record is None or fp[0].record.status != "annotated"  # causal order
    fp2 = annotate_text("We compute 3 + 4 = 7. So the answer is 7.",
                        [ev("e1", "original_error", q(0, "3 + 4 = 7")), ev("u1", "unresolved_error")],
                        [rel("u1", "e1", "outcome_of")], raw_root=tmp_path / "f2")[0].record
    rep = evaluate([EvalItem("t", "g", clean, fp2)], CFG, report_kind="development")["all_items"]["validity"]
    assert rep["error_free_false_alarm_rate"] == 1.0 and rep["confusion"] == {"none|original_error/committed": 1}


def test_repeat_consistency_and_report_isolation(ref, tmp_path):
    other = _ann([ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("u", "unresolved_error")],
                 [rel("u", "e1", "outcome_of")], tmp_path / "o")
    it = EvalItem("t", "g", ref, ref, repeats=[ref, other])
    r = evaluate([it], CFG, report_kind="development")["reproducibility"]
    assert r["run_pairs"] == 3 and r["status_agreement"] == 1.0 and r["mean_event_f1_between_runs"] < 1.0
    with pytest.raises(LeakageError, match="may only contain"):
        evaluate([EvalItem("t", "g", ref, ref, role="independent_acceptance")], CFG, report_kind="development")
    with pytest.raises(LeakageError):
        evaluate([EvalItem("t", "g", ref, ref, role="protected_diagnostic")], CFG, report_kind="independent_acceptance")
    with pytest.raises(LeakageError, match="inclusion probabilities"):
        evaluate([EvalItem("t", "g", ref, ref, role="independent_acceptance", sample_purpose="rare_event_enrichment")],
                 CFG, report_kind="natural_probability")
    w = evaluate([EvalItem("t", "g", ref, ref, role="independent_acceptance", sample_purpose="natural_distribution",
                           inclusion_probability=0.25)], CFG, report_kind="natural_probability")
    assert w["weighted"]["trace_error_presence_accuracy"] == 1.0


def test_class_specific_confidence_intervals_use_problem_groups(ref, tmp_path):
    miss = _ann([], [], tmp_path / "m")
    items = [EvalItem(f"t{i}", f"g{i // 2}", ref, ref if i % 2 == 0 else miss) for i in range(8)]
    rep = evaluate(items, EvalConfig(n_boot=200, seed=1), report_kind="development")
    d = rep["all_items"]["validity"]["committed_error_detection"]
    assert d["recall"] == 0.5 and d["f1_ci"] is not None and d["f1_ci"][0] <= d["f1"] <= d["f1_ci"][1]
    assert rep["n_groups"] == 4


def test_probe_label_agreement_only_with_token_coordinates(ref, tmp_path):
    rep = evaluate([EvalItem("t", "grp_a", ref, ref)], CFG, report_kind="development")
    assert rep["probe_labels"]["status"] == "not_configured"
    cfg = CFG.model_copy(update={"label_config": {
        "derivation_version": "probe-label-derivation-v2", "anchors": {"kind": "segment_end"},
        "tasks": [{"task": "P1", "horizons_tokens": [16]}, {"task": "P2"}], "include_incomplete_traces": False}})
    from selfcorr.testing.annotation_fixtures import provenance_record

    rep = evaluate([EvalItem("t", "grp_a", ref, ref)], cfg, report_kind="development", provenance=provenance_record())
    assert rep["probe_labels"]["P1"]["state_agreement"] == 1.0 and rep["probe_labels"]["P2"]["anchors"] > 0
    from selfcorr.annotation.sources import natural_source
    from selfcorr.contracts.semantic_annotation import semantic_view
    from selfcorr.contracts.reasoning_source import ReasoningSource

    view = semantic_view(ref, ReasoningSource(source_kind="natural_discovery", trace_id=ref.trace_id))
    rep = evaluate([EvalItem("t", "grp_a", view, view)], cfg, report_kind="development", provenance=provenance_record())
    assert rep["probe_labels"]["skipped"] == {"no_original_token_coordinates": 1}
    assert rep["populations"]["skipped_without_trace_annotations"] == 1
    assert natural_source  # imported for symmetry with other tests


def test_matching_parameters_are_recorded(ref):
    rep = evaluate([EvalItem("t", "g", ref, ref)], CFG, report_kind="development")
    assert rep["matching"]["criterion"] == "same_kind" and rep["config_digest"] == CFG.digest()
    strict = MatchingConfig(min_char_iou=0.99)
    assert strict.digest() != MatchingConfig().digest()


def test_items_without_definitive_reference_are_excluded_and_flagged(ref):
    unresolved = EvalItem("t2", "g2", None, ref, role="independent_acceptance", sample_purpose="natural_distribution",
                          inclusion_probability=0.5, reference_meta={"unresolved": True})
    ok = EvalItem("t1", "g1", ref, ref, role="independent_acceptance", sample_purpose="natural_distribution",
                  inclusion_probability=0.5)
    rep = evaluate([ok, unresolved], CFG, report_kind="natural_probability")
    assert rep["n_items"] == 1 and rep["excluded_without_reference"] == {"count": 1, "item_ids": ["t2"]}
    assert rep["reference_unresolved_items"] == 1
    assert any("conditional on resolution" in w for w in rep["warnings"])
    assert any("probability design compromised" in w for w in rep["warnings"])
    only_missing = evaluate([unresolved], CFG, report_kind="natural_probability")
    assert only_missing["weighted"]["trace_error_presence_accuracy"] is None
