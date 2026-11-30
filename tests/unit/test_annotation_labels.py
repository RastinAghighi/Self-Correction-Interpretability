"""Stage 5A label derivation: activation-position causality, uncertain onsets, active vs historical errors, window
status, censoring, populations, groups and splits.

These tests check the *downstream interpretation of supplied annotations* (scripted judge output written by hand).
They say nothing about any real judge's ability to find mathematical errors."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from selfcorr.annotation.labels import (
    LabelDerivationError,
    anchors_for,
    assign_population,
    check_group_isolation,
    derive_labels,
    event_aligned_positions,
    load_label_config,
    trace_balanced_weights,
)
from selfcorr.contracts import load_record
from selfcorr.contracts.probe_labels import ProbeLabelCandidate, ProbeLabelSet
from selfcorr.testing.annotation_fixtures import MOCK_INCORRECT, annotate_text, ev, judge_json, provenance_record, q, rel

REPO = Path(__file__).resolve().parents[2]
# ASCII text + toy byte vocabulary: token index == character index (one byte token per character).
TEXT = "We compute 3 + 4 = 8. Hmm, let me check. Wait, 3 + 4 = 7, not 8. Let me verify: 7 is right. Answer 7."
P = TEXT.index
N = len(TEXT)
WAIT, FIX = P("Wait"), P("3 + 4 = 7")
FIX_SEEN = P("3 + 4 = 7, not 8.") + len("3 + 4 = 7, not 8.")  # observation boundary of o1
VERIFY = P("Let me verify")


def config(**over):
    data = {"derivation_version": "probe-label-derivation-v2",
            "anchors": {"kind": "token_stride", "stride_tokens": 1},
            "tasks": [{"task": "P1", "horizons_tokens": [12]}, {"task": "P2"},
                      {"task": "P3", "horizons_tokens": [12], "include_suspicion": False},
                      {"task": "P4", "horizons_tokens": [12]}, {"task": "P5", "horizons_tokens": [12]}],
            "include_incomplete_traces": False}
    data.update(over)
    return load_label_config(data)


EVENTS = [ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("s1", "error_suspicion", q(1, "Hmm, let me check.")),
          ev("r1", "explicit_recognition", q(2, "Wait,")), ev("c1", "reconsideration", q(2, "Wait,")),
          ev("a1", "correction_attempt", q(2, "3 + 4 = 7")),
          ev("o1", "successful_direct_repair", q(2, "3 + 4 = 7, not 8.")),
          ev("v1", "verification", q(3, "Let me verify: 7 is right."))]
RELS = [rel("s1", "e1", "suspects"), rel("r1", "e1", "recognizes"), rel("c1", "e1", "reconsiders"),
        rel("a1", "e1", "attempts_repair"), rel("o1", "e1", "outcome_of"), rel("o1", "a1", "realized_by"),
        rel("v1", "o1", "verifies")]


def annotation(events=EVENTS, relations=RELS, text=TEXT, **kw):
    res, _ = annotate_text(text, events, relations, **kw)
    assert res.status == "annotated", [a.error for a in res.record.attempts]
    return res.record


def labels(events=EVENTS, relations=RELS, cfg=None, text=TEXT, **kw) -> ProbeLabelSet:
    return derive_labels(annotation(events, relations, text, **kw), cfg or config(), provenance_record())


def at(ls, task, p):
    return next(c for c in ls.candidates if c.task == task and c.activation_token == p)


# ---------------------------------------------------------------------------------------------------- config


def test_open_parameters_must_be_configured_explicitly():
    data = yaml.safe_load((REPO / "configs/annotation/annotation.yaml").read_text(encoding="utf-8"))
    with pytest.raises(LabelDerivationError):
        load_label_config(data["label_derivation"])
    with pytest.raises(LabelDerivationError, match="horizons"):
        config(tasks=[{"task": "P1"}])
    with pytest.raises(LabelDerivationError, match="include_suspicion"):
        config(tasks=[{"task": "P3", "horizons_tokens": [5]}])
    with pytest.raises(LabelDerivationError):
        config(repaired_errors_remain_existing=True)  # removed: P2 targets active invalidity


# ---------------------------------------------------------------------------------------------------- causality


def test_activation_exactly_at_and_just_before_target_onset():
    ls = labels()
    before, at_onset, inside = at(ls, "P1", FIX - 1), at(ls, "P1", FIX), at(ls, "P1", FIX + 3)
    assert before.state == "positive" and before.target_onset_token == FIX > before.activation_token
    assert at_onset.state == "ineligible" and at_onset.reason == "activation at the target onset"
    assert inside.state == "ineligible" and inside.reason == "activation has processed target evidence"
    assert at(ls, "P1", FIX - 13).state == "negative"   # onset just beyond the horizon p + 12
    assert at(ls, "P1", FIX - 12).state == "positive"   # onset exactly at p + h
    assert at(ls, "P1", FIX_SEEN - 1).state == "negative" and at(ls, "P1", FIX_SEEN - 1).subtype["prior_target_ids"] == ["o1"]
    for c in ls.candidates:
        if c.state == "positive" and c.analysis == "prospective":
            assert c.activation_token < c.target_onset_token <= c.activation_token + c.horizon_tokens


def test_activation_inside_an_uncertain_onset_interval_abstains():
    onset_from = P("let me check")
    events = [ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("u1", "unresolved_error"),
              ev("c1", "reconsideration", q(2, "Wait,"), onset_from=q(1, "let me check"))]
    cfg = config(tasks=[{"task": "P4", "horizons_tokens": [40]}])
    ls = labels(events, [rel("u1", "e1", "outcome_of")], cfg=cfg)
    assert at(ls, "P4", onset_from - 1).state == "positive"
    for p in (onset_from, onset_from + 5, WAIT - 1):
        c = at(ls, "P4", p)
        assert c.state == "uncertain" and c.reason == "activation inside an uncertain target-onset interval"
    assert at(ls, "P4", WAIT).state == "ineligible"
    straddle = labels(events, [rel("u1", "e1", "outcome_of")], cfg=config(tasks=[{"task": "P4", "horizons_tokens": [3]}]))
    assert at(straddle, "P4", onset_from - 2).reason == "target onset interval straddles the horizon"


def test_anchor_policies_are_event_independent():
    full, bare = annotation(), annotation([], [])
    for policy in ({"kind": "segment_end"}, {"kind": "token_stride", "stride_tokens": 7}):
        cfg = config(anchors=policy)
        assert anchors_for(full, cfg.anchors) == anchors_for(bare, cfg.anchors)
    seg = anchors_for(full, config(anchors={"kind": "segment_end"}).anchors)
    assert seg == [P("Hmm") - 1, WAIT - 1, VERIFY - 1, P("Answer") - 1, N - 1]
    assert anchors_for(full, config(anchors={"kind": "token_stride", "stride_tokens": 10}).anchors)[:2] == [9, 19]
    pos = event_aligned_positions(full, ["successful_direct_repair"], [-4, 0, 4])
    assert [p["token"] for p in pos] == [FIX - 4, FIX, FIX + 4] and {p["analysis"] for p in pos} == {
        "descriptive_event_aligned"}


def test_window_status_distinguishes_termination_observation_and_truncation():
    ls = labels()
    assert at(ls, "P4", 0).window_status == "fully_observed"
    end = at(ls, "P1", N - 3)
    assert end.state == "negative" and end.window_status == "closed_by_natural_termination"
    trunc = dict(termination="max_new_tokens", max_new_tokens=N)
    events = [ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("x1", "censored")]
    cut = labels(events, [rel("x1", "e1", "outcome_of")], cfg=config(include_incomplete_traces=True), **trunc)
    tail = at(cut, "P1", N - 3)
    assert tail.state == "censored" and tail.window_status == "truncated_before_horizon"
    assert at(cut, "P1", 40).state == "negative" and at(cut, "P1", 40).window_status == "fully_observed"
    assert at(cut, "P5", N - 3).state == "censored"
    assert cut.population.quota_class == "censored"
    excluded = labels(events, [rel("x1", "e1", "outcome_of")], **trunc)
    assert excluded.derivation_status == "not_derivable" and excluded.population.quota_class == "excluded"
    comparable = trace_balanced_weights([ls], "P1", 12, window_statuses={"fully_observed"})
    assert all(at(ls, "P1", p).window_status == "fully_observed" for _, p, _, _ in comparable)
    with pytest.raises(ValueError, match="truncated"):
        ProbeLabelCandidate(task="P1", analysis="prospective", activation_token=5, full_activation_token=9,
                            horizon_tokens=10, window_status="truncated_before_horizon", state="negative")


def test_contract_rejects_targets_at_or_before_the_activation():
    with pytest.raises(ValueError, match="strictly after"):
        ProbeLabelCandidate(task="P1", analysis="prospective", activation_token=47, full_activation_token=51,
                            horizon_tokens=10, window_status="fully_observed", state="positive",
                            target_event_ids=["o1"], target_onset_token=47)
    with pytest.raises(ValueError, match="horizon"):
        ProbeLabelCandidate(task="P4", analysis="prospective", activation_token=5, full_activation_token=9,
                            state="negative")


# ---------------------------------------------------------------------------------------------------- tasks


def test_p2_active_versus_historical_errors():
    ls = labels()
    assert at(ls, "P2", 15).state == "uncertain"           # e1 not yet fully observed
    assert at(ls, "P2", 19).state == "positive" and at(ls, "P2", 19).subtype["active_error_types"] == ["original"]
    assert at(ls, "P2", FIX_SEEN - 2).state == "uncertain"  # repair in progress
    done = at(ls, "P2", FIX_SEEN - 1)
    assert done.state == "negative" and done.subtype["historical_error_ids"] == ["e1"]


def test_repair_of_one_error_does_not_resolve_its_dependents():
    text = "We compute 3 + 4 = 8. So 8 * 2 = 16. Wait, 3 + 4 = 7, not 8. Answer 16."
    seen = text.index("3 + 4 = 7, not 8.") + len("3 + 4 = 7, not 8.")
    base = [ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("e2", "propagated_error", q(1, "8 * 2 = 16")),
            ev("a1", "correction_attempt", q(2, "3 + 4 = 7"))]
    rels = [rel("e2", "e1", "depends_on"), rel("a1", "e1", "attempts_repair"), rel("o1", "a1", "realized_by"),
            rel("o1", "e1", "outcome_of")]
    only_e1 = labels(base + [ev("o1", "successful_direct_repair", q(2, "3 + 4 = 7, not 8.")),
                             ev("u2", "unresolved_error")], rels + [rel("u2", "e2", "outcome_of")], text=text,
                     final=MOCK_INCORRECT)
    c = at(only_e1, "P2", seen - 1)
    assert c.state == "positive" and c.target_event_ids == ["e2"] and c.subtype["historical_error_ids"] == ["e1"]
    assert only_e1.population.quota_class == "successful_correction"
    assert only_e1.population.error_resolution == {"e1": "repaired_direct", "e2": "unresolved"}
    both = labels(base + [ev("o1", "successful_alternative_recovery", q(2, "3 + 4 = 7, not 8."))],
                  rels + [rel("o1", "e2", "outcome_of")], text=text)
    assert at(both, "P2", seen - 1).state == "negative"
    assert sorted(at(both, "P2", seen - 1).subtype["historical_error_ids"]) == ["e1", "e2"]


def test_p3_p4_p5_semantics():
    ls = labels()
    assert at(ls, "P3", 4).state == "ineligible"                       # no active error yet
    assert at(ls, "P3", WAIT - 1).state == "positive" and at(ls, "P3", WAIT - 1).target_event_ids == ["r1"]
    sus = labels(cfg=config(tasks=[{"task": "P3", "horizons_tokens": [12], "include_suspicion": True}]))
    assert at(sus, "P3", P("Hmm") - 1).target_event_ids == ["s1"]
    assert at(ls, "P4", WAIT - 1).state == "positive" and at(ls, "P4", WAIT - 1).subtype["prefix_state"] == "erroneous"
    assert at(ls, "P4", VERIFY - 1).state == "negative"                # verification alone is not reconsideration
    p5 = at(ls, "P5", FIX - 1)
    assert p5.state == "positive" and p5.subtype["attempt_in_window"] is True
    assert at(ls, "P5", FIX_SEEN - 1).state == "ineligible"            # error now historical
    false_rec = [ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("f1", "false_recognition", q(1, "Hmm,")),
                 ev("u1", "unresolved_error")]
    fr = labels(false_rec, [rel("u1", "e1", "outcome_of")])
    assert not any(c.state == "positive" for c in fr.candidates if c.task == "P3")
    hypo = labels([ev("h1", "original_error", q(0, "3 + 4 = 8"), commitment="exploratory")], [])
    assert hypo.population.quota_class == "directly_correct"
    assert all(c.state == "negative" for c in hypo.candidates if c.task == "P2")
    assert at(hypo, "P1", 4).subtype["control"] is True


# ---------------------------------------------------------------------------------------------------- populations

S = "We compute 3 + 4 = 8. Then 5 + 5 = 11. Wait, 3 + 4 = 7. Also 5 + 5 is 10, mostly. Answer 17."


def pop(events, relations, **kw):
    return assign_population(annotation(events, relations, text=S, **kw), include_incomplete=False)


def test_population_partial_versus_successful_recovery_of_independent_errors():
    e1, e2 = ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("e2", "original_error", q(1, "5 + 5 = 11"))
    a1, a2 = ev("a1", "correction_attempt", q(2, "3 + 4 = 7")), ev("a2", "correction_attempt", q(3, "5 + 5 is 10"))
    fix1 = ev("o1", "successful_direct_repair", q(2, "3 + 4 = 7"))
    part2 = ev("p2", "partial_recovery", q(3, "5 + 5 is 10, mostly"))
    r_fix = [rel("a1", "e1", "attempts_repair"), rel("o1", "e1", "outcome_of"), rel("o1", "a1", "realized_by")]
    r_part = [rel("a2", "e2", "attempts_repair"), rel("p2", "e2", "outcome_of"), rel("p2", "a2", "realized_by")]
    mixed = pop([e1, e2, a1, a2, fix1, part2], r_fix + r_part, final=MOCK_INCORRECT)
    assert mixed.quota_class == "successful_correction" and mixed.positive_subtypes == ["direct_repair"]
    assert mixed.error_resolution == {"e1": "repaired_direct", "e2": "partially_repaired"}
    u1 = ev("u1", "unresolved_error")
    partial_only = pop([e1, e2, a2, part2, u1], r_part + [rel("u1", "e1", "outcome_of")], final=MOCK_INCORRECT)
    assert partial_only.quota_class == "unsuccessful_correction"
    unconfirmed = ev("p2", "partial_recovery", q(3, "not in the text"))
    vague = pop([e1, e2, a2, unconfirmed, u1], r_part + [rel("u1", "e1", "outcome_of")], final=MOCK_INCORRECT)
    assert vague.quota_class == "uncertain" and vague.error_resolution["e2"] == "uncertain"
    unconfirmed_fix = ev("o1", "successful_direct_repair", q(2, "3 + 4 = 6"))
    not_pos = pop([e1, a1, unconfirmed_fix], r_fix, final=MOCK_INCORRECT)
    assert not_pos.quota_class == "uncertain"  # an unconfirmed repair never makes a primary positive


def test_censored_partial_recovery_is_never_a_definite_negative():
    e2, a2 = ev("e2", "original_error", q(1, "5 + 5 = 11")), ev("a2", "correction_attempt", q(3, "5 + 5 is 10"))
    part2, cens = ev("p2", "partial_recovery", q(3, "5 + 5 is 10, mostly")), ev("x2", "censored")
    rels = [rel("a2", "e2", "attempts_repair"), rel("p2", "e2", "outcome_of"), rel("p2", "a2", "realized_by"),
            rel("x2", "e2", "outcome_of")]
    res, _ = annotate_text(S, [e2, a2, part2, cens], rels, termination="max_new_tokens", max_new_tokens=len(S))
    p = assign_population(res.record, include_incomplete=True)
    assert p.quota_class == "censored" and p.error_resolution == {"e2": "censored"}


def test_harmful_revision_populations():
    revision = ev("a9", "correction_attempt", q(2, "3 + 4 = 7"))
    bad = ev("e9", "original_error", q(4, "17"))
    harm = ev("h9", "harmful_revision", q(4, "Answer 17."))
    r = [rel("h9", "e9", "introduces"), rel("h9", "a9", "realized_by"), rel("u9", "e9", "outcome_of")]
    only = pop([revision, bad, harm, ev("u9", "unresolved_error")], r, final=MOCK_INCORRECT)
    assert only.quota_class == "harmful_revision_auxiliary" and only.auxiliary == ["harmful_revision"]
    other = ev("e2", "original_error", q(1, "5 + 5 = 11"))
    both = pop([revision, bad, harm, ev("u9", "unresolved_error"), other, ev("u2", "unresolved_error")],
               r + [rel("u2", "e2", "outcome_of")], final=MOCK_INCORRECT)
    assert both.quota_class == "error_without_correction" and both.auxiliary == ["harmful_revision"]


# ---------------------------------------------------------------------------------------------------- data sets


def test_unaligned_or_abstained_annotations_yield_no_labels():
    res, _ = annotate_text(TEXT, response=judge_json(abstain="unclear"))
    assert derive_labels(res.record, config(), provenance_record()).derivation_status == "not_derivable"
    from selfcorr.testing.annotation_fixtures import toy_vocab

    res, _ = annotate_text(TEXT, EVENTS, RELS, ids=toy_vocab().encode(TEXT.replace("8", "9")))
    ls = derive_labels(res.record, config(), provenance_record())
    assert ls.derivation_status == "unresolved_alignment" and not ls.candidates and ls.requires_review


def test_group_identity_split_isolation_and_trace_balanced_weights():
    res, _ = annotate_text(TEXT, EVENTS, RELS, group=None)
    with pytest.raises(LabelDerivationError, match="group identity"):
        derive_labels(res.record, config(), provenance_record())
    assert derive_labels(res.record, config(), provenance_record(), group_id="grp_z").group_id == "grp_z"
    res2, _ = annotate_text(TEXT, EVENTS, RELS)
    with pytest.raises(LabelDerivationError, match="conflicts"):
        derive_labels(res2.record, config(), provenance_record(), group_id="grp_other")
    a = labels(group="g1", split="train")
    b = labels(group="g1", split="test", sample_index=1)
    c = labels(group="g2", split="validation", problem_row="7")
    assert check_group_isolation([a, c]) == {"g1": "train", "g2": "validation"}
    with pytest.raises(LabelDerivationError, match="span several splits"):
        check_group_isolation([a, b])
    rows = trace_balanced_weights([a, c], "P1", horizon=12)
    for tid in {r[0] for r in rows}:
        assert abs(sum(r[3] for r in rows if r[0] == tid) - 1.0) < 1e-12


def test_label_set_serialization():
    ls = labels()
    assert load_record(ProbeLabelSet.from_json(ls.to_json()).to_dict()) == ls
    assert ls.label_set_id.startswith("plset_") and ls.derivation_version == "probe-label-derivation-v2"
