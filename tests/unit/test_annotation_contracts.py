"""Stage 5A taxonomy and contract tests: three dimensions, event links, mixed outcomes, invalid states.

The scripted judge responses are hand-written annotations. These tests check how supplied annotations are validated
and interpreted downstream; they do not measure any real judge's mathematical reasoning."""

from __future__ import annotations

import pytest

from selfcorr.annotation.labels import assign_population
from selfcorr.annotation.pipeline import validate_against_trace
from selfcorr.contracts import load_record
from selfcorr.contracts.trace_annotation import TraceAnnotation
from selfcorr.errors import SchemaError
from selfcorr.testing.annotation_fixtures import MOCK_INCORRECT, annotate_text, ev, q, rel

# s0 "We compute 3 + 4 = 8. " | s1 "Then 8 × 2 = 16. " | s2 "Wait, 3 + 4 = 7, not 8. " | s3 "So 7 × 2 = 14. "
# s4 "The answer is 14."
TEXT = "We compute 3 + 4 = 8. Then 8 × 2 = 16. Wait, 3 + 4 = 7, not 8. So 7 × 2 = 14. The answer is 14."
E1 = ev("e1", "original_error", q(0, "3 + 4 = 8"))
E2 = ev("e2", "propagated_error", q(1, "8 × 2 = 16"))
R1 = ev("r1", "explicit_recognition", q(2, "Wait,"))
A1 = ev("a1", "correction_attempt", q(2, "3 + 4 = 7"))
FIX1 = ev("o1", "successful_direct_repair", q(2, "3 + 4 = 7, not 8."))
FIX2 = ev("o2", "successful_alternative_recovery", q(3, "7 × 2 = 14"))
CORRECTED = [E1, E2, R1, A1, FIX1, FIX2]
CORRECTED_REL = [rel("e2", "e1", "depends_on"), rel("r1", "e1", "recognizes"), rel("a1", "e1", "attempts_repair"),
                 rel("o1", "e1", "outcome_of"), rel("o1", "a1", "realized_by"), rel("o2", "e2", "outcome_of"),
                 rel("o2", "a1", "realized_by")]


def annotated(events, relations, **kw) -> TraceAnnotation:
    res, trace = annotate_text(TEXT, events, relations, **kw)
    assert res.status == "annotated", [a.error for a in (res.record.attempts if res.record else [])]
    validate_against_trace(res.record, trace)
    return res.record


def rejected(events, relations, fragment: str, **kw) -> None:
    res, _ = annotate_text(TEXT, events, relations, **kw)
    assert res.status == "failed"
    assert all(a.status == "invalid" for a in res.record.attempts) and len(res.record.attempts) == 3
    assert fragment in res.record.attempts[0].error, res.record.attempts[0].error


def test_segments_and_full_correction_trace():
    rec = annotated(CORRECTED, CORRECTED_REL)
    assert [rec.segmentation.segments[i].char_end for i in range(5)][-1] == len(TEXT)
    assert {e.dimension for e in rec.events} == {"validity", "behavior", "outcome"}
    assert [e.event_id for e in rec.related("e1", "outcome_of", reverse=True)] == ["o1"]
    pop = assign_population(rec, include_incomplete=False)
    assert pop.quota_class == "successful_correction"
    assert pop.positive_subtypes == ["alternative_recovery", "direct_repair"]


def test_multiple_independent_errors_are_each_tracked():
    events = [E1, ev("e3", "original_error", q(3, "7 × 2 = 14"), error_category="calculation"),
              ev("u1", "unresolved_error"), ev("u3", "unresolved_error")]
    rec = annotated(events, [rel("u1", "e1", "outcome_of"), rel("u3", "e3", "outcome_of")], final=MOCK_INCORRECT)
    assert sum(e.is_committed_error for e in rec.events) == 2
    assert assign_population(rec, include_incomplete=False).quota_class == "error_without_correction"


def test_one_step_can_introduce_an_error_and_depend_on_an_earlier_one():
    new_and_inherited = ev("e2", "original_error", q(1, "8 × 2 = 16"))
    rec = annotated([E1, new_and_inherited, ev("u1", "unresolved_error"), ev("u2", "unresolved_error")],
                    [rel("e2", "e1", "depends_on"), rel("u1", "e1", "outcome_of"), rel("u2", "e2", "outcome_of")])
    assert [d.event_id for d in rec.related("e2", "depends_on")] == ["e1"]
    rejected([E1, E2, ev("u1", "unresolved_error"), ev("u2", "unresolved_error")],
             [rel("u1", "e1", "outcome_of"), rel("u2", "e2", "outcome_of")], "requires relation(s) ['depends_on']")


def test_rejected_hypotheses_are_not_committed_errors():
    hypo = ev("h1", "original_error", q(0, "3 + 4 = 8"), commitment="exploratory")
    rec = annotated([hypo, ev("x1", "exploration", q(0, "We compute"))], [])
    assert not rec.events[0].is_committed_error
    assert assign_population(rec, include_incomplete=False).quota_class == "directly_correct"
    rejected([E1], [], "needs an explicit outcome event")  # a committed error without outcome is refused


def test_explicit_implicit_and_false_recognition():
    implicit = ev("i1", "implicit_recognition", q(2, "3 + 4 = 7"))
    rels = [rel("i1", "e1", "recognizes"), rel("i1", "a1", "evidenced_by"), rel("a1", "e1", "attempts_repair"),
            rel("o1", "e1", "outcome_of"), rel("o1", "a1", "realized_by")]
    annotated([E1, implicit, A1, FIX1], rels)
    rejected([E1, implicit, A1, FIX1], [r for r in rels if r["kind"] != "evidenced_by"], "evidenced_by")
    false_rec = ev("f1", "false_recognition", q(3, "So"))
    annotated([false_rec], [])
    rejected([E1, false_rec, ev("u1", "unresolved_error")],
             [rel("f1", "e1", "recognizes"), rel("u1", "e1", "outcome_of")], "impossible relation")


def test_recognition_cannot_precede_its_error():
    early = ev("r0", "explicit_recognition", q(0, "We compute"))
    rejected([early, ev("e3", "original_error", q(3, "7 × 2 = 14")), ev("u3", "unresolved_error")],
             [rel("r0", "e3", "recognizes"), rel("u3", "e3", "outcome_of")], "causal order violated")


def test_failed_attempt_followed_by_successful_repair_of_the_same_error():
    a0 = ev("a0", "correction_attempt", q(1, "8 × 2 = 16"))
    fail = ev("f0", "failed_recovery", q(1, "8 × 2 = 16"))
    rec = annotated([E1, a0, fail, A1, FIX1],
                    [rel("a0", "e1", "attempts_repair"), rel("f0", "e1", "outcome_of"), rel("f0", "a0", "realized_by"),
                     rel("a1", "e1", "attempts_repair"), rel("o1", "e1", "outcome_of"), rel("o1", "a1", "realized_by")])
    assert sorted(o.kind for o in rec.related("e1", "outcome_of", reverse=True)) == \
        ["failed_recovery", "successful_direct_repair"]
    assert assign_population(rec, include_incomplete=False).quota_class == "successful_correction"


def test_success_followed_by_unrelated_error_and_wrong_final_answer_still_counts_as_positive():
    later = ev("e3", "original_error", q(3, "7 × 2 = 14"))
    rec = annotated([E1, A1, FIX1, later, ev("u3", "unresolved_error")],
                    [rel("a1", "e1", "attempts_repair"), rel("o1", "e1", "outcome_of"), rel("o1", "a1", "realized_by"),
                     rel("u3", "e3", "outcome_of")], final=MOCK_INCORRECT)
    assert rec.final_answer.status == "incorrect"
    assert assign_population(rec, include_incomplete=False).quota_class == "successful_correction"


def test_harmful_revision_is_auxiliary_and_keeps_the_quota_class():
    revision = ev("a9", "correction_attempt", q(3, "7 × 2 = 14"))
    bad = ev("e9", "original_error", q(4, "14"))
    harm = ev("h9", "harmful_revision", q(4, "The answer is 14."))
    rec = annotated([revision, bad, harm, ev("u9", "unresolved_error")],
                    [rel("h9", "e9", "introduces"), rel("h9", "a9", "realized_by"), rel("u9", "e9", "outcome_of")],
                    final=MOCK_INCORRECT)
    pop = assign_population(rec, include_incomplete=False)
    assert pop.auxiliary == ["harmful_revision"] and pop.quota_class == "harmful_revision_auxiliary"
    rejected([revision, bad, harm, ev("u9", "unresolved_error")],
             [rel("h9", "a9", "realized_by"), rel("u9", "e9", "outcome_of")], "introduces")


def test_contradictory_and_impossible_states_are_refused():
    rejected([E1, A1, FIX1, ev("u1", "unresolved_error")],
             [rel("a1", "e1", "attempts_repair"), rel("o1", "e1", "outcome_of"), rel("o1", "a1", "realized_by"),
              rel("u1", "e1", "outcome_of")], "cannot be both")
    rejected([E1, ev("c1", "censored")], [rel("c1", "e1", "outcome_of")], "incomplete traces")
    rejected([E1, ev("u1", "unresolved_error")], [rel("u1", "e1", "outcome_of"), rel("u1", "zz", "outcome_of")],
             "unknown event")
    e2 = ev("e2", "original_error", q(1, "8 × 2 = 16"))
    rejected([E1, e2, ev("u1", "unresolved_error"), ev("u2", "unresolved_error")],
             [rel("e1", "e2", "depends_on"), rel("e2", "e1", "depends_on"), rel("u1", "e1", "outcome_of"),
              rel("u2", "e2", "outcome_of")], "causal order violated")
    rejected([E1, FIX1], [rel("o1", "e1", "outcome_of")], "realized_by")
    rejected([ev("v1", "verification", q(3, "So 7 × 2 = 14."), commitment="committed")], [], "commitment")


def test_records_reject_incorrect_offsets_and_unflagged_unresolved_evidence():
    rec = annotated(CORRECTED, CORRECTED_REL)
    data = rec.to_dict()
    data["events"][0]["evidence"][0]["char_end"] += 1  # exact quote no longer matches its length
    with pytest.raises(SchemaError, match="exact quotation"):
        TraceAnnotation.from_dict(data)
    data = rec.to_dict()
    sp = data["events"][0]["evidence"][0]
    sp.update(char_start=sp["char_start"] + 1, char_end=sp["char_end"] + 1, token_start=sp["token_start"] + 1,
              token_end=sp["token_end"] + 1, full_token_start=sp["full_token_start"] + 1,
              full_token_end=sp["full_token_end"] + 1)
    shifted = TraceAnnotation.from_dict(data)  # internally consistent, but wrong against the trace text
    _, trace = annotate_text(TEXT, CORRECTED, CORRECTED_REL)
    with pytest.raises(SchemaError, match="do not reproduce the quotation"):
        validate_against_trace(shifted, trace)
    data = rec.to_dict()
    data["events"][0]["evidence"][0].update(resolution="ambiguous", char_start=None, char_end=None,
                                            token_alignment="unavailable", token_start=None, token_end=None,
                                            full_token_start=None, full_token_end=None)
    data["events"][0]["timing"] = None
    with pytest.raises(SchemaError, match="review flag"):
        TraceAnnotation.from_dict(data)


def test_serialization_round_trip_and_provenance():
    rec = annotated(CORRECTED, CORRECTED_REL)
    again = load_record(TraceAnnotation.from_json(rec.to_json()).to_dict())
    assert again == rec and again.schema_name == "trace_annotation"
    assert rec.judge.prompt_sha256 and rec.judge.prompt_template_sha256 and rec.judge.config_digest
    assert rec.attempts[-1].raw_response.sha256 and rec.methodology_version == "annotation-methodology-v1"
    assert rec.global_event_id("e1").startswith("evt_")
    data = rec.to_dict()
    data["provenance"].update(namespace="scientific", synthetic=False, code_commit="a" * 40, code_dirty=False,
                              config_digest="b" * 64)
    data["final_answer"] = {"status": "correct", "method": "math_verify", "verifier_version": "0.9.0"}
    with pytest.raises(SchemaError, match="scripted-judge annotations must be marked synthetic"):
        TraceAnnotation.from_dict(data)


def test_external_annotation_resources_never_count_toward_quotas(registry, repo_root):
    import yaml

    data = yaml.safe_load((repo_root / "configs/annotation/external_resources.yaml").read_text(encoding="utf-8"))
    res = data["resources"]
    assert set(res) == {"prm800k", "processbench", "reasoningflow", "spare"}
    discovery = {d for d in registry.datasets}
    for name, r in res.items():
        assert r["counts_toward_quotas"] is False and r["adapter"]["status"] in ("implemented", "unavailable")
        assert len(r["revision"]) == 40 and name not in discovery
