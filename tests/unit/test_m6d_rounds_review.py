"""M6-D: adequacy, rounds, stopping/pausing, reservations, retry and unresolved review (offline)."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

from selfcorr.contracts.positions import PositionSet
from selfcorr.contracts.research import AdequacyCell, CollectionRoundRecord, TaskCell
from selfcorr.errors import ConfigError, SafetyGateError
from selfcorr.research.rounds import (StorageReservation, check_round_assignments, decide_round, measure_adequacy)
from selfcorr.research.scheduler import BoundedScheduler, ResourceLedger
from selfcorr.contracts.research import UnresolvedReviewRecord
from selfcorr.research.unresolved import ReviewLog, open_review, resolve_review, review_origin_for

if find_spec("numpy"):  # reached through the dedup engine: tests that use these ask for needs_numpy
    from selfcorr.testing import m6_fixtures as mf

T0 = datetime(2026, 6, 1, tzinfo=timezone.utc)


def _e(i, scope="primary", pos=(), neg=(), group=None):
    c = TaskCell(task="P3", horizon_tokens=32, positive=PositionSet.of(pos), negative=PositionSet.of(neg))
    return SimpleNamespace(trace_id=f"rtrace_{i:024x}", scope=scope, leakage_group_id=group or f"lg{i}",
                           research_role="training", canonical_question_id=f"cq{i}",       # M6.1: distinct counts
                           eligibility_id=f"telig_{i:024x}",
                           cell=lambda t, h=None, c=c: c if (t, h) == ("P3", 32) else None, cells=[c])


def _round(adequacy, **kw):
    base = dict(protocol_id="m6", round_index=0, assignment_ids=["a1"], admitted=1, accepted=1,
                pending_annotation=0, adequacy=adequacy, provenance=mf.PROV, remaining_assignments=5,
                decided_at=T0)
    return decide_round(**{**base, **kw})


def test_adequacy_counts_primary_only_and_never_counts_pending_as_negative():
    els = [_e(1, pos=[3], neg=[5, 9]), _e(2, neg=[4], group="lg1"), _e(3, scope="pending_annotation"),
           _e(4, scope="auxiliary_partial", pos=[1])]
    (c,) = measure_adequacy(els, [("P3", 32)])
    assert (c.traces_with_positive, c.traces_with_negative, c.positive_positions, c.negative_positions) == (1, 2, 1, 3)
    assert c.pending_traces == 1 and c.leakage_groups_with_positive == 1 and c.met is None


@pytest.mark.usefixtures("needs_numpy")
def test_no_threshold_means_adequacy_can_never_stop():
    (c,) = measure_adequacy([_e(1, pos=[3], neg=[4])], [("P3", 32)])
    r = _round([c])
    assert r.decision == "continue" and "no adequacy threshold" in r.detail
    with pytest.raises(ValueError, match="configured threshold"):
        CollectionRoundRecord.model_validate({**r.model_dump(mode="json"), "decision": "stop",
                                              "stop_reason": "adequacy_met"})


@pytest.mark.usefixtures("needs_numpy")
def test_threshold_met_stops_and_priorities():
    (c,) = measure_adequacy([_e(1, pos=[3], neg=[4])], [("P3", 32)],
                            thresholds={"P3@32": {"traces_with_positive": 1, "traces_with_negative": 1}})
    assert c.met is True
    assert _round([c]).stop_reason == "adequacy_met"
    assert _round([c], integrity_failure="digest mismatch").stop_reason == "integrity_failure"
    assert _round([c], owner_pause="review").decision == "pause"
    (u,) = measure_adequacy([_e(1, pos=[3])], [("P3", 32)], thresholds={"P3@32": {"traces_with_negative": 1}})
    assert u.met is False
    assert _round([u], remaining_assignments=0).stop_reason == "assignments_exhausted"
    assert _round([u], budget_remaining=0).stop_reason == "budget_exhausted"
    assert _round([u], pending_annotation=10, annotation_backlog_limit=10).stop_reason == "annotation_backlog_limit"
    with pytest.raises(ConfigError, match="unknown adequacy threshold"):
        measure_adequacy([_e(1)], [("P3", 32)], thresholds={"P3@32": {"f1_score": 0.9}})


@pytest.mark.usefixtures("needs_numpy")
def test_population_summary_keeps_denominators_distinct():
    from selfcorr.research.rounds import population_summary
    asg = [SimpleNamespace(canonical_question_id=f"cq{i % 3}", leakage_group_id=f"lg{i % 2}") for i in range(6)]
    els = [_e(i, pos=[1]) for i in range(4)] + [_e(9, scope="pending_annotation")]
    # M6.3 (D-285): accepted_traces was len(eligibilities); an accepted generation is accepted whether or not its
    # eligibility exists, so the accepted count comes from the collection history (None when not supplied)
    assert population_summary(asg, els, attempts=8)["accepted_traces"] is None
    s = population_summary(asg, els, attempts=8, accepted=6)
    assert (s["unique_canonical_questions"], s["unique_leakage_groups"], s["generation_attempts"],
            s["accepted_traces"], s["traces_with_eligible_positions"], s["pending_annotation"]) == (3, 2, 8, 6, 4, 1)
    assert (s["eligibility_records"], s["accepted_awaiting_eligibility"]) == (5, 1)
    (c,) = measure_adequacy(els, [("P3", 32)])
    assert _round([c], population=s).population == s


@pytest.mark.usefixtures("needs_numpy")
def test_rounds_chain_and_are_immutable_ids():
    (c,) = measure_adequacy([_e(1)], [("P3", 32)])
    r0 = _round([c])
    r1 = _round([c], round_index=1, previous_round_id=r0.round_id, assignment_ids=["a2"])
    assert r1.previous_round_id == r0.round_id and r1.round_id != r0.round_id


@pytest.mark.usefixtures("needs_numpy")
def test_storage_reservation_bounds_admission_and_stops_round():
    s = StorageReservation(bound_bytes=300, per_trace_estimate_bytes=100)
    assert [s.reserve(k) for k in "abc"] == [None, None, None]
    assert "resource_exhausted:storage_bytes" in s.reserve("d")
    (c,) = measure_adequacy([_e(1)], [("P3", 32)])
    assert _round([c], storage=s).stop_reason == "storage_reservation_exhausted"
    s.release("a")
    assert s.reserve("d") is None
    with pytest.raises(ConfigError):
        StorageReservation(bound_bytes=0, per_trace_estimate_bytes=1)


def test_adaptive_rounds_admit_training_roles_only():
    check_round_assignments([SimpleNamespace(research_role="training")])
    fe = _e(1, pos=[2])
    fe.research_role = "natural_final_evaluation"
    with pytest.raises(SafetyGateError, match="never reads evaluation roles"):
        measure_adequacy([_e(2), fe], [("P3", 32)])
    with pytest.raises(SafetyGateError, match="training-role assignments only"):
        check_round_assignments([SimpleNamespace(research_role="natural_final_evaluation")])


def test_scheduler_reservation_pause_and_resume_point_in_order():
    led = ResourceLedger({"storage": 2}, {"storage": 1})
    sched = BoundedScheduler(mode="threaded", max_in_flight=4, reserve=led.reserve, release=lambda k: None)
    got = []
    rep = sched.run(((f"k{i}", i) for i in range(6)), lambda x: (time.sleep(0.01 * (3 - x % 3)), x)[1],
                    lambda o: got.append(o.value))
    assert got == [0, 1] and rep.paused.startswith("resource_exhausted:storage") and rep.unadmitted_next_key == "k2"
    led2 = ResourceLedger({"storage": 2}, {"storage": 1})
    sched2 = BoundedScheduler(mode="threaded", max_in_flight=2, reserve=led2.reserve, release=led2.release)
    out, lock = [], threading.Lock()
    rep2 = sched2.run(((f"k{i}", i) for i in range(10)), lambda x: x * x, lambda o: out.append(o.value))
    assert out == [i * i for i in range(10)] and rep2.paused is None and led2.peak["storage"] <= 2


@pytest.mark.usefixtures("needs_numpy")
def test_unresolved_review_lifecycle_append_only(tmp_path):
    log = ReviewLog(tmp_path / "reviews")
    # M6.1 (D-270): M6 accepted a fictitious obligation id here; a named protection must now be an active ledger
    # obligation (established protection is covered in test_m6_1_corrections::test_c7_review_*).
    with pytest.raises(ConfigError, match="verified against the ledger"):     # M6.2 message (D-277)
        open_review("rtrace_" + "1" * 24, "judge_unresolved", provenance=mf.PROV, at=T0,
                    evidence_refs=["annver_" + "4" * 24], retention_obligation_id="robl_" + "2" * 24)
    r = open_review("rtrace_" + "1" * 24, "judge_unresolved", provenance=mf.PROV, at=T0,
                    evidence_refs=["annver_" + "4" * 24, "raw/abc.txt"])
    log.put(r)
    log.put(r)                                                     # idempotent
    assert [x.review_id for x in log.open_reviews()] == [r.review_id]
    with pytest.raises(ValueError, match="reviewer decision"):
        resolve_review(r, "kept_unresolved", provenance=mf.PROV)
    # M6.2 (D-277): M6/M6.1 accepted an adjudicated resolution naming a version that exists nowhere; it is now
    # verified against the durable annotation history (genuine adjudication: test_m6_2_corrections::test_r5_*)
    with pytest.raises(ConfigError, match="annotation history"):
        resolve_review(r, "adjudicated_version", resolution_version_id="annver_" + "3" * 24,
                       reviewer="P01", disposition="adjudicated version selected", provenance=mf.PROV, at=T0)
    done = resolve_review(r, "excluded", reviewer="P01", disposition="excluded from populations",
                          resolution_evidence=["owner-note:exclusion-1"], provenance=mf.PROV, at=T0)
    assert done.evidence_refs == r.evidence_refs and done.policy == r.policy
    log.put(done)
    assert log.open_reviews() == [] and len(log.all()) == 2       # history kept, nothing rewritten
    with pytest.raises(ConfigError, match="only an open review"):
        resolve_review(done, "excluded", provenance=mf.PROV)
    with pytest.raises(ValueError, match="names the new annotation version"):
        UnresolvedReviewRecord.model_validate({**done.model_dump(mode="json"), "resolution": "adjudicated_version",
                                               "resolution_version_id": None})
    # M6.2 (D-278): a generation review names its attempt
    with pytest.raises(ValueError, match="names its attempt"):
        open_review("rtrace_" + "5" * 24, "generation_unresolved_completion", provenance=mf.PROV, at=T0,
                    evidence_refs=["att_" + "6" * 24 + "/completion.json"])
    g = open_review("rtrace_" + "5" * 24, "generation_unresolved_completion", provenance=mf.PROV, at=T0,
                    evidence_refs=["att_" + "6" * 24 + "/completion.json"], attempt_id="att_" + "6" * 24)
    with pytest.raises(ValueError, match="never resolved into an annotation version"):
        UnresolvedReviewRecord.model_validate({**g.model_dump(mode="json"), "state": "resolved",
                                               "resolution": "adjudicated_version", "reviewer": "P01",
                                               "disposition": "x", "previous_review_id": g.review_id,
                                               "resolution_version_id": "annver_" + "3" * 24})
    kept = resolve_review(g, "kept_unresolved", reviewer="P02", disposition="excluded from populations; no "
                          "regeneration", provenance=mf.PROV, at=T0)
    assert kept.resolution == "kept_unresolved"
    with pytest.raises(ValueError):
        open_review("rtrace_" + "7" * 24, "judge_unresolved", provenance=mf.PROV, evidence_refs=[])
    assert review_origin_for(version=SimpleNamespace(escalation_state="escalated")) == "judge_escalated"
    assert review_origin_for(eligibility=SimpleNamespace(scope="semantic_only", cells=[])) == "alignment_unverified"
    assert review_origin_for(selection_gap=SimpleNamespace(reason="conflicting_versions")) == "conflicting_versions"


def test_annotation_retry_is_a_new_request_never_a_rewrite(tmp_path):
    """A failed automated version stays; a retry under a different configuration is a different basis."""
    from selfcorr.testing.annotation_fixtures import run_config
    a, b = run_config(), run_config(max_attempts=2)
    assert a.digest() != b.digest()
    from selfcorr.contracts.annotation_history import annotation_request_id
    assert annotation_request_id("rtrace_" + "1" * 24, "0" * 64, a.digest(), "reference_free") != \
        annotation_request_id("rtrace_" + "1" * 24, "0" * 64, b.digest(), "reference_free")
    AdequacyCell(task="P1", traces_with_positive=0, traces_with_negative=0, positive_positions=0,
                 negative_positions=0, pending_traces=0, unavailable_positions=0, leakage_groups_with_positive=0)
