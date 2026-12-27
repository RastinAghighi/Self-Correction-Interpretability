"""M6.1 integrated end-to-end (offline): the persistent RoundController drives the real collection path over a
scripted reasoning trajectory with an error, recognition, reconsideration and repair. Within each round, accepted
traces are annotated with durable requests and attempts, are protected while annotation is pending, and receive an
authoritative selection with an explicit unvalidated-fixture acceptance basis. PREFIX-ONLY causal boundaries
(not fixed intervals) then give P1-P5 eligibility with positive and negative examples. Adequacy, outstanding work,
missingness and readiness come from the same records. Nothing establishes pretrained-model behaviour or
scientific eligibility; production remains NO-GO.

The scripted generator captures no activations, so availability comes from the synthetic ``Availability``
stand-in. The real capture/retention path is covered by test_m6_annotation_collection_retention.py and by the
M6.1 unit tests."""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone

import pytest

pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

import selfcorr.testing.generation_fixtures as gf
from selfcorr.activations.store.retention_plan import ObligationLedger
from selfcorr.annotation.causal_boundaries import causal_boundary_anchor_set, fixed_interval_anchor_set
from selfcorr.annotation.judges import BackendReply, ScriptedJudgeBackend
from selfcorr.annotation.labels import load_label_config
from selfcorr.annotation.pipeline import AnnotationContext
from selfcorr.annotation.revised import (AnnotationHistoryStore, AnnotationItem, accepted_subject, annotate_accepted,
                                         select_authoritative, selected_binding)
from selfcorr.contracts.positions import PositionSet
from selfcorr.errors import SafetyGateError
from selfcorr.generation.models import tiny_tokenizer
from selfcorr.research.eligibility import task_eligibility
from selfcorr.research.missingness import MissingnessCounter
from selfcorr.research.rounds import RoundController
from selfcorr.research.unresolved import ReviewLog, open_review, review_origin_for
from selfcorr.testing import m6_fixtures as mf
from selfcorr.testing.annotation_fixtures import MOCK_CORRECT, judge_json, run_config

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
LAYERS = [0, 2]
CFG = {"derivation_version": "probe-label-derivation-v2", "anchors": {"kind": "segment_end"},
       "tasks": [{"task": "P1", "horizons_tokens": [64]}, {"task": "P2"},
                 {"task": "P3", "horizons_tokens": [64], "include_suspicion": False},
                 {"task": "P4", "horizons_tokens": [64]}, {"task": "P5", "horizons_tokens": [64]}],
       "include_incomplete_traces": True}
TASKS = [("P1", 64), ("P2", None), ("P3", 64), ("P4", 64), ("P5", 64)]


class _Held(ScriptedJudgeBackend):
    """A scripted judge whose reply for ``held`` traces is still outstanding (same judge configuration)."""

    def __init__(self, replies, held):
        super().__init__(replies)
        self.held = set(held)

    def submit(self, request, attempt):
        if request.trace_id in self.held:
            return BackendReply("pending")
        return super().submit(request, attempt)


def _availability(s, rec_id):
    P = len(s.prompt_token_ids)
    return mf.Availability(s.trace_id, {L: PositionSet.span(P, P + s.processed_generated_tokens) for L in LAYERS},
                           storage_record_id=rec_id)


def test_m61_controller_drives_collection_annotation_causal_eligibility_and_accounting(tmp_path):
    tok = tiny_tokenizer()
    ad = mf.adapter_for(tok)
    pool = gf.fixture_pool(tmp_path / "pool")
    auth, env, ex, store, asg = mf.scripted_collection(tmp_path / "auth", pool, tok, protocol_id="m61i")
    train = [a for a in asg if a.research_role == "training"]
    assert len(train) >= 3
    hist = AnnotationHistoryStore(tmp_path / "ann")
    led = ObligationLedger(tmp_path / "obligations")
    reviews = ReviewLog(tmp_path / "reviews")
    evs, rels = mf.correction_events()
    held: set = set()
    state = {"backend": None, "selections": [], "anchors": {}}

    def subjects(cum):
        return [(a, accepted_subject(store, a, pool, render=env.render)) for a in cum
                if store.read_marker(a.protocol_id, a.canonical_question_id) is not None]

    def eligibility_for(cum):
        pairs = subjects(cum)
        subs = [s for _, s in pairs]
        recs = {s.trace_id: _availability(s, "astor_" + f"{i:024x}").storage_record(s)
                for i, s in enumerate(subs)}
        replies = {s.trace_id: judge_json(evs, rels) if mf.TEXT_CORRECTION in s.generated_text else judge_json()
                   for s in subs}
        annotate_accepted(hist, [AnnotationItem(s, AnnotationContext(s.problem_text, MOCK_CORRECT)) for s in subs],
                          config=run_config(), backend=_Held(replies, held), provenance=mf.PROV, adapter=ad)
        sel = select_authoritative(hist, [s.trace_id for s in subs], acceptance=mf.FIXTURE_ACCEPTANCE,
                                   release_label=f"m61i-{len(state['selections'])}", provenance=mf.PROV,
                                   pending=sorted(held))
        state["selections"].append(sel)
        out = []
        for i, s in enumerate(subs):
            anchors = causal_boundary_anchor_set(s, trace_sha256=s.revised_subject.trace_sha256, adapter=ad)
            state["anchors"][s.trace_id] = anchors
            av = _availability(s, "astor_" + f"{i:024x}")
            if sel.version_for(s.trace_id) is None:
                out.append(task_eligibility(subject=s, anchor_set=anchors, label_config=load_label_config(CFG),
                                            provenance=mf.PROV, pending=True, storage_record=recs[s.trace_id],
                                            verification=av.verification(s), required_layers=LAYERS))
                continue
            out.append(task_eligibility(subject=s, anchor_set=anchors, label_config=load_label_config(CFG),
                                        provenance=mf.PROV, **selected_binding(hist, sel, s.trace_id),
                                        storage_record=recs[s.trace_id], verification=av.verification(s), required_layers=LAYERS))
        state["eligibilities"] = out
        return out

    def bytes_for(a):
        return 100 if store.read_marker(a.protocol_id, a.canonical_question_id) else 0

    ctl = RoundController(tmp_path / "rounds", protocol_id="m61i", bound_bytes=10_000, per_trace_estimate_bytes=100,
                          provenance=mf.PROV, tasks=TASKS, thresholds={"P3@64": {"positive_events": 1000}})
    # round 0: one trace's judge reply is outstanding -> pending annotation is outstanding work, never a negative
    second = sorted(train, key=lambda a: (a.ordering.position, a.assignment_id))[1]

    def hold_second(cum):
        # M6.2 (D-275): eligibility is also reconciled BEFORE admission (second not yet collected then)
        if store.read_marker(second.protocol_id, second.canonical_question_id) is not None:
            held.add(accepted_subject(store, second, pool, render=env.render).trace_id)
        return eligibility_for(cum)
    r0 = ctl.run_round(store, env, train, batch=2, bytes_for=bytes_for, decided_at=T0, eligibility_for=hold_second)
    assert r0.admitted == 2 and r0.accepted == 2
    assert r0.outstanding.get("pending_annotation") == 1 and r0.decision != "stop"
    pend = [e for e in state["eligibilities"] if e.scope == "pending_annotation"]
    assert len(pend) == 1 and all(c.positive.is_empty and c.negative.is_empty for c in pend[0].cells)

    # new controller session (durable state) completes the held annotation and admits the rest
    held.clear()
    ctl2 = RoundController(tmp_path / "rounds", protocol_id="m61i", bound_bytes=10_000,
                           per_trace_estimate_bytes=100, provenance=mf.PROV, tasks=TASKS,
                           thresholds={"P3@64": {"positive_events": 1000}})
    assert ctl2.storage.committed_bytes == 200
    r1 = ctl2.run_round(store, env, train, batch=len(train), bytes_for=bytes_for, eligibility_for=eligibility_for,
                        decided_at=T0)
    assert r1.previous_round_id == r0.round_id and not set(r1.assignment_ids) & set(r0.assignment_ids)
    assert r1.outstanding.get("pending_annotation", 0) == 0 and r1.stop_reason == "assignments_exhausted"
    assert not any(c.met for c in r1.adequacy)                 # a caller threshold, never met by the fixture

    # causal (prefix-only) anchors give P1-P5 examples on the correction trajectory
    els = state["eligibilities"]
    corr = [e for e in els if mf.TEXT_CORRECTION in next(
        s.generated_text for _, s in subjects(train) if s.trace_id == e.trace_id)]
    assert corr and all(e.scope == "primary" for e in corr)
    for e in corr:
        a = state["anchors"][e.trace_id]
        assert a.status == "verified" and a.anchors.count >= 3
        s = next(s for _, s in subjects(train) if s.trace_id == e.trace_id)
        assert all(p < s.processed_generated_tokens for p in a.anchors.iter_positions())     # causal: processed only
        fixed = fixed_interval_anchor_set(s, trace_sha256=s.revised_subject.trace_sha256, interval=3)
        assert a.anchors != fixed.anchors                       # not the fixed-interval selector
        cells = {c.task: c for c in e.cells}
        assert set(cells) == {"P1", "P2", "P3", "P4", "P5"}
        assert sum(1 for c in cells.values() if not c.positive.is_empty and not c.negative.is_empty) >= 2
    (p3,) = [c for c in r1.adequacy if c.task == "P3"]
    assert p3.positive_events >= 1 and p3.met is False
    # the held trace now carries a real selection and the selection basis is an explicit fixture assertion
    last = state["selections"][-1]
    assert last.acceptance_basis == "unvalidated_fixture" and not last.gaps

    # accounting from the same records: distinct outcomes, one observation per assignment
    m = MissingnessCounter()
    sel_by = {e.trace_id: e for e in els}
    for a, s in subjects(train):
        e = sel_by[s.trace_id]
        m.observe(role=a.research_role, assignment_id=a.assignment_id, trace_id=s.trace_id, generation="accepted",
                  storage_status="complete", capture_status="complete", annotation="annotated", eligibility=e,
                  canonical_question_id=a.canonical_question_id, leakage_group_id=a.leakage_group_id,
                  evidence=[e.eligibility_id])
    m.observe(role="training", assignment_id="asg_planned_not_admitted", trace_id=None, generation="planned",
              storage_status=None, annotation=None)
    rep = m.report(protocol_id="m61i", provenance=mf.PROV, annotation_selection_id=last.selection_id,
                   created_at=T0)
    c = {(x.stage, x.unit): x.count for x in rep.cells if x.task is None and x.layer is None}
    assert c[("generation_accepted", "traces")] == len(subjects(train))
    assert c[("generation_planned", "assignments")] == 1 and ("generation_failed", "assignments") not in c

    # an unresolved candidate's review keeps protection through the ledger; nothing is regenerated
    any_e = els[0]
    s_e = next(s for _, s in subjects(train) if s.trace_id == any_e.trace_id)
    origin = review_origin_for(eligibility=any_e) or "judge_unresolved"
    rv = open_review(any_e.trace_id, origin, provenance=mf.PROV, evidence_refs=[any_e.eligibility_id],
                     ledger=led, storage_record=_availability(s_e, "astor_" + "f" * 24).storage_record(s_e), at=T0)
    reviews.put(rv)
    assert rv.retention_obligation_id and led.active_for(mf.Availability.capture_manifest_id)

    # readiness: production rounds / scientific provenance are refused through the controller entry point
    sci_env = dataclasses.replace(env, provenance=mf.PROV.model_copy(update={"namespace": "scientific",
                                                                           "synthetic": False}))
    with pytest.raises(SafetyGateError, match="synthetic records in the test namespace"):
        RoundController(tmp_path / "rounds_sci", protocol_id="m61i", bound_bytes=1, per_trace_estimate_bytes=1,
                        provenance=mf.PROV, tasks=TASKS).run_round(
            store, sci_env, train, batch=1, bytes_for=bytes_for, eligibility_for=lambda cum: [], decided_at=T0)
    assert not (tmp_path / "rounds_sci" / "intent-000000.json").exists()       # refused before any admission
    hist.close()
    led.close_ledger()
