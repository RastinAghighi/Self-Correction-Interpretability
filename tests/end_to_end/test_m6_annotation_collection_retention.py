"""M6 end-to-end (offline): indexed collection with original-activation storage on the random-weight tiny model ->
annotation of accepted traces (scripted judge) -> authoritative selection -> causal anchors -> P1-P5 eligibility
with fresh streaming verification -> populations -> SAE reservoir -> obligations -> verified subset -> dry-run
retention plan -> missingness -> readiness refusal. Nothing establishes pretrained-model behaviour or scientific
eligibility; production remains NO-GO and no original activation data are deleted."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone

import pytest

pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

import selfcorr.testing.generation_fixtures as gf
from selfcorr.activations.store import LocalActivationStore
from selfcorr.activations.store.copying import verified_copy
from selfcorr.activations.store.retention_plan import (ObligationLedger, ReleaseUnavailable, execute_release,
                                                       obligations_for_eligibility, obligations_for_pending,
                                                       obligations_for_reservoir, plan_retention, simulate_release)
from selfcorr.activations.store.streaming_verify import verify_surviving_copy
from selfcorr.activations.store.subset import subset_copy
from selfcorr.annotation.causal_boundaries import causal_boundary_anchor_set, fixed_interval_anchor_set
from selfcorr.annotation.judges import ScriptedJudgeBackend
from selfcorr.annotation.labels import load_label_config
from selfcorr.annotation.pipeline import AnnotationContext
from selfcorr.annotation.revised import (AnnotationHistoryStore, AnnotationItem, accepted_subject, annotate_accepted,
                                         select_authoritative, selected_annotation, selected_binding)
from selfcorr.errors import SafetyGateError
from selfcorr.generation.models import tiny_tokenizer
from selfcorr.research.eligibility import task_eligibility
from selfcorr.research.missingness import MissingnessCounter
from selfcorr.research.populations import natural_population
from selfcorr.research.readiness import require_m6_operation
from selfcorr.research.reservoir import build_reservoir, frame_item
from selfcorr.research.rounds import decide_round, measure_adequacy
from selfcorr.testing import m6_fixtures as mf
from selfcorr.testing.annotation_fixtures import MOCK_CORRECT, judge_json, run_config

CFG = {"derivation_version": "probe-label-derivation-v2", "anchors": {"kind": "segment_end"},
       "tasks": [{"task": "P1", "horizons_tokens": [4]}, {"task": "P2"}], "include_incomplete_traces": True}


def _tree(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def test_m6_offline_pipeline(tmp_path):
    require_m6_operation("offline_annotation_integration", namespace="test", synthetic=True)
    tok = tiny_tokenizer()
    ad = mf.adapter_for(tok)
    pool = gf.fixture_pool(tmp_path / "pool")
    env, store, act, asg, rep = mf.captured_collection(tmp_path, pool, tok, max_new_tokens=16, block_rows=4)
    assert rep.accepted == len(asg) and not rep.storage_problems
    assert store.verify_index()["evidence_items"] > 0                       # indexed authoritative history audits

    subs = [accepted_subject(store, a, pool, render=env.render) for a in asg]
    hist = AnnotationHistoryStore(tmp_path / "ann")
    led = ObligationLedger(tmp_path / "obligations")
    recs = {s.trace_id: mf.storage_record_for(store, act, a) for s, a in zip(subs, asg)}
    pending = {s.trace_id: obligations_for_pending(led, recs[s.trace_id], reference="annotation-request")
               for s in subs}                                              # kept whole until annotation is selected
    held = subs[-1]                                                         # stays pending (no judge reply)
    backend = ScriptedJudgeBackend({s.trace_id: judge_json() for s in subs if s is not held})
    act_before = _tree(act.root)
    arep = annotate_accepted(hist, [AnnotationItem(s, AnnotationContext(s.problem_text, MOCK_CORRECT)) for s in subs],
                             config=run_config(), backend=backend, provenance=mf.PROV, adapter=ad)
    assert _tree(act.root) == act_before                                    # annotation never touches activations
    assert arep.counts.get("annotated") == len(subs) - 1 and arep.counts.get("failed") == 1
    sel = select_authoritative(hist, [s.trace_id for s in subs], acceptance=mf.FIXTURE_ACCEPTANCE, release_label="m6-e2e", provenance=mf.PROV)
    assert {g.trace_id: g.reason for g in sel.gaps} == {held.trace_id: "not_annotated"}

    cfg = load_label_config(CFG)
    els, counter = [], MissingnessCounter()
    for s, a in zip(subs, asg):
        rec = recs[s.trace_id]
        ver = verify_surviving_copy(act, rec.capture_manifest_id, verified_by="e2e")
        causal = causal_boundary_anchor_set(s, trace_sha256=s.revised_subject.trace_sha256, adapter=ad)
        assert causal.status == "verified"                                  # random text: few or no boundaries
        # the event-independent fixed-interval selector guarantees positions on random tiny-model text
        anchors = fixed_interval_anchor_set(s, trace_sha256=s.revised_subject.trace_sha256, interval=3)
        e = task_eligibility(subject=s, anchor_set=anchors, label_config=cfg, provenance=mf.PROV,
                             **selected_binding(hist, sel, s.trace_id), storage_record=rec, verification=ver,
                             required_layers=[x.layer for x in rec.layers])
        els.append(e)
        counter.observe(role=a.research_role, assignment_id=a.assignment_id, trace_id=s.trace_id,
                        generation="accepted", storage_status=rec.storage_status,
                        annotation="annotated" if sel.version_for(s.trace_id) else "failed", eligibility=e)
        if sel.version_for(s.trace_id):
            led.close(pending[s.trace_id].obligation_id, reason="annotation selected", evidence=sel.selection_id)
    held_e = next(e for e in els if e.trace_id == held.trace_id)
    assert held_e.scope == "not_annotated" and not held_e.cells             # no negatives from a missing label
    assert all(e.scope in ("primary", "auxiliary_partial", "not_annotated") for e in els)

    rm = mf.role_manifest(tmp_path / "pool")
    train = [e for e in els if e.research_role == "training" and e.annotation_selection_id]
    pop = natural_population("natural_training", train, task="P2", role_manifest_id=rm.manifest_id,
                             dedup_release_id=rm.dedup_release_id, provenance=mf.PROV,
                             scopes=("primary", "auxiliary_partial"),
                             lifecycle_exposure=mf.fixture_exposure(tmp_path / "pool"))
    layers = train[0].required_layers
    by_asg = {a.assignment_id: a for a in asg}
    vers = {s.trace_id: verify_surviving_copy(act, recs[s.trace_id].capture_manifest_id, verified_by="e2e")
            for s in subs if s.revised_subject.research_role == "training"}
    frame = [frame_item(s, vers[s.trace_id], layers, assignment=by_asg[s.revised_subject.collection_assignment_id])
             for s in subs if s.revised_subject.research_role == "training"]
    res = build_reservoir(frame, capacity=8, salt="e2e", layers=layers, provenance=mf.PROV,
                          lifecycle_exposure=mf.fixture_exposure(tmp_path / "pool"),
                          definition=mf.frame_definition(tmp_path / "pool", env.protocol.protocol_id, layers,
                                                         frame="available_positions"))
    assert len(res.entries) <= 8
    by_trace = {e.trace_id: e for e in train}
    for m in pop.members:
        obligations_for_eligibility(led, recs[m.trace_id], by_trace[m.trace_id], purpose="selected_population",
                                    reference=pop.population_id)
    obligations_for_reservoir(led, recs, res, verifications_by_trace=vers)   # M6.3 (D-286): bound to checkpoints
    (c,) = measure_adequacy([e for e in els if e.research_role == "training"], [("P2", None)])
    rnd = decide_round(protocol_id=asg[0].protocol_id, round_index=0, assignment_ids=[a.assignment_id for a in asg],
                       admitted=len(asg), accepted=rep.accepted, pending_annotation=0, adequacy=[c],
                       provenance=mf.PROV, remaining_assignments=0)
    assert rnd.stop_reason == "assignments_exhausted" and c.met is None

    # a verified subset of the retained coordinates of one trace, then a dry-run plan
    plan0 = plan_retention(act, led)
    target = next(a for a in plan0.artifacts if a.required_new_copy)
    sub_store = LocalActivationStore(tmp_path / "subset", create=True, role="retention_subset",
                                     failure_domain="local-test-disk-C")
    s_rec = subset_copy(act, sub_store, target.capture_manifest_id, target.required_new_copy, provenance=mf.PROV,
                        verified_by="e2e")
    assert s_rec.is_full_backup is False and s_rec.source_rows_verified == sum(
        x.positions.count for x in target.required_new_copy)
    backup = LocalActivationStore(tmp_path / "backup", create=True, role="backup", failure_domain="local-test-disk-B")
    verified_copy(act, backup, target.capture_manifest_id, provenance=mf.PROV)
    rec_t = next(r for r in recs.values() if r.capture_manifest_id == target.capture_manifest_id)
    # M6.1 (D-269): the backup verification is bound to the CURRENT obligation state; the subset counts only as
    # published, re-verified evidence of its subset store
    vb = verify_surviving_copy(backup, target.capture_manifest_id, verified_by="e2e", expected=rec_t,
                               source_store=act, policy_state_sha256=led.state_digest())
    before = _tree(act.root)
    plan = plan_retention(act, led, other_copies=[backup], verifications=[vb], subset_stores=[sub_store])
    pt = next(a for a in plan.artifacts if a.capture_manifest_id == target.capture_manifest_id)
    assert pt.release_class == "redundant_copy_candidate" and pt.verified_full_copies == [vb.verification_id]
    assert pt.details["durable_subset"] == s_rec.subset_id
    sim = simulate_release(plan, target.capture_manifest_id, requested_scope="working_copy",
                           authorization={"kind": "release_authorized", "decided_by": "owner"},
                           current_state_sha256=led.state_digest())
    assert sim.executed is False
    with pytest.raises(ReleaseUnavailable):
        execute_release(plan, target.capture_manifest_id, "working_copy",
                        authorization={"kind": "release_authorized", "decided_by": "owner"})
    # the still-pending trace (open pending_annotation obligation) is never releasable, at any scope
    held_cap = recs[held.trace_id].capture_manifest_id
    ph = next(a for a in plan.artifacts if a.capture_manifest_id == held_cap)
    assert ph.active_obligations and ph.release_class != "redundant_copy_candidate"
    for scope in ("working_copy", "last_recoverable_copy"):
        bound = {"kind": "release_authorized", "decided_by": "owner", "plan_id": plan.plan_id,
                 "policy_state_sha256": plan.policy_state_sha256, "scope": scope}
        deny = simulate_release(plan, held_cap, requested_scope=scope, authorization=bound,
                                current_state_sha256=led.state_digest())
        assert not deny.eligible_for_owner_review and deny.executed is False and deny.denial_reasons
    assert _tree(act.root) == before                                        # nothing deleted, moved or rewritten

    mrep = counter.report(protocol_id=asg[0].protocol_id, provenance=mf.PROV, annotation_selection_id=sel.selection_id)
    cells = {(c.stage, c.research_role): c.count for c in mrep.cells}
    assert sum(v for (st, _), v in cells.items() if st == "assigned") == len(asg)
    assert sum(v for (st, _), v in cells.items() if st == "annotation_failed") == 1
    with pytest.raises(SafetyGateError, match="refused in M6"):
        require_m6_operation("supervised_corpus_release", namespace="test", synthetic=True)
    hist.close()
    led.close_ledger()


def _downstream(tmp, store, act, pool, env, asg, ad, *, interrupt: bool):
    """Annotation -> selection -> eligibility -> population -> reservoir; returns scientific identities."""
    from selfcorr.research.scheduler import BoundedScheduler, ResourceLedger
    subs = [accepted_subject(store, a, pool, render=env.render) for a in asg]
    hist = AnnotationHistoryStore(tmp)
    items = [AnnotationItem(s, AnnotationContext(s.problem_text, MOCK_CORRECT)) for s in subs]
    backend = ScriptedJudgeBackend({s.trace_id: judge_json() for s in subs})
    if interrupt:                                     # resource-limited pause after 2 items, then resume
        led = ResourceLedger({"slots": 2}, {"slots": 1})
        r1 = annotate_accepted(hist, items, config=run_config(), backend=backend, provenance=mf.PROV, adapter=ad,
                               scheduler=BoundedScheduler(mode="threaded", max_in_flight=2, reserve=led.reserve,
                                                          release=lambda k: None))
        assert r1.scheduler.paused and len(r1.recorded) == 2
        hist.close()
        hist = AnnotationHistoryStore(tmp)            # reopen (new session), resume idempotently
    r2 = annotate_accepted(hist, items, config=run_config(), backend=backend, provenance=mf.PROV, adapter=ad)
    assert len(r2.skipped_existing) == (2 if interrupt else 0)
    sel = select_authoritative(hist, [s.trace_id for s in subs], acceptance=mf.FIXTURE_ACCEPTANCE, release_label="m6-repro", provenance=mf.PROV)
    cfg = load_label_config(CFG)
    els, frame = [], []
    for s, a in zip(subs, asg):
        rec = mf.storage_record_for(store, act, a)
        ver = verify_surviving_copy(act, rec.capture_manifest_id, verified_by="e2e",
                                    at=datetime(2026, 12, 1, tzinfo=timezone.utc))
        anchors = fixed_interval_anchor_set(s, trace_sha256=s.revised_subject.trace_sha256, interval=3)
        els.append(task_eligibility(subject=s, anchor_set=anchors, label_config=cfg, provenance=mf.PROV,
                                    **selected_binding(hist, sel, s.trace_id), storage_record=rec, verification=ver,
                                    required_layers=[x.layer for x in rec.layers]))
        if a.research_role == "training":
            frame.append(frame_item(s, ver, [x.layer for x in rec.layers], assignment=a))
    rm = mf.role_manifest(_POOL_ROOT["root"])
    train = [e for e in els if e.research_role == "training"]
    pop = natural_population("natural_training", train, task="P2", role_manifest_id=rm.manifest_id,
                             dedup_release_id=rm.dedup_release_id, provenance=mf.PROV,
                             scopes=("primary", "auxiliary_partial"),
                             lifecycle_exposure=mf.fixture_exposure(_POOL_ROOT["root"]),
                             frozen_at=datetime(2026, 12, 2, tzinfo=timezone.utc))
    layers = [x.layer for x in mf.storage_record_for(store, act, asg[0]).layers]
    res = build_reservoir(list(reversed(frame)) if interrupt else frame, capacity=6, salt="repro", layers=layers,
                          provenance=mf.PROV, lifecycle_exposure=mf.fixture_exposure(_POOL_ROOT["root"]),
                          definition=mf.frame_definition(_POOL_ROOT["root"], env.protocol.protocol_id, layers,
                                                         frame="available_positions"))
    hist.close()
    return sel.selection_id, sorted(e.eligibility_id for e in els), pop.population_id, pop.membership_sha256, \
        res.entries_sha256


_POOL_ROOT = {}


def test_m6_interruption_reproduces_membership_and_provenance(tmp_path):
    tok = tiny_tokenizer()
    ad = mf.adapter_for(tok)
    pool = gf.fixture_pool(tmp_path / "pool")
    _POOL_ROOT["root"] = tmp_path / "pool"
    env, store, act, asg, rep = mf.captured_collection(tmp_path, pool, tok, max_new_tokens=10, block_rows=4, n=5)
    assert rep.accepted == 5
    a = _downstream(tmp_path / "ann_a", store, act, pool, env, asg, ad, interrupt=False)
    b = _downstream(tmp_path / "ann_b", store, act, pool, env, asg, ad, interrupt=True)
    assert a == b                                     # same selection, eligibility, population and reservoir


def test_m6_activation_free_trace_human_adjudication_and_no_negatives(tmp_path):
    """Accepted traces WITHOUT activation data (scripted generator, no capture): annotation, independent human
    judgements + adjudication, authoritative selection; their positions are activation_unavailable, never
    negative, and they never enter the primary population."""
    from datetime import timedelta
    from selfcorr.annotation.human.adjudication import adjudicate, find_disagreements
    from selfcorr.annotation.human.tasks import TaskConfig, submission_from_response, task_id_for
    from selfcorr.annotation.human_workflow import plan_human_workflow, revised_item
    from selfcorr.annotation.revised import record_adjudicated
    from selfcorr.contracts.human_validation import HumanResponse
    from selfcorr.generation.natural import run_collection
    import json as _json
    tok = tiny_tokenizer()
    ad = mf.adapter_for(tok)
    pool = gf.fixture_pool(tmp_path / "pool")
    auth, env, ex, store, asg = mf.scripted_collection(tmp_path / "auth", pool, tok)
    assert run_collection(store, env, asg).accepted == len(asg)
    subs = [accepted_subject(store, x, pool, render=env.render) for x in asg]
    s = next(x for x in subs if mf.TEXT_CORRECTION in x.generated_text)
    hist = AnnotationHistoryStore(tmp_path / "ann")
    evs, rels = mf.correction_events()
    annotate_accepted(hist, [AnnotationItem(s, AnnotationContext(s.problem_text, MOCK_CORRECT))], config=run_config(),
                      backend=ScriptedJudgeBackend({s.trace_id: judge_json(evs[:4] + [{**evs[4], "kind":
                                                                                         "failed_recovery"}], rels)}),
                      provenance=mf.PROV, adapter=ad)
    rubric = run_config().rubric_version
    plan, _ = plan_human_workflow({"development": [s]}, n_participants=2, seed=4, rubric_version=rubric,
                                  provenance=mf.PROV, purposes={"development": ("paired", 1)})
    # M6.1 (D-270): M6 planned "acceptance" work on this TRAINING trace, which D-161 prohibits (independent
    # acceptance is protected from classifier training); judge development on training traces is compatible.
    cfg, item, t0 = TaskConfig(rubric_version=rubric), revised_item(s, MOCK_CORRECT), datetime(2026, 12, 1,
                                                                                               tzinfo=timezone.utc)
    subs_h = []
    for who, events in (("P01", evs), ("P02", evs[:4] + [{**evs[4], "kind": "failed_recovery"}])):
        a = plan.for_participant(who)[0]
        resp = HumanResponse(task_id=task_id_for(a), participant_id=who, rubric_version=rubric, started_at=t0,
                             submitted_at=t0 + timedelta(minutes=9), output=_json.loads(judge_json(events, rels)))
        subs_h.append(submission_from_response(resp, plan=plan, item=item, config=cfg, provenance=mf.PROV, adapter=ad))
    dis = find_disagreements(subs_h)
    adj = adjudicate(subs_h, plan_id=plan.plan_id, adjudicators=["P03"], item=item, config=cfg, provenance=mf.PROV,
                     completed_at=t0 + timedelta(hours=2), adopt_submission_id=subs_h[0].submission_id, adapter=ad,
                     resolutions=[{"disagreement_id": d["disagreement_id"], "decision": "adopt_one",
                                   "adopted_submission_id": subs_h[0].submission_id, "reviewer_comment": "repair shown",
                                   "mathematical_justification": "3 + 4 = 7"} for d in dis])
    v = record_adjudicated(hist, adj, s, submissions=subs_h, provenance=mf.PROV)
    sel = select_authoritative(hist, [s.trace_id], acceptance=mf.FIXTURE_ACCEPTANCE, release_label="noact", provenance=mf.PROV)
    assert sel.version_for(s.trace_id) == v.annotation_version_id
    ann = selected_annotation(hist, sel, s.trace_id)
    anchors = causal_boundary_anchor_set(s, trace_sha256=s.revised_subject.trace_sha256, adapter=ad)
    e = task_eligibility(subject=s, anchor_set=anchors, label_config=load_label_config(CFG), provenance=mf.PROV,
                         annotation=ann, annotation_version=v, annotation_selection=sel,
                         required_layers=[0, 1, 2, 3])
    assert e.scope == "auxiliary_partial" and e.quota_class == "successful_correction"
    assert all(c.positive.is_empty and c.negative.is_empty and c.activation_unavailable == anchors.anchors
               for c in e.cells)
    assert not any(p.suffix == ".shard" for p in tmp_path.rglob("*"))
    hist.close()
