"""M6.2 mandatory integration tests A-F (offline: random-weight tiny model with real capture and M5 storage, scripted
generator and judge, real ObligationLedger / AnnotationHistoryStore / ReviewLog) and real child-process
interruption at the new seams. ``os._exit`` children model ABRUPT PROCESS TERMINATION at a seam followed by reopen;
no OS-crash or power-loss guarantee is claimed or tested."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

import selfcorr.testing.generation_fixtures as gf
from selfcorr.activations.store import LocalActivationStore
from selfcorr.activations.store.copying import verified_copy
from selfcorr.activations.store.reader import ActivationReader
from selfcorr.activations.store.retention_plan import ObligationLedger, ReleaseUnavailable, execute_release
from selfcorr.activations.store.streaming_verify import CopyVerificationFailed, verify_surviving_copy
from selfcorr.activations.store.subset import positions_scope, subset_copy
from selfcorr.annotation.causal_boundaries import fixed_interval_anchor_set
from selfcorr.annotation.judges import BackendReply, ScriptedJudgeBackend
from selfcorr.annotation.labels import load_label_config
from selfcorr.annotation.pipeline import AnnotationContext
from selfcorr.annotation.revised import (AnnotationHistoryStore, AnnotationItem, JudgeAcceptance, accepted_subject,
                                         annotate_accepted, record_adjudicated, request_states, select_authoritative,
                                         selected_binding)
from selfcorr.contracts.positions import PositionSet
from selfcorr.errors import ConfigError, SafetyGateError
from selfcorr.generation.models import tiny_tokenizer
from selfcorr.generation.natural import generation_attempt_id, run_collection
from selfcorr.research.eligibility import task_eligibility
from selfcorr.research.reservoir import (build_complete_trace_core, build_reservoir, frame_item,
                                         publish_sae_selection)
from selfcorr.research.rounds import RoundController, measure_adequacy
from selfcorr.research.unresolved import (ReviewLog, open_generation_reviews, open_review, reconcile_review_protection,
                                          resolve_review)
from selfcorr.testing import m6_fixtures as mf
from selfcorr.testing.annotation_fixtures import MOCK_CORRECT, judge_json, run_config

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
SRC = Path(__file__).resolve().parents[2] / "src"
CFG = {"derivation_version": "probe-label-derivation-v2", "anchors": {"kind": "segment_end"},
       "tasks": [{"task": "P2"}], "include_incomplete_traces": True}


def _child(*args) -> subprocess.CompletedProcess:
    r = subprocess.run([sys.executable, "-m", "selfcorr.testing.m6_crash", *map(str, args)],
                       env={**os.environ, "PYTHONPATH": str(SRC)}, capture_output=True, text=True, timeout=600)
    assert r.returncode == 17, r.stderr[-2000:]
    return r


@pytest.fixture(scope="module")
def tok():
    return tiny_tokenizer()


@pytest.fixture(scope="module")
def cap(tmp_path_factory, tok):
    """Real capture + M5 storage over a random-weight tiny model, annotated by a scripted judge and selected."""
    root = tmp_path_factory.mktemp("m62cap")
    pool = gf.fixture_pool(root / "pool")
    env, store, act, asg, rep = mf.captured_collection(root, pool, tok, max_new_tokens=8, n=4, block_rows=4)
    subs = [accepted_subject(store, a, pool, render=env.render) for a in asg]
    recs = {s.trace_id: mf.storage_record_for(store, act, a) for s, a in zip(subs, asg)}
    hist = AnnotationHistoryStore(root / "hist")
    annotate_accepted(hist, [AnnotationItem(s, AnnotationContext(s.problem_text, MOCK_CORRECT)) for s in subs],
                      config=run_config(), provenance=mf.PROV, adapter=mf.adapter_for(tok),
                      backend=ScriptedJudgeBackend({s.trace_id: judge_json() for s in subs}))
    sel = select_authoritative(hist, [s.trace_id for s in subs], acceptance=mf.FIXTURE_ACCEPTANCE, release_label="a",
                               provenance=mf.PROV)
    yield SimpleNamespace(root=root, pool=pool, env=env, store=store, act=act, asg=asg, subs=subs, recs=recs,
                          hist=hist, sel=sel, tok=tok)
    hist.close()


def _elig(cap, s, verification, *, layers=None):
    rec = cap.recs[s.trace_id]
    anchors = fixed_interval_anchor_set(s, trace_sha256=s.revised_subject.trace_sha256, interval=3)
    return task_eligibility(subject=s, anchor_set=anchors, label_config=load_label_config(CFG), provenance=mf.PROV,
                            **selected_binding(cap.hist, cap.sel, s.trace_id), storage_record=rec,
                            verification=verification,
                            required_layers=layers or [x.layer for x in rec.layers])


def _first_shard(store, cap_id):
    idx = ActivationReader(store, strict=True)._resolve(cap_id)[1]
    return store.shard_path(idx.blocks[-1].shard_id), idx.blocks[-1].locator


# ================================================================================== A: verified eligibility


def test_a_verified_eligibility_and_adequacy_with_real_storage_and_corrupted_copy(cap, tmp_path):
    s = next(x for x in cap.subs if x.revised_subject.research_role == "training")
    rec = cap.recs[s.trace_id]
    ver = verify_surviving_copy(cap.act, rec.capture_manifest_id, verified_by="m62-a", at=T0)
    e = _elig(cap, s, ver)
    assert e.scope in ("primary", "auxiliary_partial") and e.availability_basis == "verified_current"
    assert e.verification_id == ver.verification_id and e.verified_at == T0
    hist_only = _elig(cap, s, None)
    assert hist_only.scope == "activation_unverified" and hist_only.availability_basis == "historical_storage_record"
    (c_ver,) = measure_adequacy([e], [("P2", None)])
    (c_hist,) = measure_adequacy([hist_only], [("P2", None)])
    assert c_hist.primary_traces == 0 and c_hist.available_positions == 0
    assert c_ver.available_positions >= c_hist.available_positions

    # a verified COPY in another store, then corruption of its payload: no current checkpoint, no availability
    dst = LocalActivationStore(tmp_path / "copy", create=True, role="backup", failure_domain="disk-B")
    verified_copy(cap.act, dst, rec.capture_manifest_id, provenance=mf.PROV)
    vc = verify_surviving_copy(dst, rec.capture_manifest_id, verified_by="m62-a", expected=rec,
                               source_store=cap.act)
    assert _elig(cap, s, vc).availability_basis == "verified_current"
    shard, loc = _first_shard(dst, rec.capture_manifest_id)
    b = bytearray(shard.read_bytes())
    b[int(loc["offset"]) + 1] ^= 0xFF
    os.chmod(shard, 0o666)
    shard.write_bytes(bytes(b))
    with pytest.raises(CopyVerificationFailed):
        verify_surviving_copy(dst, rec.capture_manifest_id, verified_by="m62-a")
    # the earlier checkpoint is point-in-time evidence only: corruption after it is detected at the NEXT checkpoint;
    # without a fresh checkpoint the trace is unverified
    assert _elig(cap, s, None).scope == "activation_unverified"
    shard.unlink()                                                   # missing payload
    with pytest.raises(Exception):
        verify_surviving_copy(dst, rec.capture_manifest_id, verified_by="m62-a")
    # the original store is untouched by the copy-side damage
    assert verify_surviving_copy(cap.act, rec.capture_manifest_id, verified_by="m62-a").verification_id


def test_a_retained_subset_establishes_only_its_verified_layers(cap, tmp_path):
    s = cap.subs[0]
    rec = cap.recs[s.trace_id]
    layers = [rec.layers[0].layer, rec.layers[-1].layer]
    P = rec.prompt_token_count
    gen = PositionSet.span(P, P + s.processed_generated_tokens)
    sub = LocalActivationStore(tmp_path / "subset", create=True, role="retention_subset", failure_domain="disk-C")
    subset_copy(cap.act, sub, rec.capture_manifest_id, positions_scope(layers, gen), provenance=mf.PROV,
                verified_by="m62-a")
    sub_rec = ActivationReader(sub, strict=True).record(rec.capture_manifest_id)      # the subset's own record
    sv = verify_surviving_copy(sub, rec.capture_manifest_id, verified_by="m62-a", expected=sub_rec,
                               source_store=cap.act)
    assert sv.representation == "verified_subset" and sv.source_record_id == rec.storage_record_id
    e = _elig(cap, s, sv, layers=layers)
    assert e.availability_basis == "retained_subset" and e.verification_id == sv.verification_id
    all_layers = [x.layer for x in rec.layers]
    if len(all_layers) > len(layers):                                # a layer the subset never held
        bad = _elig(cap, s, sv, layers=all_layers)
        assert bad.scope != "primary" and "not covered by the verification" in bad.reason
    unlinked = verify_surviving_copy(sub, rec.capture_manifest_id, verified_by="m62-a")   # not compared
    with pytest.raises(ConfigError, match="source-linked evidence"):
        _elig(cap, s, unlinked, layers=layers)


# ================================================================================== B: controller pause/resume/stop


def _ctl(root, **kw):
    return RoundController(root / "rounds", **{**dict(protocol_id="m62c", bound_bytes=10_000,
                                                      per_trace_estimate_bytes=100, provenance=mf.PROV,
                                                      tasks=[("P3", 64)]), **kw})


def _run(w, ctl, **kw):
    return ctl.run_round(w.store, w.env, w.train, batch=kw.pop("batch", 2), bytes_for=w.bytes_for,
                         eligibility_for=w.eligibility_for, decided_at=T0, **kw)


@pytest.fixture()
def bworld(tmp_path, tok):
    return mf.controller_world(tmp_path, tok)


def test_b_controller_pause_resume_and_stop_with_executor_counts(bworld, tmp_path):
    w = bworld
    th = {"P3@64": {"traces_with_positive": 3}}
    kw = dict(thresholds=th, annotation_backlog_limit=2)
    p = _run(w, _ctl(tmp_path, **kw), owner_pause="hold")                      # pause before any work
    assert (p.stop_reason, p.admitted, len(w.ex.calls)) == ("owner_pause", 0, 0)
    w.held.update(a.assignment_id for a in w.train[:2])
    r0 = _run(w, _ctl(tmp_path, **kw))                                           # resume: admit 2
    assert r0.admitted == 2 and len(w.ex.calls) == 2 and r0.stop_reason == "annotation_backlog_limit"
    assert _run(w, _ctl(tmp_path, **kw)).round_id == r0.round_id and len(w.ex.calls) == 2   # backlog holds
    w.held.discard(w.train[0].assignment_id)                                    # one annotation completes
    r1 = _run(w, _ctl(tmp_path, **kw))
    assert r1.admitted == 2 and len(w.ex.calls) == 4                             # backlog below limit: resume
    assert len(set(w.ex.calls)) == 4                                             # four distinct generations
    w.held.clear()
    r2 = _run(w, _ctl(tmp_path, **kw))
    assert r2.stop_reason == "adequacy_met" and r2.admitted == 0 and len(w.ex.calls) == 4
    with pytest.raises(SafetyGateError, match="owner decision"):
        _run(w, _ctl(tmp_path, **kw))
    rounds = _ctl(tmp_path, **kw).rounds()
    assert [r.round_kind for r in rounds] == ["reconciliation", "admission", "admission", "reconciliation"]
    assert [r.previous_round_id for r in rounds[1:]] == [r.round_id for r in rounds[:-1]]


@pytest.mark.parametrize("stage,parent_generations", [("after_intent", 2), ("after_collection", 0),
                                                      ("after_commit", 0)])
def test_b_abrupt_termination_of_the_controller_resumes_without_duplicates(tmp_path, tok, stage,
                                                                           parent_generations):
    _child("controller", tmp_path, stage, 10_000, 2)
    w = mf.controller_world(tmp_path, tok)                                      # reopen in the parent
    intent = json.loads((tmp_path / "rounds" / "intent-000000.json").read_text("utf-8"))
    assert not (tmp_path / "rounds" / "round-000000.json").exists()
    r = _run(w, _ctl(tmp_path))
    assert r.round_index == 0 and r.assignment_ids == sorted(intent["assignment_ids"])
    assert r.population["resumed"] is True and len(w.ex.calls) == parent_generations
    accepted = [a for a in w.train if w.store.read_marker(a.protocol_id, a.canonical_question_id)]
    assert sorted(a.assignment_id for a in accepted) == sorted(intent["assignment_ids"])   # once each
    assert r.reservations["committed"] == {"storage_bytes": 200}
    r1 = _run(w, _ctl(tmp_path))
    assert not set(r1.assignment_ids) & set(r.assignment_ids) and r1.admitted == 2


# ================================================================================== C: annotation, review, retention


class _Pending:
    kind = "scripted"

    def submit(self, request, attempt):
        return BackendReply("pending")


def test_c_two_requests_genuine_adjudication_review_and_retention(cap, tmp_path, tok):
    from tests.unit.test_m6b_annotation_integration import _human_world
    s = cap.subs[0]
    rec = cap.recs[s.trace_id]
    led, h, log = ObligationLedger(tmp_path / "led"), AnnotationHistoryStore(tmp_path / "h"), ReviewLog(tmp_path / "r")
    it = [AnnotationItem(s, AnnotationContext(s.problem_text, MOCK_CORRECT))]
    kw = dict(provenance=mf.PROV, adapter=mf.adapter_for(tok), ledger=led, storage_records={s.trace_id: rec})
    annotate_accepted(h, it, config=run_config(), backend=ScriptedJudgeBackend({s.trace_id: judge_json()}), **kw)
    annotate_accepted(h, it, config=run_config(max_attempts=2), backend=_Pending(), **kw)       # request B pending
    assert sorted(request_states(h, s.trace_id).values()) == ["outstanding", "recorded"]
    pend = [o for o in led.active_for(rec.capture_manifest_id) if o.purpose == "pending_annotation"]
    assert len(pend) == 2
    sel = select_authoritative(h, [s.trace_id], acceptance=mf.FIXTURE_ACCEPTANCE, release_label="c",
                               provenance=mf.PROV, ledger=led, storage_records={s.trace_id: rec})
    assert [g.reason for g in sel.gaps] == ["pending"] and len(led.active_for(rec.capture_manifest_id)) == 2
    # an unresolved candidate review holds its own protection until a DURABLE adjudicated resolution
    rv = open_review(s.trace_id, "judge_unresolved", provenance=mf.PROV, evidence_refs=[sel.selection_id],
                     ledger=led, storage_record=rec, at=T0)
    log.put(rv)
    hw, a, b, dis, adj = _human_world(_sw(tok, tmp_path), tok, tmp_path)
    hh = AnnotationHistoryStore(tmp_path / "hh")
    v = record_adjudicated(hh, adj, hw, submissions=[a, b], provenance=mf.PROV)
    with pytest.raises(ConfigError, match="adjudicates trace"):                 # adjudication of ANOTHER trace
        resolve_review(rv, "adjudicated_version", resolution_version_id=v.annotation_version_id, history=hh,
                       reviewer="P03", disposition="x", provenance=mf.PROV, ledger=led)
    rv_h = open_review(hw.trace_id, "judge_unresolved", provenance=mf.PROV, evidence_refs=["x"], at=T0)
    done = resolve_review(rv_h, "adjudicated_version", resolution_version_id=v.annotation_version_id, history=hh,
                          reviewer="P03", disposition="adjudicated", provenance=mf.PROV, at=T0)
    log.put(rv_h)
    log.resolve(done, history=hh)
    assert rv.review_id in {x.review_id for x in log.open_reviews()}           # the other review stays open
    ex = resolve_review(rv, "excluded", reviewer="P01", disposition="excluded", provenance=mf.PROV, ledger=led,
                        resolution_evidence=["owner-note:exclusion"], at=T0)
    assert log.resolve(ex, ledger=led) == [rv.retention_obligation_id]
    left = led.active_for(rec.capture_manifest_id)
    assert sorted(o.purpose for o in left) == ["pending_annotation", "pending_annotation"]   # request protection
    led.close_ledger()
    led = ObligationLedger(tmp_path / "led")
    assert len(led.active_for(rec.capture_manifest_id)) == 2                    # durable after reopen
    with pytest.raises(ReleaseUnavailable):
        execute_release()
    h.close()
    hh.close()
    led.close_ledger()


def _sw(tok, tmp_path):
    """A scripted world for the genuine human adjudication (the M6-B helper expects a correction trace)."""
    root = tmp_path / "sw"
    pool = gf.fixture_pool(root / "pool")
    auth, env, ex, store, asg = mf.scripted_collection(root / "auth", pool, tok)
    run_collection(store, env, asg)
    return SimpleNamespace(subs=[accepted_subject(store, a, pool, render=env.render) for a in asg])


def test_c_abrupt_termination_after_selection_publication_before_closure(cap, tmp_path, tok):
    s = cap.subs[2]
    rec = cap.recs[s.trace_id]
    led, h = ObligationLedger(tmp_path / "led"), AnnotationHistoryStore(tmp_path / "h")
    annotate_accepted(h, [AnnotationItem(s, AnnotationContext(s.problem_text, MOCK_CORRECT))], config=run_config(),
                      backend=ScriptedJudgeBackend({s.trace_id: judge_json()}), provenance=mf.PROV,
                      adapter=mf.adapter_for(tok), ledger=led, storage_records={s.trace_id: rec})
    [o] = led.active_for(rec.capture_manifest_id)
    h.close()
    led.close_ledger()
    p = tmp_path / "recs.json"
    p.write_text(json.dumps({s.trace_id: rec.to_dict()}), encoding="utf-8")
    _child("selection", tmp_path / "h", tmp_path / "led", p, "after_selection")
    led, h = ObligationLedger(tmp_path / "led"), AnnotationHistoryStore(tmp_path / "h")
    assert [x.obligation_id for x in led.active_for(rec.capture_manifest_id)] == [o.obligation_id]   # still held
    sel = select_authoritative(h, [s.trace_id], acceptance=mf.FIXTURE_ACCEPTANCE, release_label="crash",
                               provenance=mf.PROV, ledger=led, storage_records={s.trace_id: rec})
    assert sel.version_for(s.trace_id) and led.active_for(rec.capture_manifest_id) == []   # resumed, same selection
    [c] = [e for e in led.history_for(rec.capture_manifest_id) if e.event == "close"]
    assert c.closure_evidence == sel.selection_id
    h.close()
    led.close_ledger()


@pytest.mark.parametrize("stage,awaiting", [("after_resolution", True), ("before_close", True)])
def test_c_abrupt_termination_between_resolution_and_closure(cap, tmp_path, stage, awaiting):
    s = cap.subs[1]
    rec = cap.recs[s.trace_id]
    led, log = ObligationLedger(tmp_path / "led"), ReviewLog(tmp_path / "rev")
    rv = open_review(s.trace_id, "judge_unresolved", provenance=mf.PROV, evidence_refs=["x"], ledger=led,
                     storage_record=rec, at=T0)
    log.put(rv)
    ex = resolve_review(rv, "excluded", reviewer="P01", disposition="excluded", provenance=mf.PROV, ledger=led,
                        resolution_evidence=["owner-note"], at=T0)
    p = tmp_path / "res.json"
    p.write_text(json.dumps(ex.to_dict()), encoding="utf-8")
    led.close_ledger()
    _child("review", tmp_path / "rev", tmp_path / "led", p, stage)
    led, log = ObligationLedger(tmp_path / "led"), ReviewLog(tmp_path / "rev")
    assert log.get(ex.review_id) == ex and log.open_reviews() == []             # resolution durable
    assert bool(log.awaiting_reconciliation(led)) is awaiting                   # protection still held
    assert led.active_for(rec.capture_manifest_id)
    assert reconcile_review_protection(log, led) == [rv.retention_obligation_id]
    assert led.active_for(rec.capture_manifest_id) == [] and reconcile_review_protection(log, led) == []
    led.close_ledger()


# ================================================================================== D: real unresolved generation


def test_d_real_unresolved_generation_recovery_opens_structured_reviews(tmp_path, tok):
    pool = gf.fixture_pool(tmp_path / "pool")
    auth, env, ex, store, asg = mf.scripted_collection(tmp_path / "auth", pool, tok, indexed=False)
    a, b = asg[0], asg[1]
    run_collection(store, env, [a, b])
    att = generation_attempt_id(a.assignment_id, 1)
    trace_id = json.loads(store.trace_path(att).read_text(encoding="utf-8"))["trace_id"]
    store.marker_path(a.protocol_id, a.canonical_question_id).unlink()
    (store.root / "attempts" / att / "3-completed.json").unlink()
    store.completion_path(att).unlink()               # trace present without completion evidence
    calls_before = len(ex.calls)
    rep = run_collection(store, env, [a, b])                         # genuine recovery path
    assert len(ex.calls) == calls_before                              # nothing regenerated
    [u] = rep.unresolved_attempts
    assert u["attempt_id"] == att and u["assignment_id"] == a.assignment_id and not u["ambiguous"]
    assert u["entry"] == rep.unresolved[0] and u["diagnostic"] in rep.unresolved[0]
    log = ReviewLog(tmp_path / "rev")
    [rv] = open_generation_reviews(log, rep, store=store, provenance=mf.PROV, at=T0)
    assert (rv.trace_id, rv.attempt_id) == (trace_id, att) and u["diagnostic"] in rv.note
    assert f"assignment:{a.assignment_id}" in rv.evidence_refs
    assert open_generation_reviews(log, rep, store=store, provenance=mf.PROV, at=T0) == [rv]   # idempotent
    assert len(log.all()) == 1
    [amb] = open_generation_reviews(ReviewLog(tmp_path / "rev2"), rep, store=store, provenance=mf.PROV, at=T0,
                                    trace_of={att: "rtrace_" + "0" * 24})
    assert amb.trace_id is None and "disagrees" in amb.note                    # recorded for owner review
    # a NEW session over the same history reports the same unresolved identity
    auth2, env2, ex2, store2, asg2 = mf.scripted_collection(tmp_path / "auth", pool, tok, indexed=False)
    rep2 = run_collection(store2, env2, [a, b])
    assert [x["attempt_id"] for x in rep2.unresolved_attempts] == [att] and ex2.calls == []
    assert open_generation_reviews(log, rep2, store=store2, provenance=mf.PROV, at=T0) == [rv]
    store.trace_path(att).write_text("{not json", encoding="utf-8")            # trace unreadable: ambiguous
    rep3 = run_collection(store2, env2, [a, b])
    [amb3] = open_generation_reviews(ReviewLog(tmp_path / "rev3"), rep3, store=store2, provenance=mf.PROV, at=T0)
    assert amb3.trace_id is None and "unreadable" in amb3.note


# ================================================================================== E: core + token reservoir


def test_e_core_and_token_reservoir_with_storage_and_obligations(cap, tmp_path):
    train = [s for s in cap.subs if s.revised_subject.research_role == "training"]
    by = {a.assignment_id: a for a in cap.asg}
    layers = [x.layer for x in cap.recs[train[0].trace_id].layers]
    vers = {s.trace_id: verify_surviving_copy(cap.act, cap.recs[s.trace_id].capture_manifest_id,
                                              verified_by="m62-e", at=T0) for s in train}
    frame = [frame_item(s, vers[s.trace_id], layers, assignment=by[s.revised_subject.collection_assignment_id])
             for s in train]
    ex = mf.fixture_exposure(cap.root / "pool")
    core = build_complete_trace_core(frame, capacity=1, salt="e", layers=layers, provenance=mf.PROV,
                                     lifecycle_exposure=ex, definition=mf.frame_definition(
                                         cap.root / "pool", cap.env.protocol.protocol_id, layers))
    res = build_reservoir(frame, capacity=5, salt="e", layers=layers, provenance=mf.PROV, lifecycle_exposure=ex,
                          definition=mf.frame_definition(cap.root / "pool", cap.env.protocol.protocol_id, layers,
                                                         frame="available_positions"))
    led = ObligationLedger(tmp_path / "led")
    out = tmp_path / "selections"
    if core.members:
        m = core.members[0]
        assert m.verification_id == vers[m.trace_id].verification_id
        p, obls = publish_sae_selection(core, directory=out, ledger=led, verifications_by_trace=vers)
        [o] = obls
        assert o.purpose == "research_core" and o.reference == core.core_id
        rec = cap.recs[m.trace_id]
        cover = {x.layer: x.positions for x in o.scope}
        for L in rec.layers:                                     # every stored coordinate of the complete trace
            assert L.stored.difference(cover[L.layer]).is_empty
        assert publish_sae_selection(core, directory=out, ledger=led, verifications_by_trace=vers)[0] == p
    else:                                                        # random text without natural termination
        assert core.eligible_traces == 0 and core.exclusions
    p2, obls2 = publish_sae_selection(res, directory=out, ledger=led, records_by_trace=cap.recs,
                                      verifications_by_trace=vers)      # M6.3 (D-286): bound to the checkpoints
    assert all(o.purpose == "sae_reservoir" for o in obls2) and p2.exists()
    if core.members:
        with pytest.raises(ConfigError, match="missing or another"):
            publish_sae_selection(core, directory=tmp_path / "x", ledger=led, verifications_by_trace={})
    led.close_ledger()


def test_e_abrupt_termination_after_protection_before_membership(core_scripted, tmp_path):
    cs = core_scripted
    p = tmp_path / "core.json"
    p.write_text(json.dumps(cs.core.to_dict()), encoding="utf-8")
    vp = tmp_path / "vers.json"
    vp.write_text(json.dumps({k: v.to_dict() for k, v in cs.vers.items()}), encoding="utf-8")
    _child("core", tmp_path / "led", tmp_path / "out", p, vp, "after_protection")
    led = ObligationLedger(tmp_path / "led")
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").glob("*.json"))   # no membership
    protected = [o for m in cs.core.members for o in led.active_for(m.capture_manifest_id)]
    assert len(protected) == len(cs.core.members) and {o.purpose for o in protected} == {"research_core"}
    path, obls = publish_sae_selection(cs.core, directory=tmp_path / "out", ledger=led,
                                       verifications_by_trace=cs.vers)                    # resume completes
    assert path.exists() and sorted(o.obligation_id for o in obls) == sorted(o.obligation_id for o in protected)
    led.close_ledger()


@pytest.fixture()
def core_scripted(tmp_path, tok):
    """A core over scripted (naturally terminated) traces with synthetic checkpoints (test namespace)."""
    root = tmp_path / "cw"
    pool = gf.fixture_pool(root / "pool")
    auth, env, ex, store, asg = mf.scripted_collection(root / "auth", pool, tok)
    train = [a for a in asg if a.research_role == "training"]
    run_collection(store, env, train)
    subs = [accepted_subject(store, a, pool, render=env.render) for a in train]
    vers = {}
    frame = []
    for s, a in zip(subs, train):
        P = len(s.prompt_token_ids)
        av = mf.Availability(s.trace_id, {L: PositionSet.span(0, P + s.processed_generated_tokens) for L in (0, 2)})
        av.capture_manifest_id = "cap_" + s.trace_id[7:31]
        av.storage_record_id = "astor_" + s.trace_id[7:31]
        vers[s.trace_id] = av.verification(s)
        frame.append(frame_item(s, vers[s.trace_id], [0, 2], assignment=a))
    core = build_complete_trace_core(frame, capacity=2, salt="x", layers=[0, 2], provenance=mf.PROV,
                                     lifecycle_exposure=mf.fixture_exposure(root / "pool"),
                                     definition=mf.frame_definition(root / "pool", env.protocol.protocol_id, [0, 2]))
    assert len(core.members) == 2
    return SimpleNamespace(core=core, vers=vers)


# ================================================================================== F: readiness and acceptance


def test_f_readiness_and_judge_acceptance(cap, tmp_path):
    from selfcorr.research.readiness import require_m6_operation
    for op in ("offline_collection_rounds", "offline_eligibility_and_populations", "offline_annotation_integration"):
        with pytest.raises(SafetyGateError):
            require_m6_operation(op, namespace="scientific", synthetic=False)
        with pytest.raises(SafetyGateError):
            require_m6_operation(op, namespace="test", synthetic=True, pretrained=True)
    with pytest.raises(ConfigError, match="frozen judge acceptance is refused"):
        JudgeAcceptance.from_frozen(None, None, ["a" * 64])
    assert cap.sel.acceptance_basis == "unvalidated_fixture" and cap.sel.provenance.synthetic
    s = cap.subs[0]
    e = _elig(cap, s, verify_surviving_copy(cap.act, cap.recs[s.trace_id].capture_manifest_id, verified_by="f"))
    assert e.annotation_acceptance_basis == "unvalidated_fixture" and e.provenance.synthetic
    with pytest.raises(ReleaseUnavailable):
        execute_release("anything")
