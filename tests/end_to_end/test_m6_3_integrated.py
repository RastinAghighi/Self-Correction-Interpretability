"""M6.3 integrated scenarios A-C (offline: random-weight tiny CPU model with real capture and M5 activation storage,
scripted generator and judge, real AnnotationHistoryStore / ReviewLog / ObligationLedger / RoundController /
retention planner) with real child-process interruption at the consequential seams. ``os._exit`` children model
ABRUPT PROCESS TERMINATION followed by reopen; ordinary exceptions are covered in the unit tests; no OS-crash or
power-loss guarantee is claimed or tested."""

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
from selfcorr.activations.store.reader import ActivationReader
from selfcorr.activations.store.retention_plan import ObligationLedger, obligations_for_pending, plan_retention
from selfcorr.activations.store.streaming_verify import verify_surviving_copy
from selfcorr.activations.store.subset import positions_scope, subset_copy
from selfcorr.annotation.judges import ScriptedJudgeBackend
from selfcorr.annotation.pipeline import AnnotationContext
from selfcorr.annotation.revised import AnnotationHistoryStore, AnnotationItem, accepted_subject, annotate_accepted
from selfcorr.contracts.positions import PositionSet
from selfcorr.contracts.research import UnresolvedReviewRecord
from selfcorr.errors import ConfigError
from selfcorr.generation.models import tiny_tokenizer
from selfcorr.generation.natural import generation_attempt_id
from selfcorr.research.reservoir import build_reservoir, frame_item, publish_sae_selection
from selfcorr.research.rounds import RoundController
from selfcorr.research.unresolved import ReviewLog, _rid, open_review, reconcile_review_protection, resolve_review
from selfcorr.testing import m6_fixtures as mf
from selfcorr.testing.annotation_fixtures import MOCK_CORRECT, judge_json, run_config

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
SRC = Path(__file__).resolve().parents[2] / "src"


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
    """Real capture + M5 storage over a random-weight tiny model (four genuine activation artifacts)."""
    root = tmp_path_factory.mktemp("m63cap")
    pool = gf.fixture_pool(root / "pool")
    env, store, act, asg, rep = mf.captured_collection(root, pool, tok, max_new_tokens=8, n=4, block_rows=4)
    subs = [accepted_subject(store, a, pool, render=env.render) for a in asg]
    recs = {s.trace_id: mf.storage_record_for(store, act, a) for s, a in zip(subs, asg)}
    return SimpleNamespace(root=root, pool=pool, env=env, store=store, act=act, asg=asg, subs=subs, recs=recs)


def _artifact(plan, cap_id):
    return next(a for a in plan.artifacts if a.capture_manifest_id == cap_id)


# ================================================================================== A: independent review protection


def test_a_two_reviews_of_one_capture_are_independently_protected_through_interruption(cap, tmp_path, tok):
    s = cap.subs[0]
    rec = cap.recs[s.trace_id]
    h = AnnotationHistoryStore(tmp_path / "h")
    it = [AnnotationItem(s, AnnotationContext(s.problem_text, MOCK_CORRECT))]
    for cfg in (run_config(), run_config(max_attempts=2)):               # two requests -> two annotation versions
        annotate_accepted(h, it, config=cfg, backend=ScriptedJudgeBackend({s.trace_id: judge_json()}),
                          provenance=mf.PROV, adapter=mf.adapter_for(tok))
    va, vb = sorted(v.annotation_version_id for v in h.versions_for(s.trace_id))
    led, log = ObligationLedger(tmp_path / "led"), ReviewLog(tmp_path / "rev")
    ra, rb = (open_review(s.trace_id, "judge_unresolved", provenance=mf.PROV, evidence_refs=[v],
                          annotation_version_id=v, ledger=led, storage_record=rec, at=T0) for v in (va, vb))
    for r in (ra, rb):
        log.put(r, ledger=led)
    assert ra.retention_obligation_id != rb.retention_obligation_id
    plan = plan_retention(cap.act, led, at=T0)
    art = _artifact(plan, rec.capture_manifest_id)
    assert sorted(art.active_obligations) == sorted([ra.retention_obligation_id, rb.retention_obligation_id])
    assert art.retained_coordinates == art.stored_coordinates and art.unobligated_coordinates == 0
    ex = resolve_review(ra, "excluded", reviewer="P01", disposition="excluded", provenance=mf.PROV, ledger=led,
                        resolution_evidence=["owner-note:A"], at=T0)
    led.close_ledger()
    p = tmp_path / "ex.json"
    p.write_text(json.dumps(ex.to_dict()), encoding="utf-8")
    _child("review", tmp_path / "rev", tmp_path / "led", p, "after_resolution")   # durable resolution, no closure
    led, log = ObligationLedger(tmp_path / "led"), ReviewLog(tmp_path / "rev")
    active = sorted(o.obligation_id for o in led.active_for(rec.capture_manifest_id))
    assert active == sorted([ra.retention_obligation_id, rb.retention_obligation_id])   # conservative: both held
    assert [r.review_id for r in log.awaiting_reconciliation(led)] == [ex.review_id]
    assert [r.review_id for r in log.open_reviews()] == [rb.review_id]
    # an invalid publication cannot close the remaining review's protection
    forged = ex.to_dict()
    forged.update({"previous_review_id": rb.review_id, "annotation_version_id": vb, "evidence_refs": [vb],
                   "retention_obligation_id": rb.retention_obligation_id, "lifecycle_id": rb.lifecycle_id,
                   "resolution": "adjudicated_version", "resolution_version_id": "annver_" + "9" * 24,
                   "resolution_evidence": []})
    forged["review_id"] = _rid(s.trace_id, "judge_unresolved", "resolved", rb.review_id, "annver_" + "9" * 24)
    with pytest.raises(ConfigError, match="authoritative annotation history"):
        log.resolve(UnresolvedReviewRecord.from_dict(forged), ledger=led)
    with pytest.raises(ConfigError, match="no such annotation version"):
        log.resolve(UnresolvedReviewRecord.from_dict(forged), ledger=led, history=h)
    assert rb.retention_obligation_id in [o.obligation_id for o in led.active_for(rec.capture_manifest_id)]
    # recovery closes ONLY the first review's protection; repeated recovery is idempotent
    assert reconcile_review_protection(log, led) == [ra.retention_obligation_id]
    assert reconcile_review_protection(log, led) == []
    art = _artifact(plan_retention(cap.act, led, at=T0), rec.capture_manifest_id)
    assert art.active_obligations == [rb.retention_obligation_id]
    assert art.retained_coordinates == art.stored_coordinates               # still fully protected
    led.close_ledger()
    led, log = ObligationLedger(tmp_path / "led"), ReviewLog(tmp_path / "rev")   # reopen once more
    assert [o.obligation_id for o in led.active_for(rec.capture_manifest_id)] == [rb.retention_obligation_id]
    final = resolve_review(rb, "excluded", reviewer="P02", disposition="excluded", provenance=mf.PROV, ledger=led,
                           resolution_evidence=["owner-note:B"], at=T0)
    assert log.resolve(final, ledger=led) == [rb.retention_obligation_id]
    assert led.active_for(rec.capture_manifest_id) == [] and log.open_reviews() == []
    closes = [e for e in led.history_for(rec.capture_manifest_id) if e.event == "close"]
    assert sorted(c.closure_evidence for c in closes) == sorted([ex.review_id, final.review_id])
    led.close_ledger()
    h.close()


def test_a_genuine_adjudication_interrupted_before_closure_keeps_the_other_review_protected(tmp_path, tok):
    from selfcorr.annotation.revised import record_adjudicated, select_authoritative
    from selfcorr.generation.natural import run_collection
    from tests.unit.test_m6b_annotation_integration import _human_world
    root = tmp_path / "w"
    pool = gf.fixture_pool(root / "pool")
    auth, env, ex, store, asg = mf.scripted_collection(root / "auth", pool, tok)
    run_collection(store, env, asg)
    subs = [accepted_subject(store, a, pool, render=env.render) for a in asg]
    world = SimpleNamespace(subs=subs, tok=tok)
    s, a, b, dis, adj = _human_world(world, tok, tmp_path)
    h = AnnotationHistoryStore(tmp_path / "h")
    v = record_adjudicated(h, adj, s, submissions=[a, b], provenance=mf.PROV)
    P = len(s.prompt_token_ids)
    av = mf.Availability(s.trace_id, {L: PositionSet.span(0, P + s.processed_generated_tokens) for L in (0, 2)})
    av.capture_manifest_id, av.storage_record_id = "cap_" + s.trace_id[7:31], "astor_" + s.trace_id[7:31]
    rec = av.storage_record(s)
    led, log = ObligationLedger(tmp_path / "led"), ReviewLog(tmp_path / "rev")
    keep = open_review(s.trace_id, "label_unresolved", provenance=mf.PROV, evidence_refs=["k"], ledger=led,
                       storage_record=rec, at=T0)
    rv = open_review(s.trace_id, "judge_unresolved", provenance=mf.PROV, evidence_refs=["j"], ledger=led,
                     storage_record=rec, at=T0)
    for r in (keep, rv):
        log.put(r, ledger=led)
    done = resolve_review(rv, "adjudicated_version", resolution_version_id=v.annotation_version_id, history=h,
                          reviewer="P03", disposition="adjudicated version selected", provenance=mf.PROV, ledger=led,
                          at=T0)
    led.close_ledger()
    h.close()
    p = tmp_path / "done.json"
    p.write_text(json.dumps(done.to_dict()), encoding="utf-8")
    _child("review", tmp_path / "rev", tmp_path / "led", p, "before_close", tmp_path / "h")
    led, log, h = ObligationLedger(tmp_path / "led"), ReviewLog(tmp_path / "rev"), AnnotationHistoryStore(tmp_path / "h")
    assert log.get(done.review_id) is not None                               # durable, validated resolution
    assert sorted(o.obligation_id for o in led.active_for(rec.capture_manifest_id)) == sorted(
        [keep.retention_obligation_id, rv.retention_obligation_id])
    with pytest.raises(ConfigError, match="authoritative annotation history"):
        reconcile_review_protection(log, led)                                # recovery never closes blindly
    assert reconcile_review_protection(log, led, history=h) == [rv.retention_obligation_id]
    assert [o.obligation_id for o in led.active_for(rec.capture_manifest_id)] == [keep.retention_obligation_id]
    assert [r.review_id for r in log.open_reviews()] == [keep.review_id]
    led.close_ledger()
    h.close()


# ================================================================================== B: interrupted controller


def _ctl(root, **kw):
    return RoundController(root / "rounds", **{**dict(protocol_id="m62c", bound_bytes=10_000,
                                                      per_trace_estimate_bytes=100, provenance=mf.PROV,
                                                      tasks=[("P3", 64)]), **kw})


def _run(w, ctl, **kw):
    return ctl.run_round(w.store, w.env, w.train, batch=2, bytes_for=w.bytes_for,
                         eligibility_for=kw.pop("eligibility_for", w.eligibility_for), decided_at=T0, **kw)


def test_b_blocked_interrupted_admission_then_exactly_once_resume_with_authoritative_denominators(tmp_path, tok):
    _child("controller", tmp_path, "after_intent", 10_000, 2)               # abrupt termination after the intent
    intent = json.loads((tmp_path / "rounds" / "intent-000000.json").read_text("utf-8"))
    counts = {}
    for label, kw in (("owner_pause", dict(owner_pause="hold")),
                      ("integrity_failure", dict(integrity_failure="checksum mismatch")),
                      ("budget_exhausted", dict(budget_remaining=0))):
        w = mf.controller_world(tmp_path, tok)                              # a fresh session each time
        r = _run(w, _ctl(tmp_path), **kw)
        counts[label] = len(w.ex.calls)
        assert r.decision == "pause" and r.stop_reason == label and r.outstanding["unexecuted_admission"] == 2
        # the first restricted call closes the interrupted admission round as a pause; later ones are recorded
        # (zero-admission) reconciliations of the same outstanding admission
        assert sorted(r.assignment_ids) == (sorted(intent["assignment_ids"]) if label == "owner_pause" else [])
        assert r.reservations["committed"] == {"storage_bytes": 0}
    assert counts == {"owner_pause": 0, "integrity_failure": 0, "budget_exhausted": 0}
    w = mf.controller_world(tmp_path, tok, pending=())
    blocked = _run(w, _ctl(tmp_path, bound_bytes=150))                       # insufficient storage reservation
    assert len(w.ex.calls) == 0 and blocked.stop_reason == "storage_reservation_exhausted"
    assert json.loads((tmp_path / "rounds" / "intent-000000.json").read_text("utf-8")) == intent
    w = mf.controller_world(tmp_path, tok)
    ok = _run(w, _ctl(tmp_path), eligibility_for=lambda cum: [])             # permitted; eligibility unavailable
    assert set(w.ex.calls[:2]) == {generation_attempt_id(x, 1) for x in intent["assignment_ids"]}
    assert len(w.ex.calls) == 2 + ok.admitted and len(set(w.ex.calls)) == len(w.ex.calls)
    rounds = _ctl(tmp_path).rounds()
    recovered = [r for r in rounds if r.population.get("recovered_assignments")]
    assert recovered[-1].population["recovered_assignments"] == sorted(intent["assignment_ids"])
    p = ok.population
    n = 2 + ok.admitted
    assert (p["cumulative_assignments"], p["accepted_traces"], p["generation_attempts"]) == (n, n, n)
    assert (p["eligibility_records"], p["accepted_awaiting_eligibility"]) == (0, n)
    assert ok.reservations["committed"] == {"storage_bytes": 100 * n}
    assert len(list((tmp_path / "rounds").glob("commit-*"))) == n           # one commitment per assignment
    again = _ctl(tmp_path).last_round()                                       # reopened: the same durable state
    assert again.round_id == ok.round_id and again.population == ok.population
    if ok.decision == "stop":                                                   # exhausted frame: terminal
        from selfcorr.errors import SafetyGateError
        with pytest.raises(SafetyGateError, match="owner decision"):
            _run(mf.controller_world(tmp_path, tok), _ctl(tmp_path))


def test_b_after_collection_termination_resumed_under_owner_pause_preserves_evidence(tmp_path, tok):
    _child("controller", tmp_path, "after_collection", 10_000, 2)
    w = mf.controller_world(tmp_path, tok)
    r = _run(w, _ctl(tmp_path), owner_pause="hold")
    assert len(w.ex.calls) == 0 and r.stop_reason == "owner_pause"           # no new generation in the parent
    assert r.reservations["committed"] == {"storage_bytes": 200}             # produced evidence committed once
    assert r.population["accepted_traces"] == 2 and r.population["generation_attempts"] == 2
    nxt = _run(w, _ctl(tmp_path))
    assert len(w.ex.calls) == nxt.admitted and not set(nxt.assignment_ids) & set(r.assignment_ids)


# ================================================================================== C: verified reservoir publication


def _frame(cap):
    train = [s for s in cap.subs if s.revised_subject.research_role == "training"]
    by = {a.assignment_id: a for a in cap.asg}
    layers = [x.layer for x in cap.recs[train[0].trace_id].layers]
    vers = {s.trace_id: verify_surviving_copy(cap.act, cap.recs[s.trace_id].capture_manifest_id, verified_by="m63",
                                              at=T0) for s in train}
    items = {s.trace_id: frame_item(s, vers[s.trace_id], layers,
                                    assignment=by[s.revised_subject.collection_assignment_id]) for s in train}
    d = mf.frame_definition(cap.root / "pool", cap.env.protocol.protocol_id, layers, frame="available_positions")
    kw = dict(layers=layers, provenance=mf.PROV, lifecycle_exposure=mf.fixture_exposure(cap.root / "pool"),
              definition=d)
    return train, layers, vers, items, by, kw


def test_c_verified_reservoir_publication_protects_the_exact_original_coordinates(cap, tmp_path):
    train, layers, vers, items, by, kw = _frame(cap)
    assert len(train) >= 2
    hist = frame_item(train[-1], cap.recs[train[-1].trace_id], layers,
                      assignment=by[train[-1].revised_subject.collection_assignment_id])    # no checkpoint
    res = build_reservoir([items[s.trace_id] for s in train[:-1]] + [hist], capacity=6, salt="c", **kw)
    assert train[-1].trace_id not in {e.trace_id for e in res.entries}       # unverified positions never sampled
    assert res.population_policy.params["frame_counts"]["unverified_availability"] == 1
    sampled = sorted({e.trace_id for e in res.entries})
    a = sampled[0]
    b = next(t for t in cap.recs if t != a)
    led = ObligationLedger(tmp_path / "led")
    # (refused) the selected trace's key maps to ANOTHER genuine artifact
    with pytest.raises(ConfigError, match="belongs to another trace"):
        publish_sae_selection(res, directory=tmp_path / "out", ledger=led, records_by_trace={**cap.recs,
                                                                                               a: cap.recs[b]},
                              verifications_by_trace=vers)
    assert all(led.active_for(r.capture_manifest_id) == [] for r in cap.recs.values())
    assert not (tmp_path / "out").exists()
    # an independent obligation over the same physical coordinates (multiple obligations are not copies)
    pend = obligations_for_pending(led, cap.recs[a], reference="annreq_" + "1" * 24)
    path, obls = publish_sae_selection(res, directory=tmp_path / "out", ledger=led, records_by_trace=cap.recs,
                                       verifications_by_trace=vers)
    for t in sampled:
        rec = cap.recs[t]
        want = PositionSet.of(e.position + rec.prompt_token_count for e in res.entries if e.trace_id == t)
        [o] = [x for x in obls if x.capture_manifest_id == rec.capture_manifest_id]
        assert {x.layer: x.positions for x in o.scope} == {L: want for L in layers}
        assert o.logical_content_sha256 == rec.logical_content_sha256
    assert sorted(o.purpose for o in led.active_for(cap.recs[a].capture_manifest_id)) == [
        "pending_annotation", "sae_reservoir"]
    plan = plan_retention(cap.act, led, at=T0)
    art = _artifact(plan, cap.recs[a].capture_manifest_id)
    assert sorted(art.active_obligations) == sorted([pend.obligation_id] + [
        o.obligation_id for o in obls if o.capture_manifest_id == cap.recs[a].capture_manifest_id])
    assert json.loads(path.read_text("utf-8"))["selection"]["members"][0]["storage_record_id"] == \
        cap.recs[a].storage_record_id
    led.close_ledger()


def test_c_source_linked_retained_subset_protects_the_original_artifact(cap, tmp_path):
    train, layers, vers, items, by, kw = _frame(cap)
    s = train[0]
    rec = cap.recs[s.trace_id]
    P = rec.prompt_token_count
    sub = LocalActivationStore(tmp_path / "subset", create=True, role="retention_subset", failure_domain="disk-C")
    subset_copy(cap.act, sub, rec.capture_manifest_id,
                positions_scope(layers, PositionSet.span(P + 1, P + s.processed_generated_tokens)), provenance=mf.PROV,
                verified_by="m63")
    sv = verify_surviving_copy(sub, rec.capture_manifest_id, verified_by="m63",
                               expected=ActivationReader(sub, strict=True).record(rec.capture_manifest_id),
                               source_store=cap.act)
    assert sv.representation == "verified_subset" and sv.source_record_id == rec.storage_record_id
    it = frame_item(s, sv, layers, assignment=by[s.revised_subject.collection_assignment_id])
    res = build_reservoir([it], capacity=3, salt="sub", **kw)
    led = ObligationLedger(tmp_path / "led")
    _, obls = publish_sae_selection(res, directory=tmp_path / "out", ledger=led, records_by_trace=cap.recs,
                                    verifications_by_trace={s.trace_id: sv})
    [o] = obls                                                                # bound to the ORIGINAL artifact
    assert (o.capture_manifest_id, o.logical_content_sha256) == (rec.capture_manifest_id, rec.logical_content_sha256)
    unlinked = verify_surviving_copy(sub, rec.capture_manifest_id, verified_by="m63")
    res2 = build_reservoir([frame_item(s, unlinked, layers, assignment=by[s.revised_subject.collection_assignment_id])],
                           capacity=3, salt="sub2", **kw)
    if res2.entries:
        with pytest.raises(ConfigError, match="source-linked|not the sampled original artifact"):
            publish_sae_selection(res2, directory=tmp_path / "out2", ledger=led, records_by_trace=cap.recs,
                                  verifications_by_trace={s.trace_id: unlinked})
    led.close_ledger()


def test_c_termination_after_protection_before_membership_then_recovery(cap, tmp_path):
    train, layers, vers, items, by, kw = _frame(cap)
    res = build_reservoir(list(items.values()), capacity=6, salt="crash", **kw)
    sampled = sorted({e.trace_id for e in res.entries})
    paths = {}
    for name, data in (("res", res.to_dict()), ("vers", {k: v.to_dict() for k, v in vers.items()}),
                       ("recs", {k: v.to_dict() for k, v in cap.recs.items()})):
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(data, default=str), encoding="utf-8")
    _child("core", tmp_path / "led", tmp_path / "out", paths["res"], paths["vers"], "after_protection", paths["recs"])
    led = ObligationLedger(tmp_path / "led")
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").glob("*.json"))     # no membership
    for t in sampled:                                                         # protection of the CORRECT artifacts
        rec = cap.recs[t]
        [o] = led.active_for(rec.capture_manifest_id)
        want = PositionSet.of(e.position + rec.prompt_token_count for e in res.entries if e.trace_id == t)
        assert o.purpose == "sae_reservoir" and {x.layer: x.positions for x in o.scope} == {L: want for L in layers}
    for t in set(cap.recs) - set(sampled):
        assert led.active_for(cap.recs[t].capture_manifest_id) == []
    path, obls = publish_sae_selection(res, directory=tmp_path / "out", ledger=led, records_by_trace=cap.recs,
                                       verifications_by_trace=vers)          # resume completes the publication
    assert path.exists() and len(obls) == len(sampled)
    assert publish_sae_selection(res, directory=tmp_path / "out", ledger=led, records_by_trace=cap.recs,
                                 verifications_by_trace=vers)[0] == path     # repeated: validated, idempotent
    assert sum(len(led.active_for(cap.recs[t].capture_manifest_id)) for t in sampled) == len(sampled)
    led.close_ledger()
