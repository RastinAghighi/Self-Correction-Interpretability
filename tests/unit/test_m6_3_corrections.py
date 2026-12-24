"""M6.3: regression tests for the independent M6.2 review corrections C1-C3 (offline; scripted generator and judge,
tiny tokenizer, synthetic availability stand-ins where marked, real ObligationLedger / ReviewLog /
AnnotationHistoryStore / RoundController). The integrated scenarios with real capture, M5 storage and child-process
interruption are in ``tests/end_to_end/test_m6_3_integrated.py``.

* C1 (D-284): independent unresolved-review protection and mandatory adjudication verification at publication;
* C2 (D-285): interrupted collection execution restrictions and authoritative population denominators;
* C3 (D-286): verified SAE token-reservoir eligibility and exact activation artifact protection."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

from selfcorr.activations.store.retention_plan import ObligationLedger
from selfcorr.annotation.judges import ScriptedJudgeBackend
from selfcorr.annotation.pipeline import AnnotationContext
from selfcorr.annotation.revised import AnnotationHistoryStore, AnnotationItem, annotate_accepted
from selfcorr.contracts.positions import PositionSet
from selfcorr.contracts.research import UnresolvedReviewRecord
from selfcorr.errors import ConfigError
from selfcorr.generation.natural import generation_attempt_id, run_collection
from selfcorr.research.reservoir import build_complete_trace_core, build_reservoir, frame_item, publish_sae_selection
from selfcorr.research.rounds import RoundController
from selfcorr.research.unresolved import (ReviewLog, _rid, open_review, reconcile_review_protection,
                                          resolve_review, review_reference)
from selfcorr.testing.annotation_fixtures import MOCK_CORRECT, judge_json, run_config
from tests.unit.test_m6_2_corrections import tok, world  # noqa: F401  (shared module fixtures)

if find_spec("numpy"):  # reached through the dedup engine: tests that use these ask for needs_numpy
    from selfcorr.testing import m6_fixtures as mf

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)


def _stand_in(s, start=None):
    """A SYNTHETIC availability stand-in with an artifact identity of its own trace (distinct capture per trace)."""
    P = len(s.prompt_token_ids)
    av = mf.Availability(s.trace_id, {L: PositionSet.span(P if start is None else start,
                                                          P + s.processed_generated_tokens) for L in (0, 2)})
    av.capture_manifest_id = "cap_" + s.trace_id[7:31]
    av.storage_record_id = "astor_" + s.trace_id[7:31]
    return av


def _rec(s):
    return _stand_in(s).storage_record(s)


def _ns(x, **kw):
    return SimpleNamespace(**{**vars(x), **kw})


# ============================================================================================ C1 review protection


def _two_versions(world, tmp_path, s):
    """Two automated annotation versions of one trace (two requests) in a fresh history."""
    h = AnnotationHistoryStore(tmp_path / "h")
    it = [AnnotationItem(s, AnnotationContext(s.problem_text, MOCK_CORRECT))]
    kw = dict(provenance=mf.PROV, adapter=mf.adapter_for(world.tok))
    annotate_accepted(h, it, config=run_config(), backend=ScriptedJudgeBackend({s.trace_id: judge_json()}), **kw)
    annotate_accepted(h, it, config=run_config(max_attempts=2),
                      backend=ScriptedJudgeBackend({s.trace_id: judge_json()}), **kw)
    vs = sorted(v.annotation_version_id for v in h.versions_for(s.trace_id))
    assert len(vs) == 2
    return h, vs


def _excl(r, led, at=T0, note="owner-note:1"):
    return resolve_review(r, "excluded", reviewer="P01", disposition="excluded", provenance=mf.PROV, ledger=led,
                          resolution_evidence=[note], at=at)


def _uc(led, rec):
    return sorted(o.obligation_id for o in led.active_for(rec.capture_manifest_id) if o.purpose == "unresolved_candidate")


def test_c1_reviews_of_two_versions_are_independently_protected_and_survive_reopen(world, tmp_path):
    s = world.subs[0]
    rec = _rec(s)
    h, (va, vb) = _two_versions(world, tmp_path, s)
    led, log = ObligationLedger(tmp_path / "led"), ReviewLog(tmp_path / "rev")
    ra = open_review(s.trace_id, "judge_unresolved", provenance=mf.PROV, evidence_refs=[va], annotation_version_id=va,
                     ledger=led, storage_record=rec, at=T0)
    rb = open_review(s.trace_id, "judge_unresolved", provenance=mf.PROV, evidence_refs=[vb], annotation_version_id=vb,
                     ledger=led, storage_record=rec, at=T0)
    log.put(ra, ledger=led)
    log.put(rb, ledger=led)
    assert ra.review_id != rb.review_id and ra.retention_obligation_id != rb.retention_obligation_id
    assert (ra.lifecycle_id, rb.lifecycle_id) == (ra.review_id, rb.review_id)
    assert _uc(led, rec) == sorted([ra.retention_obligation_id, rb.retention_obligation_id])
    ex = _excl(ra, led)
    assert log.resolve(ex, ledger=led) == [ra.retention_obligation_id]        # only the first review's protection
    assert [r.review_id for r in log.open_reviews()] == [rb.review_id]
    assert _uc(led, rec) == [rb.retention_obligation_id]
    # the second review's protection covers every stored coordinate of the artifact
    [o] = [x for x in led.active_for(rec.capture_manifest_id) if x.obligation_id == rb.retention_obligation_id]
    cover = {x.layer: x.positions for x in o.scope}
    assert all(L.stored.difference(cover[L.layer]).is_empty for L in rec.layers)
    led.close_ledger()
    led, log = ObligationLedger(tmp_path / "led"), ReviewLog(tmp_path / "rev")     # reopen both stores
    assert _uc(led, rec) == [rb.retention_obligation_id]
    assert [r.review_id for r in log.open_reviews()] == [rb.review_id]
    assert log.resolve(ex, ledger=led) == [] and reconcile_review_protection(log, led) == []   # no duplicate effect
    log.put(rb)                                                                     # idempotent re-publication
    assert len(led.history_for(rec.capture_manifest_id)) == 3                       # 2 opens + 1 close
    assert log.resolve(_excl(rb, led), ledger=led) == [rb.retention_obligation_id]
    assert _uc(led, rec) == [] and log.open_reviews() == []
    led.close_ledger()
    h.close()


def test_c1_reopened_review_continues_its_lifecycle_and_closed_protection_is_never_reused(world, tmp_path):
    s = world.subs[1]
    rec = _rec(s)
    led, log = ObligationLedger(tmp_path / "led"), ReviewLog(tmp_path / "rev")
    rv = open_review(s.trace_id, "label_unresolved", provenance=mf.PROV, evidence_refs=["x"], ledger=led,
                     storage_record=rec, at=T0)
    log.put(rv, ledger=led)
    kept = resolve_review(rv, "kept_unresolved", reviewer="P01", disposition="no decision", provenance=mf.PROV,
                          ledger=led, at=T0)
    assert log.resolve(kept, ledger=led) == []
    rv2 = open_review(s.trace_id, "label_unresolved", provenance=mf.PROV, evidence_refs=["x"], ledger=led,
                      storage_record=rec, at=T0 + timedelta(days=1), reopens=kept)
    assert (rv2.lifecycle_id, rv2.retention_obligation_id, rv2.reopens_review_id) == (
        rv.review_id, rv.retention_obligation_id, kept.review_id)                  # later review: still protected
    log.put(rv2, ledger=led)
    twin = open_review(s.trace_id, "label_unresolved", provenance=mf.PROV, evidence_refs=["x"], ledger=led,
                       storage_record=rec, annotation_version_id="annver_" + "7" * 24, reopens=kept)
    with pytest.raises(ConfigError, match="already reopened"):
        log.put(twin)                                                              # one continuation per kept review
    assert log.resolve(_excl(rv2, led), ledger=led) == [rv.retention_obligation_id]
    assert _uc(led, rec) == []
    # an open review naming the CLOSED protection is refused at publication; a NEW review gets its own protection
    forged = rv.model_copy(update={"annotation_version_id": "annver_" + "8" * 24})
    forged = forged.model_copy(update={"review_id": _rid(s.trace_id, "label_unresolved", "open", None,
                                                         "annver_" + "8" * 24), })
    forged = forged.model_copy(update={"lifecycle_id": forged.review_id})
    with pytest.raises(ConfigError, match="not this review lifecycle's protection|is closed"):
        log.put(forged, ledger=led)
    fresh = open_review(s.trace_id, "label_unresolved", provenance=mf.PROV, evidence_refs=["y"], ledger=led,
                        storage_record=rec, annotation_version_id="annver_" + "8" * 24, at=T0)
    assert fresh.retention_obligation_id not in (None, rv.retention_obligation_id)
    assert _uc(led, rec) == [fresh.retention_obligation_id]
    with pytest.raises(ConfigError, match="already closed"):                     # the disposed lifecycle stays closed
        open_review(s.trace_id, "label_unresolved", provenance=mf.PROV, evidence_refs=["x"], ledger=led,
                    storage_record=rec, at=T0)
    led.close_ledger()


def _forged_adjudication(open_rec, version_id="annver_" + "9" * 24):
    d = _excl(open_rec, object()).to_dict()
    d.update({"resolution": "adjudicated_version", "resolution_version_id": version_id, "resolution_evidence": []})
    d["review_id"] = _rid(open_rec.trace_id, open_rec.origin, "resolved", open_rec.review_id, version_id, None,
                          open_rec.attempt_id)
    return UnresolvedReviewRecord.from_dict(d)                       # contract-valid, deserialized


def test_c1_adjudicated_publication_requires_authoritative_evidence_on_every_pathway(world, tmp_path):
    s, other = world.subs[0], world.subs[1]
    rec = _rec(s)
    led, log = ObligationLedger(tmp_path / "led"), ReviewLog(tmp_path / "rev")
    rv = open_review(s.trace_id, "judge_unresolved", provenance=mf.PROV, evidence_refs=["x"], ledger=led,
                     storage_record=rec, at=T0)
    log.put(rv, ledger=led)
    before = led.state_digest()
    forged = _forged_adjudication(rv)
    with pytest.raises(ConfigError, match="authoritative annotation history"):
        log.resolve(forged, ledger=led)                                 # deserialized, no history (M6.2: accepted)
    with pytest.raises(ConfigError, match="authoritative annotation history"):
        log.put(forged)                                                 # direct publication, no history
    with pytest.raises(ConfigError, match="no such annotation version"):
        log.resolve(forged, ledger=led, history=world.hist)             # nonexistent evidence
    automated = world.sel.version_for(s.trace_id)
    with pytest.raises(ConfigError, match="not a human adjudication"):
        log.put(_forged_adjudication(rv, automated), history=world.hist)
    with pytest.raises(ConfigError, match="not a human adjudication|adjudicates trace"):
        log.put(_forged_adjudication(rv, world.sel.version_for(other.trace_id)), history=world.hist)
    altered = forged.model_copy(update={"resolution_version_id": "annver_" + "6" * 24})   # identity not re-derived
    with pytest.raises(ConfigError, match="not the identity derived"):
        log.put(altered, history=world.hist)
    assert log.get(forged.review_id) is None and [r.review_id for r in log.open_reviews()] == [rv.review_id]
    assert led.state_digest() == before and _uc(led, rec) == [rv.retention_obligation_id]   # nothing published/closed
    led.close_ledger()


def test_c1_genuine_adjudication_resolves_only_its_review_and_reconciliation_revalidates(world, tmp_path):
    from selfcorr.annotation.revised import record_adjudicated
    from tests.unit.test_m6b_annotation_integration import _human_world
    s, a, b, dis, adj = _human_world(world, world.tok, tmp_path)
    rec = _rec(s)
    h, (va, vb) = _two_versions(world, tmp_path, s)
    v = record_adjudicated(h, adj, s, submissions=[a, b], provenance=mf.PROV)
    other = next(x for x in world.subs if x.trace_id != s.trace_id)
    led, log = ObligationLedger(tmp_path / "led"), ReviewLog(tmp_path / "rev")
    ra, rb = (open_review(s.trace_id, "judge_unresolved", provenance=mf.PROV, evidence_refs=[x],
                          annotation_version_id=x, ledger=led, storage_record=rec, at=T0) for x in (va, vb))
    ro = open_review(other.trace_id, "judge_unresolved", provenance=mf.PROV, evidence_refs=["z"], ledger=led,
                     storage_record=_rec(other), at=T0)
    for r in (ra, rb, ro):
        log.put(r, ledger=led)
    with pytest.raises(ConfigError, match="adjudicates trace"):          # a valid adjudication of ANOTHER trace
        resolve_review(ro, "adjudicated_version", resolution_version_id=v.annotation_version_id, history=h,
                       reviewer="P03", disposition="x", provenance=mf.PROV, ledger=led, at=T0)
    done = resolve_review(rb, "adjudicated_version", resolution_version_id=v.annotation_version_id, history=h,
                          reviewer="P03", disposition="adjudicated version selected", provenance=mf.PROV,
                          ledger=led, at=T0)
    assert log.resolve(done, ledger=led, history=h) == [rb.retention_obligation_id]
    assert _uc(led, rec) == [ra.retention_obligation_id]                # the other review keeps its protection
    # a resolution file planted directly in the log (bypassing put) naming ANOTHER review's protection
    planted = _excl(ra, led).model_copy(update={"retention_obligation_id": ro.retention_obligation_id})
    (tmp_path / "rev" / f"{planted.review_id}.json").write_text(json.dumps(planted.to_dict()), encoding="utf-8")
    with pytest.raises(ConfigError, match="rewrites the original review evidence|not the protection"):
        reconcile_review_protection(log, led, history=h)
    assert _uc(led, rec) == [ra.retention_obligation_id] and ro.retention_obligation_id in [
        o.obligation_id for o in led.active_for(_rec(other).capture_manifest_id)]
    led.close_ledger()
    h.close()


def test_c1_review_reference_is_the_lifecycle():
    assert review_reference("urev_" + "1" * 24) == "review:urev_" + "1" * 24
    with pytest.raises(ConfigError):
        review_reference("")


# ============================================================================================ C2 controller


def _ctl(w, root, bound=10_000, **kw):
    return RoundController(root / "rounds", **{**dict(protocol_id="m62c", bound_bytes=bound,
                                                      per_trace_estimate_bytes=100, provenance=mf.PROV,
                                                      tasks=[("P3", 64)]), **kw})


def _run(w, ctl, **kw):
    return ctl.run_round(w.store, w.env, w.train, batch=kw.pop("batch", 2), bytes_for=w.bytes_for,
                         eligibility_for=kw.pop("eligibility_for", w.eligibility_for), decided_at=T0, **kw)


class _Interrupt(Exception):
    pass


def _interrupt_at(stage):
    def f(st):
        if st == stage:
            raise _Interrupt(st)
    return f


@pytest.mark.parametrize("condition", ["owner_pause", "integrity_failure", "budget_zero", "storage_insufficient"])
def test_c2_interrupted_admission_never_executes_under_a_current_restriction(tmp_path, tok, condition):
    w = mf.controller_world(tmp_path, tok)
    with pytest.raises(_Interrupt):                         # ordinary exception right after the intent
        _run(w, _ctl(w, tmp_path), fault=_interrupt_at("after_intent"))
    assert len(w.ex.calls) == 0
    intent_path = tmp_path / "rounds" / "intent-000000.json"
    intent = json.loads(intent_path.read_text("utf-8"))
    kw = {"owner_pause": dict(owner_pause="hold"), "integrity_failure": dict(integrity_failure="checksum mismatch"),
          "budget_zero": dict(budget_remaining=0), "storage_insufficient": {}}[condition]
    ctl = _ctl(w, tmp_path, bound=150 if condition == "storage_insufficient" else 10_000)
    r = _run(w, ctl, **kw)
    assert len(w.ex.calls) == 0                             # zero previously unexecuted forwards
    assert r.decision == "pause" and r.round_kind == "admission" and r.admitted == 2
    assert r.stop_reason == {"owner_pause": "owner_pause", "integrity_failure": "integrity_failure",
                             "budget_zero": "budget_exhausted",
                             "storage_insufficient": "storage_reservation_exhausted"}[condition]
    assert r.outstanding.get("unexecuted_admission", r.outstanding.get("unrecovered_admission")) == 2
    assert json.loads(intent_path.read_text("utf-8")) == intent               # durable intent preserved
    assert r.reservations["committed"] == {"storage_bytes": 0} and not list((tmp_path / "rounds").glob("commit-*"))
    assert _run(w, ctl, **kw).round_id == r.round_id and len(w.ex.calls) == 0  # repeated: stable, no execution
    ok = _run(w, _ctl(w, tmp_path))                                           # later permitted resume
    want = {generation_attempt_id(x, 1) for x in intent["assignment_ids"]}
    assert set(w.ex.calls[:2]) == want                                        # the same admission, exactly once
    assert len(w.ex.calls) == 2 + ok.admitted and not set(ok.assignment_ids) & set(intent["assignment_ids"])
    assert len(set(w.ex.calls)) == len(w.ex.calls)                            # no generation twice
    rec_round = [r for r in _ctl(w, tmp_path).rounds() if r.population.get("recovered_assignments")]
    assert rec_round and rec_round[-1].round_kind == "reconciliation" and \
        rec_round[-1].population["recovered_assignments"] == sorted(intent["assignment_ids"])
    assert all(w.store.read_marker(a.protocol_id, a.canonical_question_id) for a in w.train
               if a.assignment_id in intent["assignment_ids"])
    assert len(list((tmp_path / "rounds").glob("commit-*"))) == 2 + ok.admitted   # one commitment per assignment


def test_c2_after_collection_interruption_reconciles_produced_work_under_owner_pause(tmp_path, tok):
    w = mf.controller_world(tmp_path, tok)
    with pytest.raises(_Interrupt):
        _run(w, _ctl(w, tmp_path), fault=_interrupt_at("after_collection"))
    assert len(w.ex.calls) == 2 and not list((tmp_path / "rounds").glob("commit-*"))
    r = _run(w, _ctl(w, tmp_path), owner_pause="hold")
    assert len(w.ex.calls) == 2                                              # nothing generated
    assert r.stop_reason == "owner_pause" and r.reservations["committed"] == {"storage_bytes": 200}
    assert len(list((tmp_path / "rounds").glob("commit-*"))) == 2            # produced evidence preserved
    assert r.population["recovered_assignments"] == sorted(r.assignment_ids)
    assert r.outstanding.get("unexecuted_admission", 0) == 0
    nxt = _run(w, _ctl(w, tmp_path))
    assert len(w.ex.calls) == 2 + nxt.admitted and not set(nxt.assignment_ids) & set(r.assignment_ids)


def test_c2_denominators_come_from_collection_history_not_eligibility(tmp_path, tok):
    w = mf.controller_world(tmp_path, tok, pending=())
    r = _run(w, _ctl(w, tmp_path), eligibility_for=lambda cum: [])          # eligibility deliberately missing
    p = r.population
    assert (p["cumulative_assignments"], p["cumulative_accepted"], p["accepted_traces"]) == (2, 2, 2)
    assert (p["generation_attempts"], p["eligibility_records"], p["accepted_awaiting_eligibility"]) == (2, 0, 2)
    assert p["generation_outcomes"]["accepted"] == 2 and r.outstanding["missing_eligibility"] == 2
    assert p["eligible_primary"] == 0 and p["traces_with_eligible_positions"] == 0   # absence is not a negative
    # an unrelated assignment of the same authority (collected outside the controller) never enters the population
    stray = next(a for a in w.asg if a.research_role != "training")
    run_collection(w.store, w.env, [stray])
    assert w.store.read_marker(stray.protocol_id, stray.canonical_question_id)
    again = [_run(mf.controller_world(tmp_path, tok), _ctl(w, tmp_path), owner_pause="hold",
                  eligibility_for=lambda cum: []) for _ in range(2)]        # fresh sessions, no new admission
    assert again[0].round_id == again[1].round_id                           # identical decision not re-recorded
    pop = {k: v for k, v in again[0].population.items() if k not in ("resumed",)}
    assert pop == {k: v for k, v in again[1].population.items() if k not in ("resumed",)}
    assert {k: pop[k] for k in ("accepted_traces", "generation_attempts", "cumulative_assignments")} == {
        "accepted_traces": 2, "generation_attempts": 2, "cumulative_assignments": 2}   # stable denominators
    w.held.add(w.train[2].assignment_id)                                    # a later admission pending annotation
    w2 = mf.controller_world(tmp_path, tok, pending=w.held)                  # fresh session, same durable stores
    r2 = _run(w2, _ctl(w2, tmp_path))
    p2 = r2.population
    assert (p2["cumulative_assignments"], p2["accepted_traces"], p2["generation_attempts"]) == (4, 4, 4)
    assert (p2["eligibility_records"], p2["pending_annotation"], p2["accepted_awaiting_eligibility"]) == (4, 1, 0)
    assert p2["unique_canonical_questions"] == 4
    assert [x.population["accepted_traces"] for x in _ctl(w2, tmp_path).rounds()] == [2, 2, 4][:len(
        _ctl(w2, tmp_path).rounds())] or _ctl(w2, tmp_path).rounds()[-1].population["accepted_traces"] == 4


def test_c2_technical_retry_is_another_attempt_not_another_accepted_trace(tmp_path, tok):
    probe = mf.controller_world(tmp_path / "probe", tok)
    first = probe.train[0].assignment_id
    w = mf.controller_world(tmp_path / "w", tok, failures={generation_attempt_id(first, 1): "out_of_memory"},
                            retry_limit=2)                              # the existing technical-retry fixture policy
    assert w.train[0].assignment_id == first
    r = _run(w, _ctl(w, tmp_path / "w"))
    p = r.population
    # attempt 1 of the first assignment failed technically and the protocol's existing policy retried it: one more
    # attempt, never one more accepted trace
    assert (p["generation_attempts"], p["accepted_traces"], p["cumulative_assignments"]) == (3, 2, 2)
    assert w.store.read_marker(w.train[0].protocol_id, w.train[0].canonical_question_id)["attempt_id"] == \
        generation_attempt_id(first, 2)
    assert len(w.ex.calls) == 3
    r2 = _run(w, _ctl(w, tmp_path / "w"), owner_pause="hold")            # reread by a fresh controller session
    p2 = r2.population
    assert (p2["generation_attempts"], p2["accepted_traces"], p2["cumulative_assignments"]) == (3, 2, 2)
    assert p2["generation_outcomes"] == {"accepted": 2, "deferred": 0, "failed": 0, "not_started": 0,
                                         "unresolved": 0}
    r3 = _run(w, _ctl(w, tmp_path / "w"), owner_pause="hold")            # repeated: never double-counted
    assert (r3.round_id, r3.population["generation_attempts"]) == (r2.round_id, 3)


# ============================================================================================ C3 reservoir


@pytest.fixture()
def sae(tmp_path, tok):
    """Scripted (naturally terminated) training traces with synthetic checkpoints and stand-in storage records over
    ALL prompt and processed positions in layers 0 and 2 (test namespace)."""
    import selfcorr.testing.generation_fixtures as gf
    from selfcorr.annotation.revised import accepted_subject
    root = tmp_path / "w"
    pool = gf.fixture_pool(root / "pool")
    auth, env, ex, store, asg = mf.scripted_collection(root / "auth", pool, tok)
    train = [a for a in asg if a.research_role == "training"]
    run_collection(store, env, train)
    subs = [accepted_subject(store, a, pool, render=env.render) for a in train]
    vers, recs, items = {}, {}, []
    for s, a in zip(subs, train):
        av = _stand_in(s, start=0)
        vers[s.trace_id], recs[s.trace_id] = av.verification(s), av.storage_record(s)
        items.append(frame_item(s, vers[s.trace_id], [0, 2], assignment=a))
    kw = dict(layers=[0, 2], provenance=mf.PROV, lifecycle_exposure=mf.fixture_exposure(root / "pool"))
    return SimpleNamespace(root=root, env=env, subs=subs, vers=vers, recs=recs, items=items, kw=kw,
                           d=lambda frame="available_positions": mf.frame_definition(
                               root / "pool", env.protocol.protocol_id, [0, 2], frame=frame))


def test_c3_unverified_items_never_contribute_positions_or_denominators(sae):
    assert len(sae.items) == 4
    verified = sae.items[:2]
    hist = [frame_item(s, sae.recs[s.trace_id], [0, 2]) for s in sae.subs[2:4]]   # historical storage, no checkpoint
    hist = [replace(h, round_kind=sae.items[2 + i].round_kind) for i, h in enumerate(hist)]
    assert all(not h.verified and h.available.is_empty for h in hist)
    bad = replace(sae.items[2], verified=False)                                    # contradictory: positions kept
    assert bad.available.count >= 3
    for variant in ("token_uniform_bottom_k", "trace_balanced_es"):
        with pytest.raises(ConfigError, match="unverified frame item offers"):
            build_reservoir([bad], capacity=2, salt="c3", variant=variant, definition=sae.d(), **sae.kw)
    mixed = build_reservoir(verified + hist + hist, capacity=1000, salt="c3", definition=sae.d(), **sae.kw)
    only = build_reservoir(verified, capacity=1000, salt="c3", definition=sae.d(), **sae.kw)
    c = mixed.population_policy.params["frame_counts"]
    assert c["unverified_availability"] == 2 and c["duplicate_offers"] == 2      # duplicate unverified offers once
    assert [e.model_dump() for e in mixed.entries] == [e.model_dump() for e in only.entries]
    n = sum(i.available.count for i in verified)
    assert c["available_positions"] == n and len(mixed.entries) == n
    small = build_reservoir(verified + hist, capacity=4, salt="c3", definition=sae.d(), **sae.kw)
    assert small.inclusion_probability == pytest.approx(4 / n)                     # verified denominator only
    assert {e.trace_id for e in small.entries} <= {i.trace_id for i in verified}
    tb = build_reservoir(verified + hist, capacity=4, salt="c3", variant="trace_balanced_es", definition=sae.d(),
                         **sae.kw)
    assert {e.trace_id for e in tb.entries} <= {i.trace_id for i in verified} and tb.inclusion_probability is None
    assert sorted(m.trace_id for m in small.members) == sorted({e.trace_id for e in small.entries})
    noid = replace(sae.items[0], evidence_id=None)
    with pytest.raises(ConfigError, match="names its checkpoint"):
        build_reservoir([noid], capacity=2, salt="c3", definition=sae.d(), **sae.kw)
    outside = replace(sae.items[0], available=PositionSet.span(0, sae.items[0].processed + 2))
    with pytest.raises(ConfigError, match="outside the processed"):
        build_reservoir([outside], capacity=2, salt="c3", definition=sae.d(), **sae.kw)


def _publish(sae, res, tmp, **kw):
    return publish_sae_selection(res, directory=tmp / "out", ledger=kw.pop("ledger"),
                                 records_by_trace=kw.pop("records", sae.recs),
                                 verifications_by_trace=kw.pop("vers", sae.vers), **kw)


def test_c3_publication_binds_each_sampled_trace_to_its_own_artifact(sae, tmp_path):
    res = build_reservoir(sae.items[:2], capacity=6, salt="pub", definition=sae.d(), **sae.kw)
    a, b = sorted({e.trace_id for e in res.entries})[:2] if len({e.trace_id for e in res.entries}) > 1 else (
        res.entries[0].trace_id, next(i.trace_id for i in sae.items if i.trace_id != res.entries[0].trace_id))
    led = ObligationLedger(tmp_path / "led")
    swapped = {**sae.recs, a: sae.recs[b]}
    cases = [(dict(records=swapped), "belongs to another trace"),
             (dict(records={**sae.recs, a: _ns(sae.recs[a], storage_record_id="astor_" + "e" * 24)}),
              "not the sampled original artifact"),
             (dict(records={**sae.recs, a: _ns(sae.recs[a], capture_manifest_id="cap_" + "e" * 24)}),
              "not the sampled original artifact"),                         # another capture of the same trace
             (dict(records={**sae.recs, a: _ns(sae.recs[a], prompt_token_count=1 + sae.recs[a].prompt_token_count)}),
              "prompt-coordinate offset"),
             (dict(vers={**sae.vers, a: sae.vers[b]}), "belongs to another trace"),
             (dict(vers={k: v for k, v in sae.vers.items() if k != a}), "both required")]
    for kw, msg in cases:
        before = led.state_digest()
        with pytest.raises(ConfigError, match=msg):
            _publish(sae, res, tmp_path, ledger=led, **kw)
        assert led.state_digest() == before                                  # nothing opened on refusal
        assert not (tmp_path / "out").exists() or not list((tmp_path / "out").glob("*.json"))   # no membership
    # another logical content of the same capture (incompatible evidence) and a missing layer / coordinate
    other_content = sae.vers[a].model_copy(update={"logical_content_sha256": "7" * 64})
    with pytest.raises(ConfigError, match="another storage record or logical content"):
        _publish(sae, res, tmp_path, ledger=led, vers={**sae.vers, a: other_content})
    rec_a = sae.recs[a]
    one_layer = _ns(rec_a, layers=[x for x in rec_a.layers if x.layer == 0])
    with pytest.raises(ConfigError, match="layer 2 is not stored"):
        _publish(sae, res, tmp_path, ledger=led, records={**sae.recs, a: one_layer})
    pos = max(e.position for e in res.entries if e.trace_id == a) + rec_a.prompt_token_count
    holed = _ns(rec_a, layers=[_ns(x, stored=x.stored.difference(PositionSet.of([pos]))) for x in rec_a.layers])
    with pytest.raises(ConfigError, match="not stored and verified"):
        _publish(sae, res, tmp_path, ledger=led, records={**sae.recs, a: holed})
    assert led.active_for(rec_a.capture_manifest_id) == []
    path, obls = _publish(sae, res, tmp_path, ledger=led)                    # the correct evidence
    by = {o.capture_manifest_id: o for o in obls}
    for t in {e.trace_id for e in res.entries}:
        o = by[sae.recs[t].capture_manifest_id]
        want = PositionSet.of(e.position + sae.recs[t].prompt_token_count for e in res.entries if e.trace_id == t)
        assert o.purpose == "sae_reservoir" and {x.layer: x.positions for x in o.scope} == {0: want, 2: want}
        assert o.logical_content_sha256 == sae.recs[t].logical_content_sha256
    assert _publish(sae, res, tmp_path, ledger=led)[0] == path               # validated idempotent publication
    led.close_ledger()


def test_c3_closed_protection_blocks_publication_and_core_overlaps_independently(sae, tmp_path):
    res = build_reservoir(sae.items, capacity=8, salt="ov", definition=sae.d(), **sae.kw)
    core = build_complete_trace_core(sae.items, capacity=2, salt="ov", definition=sae.d("complete_trace_core"),
                                     **sae.kw)
    led = ObligationLedger(tmp_path / "led")
    p_core, o_core = publish_sae_selection(core, directory=tmp_path / "c", ledger=led, verifications_by_trace=sae.vers)
    p_res, o_res = _publish(sae, res, tmp_path, ledger=led)
    overlap = {m.trace_id for m in core.members} & {e.trace_id for e in res.entries}
    for t in overlap:                                                       # physical overlap, independent protection
        purposes = sorted(o.purpose for o in led.active_for(sae.recs[t].capture_manifest_id))
        assert purposes == ["research_core", "sae_reservoir"]
    led.close(o_res[0].obligation_id, reason="test: closed by owner", evidence="t")
    with pytest.raises(ConfigError, match="is closed"):                     # an opening event is not protection
        _publish(sae, res, tmp_path / "again", ledger=led)
    assert not (tmp_path / "again").exists()
    assert len(led.active_for(o_core[0].capture_manifest_id)) >= 1           # unrelated obligations untouched
    led.close_ledger()
