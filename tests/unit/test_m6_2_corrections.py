"""M6.2: regression tests for the second independent-review findings R1-R10 (offline; scripted generator, scripted
judge, tiny tokenizer, synthetic availability stand-ins where marked). Each test names the finding it closes; the
integration tests A-F with real capture, storage, ledger and history are in
``tests/end_to_end/test_m6_2_integrated.py``."""

from __future__ import annotations

from datetime import datetime, timezone
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

from selfcorr.annotation.causal_boundaries import causal_boundary_anchor_set
from selfcorr.annotation.judges import BackendReply, ScriptedJudgeBackend
from selfcorr.annotation.labels import load_label_config
from selfcorr.annotation.pipeline import AnnotationContext
from selfcorr.annotation.revised import (AnnotationHistoryStore, AnnotationItem, accepted_subject, annotate_accepted,
                                         annotation_request_state, request_states, select_authoritative,
                                         selected_binding)
from selfcorr.contracts.positions import PositionSet
from selfcorr.errors import ConfigError, SafetyGateError
from selfcorr.generation.models import tiny_tokenizer
from selfcorr.generation.natural import run_collection
from selfcorr.research.eligibility import task_eligibility
from selfcorr.research.rounds import RoundController, measure_adequacy
from selfcorr.testing.annotation_fixtures import MOCK_CORRECT, judge_json, run_config

if find_spec("numpy"):  # reached through the dedup engine: tests that use these ask for needs_numpy
    import selfcorr.testing.generation_fixtures as gf
    from selfcorr.testing import m6_fixtures as mf

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
LAYERS = [0, 2]
CFG = {"derivation_version": "probe-label-derivation-v2", "anchors": {"kind": "segment_end"},
       "tasks": [{"task": "P1", "horizons_tokens": [64]}, {"task": "P2"},
                 {"task": "P3", "horizons_tokens": [64], "include_suspicion": False},
                 {"task": "P4", "horizons_tokens": [64]}, {"task": "P5", "horizons_tokens": [64]}],
       "include_incomplete_traces": True}


@pytest.fixture(scope="module")
def tok(needs_models):
    return tiny_tokenizer()


@pytest.fixture(scope="module")
def world(tmp_path_factory, tok):
    root = tmp_path_factory.mktemp("m62")
    pool = gf.fixture_pool(root / "pool")
    auth, env, ex, store, asg = mf.scripted_collection(root / "auth", pool, tok)
    assert run_collection(store, env, asg).accepted == len(asg)
    subs = [accepted_subject(store, a, pool, render=env.render) for a in asg]
    evs, rels = mf.correction_events()
    h = AnnotationHistoryStore(root / "h")
    annotate_accepted(h, [AnnotationItem(s, AnnotationContext(s.problem_text, MOCK_CORRECT)) for s in subs],
                      config=run_config(), provenance=mf.PROV, adapter=mf.adapter_for(tok),
                      backend=ScriptedJudgeBackend({s.trace_id: judge_json(evs, rels) if mf.TEXT_CORRECTION in
                                                    s.generated_text else judge_json() for s in subs}))
    sel = select_authoritative(h, [s.trace_id for s in subs], acceptance=mf.FIXTURE_ACCEPTANCE, release_label="r",
                               provenance=mf.PROV)
    anchors = {s.trace_id: causal_boundary_anchor_set(s, trace_sha256=s.revised_subject.trace_sha256,
                                                      adapter=mf.adapter_for(tok)) for s in subs}
    yield SimpleNamespace(root=root, pool=pool, env=env, store=store, asg=asg, subs=subs, hist=h, sel=sel,
                          anchors=anchors, tok=tok)
    h.close()


def _av(s, layers=LAYERS):
    P = len(s.prompt_token_ids)
    return mf.Availability(s.trace_id, {L: PositionSet.span(P, P + s.processed_generated_tokens) for L in layers})


def _corr(world):
    return next(s for s in world.subs if mf.TEXT_CORRECTION in s.generated_text
                and s.revised_subject.research_role == "training")


def _el(world, s, *, av=None, ver="default", rec="default", **kw):
    av = av or _av(s)
    if rec == "default":
        rec = av.storage_record(s)
    if ver == "default":
        ver = av.verification(s)
    kw.setdefault("required_layers", LAYERS)
    binding = kw.pop("binding", None)
    if binding is None and not kw.get("pending") and "annotation_state" not in kw:
        binding = selected_binding(world.hist, world.sel, s.trace_id)
    return task_eligibility(subject=s, anchor_set=world.anchors[s.trace_id], label_config=load_label_config(CFG),
                            provenance=mf.PROV, storage_record=rec, verification=ver, **(binding or {}), **kw)


# ============================================================================================ R1 verified availability


def test_r1_historical_storage_record_alone_is_never_primary_or_adequate(world):
    s = _corr(world)
    e = _el(world, s, ver=None)
    assert e.scope == "activation_unverified" and e.availability_basis == "historical_storage_record"
    assert e.verification_id is None and e.verified_at is None
    assert all(c.positive.is_empty and c.negative.is_empty for c in e.cells)
    (c,) = measure_adequacy([e], [("P3", 64)], thresholds={"P3@64": {"available_positions": 1}})
    assert c.met is False and c.primary_traces == 0 and c.available_positions == 0
    # semantic labels are preserved, each marked unverified (not unavailable, not verified)
    ev = [x for c in e.cells for x in c.evidence]
    assert ev and {x.availability for x in ev} == {"unverified"} and not any(x.available for x in ev)
    assert any(x.semantic_state == "positive" for x in ev)


def test_r1_current_verification_is_primary_and_recorded_point_in_time(world):
    s = _corr(world)
    e = _el(world, s)
    assert e.scope == "primary" and e.availability_basis == "synthetic_fixture" and e.verified_at == T0
    assert {x.availability for c in e.cells for x in c.evidence} == {"verified"}
    later = _el(world, s, ver=_av(s).verification(s, verified_at=datetime(2026, 12, 2, tzinfo=timezone.utc)))
    assert later.eligibility_id != e.eligibility_id                  # the checkpoint is an identity input


@pytest.mark.parametrize("field,value,msg", [
    ("trace_id", "rtrace_" + "9" * 24, "another trace"),
    ("storage_record_id", "astor_" + "9" * 24, "another storage artifact"),
    ("logical_content_sha256", "9" * 64, "different logical content"),
    ("capture_manifest_id", "cap_" + "9" * 24, "capture_manifest_id")])
def test_r1_verification_of_another_artifact_is_refused(world, field, value, msg):
    s = world.subs[0]
    av = _av(s)
    rec = av.storage_record(s)
    other = _av(s)
    setattr(other, field, value)
    with pytest.raises(ConfigError, match=msg):
        _el(world, s, av=av, rec=rec, ver=other.verification(s))


def test_r1_missing_layer_or_coordinate_in_the_verification_is_not_primary(world):
    s = _corr(world)
    av = _av(s)
    e = _el(world, s, av=av, ver=av.verification(s, layers={0: av.stored[0]}))
    assert e.scope == "auxiliary_partial" and "not covered by the verification" in e.reason
    P = len(s.prompt_token_ids)
    first = world.anchors[s.trace_id].anchors.positions()[0]
    holes = {0: av.stored[0], 2: av.stored[2].difference(PositionSet.of([P + first]))}
    e2 = _el(world, s, av=av, ver=av.verification(s, layers=holes))
    assert e2.scope == "auxiliary_partial"
    assert all(first in c.activation_unavailable for c in e2.cells)


def test_r1_subset_must_be_source_linked_and_compared(world):
    s = world.subs[0]
    av = _av(s)
    rec = av.storage_record(s)
    ok = av.verification(s, representation="verified_subset", source_record_id=rec.storage_record_id)
    assert _el(world, s, av=av, rec=rec, ver=ok).scope == "primary"          # compatible (synthetic) subset
    bad = av.verification(s, representation="verified_subset", source_record_id="astor_" + "7" * 24)
    with pytest.raises(ConfigError, match="source-linked evidence"):
        _el(world, s, av=av, rec=rec, ver=bad)


def test_r1_non_checkpoint_objects_and_out_of_namespace_fixtures_are_refused(world):
    s = world.subs[0]
    av = _av(s)
    with pytest.raises(ConfigError, match="CopyVerificationRecord"):
        _el(world, s, av=av, ver=av)                                         # a duck-typed stand-in
    with pytest.raises(ConfigError, match="applied through the storage record"):
        _el(world, s, av=av, rec=None)
    sci = mf.PROV.model_copy(update={"namespace": "scientific", "synthetic": False})
    with pytest.raises(SafetyGateError, match="synthetic records in the test namespace"):   # readiness first
        task_eligibility(subject=s, anchor_set=world.anchors[s.trace_id], label_config=load_label_config(CFG),
                         provenance=sci, storage_record=av.storage_record(s), verification=av.verification(s),
                         required_layers=LAYERS, **selected_binding(world.hist, world.sel, s.trace_id))
    from selfcorr.research.eligibility import _check_storage_identity
    with pytest.raises(ConfigError, match="synthetic fixture availability is refused"):     # and the check itself
        _check_storage_identity(s, av.storage_record(s), av.verification(s), sci)


def test_r1_partial_capture_with_complete_storage_and_vice_versa(world):
    s = _corr(world)
    av = _av(s)
    e = _el(world, s, av=av, rec=av.storage_record(s, capture_status="incomplete"))
    assert e.scope == "auxiliary_partial" and "capture incomplete" in e.reason
    P = len(s.prompt_token_ids)
    short = {L: PositionSet.span(P, P + s.processed_generated_tokens - 1) for L in LAYERS}
    part = mf.Availability(s.trace_id, short)                        # storage holds less than was captured
    e2 = _el(world, s, av=part, rec=part.storage_record(s, captured=av.stored))
    assert e2.scope == "auxiliary_partial"


def test_r1_unverified_evidence_never_enters_populations_or_the_frame(world):
    from selfcorr.research.populations import PopulationRefused, natural_population
    from selfcorr.research.reservoir import build_complete_trace_core, build_reservoir, frame_item
    s = _corr(world)
    hist_only = _el(world, s, ver=None)
    rm = mf.role_manifest(world.root / "pool")
    kw = dict(role_manifest_id=rm.manifest_id, dedup_release_id=rm.dedup_release_id, provenance=mf.PROV,
              lifecycle_exposure=mf.fixture_exposure(world.root / "pool"))
    with pytest.raises(PopulationRefused, match="population scopes"):
        natural_population("natural_training", [hist_only], scopes=("primary", "activation_unverified"), **kw)
    pop = natural_population("natural_training", [hist_only], scopes=("primary", "auxiliary_partial"), **kw)
    assert pop.members == []
    a = next(a for a in world.asg if a.assignment_id == s.revised_subject.collection_assignment_id)
    it = frame_item(s, _av(s).storage_record(s), LAYERS, assignment=a)         # a storage record: unverified
    assert it.verified is False and it.available.is_empty
    fd = mf.frame_definition(world.root / "pool", world.env.protocol.protocol_id, LAYERS, frame="available_positions")
    res = build_reservoir([it], capacity=4, salt="s", layers=LAYERS, provenance=mf.PROV, definition=fd,
                          lifecycle_exposure=mf.fixture_exposure(world.root / "pool"))
    assert res.entries == [] and res.population_policy.params["frame_counts"]["unverified_availability"] == 1
    core = build_complete_trace_core([it], capacity=2, salt="s", layers=LAYERS, provenance=mf.PROV, definition=fd,
                                     lifecycle_exposure=mf.fixture_exposure(world.root / "pool"))
    assert core.members == [] and core.exclusions == {"excluded_unverified": [s.trace_id]}


def test_r1_contract_refuses_primary_without_checkpoint(world):
    from selfcorr.contracts.research import TaskEligibilityRecord
    e = _el(world, _corr(world))
    d = e.model_dump(mode="json")
    with pytest.raises(ValueError):
        TaskEligibilityRecord.model_validate({**d, "verification_id": None})
    with pytest.raises(ValueError):
        TaskEligibilityRecord.model_validate({**d, "availability_basis": "historical_storage_record"})


# ============================================================================================ R4 eligibility identity


def test_r4_pending_and_never_requested_have_distinct_identities_in_any_order(world):
    s = world.subs[0]
    p = _el(world, s, pending=True, annotation_evidence=["annreq_" + "1" * 24])
    n = _el(world, s, annotation_state="not_requested")
    assert (p.scope, n.scope) == ("pending_annotation", "not_annotated")
    assert p.eligibility_id != n.eligibility_id
    for order in ([p, n], [n, p]):
        with pytest.raises(ConfigError, match="two eligibility versions"):
            measure_adequacy(order, [("P3", 64)])


def test_r4_every_request_state_and_its_evidence_is_an_identity_input(world):
    s = world.subs[0]
    ids = {_el(world, s, annotation_state=st, annotation_evidence=["annreq_" + "2" * 24]).eligibility_id
           for st in ("failed", "deferred", "abstained", "unresolved")}
    ids.add(_el(world, s, annotation_state="not_requested").eligibility_id)
    a = _el(world, s, pending=True, annotation_evidence=["annreq_" + "1" * 24])
    b = _el(world, s, pending=True, annotation_evidence=["annreq_" + "3" * 24])
    ids |= {a.eligibility_id, b.eligibility_id}
    assert len(ids) == 7
    with pytest.raises(ConfigError, match="unknown annotation state"):
        _el(world, s, annotation_state="selected")


def test_r4_identical_counts_once_altered_or_other_version_fails_closed(world):
    s = _corr(world)
    e = _el(world, s)
    (c1,) = measure_adequacy([e, e], [("P3", 64)])
    (c0,) = measure_adequacy([e], [("P3", 64)])
    assert c1 == c0
    altered = e.model_copy(update={"reason": "edited"})                    # same id, different content
    for order in ([e, altered], [altered, e]):
        with pytest.raises(ConfigError, match="altered evidence"):
            measure_adequacy(order, [("P3", 64)])
    other = _el(world, s, required_layers=[0])
    for order in ([e, other], [other, e]):
        with pytest.raises(ConfigError, match="two eligibility versions"):
            measure_adequacy(order, [("P3", 64)])


class _Pending:
    kind = "scripted"

    def submit(self, request, attempt):
        return BackendReply("pending")


def test_r4_request_state_comes_from_durable_history(world, tmp_path):
    s = world.subs[0]
    h = AnnotationHistoryStore(tmp_path / "h")
    assert annotation_request_state(h, s.trace_id) == ("not_requested", [])
    it = [AnnotationItem(s, AnnotationContext(s.problem_text, MOCK_CORRECT))]
    annotate_accepted(h, it, config=run_config(), backend=_Pending(), provenance=mf.PROV,
                      adapter=mf.adapter_for(world.tok))
    st, ev = annotation_request_state(h, s.trace_id)
    assert st == "pending" and len(ev) == 2                                 # the request and its attempt
    p = _el(world, s, pending=True, annotation_evidence=ev)
    annotate_accepted(h, it, config=run_config(), backend=ScriptedJudgeBackend({s.trace_id: judge_json()}),
                      provenance=mf.PROV, adapter=mf.adapter_for(world.tok))
    sel = select_authoritative(h, [s.trace_id], acceptance=mf.FIXTURE_ACCEPTANCE, release_label="r4",
                               provenance=mf.PROV)
    assert annotation_request_state(h, s.trace_id, sel)[0] == "selected"
    done = _el(world, s, binding=selected_binding(h, sel, s.trace_id))
    assert done.eligibility_id != p.eligibility_id and done.annotation_state == "selected"
    h.close()


# ============================================================================================ R2 / R3 controller


def _ctl(root, **kw):
    base = dict(protocol_id="m62c", bound_bytes=10_000, per_trace_estimate_bytes=100, provenance=mf.PROV,
                tasks=[("P3", 64)])
    return RoundController(root / "rounds", **{**base, **kw})


def _run(w, ctl, *, batch=2, cands=None, **kw):
    return ctl.run_round(w.store, w.env, cands if cands is not None else w.train, batch=batch,
                         bytes_for=kw.pop("bytes_for", w.bytes_for),
                         eligibility_for=kw.pop("eligibility_for", w.eligibility_for), decided_at=T0, **kw)


def _n_rounds(root):
    return len(list((root / "rounds").glob("round-*.json")))


@pytest.fixture()
def cw(tmp_path, tok):
    w = mf.controller_world(tmp_path, tok)
    w.root = tmp_path
    assert len(w.train) == 4
    return w


def test_r2_owner_pause_before_the_first_call_admits_nothing(cw):
    r = _run(cw, _ctl(cw.root), owner_pause="owner hold")
    assert (r.decision, r.stop_reason, r.round_kind, r.admitted) == ("pause", "owner_pause", "reconciliation", 0)
    assert cw.ex.calls == [] and not (cw.root / "rounds" / "intent-000000.json").exists()
    r2 = _run(cw, _ctl(cw.root), owner_pause="owner hold")                 # repeated identical pause
    assert r2 == r and _n_rounds(cw.root) == 1 and cw.ex.calls == []
    r3 = _run(cw, _ctl(cw.root))                                           # resume
    assert r3.round_kind == "admission" and r3.admitted == 2 and len(cw.ex.calls) == 2
    assert r3.previous_round_id == r.round_id


def test_r2_owner_pause_after_a_completed_round(cw):
    ctl = _ctl(cw.root)
    r0 = _run(cw, ctl)
    assert r0.admitted == 2 and len(cw.ex.calls) == 2
    for _ in range(3):
        rp = _run(cw, _ctl(cw.root), owner_pause="hold")
        assert rp.stop_reason == "owner_pause" and rp.admitted == 0
    assert len(cw.ex.calls) == 2 and _n_rounds(cw.root) == 2               # one pause record, not three
    r1 = _run(cw, _ctl(cw.root))
    assert r1.admitted == 2 and len(cw.ex.calls) == 4
    assert not set(r1.assignment_ids) & set(r0.assignment_ids)


@pytest.mark.parametrize("limit", [2, 1])                                   # backlog at / above capacity
def test_r2_annotation_backlog_blocks_new_generation_until_resolved(cw, limit):
    cw.held.update(a.assignment_id for a in cw.train[:2])
    r0 = _run(cw, _ctl(cw.root, annotation_backlog_limit=limit))
    assert r0.admitted == 2 and r0.stop_reason == "annotation_backlog_limit" and len(cw.ex.calls) == 2
    for _ in range(2):                                   # unchanged state: no new decision, no new generation
        rb = _run(cw, _ctl(cw.root, annotation_backlog_limit=limit))
        assert rb.round_id == r0.round_id and rb.stop_reason == "annotation_backlog_limit"
    assert len(cw.ex.calls) == 2 and _n_rounds(cw.root) == 1                # identical pause not re-recorded
    cw.held.clear()                                                         # annotation completed
    r1 = _run(cw, _ctl(cw.root, annotation_backlog_limit=limit))
    assert r1.admitted == 2 and len(cw.ex.calls) == 4


def test_r2_pending_adequacy_resolved_above_threshold_stops_with_zero_generation(cw):
    th = {"P3@64": {"traces_with_positive": 2}}
    cw.held.add(cw.train[0].assignment_id)
    r0 = _run(cw, _ctl(cw.root, thresholds=th), batch=3)
    assert (r0.decision, r0.stop_reason) == ("pause", "round_incomplete") and len(cw.ex.calls) == 3
    again = _run(cw, _ctl(cw.root, thresholds=th))
    assert again.round_id == r0.round_id and len(cw.ex.calls) == 3          # met provisionally: no new admission
    cw.held.clear()
    r1 = _run(cw, _ctl(cw.root, thresholds=th))
    assert r1.stop_reason == "adequacy_met" and r1.admitted == 0 and r1.round_kind == "reconciliation"
    assert len(cw.ex.calls) == 3                                            # zero new generation
    with pytest.raises(SafetyGateError, match="owner decision"):
        _run(cw, _ctl(cw.root, thresholds=th))


def test_r2_pending_adequacy_resolved_below_threshold_continues(cw):
    th = {"P3@64": {"traces_with_positive": 4}}
    cw.held.add(cw.train[0].assignment_id)
    r0 = _run(cw, _ctl(cw.root, thresholds=th))
    assert r0.decision == "continue" and len(cw.ex.calls) == 2
    cw.held.clear()
    r1 = _run(cw, _ctl(cw.root, thresholds=th))
    assert r1.admitted == 2 and len(cw.ex.calls) == 4


def test_r2_integrity_failure_blocks_admission(cw):
    r = _run(cw, _ctl(cw.root), integrity_failure="index verification failed")
    assert (r.decision, r.stop_reason, r.admitted) == ("pause", "integrity_failure", 0) and cw.ex.calls == []


def test_r2_storage_exhaustion_before_and_after_admission(cw, tmp_path):
    r = _run(cw, _ctl(cw.root, bound_bytes=50))
    assert (r.stop_reason, r.admitted, cw.ex.calls) == ("storage_reservation_exhausted", 0, [])
    w2 = mf.controller_world(tmp_path / "two", tiny_tokenizer())
    w2.root = tmp_path / "two"
    r2 = _run(w2, _ctl(w2.root, bound_bytes=150))                           # one of two reservations fits
    assert r2.admitted == 1 and len(w2.ex.calls) == 1
    assert r2.stop_reason == "storage_reservation_exhausted" and r2.reservations["committed"] == {
        "storage_bytes": 100}
    assert r2.reservations["outstanding"] == {"storage_bytes": 0}           # nothing leaked


def test_r2_final_evaluation_roles_are_refused(cw):
    ev = [a for a in cw.asg if a.research_role == "natural_final_evaluation"]
    with pytest.raises(SafetyGateError, match="training-role assignments only"):
        _run(cw, _ctl(cw.root), cands=cw.train + ev)


def test_r2_completion_order_invariance(cw, tmp_path):
    th = {"P3@64": {"traces_with_positive": 9}}
    w2 = mf.controller_world(tmp_path / "two", tiny_tokenizer())
    w2.root = tmp_path / "two"
    ra = _run(cw, _ctl(cw.root, thresholds=th), batch=3)
    rb = _run(w2, _ctl(w2.root, thresholds=th), batch=3,
              eligibility_for=lambda cum: list(reversed(w2.eligibility_for(list(reversed(cum))))))
    assert ra.adequacy == rb.adequacy and ra.outstanding == rb.outstanding and ra.round_id == rb.round_id


def test_r3_interrupted_admission_under_a_smaller_bound_blocks_safely_then_recovers(cw):
    class Crash(Exception):
        pass

    def boom(stage):
        if stage == "after_intent":
            raise Crash
    with pytest.raises(Crash):
        _run(cw, _ctl(cw.root, bound_bytes=1000), fault=boom)
    assert cw.ex.calls == []
    ctl = _ctl(cw.root, bound_bytes=100)                                    # only one of two reservations fits
    r = _run(cw, ctl)
    assert (r.decision, r.stop_reason, r.round_kind) == ("pause", "storage_reservation_exhausted", "admission")
    assert r.outstanding["unrecovered_admission"] == 2 and cw.ex.calls == []
    assert ctl.storage.state()["outstanding"] == {"storage_bytes": 0} and ctl.storage.state()["holders"] == []
    again = _run(cw, _ctl(cw.root, bound_bytes=100))
    assert again == r and _n_rounds(cw.root) == 1 and cw.ex.calls == []    # blocked, not re-recorded
    rr = _run(cw, _ctl(cw.root, bound_bytes=1000))                          # recorded operational bound increase
    rounds = _ctl(cw.root, bound_bytes=1000).rounds()
    rec = rounds[1]                                       # the recovery is recorded before any new admission
    assert (rec.round_kind, rec.population["recovered_assignments"]) == ("reconciliation", sorted(r.assignment_ids))
    assert cw.ex.calls[:2] and len(cw.ex.calls) == 4      # 2 recovered (the intent's) + 2 newly admitted, once each
    assert rr.round_index == 2 and rr.round_kind == "admission" and rr.bound_bytes == 1000
    assert not set(rr.assignment_ids) & set(r.assignment_ids)
    assert sum(1 for _ in (cw.root / "rounds").glob("commit-*.json")) == 4


def test_r3_history_is_bound_to_its_identity(cw):
    _run(cw, _ctl(cw.root))
    for kw in (dict(protocol_id="another"), dict(per_trace_estimate_bytes=50), dict(tasks=[("P2", None)]),
               dict(thresholds={"P3@64": {"traces_with_positive": 1}}), dict(annotation_backlog_limit=3)):
        with pytest.raises(SafetyGateError, match="recorded controller identity"):
            _ctl(cw.root, **kw)
    assert _ctl(cw.root, bound_bytes=20_000).storage.committed_bytes == 200   # bound change: operational
    with pytest.raises(SafetyGateError, match="candidate frame"):
        _run(cw, _ctl(cw.root), cands=cw.train[2:])                         # shortened sequence
    with pytest.raises(SafetyGateError, match="candidate frame"):
        _run(cw, _ctl(cw.root), cands=[a.model_copy(update={"technical_retry_limit": 3}) for a in cw.train])
    with pytest.raises(SafetyGateError, match="candidate frame"):            # another generation policy
        _run(cw, _ctl(cw.root), cands=[a.model_copy(update={"ordering": a.ordering.model_copy(
            update={"position": 100 - a.ordering.position})}) for a in cw.train])


def test_r3_cumulative_membership_comes_from_durable_admissions(cw):
    ctl = _ctl(cw.root)
    r0 = _run(cw, ctl)
    r1 = _run(cw, _ctl(cw.root))
    assert set(cw.eligibility_calls[-1]) == set(r0.assignment_ids) | set(r1.assignment_ids)
    assert r1.population["cumulative_assignments"] == 4 and r1.accepted == 2   # batch count, not store-wide
    assert r1.population["cumulative_accepted"] == 4


def test_r3_eligibility_is_validated_against_admitted_accepted_work(cw):
    _run(cw, _ctl(cw.root))

    def foreign(cum):
        return cw.eligibility_for(cum) + [SimpleNamespace(trace_id="rtrace_" + "f" * 24, research_role="training",
                                                          canonical_question_id="cq_x", scope="primary",
                                                          eligibility_id="telig_" + "f" * 24, cells=[])]
    with pytest.raises(SafetyGateError, match="no accepted trace"):
        _run(cw, _ctl(cw.root), eligibility_for=foreign)

    def wrong_q(cum):
        out = cw.eligibility_for(cum)
        out[0].canonical_question_id = "cq_other"
        return out
    with pytest.raises(SafetyGateError, match="disagrees with its admitted assignment"):
        _run(cw, _ctl(cw.root), eligibility_for=wrong_q)

    def conflicting(cum):
        out = cw.eligibility_for(cum)
        dup = SimpleNamespace(**{**out[0].__dict__, "eligibility_id": "telig_" + "e" * 24})
        return out + [dup]
    with pytest.raises(ConfigError, match="two eligibility versions"):
        _run(cw, _ctl(cw.root), eligibility_for=conflicting)
    r = _run(cw, _ctl(cw.root), eligibility_for=lambda cum: cw.eligibility_for(cum)[:1], batch=1)
    assert r.round_kind == "admission"
    assert r.outstanding["missing_eligibility"] >= 1                         # accepted work without eligibility


@pytest.mark.parametrize("bad", [-1, True, 1.5, "100"])
def test_r3_invalid_byte_inputs_are_refused(cw, bad):
    with pytest.raises(ConfigError, match="non-negative integer"):
        _run(cw, _ctl(cw.root), bytes_for=lambda a: bad)
    assert not list((cw.root / "rounds").glob("commit-*.json"))
    r = _run(cw, _ctl(cw.root))                                              # recovery with valid bytes
    assert len(cw.ex.calls) == 2 and r.reservations["committed"] == {"storage_bytes": 200}


def test_r3_estimate_is_an_admission_check_not_a_hard_bound(cw):
    r = _run(cw, _ctl(cw.root, bound_bytes=300), bytes_for=lambda a: 250)
    assert r.reservations["committed"] == {"storage_bytes": 500}
    assert r.reservations["bound_kind"] == "estimated_admission_check" and r.reservations["committed_exceeds_bound"]
    assert r.stop_reason == "storage_reservation_exhausted"


def test_r3_chain_validation_on_open(cw):
    import json
    _run(cw, _ctl(cw.root))
    _run(cw, _ctl(cw.root))
    rd = cw.root / "rounds"
    r0 = (rd / "round-000000.json").read_bytes()
    (rd / "round-000000.json").unlink()
    with pytest.raises(SafetyGateError, match="contiguous chain"):
        _ctl(cw.root)
    (rd / "round-000000.json").write_bytes(r0)
    commit = next(rd.glob("commit-*.json"))
    data = json.loads(commit.read_text("utf-8"))
    (rd / "commit-coll_000000000000000000000000.json").write_text(
        json.dumps({**data, "assignment_id": "coll_000000000000000000000000"}), encoding="utf-8")
    with pytest.raises(SafetyGateError, match="inconsistent commitment"):
        _ctl(cw.root)
    (rd / "commit-coll_000000000000000000000000.json").unlink()
    i1 = json.loads((rd / "intent-000001.json").read_text("utf-8"))
    i0 = json.loads((rd / "intent-000000.json").read_text("utf-8"))
    (rd / "intent-000002.json").write_text(json.dumps({**i1, "round_index": 2, "assignment_ids": i0[
        "assignment_ids"], "previous_round_id": json.loads((rd / "round-000001.json").read_text("utf-8"))[
        "round_id"]}), encoding="utf-8")
    with pytest.raises(SafetyGateError, match="admitted twice"):
        _ctl(cw.root)


# ============================================================================================ R5 durable review


def _reviewed(world, tmp_path, s):
    from selfcorr.activations.store.retention_plan import ObligationLedger
    from selfcorr.research.unresolved import ReviewLog, open_review
    rec = _av(s).storage_record(s)
    led, log = ObligationLedger(tmp_path / "led"), ReviewLog(tmp_path / "rev")
    rv = open_review(s.trace_id, "judge_unresolved", provenance=mf.PROV, evidence_refs=["annver_" + "4" * 24],
                     ledger=led, storage_record=rec, at=T0)
    log.put(rv)
    return SimpleNamespace(rec=rec, led=led, log=log, rv=rv)


def test_r5_fabricated_or_unverified_adjudication_is_refused(world, tmp_path):
    from selfcorr.research.unresolved import resolve_review
    s = world.subs[0]
    r = _reviewed(world, tmp_path, s)
    kw = dict(reviewer="P01", disposition="adjudicated", provenance=mf.PROV, ledger=r.led, at=T0)
    with pytest.raises(ConfigError, match="annotation history"):
        resolve_review(r.rv, "adjudicated_version", resolution_version_id="annver_" + "9" * 24, **kw)
    with pytest.raises(ConfigError, match="no such annotation version"):
        resolve_review(r.rv, "adjudicated_version", resolution_version_id="annver_" + "9" * 24, history=world.hist,
                       **kw)
    automated = world.sel.version_for(s.trace_id)
    with pytest.raises(ConfigError, match="not a human adjudication"):
        resolve_review(r.rv, "adjudicated_version", resolution_version_id=automated, history=world.hist, **kw)
    other = world.sel.version_for(world.subs[1].trace_id)
    with pytest.raises(ConfigError, match="not a human adjudication|adjudicates trace"):
        resolve_review(r.rv, "adjudicated_version", resolution_version_id=other, history=world.hist, **kw)
    with pytest.raises(ConfigError, match="documented evidence"):
        resolve_review(r.rv, "excluded", reviewer="P01", disposition="x", provenance=mf.PROV, ledger=r.led)
    assert [o.purpose for o in r.led.active_for(r.rec.capture_manifest_id)] == ["unresolved_candidate"]
    assert [x.review_id for x in r.log.open_reviews()] == [r.rv.review_id]


def test_r5_genuine_adjudication_resolves_durably_then_closes(world, tok, tmp_path):
    from tests.unit.test_m6b_annotation_integration import _human_world
    from selfcorr.annotation.revised import record_adjudicated
    from selfcorr.research.unresolved import reconcile_review_protection, resolve_review
    s, a, b, dis, adj = _human_world(world, tok, tmp_path)
    h = AnnotationHistoryStore(tmp_path / "hh")
    v = record_adjudicated(h, adj, s, submissions=[a, b], provenance=mf.PROV)
    r = _reviewed(world, tmp_path, s)
    done = resolve_review(r.rv, "adjudicated_version", resolution_version_id=v.annotation_version_id, history=h,
                          reviewer="P03", disposition="adjudicated version selected", provenance=mf.PROV,
                          ledger=r.led, at=T0)
    assert r.led.active_for(r.rec.capture_manifest_id)                    # resolve_review closes nothing
    r.log.put(done, history=h)
    assert r.log.open_reviews() == [] and [x.review_id for x in r.log.awaiting_reconciliation(r.led)] == [
        done.review_id]                                                     # durable, protection awaiting
    # M6.3 (D-284): reconciliation re-validates an adjudicated resolution against the history; without it, it fails
    # closed (M6.2 reconciled it blindly)
    with pytest.raises(ConfigError, match="authoritative annotation history"):
        reconcile_review_protection(r.log, r.led)
    assert r.led.active_for(r.rec.capture_manifest_id)
    assert reconcile_review_protection(r.log, r.led, history=h) == [r.rv.retention_obligation_id]
    assert r.led.active_for(r.rec.capture_manifest_id) == []
    assert reconcile_review_protection(r.log, r.led, history=h) == []      # idempotent
    rival = resolve_review(r.rv, "excluded", reviewer="P04", disposition="x", provenance=mf.PROV, ledger=r.led,
                           resolution_evidence=["note"], at=T0)
    with pytest.raises(ConfigError, match="conflicting resolutions"):
        r.log.put(rival)
    h.close()


def test_r5_named_obligation_binding_is_verified(world, tmp_path):
    from selfcorr.activations.store.retention_plan import ObligationLedger
    from selfcorr.contracts.retention_obligations import LayerScope
    from selfcorr.research.unresolved import open_review
    s, s2 = world.subs[0], world.subs[1]
    rec = _av(s).storage_record(s)
    led = ObligationLedger(tmp_path / "led")
    # M6.3 (D-284): the protection is bound to the review LIFECYCLE (M6.2 used review:<trace>:<origin>, shared by
    # every review of that trace and origin)
    from selfcorr.research.unresolved import _rid, review_reference
    ref = review_reference(_rid(s.trace_id, "judge_unresolved", "open", None, None))
    kw = dict(provenance=mf.PROV, evidence_refs=["x"], ledger=led, storage_record=None, at=T0)
    with pytest.raises(ConfigError, match="no such obligation"):
        open_review(s.trace_id, "judge_unresolved", retention_obligation_id="robl_" + "2" * 24,
                    **{**kw, "storage_record": rec})

    def mk(purpose="unresolved_candidate", reference=ref, cap=rec.capture_manifest_id, content=None, layers=None):
        return led.open(capture_manifest_id=cap, logical_content_sha256=content or rec.logical_content_sha256,
                        purpose=purpose, reference=reference,
                        scope=[LayerScope(layer=x.layer, positions=x.stored) for x in rec.layers
                               if layers is None or x.layer in layers])
    cases = [(mk(purpose="audit"), "not an unresolved-candidate"),
             (mk(cap="cap_" + "8" * 24), "another artifact"),
             (mk(reference="review:other"), "linked to"),
             (mk(layers=[0]), "does not cover")]
    for o, msg in cases:
        with pytest.raises(ConfigError, match=msg):
            open_review(s.trace_id, "judge_unresolved", retention_obligation_id=o.obligation_id,
                        **{**kw, "storage_record": rec})
    with pytest.raises(ConfigError, match="verified against the ledger"):
        open_review(s.trace_id, "judge_unresolved", retention_obligation_id=cases[0][0].obligation_id, **kw)
    led2 = ObligationLedger(tmp_path / "led2")                  # another logical content of the same artifact
    o2 = led2.open(capture_manifest_id=rec.capture_manifest_id, logical_content_sha256="8" * 64,
                   purpose="unresolved_candidate", reference=ref,
                   scope=[LayerScope(layer=x.layer, positions=x.stored) for x in rec.layers])
    with pytest.raises(ConfigError, match="another artifact or logical content"):
        open_review(s.trace_id, "judge_unresolved", retention_obligation_id=o2.obligation_id,
                    **{**kw, "ledger": led2, "storage_record": rec})
    good = mk()
    led.close(good.obligation_id, reason="test", evidence="t")
    with pytest.raises(ConfigError, match="already closed"):
        open_review(s.trace_id, "judge_unresolved", retention_obligation_id=good.obligation_id,
                    **{**kw, "storage_record": rec})
    with pytest.raises(ConfigError, match="another trace"):
        open_review(s.trace_id, "judge_unresolved", provenance=mf.PROV, evidence_refs=["x"], ledger=led,
                    storage_record=_av(s2).storage_record(s2))


def test_r5_withdrawal_and_kept_unresolved_keep_protection(world, tmp_path):
    from selfcorr.research.unresolved import resolve_review
    r = _reviewed(world, tmp_path, world.subs[0])
    kept = resolve_review(r.rv, "kept_unresolved", reviewer="P01", disposition="no decision", provenance=mf.PROV,
                          ledger=r.led, at=T0)
    assert r.log.resolve(kept, ledger=r.led) == []
    assert r.led.active_for(r.rec.capture_manifest_id)


# ============================================================================================ R6 request protection


def _two_requests(world, tmp_path, second_backend):
    from selfcorr.activations.store.retention_plan import ObligationLedger
    s = world.subs[0]
    rec = _av(s).storage_record(s)
    led, h = ObligationLedger(tmp_path / "led"), AnnotationHistoryStore(tmp_path / "h")
    it = [AnnotationItem(s, AnnotationContext(s.problem_text, MOCK_CORRECT))]
    kw = dict(provenance=mf.PROV, adapter=mf.adapter_for(world.tok), ledger=led, storage_records={s.trace_id: rec})
    annotate_accepted(h, it, config=run_config(), backend=ScriptedJudgeBackend({s.trace_id: judge_json()}), **kw)
    annotate_accepted(h, it, config=run_config(max_attempts=2), backend=second_backend, **kw)
    return SimpleNamespace(s=s, rec=rec, led=led, h=h, it=it, kw=kw)


def test_r6_outstanding_request_keeps_trace_pending_and_all_protection(world, tmp_path):
    t = _two_requests(world, tmp_path, _Pending())
    states = request_states(t.h, t.s.trace_id)
    assert sorted(states.values()) == ["outstanding", "recorded"]
    assert len(t.led.active_for(t.rec.capture_manifest_id)) == 2
    sel = select_authoritative(t.h, [t.s.trace_id], acceptance=mf.FIXTURE_ACCEPTANCE, release_label="r6",
                               provenance=mf.PROV, ledger=t.led, storage_records={t.s.trace_id: t.rec})
    assert not sel.entries and [g.reason for g in sel.gaps] == ["pending"]  # no preference invented
    assert len(t.led.active_for(t.rec.capture_manifest_id)) == 2           # nothing closed
    t.h.close()


def test_r6_only_resolved_requests_lose_protection(world, tmp_path):
    t = _two_requests(world, tmp_path, ScriptedJudgeBackend({world.subs[0].trace_id: judge_json()}))
    sel = select_authoritative(t.h, [t.s.trace_id], acceptance=mf.FIXTURE_ACCEPTANCE, release_label="r6",
                               provenance=mf.PROV, ledger=t.led, storage_records={t.s.trace_id: t.rec})
    # two automated versions of equal priority: a conflict gap, no invented preference; protection kept
    assert [g.reason for g in sel.gaps] == ["conflicting_versions"]
    assert len(t.led.active_for(t.rec.capture_manifest_id)) == 2
    t.h.close()


def test_r6_selection_closes_only_its_own_requests_and_survives_reopen(world, tmp_path):
    from selfcorr.activations.store.retention_plan import ObligationLedger
    from selfcorr.annotation.revised import close_pending_protection
    s = world.subs[0]
    rec = _av(s).storage_record(s)
    led, h = ObligationLedger(tmp_path / "led"), AnnotationHistoryStore(tmp_path / "h")
    other = led.open(capture_manifest_id=rec.capture_manifest_id, logical_content_sha256=rec.logical_content_sha256,
                     purpose="pending_annotation", reference="annreq_" + "e" * 24,
                     scope=[__import__("selfcorr.contracts.retention_obligations", fromlist=["LayerScope"]).LayerScope(
                         layer=x.layer, positions=x.stored) for x in rec.layers], all_layers_and_positions=True)
    it = [AnnotationItem(s, AnnotationContext(s.problem_text, MOCK_CORRECT))]
    annotate_accepted(h, it, config=run_config(), backend=ScriptedJudgeBackend({s.trace_id: judge_json()}),
                      provenance=mf.PROV, adapter=mf.adapter_for(world.tok), ledger=led,
                      storage_records={s.trace_id: rec})

    class Crash(Exception):
        pass

    def boom(stage):
        if stage == "after_selection":
            raise Crash
    with pytest.raises(Crash):                                              # crash after durable selection
        select_authoritative(h, [s.trace_id], acceptance=mf.FIXTURE_ACCEPTANCE, release_label="r6",
                             provenance=mf.PROV, ledger=led, storage_records={s.trace_id: rec}, fault=boom)
    assert len(led.active_for(rec.capture_manifest_id)) == 2               # nothing closed yet
    h.close()
    led.close_ledger()
    led, h = ObligationLedger(tmp_path / "led"), AnnotationHistoryStore(tmp_path / "h")
    sel = select_authoritative(h, [s.trace_id], acceptance=mf.FIXTURE_ACCEPTANCE, release_label="r6",
                               provenance=mf.PROV, ledger=led, storage_records={s.trace_id: rec})
    assert [e.trace_id for e in sel.entries] == [s.trace_id]
    active = led.active_for(rec.capture_manifest_id)
    assert [o.obligation_id for o in active] == [other.obligation_id]       # a foreign reference is untouched
    assert close_pending_protection(led, {s.trace_id: rec}, sel, history=h) == []   # idempotent
    with pytest.raises(ConfigError, match="durable request state"):
        close_pending_protection(led, {s.trace_id: rec}, sel)
    h.close()
    led.close_ledger()
    led = ObligationLedger(tmp_path / "led")                                # durable ledger state after reopen
    assert [o.obligation_id for o in led.active_for(rec.capture_manifest_id)] == [other.obligation_id]
    led.close_ledger()


def test_r6_crash_before_selection_keeps_every_protection(world, tmp_path):
    from selfcorr.activations.store.retention_plan import ObligationLedger
    t = _two_requests(world, tmp_path, ScriptedJudgeBackend({world.subs[0].trace_id: judge_json()}))
    # no selection published: every request's protection is active; historical releases untouched
    assert len(t.led.active_for(t.rec.capture_manifest_id)) == 2
    t.led.close_ledger()
    assert len(ObligationLedger(tmp_path / "led").active_for(t.rec.capture_manifest_id)) == 2
    t.h.close()


# ============================================================================================ R8 judge acceptance


def test_r8_frozen_acceptance_is_refused_and_fixture_is_never_scientific(world):
    from selfcorr.annotation.lifecycle import build_freeze_manifest
    from selfcorr.annotation.revised import JudgeAcceptance
    from selfcorr.contracts.annotation_history import AnnotationSelectionRecord
    from selfcorr.testing.pool_fixtures import partition
    comp = {"judge": {"architecture": "unified", "components": [{"judge_id": "scripted", "backend_kind": "scripted"}]},
            "prompt_template_id": "selfcorr-annotation-dev-v1", "prompt_template_sha256": "a" * 64,
            "rubric_version": "rubric-dev-v2", "rubric_sha256": "b" * 64, "strategy": "full_trace",
            "reference_condition": "reference_free", "inference": {"temperature": 0.0},
            "evaluation_config_digest": "c" * 64, "acceptance_thresholds": {"committed_error_f1_lower_ci": 0.5},
            "escalation_policy_digest": "d" * 64, "selected_on": ["judge_selection"]}
    m = build_freeze_manifest(comp, frozen_at=T0, provenance=mf.PROV)
    part = partition("acc", [("cq_" + "1" * 24, "independent_acceptance")])
    for digests in (["a" * 64], [run_config().digest()], []):
        with pytest.raises(ConfigError, match="frozen judge acceptance is refused"):
            JudgeAcceptance.from_frozen(m, part, digests)
    with pytest.raises(ConfigError, match="refused"):
        JudgeAcceptance("frozen_judge_acceptance", frozenset({run_config().digest()}), "e" * 64)
    with pytest.raises(ConfigError, match="claims no accepted configuration"):
        JudgeAcceptance("unvalidated_fixture", frozenset({"a" * 64}), None, "why")
    with pytest.raises(ConfigError, match="judge-acceptance basis"):
        select_authoritative(world.hist, [world.subs[0].trace_id], release_label="x", provenance=mf.PROV,
                             acceptance=SimpleNamespace(basis="frozen_judge_acceptance"))
    from selfcorr.contracts.annotation_history import selection_record_id
    d = world.sel.model_dump(mode="json")
    forged = {**d, "acceptance_basis": "frozen_judge_acceptance", "acceptance_ref": "e" * 64,
              "accepted_config_digests": [run_config().digest()]}
    forged["selection_id"] = selection_record_id(d["release_label"], f"{d['policy_id']}/{d['policy_version']}",
                                                 d["entries_sha256"], None, "frozen_judge_acceptance", "e" * 64,
                                                 [run_config().digest()])
    with pytest.raises(ValueError, match="frozen judge acceptance is refused"):
        AnnotationSelectionRecord.model_validate(forged)                     # deserialization never bypasses
    sci = mf.PROV.model_copy(update={"namespace": "scientific", "synthetic": False, "code_commit": "a" * 40,
                                     "code_dirty": False, "config_digest": "c" * 64}).model_dump(mode="json")
    with pytest.raises(ValueError, match="never exportable as scientific evidence"):
        AnnotationSelectionRecord.model_validate({**d, "provenance": sci})
    e = _el(world, world.subs[0])
    assert e.annotation_acceptance_basis == "unvalidated_fixture"
    from selfcorr.contracts.research import TaskEligibilityRecord
    with pytest.raises(ValueError):
        TaskEligibilityRecord.model_validate({**e.model_dump(mode="json"), "provenance": sci})


# ============================================================================================ R9 complete-trace core


@pytest.fixture(scope="module")
def core_world(tmp_path_factory, tok):
    """20 training traces (scripted) with real frame items: completeness and coverage vary by construction."""
    from selfcorr.research.reservoir import frame_item
    root = tmp_path_factory.mktemp("m62core")
    qs = [f"What is {i} plus {i + 3}?" for i in range(30)]
    pool = gf.fixture_pool(root / "pool", questions=qs, sizes={"training": 20, "development_validation": 2,
                                                               "natural_final_evaluation": 2})
    auth, env, ex, store, asg = mf.scripted_collection(root / "auth", pool, tok, protocol_id="m62core")
    train = [a for a in asg if a.research_role == "training"]
    assert len(train) == 20
    run_collection(store, env, train)
    items = []
    for i, a in enumerate(sorted(train, key=lambda x: x.assignment_id)):
        s = accepted_subject(store, a, pool, render=env.render)
        av = _av(s)
        if i % 5 == 0:                                   # one processed position missing in layer 2
            P = len(s.prompt_token_ids)
            av.stored[2] = av.stored[2].difference(PositionSet.of([P]))
        items.append(frame_item(s, av.verification(s), LAYERS, assignment=a))
    return SimpleNamespace(root=root, env=env, items=items)


def test_r9_core_is_bounded_deterministic_outcome_blind_and_independent_of_tokens(core_world):
    from dataclasses import replace
    from selfcorr.research.reservoir import build_complete_trace_core, build_reservoir, core_key
    cw = core_world
    items = [replace(it, complete_trace=False) if i % 7 == 3 else it for i, it in enumerate(cw.items)]
    fd = mf.frame_definition(cw.root / "pool", cw.env.protocol.protocol_id, LAYERS)
    ex = mf.fixture_exposure(cw.root / "pool")
    kw = dict(layers=LAYERS, provenance=mf.PROV, lifecycle_exposure=ex, definition=fd)
    c1 = build_complete_trace_core(items, capacity=3, salt="core", **kw)
    c2 = build_complete_trace_core(list(reversed(items)) + items[:2], capacity=3, salt="core", **kw)
    assert c1.members == c2.members and len(c1.members) == 3 and c1.sampling_unit == "trace"
    assert c2.counts["duplicate_offers"] == 2 and c1.frame_traces == c2.frame_traces == 20
    eligible = [it.trace_id for it in items if it.complete_trace and it.available.count == it.processed]
    assert c1.eligible_traces == len(eligible) and c1.inclusion_probability == 3 / len(eligible)
    assert [m.trace_id for m in c1.members] == sorted(eligible, key=lambda t: core_key("core", t))[:3]
    assert set(c1.exclusions) == {"excluded_incomplete_trace", "excluded_partial_coverage"}
    assert sum(len(v) for v in c1.exclusions.values()) == 20 - len(eligible)
    assert all(m.verification_id.startswith("cverif_") for m in c1.members)
    assert build_complete_trace_core(items, capacity=3, salt="other", **kw).core_id != c1.core_id
    tok_frame = mf.frame_definition(cw.root / "pool", cw.env.protocol.protocol_id, LAYERS,
                                    frame="available_positions")
    res = build_reservoir(items, capacity=17, salt="tok", layers=LAYERS, provenance=mf.PROV, lifecycle_exposure=ex,
                          definition=tok_frame)
    assert len(res.entries) == 17 and res.sampling_unit == "token_position"   # token reservoir unchanged
    assert res.frame_traces == 20                       # its frame is all natural traces, not the core
    with pytest.raises(ConfigError, match="positive integer"):
        build_complete_trace_core(items, capacity=0, salt="core", **kw)
    with pytest.raises(ConfigError, match="initial round"):
        build_complete_trace_core([replace(items[0], round_kind="adaptive")], capacity=1, salt="core", **kw)


def test_r9_core_record_validates_membership_and_probability(world):
    from selfcorr.contracts.research import CompleteTraceCoreRecord
    from selfcorr.research.reservoir import build_complete_trace_core, frame_item
    fd = mf.frame_definition(world.root / "pool", world.env.protocol.protocol_id, LAYERS)
    train = [s for s in world.subs if s.revised_subject.research_role == "training"]
    by = {a.assignment_id: a for a in world.asg}
    items = [frame_item(s, _av(s).verification(s), LAYERS, assignment=by[s.revised_subject.collection_assignment_id])
             for s in train]
    c = build_complete_trace_core(items, capacity=2, salt="s", layers=LAYERS, provenance=mf.PROV, definition=fd,
                                  lifecycle_exposure=mf.fixture_exposure(world.root / "pool"))
    d = c.model_dump(mode="json")
    with pytest.raises(ValueError):
        CompleteTraceCoreRecord.model_validate({**d, "inclusion_probability": 0.5 if c.inclusion_probability != 0.5
                                                else 0.25})
    with pytest.raises(ValueError):
        CompleteTraceCoreRecord.model_validate({**d, "members": list(reversed(d["members"]))})


def test_r9_admission_frame_binds_natural_provenance(cw, tok):
    from selfcorr.research.reservoir import NaturalFrameDefinition, frame_item
    ctl = _ctl(cw.root)
    _run(cw, ctl)
    a = next(x for x in cw.train if x.assignment_id in ctl.admitted_ids())
    s = accepted_subject(cw.store, a, cw.pool, render=cw.env.render)
    it = frame_item(s, _av(s).verification(s), LAYERS, assignment=a, admission=ctl)
    assert it.admission_frame_sha256 == ctl.frame_sha256
    unadmitted = next(x for x in cw.train if x.assignment_id not in ctl.admitted_ids())
    run_collection(cw.store, cw.env, [unadmitted])                          # collected OUTSIDE the controller
    s2 = accepted_subject(cw.store, unadmitted, cw.pool, render=cw.env.render)
    with pytest.raises(ConfigError, match="not admitted through this controller"):
        frame_item(s2, _av(s2).verification(s2), LAYERS, assignment=unadmitted, admission=ctl)
    assert NaturalFrameDefinition.__dataclass_fields__["admission_frame_sha256"]


# ============================================================================================ R10 missingness


@pytest.mark.usefixtures("needs_numpy")
def test_r10_identity_conflicts_and_accepted_without_trace_are_refused():
    from selfcorr.research.missingness import MissingnessCounter
    m = MissingnessCounter()
    kw = dict(role="training", assignment_id="asg_1", trace_id="rtrace_" + "1" * 24, generation="accepted",
              storage_status="complete", annotation="annotated", evidence=["ev:1"])
    m.observe(canonical_question_id="cq_A", leakage_group_id="lg_A", **kw)
    m.observe(canonical_question_id="cq_A", leakage_group_id="lg_A", **kw)          # identical: once
    with pytest.raises(ValueError, match="conflicting missingness"):
        m.observe(canonical_question_id="cq_B", leakage_group_id="lg_A", **kw)
    with pytest.raises(ValueError, match="conflicting missingness"):
        m.observe(canonical_question_id="cq_A", leakage_group_id="lg_B", **kw)
    with pytest.raises(ValueError, match="names its trace"):
        m.observe(role="training", assignment_id="asg_2", trace_id=None, generation="accepted",
                  storage_status=None, annotation=None)
    m.observe(role="training", assignment_id="asg_3", trace_id=None, generation="failed", storage_status=None,
              annotation=None, canonical_question_id="cq_C", leakage_group_id="lg_C")
    cells = {(x.stage, x.unit): x for x in m.report(protocol_id="p", provenance=mf.PROV, created_at=T0).cells}
    assert cells[("assigned", "questions")].count == 2 and cells[("assigned", "leakage_groups")].count == 2
    assert cells[("generation_accepted", "questions")].evidence_status == "recorded"
    assert cells[("generation_accepted", "leakage_groups")].count == 1
    assert cells[("generation_failed", "assignments")].count == 1
    assert cells[("generation_failed", "assignments")].evidence_status == "unavailable"     # explicit
    assert cells[("generation_failed", "assignments")].evidence_sha256 is None


def test_r10_evidence_status_is_consistent_in_the_contract():
    from selfcorr.contracts.research import MissingnessCell
    base = dict(stage="assigned", research_role="training", count=1, trace_ids_sha256="0" * 64)
    with pytest.raises(ValueError):
        MissingnessCell(**base, evidence_status="recorded")
    with pytest.raises(ValueError):
        MissingnessCell(**base, evidence_sha256="1" * 64, evidence_status="unavailable")
    assert MissingnessCell(**base, evidence_status="unavailable").evidence_sha256 is None
