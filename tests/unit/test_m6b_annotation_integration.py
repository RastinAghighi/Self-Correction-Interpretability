"""M6-B: annotation of accepted revised ReasoningTraces, immutable annotation history, authoritative selection,
human workflow planning (offline; scripted generator, scripted judge, random-weight tiny tokenizer only)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import pytest

from selfcorr.annotation.judges import ScriptedJudgeBackend
from selfcorr.annotation.pipeline import AnnotationContext
from selfcorr.annotation.revised import (AnnotationConflict, AnnotationHistoryStore, AnnotationItem, NotAccepted,
                                         accepted_subject, annotate_accepted, check_annotation_binding,
                                         record_adjudicated, select_authoritative, selected_annotation,
                                         supersede)
from selfcorr.contracts.trace_annotation import TraceAnnotation
from selfcorr.errors import ConfigError, LeakageError, SafetyGateError, SchemaError
from selfcorr.generation.models import tiny_tokenizer
from selfcorr.generation.natural import run_collection
from selfcorr.research.scheduler import BoundedScheduler
from selfcorr.testing.annotation_fixtures import MOCK_CORRECT, judge_json, run_config

if find_spec("numpy"):  # reached through the dedup engine: tests that use these ask for needs_numpy
    import selfcorr.testing.generation_fixtures as gf
    from selfcorr.testing import m6_fixtures as mf

SRC = Path(__file__).resolve().parents[2] / "src"


@pytest.fixture(scope="module")
def tok(needs_models):
    return tiny_tokenizer()


@pytest.fixture(scope="module")
def world(tmp_path_factory, tok):
    root = tmp_path_factory.mktemp("m6b")
    pool = gf.fixture_pool(root / "pool")
    auth, env, ex, store, asg = mf.scripted_collection(root / "auth", pool, tok)
    rep = run_collection(store, env, asg)
    assert rep.accepted == len(asg)
    subs = [accepted_subject(store, a, pool, render=env.render) for a in asg]
    return SimpleNamespace(root=root, pool=pool, env=env, store=store, asg=asg, subs=subs, ex=ex)


def _items(subs):
    return [AnnotationItem(s, AnnotationContext(s.problem_text, MOCK_CORRECT)) for s in subs]


def _backend(subs, **over):
    evs, rels = mf.correction_events()
    out = {s.trace_id: judge_json(evs, rels) if mf.TEXT_CORRECTION in s.generated_text else judge_json()
           for s in subs}
    out.update(over)
    return ScriptedJudgeBackend(out)


def _files(root: Path) -> set:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and "index" not in p.parts}


def test_subject_binds_exact_accepted_trace_and_identity(world):
    s = world.subs[0]
    a = world.asg[0]
    r = s.revised_subject
    assert r.collection_assignment_id == a.assignment_id and r.canonical_question_id == a.canonical_question_id
    assert r.research_role == a.research_role and r.leakage_group_id == a.leakage_group_id
    assert s.trace_id.startswith("rtrace_") and s.problem_id is None
    assert s.problem_text == world.pool.question(a.canonical_question_id).wording_text
    attempts = world.store.history(a)
    assert [x.attempt_id for x in attempts if x.acceptance and x.acceptance.status == "accepted"] == [r.attempt_id]


def test_unaccepted_assignment_is_never_annotated(world, tok, tmp_path):
    auth, env, ex, store, asg = mf.scripted_collection(tmp_path / "a2", world.pool, tok)
    with pytest.raises(NotAccepted, match="no accepted natural generation"):
        accepted_subject(store, asg[0], world.pool, render=env.render)


def test_annotation_without_activations_verified_alignment_and_idempotent_resume(world, tok, tmp_path):
    hist = AnnotationHistoryStore(tmp_path / "h")
    backend = _backend(world.subs)
    rep = annotate_accepted(hist, _items(world.subs), config=run_config(), backend=backend, provenance=mf.PROV,
                            adapter=mf.adapter_for(tok))
    assert rep.counts == {"annotated": len(world.subs)} and not rep.errors and not rep.pending
    assert list(rep.recorded) == [s.trace_id for s in world.subs]           # scientific order preserved
    assert not any(p.suffix == ".shard" for p in world.root.rglob("*"))   # no activation data anywhere
    for s in world.subs:
        (v,) = hist.versions_for(s.trace_id)
        ann = TraceAnnotation.from_dict(v.annotation)
        assert ann.coordinates.token_alignment_status == "verified"
        assert ann.revised_subject == s.revised_subject and ann.problem_id is None
        check_annotation_binding(ann, s)
    corr = next(s for s in world.subs if mf.TEXT_CORRECTION in s.generated_text)
    ann = TraceAnnotation.from_dict(hist.versions_for(corr.trace_id)[0].annotation)
    assert {e.kind for e in ann.events} == {"original_error", "explicit_recognition", "reconsideration", "correction_attempt", "successful_direct_repair"}
    before, calls = _files(hist.root), len(backend.calls)
    rep2 = annotate_accepted(hist, _items(world.subs), config=run_config(), backend=backend, provenance=mf.PROV,
                             adapter=mf.adapter_for(tok))
    assert rep2.skipped_existing == [s.trace_id for s in world.subs] and not rep2.recorded
    assert _files(hist.root) == before and len(backend.calls) == calls     # nothing recomputed or rewritten
    assert hist.verify()["evidence_items"] > 0
    hist.close()


def test_failures_and_pending_never_regenerate(world, tok, tmp_path):
    hist = AnnotationHistoryStore(tmp_path / "h")
    bad, missing = world.subs[0], world.subs[1]
    backend = _backend(world.subs, **{bad.trace_id: "not json"})
    backend.responses.pop(missing.trace_id)
    attempts_before = {a.assignment_id: len(world.store.history(a)) for a in world.asg}
    gen_calls = list(world.ex.calls) if hasattr(world.ex, "calls") else None
    rep = annotate_accepted(hist, _items(world.subs[:3]), config=run_config(), backend=backend, provenance=mf.PROV,
                            adapter=mf.adapter_for(tok))
    assert rep.counts.get("failed") == 2 and rep.counts.get("annotated") == 1
    assert hist.versions_for(bad.trace_id)[0].status == "failed"
    assert {a.assignment_id: len(world.store.history(a)) for a in world.asg} == attempts_before
    if gen_calls is not None:
        assert list(world.ex.calls) == gen_calls
    import selfcorr.annotation.revised as rv
    assert not hasattr(rv, "run_collection") and "generation.engine" not in rv.__dict__.get("__file__", "")
    hist.close()


def test_conflict_refused_supersession_keeps_history_and_frozen_selection(world, tok, tmp_path):
    hist = AnnotationHistoryStore(tmp_path / "h")
    s = world.subs[0]
    annotate_accepted(hist, _items([s]), config=run_config(), backend=_backend([s]), provenance=mf.PROV,
                      adapter=mf.adapter_for(tok))
    (v1,) = hist.versions_for(s.trace_id)
    sel1 = select_authoritative(hist, [s.trace_id], acceptance=mf.FIXTURE_ACCEPTANCE, release_label="r1", provenance=mf.PROV)
    assert sel1.version_for(s.trace_id) == v1.annotation_version_id
    # a different outcome for the same request (basis) without supersession is a conflict
    other = TraceAnnotation.from_dict({**v1.annotation, "review_status": "needs_review"})
    from selfcorr.annotation.revised import _version_from_annotation
    clash = _version_from_annotation(other, s.revised_subject, source="automated_judge", basis_id=v1.basis_id,
                                     provenance=mf.PROV, config=run_config())
    before = _files(hist.root)
    with pytest.raises(AnnotationConflict, match="explicit superseding version"):
        hist.put_version(clash)
    assert _files(hist.root) == before
    v2 = supersede(hist, v1, other, s, reason="reviewer correction", provenance=mf.PROV)
    assert v2.supersedes == v1.annotation_version_id and hist.version(v1.annotation_version_id) == v1
    sel2 = select_authoritative(hist, [s.trace_id], acceptance=mf.FIXTURE_ACCEPTANCE, release_label="r2", provenance=mf.PROV, previous=sel1)
    assert sel2.version_for(s.trace_id) == v2.annotation_version_id and sel2.previous_selection_id == sel1.selection_id
    assert hist.selection(sel1.selection_id) == sel1                      # the frozen selection never changes
    assert selected_annotation(hist, sel1, s.trace_id).review_status == v1.annotation["review_status"]
    hist.close()


def test_selection_prefers_adjudication_and_never_picks_among_conflicts(world, tok, tmp_path):
    hist = AnnotationHistoryStore(tmp_path / "h")
    a, b = world.subs[0], world.subs[1]
    for cfg in (run_config(), run_config(prompt_template_id="selfcorr-annotation-dev-v1", max_attempts=2)):
        annotate_accepted(hist, _items([a, b]), config=cfg, backend=_backend([a, b]), provenance=mf.PROV,
                          adapter=mf.adapter_for(tok))
    assert len(hist.versions_for(a.trace_id)) == 2
    v = hist.versions_for(b.trace_id)[0]
    ann = TraceAnnotation.from_dict(v.annotation)
    # M6.1 (D-270): M6 accepted ANY adjudication id string here and selected the result. An adjudication is now
    # recorded only from the authoritative AdjudicationRecord and its submissions (preference for a validated
    # adjudication is covered by test_independent_human_judgements_adjudication_enter_history); a human version
    # whose adjudication evidence is absent is never selected.
    with pytest.raises(ConfigError, match="AdjudicationRecord itself"):
        record_adjudicated(hist, "adj_" + "0" * 24, b, submissions=[], provenance=mf.PROV)
    from selfcorr.annotation.revised import _version_from_annotation
    forged = hist.put_version(_version_from_annotation(ann, b.revised_subject, source="human_adjudication",
                                                       basis_id="adj_" + "0" * 24, provenance=mf.PROV))
    sel = select_authoritative(hist, [a.trace_id, b.trace_id, world.subs[2].trace_id],
                               acceptance=mf.FIXTURE_ACCEPTANCE, release_label="r", provenance=mf.PROV,
                               pending=[world.subs[2].trace_id])
    gaps = {g.trace_id: g.reason for g in sel.gaps}
    assert gaps == {a.trace_id: "conflicting_versions", world.subs[2].trace_id: "pending",
                    b.trace_id: "basis_unverified"}
    assert sel.version_for(b.trace_id) is None and forged.basis_id == "adj_" + "0" * 24
    with pytest.raises(SchemaError):
        check_annotation_binding(ann, a)                                  # bound to b, never usable for a
    hist.close()


def test_unverified_alignment_stays_semantic(world, tmp_path):
    hist = AnnotationHistoryStore(tmp_path / "h")
    s = world.subs[0]
    annotate_accepted(hist, _items([s]), config=run_config(), backend=_backend([s]), provenance=mf.PROV, adapter=None)
    ann = TraceAnnotation.from_dict(hist.versions_for(s.trace_id)[0].annotation)
    assert ann.coordinates.token_alignment_status != "verified" and ann.status == "annotated"
    hist.close()


def test_threaded_scheduler_equals_sequential(world, tok, tmp_path):
    out = []
    for mode, root, k in (("sequential", tmp_path / "a", 1), ("threaded", tmp_path / "b", 3)):
        hist = AnnotationHistoryStore(root)
        rep = annotate_accepted(hist, _items(world.subs), config=run_config(), backend=_backend(world.subs),
                                provenance=mf.PROV, adapter=mf.adapter_for(tok),
                                scheduler=BoundedScheduler(mode=mode, max_in_flight=k))
        out.append((list(rep.recorded.items()), sorted(_files(root))))
        assert rep.scheduler.peak_in_flight <= 3
        hist.close()
    assert out[0] == out[1]


@pytest.mark.parametrize("stage", ["after_intent", "after_evidence", "after_apply"])
def test_child_crash_during_version_publication_reconciles(world, tok, tmp_path, stage):
    hist = AnnotationHistoryStore(tmp_path / "h")
    s = world.subs[0]
    rep = annotate_accepted(hist, _items([s]), config=run_config(), backend=_backend([s]), provenance=mf.PROV,
                            adapter=mf.adapter_for(tok))
    v = hist.version(rep.recorded[s.trace_id])
    hist.close()
    other = TraceAnnotation.from_dict({**v.annotation, "review_status": "needs_review"})
    from selfcorr.annotation.revised import _version_from_annotation
    nv = _version_from_annotation(other, s.revised_subject, source="automated_judge", basis_id=v.basis_id,
                                  provenance=mf.PROV, config=run_config(), supersedes=v.annotation_version_id,
                                  reason="correction")
    p = tmp_path / "v.json"
    p.write_text(json.dumps(nv.to_dict()), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    r = subprocess.run([sys.executable, "-m", "selfcorr.testing.m6_crash", "annotation", str(tmp_path / "h"), str(p),
                        stage], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 17, r.stderr
    h2 = AnnotationHistoryStore(tmp_path / "h")                         # reopen: reconcile the unclean session
    assert h2.verify()["evidence_items"] > 0
    got = h2.version(nv.annotation_version_id)
    assert (got is None) == (stage == "after_intent") and h2.version(v.annotation_version_id) == v
    h2.put_version(nv)                                                  # resume: idempotent completion
    assert h2.version(nv.annotation_version_id) == nv and h2.verify()["evidence_items"] > 0
    h2.close()


@pytest.mark.usefixtures("needs_numpy")
def test_human_workflow_plan_five_members_three_hundred_each():
    def subj(i, role="training"):
        rs = SimpleNamespace(research_role=role, leakage_group_id=f"lg_{i:024x}")
        return SimpleNamespace(trace_id=f"rtrace_{i:024x}", revised_subject=rs)
    pools = {"calibration": [subj(i) for i in range(40)],
             "development": [subj(1000 + i) for i in range(350)],
             "acceptance": [subj(5000 + i, "development_validation") for i in range(300)]}
    from selfcorr.annotation.human_workflow import plan_human_workflow
    plan, rec = plan_human_workflow(pools, n_participants=5, seed=7, rubric_version="r1", provenance=mf.PROV,
                                    purposes={"calibration": ("shared", 40), "development": ("paired", 140),
                                              "acceptance": ("paired", 120)})
    assert rec.participants == 5 and rec.assignments_per_participant == 300 and rec.planning_provisional
    assert {p: len(plan.for_participant(p)) for p in plan.participants} == {f"P0{i}": 300 for i in range(1, 6)}
    assert not plan.warnings and rec.execution == "refused_in_m6"
    with pytest.raises(Exception, match="never enters human development"):
        plan_human_workflow({"calibration": [subj(9, "independent_confirmation")]}, n_participants=2, seed=1,
                            rubric_version="r1", provenance=mf.PROV, purposes={"calibration": ("shared", 1)})


def test_blind_tasks_from_revised_traces(world):
    from selfcorr.annotation.human.tasks import TaskConfig
    from selfcorr.annotation.human_workflow import blind_tasks, plan_human_workflow
    # M6.1 (D-270): M6 took the first four traces whatever their role, including a natural_final_evaluation trace
    # that D-161 prohibits from human calibration; calibration draws from roles compatible with it.
    subs = [s for s in world.subs if s.revised_subject.research_role == "training"][:4]
    n = len(subs)
    assert n >= 2
    plan, _ = plan_human_workflow({"calibration": subs}, n_participants=2, seed=3, rubric_version=run_config().rubric_version,
                                  provenance=mf.PROV, purposes={"calibration": ("shared", n)})
    cfg = TaskConfig(rubric_version=run_config().rubric_version, reference_condition="reference_free")
    tasks = blind_tasks(plan, "P01", {s.trace_id: s for s in subs}, config=cfg)
    assert len(tasks) == n and all("judge" not in json.dumps(t) for t in tasks)
    with pytest.raises(LeakageError, match="prohibited for research role natural_final_evaluation"):
        plan_human_workflow({"calibration": [s for s in world.subs
                                             if s.revised_subject.research_role == "natural_final_evaluation"]},
                            n_participants=2, seed=3, rubric_version="r", provenance=mf.PROV,
                            purposes={"calibration": ("shared", 1)})


def test_m6_readiness_refuses_scientific_operations():
    from selfcorr.research.readiness import m6_readiness, require_m6_operation
    require_m6_operation("offline_annotation_integration", namespace="test", synthetic=True)
    for op in ("production_annotation", "human_annotation_campaign", "supervised_corpus_release",
               "activation_release_execution", "sae_training"):
        with pytest.raises(SafetyGateError, match="refused in M6"):
            require_m6_operation(op, namespace="test", synthetic=True)
        assert m6_readiness(op)["ready"] is False
    with pytest.raises(SafetyGateError, match="no paid service"):
        require_m6_operation("offline_annotation_integration", namespace="test", synthetic=True, paid_service=True)


def _human_world(world, tok, tmp_path):
    from datetime import datetime, timedelta, timezone
    from selfcorr.annotation.human.adjudication import adjudicate, find_disagreements
    from selfcorr.annotation.human.tasks import TaskConfig, submission_from_response, task_id_for
    from selfcorr.annotation.human_workflow import plan_human_workflow, revised_item
    from selfcorr.contracts.human_validation import HumanResponse
    s = next(x for x in world.subs if mf.TEXT_CORRECTION in x.generated_text)
    rubric = run_config().rubric_version
    plan, _ = plan_human_workflow({"development": [s]}, n_participants=2, seed=1, rubric_version=rubric,
                                  provenance=mf.PROV, purposes={"development": ("paired", 1)})
    # M6.1 (D-270): M6 planned "acceptance" work on this TRAINING trace, which D-161 prohibits (independent
    # acceptance is protected from classifier training); judge development on training traces is compatible.
    cfg = TaskConfig(rubric_version=rubric)
    item = revised_item(s, MOCK_CORRECT)
    evs, rels = mf.correction_events()
    t0 = datetime(2026, 12, 1, tzinfo=timezone.utc)

    def submit(who, events):
        a = plan.for_participant(who)[0]
        out = json.loads(judge_json(events, rels))
        resp = HumanResponse(task_id=task_id_for(a), participant_id=who, rubric_version=rubric, started_at=t0,
                             submitted_at=t0 + timedelta(minutes=5), active_seconds=300.0, output=out)
        return submission_from_response(resp, plan=plan, item=item, config=cfg, provenance=mf.PROV,
                                        adapter=mf.adapter_for(tok))
    a = submit("P01", evs)
    b = submit("P02", evs[:4] + [{**evs[4], "kind": "failed_recovery"}])  # independent, different judgement
    dis = find_disagreements([a, b])
    res = [{"disagreement_id": d["disagreement_id"], "decision": "adopt_one", "adopted_submission_id": a.submission_id,
            "reviewer_comment": "segment shows the repair", "mathematical_justification": "3 + 4 = 7 repairs 8"}
           for d in dis]
    adj = adjudicate([a, b], plan_id=plan.plan_id, resolutions=res, adjudicators=["P03"], item=item, config=cfg,
                     completed_at=t0 + timedelta(hours=1), provenance=mf.PROV, adopt_submission_id=a.submission_id,
                     adapter=mf.adapter_for(tok))
    return s, a, b, dis, adj


def test_independent_human_judgements_adjudication_enter_history(world, tok, tmp_path):
    s, a, b, dis, adj = _human_world(world, tok, tmp_path)
    assert a.participant_id != b.participant_id and a.annotation.revised_subject == s.revised_subject
    assert dis and adj.outcome == "resolved" and adj.trace_id == s.trace_id
    hist = AnnotationHistoryStore(tmp_path / "h")
    annotate_accepted(hist, _items([s]), config=run_config(), backend=_backend([s]), provenance=mf.PROV,
                      adapter=mf.adapter_for(tok))
    v = record_adjudicated(hist, adj, s, submissions=[a, b], provenance=mf.PROV)
    assert v.source == "human_adjudication" and v.basis_id == adj.adjudication_id
    assert hist.adjudication(adj.adjudication_id) == adj                 # durable evidence in the history
    sel = select_authoritative(hist, [s.trace_id], acceptance=mf.FIXTURE_ACCEPTANCE, release_label="h", provenance=mf.PROV)
    assert sel.version_for(s.trace_id) == v.annotation_version_id      # adjudication preferred, judge kept
    assert len(hist.versions_for(s.trace_id)) == 2
    hist.close()


@pytest.mark.usefixtures("needs_numpy")
def test_acceptance_items_never_share_groups_with_development():
    from selfcorr.annotation.human_workflow import plan_human_workflow
    from selfcorr.errors import LeakageError
    def subj(i, g):
        return SimpleNamespace(trace_id=f"rtrace_{i:024x}",
                               revised_subject=SimpleNamespace(research_role="training", leakage_group_id=g))
    pools = {"development": [subj(1, "lg_a"), subj(2, "lg_b")], "acceptance": [subj(3, "lg_a"), subj(4, "lg_c")]}
    with pytest.raises(LeakageError, match="acceptance shares problem groups with development"):
        plan_human_workflow(pools, n_participants=2, seed=1, rubric_version="r", provenance=mf.PROV,
                            purposes={"development": ("paired", 1), "acceptance": ("paired", 1)})


def test_no_circular_readiness_prerequisites():
    from selfcorr.contracts.operation_readiness import OPERATION_GATES

    def closure(op, seen=None):
        seen = set() if seen is None else seen
        for p in OPERATION_GATES[op].prerequisites:
            if p not in seen:
                seen.add(p)
                closure(p, seen)
        return seen
    assert "independent_judge_acceptance" not in closure("pilot_2k")   # the pilot that validates the judge
    assert "pilot_2k" not in closure("human_annotation_calibration")
    for op in OPERATION_GATES:
        assert op not in closure(op)
