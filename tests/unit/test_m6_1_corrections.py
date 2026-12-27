"""M6.1: regression tests for the independent-review corrections C1-C8 (offline; scripted generator, scripted judge,
random-weight tiny tokenizer/model, synthetic tensors). Each test names the finding it closes."""

from __future__ import annotations

import shutil
import sqlite3
from datetime import datetime, timedelta, timezone
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

from selfcorr.activations.store.retention_plan import ObligationLedger
from selfcorr.annotation.judges import ScriptedJudgeBackend
from selfcorr.annotation.pipeline import AnnotationContext
from selfcorr.annotation.revised import (AnnotationHistoryStore, AnnotationItem, accepted_subject, annotate_accepted,
                                         select_authoritative)
from selfcorr.contracts.positions import PositionSet
from selfcorr.contracts.retention_obligations import LayerScope
from selfcorr.generation.models import tiny_tokenizer
from selfcorr.generation.natural import run_collection
from selfcorr.storage.evidence_index import Entry, EvidenceIndex, IndexInconsistent
from selfcorr.testing.annotation_fixtures import MOCK_CORRECT, judge_json, run_config

if find_spec("numpy"):  # reached through the dedup engine: tests that use these ask for needs_numpy
    import selfcorr.testing.generation_fixtures as gf
    from selfcorr.testing import m6_fixtures as mf

CAP = "cap_" + "1" * 24
T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def tok(needs_models):
    return tiny_tokenizer()


@pytest.fixture(scope="module")
def world(tmp_path_factory, tok):
    root = tmp_path_factory.mktemp("m61")
    pool = gf.fixture_pool(root / "pool")
    auth, env, ex, store, asg = mf.scripted_collection(root / "auth", pool, tok)
    assert run_collection(store, env, asg).accepted == len(asg)
    subs = [accepted_subject(store, a, pool, render=env.render) for a in asg]
    return SimpleNamespace(root=root, pool=pool, env=env, store=store, asg=asg, subs=subs, tok=tok)


def _backend(subs):
    evs, rels = mf.correction_events()
    return ScriptedJudgeBackend({s.trace_id: judge_json(evs, rels) if mf.TEXT_CORRECTION in s.generated_text
                                 else judge_json() for s in subs})


def _annotated(world, root):
    h = AnnotationHistoryStore(root)
    annotate_accepted(h, [AnnotationItem(s, AnnotationContext(s.problem_text, MOCK_CORRECT)) for s in world.subs],
                      config=run_config(), backend=_backend(world.subs), provenance=mf.PROV,
                      adapter=mf.adapter_for(world.tok))
    return h


def _ledger_with_obligation(root):
    led = ObligationLedger(root)
    ev = led.open(capture_manifest_id=CAP, logical_content_sha256="2" * 64, purpose="pending_annotation",
                  reference="r", scope=[LayerScope(layer=0, positions=PositionSet.span(0, 4))], at=T0)
    return led, ev


# ============================================================================== C1 authoritative index completeness


def test_c1_alias_row_cannot_be_inserted_or_survive_reopen(tmp_path):
    (tmp_path / "ev").mkdir()
    idx = EvidenceIndex(tmp_path, tmp_path / "i.sqlite")
    data = b'{"k": 1}'
    import hashlib
    sha = hashlib.sha256(data).hexdigest()
    idx.publish(Entry("thing", "k1", "ev/k1.json", sha), lambda: (tmp_path / "ev" / "k1.json").write_bytes(data))
    with pytest.raises(sqlite3.IntegrityError):          # one evidence file, one canonical identity
        idx._q("INSERT INTO entries (kind, key, relpath, sha256) VALUES (?,?,?,?)", ("thing", "alias", "ev/k1.json",
                                                                                    sha))
    idx.close()
    db = sqlite3.connect(tmp_path / "i.sqlite")          # an index written without the constraint (M6 format)
    db.execute("DROP INDEX entries_relpath_unique")
    db.execute("INSERT INTO entries (kind, key, relpath, sha256) VALUES ('thing', 'alias', 'ev/k1.json', ?)", (sha,))
    db.commit()
    db.close()
    with pytest.raises(IndexInconsistent, match="alias"):
        EvidenceIndex(tmp_path, tmp_path / "i.sqlite")


def test_c1_verify_reports_alias_and_phantom_rows_by_reverse_canonical_matching(tmp_path):
    import hashlib
    (tmp_path / "ev").mkdir()
    idx = EvidenceIndex(tmp_path, tmp_path / "i.sqlite")
    idx._q("DROP INDEX entries_relpath_unique")          # isolate verify() from the constraint
    data = b'{"k": 1}'
    sha = hashlib.sha256(data).hexdigest()
    idx.publish(Entry("thing", "k1", "ev/k1.json", sha), lambda: (tmp_path / "ev" / "k1.json").write_bytes(data))

    def enum():
        yield Entry("thing", "k1", "ev/k1.json", sha)
    assert idx.verify(enum) == {"evidence_items": 1, "index_rows": 1}
    idx._q("INSERT INTO entries (kind, key, relpath, sha256) VALUES ('thing', 'alias', 'ev/k1.json', ?)", (sha,))
    idx._q("INSERT INTO entries (kind, key, relpath, sha256) VALUES ('thing', 'ghost', 'ev/none.json', ?)", (sha,))
    with pytest.raises(IndexInconsistent) as exc:
        idx.verify(enum)
    text = "\n".join(exc.value.problems)
    assert "thing/alias" in text and "alias or stale row" in text
    assert "thing/ghost" in text and "phantom" in text

    def twice():                                         # two evidence items claiming one identity
        yield Entry("thing", "k1", "ev/k1.json", sha)
        yield Entry("thing", "k1", "ev/k1b.json", sha)
    with pytest.raises(IndexInconsistent, match="two evidence items claim"):
        idx.verify(twice)
    idx.close()


def test_c1_lost_annotation_index_is_rebuilt_and_never_conceals_versions(world, tmp_path):
    h = _annotated(world, tmp_path / "ann")
    s = world.subs[0]
    before = [v.annotation_version_id for v in h.versions_for(s.trace_id)]
    assert before
    h.close()
    shutil.rmtree(tmp_path / "ann" / "index")
    h2 = AnnotationHistoryStore(tmp_path / "ann")
    try:
        assert h2.session_report["rebuild_reason"] == "index_missing"
        assert [v.annotation_version_id for v in h2.versions_for(s.trace_id)] == before
        # no repeated work: annotating again finds the existing request/version for the same basis
        rep = annotate_accepted(h2, [AnnotationItem(s, AnnotationContext(s.problem_text, MOCK_CORRECT))],
                                config=run_config(), backend=_backend(world.subs), provenance=mf.PROV,
                                adapter=mf.adapter_for(world.tok))
        assert [v.annotation_version_id for v in h2.versions_for(s.trace_id)] == before
        assert rep is not None
    finally:
        h2.close()


def test_c1_stale_annotation_index_fails_closed_until_explicit_repair(world, tmp_path):
    h = _annotated(world, tmp_path / "ann")
    h.close()
    db = sqlite3.connect(tmp_path / "ann" / "index" / "annotation_index.sqlite")
    db.execute("DELETE FROM entries WHERE kind='version'")       # clean session, rows silently missing
    db.commit()
    db.close()
    with pytest.raises(IndexInconsistent, match="no index row"):
        AnnotationHistoryStore(tmp_path / "ann")
    h2 = AnnotationHistoryStore(tmp_path / "ann", repair_index=True)
    try:
        assert h2.session_report["rebuild_reason"] == "explicit_repair"
        assert h2.versions_for(world.subs[0].trace_id)
    finally:
        h2.close()


def test_c1_misnamed_record_is_conflicting_evidence(world, tmp_path):
    h = _annotated(world, tmp_path / "ann")
    v = h.versions_for(world.subs[0].trace_id)[0]
    h.close()
    src = tmp_path / "ann" / "versions" / f"{v.annotation_version_id}.json"
    shutil.copy(src, src.with_name("annver_" + "0" * 24 + ".json"))
    with pytest.raises(IndexInconsistent, match="differs from its file name"):
        AnnotationHistoryStore(tmp_path / "ann")


@pytest.mark.parametrize("damage", ["lost_index", "missing_rows_clean_session"])
def test_c1_obligation_index_damage_never_hides_an_active_obligation(damage, tmp_path):
    led, ev = _ledger_with_obligation(tmp_path / "obl")
    led.close_ledger()
    if damage == "lost_index":
        shutil.rmtree(tmp_path / "obl" / "index")
        led2 = ObligationLedger(tmp_path / "obl")
        assert led2.session_report["rebuild_reason"] == "index_missing"
    else:
        db = sqlite3.connect(tmp_path / "obl" / "index" / "obligations.sqlite")
        db.execute("DELETE FROM entries")
        db.commit()
        db.close()
        with pytest.raises(IndexInconsistent):
            ObligationLedger(tmp_path / "obl")
        led2 = ObligationLedger(tmp_path / "obl", repair_index=True)
    try:
        assert [o.obligation_id for o in led2.active_for(CAP)] == [ev.obligation_id]
    finally:
        led2.close_ledger()


def test_c1_interrupted_obligation_publication_is_reconciled_on_open(tmp_path):
    class Crash(Exception):
        pass

    def fault(stage):
        if stage == "after_evidence":
            raise Crash
    led = ObligationLedger(tmp_path / "obl", fault=fault)
    with pytest.raises(Crash):
        led.open(capture_manifest_id=CAP, logical_content_sha256="2" * 64, purpose="pending_annotation",
                 reference="r", scope=[LayerScope(layer=0, positions=PositionSet.span(0, 4))], at=T0)
    led.index.close()                                    # died without ending the session
    led2 = ObligationLedger(tmp_path / "obl")
    try:
        assert led2.session_report["unclean_previous_session"]
        assert led2.session_report["reconciled"]["applied"]
        assert len(led2.active_for(CAP)) == 1
    finally:
        led2.close_ledger()


# ============================================================================== C2 authoritative eligibility

LAYERS = [0, 2]
CFG = {"derivation_version": "probe-label-derivation-v2", "anchors": {"kind": "segment_end"},
       "tasks": [{"task": "P1", "horizons_tokens": [64]}, {"task": "P2"},
                 {"task": "P3", "horizons_tokens": [64], "include_suspicion": False},
                 {"task": "P4", "horizons_tokens": [64]}, {"task": "P5", "horizons_tokens": [64]}],
       "include_incomplete_traces": True}


@pytest.fixture(scope="module")
def elig_world(world, tmp_path_factory):
    from selfcorr.annotation.causal_boundaries import fixed_interval_anchor_set
    h = _annotated(world, tmp_path_factory.mktemp("m61_elig") / "ann")
    sel = select_authoritative(h, [s.trace_id for s in world.subs], acceptance=mf.FIXTURE_ACCEPTANCE, release_label="m61", provenance=mf.PROV)
    anchors = {s.trace_id: fixed_interval_anchor_set(s, trace_sha256=s.revised_subject.trace_sha256, interval=3)
               for s in world.subs}
    yield SimpleNamespace(hist=h, sel=sel, anchors=anchors)
    h.close()


def _span_av(s, layers=LAYERS):
    P = len(s.prompt_token_ids)
    return mf.Availability(s.trace_id, {L: PositionSet.span(P, P + s.processed_generated_tokens) for L in layers})


def _corr(world):
    return next(x for x in world.subs if mf.TEXT_CORRECTION in x.generated_text)


def _el(world, ew, s, **kw):
    from selfcorr.annotation.labels import load_label_config
    from selfcorr.annotation.revised import selected_binding
    from selfcorr.research.eligibility import task_eligibility
    binding = selected_binding(ew.hist, ew.sel, s.trace_id)
    binding.update(kw.pop("binding", {}))
    av = kw.pop("av", _span_av(s))
    kw.setdefault("verification", av)
    kw.setdefault("storage_record", av.storage_record(s))
    if isinstance(kw["verification"], mf.Availability):     # M6.2 (D-272): its real synthetic checkpoint
        kw["verification"] = kw["verification"].verification(s)
    return task_eligibility(subject=s, anchor_set=kw.pop("anchor_set", ew.anchors[s.trace_id]),
                            label_config=load_label_config(CFG), provenance=kw.pop("provenance", mf.PROV), **binding,
                            required_layers=kw.pop("required_layers", LAYERS), **kw)


def test_c2_baseline_is_primary_and_binds_annotation_content(world, elig_world):
    e = _el(world, elig_world, _corr(world))
    # M6.2 (D-272): the synthetic stand-in is recorded honestly as synthetic_fixture (M6.1 called it verified_current)
    assert e.scope == "primary" and e.availability_basis == "synthetic_fixture" and e.capture_status == "complete"
    assert e.verified_at is not None and e.verification_id
    v = elig_world.hist.version(e.annotation_version_id)
    assert e.annotation_sha256 == v.annotation_sha256


def test_c2_annotation_of_another_version_or_trace_is_refused(world, elig_world):
    from selfcorr.contracts.trace_annotation import TraceAnnotation
    from selfcorr.errors import ConfigError
    a, b = world.subs[0], world.subs[1]
    other_v = elig_world.hist.version(elig_world.sel.version_for(b.trace_id))
    with pytest.raises(ConfigError, match="not the one the selection chose"):
        _el(world, elig_world, a, binding={"annotation_version": other_v})
    with pytest.raises(ConfigError, match="disagrees"):
        _el(world, elig_world, a, annotation_version_id=other_v.annotation_version_id)
    v = elig_world.hist.version(elig_world.sel.version_for(a.trace_id))
    altered = TraceAnnotation.from_dict({**v.annotation, "review_status": "needs_review"})
    with pytest.raises(ConfigError, match="not the content of the selected version"):
        _el(world, elig_world, a, binding={"annotation": altered})
    with pytest.raises(ConfigError, match="selection that chose it"):
        _el(world, elig_world, a, binding={"annotation_selection": None})


def test_c2_partial_capture_never_primary_even_when_storage_complete(world, elig_world):
    s = _corr(world)
    av = _span_av(s)
    e = _el(world, elig_world, s, av=av, storage_record=av.storage_record(s, capture_status="incomplete"))
    assert e.scope == "auxiliary_partial" and "capture incomplete" in e.reason
    P = len(s.prompt_token_ids)
    short = {L: PositionSet.span(P, P + s.processed_generated_tokens - 1) for L in LAYERS}
    av2 = mf.Availability(s.trace_id, short)                # everything captured was stored ("complete" storage)
    e2 = _el(world, elig_world, s, av=av2, storage_record=av2.storage_record(s))
    assert e2.scope == "auxiliary_partial" and "not captured" in e2.reason
    # M6.2 (D-272): a verification without the storage record it verifies is refused (M6.1: auxiliary_partial)
    from selfcorr.errors import ConfigError
    with pytest.raises(ConfigError, match="applied through the storage record"):
        _el(world, elig_world, s, storage_record=None)
    e4 = _el(world, elig_world, s, required_layers=[0, 2, 3])
    assert e4.scope == "auxiliary_partial" and "required layer 3 was not captured" in e4.reason


def test_c2_storage_and_verification_must_be_the_same_artifact(world, elig_world):
    from selfcorr.errors import ConfigError
    s = world.subs[0]
    av = _span_av(s)
    rec = av.storage_record(s)
    other = _span_av(s)
    other.storage_record_id = "astor_" + "9" * 24
    with pytest.raises(ConfigError, match="another storage artifact"):
        _el(world, elig_world, s, verification=other, storage_record=rec)
    other2 = _span_av(s)
    other2.logical_content_sha256 = "9" * 64
    with pytest.raises(ConfigError, match="different logical content"):
        _el(world, elig_world, s, verification=other2, storage_record=rec)
    hist_only = _el(world, elig_world, s, verification=None, storage_record=rec)
    assert hist_only.availability_basis == "historical_storage_record"
    assert hist_only.scope == "activation_unverified"                 # M6.2 (D-272): never current availability
    sub = _span_av(s)
    sub.representation, sub.source_record_id = "verified_subset", rec.storage_record_id
    sub.storage_record_id, sub.logical_content_sha256 = "astor_" + "8" * 24, "8" * 64
    # M6.2 (D-272): a synthetic checkpoint stays synthetic_fixture even for a subset (M6.1: retained_subset); the
    # real subset path is covered by test_m6_2_corrections::test_r1_real_retained_subset_*
    assert _el(world, elig_world, s, verification=sub, storage_record=rec).availability_basis == "synthetic_fixture"
    sub.source_record_id = "astor_" + "7" * 24
    with pytest.raises(ConfigError, match="source-linked evidence"):
        _el(world, elig_world, s, verification=sub, storage_record=rec)


def test_c2_anchor_accounting_must_match_the_trace(world, elig_world):
    from selfcorr.contracts.causal_positions import AnchorSetRecord
    from selfcorr.errors import ConfigError
    s = world.subs[0]
    a = elig_world.anchors[s.trace_id]
    bad = AnchorSetRecord.model_construct(**{**dict(a), "prompt_token_count": a.prompt_token_count + 1})
    with pytest.raises(ConfigError, match="processed-token accounting"):
        _el(world, elig_world, s, anchor_set=bad)


def test_c2_unavailable_positions_keep_semantic_labels_and_evidence(world, elig_world):
    s = _corr(world)
    e = _el(world, elig_world, s, verification=None, storage_record=None)
    assert e.scope == "auxiliary_partial"
    for c in e.cells:
        assert c.positive.is_empty and c.negative.is_empty
        kept = PositionSet.empty()
        for v in c.unavailable_by_state.values():
            kept = kept.union(v)
        assert kept == c.activation_unavailable
        assert all(not x.available for x in c.evidence)
    p3 = e.cell("P3", 64)
    assert "positive" in p3.unavailable_by_state                 # a positive label survives unavailability
    pos = [x for x in p3.evidence if x.semantic_state == "positive"]
    assert pos and all(x.target_event_ids and x.window_status for x in pos)
    neg = [x for c in e.cells for x in c.evidence if x.semantic_state == "negative"]
    assert neg and any(x.subtype or x.window_status for x in neg)


def test_c2_eligibility_id_binds_every_consequential_input(world, elig_world):
    s = _corr(world)
    av = _span_av(s)
    base = _el(world, elig_world, s, av=av)
    ids = {base.eligibility_id}
    variants = [dict(av=av, storage_record=av.storage_record(s, capture_status="incomplete")),
                dict(av=av, verification=None),
                dict(av=av, required_layers=[0])]
    for kw in variants:
        ids.add(_el(world, elig_world, s, **kw).eligibility_id)
    assert len(ids) == 1 + len(variants)


# ============================================================================== C3 lifecycle

def _member(trace, group, role, cq):
    return SimpleNamespace(trace_id=trace, leakage_group_id=group, research_role=role, canonical_question_id=cq)


def _m1_world():
    from tests.unit.test_m1_1_corrections import _assignments, _entry, _manifest, _partition
    from tests.unit.test_m1_pool_roles import CQ1, CQ3, G1, G34, _release
    return SimpleNamespace(_assignments=_assignments, _entry=_entry, _manifest=_manifest, _partition=_partition,
                           CQ1=CQ1, CQ3=CQ3, G1=G1, G34=G34, rel=_release())


@pytest.mark.parametrize("kind,lifecycle,g1_roles", [
    ("natural_training", "rare_event_challenge", ("training",)),
    ("development_validation", "judge_development", ("development_validation",)),
])
def test_c3_undecided_pairs_refuse_with_authoritative_exposure(kind, lifecycle, g1_roles):
    from selfcorr.research.populations import LifecycleExposure, PopulationRefused, check_lifecycle
    w = _m1_world()
    part = w._partition([w._entry("x", lifecycle, group=w.G1)], release_id=w.rel.release_id)
    m = w._manifest(w.rel, w._assignments(g1_roles=g1_roles, g1_life=[lifecycle]), [part])
    ex = LifecycleExposure.from_manifest(m, [part])
    assert ex.scientific and ex.groups[w.G1] == {lifecycle}
    role = "training" if kind == "natural_training" else "development_validation"
    with pytest.raises(PopulationRefused, match="undecided"):
        check_lifecycle(kind, [_member("rtrace_" + "1" * 24, w.G1, role, w.CQ1)], ex)


def test_c3_acceptance_group_in_natural_final_evaluation_is_undecided_and_refused():
    from selfcorr.research.populations import LifecycleExposure, PopulationRefused, check_lifecycle
    w = _m1_world()
    m = w._manifest(w.rel, w._assignments())
    ex = LifecycleExposure.unvalidated_fixture(m, reason="pair test", exposure={w.G34: {"independent_acceptance"}})
    with pytest.raises(PopulationRefused, match="undecided"):
        check_lifecycle("natural_final_evaluation", [_member("rtrace_" + "2" * 24, w.G34, "natural_final_evaluation",
                                                             w.CQ3)], ex)


def test_c3_missing_lifecycle_evidence_is_not_established_absence():
    from selfcorr.research.populations import LifecycleExposure, PopulationRefused, check_lifecycle
    w = _m1_world()
    m = w._manifest(w.rel, w._assignments())                      # no partition bound
    with pytest.raises(PopulationRefused, match="not established"):
        LifecycleExposure.from_manifest(m, [])
    with pytest.raises(PopulationRefused, match="bare mapping"):
        check_lifecycle("natural_training", [], {})
    part = w._partition([], release_id=w.rel.release_id)          # bound, complete, no exposure: established absence
    m2 = w._manifest(w.rel, w._assignments(), [part])
    ex = LifecycleExposure.from_manifest(m2, [part])
    check_lifecycle("natural_training", [_member("rtrace_" + "1" * 24, w.G1, "training", w.CQ1)], ex)
    with pytest.raises(PopulationRefused, match="not a leakage group"):
        check_lifecycle("natural_training", [_member("rtrace_" + "1" * 24, "lgrp_" + "f" * 24, "training", w.CQ1)],
                        ex)


def test_c3_membership_is_validated_against_the_manifest():
    from selfcorr.research.populations import LifecycleExposure, PopulationRefused, check_membership
    w = _m1_world()
    m = w._manifest(w.rel, w._assignments())
    ex = LifecycleExposure.unvalidated_fixture(m, reason="membership test")
    ok = _member("rtrace_" + "1" * 24, w.G1, "training", w.CQ1)
    check_membership([ok], ex, role_manifest_id=m.manifest_id)
    for bad, msg in ((_member(ok.trace_id, w.G1, "natural_final_evaluation", w.CQ1), "not assigned"),
                     (_member(ok.trace_id, w.G1, "training", w.CQ3), "not a member"),
                     (_member(ok.trace_id, "lgrp_" + "f" * 24, "training", w.CQ1), "not in role manifest")):
        with pytest.raises(PopulationRefused, match=msg):
            check_membership([bad], ex, role_manifest_id=m.manifest_id)
    with pytest.raises(PopulationRefused, match="one accepted trace per canonical question"):
        check_membership([ok, _member("rtrace_" + "9" * 24, w.G1, "training", w.CQ1)], ex,
                         role_manifest_id=m.manifest_id)
    with pytest.raises(PopulationRefused, match="bound to"):
        check_membership([ok], ex, role_manifest_id="rolemf_" + "0" * 24)


def test_c3_balanced_definition_is_frozen_and_cannot_be_reused_for_another(world, elig_world):
    from selfcorr.errors import ConfigError
    from selfcorr.research.populations import (PopulationRefused, balanced_final_evaluation,
                                               freeze_balanced_policy, natural_population)
    els = [_el(world, elig_world, s) for s in world.subs]
    nfe = [e for e in els if e.research_role == "natural_final_evaluation"]
    rm = mf.role_manifest(world.root / "pool")
    ex = mf.fixture_exposure(world.root / "pool")
    kw = dict(role_manifest_id=rm.manifest_id, dedup_release_id=rm.dedup_release_id, provenance=mf.PROV,
              lifecycle_exposure=ex, frozen_at=T0)
    parent = natural_population("natural_final_evaluation", nfe, **kw)
    cls = sorted({e.quota_class for e in nfe})[0]
    fz = dict(parent_manifest=rm, label_source="rubric-v1", seed=3, policy_id="bfe", policy_version="v1",
              provenance=mf.PROV, frozen_at=T0)
    stage = freeze_balanced_policy(parent_population=parent, quotas={cls: 1}, **fz)
    assert "+def." in stage.selection_policy.policy_version
    other = freeze_balanced_policy(parent_population=parent, quotas={cls: 2}, **fz)
    assert other.population_id != stage.population_id                       # the definition is in the identity
    for q in ({cls: 2}, {cls: 1, "other_class": 1}):
        with pytest.raises(PopulationRefused, match="differs from the one frozen"):
            balanced_final_evaluation(stage, parent, nfe, parent_manifest=rm, quotas=q, provenance=mf.PROV,
                                      lifecycle_exposure=ex, frozen_at=T0)
    smaller = natural_population("natural_final_evaluation", nfe[:-1], **kw)   # another parent definition
    with pytest.raises(PopulationRefused, match="differs from the one frozen"):
        balanced_final_evaluation(stage, smaller, nfe, parent_manifest=rm, quotas={cls: 1}, provenance=mf.PROV,
                                  lifecycle_exposure=ex, frozen_at=T0)
    with pytest.raises(ConfigError, match="positive integers"):
        freeze_balanced_policy(parent_population=parent, quotas={cls: 0.5}, **fz)
    d, rec = balanced_final_evaluation(stage, parent, nfe, parent_manifest=rm, quotas={cls: 1}, provenance=mf.PROV,
                                       lifecycle_exposure=ex, frozen_at=T0)
    assert rec.policy.params["definition_sha256"] and rec.independent_of_parent is False


# ============================================================================== C4 natural SAE frame

def _frame_kw(world, frame="complete_trace_core"):
    return dict(layers=LAYERS, provenance=mf.PROV, lifecycle_exposure=mf.fixture_exposure(world.root / "pool"),
                definition=mf.frame_definition(world.root / "pool", world.env.protocol.protocol_id, LAYERS,
                                               frame=frame))


def _fi(world, s, src):
    from selfcorr.research.reservoir import frame_item
    a = next(a for a in world.asg if a.assignment_id == s.revised_subject.collection_assignment_id)
    if isinstance(src, mf.Availability):                     # M6.2 (D-272): its real synthetic checkpoint
        src = src.verification(s)
    return frame_item(s, src, LAYERS, assignment=a)


def _train(world):
    return [s for s in world.subs if s.revised_subject.research_role == "training"]


def test_c4_identical_repeat_is_counted_once_and_conflict_refused(world):
    from selfcorr.errors import ConfigError
    from selfcorr.research.reservoir import build_reservoir
    train = _train(world)
    frame = [_fi(world, s, _span_av(s)) for s in train]
    kw = _frame_kw(world, "available_positions")
    a = build_reservoir(frame, capacity=3, salt="s", **kw)
    b = build_reservoir(frame + frame[:1], capacity=3, salt="s", **kw)
    assert (a.inclusion_probability, a.reservoir_id, a.frame_sha256) == \
        (b.inclusion_probability, b.reservoir_id, b.frame_sha256)
    assert b.population_policy.params["frame_counts"]["duplicate_offers"] == 1
    assert a.frame_traces == b.frame_traces == len(train)
    with pytest.raises(ConfigError, match="conflicting frame items"):
        build_reservoir(frame + [_fi(world, train[0], None)], capacity=3, salt="s", **kw)


def test_c4_enriched_or_foreign_items_are_outside_the_natural_frame(world):
    from dataclasses import replace
    from selfcorr.errors import ConfigError
    from selfcorr.research.reservoir import build_reservoir
    s = _train(world)[0]
    it = _fi(world, s, _span_av(s))
    kw = _frame_kw(world)
    with pytest.raises(ConfigError, match="initial round"):
        build_reservoir([replace(it, round_kind="adaptive")], capacity=2, salt="s", **kw)
    with pytest.raises(ConfigError, match="role manifest and protocol"):
        build_reservoir([replace(it, protocol_id="other")], capacity=2, salt="s", **kw)
    with pytest.raises(ConfigError, match="other layers"):
        build_reservoir([replace(it, layers=(0,))], capacity=2, salt="s", **kw)


def test_c4_complete_trace_core_is_annotation_free_and_reports_noncore(world):
    from selfcorr.research.reservoir import build_reservoir
    train = _train(world)
    P0 = len(train[0].prompt_token_ids)
    partial = _span_av(train[0])
    partial.stored[2] = partial.stored[2].difference(PositionSet.span(P0, P0 + 2))
    frame = [_fi(world, train[0], partial)] + [_fi(world, s, _span_av(s)) for s in train[1:]]
    rec = build_reservoir(frame, capacity=50, salt="s", **_frame_kw(world))
    c = rec.population_policy.params["frame_counts"]
    complete = [it for it in frame[1:] if it.complete_trace]
    assert c["core_traces"] == len(complete) and c["noncore_partial_availability"] >= 1
    assert all(e.trace_id != train[0].trace_id for e in rec.entries)          # non-core never sampled
    if c["core_positions"]:
        assert rec.inclusion_probability == pytest.approx(min(1.0, 50 / c["core_positions"]))
    assert rec.frame_traces == len(train)                                     # missingness kept in the frame


# ============================================================================== C5 adequacy and resources

def _stub(i, scope="primary", pos=(), neg=(), eid=None, group=None, cq=None, trace=None):
    from selfcorr.contracts.research import TaskCell
    c = TaskCell(task="P3", horizon_tokens=32, positive=PositionSet.of(pos), negative=PositionSet.of(neg))
    return SimpleNamespace(trace_id=trace or f"rtrace_{i:024x}", scope=scope, leakage_group_id=group or f"lg{i}",
                           canonical_question_id=cq or f"cq{i}", research_role="training",
                           eligibility_id=eid or f"telig_{i:024x}",
                           cell=lambda t, h=None, c=c: c if (t, h) == ("P3", 32) else None, cells=[c])


@pytest.mark.parametrize("bad,msg", [({"P3@32": {}}, "empty adequacy threshold"), ({}, "at least one task cell"),
                                     ({"P3@32": {"pending_traces": 1}}, "unknown adequacy threshold"),
                                     ({"P3@32": {"traces_with_positive": 0}}, "positive integer"),
                                     ({"P3@32": {"traces_with_positive": 1.5}}, "positive integer"),
                                     ({"P3@32": {"traces_with_positive": True}}, "positive integer"),
                                     ({"P9": {"traces_with_positive": 1}}, "not a measured task cell")])
def test_c5_meaningless_adequacy_policies_are_refused(bad, msg):
    from selfcorr.errors import ConfigError
    from selfcorr.research.rounds import measure_adequacy
    with pytest.raises(ConfigError, match=msg):
        measure_adequacy([], [("P3", 32)], thresholds=bad)


def test_c5_repeated_eligibility_counts_once_and_versions_conflict():
    from selfcorr.errors import ConfigError
    from selfcorr.research.rounds import measure_adequacy
    e = _stub(1, pos=[3], neg=[4])
    (c,) = measure_adequacy([e, e, e], [("P3", 32)])
    assert (c.traces_with_positive, c.positive_positions, c.primary_traces) == (1, 1, 1)
    with pytest.raises(ConfigError, match="two eligibility versions"):
        measure_adequacy([e, _stub(1, pos=[3], eid="telig_" + "f" * 24)], [("P3", 32)])
    (d,) = measure_adequacy([_stub(1, pos=[3], group="g", cq="q"), _stub(2, pos=[5], group="g", cq="q2"),
                             _stub(3, neg=[1], group="h", cq="q")], [("P3", 32)])
    assert (d.traces_with_positive, d.leakage_groups_with_positive, d.questions_with_positive,
            d.leakage_groups_with_negative, d.questions_with_negative, d.anchors) == (2, 1, 2, 1, 1, 3)


def test_c5_completion_order_does_not_change_adequacy():
    from selfcorr.research.rounds import measure_adequacy
    els = [_stub(i, pos=[i % 4], neg=[10 + i]) for i in range(8)]
    a = measure_adequacy(els, [("P3", 32)], thresholds={"P3@32": {"traces_with_positive": 3}})
    b = measure_adequacy(list(reversed(els)), [("P3", 32)], thresholds={"P3@32": {"traces_with_positive": 3}})
    assert a == b


@pytest.mark.usefixtures("needs_numpy")
def test_c5_incomplete_round_cannot_establish_adequacy():
    from selfcorr.contracts.research import CollectionRoundRecord
    from selfcorr.research.rounds import decide_round, measure_adequacy
    (c,) = measure_adequacy([_stub(1, pos=[3])], [("P3", 32)], thresholds={"P3@32": {"traces_with_positive": 1}})
    kw = dict(protocol_id="p", round_index=0, assignment_ids=["a"], admitted=1, accepted=1, adequacy=[c],
              provenance=mf.PROV, remaining_assignments=3, decided_at=T0)
    r = decide_round(pending_annotation=2, outstanding={"pending_annotation": 2}, **kw)
    assert (r.decision, r.stop_reason) == ("pause", "round_incomplete")
    with pytest.raises(ValueError, match="incomplete round"):
        CollectionRoundRecord.model_validate({**r.model_dump(mode="json"), "decision": "stop",
                                              "stop_reason": "adequacy_met"})
    assert decide_round(pending_annotation=0, outstanding={}, **kw).stop_reason == "adequacy_met"


def test_c5_completed_work_stays_committed_against_the_storage_bound():
    from selfcorr.errors import ConfigError
    from selfcorr.research.rounds import StorageReservation
    s = StorageReservation(100, 60)
    assert s.reserve("t1") is None
    s.commit("t1", 60)                                       # the trace's bytes are on disk now
    assert "resource_exhausted" in s.reserve("t2")           # 60 committed + 60 > 100
    assert s.state()["committed"] == {"storage_bytes": 60} and s.state()["outstanding"] == {"storage_bytes": 0}
    s2 = StorageReservation(100, 30, committed_bytes=60)     # restored from durable state
    assert s2.reserve("t2") is None and "resource_exhausted" in s2.reserve("t3")
    s2.release("t2")                                         # failed, persisted nothing: outstanding freed
    assert s2.reserve("t3") is None
    with pytest.raises(ConfigError, match="without an outstanding reservation"):
        s2.commit("never", 1)


@pytest.fixture()
def rounds_world(tmp_path, tok):
    pool = gf.fixture_pool(tmp_path / "pool")
    auth, env, ex, store, asg = mf.scripted_collection(tmp_path / "auth", pool, tok, protocol_id="m61r")
    train = [a for a in asg if a.research_role == "training"]
    assert len(train) >= 3

    def bytes_for(a):                                        # synthetic "actual" bytes: accepted traces only
        return 100 if store.read_marker(a.protocol_id, a.canonical_question_id) else 0

    pending: set = set()

    def eligibility_for(cum):
        out = []
        for i, a in enumerate(cum):
            m = store.read_marker(a.protocol_id, a.canonical_question_id)
            if m is None:
                continue
            # M6.2 (D-276): eligibility must belong to the admitted, accepted trace (M6.1 stubs used fake ids)
            out.append(_stub(i, scope="pending_annotation" if a.assignment_id in pending else "primary", pos=[i],
                             neg=[50 + i], trace=m["trace_id"], cq=a.canonical_question_id,
                             group=a.leakage_group_id))
        return out
    return SimpleNamespace(tmp=tmp_path, env=env, store=store, train=train, bytes_for=bytes_for,
                           eligibility_for=eligibility_for, pending=pending)


def _controller(rw, **kw):
    from selfcorr.research.rounds import RoundController
    base = dict(protocol_id="m61r", bound_bytes=1000, per_trace_estimate_bytes=100, provenance=mf.PROV,
                tasks=[("P3", 32)])
    return RoundController(rw.tmp / "rounds", **{**base, **kw})


def _run(rw, ctl, **kw):
    return ctl.run_round(rw.store, rw.env, rw.train, batch=kw.pop("batch", 2), bytes_for=rw.bytes_for,
                         eligibility_for=rw.eligibility_for, decided_at=T0, **kw)


def test_c5_controller_runs_real_collection_and_never_readmits(rounds_world):
    rw = rounds_world
    ctl = _controller(rw)
    r0 = _run(rw, ctl)
    assert r0.admitted == 2 and r0.accepted == 2 and r0.decision == "continue"
    assert r0.reservations["committed"] == {"storage_bytes": 200}
    assert (rw.tmp / "rounds" / "intent-000000.json").exists()
    ctl2 = _controller(rw)                                   # new session: durable state restored
    assert ctl2.storage.committed_bytes == 200
    r1 = _run(rw, ctl2)
    assert r1.previous_round_id == r0.round_id and not set(r1.assignment_ids) & set(r0.assignment_ids)
    assert r1.population["cumulative_assignments"] == r0.admitted + r1.admitted


def test_c5_controller_storage_exhaustion_counts_persisted_bytes(rounds_world):
    rw = rounds_world
    ctl = _controller(rw, bound_bytes=250)
    r0 = _run(rw, ctl)
    # both traces' bytes stay committed: 200 + the next estimate 100 > 250 (M6 released them and continued)
    assert r0.admitted == 2 and r0.reservations["committed"] == {"storage_bytes": 200}
    assert r0.stop_reason == "storage_reservation_exhausted"
    ctl2 = _controller(rw, bound_bytes=250)
    assert ctl2.storage.committed_bytes == 200 and "resource_exhausted" in ctl2.storage.reserve("x")


def test_c5_controller_exhaustion_backlog_and_adequacy_on_complete_rounds_only(rounds_world):
    rw = rounds_world
    th = {"P3@32": {"traces_with_positive": 1}}
    rw.pending.update(a.assignment_id for a in rw.train[:1])
    ctl = _controller(rw, thresholds=th)
    r0 = _run(rw, ctl)
    assert (r0.decision, r0.stop_reason) == ("pause", "round_incomplete") and r0.outstanding["pending_annotation"]
    rw.pending.clear()                                       # annotation completed
    r1 = _run(rw, _controller(rw, thresholds=th))
    assert r1.stop_reason == "adequacy_met" and not r1.outstanding
    from selfcorr.errors import SafetyGateError
    with pytest.raises(SafetyGateError, match="owner decision"):
        _run(rw, _controller(rw, thresholds=th))
    # M6.2 (D-276): another admission policy never reuses this history (M6.1 reopened it silently)
    with pytest.raises(SafetyGateError, match="recorded controller identity"):
        _controller(rw, annotation_backlog_limit=1)
    assert _controller(rw, thresholds=th).last_round().stop_reason == "adequacy_met"
    from selfcorr.errors import ConfigError
    with pytest.raises(ConfigError, match="empty adequacy threshold"):
        _controller(rw, thresholds={"P3@32": {}})


def test_c5_controller_assignment_exhaustion(rounds_world):
    rw = rounds_world
    r = _run(rw, _controller(rw), batch=len(rw.train))
    assert r.stop_reason == "assignments_exhausted" and r.admitted == len(rw.train)


def test_c5_interrupted_round_resumes_its_own_admission(rounds_world):
    rw = rounds_world

    class Crash(Exception):
        pass

    def fault(stage):
        if stage == "after_intent":
            raise Crash
    with pytest.raises(Crash):
        _run(rw, _controller(rw), fault=fault)
    import json as _json
    intent = _json.loads((rw.tmp / "rounds" / "intent-000000.json").read_text("utf-8"))
    r = _run(rw, _controller(rw))
    assert r.assignment_ids == sorted(intent["assignment_ids"]) and r.population["resumed"] is True
    assert r.reservations["committed"] == {"storage_bytes": 100 * r.accepted}


# ============================================================================== C6 retention

@pytest.fixture(scope="module")
def cap(tmp_path_factory, tok):
    root = tmp_path_factory.mktemp("m61_cap")
    pool = gf.fixture_pool(root / "pool")
    env, store, act, asg, rep = mf.captured_collection(root, pool, tok, max_new_tokens=8, n=4, block_rows=4)
    recs = [mf.storage_record_for(store, act, a) for a in asg]
    return SimpleNamespace(root=root, act=act, recs=recs)


def _lifecycle(led, rec, close=True):
    from selfcorr.activations.store.retention_plan import obligations_for_pending
    o = obligations_for_pending(led, rec, reference=f"annreq_{rec.capture_manifest_id[-6:]}")
    if close:
        led.close(o.obligation_id, reason="annotation selected", evidence="annsel_" + "1" * 24)
    return o


def _bk(tmp_path, name="bk"):
    from selfcorr.activations.store import LocalActivationStore
    return LocalActivationStore(tmp_path / name, create=True, role="backup", failure_domain="disk-B")


def _art(plan, rec):
    return next(a for a in plan.artifacts if a.capture_manifest_id == rec.capture_manifest_id)


def test_c6_unknown_history_is_protective(cap, tmp_path):
    from selfcorr.activations.store.copying import verified_copy
    from selfcorr.activations.store.retention_plan import plan_retention
    from selfcorr.activations.store.streaming_verify import verify_surviving_copy
    led = ObligationLedger(tmp_path / "obl")
    r = cap.recs[0]
    bk = _bk(tmp_path)
    verified_copy(cap.act, bk, r.capture_manifest_id, provenance=mf.PROV)
    v = verify_surviving_copy(bk, r.capture_manifest_id, verified_by="t", expected=r, source_store=cap.act,
                              policy_state_sha256=led.state_digest())
    a = _art(plan_retention(cap.act, led, other_copies=[bk], verifications=[v]), r)
    assert a.release_class == "none" and any("no obligation history" in p for p in a.protections)
    _lifecycle(led, r, close=False)                       # intake still open: protected
    assert _art(plan_retention(cap.act, led), r).release_class == "none"
    led.close_ledger()


def test_c6_conflicting_identity_and_missing_coordinates(cap, tmp_path):
    from selfcorr.activations.store.retention_plan import plan_retention
    from selfcorr.errors import ConfigError
    led = ObligationLedger(tmp_path / "obl")
    r = cap.recs[1]
    _lifecycle(led, r)
    with pytest.raises(ConfigError, match="conflicting identity"):
        led.open(capture_manifest_id=r.capture_manifest_id, logical_content_sha256="9" * 64, purpose="audit",
                 reference="x", scope=[LayerScope(layer=r.layers[0].layer, positions=PositionSet.of([0]))])
    beyond = r.prompt_token_count + (r.processed_generated_tokens or 0) + 50
    led.open(capture_manifest_id=r.capture_manifest_id, logical_content_sha256=r.logical_content_sha256,
             purpose="audit", reference="x", scope=[LayerScope(layer=r.layers[0].layer,
                                                               positions=PositionSet.of([beyond]))])
    a = _art(plan_retention(cap.act, led), r)
    assert a.release_class == "none" and any("missing from the stored artifact" in p for p in a.protections)
    led.close_ledger()


@pytest.mark.parametrize("defect", ["copy_destroyed", "copy_bytes_corrupted", "older_state", "no_source_check",
                                    "too_old"])
def test_c6_only_current_independent_verification_counts(defect, cap, tmp_path):
    from selfcorr.activations.store.copying import verified_copy
    from selfcorr.activations.store.retention_plan import plan_retention
    from selfcorr.activations.store.streaming_verify import verify_surviving_copy
    led = ObligationLedger(tmp_path / "obl")
    r = cap.recs[2]
    _lifecycle(led, r)
    bk = _bk(tmp_path)
    verified_copy(cap.act, bk, r.capture_manifest_id, provenance=mf.PROV)
    kw = dict(verified_by="t", expected=r, source_store=cap.act, policy_state_sha256=led.state_digest(), at=T0)
    if defect == "no_source_check":
        kw.pop("source_store")
    v = verify_surviving_copy(bk, r.capture_manifest_id, **kw)
    good = _art(plan_retention(cap.act, led, other_copies=[bk], verifications=[v]), r)
    if defect != "no_source_check":
        assert good.release_class == "redundant_copy_candidate"
    extra = {}
    if defect == "copy_destroyed":
        shutil.rmtree(tmp_path / "bk" / "shards")
    elif defect == "copy_bytes_corrupted":
        p = next(p for p in (tmp_path / "bk").rglob("*") if p.is_file() and "shards" in p.parts)
        b = bytearray(p.read_bytes())
        b[len(b) // 2] ^= 0xFF
        p.write_bytes(bytes(b))
    elif defect == "older_state":
        led.open(capture_manifest_id=r.capture_manifest_id, logical_content_sha256=r.logical_content_sha256,
                 purpose="audit", reference="later",
                 scope=[LayerScope(layer=r.layers[0].layer, positions=PositionSet.of([r.prompt_token_count]))])
    elif defect == "too_old":
        extra["fresh_after"] = T0 + timedelta(days=1)
    a = _art(plan_retention(cap.act, led, other_copies=[bk], verifications=[v], **extra), r)
    assert a.release_class != "redundant_copy_candidate" and not a.verified_full_copies
    assert a.details["rejected_verifications"][v.verification_id]
    led.close_ledger()


def test_c6_authorization_is_bound_to_one_artifact(cap, tmp_path):
    from selfcorr.activations.store.retention_plan import (ReleaseUnavailable, execute_release, plan_retention,
                                                           release_binding, simulate_release)
    led = ObligationLedger(tmp_path / "obl")
    for r in cap.recs:
        _lifecycle(led, r)
    plan = plan_retention(cap.act, led)
    a, b = cap.recs[0].capture_manifest_id, cap.recs[1].capture_manifest_id
    auth = {"kind": "release_authorized", "decided_by": "owner", **release_binding(plan, a, "last_recoverable_copy")}
    ok = simulate_release(plan, a, requested_scope="last_recoverable_copy", authorization=auth,
                          current_state_sha256=led.state_digest())
    assert not any("does not bind this artifact" in x for x in ok.denial_reasons)
    other = simulate_release(plan, b, requested_scope="last_recoverable_copy", authorization=auth,
                             current_state_sha256=led.state_digest())
    assert any("does not bind this artifact" in x for x in other.denial_reasons) and not other.executed
    tampered = {**auth, "shards": []}
    t = simulate_release(plan, a, requested_scope="last_recoverable_copy", authorization=tampered,
                         current_state_sha256=led.state_digest())
    assert t.executed is False
    with pytest.raises(ReleaseUnavailable):
        execute_release(plan, a, "last_recoverable_copy", authorization=auth)
    led.close_ledger()


def test_c6_shared_shard_with_protected_artifact_is_never_reclaimable(cap, tmp_path):
    from selfcorr.activations.store.retention_plan import plan_retention
    led = ObligationLedger(tmp_path / "obl")
    _lifecycle(led, cap.recs[0])                          # only ONE artifact has positive lifecycle evidence
    plan = plan_retention(cap.act, led)
    protected = {a.capture_manifest_id for a in plan.artifacts if a.release_class == "none"}
    assert protected
    for s in plan.shards:
        if set(s.traces) & protected:
            assert s.classification != "fully_unobligated"
    assert plan.potential_reclaimable_bytes_estimate == sum(s.bytes for s in plan.shards
                                                            if s.classification == "fully_unobligated")
    led.close_ledger()


def test_c6_unreadable_index_never_makes_live_shards_orphans(cap, tmp_path):
    from selfcorr.activations.store import LocalActivationStore
    from selfcorr.activations.store.inventory import inventory_store
    shutil.copytree(cap.act.root, tmp_path / "act")
    st = LocalActivationStore(tmp_path / "act")
    idx = sorted((tmp_path / "act" / "indexes").rglob("aidx_*.json"))
    idx[0].write_text("{corrupt", encoding="utf-8")       # one unreadable index: the scan is incomplete
    inv1 = inventory_store(st)
    assert inv1.problems and not inv1.complete_reference_scan and not inv1.published_unreferenced
    for p in idx:                                         # every index unreadable: no shard is provably referenced
        p.write_text("{corrupt", encoding="utf-8")
    inv = inventory_store(st)
    assert inv.problems and not inv.complete_reference_scan
    assert not inv.published_unreferenced and inv.unattributable
    assert inv.summary()["orphan_candidate_shards"]["shards"] == 0


def test_c6_interrupted_subset_publication_is_recovered_before_reliance(cap, tmp_path, monkeypatch):
    import selfcorr.activations.store.subset as sm
    from selfcorr.activations.store import LocalActivationStore
    from selfcorr.activations.store.retention_plan import load_subsets
    from selfcorr.activations.store.subset import positions_scope, subset_copy
    r = cap.recs[3]
    dst = LocalActivationStore(tmp_path / "sub", create=True, role="retention_subset", failure_domain="disk-C")
    scope = positions_scope([r.layers[0].layer], PositionSet.of([r.prompt_token_count]))
    real = sm._publish_evidence

    class Crash(Exception):
        pass

    def crash(*a, **k):
        raise Crash
    monkeypatch.setattr(sm, "_publish_evidence", crash)
    with pytest.raises(Crash):
        subset_copy(cap.act, dst, r.capture_manifest_id, scope, provenance=mf.PROV, verified_by="t")
    assert dst.read_record(r.capture_manifest_id) is not None and load_subsets(dst) == []   # not yet reliable
    monkeypatch.setattr(sm, "_publish_evidence", real)
    sub = subset_copy(cap.act, dst, r.capture_manifest_id, scope, provenance=mf.PROV, verified_by="t")
    assert load_subsets(dst) == [sub] and (dst.root / "verifications" / f"{sub.verification_id}.json").exists()


# ============================================================================== C7 annotation durability

class _Boom:
    kind = "scripted"

    def submit(self, request, attempt):
        raise RuntimeError("worker crashed")


class _Pending:
    kind = "scripted"                                  # same judge configuration; the reply is still outstanding

    def submit(self, request, attempt):
        from selfcorr.annotation.judges import BackendReply
        return BackendReply("pending")


def _items_for(subs):
    return [AnnotationItem(s, AnnotationContext(s.problem_text, MOCK_CORRECT)) for s in subs]


def test_c7_worker_failure_and_pending_reply_are_durable_before_and_after_work(world, tmp_path):
    from selfcorr.annotation.revised import request_for
    s = world.subs[0]
    h = AnnotationHistoryStore(tmp_path / "h")
    rep = annotate_accepted(h, _items_for([s]), config=run_config(), backend=_Boom(), provenance=mf.PROV,
                            adapter=mf.adapter_for(world.tok))
    req = request_for(s, run_config(), mf.PROV, AnnotationContext(s.problem_text, MOCK_CORRECT))
    assert rep.errors and h.request(req.request_id) == req               # request durable although work failed
    [a1] = h.attempts_for(req.request_id)
    assert a1.outcome == "worker_error" and "worker crashed" in a1.detail
    h.close()
    h = AnnotationHistoryStore(tmp_path / "h")                           # survives reopen (not in memory only)
    rep = annotate_accepted(h, _items_for([s]), config=run_config(), provenance=mf.PROV,
                            backend=_Pending(), adapter=mf.adapter_for(world.tok))
    assert rep.pending == [s.trace_id]
    assert [a.outcome for a in h.attempts_for(req.request_id)] == ["worker_error", "pending_reply"]
    rep = annotate_accepted(h, _items_for([s]), config=run_config(), backend=_backend([s]), provenance=mf.PROV,
                            adapter=mf.adapter_for(world.tok))
    outs = h.attempts_for(req.request_id)
    assert [a.outcome for a in outs] == ["worker_error", "pending_reply", "recorded"]
    assert outs[-1].annotation_version_id == rep.recorded[s.trace_id]
    h.close()


def test_c7_request_id_binds_the_exact_judge_inputs(world):
    from selfcorr.annotation.revised import request_for
    s = world.subs[0]
    base = request_for(s, run_config(), mf.PROV, AnnotationContext(s.problem_text, MOCK_CORRECT))
    other_answer = request_for(s, run_config(), mf.PROV, AnnotationContext(s.problem_text,
                                                                       MOCK_CORRECT.model_copy(update={"extracted_answer": "999"})))
    assert base.request_id != other_answer.request_id and base.inputs_sha256 != other_answer.inputs_sha256
    assert base.inputs["problem_wording_sha256"] == s.revised_subject.question_wording_sha256
    with pytest.raises(Exception, match="other problem wording"):
        request_for(s, run_config(), mf.PROV, AnnotationContext(s.problem_text + " (edited)", MOCK_CORRECT))
    forged = base.to_dict()
    forged["inputs"] = {**forged["inputs"], "final_answer": "999"}
    with pytest.raises(Exception, match="digest of the recorded inputs"):
        type(base).from_dict(forged)


def test_c7_adjudication_is_validated_against_authoritative_records(world, tok, tmp_path):
    from tests.unit.test_m6b_annotation_integration import _human_world
    from selfcorr.annotation.revised import record_adjudicated
    from selfcorr.errors import ConfigError
    s, a, b, dis, adj = _human_world(world, tok, tmp_path)
    h = AnnotationHistoryStore(tmp_path / "h")
    other = next(x for x in world.subs if x.trace_id != s.trace_id)
    with pytest.raises(ConfigError, match="not .*rtrace_"):
        record_adjudicated(h, adj, other, submissions=[a, b], provenance=mf.PROV)        # another trace
    with pytest.raises(ConfigError, match="was not supplied"):
        record_adjudicated(h, adj, s, submissions=[a], provenance=mf.PROV)               # judgement missing
    tampered = b.model_copy(update={"participant_id": a.participant_id})
    with pytest.raises(ConfigError, match="differs from what the adjudication recorded"):
        record_adjudicated(h, adj, s, submissions=[a, tampered], provenance=mf.PROV)
    unresolved = adj.model_copy(update={"outcome": "unresolved", "adjudicated_annotation": None})
    with pytest.raises(ConfigError, match="no adjudicated annotation"):
        record_adjudicated(h, unresolved, s, submissions=[a, b], provenance=mf.PROV)
    assert h.versions_for(s.trace_id) == []                              # nothing recorded by refused calls
    v = record_adjudicated(h, adj, s, submissions=[a, b], provenance=mf.PROV)
    h.close()
    h = AnnotationHistoryStore(tmp_path / "h")
    assert h.adjudication(adj.adjudication_id) == adj and h.version(v.annotation_version_id) == v
    h.close()


def test_c7_selection_requires_an_explicit_acceptance_basis(world, tmp_path):
    from selfcorr.annotation.revised import JudgeAcceptance, select_authoritative
    from selfcorr.errors import ConfigError
    h = _annotated(world, tmp_path / "h")
    tids = [s.trace_id for s in world.subs]
    with pytest.raises(ConfigError, match="judge-acceptance basis"):
        select_authoritative(h, tids, release_label="r", provenance=mf.PROV)
    with pytest.raises(ConfigError, match="states why"):
        JudgeAcceptance.unvalidated_fixture("")
    fx = select_authoritative(h, tids, release_label="r", provenance=mf.PROV, acceptance=mf.FIXTURE_ACCEPTANCE)
    assert fx.acceptance_basis == "unvalidated_fixture" and fx.entries
    # M6.2 (D-281): M6.1 accepted hand-built frozen bases with arbitrary digests (this test asserted they selected).
    # No authoritative acceptance-result workflow exists, so every frozen basis is refused (regressions:
    # test_m6_2_corrections::test_r8_*)
    with pytest.raises(ConfigError, match="refused"):
        JudgeAcceptance("frozen_judge_acceptance", frozenset({"f" * 64}), "e" * 64)
    with pytest.raises(ConfigError, match="refused"):
        JudgeAcceptance("frozen_judge_acceptance", frozenset({run_config().digest()}), "e" * 64)
    h.close()


def test_c7_human_purposes_reuse_stage5_lifecycle_separation():
    from selfcorr.annotation.human_workflow import check_purpose_separation
    from selfcorr.errors import ConfigError, LeakageError

    def subj(i, role, g=None):
        rs = SimpleNamespace(research_role=role, leakage_group_id=g or f"lg_{i:024x}")
        return SimpleNamespace(trace_id=f"rtrace_{i:024x}", revised_subject=rs)
    check_purpose_separation({"calibration": [subj(1, "training")], "development": [subj(2, "training")],
                              "acceptance": [subj(3, "development_validation")]})
    with pytest.raises(LeakageError, match="acceptance .* prohibited for research role training"):
        check_purpose_separation({"acceptance": [subj(3, "training")]})
    with pytest.raises(LeakageError, match="prohibited for research role natural_final_evaluation"):
        check_purpose_separation({"development": [subj(4, "natural_final_evaluation")]})
    with pytest.raises(LeakageError, match="one leakage group in two human purposes"):
        check_purpose_separation({"calibration": [subj(5, "training", "lg_" + "a" * 24)],
                                  "development": [subj(6, "training", "lg_" + "a" * 24)]})
    with pytest.raises(ConfigError, match="unknown human purpose"):
        check_purpose_separation({"classifier_evaluation": [subj(7, "training")]})


@pytest.fixture()
def cap_world(tmp_path, tok):
    pool = gf.fixture_pool(tmp_path / "pool")
    env, store, act, asg, rep = mf.captured_collection(tmp_path, pool, tok, max_new_tokens=8, n=4, block_rows=4)
    subs = [accepted_subject(store, a, pool, render=env.render) for a in asg]
    recs = {s.trace_id: mf.storage_record_for(store, act, a) for s, a in zip(subs, asg)}
    return SimpleNamespace(tmp=tmp_path, subs=subs, recs=recs, act=act, rep=rep, asg=asg)


def test_c7_annotation_lifecycle_protects_until_selection_and_gaps_stay_protected(cap_world, tok):
    from selfcorr.annotation.revised import select_authoritative
    cw = cap_world
    led = ObligationLedger(cw.tmp / "led")
    h = AnnotationHistoryStore(cw.tmp / "h")
    done, rest = cw.subs[:2], cw.subs[2:]
    annotate_accepted(h, _items_for(done), config=run_config(), backend=_backend(done), provenance=mf.PROV,
                      adapter=mf.adapter_for(tok), ledger=led, storage_records=cw.recs)
    annotate_accepted(h, _items_for(rest), config=run_config(), backend=_Boom(), provenance=mf.PROV,
                      adapter=mf.adapter_for(tok), ledger=led, storage_records=cw.recs)
    for s in cw.subs:                                                 # protected BEFORE any judge result
        assert [o.purpose for o in led.active_for(cw.recs[s.trace_id].capture_manifest_id)] == ["pending_annotation"]
    annotate_accepted(h, _items_for(rest), config=run_config(), backend=_Boom(), provenance=mf.PROV,
                      adapter=mf.adapter_for(tok), ledger=led, storage_records=cw.recs)       # resume: no duplicate
    assert all(len(led.active_for(r.capture_manifest_id)) == 1 for r in cw.recs.values())
    sel = select_authoritative(h, [s.trace_id for s in cw.subs], release_label="r", provenance=mf.PROV,
                               acceptance=mf.FIXTURE_ACCEPTANCE, ledger=led, storage_records=cw.recs)
    chosen = {e.trace_id for e in sel.entries}
    assert chosen == {s.trace_id for s in done}
    for s in cw.subs:
        active = led.active_for(cw.recs[s.trace_id].capture_manifest_id)
        assert (active == []) == (s.trace_id in chosen)               # failed annotation keeps its protection
    closed = [e for e in led.history_for(cw.recs[done[0].trace_id].capture_manifest_id) if e.event == "close"]
    assert closed[0].closure_evidence == sel.selection_id
    h.close()


def test_c7_unresolved_review_establishes_and_only_a_disposition_closes_protection(cap_world):
    from selfcorr.errors import ConfigError
    from selfcorr.research.unresolved import ReviewLog, open_generation_reviews, open_review, resolve_review
    cw = cap_world
    led = ObligationLedger(cw.tmp / "led")
    log = ReviewLog(cw.tmp / "rev")
    s0, s1 = cw.subs[0], cw.subs[1]
    r0, r1 = cw.recs[s0.trace_id], cw.recs[s1.trace_id]
    with pytest.raises(ConfigError, match="established in the obligation ledger"):
        open_review(s0.trace_id, "judge_unresolved", provenance=mf.PROV, evidence_refs=["x"], storage_record=r0)
    with pytest.raises(ConfigError, match="another trace"):
        open_review(s0.trace_id, "judge_unresolved", provenance=mf.PROV, evidence_refs=["x"], ledger=led,
                    storage_record=r1)
    rv = open_review(s0.trace_id, "judge_unresolved", provenance=mf.PROV, evidence_refs=["annver_" + "4" * 24],
                     ledger=led, storage_record=r0, at=T0)
    log.put(rv)
    [o] = led.active_for(r0.capture_manifest_id)
    assert o.purpose == "unresolved_candidate" and rv.retention_obligation_id == o.obligation_id
    with pytest.raises(ConfigError, match="never closed silently"):
        resolve_review(rv, "kept_unresolved", reviewer="P01", disposition="x", provenance=mf.PROV)
    kept = resolve_review(rv, "kept_unresolved", reviewer="P01", disposition="no decision", provenance=mf.PROV,
                          ledger=led, at=T0)
    log.put(kept)
    assert [x.obligation_id for x in led.active_for(r0.capture_manifest_id)] == [o.obligation_id]
    forged = kept.model_copy(update={"previous_review_id": "urev_" + "9" * 24})
    with pytest.raises(ConfigError, match="not in the log"):
        log.put(forged)
    rv2 = open_review(s0.trace_id, "judge_unresolved", provenance=mf.PROV, evidence_refs=["annver_" + "4" * 24],
                      ledger=led, storage_record=r0, at=T0 + timedelta(days=1), reopens=kept)
    assert rv2.review_id != rv.review_id
    assert rv2.retention_obligation_id == o.obligation_id                      # same protection, not duplicated
    log.put(rv2)
    ex = resolve_review(rv2, "excluded", reviewer="P01", disposition="excluded", provenance=mf.PROV, ledger=led,
                        at=T0 + timedelta(days=1), resolution_evidence=["owner-note:1"])   # M6.2: evidence required
    # M6.2 (D-277): building the resolution closes nothing; it closes only once the resolution is durable
    assert led.active_for(r0.capture_manifest_id)
    log.resolve(ex, ledger=led)
    assert led.active_for(r0.capture_manifest_id) == []
    [c] = [e for e in led.history_for(r0.capture_manifest_id) if e.event == "close"]
    assert c.closure_evidence == ex.review_id
    # M6.2 (D-278): the structured report identity (the real report path: test_m6_2_corrections::test_r7_*)
    att = "att_" + "5" * 24
    rep = SimpleNamespace(unresolved=[f"unresolved: {att}: x"], unresolved_attempts=[
        {"attempt_id": att, "assignment_id": None, "canonical_question_id": None, "protocol_id": None,
         "attempt_number": None, "diagnostic": "x", "entry": f"unresolved: {att}: x", "ambiguous": False}])
    [g] = open_generation_reviews(log, rep, trace_of={att: s1.trace_id}, provenance=mf.PROV,
                                  ledger=led, records={s1.trace_id: r1}, at=T0)
    assert g.evidence_refs == ["attempt:" + att] and g.retention_obligation_id and g.attempt_id == att
    assert [x.purpose for x in led.active_for(r1.capture_manifest_id)] == ["unresolved_candidate"]
    [amb] = open_generation_reviews(log, rep, trace_of={}, provenance=mf.PROV)   # M6.1 raised; now recorded
    assert amb.trace_id is None and amb.attempt_id == att and "ambiguous trace mapping" in amb.note


# ============================================================================== C8 missingness and readiness

def _counter_elig(scope, cells=(), eid="tel_" + "1" * 24, quota=None):
    return SimpleNamespace(scope=scope, cells=list(cells), eligibility_id=eid, quota_class=quota)


@pytest.mark.usefixtures("needs_numpy")
def test_c8_generation_outcomes_keep_distinct_stages_and_denominators():
    from selfcorr.research.missingness import MissingnessCounter
    m = MissingnessCounter()
    for i, g in enumerate(("planned", "unresolved", "failed", "deferred", "planned")):
        m.observe(role="training", assignment_id=f"asg_{i}", trace_id=None, generation=g, storage_status=None,
                  annotation=None, evidence=[f"attempt:{i}"])
    rep = m.report(protocol_id="p", provenance=mf.PROV, created_at=T0)
    c = {(x.stage, x.unit): x.count for x in rep.cells}
    assert c[("generation_planned", "assignments")] == 2 and c[("generation_unresolved", "assignments")] == 1
    assert c[("generation_failed", "assignments")] == 1 and c[("generation_deferred", "assignments")] == 1
    assert c[("assigned", "assignments")] == 5
    assert all(x.evidence_sha256 for x in rep.cells if x.stage.startswith("generation_"))
    with pytest.raises(ValueError, match="unknown generation outcome"):
        m.observe(role="training", assignment_id="z", trace_id=None, generation="lost", storage_status=None,
                  annotation=None)


@pytest.mark.usefixtures("needs_numpy")
def test_c8_duplicates_never_inflate_and_conflicts_are_refused():
    from selfcorr.research.missingness import MissingnessCounter
    m = MissingnessCounter()
    kw = dict(role="training", assignment_id="asg_1", trace_id="rtrace_" + "1" * 24, generation="accepted",
              storage_status="complete", capture_status="complete", annotation="annotated",
              canonical_question_id="cq_1", leakage_group_id="lg_1")
    m.observe(**kw)
    m.observe(**kw)                                                       # identical repeat: counted once
    with pytest.raises(ValueError, match="conflicting missingness observations"):
        m.observe(**{**kw, "annotation": "pending"})
    m.observe(**{**kw, "assignment_id": "asg_2", "trace_id": "rtrace_" + "2" * 24})   # same question, 2nd trace
    c = {(x.stage, x.unit): x.count for x in m.report(protocol_id="p", provenance=mf.PROV, created_at=T0).cells}
    assert c[("generation_accepted", "traces")] == 2 and c[("generation_accepted", "questions")] == 1
    assert c[("assigned", "leakage_groups")] == 1 and c[("annotation_annotated", "traces")] == 2


def test_c8_capture_storage_positions_layers_and_exclusions_are_distinct(cap_world):
    from selfcorr.research.missingness import MissingnessCounter
    cw = cap_world
    m = MissingnessCounter()
    cell = SimpleNamespace(task="P1", horizon_tokens=8, censored=PositionSet.span(5, 7),
                           uncertain=PositionSet.span(1, 2), unresolved=PositionSet.empty(),
                           ineligible=PositionSet.span(0, 1), activation_unavailable=PositionSet.span(7, 8))
    m.observe(role="training", assignment_id="a1", trace_id="rtrace_" + "1" * 24, generation="accepted",
              storage_status="complete", capture_status="incomplete", annotation="uncertain",
              eligibility=_counter_elig("auxiliary_partial", [cell]))
    m.observe(role="training", assignment_id="a2", trace_id="rtrace_" + "2" * 24, generation="accepted",
              storage_status="failed", capture_status="complete", annotation="abstained",
              eligibility=_counter_elig("not_eligible", eid="tel_" + "2" * 24))
    m.observe(role="training", assignment_id="a3", trace_id="rtrace_" + "3" * 24, generation="accepted",
              storage_status="complete", capture_status="complete", annotation="annotated",
              eligibility=_counter_elig("primary", eid="tel_" + "3" * 24), sampled_out_by="dpop_" + "1" * 24)
    rec = next(iter(cw.recs.values()))
    full = rec.layers[0].stored
    m.observe_unavailable_layers(role="training", trace_id=rec.trace_id, record=rec,
                                 prompt_token_count=rec.prompt_token_count,
                                 processed=full.count + 3)                   # 3 positions never stored
    cells = m.report(protocol_id="p", provenance=mf.PROV, created_at=T0).cells
    c = {(x.stage, x.task, x.layer): x.count for x in cells}
    assert c[("capture_incomplete", None, None)] == 1 and c[("storage_failed", None, None)] == 1
    assert c[("capture_complete", None, None)] == 2 and c[("activation_complete", None, None)] == 2
    assert c[("annotation_uncertain", None, None)] == 1 and c[("annotation_abstained", None, None)] == 1
    assert c[("positions_censored", "P1", None)] == 2 and c[("positions_uncertain", "P1", None)] == 1
    assert c[("positions_activation_unavailable", "P1", None)] == 1 and c[("positions_ineligible", "P1", None)] == 1
    assert c[("excluded_scientific", None, None)] == 1 and c[("excluded_sampling", None, None)] == 1
    assert c[("eligible_primary", None, None)] == 1 and c[("eligible_auxiliary", None, None)] == 1
    for x in rec.layers:
        assert c[("activation_unavailable_layer", None, x.layer)] == 3
    assert not any(x.stage == "retention_released_authorized" for x in cells)


def _scientific(prov):
    return prov.model_copy(update={"namespace": "scientific", "synthetic": False})


def test_c8_readiness_gate_refuses_through_the_consequential_entry_points(world, elig_world, cap_world,
                                                                          monkeypatch):
    from selfcorr.errors import SafetyGateError
    from selfcorr.research.populations import natural_population
    from selfcorr.research.reservoir import build_reservoir
    sci = _scientific(mf.PROV)
    s = world.subs[0]
    h = AnnotationHistoryStore(world.root / "gate_h")
    with pytest.raises(SafetyGateError, match="synthetic records in the test namespace"):
        annotate_accepted(h, _items_for([s]), config=run_config(), backend=_backend([s]), provenance=sci,
                          adapter=mf.adapter_for(world.tok))
    from selfcorr.annotation.judges import ModelInferenceBackend
    with pytest.raises(SafetyGateError, match="scripted fixtures or random-weight"):
        annotate_accepted(h, _items_for([s]), config=run_config(),
                          backend=ModelInferenceBackend(run_config().judge), provenance=mf.PROV,
                          adapter=mf.adapter_for(world.tok))
    from selfcorr.annotation.revised import request_for
    req = request_for(s, run_config(), mf.PROV, AnnotationContext(s.problem_text, MOCK_CORRECT))
    assert h.request(req.request_id) is None                              # refused before any record
    h.close()
    with pytest.raises(SafetyGateError):
        _el(world, elig_world, s, provenance=sci)
    with pytest.raises(SafetyGateError):
        natural_population("natural_final_evaluation", [], role_manifest_id="rolemf_" + "0" * 24,
                           dedup_release_id="drel_" + "0" * 24, provenance=sci, lifecycle_exposure={})
    with pytest.raises(SafetyGateError):
        build_reservoir([], capacity=1, salt="s", layers=LAYERS, provenance=sci, lifecycle_exposure=None,
                        definition=None)
    from selfcorr.activations.store.reader import ActivationReader
    from selfcorr.activations.store.retention_plan import plan_retention
    real = ActivationReader.record
    monkeypatch.setattr(ActivationReader, "record",
                        lambda self, cap: real(self, cap).model_copy(update={"provenance": sci}))
    with pytest.raises(SafetyGateError, match="offline_retention_planning refused"):
        plan_retention(cap_world.act, ObligationLedger(cap_world.tmp / "gate_led"))
