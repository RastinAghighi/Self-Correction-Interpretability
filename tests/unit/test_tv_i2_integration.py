"""TV-I2.1 in one process: a purpose travels from the protocol through generation, acceptance, annotation, eligibility and
populations of the unchanged offline pipeline, and forged records are refused at every consumer."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from pydantic import ValidationError

from selfcorr.annotation.pipeline import AnnotationContext
from selfcorr.annotation.revised import (AnnotationHistoryStore, AnnotationItem, NotAccepted, RevisedTraceSubject,
                                         annotate_accepted, select_authoritative)
from selfcorr.contracts.common import RecordProvenance
from selfcorr.contracts.purpose import ExecutionIdentity
from selfcorr.contracts.research import TaskEligibilityRecord
from selfcorr.errors import SafetyGateError, SchemaError
from selfcorr.generation.assignments import CollectionProtocol, build_assignments
from selfcorr.generation.models import tiny_tokenizer
from selfcorr.generation.natural import run_collection
from selfcorr.research.populations import natural_population
from selfcorr.research.reservoir import frame_item
from selfcorr.research.rounds import measure_adequacy
from selfcorr.testing import generation_fixtures as gf
from selfcorr.testing import m6_fixtures as mf
from selfcorr.testing import tv_isolation_fixtures as X
from tests.unit import test_m6c_causal_eligibility as M6C

SYN = ExecutionIdentity(purpose="synthetic_test", input_origin="natural_sampled")
TECH = ExecutionIdentity(purpose="technical_validation", input_origin="natural_sampled")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("iso")
    tok = tiny_tokenizer()
    pool = gf.fixture_pool(root / "pool")
    env, store, asg, subs = X.purposeful_collection(root / "auth", pool, tok, SYN)
    ad = mf.adapter_for(tok)
    hist = AnnotationHistoryStore(root / "ann")
    evs, rels = mf.correction_events()
    backend = M6C.ScriptedJudgeBackend({s.trace_id: M6C.judge_json(evs, rels) if mf.TEXT_CORRECTION in s.generated_text
                                        else M6C.judge_json() for s in subs})
    annotate_accepted(hist, [AnnotationItem(s, AnnotationContext(s.problem_text, M6C.MOCK_CORRECT)) for s in subs],
                      config=M6C.run_config(), backend=backend, provenance=mf.PROV, adapter=ad)
    sel = select_authoritative(hist, [s.trace_id for s in subs], acceptance=mf.FIXTURE_ACCEPTANCE, release_label="m6c",
                               provenance=mf.PROV)
    anchors = {s.trace_id: M6C.causal_boundary_anchor_set(s, trace_sha256=s.revised_subject.trace_sha256, adapter=ad)
               for s in subs}
    w = SimpleNamespace(root=root, pool=pool, env=env, store=store, asg=asg, subs=subs, hist=hist, sel=sel, anchors=anchors,
                        backend=backend)
    w.els = [M6C._elig(w, s) for s in subs]
    yield w
    hist.close()


def populate(w, els):
    rm = mf.role_manifest(w.root / "pool")
    return natural_population("natural_training", els, task="P2", role_manifest_id=rm.manifest_id,
                              dedup_release_id=rm.dedup_release_id, provenance=mf.PROV,
                              lifecycle_exposure=mf.fixture_exposure(w.root / "pool"))


def training(w):
    return [e for e in w.els if e.research_role == "training"]


def test_the_purpose_reaches_every_derived_record(world):
    assert world.env.protocol.execution == SYN
    assert all(a.execution == SYN for a in world.asg) and all(s.execution == SYN for s in world.subs)
    assert all(e.execution == SYN for e in world.els)
    assert {m.trace_id for m in populate(world, training(world)).members} == {e.trace_id for e in training(world)}
    assert measure_adequacy(training(world), [("P2", None)])


def test_the_purpose_of_a_protocol_changes_every_identity(world):
    plain = CollectionProtocol.model_validate(world.env.protocol.model_dump() | {"execution": None})
    assert plain.digest != world.env.protocol.digest if hasattr(plain, "digest") else True
    old = build_assignments(world.pool, plain, mf.PROV)
    assert not {a.assignment_id for a in old} & {a.assignment_id for a in world.asg}
    assert all("execution" not in a.to_dict() for a in old)
    with pytest.raises(SafetyGateError, match="execution purpose"):          # assignments of the other purpose do not run
        run_collection(world.store, world.env, old)


def test_natural_collection_refuses_other_inputs_and_unstated_purposes(world):
    p = world.env.protocol.model_dump()
    feed = CollectionProtocol.model_validate(p | {"execution": ExecutionIdentity(
        purpose="synthetic_test", input_origin="controlled_incremental_feed")})
    with pytest.raises(SchemaError, match="does not read"):
        build_assignments(world.pool, feed, mf.PROV)
    for ns in ("technical", "scientific"):
        with pytest.raises(SchemaError):
            build_assignments(world.pool, CollectionProtocol.model_validate(p | {"execution": None}), X.provenance_for(ns))
    technical = CollectionProtocol.model_validate(p | {"execution": TECH})
    with pytest.raises((SchemaError, ValidationError)):                       # a master-pool role is no technical work
        build_assignments(world.pool, technical, mf.PROV)


def test_a_subject_without_its_own_assignment_is_no_research_material(world):
    s, other = world.subs[0], world.subs[1]
    item = lambda x: [AnnotationItem(x, AnnotationContext(x.problem_text, M6C.MOCK_CORRECT))]     # noqa: E731
    for forged in (dataclasses.replace(s, assignment=None), dataclasses.replace(s, assignment=other.assignment),
                   RevisedTraceSubject(s.trace, s.revised_subject, s.problem_text),
                   dataclasses.replace(s, assignment=s.assignment.model_copy(update={"execution": TECH}))):
        with pytest.raises(NotAccepted):
            forged.execution
        with pytest.raises(NotAccepted):
            M6C._elig(world, forged)
        with pytest.raises(NotAccepted):
            frame_item(forged, mf.Availability(s.trace_id, {}), [0])
        with pytest.raises(NotAccepted):
            annotate_accepted(world.hist, item(forged), config=M6C.run_config(), backend=world.backend, provenance=mf.PROV)


def test_eligibility_records_carry_the_purpose_in_their_identity(world):
    e = world.els[0]
    for change in ({"execution": None}, {"execution": TECH.model_dump()},
                   {"execution": {"purpose": "synthetic_test", "input_origin": "synthetic_fixture"}}):
        with pytest.raises(ValidationError):
            TaskEligibilityRecord.model_validate({**e.model_dump(mode="json"), **change})


def test_forged_or_mixed_eligibilities_enter_no_population_and_stop_nothing(world):
    good = training(world)
    controlled = ExecutionIdentity(purpose="synthetic_test", input_origin="controlled_incremental_feed")
    for execution in (TECH, controlled, None):
        mixed = [good[0].model_copy(update={"execution": execution}), *good[1:]]
        with pytest.raises(SafetyGateError, match="refused as research material"):
            populate(world, mixed)
        with pytest.raises(SafetyGateError, match="refused as research material"):
            measure_adequacy(mixed, [("P2", None)])


def test_no_population_accepts_a_real_output(world):
    for ns in ("technical", "scientific"):
        rm = mf.role_manifest(world.root / "pool")
        with pytest.raises(SafetyGateError):
            natural_population("natural_training", training(world), task="P2", role_manifest_id=rm.manifest_id,
                               dedup_release_id=rm.dedup_release_id, provenance=RecordProvenance(**X.provenance_for(ns).model_dump()),
                               lifecycle_exposure=mf.fixture_exposure(world.root / "pool"))
