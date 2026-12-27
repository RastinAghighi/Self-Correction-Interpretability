"""TV-I2.1 P1-P14: purpose, input origin and derived eligibility on complete chains, attacked one link at a time."""

from __future__ import annotations

import json
from datetime import timedelta

import pytest
from pydantic import ValidationError

from selfcorr.activations.store import LocalActivationStore
from selfcorr.activations.store.copying import verified_copy
from selfcorr.activations.store.recovery import recover_store, republish_trace
from selfcorr.authorization import trust as T
from selfcorr.authorization.eligibility import require_scientific, scientific_blockers
from selfcorr.contracts.base import load_record
from selfcorr.contracts.capture import CaptureManifest
from selfcorr.contracts.collection import CollectionAssignment, GenerationAttempt, check_attempt_history
from selfcorr.contracts.purpose import (ExecutionIdentity, lineage_problems, population_problems,
                                        require_population_scope)
from selfcorr.contracts.reasoning_trace import ReasoningTrace
from selfcorr.errors import SafetyGateError, SchemaError
from selfcorr.testing import m8_authorization as A
from selfcorr.testing import target_builders as tb
from selfcorr.testing import tv_isolation_fixtures as X
from selfcorr.testing.storage_fixtures import manifest_sha256

TECH = ExecutionIdentity(purpose="technical_validation", input_origin="natural_sampled")
OLD_ID = "coll_342578862b9cd1d0a4d0baa6"   # tb.collection(...) on the code before TV-I2.1
SCI = ExecutionIdentity(purpose="scientific_collection", input_origin="natural_sampled")
SYN = ExecutionIdentity(purpose="synthetic_test", input_origin="natural_sampled")


@pytest.fixture(scope="module")
def chains(needs_models, tmp_path_factory):
    root = tmp_path_factory.mktemp("chains")
    return {"legacy": X.chain(root / "a", None), "synthetic": X.chain(root / "b", "synthetic_test"),
            "technical": X.chain(root / "c", "technical_validation"),
            "feed": X.chain(root / "d", "technical_validation", "controlled_incremental_feed"),
            "scientific": X.chain(root / "e", "scientific_collection")}


def remade(record, **changes):
    return type(record).model_validate({**record.model_dump(mode="json"), **changes})


# -- identity (P1, P2, P8) --------------------------------------------------------------------------------------------


def test_purpose_and_origin_are_explicit_and_have_no_default():
    for data in ({}, {"purpose": "technical_validation"}, {"input_origin": "natural_sampled"},
                 {"purpose": "validated", "input_origin": "natural_sampled"},
                 {"purpose": "scientific_collection", "input_origin": "natural_sampled", "eligible": True}):
        with pytest.raises(ValidationError):
            ExecutionIdentity(**data)


@pytest.mark.parametrize("origin", ["controlled_incremental_feed", "controlled_prefilled_context", "synthetic_fixture",
                                    "reference_computation", "negative_control", "injected_defect"])
def test_a_scientific_collection_has_natural_input_only(origin):
    with pytest.raises(ValidationError, match="samples naturally"):
        ExecutionIdentity(purpose="scientific_collection", input_origin=origin)


def test_the_assignment_id_binds_purpose_and_origin_and_everything_derived_follows(chains):
    ids = [X.assignment_for(e, role="excluded" if e is TECH else "training").assignment_id
           for e in (None, SYN, TECH, SCI)]
    ids.append(X.assignment_for(TECH.model_copy(update={"input_origin": "negative_control"})).assignment_id)
    assert len(set(ids)) == 5
    c = chains["technical"]
    assert c.storage.attempt_id == c.attempt.attempt_id == c.manifest.attempt_id == c.trace.binding.attempt_id
    assert c.attempt.assignment_id == c.assignment.assignment_id


def test_identity_bearing_nested_data_cannot_be_changed(chains):
    a = chains["technical"].assignment
    with pytest.raises(ValidationError):
        a.execution.purpose = "scientific_collection"
    with pytest.raises(ValidationError):
        a.execution = SCI
    forged = a.model_copy(update={"execution": SCI})        # copies do not validate, so every consumer validates again
    assert any("not a valid record" in p for p in lineage_problems(forged))
    with pytest.raises(ValidationError):
        remade(a, execution=SCI.model_dump())


def test_a_technical_assignment_serves_no_research_role():
    with pytest.raises(ValidationError, match="serves no research role"):
        X.assignment_for(TECH, role="training")
    with pytest.raises(ValidationError):                     # nor may anybody else use the excluded role
        X.assignment_for(SYN, role="excluded")


@pytest.mark.parametrize("execution, namespace", [(TECH, "scientific"), (TECH, "test"), (SCI, "technical"),
                                                  (SCI, "test"), (SYN, "scientific"), (None, "technical")])
def test_a_purpose_lives_in_its_own_namespace(execution, namespace):
    with pytest.raises(ValidationError):
        X.assignment_for(execution, namespace=namespace, role="excluded" if execution is TECH else "training")


# -- historical records (P12) -------------------------------------------------------------------------------------------


def test_records_from_before_keep_bytes_and_ids_and_never_become_eligible(chains):
    c = chains["legacy"]
    data = c.assignment.to_dict()
    assert "execution" not in data and '"execution":' not in json.dumps(data)
    assert load_record(data) == c.assignment
    old = tb.collection("cq_" + "1" * 24, "lgrp_" + "2" * 24, "training", "rolemf_" + "3" * 24, tb.RELEASE_ID)
    # the id that the unchanged code computed for this content before TV-I2.1
    assert old["assignment_id"] == OLD_ID == CollectionAssignment.model_validate(old).assignment_id
    assert population_problems([c.assignment], c.provenance) == []           # still usable in its original scope
    assert any("states no purpose" in b for b in scientific_blockers(*c.records))


def test_an_old_scientific_looking_record_without_purpose_is_refused(chains):
    a = X.assignment_for(None, namespace="scientific")                # readable, as before ...
    s = chains["scientific"]
    problems = scientific_blockers(a, *s.records[1:])                 # ... and never eligible
    assert any("states no purpose" in p for p in problems) and any("assignment" in p for p in problems)


# -- derived eligibility (P4, P5, section 6) -------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["legacy", "synthetic", "technical", "feed"])
def test_only_scientific_material_can_reach_the_authorization_question(chains, name):
    c = chains[name]
    b = scientific_blockers(*c.records)
    assert any(x.startswith(("purpose:", "lineage: the assignment states no purpose")) for x in b)
    assert any("not a scientific-namespace record" in x for x in b)
    with pytest.raises(SafetyGateError, match="not scientifically eligible"):
        require_scientific(*c.records)


def test_a_consistent_scientific_chain_without_authorization_is_not_eligible(chains):
    assert scientific_blockers(*chains["scientific"].records) == ["authorization: no owner-signed scientific plan"]


def test_missing_records_are_reasons(chains):
    r = chains["scientific"].records
    for i, name in enumerate(("assignment", "attempt", "trace", "capture manifest", "storage record")):
        assert f"lineage: no {name}" in scientific_blockers(*r[:i], None, *r[i + 1:])


def _plan(c, candidates, **over):
    from selfcorr.research.rounds import admission_frame

    ctx = tb.readiness_context("pilot_2k", bound={**tb.READINESS_BOUND, "release_id": c.assignment.dedup_release_id,
                                                  "model_id": "tiny_llama_4l", "model_revision": X.REVISION,
                                                  "tokenizer_revision": X.REVISION})
    frame = admission_frame(candidates)[1]
    return A.plan_for(ctx, **{**dict(purpose="scientific", valid_from=A.T0 - timedelta(days=36500),
                                     expires_at=A.T0 + timedelta(days=36500),
                                     policies={"collection.candidates": f"1 questions, sha256 {frame}"}), **over})


def test_eligibility_follows_from_the_signature_over_the_exact_candidates(chains, tmp_path):
    """With a DISPOSABLE key and a stand-in for the production trust; nothing is enrolled anywhere."""
    owner, other = A.DisposableSigner(tmp_path / "k"), A.DisposableSigner(tmp_path / "o")
    d = owner.trust_directory(tmp_path / "t", purpose="production")
    prod = T.TrustConfiguration("production", owner.name, d, (d / "allowed_signers").read_text("utf-8"), "0" * 64)
    c, tech = chains["scientific"], chains["technical"]
    frame = [c.assignment]
    good = owner.approve(_plan(c, frame))

    def ask(chain=c, approval=good, trust=prod, candidates=frame):
        return scientific_blockers(*chain.records, candidates=candidates, approval=approval, trust=trust)

    assert ask() == []
    assert ask(approval=other.approve(_plan(c, frame)))
    assert ask(trust=None) and ask(candidates=[])
    more = [c.assignment, X.assignment_for(SCI, position=1)]
    assert ask(candidates=more) == ["authorization: the candidate frame is not the approved one"]
    # the same signature and the same good will change nothing for technical work, whatever it achieved
    assert "purpose: technical_validation is permanently excluded from scientific use" in ask(tech)
    signed_for_it = owner.approve(_plan(tech, [tech.assignment]))
    assert any("permanently excluded" in p for p in ask(tech, signed_for_it, candidates=[tech.assignment]))
    A.revoke(d, plans=[good.plan.plan_id])
    assert ask() == ["authorization: the approval was revoked"]


def test_a_technical_plan_is_verified_by_no_trust_configuration(chains, tmp_path):
    owner = A.DisposableSigner(tmp_path / "k")
    ctx = tb.readiness_context("bounded_pretrained_validation")
    plan = A.plan_for(ctx, purpose="technical_validation")
    trust = T.load_synthetic_trust(owner.trust_directory(tmp_path / "t"))
    from selfcorr.authorization.verify import AuthorizationRefused, verify_approval

    d = owner.trust_directory(tmp_path / "p", purpose="production")
    prod = T.TrustConfiguration("production", owner.name, d, (d / "allowed_signers").read_text("utf-8"), "0" * 64)
    for t in (trust, prod):
        with pytest.raises(AuthorizationRefused, match="technical_validation plan cannot be verified"):
            verify_approval(owner.approve(plan), t, now=A.T0 + timedelta(days=1))
    with pytest.raises(ValidationError, match="no bounded validation operation"):
        A.plan_for(tb.readiness_context("pilot_2k"), purpose="technical_validation")


# -- attacks on the chain (P13) ----------------------------------------------------------------------------------------------


def test_every_intact_chain_is_consistent(chains):
    for name in ("synthetic", "technical", "feed", "scientific"):
        assert lineage_problems(*chains[name].records) == [], name


def test_relabelling_any_record_of_a_technical_chain_is_found(chains):
    t, s = chains["technical"], chains["scientific"]
    sci = s.provenance.model_dump(mode="json")
    for i, name in enumerate(("attempt", "trace", "capture manifest", "storage record"), start=1):
        try:
            forged = remade(t.records[i], provenance=sci)            # valid on its own: ids do not contain provenance
        except ValidationError:
            assert name == "storage record"                          # its id covers the complete content
            continue
        r = list(t.records)
        r[i] = forged
        assert any(name in p for p in lineage_problems(*r)), name
        assert scientific_blockers(*r)
    relabelled = [t.assignment, *(remade(x, provenance=sci) for x in t.records[1:4]), None]
    assert len(lineage_problems(*relabelled)) >= 3


def test_substituting_records_across_purposes_is_found(chains):
    t, s = chains["technical"].records, chains["scientific"].records
    for i in range(5):
        mixed = list(s)
        mixed[i] = t[i]
        assert lineage_problems(*mixed), i
        assert len(scientific_blockers(*mixed)) > 1, i


def test_a_trace_bound_to_another_assignment_does_not_borrow_its_purpose(chains):
    t, s = chains["technical"], chains["scientific"]
    bind = {**t.trace.binding.model_dump(), "collection_assignment_id": s.assignment.assignment_id}
    try:
        forged = remade(t.trace, binding=bind, provenance=s.provenance.model_dump(mode="json"))
    except ValidationError:
        return                                                       # the attempt id already contradicts it
    assert any("attempt" in p or "research_role" in p for p in lineage_problems(s.assignment, s.attempt, forged))


def test_a_controlled_feed_cannot_be_presented_as_natural(chains):
    f = chains["feed"]
    assert f.trace.generation_kind == "controlled"
    natural = remade(f.trace, generation_kind="natural")
    assert any("controlled_incremental_feed" in p for p in lineage_problems(f.assignment, f.attempt, natural))
    with pytest.raises(ValidationError, match="never becomes a scientific trace"):
        remade(f.trace, provenance=chains["scientific"].provenance.model_dump(mode="json"))


def test_removing_the_purpose_breaks_the_assignment(chains):
    data = chains["technical"].assignment.to_dict()
    del data["execution"]
    with pytest.raises(ValidationError):
        CollectionAssignment.model_validate(data)
    data = chains["scientific"].assignment.to_dict()
    del data["execution"]
    with pytest.raises(ValidationError, match="assignment_id"):
        CollectionAssignment.model_validate(data)


def test_records_survive_a_round_trip_without_changing_their_answer(chains):
    kinds = (CollectionAssignment, GenerationAttempt, ReasoningTrace, CaptureManifest)
    for c in chains.values():
        again = [load_record(json.loads(json.dumps(r.to_dict()))) for r in c.records]
        assert all(isinstance(r, k) for r, k in zip(again, kinds))
        assert scientific_blockers(*again) == scientific_blockers(*c.records)


# -- retry, storage and recovery (P7, P11) --------------------------------------------------------------------------------------


def test_a_retry_keeps_the_purpose(chains):
    c = chains["technical"]
    aid, pinned = c.assignment.assignment_id, dict(model_revision=X.REVISION, tokenizer_revision=X.REVISION)

    def attempts(second):
        first = tb.attempt(aid, X.QUESTION, status="failed_technical", failure="hardware_fault",
                           provenance=c.provenance.model_dump(mode="json"), **pinned)
        return [GenerationAttempt.model_validate(first), GenerationAttempt.model_validate(tb.attempt(
            aid, X.QUESTION, 2, retry_reason="hardware_fault", provenance=second.model_dump(mode="json"), **pinned))]

    limited = c.assignment.model_copy(update={"technical_retry_limit": 1})
    check_attempt_history(limited, attempts(c.provenance))
    with pytest.raises(SchemaError, match="another namespace"):
        check_attempt_history(limited, attempts(chains["scientific"].provenance))


def test_a_store_holds_one_namespace(chains, tmp_path):
    t = chains["technical"]
    assert t.store.namespace == "technical"
    root = t.store.root
    for wrong in ("test", "scientific"):
        with pytest.raises(Exception, match="was opened as"):
            LocalActivationStore(root, namespace=wrong)
    assert LocalActivationStore(root).namespace == "technical"
    plain = LocalActivationStore(tmp_path / "plain", create=True)
    assert plain.namespace == "test"                                    # no declaration, no real material
    with pytest.raises(Exception, match="refused"):
        plain.publish_record(t.storage)


def test_copying_keeps_the_purpose_and_the_copy_is_no_more_eligible(chains, tmp_path):
    t = chains["technical"]
    dst = LocalActivationStore(tmp_path / "copy", create=True, role="backup", namespace="technical")
    with pytest.raises(SafetyGateError, match="a purpose never changes"):
        verified_copy(t.store, dst, t.manifest.capture_manifest_id, provenance=chains["scientific"].provenance)
    sci = LocalActivationStore(tmp_path / "sci", create=True, role="backup", namespace="scientific")
    with pytest.raises(Exception, match="refused"):
        verified_copy(t.store, sci, t.manifest.capture_manifest_id, provenance=t.provenance)
    assert sci.read_record(t.manifest.capture_manifest_id) is None
    moved = verified_copy(t.store, dst, t.manifest.capture_manifest_id, provenance=t.provenance)
    before, after = scientific_blockers(*t.records), scientific_blockers(*t.records[:4], moved)
    assert before == after and any("permanently excluded" in p for p in after)


def test_recovery_and_republication_cannot_change_the_purpose(chains, tmp_path):
    c = X.chain(tmp_path / "crashed", "technical_validation", finalize=False)      # stopped before its storage record
    recover_store(c.store)
    sha = manifest_sha256(c.manifest)
    for other in ("scientific", "synthetic"):
        with pytest.raises(SafetyGateError, match="a purpose never changes"):
            republish_trace(c.store, c.manifest, sha, chains[other].provenance)
    relabelled = remade(c.manifest, provenance=chains["scientific"].provenance.model_dump(mode="json"))
    with pytest.raises(Exception, match="refused"):                                 # manifest and caller agree; the store does not
        republish_trace(c.store, relabelled, manifest_sha256(relabelled), chains["scientific"].provenance)
    assert c.store.read_record(c.manifest.capture_manifest_id) is None
    rec = republish_trace(c.store, c.manifest, sha, c.provenance)
    assert rec.storage_status == "complete"
    assert lineage_problems(*c.records[:4], rec) == []
    assert any("permanently excluded" in p for p in scientific_blockers(*c.records[:4], rec))


# -- population consumers (P4, P9, P10) -----------------------------------------------------------------------------------------------


def test_population_scope_refuses_everything_but_one_kind_of_synthetic_material(chains):
    prov = chains["synthetic"].provenance
    a = {k: c.assignment for k, c in chains.items()}
    require_population_scope([a["synthetic"]], prov)
    require_population_scope([a["legacy"]], prov)
    require_population_scope([X.assignment_for(ExecutionIdentity(purpose="synthetic_test",
                                                                 input_origin="synthetic_fixture"))], prov)
    for bad in ([a["technical"]], [a["feed"]], [a["scientific"]], [a["synthetic"], a["technical"]]):
        with pytest.raises(SafetyGateError, match="refused as research material"):
            require_population_scope(bad, prov)
    with pytest.raises(SafetyGateError, match="mixed"):
        require_population_scope([a["synthetic"], a["legacy"]], prov)
    for origin in ("controlled_incremental_feed", "controlled_prefilled_context", "negative_control",
                   "injected_defect", "reference_computation"):
        x = X.assignment_for(ExecutionIdentity(purpose="synthetic_test", input_origin=origin))
        with pytest.raises(SafetyGateError, match="no natural generation"):
            require_population_scope([x], prov)
    for ns in ("technical", "scientific"):                              # no real output is served, whatever goes in
        with pytest.raises(SafetyGateError, match="derived scientific eligibility"):
            require_population_scope([], X.provenance_for(ns))


def test_instrumentation_does_not_count_a_feed_as_natural_generation(chains):
    from selfcorr.downstream.instrumentation import InstrumentationRefused, generation_counters

    assert generation_counters(chains["synthetic"].trace)
    with pytest.raises(InstrumentationRefused):
        generation_counters(chains["feed"].trace)


def test_dataset_reservoir_and_sae_consumers_ask_before_reading_anything(chains):
    """Records that only claim to belong: each consumer refuses on the purpose, before it needs any other content."""
    from types import SimpleNamespace as NS

    from selfcorr.downstream.observations import build_observation_set
    from selfcorr.downstream.sae import sae_view
    from selfcorr.research.reservoir import _check_item

    prov = chains["synthetic"].provenance
    feed = ExecutionIdentity(purpose="synthetic_test", input_origin="controlled_incremental_feed")
    for execution in (TECH, feed):
        e = NS(eligibility_id="telig_x", execution=execution, provenance=prov)
        pop = NS(kind="natural_training", task="P2", horizon_tokens=None, provenance=prov, members=[NS(eligibility_id="telig_x")])
        with pytest.raises(SafetyGateError, match="refused as research material"):
            build_observation_set(pop, [e], anchor_sets={}, subjects={}, provenance=prov)
        with pytest.raises(SafetyGateError, match="refused as research material"):
            _check_item(NS(trace_id="rtrace_x", execution=execution), None, None, prov)
    for name in ("technical", "scientific"):
        with pytest.raises(SafetyGateError, match="a purpose never changes"):
            sae_view(NS(provenance=chains[name].provenance), [], None, provenance=prov)


def _audit(*parts):
    from selfcorr.validation.lineage import LineageBundle, audit_lineage

    a, att, tr, m, st = (list(x) for x in zip(*parts))
    return [p.problem for p in audit_lineage(LineageBundle(
        assignments=a, attempts=att, traces={t.trace_id: (t, "0" * 64) for t in tr},
        captures={c.capture_manifest_id: (c, manifest_sha256(c)) for c in m}, storage=st), max_records=100).problems]


def test_the_release_lineage_audit_reports_mixed_and_relabelled_corpora(chains):
    s, t = chains["scientific"], chains["technical"]
    marks = ("purpose or input origin differs", "namespace")
    assert not [p for c in (s, t, chains["synthetic"]) for p in _audit(c.records) if any(k in p for k in marks)]
    assert any("purpose or input origin differs" in p for p in _audit(s.records, t.records))
    relabelled = list(t.records)
    relabelled[2] = remade(t.trace, provenance=s.provenance.model_dump(mode="json"))
    assert any("namespace of its assignment" in p for p in _audit(relabelled))
    f = chains["feed"]
    natural = list(f.records)
    natural[2] = remade(f.trace, generation_kind="natural")
    assert any("controlled_incremental_feed input" in p for p in _audit(natural))
