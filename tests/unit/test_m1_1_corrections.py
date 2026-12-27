"""M1.1 corrective contract tests: lifecycle compatibility at leakage-group level (D-161), derived evaluation
populations (D-162), manifest identity binding, release-level integrity, historical provenance enrichment (D-163),
capture cross-record provenance and layer scope, retention temporal semantics (D-164) and operation readiness
binding (D-165). Synthetic, explicitly constructed records only; nothing runs."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from pydantic import ValidationError

from selfcorr.config.registry import Registry
from selfcorr.contracts import load_record
from selfcorr.contracts.annotation_lifecycle import EvaluationPartition
from selfcorr.contracts.capture import (CaptureManifest, capture_validation_pending, check_manifest_against_attempt,
                                        check_manifest_against_model, check_manifest_against_trace, completeness,
                                        primary_sweep_status)
from selfcorr.contracts.collection import GenerationAttempt, generation_attempt_id
from selfcorr.contracts.operation_readiness import OPERATION_GATES, evaluate_operation, prerequisite_closure
from selfcorr.contracts.pool import (CanonicalQuestion, DedupReleaseManifest, LeakageGroup, QuestionRelationship,
                                     canonical_question_id, check_dedup_release, leakage_group_id,
                                     population_content_digest)
from selfcorr.contracts.positions import PositionSet
from selfcorr.contracts.reasoning_trace import (HistoricalProvenanceClaim, ReasoningTrace, check_historical_claim,
                                                from_legacy_generation_trace, historical_view, primary_corpus_blockers)
from selfcorr.contracts.retention import RetentionRecord, check_retention_history
from selfcorr.contracts.roles import (DerivedEvaluationPopulation, RoleAssignment, RoleAssignmentManifest,
                                      check_derived_membership_unchanged, check_derived_population,
                                      check_frozen_assignments_preserved, check_lifecycle_compatibility,
                                      check_manifest_against_release, derived_population_id, membership_digest,
                                      partition_digest)
from selfcorr.errors import SchemaError
from selfcorr.storage.ids import artifact_id
from selfcorr.testing import builders as b
from selfcorr.testing import target_builders as tb

from tests.unit.test_m1_pool_roles import (CQ1, CQ3, CQ4, CQP, EQ, G1, G34, GP, REL, S1, S2, S3, S4, SP, _pool,
                                           _release, _standard_assignments)

# ============================================================================== lifecycle compatibility (D-161)


def _partition(entries, *, release_id=None, pid="lifecycle-v1"):
    data = {"partition_id": pid, "entries": entries, "provenance": b.provenance(),
            "near_duplicate_protection": "final_dedup_release" if release_id else "pending_global_dedup",
            "dedup_release_id": release_id}
    return EvaluationPartition.model_validate(data)


def _entry(item, role, *, group=None, question=None):
    e = {"item_id": item, "source_kind": "natural_discovery", "role": role,
         "problem_group": f"dedup:{group}" if group else f"exact:{item}",
         "group_key_source": "global_dedup" if group else "exact_normalized", "duplicate_group_id": group,
         "source_ids": {"canonical_question_id": question} if question else {}}
    return e


def _manifest(rel, assignments, partitions=(), **kw):
    refs = [{"partition_id": p.partition_id, "partition_sha256": partition_digest(p)} for p in partitions]
    return RoleAssignmentManifest.model_validate(tb.role_manifest(rel.release_id, assignments,
                                                                  lifecycle_evidence=refs, **kw))


def _assignments(g1_roles=("training",), g1_life=(), g34_roles=("natural_final_evaluation",), g34_life=()):
    return [tb.assignment(G1, [CQ1], list(g1_roles), lifecycle=list(g1_life)),
            tb.assignment(G34, [CQ3, CQ4], list(g34_roles), lifecycle=list(g34_life)),
            tb.assignment(GP, [CQP], ["protected_external_evaluation"], protected=True)]


def test_judge_development_group_may_be_reused_for_training_and_keeps_its_history():
    rel = _release()
    part = _partition([_entry("t1", "judge_development", group=G1)], release_id=rel.release_id)
    m = _manifest(rel, _assignments(g1_life=["judge_development"]), [part])
    rep = check_lifecycle_compatibility(m, [part])
    assert rep["established"] and rep["groups"][G1]["pairs"] == {"judge_development/training":
                                                                 "compatible_pending_eligibility"}
    assert m.group(G1).lifecycle_roles == ["judge_development"]             # development history preserved
    # compatibility is not scientific eligibility
    assert rep["scientific_eligibility"] == "not_established_by_lifecycle_compatibility"
    # the history cannot be dropped in a later manifest version
    v2 = _manifest(rel, _assignments(), [part], version=2, previous=m.manifest_id)
    with pytest.raises(SchemaError, match="cannot be removed"):
        check_frozen_assignments_preserved(m, v2)


def test_development_data_never_enters_independent_final_evaluation_group_wide():
    rel = _release()
    with pytest.raises(ValidationError, match="incompatible with research role"):
        RoleAssignment(**tb.assignment(G34, [CQ3, CQ4], ["natural_final_evaluation"], lifecycle=["judge_development"]))
    # authoritative evidence about question A (CQ3) excludes its leakage-relevant sibling B (CQ4) too
    part = _partition([_entry("t3", "judge_development", question=CQ3)])
    m = _manifest(rel, _assignments(), [part])
    with pytest.raises(SchemaError, match="every member of the leakage group"):
        check_lifecycle_compatibility(m, [part])
    for role in ("balanced_final_evaluation", "independent_confirmation"):
        with pytest.raises(ValidationError, match="incompatible"):
            RoleAssignment(**tb.assignment(G34, [CQ3, CQ4], [role], lifecycle=["prompt_development"]))


@pytest.mark.parametrize("roles", [["training"], ["natural_training_reservoir"],
                                   ["training", "natural_training_reservoir"]])
def test_independent_acceptance_is_protected_from_classifier_and_sae_training(roles):
    rel = _release()
    with pytest.raises(ValidationError, match="incompatible"):
        RoleAssignment(**tb.assignment(G1, [CQ1], roles, lifecycle=["independent_acceptance"]))
    part = _partition([_entry("a1", "independent_acceptance", group=G1)], release_id=rel.release_id)
    m = _manifest(rel, _assignments(g1_roles=roles), [part])
    with pytest.raises(SchemaError, match="incompatible"):
        check_lifecycle_compatibility(m, [part])


def test_missing_or_unattributable_lifecycle_evidence_never_establishes_compatibility():
    rel = _release()
    m = _manifest(rel, _assignments())
    rep = check_lifecycle_compatibility(m, [])
    assert not rep["established"] and "no authoritative lifecycle evidence" in rep["blockers"][0]
    part = _partition([_entry("x", "calibration")])                 # neither group-bound nor question-bound
    m = _manifest(rel, _assignments(), [part])
    assert not check_lifecycle_compatibility(m, [part])["established"]
    unbound = _partition([], pid="lifecycle-v2")
    assert not check_lifecycle_compatibility(_manifest(rel, _assignments()), [unbound])["established"]
    # undecided pairs (development data in the SAE reservoir) stay unestablished, not silently allowed
    part = _partition([_entry("d", "judge_development", group=G1)], release_id=rel.release_id)
    m = _manifest(rel, _assignments(g1_roles=("training", "natural_training_reservoir"),
                                    g1_life=["judge_development"]), [part])
    rep = check_lifecycle_compatibility(m, [part])
    assert not rep["established"] and any("no recorded decision" in x for x in rep["blockers"])
    # rare-event challenge is a frozen judge-evaluation role, not a development role
    part = _partition([_entry("r", "rare_event_challenge", group=G1)], release_id=rel.release_id)
    m = _manifest(rel, _assignments(g1_life=["rare_event_challenge"]), [part])
    assert not check_lifecycle_compatibility(m, [part])["established"]


def test_declarations_must_match_evidence_and_changed_evidence_needs_a_new_manifest_version():
    rel = _release()
    part = _partition([_entry("t1", "judge_development", group=G1)], release_id=rel.release_id)
    with pytest.raises(SchemaError, match="differ from the authoritative evidence"):
        check_lifecycle_compatibility(_manifest(rel, _assignments(), [part]), [part])
    m1 = _manifest(rel, _assignments(g1_life=["judge_development"]), [part])
    updated = _partition([_entry("t1", "judge_development", group=G1),
                          _entry("t2", "judge_development", group=G1)], release_id=rel.release_id)
    with pytest.raises(SchemaError, match="differs from the version bound"):
        check_lifecycle_compatibility(m1, [updated.model_copy(update={"partition_id": "lifecycle-v1"})])
    m2 = _manifest(rel, _assignments(g1_life=["judge_development"]), [updated], version=2, previous=m1.manifest_id)
    check_frozen_assignments_preserved(m1, m2)                    # newly recorded exposure is history, not a rewrite
    assert check_lifecycle_compatibility(m2, [updated])["established"]
    assert m1.manifest_id != m2.manifest_id and load_record(m1.to_dict()) == m1


# ============================================================================== derived evaluation (D-162)

T0 = tb.T0


def _policy(inputs=("annotation_class_labels", "random_seed"), **kw):
    data = {"policy_id": "balanced-subset", "policy_version": "1", "selection_inputs": list(inputs),
            "label_source": "annotation-methodology-v1/rubric-dev-v2", "seed": 4, "frozen_at": T0.isoformat()}
    data.update(kw)
    return data


def _derived(parent, members=None, *, stage="membership_frozen", policy=None, **kw):
    from selfcorr.contracts.roles import DerivedMember, DerivedSelectionPolicy

    pol = DerivedSelectionPolicy(**(policy or _policy()))
    data = {"population_id": derived_population_id(parent.manifest_id, parent.version, parent.dedup_release_id, pol),
            "parent_manifest_id": parent.manifest_id, "parent_manifest_version": parent.version,
            "dedup_release_id": parent.dedup_release_id, "selection_policy": pol.model_dump(mode="json"),
            "stage": stage, "provenance": b.provenance()}
    if stage == "membership_frozen":
        mem = [DerivedMember(**m) for m in members]
        data.update(members=[m.model_dump() for m in mem], membership_sha256=membership_digest(mem),
                    membership_frozen_at=(T0 + timedelta(days=30)).isoformat())
    data.update(kw)
    return DerivedEvaluationPopulation.model_validate(data)


def _parent():
    rel = _release()
    return _manifest(rel, _standard_assignments())


def test_balanced_evaluation_as_predefined_subset_of_natural_final_evaluation():
    parent = _parent()
    policy_only = _derived(parent, stage="policy_frozen")
    full = _derived(parent, [{"canonical_question_id": CQ3, "leakage_group_id": G34, "trace_ids": ["rtrace_" + "1" * 24]}])
    check_derived_population(full, parent)                    # a subset of the group's questions is allowed
    check_derived_membership_unchanged(policy_only, full)
    assert full.independent_of_parent is False and full.relationship == "nested_subset_of_parent"
    assert load_record(full.to_dict()) == full
    # base allocation stays outcome-blind: the parent group was assigned before generation
    assert all(a.selection_basis == "outcome_blind" for a in parent.assignments)
    with pytest.raises(ValidationError):
        _derived(parent, [{"canonical_question_id": CQ3, "leakage_group_id": G34}], independent_of_parent=True)
    changed = _derived(parent, [{"canonical_question_id": CQ4, "leakage_group_id": G34}])
    with pytest.raises(SchemaError, match="cannot change"):
        check_derived_membership_unchanged(full, changed)


def test_derived_population_parent_and_member_validation():
    parent = _parent()
    with pytest.raises(SchemaError, match="not a member of the parent population"):
        check_derived_population(_derived(parent, [{"canonical_question_id": CQ1, "leakage_group_id": G34}]), parent)
    with pytest.raises(SchemaError, match="not the frozen natural final evaluation"):
        check_derived_population(_derived(parent, [{"canonical_question_id": CQ1, "leakage_group_id": G1}]), parent)
    other = _manifest(_release(), _standard_assignments(), version=2, previous=parent.manifest_id)
    good = _derived(parent, [{"canonical_question_id": CQ3, "leakage_group_id": G34}])
    with pytest.raises(SchemaError, match="different parent manifest or version"):
        check_derived_population(good, other)                 # missing / wrong parent
    wrong_release = _derived(parent, [{"canonical_question_id": CQ3, "leakage_group_id": G34}],
                             dedup_release_id="drel_" + "9" * 24, population_id=derived_population_id(
                                 parent.manifest_id, parent.version, "drel_" + "9" * 24,
                                 good.selection_policy))
    with pytest.raises(SchemaError, match="different dedup release"):
        check_derived_population(wrong_release, parent)
    with pytest.raises(ValidationError, match="before its policy was frozen"):
        _derived(parent, [{"canonical_question_id": CQ3, "leakage_group_id": G34}],
                 membership_frozen_at=(T0 - timedelta(days=1)).isoformat())


@pytest.mark.parametrize("bad", ["classifier_scores", "classifier_performance", "classifier_errors",
                                 "intervention_outcomes"])
def test_classifier_dependent_selection_policies_are_rejected(bad):
    with pytest.raises(ValidationError, match="depend on classifier or intervention results"):
        _derived(_parent(), stage="policy_frozen", policy=_policy(("annotation_class_labels", bad)))
    with pytest.raises(ValidationError, match="label source"):
        _derived(_parent(), stage="policy_frozen", policy=_policy(("annotation_class_labels",), label_source=None))


def test_independent_balanced_and_natural_evaluations_and_strict_separation():
    a = RoleAssignment(**tb.assignment(G1, [CQ1], ["balanced_final_evaluation"]))
    b2 = RoleAssignment(**tb.assignment(G34, [CQ3, CQ4], ["natural_final_evaluation"]))
    assert a.frozen and b2.frozen                              # two independent, group-disjoint evaluations
    for roles in (["training", "natural_calibration"], ["natural_calibration", "natural_final_evaluation"],
                  ["training", "natural_final_evaluation"], ["balanced_final_evaluation", "natural_final_evaluation"],
                  ["natural_training_reservoir", "balanced_final_evaluation"]):
        with pytest.raises(ValidationError, match="incompatible"):
            RoleAssignment(**tb.assignment(G1, [CQ1], roles))
    RoleAssignment(**tb.assignment(G1, [CQ1], ["training", "natural_training_reservoir"]))


# ============================================================================== manifest identity (6)


def test_consequential_assignment_metadata_is_bound_to_the_manifest_identity():
    rel = _release()
    base = _manifest(rel, _assignments())
    exposed = _manifest(rel, _assignments(g1_life=["judge_development"]))
    assert base.manifest_id != exposed.manifest_id
    tampered = base.to_dict()
    tampered["assignments"][0]["lifecycle_roles"] = ["judge_development"]
    with pytest.raises(ValidationError, match="derived from the manifest content"):
        RoleAssignmentManifest.model_validate(tampered)
    validated = base.to_dict()
    validated["validation_state"] = "validated"
    with pytest.raises(ValidationError, match="derived from the manifest content"):
        RoleAssignmentManifest.model_validate(validated)
    _, groups = _pool(rel.release_id)
    wrong = [tb.assignment(G1, [CQ1], ["training"], protected=False),
             tb.assignment(G34, [CQ3, CQ4], ["natural_final_evaluation"]),
             tb.assignment(GP, [CQP], ["excluded"], protected=False)]
    with pytest.raises(SchemaError, match="protection differs"):
        check_manifest_against_release(_manifest(rel, wrong), rel, groups)


def test_frozen_assignment_fields_cannot_change_in_later_versions():
    rel = _release()
    v1 = _manifest(rel, _standard_assignments())
    later = _standard_assignments()
    later[1] = {**later[1], "assigned_in_version": 2}
    v2 = _manifest(rel, later, version=2, previous=v1.manifest_id)
    with pytest.raises(SchemaError, match="frozen evaluation assignment"):
        check_frozen_assignments_preserved(v1, v2)
    v2b = _manifest(rel, _standard_assignments()[:2], version=2, previous=v1.manifest_id)
    with pytest.raises(SchemaError, match="cannot disappear"):
        check_frozen_assignments_preserved(v1, v2b)


# ============================================================================== release integrity (7)


def _custom_release(questions, groups, relationships, **kw):
    data = tb.release([q.canonical_question_id for q in questions], [g.leakage_group_id for g in groups],
                      [r.relationship_id for r in relationships], **kw)
    return DedupReleaseManifest.model_validate(data)


def _split_pool(release_id):
    """CQ3 and CQ4 are leakage-relevant but placed in separate (individually valid) groups."""
    g3, g4 = leakage_group_id([CQ3]), leakage_group_id([CQ4])
    q3 = CanonicalQuestion.model_validate(tb.canonical([S3], group=g3, release=release_id))
    q4 = CanonicalQuestion.model_validate(tb.canonical([S4], group=g4, release=release_id))
    return [q3, q4], [LeakageGroup.model_validate(tb.group([CQ3], release=release_id)),
                      LeakageGroup.model_validate(tb.group([CQ4], release=release_id))]


def test_verified_leakage_relevance_across_groups_is_rejected():
    rel = _custom_release(*_split_pool(tb.RELEASE_ID), [REL])
    qs, gs = _split_pool(rel.release_id)
    from selfcorr.contracts.pool import check_leakage_group

    for g in gs:
        check_leakage_group(g, qs, [REL])                      # each group alone is valid
    with pytest.raises(SchemaError, match="are in different leakage groups"):
        check_dedup_release(rel, qs, gs, [REL])


def test_release_rejects_extraneous_members_conflicting_sources_and_missing_evidence():
    rel = _release()
    qs, gs = _pool(rel.release_id)
    check_dedup_release(rel, qs, gs, [EQ, REL])
    unknown = canonical_question_id([tb.source_id("deepmath_103k", "999")])
    gx_data = tb.group([CQ1, unknown], justification=[REL.relationship_id])
    rel_x = _custom_release(qs, [LeakageGroup.model_validate(gx_data), gs[1], gs[2]], [EQ, REL])
    qs_x, gs_x = _pool(rel_x.release_id)
    gx = LeakageGroup.model_validate({**gx_data, "dedup_release_id": rel_x.release_id})
    with pytest.raises(SchemaError, match="not a canonical question of the release"):
        check_dedup_release(rel_x, qs_x, [gx, gs_x[1], gs_x[2]], [EQ, REL])
    # a source record in two canonical questions
    dup = CanonicalQuestion.model_validate(tb.canonical([S1], group=leakage_group_id([canonical_question_id(
        [S1["source_record_id"]])]), release=rel.release_id))
    dup_group = LeakageGroup.model_validate(tb.group([dup.canonical_question_id], release=rel.release_id))
    rel2 = _custom_release([*qs, dup], [*gs, dup_group], [EQ, REL])
    qs2, gs2 = _pool(rel2.release_id)
    dup2 = CanonicalQuestion.model_validate({**dup.to_dict(), "dedup_release_id": rel2.release_id})
    g2 = LeakageGroup.model_validate({**dup_group.to_dict(), "dedup_release_id": rel2.release_id})
    with pytest.raises(SchemaError, match="belongs to two canonical questions"):
        check_dedup_release(rel2, [*qs2, dup2], [*gs2, g2], [EQ, REL])
    # missing relationship evidence
    with pytest.raises(SchemaError, match="digest does not match|unknown relationship"):
        check_dedup_release(rel, qs, gs, [REL])


def test_verified_equivalence_must_be_consistent_with_canonical_identities():
    cross = tb.make_relationship("source_record", S1["source_record_id"], S3["source_record_id"])
    rel = _custom_release(*_pool(tb.RELEASE_ID), [EQ, REL, cross])
    qs, gs = _pool(rel.release_id)
    with pytest.raises(SchemaError, match="sit in different canonical questions"):
        check_dedup_release(rel, qs, gs, [EQ, REL, cross])
    with pytest.raises(ValidationError, match="derived from the pair"):   # a verdict cannot change under its id
        QuestionRelationship.model_validate({**REL.to_dict(), "leakage_relevance": "uncertain", "status": "uncertain",
                                             "leakage_basis": []})


def test_protection_propagation_and_screening_counts():
    rel = _release()
    qs, gs = _pool(rel.release_id)
    wrong_sources = LeakageGroup.model_validate({**gs[2].to_dict(), "protected_sources": ["gsm8k"]})
    with pytest.raises(SchemaError, match="protected member sources"):
        check_dedup_release(rel, qs, [gs[0], gs[1], wrong_sources], [EQ, REL])
    miscount = _custom_release(qs, gs, [EQ, REL], protected_screening={
        "status": "complete", "protected_datasets": ["math500"], "overlapping_canonical_questions": 0})
    qs_m, gs_m = _pool(miscount.release_id)
    with pytest.raises(SchemaError, match="overlapping questions"):
        check_dedup_release(miscount, qs_m, gs_m, [EQ, REL])


def test_release_content_digests_bind_record_contents():
    q0, g0 = _pool(tb.RELEASE_ID)
    from selfcorr.contracts.pool import PopulationDigest, SourceInventoryEntry, dedup_release_id

    data = tb.release([q.canonical_question_id for q in q0], [g.leakage_group_id for g in g0],
                      [EQ.relationship_id, REL.relationship_id])
    for name, recs in (("canonical_questions", q0), ("leakage_groups", g0), ("relationships", [EQ, REL])):
        data[name] = {**data[name], "content_sha256": population_content_digest(recs)}
    data["release_id"] = dedup_release_id(
        data["engine_id"], data["dedup_config_sha256"], [SourceInventoryEntry(**i) for i in data["source_inventory"]],
        PopulationDigest(**data["canonical_questions"]), PopulationDigest(**data["leakage_groups"]),
        PopulationDigest(**data["relationships"]))
    bound = DedupReleaseManifest.model_validate(data)
    qs, gs = _pool(bound.release_id)                 # same contents, now referencing the bound release
    check_dedup_release(bound, qs, gs, [EQ, REL])
    tampered = CanonicalQuestion.model_validate({**qs[1].to_dict(), "pool_status": "quarantined",
                                                 "status_reasons": ["edited after release"]})
    with pytest.raises(SchemaError, match="contents differ"):
        check_dedup_release(bound, [qs[0], tampered, *qs[2:]], gs, [EQ, REL])
    with pytest.raises(ValidationError, match="binds the content digests"):
        DedupReleaseManifest.model_validate(tb.release(
            [q.canonical_question_id for q in q0], [g.leakage_group_id for g in g0],
            [EQ.relationship_id, REL.relationship_id], release_kind="scientific",
            provenance=b.scientific_provenance()))


def test_legacy_final_release_metadata_cannot_satisfy_revised_requirements():
    legacy = {"dataset_id": "deepmath_103k", "run_id": "dedup-x", "release_id": "dedup-x-jabc", "release": "final",
              "release_blockers": [], "records": 3, "splits": {"train": 3}}
    with pytest.raises(Exception):
        DedupReleaseManifest.model_validate(legacy)
    with pytest.raises(TypeError, match="not evidence"):
        evaluate_operation(tb.readiness_context("research_role_assignment"), [legacy])


# ============================================================================== historical enrichment (8)


def _claim(trace, **kw):
    data = {"trace_id": trace.trace_id, "claim_kind": "canonical_question_association", "status": "verified",
            "canonical_question_id": None, "source_record_id": None, "leakage_group_id": None,
            "dedup_release_id": None, "metadata": {}, "dispute_reason": None,
            "verification": {"method": "source_record_identity", "evidence_refs": ["problem-id-match"],
                             "verified_by": "auditor", "verified_at": tb.T0.isoformat()},
            "provenance": b.provenance()}
    data.update(kw)
    from selfcorr.contracts.reasoning_trace import ClaimVerification

    ver = None if data["verification"] is None else ClaimVerification(**data["verification"]).model_dump(mode="json")
    data["claim_id"] = artifact_id("historical_claim", {
        "trace": data["trace_id"], "kind": data["claim_kind"], "question": data["canonical_question_id"],
        "source": data["source_record_id"], "group": data["leakage_group_id"], "release": data["dedup_release_id"],
        "metadata": data["metadata"], "status": data["status"], "verification": ver})
    return HistoricalProvenanceClaim.model_validate(data)


def test_verified_historical_association_is_supplemental_and_changes_nothing_else():
    legacy = from_legacy_generation_trace(b.make_trace())
    before = legacy.to_json()
    member = tb.membership("deepmath_103k", "0", "What is 3 + 4?")
    cq = CanonicalQuestion.model_validate(tb.canonical([member], group=leakage_group_id(
        [canonical_question_id([member["source_record_id"]])])))
    claim = _claim(legacy, canonical_question_id=cq.canonical_question_id, dedup_release_id=cq.dedup_release_id)
    check_historical_claim(claim, legacy, question=cq)
    view = historical_view(legacy, [claim])
    assert view["verified_claims"] == {"canonical_question_association": claim.claim_id}
    assert view["execution_binding"] is None and view["activation_capture"] == "unknown"
    assert view["primary_corpus_blockers"] == primary_corpus_blockers(legacy) != []
    assert legacy.to_json() == before and legacy.binding is None
    assert load_record(claim.to_dict()) == claim


def test_historical_claims_cannot_fabricate_execution_or_activation_history():
    legacy = from_legacy_generation_trace(b.make_trace())
    for key in ("attempt_id", "activation_capture", "processed_generated_tokens", "rng_state", "binding"):
        with pytest.raises(ValidationError, match="cannot assert execution or activation history"):
            _claim(legacy, claim_kind="historical_metadata", metadata={key: "x"})
    other = tb.membership("deepmath_103k", "77", "Unrelated?")
    cq = CanonicalQuestion.model_validate(tb.canonical([other], group=leakage_group_id(
        [canonical_question_id([other["source_record_id"]])])))
    claim = _claim(legacy, canonical_question_id=cq.canonical_question_id, dedup_release_id=cq.dedup_release_id)
    with pytest.raises(SchemaError, match="not a member of the canonical question"):
        check_historical_claim(claim, legacy, question=cq)
    with pytest.raises(ValidationError, match="exactly for verified claims"):
        _claim(legacy, claim_kind="historical_metadata", metadata={"note": "x"}, status="unverified")
    disputed = _claim(legacy, claim_kind="historical_metadata", metadata={"note": "x"}, status="disputed",
                      verification=None, dispute_reason="conflicting audit")
    assert historical_view(legacy, [disputed])["disputed_claims"] == [disputed.claim_id]
    with pytest.raises(ValidationError):
        _claim(legacy, trace_id="rtrace_" + "0" * 24, claim_kind="historical_metadata", metadata={"note": "x"})


# ============================================================================== capture provenance (9)


def _capture_setup(**trace_over):
    from tests.unit.test_m1_collection_trace import _setup

    rel, man, coll = _setup()
    att_id = generation_attempt_id(coll.assignment_id, 1)
    m = CaptureManifest.model_validate(tb.manifest(trace_id=tb.reasoning_trace_id(att_id), attempt_id=att_id,
                                                   emitted=20, processed=19))
    attempt = GenerationAttempt.model_validate(tb.attempt(
        coll.assignment_id, coll.canonical_question_id, plan=(m.policy.policy_id, m.capture_plan_sha256),
        captures=[m.capture_manifest_id]))
    bind = tb.binding(coll.canonical_question_id, coll.leakage_group_id, coll.assignment_id, att_id, "training",
                      man.manifest_id, rel.release_id)
    trace = ReasoningTrace.model_validate(tb.reasoning_trace(bind, captures=[m.capture_manifest_id], **trace_over))
    return m, attempt, trace


def test_capture_identity_model_and_accounting_must_agree_across_records():
    m, attempt, trace = _capture_setup()
    check_manifest_against_attempt(m, attempt)
    check_manifest_against_trace(m, trace)
    other_trace = CaptureManifest.model_validate(tb.manifest(trace_id="rtrace_" + "e" * 24, attempt_id=m.attempt_id,
                                                             emitted=20, processed=19))
    with pytest.raises(SchemaError, match="different trace|does not list"):
        check_manifest_against_attempt(other_trace, attempt.model_copy(update={
            "capture_manifest_ids": [other_trace.capture_manifest_id]}))
    with pytest.raises(SchemaError, match="model or tokenizer revision"):
        check_manifest_against_attempt(m, GenerationAttempt.model_validate({**attempt.to_dict(),
                                                                            "model_revision": "1" * 40}))
    other_model = CaptureManifest.model_validate({**m.to_dict(), "model_id": "tiny_llama_32l",
                                                  "capture_manifest_id": m.capture_manifest_id})
    with pytest.raises(SchemaError, match="model identity"):
        check_manifest_against_trace(other_model, trace)
    with pytest.raises(SchemaError, match="tokenizer"):
        check_manifest_against_model(CaptureManifest.model_validate({**m.to_dict(), "tokenizer_revision": "2" * 40}),
                                     Registry.load().model("tiny_llama_4l"))


def test_absent_scientific_accounting_is_never_a_wildcard():
    m, attempt, trace = _capture_setup()
    unknown = GenerationAttempt.model_validate({**attempt.to_dict(), "processed_generated_tokens": None})
    with pytest.raises(SchemaError, match="does not record processed_generated_tokens"):
        check_manifest_against_attempt(m, unknown)
    m2, _, trace2 = _capture_setup(processed=19)
    no_accounting = ReasoningTrace.model_validate({**trace2.to_dict(), "processed_generated_tokens": None,
                                                   "terminal_token": "unknown"})
    with pytest.raises(SchemaError, match="does not record processed tokens"):
        check_manifest_against_trace(m2, no_accounting)


def test_capture_plan_and_layer_scope():
    reg = Registry.load()
    tiny = reg.model("tiny_llama_4l")
    full = CaptureManifest.model_validate(tb.manifest(trace_id="rtrace_" + "a" * 24, attempt_id="att_" + "b" * 24,
                                                      pol=tb.policy(scientific_scope="primary_layer_sweep")))
    assert primary_sweep_status(full, tiny)["satisfies_primary_sweep"]
    assert completeness(full)["status"] == "complete"
    subset = CaptureManifest.model_validate(tb.manifest(trace_id="rtrace_" + "a" * 24, attempt_id="att_" + "b" * 24,
                                                        pol=tb.policy(layers=[0, 1], scientific_scope="diagnostic")))
    assert completeness(subset)["status"] == "complete"       # complete relative to its own policy ...
    rep = primary_sweep_status(subset, tiny)                   # ... but not the approved primary sweep
    assert not rep["satisfies_primary_sweep"] and any("every decoder layer" in r for r in rep["reasons"])
    with pytest.raises(ValidationError, match="every decoder layer"):
        tb.policy(layers=[0, 1], scientific_scope="primary_layer_sweep")
    # changing the declared scope changes the plan digest fixed in the attempt
    m, attempt, _ = _capture_setup()
    rescoped = CaptureManifest.model_validate(tb.manifest(
        trace_id=m.trace_id, attempt_id=m.attempt_id, emitted=20, processed=19,
        pol=tb.policy(scientific_scope="primary_layer_sweep")))
    with pytest.raises(SchemaError, match="differs from the plan declared before execution"):
        check_manifest_against_attempt(rescoped, attempt.model_copy(update={
            "capture_manifest_ids": [rescoped.capture_manifest_id]}))


def test_detector_selection_stays_pending_until_verified():
    pol = tb.policy("causal_step_boundary", scientific_scope="primary_layer_sweep")
    m = CaptureManifest.model_validate(tb.manifest(trace_id="rtrace_" + "a" * 24, attempt_id="att_" + "b" * 24,
                                                   pol=pol, expected=PositionSet.of([10, 30])))
    assert m.selection_record_status == "unverified"
    assert any("not independently verified" in r for r in capture_validation_pending(m))
    assert not primary_sweep_status(m, Registry.load().model("tiny_llama_4l"))["satisfies_primary_sweep"]
    with pytest.raises(ValidationError, match="verification status"):
        CaptureManifest.model_validate({**m.to_dict(), "selection_record_status": None})


# ============================================================================== retention (10)

ART, SHA = "aidx_" + "a" * 24, "9" * 64


def _day(n):
    return (tb.T0 + timedelta(days=n)).isoformat()


def _decision(did, kind, day, *, evidence=(), scope="working_copy"):
    return {"decision_id": did, "kind": kind, "decided_by": "project owner", "decided_at": _day(day),
            "policy_id": "retention-policy", "policy_version": "1", "rationale": "review",
            "backup_evidence": list(evidence), "release_scope": scope if kind == "release_authorized" else None}


def _archive(day=9, **kw):
    e = {"kind": "verified_archive_copy", "location_ref": "archive:cold/aidx", "copy_sha256": SHA,
         "verified_at": _day(day), "verified_by": "storage audit"}
    e.update(kw)
    return e


def _req(rid, purpose, *, opened=0, closed=None):
    r = {"requirement_id": rid, "purpose": purpose, "status": "active" if closed is None else "satisfied",
         "opened_at": _day(opened), "policy_version": "retention-v1"}
    if closed is not None:
        r.update(closed_at=_day(closed), closure_evidence=f"{rid}-done")
    return r


def _ret(**kw):
    return RetentionRecord.model_validate(tb.retention(ART, artifact_location_ref="hot:shard/aidx", **kw))


def test_new_obligation_after_a_valid_release_makes_the_authorization_stale():
    v1 = _ret(requirements=[_req("p1", "probe_training:P1", closed=1)],
              decisions=[_decision("d1", "release_authorized", 10, evidence=[_archive()])])
    assert v1.authorization_state() == "current" and v1.release_authorized
    v2 = _ret(version=2, previous=v1.retention_record_id,
              requirements=[_req("p1", "probe_training:P1", closed=1), _req("sae", "sae_training", opened=12)],
              decisions=[_decision("d1", "release_authorized", 10, evidence=[_archive()])])
    check_retention_history(v1, v2)                             # history intact, the new obligation recorded
    assert v2.decisions[0].kind == "release_authorized"
    assert v2.authorization_state() == "stale" and not v2.release_authorized
    with pytest.raises(ValidationError, match="stale"):
        _ret(requirements=[_req("p1", "probe_training:P1", closed=1), _req("sae", "sae_training", opened=12)],
             decisions=[_decision("d1", "release_authorized", 10, evidence=[_archive()])],
             deletion={"decision_id": "d1", "status": "executed", "recorded_at": _day(13), "executed_by": "x"})
    # after the new obligation is satisfied, only a fresh explicit authorization makes release executable again
    v3_reqs = [_req("p1", "probe_training:P1", closed=1), _req("sae", "sae_training", opened=12, closed=20)]
    v3 = _ret(version=3, previous=v2.retention_record_id, requirements=v3_reqs,
              decisions=[_decision("d1", "release_authorized", 10, evidence=[_archive()])])
    assert v3.authorization_state() == "stale"
    v4 = _ret(version=4, previous=v3.retention_record_id, requirements=v3_reqs,
              decisions=[_decision("d1", "release_authorized", 10, evidence=[_archive()]),
                         _decision("d2", "release_authorized", 21, evidence=[_archive()])],
              deletion={"decision_id": "d2", "status": "executed", "recorded_at": _day(22), "executed_by": "x"})
    check_retention_history(v3, v4)
    assert v4.deleted


def test_completion_alone_and_inconsistent_backups_never_authorize_deletion():
    done = [_req("p1", "probe_training:P1", closed=1)]
    assert _ret(requirements=done).authorization_state() == "none"
    with pytest.raises(ValidationError, match="postdates"):
        _ret(requirements=done, decisions=[_decision("d1", "release_authorized", 10, evidence=[_archive(day=11)])])
    with pytest.raises(ValidationError, match="verified backup or archive evidence"):
        _ret(requirements=done, decisions=[_decision("d1", "release_authorized", 10, evidence=[
            _archive(location_ref="hot:shard/aidx")])])          # the "backup" is the artifact itself
    with pytest.raises(ValidationError, match="not a backup"):
        _ret(requirements=done, decisions=[_decision("d1", "release_authorized", 10, evidence=[
            {"kind": "token_ids_only", "location_ref": "trace:x"}])])
    with pytest.raises(ValidationError, match="last recoverable"):
        _ret(requirements=done, decisions=[_decision("d1", "release_authorized", 10, evidence=[_archive()],
                                                     scope="last_recoverable_copy")])
    with pytest.raises(ValidationError, match="explicit release authorization"):
        _ret(requirements=done, deletion={"decision_id": "d0", "status": "executed", "recorded_at": _day(5),
                                          "executed_by": "x"})


def test_retention_history_rejects_altered_requirements_and_origin():
    v1 = _ret(requirements=[_req("p1", "probe_training:P1")])
    altered = _req("p1", "probe_training:P1")
    altered["policy_version"] = "retention-v2"
    with pytest.raises(SchemaError, match="changed identity or meaning"):
        check_retention_history(v1, _ret(version=2, previous=v1.retention_record_id, requirements=[altered]))
    with pytest.raises(SchemaError, match="activation origin"):
        check_retention_history(v1, _ret(version=2, previous=v1.retention_record_id,
                                         requirements=[_req("p1", "probe_training:P1")], origin="replay",
                                         backup_required=True))


# ============================================================================== readiness (11)

# M8.1 (D-348): readiness now requires each record's supporting report to exist and be intact. These tests are about
# other rules, so every record gets an intact report; missing and modified reports: test_m81_evidence_integrity.py.
evaluate_operation = tb.with_intact_reports(evaluate_operation)
SUBJECT_OK = dict(tb.READINESS_BOUND)


def _ev(op, req, kind, **kw):
    return tb.readiness_evidence(op, req, kind, **kw)


def _offline(track="target_shared_pool"):
    return [_ev("offline_infrastructure_tests", "contracts_implemented", "implementation", sci=False, track=track),
            _ev("offline_infrastructure_tests", "offline_suite", "offline_regression", sci=False, track=track)]


def _pretrained_evidence():
    # M3 migration (D-192): permission to run bounded pinned-model validation no longer requires that run's own
    # result (pretrained_capture_parity, formerly circular); it requires verified pinned model files instead.
    return [_ev("bounded_pretrained_validation", "hf_generation_and_capture", "implementation", sci=False),
            _ev("bounded_pretrained_validation", "pinned_model_files_verified", "pretrained_validation")]


def _contexts(*ops, **over):
    return {op: tb.readiness_context(op, **over) for op in ops}


def _scalar_context(tolerance):
    """The validation context of the historical scalar component: since TV-I2.3 it is one that names no policy identity."""
    c = tb.readiness_context("execution_configuration_validation", activation_tolerance=tolerance)
    return c.model_copy(update={"dependencies": {k: v for k, v in c.dependencies.items() if k not in (
        "numerical_policy", "reference_policy", "measurement_procedure")}})


def test_threshold_evidence_must_match_the_current_threshold():
    ev = [*_offline(), *_pretrained_evidence(),
          # M3: the bounded run's capture-parity result is now required by the dependent operation
          _ev("execution_configuration_validation", "pretrained_capture_parity", "pretrained_validation"),
          # M8.1 (D-349): the tolerance is approved before the run that is judged against it
          _ev("execution_configuration_validation", "numerical_tolerance", "methodological_approval",
              thresholds_applied={"activation_tolerance": 0.80}),
          _ev("execution_configuration_validation", "batching_numerics", "empirical_execution",
              measurements={"max_abs_activation_difference": 0.5}, thresholds_applied={"activation_tolerance": 0.80})]
    ctxs = _contexts("offline_infrastructure_tests", "bounded_pretrained_validation")
    ok = evaluate_operation(_scalar_context(0.80), ev, [], ctxs)
    # M8 (D-334): batching_numerics is the RESULT of this validation run, not a condition of running it; the threshold
    # safeguard is unchanged and applies to the result, which every dependent operation requires.
    assert ok.ready and ok.result_state == "passed"
    stricter = evaluate_operation(_scalar_context(0.95), ev, [], ctxs)
    assert stricter.result_state == "not_established" and not stricter.results[0]["passed"]
    assert any("evaluated against activation_tolerance=0.8" in x for x in stricter.results[0]["reasons"])
    with pytest.raises(ValidationError, match="records max_abs_activation_difference"):
        _ev("execution_configuration_validation", "batching_numerics", "empirical_execution")
    with pytest.raises(ValidationError, match="contradicts"):
        _ev("execution_configuration_validation", "batching_numerics", "empirical_execution",
            measurements={"max_abs_activation_difference": 0.99}, thresholds_applied={"activation_tolerance": 0.95})
    run = _ev("global_dedup_release", "complete_verified_run", "empirical_execution")   # thresholds not recorded
    rep = evaluate_operation(tb.readiness_context("global_dedup_release", near_duplicate_threshold=0.8,
                                                  semantic_threshold=0.9), [*_offline(), run], [],
                             _contexts("offline_infrastructure_tests"))
    assert any("evaluated against near_duplicate_threshold=None" in x for x in rep.blockers)


def test_required_bindings_and_implementation_version_cannot_be_omitted():
    ev = [*_offline(), *_pretrained_evidence()]
    ctxs = _contexts("offline_infrastructure_tests")
    no_tok = {k: v for k, v in SUBJECT_OK.items() if k != "tokenizer_revision"}
    rep = evaluate_operation(tb.readiness_context("bounded_pretrained_validation", bound=no_tok), ev, [], ctxs)
    assert not rep.ready and any("required operation bindings unset: ['tokenizer_revision']" in x for x in rep.blockers)
    evidence_without = [*_offline(), _pretrained_evidence()[0],
                        _ev("bounded_pretrained_validation", "pinned_model_files_verified", "pretrained_validation",
                            bound=no_tok)]
    rep = evaluate_operation(tb.readiness_context("bounded_pretrained_validation"), evidence_without, [], ctxs)
    assert not rep.ready and any("tokenizer_revision None" in x for x in rep.blockers)
    rep = evaluate_operation(tb.readiness_context("bounded_pretrained_validation", implementation_version="b" * 40),
                             ev, [], ctxs)
    assert not rep.ready and any("implementation" in x for x in rep.blockers)


def test_prerequisites_are_typed_contexts_re_evaluated_from_evidence():
    ev = [*_offline(), *_pretrained_evidence()]
    with pytest.raises(TypeError, match="typed OperationContext"):
        evaluate_operation(tb.readiness_context("bounded_pretrained_validation"), ev, [],
                           {"offline_infrastructure_tests": {"ready": True}})
    # a prerequisite evaluated for another subject-model revision is not this operation's prerequisite
    wrong = {**SUBJECT_OK, "model_revision": "1" * 40}
    rep = evaluate_operation(tb.readiness_context("execution_configuration_validation", activation_tolerance=0.8),
                             ev, [], {"bounded_pretrained_validation": tb.readiness_context(
                                 "bounded_pretrained_validation", bound=wrong),
                                 "offline_infrastructure_tests": tb.readiness_context("offline_infrastructure_tests")})
    assert any("different context" in x for x in rep.blockers)
    # without offline evidence the prerequisite is not ready even if a context is supplied
    rep = evaluate_operation(tb.readiness_context("bounded_pretrained_validation"), _pretrained_evidence(), [],
                             _contexts("offline_infrastructure_tests"))
    assert not rep.ready and "offline_infrastructure_tests" in rep.missing_prerequisites
    with pytest.raises(ValidationError, match="complete evidence content"):
        type(ev[0]).model_validate({**ev[3].to_dict(), "status": "failed"})


def test_authorization_must_match_scope_and_implementation():
    ev = [*_offline(), *_pretrained_evidence()]
    ctxs = _contexts("offline_infrastructure_tests")
    ctx = tb.readiness_context("bounded_pretrained_validation")
    # M8 (D-338): a matching structural record is reported as such; it no longer authorizes execution by itself
    matching = evaluate_operation(ctx, ev, [tb.readiness_authorization("bounded_pretrained_validation")], ctxs)
    assert matching.authorization_record_matches and not matching.authorized_for_execution
    for auth in (tb.readiness_authorization("bounded_pretrained_validation", scope="pilot"),
                 tb.readiness_authorization("bounded_pretrained_validation", implementation_version="b" * 40),
                 tb.readiness_authorization("original_activation_capture")):
        rep = evaluate_operation(ctx, ev, [auth], ctxs)
        assert rep.scientifically_ready and not rep.authorized_for_execution and not rep.authorization_record_matches
    assert not evaluate_operation(tb.readiness_context("bounded_pretrained_validation", scope=None), ev,
                                  [tb.readiness_authorization("bounded_pretrained_validation")],
                                  ctxs).authorization_record_matches


def test_operation_families_stay_separate():
    capture_ops = {"original_activation_capture", "bounded_pretrained_validation", "pilot_2k",
                   "bulk_natural_generation", "execution_configuration_validation"}
    assert not capture_ops & prerequisite_closure("token_level_intervention_experiment")
    for judge_op in ("human_annotation_calibration", "judge_development", "independent_judge_acceptance"):
        assert not capture_ops & prerequisite_closure(judge_op)
    assert "original_activation_capture" in prerequisite_closure("bulk_natural_generation")
    assert OPERATION_GATES["token_level_intervention_experiment"].family == "token_level_experiment"
    ev = [*_offline(), _ev("token_level_intervention_experiment", "experiment_protocol", "methodological_approval"),
          _ev("token_level_intervention_experiment", "experiment_pipeline", "implementation", sci=False)]
    rep = evaluate_operation(tb.readiness_context("token_level_intervention_experiment"), ev, [],
                             _contexts("offline_infrastructure_tests"))
    assert rep.scientifically_ready and not rep.authorized_for_execution      # still needs explicit authorization
    only_offline = evaluate_operation(tb.readiness_context("bounded_pretrained_validation"), _offline(), [],
                                      _contexts("offline_infrastructure_tests"))
    assert not only_offline.scientifically_ready


# ============================================================================== additional findings (17)


def test_collection_assignment_identity_binds_role_and_generation_policy():
    from selfcorr.contracts.collection import CollectionAssignment

    from tests.unit.test_m1_collection_trace import _setup

    rel, man, coll = _setup()
    for change in ({"research_role": "natural_training_reservoir"},
                   {"generation_policy": {**coll.generation_policy.model_dump(mode="json"), "policy_version": "2"}}):
        with pytest.raises(ValidationError, match="derived from protocol"):
            CollectionAssignment.model_validate({**coll.to_dict(), **change})


def test_index_and_eligibility_identities_bind_their_contents():
    from selfcorr.contracts.capture import ActivationIndex, ScientificEligibilityAssessment, eligibility_assessment_id

    m = CaptureManifest.model_validate(tb.manifest(trace_id="rtrace_" + "a" * 24, attempt_id="att_" + "b" * 24))
    idx = ActivationIndex.model_validate(tb.index(m))
    moved = idx.to_dict()
    moved["blocks"][0]["locator"] = {"tensor": "elsewhere"}
    with pytest.raises(ValidationError, match="block contents"):
        ActivationIndex.model_validate(moved)
    corrupted = idx.to_dict()                       # integrity state may change without changing identity
    corrupted["integrity"] = "corrupted"
    corrupted["blocks"][0]["integrity"] = "corrupted"
    assert ActivationIndex.model_validate(corrupted).index_id == idx.index_id
    ok = ScientificEligibilityAssessment(
        assessment_id=eligibility_assessment_id(m.capture_manifest_id, "p", "eligible", {}),
        capture_manifest_id=m.capture_manifest_id, status="eligible", policy_id="p", provenance=b.provenance())
    with pytest.raises(ValidationError, match="verdict"):
        ScientificEligibilityAssessment.model_validate({**ok.to_dict(), "status": "ineligible", "reasons": ["x"]})


# ============================================================================== register and configuration (13-14)


def test_register_records_m1_1_clarifications_and_keeps_open_parameters():
    from tests.unit.test_m1_register_and_configs import REGISTER, _rows, _superseded

    rows, sup = _rows(), _superseded(_rows())
    for i in range(161, 167):
        did = f"D-{i}"
        assert did in rows and "Origin:" in rows[did][3] and did not in sup
    text = REGISTER.read_text(encoding="utf-8")
    for item in ("M1.1 annotation lifecycle compatibility | D-161", "M1.1 research-role compatibility and derived "
                 "evaluation | D-162", "M1.1 historical provenance enrichment | D-163"):
        assert item in text
    assert rows["D-160"][2] == "**OPEN**" and "resolved by D-161" in rows["D-160"][3]
    assert "never independent replications" in rows["D-162"][1]


def test_research_roles_config_mirrors_the_approved_policy(repo_root):
    from selfcorr.config.target_schema import ResearchRolesConfig, load_target_configs

    from tests.unit.test_m1_register_and_configs import _variant

    roles = load_target_configs()["research_roles"]
    assert roles.evaluation_design is None and roles.independent_balanced_and_natural_evaluation_supported
    assert roles.derived_populations[0].independent_replication is False
    path = repo_root / "configs" / "pool" / "research_roles.yaml"
    with pytest.raises(ValueError):
        ResearchRolesConfig.model_validate(_variant(path, **{
            "lifecycle_compatibility.development_with_final_evaluation": "compatible_pending_eligibility"}))
    with pytest.raises(ValueError, match="permitted inputs"):
        ResearchRolesConfig.model_validate(_variant(path, **{
            "derived_populations": [{"derived_role": "balanced_final_evaluation", "parent_role":
                                     "natural_final_evaluation", "relationship": "nested_subset_of_parent",
                                     "independent_replication": False,
                                     "permitted_selection_inputs": ["classifier_scores"]}]}))
    with pytest.raises(ValueError, match="approved configuration"):
        ResearchRolesConfig.model_validate(_variant(path, evaluation_design="nested"))
