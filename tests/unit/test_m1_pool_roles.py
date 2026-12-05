"""M1 shared-pool contracts: canonical questions, relationship evidence, leakage groups, dedup releases and research
roles (D-133..D-138). Synthetic, explicitly constructed evidence only; no dedup or grouping algorithm runs here."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from selfcorr.contracts import load_record
from selfcorr.contracts.pool import (LEAKAGE_RELEVANCE_DEFINITION, CanonicalQuestion, DedupReleaseManifest,
                                     LeakageGroup, QuestionRelationship, ReferenceAnswerSet,
                                     canonical_question_id, check_canonical_question_evidence, check_dedup_release,
                                     check_leakage_group, leakage_group_id)
from selfcorr.contracts.roles import (RoleAssignment, RoleAssignmentManifest, check_frozen_assignments_preserved,
                                      check_manifest_against_release, check_role_isolation, roles_compatible)
from selfcorr.errors import SchemaError
from selfcorr.testing import builders as b
from selfcorr.testing import target_builders as tb

# Equivalent wordings of one problem from two sources, one distinct problem, one related problem, one protected.
S1 = tb.membership("deepmath_103k", "1", "What is 3 + 4?", answer="7")
S2 = tb.membership("numinamath_1_5", "9", "Compute 3+4.", answer="7")
S3 = tb.membership("deepmath_103k", "2", "Let f(x) = x^2 + 3x. Find f(2).", answer="10")
S4 = tb.membership("deepmath_103k", "3", "Let f(x) = x^2 + 3x. Find f(2) + f(1).", answer="14")
SP = tb.membership("math500", "5", "What is 17 * 23?", answer="391", protected=True)
CQ1 = canonical_question_id([S1["source_record_id"], S2["source_record_id"]])
CQ3, CQ4 = canonical_question_id([S3["source_record_id"]]), canonical_question_id([S4["source_record_id"]])
CQP = canonical_question_id([SP["source_record_id"]])
G1, G34, GP = leakage_group_id([CQ1]), leakage_group_id([CQ3, CQ4]), leakage_group_id([CQP])

EQ = tb.make_relationship("source_record", S1["source_record_id"], S2["source_record_id"])
# Distinct questions sharing a problem-specific derivation: leakage-relevant, not equivalent.
REL = tb.make_relationship("canonical_question", CQ3, CQ4, equivalence="not_equivalent")


def _pool(release_id=tb.RELEASE_ID):
    q1 = CanonicalQuestion.model_validate(tb.canonical([S1, S2], group=G1, release=release_id,
                                                      equivalence_ids=[EQ.relationship_id]))
    q3 = CanonicalQuestion.model_validate(tb.canonical([S3], group=G34, release=release_id))
    q4 = CanonicalQuestion.model_validate(tb.canonical([S4], group=G34, release=release_id))
    qp = CanonicalQuestion.model_validate(tb.canonical([SP], group=GP, release=release_id))
    g1 = LeakageGroup.model_validate(tb.group([CQ1], release=release_id))
    g34 = LeakageGroup.model_validate(tb.group([CQ3, CQ4], release=release_id, justification=[REL.relationship_id]))
    gp = LeakageGroup.model_validate(tb.group([CQP], release=release_id, protected_sources=["math500"]))
    return [q1, q3, q4, qp], [g1, g34, gp]


def _release():
    rels = [EQ.relationship_id, REL.relationship_id]
    data = tb.release([CQ1, CQ3, CQ4, CQP], [G1, G34, GP], rels)
    return DedupReleaseManifest.model_validate(data)


# -- canonical questions and memberships ----------------------------------------------------------------------------


def test_equivalent_source_records_share_one_canonical_question_with_all_memberships():
    (q1, *_), _ = _pool()
    assert q1.canonical_question_id == CQ1 and len(q1.members) == 2
    assert {m.dataset_id for m in q1.members} == {"deepmath_103k", "numinamath_1_5"}
    assert q1.canonical_question_id.startswith("cq_") and not q1.canonical_question_id.startswith("prob_")
    check_canonical_question_evidence(q1, [EQ])
    # identity is independent of release, storage and member order
    assert canonical_question_id([S2["source_record_id"], S1["source_record_id"]]) == CQ1
    assert load_record(q1.to_dict()) == q1
    with pytest.raises(ValidationError, match="derived from the member source records"):
        CanonicalQuestion.model_validate(tb.canonical([S1, S2], group=G1, equivalence_ids=[EQ.relationship_id],
                                                      canonical_question_id=CQ3))


def test_missing_upstream_metadata_stays_missing_and_wording_is_traceable():
    m = tb.membership("deepmath_103k", "7", "Q?", difficulty=None, license=None)
    q = CanonicalQuestion.model_validate(tb.canonical([m], group=leakage_group_id(
        [canonical_question_id([m["source_record_id"]])])))
    assert q.members[0].difficulty is None and q.members[0].redistribution == "unknown"
    with pytest.raises(ValidationError, match="source scale"):
        CanonicalQuestion.model_validate(tb.canonical(
            [tb.membership("deepmath_103k", "7", "Q?", difficulty=3.0)], group=G1))
    with pytest.raises(ValidationError, match="does not match question_sha256"):
        CanonicalQuestion.model_validate(tb.canonical(
            [tb.membership("deepmath_103k", "7", "Q?", question_text="other")], group=G1))
    changed = tb.canonical([m], group=G1)
    changed["wording"] = {**changed["wording"], "wording_version": 2}
    with pytest.raises(ValidationError, match="supersedes"):
        CanonicalQuestion.model_validate(changed)


def test_several_members_need_verified_equivalence_evidence():
    with pytest.raises(ValidationError, match="equivalence evidence"):
        CanonicalQuestion.model_validate(tb.canonical([S1, S2], group=G1))
    candidate = tb.make_relationship("source_record", S1["source_record_id"], S2["source_record_id"],
                                     status="candidate", equivalence="not_assessed", leakage="not_assessed",
                                     verification=None, candidates=[{"method": "minhash", "score": 0.97,
                                                                     "config_id": "minhash-v1"}])
    q = CanonicalQuestion.model_validate(tb.canonical([S1, S2], group=G1,
                                                      equivalence_ids=[candidate.relationship_id]))
    with pytest.raises(SchemaError, match="not a verified equivalence"):
        check_canonical_question_evidence(q, [candidate])
    leak_only = tb.make_relationship("source_record", S1["source_record_id"], S2["source_record_id"],
                                     equivalence="not_equivalent")
    q = CanonicalQuestion.model_validate(tb.canonical([S1, S2], group=G1, equivalence_ids=[leak_only.relationship_id]))
    with pytest.raises(SchemaError, match="not a verified equivalence"):
        check_canonical_question_evidence(q, [leak_only])


# -- relationships: equivalence vs leakage relevance ---------------------------------------------------------------


def test_q4_definition_is_recorded_verbatim():
    assert LEAKAGE_RELEVANCE_DEFINITION.startswith("Two questions are leakage-relevant when they are mathematically "
                                                   "equivalent, share a known problem-specific derivation")
    assert LEAKAGE_RELEVANCE_DEFINITION.endswith("are insufficient on their own to establish leakage relevance.")


def test_retrieval_scores_are_never_verified_relationships():
    with pytest.raises(ValidationError, match="candidate relationship"):
        tb.make_relationship("source_record", S1["source_record_id"], S3["source_record_id"], status="candidate",
                             verification=None, candidates=[{"method": "semantic_embedding", "score": 0.93,
                                                             "config_id": "bge-m3"}])
    with pytest.raises(ValidationError, match="needs verification evidence"):
        tb.make_relationship("source_record", S1["source_record_id"], S3["source_record_id"], verification=None)


def test_general_similarity_is_not_leakage_relevance():
    with pytest.raises(ValidationError):  # no basis exists for shared concepts or semantic similarity
        tb.make_relationship("canonical_question", CQ3, CQ4, equivalence="not_equivalent",
                             basis=["shared_mathematical_concept"])
    unrelated = tb.make_relationship("canonical_question", CQ1, CQ3, equivalence="not_equivalent",
                                     leakage="not_leakage_relevant")
    assert unrelated.leakage_basis == [] and not unrelated.is_verified_leakage_relevance
    with pytest.raises(ValidationError, match="state their basis"):
        tb.make_relationship("canonical_question", CQ1, CQ3, equivalence="not_equivalent",
                             leakage="not_leakage_relevant", basis=["shared_problem_specific_derivation"])
    with pytest.raises(ValidationError, match="leakage-relevant by definition"):
        tb.make_relationship("canonical_question", CQ3, CQ4, leakage="not_leakage_relevant", basis=[])
    uncertain = tb.make_relationship("canonical_question", CQ3, CQ4, status="uncertain", equivalence="not_equivalent",
                                     leakage="uncertain", basis=[])
    assert uncertain.status == "uncertain" and not uncertain.is_verified_leakage_relevance


def test_distinct_leakage_relevant_questions_share_a_group_without_merging():
    qs, gs = _pool()
    g34 = gs[1]
    check_leakage_group(g34, qs, [REL])
    assert CQ3 != CQ4 and g34.members == sorted([CQ3, CQ4])
    assert not REL.is_verified_equivalence and REL.is_verified_leakage_relevance
    assert g34.leakage_group_id.startswith("lgrp_") and g34.leakage_group_id not in (CQ3, CQ4)
    with pytest.raises(ValidationError, match="justifying"):
        LeakageGroup.model_validate(tb.group([CQ3, CQ4]))
    candidate = tb.make_relationship("canonical_question", CQ3, CQ4, status="candidate", equivalence="not_assessed",
                                     leakage="not_assessed", verification=None,
                                     candidates=[{"method": "minhash", "score": 0.8, "config_id": "m"}])
    weak = LeakageGroup.model_validate(tb.group([CQ3, CQ4], justification=[candidate.relationship_id]))
    with pytest.raises(SchemaError, match="not verified leakage relevance"):
        check_leakage_group(weak, qs, [candidate])


# -- references ------------------------------------------------------------------------------------------------------


def test_conflicting_references_stay_identifiable_and_unresolved_ones_are_quarantined():
    claims = [{"source_record_id": S1["source_record_id"], "answer": "7", "reliability": "source_reported"},
              {"source_record_id": S2["source_record_id"], "answer": "8", "reliability": "model_generated"}]
    unresolved = ReferenceAnswerSet(claims=claims, agreement="unresolved_disagreement", quarantine="quarantined",
                                    quarantine_reason="sources disagree")
    assert unresolved.has_disagreement and [c.answer for c in unresolved.claims] == ["7", "8"]
    assert not hasattr(unresolved, "selected_answer")  # no first-answer selection exists
    with pytest.raises(ValidationError, match="must be quarantined"):
        ReferenceAnswerSet(claims=claims, agreement="unresolved_disagreement")
    with pytest.raises(ValidationError, match="agreement evidence"):
        ReferenceAnswerSet(claims=claims, agreement="known_disagreement")
    with pytest.raises(ValidationError, match="resolution"):
        ReferenceAnswerSet(claims=claims, agreement="independently_resolved")
    resolved = ReferenceAnswerSet(claims=claims, agreement="independently_resolved", resolution={
        "resolved_answer": "7", "method": "manual derivation", "decided_by": "reviewer", "evidence_ref": "note-1",
        "policy_id": "reference-resolution-v1"})
    assert resolved.resolution.resolved_answer == "7"
    with pytest.raises(ValidationError, match="quarantined references"):
        CanonicalQuestion.model_validate(tb.canonical([S1, S2], group=G1, equivalence_ids=[EQ.relationship_id],
                                                      references=unresolved.model_dump(mode="json")))
    q = CanonicalQuestion.model_validate(tb.canonical([S1, S2], group=G1, equivalence_ids=[EQ.relationship_id],
                                                      references=unresolved.model_dump(mode="json"),
                                                      status="quarantined"))
    assert q.references.quarantine == "quarantined"


# -- protected precedence ------------------------------------------------------------------------------------------


def test_protected_overlap_is_derived_and_never_discovery_eligible():
    qs, gs = _pool()
    qp, gp = qs[3], gs[2]
    assert qp.protected_overlap and qp.pool_status == "excluded"
    check_leakage_group(gp, qs, [])
    with pytest.raises(ValidationError, match="derived, never declared"):
        CanonicalQuestion.model_validate(tb.canonical([SP], group=GP, protected_overlap=False))
    with pytest.raises(ValidationError, match="never discovery-eligible"):
        CanonicalQuestion.model_validate(tb.canonical([SP], group=GP, pool_status="eligible", status_reasons=[]))
    unflagged = LeakageGroup.model_validate(tb.group([CQP]))
    with pytest.raises(SchemaError, match="protected flag"):
        check_leakage_group(unflagged, qs, [])


# -- dedup release ---------------------------------------------------------------------------------------------------


def test_release_manifest_consistency_and_test_release_is_never_scientific():
    rel = _release()
    qs, gs = _pool(rel.release_id)
    check_dedup_release(rel, qs, gs, [EQ, REL])
    assert load_record(rel.to_dict()) == rel and rel.release_id.startswith("drel_")
    assert not rel.is_complete_scientific_release   # test namespace, infrastructure_test
    with pytest.raises(ValidationError, match="infrastructure_test"):
        DedupReleaseManifest.model_validate({**rel.to_dict(), "release_kind": "scientific"})
    with pytest.raises(SchemaError, match="digest does not match"):
        check_dedup_release(rel, qs[:3], gs, [EQ, REL])
    other, _ = _pool()  # questions of a different (placeholder) release
    with pytest.raises(SchemaError, match="other releases"):
        check_dedup_release(rel, other, gs, [EQ, REL])
    incomplete = tb.release([CQ1], [G1], [], completeness="incomplete", validation_state="draft",
                            protected_screening={"status": "incomplete"}, blockers=["judge not run"])
    assert DedupReleaseManifest.model_validate(incomplete).completeness == "incomplete"
    with pytest.raises(ValidationError, match="complete protected-overlap screening"):
        DedupReleaseManifest.model_validate(tb.release([CQ1], [G1], [], protected_screening={"status": "incomplete"}))
    with pytest.raises(ValidationError, match="lists its blockers"):
        DedupReleaseManifest.model_validate(tb.release([CQ1], [G1], [], completeness="incomplete",
                                                       validation_state="draft"))
    with pytest.raises(ValidationError, match="derived from the release content"):
        DedupReleaseManifest.model_validate({**rel.to_dict(), "engine_id": "other-engine"})


# -- research roles --------------------------------------------------------------------------------------------------


def _manifest(rel, assignments, **kw):
    return RoleAssignmentManifest.model_validate(tb.role_manifest(rel.release_id, assignments, **kw))


def _standard_assignments(final_role="natural_final_evaluation"):
    return [tb.assignment(G1, [CQ1], ["training", "natural_training_reservoir"]),
            tb.assignment(G34, [CQ3, CQ4], [final_role]),
            tb.assignment(GP, [CQP], ["protected_external_evaluation"], protected=True)]


def test_compatible_training_overlap_and_valid_manifest():
    rel = _release()
    qs, gs = _pool(rel.release_id)
    m = _manifest(rel, _standard_assignments())
    check_manifest_against_release(m, rel, gs)
    check_role_isolation(m, gs)
    assert roles_compatible("training", "natural_training_reservoir")
    assert m.roles_of(CQ1) == ("training", "natural_training_reservoir")
    assert load_record(m.to_dict()) == m
    assert [a.frozen for a in m.assignments] == [False, True, True]


@pytest.mark.parametrize("roles, protected, match", [
    (["training"], True, "protected group may only"),
    (["training", "natural_final_evaluation"], False, "incompatible"),
    (["development_validation", "training"], False, "incompatible"),
    (["protected_external_evaluation"], False, "reserved for protected"),
    (["excluded", "training"], False, "incompatible|cannot be combined"),
])
def test_invalid_role_combinations(roles, protected, match):
    with pytest.raises(ValidationError, match=match):
        RoleAssignment(**tb.assignment(G1, [CQ1], roles, protected=protected))


def test_outcome_dependent_role_selection_is_rejected():
    data = {**tb.assignment(G34, [CQ3, CQ4], ["natural_final_evaluation"]), "selection_basis": "outcome_dependent"}
    with pytest.raises(ValidationError, match="independently of observed reasoning outcomes"):
        RoleAssignment(**data)


def test_leakage_group_cannot_be_split_across_roles():
    rel = _release()
    _, gs = _pool(rel.release_id)
    split = [tb.assignment(G1, [CQ1], ["training"]), tb.assignment(G34, [CQ3], ["training"]),
             tb.assignment(leakage_group_id([CQ4]), [CQ4], ["natural_final_evaluation"]),
             tb.assignment(GP, [CQP], ["protected_external_evaluation"], protected=True)]
    m = _manifest(rel, split)
    with pytest.raises(SchemaError, match="belongs to leakage group"):
        check_role_isolation(m, gs)
    with pytest.raises(SchemaError, match="coverage differs|never split"):
        check_manifest_against_release(m, rel, gs)
    with pytest.raises(ValidationError, match="assigned under two leakage groups"):
        _manifest(rel, [tb.assignment(G34, [CQ3, CQ4], ["training"]),
                        tb.assignment(G1, [CQ1, CQ3], ["natural_final_evaluation"])])


def test_manifest_references_must_be_consistent():
    rel = _release()
    _, gs = _pool(rel.release_id)
    m = _manifest(rel, _standard_assignments())
    wrong = RoleAssignmentManifest.model_validate(tb.role_manifest("drel_" + "1" * 24, _standard_assignments()))
    with pytest.raises(SchemaError, match="references release"):
        check_manifest_against_release(wrong, rel, gs)
    with pytest.raises(ValidationError, match="derived from the manifest content"):
        RoleAssignmentManifest.model_validate({**m.to_dict(), "manifest_id": "rolemf_" + "2" * 24})
    with pytest.raises(ValidationError, match="frozen_assignments_sha256"):
        RoleAssignmentManifest.model_validate({**m.to_dict(), "frozen_assignments_sha256": "0" * 64})
    with pytest.raises(ValidationError, match="predecessor"):
        _manifest(rel, _standard_assignments(), version=2)
    sci = tb.role_manifest(rel.release_id, _standard_assignments(), provenance=b.scientific_provenance())
    with pytest.raises(ValidationError, match="test-fixture allocation"):
        RoleAssignmentManifest.model_validate(sci)


def test_frozen_evaluation_assignments_cannot_be_reassigned():
    rel = _release()
    v1 = _manifest(rel, _standard_assignments())
    moved = [tb.assignment(G1, [CQ1], ["training", "natural_training_reservoir"]),
             tb.assignment(G34, [CQ3, CQ4], ["training"], version=2),
             tb.assignment(GP, [CQP], ["protected_external_evaluation"], protected=True)]
    v2 = _manifest(rel, moved, version=2, previous=v1.manifest_id)
    with pytest.raises(SchemaError, match="frozen evaluation assignment"):
        check_frozen_assignments_preserved(v1, v2)
    kept = _manifest(rel, _standard_assignments(), version=2, previous=v1.manifest_id)
    check_frozen_assignments_preserved(v1, kept)
    promoted = [tb.assignment(G1, [CQ1], ["balanced_final_evaluation"], version=2), *_standard_assignments()[1:]]
    v2b = _manifest(rel, promoted, version=2, previous=v1.manifest_id)
    with pytest.raises(SchemaError, match="cannot become a frozen"):
        check_frozen_assignments_preserved(v1, v2b)
    unchained = _manifest(rel, _standard_assignments(), version=2, previous="rolemf_" + "3" * 24)
    with pytest.raises(SchemaError, match="chain"):
        check_frozen_assignments_preserved(v1, unchained)


def test_scientific_role_assignment_needs_a_complete_scientific_release():
    rel = _release()
    _, gs = _pool(rel.release_id)
    data = tb.role_manifest(rel.release_id, _standard_assignments(), provenance=b.scientific_provenance(),
                            policy={"policy_id": "p", "policy_version": "1", "method": "seeded_group_hash", "seed": 3})
    m = RoleAssignmentManifest.model_validate(data)
    with pytest.raises(SchemaError, match="complete, validated scientific dedup release"):
        check_manifest_against_release(m, rel, gs)
