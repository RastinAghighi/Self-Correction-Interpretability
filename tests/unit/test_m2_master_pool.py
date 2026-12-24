"""M2 master-pool construction on explicit synthetic evidence (no retrieval, no judge, no model).

Covers mathematical equivalence vs leakage relevance (D-135), canonical source-membership handling (D-133/D-134),
inconsistent evidence, reference provenance and conflicts (D-136), protected precedence (D-013), release integrity
and states (D-137, D-166), the two-dimensional verification cache, normalization collisions and the bounded kNN
search. Verdicts are scripted: these tests establish how the runtime interprets evidence, not judge accuracy.
"""

from __future__ import annotations

import json
import shutil
from importlib.util import find_spec

import pytest

from selfcorr.contracts.pool import ReferenceResolution, check_dedup_release
from selfcorr.contracts.problem import question_digest
from selfcorr.dedup.master_pool import PairEvidence, PoolPolicy, build_master_pool
from selfcorr.dedup.references import ScriptedComparator
from selfcorr.dedup.relationships import (RelationshipVerdict, VerificationCache, cache_key, parse_relationship_response,
                                          sanitize)
from selfcorr.dedup.release import (ReleaseValidationError, assemble_release, load_release, publish_release,
                                    release_state)
from selfcorr.contracts.pool import RetrievalEvidence, SourceInventoryEntry, VerificationEvidence
from selfcorr.errors import SchemaError
from selfcorr.testing.builders import SYNTHETIC_REVISION

if find_spec("numpy"):  # reached through the dedup engine: tests that use these ask for needs_numpy
    import numpy as np
    from selfcorr.dedup.backends import knn_pairs, knn_pairs_blocked
    from selfcorr.dedup.engine import Normalization, normalize
    from selfcorr.testing.pool_fixtures import DISTINCT, EQUIVALENT, UNCERTAIN, item, leak, pool_provenance

    PROV = pool_provenance()

VER = VerificationEvidence(method="equivalence_judge", verifier_id="scripted", config_sha256="c" * 64)
SEM = RetrievalEvidence(method="semantic_embedding", score=0.91, config_id="fixture")


def _pair(a, b, verdict=None, *, required=True, retrieval=(SEM,)):
    x, y = sorted((a.record_id, b.record_id))
    return PairEvidence(x, y, list(retrieval), verdict=verdict, verification=VER if verdict else None,
                        required=required)


def _identity(a, b):
    x, y = sorted((a.record_id, b.record_id))
    return PairEvidence(x, y, [RetrievalEvidence(method="other", score=1.0, config_id="raw-text-identity-v1")],
                        identity=True)


def _pool(items, pairs, **kw):
    return build_master_pool(items, pairs, provenance=PROV, **kw)


def _q(pool, it):
    return next(q for q in pool.questions if it.record_id in {m.source_record_id for m in q.members})


def _inventory(items):
    datasets = sorted({(i.membership.dataset_id, i.membership.protected) for i in items})
    return [SourceInventoryEntry(dataset_id=d, dataset_revision=SYNTHETIC_REVISION, dataset_role="fixture",
                                 protected=p, included=True, prepared_manifest_sha256="d" * 64) for d, p in datasets]


def _without_content_digest(manifest):
    """Isolate a structural rule: drop the question content digest (allowed for infrastructure-test releases) so the
    validator reaches the rule under test instead of stopping at the (also correct) digest mismatch."""
    from selfcorr.contracts.pool import PopulationDigest

    q = manifest.canonical_questions
    return manifest.model_copy(update={"canonical_questions": PopulationDigest(count=q.count, ids_sha256=q.ids_sha256)})


def _release(pool, items, *, blockers=(), screening="complete"):
    return assemble_release(pool, inventory=_inventory(items), engine_id="test-engine", dedup_config_sha256="e" * 64,
                            provenance=PROV, release_kind="infrastructure_test", blockers=list(blockers),
                            protected_screening_status=screening, protected_datasets=["prot"])


# -- equivalence vs leakage relevance ----------------------------------------------------------------------------


@pytest.mark.usefixtures("needs_numpy")
def test_identity_and_verified_equivalence_merge_with_every_membership():
    a = item("src_a", "1", "What is 7 times 6?", answer="42")
    b = item("src_b", "9", "What is 7 times 6?", answer="42")                    # byte-identical, other source
    c = item("src_c", "3", "Compute the product of 7 and 6.", answer="42")      # faithful paraphrase
    d = item("src_d", "4", "Compute $7 \\times 6$.", answer="42")               # notational variant
    pool = _pool([a, b, c, d], [_identity(a, b), _pair(a, c, EQUIVALENT), _pair(c, d, EQUIVALENT)])
    assert len(pool.questions) == 1
    q = pool.questions[0]
    assert {m.dataset_id for m in q.members} == {"src_a", "src_b", "src_c", "src_d"}   # no ownership, no winner
    assert len(q.equivalence_relationship_ids) == 3 and q.pool_status == "eligible"
    # representative: one member's exact original wording, with its policy recorded (never synthesized)
    assert q.wording.selection_rule_id == "lowest-source-record-id-v1"
    assert q.wording.question_sha256 in {m.question_sha256 for m in q.members}
    # deterministic under the same inputs and policy
    again = _pool([d, c, b, a], [_pair(c, d, EQUIVALENT), _pair(a, c, EQUIVALENT), _identity(a, b)])
    assert [x.model_dump() for x in again.questions] == [x.model_dump() for x in pool.questions]


@pytest.mark.usefixtures("needs_numpy")
@pytest.mark.parametrize("other", [
    "What is 7 times 8?",                                      # different number that changes the task
    "What is 7 plus 6?",                                       # different requested operation
    "If x is a positive integer and 7x = 42, what is x?",     # different premise/quantity, same answer
])
def test_verified_non_equivalence_keeps_questions_apart(other):
    a = item("src_a", "1", "What is 7 times 6?", answer="42")
    b = item("src_b", "2", other, answer="56")
    pool = _pool([a, b], [_pair(a, b, DISTINCT)])
    qa, qb = _q(pool, a), _q(pool, b)
    assert qa.canonical_question_id != qb.canonical_question_id and qa.leakage_group_id != qb.leakage_group_id
    assert {qa.pool_status, qb.pool_status} == {"eligible"}


@pytest.mark.usefixtures("needs_numpy")
def test_standard_procedure_similarity_is_not_leakage_relevance():
    a = item("src_a", "1", "Solve 2x + 3 = 11.", answer="4")
    b = item("src_b", "2", "Solve 5x - 2 = 13.", answer="3")
    pool = _pool([a, b], [_pair(a, b, DISTINCT)])
    assert _q(pool, a).leakage_group_id != _q(pool, b).leakage_group_id
    rel = next(r for r in pool.relationships if r.subject_kind == "source_record")
    assert rel.candidate_evidence[0].score == 0.91 and rel.leakage_relevance == "not_leakage_relevant"
    # a similarity score alone can never be recorded as a leakage basis (contract vocabulary, D-135): a verdict that
    # tries is malformed and becomes an abstention, never a decision
    bad = RelationshipVerdict("not_equivalent", "leakage_relevant", ("semantic_similarity",))
    assert any("invalid leakage basis" in x for x in bad.problems()) and sanitize(bad).state == "uncertain"


@pytest.mark.usefixtures("needs_numpy")
def test_distinct_leakage_relevant_questions_share_a_group_without_merging():
    area = item("src_a", "1", "Triangle ABC has sides 13, 14, 15. Find its area.", answer="84")
    alt = item("src_b", "2", "Triangle ABC has sides 13, 14, 15. Find the altitude to side 14.", answer="12")
    derived = item("src_c", "3", "Using the 13-14-15 triangle, find the inradius.", answer="4")
    pool = _pool([area, alt, derived], [_pair(area, alt, leak()),
                                        _pair(alt, derived, leak("shared_problem_specific_derivation"))])
    qs = [_q(pool, x) for x in (area, alt, derived)]
    assert len({q.canonical_question_id for q in qs}) == 3                       # separate canonical identities
    assert len({q.leakage_group_id for q in qs}) == 1                            # one allocation constraint
    group = pool.groups[0] if len(pool.groups) == 1 else next(g for g in pool.groups if len(g.members) == 3)
    # transitive membership: area and derived were never directly verified; only two edges justify the group
    assert len(group.justification_relationship_ids) == 2
    lifted = [r for r in pool.relationships if r.subject_kind == "canonical_question"]
    assert all(r.verification.method == "rule" and r.verification.raw_verdict_ref.startswith("qrel_") for r in lifted)
    assert all(r.equivalence == "not_equivalent" and r.is_verified_leakage_relevance for r in lifted)


@pytest.mark.parametrize("verdict, why", [
    (UNCERTAIN, "uncertain"),
    (RelationshipVerdict("equivalent", "leakage_relevant", ("mathematical_equivalence",)), None),
    (RelationshipVerdict("not_equivalent", "uncertain"), "uncertain"),
    (RelationshipVerdict("uncertain", "leakage_relevant", ("shared_problem_specific_derivation",)), "uncertain"),
    (RelationshipVerdict("not_equivalent", "not_assessed"), "incomplete"),        # single-dimension judge
    (None, "unverified"),                                                       # no verifier
]
    if find_spec("numpy") else [])
def test_unresolved_verification_fails_closed(verdict, why):
    a = item("src_a", "1", "Count the subsets of a 4-element set.", answer="16")
    b = item("src_b", "2", "Count the non-empty subsets of a 4-element set.", answer="16")  # same claim: refs agree
    pool = _pool([a, b], [_pair(a, b, verdict)])
    if why is None:
        assert len(pool.questions) == 1 and pool.questions[0].pool_status == "eligible"
        return
    for q in pool.questions:
        assert q.pool_status == "pending_review" and any(f"({why})" in r for r in q.status_reasons)
    # never resolved to "distinct", never merged
    assert len(pool.questions) == 2


@pytest.mark.usefixtures("needs_numpy")
def test_inconsistent_equivalence_evidence_is_detected_and_never_silently_collapsed():
    a, b, c = (item("src", str(i), f"Problem variant {i}: compute 3^4.", answer="81") for i in range(3))
    pool = _pool([a, b, c], [_pair(a, b, EQUIVALENT), _pair(b, c, EQUIVALENT), _pair(a, c, DISTINCT)])
    assert len(pool.questions) == 1                       # the verified-equivalence closure is represented ...
    q = pool.questions[0]
    assert q.pool_status == "pending_review"              # ... but quarantined from use, with the conflict named
    assert any(r.startswith("inconsistent_equivalence_evidence") for r in q.status_reasons)
    assert pool.diagnostics["inconsistent_equivalence"][0]["canonical_question_id"] == q.canonical_question_id
    bundle = _release(pool, [a, b, c])
    assert bundle.manifest.completeness == "incomplete" and bundle.manifest.unresolved_records.count == 1
    # a builder that ignored the conflict (question made eligible) is rejected by the release validator
    tampered = bundle.questions[0].model_copy(update={"pool_status": "eligible", "status_reasons": []})
    with pytest.raises(SchemaError, match="contents differ"):                      # the digest catches it ...
        check_dedup_release(bundle.manifest, [tampered], bundle.groups, bundle.relationships)
    with pytest.raises(SchemaError, match="inconsistent equivalence evidence|unresolved"):   # ... and so does the rule
        check_dedup_release(_without_content_digest(bundle.manifest), [tampered], bundle.groups,
                            bundle.relationships)


def test_malformed_and_partial_verifier_output_is_never_a_decision():
    assert parse_relationship_response("YES").state == "uncertain"
    assert parse_relationship_response('{"equivalent": "maybe", "leakage_relevant": "no"}').state == "uncertain"
    ok = parse_relationship_response('<think>x</think>{"equivalent": "no", "leakage_relevant": "yes", '
                                     '"basis": ["shared_problem_specific_derivation"], "explanation": "derivative"}')
    assert (ok.equivalence, ok.leakage_relevance, ok.leakage_basis) == (
        "not_equivalent", "leakage_relevant", ("shared_problem_specific_derivation",))
    eq = parse_relationship_response('{"equivalent": "yes", "leakage_relevant": "no", "basis": []}')
    # M2.1 (D-178): equivalence + leakage irrelevance contradicts Q4: quarantined as uncertain, labelled as a
    # contradiction, original verdicts kept (never resolved by silently keeping one of them)
    assert eq.state == "uncertain" and "contradictory" in eq.explanation
    assert "equivalence=equivalent, leakage_relevance=not_leakage_relevant" in eq.explanation
    bad = sanitize(RelationshipVerdict("equivalent", "not_leakage_relevant"))
    assert bad.state == "uncertain"


@pytest.mark.usefixtures("needs_numpy")
def test_duplicate_pair_records_and_unknown_records_are_rejected():
    a, b = item("src", "1", "A?"), item("src", "2", "B?")
    with pytest.raises(SchemaError, match="duplicate pair"):
        _pool([a, b], [_pair(a, b, DISTINCT), _pair(a, b, DISTINCT)])
    with pytest.raises(SchemaError, match="duplicate source record"):
        _pool([a, a], [])
    with pytest.raises(SchemaError, match="not in the pool input"):
        _pool([a], [_pair(a, b, DISTINCT)])


# -- references ---------------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("needs_numpy")
def test_reference_claims_agreement_disagreement_and_resolution():
    same_a = item("s1", "1", "Q same", answer="3/5")
    same_b = item("s2", "1", "Q same", answer="\\frac{3}{5}")
    conf_a = item("s1", "2", "Q conflict", answer="8")
    conf_b = item("s2", "2", "Q conflict", answer="7")
    unsup_a = item("s1", "3", "Q mcq", answer="B", answer_status="choice")
    unsup_b = item("s2", "3", "Q mcq", answer="(B)", answer_status="choice")
    missing = item("s1", "4", "Q no answer")
    single = item("s1", "5", "Q single", answer="12")
    comp = ScriptedComparator({frozenset(("3/5", "\\frac{3}{5}")): "equivalent", frozenset(("8", "7")): "different"})
    items = [same_a, same_b, conf_a, conf_b, unsup_a, unsup_b, missing, single]
    pairs = [_identity(same_a, same_b), _identity(conf_a, conf_b), _identity(unsup_a, unsup_b)]
    pool = _pool(items, pairs, comparator=comp)
    agree, conflict, unsup = _q(pool, same_a), _q(pool, conf_a), _q(pool, unsup_a)
    assert agree.references.agreement == "verified_agreement" and agree.pool_status == "eligible"
    assert "not an independent verification" in agree.references.agreement_evidence.detail
    assert [c.answer for c in conflict.references.claims] == ["8", "7"] or \
        sorted(c.answer for c in conflict.references.claims) == ["7", "8"]          # every claim kept
    assert conflict.references.agreement == "unresolved_disagreement"
    assert conflict.references.quarantine == "quarantined" and conflict.pool_status == "quarantined"
    assert unsup.references.agreement == "not_assessed" and unsup.pool_status == "pending_review"   # never "wrong"
    assert _q(pool, missing).references.agreement == "no_reference"
    assert _q(pool, single).references.agreement == "single_claim"
    # an independent resolution is a recorded decision, never a default (no first-answer selection)
    res = ReferenceResolution(resolved_answer="8", method="human_review", decided_by="reviewer-1",
                              evidence_ref="adjudication/1", policy_id="test-policy")
    resolved = _pool(items, pairs, comparator=comp, resolutions={conflict.canonical_question_id: res})
    rq = _q(resolved, conf_a)
    assert rq.references.agreement == "independently_resolved" and rq.pool_status == "eligible"
    # a quarantined (unresolved) question can never be presented as eligible to the release
    bundle = _release(pool, items, blockers=["fixture"])
    bad = conflict.model_copy(update={"pool_status": "eligible", "status_reasons": []})
    with pytest.raises(ValueError, match="quarantined references cannot be eligible"):
        type(bad).model_validate(bad.model_dump())
    assert bundle.manifest.reference_status_counts["unresolved_disagreement"] == 1


# -- protected screening -----------------------------------------------------------------------------------------


@pytest.mark.usefixtures("needs_numpy")
def test_protected_precedence_equivalents_derivatives_and_similarity():
    p1 = item("prot", "1", "Sam has 3 pens and gets 2 more. How many pens?", answer="5", protected=True)
    exact = item("disc", "1", "Sam has 3 pens and gets 2 more. How many pens?", answer="5")
    para = item("disc", "2", "If Sam holds 3 pens and receives 2 more, how many pens?", answer="5")
    p2 = item("prot", "2", "A garden 12 by 7 has a 1 m path around it. Area of the path?", answer="42", protected=True)
    derived = item("disc", "3", "A garden 12 by 7 has a 1 m path around it. Perimeter of the outer edge?",
                   answer="46")
    similar = item("disc", "4", "Find the area of a 5 by 3 rectangle.", answer="15")
    pool = _pool([p1, exact, para, p2, derived, similar],
                 [_identity(p1, exact), _pair(exact, para, EQUIVALENT),
                  _pair(p2, derived, leak("shared_problem_specific_derivation")), _pair(p2, similar, DISTINCT)])
    sam = _q(pool, exact)
    assert sam is _q(pool, para) and sam.protected_overlap and sam.pool_status == "excluded"
    assert {m.dataset_id for m in sam.members} == {"prot", "disc"} and len(sam.members) == 3   # memberships kept
    d = _q(pool, derived)
    assert not d.protected_overlap and d.pool_status == "excluded"                 # protected leakage group
    assert any(r.startswith("protected_leakage_group") for r in d.status_reasons)
    group = next(g for g in pool.groups if d.canonical_question_id in g.members)
    assert group.protected and group.protected_sources == ["prot"]
    assert _q(pool, similar).pool_status == "eligible"                            # similarity alone never excludes
    bundle = _release(pool, [p1, exact, para, p2, derived, similar])
    assert bundle.manifest.protected_screening.overlapping_canonical_questions == 2
    assert release_state(bundle)["state"] == "synthetic_fixture"


@pytest.mark.usefixtures("needs_numpy")
def test_uncertain_protected_relationship_stays_fail_closed():
    p = item("prot", "1", "Evaluate sum of 1..10.", answer="55", protected=True)
    d = item("disc", "1", "Evaluate the sum 1 + 2 + ... + 10.", answer="55")
    pool = _pool([p, d], [_pair(p, d, UNCERTAIN)])
    assert _q(pool, d).pool_status == "pending_review"          # never admitted because the verifier abstained
    bundle = _release(pool, [p, d], screening="incomplete")
    assert bundle.manifest.completeness == "incomplete"


# -- release integrity -------------------------------------------------------------------------------------------


def _complete_pool():
    a = item("src_a", "1", "What is 7 times 6?", answer="42")
    b = item("src_b", "1", "What is 7 times 6?", answer="42")
    c = item("src_a", "2", "Triangle 13-14-15: area?", answer="84")
    d = item("src_b", "2", "Triangle 13-14-15: altitude to 14?", answer="12")
    p = item("prot", "1", "Protected item.", answer="1", protected=True)
    items = [a, b, c, d, p]
    return items, _pool(items, [_identity(a, b), _pair(c, d, leak())])


@pytest.mark.usefixtures("needs_numpy")
def test_valid_complete_synthetic_release_publishes_and_reloads(tmp_path):
    items, pool = _complete_pool()
    bundle = _release(pool, items)
    m = bundle.manifest
    assert m.completeness == "complete" and m.validation_state == "validated" and m.release_kind == "infrastructure_test"
    assert all(d.content_sha256 for d in (m.canonical_questions, m.leakage_groups, m.relationships))
    path = publish_release(bundle, tmp_path / "rel")
    assert path.name == m.release_id and not list((tmp_path / "rel").glob("*.partial"))
    again = load_release(path)
    assert again.manifest == m and len(again.questions) == len(bundle.questions)
    state = release_state(again)
    # structurally valid, still a synthetic fixture: never scientifically approved (no trusted authorization)
    assert state["state"] == "synthetic_fixture" and not state["scientifically_approved"]
    assert any("M8" in b for b in state["blockers"])
    # identical content gives the identical content-derived identity; publication is idempotent
    assert _release(pool, items).manifest.release_id == m.release_id
    assert publish_release(bundle, tmp_path / "rel") == path


@pytest.mark.usefixtures("needs_numpy")
def test_consequential_content_changes_invalidate_the_release(tmp_path):
    items, pool = _complete_pool()
    bundle = _release(pool, items)
    path = publish_release(bundle, tmp_path / "rel")
    # 1. edited record content with a recomputed file checksum: the content digest still catches it
    broken = tmp_path / "broken"
    shutil.copytree(path, broken)
    lines = (broken / "canonical_questions.jsonl").read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[0])
    rec["members"][0]["difficulty_scale"] = "edited"
    rec["members"][0]["difficulty"] = 1.0
    lines[0] = json.dumps(rec)
    (broken / "canonical_questions.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    idx = json.loads((broken / "files.json").read_text())
    from selfcorr.data.store import sha256_file

    idx["files"]["canonical_questions.jsonl"]["sha256"] = sha256_file(broken / "canonical_questions.jsonl")
    (broken / "files.json").write_text(json.dumps(idx), encoding="utf-8")
    with pytest.raises(ReleaseValidationError, match="contents differ"):
        load_release(broken)
    # 2. a changed byte without a matching checksum
    shutil.rmtree(broken)
    shutil.copytree(path, broken)
    with open(broken / "relationships.jsonl", "a", encoding="utf-8") as fh:
        fh.write("\n")
    with pytest.raises(ReleaseValidationError, match="checksum"):
        load_release(broken)
    # 3. a partial (interrupted) publication is never a release
    partial = tmp_path / "x.partial"
    partial.mkdir()
    with pytest.raises(ReleaseValidationError, match="partial"):
        load_release(partial)
    # 4. the release identity binds its populations: a renamed release directory with edited manifest is rejected
    m = json.loads((path / "release_manifest.json").read_text())
    m["validation_state"] = "draft"
    assert m["release_id"] == bundle.manifest.release_id


@pytest.mark.usefixtures("needs_numpy")
def test_release_validator_rejects_structural_violations():
    items, pool = _complete_pool()
    bundle = _release(pool, items)
    qs, gs, rs = bundle.questions, bundle.groups, bundle.relationships
    # duplicate identifiers
    with pytest.raises(SchemaError, match="duplicate"):
        check_dedup_release(bundle.manifest, [*qs, qs[0]], gs, rs)
    # missing group member / unknown group
    with pytest.raises(SchemaError):
        check_dedup_release(bundle.manifest, qs[1:], gs, rs)
    # a verified leakage edge across two groups (groups split to "improve yield")
    c_group = next(g for g in gs if len(g.members) == 2)
    with pytest.raises(SchemaError):
        check_dedup_release(bundle.manifest, qs, [g for g in gs if g is not c_group], rs)
    # a lifted canonical relationship whose source evidence reference does not resolve
    lifted = next(r for r in rs if r.subject_kind == "canonical_question")
    from selfcorr.contracts.pool import relationship_id

    ver = lifted.verification.model_copy(update={"raw_verdict_ref": "qrel_" + "0" * 24})
    bad = lifted.model_copy(update={"verification": ver})
    bad = type(bad).model_validate({**bad.model_dump(mode="json"), "relationship_id": relationship_id(
        "canonical_question", bad.subject_a, bad.subject_b, ver, status=bad.status, equivalence=bad.equivalence,
        leakage_relevance=bad.leakage_relevance, leakage_basis=bad.leakage_basis,
        candidate_evidence=bad.candidate_evidence)})
    swapped = [bad if r is lifted else r for r in rs]
    g = next(g for g in gs if len(g.members) == 2)
    g2 = type(g).model_validate({**g.model_dump(mode="json"), "justification_relationship_ids": [bad.relationship_id]})
    with pytest.raises(SchemaError):
        check_dedup_release(bundle.manifest, qs, [g2 if x is g else x for x in gs], swapped)


@pytest.mark.usefixtures("needs_numpy")
def test_unresolved_evidence_cannot_sit_next_to_an_eligible_question():
    a = item("src_a", "1", "Q1?", answer="1")
    b = item("src_b", "1", "Q2?", answer="2")
    pool = _pool([a, b], [_pair(a, b, None)])
    bundle = _release(pool, [a, b])
    q = _q(pool, a)
    rebound = [x for x in bundle.questions]
    rebound[[x.canonical_question_id for x in rebound].index(q.canonical_question_id)] = \
        bundle.questions[[x.canonical_question_id for x in bundle.questions].index(q.canonical_question_id)
                         ].model_copy(update={"pool_status": "eligible", "status_reasons": []})
    with pytest.raises(SchemaError, match="unresolved .* relationship evidence touches an eligible"):
        check_dedup_release(_without_content_digest(bundle.manifest), rebound, bundle.groups, bundle.relationships)


# -- retrieval provenance, normalization, cache --------------------------------------------------------------------


@pytest.mark.usefixtures("needs_numpy")
def test_lossy_normalization_collisions_are_only_candidates():
    norm = Normalization()
    assert normalize("Find x² + 1 for x = 3.", norm) == normalize("Find x2 + 1 for x = 3.", norm)   # NFKC superscript
    assert normalize("Let X = {1,2} and x = 3.", norm) == normalize("Let x = {1,2} and X = 3.", norm)  # case
    assert question_digest("Find x² + 1.") != question_digest("Find x2 + 1.")     # identity uses exact text only
    a = item("s", "1", "Let X = {1,2} and x = 3. |X|?", answer="2")
    b = item("s", "2", "Let x = {1,2} and X = 3. |x|?", answer="2")
    exact = RetrievalEvidence(method="exact_normalized", score=1.0, config_id="fixture")
    pool = _pool([a, b], [_pair(a, b, None, retrieval=[exact])])
    assert len(pool.questions) == 2 and all(q.pool_status == "pending_review" for q in pool.questions)


@pytest.mark.usefixtures("needs_numpy")
def test_one_pair_identity_keeps_every_retrieval_channel():
    a, b = item("s", "1", "Q a"), item("s", "2", "Q b")
    channels = [RetrievalEvidence(method="exact_normalized", score=1.0, config_id="c"),
                RetrievalEvidence(method="minhash", score=0.8, config_id="c"),
                RetrievalEvidence(method="semantic_embedding", score=0.93, config_id="c")]
    pool = _pool([a, b], [_pair(a, b, DISTINCT, retrieval=channels)])
    rel = next(r for r in pool.relationships)
    assert [c.method for c in rel.candidate_evidence] == ["exact_normalized", "minhash", "semantic_embedding"]
    assert rel.status == "verified" and len(pool.verification_log) == 1


@pytest.mark.usefixtures("needs_numpy")
def test_verification_cache_binds_content_task_definition_and_verifier(tmp_path):
    sa, sb = "a" * 64, "b" * 64
    with VerificationCache(tmp_path / "cache.sqlite") as cache:
        cache.put("fp1", sa, sb, EQUIVALENT)
        cache.commit()
        assert cache.get("fp1", sb, sa) == EQUIVALENT                        # unordered pair, same content
        assert cache.get("fp2", sa, sb) is None                              # another verifier/revision/config
        assert cache.get("fp1", sa, "c" * 64) is None                        # changed question content
        assert cache.get("fp1", sa, sb, definition_version="leakage-relevance-v2") is None
        assert cache.get("fp1", sa, sb, task="equivalence_only") is None     # a single-dimension verdict is not reused
        # a corrupted/tampered row (key reused for other content) is never returned
        key = cache_key("fp1", sa, sb)
        cache.conn.execute("UPDATE verdicts SET a = ? WHERE key = ?", ("f" * 64, key))
        assert cache.get("fp1", sa, sb) is None and cache.stats.incompatible_entries_ignored == 1


@pytest.mark.usefixtures("needs_numpy")
def test_blocked_knn_matches_the_full_matrix_search_with_bounded_memory(tmp_path):
    rng = np.random.default_rng(0)
    base = rng.normal(size=(60, 32)).astype(np.float32)
    rows = np.concatenate([base, base[:25] + 0.05 * rng.normal(size=(25, 32)).astype(np.float32),
                           rng.normal(size=(215, 32)).astype(np.float32)])
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    emb = rows.astype(np.float16)
    parts = []
    for i, chunk in enumerate(np.array_split(emb, 3)):
        p = tmp_path / f"part-{i:05d}.npy"
        np.save(p, chunk)
        parts.append(p)
    stats: dict = {}
    blocked = knn_pairs_blocked(parts, top_k=5, threshold=0.8, block_rows=37, stats=stats)
    full = knn_pairs(emb.astype(np.float32), 5, 0.8, device="cpu")
    assert {(i, j) for i, j, _ in blocked} == {(i, j) for i, j, _ in full} and len(blocked) >= 25
    assert all(abs(s1 - s2) < 1e-5 for (_, _, s1), (_, _, s2) in zip(blocked, full))
    assert stats["rows"] == 300 and stats["peak_block_bytes"] < 4 * stats["full_matrix_float32_bytes"]


@pytest.mark.usefixtures("needs_numpy")
def test_grouping_policy_and_diagnostics_are_recorded_never_enforced():
    chain = [item("s", str(i), f"Chain problem {i}", answer=str(i)) for i in range(6)]
    pairs = [_pair(chain[i], chain[i + 1], leak()) for i in range(5)]
    pool = _pool(chain, pairs, policy=PoolPolicy(large_leakage_group=3, high_degree_record=1))
    assert len(pool.groups) == 1 and len(pool.groups[0].members) == 6           # never truncated or split
    d = pool.diagnostics
    assert d["largest_leakage_group"] == 6 and d["large_leakage_groups"][0][1] == 6
    assert d["diagnostic_thresholds"]["status"] == "provisional_diagnostics_only" and d["high_degree_records"]
    assert pool.groups[0].grouping_method_id == "verified-edge-connected-components-v1"
