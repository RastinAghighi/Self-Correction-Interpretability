"""M2.1 corrective implementation: approved decisions D-177..D-185 and source-review corrections C1-C8.

Every test exercises an actual runtime boundary where one exists (allocation, role validation/publication/loading,
release publication/loading, the consumer access boundary, the engine's exact stage). Verdicts and configurations are
synthetic; nothing here measures judge accuracy, retrieval recall or production scale.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from importlib.util import find_spec

import pytest

from selfcorr.contracts.collection import check_protocol_release_binding
from selfcorr.contracts.pool import (RetrievalEvidence, SourceInventoryEntry, VerificationEvidence, relationship_id,
                                     QuestionRelationship)
from selfcorr.contracts.roles import (AllocationPolicyRef, RoleAssignment, RoleAssignmentManifest,
                                      check_pool_eligibility, frozen_assignment_digest, partition_digest,
                                      role_manifest_id)
from selfcorr.dedup.master_pool import PairEvidence, build_master_pool
from selfcorr.dedup.references import ScriptedComparator
from selfcorr.dedup.relationships import (EquivalenceAcceptance, EquivalenceOnlyAdapter, RelationshipVerdict,
                                          verifier_fingerprint)
from selfcorr.dedup.release import (INDEX_FILE, ReleaseConflictError, ReleaseValidationError, _read_validated,
                                    assemble_release, load_release, publish_release)
from selfcorr.dedup.task_context import assess
from selfcorr.errors import SchemaError
from selfcorr.roles.access import ValidatedMasterPool
from selfcorr.roles.assignment import (AllocationRequest, LifecycleEvidence, RoleAssignmentError, allocate_roles,
                                       load_role_manifest, publish_role_manifest, validate_role_assignment)
from selfcorr.testing import target_builders as tb
from selfcorr.testing.builders import SYNTHETIC_REVISION, provenance

if find_spec("numpy"):  # reached through the dedup engine: tests that use these ask for needs_numpy
    from selfcorr.testing.pool_fixtures import DISTINCT, EQUIVALENT, UNCERTAIN, item, leak, partition

PROV = provenance()
VER = VerificationEvidence(method="equivalence_judge", verifier_id="scripted", config_sha256="c" * 64)
SEM = RetrievalEvidence(method="semantic_embedding", score=0.9, config_id="fixture")
POLICY = AllocationPolicyRef(policy_id="m21", policy_version="1", method="test_fixture", seed=3)


def _pair(a, b, verdict=None, *, required=True):
    x, y = sorted((a.record_id, b.record_id))
    return PairEvidence(x, y, [SEM], verdict=verdict, verification=VER if verdict else None, required=required)


def _identity(a, b):
    x, y = sorted((a.record_id, b.record_id))
    return PairEvidence(x, y, [RetrievalEvidence(method="other", score=1.0, config_id="id")], identity=True)


def _release(pool, items, *, blockers=(), screening="complete", diagnostics=None):
    inv = [SourceInventoryEntry(dataset_id=d, dataset_revision=SYNTHETIC_REVISION, dataset_role="fixture",
                                protected=p, included=True, prepared_manifest_sha256="d" * 64)
           for d, p in sorted({(i.membership.dataset_id, i.membership.protected) for i in items})]
    if diagnostics is not None:
        pool.diagnostics = diagnostics
    return assemble_release(pool, inventory=inv, engine_id="test", dedup_config_sha256="e" * 64, provenance=PROV,
                            release_kind="infrastructure_test", blockers=list(blockers),
                            protected_screening_status=screening, protected_datasets=["prot"])


def _named(bundle):
    return {m.question_text: q for q in bundle.questions for m in q.members}


def _lc(bundle, parts=None):
    if parts is None:
        parts = [partition("lc-none", [(bundle.questions[0].canonical_question_id, "excluded")])]
    return LifecycleEvidence(list(parts), {p.partition_id: partition_digest(p) for p in parts})


# -- D-177 task-defining context ---------------------------------------------------------------------------------


def test_task_identity_requires_complete_task_defining_context():
    q = "Compute 7 x 6."
    a, b = assess(q, adapter="hf_qa"), assess(q, adapter="hf_qa")
    assert a.complete and a.task_sha256 == b.task_sha256                         # self-contained: identity possible
    fig = assess("As shown in the figure, find the area of the shaded region.", adapter="hf_qa")
    assert fig.status == "incomplete" and "figure_or_diagram" in fig.reasons[0]
    assert assess("[asy]draw((0,0)--(1,1));[/asy] As shown in the figure, find x.", adapter="hf_qa").complete
    assert assess("Using the passage above, how many apples?", adapter="hf_qa").status == "incomplete"
    assert assess("In the previous problem, double the answer.", adapter="hf_qa").status == "incomplete"
    # identical displayed multiple-choice text whose options are not inline: not automatically one task
    mcq = assess("Which value is correct?", adapter="hf_qa", answer_kind="choice")
    assert mcq.status == "incomplete" and "inline answer options" in mcq.reasons[0]
    assert assess("Which is even? (A) 3 (B) 4", adapter="hf_qa", answer_kind="choice").complete
    # context kept outside the question string is part of the task identity
    l1 = assess("Solve the problem.", adapter="hf_lemma_instruction", metadata={"input": "x + 1 = 2"})
    l2 = assess("Solve the problem.", adapter="hf_lemma_instruction", metadata={"input": "x + 1 = 3"})
    assert l1.complete and l2.complete and l1.task_sha256 != l2.task_sha256
    assert assess("Solve the problem.", adapter="hf_lemma_instruction", metadata={}).status == "incomplete"
    h1 = assess("def f(x):", adapter="evalplus_humaneval", metadata={"entry_point": "f", "test_sha256": "1" * 64})
    h2 = assess("def f(x):", adapter="evalplus_humaneval", metadata={"entry_point": "f", "test_sha256": "2" * 64})
    assert h1.task_sha256 != h2.task_sha256
    assert assess("Compute 7 x 6.", adapter="unaudited_adapter").status == "unknown"   # never automatically complete


@pytest.mark.usefixtures("needs_numpy")
def test_conflicting_references_do_not_split_an_identical_complete_task():
    a = item("s1", "1", "How many primes are below 20?", answer="8")
    b = item("s2", "1", "How many primes are below 20?", answer="7")
    pool = build_master_pool([a, b], [_identity(a, b)], provenance=PROV,
                             comparator=ScriptedComparator({frozenset(("8", "7")): "different"}))
    assert len(pool.questions) == 1 and pool.questions[0].pool_status == "quarantined"   # one task, refs quarantined


# -- D-178 equivalence implies leakage relevance ---------------------------------------------------------------------


@pytest.mark.usefixtures("needs_numpy")
def test_derived_leakage_relevance_keeps_its_logical_provenance():
    a, b = item("s1", "1", "Q one?", answer="1"), item("s2", "2", "Q one, reworded?", answer="1")
    derived = RelationshipVerdict("equivalent", "leakage_relevant", ("mathematical_equivalence",),
                                  leakage_source="derived_from_equivalence")
    pool = build_master_pool([a, b], [_pair(a, b, derived)], provenance=PROV)
    rel = pool.relationships[0]
    assert rel.is_verified_equivalence and rel.is_verified_leakage_relevance
    assert rel.verification.leakage_assessment == "derived_from_equivalence"       # not a separate judge assessment
    ident = build_master_pool([a, item("s3", "3", "Q one?", answer="1")], [_identity(a, item("s3", "3", "Q one?",
                                                                                           answer="1"))],
                              provenance=PROV).relationships[0]
    assert ident.verification.leakage_assessment == "derived_from_equivalence"
    # the contract refuses a derivation that does not rest on a verified equivalence
    ver = VER.model_copy(update={"leakage_assessment": "derived_from_equivalence"})
    data = dict(subject_kind="source_record", subject_a=min(a.record_id, b.record_id),
                subject_b=max(a.record_id, b.record_id), status="verified", equivalence="not_equivalent",
                leakage_relevance="leakage_relevant", leakage_basis=["shared_problem_specific_derivation"],
                candidate_evidence=[], verification=ver.model_dump(mode="json"), provenance=PROV)
    data["relationship_id"] = relationship_id("source_record", data["subject_a"], data["subject_b"], ver,
                                              status="verified", equivalence="not_equivalent",
                                              leakage_relevance="leakage_relevant",
                                              leakage_basis=data["leakage_basis"])
    with pytest.raises(ValueError, match="derived only from a verified equivalence"):
        QuestionRelationship.model_validate(data)


@pytest.mark.usefixtures("needs_numpy")
def test_non_equivalence_leaves_leakage_independently_assessable():
    a, b = item("s1", "1", "Area of triangle 13-14-15?", answer="84"), item("s2", "2", "Altitude?", answer="12")
    pool = build_master_pool([a, b], [_pair(a, b, leak())], provenance=PROV)
    assert pool.relationships[0].equivalence == "not_equivalent" and pool.relationships[0].is_verified_leakage_relevance
    pool = build_master_pool([a, b], [_pair(a, b, RelationshipVerdict("not_equivalent", "not_assessed"))],
                             provenance=PROV)
    assert all(q.pool_status == "pending_review" for q in pool.questions)          # NO is not irrelevance


class _YesNo:
    def __init__(self, answer):
        self.answer = answer

    def spec(self):
        return {"backend": "fixture-yes-no", "model": "historical", "revision": "1"}

    def verify(self, pairs):
        return [(self.answer, "raw") for _ in pairs]


def test_historical_yes_judgments_need_an_acceptance_record():
    inner = _YesNo("duplicate")
    old = EquivalenceOnlyAdapter(inner).verify([("a", "b")])[0]
    assert old.equivalence == "equivalent" and not old.accepted and old.state == "incomplete"   # historical only
    good = EquivalenceAcceptance("mathematical-equivalence-v1", "rubric-x", verifier_fingerprint(inner.spec()), "o",
                                 "ref")
    new = EquivalenceOnlyAdapter(inner, good).verify([("a", "b")])[0]
    assert new.state == "verified" and new.leakage_source == "derived_from_equivalence"     # no second judge call
    for bad in (EquivalenceAcceptance("mathematical-equivalence-v0", "rubric-x", good.verifier_fingerprint, "o", "r"),
                EquivalenceAcceptance(good.definition_version, "rubric-x", "0" * 64, "o", "r"),
                EquivalenceAcceptance(good.definition_version, "rubric-x", good.verifier_fingerprint, "o", "r",
                                      status="rejected")):
        assert EquivalenceOnlyAdapter(inner, bad).verify([("a", "b")])[0].state == "incomplete"
    no = EquivalenceOnlyAdapter(_YesNo("distinct"), good).verify([("a", "b")])[0]
    assert no.leakage_relevance == "not_assessed" and no.state == "incomplete"
    assert EquivalenceOnlyAdapter(inner).spec() != EquivalenceOnlyAdapter(inner, good).spec()   # cache identity


# -- D-182 protected-internal verification is deferred, not assumed ---------------------------------------------------


@pytest.mark.usefixtures("needs_numpy")
def test_protected_internal_pairs_are_retained_deferred_and_never_independent():
    p1 = item("prot", "1", "Benchmark item A?", answer="1", protected=True)
    p2 = item("prot2", "1", "Benchmark item A, reworded?", answer="1", protected=True)
    d = item("disc", "1", "Discovery item?", answer="2")
    pool = build_master_pool([p1, p2, d], [_pair(p1, p2, None, required=False), _pair(p2, d, None)],
                             provenance=PROV)
    rel = next(r for r in pool.relationships if {r.subject_a, r.subject_b} == {p1.record_id, p2.record_id})
    assert rel.status == "candidate" and rel.equivalence == "not_assessed"          # never "verified distinct"
    stats = pool.diagnostics["protected_internal_relationships"]
    assert stats["candidates"] == 1 and stats["deferred"] == 1 and "not established" in stats["status"]
    assert next(q for q in pool.questions if q.members[0].source_record_id == p1.record_id).pool_status == "excluded"
    assert next(q for q in pool.questions if q.members[0].source_record_id == d.record_id).pool_status == \
        "pending_review"                                                             # discovery side still fails closed
    verified = build_master_pool([p1, p2], [_pair(p1, p2, DISTINCT, required=False)], provenance=PROV)
    assert verified.diagnostics["protected_internal_relationships"]["verified"] == 1  # optional verification recorded


@pytest.mark.usefixtures("needs_numpy")
def test_protected_group_exclusion_names_sources_and_splits():
    p = item("prot", "1", "Protected Q?", answer="1", protected=True)
    d = item("disc", "1", "Derived from protected Q?", answer="2")
    pool = build_master_pool([p, d], [_pair(p, d, leak("shared_problem_specific_derivation"))], provenance=PROV)
    q = next(x for x in pool.questions if not x.protected_overlap)
    assert q.pool_status == "excluded" and "prot[train]" in q.status_reasons[0] and "D-181" in q.status_reasons[0]
    gs = pool.diagnostics["group_structure"]
    assert gs["multi_question_groups"] == 1 and gs["largest"][0]["protected"]


# -- C1 pool eligibility -------------------------------------------------------------------------------------------


def _mixed_bundle():
    e = [item("disc", f"e{i}", f"Eligible singleton {i}?", answer=str(i)) for i in range(4)]
    qa, qb = item("s1", "q", "Quarantined question?", answer="8"), item("s2", "q", "Quarantined question?", answer="7")
    eq, eq_sib = item("disc", "eq", "Eligible sibling of quarantined?", answer="5"), item("s1", "eq2", "Sib two?",
                                                                                          answer="6")
    p1, p2, x = (item("disc", "p1", "Pending one?", answer="1"), item("disc", "p2", "Eligible next to pending?",
                                                                       answer="2"), item("disc", "x", "Abstained?",
                                                                                         answer="3"))
    prot, pd = item("prot", "1", "Protected?", answer="9", protected=True), item("disc", "pd", "Protected deriv?",
                                                                               answer="10")
    items = [*e, qa, qb, eq, eq_sib, p1, p2, x, prot, pd]
    pairs = [_identity(qa, qb), _pair(qa, eq, leak()), _pair(p1, p2, leak()), _pair(p1, x, UNCERTAIN),
             _pair(prot, pd, leak())]
    pool = build_master_pool(items, pairs, provenance=PROV,
                             comparator=ScriptedComparator({frozenset(("8", "7")): "different"}))
    return _release(pool, items, blockers=["fixture"]), items


@pytest.mark.usefixtures("needs_numpy")
def test_ineligible_members_exclude_their_whole_group_from_research_roles():
    bundle, _ = _mixed_bundle()
    named = _named(bundle)
    res = allocate_roles(bundle, AllocationRequest(policy=POLICY, requested_sizes={"training": 50}),
                         lifecycle=_lc(bundle), provenance=PROV)
    m = res.manifest
    quarantined = named["Quarantined question?"]
    assert quarantined.pool_status == "quarantined"
    assert m.group(quarantined.leakage_group_id).roles == ["excluded"]                 # incl. its eligible sibling
    assert named["Eligible sibling of quarantined?"].pool_status == "eligible"
    assert m.group(named["Eligible next to pending?"].leakage_group_id).roles == ["excluded"]
    assert m.group(named["Eligible singleton 0?"].leakage_group_id).roles == ["training"]  # valid eligible group
    pg = m.group(named["Protected?"].leakage_group_id)
    assert pg.roles == ["protected_external_evaluation"]
    assert res.report["ineligible_groups_excluded"][quarantined.leakage_group_id] == ["quarantined"]
    assert m.validation_state == "validated"


def _forge(manifest, group_id, roles, *, protected=None):
    rows = []
    for a in manifest.assignments:
        d = a.model_dump(mode="json")
        if a.leakage_group_id == group_id:
            d["roles"] = roles
            if protected is not None:
                d["protected"] = protected
        rows.append(d)
    parsed = [RoleAssignment.model_validate(r) for r in rows]
    data = {**manifest.model_dump(mode="json"), "assignments": rows, "validation_state": "draft",
            "frozen_assignments_sha256": frozen_assignment_digest(parsed)}
    data["manifest_id"] = role_manifest_id(manifest.dedup_release_id, manifest.version, manifest.policy, parsed,
                                           previous_manifest_id=manifest.previous_manifest_id,
                                           lifecycle_evidence=manifest.lifecycle_evidence, validation_state="draft")
    return RoleAssignmentManifest.model_validate(data)


@pytest.mark.usefixtures("needs_numpy")
@pytest.mark.parametrize("text", ["Quarantined question?", "Eligible sibling of quarantined?",
                                  "Eligible next to pending?", "Pending one?"])
def test_forged_training_of_ineligible_groups_is_rejected_at_every_boundary(text, tmp_path):
    bundle, _ = _mixed_bundle()
    gid = _named(bundle)[text].leakage_group_id
    m = allocate_roles(bundle, AllocationRequest(policy=POLICY, requested_sizes={"training": 50}),
                       lifecycle=_lc(bundle), provenance=PROV).manifest
    forged = _forge(m, gid, ["training"])
    with pytest.raises(RoleAssignmentError, match="ineligible members"):
        validate_role_assignment(forged, bundle, _lc(bundle))
    with pytest.raises(RoleAssignmentError, match="ineligible members"):
        publish_role_manifest(forged, tmp_path / "roles", release=bundle, lifecycle=_lc(bundle))
    assert not (tmp_path / "roles" / f"{forged.manifest_id}.json").exists()


@pytest.mark.usefixtures("needs_numpy")
def test_protected_group_cannot_be_forged_into_training():
    bundle, _ = _mixed_bundle()
    m = allocate_roles(bundle, AllocationRequest(policy=POLICY, requested_sizes={"training": 50}),
                       lifecycle=_lc(bundle), provenance=PROV).manifest
    pg = _named(bundle)["Protected?"].leakage_group_id
    with pytest.raises(ValueError, match="protected group"):
        _forge(m, pg, ["training"])                                                   # contract refuses it outright
    with pytest.raises(RoleAssignmentError, match="protection differs|ineligible"):
        validate_role_assignment(_forge(m, pg, ["training"], protected=False), bundle, _lc(bundle))


@pytest.mark.usefixtures("needs_numpy")
def test_pool_eligibility_validator_covers_excluded_status():
    bundle, _ = _mixed_bundle()
    m = allocate_roles(bundle, AllocationRequest(policy=POLICY, requested_sizes={"training": 50}),
                       lifecycle=_lc(bundle), provenance=PROV).manifest
    trained = next(a for a in m.assignments if a.roles == ["training"])
    qs = [q.model_copy(update={"pool_status": "excluded"}) if q.canonical_question_id in trained.canonical_question_ids
          else q for q in bundle.questions]
    with pytest.raises(SchemaError, match="excluded"):
        check_pool_eligibility(m, qs)


# -- C2 role-manifest publication ---------------------------------------------------------------------------------


@pytest.mark.usefixtures("needs_numpy")
def test_publication_independently_validates_the_manifest(tmp_path):
    bundle, _ = _mixed_bundle()
    lc = _lc(bundle)
    res = allocate_roles(bundle, AllocationRequest(policy=POLICY, requested_sizes={"training": 6,
                                                                                    "natural_final_evaluation": 2}),
                         lifecycle=lc, provenance=PROV)
    root = tmp_path / "roles"
    path = publish_role_manifest(res, root, release=bundle, lifecycle=lc)
    assert publish_role_manifest(res.manifest, root, release=bundle, lifecycle=lc) == path      # idempotent
    record = json.loads((root / f"{res.manifest.manifest_id}.report.json").read_text())
    assert record["boundary_report"]["established"] and not list(root.glob(".*.partial"))
    assert load_role_manifest(path, publish_release(bundle, tmp_path / "rel"), lc)[1]["established"]
    with pytest.raises(RoleAssignmentError, match="needs the validated release"):
        publish_role_manifest(res, root, release=None, lifecycle=lc)
    a2 = item("other", "1", "Unrelated release question?", answer="1")
    other = _release(build_master_pool([a2], [], provenance=PROV), [a2])
    with pytest.raises(RoleAssignmentError, match="references release"):
        publish_role_manifest(res, tmp_path / "r2", release=other, lifecycle=lc)
    # missing authoritative lifecycle evidence: a manifest claiming 'validated' is refused
    with pytest.raises(RoleAssignmentError, match="claims 'validated'"):
        publish_role_manifest(res, tmp_path / "r3", release=bundle, lifecycle=LifecycleEvidence([], None))
    # lifecycle evidence changed since allocation
    changed = partition("lc-none", [(bundle.questions[1].canonical_question_id, "excluded")])
    with pytest.raises(RoleAssignmentError, match="differs from the version bound"):
        publish_role_manifest(res, tmp_path / "r4", release=bundle,
                              lifecycle=LifecycleEvidence([changed], {"lc-none": partition_digest(changed)}))
    # a different manifest under an existing identity is never overwritten
    (root / f"{res.manifest.manifest_id}.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RoleAssignmentError, match="different manifest"):
        publish_role_manifest(res, root, release=bundle, lifecycle=lc)


@pytest.mark.usefixtures("needs_numpy")
def test_later_versions_need_their_predecessor_and_cannot_reassign_frozen_groups(tmp_path):
    bundle, _ = _mixed_bundle()
    lc = _lc(bundle)
    v1 = allocate_roles(bundle, AllocationRequest(policy=POLICY, requested_sizes={"natural_final_evaluation": 2,
                                                                                   "training": 4}),
                        lifecycle=lc, provenance=PROV).manifest
    v2 = allocate_roles(bundle, AllocationRequest(policy=POLICY, requested_sizes={"training": 6}), lifecycle=lc,
                        provenance=PROV, previous=v1).manifest
    with pytest.raises(RoleAssignmentError, match="predecessor"):
        publish_role_manifest(v2, tmp_path, release=bundle, lifecycle=lc)
    assert publish_role_manifest(v2, tmp_path, release=bundle, lifecycle=lc, previous=v1).is_file()
    frozen = next(a for a in v1.assignments if "natural_final_evaluation" in a.roles)
    rows = [dict(a.model_dump(mode="json"), roles=["training"], assigned_in_version=2)
            if a.leakage_group_id == frozen.leakage_group_id else a.model_dump(mode="json") for a in v2.assignments]
    parsed = [RoleAssignment.model_validate(r) for r in rows]
    data = {**v2.model_dump(mode="json"), "assignments": rows, "validation_state": "draft",
            "frozen_assignments_sha256": frozen_assignment_digest(parsed)}
    data["manifest_id"] = role_manifest_id(v2.dedup_release_id, 2, v2.policy, parsed,
                                           previous_manifest_id=v1.manifest_id,
                                           lifecycle_evidence=v2.lifecycle_evidence, validation_state="draft")
    with pytest.raises(RoleAssignmentError, match="frozen evaluation assignment"):
        publish_role_manifest(RoleAssignmentManifest.model_validate(data), tmp_path, release=bundle, lifecycle=lc,
                              previous=v1)


# -- C8 release continuity ------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("needs_numpy")
def test_role_history_and_collection_protocols_cannot_switch_releases():
    bundle, items = _mixed_bundle()
    lc = _lc(bundle)
    v1 = allocate_roles(bundle, AllocationRequest(policy=POLICY, requested_sizes={"natural_final_evaluation": 2}),
                        lifecycle=lc, provenance=PROV).manifest
    extra = item("disc", "new", "Question added in a later release?", answer="1")
    later = _release(build_master_pool([*items, extra], [], provenance=PROV), [*items, extra])
    assert later.manifest.release_id != bundle.manifest.release_id
    with pytest.raises(RoleAssignmentError, match="cross-release"):
        allocate_roles(later, AllocationRequest(policy=POLICY, requested_sizes={"training": 2}),
                       lifecycle=_lc(later), provenance=PROV, previous=v1)
    a = tb.collection("cq_" + "1" * 24, "lgrp_" + "1" * 24, "training", "rolemf_" + "1" * 24, "drel_" + "1" * 24)
    b = tb.collection("cq_" + "2" * 24, "lgrp_" + "2" * 24, "training", "rolemf_" + "1" * 24, "drel_" + "2" * 24)
    from selfcorr.contracts.collection import CollectionAssignment

    a, b = CollectionAssignment.model_validate(a), CollectionAssignment.model_validate(b)
    assert a.protocol_id == b.protocol_id
    check_protocol_release_binding([a])
    with pytest.raises(SchemaError, match="cross-release"):
        check_protocol_release_binding([a, b])


# -- C4/C5 release staging and index integrity ------------------------------------------------------------------------


def _simple_bundle():
    a, b = item("s1", "1", "Seven times six?", answer="42"), item("s2", "1", "Seven times six?", answer="42")
    c = item("s1", "2", "Five plus five?", answer="10")
    return _release(build_master_pool([a, b, c], [_identity(a, b)], provenance=PROV), [a, b, c])


@pytest.mark.usefixtures("needs_numpy")
def test_complete_staging_directory_is_never_a_published_release(tmp_path):
    bundle = _simple_bundle()
    with pytest.raises(RuntimeError, match="before the atomic publication"):
        publish_release(bundle, tmp_path, _fail_before_commit=True)
    staged = tmp_path / f"{bundle.manifest.release_id}.partial"
    assert (staged / INDEX_FILE).is_file() and not (tmp_path / bundle.manifest.release_id).exists()
    assert _read_validated(staged).manifest == bundle.manifest                       # internal read-back works
    with pytest.raises(ReleaseValidationError, match="staging directory"):
        load_release(staged)                                                          # public loader refuses
    final = publish_release(bundle, tmp_path)                                         # retry cleans up and commits
    assert load_release(final).manifest == bundle.manifest and not staged.exists()


@pytest.mark.usefixtures("needs_numpy")
def test_corrupted_staged_contents_prevent_publication(tmp_path, monkeypatch):
    import selfcorr.dedup.release as rel

    bundle = _simple_bundle()
    real = rel._write_artifacts

    def corrupting(b, target):
        real(b, target)
        with open(target / "relationships.jsonl", "a", encoding="utf-8") as fh:
            fh.write("\n")

    monkeypatch.setattr(rel, "_write_artifacts", corrupting)
    with pytest.raises(ReleaseValidationError):
        publish_release(bundle, tmp_path)
    assert not list(tmp_path.iterdir())                                               # nothing committed or left


def _edit_index(path, change):
    idx = json.loads((path / INDEX_FILE).read_text())
    change(idx)
    (path / INDEX_FILE).write_text(json.dumps(idx), encoding="utf-8")


@pytest.mark.usefixtures("needs_numpy")
@pytest.mark.parametrize("change, match", [
    (lambda i: i["files"].pop("relationships.jsonl"), "missing \\['relationships.jsonl'\\]"),
    (lambda i: i.update(schema_version=1), "unsupported release index"),
    (lambda i: i["files"]["leakage_groups.jsonl"].pop("sha256"), "no valid sha256"),
    (lambda i: i["files"]["canonical_questions.jsonl"].update(records=99), "index says 99"),
    (lambda i: i["files"].update({"../outside.json": {"sha256": "0" * 64}}), "unsafe artifact paths"),
    (lambda i: i["files"].update({"extra.json": {"sha256": "0" * 64}}), "unknown \\['extra.json'\\]"),
    (lambda i: i.update(release_id="drel_" + "0" * 24), "another release"),
    (lambda i: i.update(namespace="scientific"), "namespace"),
])
def test_release_index_must_cover_the_schema_inventory(tmp_path, change, match):
    final = publish_release(_simple_bundle(), tmp_path / "rel")
    broken = tmp_path / "broken"
    shutil.copytree(final, broken)
    _edit_index(broken, change)
    with pytest.raises(ReleaseValidationError, match=match):
        load_release(broken)


@pytest.mark.usefixtures("needs_numpy")
def test_count_mismatch_between_index_and_manifest_is_rejected(tmp_path):
    final = publish_release(_simple_bundle(), tmp_path / "rel")
    broken = tmp_path / "broken"
    shutil.copytree(final, broken)
    lines = (broken / "relationships.jsonl").read_text(encoding="utf-8").splitlines()
    (broken / "relationships.jsonl").write_text("\n".join(lines + lines) + "\n", encoding="utf-8")
    from selfcorr.data.store import sha256_file

    def change(i):
        i["files"]["relationships.jsonl"].update(sha256=sha256_file(broken / "relationships.jsonl"),
                                                 records=2 * len(lines))
    _edit_index(broken, change)
    with pytest.raises(ReleaseValidationError, match="index count"):
        load_release(broken)


@pytest.mark.usefixtures("needs_numpy")
def test_existing_publication_is_idempotent_or_a_conflict(tmp_path):
    bundle = _simple_bundle()
    final = publish_release(bundle, tmp_path)
    assert publish_release(bundle, tmp_path) == final                                  # identical retry
    bundle.diagnostics = {**bundle.diagnostics, "note": "different diagnostics, same release identity"}
    with pytest.raises(ReleaseConflictError, match="different artifact"):
        publish_release(bundle, tmp_path)
    with open(final / "leakage_groups.jsonl", "a", encoding="utf-8") as fh:
        fh.write("\n")
    with pytest.raises(ReleaseConflictError, match="corrupted"):
        publish_release(_simple_bundle(), tmp_path)
    assert (final / INDEX_FILE).is_file()                                                # never overwritten


# -- C7 bounded exact-candidate insertion -----------------------------------------------------------------------------


def _exact_engine(registry, tmp_path, batch):
    from selfcorr.dedup.engine import DedupEngine, DedupRun, load_dedup_config

    cfg, sha = load_dedup_config()
    cfg = cfg.model_copy(update={"exact": cfg.exact.model_copy(update={"insert_batch_size": batch})})
    eng = DedupEngine(registry, tmp_path, cfg, sha, embedder=None, log=lambda m: None)
    run = DedupRun(tmp_path / f"dedup-{batch:012d}")
    run.path.mkdir(parents=True)
    conn = run.db()
    rows = []
    for i in range(1, 8):                                     # one collision group of 6 + one unrelated record
        norm = "n" * 64 if i <= 6 else "m" * 64
        raw = ("r" * 63 + str(i % 3)) if i <= 6 else "z" * 64     # records 3 and 6 share raw text with others
        complete = 0 if i == 6 else 1                              # record 6: incomplete task context
        task = f"t{i}"
        rows.append((i, f"prob_{i:024x}", "disc", 0, norm, raw, None, f"q{i}", "{}", None, task, complete))
    conn.executemany("INSERT INTO items VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    return eng, run, conn


@pytest.mark.usefixtures("needs_numpy")
@pytest.mark.parametrize("batch", [1, 4, 10000])
def test_exact_candidates_are_complete_deterministic_and_bounded(registry, tmp_path, batch):
    eng, run, conn = _exact_engine(registry, tmp_path, batch)
    state = {"metrics": {}}
    eng._stage_exact(run, conn, state)
    pairs = sorted(conn.execute("SELECT a, b, method FROM candidates").fetchall())
    conn.close()
    assert len(pairs) == 6 * 5 // 2                                       # every pair of the collision group
    assert {(a, b) for a, b, _ in pairs} == {(i, j) for i in range(1, 7) for j in range(i + 1, 7)}
    assert {m for _, _, m in pairs} == {"exact_normalized", "identical_text"}       # identical raw text kept apart
    ins = state["metrics"]["exact_candidate_insertion"]
    assert ins["max_buffer"] <= batch and ins["inserted"] == 15 and ins["batches"] == -(-15 // batch)
    assert state["metrics"]["records_with_incomplete_task_context"] == 1


@pytest.mark.usefixtures("needs_numpy")
def test_exact_stage_is_idempotent_on_resume(registry, tmp_path):
    eng, run, conn = _exact_engine(registry, tmp_path, 4)
    eng._stage_exact(run, conn, {"metrics": {}})
    first = sorted(conn.execute("SELECT * FROM candidates").fetchall())
    eng._stage_exact(run, conn, {"metrics": {}})                           # redone after an interruption
    assert sorted(conn.execute("SELECT * FROM candidates").fetchall()) == first
    conn.close()


# -- validated master-pool access (M3 consumer boundary) -------------------------------------------------------------


@pytest.mark.usefixtures("needs_numpy")
def test_validated_master_pool_access(tmp_path):
    bundle, _ = _mixed_bundle()
    lc = _lc(bundle)
    res = allocate_roles(bundle, AllocationRequest(policy=POLICY, requested_sizes={"training": 6,
                                                                                    "natural_final_evaluation": 2}),
                         lifecycle=lc, provenance=PROV)
    rel_dir = publish_release(bundle, tmp_path / "rel")
    mpath = publish_role_manifest(res, tmp_path / "roles", release=bundle, lifecycle=lc)
    pool = ValidatedMasterPool.open(rel_dir, mpath, lc)
    assert pool.release_id == bundle.manifest.release_id and pool.manifest_id == res.manifest.manifest_id
    assert pool.backend == "in_memory_materialized"                         # documented: not bounded-memory
    training = list(pool.iter_questions("training"))
    assert training and [q.canonical_question_id for q in training] == sorted(q.canonical_question_id
                                                                              for q in training)
    assert training == list(pool.iter_questions("training"))                # deterministic
    named = _named(bundle)
    for q in training:
        assert q.pool_status == "eligible" and not q.protected and "training" in q.roles
        assert q.canonical_question_id not in (named["Quarantined question?"].canonical_question_id,
                                               named["Pending one?"].canonical_question_id)
    view = pool.question(training[0].canonical_question_id)
    assert view.wording_text is not None and view.wording_selection_rule_id == "lowest-source-record-id-v1"
    assert view.wording_source_record_id in view.source_record_ids
    prot = list(pool.iter_questions("protected_external_evaluation"))
    assert prot and all(q.protected for q in prot)
    with pytest.raises(RoleAssignmentError, match="non-consumable"):
        list(pool.iter_questions("excluded"))
    with pytest.raises(KeyError):
        pool.question("cq_" + "0" * 24)
    with pytest.raises(RoleAssignmentError, match="open\\(\\)"):
        ValidatedMasterPool(bundle, res.manifest, {})


@pytest.mark.usefixtures("needs_numpy")
def test_access_boundary_refuses_invalid_bindings(tmp_path):
    bundle, items = _mixed_bundle()
    lc = _lc(bundle)
    draft = allocate_roles(bundle, AllocationRequest(policy=POLICY, requested_sizes={"training": 6}),
                           lifecycle=LifecycleEvidence([], None), provenance=PROV).manifest
    assert draft.validation_state == "draft"
    with pytest.raises(RoleAssignmentError, match="not a validated role manifest"):
        ValidatedMasterPool.from_validated(bundle, draft, LifecycleEvidence([], None))
    good = allocate_roles(bundle, AllocationRequest(policy=POLICY, requested_sizes={"training": 6}), lifecycle=lc,
                          provenance=PROV).manifest
    extra = item("disc", "new", "Another release?", answer="1")
    other = _release(build_master_pool([*items, extra], [], provenance=PROV), [*items, extra])
    with pytest.raises(RoleAssignmentError, match="references release"):
        ValidatedMasterPool.from_validated(other, good, lc)
    with pytest.raises(RoleAssignmentError, match="ineligible"):
        ValidatedMasterPool.from_validated(bundle, _forge(good, _named(bundle)["Quarantined question?"]
                                                          .leakage_group_id, ["training"]), lc)
    from selfcorr.testing.pool_fixtures import historical_cleaned_run
    from selfcorr.config.registry import Registry

    hist = historical_cleaned_run(tmp_path, Registry.load(), release="final")
    with pytest.raises(ReleaseValidationError):
        ValidatedMasterPool.open(hist / "cleaned" / "deepmath_103k", tmp_path / "none.json", lc)


# -- final review: the validated consumer is an immutable snapshot ----------------------------------------------------


def _opened_pool():
    bundle, _ = _mixed_bundle()
    lc = _lc(bundle)
    res = allocate_roles(bundle, AllocationRequest(policy=POLICY, requested_sizes={"training": 6,
                                                                                    "natural_final_evaluation": 2}),
                         lifecycle=lc, provenance=PROV)
    return bundle, res.manifest, ValidatedMasterPool.from_validated(bundle, res.manifest, lc)


@pytest.mark.usefixtures("needs_numpy")
def test_contract_records_are_frozen_but_their_lists_are_mutable():
    """The actual mutability of the contracts (why the consumer must snapshot): attribute assignment is refused,
    in-place list mutation is not."""
    bundle, manifest, _ = _opened_pool()
    with pytest.raises(ValueError):
        manifest.assignments[0].roles = ["training"]
    before = list(manifest.assignments[0].roles)
    manifest.assignments[0].roles.append("x")
    assert manifest.assignments[0].roles == [*before, "x"]


@pytest.mark.usefixtures("needs_numpy")
def test_mutating_the_supplied_manifest_cannot_change_consumer_access():
    bundle, manifest, pool = _opened_pool()
    training = [q.canonical_question_id for q in pool.iter_questions("training")]
    final = [q.canonical_question_id for q in pool.iter_questions("natural_final_evaluation")]
    assert final
    for a in manifest.assignments:                       # rewrite every original assignment in place
        if "natural_final_evaluation" in a.roles:
            a.roles.clear()
            a.roles.append("training")
        a.canonical_question_ids.append("cq_" + "f" * 24)
    assert [q.canonical_question_id for q in pool.iter_questions("training")] == training
    assert [q.canonical_question_id for q in pool.iter_questions("natural_final_evaluation")] == final
    assert not set(final) & {q.canonical_question_id for q in pool.iter_questions("training")}
    for cq in final:
        assert pool.roles_of(cq) == ("natural_final_evaluation",)
    assert pool.count("training") == len(training)


@pytest.mark.usefixtures("needs_numpy")
def test_mutating_the_supplied_release_records_cannot_change_the_established_view():
    bundle, manifest, pool = _opened_pool()
    cq = next(pool.iter_questions("training")).canonical_question_id
    view = pool.question(cq)
    q = next(x for x in bundle.questions if x.canonical_question_id == cq)
    q.members[0].domain.append("tampered")
    q.members.append(q.members[0].model_copy(update={"dataset_id": "tampered_source"}))
    q.status_reasons.append("tampered")
    bundle.questions.clear()
    bundle.groups.clear()
    after = pool.question(cq)
    assert after == view and "tampered_source" not in after.source_datasets
    assert after.wording_text == view.wording_text and after.pool_status == "eligible"
    assert isinstance(after.roles, tuple) and isinstance(after.source_record_ids, tuple)
    with pytest.raises(Exception):
        after.roles = ("natural_final_evaluation",)       # the views themselves are frozen


@pytest.mark.usefixtures("needs_numpy")
def test_consumer_retains_no_mutable_contract_records():
    from selfcorr.contracts.base import Record

    _, _, pool = _opened_pool()
    held = [v for v in vars(pool).values()]
    flat = held + [x for v in held if isinstance(v, dict) for x in v.values()]
    assert not any(isinstance(x, Record) for x in flat)
