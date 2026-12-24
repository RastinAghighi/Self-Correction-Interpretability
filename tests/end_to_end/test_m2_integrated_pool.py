"""Integrated offline validation of the revised M2 architecture on planted synthetic sources (§22 of the M2 brief).

Pipeline exercised through the actual runtime: inventory/admission validation -> dataset standardization through the
real adapters (``selfcorr dataset prepare-all``) -> exact identity and normalized/template candidates -> MinHash ->
semantic retrieval (deterministic test embedder) -> scripted two-dimensional verification -> canonical questions ->
leakage groups -> reference conflicts (real Math-Verify) -> protected screening -> release construction, complete
validation and transactional publication -> research-role assignment with lifecycle evidence -> role isolation and
lifecycle compatibility -> readiness reporting. Fault injection: contaminated releases, interrupted verification,
corrupted intermediates, changed configurations and source revisions.

All data, verdicts, admissions and allocation sizes are synthetic and test-only. Nothing here is a production
statistic, a judge-accuracy measurement or evidence of retrieval recall.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

np = pytest.importorskip("numpy", reason="global dedup needs the 'dedup' extra (numpy)")
pytest.importorskip("pyarrow", reason="Parquet fixtures need the 'data' extra")
pytest.importorskip("math_verify", reason="preparation and reference comparison need the 'verify' extra")

from selfcorr.cli import main  # noqa: E402
from selfcorr.config.registry import Registry  # noqa: E402
from selfcorr.data.store import sha256_file  # noqa: E402
from selfcorr.dedup.engine import DedupEngine, load_dedup_config, scope_datasets  # noqa: E402
from selfcorr.dedup.inventory import validate_admission  # noqa: E402
from selfcorr.dedup.readiness import readiness_overview  # noqa: E402
from selfcorr.dedup.references import MathVerifyComparator  # noqa: E402
from selfcorr.dedup.release import ReleaseValidationError, load_release, release_state  # noqa: E402
from selfcorr.errors import ConfigError  # noqa: E402
from selfcorr.roles.assignment import (AllocationRequest, LifecycleEvidence, allocate_roles,  # noqa: E402
                                       validate_role_assignment)
from selfcorr.contracts.roles import AllocationPolicyRef, partition_digest  # noqa: E402
from selfcorr.testing import pool_fixtures as pf  # noqa: E402

DISCOVERY = ["big_math_rl_verified", "deepmath_103k", "deepscaler_difficulty", "mathscaleqa_2m", "numinamath_1_5",
             "openmathreasoning", "s1_full59k"]
COMPLETE = {frozenset((pf.BANANA_A, pf.BANANA_B)): pf.leak("shared_distinctive_information_or_structure")}


@pytest.fixture(scope="module")
def pool_cfg():
    reg = Registry.load()
    return pf.pool_config_for_test(reg, admitted=DISCOVERY, excluded=["reasoning_gym"])


@pytest.fixture(scope="module")
def prepared(tmp_path_factory, pool_cfg) -> Path:
    base = tmp_path_factory.mktemp("m2pool")
    reg = Registry.load()
    discovery, protected = scope_datasets(reg, pool_cfg)
    assert "reasoning_gym" not in discovery                      # excluded sources are not even collected
    pf.write_m2_fixtures(base / "fx", discovery + protected)
    assert main(["dataset", "prepare-all", "--fixtures", str(base / "fx"), "--data-root", str(base / "data"),
                 "--json"]) == 0
    return base / "data"


@pytest.fixture
def root(prepared, tmp_path) -> Path:
    target = tmp_path / "data"
    shutil.copytree(prepared, target)
    return target


def _engine(registry, root, pool_cfg, answer_verifier, *, verifier=None, **kw):
    cfg, sha = kw.pop("cfg", None) or load_dedup_config()
    return DedupEngine(registry, root, cfg, sha, pool_cfg=pool_cfg, embedder=kw.pop("embedder", pf.TopicEmbedder()),
                       verifier=verifier if verifier is not None else pf.m2_verifier(overrides=COMPLETE),
                       reference_comparator=MathVerifyComparator(answer_verifier),
                       cache_path=root / "dedup" / "verification_cache.sqlite", log=lambda m: None, **kw)


def _run(engine):
    run = engine.open_run(resume=False)
    return run, engine.run(run)


def _by_text(bundle):
    return {m.question_text: q for q in bundle.questions for m in q.members}


def test_integrated_master_pool_release_and_role_assignment(root, registry, pool_cfg, answer_verifier):
    # 1. inventory and synthetic admission
    assert validate_admission(registry, pool_cfg, namespace="test") == []
    # 2-12. standardized sources -> retrieval -> verification -> canonical questions -> groups -> screening -> release
    run, state = _run(_engine(registry, root, pool_cfg, answer_verifier))
    m = state["metrics"]
    channels = m["candidate_pairs_by_channel"]
    assert channels.get("exact_normalized") and channels.get("semantic") and channels.get("minhash_datatrove")
    assert m["identical_text_representatives"] < m["source_records"]           # identity collapses verification work
    assert m["unique_representative_pairs"] <= m["unique_item_candidate_pairs"]
    assert m["multi_channel_pairs"] >= 1                                       # one pair identity, several channels
    bundle = load_release(Path(state["release"]["path"]))                      # complete validator on read
    man = bundle.manifest
    assert man.completeness == "complete" and man.validation_state == "validated"
    assert man.release_kind == "infrastructure_test" and release_state(bundle)["state"] == "synthetic_fixture"
    assert man.protected_screening.status == "complete" and man.unresolved_records.count == 0
    q = _by_text(bundle)
    # cross-source identity: one canonical question, two memberships, equivalent answer forms (real Math-Verify)
    marbles = q[pf.MARBLES]
    assert {x.dataset_id for x in marbles.members} == {"numinamath_1_5", "deepmath_103k"}
    assert marbles.references.agreement == "verified_agreement" and marbles.pool_status == "eligible"
    # verified paraphrase across sources merges; general procedure similarity does not
    assert q[pf.PRODUCT_A] is q[pf.PRODUCT_B] and len(q[pf.PRODUCT_A].members) == 2
    assert q[pf.LINEAR_A].leakage_group_id != q[pf.LINEAR_B].leakage_group_id
    # distinct leakage-relevant questions: separate canonical identities, one leakage group
    assert q[pf.TRIANGLE_AREA] is not q[pf.TRIANGLE_ALTITUDE]
    assert q[pf.TRIANGLE_AREA].leakage_group_id == q[pf.TRIANGLE_ALTITUDE].leakage_group_id
    # lossy normalization collision (x/X) retrieved as a candidate, verified distinct, never merged
    assert q[pf.CASE_SENSITIVE_A] is not q[pf.CASE_SENSITIVE_B]
    # protected equivalents (exact, normalized-variant, paraphrase) and a protected derivative
    sam = q[pf.SAM]
    assert sam is q[pf.SAM_VARIANT] and sam.protected_overlap and sam.pool_status == "excluded"
    assert q[pf.LEE_PARAPHRASE].protected_overlap and q[pf.LEE_PARAPHRASE].pool_status == "excluded"
    assert q[pf.LEE_DISTINCT].pool_status == "eligible"
    derived = q[pf.GARDEN_DERIVED]
    assert not derived.protected_overlap and derived.pool_status == "excluded"
    assert next(g for g in bundle.groups if g.leakage_group_id == derived.leakage_group_id).protected
    # conflicting references: every claim kept, quarantined, no first-answer selection
    primes = q[pf.PRIMES]
    assert primes.references.agreement == "unresolved_disagreement" and primes.pool_status == "quarantined"
    assert sorted(c.answer for c in primes.references.claims) == ["7", "8"]
    # no eligible question touches protected data
    assert not any(x.pool_status == "eligible" and x.protected_overlap for x in bundle.questions)

    # 13-15. research-role assignment with authoritative lifecycle evidence (separate, versioned step)
    dev = pf.partition("dev", [(q[pf.TRIANGLE_AREA].canonical_question_id, "judge_development")],
                       release_id=man.release_id)
    acc = pf.partition("acc", [(q[pf.LINEAR_A].canonical_question_id, "independent_acceptance")],
                       release_id=man.release_id)
    lc = LifecycleEvidence([dev, acc], {p.partition_id: partition_digest(p) for p in (dev, acc)})
    policy = AllocationPolicyRef(policy_id="m2-e2e", policy_version="1", method="test_fixture", seed=5)
    sizes = {"natural_final_evaluation": 6, "balanced_final_evaluation": 4, "natural_calibration": 3,
             "development_validation": 3, "training": 12, "natural_training_reservoir": 6}
    res = allocate_roles(bundle, AllocationRequest(policy=policy, requested_sizes=sizes), lifecycle=lc,
                         provenance=man.provenance.model_dump(mode="json"))
    rm = res.manifest
    assert res.report["established"] and rm.validation_state == "validated"
    tri = rm.group(q[pf.TRIANGLE_AREA].leakage_group_id)          # development exposure of one member
    assert set(tri.roles) <= {"training", "excluded"} and sorted(tri.canonical_question_ids) == sorted(
        [q[pf.TRIANGLE_AREA].canonical_question_id, q[pf.TRIANGLE_ALTITUDE].canonical_question_id])
    assert rm.group(q[pf.LINEAR_A].leakage_group_id).roles == ["excluded"]     # acceptance: never training
    assert rm.group(sam.leakage_group_id).roles == ["protected_external_evaluation"]
    assert validate_role_assignment(rm, bundle, lc)["established"]
    # 16. readiness reporting: offline success never means scientific readiness
    ov = readiness_overview(implementation_version=None, config_sha256=state["dedup_config_sha256"],
                            inventory_sha256=state["inventory_sha256"], release_id=man.release_id)
    assert not any(v["ready"] for k, v in ov["operations"].items() if v["scientific"])


def test_contaminated_or_incomplete_variants_fail_at_the_runtime_boundary(root, registry, pool_cfg, answer_verifier,
                                                                          tmp_path):
    run, state = _run(_engine(registry, root, pool_cfg, answer_verifier, verifier=pf.m2_verifier()))
    bundle = load_release(Path(state["release"]["path"]))
    q = _by_text(bundle)
    # uncertain verification: pending, release incomplete (awaiting verification), excluded from every role
    assert q[pf.BANANA_A].pool_status == "pending_review" and bundle.manifest.completeness == "incomplete"
    assert any("await verification" in b for b in bundle.manifest.blockers)
    res = allocate_roles(bundle, AllocationRequest(policy=AllocationPolicyRef(
        policy_id="x", policy_version="1", method="test_fixture", seed=1), requested_sizes={"training": 50}),
        lifecycle=LifecycleEvidence([], None), provenance=bundle.manifest.provenance.model_dump(mode="json"))
    assert res.manifest.group(q[pf.BANANA_A].leakage_group_id).roles == ["excluded"]
    # contamination: a pending question rewritten as eligible (checksums recomputed) is rejected on load
    rel = Path(state["release"]["path"])
    bad = tmp_path / "contaminated"
    shutil.copytree(rel, bad)
    rows = [json.loads(x) for x in (bad / "canonical_questions.jsonl").read_text(encoding="utf-8").splitlines()]
    for r in rows:
        if r["pool_status"] == "pending_review":
            r.update(pool_status="eligible", status_reasons=[])
    (bad / "canonical_questions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    idx = json.loads((bad / "files.json").read_text())
    idx["files"]["canonical_questions.jsonl"]["sha256"] = sha256_file(bad / "canonical_questions.jsonl")
    (bad / "files.json").write_text(json.dumps(idx), encoding="utf-8")
    with pytest.raises(ReleaseValidationError):
        load_release(bad)
    # a missing admitted source makes the release incomplete (never a falsely complete release)
    reg = Registry.load()
    narrowed = pf.pool_config_for_test(reg, admitted=DISCOVERY + ["reasoning_gym"])
    with pytest.raises(ConfigError, match="discovery datasets not prepared"):
        _engine(registry, root, narrowed, answer_verifier).open_run(resume=False)
    eng = _engine(registry, root, narrowed, answer_verifier)
    run2 = eng.open_run(resume=False, allow_missing_discovery=True)
    st2 = eng.run(run2)
    assert st2["release"]["completeness"] == "incomplete"
    assert any("admitted discovery sources missing" in b and "reasoning_gym" in b for b in st2["release"]["blockers"])


def test_interrupted_verification_resumes_without_repeating_work(root, registry, pool_cfg, answer_verifier):
    cfg, sha = load_dedup_config()
    small = cfg.model_copy(update={"relationship_verification": cfg.relationship_verification.model_copy(
        update={"batch_size": 3})})
    verifier = pf.m2_verifier(overrides=COMPLETE)
    eng = _engine(registry, root, pool_cfg, answer_verifier, verifier=verifier, cfg=(small, sha),
                  fail_verification_after=1)
    run = eng.open_run(resume=False)
    with pytest.raises(RuntimeError, match="simulated verifier failure"):
        eng.run(run)
    asked = len(verifier.calls)
    assert asked >= 1 and not (run.path / "release").exists()      # nothing released from partial verification
    resumed = _engine(registry, root, pool_cfg, answer_verifier, verifier=verifier, cfg=(small, sha))
    assert resumed.open_run(resume=True).run_id == run.run_id
    state = resumed.run(run)
    counts = state["verification"]["counts"]
    assert counts["already_verified_in_run"] >= asked                # completed batches were kept, not re-asked
    assert state["release"]["completeness"] == "complete"
    # a fresh run over the same content reuses compatible cached verdicts instead of calling the verifier
    fresh_v = pf.m2_verifier(overrides=COMPLETE)
    other_root = root.parent / "again"
    shutil.copytree(root / "prepared", other_root / "prepared")
    shutil.copy(root / "dedup" / "verification_cache.sqlite", other_root / "cache.sqlite")
    again = DedupEngine(registry, other_root, small, sha, pool_cfg=pool_cfg, embedder=pf.TopicEmbedder(),
                        verifier=fresh_v, reference_comparator=MathVerifyComparator(answer_verifier),
                        cache_path=other_root / "cache.sqlite", log=lambda m: None)
    st3 = again.run(again.open_run(resume=False))
    assert st3["verification"]["counts"]["cache_hits"] >= 1 and fresh_v.calls == []
    # a changed verifier identity never reuses those verdicts
    changed_v = pf.m2_verifier(overrides=COMPLETE, version="2")
    other = DedupEngine(registry, other_root, small, sha, pool_cfg=pool_cfg, embedder=pf.TopicEmbedder(),
                        verifier=changed_v, reference_comparator=MathVerifyComparator(answer_verifier),
                        cache_path=other_root / "cache.sqlite", log=lambda m: None)
    other.run(other.open_run(resume=True))
    assert changed_v.calls                                           # re-verified under the new identity


def test_corrupted_intermediates_and_changed_inputs_are_never_mistaken_for_completed_work(
        root, registry, pool_cfg, answer_verifier):
    eng = _engine(registry, root, pool_cfg, answer_verifier, stop_after="embed")
    run = eng.open_run(resume=False)
    eng.run(run)
    part = next((run.path / "embeddings").glob("part-*.npy"))
    part.write_bytes(part.read_bytes()[:-16] + b"\x00" * 16)       # silent corruption of a completed stage
    state = _engine(registry, root, pool_cfg, answer_verifier).run(run)
    assert state["recoveries"][0]["corrupted_embedding_parts"] == [part.name]
    assert state["stages"]["release"] == "done" and state["release"]["completeness"] == "complete"
    # a changed configuration is a different run, never a resumable continuation of this one
    cfg, sha = load_dedup_config()
    changed = cfg.model_copy(update={"semantic": cfg.semantic.model_copy(update={"top_k": 9})})
    other_sha = hashlib.sha256((sha + "top_k=9").encode()).hexdigest()
    other = _engine(registry, root, pool_cfg, answer_verifier, cfg=(changed, other_sha)).open_run(resume=True)
    assert other.run_id != run.run_id and not (other.path / "work.sqlite").exists()
    # a re-prepared source (a new preparation manifest, as a new upstream revision produces) is a different run
    manifest = next((root / "prepared" / "deepmath_103k").rglob("manifest.json"))
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["created_at"] = "2099-01-01T00:00:00+00:00"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    assert _engine(registry, root, pool_cfg, answer_verifier).open_run(resume=True).run_id != run.run_id


def test_m2_1_corrected_pipeline_through_every_public_boundary(root, registry, pool_cfg, answer_verifier, tmp_path):
    """M2.1 (§28): inventory -> standardization -> exact/normalized/identical-text candidates -> MinHash -> semantic ->
    scripted verification -> canonical questions -> groups -> references -> protected screening -> validated
    publication -> public committed loading -> outcome-blind roles -> independent role publication -> lifecycle ->
    validated master-pool access; plus the negative boundaries."""
    from selfcorr.contracts.roles import RoleAssignment, RoleAssignmentManifest, frozen_assignment_digest, role_manifest_id
    from selfcorr.dedup.engine import DedupRun
    from selfcorr.errors import SafetyGateError
    from selfcorr.roles.access import ValidatedMasterPool
    from selfcorr.roles.assignment import RoleAssignmentError, publish_role_manifest

    run, state = _run(_engine(registry, root, pool_cfg, answer_verifier))
    m = state["metrics"]
    assert m["candidate_pairs_by_channel"].get("identical_text", 0) >= 1          # identical text, incomplete context
    assert m["records_with_incomplete_task_context"] >= 2
    assert m["exact_candidate_insertion"]["max_buffer"] <= m["exact_candidate_insertion"]["batch_size"]
    rel_dir = Path(state["release"]["path"])
    bundle = load_release(rel_dir)                                               # public committed-release loading
    q = _by_text(bundle)
    fig = [x for x in bundle.questions for mem in x.members if mem.question_text == pf.FIGURE]
    assert len(fig) == 2 and fig[0] is not fig[1]                                # never an automatic identity
    assert q[pf.MARBLES].members and len(q[pf.MARBLES].members) == 2             # complete identical task: merged
    assert bundle.diagnostics["protected_internal_relationships"]["status"].startswith("verification not required")
    lc = LifecycleEvidence([dev := pf.partition("dev", [(q[pf.TRIANGLE_AREA].canonical_question_id,
                                                         "judge_development")], release_id=bundle.manifest.release_id)],
                           None)
    lc = LifecycleEvidence(lc.partitions, {dev.partition_id: partition_digest(dev)})
    policy = AllocationPolicyRef(policy_id="m21-e2e", policy_version="1", method="test_fixture", seed=9)
    res = allocate_roles(bundle, AllocationRequest(policy=policy, requested_sizes={
        "natural_final_evaluation": 4, "training": 10, "natural_training_reservoir": 4}), lifecycle=lc,
        provenance=bundle.manifest.provenance.model_dump(mode="json"))
    assert res.manifest.validation_state == "validated"
    primes = q[pf.PRIMES]
    assert primes.pool_status == "quarantined" and res.manifest.group(primes.leakage_group_id).roles == ["excluded"]
    mpath = publish_role_manifest(res, tmp_path / "roles", release=bundle, lifecycle=lc)   # independent validation
    pool = ValidatedMasterPool.open(rel_dir, mpath, lc)
    train = list(pool.iter_questions("training"))
    assert train and all(x.pool_status == "eligible" and not x.protected for x in train)
    assert primes.canonical_question_id not in {x.canonical_question_id for x in train}
    view = pool.question(train[0].canonical_question_id)
    assert view.wording_text and view.release_id == bundle.manifest.release_id
    # negative: a forged manifest training the quarantined question cannot be published or opened
    rows = [dict(a.model_dump(mode="json"), roles=["training"]) if a.leakage_group_id == primes.leakage_group_id
            else a.model_dump(mode="json") for a in res.manifest.assignments]
    parsed = [RoleAssignment.model_validate(r) for r in rows]
    data = {**res.manifest.model_dump(mode="json"), "assignments": rows, "validation_state": "draft",
            "frozen_assignments_sha256": frozen_assignment_digest(parsed)}
    data["manifest_id"] = role_manifest_id(res.manifest.dedup_release_id, 1, res.manifest.policy, parsed,
                                           lifecycle_evidence=res.manifest.lifecycle_evidence, validation_state="draft")
    with pytest.raises(RoleAssignmentError, match="ineligible members"):
        publish_role_manifest(RoleAssignmentManifest.model_validate(data), tmp_path / "forged", release=bundle,
                              lifecycle=lc)
    # negative: a staged copy of the release is not loadable as a committed release
    staged = tmp_path / f"{bundle.manifest.release_id}.partial"
    shutil.copytree(rel_dir, staged)
    with pytest.raises(ReleaseValidationError, match="staging"):
        load_release(staged)
    # negative: changed prepared input cannot resume the old run; unauthorized scientific execution calls no backend
    manifest = next((root / "prepared" / "s1_full59k").rglob("manifest.json"))
    state_path = run.path / "run.json"
    st = json.loads(state_path.read_text())
    st["stages"].pop("release")
    state_path.write_text(json.dumps(st), encoding="utf-8")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["created_at"] = "2099-01-01T00:00:00+00:00"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SafetyGateError, match="prepared manifest changed"):
        _engine(registry, root, pool_cfg, answer_verifier).run(run)
    st.update(namespace="scientific", synthetic=False)
    state_path.write_text(json.dumps(st), encoding="utf-8")
    spy = pf.m2_verifier(overrides=COMPLETE)
    with pytest.raises(SafetyGateError, match="refused"):
        _engine(registry, root, pool_cfg, answer_verifier, verifier=spy).run(DedupRun(run.path))
    assert spy.calls == []
