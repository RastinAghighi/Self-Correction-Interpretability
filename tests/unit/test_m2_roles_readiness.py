"""M2 research-role assignment, operation-specific readiness, inventory/admission and legacy retirement.

Role assignment runs over a release built from explicit synthetic evidence and is checked at the actual runtime
boundary (:func:`selfcorr.roles.assignment.validate_role_assignment`, ``load_role_manifest`` and the CLI), not only
through the standalone contract validators. Every configuration value used here is test-only.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from importlib.util import find_spec

import pytest

from selfcorr.cli import main
from selfcorr.config.target_schema import load_target_configs, require_executable
from selfcorr.contracts.operation_readiness import (OPERATION_GATES, GateEvidence, content_identifier,
                                                    prerequisite_closure)
from selfcorr.contracts.pool import RetrievalEvidence, SourceInventoryEntry, VerificationEvidence
from selfcorr.contracts.roles import (AllocationPolicyRef, DerivedEvaluationPopulation, RoleAssignmentManifest,
                                      check_derived_population, derived_population_id, frozen_assignment_digest,
                                      role_manifest_id)
from selfcorr.dedup.inventory import build_inventory, inventory_report, validate_admission
from selfcorr.dedup.master_pool import PairEvidence, build_master_pool
from selfcorr.dedup.readiness import readiness_overview, require_dedup_operation
from selfcorr.dedup.release import assemble_release, load_release, publish_release
from selfcorr.errors import ConfigError, SafetyGateError
from selfcorr.roles.assignment import (AllocationRequest, LifecycleEvidence, RoleAssignmentError, allocate_roles,
                                       load_role_manifest, publish_role_manifest, validate_role_assignment,
                                       write_lifecycle_index)
from selfcorr.testing import target_builders as tb
from selfcorr.testing.builders import SYNTHETIC_REVISION, provenance, scientific_provenance

if find_spec("numpy"):  # reached through the dedup engine: tests that use these ask for needs_numpy
    from selfcorr.testing.pool_fixtures import (UNCERTAIN, item, leak, partition, pool_config_for_test,
                                                roles_config_for_test)

PROV = provenance()
VER = VerificationEvidence(method="equivalence_judge", verifier_id="scripted", config_sha256="c" * 64)
SEM = RetrievalEvidence(method="semantic_embedding", score=0.9, config_id="fixture")
POLICY = AllocationPolicyRef(policy_id="m2-test", policy_version="1", method="test_fixture", seed=11)


def _pair(a, b, verdict):
    x, y = sorted((a.record_id, b.record_id))
    return PairEvidence(x, y, [SEM], verdict=verdict, verification=VER)


def _bundle(*, pending=False):
    singles = [item("disc", f"s{i}", f"Singleton problem number {i}?", answer=str(i)) for i in range(10)]
    l1, l2 = item("disc", "l1", "Leak family, part one?", answer="1"), item("disc", "l2", "Leak family, part two?",
                                                                             answer="2")
    p = item("prot", "p", "Protected benchmark item?", answer="3", protected=True)
    d = item("disc", "d", "Derivative of the protected item?", answer="4")
    items = [*singles, l1, l2, p, d]
    pairs = [_pair(l1, l2, leak()), _pair(p, d, leak("shared_problem_specific_derivation"))]
    if pending:
        u1, u2 = item("disc", "u1", "Uncertain pair, first?", answer="5"), item("disc", "u2", "Uncertain pair, 2?",
                                                                                 answer="6")
        items += [u1, u2]
        pairs.append(_pair(u1, u2, UNCERTAIN))
    pool = build_master_pool(items, pairs, provenance=PROV)
    inv = [SourceInventoryEntry(dataset_id=ds, dataset_revision=SYNTHETIC_REVISION, dataset_role="fixture",
                                protected=prot, included=True, prepared_manifest_sha256="d" * 64)
           for ds, prot in (("disc", False), ("prot", True))]
    bundle = assemble_release(pool, inventory=inv, engine_id="test", dedup_config_sha256="e" * 64, provenance=PROV,
                              release_kind="infrastructure_test", blockers=[], protected_screening_status="complete",
                              protected_datasets=["prot"])
    named = {m.question_text: q for q in bundle.questions for m in q.members}
    return bundle, named


def _lifecycle(parts=None, *, bundle=None):
    """Authoritative lifecycle evidence with its index. Default: one partition recording a single excluded item - a
    bound, authoritative statement that no lifecycle exposure exists (an empty binding never establishes
    compatibility, D-161)."""
    if parts is None:
        q = (bundle or _bundle()[0]).questions[0].canonical_question_id
        parts = [partition("lc-none", [(q, "excluded")])]
    parts = list(parts)
    return LifecycleEvidence(parts, {p.partition_id: __import__("selfcorr.contracts.roles", fromlist=["x"])
                                     .partition_digest(p) for p in parts})


def _request(**sizes):
    return AllocationRequest(policy=POLICY, requested_sizes=sizes)


SIZES = dict(natural_final_evaluation=2, balanced_final_evaluation=2, natural_calibration=1, development_validation=1,
             training=6, natural_training_reservoir=3)


# -- allocation -----------------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("needs_numpy")
def test_outcome_blind_deterministic_group_level_allocation():
    bundle, named = _bundle()
    r1 = allocate_roles(bundle, _request(**SIZES), lifecycle=_lifecycle(), provenance=PROV)
    r2 = allocate_roles(bundle, _request(**SIZES), lifecycle=_lifecycle(), provenance=PROV)
    assert r1.manifest == r2.manifest and r1.manifest.validation_state == "validated"
    m = r1.manifest
    assert all(a.selection_basis == "outcome_blind" for a in m.assignments)
    # the leakage group is the isolation unit: both members share one assignment (never split)
    leak_group = named["Leak family, part one?"].leakage_group_id
    assert sorted(m.group(leak_group).canonical_question_ids) == sorted(
        [named["Leak family, part one?"].canonical_question_id, named["Leak family, part two?"].canonical_question_id])
    # protected group (protected item + its derivative): only protected external evaluation
    pg = m.group(named["Protected benchmark item?"].leakage_group_id)
    assert pg.protected and pg.roles == ["protected_external_evaluation"] and pg is m.group(
        named["Derivative of the protected item?"].leakage_group_id)
    rep = r1.report
    assert rep["groups_never_split"] and rep["selection_basis"] == "outcome_blind"
    assert rep["requested"]["natural_final_evaluation"] == 2
    # a different seed is a different (still valid) outcome-blind allocation, recorded in the policy
    other = allocate_roles(bundle, AllocationRequest(policy=POLICY.model_copy(update={"seed": 12}),
                                                     requested_sizes=SIZES), lifecycle=_lifecycle(), provenance=PROV)
    assert other.manifest.policy.seed == 12 and other.manifest.manifest_id != m.manifest_id


@pytest.mark.usefixtures("needs_numpy")
def test_infeasible_sizes_are_reported_never_met_by_splitting():
    bundle, named = _bundle()
    # 3 training questions requested: the 2-question leakage group fits only if capacity remains; nothing is split
    res = allocate_roles(bundle, _request(training=3), lifecycle=_lifecycle(), provenance=PROV)
    dev = res.report["deviations"]["training"]
    assert dev["requested"] == 3 and dev["achieved"] <= 3 and dev["shortfall"] == 3 - dev["achieved"]
    assert res.report["unassigned_groups"]                                      # reported, assigned 'excluded'
    for a in res.manifest.assignments:
        assert len(a.canonical_question_ids) == len(
            next(g for g in bundle.groups if g.leakage_group_id == a.leakage_group_id).members)


@pytest.mark.usefixtures("needs_numpy")
def test_training_and_natural_reservoir_overlap_or_stay_separate():
    bundle, _ = _bundle()
    overlap = allocate_roles(bundle, _request(training=6, natural_training_reservoir=3), lifecycle=_lifecycle(),
                             provenance=PROV)
    both = [a for a in overlap.manifest.assignments if set(a.roles) == {"training", "natural_training_reservoir"}]
    assert both and overlap.report["achieved"]["natural_training_reservoir"] == 3     # shared groups, one generation
    separate = allocate_roles(bundle, AllocationRequest(policy=POLICY, requested_sizes={
        "training": 4, "natural_training_reservoir": 3}, reservoir_from_training=False), lifecycle=_lifecycle(),
        provenance=PROV)
    assert not any(len(a.roles) > 1 for a in separate.manifest.assignments)
    assert separate.report["achieved"]["natural_training_reservoir"] == 3


@pytest.mark.usefixtures("needs_numpy")
def test_pending_groups_are_excluded_from_every_research_role():
    bundle, named = _bundle(pending=True)
    res = allocate_roles(bundle, _request(training=20), lifecycle=_lifecycle(), provenance=PROV)
    g = res.manifest.group(named["Uncertain pair, first?"].leakage_group_id)
    assert g.roles == ["excluded"] and g.leakage_group_id in res.report["pending_review_groups_excluded"]


# -- frozen evaluation -----------------------------------------------------------------------------------------------


def _rebuild(manifest, assignments, *, version, previous):
    from selfcorr.contracts.roles import RoleAssignment

    parsed = [RoleAssignment.model_validate(a) for a in assignments]
    data = {**manifest.model_dump(mode="json"), "assignments": assignments, "version": version,
            "previous_manifest_id": previous, "validation_state": "draft",
            "frozen_assignments_sha256": frozen_assignment_digest(parsed)}
    data["manifest_id"] = role_manifest_id(manifest.dedup_release_id, version, manifest.policy, parsed,
                                           previous_manifest_id=previous, lifecycle_evidence=manifest.lifecycle_evidence,
                                           validation_state="draft")
    return RoleAssignmentManifest.model_validate(data)


@pytest.mark.usefixtures("needs_numpy")
def test_frozen_final_evaluation_survives_later_versions():
    bundle, _ = _bundle()
    v1 = allocate_roles(bundle, _request(**SIZES), lifecycle=_lifecycle(), provenance=PROV).manifest
    v2 = allocate_roles(bundle, _request(training=10), lifecycle=_lifecycle(), provenance=PROV, previous=v1).manifest
    assert v2.version == 2 and v2.previous_manifest_id == v1.manifest_id
    for a in v1.assignments:
        if a.frozen:
            assert v2.group(a.leakage_group_id).model_dump() == a.model_dump()      # unchanged, original version
    assert not any(v2.group(a.leakage_group_id).frozen for a in v1.assignments if not a.frozen)
    # an attempted reassignment of a frozen evaluation group into training (e.g. to improve class balance) is
    # rejected at the runtime boundary
    frozen = next(a for a in v1.assignments if a.frozen and not a.protected)
    moved = [dict(a.model_dump(mode="json"), roles=["training"], assigned_in_version=2)
             if a.leakage_group_id == frozen.leakage_group_id else a.model_dump(mode="json") for a in v1.assignments]
    attempt = _rebuild(v1, moved, version=2, previous=v1.manifest_id)
    with pytest.raises(RoleAssignmentError, match="frozen evaluation assignment"):
        validate_role_assignment(attempt, bundle, _lifecycle(), previous=v1)


# -- lifecycle compatibility (D-161) -------------------------------------------------------------------------------


@pytest.mark.usefixtures("needs_numpy")
def test_lifecycle_restrictions_apply_to_whole_leakage_groups():
    bundle, named = _bundle()
    l1 = named["Leak family, part one?"]
    s0, s1 = named["Singleton problem number 0?"], named["Singleton problem number 1?"]
    dev = partition("dev-1", [(l1.canonical_question_id, "judge_development"),
                              (s0.canonical_question_id, "calibration")])
    acc = partition("acc-1", [(s1.canonical_question_id, "independent_acceptance")])
    lc = _lifecycle([dev, acc])
    res = allocate_roles(bundle, _request(natural_final_evaluation=20, balanced_final_evaluation=20, training=20),
                         lifecycle=lc, provenance=PROV)
    m = res.manifest
    # development exposure (and its leakage-related sibling l2) never enters independent final evaluation ...
    leak_roles = set(m.group(l1.leakage_group_id).roles)
    assert not leak_roles & {"natural_final_evaluation", "balanced_final_evaluation", "independent_confirmation"}
    assert leak_roles <= {"training", "excluded"} and "judge_development" in m.group(l1.leakage_group_id).lifecycle_roles
    # ... independent acceptance never enters classifier or SAE training (undecided elsewhere -> excluded)
    assert m.group(s1.leakage_group_id).roles == ["excluded"]
    assert res.report["established"] and m.validation_state == "validated"
    # a manually built manifest that puts the development group into final evaluation is rejected
    bad = [dict(a.model_dump(mode="json"), roles=["natural_final_evaluation"], lifecycle_roles=[])
           if a.leakage_group_id == l1.leakage_group_id else a.model_dump(mode="json") for a in m.assignments]
    attempt = _rebuild(m.model_copy(update={"lifecycle_evidence": m.lifecycle_evidence}), bad, version=1,
                       previous=None)
    with pytest.raises(RoleAssignmentError, match="incompatible|differ"):
        validate_role_assignment(attempt, bundle, lc)


@pytest.mark.usefixtures("needs_numpy")
def test_missing_or_omitted_lifecycle_evidence_never_establishes_compatibility():
    bundle, named = _bundle()
    s0 = named["Singleton problem number 0?"]
    dev = partition("dev-1", [(s0.canonical_question_id, "judge_development")])
    acc = partition("acc-1", [(named["Singleton problem number 1?"].canonical_question_id, "independent_acceptance")])
    # no index at all: allocation is possible but compatibility stays unestablished (draft manifest)
    no_index = allocate_roles(bundle, _request(training=5), lifecycle=LifecycleEvidence([dev], None), provenance=PROV)
    assert not no_index.report["established"] and no_index.manifest.validation_state == "draft"
    assert any("no authoritative lifecycle partition index" in p for p in no_index.report["evidence_problems"])
    # the index names a partition the caller left out: the inconvenient partition cannot be omitted silently
    index = {p.partition_id: __import__("selfcorr.contracts.roles", fromlist=["x"]).partition_digest(p)
             for p in (dev, acc)}
    omitted = allocate_roles(bundle, _request(training=5), lifecycle=LifecycleEvidence([dev], index), provenance=PROV)
    assert not omitted.report["established"]
    assert any("required lifecycle partition acc-1 was not supplied" in p for p in omitted.report["evidence_problems"])
    # a later version cannot drop previously recorded exposure
    v1 = allocate_roles(bundle, _request(training=5), lifecycle=_lifecycle([dev]), provenance=PROV).manifest
    assert "judge_development" in v1.group(s0.leakage_group_id).lifecycle_roles
    with pytest.raises(RoleAssignmentError, match="cannot be removed|omitted"):
        allocate_roles(bundle, _request(training=5), lifecycle=_lifecycle([]), provenance=PROV, previous=v1)


@pytest.mark.usefixtures("needs_numpy")
def test_undecided_lifecycle_combinations_stay_blocked():
    bundle, named = _bundle()
    s0 = named["Singleton problem number 0?"]
    lc = _lifecycle([partition("dev-1", [(s0.canonical_question_id, "prompt_development")])])
    res = allocate_roles(bundle, _request(development_validation=20, natural_calibration=20), lifecycle=lc,
                         provenance=PROV)
    assert res.manifest.group(s0.leakage_group_id).roles == ["excluded"]          # never assigned an undecided pair
    assert s0.leakage_group_id in res.report["lifecycle_limited_groups"]
    bad = [dict(a.model_dump(mode="json"), roles=["development_validation"])
           if a.leakage_group_id == s0.leakage_group_id else a.model_dump(mode="json")
           for a in res.manifest.assignments]
    report = validate_role_assignment(_rebuild(res.manifest, bad, version=1, previous=None), bundle, lc)
    assert not report["established"] and any("no recorded decision" in b for b in report["lifecycle"]["blockers"])


# -- evaluation designs (D-162) ---------------------------------------------------------------------------------------


@pytest.mark.usefixtures("needs_numpy")
def test_independent_and_nested_evaluation_designs_remain_representable():
    bundle, _ = _bundle()
    m = allocate_roles(bundle, _request(natural_final_evaluation=3, balanced_final_evaluation=3),
                       lifecycle=_lifecycle(), provenance=PROV).manifest
    nat = [a for a in m.assignments if "natural_final_evaluation" in a.roles]
    bal = [a for a in m.assignments if "balanced_final_evaluation" in a.roles]
    assert nat and bal and not {a.leakage_group_id for a in nat} & {a.leakage_group_id for a in bal}   # independent
    # nested design: only the predefined-policy contract exists (subset selection is Stage 7, not implemented)
    pol = {"policy_id": "nested-test", "policy_version": "1", "selection_inputs": ["annotation_class_labels",
           "random_seed"], "label_source": "rubric-v1", "seed": 3, "frozen_at": datetime(2026, 12, 5, tzinfo=timezone.utc)}
    from selfcorr.contracts.roles import DerivedSelectionPolicy

    policy = DerivedSelectionPolicy.model_validate(pol)
    pop = DerivedEvaluationPopulation.model_validate({
        "population_id": derived_population_id(m.manifest_id, m.version, m.dedup_release_id, policy),
        "parent_manifest_id": m.manifest_id, "parent_manifest_version": m.version,
        "dedup_release_id": m.dedup_release_id, "selection_policy": pol, "stage": "policy_frozen",
        "provenance": PROV})
    check_derived_population(pop, m)
    assert pop.independent_of_parent is False


# -- runtime boundary and CLI ------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("needs_numpy")
def test_runtime_boundary_rejects_invalid_manifests(tmp_path):
    bundle, named = _bundle()
    res = allocate_roles(bundle, _request(training=6), lifecycle=_lifecycle(), provenance=PROV)
    path = publish_release(bundle, tmp_path / "rel")
    mpath = publish_role_manifest(res, tmp_path / "roles", release=bundle, lifecycle=_lifecycle())
    manifest, report = load_role_manifest(mpath, path, _lifecycle())
    assert manifest == res.manifest and report["established"]
    # a manifest referencing another release
    other, _ = _bundle(pending=True)
    with pytest.raises(RoleAssignmentError, match="references release"):
        validate_role_assignment(res.manifest, other, _lifecycle())
    # a protected group presented as unprotected training data
    pg = named["Protected benchmark item?"].leakage_group_id
    forged = [dict(a.model_dump(mode="json"), protected=False, roles=["training"])
              if a.leakage_group_id == pg else a.model_dump(mode="json") for a in res.manifest.assignments]
    with pytest.raises(RoleAssignmentError, match="protection differs"):
        validate_role_assignment(_rebuild(res.manifest, forged, version=1, previous=None), bundle, _lifecycle())
    # a group left out of the manifest
    partial = [a.model_dump(mode="json") for a in res.manifest.assignments if a.leakage_group_id != pg]
    with pytest.raises(RoleAssignmentError, match="unassigned groups"):
        validate_role_assignment(_rebuild(res.manifest, partial, version=1, previous=None), bundle, _lifecycle())


@pytest.mark.usefixtures("needs_numpy")
def test_assign_roles_cli_refuses_drafts_and_scientific_releases(tmp_path, registry, capsys):
    bundle, _ = _bundle()
    rel = publish_release(bundle, tmp_path / "rel")
    out = tmp_path / "roles"
    assert main(["dedup", "assign-roles", "--release", str(rel), "--out", str(out)]) == 2      # draft roles config
    cfg = roles_config_for_test(registry, {"training": 4, "natural_final_evaluation": 2})
    cfg_path = tmp_path / "roles.yaml"
    import yaml

    cfg_path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")), encoding="utf-8")
    lc_dir = tmp_path / "lifecycle"
    lc_dir.mkdir()
    part = partition("lc-none", [(bundle.questions[0].canonical_question_id, "excluded")])
    (lc_dir / "lc-none.json").write_text(json.dumps(part.to_dict()), encoding="utf-8")
    write_lifecycle_index([part], tmp_path / "lifecycle_index.json")
    capsys.readouterr()
    assert main(["dedup", "assign-roles", "--release", str(rel), "--roles-config", str(cfg_path), "--out", str(out),
                 "--lifecycle-dir", str(lc_dir), "--lifecycle-index", str(tmp_path / "lifecycle_index.json"),
                 "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["validation_state"] == "validated" and result["achieved"]["training"] <= 4
    # without lifecycle evidence the manifest stays a draft (compatibility unestablished)
    capsys.readouterr()
    assert main(["dedup", "assign-roles", "--release", str(rel), "--roles-config", str(cfg_path), "--out", str(out),
                 "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["validation_state"] == "draft"
    with pytest.raises(ConfigError, match="test configuration"):
        require_executable(cfg, namespace="scientific")


# -- readiness (M2.8) -------------------------------------------------------------------------------------------------

BIND = dict(config_sha256="1" * 64, inventory_sha256="2" * 64, verifier_config_sha256="3" * 64)
IMPL = "a" * 40


def _ev(op, req, kind, *, sci=True, bound=None, impl=IMPL, **over):
    return tb.readiness_evidence(op, req, kind, sci=sci, bound=bound if bound is not None else BIND,
                                 implementation_version=impl, **over)


def _auth(op, *, bound=None, scope="bounded-1", impl=IMPL):
    return tb.readiness_authorization(op, bound=bound if bound is not None else BIND, scope=scope,
                                      implementation_version=impl)


def _offline():
    return [_ev("offline_infrastructure_tests", "contracts_implemented", "implementation", sci=False, bound={}),
            _ev("offline_infrastructure_tests", "offline_suite", "offline_regression", sci=False, bound={})]


def test_bounded_validation_permission_is_separate_from_its_results():
    from selfcorr.dedup.readiness import evaluate_dedup_operation

    # M8.1 (D-348): the records' supporting reports exist and are intact (see test_m81_evidence_integrity.py)
    evaluate_dedup_operation = tb.with_intact_reports(evaluate_dedup_operation)
    ev = [*_offline(), _ev("bounded_dedup_validation", "master_pool_engine", "implementation", sci=False)]
    kw = dict(**BIND, implementation_version=IMPL, scope="bounded-1")
    # the gate structure is intact: ready without its own results; a matching structural record is recognized, but
    # M8 (D-338) no longer treats it as authorization
    assert not evaluate_dedup_operation("bounded_dedup_validation", evidence=ev, **kw).authorized_for_execution
    report = evaluate_dedup_operation("bounded_dedup_validation", evidence=ev,
                                      authorizations=[_auth("bounded_dedup_validation")], **kw)
    assert report.ready and report.authorization_record_matches and not report.authorized_for_execution
    # its own success is never a prerequisite (no circularity): the gate has no empirical requirement at all
    assert {r.kind for r in OPERATION_GATES["bounded_dedup_validation"].requirements} == {"implementation",
                                                                                         "authorization"}
    # M2.1 (C3): execution is nevertheless refused - a structurally valid authorization record is not trusted owner
    # consent and no real-data validation is authorized
    with pytest.raises(SafetyGateError, match="not executed in M2"):
        require_dedup_operation("bounded_dedup_validation", evidence=ev,
                                authorizations=[_auth("bounded_dedup_validation")], **kw)


@pytest.mark.parametrize("field, value, match", [
    ("inventory_sha256", "9" * 64, "inventory_sha256"),
    ("verifier_config_sha256", "9" * 64, "verifier_config_sha256"),
    ("config_sha256", "9" * 64, "config_sha256"),
    ("inventory_sha256", None, "required operation bindings unset"),
])
def test_bounded_validation_evidence_and_authorization_must_match_every_binding(field, value, match):
    ev = [*_offline(), _ev("bounded_dedup_validation", "master_pool_engine", "implementation", sci=False)]
    kw = {**BIND, field: value}
    with pytest.raises(SafetyGateError, match=match):
        require_dedup_operation("bounded_dedup_validation", evidence=ev, authorizations=[_auth(
            "bounded_dedup_validation")], implementation_version=IMPL, scope="bounded-1", **kw)


def test_mismatched_implementation_version_is_rejected():
    ev = [*_offline(), _ev("bounded_dedup_validation", "master_pool_engine", "implementation", sci=False,
                           impl="b" * 40)]
    with pytest.raises(SafetyGateError, match="implementation"):
        require_dedup_operation("bounded_dedup_validation", evidence=ev, authorizations=[_auth(
            "bounded_dedup_validation")], implementation_version=IMPL, scope="bounded-1", **BIND)


def test_production_dedup_publication_and_role_assignment_are_refused_in_m2():
    thresholds = {"near_duplicate_threshold": 0.8, "semantic_threshold": 0.9}
    full = [*_offline()] + [
        _ev("global_dedup_execution", r.requirement_id, r.kind, sci=r.kind not in ("implementation",),
            thresholds_applied={k: thresholds[k] for k in r.threshold_keys})
        for r in OPERATION_GATES["global_dedup_execution"].requirements if r.kind != "authorization"]
    with pytest.raises(SafetyGateError, match="not executed in M2"):
        require_dedup_operation("global_dedup_execution", evidence=full, authorizations=[_auth(
            "global_dedup_execution", scope="prod")], implementation_version=IMPL, scope="prod", thresholds=thresholds,
            **BIND)
    for op in ("global_dedup_release", "research_role_assignment"):
        with pytest.raises(SafetyGateError, match="not executed in M2"):
            require_dedup_operation(op, config_sha256="1" * 64, release_id="drel_" + "0" * 24,
                                    implementation_version=IMPL, scope="x")


def test_unset_thresholds_and_test_evidence_never_establish_scientific_readiness():
    ev = [*_offline(), _ev("global_dedup_execution", "dedup_thresholds", "methodological_approval", sci=False,
                           thresholds_applied={"near_duplicate_threshold": 0.8, "semantic_threshold": 0.9})]
    ov = readiness_overview(implementation_version=IMPL, config_sha256=BIND["config_sha256"],
                            inventory_sha256=BIND["inventory_sha256"], verifier_config_sha256=BIND["verifier_config_sha256"],
                            thresholds={"near_duplicate_threshold": None, "semantic_threshold": None}, evidence=ev)
    execution = ov["operations"]["global_dedup_execution"]
    assert not execution["ready"] and any("thresholds unset" in b for b in execution["blockers"])
    assert any("test-namespace or synthetic evidence" in b for b in execution["blockers"])
    assert not ov["operations"]["synthetic_fixture_dedup"]["scientific"]
    assert not any(v["authorized_for_execution"] for v in ov["operations"].values())


def test_dedup_gates_have_no_circular_or_unrelated_prerequisites():
    capture = {"bounded_pretrained_validation", "original_activation_capture", "execution_configuration_validation",
               "pilot_2k", "steering_evaluation", "sae_training"}
    for op in ("dataset_inventory_inspection", "synthetic_fixture_dedup", "bounded_dedup_validation",
               "global_dedup_execution", "global_dedup_release", "research_role_assignment"):
        closure = prerequisite_closure(op)
        assert op not in closure and not closure & capture, op
        assert not {"model_id", "model_revision", "tokenizer_revision"} & set(OPERATION_GATES[op].required_bindings)
    # execution binds what exists before it runs; only publication binds the release it produced
    assert "release_id" not in OPERATION_GATES["global_dedup_execution"].required_bindings
    assert "release_id" in OPERATION_GATES["global_dedup_release"].required_bindings
    assert "global_dedup_execution" in prerequisite_closure("global_dedup_release")


@pytest.mark.usefixtures("needs_numpy")
def test_readiness_cli_reports_every_dedup_operation(capsys):
    assert main(["dedup", "readiness", "--json"]) == 0
    ops = json.loads(capsys.readouterr().out)["operations"]
    assert set(ops) == {"dataset_inventory_inspection", "synthetic_fixture_dedup", "bounded_dedup_validation",
                        "global_dedup_execution", "global_dedup_release", "research_role_assignment"}
    assert not any(v["authorized_for_execution"] for v in ops.values())


# -- inventory and admission (M2.1) -----------------------------------------------------------------------------------


def test_inventory_covers_candidates_protected_and_annotation_resources(registry, capsys):
    rep = inventory_report(registry)
    entries = {e["resource_id"]: e for e in rep["entries"]}
    assert set(registry.datasets) <= set(entries)
    assert {"prm800k", "processbench", "reasoningflow", "spare", "genprm", "thinkprm"} <= set(entries)
    assert rep["admitted_discovery_sources"] == [] and rep["pool_config_status"] == "draft"
    assert all(entries[d]["admission_state"] == "protected_evaluation" for d in registry.protected_evaluation_datasets)
    assert entries["openmathreasoning"]["admission_state"] == "candidate"
    # registered with an implemented adapter, still not admitted
    assert entries["deepmath_103k"]["adapter_status"] == "implemented" and entries["deepmath_103k"][
        "admission_state"] == "candidate"
    # procedural: a configuration is not a collected question set
    rg = entries["reasoning_gym"]
    assert rg["procedural_status"] == "no_research_generators_selected" and rg["historical_row_count"] is None
    assert any("D-045" in x for x in rg["missing_information"])
    # annotation corpora: label counts are never unique discovery questions
    assert entries["prm800k"]["count_verification_status"] == "not_counted_annotation_records"
    assert entries["prm800k"]["declared_protected_overlap"]["phase2_test"] == ["math500"]
    assert "distinct underlying question count" in entries["prm800k"]["missing_information"]
    assert entries["math500"]["license_status"] == "unverified"
    assert all(e["required_future_verification"] for e in rep["entries"] if e["kind"] == "registered_dataset")
    assert "no upstream" in rep["evidence_note"]
    assert main(["dedup", "inventory", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["inventory_sha256"] == rep["inventory_sha256"]


@pytest.mark.usefixtures("needs_numpy")
def test_admission_is_explicit_and_validated(registry):
    from selfcorr.config.target_schema import MasterPoolConfig

    draft = load_target_configs(registry.config_dir)["master_pool"].model_dump(mode="json")
    bad = dict(draft, sources=[*draft["sources"], {"dataset_id": "deepmath_103k_x", "admission": "candidate"}])
    with pytest.raises(ConfigError, match="unknown resource"):
        build_inventory(registry, MasterPoolConfig.model_validate(bad))
    with pytest.raises(ValueError, match="approved configuration"):     # drafts never admit
        MasterPoolConfig.model_validate(dict(draft, sources=[{"dataset_id": "deepmath_103k", "admission": "admitted"}]))
    approved = dict(draft, config_status="approved", sources=[
        {"dataset_id": "reasoning_gym", "admission": "admitted"}, {"dataset_id": "prm800k", "admission": "admitted"}])
    problems = validate_admission(registry, MasterPoolConfig.model_validate(approved), namespace="scientific")
    assert any("reasoning_gym: procedural source without selected research generators" in p for p in problems)
    assert any("prm800k: only registered datasets can be admitted" in p for p in problems)
    synthetic = pool_config_for_test(registry, admitted=["deepmath_103k"])
    assert validate_admission(registry, synthetic, namespace="test") == []
    assert any("confined to the test namespace" in p for p in validate_admission(registry, synthetic,
                                                                                 namespace="scientific"))
    with pytest.raises(ConfigError, match="draft"):
        require_executable(load_target_configs(registry.config_dir)["master_pool"], namespace="test")


# -- legacy retirement ------------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("needs_numpy")
def test_legacy_outputs_never_satisfy_revised_requirements(tmp_path, registry):
    from selfcorr.testing.pool_fixtures import historical_cleaned_run

    hist = historical_cleaned_run(tmp_path, registry, release="final")
    with pytest.raises(SafetyGateError, match="not a master-pool release"):
        load_release(hist / "cleaned" / "deepmath_103k")
    # a legacy-track authorization and evidence never make a dedup operation ready
    from selfcorr.contracts.operation_readiness import evaluate_operation

    legacy = tb.readiness_evidence("global_dedup_release", "master_pool_engine", "implementation", sci=False,
                                   track="legacy_slot_architecture", bound={"config_sha256": "1" * 64,
                                                                            "release_id": "drel_" + "0" * 24})
    ctx = tb.readiness_context("global_dedup_release", track="legacy_slot_architecture",
                               bound={"config_sha256": "1" * 64, "release_id": "drel_" + "0" * 24})
    rep = evaluate_operation(ctx, [legacy], [], {})
    assert not rep.ready and any("legacy slot architecture" in b for b in rep.blockers)


@pytest.mark.usefixtures("needs_numpy")
def test_released_questions_carry_no_ownership_or_split():
    bundle, _ = _bundle()
    dumped = json.dumps([q.model_dump(mode="json") for q in bundle.questions])
    for legacy in ("owner_experiment", "allocation_priority", '"split"', "duplicate_group_id", "generation_clearance"):
        assert legacy not in dumped
