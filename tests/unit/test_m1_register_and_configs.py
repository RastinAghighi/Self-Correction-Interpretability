"""M1 decision-register integrity and the inactive target-architecture configuration schemas (D-132..D-160)."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest
import yaml

from selfcorr.config.registry import Registry
from selfcorr.config.target_schema import (CollectionTargetsConfig, MasterPoolConfig, ResearchRolesConfig,
                                           check_planning_against_model, load_target_configs, missing_required,
                                           require_executable)
from selfcorr.contracts.operation_readiness import OPERATION_GATES
from selfcorr.contracts.pool import LEAKAGE_RELEVANCE_DEFINITION
from selfcorr.errors import ConfigError

REGISTER = Path(__file__).resolve().parents[2] / "docs" / "RESEARCH_DECISIONS.md"
ID_RE = re.compile(r"D-\d{3}")


def _rows() -> dict[str, list[str]]:
    rows: dict[str, list[str]] = {}
    for line in REGISTER.read_text(encoding="utf-8").splitlines():
        if line.startswith("| D-"):
            cells = line[2:-2].split(" | ")
            assert cells[0] not in rows, f"duplicate decision id {cells[0]}"
            rows[cells[0]] = cells
    return rows


def _superseded(rows) -> dict[str, list[str]]:
    out = {}
    for did, cells in rows.items():
        m = re.match(r"\*\*(SUPERSEDED|PARTIALLY_SUPERSEDED)\*\* by ([D0-9, -]+) \(historical status: (.+)\)$", cells[2])
        if m:
            out[did] = [m.group(1), ID_RE.findall(m.group(2)), m.group(3)]
        else:
            assert "SUPERSEDED" not in cells[2], f"{did}: malformed superseded status {cells[2]!r}"
    return out


def test_decision_ids_are_unique_and_stable():
    rows = _rows()
    assert "D-042" not in rows                      # the historical gap is not repurposed
    assert {f"D-{i:03d}" for i in range(132, 161)} <= set(rows)
    assert len(rows) == len(set(rows))


def test_superseded_decisions_resolve_to_active_replacements_and_keep_history():
    rows = _rows()
    sup = _superseded(rows)
    assert {"D-001", "D-004", "D-005", "D-047", "D-066", "D-067", "D-083", "D-091"} <= {
        d for d, v in sup.items() if v[0] == "SUPERSEDED"}
    assert {"D-006", "D-043", "D-050", "D-068", "D-074", "D-093"} <= {
        d for d, v in sup.items() if v[0] == "PARTIALLY_SUPERSEDED"}
    for did, (kind, refs, historical) in sup.items():
        assert refs and did not in refs, did
        for r in refs:
            assert r in rows, f"{did} -> dangling {r}"
            assert r not in sup, f"{did} -> {r} is itself superseded (chains/cycles are not allowed)"
        # the historical status is preserved verbatim (never rewritten as current approval)
        assert re.match(r"\**(OPEN|LOCKED|PROVISIONAL|SELECTED)", historical), (did, historical)
        if kind == "PARTIALLY_SUPERSEDED":
            assert "Remains in force:" in rows[did][3], did
    assert sup["D-001"][2] == "**OPEN**"            # D-001 was OPEN, never LOCKED


def test_every_batch_and_clarification_is_traceable_to_active_entries():
    text = REGISTER.read_text(encoding="utf-8")
    rows, sup = _rows(), _superseded(_rows())
    section = text.split("### Traceability: approved batches and clarifications", 1)[1].split("## Change log")[0]
    mapping = {}
    for line in section.splitlines():
        if line.startswith("| ") and not line.startswith("| Approved") and not line.startswith("|---"):
            item, refs = line[2:-2].split(" | ")
            mapping[item] = ID_RE.findall(refs)
    for key in ("Batch A", "Batch B", "Batch C", "Batch D", "Batch E", "Batch F", "Batch G", "Batch H",
                "Q1", "Q2", "Q3", "Q4", "Q5", "M0-M8", "M1 contractual safeguards", "Provisional parameters",
                "Deferred research directions"):
        hit = [v for k, v in mapping.items() if k.startswith(key)]
        assert hit and hit[0], key
        for r in hit[0]:
            assert r in rows and r not in sup, f"{key} -> {r}"


def test_q4_is_recorded_verbatim_and_new_entries_state_their_origin():
    text = REGISTER.read_text(encoding="utf-8")
    assert LEAKAGE_RELEVANCE_DEFINITION in text
    rows = _rows()
    for i in range(132, 161):
        assert "Origin:" in rows[f"D-{i:03d}"][3], i
    assert rows["D-160"][2] == "**OPEN**" and rows["D-159"][2] == "DEFERRED"


def test_active_gates_never_cite_superseded_decisions():
    sup = _superseded(_rows())
    for gate in OPERATION_GATES.values():
        for req in gate.requirements:
            assert not set(req.decisions) & set(sup), (gate.operation, req.requirement_id)


# -- target configuration schemas ---------------------------------------------------------------------------------


def test_target_configs_are_inactive_drafts_with_unset_provisional_values(registry):
    cfgs = load_target_configs()
    assert {c.config_status for c in cfgs.values()} == {"draft"}
    assert {c.runtime_status for c in cfgs.values()} == {"inactive"}
    targets = cfgs["collection_targets"]
    assert targets.planning.initial_selected_traces_estimate == 140000
    assert targets.planning.base_pooled_classifiers == 160
    check_planning_against_model(targets, registry.model("deepseek_r1_distill_llama_8b").num_layers)
    with pytest.raises(ConfigError, match="160"):
        check_planning_against_model(targets, 31)
    assert all(v is None or v == {} or all(x is None for x in v.values())
               for v in targets.provisional.model_dump().values() if not isinstance(v, list))
    assert all(v is None for v in cfgs["research_roles"].allocation.role_sizes.values())
    assert all(s.admission != "admitted" for s in cfgs["master_pool"].sources)
    for c in cfgs.values():
        with pytest.raises(ConfigError, match="draft"):
            require_executable(c, namespace="scientific")


def test_target_configs_do_not_change_the_registry(registry, config_copy):
    # M2: the registry reads only the locked protected list from configs/pool/; the draft target files are read by the
    # shared-pool runtime, never by Registry.load, so removing them changes nothing it loads. No slots exist.
    for name in ("master_pool.yaml", "research_roles.yaml"):
        (config_copy / "pool" / name).unlink()
    shutil.rmtree(config_copy / "collection")
    assert Registry.load(config_copy).config_digest == registry.config_digest
    assert not hasattr(registry, "experiments")


def _variant(path: Path, **changes) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    for dotted, value in changes.items():
        node = data
        *parents, leaf = dotted.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = value
    return data


def test_approved_configs_with_missing_parameters_are_rejected(repo_root):
    path = repo_root / "configs" / "collection" / "targets.yaml"
    approved = CollectionTargetsConfig.model_validate(_variant(path, config_status="approved"))
    assert "provisional.final_corpus_size" in missing_required(approved)
    with pytest.raises(ConfigError, match="incomplete"):
        require_executable(approved, namespace="scientific")
    test_cfg = CollectionTargetsConfig.model_validate(_variant(path, config_status="test"))
    with pytest.raises(ConfigError, match="test configuration"):
        require_executable(test_cfg, namespace="scientific")
    with pytest.raises(ConfigError, match="inactive"):
        require_executable(test_cfg, namespace="test")
    with pytest.raises(ValueError, match=r"only an approved \(or test-only\) configuration can be active"):
        CollectionTargetsConfig.model_validate(_variant(path, runtime_status="active"))


def test_config_schemas_reject_unapproved_semantics(repo_root):
    roles = repo_root / "configs" / "pool" / "research_roles.yaml"
    with pytest.raises(ValueError, match="compatible role pairs"):
        ResearchRolesConfig.model_validate(_variant(roles, compatible_pairs=[["training", "development_validation"]]))
    with pytest.raises(ValueError):
        ResearchRolesConfig.model_validate(_variant(roles, historical_split_ratios_approved=True))
    pool = repo_root / "configs" / "pool" / "master_pool.yaml"
    data = _variant(pool)
    data["sources"][0]["admission"] = "admitted"
    with pytest.raises(ValueError, match="approved configuration"):
        MasterPoolConfig.model_validate(data)
    targets = repo_root / "configs" / "collection" / "targets.yaml"
    with pytest.raises(ValueError, match="none selected"):
        CollectionTargetsConfig.model_validate(_variant(targets, **{
            "planning.candidate_training_position_policies": ["fixed_interval"]}))
    with pytest.raises(ValueError):
        CollectionTargetsConfig.model_validate(_variant(targets, **{
            "planning.accepted_natural_generations_per_canonical_question": 2}))
