"""Dataset registry completeness, roles, protection and source pinning."""

from __future__ import annotations

import re

import pytest
from pydantic import ValidationError

from selfcorr.config.registry import Registry
from selfcorr.config.schema import DatasetConfig, ExclusionRule, HuggingFaceSource, ProceduralSource
from selfcorr.data.adapters import ADAPTERS
from selfcorr.errors import ConfigError

EXPECTED_ROLES = {
    "numinamath_1_5": "discovery",
    "deepmath_103k": "discovery",
    "s1_full59k": "discovery",
    "deepscaler_difficulty": "discovery",
    "big_math_rl_verified": "discovery",
    "mathscaleqa_2m": "discovery",
    "reasoning_gym": "discovery",
    "openmathreasoning": "discovery_backup",
    "omni_math": "classifier_eval",
    "gsm8k": "steering_eval",
    "math500": "steering_eval",
    "matharena_final_answer": "steering_eval",
    "lemma": "steering_eval",
    "humanevalplus": "steering_eval",
}
# Official sources named in the specification.
EXPECTED_HUB_REPOS = {
    "numinamath_1_5": "project-numina/NuminaMath-1.5",
    "deepmath_103k": "zwhe99/DeepMath-103K",
    "s1_full59k": "simplescaling/data_ablation_full59K",
    "deepscaler_difficulty": "lime-nlp/DeepScaleR_Difficulty",
    "big_math_rl_verified": "SynthLabsAI/Big-Math-RL-Verified",
    "mathscaleqa_2m": "fdqerq22ds/MathScaleQA-2M",
    "openmathreasoning": "nvidia/OpenMathReasoning",
    "omni_math": "KbsdJames/Omni-MATH",
    "matharena_final_answer": "MathArena/final_answer_comps",
    "lemma": "panzs19/LEMMA",
}


def test_registry_contains_exactly_the_specified_sources(registry):
    assert {ds.id: ds.role for ds in registry.datasets.values()} == EXPECTED_ROLES


def test_seven_active_discovery_datasets_and_one_backup(registry):
    # M2: seven registered discovery sources + one backup remain inventory facts (D-009), decoupled from any experiment
    # count; none of them is admitted to the master pool by registration alone (D-133).
    active = [d.id for d in registry.datasets_by_role("discovery")]
    assert len(active) == 7 and not hasattr(registry, "collection") and not hasattr(registry, "experiments")
    assert [d.id for d in registry.datasets_by_role("discovery_backup")] == ["openmathreasoning"]
    assert not registry.datasets["openmathreasoning"].is_active_discovery


def test_hub_sources_match_specification(registry):
    for ds_id, repo in EXPECTED_HUB_REPOS.items():
        source = registry.datasets[ds_id].source
        assert isinstance(source, HuggingFaceSource) and source.repo_id == repo, ds_id
    rgym = registry.datasets["reasoning_gym"].source
    assert isinstance(rgym, ProceduralSource)
    assert rgym.code_repository == "https://github.com/open-thought/reasoning-gym"


def test_every_source_is_pinned_to_an_immutable_revision(registry):
    for ds in registry.datasets.values():
        revision = ds.source.revision if isinstance(ds.source, HuggingFaceSource) else ds.source.code_revision
        assert re.fullmatch(r"[0-9a-f]{40}", revision), ds.id
        assert ds.source.revision_verified_on is not None


def test_ids_and_aliases_are_unique_and_lookups_normalize(registry):
    keys = [k for ds in registry.datasets.values() for k in ds.lookup_keys]
    assert len(keys) == len(set(keys))
    assert registry.dataset("DeepMath-103K").id == "deepmath_103k"
    assert registry.dataset("NuminaMath-1.5").id == "numinamath_1_5"
    assert registry.dataset("deepmath").id == "deepmath_103k"
    assert registry.dataset(" S1 ").id == "s1_full59k"
    with pytest.raises(ConfigError, match="unknown dataset 'aime'"):
        registry.dataset("aime")


def test_evaluation_datasets_are_protected_and_never_trainable(registry):
    for ds in registry.datasets.values():
        evaluation = ds.role in ("classifier_eval", "steering_eval")
        assert ds.protected is evaluation, ds.id
        if evaluation:
            assert not ds.allow_classifier_training and not ds.allow_hyperparameter_selection, ds.id
            assert ds.protected_splits, ds.id
    omni = registry.datasets["omni_math"]
    assert omni.role == "classifier_eval" and omni.protected_splits == ["test"]


def _variant(registry, ds_id: str, **changes) -> dict:
    data = registry.datasets[ds_id].model_dump(mode="json", by_alias=True)
    data.update(changes)
    return data


@pytest.mark.parametrize(
    "ds_id, changes, message",
    [
        ("omni_math", {"allow_classifier_training": True}, "classifier training"),
        ("omni_math", {"allow_hyperparameter_selection": True}, "hyperparameter selection"),
        ("omni_math", {"protected": False}, "requires protected=True"),
        ("omni_math", {"protected_splits": []}, "must list protected_splits"),
        ("omni_math", {"protected_splits": ["train"]}, "not registered source splits"),
        ("deepmath_103k", {"protected": True}, "requires protected=False"),
        ("deepmath_103k", {"protected_splits": ["train"]}, "only allowed on protected"),
        ("deepmath_103k", {"aliases": ["deepmath_103k"]}, "aliases must be unique"),
    ],
)
def test_inconsistent_dataset_configs_are_rejected(registry, ds_id, changes, message):
    with pytest.raises(ValidationError, match=message):
        DatasetConfig.model_validate(_variant(registry, ds_id, **changes))


def test_answer_source_is_required(registry):
    data = _variant(registry, "mathscaleqa_2m")
    data["fields"] = {**data["fields"], "answer": None, "answer_extraction": None}
    with pytest.raises(ValidationError, match="answer_extraction"):
        DatasetConfig.model_validate(data)


def test_s1_must_exclude_protected_omni_math_rows(registry):
    rules = {r.id: r for r in registry.datasets["s1_full59k"].exclusions}
    omni = rules["protected_omni_math"]
    assert omni.status == "required"
    assert omni.matches({"source_type": "KbsdJames/Omni-MATH"})
    assert not omni.matches({"source_type": "qfq/openaimath/Algebra"})
    assert not omni.matches({})
    non_math = rules["non_math"]
    assert non_math.matches({"cot_type": "science"}) and not non_math.matches({"cot_type": "math"})


def test_exclusion_operator_semantics():
    rule = ExclusionRule(id="r", field="answer", operator="in", values=["proof", "notfound"], status="proposed", reason="x")
    assert rule.matches({"answer": "proof"}) and not rule.matches({"answer": "42"})
    eq = ExclusionRule(id="e", field="n", operator="equals", values=["3"], status="proposed", reason="x")
    assert eq.matches({"n": 3})  # compared as strings
    with pytest.raises(ValidationError, match="exactly one value"):
        ExclusionRule(id="e", field="n", operator="equals", values=["1", "2"], status="proposed", reason="x")


def test_license_restrictions_are_recorded(registry):
    assert registry.datasets["mathscaleqa_2m"].license.noncommercial
    arena = registry.datasets["matharena_final_answer"].license
    assert arena.noncommercial and arena.share_alike
    assert registry.datasets["math500"].license.verified is False  # no license on the card; must stay flagged


def test_every_dataset_uses_a_registered_adapter_of_the_right_kind(registry):
    for ds in registry.datasets.values():
        assert ADAPTERS[ds.adapter].source_kind == ds.source.kind, ds.id


def test_known_feasibility_and_access_issues_are_visible(registry):
    deepscaler = registry.datasets["deepscaler_difficulty"]
    assert deepscaler.available_rows() == 40308   # (the 50,000 per-experiment pool it fell short of is retired)
    assert registry.datasets["big_math_rl_verified"].source.gated is True
    assert registry.datasets["openmathreasoning"].available_rows() == 306000  # unique problems, not solution rows
    assert registry.datasets["reasoning_gym"].available_rows() == 0  # generators are OPEN


@pytest.mark.parametrize("dataset", ["omni_math", "gsm8k"])
def test_protected_datasets_can_never_be_admitted_to_the_master_pool(registry, dataset):
    # M2 replacement of the slot-assignment rule: a protected evaluation dataset can never be a discovery source,
    # whatever an (even approved) master-pool configuration claims (D-013, D-133).
    from selfcorr.config.target_schema import MasterPoolConfig, load_target_configs
    from selfcorr.dedup.inventory import validate_admission

    draft = load_target_configs(registry.config_dir)["master_pool"].model_dump(mode="json")
    draft.update(config_status="approved", sources=[*draft["sources"], {"dataset_id": dataset, "admission": "admitted"}])
    problems = validate_admission(registry, MasterPoolConfig.model_validate(draft), namespace="scientific")
    assert any(f"{dataset}: a protected evaluation dataset can never be a discovery source" in p for p in problems)


def test_historical_slots_still_reject_non_discovery_assignments(config_copy, mutate_yaml):
    # The historical slot configuration stays internally validated when read for reproducibility.
    from selfcorr.config.historical import load_historical_slot_architecture

    mutate_yaml(config_copy / "historical" / "slot_architecture" / "slot_03.yaml",
                lambda d: d.update(dataset="openmathreasoning", assignment_status="locked", candidate_datasets=[]))
    with pytest.raises(ConfigError, match="only use active discovery datasets"):
        load_historical_slot_architecture(config_copy)


def test_new_dataset_can_be_added_through_configuration(config_copy, registry, mutate_yaml):
    source = config_copy / "datasets" / "math500.yaml"
    target = config_copy / "datasets" / "math500_copy.yaml"
    target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    mutate_yaml(target, lambda d: d.update(id="math500_copy", aliases=[]))
    # A new *protected* evaluation set must also be added to the locked list (Stage 1B rule) ...
    with pytest.raises(ConfigError, match="'math500_copy' is protected but missing"):
        Registry.load(config_copy)
    mutate_yaml(config_copy / "pool" / "protected_evaluation.yaml",
                lambda d: d["protected_evaluation_datasets"].append("math500_copy"))
    extended = Registry.load(config_copy)
    assert extended.dataset("math500_copy").adapter == "hf_qa"
    assert len(extended.datasets) == len(registry.datasets) + 1
    # ... while a new discovery-role dataset needs only its own file.
    discovery = config_copy / "datasets" / "deepmath_copy.yaml"
    discovery.write_text((config_copy / "datasets" / "deepmath_103k.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    mutate_yaml(discovery, lambda d: d.update(id="deepmath_copy", aliases=[]))
    assert Registry.load(config_copy).dataset("deepmath_copy").role == "discovery"


# -- Stage 1B regressions ----------------------------------------------------------------------------------------


def test_locked_protected_list_matches_the_registry(registry):
    assert set(registry.protected_evaluation_datasets) == {d.id for d in registry.datasets.values() if d.protected}


def test_demoting_an_evaluation_set_through_its_dataset_file_alone_is_rejected(config_copy, mutate_yaml):
    """Regression: flipping Omni-MATH's role/flags to discovery used to pass validation."""
    def demote(d):
        d.update(role="discovery", protected=False, protected_splits=[], allow_classifier_training=True,
                 allow_hyperparameter_selection=True)

    mutate_yaml(config_copy / "datasets" / "omni_math.yaml", demote)
    with pytest.raises(ConfigError, match="'omni_math' is in the locked protected_evaluation_datasets list"):
        Registry.load(config_copy)


def test_unlisted_protected_dataset_is_rejected(config_copy, mutate_yaml):
    mutate_yaml(config_copy / "pool" / "protected_evaluation.yaml",
                lambda d: d["protected_evaluation_datasets"].remove("lemma"))
    with pytest.raises(ConfigError, match="'lemma' is protected but missing"):
        Registry.load(config_copy)
