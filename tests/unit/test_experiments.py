"""Experiment slots after M2: retired from the active registry (D-133) and readable only as historical records.

The historical slot files keep their own validation (seven slots, distinct owners, OPEN ownership, one slot per
dataset, active discovery datasets only) so the record stays internally consistent; nothing here is active."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from selfcorr.config.historical import ExperimentSlot, load_historical_slot_architecture
from selfcorr.config.registry import Registry
from selfcorr.errors import ConfigError

TEAM = {"E01", "E02", "E03", "E04", "E05", "E06", "E07"}   # anonymous public owner identifiers
PM_PAIR = {"numinamath_1_5", "deepmath_103k"}


HDIR = ("historical", "slot_architecture")


@pytest.fixture(scope="module")
def historical():
    return load_historical_slot_architecture()


def test_active_registry_has_no_experiment_slots(registry):
    # M2 (D-133): no active ownership, slot count or slot lookup exists any more.
    for attr in ("experiments", "experiment", "experiment_for_dataset", "collection", "quota_report"):
        assert not hasattr(registry, attr), attr


def test_seven_slots_one_per_team_member(historical):
    assert historical.status == "historical_superseded" and not historical.scientifically_authoritative
    assert len(historical.experiments) == 7
    assert {slot.owner for slot in historical.experiments.values()} == TEAM


def test_dataset_ownership_was_never_assigned(historical):
    # D-001 was OPEN (never LOCKED) when it was superseded: no historical slot names a dataset.
    for slot in historical.experiments.values():
        assert slot.dataset is None and slot.assignment_status == "open", slot.id
    assert historical.experiment_for_dataset("deepmath_103k") is None


def test_candidate_sets_encode_only_the_stated_constraint(historical, registry):
    by_owner = {slot.owner: set(slot.candidate_datasets) for slot in historical.experiments.values()}
    assert by_owner["E01"] == by_owner["E02"] == PM_PAIR
    discovery = {d.id for d in registry.datasets_by_role("discovery")}
    for owner in TEAM - {"E01", "E02"}:
        assert by_owner[owner] == discovery - PM_PAIR
    assert set().union(*by_owner.values()) == discovery


def _slot(**changes) -> dict:
    data = {
        "schema_version": 1,
        "id": "slot_01",
        "owner": "Someone",
        "responsibilities": ["discovery_experiment"],
        "dataset": None,
        "assignment_status": "open",
        "candidate_datasets": sorted(PM_PAIR),
    }
    data.update(changes)
    return data


def test_slot_validation_rules():
    ExperimentSlot.model_validate(_slot(dataset="deepmath_103k", assignment_status="locked"))
    with pytest.raises(ValidationError, match="not among candidate_datasets"):
        ExperimentSlot.model_validate(_slot(dataset="s1_full59k", assignment_status="locked"))
    with pytest.raises(ValidationError, match="exactly when assignment_status is 'open'"):
        ExperimentSlot.model_validate(_slot(dataset="deepmath_103k"))
    with pytest.raises(ValidationError, match="exactly when assignment_status is 'open'"):
        ExperimentSlot.model_validate(_slot(assignment_status="locked"))
    with pytest.raises(ValidationError):
        ExperimentSlot.model_validate(_slot(id="experiment-1"))


def _assign(slot: str, dataset: str):
    def change(d):
        d.update(dataset=dataset, assignment_status="locked")

    return change


def test_historical_assignment_is_resolved_by_dataset_without_affecting_the_active_registry(config_copy, mutate_yaml,
                                                                                            registry):
    mutate_yaml(config_copy.joinpath(*HDIR, "slot_01.yaml"), _assign("slot_01", "deepmath_103k"))
    hist = load_historical_slot_architecture(config_copy)
    assert hist.experiment_for_dataset("deepmath_103k").id == "slot_01"
    assert hist.experiment_for_dataset("numinamath_1_5") is None
    # editing a historical file never changes the active configuration identity
    assert Registry.load(config_copy).config_digest == registry.config_digest


def test_one_dataset_cannot_belong_to_two_experiments(config_copy, mutate_yaml):
    mutate_yaml(config_copy.joinpath(*HDIR, "slot_01.yaml"), _assign("slot_01", "deepmath_103k"))
    mutate_yaml(config_copy.joinpath(*HDIR, "slot_02.yaml"), _assign("slot_02", "deepmath_103k"))
    with pytest.raises(ConfigError, match="assigned to both 'slot_01' and 'slot_02'"):
        load_historical_slot_architecture(config_copy)


def test_slot_count_must_match_collection_targets(config_copy):
    config_copy.joinpath(*HDIR, "slot_07.yaml").unlink()
    with pytest.raises(ConfigError, match="6 experiment slots configured"):
        load_historical_slot_architecture(config_copy)


def test_owners_must_be_distinct(config_copy, mutate_yaml):
    mutate_yaml(config_copy.joinpath(*HDIR, "slot_07.yaml"), lambda d: d.update(owner="E03"))
    with pytest.raises(ConfigError, match="distinct owner"):
        load_historical_slot_architecture(config_copy)
