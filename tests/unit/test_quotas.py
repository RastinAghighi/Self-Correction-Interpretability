"""Collection-target arithmetic is recomputed exactly, not trusted.

M2: the per-experiment targets (D-004/D-005/D-066/D-067) are superseded (D-139/D-150) and were retired from the active
registry. Their arithmetic guard is kept, unchanged, over the historical files (reproducibility); the active pooled
planning information is checked separately (160 = 32 x 5 base classifiers; planning estimates are not quotas)."""

from __future__ import annotations

import pytest

from selfcorr.config.historical import load_historical_slot_architecture
from selfcorr.config.registry import Registry
from selfcorr.config.target_schema import check_planning_against_model, load_target_configs
from selfcorr.data.quotas import compute_allocations, ratio_fractions, validate_collection_targets
from selfcorr.errors import ConfigError

SPEC_TABLE = {
    "successful_correction": {"train": 8000, "validation": 1000, "test": 1000},
    "error_without_correction": {"train": 4000, "validation": 500, "test": 500},
    "directly_correct": {"train": 2400, "validation": 300, "test": 300},
    "unsuccessful_correction": {"train": 1600, "validation": 200, "test": 200},
}


@pytest.fixture(scope="module")
def historical():
    return load_historical_slot_architecture()


def test_pooled_planning_replaces_per_experiment_quotas(registry):
    targets = load_target_configs(registry.config_dir)["collection_targets"]
    check_planning_against_model(targets, registry.models["deepseek_r1_distill_llama_8b"].num_layers)
    assert targets.planning.base_pooled_classifiers == 160 == 32 * len(targets.planning.probe_tasks)
    assert targets.planning.initial_selected_traces_estimate == 140000 and targets.provisional.final_corpus_size is None
    with pytest.raises(ConfigError, match="31 layers x 5 tasks = 155"):
        check_planning_against_model(targets, 31)


def test_recomputed_allocation_matches_the_specified_table(historical):
    report = historical.quota_report
    assert report.allocations == SPEC_TABLE
    assert report.per_experiment_total == 20000
    assert (report.per_experiment_positive, report.per_experiment_negative) == (10000, 10000)
    assert report.split_totals == {"train": 16000, "validation": 2000, "test": 2000}


def test_cross_experiment_totals(historical):
    assert historical.quota_report.aggregate == {
        "candidate_questions": 350000,
        "positive_traces": 70000,
        "negative_traces": 70000,
        "labelled_traces": 140000,
        "train_traces": 112000,
        "validation_traces": 14000,
        "test_traces": 14000,
        "layer_classifiers_per_extraction_position": 224,
    }


def test_classifier_count_follows_the_subject_models_layer_count(historical):
    with pytest.raises(ConfigError, match="layer_classifiers_per_extraction_position = 224, but the targets imply 217"):
        validate_collection_targets(historical.collection, num_layers=31)


def test_ratios_must_sum_exactly_to_one():
    with pytest.raises(ConfigError, match="sum to exactly 1"):
        ratio_fractions({"train": 0.8, "validation": 0.1, "test": 0.15})
    # Decimal ratios are handled exactly: 0.7 + 0.2 + 0.1 is not 1.0 in binary floating point, but is here.
    assert compute_allocations({"x": 10}, {"train": 0.7, "validation": 0.2, "test": 0.1}) == {
        "x": {"train": 7, "validation": 2, "test": 1}
    }


def test_split_names_are_fixed():
    with pytest.raises(ConfigError, match="exactly"):
        ratio_fractions({"train": 0.9, "validation": 0.1})
    with pytest.raises(ConfigError, match="positive"):
        ratio_fractions({"train": 1.0, "validation": 0.0, "test": 0.0})


def test_fractional_trace_counts_are_rejected():
    with pytest.raises(ConfigError, match="not a whole number"):
        compute_allocations({"successful_correction": 10001}, {"train": 0.8, "validation": 0.1, "test": 0.1})


def test_declared_table_must_match_recomputation(historical):
    table = {cls: dict(row) for cls, row in historical.collection.split_allocations.items()}
    table["successful_correction"]["train"] = 7999
    altered = historical.collection.model_copy(update={"split_allocations": table})
    with pytest.raises(ConfigError, match="split_allocations.successful_correction"):
        validate_collection_targets(altered, num_layers=32)


def test_declared_aggregate_must_match(historical):
    expected = historical.collection.expected_aggregate.model_copy(update={"positive_traces": 69999})
    altered = historical.collection.model_copy(update={"expected_aggregate": expected})
    with pytest.raises(ConfigError, match="positive_traces = 69999"):
        validate_collection_targets(altered, num_layers=32)


def test_edited_targets_file_fails_to_load(config_copy, mutate_yaml):
    path = config_copy / "historical" / "slot_architecture" / "collection_targets.yaml"
    mutate_yaml(path, lambda d: d["class_targets"].update(directly_correct=3001))
    with pytest.raises(ConfigError, match="directly_correct"):
        load_historical_slot_architecture(config_copy)
    Registry.load(config_copy)   # the active registry does not read (or depend on) the historical targets


def test_learning_curve_sizes_are_provisional_and_fit_the_train_split(historical):
    assert historical.collection.learning_curve_train_sizes == [500, 1000, 2000, 4000, 8000, 12000, 16000]
    for bad, match in (([100, 100, 200], "strictly increasing"), ([500, 16001], "exceeds the per-experiment train")):
        altered = historical.collection.model_copy(update={"learning_curve_train_sizes": bad})
        with pytest.raises(ConfigError, match=match):
            validate_collection_targets(altered, num_layers=32)


def test_reduced_target_set_stays_readable_as_history(monkeypatch):
    reduced = load_historical_slot_architecture(variant="reduced")
    report = reduced.quota_report
    assert reduced.variant == "reduced" and reduced.status == "historical_superseded"
    assert report.allocations["successful_correction"] == {"train": 800, "validation": 100, "test": 100}
    assert report.per_experiment_total == 2000 and report.split_totals == {"train": 1600, "validation": 200, "test": 200}
    assert report.aggregate == {
        "candidate_questions": 35000, "positive_traces": 7000, "negative_traces": 7000, "labelled_traces": 14000,
        "train_traces": 11200, "validation_traces": 1400, "test_traces": 1400,
        "layer_classifiers_per_extraction_position": 224,
    }
    assert reduced.collection.learning_curve_train_sizes == [100, 200, 400, 800, 1200, 1600]
    assert reduced.file_digests != load_historical_slot_architecture().file_digests
    monkeypatch.setenv("SELFCORR_COLLECTION_TARGETS", "reduced")
    assert load_historical_slot_architecture().quota_report.per_experiment_total == 2000
    with pytest.raises(ConfigError, match="historical slot-era target set"):
        Registry.load()   # the active registry never silently selects a historical target set
    with pytest.raises(ConfigError, match="missing"):
        load_historical_slot_architecture(variant="nonexistent")
