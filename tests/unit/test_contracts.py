"""Data contracts: serialization round trips, schema versioning, malformed records and research invariants."""

from __future__ import annotations

from typing import Literal

import pytest
from pydantic import ValidationError

from selfcorr.contracts import (
    MIGRATIONS,
    RECORD_TYPES,
    ActivationRecord,
    AnnotationRecord,
    EvaluationRecord,
    GenerationTrace,
    ProbeRecord,
    ProblemRecord,
    Record,
    load_record,
    register_migration,
    register_record,
)
from selfcorr.contracts.checks import (
    check_annotation_against_trace,
    check_group_disjoint_splits,
    check_probe_training_data,
    check_traces_follow_problem_splits,
)
from selfcorr.errors import SchemaError, SchemaVersionError
from selfcorr.storage.ids import problem_id
from selfcorr.testing import builders as b

FACTORIES = [b.make_problem, b.make_trace, b.make_annotation, b.make_activation, b.make_probe, b.make_evaluation]


def test_builder_offsets_point_at_the_intended_text():
    t = b.SYNTHETIC_TEXT
    assert t[slice(*b.ERROR_SPAN)] == "3 + 4 = 8"
    assert t[slice(*b.RECOGNITION_SPAN)] == "Wait,"
    assert t[slice(*b.ATTEMPT_SPAN)] == "3 + 4 = 7"
    assert t[slice(*b.SUCCESS_SPAN)] == "3 + 4 = 7, not 8."


@pytest.mark.parametrize("factory", FACTORIES, ids=lambda f: f.__name__)
def test_round_trip_through_json(factory):
    record = factory()
    again = type(record).from_json(record.to_json())
    assert again == record
    assert load_record(record.to_dict()) == record
    assert record.to_dict()["schema_version"] == type(record).current_schema()[1]


def test_stage1_v1_problem_records_migrate_to_v2():
    """A record written by Stage 1 (schema v1, no v2 fields) still loads, with clearance derived from protection."""
    v2 = b.make_problem().to_dict()
    v1 = {k: v for k, v in v2.items() if k not in {"dataset_role", "question_sha256", "answer_check", "eligibility",
                                                   "generation_clearance", "source_reference"}}
    v1["schema_version"] = 1
    upgraded = load_record(v1)
    assert isinstance(upgraded, ProblemRecord) and upgraded.schema_version == 2
    assert upgraded.generation_clearance == "not_cleared" and upgraded.eligibility is None
    protected_v1 = {**v1, "protected_evaluation": True}
    assert load_record(protected_v1).generation_clearance == "protected_eval"


def test_canonical_json_is_deterministic():
    assert b.make_trace().to_json() == b.make_trace().to_json()


def test_records_are_immutable():
    record = b.make_problem()
    with pytest.raises(ValidationError):
        record.question = "changed"  # type: ignore[misc]


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError, match="Extra inputs"):
        b.make_problem(unexpected_field=1)


def test_missing_fields_are_reported():
    # Start from the persisted form (to_dict includes schema_name/schema_version); builder dicts are model input.
    data = b.make_problem().to_dict()
    del data["question"]
    with pytest.raises(SchemaError, match="question: Field required"):
        load_record(data)


# -- schema versions ------------------------------------------------------------------------------------------


def test_newer_schema_version_is_refused():
    data = b.make_trace().to_dict()
    data["schema_version"] = 3
    with pytest.raises(SchemaVersionError, match="newer than the supported version 2"):
        load_record(data)


def test_v1_traces_migrate_to_v2():
    data = b.make_trace().to_dict()
    v1 = {k: v for k, v in data.items() if k not in (
        "experiment_id", "dataset_id", "dataset_revision", "dataset_split", "duplicate_group_id",
        "prompt_template_sha256", "prompt_text", "effective_sampling", "effective_seed", "seed_scope", "device",
        "batch_size", "max_context_tokens", "eos_emitted", "stop_reason", "library_versions", "synthetic_fixture_id")}
    v1["schema_version"] = 1
    migrated = load_record(v1)
    assert migrated.schema_version == 2 and migrated.eos_emitted is True and migrated.effective_seed is None
    assert migrated.full_token_ids == data["prompt_token_ids"] + data["generated_token_ids"]


@pytest.mark.parametrize("version", ["1", True, 0, -1, None, 1.0])
def test_malformed_schema_versions(version):
    data = b.make_trace().to_dict()
    data["schema_version"] = version
    with pytest.raises(SchemaVersionError):
        load_record(data)


def test_unknown_or_mismatched_schema_names():
    with pytest.raises(SchemaError, match="unknown or missing schema_name"):
        load_record({"schema_name": "weights", "schema_version": 1})
    with pytest.raises(SchemaError, match="unknown or missing schema_name"):
        load_record({"schema_version": 1})
    with pytest.raises(SchemaError, match="expected a 'generation_trace' record, got 'problem'"):
        GenerationTrace.from_dict(b.make_problem().to_dict())
    with pytest.raises(SchemaError, match="JSON object"):
        load_record(["not", "a", "record"])


@pytest.fixture
def demo_v2_record():
    @register_record
    class _DemoV2(Record):
        schema_name: Literal["demo_test_record"] = "demo_test_record"
        schema_version: Literal[2] = 2
        value: int
        unit: str

    yield _DemoV2
    RECORD_TYPES.pop("demo_test_record", None)
    MIGRATIONS.pop(("demo_test_record", 1), None)


def test_old_versions_need_a_registered_migration(demo_v2_record):
    old = {"schema_name": "demo_test_record", "schema_version": 1, "value": 3}
    with pytest.raises(SchemaVersionError, match="no migration registered"):
        load_record(old)

    @register_migration("demo_test_record", 1)
    def _v1_to_v2(data):
        return {**data, "schema_version": 2, "unit": "tokens"}

    upgraded = load_record(old)
    assert isinstance(upgraded, demo_v2_record) and upgraded.unit == "tokens" and upgraded.schema_version == 2
    with pytest.raises(TypeError, match="already registered"):
        register_migration("demo_test_record", 1)(_v1_to_v2)


def test_a_broken_migration_is_detected(demo_v2_record):
    register_migration("demo_test_record", 1)(lambda data: {**data, "unit": "x"})  # forgets to bump the version
    with pytest.raises(SchemaVersionError, match="did not produce schema_version 2"):
        load_record({"schema_name": "demo_test_record", "schema_version": 1, "value": 3})


def test_schema_names_cannot_be_registered_twice():
    with pytest.raises(TypeError, match="already registered"):

        @register_record
        class _Clash(Record):
            schema_name: Literal["problem"] = "problem"
            schema_version: Literal[1] = 1


# -- provenance -------------------------------------------------------------------------------------------------


def test_synthetic_records_cannot_enter_the_scientific_namespace():
    with pytest.raises(ValidationError, match="synthetic records may only exist in the 'test' namespace"):
        b.make_problem(provenance=b.provenance(namespace="scientific"))


@pytest.mark.parametrize("change", [{"code_dirty": True}, {"code_commit": None}, {"config_digest": None}])
def test_scientific_records_need_clean_committed_code(change):
    with pytest.raises(ValidationError, match="clean committed code state"):
        b.make_problem(provenance=b.scientific_provenance(**change))


def test_timestamps_must_be_timezone_aware():
    with pytest.raises(ValidationError, match="timezone-aware"):
        b.make_problem(provenance=b.provenance(created_at="2026-01-01T00:00:00"))


# -- problems ---------------------------------------------------------------------------------------------------


def test_protected_problems_never_enter_discovery_splits():
    with pytest.raises(ValidationError, match="protected evaluation problems can never enter"):
        b.make_problem(protected_evaluation=True, split="train", duplicate_group_id="g1")
    with pytest.raises(ValidationError, match="not owned by a discovery experiment"):
        b.make_problem(protected_evaluation=True, owner_experiment="slot_01")
    assert b.make_problem(protected_evaluation=True, split="external_eval").split == "external_eval"
    with pytest.raises(ValidationError, match="only protected evaluation problems"):
        b.make_problem(split="external_eval")


def test_problem_split_rules():
    with pytest.raises(ValidationError, match="duplicate_group_id"):
        b.make_problem(split="validation")
    with pytest.raises(ValidationError, match="exclusion_reasons"):
        b.make_problem(split="excluded")
    assert b.make_problem(split="excluded", exclusion_reasons=["protected_overlap"]).split == "excluded"
    with pytest.raises(ValidationError, match="difficulty_scale"):
        b.make_problem(difficulty=4.5)


def _problem(row: str, split: str, group: str, template=None) -> ProblemRecord:
    return b.make_problem(problem_id=problem_id("deepmath_103k", b.SYNTHETIC_REVISION, "default", "train", row),
                          original_row_id=row, split=split, duplicate_group_id=group, template_group_id=template)


def test_duplicate_and_template_groups_must_be_split_disjoint():
    check_group_disjoint_splits([_problem("1", "train", "g1"), _problem("2", "train", "g1"), _problem("3", "test", "g2")])
    with pytest.raises(SchemaError, match="duplicate_group 'g1' spans"):
        check_group_disjoint_splits([_problem("1", "train", "g1"), _problem("2", "test", "g1")])
    with pytest.raises(SchemaError, match="template_group 't1' spans"):
        check_group_disjoint_splits([_problem("1", "train", "g1", "t1"), _problem("2", "validation", "g2", "t1")])


def test_all_generations_of_a_problem_share_its_split():
    p = _problem("1", "train", "g1")
    trace = b.make_trace(problem_id=p.problem_id)
    check_traces_follow_problem_splits({p.problem_id: p}, [trace], {trace.trace_id: "train"})
    with pytest.raises(SchemaError, match="but its problem is in 'train'"):
        check_traces_follow_problem_splits({p.problem_id: p}, [trace], {trace.trace_id: "test"})
    with pytest.raises(SchemaError, match="unknown problem"):
        check_traces_follow_problem_splits({}, [trace], {})


# -- traces -----------------------------------------------------------------------------------------------------


def test_trace_length_and_termination_consistency():
    with pytest.raises(ValidationError, match="generation_length"):
        b.make_trace(generation_length=19)
    with pytest.raises(ValidationError, match="truncated must be true exactly"):
        b.make_trace(termination="max_new_tokens", truncated=False)
    with pytest.raises(ValidationError, match="requires generation_length == sampling.max_new_tokens"):
        b.make_trace(termination="max_new_tokens", truncated=True)
    with pytest.raises(ValidationError, match="error text"):
        b.make_trace(termination="error")
    truncated = b.make_trace(termination="max_new_tokens", truncated=True,
                             sampling={**b.SYNTHETIC_SAMPLING, "max_new_tokens": 20})
    assert truncated.truncated and truncated.full_token_ids[:4] == [1, 5, 6, 7]


@pytest.mark.parametrize("ids", [[1, "2"], [1.0], [-1], [True], []])
def test_prompt_token_ids_must_be_exact_non_negative_integers(ids):
    with pytest.raises(ValidationError):
        b.make_trace(prompt_token_ids=ids)


def test_scripted_traces_are_synthetic_and_scientific_traces_are_pinned():
    with pytest.raises(ValidationError, match="scripted_fixture traces must be marked synthetic"):
        b.make_trace(provenance=b.provenance(synthetic=False))
    source = dict(dataset_id="deepmath_103k", dataset_revision="2" * 40, dataset_split="train",
                  duplicate_group_id="dg_0123456789abcdef", effective_seed=7, prompt_template_sha256="3" * 64,
                  device="cuda:0")
    with pytest.raises(ValidationError, match="pinned 40-hex revisions"):
        b.make_trace(backend="vllm", precision="bf16", provenance=b.scientific_provenance(), **source)
    with pytest.raises(ValidationError, match="scientific traces require"):  # source data and seed provenance
        b.make_trace(backend="vllm", precision="bf16", model_revision="1" * 40, tokenizer_revision="1" * 40,
                     provenance=b.scientific_provenance())
    with pytest.raises(ValidationError, match="research split"):
        b.make_trace(backend="vllm", precision="bf16", model_revision="1" * 40, tokenizer_revision="1" * 40,
                     provenance=b.scientific_provenance(), **{**source, "dataset_split": "unassigned"})
    pinned = b.make_trace(backend="vllm", precision="bf16", model_revision="1" * 40, tokenizer_revision="1" * 40,
                          provenance=b.scientific_provenance(), **source)
    assert pinned.provenance.namespace == "scientific"
    with pytest.raises(ValidationError, match="eos_emitted"):
        b.make_trace(eos_emitted=False)


# -- annotations --------------------------------------------------------------------------------------------------


def test_successful_correction_does_not_require_a_correct_final_answer():
    record = b.make_annotation(final_answer={"correct": False, "method": "mock"})
    assert record.trace_class == "successful_correction" and record.final_answer.correct is False


def test_class_definitions_are_enforced():
    with pytest.raises(ValidationError, match="requires at least one event with outcome 'corrected'"):
        b.make_annotation(events=[])
    with pytest.raises(ValidationError, match="directly_correct requires a verified-correct final answer"):
        b.make_annotation(trace_class="directly_correct", events=[], final_answer={"correct": None, "method": "mock"})
    assert b.make_annotation(trace_class="directly_correct", events=[]).trace_class == "directly_correct"
    with pytest.raises(ValidationError, match="directly_correct traces have no error events"):
        b.make_annotation(trace_class="directly_correct")
    not_recognized = b.corrected_event(recognition=None, correction_attempt=None, correction_success=None,
                                       outcome="not_recognized")
    assert b.make_annotation(trace_class="error_without_correction", events=[not_recognized])
    failed = b.corrected_event(correction_success=None, outcome="attempt_failed")
    assert b.make_annotation(trace_class="unsuccessful_correction", events=[failed])
    with pytest.raises(ValidationError, match="cannot contain a 'corrected' event"):
        b.make_annotation(trace_class="unsuccessful_correction", events=[failed, b.corrected_event(event_id="e1")])


def test_open_policies_require_an_explicit_policy_reference():
    not_recognized = b.corrected_event(event_id="e1", recognition=None, correction_attempt=None,
                                       correction_success=None, outcome="not_recognized")
    with pytest.raises(ValidationError, match="truncated trace cannot be mapped to a negative class"):
        b.make_annotation(trace_class="error_without_correction", events=[not_recognized], trace_truncated=True)
    assert b.make_annotation(trace_class="error_without_correction", events=[not_recognized], trace_truncated=True,
                             label_policy_id="D-014-draft")
    with pytest.raises(ValidationError, match="mixed with other error events requires label_policy_id"):
        b.make_annotation(events=[b.corrected_event(), not_recognized])
    uncertain = b.corrected_event(event_id="e2", outcome="uncertain")
    with pytest.raises(ValidationError, match="'uncertain' event requires label_policy_id"):
        b.make_annotation(events=[b.corrected_event(), uncertain])
    # Without a policy the honest label is 'uncertain', which is always allowed.
    assert b.make_annotation(trace_class="uncertain", events=[b.corrected_event(), not_recognized, uncertain])
    # Truncated traces may still be positives: the correction happened before the cap.
    assert b.make_annotation(trace_truncated=True).trace_class == "successful_correction"


def test_event_structure_rules():
    with pytest.raises(ValidationError, match="ordered error <= recognition"):
        b.make_annotation(events=[b.corrected_event(recognition={"char_start": 0, "char_end": 2})])
    with pytest.raises(ValidationError, match="inconsistent with the presence"):
        b.make_annotation(events=[b.corrected_event(correction_success=None)])
    with pytest.raises(ValidationError, match="inconsistent with the presence"):
        b.make_annotation(trace_class="uncertain", events=[b.corrected_event(outcome="not_recognized")])
    with pytest.raises(ValidationError, match="revised_from"):
        b.make_annotation(trace_class="uncertain", events=[b.corrected_event(correction_success=None, outcome="correct_to_incorrect")])
    revision = b.corrected_event(correction_success=None, outcome="correct_to_incorrect",
                                 revised_from={"char_start": 0, "char_end": 2})
    assert b.make_annotation(trace_class="unsuccessful_correction", events=[revision])
    with pytest.raises(ValidationError, match="event_id values must be unique"):
        b.make_annotation(trace_class="uncertain", events=[b.corrected_event(), b.corrected_event()])
    with pytest.raises(ValidationError, match="span text length"):
        b.make_annotation(events=[b.corrected_event(error={"char_start": 11, "char_end": 20, "text": "short"})])
    with pytest.raises(ValidationError, match="char_end must be >= char_start"):
        b.make_annotation(events=[b.corrected_event(error={"char_start": 20, "char_end": 11})])


def test_judge_provenance_rules():
    with pytest.raises(ValidationError, match="mock-judged annotations must be marked synthetic"):
        b.make_annotation(provenance=b.provenance(synthetic=False), final_answer={"correct": True, "method": "math_verify"})
    with pytest.raises(ValidationError, match="llm_judge provenance requires"):
        b.make_annotation(judge={"kind": "llm_judge", "model_id": "qwen3_32b"})
    with pytest.raises(ValidationError, match="annotator_pseudonym"):
        b.make_annotation(judge={"kind": "human"})
    with pytest.raises(ValidationError, match="must be null when the final-answer check was not run"):
        b.make_annotation(final_answer={"correct": True, "method": "not_run"})


def test_annotation_offsets_are_checked_against_the_trace():
    trace, annotation = b.make_trace(), b.make_annotation()
    check_annotation_against_trace(annotation, trace)
    wrong_text = b.make_annotation(events=[b.corrected_event(error={"char_start": 11, "char_end": 20, "text": "X" * 9})])
    with pytest.raises(SchemaError, match="does not match the generated text"):
        check_annotation_against_trace(wrong_text, trace)
    beyond = b.make_annotation(events=[b.corrected_event(correction_success={"char_start": 28, "char_end": 999})])
    with pytest.raises(SchemaError, match="exceeds text length"):
        check_annotation_against_trace(beyond, trace)
    with pytest.raises(SchemaError, match="truncation status"):
        check_annotation_against_trace(b.make_annotation(trace_truncated=True), trace)


# -- activations ------------------------------------------------------------------------------------------------


def test_activation_shape_layer_and_position_rules():
    with pytest.raises(ValidationError, match="out of range for 4 layers"):
        b.make_activation(layer_index=4)
    with pytest.raises(ValidationError, match="must be \\[len\\(token_positions\\), hidden_size\\]"):
        b.make_activation(shape=[2, 32])
    with pytest.raises(ValidationError, match="beyond sequence_length"):
        b.make_activation(token_positions=[5, 30])
    # A requested position that does not exist (e.g. past truncation) is allowed when masked as missing.
    assert b.make_activation(token_positions=[5, 30], missing_mask=[False, True], forward_context_tokens=24)
    with pytest.raises(ValidationError, match="one entry per token position"):
        b.make_activation(missing_mask=[False])
    with pytest.raises(ValidationError, match="require an event_id"):
        b.make_activation(event_id=None)
    with pytest.raises(ValidationError, match="must cover every present position"):
        b.make_activation(forward_context_tokens=6)
    with pytest.raises(ValidationError, match="inline_test storage is only allowed for synthetic"):
        b.make_activation(provenance=b.provenance(synthetic=False))


@pytest.mark.parametrize("relpath", ["/abs/acts.zarr", "C:/acts.zarr", "../acts.zarr", "a\\b.zarr"])
def test_storage_locations_must_be_portable_relative_paths(relpath):
    with pytest.raises(ValidationError, match="artifact path"):
        b.make_activation(storage={"backend": "zarr", "relpath": relpath})


# -- probes -----------------------------------------------------------------------------------------------------


def test_predictive_probes_cannot_read_the_future():
    for offset in (0, 3, None):
        with pytest.raises(ValidationError, match="strictly before the target event"):
            b.make_probe(extraction_offset_tokens=offset)
    assert b.make_probe(probe_kind="concurrent_detection", extraction_offset_tokens=0)


def test_no_test_set_tuning_or_overlap():
    with pytest.raises(ValidationError):
        b.make_probe(regularization={"penalty": "l2", "strength_c": 1.0, "selected_on_split": "test"})
    with pytest.raises(ValidationError):
        b.make_probe(normalization={"method": "none", "fitted_on_split": "validation"})
    with pytest.raises(ValidationError, match="both training and external evaluation"):
        b.make_probe(training_datasets=["omni_math"], external_eval_datasets=["omni_math"])
    with pytest.raises(ValidationError, match="exactly one of coefficients_ref or coefficients_inline"):
        b.make_probe(coefficients_ref={"backend": "safetensors", "relpath": "test/p.safetensors"})


def test_protected_datasets_are_never_probe_training_data(registry):
    check_probe_training_data(b.make_probe(), registry)
    with pytest.raises(SchemaError, match="'omni_math' is protected"):
        check_probe_training_data(b.make_probe(training_datasets=["omni_math"], external_eval_datasets=[]), registry)
    with pytest.raises(SchemaError, match="not a registered classifier evaluation dataset"):
        check_probe_training_data(b.make_probe(external_eval_datasets=["gsm8k"]), registry)


# -- evaluations ------------------------------------------------------------------------------------------------


def test_evaluation_condition_rules():
    with pytest.raises(ValidationError, match="baseline evaluations cannot carry a steering"):
        b.make_evaluation(steering=b.steering_spec())
    with pytest.raises(ValidationError, match="requires a steering specification"):
        b.make_evaluation(condition="steering")
    steered = b.make_evaluation(condition="random_direction_control", steering=b.steering_spec())
    assert steered.steering.layer_index == 2
    with pytest.raises(ValidationError, match="out of range"):
        b.make_evaluation(condition="steering", steering=b.steering_spec(layer_index=4))
    with pytest.raises(ValidationError, match="scale_reference"):
        b.make_evaluation(condition="steering", steering=b.steering_spec(scaling="fraction_of_median_norm"))


def test_every_record_type_is_registered():
    assert {
        "problem": ProblemRecord,
        "generation_trace": GenerationTrace,
        "annotation": AnnotationRecord,
        "activation": ActivationRecord,
        "probe": ProbeRecord,
        "evaluation": EvaluationRecord,
    }.items() <= RECORD_TYPES.items()


# -- Stage 1B regressions ----------------------------------------------------------------------------------------


def test_problem_ids_are_bound_to_their_source_fields():
    """Regression: a record could carry an id unrelated to its content, defeating stable identifiers."""
    other = problem_id("deepmath_103k", b.SYNTHETIC_REVISION, "default", "train", "999")
    with pytest.raises(ValidationError, match="does not match its source fields"):
        b.make_problem(problem_id=other)
    with pytest.raises(SchemaError, match="does not match its source fields"):
        load_record({**b.make_problem().to_dict(), "original_row_id": "1"})  # edited after serialization


def test_trace_ids_are_bound_to_their_generation_fields():
    record = b.make_trace()
    for field, value in (("seed", 1), ("sample_index", 1), ("prompt_template_id", "other")):
        with pytest.raises(SchemaError, match="does not match its generation fields"):
            load_record({**record.to_dict(), field: value})
    # Repeated generations of one problem get distinct, valid ids.
    assert b.make_trace(seed=1).trace_id != b.make_trace(seed=2).trace_id


def test_protection_is_derived_from_the_registry_not_self_declared(registry):
    """Regression: an Omni-MATH record claiming protected_evaluation=false could enter a training split."""
    from selfcorr.contracts.checks import check_problem_against_registry

    check_problem_against_registry(b.make_problem(), registry)  # synthetic deepmath row: consistent
    disguised = b.make_problem(source_dataset="omni_math", source_config="default", source_split="test",
                               split="train", duplicate_group_id="g1", protected_evaluation=False)
    with pytest.raises(SchemaError, match="contradicts the registry"):
        check_problem_against_registry(disguised, registry)
    # The same record round-tripped through JSON is still caught (no alternative serialization path skips it).
    with pytest.raises(SchemaError, match="contradicts the registry"):
        check_problem_against_registry(ProblemRecord.from_json(disguised.to_json()), registry)
    with pytest.raises(SchemaError, match="unknown source dataset"):
        check_problem_against_registry(b.make_problem(source_dataset="not_registered"), registry)
    # M2: no record may claim exclusive dataset ownership any more (D-001 superseded by D-133).
    with pytest.raises(SchemaError, match="no longer exists"):
        check_problem_against_registry(b.make_problem(owner_experiment="slot_01"), registry)
    unpinned = b.make_problem(provenance=b.scientific_provenance())
    with pytest.raises(SchemaError, match="not the pinned revision"):
        check_problem_against_registry(unpinned, registry)
    pinned_rev = registry.datasets["deepmath_103k"].source.revision
    check_problem_against_registry(b.make_problem(source_revision=pinned_rev, provenance=b.scientific_provenance()),
                                   registry)
