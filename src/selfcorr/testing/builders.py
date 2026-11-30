"""Builders for valid synthetic records. Every record is marked ``synthetic`` in the ``test`` namespace.

Each builder takes keyword overrides that replace top-level fields of the raw dict before validation, so tests can
construct one invalid variant at a time:  ``make_trace(generation_length=999)``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ..contracts import (
    ActivationRecord,
    AnnotationRecord,
    EvaluationRecord,
    GenerationTrace,
    ProbeRecord,
    ProblemRecord,
)
from ..storage.ids import artifact_id, problem_id, trace_id

SYNTHETIC_RUN_ID = "run_20260101T000000Z_00000000_000000"
SYNTHETIC_CREATED_AT = datetime(2026, 1, 1, tzinfo=timezone.utc)
SYNTHETIC_REVISION = "f" * 40
SYNTHETIC_TEXT = "We compute 3 + 4 = 8. Wait, 3 + 4 = 7, not 8. So the answer is 7."
# Offsets into SYNTHETIC_TEXT (checked by tests/unit/test_contracts.py)
ERROR_SPAN = (11, 20)          # "3 + 4 = 8"
RECOGNITION_SPAN = (22, 27)    # "Wait,"
ATTEMPT_SPAN = (28, 37)        # "3 + 4 = 7"
SUCCESS_SPAN = (28, 45)        # "3 + 4 = 7, not 8."


def provenance(**overrides: Any) -> dict:
    data = {
        "run_id": SYNTHETIC_RUN_ID,
        "code_commit": None,
        "code_dirty": None,
        "package_version": "0.0.0-test",
        "config_digest": None,
        "created_at": SYNTHETIC_CREATED_AT.isoformat(),
        "namespace": "test",
        "synthetic": True,
    }
    data.update(overrides)
    return data


def scientific_provenance(**overrides: Any) -> dict:
    data = provenance(namespace="scientific", synthetic=False, code_commit="a" * 40, code_dirty=False,
                      config_digest="b" * 64)
    data.update(overrides)
    return data


def _span(bounds: tuple[int, int], with_text: bool = True) -> dict:
    start, end = bounds
    span = {"char_start": start, "char_end": end}
    if with_text:
        span["text"] = SYNTHETIC_TEXT[start:end]
    return span


SYNTHETIC_PROBLEM_ID = problem_id("deepmath_103k", SYNTHETIC_REVISION, "default", "train", "0")
SYNTHETIC_SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 0, "max_new_tokens": 64}
# The default synthetic trace uses the random-init test model, so it has no model revision.
SYNTHETIC_TRACE_ID = trace_id(SYNTHETIC_PROBLEM_ID, None, "test-template-v0", SYNTHETIC_SAMPLING, 0, 0)


def problem_dict(**overrides: Any) -> dict:
    data = {
        "problem_id": SYNTHETIC_PROBLEM_ID,
        "source_dataset": "deepmath_103k",
        "source_revision": SYNTHETIC_REVISION,
        "source_config": "default",
        "source_split": "train",
        "original_row_id": "0",
        "question": "What is 3 + 4?",
        "reference_answer": "7",
        "protected_evaluation": False,
        "provenance": provenance(),
    }
    data.update(overrides)
    if "problem_id" not in overrides:  # ids are content-derived; keep variants consistent unless overridden on purpose
        data["problem_id"] = problem_id(data["source_dataset"], data["source_revision"], data["source_config"],
                                        data["source_split"], data["original_row_id"])
    return data


def make_problem(**overrides: Any) -> ProblemRecord:
    return ProblemRecord.model_validate(problem_dict(**overrides))


def trace_dict(**overrides: Any) -> dict:
    generated = list(range(10, 30))
    data = {
        "trace_id": SYNTHETIC_TRACE_ID,
        "problem_id": SYNTHETIC_PROBLEM_ID,
        "model_id": "tiny_llama_4l",
        "model_revision": None,
        "tokenizer_revision": None,
        "prompt_template_id": "test-template-v0",
        "prompt_token_ids": [1, 5, 6, 7],
        "generated_token_ids": generated,
        "generated_text": SYNTHETIC_TEXT,
        "sampling": dict(SYNTHETIC_SAMPLING),
        "seed": 0,
        "sample_index": 0,
        "backend": "scripted_fixture",
        "precision": "fp32",
        "generation_length": len(generated),
        "termination": "eos",
        "truncated": False,
        "provenance": provenance(),
    }
    data.update(overrides)
    if "eos_emitted" not in overrides:  # keep the EOS flag consistent with the termination unless testing it
        data["eos_emitted"] = data.get("termination") == "eos"
    if "trace_id" not in overrides:
        sampling = data["sampling"] if isinstance(data["sampling"], dict) else {}
        data["trace_id"] = trace_id(data["problem_id"], data["model_revision"], data["prompt_template_id"],
                                    {"top_k": 0, **sampling}, data["seed"], data["sample_index"])
    return data


def make_trace(**overrides: Any) -> GenerationTrace:
    return GenerationTrace.model_validate(trace_dict(**overrides))


def corrected_event(**overrides: Any) -> dict:
    data = {
        "event_id": "e0",
        "error": _span(ERROR_SPAN),
        "recognition": _span(RECOGNITION_SPAN),
        "correction_attempt": _span(ATTEMPT_SPAN),
        "correction_success": _span(SUCCESS_SPAN),
        "outcome": "corrected",
    }
    data.update(overrides)
    return data


def annotation_dict(**overrides: Any) -> dict:
    data = {
        "annotation_id": artifact_id("annotation", {"trace_id": SYNTHETIC_TRACE_ID, "judge": "mock"}),
        "trace_id": SYNTHETIC_TRACE_ID,
        "annotation_guideline_version": "draft-0",
        "events": [corrected_event()],
        "final_answer": {"correct": True, "method": "mock"},
        "trace_class": "successful_correction",
        "trace_truncated": False,
        "review_status": "unreviewed",
        "judge": {"kind": "mock"},
        "provenance": provenance(),
    }
    data.update(overrides)
    return data


def make_annotation(**overrides: Any) -> AnnotationRecord:
    return AnnotationRecord.model_validate(annotation_dict(**overrides))


def activation_dict(**overrides: Any) -> dict:
    data = {
        "activation_id": artifact_id("activation", {"trace_id": SYNTHETIC_TRACE_ID, "layer": 3}),
        "trace_id": SYNTHETIC_TRACE_ID,
        "model_id": "tiny_llama_4l",
        "model_revision": None,
        "layer_index": 3,
        "num_layers": 4,
        "hook_site": "resid_post",
        "hidden_size": 64,
        "sequence_length": 24,
        "forward_context_tokens": 24,
        "token_positions": [5, 9],
        "position_labels": ["pre_event-4", "event_start"],
        "event_id": "e0",
        "event_relative_positions": [-4, 0],
        "missing_mask": [False, False],
        "extraction_config_id": "xcfg-test",
        "source_precision": "fp32",
        "stored_precision": "fp32",
        "shape": [2, 64],
        "storage": {"backend": "inline_test", "relpath": "test/unit/activations.bin"},
        "checksum_sha256": "c" * 64,
        "provenance": provenance(),
    }
    data.update(overrides)
    return data


def make_activation(**overrides: Any) -> ActivationRecord:
    return ActivationRecord.model_validate(activation_dict(**overrides))


def probe_dict(**overrides: Any) -> dict:
    data = {
        "probe_id": artifact_id("probe", {"layer": 3, "experiment": "slot_01"}),
        "experiment_id": "slot_01",
        "training_datasets": ["deepmath_103k"],
        "external_eval_datasets": ["omni_math"],
        "model_id": "tiny_llama_4l",
        "model_revision": None,
        "layer_index": 3,
        "num_layers": 4,
        "hook_site": "resid_post",
        "extraction_position_label": "pre_event-4",
        "probe_kind": "predictive",
        "extraction_offset_tokens": -4,
        "target_definition": "test-only target",
        "split_manifest_id": "split-test",
        "split_manifest_sha256": "d" * 64,
        "normalization": {"method": "none"},
        "regularization": {"penalty": "l2", "strength_c": 1.0, "selected_on_split": "validation"},
        "coefficients_inline": [0.1, -0.2],
        "bias": 0.0,
        "direction_method": "logistic_weight_raw_space",
        "direction_id": artifact_id("direction", {"probe": "test"}),
        "metrics": {"validation": {"auroc": 0.5}},
        "provenance": provenance(),
    }
    data.update(overrides)
    return data


def make_probe(**overrides: Any) -> ProbeRecord:
    return ProbeRecord.model_validate(probe_dict(**overrides))


def evaluation_dict(**overrides: Any) -> dict:
    data = {
        "evaluation_id": artifact_id("evaluation", {"problem": "gsm8k-0", "condition": "baseline"}),
        "benchmark_dataset": "gsm8k",
        "benchmark_problem_id": problem_id("gsm8k", SYNTHETIC_REVISION, "main", "test", "0"),
        "benchmark_partition": "unassigned",
        "condition": "baseline",
        "steering": None,
        "seed": 0,
        "generation": dict(SYNTHETIC_SAMPLING),
        "model_id": "tiny_llama_4l",
        "model_revision": None,
        "output_trace_id": SYNTHETIC_TRACE_ID,
        "outcome": {"final_correct": True, "generation_length": 20.0},
        "compute": {"device": "cpu", "backend": "scripted_fixture"},
        "provenance": provenance(),
    }
    data.update(overrides)
    return data


def make_evaluation(**overrides: Any) -> EvaluationRecord:
    return EvaluationRecord.model_validate(evaluation_dict(**overrides))


def steering_spec(**overrides: Any) -> dict:
    data = {
        "direction_id": artifact_id("direction", {"probe": "test"}),
        "layer_index": 2,
        "num_layers": 4,
        "hook_site": "resid_post",
        "coefficient": 4.0,
        "scaling": "unit_times_coefficient",
        "intervention_timing": "test-timing-label",
        "token_scope": "generated_only",
    }
    data.update(overrides)
    return data
