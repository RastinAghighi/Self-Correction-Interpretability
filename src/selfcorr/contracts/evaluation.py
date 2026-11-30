"""Evaluation and steering records: one benchmark problem under one condition and seed."""

from __future__ import annotations

from typing import Literal, Optional, Union

from pydantic import Field, model_validator

from .base import ContractModel, Record, register_record
from .common import (
    DatasetId,
    DirectionId,
    EvaluationId,
    HookSite,
    NonNegStrictInt,
    PosStrictInt,
    ProblemId,
    RecordProvenance,
    SamplingParams,
    TraceId,
    ensure_scientific_model_pins,
)

Condition = Literal[
    "baseline", "steering", "negative_steering", "random_direction_control", "ablation", "other_control"
]


class SteeringSpec(ContractModel):
    direction_id: DirectionId
    layer_index: NonNegStrictInt
    num_layers: PosStrictInt
    hook_site: HookSite
    coefficient: float
    scaling: Literal["raw", "unit_times_coefficient", "fraction_of_median_norm"]
    scale_reference: Optional[float] = Field(default=None, gt=0)
    # OPEN (D-024): timing is a labelled scheme, not a fixed enum, until the policy is decided.
    intervention_timing: str = Field(min_length=1)
    token_scope: Literal["all", "generated_only", "after_prefix", "step_boundary", "explicit_positions"]

    @model_validator(mode="after")
    def _check(self) -> "SteeringSpec":
        if self.layer_index >= self.num_layers:
            raise ValueError(f"steering layer {self.layer_index} out of range for {self.num_layers} layers")
        if self.scaling == "fraction_of_median_norm" and self.scale_reference is None:
            raise ValueError("fraction_of_median_norm scaling requires scale_reference (the median norm)")
        return self


class ComputeInfo(ContractModel):
    device: str
    gpu_name: Optional[str] = None
    num_gpus: NonNegStrictInt = 0
    backend: Literal["vllm", "hf_transformers", "scripted_fixture"]


@register_record
class EvaluationRecord(Record):
    schema_name: Literal["evaluation"] = "evaluation"
    schema_version: Literal[1] = 1

    evaluation_id: EvaluationId
    benchmark_dataset: DatasetId
    benchmark_problem_id: ProblemId
    benchmark_partition: Literal["development", "test", "unassigned"]
    condition: Condition
    steering: Optional[SteeringSpec] = None
    seed: NonNegStrictInt
    generation: SamplingParams
    model_id: str = Field(min_length=1)
    model_revision: Optional[str]
    output_trace_id: TraceId
    outcome: dict[str, Union[bool, float, None]]
    runtime_seconds: Optional[float] = Field(default=None, ge=0)
    compute: ComputeInfo
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "EvaluationRecord":
        if self.condition == "baseline" and self.steering is not None:
            raise ValueError("baseline evaluations cannot carry a steering specification")
        if self.condition not in ("baseline", "other_control") and self.steering is None:
            raise ValueError(f"condition {self.condition!r} requires a steering specification")
        if self.compute.backend == "scripted_fixture" and not self.provenance.synthetic:
            raise ValueError("scripted_fixture evaluations must be marked synthetic")
        ensure_scientific_model_pins(self.provenance.namespace, model_revision=self.model_revision)
        return self
