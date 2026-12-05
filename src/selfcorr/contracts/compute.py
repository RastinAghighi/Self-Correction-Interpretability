"""Computational measurement records (M1; D-157).

One :class:`ComputeMeasurement` holds one metric for one subject (attempt, trace, capture, run, annotation batch).
Values are ``measured``, ``estimated`` (with the estimation basis) or ``unknown`` - an unknown value is ``None``,
never zero. Inference-time costs (what an intervention or monitor adds to generation) are kept apart from research-
development costs (annotation, training, storage for research). Monetary values reuse the existing cost methodology
(:class:`~selfcorr.annotation.costs.CostEntry`: currency and price source required, D-129). Nothing here measures
anything; GPU timing and instrumentation are M7.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import Field, JsonValue, field_validator, model_validator

from ..annotation.costs import CostEntry, Quantity
from ..storage.ids import artifact_id
from .base import ContractModel, Record, register_record
from .common import RecordProvenance, Sha256Hex

METRIC_UNITS: dict[str, frozenset[str]] = {
    "processed_tokens": frozenset({"tokens"}),
    "generated_tokens": frozenset({"tokens"}),
    "prefill_duration": frozenset({"seconds"}),
    "decode_duration": frozenset({"seconds"}),
    "wall_clock_latency": frozenset({"seconds"}),
    "gpu_execution_time": frozenset({"seconds", "gpu_seconds"}),
    "peak_cpu_memory": frozenset({"bytes"}),
    "peak_gpu_memory": frozenset({"bytes"}),
    "activation_capture_overhead": frozenset({"seconds", "ratio"}),
    "activation_transfer_overhead": frozenset({"seconds", "ratio"}),
    "storage_write_throughput": frozenset({"bytes_per_second"}),
    "storage_read_throughput": frozenset({"bytes_per_second"}),
    "classifier_monitoring_overhead": frozenset({"seconds", "ratio"}),
    "temporal_context_overhead": frozenset({"seconds", "ratio"}),
    "intervention_overhead": frozenset({"seconds", "ratio"}),
    "sae_execution_overhead": frozenset({"seconds", "ratio"}),
    "intervention_frequency": frozenset({"interventions_per_token", "count"}),
    "excluded_computation": frozenset({"forwards", "seconds"}),   # post-termination / padding overhead (Q2)
    "storage_consumption": frozenset({"bytes"}),
    "storage_duration": frozenset({"seconds", "byte_seconds"}),
    "monetary_cost": frozenset({"currency"}),
}
Metric = Literal[tuple(METRIC_UNITS)]  # type: ignore[valid-type]
DURATION_METRICS = frozenset({"prefill_duration", "decode_duration", "wall_clock_latency", "gpu_execution_time",
                              "activation_capture_overhead", "activation_transfer_overhead",
                              "classifier_monitoring_overhead", "temporal_context_overhead", "intervention_overhead",
                              "sae_execution_overhead"})


class HardwareConfig(ContractModel):
    gpu_type: Optional[str] = None
    gpu_count: Optional[int] = Field(default=None, ge=0)
    cpu: Optional[str] = None
    host_memory_bytes: Optional[int] = Field(default=None, ge=0)
    details: dict[str, JsonValue] = {}


@register_record
class ComputeMeasurement(Record):
    schema_name: Literal["compute_measurement"] = "compute_measurement"
    schema_version: Literal[1] = 1

    measurement_id: str = Field(pattern=r"^cmeas_[0-9a-f]{24}$")
    cost_scope: Literal["inference_time", "research_development"]
    subject_kind: Literal["generation_attempt", "reasoning_trace", "capture_manifest", "activation_index", "run",
                          "annotation_batch", "training_run", "other"]
    subject_id: str = Field(min_length=1)
    metric: Metric
    quantity: Quantity                                   # measured | estimated | unknown
    value: Optional[float] = Field(default=None, ge=0)
    unit: str = Field(min_length=1)
    timing_method: Optional[Literal["cuda_event", "perf_counter", "wall_clock", "profiler", "other"]] = None
    estimation_basis: Optional[str] = None
    measurement_scope: str = Field(min_length=1)          # what exactly was included (e.g. "decode steps only")
    hardware: Optional[HardwareConfig] = None
    execution_config_sha256: Optional[Sha256Hex] = None
    cost: Optional[CostEntry] = None
    observed_at: Optional[datetime] = None
    provenance: RecordProvenance

    @field_validator("observed_at")
    @classmethod
    def _aware(cls, v: Optional[datetime]) -> Optional[datetime]:
        if v is not None and (v.tzinfo is None or v.utcoffset() is None):
            raise ValueError("timestamps must be timezone-aware")
        return v

    @model_validator(mode="after")
    def _check(self) -> "ComputeMeasurement":
        if self.unit not in METRIC_UNITS[self.metric]:
            raise ValueError(f"unit {self.unit!r} is not valid for {self.metric} ({sorted(METRIC_UNITS[self.metric])})")
        if self.metric == "monetary_cost":
            if self.cost is None or self.value is not None:
                raise ValueError("monetary costs use the cost entry (kind, amount, currency, price source)")
            if self.cost.kind != self.quantity:
                raise ValueError("cost kind and quantity must agree")
        else:
            if self.cost is not None:
                raise ValueError("only monetary_cost carries a cost entry")
            if (self.quantity == "unknown") != (self.value is None):
                raise ValueError("an unknown measurement has no value (never zero); known ones have a value")
        if self.quantity == "measured" and self.metric in DURATION_METRICS and self.timing_method is None:
            raise ValueError("measured durations state their timing method")
        if self.quantity == "estimated" and not self.estimation_basis:
            raise ValueError("estimates state their basis")
        if self.measurement_id != artifact_id("compute_measurement", {
                "subject": [self.subject_kind, self.subject_id], "metric": self.metric, "scope": self.cost_scope,
                "measurement_scope": self.measurement_scope}):
            raise ValueError("measurement_id must be derived from subject, metric and scope")
        return self
