"""Probe and direction records.

Leakage rules encoded here (D-016, D-018):

* normalization statistics are fitted on the training split only;
* regularization / hyperparameters are selected on the validation split, never on test;
* a *predictive* probe must read activations strictly before the target event (negative token offset). Probes that
  read at or after the event are allowed only as ``concurrent_detection`` and can never be reported as predictive.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field, model_validator

from .base import ContractModel, Record, register_record
from .common import (
    DatasetId,
    DirectionId,
    HookSite,
    NonNegStrictInt,
    PosStrictInt,
    ProbeId,
    RecordProvenance,
    Sha256Hex,
    StorageRef,
    StrictInt,
    ensure_scientific_model_pins,
)

MetricSplit = Literal["train", "validation", "test", "external_eval"]


class Normalization(ContractModel):
    method: Literal["none", "standardize"]
    fitted_on_split: Literal["train"] = "train"
    mean_ref: Optional[StorageRef] = None
    scale_ref: Optional[StorageRef] = None

    @model_validator(mode="after")
    def _check(self) -> "Normalization":
        if self.method == "standardize" and (self.mean_ref is None or self.scale_ref is None):
            raise ValueError("standardize normalization needs mean_ref and scale_ref")
        return self


class Regularization(ContractModel):
    penalty: Literal["l2", "l1", "elasticnet", "none"]
    strength_c: Optional[float] = Field(default=None, gt=0)
    l1_ratio: Optional[float] = Field(default=None, ge=0, le=1)
    class_weight: Optional[str] = None
    selected_on_split: Literal["validation", "train_cv", "fixed_a_priori"]


@register_record
class ProbeRecord(Record):
    schema_name: Literal["probe"] = "probe"
    schema_version: Literal[1] = 1

    probe_id: ProbeId
    experiment_id: str = Field(min_length=1)
    training_datasets: list[DatasetId] = Field(min_length=1)
    external_eval_datasets: list[DatasetId] = []
    model_id: str = Field(min_length=1)
    model_revision: Optional[str]
    layer_index: NonNegStrictInt
    num_layers: PosStrictInt
    hook_site: HookSite
    extraction_position_label: str = Field(min_length=1)
    probe_kind: Literal["predictive", "concurrent_detection"]
    extraction_offset_tokens: Optional[StrictInt]
    target_definition: str = Field(min_length=1)
    split_manifest_id: str = Field(min_length=1)
    split_manifest_sha256: Sha256Hex
    normalization: Normalization
    regularization: Regularization
    coefficients_ref: Optional[StorageRef] = None
    coefficients_inline: Optional[list[float]] = None
    bias: float
    direction_method: Literal["logistic_weight_raw_space", "difference_of_means", "caa_paired_mean_difference", "none"]
    direction_id: Optional[DirectionId] = None
    direction_ref: Optional[StorageRef] = None
    metrics: dict[MetricSplit, dict[str, float]] = {}
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "ProbeRecord":
        if self.layer_index >= self.num_layers:
            raise ValueError(f"layer_index {self.layer_index} out of range for {self.num_layers} layers")
        if self.probe_kind == "predictive":
            if self.extraction_offset_tokens is None or self.extraction_offset_tokens >= 0:
                raise ValueError(
                    "predictive probes must read strictly before the target event (negative extraction_offset_tokens)"
                )
        if (self.coefficients_ref is None) == (self.coefficients_inline is None):
            raise ValueError("give exactly one of coefficients_ref or coefficients_inline")
        if self.coefficients_inline is not None and not self.provenance.synthetic:
            raise ValueError("inline coefficients are only allowed for synthetic records")
        overlap = sorted(set(self.training_datasets) & set(self.external_eval_datasets))
        if overlap:
            raise ValueError(f"datasets {overlap} cannot be both training and external evaluation data")
        if self.direction_method == "none" and (self.direction_id or self.direction_ref):
            raise ValueError("direction_method 'none' cannot carry a direction")
        if self.direction_method != "none" and self.direction_id is None:
            raise ValueError("a direction method requires a direction_id")
        ensure_scientific_model_pins(self.provenance.namespace, model_revision=self.model_revision)
        return self
