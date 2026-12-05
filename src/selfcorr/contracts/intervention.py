"""Residual-stream intervention capture context (M1; D-151).

An :class:`InterventionCaptureContext` describes the ordered operations applied during one generation attempt and
the capture points around them, so a future capture can say exactly what an activation had already been affected
by. It is a provenance record, not an execution framework: nothing here steers, ablates, patches or applies SAE
features, and no operation sequence is compared scientifically.

* A classifier produces a prediction; an *operation* modifies the residual stream. Only operations appear here.
* A ``pre_intervention`` capture before operation ``k`` may already contain the effects of operations ``0..k-1``.
  :meth:`InterventionCaptureContext.prior_operations` makes that explicit; such an activation is never "natural".
* Token-level intervention experiments (the separate team's inserted-text studies) keep their own provenance
  (``contracts/reasoning_source.py``, D-118/D-126) and are unaffected.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field, JsonValue, model_validator

from ..storage.ids import artifact_id
from .base import ContractModel, Record, register_record
from .collection import ATT_PATTERN
from .common import NonNegStrictInt, RecordProvenance, Sha256Hex
from .positions import PositionSet

ICTX_PATTERN = r"^ictx_[0-9a-f]{24}$"


class InterventionOperation(ContractModel):
    application_index: NonNegStrictInt               # global order of application within the attempt
    operation_id: str = Field(min_length=1)
    operation_kind: str = Field(min_length=1)        # free label (e.g. "residual_addition"); no algorithm implied
    artifact_id: Optional[str] = None                # direction / probe / SAE artifact the operation uses
    artifact_kind: Optional[Literal["probe_coefficient_direction", "contrastive_direction", "random_direction",
                                    "sae_feature", "other"]] = None
    layer: NonNegStrictInt
    logical_positions: PositionSet                   # positions the operation acts on (logical coordinates)
    strength: Optional[float] = None                 # None = not applicable / not set
    config_sha256: Optional[Sha256Hex] = None
    parameters: dict[str, JsonValue] = {}

    @model_validator(mode="after")
    def _check(self) -> "InterventionOperation":
        if (self.artifact_id is None) != (self.artifact_kind is None):
            raise ValueError("an artifact is named together with its kind")
        return self


class CapturePointSpec(ContractModel):
    capture_point: Literal["pre_intervention", "post_intervention"]
    application_index: NonNegStrictInt               # the operation the capture is relative to
    layer: NonNegStrictInt


def intervention_context_id(attempt_id: str, operations: list[InterventionOperation]) -> str:
    return artifact_id("intervention_context", {
        "attempt": attempt_id,
        "operations": [[o.application_index, o.operation_id, o.layer, o.logical_positions.digest()]
                       for o in sorted(operations, key=lambda o: o.application_index)]})


@register_record
class InterventionCaptureContext(Record):
    schema_name: Literal["intervention_capture_context"] = "intervention_capture_context"
    schema_version: Literal[1] = 1

    context_id: str = Field(pattern=ICTX_PATTERN)
    attempt_id: str = Field(pattern=ATT_PATTERN)
    execution_kind: Literal["natural", "intervention"]
    operations: list[InterventionOperation] = []
    capture_points: list[CapturePointSpec] = []
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "InterventionCaptureContext":
        if (self.execution_kind == "natural") != (not self.operations):
            raise ValueError("natural execution has no operations; intervention execution has at least one")
        order = sorted(o.application_index for o in self.operations)
        if order != list(range(len(order))):
            raise ValueError("application indices are unique and contiguous from 0 (explicit order)")
        known = set(order)
        for cp in self.capture_points:
            if cp.application_index not in known:
                raise ValueError(f"capture point refers to unknown operation {cp.application_index}")
        if self.context_id != intervention_context_id(self.attempt_id, self.operations):
            raise ValueError("context_id must be derived from the attempt and its operations")
        return self

    def operation(self, application_index: int) -> InterventionOperation:
        return next(o for o in self.operations if o.application_index == application_index)

    def prior_operations(self, application_index: int) -> list[InterventionOperation]:
        """Operations applied before ``application_index``: their effects may already be present in a
        pre-intervention capture of that operation."""
        return sorted((o for o in self.operations if o.application_index < application_index),
                      key=lambda o: o.application_index)

    def is_unaffected_before(self, application_index: int) -> bool:
        """True only if nothing was applied before this operation (necessary for treating a pre-intervention
        capture as unaffected by *earlier* interventions; it is still not a natural-generation activation)."""
        return not self.prior_operations(application_index)
