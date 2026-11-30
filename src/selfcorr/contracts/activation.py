"""Activation records: one block of stored activations for one trace, one layer and one hook site.

Position convention: ``token_positions`` index the full replayed sequence ``prompt_token_ids + generated_token_ids``
(0-based). The activation at position p is the hook-site output for input token p. Extraction positions themselves
are OPEN (D-021); ``position_labels`` carry whatever labelling scheme is eventually chosen.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field, model_validator

from .base import Record, register_record
from .common import (
    ActivationId,
    HookSite,
    NonNegStrictInt,
    PosStrictInt,
    Precision,
    RecordProvenance,
    Sha256Hex,
    StorageRef,
    StrictBool,
    StrictInt,
    TraceId,
    ensure_scientific_model_pins,
)


@register_record
class ActivationRecord(Record):
    schema_name: Literal["activation"] = "activation"
    schema_version: Literal[1] = 1

    activation_id: ActivationId
    trace_id: TraceId
    model_id: str = Field(min_length=1)
    model_revision: Optional[str]
    layer_index: NonNegStrictInt
    num_layers: PosStrictInt
    hook_site: HookSite
    hidden_size: PosStrictInt
    sequence_length: PosStrictInt
    # Number of tokens actually fed to the model for this block. With causal attention a full-sequence forward
    # does not leak future tokens into position p, but the value is recorded so replays can be compared exactly.
    forward_context_tokens: PosStrictInt
    attention: Literal["causal"] = "causal"
    token_positions: list[NonNegStrictInt] = Field(min_length=1)
    position_labels: list[str]
    event_id: Optional[str] = None
    event_relative_positions: Optional[list[Optional[StrictInt]]] = None
    missing_mask: list[StrictBool]
    extraction_config_id: str = Field(min_length=1)
    source_precision: Precision
    stored_precision: Precision
    shape: list[PosStrictInt] = Field(min_length=2, max_length=2)
    storage: StorageRef
    checksum_sha256: Sha256Hex
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "ActivationRecord":
        n = len(self.token_positions)
        if self.layer_index >= self.num_layers:
            raise ValueError(f"layer_index {self.layer_index} out of range for {self.num_layers} layers")
        if len(set(self.token_positions)) != n:
            raise ValueError("token_positions must be unique")
        if len(self.position_labels) != n or len(self.missing_mask) != n:
            raise ValueError("position_labels and missing_mask must have one entry per token position")
        if self.event_relative_positions is not None and len(self.event_relative_positions) != n:
            raise ValueError("event_relative_positions must have one entry per token position")
        if self.event_relative_positions is not None and self.event_id is None:
            raise ValueError("event_relative_positions require an event_id")
        present = [p for p, missing in zip(self.token_positions, self.missing_mask) if not missing]
        if any(p >= self.sequence_length for p in present):
            raise ValueError("a present token position lies beyond sequence_length")
        if present and self.forward_context_tokens < max(present) + 1:
            raise ValueError("forward_context_tokens must cover every present position")
        if self.forward_context_tokens > self.sequence_length:
            raise ValueError("forward_context_tokens cannot exceed sequence_length")
        if self.shape != [n, self.hidden_size]:
            raise ValueError(f"shape {self.shape} must be [len(token_positions), hidden_size] = {[n, self.hidden_size]}")
        if self.storage.backend == "inline_test" and not self.provenance.synthetic:
            raise ValueError("inline_test storage is only allowed for synthetic records")
        ensure_scientific_model_pins(self.provenance.namespace, model_revision=self.model_revision)
        return self
