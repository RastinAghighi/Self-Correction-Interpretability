"""Where a reasoning trace that enters annotation came from (Stage 5B).

Three origins are kept apart:

* ``natural_discovery``: a :class:`~selfcorr.contracts.trace.GenerationTrace` from the seven discovery experiments,
  generated without any intervention (D-036). Only these count toward the D-005 collection quotas.
* ``intervention``: a trace produced under a token-level reasoning intervention (for example periodic insertion or
  entropy-gated waiting, implemented by a separate team). It can be annotated with the same contracts, but its
  intervention provenance is preserved and it never enters the natural quotas.
* ``external``: an :class:`~selfcorr.contracts.external_annotation.ExternalAnnotationRecord` (PRM800K, ProcessBench,
  ReasoningFlow). External text is never presented as DeepSeek-8B output and has no subject-model token ids.

Intervention metadata is hidden from blinded human tasks (``annotation.human.tasks``); text that an intervention
inserted into the trace stays visible, because removing it would change the annotated text.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field, JsonValue, model_validator

from .base import ContractModel
from .common import NonNegStrictInt, PosStrictInt, TraceId

SourceKind = Literal["natural_discovery", "intervention", "external"]


class InsertedSpan(ContractModel):
    """Generated-text characters ``[char_start, char_end)`` inserted by the intervention (not sampled)."""

    char_start: NonNegStrictInt
    char_end: PosStrictInt

    @model_validator(mode="after")
    def _check(self) -> "InsertedSpan":
        if self.char_end <= self.char_start:
            raise ValueError("inserted spans are non-empty")
        return self


class InsertedTokenSpan(ContractModel):
    """Generated-token positions ``[token_start, token_end)`` that the intervention inserted, and their ids."""

    token_start: NonNegStrictInt
    token_end: PosStrictInt
    token_ids: Optional[list[NonNegStrictInt]] = None

    @model_validator(mode="after")
    def _check(self) -> "InsertedTokenSpan":
        if self.token_end <= self.token_start:
            raise ValueError("inserted token spans are non-empty")
        if self.token_ids is not None and len(self.token_ids) != self.token_end - self.token_start:
            raise ValueError("inserted token_ids must cover the token span exactly")
        return self


class InterventionProvenance(ContractModel):
    """Minimum intervention metadata (docs/INTERVENTION_RECORD_FORMAT.md). Stage 5C added the token-level fields;
    all are optional so Stage 5B records stay valid."""

    intervention_id: str = Field(min_length=1)
    condition: str = Field(min_length=1)            # e.g. "periodic_insertion", "entropy_gated_wait", "control"
    method: str = Field(min_length=1)
    parameters: dict[str, JsonValue] = {}
    implementation_repo: Optional[str] = None
    implementation_revision: Optional[str] = None
    paired_natural_trace_id: Optional[TraceId] = None
    inserted_spans: list[InsertedSpan] = []                 # generated-text characters
    inserted_token_spans: list[InsertedTokenSpan] = []      # generated-token positions (+ ids when available)
    generation_budget_tokens: Optional[PosStrictInt] = None
    frequency: dict[str, JsonValue] = {}                    # e.g. {"every_n_tokens": 256} or {"entropy_threshold": 2.5}
    model_id: Optional[str] = None
    model_revision: Optional[str] = None
    tokenizer_revision: Optional[str] = None

    @model_validator(mode="after")
    def _check_spans(self) -> "InterventionProvenance":
        if self.inserted_spans and self.inserted_token_spans and len(self.inserted_spans) != len(self.inserted_token_spans):
            raise ValueError("character and token inserted spans must correspond one to one")
        return self


class ReasoningSource(ContractModel):
    source_kind: SourceKind
    trace_id: Optional[TraceId] = None
    external_record_id: Optional[str] = None
    experiment_id: Optional[str] = None
    intervention: Optional[InterventionProvenance] = None

    @model_validator(mode="after")
    def _check(self) -> "ReasoningSource":
        if self.source_kind == "external":
            if self.external_record_id is None or self.trace_id is not None or self.intervention is not None:
                raise ValueError("external sources name an external_record_id only (no trace id, no intervention)")
        else:
            if self.trace_id is None or self.external_record_id is not None:
                raise ValueError(f"{self.source_kind} sources name a generation trace_id")
            if (self.source_kind == "intervention") != (self.intervention is not None):
                raise ValueError("intervention provenance is given exactly for intervention sources")
        return self

    @property
    def counts_toward_natural_quotas(self) -> bool:
        return self.source_kind == "natural_discovery"
