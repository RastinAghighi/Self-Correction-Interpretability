"""Generation traces: the exact token-level record of one sampled reasoning trace.

Exact prompt and generated token ids are mandatory because activation replay must re-feed the identical sequence;
re-tokenizing text is not equivalent (boundary merges, special tokens). ``generated_token_ids`` are exactly the
ids the backend returned for this sequence (including the EOS token when the backend returns it, never padding).

Schema history
--------------
* v1 (Stage 1): ids, token ids, text, sampling, seed, backend, precision, termination, runtime, error.
* v2 (Stage 4): source data (experiment, dataset revision and split, duplicate group), rendered prompt text and
  template hash, effective sampling settings and seed, device, EOS flag, raw backend stop reason, serving context,
  batch size, library versions and synthetic fixture id. v1 records migrate with the new fields unknown.

M1 (2026-12-05): ``GenerationTrace`` v2 stays the contract of the **legacy** writer (``generation/collection.py``)
until the atomic M3 writer migration. The revised trace contract is the additive
:class:`~selfcorr.contracts.reasoning_trace.ReasoningTrace` (canonical question, collection assignment, attempt,
capture references, emitted/processed accounting, standard and extended views). Legacy records convert through
``reasoning_trace.from_legacy_generation_trace`` with every new fact marked unknown (D-158).
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field, JsonValue, model_validator

from ..storage.ids import trace_id as compute_trace_id
from .base import Record, register_migration, register_record
from .common import (
    DatasetId,
    NonNegStrictInt,
    PosStrictInt,
    Precision,
    ProblemId,
    RecordProvenance,
    SamplingParams,
    Sha256Hex,
    StrictBool,
    TokenId,
    TraceId,
    ensure_scientific_model_pins,
)

Termination = Literal["eos", "stop_sequence", "max_new_tokens", "context_limit", "error"]
TRUNCATING_TERMINATIONS = frozenset({"max_new_tokens", "context_limit"})
SeedScope = Literal["request", "batch", "per_question_stream"]   # M3: one generator per question
DISCOVERY_SPLITS = ("train", "validation", "test")


def check_generation_consistency(t) -> None:
    """Token, termination and synthetic-marking rules shared by ``GenerationTrace`` and the revised
    ``ReasoningTrace`` (``contracts/reasoning_trace.py``). Raises ValueError (inside pydantic validators)."""
    if t.generation_length != len(t.generated_token_ids):
        raise ValueError(
            f"generation_length {t.generation_length} != len(generated_token_ids) {len(t.generated_token_ids)}"
        )
    if t.generation_length > t.sampling.max_new_tokens:
        raise ValueError("generation_length exceeds sampling.max_new_tokens")
    if t.truncated != (t.termination in TRUNCATING_TERMINATIONS):
        raise ValueError("truncated must be true exactly when termination is max_new_tokens or context_limit")
    if t.termination == "max_new_tokens" and t.generation_length != t.sampling.max_new_tokens:
        raise ValueError("termination max_new_tokens requires generation_length == sampling.max_new_tokens")
    if (t.termination == "error") != (t.error is not None):
        raise ValueError("error text must be present exactly when termination is 'error'")
    if t.eos_emitted != (t.termination == "eos"):
        raise ValueError("eos_emitted must be true exactly when termination is 'eos'")
    if t.max_context_tokens is not None and len(t.prompt_token_ids) + t.generation_length > t.max_context_tokens:
        raise ValueError("prompt + generated tokens exceed max_context_tokens")
    if t.backend == "scripted_fixture" and not t.provenance.synthetic:
        raise ValueError("scripted_fixture traces must be marked synthetic")
    if t.synthetic_fixture_id is not None and not t.provenance.synthetic:
        raise ValueError("traces built from synthetic fixtures must be marked synthetic")


@register_record
class GenerationTrace(Record):
    schema_name: Literal["generation_trace"] = "generation_trace"
    schema_version: Literal[2] = 2

    trace_id: TraceId
    problem_id: ProblemId
    experiment_id: Optional[str] = None
    dataset_id: Optional[DatasetId] = None
    dataset_revision: Optional[str] = None
    dataset_split: Optional[str] = None          # research split of the problem (from global dedup)
    duplicate_group_id: Optional[str] = None
    model_id: str = Field(min_length=1)
    model_revision: Optional[str]
    tokenizer_revision: Optional[str]
    prompt_template_id: str = Field(min_length=1)
    prompt_template_sha256: Optional[Sha256Hex] = None  # template definition + chat template
    prompt_text: Optional[str] = None                   # rendered prompt (for reading; never re-tokenized)
    prompt_token_ids: list[TokenId] = Field(min_length=1)
    generated_token_ids: list[TokenId]
    generated_text: str
    sampling: SamplingParams
    effective_sampling: dict[str, JsonValue] = {}       # every setting the backend actually used
    seed: NonNegStrictInt                               # requested
    effective_seed: Optional[NonNegStrictInt] = None    # what seeded the sampler for this sequence
    seed_scope: Optional[SeedScope] = None              # request: per-sequence seed; batch: shared by the batch
    sample_index: NonNegStrictInt
    backend: Literal["vllm", "hf_transformers", "scripted_fixture"]
    precision: Precision
    device: Optional[str] = None
    batch_size: Optional[PosStrictInt] = None
    max_context_tokens: Optional[PosStrictInt] = None   # serving limit (prompt + output)
    generation_length: NonNegStrictInt
    termination: Termination
    eos_emitted: StrictBool = False
    stop_reason: Optional[str] = None                   # raw backend value, e.g. vLLM finish/stop reason
    truncated: StrictBool
    runtime_seconds: Optional[float] = Field(default=None, ge=0)
    error: Optional[str] = None
    library_versions: dict[str, str] = {}
    synthetic_fixture_id: Optional[str] = None
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check_consistency(self) -> "GenerationTrace":
        expected_id = compute_trace_id(self.problem_id, self.model_revision, self.prompt_template_id,
                                       self.sampling.model_dump(mode="json"), self.seed, self.sample_index)
        if self.trace_id != expected_id:
            raise ValueError(f"trace_id {self.trace_id} does not match its generation fields (expected {expected_id})")
        check_generation_consistency(self)
        namespace = self.provenance.namespace
        if namespace == "scientific":
            if self.backend == "scripted_fixture":
                raise ValueError("scientific traces must come from a real generation backend")
            missing = [name for name in ("dataset_id", "dataset_revision", "duplicate_group_id", "effective_seed",
                                         "prompt_template_sha256", "device") if getattr(self, name) is None]
            if missing:
                raise ValueError(f"scientific traces require {missing}")
            if self.dataset_split not in DISCOVERY_SPLITS:
                raise ValueError(f"scientific traces need a research split {DISCOVERY_SPLITS}, got {self.dataset_split!r}")
        ensure_scientific_model_pins(
            namespace, model_revision=self.model_revision, tokenizer_revision=self.tokenizer_revision
        )
        return self

    @property
    def full_token_ids(self) -> list[int]:
        """The exact sequence for teacher-forced replay: prompt ids followed by the generated ids."""
        return [*self.prompt_token_ids, *self.generated_token_ids]


@register_migration("generation_trace", 1)
def _trace_v1_to_v2(data: dict) -> dict:
    """v1 -> v2: new provenance fields unknown; the EOS flag follows the v1 termination."""
    return {**data, "schema_version": 2, "eos_emitted": data.get("termination") == "eos"}
