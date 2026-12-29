"""Settings of the V0 pipeline (``configs/dedup/v0_pipeline.yaml``). A value that nobody approved is ``null`` and stays a blocker.

Each stage is keyed only by the settings that decide its content, so that changing an unrelated one repeats nothing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import Field, model_validator

from ...config.schema import StrictModel
from ...storage.ids import content_digest

TOP_K = [10, 25, 50, 100]
THRESHOLDS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]


class EmbeddingCfg(StrictModel):
    model: str
    revision: Optional[str]
    representation: Literal["dense"] = "dense"                                   # no sparse and no ColBERT heads (SR1)
    dimension: int = Field(ge=1)
    max_input_tokens: int = Field(ge=1)                                          # of the embedding tokenizer; unrelated to the 4,096 tokens of a generation prompt
    max_input_tokens_basis: Literal["assumption", "synthetic", "verified"]
    shard_rows: int = Field(8192, ge=1)
    batch_size: int = Field(64, ge=1)


class SearchCfg(StrictModel):
    query_block: int = Field(512, ge=1)
    reference_block: int = Field(8192, ge=1)
    device: str = "cpu"
    # Identity of a report that shows equal decisions on the real accelerator. Without it the search refuses any device but the CPU (SR11).
    accelerator_equivalence_evidence: Optional[str] = None


class SelectedCell(StrictModel):
    top_k: int = Field(ge=1)
    threshold: float = Field(gt=0, lt=1)


class RecoveryCfg(StrictModel):
    enabled: bool = True
    max_neighbors_per_query: int = Field(5000, ge=1)
    queries_per_unit: int = Field(64, ge=1)


class RetrievalCfg(StrictModel):
    top_k: list[int]
    thresholds: list[float]
    selected: Optional[SelectedCell] = None                                      # nothing is selected before a qualification
    recovery: RecoveryCfg = RecoveryCfg()

    @model_validator(mode="after")
    def _grid(self) -> "RetrievalCfg":
        for name in ("top_k", "thresholds"):
            v = getattr(self, name)
            if not v or v != sorted(set(v)):
                raise ValueError(f"{name} must be strictly increasing")
        if any(not 0 < t < 1 for t in self.thresholds) or self.top_k[0] < 1:
            raise ValueError("thresholds lie in (0, 1) and capacities are positive")
        if self.selected and (self.selected.top_k not in self.top_k or self.selected.threshold not in self.thresholds):
            raise ValueError("the selected combination is not one of the evaluation grid")
        return self


class Capabilities(StrictModel):
    """What the request may contain. A setting that is not listed as supported is never sent (VE10)."""

    structured_outputs: bool
    reasoning_effort: Optional[str] = None                                       # null: the field is not sent
    temperature: Optional[float] = None                                          # null: the field is not sent
    basis: Literal["assumption", "synthetic", "verified"]


class Prices(StrictModel):
    """USD per million tokens. For planning only."""

    input: float = Field(ge=0)
    output: float = Field(ge=0)
    basis: Literal["planning_assumption", "synthetic", "verified"]


class VerifierCfg(StrictModel):
    provider: str
    model: str
    route: Literal["external_batch", "self_hosted"]
    snapshot: Optional[str] = None                                               # an immutable revision; null: a mutable alias, tied to one campaign
    returned_models: list[str] = Field([], max_length=1)                         # the one name under which the provider reports the model, if it is not ``model``
    max_output_tokens: int = Field(ge=1)
    max_input_tokens: int = Field(ge=1)
    capabilities: Capabilities
    prices: Optional[Prices] = None
    accepted: Literal[False] = False                                             # no verifier is accepted by a configuration


class BatchLimits(StrictModel):
    """Limits of the Batch interface as they are believed to be; nobody asked the provider."""

    version: str
    basis: Literal["assumption", "synthetic", "verified"]
    endpoint: Literal["/v1/chat/completions"] = "/v1/chat/completions"
    completion_window: str = "24h"
    max_requests: int = Field(ge=1)
    max_file_bytes: int = Field(ge=1)
    max_enqueued_input_tokens: Optional[int] = Field(None, ge=1)
    characters_per_token: float = Field(gt=0)                                    # for estimates before anything was measured


class SystematicFailure(StrictModel):
    """When unresolved pairs stop being local exceptions and say that the verifier does not work (a global blocker)."""

    min_pairs: int = Field(ge=1)
    max_unresolved_fraction: float = Field(ge=0, le=1)


class VerificationCfg(StrictModel):
    primary: str
    escalation: list[str] = []
    fallback: list[str] = []                                                     # self-hosted; interfaces only
    verifiers: dict[str, VerifierCfg]
    max_attempts: int = Field(3, ge=1)                                           # requests per pair and verifier, not counting reconciled ones
    batch: BatchLimits
    systematic_failure: Optional[SystematicFailure] = None                       # null: undecided, blocks a scientific release

    @model_validator(mode="after")
    def _known(self) -> "VerificationCfg":
        chain = [self.primary, *self.escalation, *self.fallback]
        if len(chain) != len(set(chain)) or set(chain) != set(self.verifiers):
            raise ValueError("every verifier has exactly one role")
        return self

    @property
    def chain(self) -> list[str]:
        return [self.primary, *self.escalation]


class ReleaseCfg(StrictModel):
    representative_policy: Literal["approved-natural-wording-v1"] = "approved-natural-wording-v1"
    seed: int = 20261225
    exclusion_policy: Literal["conservative-closure-v1"] = "conservative-closure-v1"


class QualificationCfg(StrictModel):
    seed: int = 20261225
    queries: int = Field(1000, ge=1)
    nested_index_sizes: list[int]


class V0PipelineConfig(StrictModel):
    schema_version: Literal[1]
    config_status: Literal["draft", "test"]                                      # an approved production configuration does not exist
    embedding: EmbeddingCfg
    search: SearchCfg
    retrieval: RetrievalCfg
    verification: VerificationCfg
    release: ReleaseCfg = ReleaseCfg()
    qualification: QualificationCfg

    def deciding_sha256(self) -> str:
        """Identity of the settings that decide the content of a release. Sizes of shards, batches and units decide nothing and stay outside, also in :meth:`.pipeline.Run.settled`."""
        d = self.model_dump(mode="json", include={"embedding", "retrieval", "verification", "release"})
        del d["embedding"]["shard_rows"], d["embedding"]["batch_size"], d["retrieval"]["recovery"]["queries_per_unit"]
        return content_digest(d)

    def key(self, *parts: str) -> str:
        d = self.model_dump(mode="json")
        return content_digest({p: d[p] for p in parts})


def load_pipeline_config(path: Path) -> V0PipelineConfig:
    from ...config.loader import parse_config

    return parse_config(Path(path), V0PipelineConfig)


def open_decisions(cfg: V0PipelineConfig) -> list[str]:
    """What has to be decided or measured before a scientific run could be considered."""
    out: list[str] = []

    def check(bad: Any, text: str) -> None:
        if bad:
            out.append(text)

    check(cfg.config_status != "test", "the pipeline configuration is a draft")
    check(cfg.retrieval.selected is None, "no retrieval capacity and threshold are selected (needs a retrieval qualification)")
    check(cfg.embedding.max_input_tokens_basis == "assumption", "the input limit of the embedding model was not verified with its tokenizer")
    check(cfg.verification.systematic_failure is None, "no limit separates local unresolved pairs from a failure of the verifier")
    check(cfg.verification.batch.basis == "assumption", "the limits of the Batch interface are assumptions")
    check(any(v.capabilities.basis == "assumption" for v in cfg.verification.verifiers.values()), "the capabilities of the verifier models are assumptions")
    check(cfg.search.accelerator_equivalence_evidence is None, "equal decisions of the search on a real accelerator are not established")
    out.append("no relationship verifier is accepted (needs a frozen acceptance evaluation)")
    return out
