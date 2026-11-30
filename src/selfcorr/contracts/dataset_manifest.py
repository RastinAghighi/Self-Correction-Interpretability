"""Dataset preparation manifest: what was prepared, from where, how, and whether it is complete and cleared."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import Field, JsonValue, field_validator, model_validator

from .base import ContractModel, Record, register_record
from .common import DatasetId, NonNegStrictInt, RecordProvenance, Sha256Hex, StrictBool, portable_relpath


class ShardEntry(ContractModel):
    relpath: str
    sha256: Sha256Hex
    records: NonNegStrictInt
    bytes: NonNegStrictInt

    @field_validator("relpath")
    @classmethod
    def _portable(cls, value: str) -> str:
        return portable_relpath(value)


@register_record
class DatasetManifest(Record):
    schema_name: Literal["dataset_manifest"] = "dataset_manifest"
    schema_version: Literal[1] = 1

    dataset_id: DatasetId
    dataset_role: str
    protected: StrictBool
    adapter: str
    adapter_version: str
    source_kind: Literal["huggingface", "procedural"]
    repo_id: Optional[str]
    revision: str
    data_origin: Literal["upstream", "upstream_snapshot", "fixture", "procedural"]
    mode: Literal["sample", "full"]
    strategy: Literal["head", "spread", "all"]
    seed: NonNegStrictInt
    limit_per_split: Optional[NonNegStrictInt]
    status: Literal["incomplete", "complete"]
    # Discovery data is NEVER cleared for research generation before the Stage 3 global deduplication gate.
    research_clearance: Literal["not_cleared_pending_dedup", "protected_eval_only"]
    revision_verified: StrictBool
    created_at: datetime
    shards: list[ShardEntry] = []
    counts: dict[str, NonNegStrictInt] = {}
    splits: dict[str, JsonValue] = {}
    stats: dict[str, JsonValue] = {}
    downloaded_bytes: NonNegStrictInt = 0
    requests: NonNegStrictInt = 0
    skipped_columns: list[str] = []
    dataset_config_sha256: Optional[Sha256Hex] = None
    provenance: RecordProvenance
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> "DatasetManifest":
        if self.protected != (self.research_clearance == "protected_eval_only"):
            raise ValueError("protected datasets are 'protected_eval_only'; discovery datasets 'not_cleared_pending_dedup'")
        if self.data_origin == "fixture" and not self.provenance.synthetic:
            raise ValueError("fixture-derived manifests must be marked synthetic")
        if self.data_origin != "fixture" and self.provenance.synthetic:
            raise ValueError("synthetic provenance is only allowed for fixture data (no synthetic fallback)")
        if self.data_origin in ("upstream", "upstream_snapshot") and not self.revision_verified:
            raise ValueError("upstream-derived manifests require a verified source revision")
        if self.mode == "full" and self.data_origin == "upstream":
            raise ValueError("full preparation reads a provisioned snapshot, never live bounded reads")
        if self.status == "complete" and sum(s.records for s in self.shards) != sum(self.counts.values()):
            raise ValueError("shard record counts do not match eligibility counts")
        return self
