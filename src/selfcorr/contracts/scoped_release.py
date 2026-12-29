"""Release contract with accounted unresolved relationships (GD-I2, GR14-GR18; refines D-172).

``dedup_release_manifest`` (v1) keeps its meaning: complete means that nothing at all is unresolved. This is another contract with another name. A release
of it states two things separately:

* the *processing evidence*, which may hold unresolved relationships, each of them listed, and
* the *retained population*, which is complete only because everything that an unresolved relationship, an open reference, an incomplete search or a protected
  question could affect was excluded together with its whole leakage group.

Nothing here is an approval. ``scientifically_approved`` can only be false, and the open requirements travel with the release."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field, JsonValue, model_validator

from ..storage.ids import artifact_id
from .base import ContractModel, Record, register_record
from .common import NonNegStrictInt, RecordProvenance, Sha256Hex
from .pool import DREL_PATTERN, LEAKAGE_RELEVANCE_DEFINITION_VERSION, ProtectedScreening, ReferenceAgreement, SourceInventoryEntry

CONTRACT = "conservative-exclusion-v1"
POPULATIONS = ("canonical_questions", "leakage_groups", "relationships", "retained", "exclusions", "unresolved", "gaps", "restrictions")
PROCESSING_STAGES = ("records", "vectors", "search", "recovery", "lexical", "pairs", "verdicts", "groups")


class Population(ContractModel):
    count: NonNegStrictInt
    content_sha256: Sha256Hex                         # canonical JSON lines in the order of their ids, without release id and provenance


class ProcessingEvidence(ContractModel):
    """What was processed, by content. Every stage of the run is bound with its seal."""

    inventory_sha256: Sha256Hex
    scope_id: str = Field(min_length=1)
    scope_sha256: Sha256Hex
    stages: dict[str, Sha256Hex]
    required_relationships: NonNegStrictInt
    unresolved_required_relationships: NonNegStrictInt
    deferred_protected_relationships: NonNegStrictInt
    # who had to be asked before a pair may stay open, and how many open pairs still are single exceptions (GR17)
    verifier_chain: list[str] = Field(min_length=1)
    verifier_fallback: list[str]
    systematic_failure_min_pairs: int = Field(ge=1)
    systematic_failure_max_fraction: float = Field(ge=0, le=1)


class Lineage(ContractModel):
    """Earlier releases whose exposure still counts (D-183)."""

    previous_release_ids: list[str] = []
    exposure_sha256: Optional[Sha256Hex] = None
    questions_with_restrictions: NonNegStrictInt = 0

    @model_validator(mode="after")
    def _check(self) -> "Lineage":
        if bool(self.previous_release_ids) != (self.exposure_sha256 is not None):
            raise ValueError("a release with predecessors binds the record of their exposure (and only such a release)")
        if self.previous_release_ids != sorted(set(self.previous_release_ids)):
            raise ValueError("previous releases are sorted and unique")
        return self


@register_record
class ScopedReleaseManifest(Record):
    schema_name: Literal["scoped_dedup_release_manifest"] = "scoped_dedup_release_manifest"
    schema_version: Literal[1] = 1

    release_id: str = Field(pattern=DREL_PATTERN)
    contract: Literal["conservative-exclusion-v1"] = "conservative-exclusion-v1"
    release_kind: Literal["scientific", "infrastructure_test"]
    engine_id: str = Field(min_length=1)
    config_sha256: Sha256Hex
    relationship_definition_version: Literal["leakage-relevance-v1"] = LEAKAGE_RELEVANCE_DEFINITION_VERSION
    grouping_policy: str = Field(min_length=1)
    exclusion_policy: str = Field(min_length=1)
    representative_policy: str = Field(min_length=1)
    representative_seed: int
    processing: ProcessingEvidence
    source_inventory: list[SourceInventoryEntry] = Field(min_length=1)
    populations: dict[str, Population]
    status_counts: dict[str, NonNegStrictInt]
    protected_screening: ProtectedScreening
    reference_status_counts: dict[ReferenceAgreement, NonNegStrictInt]
    lineage: Lineage
    # the four statements below are independent of each other and of the structural validity that the loader establishes
    retained_population: Literal["complete_after_conservative_exclusion"] = "complete_after_conservative_exclusion"
    scientifically_qualified: Literal[False] = False
    scientifically_approved: Literal[False] = False
    open_requirements: list[str]
    limits: list[str] = Field(min_length=1)
    details: dict[str, JsonValue] = {}
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "ScopedReleaseManifest":
        if set(self.populations) != set(POPULATIONS):
            raise ValueError(f"the manifest binds exactly the populations {list(POPULATIONS)}")
        if (self.provenance.namespace != "scientific" or self.provenance.synthetic) and self.release_kind == "scientific":
            raise ValueError("test-namespace or synthetic releases are infrastructure_test releases")
        if self.release_kind == "scientific" and not self.open_requirements:
            raise ValueError("a scientific release of this version states what is not established")
        names = [s.dataset_id for s in self.source_inventory]
        if len(names) != len(set(names)):
            raise ValueError("each source appears once in the inventory")
        if self.protected_screening.status != "complete" or any(s.protected and not s.included for s in self.source_inventory):
            raise ValueError("a protected source that was not screened completely blocks the whole release")
        if set(self.protected_screening.protected_datasets) != {s.dataset_id for s in self.source_inventory if s.protected}:
            raise ValueError("the screening names other protected sources than the inventory")
        p = self.populations
        if sum(self.status_counts.values()) != p["canonical_questions"].count or self.status_counts.get("eligible", 0) != p["retained"].count or \
                p["retained"].count + p["exclusions"].count != p["canonical_questions"].count:
            raise ValueError("retained and excluded questions do not add up to all questions")
        if p["unresolved"].count != self.processing.unresolved_required_relationships + self.processing.deferred_protected_relationships:
            raise ValueError("every unresolved relationship is listed")
        if self.lineage.questions_with_restrictions != p["restrictions"].count:
            raise ValueError("the restrictions of earlier releases are listed")
        if self.release_id != self.derived_id():
            raise ValueError(f"release_id must be derived from the release content ({self.derived_id()})")
        return self

    def derived_id(self) -> str:
        return scoped_release_id(self.model_dump(mode="json"))


def scoped_release_id(data: dict) -> str:
    """Content-bound and independent of time, place and run: provenance contributes its namespace only."""
    body = {k: v for k, v in data.items() if k not in ("release_id", "provenance", "details", "schema_name", "schema_version")}
    p = data["provenance"]
    return artifact_id("dedup_release", {**body, "namespace": p["namespace"], "synthetic": p["synthetic"]})
