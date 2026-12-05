"""Shared discovery-pool contracts (M1; D-133 to D-137).

Identity layers, each with its own identifier kind:

* **source record** - an upstream row (:class:`~selfcorr.contracts.problem.ProblemRecord`, ``prob_…``). Unchanged.
* **canonical question** (:class:`CanonicalQuestion`, ``cq_…``) - one approved *mathematical-equivalence* identity
  with every source membership and original variant preserved.
* **leakage group** (:class:`LeakageGroup`, ``lgrp_…``) - an *allocation constraint*: distinct canonical questions
  that must never be separated across incompatible research roles. Membership does not mean equivalence.
* **relationship evidence** (:class:`QuestionRelationship`, ``qrel_…``) - one pairwise record keeping mathematical
  equivalence and leakage relevance as two separate judgements. A retrieval score is candidate evidence only.
* **deduplication release** (:class:`DedupReleaseManifest`, ``drel_…``) - the versioned population manifest that
  research-role assignment (``contracts/roles.py``) must reference (Q5).

Nothing here canonicalizes, verifies, groups or resolves references; those algorithms are M2. Cross-record
invariants that a single record cannot establish are checked by the ``check_*`` functions at the end of the module.
"""

from __future__ import annotations

import hashlib
import re
from typing import Iterable, Literal, Mapping, Optional, Sequence, Union

from pydantic import Field, JsonValue, model_validator

from ..errors import SchemaError
from ..storage.ids import artifact_id, canonical_json, content_digest
from .base import ContractModel, Record, register_record
from .common import DatasetId, NonNegStrictInt, PosStrictInt, ProblemId, RecordProvenance, Sha256Hex, StrictBool

CQ_PATTERN = r"^cq_[0-9a-f]{24}$"
LG_PATTERN = r"^lgrp_[0-9a-f]{24}$"
QREL_PATTERN = r"^qrel_[0-9a-f]{24}$"
DREL_PATTERN = r"^drel_[0-9a-f]{24}$"

# The owner-approved scientific definition (Q4), recorded verbatim in docs/RESEARCH_DECISIONS.md D-135.
LEAKAGE_RELEVANCE_DEFINITION_VERSION = "leakage-relevance-v1"
LEAKAGE_RELEVANCE_DEFINITION = (
    "Two questions are leakage-relevant when they are mathematically equivalent, share a known problem-specific "
    "derivation, or share sufficiently distinctive problem-specific information or solution structure that their "
    "separation across research roles could compromise the independence of experimental evaluation. Shared "
    "mathematical concepts, standard solution procedures, and general semantic similarity are insufficient on their "
    "own to establish leakage relevance."
)
# Allowed bases mirror the definition. There is deliberately no basis for shared concepts, standard procedures or
# semantic similarity: those cannot establish leakage relevance on their own.
LeakageBasis = Literal["mathematical_equivalence", "shared_problem_specific_derivation",
                       "shared_distinctive_information_or_structure"]


def canonical_question_id(member_source_record_ids: Iterable[str]) -> str:
    """Deterministic from the sorted member source records; independent of releases and storage locations."""
    return artifact_id("canonical_question", {"members": sorted(set(member_source_record_ids))})


def leakage_group_id(member_canonical_question_ids: Iterable[str]) -> str:
    return artifact_id("leakage_group", {"members": sorted(set(member_canonical_question_ids))})


def population_digest(ids: Iterable[str]) -> str:
    """SHA-256 over the sorted, de-duplicated identifiers of a population."""
    return content_digest({"ids": sorted(set(ids))})


# -- source membership and references ------------------------------------------------------------------------------


class SourceMembership(ContractModel):
    """One upstream source record belonging to a canonical question. Missing upstream metadata stays ``None``."""

    source_record_id: ProblemId
    dataset_id: DatasetId
    dataset_revision: str = Field(min_length=1)
    source_config: Optional[str] = None
    source_split: Optional[str] = None
    original_row_id: str = Field(min_length=1)
    question_sha256: Sha256Hex                       # exact original wording (contracts.problem.question_digest)
    question_text: Optional[str] = None              # optional copy; when present it must hash to question_sha256
    reference_answer: Optional[str] = None
    reference_solution_available: Optional[StrictBool] = None   # None = unknown
    difficulty: Optional[float] = None               # source-native value, never normalized here
    difficulty_scale: Optional[str] = None
    domain: list[str] = []
    license: Optional[str] = None                    # SPDX id or None = unknown
    redistribution: Literal["permitted", "restricted", "prohibited", "unknown"] = "unknown"
    answer_verification: Optional[str] = None        # e.g. AnswerCheck.status of the source record
    protected: StrictBool

    @model_validator(mode="after")
    def _check(self) -> "SourceMembership":
        if self.difficulty is not None and not self.difficulty_scale:
            raise ValueError("difficulty needs its source scale (values are never normalized silently)")
        if self.question_text is not None and \
                hashlib.sha256(self.question_text.encode("utf-8")).hexdigest() != self.question_sha256:
            raise ValueError("question_text does not match question_sha256")
        return self


class ReferenceClaim(ContractModel):
    """What one source claims as reference answer; never a verified fact by itself."""

    source_record_id: ProblemId
    answer: Optional[str] = None
    solution_available: Optional[StrictBool] = None
    reliability: Literal["source_reported", "model_generated", "majority_vote", "unknown"] = "unknown"


class AgreementEvidence(ContractModel):
    method: str = Field(min_length=1)                # e.g. "math-verify==0.9.0 pairwise equivalence"
    detail: str = ""
    evidence_ref: Optional[str] = None


class ReferenceResolution(ContractModel):
    """An independent resolution of a disagreement (decision record, not a default)."""

    resolved_answer: str = Field(min_length=1)
    method: str = Field(min_length=1)
    decided_by: str = Field(min_length=1)
    evidence_ref: str = Field(min_length=1)
    policy_id: str = Field(min_length=1)


ReferenceAgreement = Literal["no_reference", "single_claim", "verified_agreement", "known_disagreement",
                             "unresolved_disagreement", "independently_resolved", "not_assessed"]


class ReferenceAnswerSet(ContractModel):
    """All reference claims of a canonical question. No field selects 'the first answer'."""

    claims: list[ReferenceClaim] = []
    agreement: ReferenceAgreement
    agreement_evidence: Optional[AgreementEvidence] = None
    resolution: Optional[ReferenceResolution] = None
    quarantine: Literal["not_quarantined", "quarantined"] = "not_quarantined"
    quarantine_reason: Optional[str] = None

    @model_validator(mode="after")
    def _check(self) -> "ReferenceAnswerSet":
        answered = [c for c in self.claims if c.answer is not None]
        ids = [c.source_record_id for c in self.claims]
        if len(ids) != len(set(ids)):
            raise ValueError("one reference claim per source record")
        a = self.agreement
        if a == "no_reference" and answered:
            raise ValueError("no_reference with answer claims present")
        if a == "single_claim" and len(answered) != 1:
            raise ValueError("single_claim needs exactly one answer claim")
        if a in ("verified_agreement", "known_disagreement", "unresolved_disagreement", "independently_resolved") \
                and len(answered) < 2:
            raise ValueError(f"{a} needs at least two answer claims")
        if a in ("verified_agreement", "known_disagreement") and self.agreement_evidence is None:
            raise ValueError(f"{a} needs agreement evidence (method and detail)")
        if (a == "independently_resolved") != (self.resolution is not None):
            raise ValueError("a resolution is recorded exactly for independently_resolved disagreements")
        if a == "unresolved_disagreement" and self.quarantine != "quarantined":
            raise ValueError("an unresolved reference disagreement must be quarantined")
        if (self.quarantine == "quarantined") != bool(self.quarantine_reason):
            raise ValueError("quarantine needs a reason (and only quarantine has one)")
        return self

    @property
    def has_disagreement(self) -> bool:
        return self.agreement in ("known_disagreement", "unresolved_disagreement", "independently_resolved")


# -- canonical questions --------------------------------------------------------------------------------------------


class CanonicalWording(ContractModel):
    """The exact wording that would be supplied to the subject model, traceable to a member and a version."""

    source_record_id: ProblemId                      # the member whose original wording is used
    question_sha256: Sha256Hex
    selection_rule_id: str = Field(min_length=1)
    wording_version: PosStrictInt = 1
    supersedes_question_sha256: Optional[Sha256Hex] = None   # previous wording when wording_version > 1

    @model_validator(mode="after")
    def _check(self) -> "CanonicalWording":
        if (self.wording_version > 1) != (self.supersedes_question_sha256 is not None):
            raise ValueError("a changed wording (version > 1) must name the wording it supersedes")
        return self


@register_record
class CanonicalQuestion(Record):
    schema_name: Literal["canonical_question"] = "canonical_question"
    schema_version: Literal[1] = 1

    canonical_question_id: str = Field(pattern=CQ_PATTERN)
    dedup_release_id: str = Field(pattern=DREL_PATTERN)
    members: list[SourceMembership] = Field(min_length=1)
    wording: CanonicalWording
    equivalence_relationship_ids: list[str] = []     # verified 'equivalent' evidence linking the members
    leakage_group_id: str = Field(pattern=LG_PATTERN)
    protected_overlap: StrictBool                    # any member from a protected evaluation source
    references: ReferenceAnswerSet
    pool_status: Literal["eligible", "quarantined", "excluded", "pending_review"]
    status_reasons: list[str] = []
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "CanonicalQuestion":
        ids = [m.source_record_id for m in self.members]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate source membership")
        expected = canonical_question_id(ids)
        if self.canonical_question_id != expected:
            raise ValueError(f"canonical_question_id must be derived from the member source records ({expected})")
        member = next((m for m in self.members if m.source_record_id == self.wording.source_record_id), None)
        if member is None:
            raise ValueError("the canonical wording must come from a member source record")
        if member.question_sha256 != self.wording.question_sha256:
            raise ValueError("canonical wording hash differs from the member's original wording")
        if len(self.members) > 1 and not self.equivalence_relationship_ids:
            raise ValueError("several members need recorded equivalence evidence (equivalence_relationship_ids)")
        if self.protected_overlap != any(m.protected for m in self.members):
            raise ValueError("protected_overlap must equal 'any member is protected' (derived, never declared)")
        if self.protected_overlap and self.pool_status == "eligible":
            raise ValueError("a question overlapping protected evaluation data is never discovery-eligible")
        if self.pool_status != "eligible" and not self.status_reasons:
            raise ValueError("quarantined, excluded and pending questions need a reason")
        claim_ids = {c.source_record_id for c in self.references.claims}
        if not claim_ids <= set(ids):
            raise ValueError("reference claims must come from member source records")
        if self.references.quarantine == "quarantined" and self.pool_status == "eligible":
            raise ValueError("a question with quarantined references cannot be eligible")
        return self


# -- relationships --------------------------------------------------------------------------------------------------


class RetrievalEvidence(ContractModel):
    """Candidate-generation evidence (exact hash, MinHash, embedding, template). Never a verdict."""

    method: Literal["exact_normalized", "minhash", "semantic_embedding", "template_group", "metadata", "other"]
    score: Optional[float] = None
    config_id: str = Field(min_length=1)


class VerificationEvidence(ContractModel):
    method: Literal["exact_normalized_identity", "equivalence_judge", "human_review", "rule", "source_metadata"]
    verifier_id: str = Field(min_length=1)            # judge model id / reviewer id / rule id
    verifier_revision: Optional[str] = None
    backend: Optional[str] = None                     # judge serving backend (Q1: backend-independent, recorded)
    precision: Optional[str] = None
    config_sha256: Optional[Sha256Hex] = None         # prompt + decoding + parser identity
    raw_verdict_ref: Optional[str] = None
    notes: str = ""
    # M2.1 (D2 / D-178): how the leakage verdict was obtained. "derived_from_equivalence": it follows logically from
    # an accepted verified equivalence (Q4: equivalent questions are leakage-relevant); it is not a separate empirical
    # assessment. None = not stated (historical records).
    leakage_assessment: Optional[Literal["assessed", "derived_from_equivalence"]] = None


SubjectKind = Literal["source_record", "canonical_question"]


@register_record
class QuestionRelationship(Record):
    """Pairwise relationship evidence: mathematical equivalence and leakage relevance are separate judgements."""

    schema_name: Literal["question_relationship"] = "question_relationship"
    schema_version: Literal[1] = 1

    relationship_id: str = Field(pattern=QREL_PATTERN)
    subject_kind: SubjectKind
    subject_a: str = Field(min_length=1)
    subject_b: str = Field(min_length=1)
    status: Literal["candidate", "verified", "uncertain"]
    equivalence: Literal["equivalent", "not_equivalent", "uncertain", "not_assessed"]
    leakage_relevance: Literal["leakage_relevant", "not_leakage_relevant", "uncertain", "not_assessed"]
    leakage_basis: list[LeakageBasis] = []
    definition_version: Literal["leakage-relevance-v1"] = LEAKAGE_RELEVANCE_DEFINITION_VERSION
    candidate_evidence: list[RetrievalEvidence] = []
    verification: Optional[VerificationEvidence] = None
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "QuestionRelationship":
        prefix = "prob_" if self.subject_kind == "source_record" else "cq_"
        for s in (self.subject_a, self.subject_b):
            if not s.startswith(prefix):
                raise ValueError(f"{self.subject_kind} relationships relate {prefix}… identifiers")
        if not self.subject_a < self.subject_b:
            raise ValueError("subjects must be distinct and ordered (subject_a < subject_b)")
        expected = relationship_id(self.subject_kind, self.subject_a, self.subject_b, self.verification,
                                   status=self.status, equivalence=self.equivalence,
                                   leakage_relevance=self.leakage_relevance, leakage_basis=self.leakage_basis,
                                   candidate_evidence=self.candidate_evidence)
        if self.relationship_id != expected:
            raise ValueError(f"relationship_id must be derived from the pair and its verification ({expected})")
        if self.status == "candidate":
            if self.verification is not None:
                raise ValueError("a candidate relationship has no verification (a retrieval score is not a verdict)")
            if self.equivalence != "not_assessed" or self.leakage_relevance != "not_assessed":
                raise ValueError("a candidate relationship carries no equivalence or leakage verdict")
            if not self.candidate_evidence:
                raise ValueError("a candidate relationship needs its retrieval evidence")
        else:
            if self.verification is None:
                raise ValueError(f"a {self.status} relationship needs verification evidence")
            if "not_assessed" in (self.equivalence, self.leakage_relevance):
                raise ValueError("a verified or uncertain relationship assesses both equivalence and leakage relevance")
            uncertain = "uncertain" in (self.equivalence, self.leakage_relevance)
            if (self.status == "uncertain") != uncertain:
                raise ValueError("status 'uncertain' exactly when a verdict is uncertain")
        if self.equivalence == "equivalent" and self.leakage_relevance != "leakage_relevant":
            raise ValueError("mathematically equivalent questions are leakage-relevant by definition (D-135)")
        if (self.leakage_relevance == "leakage_relevant") != bool(self.leakage_basis):
            raise ValueError("leakage-relevant relationships state their basis (and only they do)")
        if ("mathematical_equivalence" in self.leakage_basis) != (self.equivalence == "equivalent"):
            raise ValueError("the basis 'mathematical_equivalence' applies exactly to equivalent questions")
        if len(set(self.leakage_basis)) != len(self.leakage_basis):
            raise ValueError("duplicate leakage basis")
        if self.verification is not None and self.verification.leakage_assessment == "derived_from_equivalence" and (
                self.status != "verified" or self.equivalence != "equivalent"
                or self.leakage_basis != ["mathematical_equivalence"]):
            raise ValueError("leakage relevance can be derived only from a verified equivalence (D-178)")
        return self

    @property
    def is_verified_equivalence(self) -> bool:
        return self.status == "verified" and self.equivalence == "equivalent"

    @property
    def is_verified_leakage_relevance(self) -> bool:
        return self.status == "verified" and self.leakage_relevance == "leakage_relevant"


def relationship_id(subject_kind: str, a: str, b: str, verification: Optional[VerificationEvidence], *,
                    status: str, equivalence: str, leakage_relevance: str, leakage_basis: Sequence[str] = (),
                    candidate_evidence: Sequence["RetrievalEvidence"] = (),
                    definition_version: str = LEAKAGE_RELEVANCE_DEFINITION_VERSION) -> str:
    """Binds the pair, both verdicts, their basis, the evidence and the definition version (M1.1: a verdict can no
    longer change under an unchanged identifier)."""
    first, second = sorted((a, b))
    return artifact_id("question_relationship", {
        "kind": subject_kind, "a": first, "b": second, "status": status, "equivalence": equivalence,
        "leakage": leakage_relevance, "basis": sorted(leakage_basis), "definition": definition_version,
        "verification": None if verification is None else verification.model_dump(mode="json"),
        "candidates": sorted(content_digest(c.model_dump(mode="json")) for c in candidate_evidence)})


# -- leakage groups -------------------------------------------------------------------------------------------------


@register_record
class LeakageGroup(Record):
    """An allocation constraint over distinct canonical questions; never an equivalence claim."""

    schema_name: Literal["leakage_group"] = "leakage_group"
    schema_version: Literal[1] = 1

    leakage_group_id: str = Field(pattern=LG_PATTERN)
    dedup_release_id: str = Field(pattern=DREL_PATTERN)
    members: list[str] = Field(min_length=1)          # canonical question ids
    justification_relationship_ids: list[str] = []
    protected: StrictBool
    protected_sources: list[DatasetId] = []
    grouping_method_id: str = Field(min_length=1)     # M2 implementation identity (not a scientific definition)
    definition_version: Literal["leakage-relevance-v1"] = LEAKAGE_RELEVANCE_DEFINITION_VERSION
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "LeakageGroup":
        if any(not re.fullmatch(CQ_PATTERN, m) for m in self.members):
            raise ValueError("leakage group members are canonical question ids")
        if len(set(self.members)) != len(self.members) or self.members != sorted(self.members):
            raise ValueError("members must be unique and sorted")
        if self.leakage_group_id != leakage_group_id(self.members):
            raise ValueError("leakage_group_id must be derived from its members")
        if len(self.members) > 1 and not self.justification_relationship_ids:
            raise ValueError("a multi-question group needs relationship evidence justifying it")
        if self.protected != bool(self.protected_sources):
            raise ValueError("a protected group lists its protected sources (and only it does)")
        return self


# -- deduplication release manifest ---------------------------------------------------------------------------------


class SourceInventoryEntry(ContractModel):
    dataset_id: DatasetId
    dataset_revision: Optional[str] = None
    dataset_role: str = Field(min_length=1)
    protected: StrictBool
    included: StrictBool
    records: Optional[NonNegStrictInt] = None
    prepared_manifest_sha256: Optional[Sha256Hex] = None
    exclusion_reason: Optional[str] = None

    @model_validator(mode="after")
    def _check(self) -> "SourceInventoryEntry":
        if self.included == bool(self.exclusion_reason):
            raise ValueError("excluded sources (only) state why")
        if self.included and (self.dataset_revision is None or self.prepared_manifest_sha256 is None):
            raise ValueError("an included source names its revision and prepared manifest")
        return self


class PopulationDigest(ContractModel):
    """Identifier digest plus (M1.1) a digest of the complete released record contents. The identifier digest alone
    does not establish the integrity of the underlying records."""

    count: NonNegStrictInt
    ids_sha256: Sha256Hex
    content_sha256: Optional[Sha256Hex] = None


def population_content_digest(records: Sequence[Record]) -> str:
    """SHA-256 over the complete contents of the records (sorted canonical JSON). The records' back-reference to
    their release (``dedup_release_id``) is excluded: the release identity is derived from this digest, so including
    it would be circular."""
    return content_digest({"records": sorted(
        canonical_json(r.model_dump(mode="json", exclude={"dedup_release_id"})) for r in records)})


class ProtectedScreening(ContractModel):
    status: Literal["complete", "incomplete", "not_run"]
    protected_datasets: list[DatasetId] = []
    overlapping_canonical_questions: Optional[NonNegStrictInt] = None


@register_record
class DedupReleaseManifest(Record):
    schema_name: Literal["dedup_release_manifest"] = "dedup_release_manifest"
    schema_version: Literal[1] = 1

    release_id: str = Field(pattern=DREL_PATTERN)
    release_kind: Literal["scientific", "infrastructure_test"]
    completeness: Literal["complete", "incomplete"]
    validation_state: Literal["draft", "validated", "rejected"]
    engine_id: str = Field(min_length=1)               # implementation identity (M2)
    dedup_config_sha256: Sha256Hex
    relationship_definition_version: Literal["leakage-relevance-v1"] = LEAKAGE_RELEVANCE_DEFINITION_VERSION
    source_inventory: list[SourceInventoryEntry] = Field(min_length=1)
    canonical_questions: PopulationDigest
    leakage_groups: PopulationDigest
    relationships: PopulationDigest
    protected_screening: ProtectedScreening
    reference_status_counts: dict[ReferenceAgreement, NonNegStrictInt] = {}
    unresolved_records: PopulationDigest
    blockers: list[str] = []
    details: dict[str, JsonValue] = {}
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "DedupReleaseManifest":
        ns = self.provenance.namespace
        if (ns != "scientific" or self.provenance.synthetic) and self.release_kind == "scientific":
            raise ValueError("test-namespace or synthetic releases are infrastructure_test releases")
        ds = [s.dataset_id for s in self.source_inventory]
        if len(ds) != len(set(ds)):
            raise ValueError("each source appears once in the inventory")
        if self.completeness == "complete":
            if self.blockers:
                raise ValueError("a complete release has no blockers")
            if self.protected_screening.status != "complete":
                raise ValueError("a complete release needs complete protected-overlap screening")
            missing = sorted({s.dataset_id for s in self.source_inventory if s.protected and not s.included})
            if missing:
                raise ValueError(f"protected evaluation sources {missing} must be screened in a complete release")
            if self.unresolved_records.count:
                raise ValueError("unresolved records block a complete release")
            if self.release_kind == "scientific" and any(
                    d.content_sha256 is None for d in (self.canonical_questions, self.leakage_groups,
                                                       self.relationships)):
                raise ValueError("a complete scientific release binds the content digests of its records")
        elif not self.blockers:
            raise ValueError("an incomplete release lists its blockers")
        if self.validation_state == "validated" and self.completeness != "complete":
            raise ValueError("only a complete release can be validated")

        expected = dedup_release_id(self.engine_id, self.dedup_config_sha256, self.source_inventory,
                                    self.canonical_questions, self.leakage_groups, self.relationships)
        if self.release_id != expected:
            raise ValueError(f"release_id must be derived from the release content ({expected})")
        return self

    @property
    def is_complete_scientific_release(self) -> bool:
        return (self.release_kind == "scientific" and self.completeness == "complete"
                and self.validation_state == "validated" and self.provenance.namespace == "scientific"
                and not self.provenance.synthetic)


def dedup_release_id(engine_id: str, dedup_config_sha256: str, inventory: Sequence[SourceInventoryEntry],
                     questions: PopulationDigest, groups: PopulationDigest, relationships: PopulationDigest) -> str:
    """Content-bound: the same engine, configuration, inputs and populations always give the same release id."""
    return artifact_id("dedup_release", {
        "engine": engine_id, "config": dedup_config_sha256,
        "inventory": sorted([s.dataset_id, s.dataset_revision, s.prepared_manifest_sha256, s.included]
                            for s in inventory),
        "questions": [questions.ids_sha256, questions.content_sha256], "groups": [groups.ids_sha256, groups.content_sha256],
        "relationships": [relationships.ids_sha256, relationships.content_sha256]})


# -- cross-record validators ----------------------------------------------------------------------------------------


def _connected(nodes: Sequence[str], edges: Iterable[tuple[str, str]]) -> bool:
    parent = {n: n for n in nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        if a in parent and b in parent:
            parent[find(a)] = find(b)
    return len({find(n) for n in nodes}) <= 1


def _index(records, key: str) -> Mapping:
    """Accept a pre-built ``{id: record}`` mapping (M2: the release validator indexes once, keeping validation
    linear in release size) or any iterable of records."""
    return records if isinstance(records, Mapping) else {getattr(r, key): r for r in records}


def check_canonical_question_evidence(question: CanonicalQuestion,
                                      relationships: Union[Iterable[QuestionRelationship],
                                                           Mapping[str, QuestionRelationship]]) -> None:
    """Every member must be linked to the others by *verified equivalence* between source records; candidate
    retrieval scores, uncertain verdicts and leakage-only relationships never merge questions."""
    by_id = _index(relationships, "relationship_id")
    members = [m.source_record_id for m in question.members]
    edges = []
    for rid in question.equivalence_relationship_ids:
        rel = by_id.get(rid)
        if rel is None:
            raise SchemaError(f"{question.canonical_question_id}: unknown relationship {rid}")
        if rel.subject_kind != "source_record" or not rel.is_verified_equivalence:
            raise SchemaError(f"{question.canonical_question_id}: {rid} is not a verified equivalence between source "
                              f"records ({rel.status}, {rel.equivalence})")
        if {rel.subject_a, rel.subject_b} - set(members):
            raise SchemaError(f"{question.canonical_question_id}: {rid} relates a non-member")
        edges.append((rel.subject_a, rel.subject_b))
    if not _connected(members, edges):
        raise SchemaError(f"{question.canonical_question_id}: members are not connected by verified equivalence")


def check_leakage_group(group: LeakageGroup,
                        questions: Union[Iterable[CanonicalQuestion], Mapping[str, CanonicalQuestion]],
                        relationships: Union[Iterable[QuestionRelationship],
                                             Mapping[str, QuestionRelationship]]) -> None:
    by_q = _index(questions, "canonical_question_id")
    by_r = _index(relationships, "relationship_id")
    for m in group.members:
        q = by_q.get(m)
        if q is None:
            raise SchemaError(f"{group.leakage_group_id}: unknown member {m}")
        if q.leakage_group_id != group.leakage_group_id:
            raise SchemaError(f"{group.leakage_group_id}: member {m} names group {q.leakage_group_id}")
        if q.dedup_release_id != group.dedup_release_id:
            raise SchemaError(f"{group.leakage_group_id}: member {m} belongs to another release")
    edges = []
    for rid in group.justification_relationship_ids:
        rel = by_r.get(rid)
        if rel is None:
            raise SchemaError(f"{group.leakage_group_id}: unknown relationship {rid}")
        if rel.subject_kind != "canonical_question" or not rel.is_verified_leakage_relevance:
            raise SchemaError(f"{group.leakage_group_id}: {rid} is not verified leakage relevance between canonical "
                              f"questions")
        edges.append((rel.subject_a, rel.subject_b))
    if not _connected(group.members, edges):
        raise SchemaError(f"{group.leakage_group_id}: members are not connected by verified leakage relevance")
    protected = any(by_q[m].protected_overlap for m in group.members)
    if protected != group.protected:
        raise SchemaError(f"{group.leakage_group_id}: protected flag must equal 'any member overlaps protected data'")
    sources = sorted({mem.dataset_id for m in group.members for mem in by_q[m].members if mem.protected})
    if sorted(set(group.protected_sources)) != sources:
        raise SchemaError(f"{group.leakage_group_id}: protected_sources {group.protected_sources} differ from the "
                          f"protected member sources {sources}")


def check_dedup_release(release: DedupReleaseManifest, questions: Sequence[CanonicalQuestion],
                        groups: Sequence[LeakageGroup], relationships: Sequence[QuestionRelationship]) -> None:
    """Complete release-level validation boundary (M1.1). Composes the per-record evidence validators and adds the
    global properties no single record can establish:

    * duplicates, exact population coverage and identifier/content digests (contents, not only identifier lists);
    * one leakage group per canonical question, no extraneous group members, no source record in two questions;
    * every question's equivalence evidence and every group's leakage justification (existing helpers);
    * no verified leakage-relevant relationship across two groups; no verified equivalence across two questions;
    * relationship endpoints and evidence references resolve inside the release;
    * protection derived consistently (members -> questions -> groups -> screening count; inventory flags);
    * reference states and unresolved records consistent with eligibility and the manifest counts;
    * one namespace, and no synthetic record in a scientific release.
    """
    rid = release.release_id
    q_ids = [q.canonical_question_id for q in questions]
    g_ids = [g.leakage_group_id for g in groups]
    r_ids = [r.relationship_id for r in relationships]
    for label, ids, records, digest in (("canonical_questions", q_ids, questions, release.canonical_questions),
                                        ("leakage_groups", g_ids, groups, release.leakage_groups),
                                        ("relationships", r_ids, relationships, release.relationships)):
        if len(ids) != len(set(ids)):
            raise SchemaError(f"{rid}: duplicate {label}")
        if digest.count != len(ids) or digest.ids_sha256 != population_digest(ids):
            raise SchemaError(f"{rid}: {label} digest does not match the supplied records")
        if digest.content_sha256 is not None and digest.content_sha256 != population_content_digest(records):
            raise SchemaError(f"{rid}: {label} contents differ from the released content digest")
    wrong = sorted({x.dedup_release_id for x in [*questions, *groups]} - {rid})
    if wrong:
        raise SchemaError(f"{rid}: records from other releases {wrong}")
    namespaces = {(x.provenance.namespace, x.provenance.synthetic) for x in [*questions, *groups, *relationships]}
    if any(ns != release.provenance.namespace for ns, _ in namespaces):
        raise SchemaError(f"{rid}: records from another namespace than the release")
    if release.release_kind == "scientific" and any(syn for _, syn in namespaces):
        raise SchemaError(f"{rid}: a scientific release contains synthetic records")
    # coverage and membership
    by_q = {q.canonical_question_id: q for q in questions}
    membership: dict[str, str] = {}
    for g in groups:
        for m in g.members:
            if m not in by_q:
                raise SchemaError(f"{g.leakage_group_id}: member {m} is not a canonical question of the release")
            if m in membership:
                raise SchemaError(f"{m} belongs to two leakage groups ({membership[m]}, {g.leakage_group_id})")
            membership[m] = g.leakage_group_id
    for q in questions:
        if membership.get(q.canonical_question_id) != q.leakage_group_id:
            raise SchemaError(f"{q.canonical_question_id}: not listed in its leakage group {q.leakage_group_id}")
    source_owner: dict[str, str] = {}
    for q in questions:
        for mem in q.members:
            other = source_owner.setdefault(mem.source_record_id, q.canonical_question_id)
            if other != q.canonical_question_id:
                raise SchemaError(f"source record {mem.source_record_id} belongs to two canonical questions "
                                  f"({other}, {q.canonical_question_id})")
    # per-record evidence (existing helpers, given pre-built indexes: linear instead of quadratic, M2)
    by_rel = {r.relationship_id: r for r in relationships}
    for q in questions:
        check_canonical_question_evidence(q, by_rel)
    for g in groups:
        check_leakage_group(g, by_q, by_rel)
    # global relationship consistency
    for r in relationships:
        if r.subject_kind == "canonical_question":
            ends = [r.subject_a, r.subject_b]
            if any(e not in by_q for e in ends):
                raise SchemaError(f"{r.relationship_id}: endpoint outside the release")
            qa, qb = (by_q[e] for e in ends)
            if r.is_verified_equivalence:
                raise SchemaError(f"{r.relationship_id}: two canonical questions verified as equivalent must be one "
                                  "canonical question")
        else:
            if r.subject_a not in source_owner or r.subject_b not in source_owner:
                raise SchemaError(f"{r.relationship_id}: endpoint is not a member source record of the release")
            qa, qb = by_q[source_owner[r.subject_a]], by_q[source_owner[r.subject_b]]
            if r.is_verified_equivalence and qa.canonical_question_id != qb.canonical_question_id:
                raise SchemaError(f"{r.relationship_id}: verified equivalent source records sit in different canonical "
                                  "questions")
        if r.is_verified_leakage_relevance and qa.leakage_group_id != qb.leakage_group_id:
            raise SchemaError(f"{r.relationship_id}: verified leakage-relevant questions {qa.canonical_question_id} "
                              f"and {qb.canonical_question_id} are in different leakage groups")
        # M2 runtime-integration strengthening (D-166 follow-up): evidence the release cannot ignore.
        if r.status in ("candidate", "uncertain") and "eligible" in (qa.pool_status, qb.pool_status):
            raise SchemaError(f"{r.relationship_id}: unresolved ({r.status}) relationship evidence touches an eligible "
                              "canonical question; unresolved required verification fails closed")
        if r.status == "verified" and r.equivalence == "not_equivalent" and \
                qa.canonical_question_id == qb.canonical_question_id:
            if qa.pool_status != "pending_review" or not any(
                    s.startswith("inconsistent_equivalence_evidence") and r.relationship_id in s
                    for s in qa.status_reasons):
                raise SchemaError(f"{r.relationship_id}: verified not-equivalent members inside one canonical question "
                                  "must be recorded as inconsistent equivalence evidence (pending review)")
        if r.subject_kind == "canonical_question" and r.verification is not None and \
                r.verification.method == "rule" and r.verification.verifier_id.startswith("lift-source-relationship"):
            src = by_rel.get(r.verification.raw_verdict_ref or "")
            if src is None or src.subject_kind != "source_record" or not src.is_verified_leakage_relevance or \
                    src.equivalence != r.equivalence or \
                    {source_owner.get(src.subject_a), source_owner.get(src.subject_b)} != {r.subject_a, r.subject_b}:
                raise SchemaError(f"{r.relationship_id}: lifted canonical relationship does not reference a matching "
                                  "verified source-record relationship of this release")
    # protection and inventory
    inventory = {s.dataset_id: s for s in release.source_inventory}
    for q in questions:
        for mem in q.members:
            inv = inventory.get(mem.dataset_id)
            if inv is None or not inv.included:
                raise SchemaError(f"{q.canonical_question_id}: source {mem.dataset_id} is not an included source")
            if inv.protected != mem.protected or inv.dataset_revision != mem.dataset_revision:
                raise SchemaError(f"{q.canonical_question_id}: membership {mem.source_record_id} disagrees with the "
                                  "inventory (protection or revision)")
    overlap = sum(1 for q in questions if q.protected_overlap)
    screened = release.protected_screening.overlapping_canonical_questions
    if screened is not None and screened != overlap:
        raise SchemaError(f"{rid}: protected screening reports {screened} overlapping questions, records show {overlap}")
    # references and unresolved records
    counts: dict[str, int] = {}
    for q in questions:
        counts[q.references.agreement] = counts.get(q.references.agreement, 0) + 1
    if release.reference_status_counts and dict(release.reference_status_counts) != counts:
        raise SchemaError(f"{rid}: reference status counts {dict(release.reference_status_counts)} differ from the "
                          f"records {counts}")
    unresolved = [q.canonical_question_id for q in questions if q.pool_status == "pending_review"]
    if release.unresolved_records.count != len(unresolved) or \
            release.unresolved_records.ids_sha256 != population_digest(unresolved):
        raise SchemaError(f"{rid}: unresolved-record digest differs from the pending records")
