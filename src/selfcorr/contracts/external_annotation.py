"""External annotation records (Stage 5B, D-106, D-110): PRM800K, ProcessBench and ReasoningFlow items kept in
their *own* label schemes, with full source provenance.

Invariants enforced here:

* the reasoning text is external model output (``subject_model_generated`` is always ``False``) and there are no
  subject-model token ids: the record has no token fields at all (unknown fields are rejected);
* source segmentation is preserved (segments index the stored ``reasoning_text``; joined steps record the
  separator), and every source label keeps its original field name and value;
* every source label has at least one explicit, versioned mapping entry, including ``unmapped`` / ``unsupported``
  ones, so nothing is silently converted;
* labels distinguish ``annotated``, ``missing`` (the field exists but holds no value), ``unannotated`` (the source
  did not label it, e.g. PRM800K phase-2 steps after the first error) and ``flagged``;
* human versus automatic annotation is recorded per label and per record;
* ``counts_toward_quotas`` is always ``False``: external records never count toward the D-005 natural quotas.

Code licence, data licence and redistribution status are recorded separately: public access is not permission to
redistribute.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field, JsonValue, model_validator

from ..storage.ids import artifact_id
from .base import ContractModel, Record, register_record
from .common import NonNegStrictInt, PosStrictInt, RecordProvenance, Sha256Hex

ExternalResource = Literal["prm800k", "processbench", "reasoningflow", "spare"]
AnnotationMethod = Literal["human", "automatic", "mixed", "unknown"]
Redistribution = Literal["permitted_with_notice", "not_permitted", "unknown"]
LabelStatus = Literal["annotated", "missing", "unannotated", "flagged"]
MappingStatus = Literal["mapped", "partial", "unmapped", "unsupported"]
LabelTarget = Literal["segment", "segment_pair", "alternative_completion", "trace", "problem_node"]


class ExternalSourceRef(ContractModel):
    resource: ExternalResource
    adapter_version: str = Field(min_length=1)
    code_repo: str = Field(min_length=1)
    code_revision: Optional[str] = None            # 40-hex git commit of the code repository
    data_repo: str = Field(min_length=1)           # where the *data* lives (may differ from the code repository)
    data_revision: str = Field(min_length=1)       # data revision actually read (Hub commit or git commit)
    data_file: str = Field(min_length=1)
    data_file_sha256: Optional[Sha256Hex] = None   # of the local file actually read, when known
    source_split: str = Field(min_length=1)
    source_record_id: str = Field(min_length=1)
    record_locator: str = Field(min_length=1)      # e.g. "line:12" or "index:3"


class LicenseStatus(ContractModel):
    code_license: str = Field(min_length=1)
    data_license: str = Field(min_length=1)
    redistribution: Redistribution
    notes: str = ""


class ExternalSegment(ContractModel):
    index: NonNegStrictInt
    source_segment_id: str = Field(min_length=1)   # "step_3", "resp4", "paragraph_2"
    char_start: NonNegStrictInt
    char_end: PosStrictInt
    author: Literal["model", "human", "unknown"] = "model"


class AlternativeCompletion(ContractModel):
    """A candidate step the source labelled but which is not on the stored reasoning path (PRM800K)."""

    step_index: NonNegStrictInt
    completion_index: NonNegStrictInt
    text: str
    chosen: bool


class SourceLabel(ContractModel):
    label_id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    target: LabelTarget
    segment_index: Optional[NonNegStrictInt] = None
    target_segment_index: Optional[NonNegStrictInt] = None   # second endpoint of an edge label
    step_index: Optional[NonNegStrictInt] = None             # alternatives: source step
    completion_index: Optional[NonNegStrictInt] = None
    source_target: str = ""                                  # original ids, e.g. "resp4" or "ctx0->resp0"
    field: str = Field(min_length=1)                         # original field name
    value: JsonValue = None                                  # original value, unchanged
    status: LabelStatus
    method: AnnotationMethod
    annotator: Optional[str] = None                          # pseudonymous id as given by the source
    detail: str = ""

    @model_validator(mode="after")
    def _check(self) -> "SourceLabel":
        if self.target == "segment" and self.segment_index is None:
            raise ValueError(f"{self.label_id}: segment labels need segment_index")
        if self.target == "segment_pair" and (self.segment_index is None or self.target_segment_index is None):
            raise ValueError(f"{self.label_id}: segment_pair labels need both segment indices")
        if self.target == "alternative_completion" and (self.step_index is None or self.completion_index is None):
            raise ValueError(f"{self.label_id}: alternative labels need step_index and completion_index")
        if self.status == "missing" and self.value is not None:
            raise ValueError(f"{self.label_id}: a missing label holds no value")
        return self


class MappedLabel(ContractModel):
    source_label_id: str
    mapping_id: str = Field(min_length=1)
    mapping_version: str = Field(min_length=1)
    status: MappingStatus
    target: Optional[str] = None       # our concept, e.g. "step_invalid", "earliest_error_segment"
    limitations: list[str] = []

    @model_validator(mode="after")
    def _check(self) -> "MappedLabel":
        if (self.status in ("mapped", "partial")) != (self.target is not None):
            raise ValueError("mapped/partial entries name a target; unmapped/unsupported entries do not")
        if self.status == "partial" and not self.limitations:
            raise ValueError("partial mappings must state their limitations")
        return self


@register_record
class ExternalAnnotationRecord(Record):
    schema_name: Literal["external_annotation"] = "external_annotation"
    schema_version: Literal[1] = 1

    external_record_id: str = Field(pattern=r"^xann_[0-9a-f]{24}$")
    source: ExternalSourceRef
    license: LicenseStatus
    problem_text: str = Field(min_length=1)
    problem_group_key: Sha256Hex                  # normalized-problem hash (exact match only; not global dedup)
    source_problem_id: Optional[str] = None
    reference_answer: Optional[str] = None
    reference_solution: Optional[str] = None
    reference_source: Optional[str] = None
    source_model: Optional[str] = None            # generator named by the source; None = not stated
    subject_model_generated: Literal[False] = False
    reasoning_text: str = Field(min_length=1)
    text_reconstruction: Literal["source_text", "joined_steps"]
    join_separator: Optional[str] = None
    segmentation_origin: Literal["source"] = "source"
    segments: list[ExternalSegment] = Field(min_length=1)
    alternatives: list[AlternativeCompletion] = []
    domain: Optional[str] = None
    annotation_method: AnnotationMethod
    annotation_phase: Optional[str] = None
    source_labels: list[SourceLabel] = []
    label_mapping: list[MappedLabel] = []
    unmapped_fields: list[str] = []
    mapping_limitations: list[str] = []
    declared_protected_overlap: list[str] = []    # protected evaluation datasets the source split derives from
    source_metadata: dict[str, JsonValue] = {}
    counts_toward_quotas: Literal[False] = False
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "ExternalAnnotationRecord":
        expected = external_record_id(self.source.resource, self.source.data_revision, self.source.source_split,
                                      self.source.source_record_id)
        if self.external_record_id != expected:
            raise ValueError(f"external_record_id does not match its source fields (expected {expected})")
        if (self.text_reconstruction == "joined_steps") != (self.join_separator is not None):
            raise ValueError("join_separator is given exactly for joined steps")
        if [s.index for s in self.segments] != list(range(len(self.segments))):
            raise ValueError("segment indices must be 0..n-1 in order")
        pos = 0
        for s in self.segments:
            if s.char_start < pos or s.char_end <= s.char_start or s.char_end > len(self.reasoning_text):
                raise ValueError(f"segment {s.index} is out of order, empty or outside the reasoning text")
            pos = s.char_end
        if self.reference_solution is not None or self.reference_answer is not None:
            if not self.reference_source:
                raise ValueError("reference material needs its source")
        n = len(self.segments)
        ids = set()
        for lab in self.source_labels:
            if lab.label_id in ids:
                raise ValueError(f"duplicate label id {lab.label_id}")
            ids.add(lab.label_id)
            for idx in (lab.segment_index, lab.target_segment_index):
                if idx is not None and idx >= n:
                    raise ValueError(f"{lab.label_id}: segment index {idx} out of range")
        mapped = {m.source_label_id for m in self.label_mapping}
        if mapped - ids:
            raise ValueError(f"mappings reference unknown labels {sorted(mapped - ids)}")
        if ids - mapped:
            raise ValueError(f"every source label needs an explicit mapping entry; missing {sorted(ids - mapped)}")
        methods = {lab.method for lab in self.source_labels if lab.status != "missing" and lab.method != "unknown"}
        if self.annotation_method in ("human", "automatic") and methods - {self.annotation_method}:
            raise ValueError("record-level annotation_method contradicts its labels")
        if self.provenance.namespace == "scientific" and self.source.code_revision is None:
            raise ValueError("scientific external records need the pinned code revision")
        return self

    def segment_text(self, index: int) -> str:
        s = self.segments[index]
        return self.reasoning_text[s.char_start:s.char_end]


def external_record_id(resource: str, data_revision: str, source_split: str, source_record_id: str) -> str:
    return artifact_id("external_annotation", {"resource": resource, "data_revision": data_revision,
                                               "source_split": source_split, "source_record_id": source_record_id})
