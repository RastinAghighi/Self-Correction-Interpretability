"""Framework-independent consumption of the existing M6 SAE memberships (M7-D10; D-296; D-251, D-279, D-286).

Two scientific memberships stay independent:

* the natural training **complete-trace core** (:class:`~selfcorr.contracts.research.CompleteTraceCoreRecord`):
  sampling unit = trace; consumed as complete ordered processed-position trajectories ``0..processed-1``;
* the natural training **token reservoir** (:class:`~selfcorr.contracts.research.SaeReservoirRecord`): sampling unit =
  token position; consumed in its recorded priority order with its recorded inclusion probability.

Each reference keeps its trace and token identity and the member's exact original evidence (capture manifest, ORIGINAL
storage record, verification checkpoint). Raw original values are delivered (no classifier normalization is applied;
any computation dtype is explicit). No new SAE sampling authority is derived: membership comes only from the M6
records, never from P1-P5 labels, final correctness, event presence or judge selection - references carry no label.
Physical storage may be shared by overlapping memberships, but they are never concatenated, deduplicated or rebalanced
here: :func:`combine_memberships` refuses without an explicit, approved mixture and duplicate-handling policy (none
exists). No SAE is trained (refused by readiness).

M7.1 (C5, D-310): membership is never established by a caller's membership id or key digest. :func:`sae_view` and
:func:`sae_stream` both recompute the exact expected references from the authoritative M6 record (core: exactly the
selected traces in priority order, every processed position ``0..processed-1`` in order; reservoir: exactly the
recorded entries in priority order with their member evidence) and refuse any added, omitted, duplicated, reordered,
shifted or evidence-substituted reference. A reference key is bound to its trace and position (``trace@p``). The view
digest covers the COMPLETE reference content and the source record's member/entry digest. References keep the M6
member's ORIGINAL storage record; retrieval accepts it for a source-linked retained subset compared with that record
(:func:`~selfcorr.downstream.retrieval._record_identities`), within the subset's verified scope only.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Literal, Mapping, Optional, Sequence

from pydantic import Field, JsonValue, model_validator

from ..contracts.base import Record, register_record
from ..contracts.common import NonNegStrictInt, RecordProvenance, Sha256Hex
from ..contracts.purpose import require_same_scope
from ..errors import SafetyGateError
from ..storage.ids import artifact_id, content_digest
from .readiness import M7_AUTHORIZATION, Authorization, require_m7_operation
from .retrieval import RetrievalRequest
from .streaming import ActivationStream


class SaeConsumptionRefused(SafetyGateError):
    pass


@dataclass(frozen=True)
class SaeReference:
    key: str                         # "<trace_id>@<generated position>"
    trace_id: str
    generated_position: int
    capture_manifest_id: str
    storage_record_id: str           # record of the verified artifact (the M6 member's original record)
    verification_id: str
    prompt_token_count: Optional[int]
    membership: str                  # core_id or reservoir_id

    def __post_init__(self):
        if self.key != f"{self.trace_id}@{self.generated_position}":
            raise SaeConsumptionRefused(f"reference key {self.key!r} does not name its own coordinate "
                                        f"{self.trace_id}@{self.generated_position}")
        if self.generated_position < 0:
            raise SaeConsumptionRefused("negative generated position")


def references_digest(refs: Sequence[SaeReference]) -> str:
    """Digest of the COMPLETE reference content (coordinates and evidence), in order."""
    return content_digest([dataclasses.asdict(r) for r in refs])


def sae_request(ref: SaeReference) -> RetrievalRequest:
    return RetrievalRequest(key=ref.key, trace_id=ref.trace_id, generated_position=ref.generated_position,
                            capture_manifest_id=ref.capture_manifest_id, storage_record_id=ref.storage_record_id,
                            verification_id=ref.verification_id, prompt_token_count=ref.prompt_token_count)


@register_record
class SaeDatasetView(Record):
    schema_name: Literal["sae_dataset_view"] = "sae_dataset_view"
    schema_version: Literal[1] = 1

    view_id: str = Field(pattern=r"^dsae_[0-9a-f]{24}$")
    source_kind: Literal["complete_trace_core", "token_reservoir"]
    source_id: str
    sampling_unit: Literal["trace", "token_position"]
    layers: list[NonNegStrictInt]
    ordering: Literal["core_priority_then_position/1", "reservoir_priority/1"]
    references: NonNegStrictInt
    members: NonNegStrictInt
    membership_sha256: Sha256Hex                     # complete reference content (references_digest)
    source_members_sha256: Sha256Hex                 # the M6 record's members_sha256 / entries_sha256
    inclusion_probability: Optional[float] = None
    inclusion_note: str = ""
    exclusions: dict[str, JsonValue] = {}
    normalization: Literal["none"] = "none"
    representation_id: str
    authorization: Authorization = M7_AUTHORIZATION
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "SaeDatasetView":
        if self.view_id != _sae_view_id(self):
            raise ValueError("view_id is derived from the source membership, layers and representation")
        return self


def _sae_view_id(v) -> str:
    get = v.get if isinstance(v, dict) else (lambda k: getattr(v, k))
    return artifact_id("sae_dataset_view", {"source": get("source_id"), "source_members": get("source_members_sha256"),
                                            "layers": list(get("layers")), "rep": get("representation_id"),
                                            "members": get("membership_sha256"), "count": get("references")})


def _layers(selected: Optional[Sequence[int]], available: Sequence[int]) -> list[int]:
    Ls = list(available) if selected is None else [int(x) for x in selected]
    bad = sorted(set(Ls) - set(available))
    if bad:
        raise SaeConsumptionRefused(f"layers {bad} are not layers of the SAE membership {sorted(available)}")
    return Ls


def _expected_core(core, prompt_counts: Mapping[str, int]) -> list[SaeReference]:
    return [SaeReference(key=f"{m.trace_id}@{p}", trace_id=m.trace_id, generated_position=p,
                         capture_manifest_id=m.capture_manifest_id, storage_record_id=m.storage_record_id,
                         verification_id=m.verification_id, prompt_token_count=prompt_counts.get(m.trace_id),
                         membership=core.core_id) for m in core.members for p in range(m.processed_positions)]


def _expected_reservoir(res) -> list[SaeReference]:
    mem = {m.trace_id: m for m in res.members}
    out = []
    for e in res.entries:                              # recorded priority order (D-251)
        m = mem.get(e.trace_id)
        if m is None:
            raise SaeConsumptionRefused(f"reservoir entry {e.trace_id}@{e.position} has no member evidence")
        out.append(SaeReference(key=f"{e.trace_id}@{e.position}", trace_id=e.trace_id, generated_position=e.position,
                                capture_manifest_id=m.capture_manifest_id, storage_record_id=m.storage_record_id,
                                verification_id=m.verification_id, prompt_token_count=m.prompt_token_count,
                                membership=res.reservoir_id))
    return out


def check_membership(source, refs: Sequence[SaeReference]) -> list[SaeReference]:
    """``refs`` must be EXACTLY the references of the authoritative M6 ``source`` (content and order)."""
    source = type(source).model_validate(source.model_dump())          # the M6 record re-validated
    refs = list(refs)
    if getattr(source, "core_id", None) is not None:
        prompts = {}
        for r in refs:                                  # prompt length is evidence of the record (checked at retrieval)
            prompts.setdefault(r.trace_id, r.prompt_token_count)
        expected = _expected_core(source, prompts)
    else:
        expected = _expected_reservoir(source)
    if len(refs) != len(expected):
        raise SaeConsumptionRefused(f"{len(refs)} references for an SAE membership of {len(expected)} (added or "
                                    "omitted positions / entries)")
    for i, (a, b) in enumerate(zip(refs, expected)):
        if a != b:
            raise SaeConsumptionRefused(f"reference {i} ({a.key}) differs from the authoritative membership "
                                        f"({b.key}): reordered, shifted, duplicated or substituted evidence")
    if any(r.prompt_token_count is None for r in refs):
        raise SaeConsumptionRefused("every reference names its trace's prompt length (coordinate mapping)")
    return refs


def member_record(member, records_by_trace: Mapping[str, object]):
    """The ORIGINAL storage record of one SAE member (core or reservoir), re-validated and bound to the member's own
    evidence: same trace (the mapping key is never trusted), capture manifest and original storage-record identity
    (M7.1-R2, D-316). A source-linked retained subset is not a substitute here: the member names its ORIGINAL record,
    which supplies the prompt-coordinate offset and the processed-token accounting."""
    from ..contracts.activation_storage import ActivationStorageRecord

    rec = records_by_trace.get(member.trace_id)
    if not isinstance(rec, ActivationStorageRecord):
        raise SaeConsumptionRefused(f"{member.trace_id}: the member's original storage record was not supplied")
    try:
        rec = ActivationStorageRecord.model_validate(rec.model_dump())    # content-addressed: mutation is refused
    except ValueError as exc:
        raise SaeConsumptionRefused(f"{member.trace_id}: the supplied storage record fails its integrity check "
                                    f"({type(exc).__name__})") from None
    problems = [what for what, ok in (
        ("another trace", rec.trace_id == member.trace_id),
        ("another capture", rec.capture_manifest_id == member.capture_manifest_id),
        ("another storage record", rec.storage_record_id == member.storage_record_id)) if not ok]
    pc = getattr(member, "prompt_token_count", None)
    if pc is not None and rec.prompt_token_count != pc:
        problems.append("another prompt-coordinate offset")
    if problems:
        raise SaeConsumptionRefused(f"{member.trace_id}: the supplied record is not the member's original storage "
                                    "record (" + "; ".join(problems) + ")")
    return rec


def core_references(core, records_by_trace: Mapping[str, object]) -> list[SaeReference]:
    """Complete ordered processed-position traversal of every core member (priority order, then position). The core
    is re-validated and every record is bound to its member (:func:`member_record`)."""
    core = type(core).model_validate(core.model_dump())
    out = []
    for m in core.members:
        rec = member_record(m, records_by_trace)
        if rec.processed_generated_tokens != m.processed_positions:
            raise SaeConsumptionRefused(f"{m.trace_id}: processed positions differ from the core member's")
        out += [SaeReference(key=f"{m.trace_id}@{p}", trace_id=m.trace_id, generated_position=p,
                             capture_manifest_id=m.capture_manifest_id, storage_record_id=m.storage_record_id,
                             verification_id=m.verification_id, prompt_token_count=rec.prompt_token_count,
                             membership=core.core_id) for p in range(m.processed_positions)]
    return out


def reservoir_references(res, records_by_trace: Optional[Mapping[str, object]] = None) -> list[SaeReference]:
    """The recorded reservoir entries with their member evidence. The reservoir is re-validated; with
    ``records_by_trace`` every member is additionally bound to its original record (:func:`member_record`) and every
    entry must lie inside the processed positions of that record (M7.1-R2, D-316)."""
    res = type(res).model_validate(res.model_dump())
    refs = _expected_reservoir(res)
    if records_by_trace is not None:
        recs = {m.trace_id: member_record(m, records_by_trace) for m in res.members}
        for r in refs:
            if r.generated_position >= recs[r.trace_id].processed_generated_tokens:
                raise SaeConsumptionRefused(f"reservoir entry {r.key} lies beyond the record's processed positions")
    return refs


def sae_view(source, refs: Sequence[SaeReference], representation, *, provenance: RecordProvenance) -> SaeDatasetView:
    require_m7_operation("offline_sae_consumption", provenance=provenance)
    require_same_scope(source, provenance, "an SAE view")
    core = getattr(source, "core_id", None)
    Ls = _layers(representation.layers, source.layers)
    if representation.computation_dtype not in ("native", "float32", "float64"):
        raise SaeConsumptionRefused("unknown computation dtype")
    if any(r.membership != (core or source.reservoir_id) for r in refs):
        raise SaeConsumptionRefused("references of another membership")
    refs = check_membership(source, refs)
    if core is not None:
        excl = {k: len(v) for k, v in source.exclusions.items()}
        excl.update({"frame_traces": source.frame_traces, "eligible_traces": source.eligible_traces})
    else:
        excl = {"unavailable_positions": source.unavailable_positions,
                "traces_without_available_positions": len(source.traces_without_available_positions),
                "candidates_seen": source.candidates_seen}
    data = dict(source_kind="complete_trace_core" if core else "token_reservoir",
                source_id=core or source.reservoir_id, sampling_unit="trace" if core else "token_position",
                layers=Ls, ordering="core_priority_then_position/1" if core else "reservoir_priority/1",
                references=len(refs), members=len(source.members), membership_sha256=references_digest(refs),
                source_members_sha256=source.members_sha256 if core else source.entries_sha256,
                inclusion_probability=source.inclusion_probability, inclusion_note=source.inclusion_note,
                exclusions=excl, representation_id=representation.representation_id)
    return SaeDatasetView(view_id=_sae_view_id(data), provenance=provenance, **data)


def sae_stream(view: SaeDatasetView, refs: Sequence[SaeReference], retriever, *, source, batch_size: int,
               max_batch_payload_bytes: Optional[int] = None) -> ActivationStream:
    """Bounded raw-activation stream over ONE SAE membership in its recorded order (no labels, no weights, no
    normalization). The membership is re-validated against the authoritative M6 ``source`` at consumption."""
    from .ordering import SEQUENTIAL

    require_m7_operation("offline_sae_consumption", provenance=view.provenance)
    view = type(view).model_validate(view.model_dump())
    if retriever.rep.representation_id != view.representation_id:
        raise SaeConsumptionRefused("the retriever delivers another representation")
    if view.source_id != (getattr(source, "core_id", None) or getattr(source, "reservoir_id", None)) or \
            view.source_members_sha256 != (source.members_sha256 if getattr(source, "core_id", None)
                                           else source.entries_sha256):
        raise SaeConsumptionRefused("the SAE view belongs to another (or a changed) M6 membership record")
    refs = check_membership(source, refs)
    if references_digest(refs) != view.membership_sha256 or len(refs) != view.references:
        raise SaeConsumptionRefused("references differ from the frozen SAE membership")
    if tuple(retriever.rep.layers) != tuple(view.layers):
        raise SaeConsumptionRefused("the retriever's layers differ from the SAE view's")
    return ActivationStream(list(refs), retriever, batch_size=batch_size, ordering=SEQUENTIAL,
                            population_id=view.source_id, membership_sha256=view.membership_sha256,
                            identity={"sae_view": view.view_id}, weights=None, with_labels=False,
                            max_batch_payload_bytes=max_batch_payload_bytes, request_fn=sae_request)


def membership_overlap(a: Sequence[SaeReference], b: Sequence[SaeReference]) -> dict:
    """Descriptive overlap of two memberships (shared coordinates may share physical storage)."""
    ka, kb = {r.key for r in a}, {r.key for r in b}
    return {"a": len(ka), "b": len(kb), "shared_coordinates": len(ka & kb),
            "shared_traces": len({r.trace_id for r in a} & {r.trace_id for r in b})}


def combine_memberships(*views, mixture_policy=None, duplicate_policy=None):
    """Refused: a combined SAE population needs an explicit, approved mixture and duplicate-handling policy."""
    raise SaeConsumptionRefused("core and reservoir memberships stay independent: no approved mixture ratio or "
                                "duplicate-handling policy exists (mixture experiments are deferred, D-159)")
