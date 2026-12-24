"""Typed temporal windows and read-only pre-retention coverage planning (M7-D9; D-295).

Window kinds (no temporal experiment is selected or run):

A. ``single_anchor``    ``[p]`` - the Version 0 primary representation;
B. ``token_window``     ``[p-k+1, ..., p]`` consecutive PROCESSED generated tokens;
C. ``boundary_window``  the last ``k`` selected causal boundaries ``<= p`` of the observation's own anchor set (five
                        boundaries are not five tokens);
D. ``event_relative``   descriptive only: it uses future event knowledge and is refused in the prospective pathway.

Every prospective window satisfies ``max(W) <= p``, stays inside one trace and one generation attempt, never includes
prompt tokens (generated-only coordinates), never includes emitted-but-unprocessed positions, and never compresses a
gap or substitutes an earlier position: an incomplete strict window is explicitly unavailable. Labels stay at the
approved anchor; no label is manufactured for historical context positions.

:func:`plan_coverage` answers, read-only: given declared downstream requirements and a proposed retention scope,
which observations and representations remain constructible? Coordinates are classified as ``verified``,
``stored_unverified``, ``captured_unavailable`` (captured but not durably stored), ``never_captured``, ``unknown``
(no evidence for the trace), and separately ``outside_scope``. Overlapping requirements are combined by SET UNION per
(capture, layer) - a coordinate needed by several purposes is counted once. Additional logical bytes are
``coordinates x hidden x element width``; physical bytes depend on the M5 block / shard layout and are reported as
not determinable from logical coordinates. The planner never opens an obligation, expands retention, releases,
deletes, replays or regenerates anything; with a ledger supplied it proves its state digest is unchanged.
"""

from __future__ import annotations

from typing import Literal, Mapping, Optional, Sequence

from pydantic import Field, JsonValue, model_validator

from ..contracts.activation_storage import ActivationStorageRecord
from ..contracts.retention_obligations import CopyVerificationRecord

from ..activations.store.encoding import ELEMENT_BYTES
from ..contracts.base import ContractModel, Record, register_record
from ..contracts.common import NonNegStrictInt, PosStrictInt, RecordProvenance
from ..contracts.positions import PositionSet
from ..errors import ConfigError, SafetyGateError
from ..storage.ids import artifact_id, content_digest
from .readiness import M7_AUTHORIZATION, Authorization, require_m7_operation
from .retrieval import FetchResult, request_for


class WindowUnavailable(SafetyGateError):
    pass


class WindowSpec(ContractModel):
    kind: Literal["single_anchor", "token_window", "boundary_window", "event_relative"]
    length: PosStrictInt = 1

    @model_validator(mode="after")
    def _check(self) -> "WindowSpec":
        if self.kind == "single_anchor" and self.length != 1:
            raise ValueError("a single anchor has length 1")
        return self

    @property
    def prospective(self) -> bool:
        return self.kind != "event_relative"


def window_positions(obs, spec: WindowSpec, anchor_set) -> list[int]:
    """Ordered generated-only positions of a PROSPECTIVE window ending at the observation's anchor ``p``."""
    p = obs.generated_position
    if not spec.prospective:
        raise WindowUnavailable("event-relative windows use future event knowledge: descriptive only, never in the "
                                "prospective prediction pathway")
    if anchor_set.anchor_set_id != obs.anchor_set_id or anchor_set.trace_id != obs.trace_id:
        raise WindowUnavailable("the anchor set is not the observation's own (no cross-trace or cross-policy window)")
    if spec.kind == "single_anchor":
        w = [p]
    elif spec.kind == "token_window":
        start = p - spec.length + 1
        if start < 0:
            raise WindowUnavailable(f"a {spec.length}-token window at p={p} would cross into the prompt (unavailable, "
                                    "never truncated or padded)")
        w = list(range(start, p + 1))
    else:
        prior = [a for a in anchor_set.anchors.iter_positions() if a <= p]
        if not prior or prior[-1] != p:
            raise WindowUnavailable("the observation position is not one of its causal boundaries")
        if len(prior) < spec.length:
            raise WindowUnavailable(f"only {len(prior)} causal boundaries precede p={p}; a {spec.length}-boundary "
                                    "window is unavailable")
        w = prior[-spec.length:]
    if max(w) > p:                                    # defensive: prospective windows never look ahead
        raise WindowUnavailable("future position in a prospective window")
    if max(w) >= obs.processed_generated_tokens:
        raise WindowUnavailable("emitted-but-unprocessed positions have no original activation")
    return w


def descriptive_event_window(onset: int, offsets: Sequence[int], *, processed_generated_tokens: int) -> dict:
    """Event-relative coordinates for DESCRIPTION only (flagged non-prospective; never a model input)."""
    pos = [onset + d for d in offsets]
    return {"prospective": False, "positions": [q for q in pos if 0 <= q < processed_generated_tokens],
            "unavailable": [q for q in pos if not 0 <= q < processed_generated_tokens],
            "note": "uses event knowledge from the complete trace; descriptive analysis only"}


def fetch_window(retriever, obs, spec: WindowSpec, anchor_set) -> FetchResult:
    """Strict retrieval of one window ``[window_length, layers, hidden]`` via the observation's verified source; an
    incomplete window is refused (never gap-compressed or zero-filled)."""
    w = window_positions(obs, spec, anchor_set)
    reqs = [request_for(obs, key=f"{obs.observation_id}@{q}", generated_position=q) for q in w]
    return retriever.fetch(reqs)


# ------------------------------------------------------------------------------------------------ coverage planning

RequirementKind = Literal["single_anchor", "multi_layer_anchor", "token_window", "boundary_window",
                          "complete_trajectory", "sae_core", "sae_reservoir"]


class RequiredItem(ContractModel):
    item_id: str                                     # observation / window / trace / reservoir entry reference
    trace_id: str
    capture_manifest_id: str
    generated_positions: list[NonNegStrictInt]
    prompt_token_count: PosStrictInt


class CoverageRequirement(ContractModel):
    requirement_id: str = Field(min_length=1)
    kind: RequirementKind
    layers: list[NonNegStrictInt] = Field(min_length=1)
    items: list[RequiredItem]
    unconstructible: dict[str, str] = {}             # item id -> why the requirement cannot even be stated


def requirement_from_observations(requirement_id: str, obs_set, layers: Sequence[int], *,
                                  window: Optional[WindowSpec] = None,
                                  anchor_sets: Optional[Mapping[str, object]] = None) -> CoverageRequirement:
    items, bad = [], {}
    spec = window or WindowSpec(kind="single_anchor")
    for o in obs_set.observations:
        try:
            w = [o.generated_position] if spec.kind == "single_anchor" else window_positions(
                o, spec, (anchor_sets or {})[o.trace_id])
        except (WindowUnavailable, KeyError) as exc:
            bad[o.observation_id] = str(exc) or "anchor set not supplied"
            continue
        items.append(RequiredItem(item_id=o.observation_id, trace_id=o.trace_id,
                                  capture_manifest_id=o.capture_manifest_id, generated_positions=w,
                                  prompt_token_count=o.prompt_token_count))
    kind = {"single_anchor": "multi_layer_anchor" if len(set(layers)) > 1 else "single_anchor",
            "token_window": "token_window", "boundary_window": "boundary_window"}[spec.kind]
    return CoverageRequirement(requirement_id=requirement_id, kind=kind, layers=sorted(set(layers)), items=items,
                               unconstructible=bad)


def requirement_complete_trajectories(requirement_id: str, records: Sequence, layers: Sequence[int], *,
                                      kind: str = "complete_trajectory") -> CoverageRequirement:
    items = [RequiredItem(item_id=r.trace_id, trace_id=r.trace_id, capture_manifest_id=r.capture_manifest_id,
                          generated_positions=list(range(r.processed_generated_tokens)),
                          prompt_token_count=r.prompt_token_count) for r in records]
    return CoverageRequirement(requirement_id=requirement_id, kind=kind, layers=sorted(set(layers)), items=items)


def requirement_from_core(core, records_by_trace: Mapping[str, object]) -> CoverageRequirement:
    """Every processed position of every APPROVED core member in the core's candidate layers. The requirement is the
    authoritative SAE membership (:func:`~selfcorr.downstream.sae.core_references`): the core is re-validated and each
    supplied record must be the member's own original record (trace, capture, storage identity, processed positions;
    the prompt offset is that record's). A foreign or shorter record never redefines a member (M7.1-R2, D-316)."""
    from .sae import SaeConsumptionRefused, core_references

    core = type(core).model_validate(core.model_dump())
    try:
        refs = core_references(core, records_by_trace)
    except SaeConsumptionRefused as exc:
        raise CoverageEvidenceRefused(f"core requirement: {exc}") from None
    items: dict = {}
    for r in refs:
        it = items.setdefault(r.trace_id, dict(item_id=r.trace_id, trace_id=r.trace_id,
                                               capture_manifest_id=r.capture_manifest_id, generated_positions=[],
                                               prompt_token_count=r.prompt_token_count))
        it["generated_positions"].append(r.generated_position)
    return CoverageRequirement(requirement_id=f"core:{core.core_id}", kind="sae_core", layers=sorted(core.layers),
                               items=[RequiredItem(**v) for v in items.values()])


def requirement_from_reservoir(res, records_by_trace: Optional[Mapping[str, object]] = None) -> CoverageRequirement:
    """The recorded reservoir entries (sampling semantics unchanged) with their member evidence; the reservoir is
    re-validated and, with ``records_by_trace``, each member is bound to its original record (M7.1-R2, D-316)."""
    from .sae import SaeConsumptionRefused, reservoir_references

    res = type(res).model_validate(res.model_dump())
    try:
        refs = reservoir_references(res, records_by_trace)
    except SaeConsumptionRefused as exc:
        raise CoverageEvidenceRefused(f"reservoir requirement: {exc}") from None
    items = [RequiredItem(item_id=r.key, trace_id=r.trace_id, capture_manifest_id=r.capture_manifest_id,
                          generated_positions=[r.generated_position], prompt_token_count=r.prompt_token_count)
             for r in refs]
    return CoverageRequirement(requirement_id=f"reservoir:{res.reservoir_id}", kind="sae_reservoir",
                               layers=list(res.layers), items=items)


class CoverageSource(ContractModel):
    """Per-capture evidence for planning: what was captured / stored (storage record) and what a checkpoint verified.
    Missing pieces stay missing (classified ``unknown`` / ``stored_unverified``).

    M7.1-R2 (D-317): a source CARRIES its evidence - the storage record and, if any, the verification checkpoint - and
    every derived field is re-derived from them by :func:`plan_coverage`; a hand-filled or mutated mapping, or an
    invented verification id, is refused there. Only a current streaming checkpoint gives ``verified``; synthetic
    fixture evidence stays ``synthetic`` (reported separately, never verified)."""

    record: ActivationStorageRecord
    verification: Optional[CopyVerificationRecord] = None
    verification_basis: Optional[Literal["verified_current", "retained_subset", "synthetic_fixture"]] = None
    capture_manifest_id: str
    trace_id: Optional[str] = None
    storage_record_id: Optional[str] = None
    original_record_id: Optional[str] = None             # source record of a retained subset
    verification_id: Optional[str] = None
    captured: dict[int, PositionSet] = {}
    stored: dict[int, PositionSet] = {}
    verified: Optional[dict[int, PositionSet]] = None
    hidden_size: Optional[PosStrictInt] = None
    logical_dtype: Optional[str] = None
    prompt_token_count: Optional[PosStrictInt] = None
    processed_generated_tokens: Optional[NonNegStrictInt] = None


class CoverageEvidenceRefused(ConfigError):
    pass


def coverage_source(record, verification=None) -> CoverageSource:
    """Planning evidence of ONE storage record and, optionally, the checkpoint that verified it.

    M7.1 (C6, D-311): a checkpoint counts as verification only when it is evidence about exactly this record: same
    trace, capture, storage record (the physical record read; a retained subset additionally needs source-linked
    evidence compared with its original record), logical content and representation, and its verified coordinates lie
    inside the record's stored coordinates. A foreign, stale or substituted checkpoint is refused, never counted. The
    mapping key used by :func:`plan_coverage` is the capture manifest id, checked there."""
    from ..research.eligibility import STREAMING_METHODS, SYNTHETIC_FIXTURE_METHOD

    if not isinstance(record, ActivationStorageRecord):
        raise CoverageEvidenceRefused("coverage evidence is an ActivationStorageRecord")
    record = ActivationStorageRecord.model_validate(record.model_dump())     # content-addressed (mutation refused)
    verified, basis = None, None
    if verification is not None:
        if not isinstance(verification, CopyVerificationRecord):
            raise CoverageEvidenceRefused("verification evidence is a CopyVerificationRecord checkpoint")
        verification = CopyVerificationRecord.model_validate(verification.model_dump())
        problems = []
        if verification.method == SYNTHETIC_FIXTURE_METHOD:
            basis = "synthetic_fixture"
        elif verification.method in STREAMING_METHODS:
            basis = "retained_subset" if record.representation.kind == "verified_subset" else "verified_current"
        else:
            problems.append(f"method {verification.method!r} is not a supported current verification")
        if verification.trace_id != record.trace_id:
            problems.append("another trace")
        if verification.capture_manifest_id != record.capture_manifest_id:
            problems.append("another capture")
        if verification.storage_record_id != record.storage_record_id:
            problems.append("another storage record")
        if verification.logical_content_sha256 != record.logical_content_sha256:
            problems.append("different logical content")
        if verification.representation != record.representation.kind:
            problems.append("another stored representation")
        if record.representation.kind == "verified_subset" and not (
                verification.source_record_id == record.representation.source_record_id
                and verification.compared_with_source_record):
            problems.append("a retained subset without source-linked evidence compared with its original record")
        stored = {x.layer: x.stored for x in record.layers}
        for x in verification.layers:
            if not x.stored.issubset(stored.get(x.layer, PositionSet.empty())):
                problems.append(f"layer {x.layer}: verified coordinates outside the record's stored coordinates")
        if problems:
            raise CoverageEvidenceRefused(f"{record.capture_manifest_id}: the checkpoint is not evidence about this "
                                          "record (" + "; ".join(problems) + ")")
        verified = {x.layer: x.stored for x in verification.layers}
    return CoverageSource(record=record, verification=verification, verification_basis=basis,
                          capture_manifest_id=record.capture_manifest_id, trace_id=record.trace_id,
                          storage_record_id=record.storage_record_id,
                          original_record_id=record.representation.source_record_id
                          if record.representation.kind == "verified_subset" else None,
                          verification_id=None if verification is None else verification.verification_id,
                          captured={x.layer: x.captured for x in record.layers},
                          stored={x.layer: x.stored for x in record.layers}, verified=verified,
                          hidden_size=record.hidden_size,
                          logical_dtype=record.encoding.logical_dtype if record.encoding else None,
                          prompt_token_count=record.prompt_token_count,
                          processed_generated_tokens=record.processed_generated_tokens)


def check_source(key: str, src: CoverageSource, *, synthetic: bool) -> CoverageSource:
    """Re-derive ``src`` from the record and checkpoint it carries (M7.1-R2, D-317); refuse any difference."""
    if not isinstance(src, CoverageSource):
        raise CoverageEvidenceRefused(f"{key}: coverage evidence is a CoverageSource built by coverage_source()")
    canonical = coverage_source(src.record, src.verification)
    if canonical != src:
        diff = sorted(k for k in CoverageSource.model_fields if getattr(canonical, k) != getattr(src, k))
        raise CoverageEvidenceRefused(f"{key}: the coverage evidence differs from what its storage record and "
                                      f"checkpoint establish ({', '.join(diff)}): hand-filled, invented or mutated")
    if canonical.capture_manifest_id != key:
        raise CoverageEvidenceRefused(f"coverage evidence of {canonical.capture_manifest_id} is mapped under {key}")
    if canonical.verification_basis == "synthetic_fixture" and not synthetic:
        raise CoverageEvidenceRefused(f"{key}: synthetic fixture availability is refused outside synthetic records")
    return canonical


def scope_from_obligations(ledger, capture_manifest_ids: Sequence[str]) -> dict[str, dict[int, PositionSet]]:
    """The coordinates protected by ACTIVE obligations (read-only ledger query)."""
    out: dict = {}
    for cap in capture_manifest_ids:
        cur: dict = {}
        for o in ledger.active_for(cap):
            for s in o.scope:
                cur[s.layer] = cur.get(s.layer, PositionSet.empty()).union(s.positions)
        out[cap] = cur
    return out


STATUSES = ("verified", "stored_unverified", "captured_unavailable", "never_captured", "unknown")


class RequirementCoverage(ContractModel):
    requirement_id: str
    kind: str
    layers: list[int]
    items: NonNegStrictInt
    unconstructible_items: NonNegStrictInt
    complete_items: NonNegStrictInt                  # every coordinate verified (and inside the scope, if given)
    incomplete_items: NonNegStrictInt
    required_coordinates: NonNegStrictInt
    by_status: dict[str, NonNegStrictInt]
    outside_scope: Optional[NonNegStrictInt] = None
    by_layer: dict[str, dict[str, NonNegStrictInt]]


@register_record
class CoverageReport(Record):
    schema_name: Literal["coverage_report"] = "coverage_report"
    schema_version: Literal[1] = 1

    report_id: str = Field(pattern=r"^dcov_[0-9a-f]{24}$")
    requirements: list[RequirementCoverage]
    union_coordinates: NonNegStrictInt
    summed_requirement_coordinates: NonNegStrictInt
    overlap_coordinates: NonNegStrictInt
    union_by_status: dict[str, NonNegStrictInt]
    scope_supplied: bool
    union_outside_scope: Optional[NonNegStrictInt] = None
    additional_logical_bytes: Optional[NonNegStrictInt] = None
    additional_logical_bytes_status: Literal["determined", "unknown", "not_applicable"]
    physical_bytes_note: str
    ledger_state_before: Optional[str] = None
    ledger_state_after: Optional[str] = None
    read_only: Literal[True] = True
    details: dict[str, JsonValue] = {}
    authorization: Authorization = M7_AUTHORIZATION
    provenance: RecordProvenance

    @model_validator(mode="after")
    def _check(self) -> "CoverageReport":
        if self.ledger_state_before != self.ledger_state_after:
            raise ValueError("coverage planning modified the obligation ledger")
        return self


def _status(src: Optional[CoverageSource], L: int, f: int) -> str:
    if src is None:
        return "unknown"
    if f in src.stored.get(L, PositionSet.empty()):
        genuine = src.verification_basis in ("verified_current", "retained_subset")
        return "verified" if genuine and src.verified is not None and f in src.verified.get(L, PositionSet.empty()) \
            else "stored_unverified"
    if f in src.captured.get(L, PositionSet.empty()):
        return "captured_unavailable"
    return "never_captured"


def plan_coverage(requirements: Sequence[CoverageRequirement], sources: Mapping[str, CoverageSource], *,
                  provenance: RecordProvenance, proposed_scope: Optional[Mapping[str, Mapping[int, PositionSet]]] = None,
                  ledger=None) -> CoverageReport:
    """Read-only coverage accounting (see the module docstring). ``sources`` maps capture manifest id -> evidence;
    ``proposed_scope`` maps capture manifest id -> layer -> full-sequence positions retained under the proposal."""
    require_m7_operation("offline_retention_coverage", provenance=provenance)
    # M7.1-R2 (D-317): every source is re-derived from the evidence it carries; every item agrees with its source
    sources = {key: check_source(key, src, synthetic=provenance.synthetic) for key, src in sources.items()}
    traces: dict = {}
    for req in requirements:
        req = CoverageRequirement.model_validate(req.model_dump())
        for it in req.items:
            traces.setdefault(it.capture_manifest_id, set()).add(it.trace_id)
            src = sources.get(it.capture_manifest_id)
            if src is None:
                continue
            if src.trace_id != it.trace_id:
                raise CoverageEvidenceRefused(f"{it.capture_manifest_id}: coverage evidence of trace {src.trace_id} "
                                              f"for item {it.item_id} of trace {it.trace_id}")
            if src.prompt_token_count != it.prompt_token_count:
                raise CoverageEvidenceRefused(f"{it.item_id}: prompt offset {it.prompt_token_count} differs from the "
                                              f"storage record's {src.prompt_token_count} (shifted coordinates)")
    for cap, tids in traces.items():
        if len(tids) > 1:
            raise CoverageEvidenceRefused(f"{cap}: requirement items name {len(tids)} different traces for one "
                                          "capture")
    before = ledger.state_digest() if ledger is not None else None
    union: dict = {}                                  # (cap, layer) -> set of full positions
    out, summed = [], 0
    for req in requirements:
        by_status = {s: 0 for s in STATUSES}
        by_layer = {str(L): {s: 0 for s in STATUSES} for L in req.layers}
        outside = 0
        complete = incomplete = 0
        n = 0
        for it in req.items:
            src = sources.get(it.capture_manifest_id)
            ok = True
            for L in req.layers:
                for p in it.generated_positions:
                    f = it.prompt_token_count + p
                    st = _status(src, L, f)
                    by_status[st] += 1
                    by_layer[str(L)][st] += 1
                    n += 1
                    union.setdefault((it.capture_manifest_id, L), set()).add(f)
                    if st != "verified":
                        ok = False
                    if proposed_scope is not None and f not in proposed_scope.get(it.capture_manifest_id, {}).get(
                            L, PositionSet.empty()):
                        outside += 1
                        ok = False
            complete += ok
            incomplete += not ok
        summed += n
        out.append(RequirementCoverage(requirement_id=req.requirement_id, kind=req.kind, layers=req.layers,
                                       items=len(req.items), unconstructible_items=len(req.unconstructible),
                                       complete_items=complete, incomplete_items=incomplete, required_coordinates=n,
                                       by_status=by_status, outside_scope=outside if proposed_scope is not None
                                       else None, by_layer=by_layer))
    u_status = {s: 0 for s in STATUSES}
    u_total = u_out = synth = 0
    add_bytes, add_status = 0, "determined" if proposed_scope is not None else "not_applicable"
    for (cap, L), fs in sorted(union.items()):
        src = sources.get(cap)
        u_total += len(fs)
        for f in fs:
            u_status[_status(src, L, f)] += 1
            if src is not None and src.verification_basis == "synthetic_fixture" and src.verified is not None and \
                    f in src.verified.get(L, PositionSet.empty()) and f in src.stored.get(L, PositionSet.empty()):
                synth += 1
        if proposed_scope is not None:
            scope = proposed_scope.get(cap, {}).get(L, PositionSet.empty())
            miss = sum(1 for f in fs if f not in scope)
            u_out += miss
            if miss:
                if src is None or src.hidden_size is None or src.logical_dtype is None:
                    add_status = "unknown"
                elif add_status == "determined":
                    add_bytes += miss * src.hidden_size * ELEMENT_BYTES[src.logical_dtype]
    after = ledger.state_digest() if ledger is not None else None
    data = dict(requirements=[r.model_dump(mode="json") for r in out], union_coordinates=u_total,
                summed_requirement_coordinates=summed, overlap_coordinates=summed - u_total,
                union_by_status=u_status, scope_supplied=proposed_scope is not None,
                union_outside_scope=u_out if proposed_scope is not None else None,
                additional_logical_bytes=add_bytes if add_status == "determined" else None,
                additional_logical_bytes_status=add_status,
                physical_bytes_note="physical bytes (and any reclaimable bytes) depend on the block/shard layout and "
                                    "cannot be established from logical coordinate counts",
                ledger_state_before=before, ledger_state_after=after,
                details={"synthetic_fixture_coordinates": synth,
                         "verification_basis": {k: v.verification_basis for k, v in sorted(sources.items())}})
    rid = artifact_id("coverage_report", {"content": content_digest(data)})
    return CoverageReport(report_id=rid, provenance=provenance, **{**data, "requirements": out})
