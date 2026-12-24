"""Natural SAE training reservoir (M6-D6; D-251, D-261).

A bounded, outcome-blind, order-independent random sample of activation POSITIONS from a training-only natural
sampling frame. The frame is defined by storage availability alone - every processed generated position with an
original activation in EVERY candidate layer (all layers, before any scientific layer selection) - and never by
annotations, labels, correction status or difficulty; annotation need not exist. Unavailable positions are counted
and reported, never substituted.

* ``token_uniform_bottom_k``: priority ``sha256(salt | trace | position)``; the reservoir holds the ``capacity``
  lowest. The result is identical for any arrival order, batching, worker completion order or interruption/resume;
  each frame position has inclusion probability ``capacity / N`` (N = frame positions);
* ``trace_balanced_es``: Efraimidis-Spirakis weighted sampling without replacement with weight ``1/n_t`` for the
  ``n_t`` available positions of trace ``t`` (long traces do not dominate). The design depends on natural trace
  length by construction; inclusion probabilities have no closed form and are not reported.

Memory is O(capacity): a bounded heap plus the set of held members.

M6.1 (D-267) - the frame is PREDEFINED and every item is exact evidence:

* a :class:`NaturalFrameDefinition` (role manifest, deduplication release, protocol, training-only roles, candidate
  layers, the initial outcome-blind round, and the frame variant) is fixed before any item is offered; adaptive
  (correction-enriched) collection is outside the natural frame and is refused;
* each :class:`FrameItem` names its accepted trace (id and digest), collection assignment, canonical question and
  the exact storage evidence (verification or storage record id) its availability comes from;
* an identical item offered again is counted once (``duplicate_offers``); a conflicting item for the same trace or a
  second trace of one canonical question is refused - denominators count distinct frame members only;
* ``frame="complete_trace_core"`` (recommended) samples only naturally terminated traces whose every processed
  position is available in every candidate layer, independently of annotation; ``frame="available_positions"`` is
  the M6 design (available positions of every natural item). Both report the non-core missingness;
* frame metadata (one row per trace) lives in a private on-disk SQLite database, never in process memory; payload
  memory stays O(capacity).

M6.2 (D-272, D-279, D-280):

* availability of a frame item comes ONLY from a verification checkpoint (:class:`CopyVerificationRecord`); an item
  from a historical storage record is counted ``unverified_availability`` and offers nothing;
* :func:`build_complete_trace_core` selects a bounded, deterministic, outcome-blind sample of COMPLETE traces
  (sampling unit: trace) by uniform bottom-k over ``sha256(salt | core | trace)`` among distinct eligible traces
  (naturally terminated, every processed position verified in every candidate layer). Its capacity and membership
  are independent of the token reservoir (overlap is permitted; the token reservoir's frame is unchanged);
* :func:`publish_sae_selection` opens the retention obligations of a core (``research_core``, every processed
  position in every candidate layer) or a token reservoir (``sae_reservoir``, its positions) BEFORE the membership
  record is published, so membership never becomes durable without protection; it is idempotent on resume;
* natural-frame provenance: an item may bind the admission frame of the :class:`~selfcorr.research.rounds.
  RoundController` that admitted its assignment (one predetermined frame collected in several physical batches is
  one natural frame); a definition naming an admission frame refuses items outside it; adaptive (enriched) rounds
  stay outside the natural frame whatever batch collected them.

M6.3 (D-286):

* the consequential construction boundary enforces verified availability: an UNVERIFIED item offering positions is
  contradictory evidence and refused; a verified item must name its checkpoint, method, capture and storage record
  and offer only processed generated positions. Unverified items never enter the sample, the eligible denominator or
  the inclusion probability (counted ``unverified_availability``);
* a token reservoir records the exact evidence of every sampled trace (:class:`ReservoirMember`: capture, ORIGINAL
  storage record, checkpoint, prompt offset), kept in the on-disk frame registry (memory stays O(capacity));
* publication validates, BEFORE any obligation is opened, that each sampled trace's supplied storage record and
  verification are that trace's own evidence (trace, capture, original record, logical content, representation and
  source link, prompt offset) and that every selected full-sequence coordinate is stored and verified in every
  candidate layer; obligations protect the ORIGINAL artifact. Every obligation must be ACTIVE before membership is
  published (a closed obligation is never protection); an existing membership file is accepted only after the same
  validation.
"""

from __future__ import annotations

import hashlib
import heapq
import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Optional, Sequence

from ..contracts.common import RecordProvenance
from ..contracts.positions import PositionSet
from ..contracts.purpose import ExecutionIdentity, require_population_scope
from ..contracts.research import PolicyRef, ReservoirEntry, SaeReservoirRecord
from ..errors import ConfigError
from ..storage.ids import artifact_id, content_digest

ALLOWED_ROLES = ("training", "natural_training_reservoir")
ALGORITHM_VERSION = "v1"


def _u(salt: str, trace_id: str, position: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{salt}\x1f{trace_id}\x1f{position}".encode()).digest(), "big")


class Reservoir:
    def __init__(self, capacity: int, salt: str, variant: str = "token_uniform_bottom_k"):
        if capacity <= 0 or not salt:
            raise ConfigError("capacity and salt are explicit (no defaults)")
        if variant not in ("token_uniform_bottom_k", "trace_balanced_es"):
            raise ConfigError(f"unknown reservoir variant {variant!r}")
        self.capacity, self.salt, self.variant = capacity, salt, variant
        self._heap: list = []                 # max-heap by key via negation: (-key, trace, pos)
        self._members: set = set()            # (trace, position) currently held: O(capacity), dedups re-offers
        self.candidates_seen = 0              # offers (a re-offered candidate after a resume counts again)
        self.traces_offered = 0                # offer_trace calls with positions (no per-trace state)

    def _key(self, trace_id: str, position: int, n_in_trace: int):
        u = _u(self.salt, trace_id, position)
        if self.variant == "token_uniform_bottom_k":
            return u
        frac = (u + 1) / float(2 ** 256 + 1)           # in (0, 1)
        return -math.log(frac) * n_in_trace            # = -ln(u)/w with w = 1/n_t; smaller keys win

    def offer_trace(self, trace_id: str, positions: PositionSet) -> None:
        n = positions.count
        if n == 0:
            return
        self.traces_offered += 1
        for p in positions.iter_positions():
            self.candidates_seen += 1
            if (trace_id, p) in self._members:
                continue
            item = (-self._key(trace_id, p, n), trace_id, p)
            if len(self._heap) < self.capacity:
                heapq.heappush(self._heap, item)
                self._members.add((trace_id, p))
            elif item > self._heap[0]:
                _, t0, p0 = heapq.heapreplace(self._heap, item)
                self._members.discard((t0, p0))
                self._members.add((trace_id, p))

    def entries(self) -> list[ReservoirEntry]:
        rows = sorted((-nk, t, p) for nk, t, p in self._heap)
        fmt = (lambda k: f"{k:064x}") if self.variant == "token_uniform_bottom_k" else (lambda k: f"{k:.17e}")
        return sorted((ReservoirEntry(trace_id=t, position=p, key=fmt(k)) for k, t, p in rows), key=lambda e: e.key)


FRAME_VARIANTS = ("complete_trace_core", "available_positions")


@dataclass(frozen=True)
class NaturalFrameDefinition:
    """Outcome-blind natural training frame, fixed before sampling."""

    role_manifest_id: str
    dedup_release_id: str
    protocol_id: str
    layers: tuple
    frame: str = "complete_trace_core"
    roles: tuple = ALLOWED_ROLES
    round_kind: str = "initial"
    admission_frame_sha256: Optional[str] = None    # M6.2: the controller admission frame (one natural frame)

    def __post_init__(self):
        if self.frame not in FRAME_VARIANTS:
            raise ConfigError(f"unknown natural frame {self.frame!r}; implemented {list(FRAME_VARIANTS)}")
        if not self.layers:
            raise ConfigError("the candidate layer set is explicit (all candidate layers, before layer selection)")
        if set(self.roles) - set(ALLOWED_ROLES) or self.round_kind != "initial":
            raise ConfigError("the natural SAE frame is training-only and outcome-blind (initial round)")

    @property
    def definition_id(self) -> str:
        return artifact_id("sae_reservoir", {"frame_definition": {
            "manifest": self.role_manifest_id, "release": self.dedup_release_id, "protocol": self.protocol_id,
            "layers": sorted(set(self.layers)), "frame": self.frame, "roles": sorted(self.roles),
            "round": self.round_kind, **({"admission_frame": self.admission_frame_sha256}
                                         if self.admission_frame_sha256 else {})}})


@dataclass(frozen=True)
class FrameItem:
    trace_id: str
    research_role: str
    leakage_group_id: str
    available: PositionSet                   # generated-only positions with an original in EVERY layer
    processed: int                           # processed generated positions of the trace
    canonical_question_id: str = ""
    trace_sha256: str = ""
    assignment_id: str = ""
    protocol_id: str = ""
    role_manifest_id: str = ""
    round_kind: str = ""
    complete_trace: bool = False             # natural termination (eos / stop sequence)
    evidence_id: Optional[str] = None        # verification_id or storage_record_id; None = no storage evidence
    layers: tuple = ()
    # M6.2 (D-272, D-280): verified checkpoint, artifact identity and admission-frame provenance
    verified: bool = False
    verification_method: str = ""
    capture_manifest_id: str = ""
    storage_record_id: str = ""
    admission_frame_sha256: str = ""
    # M6.3 (D-286): prompt-coordinate offset of the trace (stored coordinate = prompt_token_count + generated position)
    prompt_token_count: Optional[int] = None
    # TV-I2.1: purpose and origin of the trace's assignment, and the namespace of the trace; unset items keep their digest
    execution: Optional[ExecutionIdentity] = None

    @property
    def digest(self) -> str:
        data = {k: (list(v.ranges) if isinstance(v, PositionSet) else list(v) if isinstance(v, tuple) else v)
                for k, v in self.__dict__.items() if k != "execution"}
        if self.execution is not None:
            data["execution"] = self.execution.model_dump(mode="json")
        return content_digest(data)


def frame_item(subject, source, layers: Sequence[int], *, assignment=None, admission=None) -> FrameItem:
    """Frame item of one accepted trace from storage evidence. Only a :class:`CopyVerificationRecord` checkpoint
    establishes availability (M6.2); a storage record is kept as unverified evidence. ``assignment`` is the trace's
    collection assignment (its round says whether it is natural); ``admission`` (a RoundController) binds the
    controller admission frame, which must contain the assignment."""
    from ..contracts.retention_obligations import CopyVerificationRecord
    from .eligibility import available_generated_positions

    if not layers:
        raise ConfigError("the candidate layer set is explicit (all candidate layers, before layer selection)")
    r = subject.revised_subject
    if assignment is not None and (assignment.assignment_id != r.collection_assignment_id
                                   or assignment.canonical_question_id != r.canonical_question_id):
        raise ConfigError(f"{subject.trace_id}: the assignment is not the one the trace was generated for")
    if source is not None and getattr(source, "trace_id", subject.trace_id) != subject.trace_id:
        raise ConfigError(f"{subject.trace_id}: the storage evidence belongs to another trace")
    execution = subject.execution                     # refuses a subject whose assignment is missing or another's
    if assignment is not None and assignment.execution != execution:
        raise ConfigError(f"{subject.trace_id}: the assignment states another purpose or input origin")
    n = subject.processed_generated_tokens or 0
    verified = isinstance(source, CopyVerificationRecord)
    avail = available_generated_positions(source, len(subject.prompt_token_ids), layers).intersection(
        PositionSet.span(0, n)) if verified else PositionSet.empty()
    adm = ""
    if admission is not None:
        if r.collection_assignment_id not in admission.admitted_ids():
            raise ConfigError(f"{subject.trace_id}: its assignment was not admitted through this controller's frame")
        adm = admission.frame_sha256
    term = getattr(getattr(subject, "trace", None), "termination", None)
    evidence = None if source is None else (getattr(source, "verification_id", None)
                                            or getattr(source, "storage_record_id", None))
    return FrameItem(subject.trace_id, r.research_role, r.leakage_group_id, avail, n,
                     canonical_question_id=r.canonical_question_id, trace_sha256=r.trace_sha256,
                     assignment_id=r.collection_assignment_id, protocol_id=r.protocol_id,
                     role_manifest_id=r.role_manifest_id,
                     round_kind=assignment.round.kind if assignment is not None else "",
                     complete_trace=term in ("eos", "stop_sequence"), evidence_id=evidence,
                     layers=tuple(sorted(set(int(x) for x in layers))), verified=verified,
                     verification_method=source.method if verified else "",
                     capture_manifest_id=getattr(source, "capture_manifest_id", "") or "",
                     storage_record_id=(source.source_record_id if verified and source.representation ==
                                        "verified_subset" else getattr(source, "storage_record_id", "")) or "",
                     admission_frame_sha256=adm, prompt_token_count=len(subject.prompt_token_ids),
                     execution=execution)


class _FrameRegistry:
    """Frame metadata (one row per trace) in a private temporary ON-DISK SQLite database (bounded memory)."""

    def __init__(self):
        import sqlite3

        self.db = sqlite3.connect("")                 # "" = private temporary on-disk database
        self.db.execute("CREATE TABLE items (trace TEXT PRIMARY KEY, cq TEXT UNIQUE, digest TEXT NOT NULL, "
                        "evidence TEXT)")

    def add(self, it: FrameItem) -> bool:
        """True for a new member; False for an identical repeat; raises on a conflict."""
        d = it.digest
        row = self.db.execute("SELECT cq, digest FROM items WHERE trace=?", (it.trace_id,)).fetchone()
        if row is not None:
            if row[1] != d:
                raise ConfigError(f"{it.trace_id}: conflicting frame items (different availability or evidence) for "
                                  "one trace; the frame has one exact item per trace")
            return False
        other = self.db.execute("SELECT trace FROM items WHERE cq=?", (it.canonical_question_id,)).fetchone()
        if other is not None and it.canonical_question_id:
            raise ConfigError(f"{it.canonical_question_id}: two traces ({other[0]}, {it.trace_id}); the natural "
                              "frame has one accepted trace per canonical question")
        ev = None
        if it.verified:                               # M6.3: the exact evidence of a verified item (on disk)
            import json

            ev = json.dumps({"trace_id": it.trace_id, "trace_sha256": it.trace_sha256,
                             "assignment_id": it.assignment_id, "capture_manifest_id": it.capture_manifest_id,
                             "storage_record_id": it.storage_record_id, "verification_id": it.evidence_id,
                             "verification_method": it.verification_method,
                             "prompt_token_count": it.prompt_token_count})
        self.db.execute("INSERT INTO items VALUES (?, ?, ?, ?)",
                        (it.trace_id, it.canonical_question_id or None, d, ev))
        return True

    def members(self, trace_ids) -> list:
        """Evidence of the sampled traces (M6.3), from the on-disk registry."""
        import json

        from ..contracts.research import ReservoirMember

        out = []
        for t in sorted(set(trace_ids)):
            row = self.db.execute("SELECT evidence FROM items WHERE trace=?", (t,)).fetchone()
            if row is None or row[0] is None:
                raise ConfigError(f"{t}: sampled without verified evidence (refused)")
            out.append(ReservoirMember(**json.loads(row[0])))
        return out

    def digest(self) -> str:
        h = hashlib.sha256()
        for t, d in self.db.execute("SELECT trace, digest FROM items ORDER BY trace"):
            h.update(f"{t}\x1f{d}\n".encode())
        return h.hexdigest()

    def close(self):
        self.db.close()


def build_reservoir(frame: Iterable[FrameItem], *, capacity: int, salt: str, layers: Sequence[int],
                    variant: str = "token_uniform_bottom_k", provenance: RecordProvenance,
                    lifecycle_exposure, definition: NaturalFrameDefinition) -> SaeReservoirRecord:
    """``lifecycle_exposure``: a :class:`~selfcorr.research.populations.LifecycleExposure` of the frame's role
    manifest (D-161; judge-acceptance groups and undecided pairs are refused). ``definition`` is fixed first."""
    from .populations import check_lifecycle, check_membership
    from .readiness import require_m6_operation

    require_m6_operation("offline_eligibility_and_populations", namespace=provenance.namespace,
                         synthetic=provenance.synthetic)

    if sorted(set(layers)) != sorted(set(definition.layers)):
        raise ConfigError("the reservoir's layers are the frame definition's candidate layers")
    r = Reservoir(capacity, salt, variant)
    reg = _FrameRegistry()
    roles, missing = set(), []
    counts = {"frame_traces": 0, "duplicate_offers": 0, "core_traces": 0, "core_positions": 0,
              "noncore_incomplete_trace": 0, "noncore_partial_availability": 0, "no_storage_evidence": 0,
              "available_positions": 0, "unavailable_positions": 0, "unverified_availability": 0}
    try:
        for it in frame:
            _check_item(it, definition, lifecycle_exposure, provenance)
            if not reg.add(it):
                counts["duplicate_offers"] += 1
                continue
            roles.add(it.research_role)
            counts["frame_traces"] += 1
            if not it.verified:
                counts["unverified_availability"] += 1
            counts["available_positions"] += it.available.count
            counts["unavailable_positions"] += it.processed - it.available.count
            if it.evidence_id is None:
                counts["no_storage_evidence"] += 1
            if it.available.is_empty:
                missing.append(it.trace_id)
            full = it.available.count == it.processed and it.processed > 0
            core = it.complete_trace and full
            if core:
                counts["core_traces"] += 1
                counts["core_positions"] += it.available.count
            elif not it.complete_trace:
                counts["noncore_incomplete_trace"] += 1
            else:
                counts["noncore_partial_availability"] += 1
            if it.verified and (definition.frame == "available_positions" or core):   # M6.3: verified only
                r.offer_trace(it.trace_id, it.available)
        frame_sha = reg.digest()
        members = reg.members(e.trace_id for e in r.entries())
    finally:
        reg.close()
    return _reservoir_record(r, counts, roles, missing, frame_sha, capacity, salt, layers, variant, definition,
                             lifecycle_exposure, provenance, members)


def _check_item(it, definition, lifecycle_exposure, provenance) -> None:
    from .eligibility import SYNTHETIC_FIXTURE_METHOD
    from .populations import check_lifecycle, check_membership

    require_population_scope([it], provenance, what="frame item")
    if it.verification_method == SYNTHETIC_FIXTURE_METHOD and not provenance.synthetic:
        raise ConfigError(f"{it.trace_id}: synthetic fixture availability outside synthetic records")
    if not it.verified and not it.available.is_empty:     # M6.3 (D-286): contradictory availability evidence
        raise ConfigError(f"{it.trace_id}: an unverified frame item offers {it.available.count} position(s); only a "
                          "current verification checkpoint establishes availability (refused)")
    if it.verified:
        if not (it.evidence_id or "").startswith("cverif_") or not it.verification_method or \
                not it.capture_manifest_id or not it.storage_record_id or it.prompt_token_count is None:
            raise ConfigError(f"{it.trace_id}: a verified frame item names its checkpoint, method, capture, storage "
                              "record and prompt offset")
        if not it.available.difference(PositionSet.span(0, it.processed)).is_empty:
            raise ConfigError(f"{it.trace_id}: available positions outside the processed generated positions")
    if definition.admission_frame_sha256 and it.admission_frame_sha256 != definition.admission_frame_sha256:
        raise ConfigError(f"{it.trace_id}: not admitted through the frame definition's admission frame")
    if it.research_role not in definition.roles:
        raise ConfigError(f"{it.trace_id}: role {it.research_role} is outside the training-only natural "
                          "frame")
    if it.round_kind != definition.round_kind:
        raise ConfigError(f"{it.trace_id}: collected in a {it.round_kind or 'unknown'} round; the natural frame "
                          "admits only the outcome-blind initial round (enriched collection is not natural)")
    if (it.role_manifest_id, it.protocol_id) != (definition.role_manifest_id, definition.protocol_id):
        raise ConfigError(f"{it.trace_id}: not generated under the frame's role manifest and protocol")
    if tuple(it.layers) != tuple(sorted(set(definition.layers))):
        raise ConfigError(f"{it.trace_id}: availability computed over other layers than the frame's")
    check_membership([it], lifecycle_exposure, role_manifest_id=definition.role_manifest_id,
                     dedup_release_id=definition.dedup_release_id)
    check_lifecycle("sae_reservoir", [it], lifecycle_exposure)


def _reservoir_record(r, counts, roles, missing, frame_sha, capacity, salt, layers, variant, definition,
                      lifecycle_exposure, provenance, members=()) -> SaeReservoirRecord:
    entries = r.entries()
    policy = PolicyRef(policy_id="sae-natural-reservoir", policy_version="v1-provisional", provisional=True,
                       params={"variant": variant, "frame": definition.frame,
                               "frame_definition_id": definition.definition_id,
                               "lifecycle_basis": lifecycle_exposure.basis,
                               "lifecycle_exposure_sha256": lifecycle_exposure.digest, "frame_counts": counts})
    sha = content_digest([x.model_dump(mode="json") for x in entries])
    members = list(members)
    rid = artifact_id("sae_reservoir", {"variant": variant, "capacity": capacity, "salt": salt,
                                        "layers": sorted(set(layers)), "frame": frame_sha, "entries": sha,
                                        "definition": definition.definition_id,
                                        "members": content_digest([m.model_dump(mode="json") for m in members])})
    denom = counts["core_positions"] if definition.frame == "complete_trace_core" else counts["available_positions"]
    prob: Optional[float] = None
    note = "no closed-form inclusion probability (weighted sampling without replacement)"
    if variant == "token_uniform_bottom_k":
        prob = min(1.0, capacity / denom) if denom else None
        note = (f"capacity / {'core' if definition.frame == 'complete_trace_core' else 'available'} frame positions "
                "(uniform without replacement over distinct frame members)")
    return SaeReservoirRecord(reservoir_id=rid, variant=variant, capacity=capacity, salt=salt,
                              layers=sorted(set(layers)), source_roles=sorted(roles), population_policy=policy,
                              entries=entries, entries_sha256=sha, candidates_seen=r.candidates_seen,
                              traces_seen=r.traces_offered, algorithm_version=ALGORITHM_VERSION, frame_sha256=frame_sha,
                              frame_traces=counts["frame_traces"], unavailable_positions=counts["unavailable_positions"],
                              traces_without_available_positions=sorted(missing), inclusion_probability=prob,
                              inclusion_note=note, members=members, provenance=provenance)


# ------------------------------------------------------------------------------------------------ complete-trace core


CORE_ALGORITHM = "ctcore-bottom-k/1"


def core_key(salt: str, trace_id: str) -> str:
    """Uniform, outcome-blind priority of one trace for the bounded core (smaller = selected first)."""
    return hashlib.sha256(f"{salt}\x1fcomplete_trace_core\x1f{trace_id}".encode()).hexdigest()


def build_complete_trace_core(frame: Iterable[FrameItem], *, capacity: int, salt: str, layers: Sequence[int],
                              provenance: RecordProvenance, lifecycle_exposure,
                              definition: NaturalFrameDefinition):
    """Bounded complete-trace core (M6.2, D-279): uniform bottom-k over the distinct ELIGIBLE traces of the natural
    frame - a trace is eligible when it terminated naturally and every processed position is verified (a current
    checkpoint) in every candidate layer. Outcome-blind: the key depends only on salt and trace id. Memory is
    O(capacity) (a bounded heap; frame metadata in the on-disk registry). Exclusions are recorded by reason."""
    import heapq

    from ..contracts.research import CompleteTraceCoreRecord, CoreMember
    from .readiness import require_m6_operation

    require_m6_operation("offline_eligibility_and_populations", namespace=provenance.namespace,
                         synthetic=provenance.synthetic)
    if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 1:
        raise ConfigError("the core capacity is a positive integer")
    if sorted(set(layers)) != sorted(set(definition.layers)):
        raise ConfigError("the core's layers are the frame definition's candidate layers")
    reg = _FrameRegistry()
    heap: list = []                                   # max-heap of the `capacity` smallest keys: (-key, member)
    counts = {"frame_traces": 0, "duplicate_offers": 0, "eligible_traces": 0, "excluded_unverified": 0,
              "excluded_incomplete_trace": 0, "excluded_partial_coverage": 0, "excluded_no_processed_positions": 0}
    exclusions: dict[str, list[str]] = {}
    try:
        for it in frame:
            _check_item(it, definition, lifecycle_exposure, provenance)
            if not reg.add(it):
                counts["duplicate_offers"] += 1
                continue
            counts["frame_traces"] += 1
            reason = None
            if not it.verified:
                reason = "excluded_unverified"
            elif not it.complete_trace:
                reason = "excluded_incomplete_trace"
            elif it.processed == 0:
                reason = "excluded_no_processed_positions"
            elif it.available.count != it.processed:
                reason = "excluded_partial_coverage"
            if reason is not None:
                counts[reason] += 1
                exclusions.setdefault(reason, []).append(it.trace_id)
                continue
            counts["eligible_traces"] += 1
            m = CoreMember(trace_id=it.trace_id, key=core_key(salt, it.trace_id),
                           capture_manifest_id=it.capture_manifest_id, storage_record_id=it.storage_record_id,
                           verification_id=it.evidence_id, processed_positions=it.processed)
            neg = tuple(-int(m.key[i:i + 8], 16) for i in range(0, 64, 8))   # lexicographic max-heap on key
            if len(heap) < capacity:
                heapq.heappush(heap, (neg, m.trace_id, m))
            elif neg > heap[0][0]:
                heapq.heapreplace(heap, (neg, m.trace_id, m))
        frame_sha = reg.digest()
    finally:
        reg.close()
    members = sorted((x[2] for x in heap), key=lambda m: m.key)
    sha = content_digest([m.model_dump(mode="json") for m in members])
    n = counts["eligible_traces"]
    cid = artifact_id("complete_trace_core", {"capacity": capacity, "salt": salt, "layers": sorted(set(layers)),
                                              "frame": frame_sha, "members": sha,
                                              "definition": definition.definition_id, "algorithm": CORE_ALGORITHM})
    return CompleteTraceCoreRecord(
        core_id=cid, capacity=capacity, salt=salt, layers=sorted(set(layers)), algorithm_version=CORE_ALGORITHM,
        frame_definition_id=definition.definition_id, frame_sha256=frame_sha,
        lifecycle_exposure_sha256=lifecycle_exposure.digest, members=members, members_sha256=sha,
        frame_traces=counts["frame_traces"], eligible_traces=n, counts=counts,
        exclusions={k: sorted(v) for k, v in sorted(exclusions.items())},
        inclusion_probability=min(1.0, capacity / n) if n else None,
        inclusion_note="capacity / eligible complete traces (uniform bottom-k over distinct traces, without "
                       "replacement); traces outside the eligible set have probability 0", provenance=provenance)


def obligations_for_core(ledger, core, verifications_by_trace: dict) -> list:
    """``research_core`` obligations of a core: every stored (verified) coordinate of each member in every candidate
    layer - prompt and processed positions - so the complete trace stays analyzable."""
    from ..contracts.retention_obligations import LayerScope

    out = []
    for m in core.members:
        v = verifications_by_trace.get(m.trace_id)
        if v is None or v.verification_id != m.verification_id or v.capture_manifest_id != m.capture_manifest_id \
                or v.trace_id != m.trace_id:
            raise ConfigError(f"{m.trace_id}: the core member's verification evidence is missing or another")
        out.append(ledger.open(capture_manifest_id=m.capture_manifest_id,
                               logical_content_sha256=v.logical_content_sha256, purpose="research_core",
                               reference=core.core_id,
                               scope=[LayerScope(layer=L, positions=v.stored_positions(L)) for L in core.layers]))
    return out


def publish_sae_selection(selection, *, directory, ledger, records_by_trace: Optional[dict] = None,
                          verifications_by_trace: Optional[dict] = None, fault=None):
    """Publish a core or token-reservoir selection conservatively (M6.2, D-279): open (idempotently) every retention
    obligation first, THEN write the membership record atomically. A crash between the two leaves protected
    coordinates without published membership (safe; the next call completes the publication); membership is never
    durable without protection. A different record already published under the same id is refused."""
    from pathlib import Path

    from ..contracts.research import CompleteTraceCoreRecord
    from ..data.store import atomic_write_json
    from ..activations.store.retention_plan import obligations_for_reservoir

    if isinstance(selection, CompleteTraceCoreRecord):
        obls = obligations_for_core(ledger, selection, verifications_by_trace or {})
        sid = selection.core_id
    elif isinstance(selection, SaeReservoirRecord):
        obls = obligations_for_reservoir(ledger, records_by_trace or {}, selection,
                                         verifications_by_trace=verifications_by_trace)
        sid = selection.reservoir_id
    else:
        raise ConfigError("publish_sae_selection takes a CompleteTraceCoreRecord or a SaeReservoirRecord")
    for o in obls:                                    # M6.3 (D-286): every obligation is ACTIVE before membership
        if ledger.index.get("obligation_event", f"{o.obligation_id}.close") is not None:
            raise ConfigError(f"{sid}: obligation {o.obligation_id} is closed; a closed obligation is not "
                              "protection, so membership is not published (owner decision required)")
    if fault:
        fault("after_protection")
    path = Path(directory) / f"{sid}.json"
    doc = {"selection": selection.model_dump(mode="json"), "obligation_ids": sorted(o.obligation_id for o in obls)}
    if path.exists():
        import json

        if json.loads(path.read_text(encoding="utf-8")) != doc:
            raise ConfigError(f"{sid}: a different membership record is already published")
        return path, obls
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, doc)
    return path, obls
