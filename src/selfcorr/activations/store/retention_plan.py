"""Multi-obligation retention ledger and non-destructive release planning (M6-D10 §14, §14.3; D-255, D-262).

* :class:`ObligationLedger` - append-only open/close events over exact coordinate scopes, indexed by the evidence
  index (rebuildable from the files). Obligations are independent: closing one never affects another; a close names
  its reason and evidence; a scope is coordinate-exact (layers x full-sequence positions), never "the trace";
* :func:`obligations_for_eligibility` / ``_for_pending`` / ``_for_reservoir`` / ``_for_review`` - the obligations
  that M6 research units create (selected populations keep their anchor coordinates in the required layers; pending
  annotation and unresolved review keep EVERYTHING stored for the trace; the SAE reservoir keeps its entries);
* :func:`plan_retention` - a DRY-RUN :class:`RetentionPlan`: per artifact the retained / unobligated coordinates,
  the protections, the other freshly verified full copies, the subset that would need a verified new copy before
  any release, and per shard whether it is fully unobligated or shared with obligated or unresolved data;
* :func:`simulate_release` - evaluates a proposed release against the plan and the owner authorization and ALWAYS
  ends without execution; :func:`execute_release` is unavailable in M6 whatever authorization is supplied.

Estimates are arithmetic over recorded block sizes (no provider measurement, no reclamation).

M6.1 (D-269) - release candidacy needs POSITIVE evidence; everything unknown is protective:

* an artifact is a release candidate only if its obligation history shows the integrated lifecycle established an
  intake protection (pending annotation / quality control / unresolved candidate) for it; no history, a history
  naming other logical content, a close without its open, or obligated coordinates missing from the stored artifact
  keep it protected (``release_class == "none"``); the ledger refuses a second logical identity for one artifact;
* another full copy counts only if its verification is CURRENT: bound to the current obligation state, of the record
  the other store holds now (same storage record and logical content), with every listed shard present at its
  recorded size, explicitly independent of the source (``source_independence == "checked_distinct"``, compared with
  the source record) - and, by default, freshly re-verified by streaming during planning;
* a required subset counts only once a durable, published :class:`ActivationSubsetRecord` exists whose subset is
  freshly re-verified and covers the required coordinates;
* a shard is ``fully_unobligated`` only if EVERY artifact with blocks in it is itself a release candidate; an
  inventory that could not establish all references makes unattributed shards ``unknown``;
* an owner authorization binds the exact artifact (capture, logical content, storage record), the released
  coordinates, the physical shards, the verified copies it relies on, the plan and the obligation state
  (:func:`release_binding`); M6 still never executes a release.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional, Sequence

from ...contracts.positions import PositionSet
from ...contracts.retention_obligations import (ArtifactPlan, LayerScope, ReleaseSimulation,
                                                RetentionObligationEvent, RetentionPlan, ShardDisposition,
                                                obligation_id)
from ...errors import ConfigError, SafetyGateError
from ...storage.evidence_index import Entry, EvidenceIndex, IndexInconsistent, scandir_files
from ...storage.ids import artifact_id, content_digest
from .backend import LocalActivationStore
from .encoding import ELEMENT_BYTES
from .inventory import inventory_store
from .reader import ActivationReader

POLICY_ID, POLICY_VERSION = "coordinate-retention-obligations", "v1-provisional"
FULL_ARTIFACT_PURPOSES = ("pending_annotation", "pending_quality_control", "unresolved_candidate")


class ReleaseUnavailable(SafetyGateError):
    """M6 performs no deletion of original activation data (owner decision; D-164 strengthened)."""


class ObligationLedger:
    def __init__(self, root: Path, *, fault=None, repair_index: bool = False):
        """Opening reconciles, rebuilds a LOST index from the events and otherwise verifies it bidirectionally
        (D-264); a stale index never hides an obligation - it fails closed unless ``repair_index`` rebuilds it."""
        self.root = Path(root)
        self.fault = fault                    # test seam: called with after_intent / after_evidence / after_apply
        (self.root / "events").mkdir(parents=True, exist_ok=True)
        self.index = EvidenceIndex(self.root, self.root / "index" / "obligations.sqlite")
        try:
            self.session_report = self.index.open_session(self.enumerate_evidence, repair=repair_index)
        except BaseException:
            self.index.close()
            raise

    def close_ledger(self) -> None:
        self.index.end_session()
        self.index.close()

    def _publish(self, ev: RetentionObligationEvent) -> RetentionObligationEvent:
        from ...generation.natural import _bytes, create_exclusive

        key = f"{ev.obligation_id}.{ev.event}"
        rel = f"events/{key}.json"
        payload = _bytes(ev.to_dict())
        p = self.root / rel
        if p.exists():
            if p.read_bytes() != payload:
                raise ConfigError(f"{key}: a different event exists; history is append-only")
            if self.index.get("obligation_event", key) is not None:
                return ev
        self.index.publish(Entry("obligation_event", key, rel, hashlib.sha256(payload).hexdigest(), None,
                                 ev.capture_manifest_id, ev.obligation_id, ev.event),
                           lambda: create_exclusive(p, ev.to_dict()), fault=self.fault)
        return ev

    def _event(self, e: Entry) -> RetentionObligationEvent:
        return RetentionObligationEvent.from_dict(json.loads((self.root / e.relpath).read_text("utf-8")))

    def open(self, *, capture_manifest_id: str, logical_content_sha256: str, purpose: str, reference: str,
             scope: Sequence[LayerScope], all_layers_and_positions: bool = False,
             at: Optional[datetime] = None) -> RetentionObligationEvent:
        scope = sorted(scope, key=lambda s: s.layer)
        other = [e for e in self.index.by("obligation_event", "g1", capture_manifest_id)]
        for e in other[:1]:                          # one artifact has one logical content identity
            ev = self._event(e)
            if ev.logical_content_sha256 != logical_content_sha256:
                raise ConfigError(f"{capture_manifest_id}: obligations already name logical content "
                                  f"{ev.logical_content_sha256[:12]}; a conflicting identity is refused")
        if any(s.positions.is_empty for s in scope):
            raise ConfigError("an obligation scope names coordinates in every listed layer")
        oid = obligation_id(capture_manifest_id, logical_content_sha256, purpose, reference, scope,
                            f"{POLICY_ID}/{POLICY_VERSION}")
        prior = self.index.get("obligation_event", f"{oid}.open")
        if prior is not None:                        # resume: the same obligation is opened once (D-270)
            return self._event(prior)
        return self._publish(RetentionObligationEvent(
            event="open", obligation_id=oid, capture_manifest_id=capture_manifest_id,
            logical_content_sha256=logical_content_sha256, purpose=purpose, reference=reference, scope=scope,
            all_layers_and_positions=all_layers_and_positions, at=at or datetime.now(timezone.utc),
            policy_id=POLICY_ID, policy_version=POLICY_VERSION))

    def close(self, obligation_id_: str, *, reason: str, evidence: str,
              at: Optional[datetime] = None) -> RetentionObligationEvent:
        o = self.index.get("obligation_event", f"{obligation_id_}.open")
        if o is None:
            raise ConfigError(f"{obligation_id_}: no such open obligation")
        if self.index.get("obligation_event", f"{obligation_id_}.close") is not None:
            raise ConfigError(f"{obligation_id_}: already closed")
        op = self._event(o)
        return self._publish(op.model_copy(update={"event": "close", "closure_reason": reason,
                                                   "closure_evidence": evidence,
                                                   "at": at or datetime.now(timezone.utc)}))

    def history_for(self, capture_manifest_id: str) -> list[RetentionObligationEvent]:
        """Every open and close event of one artifact (indexed point lookup)."""
        return [self._event(e) for e in self.index.by("obligation_event", "g1", capture_manifest_id)]

    def active_for(self, capture_manifest_id: str) -> list[RetentionObligationEvent]:
        rows = self.index.by("obligation_event", "g1", capture_manifest_id)
        closed = {e.g2 for e in rows if e.g3 == "close"}
        return [self._event(e) for e in rows if e.g3 == "open" and e.g2 not in closed]

    def state_digest(self) -> str:
        h = hashlib.sha256()
        for e in self.index.iter_kind("obligation_event"):
            h.update(f"{e.key}\x1f{e.sha256}\n".encode())
        return h.hexdigest()

    def enumerate_evidence(self) -> Iterable[Entry]:
        for p in scandir_files(self.root / "events"):
            data = p.read_bytes()
            ev = RetentionObligationEvent.from_dict(json.loads(data))
            key = f"{ev.obligation_id}.{ev.event}"
            if key != p.stem:                    # canonical identity from the content
                raise IndexInconsistent([f"{p}: the event's identity {key} differs from its file name"])
            yield Entry("obligation_event", key, p.relative_to(self.root).as_posix(),
                        hashlib.sha256(data).hexdigest(), None, ev.capture_manifest_id, ev.obligation_id, ev.event)

    def verify(self) -> dict:
        return self.index.verify(self.enumerate_evidence)

    def rebuild_index(self) -> int:
        """Explicit recovery from the authoritative events (never changed)."""
        return self.index.rebuild_from(self.enumerate_evidence)


# ------------------------------------------------------------------------------------------------ obligation sources


def _full(record) -> list[LayerScope]:
    return [LayerScope(layer=x.layer, positions=x.stored) for x in record.layers if not x.stored.is_empty]


def obligations_for_pending(ledger: ObligationLedger, record, *, reference: str,
                            purpose: str = "pending_annotation") -> Optional[RetentionObligationEvent]:
    if purpose not in FULL_ARTIFACT_PURPOSES:
        raise ConfigError(f"{purpose} is not a full-artifact purpose")
    scope = _full(record)
    if not scope:
        return None
    return ledger.open(capture_manifest_id=record.capture_manifest_id,
                       logical_content_sha256=record.logical_content_sha256, purpose=purpose, reference=reference,
                       scope=scope, all_layers_and_positions=True)


def obligations_for_eligibility(ledger: ObligationLedger, record, eligibility, *, purpose: str, reference: str,
                                states: Sequence[str] = ("positive", "negative")) -> Optional[RetentionObligationEvent]:
    """Keep the definite-label anchor coordinates of one selected trace in every required layer."""
    gen = PositionSet.empty()
    for c in eligibility.cells:
        for st in states:
            gen = gen.union(getattr(c, st))
    if gen.is_empty:
        return None
    P = record.prompt_token_count
    full = PositionSet.from_ranges((a + P, b + P) for a, b in gen.ranges)
    scope = [LayerScope(layer=L, positions=full) for L in eligibility.required_layers]
    return ledger.open(capture_manifest_id=record.capture_manifest_id,
                       logical_content_sha256=record.logical_content_sha256, purpose=purpose, reference=reference,
                       scope=scope)


def _check_reservoir_member(m, ps, rec, v, layers) -> PositionSet:
    """M6.3 (D-286): a sampled trace's protection binds its OWN original activation evidence. Returns the selected
    full-sequence coordinates after checking the record, the checkpoint and coverage."""
    tid = m.trace_id
    if rec is None or v is None:
        raise ConfigError(f"{tid}: the sampled trace's original storage record and verification checkpoint are "
                          "both required (records_by_trace=, verifications_by_trace=)")
    if rec.trace_id != tid or v.trace_id != tid:
        raise ConfigError(f"{tid}: the supplied storage evidence belongs to another trace "
                          f"(record {rec.trace_id}, checkpoint {v.trace_id})")
    if (rec.storage_record_id, rec.capture_manifest_id) != (m.storage_record_id, m.capture_manifest_id):
        raise ConfigError(f"{tid}: the storage record is not the sampled original artifact "
                          f"({rec.storage_record_id}/{rec.capture_manifest_id}; selected "
                          f"{m.storage_record_id}/{m.capture_manifest_id})")
    if v.verification_id != m.verification_id or v.capture_manifest_id != rec.capture_manifest_id:
        raise ConfigError(f"{tid}: the verification checkpoint is not the one the selection was sampled from")
    if v.is_full_copy_evidence:
        if v.storage_record_id != rec.storage_record_id or v.logical_content_sha256 != rec.logical_content_sha256:
            raise ConfigError(f"{tid}: the checkpoint verifies another storage record or logical content")
    elif v.representation == "verified_subset":
        if v.source_record_id != rec.storage_record_id or not v.compared_with_source_record:
            raise ConfigError(f"{tid}: the retained subset is not source-linked to (and compared with) the original "
                              "storage record")
    elif v.method != "synthetic-fixture-availability/1":
        raise ConfigError(f"{tid}: unsupported verification representation {v.representation!r}")
    if rec.prompt_token_count != m.prompt_token_count:
        raise ConfigError(f"{tid}: prompt-coordinate offset {m.prompt_token_count} disagrees with the storage "
                          f"record ({rec.prompt_token_count}); shifted coordinates are refused")
    full = PositionSet.of(p + rec.prompt_token_count for p in ps)
    stored = {x.layer: x.stored for x in rec.layers}
    for L in layers:
        if L not in stored:
            raise ConfigError(f"{tid}: candidate layer {L} is not stored for the sampled artifact")
        miss = full.difference(stored[L]).union(full.difference(v.stored_positions(L)))
        if not miss.is_empty:
            raise ConfigError(f"{tid}: selected coordinates {list(miss.ranges)[:3]} of layer {L} are not stored and "
                              "verified; unavailable coordinates are never protected or invented")
    return full


def obligations_for_reservoir(ledger: ObligationLedger, records_by_trace: dict, reservoir, *,
                              verifications_by_trace: Optional[dict] = None) -> list:
    """``sae_reservoir`` obligations over the selected positions of a token reservoir, bound to each sampled trace's
    ORIGINAL artifact. M6.3 (D-286): every sampled trace is validated against the reservoir's own member evidence
    (:class:`~selfcorr.contracts.research.ReservoirMember`), its storage record and its checkpoint BEFORE any
    obligation is opened; a dictionary key is never trusted."""
    by_trace: dict = {}
    for e in reservoir.entries:
        by_trace.setdefault(e.trace_id, []).append(e.position)
    members = {m.trace_id: m for m in getattr(reservoir, "members", None) or []}
    vers = verifications_by_trace or {}
    plan = []
    for tid, ps in sorted(by_trace.items()):
        m = members.get(tid)
        if m is None:
            raise ConfigError(f"{tid}: the reservoir records no evidence of this sampled trace; its protection cannot "
                              "be bound to an artifact")
        full = _check_reservoir_member(m, ps, records_by_trace.get(tid), vers.get(tid), reservoir.layers)
        plan.append((records_by_trace[tid], full))
    return [ledger.open(capture_manifest_id=rec.capture_manifest_id, logical_content_sha256=rec.logical_content_sha256,
                        purpose="sae_reservoir", reference=reservoir.reservoir_id,
                        scope=[LayerScope(layer=L, positions=full) for L in reservoir.layers])
            for rec, full in plan]


# ------------------------------------------------------------------------------------------------ planning


def _retained(active: Sequence[RetentionObligationEvent]) -> dict[int, PositionSet]:
    out: dict[int, PositionSet] = {}
    for o in active:
        for s in o.scope:
            out[s.layer] = out.get(s.layer, PositionSet.empty()).union(s.positions)
    return out


INTAKE_PURPOSES = FULL_ARTIFACT_PURPOSES


def _history_protections(cap: str, rec, history: Sequence[RetentionObligationEvent]) -> list[str]:
    """Positive-evidence rule: unknown, conflicting or incomplete history is protective."""
    out = []
    if not history:
        return ["no obligation history: the lifecycle never established or closed protection for this artifact "
                "(unknown history is protective)"]
    if any(e.logical_content_sha256 != rec.logical_content_sha256 for e in history):
        out.append("obligation history names other logical content than the stored artifact (conflict)")
    opened = {e.obligation_id for e in history if e.event == "open"}
    if any(e.event == "close" and e.obligation_id not in opened for e in history):
        out.append("a close event without its open event (incomplete history)")
    if not any(e.event == "open" and e.purpose in INTAKE_PURPOSES for e in history):
        out.append("no intake protection (pending annotation / quality control / unresolved) was ever established "
                   "for this artifact (incomplete lifecycle)")
    stored = {x.layer: x.stored for x in rec.layers}
    for e in history:
        if e.event != "open":
            continue
        for sc in e.scope:
            if not sc.positions.issubset(stored.get(sc.layer, PositionSet.empty())):
                out.append(f"obligation {e.obligation_id} names coordinates missing from the stored artifact "
                           f"(layer {sc.layer}): retained data cannot be shown to exist")
                break
    return out


def _current_copy(v, cap: str, rec, other_ids: dict, primary, state: str, reverify: bool, source,
                  fresh_after: Optional[datetime]) -> Optional[str]:
    """None if verification ``v`` is CURRENT full-copy evidence for ``rec``; otherwise why not."""
    if v.capture_manifest_id != cap or v.logical_content_sha256 != rec.logical_content_sha256:
        return "of another artifact"
    if not v.is_full_copy_evidence:
        return "not full-copy evidence (subset)"
    st = other_ids.get(v.store_id)
    if st is None or v.store_id == primary.store_id or v.store_role != "backup" or st.role != "backup":
        return "not a separate declared backup store"
    if v.source_independence != "checked_distinct" or not v.compared_with_source_record:
        return "independence from the source was not established (compared record and distinct files required)"
    if v.policy_state_sha256 != state:
        return "verified under another obligation state (stale)"
    if fresh_after is not None and v.verified_at < fresh_after:
        return "older than the required freshness"
    try:
        got = st.read_record(cap)
    except Exception as exc:  # noqa: BLE001
        return f"the copy's record is unreadable now ({type(exc).__name__})"
    if got is None or got[0].storage_record_id != v.storage_record_id or \
            got[0].logical_content_sha256 != rec.logical_content_sha256:
        return "the copy the verification names is not the copy the store holds now"
    for sid in v.shards:
        if not st.shard_path(sid).exists():
            return f"verified shard {sid} is missing now"
    if reverify:
        from .streaming_verify import CopyVerificationFailed, stream_verify_record
        try:
            res = stream_verify_record(st, cap, expected=rec, source_store=source)
        except CopyVerificationFailed as exc:
            return f"fresh re-verification failed ({exc})"
        if res["source_independence"] != "checked_distinct":
            return "fresh re-verification could not establish independence from the source"
    return None


def load_subsets(store: LocalActivationStore) -> list:
    """Durably published :class:`ActivationSubsetRecord` evidence of a subset store."""
    from ...contracts.retention_obligations import ActivationSubsetRecord

    return [ActivationSubsetRecord.from_dict(json.loads(p.read_text("utf-8")))
            for p in scandir_files(store.root / "subsets")]


def _subset_covers(required, cap, rec, subset_stores, reverify) -> Optional[str]:
    from .streaming_verify import CopyVerificationFailed, stream_verify_record

    for st in subset_stores:
        for sub in load_subsets(st):
            if sub.capture_manifest_id != cap or sub.parent_storage_record_id != rec.storage_record_id or \
                    sub.parent_logical_content_sha256 != rec.logical_content_sha256:
                continue
            have = {x.layer: x.positions for x in sub.scope}
            if not all(r.positions.issubset(have.get(r.layer, PositionSet.empty())) for r in required):
                continue
            got = st.read_record(cap)
            if got is None or got[0].storage_record_id != sub.subset_storage_record_id:
                continue
            if reverify:
                try:
                    stream_verify_record(st, cap)
                except CopyVerificationFailed:
                    continue
            return sub.subset_id
    return None


def plan_retention(primary: LocalActivationStore, ledger: ObligationLedger, *,
                   other_copies: Sequence[LocalActivationStore] = (), verifications: Sequence = (),
                   subset_stores: Sequence[LocalActivationStore] = (), reverify: bool = True,
                   fresh_after: Optional[datetime] = None, at: Optional[datetime] = None) -> RetentionPlan:
    """``verifications``: :class:`CopyVerificationRecord` evidence of copies in ``other_copies`` - counted only if
    current (see the module docstring)."""
    from ...research.readiness import require_m6_operation

    reader = ActivationReader(primary, strict=True)
    for cap in primary.records():                # every planned record must be offline synthetic (D-271)
        pv = reader.record(cap).provenance
        require_m6_operation("offline_retention_planning", namespace=pv.namespace, synthetic=pv.synthetic)
    other_ids = {s.store_id: s for s in other_copies}
    state = ledger.state_digest()
    arts: list[ArtifactPlan] = []
    block_obligated: dict = {}           # shard_id -> [bool per block]
    unresolved_shards: set = set()
    protected_shards: set = set()
    temp_bytes = 0
    for cap in primary.records():
        rec, idx = reader._resolve(cap)
        history = ledger.history_for(cap)
        active = ledger.active_for(cap)
        kept = _retained(active)
        stored = sum(x.stored.count for x in rec.layers)
        retained = sum(kept.get(x.layer, PositionSet.empty()).intersection(x.stored).count for x in rec.layers)
        protections = _history_protections(cap, rec, history)
        purposes = {o.purpose for o in active}
        for p in FULL_ARTIFACT_PURPOSES:
            if p in purposes:
                protections.append(f"active {p} obligation keeps every stored coordinate")
        if rec.representation.kind == "verified_subset":
            protections.append("verified subset: never released through the full-copy path")
        full_copies, rejected = [], {}
        for v in verifications:
            if v.capture_manifest_id != cap:
                continue
            why = _current_copy(v, cap, rec, other_ids, primary, state, reverify, primary, fresh_after)
            if why is None:
                full_copies.append(v.verification_id)
            else:
                rejected[v.verification_id] = why
        full_copies = sorted(set(full_copies))
        if stored and not full_copies:
            protections.append("no other CURRENTLY verified full backup copy: this is the last recoverable copy")
        required, req_bytes, subset_id = None, None, None
        if stored - retained > 0 and retained > 0:
            required = [LayerScope(layer=L, positions=ps.intersection(next(x.stored for x in rec.layers
                                                                           if x.layer == L)))
                        for L, ps in sorted(kept.items())
                        if not ps.intersection(next((x.stored for x in rec.layers if x.layer == L),
                                                    PositionSet.empty())).is_empty]
            width = ELEMENT_BYTES[rec.encoding.logical_dtype]
            req_bytes = sum(s.positions.count for s in required) * rec.hidden_size * width
            subset_id = _subset_covers(required, cap, rec, subset_stores, reverify) if subset_stores else None
            if subset_id is None:
                temp_bytes += req_bytes
        if stored == 0 or retained == stored:
            cls = "none"
        elif full_copies:
            cls = "redundant_copy_candidate"
        else:
            cls = "last_recoverable_copy_review_candidate"
        if any(p in purposes for p in FULL_ARTIFACT_PURPOSES) or _history_protections(cap, rec, history):
            cls = "none"
        arts.append(ArtifactPlan(capture_manifest_id=cap, trace_id=rec.trace_id,
                                 logical_content_sha256=rec.logical_content_sha256, stored_coordinates=stored,
                                 retained_coordinates=retained, unobligated_coordinates=stored - retained,
                                 active_obligations=sorted(o.obligation_id for o in active), protections=protections,
                                 verified_full_copies=full_copies, release_class=cls, required_new_copy=required,
                                 required_new_copy_bytes_estimate=req_bytes,
                                 details={"rejected_verifications": rejected, "durable_subset": subset_id,
                                          "storage_record_id": rec.storage_record_id,
                                          "shards": sorted({b.shard_id for b in (idx.blocks if idx else [])})}))
        for b in (idx.blocks if idx else []):
            ob = not b.positions.isdisjoint(kept.get(b.layer, PositionSet.empty()))
            block_obligated.setdefault(b.shard_id, []).append(ob)
            if any(p in purposes for p in FULL_ARTIFACT_PURPOSES):
                unresolved_shards.add(b.shard_id)
            if cls == "none":
                protected_shards.add(b.shard_id)
    inv = inventory_store(primary)
    shards = []
    reclaim = 0
    for sid, size in sorted({**inv.published_referenced, **inv.published_unreferenced,
                             **inv.unattributable}.items()):
        traces = inv.shard_traces.get(sid, [])
        if sid in inv.published_unreferenced or sid in inv.unattributable or not inv.complete_reference_scan:
            cls = "unknown"
        elif sid in unresolved_shards:
            cls = "contains_unresolved_data"
        elif any(block_obligated.get(sid, [])):
            cls = "contains_obligated_coordinates"
        elif sid in protected_shards:
            cls = "contains_protected_artifact"
        else:
            cls = "fully_unobligated"
            reclaim += size
        shards.append(ShardDisposition(shard_id=sid, store_id=primary.store_id, bytes=size, traces=traces,
                                       classification=cls))
    created = at or datetime.now(timezone.utc)
    pid = artifact_id("retention_plan", {"store": primary.store_id, "state": state,
                                         "artifacts": content_digest([a.model_dump(mode="json") for a in arts]),
                                         "verifications": sorted(v.verification_id for v in verifications)})
    return RetentionPlan(plan_id=pid, created_at=created, policy_state_sha256=state, artifacts=arts, shards=shards,
                         temporary_storage_bytes_estimate=temp_bytes, potential_reclaimable_bytes_estimate=reclaim,
                         notes=["dry run: nothing was deleted, moved or rewritten",
                                "a shard shared with obligated, unresolved or protected data is never reclaimable",
                                "release candidacy needs positive lifecycle evidence; unknown history is protective"])


NOTICES = ("execution unavailable in M6: no original activation data are deleted",
           "a structured authorization record is not evidence of genuine owner consent (M8 "
           "verifies signed owner approvals; no production owner identity is enrolled)")


def release_binding(plan: RetentionPlan, capture_manifest_id: str, requested_scope: str) -> dict:
    """What an owner authorization must bind for one artifact (D-269): plan, obligation state, artifact identity,
    the released (unobligated) coordinate count, the physical shards and the verified copies relied on."""
    a = next((x for x in plan.artifacts if x.capture_manifest_id == capture_manifest_id), None)
    if a is None:
        raise ConfigError(f"{capture_manifest_id}: artifact not in the plan")
    body = {"plan_id": plan.plan_id, "policy_state_sha256": plan.policy_state_sha256, "scope": requested_scope,
            "capture_manifest_id": a.capture_manifest_id, "logical_content_sha256": a.logical_content_sha256,
            "storage_record_id": a.details.get("storage_record_id"),
            "unobligated_coordinates": a.unobligated_coordinates,
            "retained_scope": [s.model_dump(mode="json") for s in (a.required_new_copy or [])],
            "shards": list(a.details.get("shards", [])), "verified_copies": list(a.verified_full_copies)}
    return {**body, "binding_sha256": content_digest(body)}


def simulate_release(plan: RetentionPlan, capture_manifest_id: str, *, requested_scope: str,
                     authorization: Optional[dict] = None, current_state_sha256: Optional[str] = None
                     ) -> ReleaseSimulation:
    """Non-destructive evaluation. ``denial_reasons`` are the BLOCKING findings; the standing M6 notices (execution
    unavailable; a structured record is not proof of consent) are in ``details["notices"]``. An authorization must
    carry :func:`release_binding` of THIS artifact, plan and obligation state; any later obligation (a changed
    state) makes it stale (D-164 temporal semantics)."""
    a = next((x for x in plan.artifacts if x.capture_manifest_id == capture_manifest_id), None)
    reasons = []
    if a is None:
        reasons.append("artifact not in the plan")
    else:
        if requested_scope == "last_recoverable_copy":
            reasons += a.protections
            if a.required_new_copy and not a.details.get("durable_subset"):
                reasons.append("retained coordinates must first be preserved by a durable, verified subset copy")
        else:
            reasons += [p for p in a.protections if "last recoverable" not in p]
            if not a.verified_full_copies:
                reasons.append("no other currently verified full copy: a working copy is not redundant")
        if a.unobligated_coordinates == 0:
            reasons.append("every stored coordinate is under an active obligation")
        if a.release_class == "none" and not any(r in reasons for r in a.protections):
            reasons.append("the plan classifies this artifact as not releasable")
    if current_state_sha256 is None:
        reasons.append("current obligation state not supplied: the plan cannot be shown to be current")
    elif current_state_sha256 != plan.policy_state_sha256:
        reasons.append("obligation history changed since the plan was made: re-plan")
    if not authorization or authorization.get("kind") != "release_authorized" or not authorization.get("decided_by"):
        reasons.append("no explicit owner release authorization")
    else:
        if authorization.get("plan_id") != plan.plan_id or \
                authorization.get("policy_state_sha256") != (current_state_sha256 or plan.policy_state_sha256):
            reasons.append("the authorization does not bind this plan and the current obligation state (stale)")
        if authorization.get("scope") != requested_scope:
            reasons.append(f"the authorization covers {authorization.get('scope')!r}, not {requested_scope!r}")
        if a is not None:
            want = release_binding(plan, capture_manifest_id, requested_scope)["binding_sha256"]
            if authorization.get("binding_sha256") != want:
                reasons.append("the authorization does not bind this artifact, its coordinates, physical shards and "
                               "verified copies")
    return ReleaseSimulation(plan_id=plan.plan_id, capture_manifest_id=capture_manifest_id,
                             requested_scope=requested_scope, eligible_for_owner_review=not reasons,
                             denial_reasons=reasons,
                             details={"authorization_supplied": bool(authorization), "notices": list(NOTICES)})


def execute_release(*_args, **_kwargs):
    """Unavailable in M6 whatever is supplied (structurally valid authorization included)."""
    raise ReleaseUnavailable("release execution is unavailable in M6: original activation data are never deleted")
