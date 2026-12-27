"""Adequacy measurement, collection rounds, stopping and pausing (M6-D7; D-252).

* :func:`measure_adequacy` counts, per task/horizon, traces and positions with definite labels in the PRIMARY
  scope, leakage groups with a positive, pending traces and activation-unavailable positions. Pending annotations
  are reported separately and never counted as negatives. Thresholds are caller-supplied; with none, ``met`` is
  ``None`` and adequacy can never be the stop reason (there is no default threshold);
* :func:`decide_round` produces an immutable :class:`CollectionRoundRecord` with exactly one decision: continue,
  stop (adequacy met with a configured threshold, assignments exhausted, budget or storage reservation exhausted)
  or pause (annotation backlog limit, owner pause, integrity failure, missing configuration). Rounds chain by
  ``previous_round_id``;
* :class:`StorageReservation` reserves estimated bytes per admitted trace against an explicit bound before work is
  admitted (via the :class:`~selfcorr.research.scheduler.ResourceLedger`), so a round never overcommits storage.

Adaptive collection is TRAINING-ONLY (D-185): a round may admit only training-role assignments; evaluation roles
are collected exhaustively under their frozen protocol and never stopped on adequacy.

M6.1 (D-268):

* an adequacy threshold must be a meaningful policy: every configured cell names at least one known count metric
  with a positive integer bound (an empty or unknown threshold is refused - M6 read ``{}`` as met);
* counts are distinct per trace: an identical repeated eligibility record counts once, two different eligibility
  versions of one trace are refused; questions, leakage groups, traces, target events, negative subtypes, anchors and
  available vectors are reported separately;
* an incomplete round (admitted work outstanding) cannot establish adequacy (``round_incomplete`` pause);
* storage is accounted as committed (persisted bytes, restored from durable round state) plus outstanding
  reservations - completing a trace converts its reservation into persistent use, it never frees the bound;
* :class:`RoundController` drives real offline collection (:func:`~selfcorr.generation.natural.run_collection`)
  round by round with durable, resumable state: the admission intent is published before any work, the decision
  after it; prior admitted work is never re-admitted and an interrupted round resumes its own admission.

M6.3 (D-285):

* a durable admission intent never overrides a CURRENT execution restriction. Recovering prior admitted work first
  checks every reservation, then the restrictions (integrity failure, owner pause, exhausted execution budget)
  BEFORE any previously unexecuted model forward: under a restriction nothing new is executed and a ``pause`` is
  recorded with the unexecuted admission outstanding (the intent, assignment identities and order are preserved and
  the same admission resumes, once, when permitted). Under an owner pause or an exhausted budget, work already
  generated is reconciled without generation (a recovery bounded to zero new attempts) and its storage committed;
  under an integrity failure nothing is executed, recovered or committed;
* population denominators come from the authoritative collection history of the controller's ADMITTED assignments
  (never a store-wide report): ``generation_attempts`` counts dispatched attempts (a technical retry is another
  attempt, a resumed or reread attempt is counted once), ``accepted_traces`` counts accepted generations
  independently of annotation and eligibility; ``eligibility_records`` and ``accepted_awaiting_eligibility`` are
  reported separately, with generation outcomes (not started, unresolved, deferred, failed) per assignment.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Mapping, Optional, Sequence

from ..contracts.common import RecordProvenance
from ..contracts.purpose import require_population_scope
from ..contracts.research import (CELL_STATES, AdequacyCell, CollectionRoundRecord, PolicyRef,
                                  TaskEligibilityRecord)
from ..contracts.roles import TRAINING_COLLECTION_ROLES
from ..errors import ConfigError, SafetyGateError
from ..storage.ids import artifact_id
from .scheduler import ResourceLedger


_OFFLINE = SimpleNamespace(namespace="test", synthetic=True)   # adequacy is measured in the offline scope only
ADEQUACY_METRICS = ("traces_with_positive", "traces_with_negative", "positive_positions", "negative_positions",
                    "leakage_groups_with_positive", "leakage_groups_with_negative", "questions_with_positive",
                    "questions_with_negative", "positive_events", "available_positions")


def validate_thresholds(thresholds: Optional[Mapping[str, Mapping]], tasks: Sequence[tuple[str, Optional[int]]]
                        ) -> dict:
    """A caller-supplied adequacy policy must be meaningful: known cells, nonempty, known metrics, positive ints."""
    if thresholds is None:
        return {}
    if not isinstance(thresholds, Mapping) or not thresholds:
        raise ConfigError("an adequacy policy names at least one task cell (omit it entirely for no threshold)")
    keys = {f"{t}@{h}" if h is not None else t for t, h in tasks}
    out = {}
    for k, th in thresholds.items():
        if k not in keys:
            raise ConfigError(f"adequacy threshold for {k!r}, which is not a measured task cell {sorted(keys)}")
        if not isinstance(th, Mapping) or not th:
            raise ConfigError(f"{k}: an empty adequacy threshold is not a policy (it would be met by nothing)")
        unknown = sorted(set(th) - set(ADEQUACY_METRICS))
        if unknown:
            raise ConfigError(f"{k}: unknown adequacy threshold metrics {unknown}; known {list(ADEQUACY_METRICS)}")
        for m, v in th.items():
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise ConfigError(f"{k}.{m}: an adequacy bound is a positive integer, not {v!r}")
        out[k] = dict(th)
    return out


def _distinct(eligibilities: Sequence[TaskEligibilityRecord]) -> tuple[list, int]:
    by: dict = {}
    dup = 0
    def content(x):                                  # M6.2 (D-273): identical means identical CONTENT, not id only
        return x.model_dump(mode="json") if hasattr(x, "model_dump") else x.eligibility_id

    for e in eligibilities:
        old = by.get(e.trace_id)
        if old is None:
            by[e.trace_id] = e
        elif old.eligibility_id == e.eligibility_id and content(old) == content(e):
            dup += 1
        elif old.eligibility_id == e.eligibility_id:
            raise ConfigError(f"{e.trace_id}: two different eligibility records under one id {e.eligibility_id} "
                              "(altered evidence); adequacy fails closed")
        else:
            raise ConfigError(f"{e.trace_id}: two eligibility versions ({old.eligibility_id}, {e.eligibility_id}); "
                              "adequacy reads exactly one current eligibility per trace")
    return [by[t] for t in sorted(by)], dup


def measure_adequacy(eligibilities: Sequence[TaskEligibilityRecord], tasks: Sequence[tuple[str, Optional[int]]], *,
                     thresholds: Optional[Mapping[str, Mapping]] = None) -> list[AdequacyCell]:
    """``thresholds["P3@32"] = {"traces_with_positive": n, ...}`` (caller-supplied; validated)."""
    bad = sorted({e.research_role for e in eligibilities if e.research_role not in TRAINING_COLLECTION_ROLES})
    if bad:
        raise SafetyGateError(f"adaptive adequacy never reads evaluation roles {bad} (final evaluation outcomes "
                              "never influence collection, stopping or targets)")
    require_population_scope(eligibilities, _OFFLINE, what="eligibility")
    ths = validate_thresholds(thresholds, tasks)
    els, _dup = _distinct(eligibilities)
    out = []
    pending = sum(1 for e in els if e.scope == "pending_annotation")
    for task, h in tasks:
        pos_t = neg_t = pos_p = neg_p = unav = prim = anchors = avail = 0
        groups_p, groups_n, q_p, q_n, events = set(), set(), set(), set(), set()
        subtypes: dict = {}
        for e in els:
            c = e.cell(task, h)
            if c is None:
                continue
            unav += c.activation_unavailable.count
            if e.scope != "primary":
                continue
            prim += 1
            n_any = sum(getattr(c, st).count for st in CELL_STATES)
            anchors += n_any
            avail += n_any - c.activation_unavailable.count
            if c.positive.count:
                pos_t += 1
                groups_p.add(e.leakage_group_id)
                q_p.add(e.canonical_question_id)
            if c.negative.count:
                neg_t += 1
                groups_n.add(e.leakage_group_id)
                q_n.add(e.canonical_question_id)
            pos_p += c.positive.count
            neg_p += c.negative.count
            for ev in getattr(c, "evidence", []):
                if ev.available and ev.convention_state == "positive":
                    events.update((e.trace_id, t) for t in ev.target_event_ids)
                if ev.available and ev.convention_state == "negative":
                    k = ",".join(f"{a}={b}" for a, b in sorted(ev.subtype.items())) or (ev.window_status or "plain")
                    subtypes[k] = subtypes.get(k, 0) + 1
        key = f"{task}@{h}" if h is not None else task
        th = ths.get(key)
        cell = AdequacyCell(task=task, horizon_tokens=h, traces_with_positive=pos_t, traces_with_negative=neg_t,
                            positive_positions=pos_p, negative_positions=neg_p, pending_traces=pending,
                            unavailable_positions=unav, leakage_groups_with_positive=len(groups_p),
                            leakage_groups_with_negative=len(groups_n), questions_with_positive=len(q_p),
                            questions_with_negative=len(q_n), primary_traces=prim, positive_events=len(events),
                            negative_subtypes=dict(sorted(subtypes.items())), anchors=anchors,
                            available_positions=avail, threshold=th)
        if th is not None:
            cell = cell.model_copy(update={"met": all(getattr(cell, k) >= v for k, v in th.items())})
        out.append(cell)
    return out


def population_summary(assignments: Sequence, eligibilities: Sequence[TaskEligibilityRecord], *,
                       attempts: Optional[int] = None, accepted: Optional[int] = None,
                       outcomes: Optional[Mapping[str, int]] = None) -> dict:
    """Denominators kept distinct (M6-D7): questions, leakage groups, attempts, accepted traces, per role and scope.
    The historical 140,000-trace figure is informational only and is never a quota, cap or stop threshold.

    M6.3 (D-285): ``attempts``, ``accepted`` and ``outcomes`` come from the authoritative collection history of the
    applicable assignments; an accepted generation is accepted whether or not its eligibility exists, so
    ``accepted_traces`` is never derived from eligibility records (unknown -> ``None``, never estimated)."""
    per_role: dict = {}
    for e in eligibilities:
        d = per_role.setdefault(e.research_role, {})
        d[e.scope] = d.get(e.scope, 0) + 1
    n_el = len(eligibilities)
    return {"unique_canonical_questions": len({a.canonical_question_id for a in assignments}),
            "unique_leakage_groups": len({a.leakage_group_id for a in assignments}),
            "generation_attempts": attempts, "accepted_traces": accepted,
            "eligibility_records": n_el,
            "accepted_awaiting_eligibility": None if accepted is None else accepted - n_el,
            "generation_outcomes": None if outcomes is None else dict(sorted(outcomes.items())),
            "eligible_primary": sum(1 for e in eligibilities if e.scope == "primary"),
            "eligible_auxiliary": sum(1 for e in eligibilities if e.scope == "auxiliary_partial"),
            "traces_with_eligible_positions": sum(1 for e in eligibilities if e.scope in ("primary", "auxiliary_partial")
                                                  and any(c.positive.count or c.negative.count for c in e.cells)),
            "pending_annotation": sum(1 for e in eligibilities if e.scope == "pending_annotation"),
            "per_role_and_scope": {k: dict(sorted(v.items())) for k, v in sorted(per_role.items())}}


class StorageReservation:
    """Explicit byte bound over committed (persisted) + outstanding (reserved) bytes. Each admitted trace reserves
    its estimate first; when its storage is final the reservation is COMMITTED at its actual size (persistent use);
    only work that persisted nothing is released. ``committed_bytes`` restores durable prior use."""

    def __init__(self, bound_bytes: int, per_trace_estimate_bytes: int, *, committed_bytes: int = 0):
        if bound_bytes <= 0 or per_trace_estimate_bytes <= 0:
            raise ConfigError("storage bound and per-trace estimate are explicit (no defaults)")
        self.ledger = ResourceLedger({"storage_bytes": bound_bytes}, {"storage_bytes": per_trace_estimate_bytes},
                                     committed={"storage_bytes": committed_bytes})

    def reserve(self, key) -> Optional[str]:
        """None when reserved; otherwise the refusal reason (the caller pauses admission)."""
        return self.ledger.reserve(key)

    def commit(self, key, actual_bytes: int) -> None:
        self.ledger.commit(key, {"storage_bytes": actual_bytes})

    def release(self, key) -> None:
        """Release an outstanding reservation whose work persisted nothing."""
        self.ledger.release(key)

    @property
    def committed_bytes(self) -> int:
        return self.ledger.committed.get("storage_bytes", 0)

    def state(self) -> dict:
        return self.ledger.commitments()


def check_round_assignments(assignments: Sequence) -> None:
    bad = sorted({a.research_role for a in assignments if a.research_role not in TRAINING_COLLECTION_ROLES})
    if bad:
        raise SafetyGateError(f"adaptive rounds admit training-role assignments only (D-185); got {bad}")


def decide_round(*, protocol_id: str, round_index: int, assignment_ids: Sequence[str], admitted: int, accepted: int,
                 pending_annotation: int, adequacy: Sequence[AdequacyCell], provenance: RecordProvenance,
                 adequacy_policy: Optional[PolicyRef] = None, previous_round_id: Optional[str] = None,
                 remaining_assignments: int, budget_remaining: Optional[int] = None,
                 storage: Optional[StorageReservation] = None, annotation_backlog_limit: Optional[int] = None,
                 owner_pause: Optional[str] = None, integrity_failure: Optional[str] = None,
                 population: Optional[dict] = None, decided_at: Optional[datetime] = None,
                 outstanding: Optional[Mapping[str, int]] = None, round_kind: str = "admission",
                 identity_id: Optional[str] = None, bound_bytes: Optional[int] = None) -> CollectionRoundRecord:
    """Priority: integrity failure > owner pause > adequacy met (complete round only; otherwise ``round_incomplete``)
    > assignments exhausted > budget > storage reservation > annotation backlog > continue. A resource stop or pause
    is never reported as adequacy. ``outstanding`` counts admitted work not yet complete (e.g. pending annotation,
    unresolved generations, in-flight items)."""
    reason, decision, detail = None, "continue", ""
    out = {k: int(v) for k, v in (outstanding or {}).items() if int(v)}
    if integrity_failure:
        decision, reason, detail = "pause", "integrity_failure", integrity_failure
    elif owner_pause:
        decision, reason, detail = "pause", "owner_pause", owner_pause
    elif adequacy and all(c.met for c in adequacy) and out:
        decision, reason = "pause", "round_incomplete"
        detail = f"thresholds met provisionally; outstanding admitted work {out} must complete before adequacy"
    elif adequacy and all(c.met for c in adequacy):
        decision, reason = "stop", "adequacy_met"
    elif remaining_assignments <= 0:
        decision, reason = "stop", "assignments_exhausted"
    elif budget_remaining is not None and budget_remaining <= 0:
        decision, reason = "stop", "budget_exhausted"
    elif storage is not None and not storage.ledger.can_reserve():
        decision, reason = "stop", "storage_reservation_exhausted"
    elif annotation_backlog_limit is not None and pending_annotation >= annotation_backlog_limit:
        decision, reason, detail = "pause", "annotation_backlog_limit", \
            f"{pending_annotation} pending >= limit {annotation_backlog_limit}"
    if adequacy and any(c.met is None for c in adequacy) and reason is None:
        detail = "no adequacy threshold configured for some cells: adequacy cannot stop collection"
    at = decided_at or datetime.now(timezone.utc)
    ident = {"protocol": protocol_id, "index": round_index, "previous": previous_round_id,
             "assignments": sorted(assignment_ids)}
    if identity_id is not None:                      # M6.2 (D-276): bound to the controller identity and round kind
        ident.update({"identity": identity_id, "kind": round_kind})
    rid = artifact_id("collection_round", ident)
    return CollectionRoundRecord(round_id=rid, protocol_id=protocol_id, round_index=round_index,
                                 previous_round_id=previous_round_id, assignment_ids=sorted(assignment_ids),
                                 admitted=admitted, accepted=accepted, pending_annotation=pending_annotation,
                                 reservations=storage.state() if storage else {}, population=population or {},
                                 outstanding=out,
                                 adequacy=list(adequacy),
                                 adequacy_policy=adequacy_policy, decision=decision, stop_reason=reason,
                                 detail=detail, decided_at=at, provenance=provenance, round_kind=round_kind,
                                 identity_id=identity_id, bound_bytes=bound_bytes)


# ------------------------------------------------------------------------------------------------ controller


IDENTITY_FILE = "identity.json"


def admission_frame(candidates: Sequence) -> tuple[list, str]:
    """The predetermined candidate frame in admission order, and its digest (assignment identity, order, roles,
    role manifest, collection round and generation policy of every candidate)."""
    from ..storage.ids import content_digest

    ordered = sorted(candidates, key=lambda a: (a.ordering.position, a.assignment_id))
    ids = [a.assignment_id for a in ordered]
    if len(set(ids)) != len(ids):
        raise ConfigError("the candidate frame names an assignment twice")
    rows = [{"assignment": a.assignment_id, "position": a.ordering.position, "protocol": a.protocol_id,
             "question": a.canonical_question_id, "group": a.leakage_group_id, "role": a.research_role,
             "role_manifest": a.role_manifest_id, "dedup_release": a.dedup_release_id,
             "round": a.round.model_dump(mode="json"), "generation_policy": a.generation_policy.model_dump(mode="json"),
             "retry_limit": a.technical_retry_limit} for a in ordered]
    return ordered, content_digest(rows)


def _bytes(n, what: str) -> int:
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ConfigError(f"{what}: stored bytes are a non-negative integer, not {n!r}")
    return n


class RoundController:
    """Persistent, resumable adaptive-collection rounds over the real offline collection path (M6.1 D-268; M6.2
    D-275, D-276).

    Durable state under ``root`` (every file created exclusively, never rewritten):

    * ``identity.json`` - the controller identity: protocol, candidate frame digest and order, role manifests,
      generation policies, tasks and horizons, adequacy thresholds and policy, the per-trace admission estimate and
      the annotation backlog limit. A controller whose configuration or candidate frame differs is refused (it never
      inherits another identity's capacity or history). The byte bound is operational: recorded per record, it may
      change (e.g. be raised) between calls;
    * ``intent-NNNNNN.json`` - an admission, published before any work of round NNNNNN;
    * ``commit-<assignment>.json`` - the durable stored-byte commitment of one admitted assignment (the authority for
      committed storage across rounds, sessions and interruptions);
    * ``round-NNNNNN.json`` - the :class:`CollectionRoundRecord` decision (admission or reconciliation round).

    One call: validate the chain; RECOVER prior admitted work without a commitment (every reservation checked first
    - if any is refused, nothing executes, nothing stays reserved, and a blocked pause is recorded); RECONCILE the
    cumulative eligibility over the durable admissions (validated against accepted work); re-evaluate pause and stop
    (integrity failure, owner pause, unresolved prior generation, annotation backlog, adequacy, storage, budget,
    exhaustion); only then ADMIT new work. A decision identical to the last recorded one is not re-recorded.

    The per-trace estimate is an ADMISSION CHECK (estimated bytes reserved against the bound before work), not a hard
    bound on actual bytes: actual stored bytes are committed as measured and may exceed the estimate; any excess over
    the bound is recorded (``committed_exceeds_bound``), never hidden. This is not an OS-crash guarantee: durability
    is that of the exclusive-create publication helper (complete file or none)."""

    def __init__(self, root: Path, *, protocol_id: str, bound_bytes: int, per_trace_estimate_bytes: int,
                 provenance: RecordProvenance, thresholds: Optional[Mapping[str, Mapping]] = None,
                 tasks: Sequence[tuple[str, Optional[int]]] = (), annotation_backlog_limit: Optional[int] = None,
                 adequacy_policy: Optional[PolicyRef] = None):
        for k, v in (("bound_bytes", bound_bytes), ("per_trace_estimate_bytes", per_trace_estimate_bytes)):
            if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
                raise ConfigError(f"{k} is an explicit positive integer (no defaults), not {v!r}")
        if annotation_backlog_limit is not None and (not isinstance(annotation_backlog_limit, int) or
                                                     isinstance(annotation_backlog_limit, bool) or
                                                     annotation_backlog_limit < 1):
            raise ConfigError("annotation_backlog_limit is a positive integer")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.protocol_id, self.provenance = protocol_id, provenance
        self.tasks = list(tasks)
        self.thresholds = validate_thresholds(thresholds, self.tasks) if thresholds is not None else None
        self.backlog_limit, self.adequacy_policy = annotation_backlog_limit, adequacy_policy
        self.bound, self.estimate = bound_bytes, per_trace_estimate_bytes
        self._config = {"protocol_id": protocol_id, "tasks": [[t, h] for t, h in self.tasks],
                        "thresholds": self.thresholds, "annotation_backlog_limit": annotation_backlog_limit,
                        "adequacy_policy": adequacy_policy.model_dump(mode="json") if adequacy_policy else None,
                        "per_trace_estimate_bytes": per_trace_estimate_bytes}
        ident = self.identity()
        if ident is not None:
            for k, v in self._config.items():
                if ident.get(k) != v:
                    raise SafetyGateError(f"{self.root}: the recorded controller identity has {k}={ident.get(k)!r}, "
                                          f"this controller {v!r}; a history is reused only by its own identity "
                                          "(open a new controller root for another protocol or policy)")
        elif self._path("round", 0).exists() or self._path("intent", 0).exists():
            raise SafetyGateError(f"{self.root}: round history without a controller identity (pre-M6.2 or "
                                  "damaged); owner decision required")
        self._state = self._load()
        self.storage = StorageReservation(bound_bytes, per_trace_estimate_bytes,
                                          committed_bytes=self._state["committed_bytes"])

    # -- durable state
    def _path(self, kind: str, i: int) -> Path:
        return self.root / f"{kind}-{i:06d}.json"

    def _commit_path(self, assignment_id: str) -> Path:
        return self.root / f"commit-{assignment_id}.json"

    def identity(self) -> Optional[dict]:
        p = self.root / IDENTITY_FILE
        return json.loads(p.read_text("utf-8")) if p.exists() else None

    @property
    def configuration(self) -> dict:
        """What this controller is configured to do (a copy): tasks and horizons, adequacy and stopping policy,
        backlog limit and admission estimate."""
        return json.loads(json.dumps(self._config))

    @property
    def frame_sha256(self) -> Optional[str]:
        i = self.identity()
        return i["frame_sha256"] if i else None

    def _read(self, p: Path) -> dict:
        try:
            return json.loads(p.read_text("utf-8"))
        except (OSError, ValueError) as exc:
            raise SafetyGateError(f"{p}: unreadable controller record ({exc}); owner decision required") from None

    def _load(self) -> dict:
        """Read and VALIDATE the whole chain (M6.2, D-276)."""
        ident = self.identity()
        iid = ident["identity_id"] if ident else None
        rounds, i = [], 0
        while self._path("round", i).exists():
            rounds.append(CollectionRoundRecord.from_dict(self._read(self._path("round", i))))
            i += 1
        extra = sorted(int(p.stem.split("-")[1]) for p in self.root.glob("round-*.json"))
        if extra != list(range(len(rounds))):
            raise SafetyGateError(f"{self.root}: round records {extra} are not a contiguous chain (missing "
                                  "predecessor); owner decision required")
        admitted: dict = {}
        intents: dict = {}
        for p in sorted(self.root.glob("intent-*.json")):
            k = int(p.stem.split("-")[1])
            if k > len(rounds):
                raise SafetyGateError(f"{p}: an intent beyond the open round (missing predecessor)")
            intents[k] = self._read(p)
        prev = None
        for r in rounds:
            if r.previous_round_id != prev or r.protocol_id != self.protocol_id or r.identity_id != iid:
                raise SafetyGateError(f"{self.root}: round {r.round_index} does not continue the recorded chain "
                                      "(predecessor, protocol or identity conflict)")
            it = intents.get(r.round_index)
            if r.round_kind == "admission":
                if it is None or sorted(it["assignment_ids"]) != r.assignment_ids:
                    raise SafetyGateError(f"{self.root}: admission round {r.round_index} disagrees with its intent")
            elif it is not None:
                raise SafetyGateError(f"{self.root}: reconciliation round {r.round_index} has an admission intent")
            prev = r.round_id
        open_intent = intents.get(len(rounds))
        for k, it in sorted(intents.items()):
            if it.get("protocol_id") != self.protocol_id or it.get("identity_id") != iid or \
                    it.get("previous_round_id") != (rounds[k - 1].round_id if k else None):
                raise SafetyGateError(f"{self.root}: intent {k} does not continue the recorded chain")
            for x in it["assignment_ids"]:
                if x in admitted:
                    raise SafetyGateError(f"{self.root}: assignment {x} admitted twice (rounds {admitted[x]}, {k})")
                admitted[x] = k
        committed, commits = 0, {}
        for p in sorted(self.root.glob("commit-*.json")):
            c = self._read(p)
            x = c.get("assignment_id")
            if p.name != f"commit-{x}.json" or x not in admitted or c.get("identity_id") != iid or \
                    c.get("round_index") != admitted[x]:
                raise SafetyGateError(f"{p}: a storage commitment of no admission of this controller (inconsistent "
                                      "commitment); owner decision required")
            committed += _bytes(c.get("bytes"), str(p))
            commits[x] = c
        return {"rounds": rounds, "intents": intents, "open_intent": open_intent, "admitted": admitted,
                "commits": commits, "committed_bytes": committed}

    def rounds(self) -> list[CollectionRoundRecord]:
        return list(self._load()["rounds"])

    def last_round(self) -> Optional[CollectionRoundRecord]:
        r = self.rounds()
        return r[-1] if r else None

    def admitted_ids(self) -> set:
        """Every durably admitted assignment (published intents), including an open (interrupted) admission."""
        return set(self._load()["admitted"])

    def _publish(self, path: Path, payload: dict) -> None:
        from ..generation.natural import create_exclusive

        create_exclusive(path, payload)

    def _bind_identity(self, candidates: Sequence) -> tuple[list, str]:
        from ..storage.ids import artifact_id as _aid

        check_round_assignments(candidates)
        ordered, frame_sha = admission_frame(candidates)
        foreign = sorted({a.protocol_id for a in ordered} - {self.protocol_id})
        if foreign:
            raise SafetyGateError(f"candidates of other protocols {foreign} in controller {self.protocol_id}")
        ident = self.identity()
        if ident is None:
            body = {**self._config, "frame_sha256": frame_sha, "frame_size": len(ordered),
                    "role_manifest_ids": sorted({a.role_manifest_id for a in ordered})}
            ident = {"kind": "collection_controller_identity", "version": 1,
                     "identity_id": _aid("controller_identity", body), **body}
            self._publish(self.root / IDENTITY_FILE, ident)
            self._state = self._load()
        elif ident["frame_sha256"] != frame_sha:
            raise SafetyGateError("the candidate frame (assignments, order, roles, manifests or generation policies) "
                                  "differs from the one this controller's history was admitted under; cumulative "
                                  "membership comes from the durable admissions, never from a new candidate list")
        return ordered, ident["identity_id"]

    # -- one call
    def run_round(self, store, env, candidates: Sequence, *, batch: int, bytes_for: Callable[[object], int],
                  eligibility_for: Callable[[Sequence], Sequence[TaskEligibilityRecord]],
                  owner_pause: Optional[str] = None, integrity_failure: Optional[str] = None,
                  budget_remaining: Optional[int] = None, fault: Optional[Callable[[str], None]] = None,
                  decided_at: Optional[datetime] = None, admit_new: bool = True) -> CollectionRoundRecord:
        """Recover, reconcile, re-evaluate, then (only if permitted) admit up to ``batch`` new training assignments
        of the bound frame. ``admit_new=False`` (M8.1, D-347) stops after recovery and reconciliation: the caller's
        reservation covers the work admitted earlier and nothing else. ``fault`` is a test seam (``after_intent``,
        ``after_collection``, ``after_commit``)."""
        from .readiness import require_m6_operation

        require_m6_operation("offline_collection_rounds", namespace=env.provenance.namespace,
                             synthetic=env.provenance.synthetic,
                             pretrained=bool(env.executor.model_revision or env.executor.tokenizer_revision))
        if not isinstance(batch, int) or isinstance(batch, bool) or batch < 1:
            raise ConfigError("the round batch size is an explicit positive integer")
        require_population_scope(candidates, env.provenance, what="assignment")
        ordered, iid = self._bind_identity(candidates)
        st = self._state = self._load()
        self.storage = StorageReservation(self.bound, self.estimate, committed_bytes=st["committed_bytes"])
        rounds = st["rounds"]
        if rounds and rounds[-1].decision == "stop":
            raise SafetyGateError(f"collection stopped in round {rounds[-1].round_index} "
                                  f"({rounds[-1].stop_reason}); a new round needs an owner decision")
        by_id = {a.assignment_id: a for a in ordered}
        missing = sorted(set(st["admitted"]) - set(by_id))
        if missing:
            raise SafetyGateError(f"admitted assignments {missing[:3]} are not in the bound frame")
        index = len(rounds)
        previous = rounds[-1].round_id if rounds else None
        open_intent = st["open_intent"]

        # 1. RECOVER prior admitted work without a durable commitment
        pending_work = [by_id[x] for x in sorted(st["admitted"], key=lambda x: list(by_id).index(x))
                        if x not in st["commits"]]
        if pending_work:
            refusal = self._reserve_all(pending_work)
            restriction = _execution_restriction(owner_pause, integrity_failure, budget_remaining)
            if refusal is None and restriction is not None:      # M6.3 (D-285): no unexecuted forward
                return self._blocked_recovery(store, env, ordered, iid, index, previous, pending_work, open_intent,
                                              restriction, bytes_for, eligibility_for, owner_pause,
                                              integrity_failure, budget_remaining, decided_at, fault)
            if refusal is not None:
                kw = dict(kind="admission", assignment_ids=sorted(open_intent["assignment_ids"])) if open_intent \
                    else dict(kind="reconciliation", assignment_ids=[])
                blocked = self._record(store, ordered, iid, index, previous, decision="pause",
                                       reason="storage_reservation_exhausted", eligibility_for=eligibility_for,
                                       detail=f"blocked: prior admitted work ({len(pending_work)} assignment(s)) "
                                              f"cannot be recovered within the bound ({refusal}); nothing executed",
                                       resumed=bool(open_intent), decided_at=decided_at, publish=bool(open_intent),
                                       extra_outstanding={"unrecovered_admission": len(pending_work)}, **kw)
                return blocked if open_intent else self._publish_reconciliation(blocked)
            self._execute(store, env, pending_work, iid, st["admitted"], bytes_for, fault)
        if open_intent is not None:                  # the interrupted round is closed by its own decision
            return self._record(store, ordered, iid, index, previous, kind="admission",
                                assignment_ids=sorted(open_intent["assignment_ids"]), eligibility_for=eligibility_for,
                                owner_pause=owner_pause, integrity_failure=integrity_failure,
                                budget_remaining=budget_remaining, resumed=True, decided_at=decided_at)

        # 2-3. RECONCILE and re-evaluate before any new admission
        recovered = sorted(a.assignment_id for a in pending_work)
        pre = self._record(store, ordered, iid, index, previous, kind="reconciliation", assignment_ids=[],
                           eligibility_for=eligibility_for, owner_pause=owner_pause,
                           integrity_failure=integrity_failure, budget_remaining=budget_remaining,
                           decided_at=decided_at, publish=False, pre_admission=True, recovered=recovered)
        if pre.decision != "continue" or recovered:  # a recovery is always recorded; a block is never admitted past
            pre = self._publish_reconciliation(pre)
            if pre.decision != "continue":
                return pre
            index, previous = pre.round_index + 1, pre.round_id
        if not admit_new:
            return pre

        # 4. ADMIT new work (every reservation checked; a refusal stops admission without leaking)
        admitted = []
        for a in ordered:
            if a.assignment_id in st["admitted"]:
                continue
            if len(admitted) == batch or self.storage.reserve(a.assignment_id) is not None:
                break
            admitted.append(a)
        if not admitted:                              # exhausted or no reservation possible
            reason = "assignments_exhausted" if all(a.assignment_id in st["admitted"] for a in ordered) \
                else "storage_reservation_exhausted"
            return self._publish_reconciliation(pre.model_copy(update={"decision": "stop", "stop_reason": reason}))
        self._publish(self._path("intent", index), {
            "kind": "collection_round_intent", "version": 2, "protocol_id": self.protocol_id, "identity_id": iid,
            "round_index": index, "previous_round_id": previous,
            "assignment_ids": [a.assignment_id for a in admitted], "estimate_bytes": self.estimate,
            "bound_bytes": self.bound, "committed_bytes_before": self.storage.committed_bytes})
        if fault:
            fault("after_intent")
        adm = {**st["admitted"], **{a.assignment_id: index for a in admitted}}
        self._execute(store, env, admitted, iid, adm, bytes_for, fault)
        return self._record(store, ordered, iid, index, previous, kind="admission",
                            assignment_ids=sorted(a.assignment_id for a in admitted), eligibility_for=eligibility_for,
                            owner_pause=owner_pause, integrity_failure=integrity_failure,
                            budget_remaining=budget_remaining, resumed=False, decided_at=decided_at)

    # -- helpers
    def _reserve_all(self, work: Sequence) -> Optional[str]:
        held = []
        for a in work:
            refusal = self.storage.reserve(a.assignment_id)
            if refusal is not None:
                for k in held:
                    self.storage.release(k)
                return refusal
            held.append(a.assignment_id)
        return None

    def _execute(self, store, env, work, iid, admitted_map, bytes_for, fault) -> None:
        from ..generation.natural import run_collection

        run_collection(store, env, list(work))
        if fault:
            fault("after_collection")
        self._commit(work, iid, admitted_map, bytes_for, fault)

    def _blocked_recovery(self, store, env, ordered, iid, index, previous, pending_work, open_intent, restriction,
                          bytes_for, eligibility_for, owner_pause, integrity_failure, budget_remaining, decided_at,
                          fault) -> CollectionRoundRecord:
        """Recovery under a current restriction (M6.3, D-285): no previously unexecuted model forward. Under an owner
        pause or an exhausted budget, already-generated work is reconciled without generation and committed."""
        from ..generation.natural import run_collection

        reason, why = restriction
        produced = [] if reason == "integrity_failure" else [a for a in pending_work if _dispatched(store, a)]
        if produced:
            unsettled = [a for a in produced if store.read_marker(a.protocol_id, a.canonical_question_id) is None]
            if unsettled:                                  # recovery bounded to ZERO new attempts (no forward)
                run_collection(store, env, unsettled, max_new_attempts=0)
                # M8.1 (D-347): an attempt cut off in the middle fails technically here. While its protocol still
                # allows a retry the question is unfinished, not final: it is resumed when permitted, never lost
                produced = [a for a in produced if not _retry_open(store, a)]
            self._commit(produced, iid, self._state["admitted"], bytes_for, fault)
        unexecuted = [a for a in pending_work if a not in produced]
        for a in unexecuted:
            self.storage.release(a.assignment_id)
        kw = dict(kind="admission", assignment_ids=sorted(open_intent["assignment_ids"])) if open_intent \
            else dict(kind="reconciliation", assignment_ids=[])
        detail = (f"blocked: {len(unexecuted)} previously admitted assignment(s) not executed under a current "
                  f"restriction ({reason}: {why}); the durable admission is preserved and resumes once when "
                  f"permitted; nothing generated")
        if produced:
            detail += f"; {len(produced)} already-generated assignment(s) reconciled without generation"
        rec = self._record(store, ordered, iid, index, previous, decision="pause", reason=reason, detail=detail,
                           eligibility_for=eligibility_for, owner_pause=owner_pause,
                           integrity_failure=integrity_failure, budget_remaining=budget_remaining,
                           resumed=bool(open_intent), decided_at=decided_at, publish=bool(open_intent),
                           extra_outstanding={"unexecuted_admission": len(unexecuted)},
                           recovered=sorted(a.assignment_id for a in produced), **kw)
        return rec if open_intent else self._publish_reconciliation(rec)

    def _commit(self, work, iid, admitted_map, bytes_for, fault) -> None:
        for a in work:
            n = _bytes(bytes_for(a), a.assignment_id)
            p = self._commit_path(a.assignment_id)
            rec = {"kind": "collection_storage_commitment", "version": 1, "identity_id": iid,
                   "assignment_id": a.assignment_id, "round_index": admitted_map[a.assignment_id], "bytes": n}
            if p.exists():
                if self._read(p) != rec:
                    raise SafetyGateError(f"{p}: conflicting storage commitment for {a.assignment_id}")
            else:
                self._publish(p, rec)
            self.storage.commit(a.assignment_id, n)
            if fault:
                fault("after_commit")

    def _reconcile(self, store, ordered, admitted_ids, eligibility_for) -> tuple[list, dict, list]:
        """Cumulative membership from the DURABLE admissions; eligibility validated against accepted work."""
        cumulative = [a for a in ordered if a.assignment_id in admitted_ids]
        accepted = {}
        for a in cumulative:
            m = store.read_marker(a.protocol_id, a.canonical_question_id)
            if m is not None:
                if m["assignment_id"] != a.assignment_id or m["protocol_id"] != self.protocol_id:
                    raise SafetyGateError(f"{a.canonical_question_id}: accepted under another assignment or "
                                          "protocol than the admitted one")
                accepted[m["trace_id"]] = a
        els = list(eligibility_for(cumulative))
        for e in els:
            a = accepted.get(e.trace_id)
            if a is None:
                raise SafetyGateError(f"{e.trace_id}: eligibility of no accepted trace of this controller's "
                                      "admitted work (foreign, unadmitted or of another protocol)")
            if e.canonical_question_id != a.canonical_question_id or e.research_role != a.research_role:
                raise SafetyGateError(f"{e.trace_id}: eligibility disagrees with its admitted assignment "
                                      "(question or role of another trace)")
        distinct, _dup = _distinct(els)
        missing = sorted(set(accepted) - {e.trace_id for e in distinct})
        return cumulative, {"accepted": accepted, "missing_eligibility": missing}, distinct

    def _record(self, store, ordered, iid, index, previous, *, kind, assignment_ids, eligibility_for,
                owner_pause=None, integrity_failure=None, budget_remaining=None, resumed=False, decided_at=None,
                decision=None, reason=None, detail="", extra_outstanding=None, publish=True,
                pre_admission=False, recovered=()) -> CollectionRoundRecord:
        st = self._load()
        admitted_ids = set(st["admitted"])
        cumulative, acc, els = self._reconcile(store, ordered, admitted_ids, eligibility_for)
        adequacy = measure_adequacy(els, self.tasks, thresholds=self.thresholds) if self.tasks else []
        pending = sum(1 for e in els if e.scope == "pending_annotation")
        unresolved = sum(1 for a in cumulative if a.assignment_id in st["commits"]
                         and store.read_marker(a.protocol_id, a.canonical_question_id) is None)
        outstanding = {"pending_annotation": pending, "unresolved_generation": unresolved,
                       "missing_eligibility": len(acc["missing_eligibility"]), **(extra_outstanding or {})}
        remaining = sum(1 for a in ordered if a.assignment_id not in admitted_ids)
        batch_accepted = sum(1 for a in cumulative if a.assignment_id in set(assignment_ids)
                             and store.read_marker(a.protocol_id, a.canonical_question_id) is not None)
        gen = _generation_accounting(store, cumulative)       # M6.3 (D-285): authoritative history, admitted only
        population = {"resumed": resumed, "cumulative_assignments": len(cumulative),
                      "cumulative_accepted": len(acc["accepted"]), "frame_assignments": len(ordered),
                      **({"recovered_assignments": list(recovered)} if recovered else {}),
                      **population_summary(cumulative, els, attempts=gen["attempts"], accepted=len(acc["accepted"]),
                                           outcomes=gen["outcomes"])}
        if decision is None and pre_admission and not integrity_failure and not owner_pause and unresolved:
            decision, reason = "pause", "round_incomplete"
            detail = (f"{unresolved} prior admitted generation(s) unresolved; no new admission until reviewed "
                      "(nothing is regenerated)")
        rec = decide_round(protocol_id=self.protocol_id, round_index=index, assignment_ids=assignment_ids,
                           admitted=len(assignment_ids), accepted=batch_accepted, pending_annotation=pending,
                           adequacy=adequacy, provenance=self.provenance, adequacy_policy=self.adequacy_policy,
                           previous_round_id=previous, remaining_assignments=remaining, storage=self.storage,
                           annotation_backlog_limit=self.backlog_limit, owner_pause=owner_pause,
                           integrity_failure=integrity_failure, budget_remaining=budget_remaining,
                           population=population, outstanding=outstanding, decided_at=decided_at,
                           round_kind=kind, identity_id=iid, bound_bytes=self.bound)
        if decision is not None:
            rec = rec.model_copy(update={"decision": decision, "stop_reason": reason, "detail": detail})
        res = dict(rec.reservations)
        res["bound_kind"] = "estimated_admission_check"
        res["committed_exceeds_bound"] = self.storage.committed_bytes > self.bound
        rec = CollectionRoundRecord.from_dict({**rec.to_dict(), "reservations": res})
        if publish:
            self._publish(self._path("round", index), rec.to_dict())
            self._state = self._load()
        return rec

    def _publish_reconciliation(self, rec: CollectionRoundRecord) -> CollectionRoundRecord:
        """Publish a zero-admission decision unless it repeats the last recorded decision exactly."""
        last = self._state["rounds"][-1] if self._state["rounds"] else None
        rec = CollectionRoundRecord.from_dict(rec.to_dict())
        if last is not None and _decision_state(last) == _decision_state(rec):
            return last
        self._publish(self._path("round", rec.round_index), rec.to_dict())
        self._state = self._load()
        return rec


def _execution_restriction(owner_pause, integrity_failure, budget_remaining) -> Optional[tuple]:
    """A current restriction on consequential model execution (M6.3, D-285), in decision priority order."""
    if integrity_failure:
        return "integrity_failure", integrity_failure
    if owner_pause:
        return "owner_pause", owner_pause
    if budget_remaining is not None and budget_remaining <= 0:
        return "budget_exhausted", "no execution budget remains"
    return None


def _dispatched(store, a) -> bool:
    """True when the assignment's generation was already dispatched (accepted, or an attempt beyond ``planned``)."""
    st = store.state(a)
    return st.accepted_attempt_id is not None or (st.last is not None and st.last.status != "planned")


def _retry_open(store, a) -> bool:
    """True while the last attempt failed technically and the protocol would still retry it automatically."""
    from ..generation.natural import NO_AUTOMATIC_RETRY, _retry_allowed

    st = store.state(a)
    return (st.accepted_attempt_id is None and st.last is not None and st.last.status == "failed_technical"
            and st.last.failure.reason_code not in NO_AUTOMATIC_RETRY and _retry_allowed(a, st.attempts))


def _generation_accounting(store, assignments) -> dict:
    """Attempts and per-assignment generation outcomes from the authoritative attempt history (M6.3, D-285)."""
    attempts = 0
    outcomes = {"accepted": 0, "not_started": 0, "unresolved": 0, "deferred": 0, "failed": 0}
    for a in assignments:
        st = store.state(a)
        attempts += sum(1 for x in st.attempts if x.status != "planned")
        if st.accepted_attempt_id is not None:
            outcomes["accepted"] += 1
        elif st.last is None or st.last.status == "planned":
            outcomes["not_started"] += 1
        elif st.last.status == "running":
            outcomes["unresolved"] += 1
        elif st.last.status == "completed":
            outcomes["deferred"] += 1
        else:
            outcomes["failed"] += 1
    return {"attempts": attempts, "outcomes": outcomes}


def _decision_state(r: CollectionRoundRecord) -> dict:
    d = r.to_dict()
    pop = {k: v for k, v in d["population"].items() if k != "resumed"}
    return {"decision": d["decision"], "stop_reason": d["stop_reason"], "detail": d["detail"],
            "outstanding": d["outstanding"], "adequacy": d["adequacy"], "population": pop,
            "bound": d.get("bound_bytes"), "committed": (d["reservations"] or {}).get("committed")}
