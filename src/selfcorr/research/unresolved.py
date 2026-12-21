"""Retry and unresolved-candidate review (M6-D8; D-253).

* annotation retry: a failed or deferred automated version may be retried by a NEW request with a different
  configuration digest (never by rewriting the old version); a trace with an existing version for the same request
  is skipped (idempotent resume). Generation is never retried because of annotation;
* unresolved candidates (judge unresolved/escalated, alignment unverified, conflicting versions, unresolved or
  uncertain labels) open an append-only review: ``open`` -> ``resolved`` (adjudicated version, excluded, kept
  unresolved) or ``withdrawn``. An open review keeps an ``unresolved_candidate`` retention obligation over the trace's
  stored coordinates; the obligation closes only with the review's resolution as evidence.

M6.1 (D-270): the protection is ESTABLISHED, not merely named. With a ledger and the trace's storage record,
:func:`open_review` opens the ``unresolved_candidate`` obligation itself; a named obligation must be an active
obligation of that trace's artifact. :func:`resolve_review` closes it only for a resolution that disposes of the
candidate (adjudicated version or exclusion) - ``kept_unresolved``, ``deferred`` and withdrawal keep the protection.
:class:`ReviewLog` refuses a resolution whose open record is not in the log or whose evidence differs, and
:func:`open_generation_reviews` opens reviews for unresolved generation completions from the collection report,
citing the immutable attempt evidence (generation is never retried or regenerated). A candidate kept unresolved
keeps its protection; a later review of it (``reopens=``) carries the same obligation and may dispose of it.

M6.2 (D-277, D-278): :func:`resolve_review` closes nothing. An adjudicated resolution is verified against the
durable annotation history (existing human-adjudication version, its adjudication record and submissions, same trace
and trace version, matching digests, resolving outcome); an exclusion needs documented evidence. The resolution is
published first (:meth:`ReviewLog.resolve`), then :func:`reconcile_review_protection` closes the obligations of
durable disposing resolutions (idempotent). A named obligation is verified (exists, active, unresolved-candidate
purpose, the trace's artifact and logical content, full coverage, linked to the review). Conflicting terminal
records of one review are refused. Unresolved generation reviews come from the report's structured identity
(``unresolved_attempts``), the attempt -> trace mapping is validated against the store and ambiguous mappings are
recorded for owner review.

M6.3 (D-284): every review LIFECYCLE has its own protection. The obligation reference is ``review:<lifecycle_id>``
(the first open review's id; a reopening of a candidate kept unresolved continues that lifecycle and its protection),
so two distinct reviews of one trace and origin - e.g. of different annotation versions - never share a protection
that either can close. Publication is the consequential boundary: :meth:`ReviewLog.put` re-derives the record's
identity, validates its predecessor, lifecycle and evidence, and refuses an adjudicated resolution without the
authoritative annotation history (any pathway, including a deserialized record). Reconciliation re-validates each
durable disposing resolution (adjudication against the history) and closes only the obligation bound to that
resolution's own lifecycle.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from ..contracts.common import RecordProvenance
from ..contracts.research import PolicyRef, UnresolvedReviewRecord
from ..errors import ConfigError
from ..storage.ids import artifact_id


def _rid(trace_id: Optional[str], origin: str, state: str, previous: Optional[str], version: Optional[str],
         reopens: Optional[str] = None, attempt: Optional[str] = None) -> str:
    payload = {"trace": trace_id, "origin": origin, "state": state, "previous": previous, "version": version}
    if reopens is not None:                    # M6.1: a later review of a candidate kept unresolved
        payload["reopens"] = reopens
    if attempt is not None:                    # M6.2: an unresolved generation is identified by its attempt
        payload["attempt"] = attempt
    return artifact_id("unresolved_review", payload)


REVIEW_POLICY = PolicyRef(policy_id="unresolved-candidate-review", policy_version="v1-provisional", provisional=True,
                          params={"evidence": "original conflicting evidence references are required",
                                  "resolution": "reviewer decision + disposition; adjudication creates a NEW version",
                                  "generation": "unresolved completions are never auto-accepted or regenerated"})


CLOSING_RESOLUTIONS = ("adjudicated_version", "excluded")


def review_reference(lifecycle_id: str) -> str:
    """The retention reference of one review lifecycle's unresolved-candidate protection (M6.3, D-284)."""
    if not lifecycle_id:
        raise ConfigError("a review protection is bound to a review lifecycle id")
    return f"review:{lifecycle_id}"


def expected_review_id(r: UnresolvedReviewRecord) -> str:
    """The deterministic identity of a review record from its consequential content (M6.3)."""
    if r.state == "open":
        return _rid(r.trace_id, r.origin, "open", None, r.annotation_version_id, r.reopens_review_id, r.attempt_id)
    return _rid(r.trace_id, r.origin, r.state, r.previous_review_id, r.resolution_version_id, None, r.attempt_id)


def check_review_obligation(ledger, obligation_id: str, storage_record, *, reference: str) -> None:
    """M6.2 (D-277): a review's protection must EXIST, be ACTIVE, be an ``unresolved_candidate`` obligation of the
    trace's own artifact (capture manifest and logical content of its storage record), cover every stored coordinate
    of that artifact and be linked to this review (its reference)."""
    if ledger is None or storage_record is None:
        raise ConfigError(f"{obligation_id}: a named protection is verified against the ledger and the trace's "
                          "storage record (ledger=, storage_record=)")
    e = ledger.index.get("obligation_event", f"{obligation_id}.open")
    if e is None:
        raise ConfigError(f"{obligation_id}: no such obligation; protection is not established")
    if ledger.index.get("obligation_event", f"{obligation_id}.close") is not None:
        raise ConfigError(f"{obligation_id}: already closed; a closed obligation is not a protection")
    o = ledger._event(e)
    if o.purpose != "unresolved_candidate":
        raise ConfigError(f"{obligation_id}: a {o.purpose} obligation is not an unresolved-candidate protection")
    if (o.capture_manifest_id, o.logical_content_sha256) != (storage_record.capture_manifest_id,
                                                            storage_record.logical_content_sha256):
        raise ConfigError(f"{obligation_id}: protects another artifact or logical content than the trace's")
    if o.reference != reference:
        raise ConfigError(f"{obligation_id}: linked to {o.reference!r}, not to this review ({reference!r})")
    scope = {x.layer: x.positions for x in o.scope}
    for L in storage_record.layers:
        cov = scope.get(L.layer)
        if cov is None or L.stored.difference(cov).count:
            raise ConfigError(f"{obligation_id}: does not cover every stored coordinate of layer {L.layer}")


def open_review(trace_id: Optional[str], origin: str, *, provenance: RecordProvenance, evidence_refs: list[str],
                annotation_version_id: Optional[str] = None, retention_obligation_id: Optional[str] = None,
                policy: PolicyRef = REVIEW_POLICY, note: str = "", at: Optional[datetime] = None,
                ledger=None, storage_record=None, reopens: Optional[UnresolvedReviewRecord] = None,
                attempt_id: Optional[str] = None) -> UnresolvedReviewRecord:
    """See the module docstring. A trace with stored activations needs ``ledger`` and ``storage_record`` so that its
    protection is established here; a named obligation is fully verified (:func:`check_review_obligation`). The
    protection is bound to the review's lifecycle (M6.3): a new review starts its own; ``reopens=`` continues the
    lifecycle (and the still-active protection) of a candidate kept unresolved."""
    if reopens is not None and (reopens.trace_id, reopens.state, reopens.resolution) != (
            trace_id, "resolved", "kept_unresolved"):
        raise ConfigError("only a resolved kept_unresolved review of the same trace is reopened")
    if reopens is not None and (reopens.origin, reopens.attempt_id) != (origin, attempt_id):
        raise ConfigError("a reopening continues the same review origin and attempt")
    rid = _rid(trace_id, origin, "open", None, annotation_version_id,
               reopens.review_id if reopens is not None else None, attempt_id)
    if reopens is not None:
        if not reopens.lifecycle_id:
            raise ConfigError(f"{reopens.review_id}: names no review lifecycle; it cannot be continued")
        lifecycle = reopens.lifecycle_id
        if retention_obligation_id is None and reopens.retention_obligation_id is not None:
            retention_obligation_id = reopens.retention_obligation_id   # continue the lifecycle's protection
    else:
        lifecycle = rid
    reference = review_reference(lifecycle)
    if storage_record is not None:
        if ledger is None:
            raise ConfigError("a stored candidate's protection is established in the obligation ledger (ledger=)")
        if storage_record.trace_id != trace_id:
            raise ConfigError("the storage record belongs to another trace")
        if retention_obligation_id is not None:         # a NAMED protection is verified, never re-created
            check_review_obligation(ledger, retention_obligation_id, storage_record, reference=reference)
        else:
            from ..activations.store.retention_plan import obligations_for_pending

            o = obligations_for_pending(ledger, storage_record, reference=reference, purpose="unresolved_candidate")
            if o is not None:
                retention_obligation_id = o.obligation_id
                check_review_obligation(ledger, retention_obligation_id, storage_record, reference=reference)
    elif retention_obligation_id is not None:
        check_review_obligation(ledger, retention_obligation_id, storage_record, reference=reference)
    return UnresolvedReviewRecord(review_id=rid, lifecycle_id=lifecycle,
                                  reopens_review_id=reopens.review_id if reopens is not None else None,
                                  trace_id=trace_id, attempt_id=attempt_id, annotation_version_id=annotation_version_id,
                                  origin=origin, state="open", evidence_refs=list(evidence_refs), policy=policy,
                                  retention_obligation_id=retention_obligation_id, note=note,
                                  at=at or datetime.now(timezone.utc), provenance=provenance)


def resolve_review(review: UnresolvedReviewRecord, resolution: str, *, provenance: RecordProvenance,
                   reviewer: Optional[str] = None, disposition: Optional[str] = None,
                   resolution_version_id: Optional[str] = None, note: str = "",
                   at: Optional[datetime] = None, ledger=None, history=None,
                   resolution_evidence: Optional[list] = None) -> UnresolvedReviewRecord:
    """Build the resolution (or withdrawal) of an open review - it CLOSES NOTHING (M6.2, D-277). An adjudicated
    resolution is verified against the durable history (``history=``; :func:`verify_adjudicated_version`); an
    exclusion records documented evidence. Publish it with :meth:`ReviewLog.resolve` (or ``put`` then
    :func:`reconcile_review_protection`): protection closes only after the resolution is durable."""
    if review.state != "open":
        raise ConfigError(f"{review.review_id} is {review.state}; only an open review is resolved")
    state = "withdrawn" if resolution == "withdrawn" else "resolved"
    res = None if state == "withdrawn" else resolution
    if review.retention_obligation_id is not None and ledger is None:
        raise ConfigError(f"{review.review_id} holds protection {review.retention_obligation_id}: resolve it "
                          "through the obligation ledger (it is never closed silently)")
    if res == "adjudicated_version":
        if history is None:
            raise ConfigError("an adjudicated resolution is verified against the annotation history (history=)")
        from ..annotation.revised import verify_adjudicated_version

        verify_adjudicated_version(history, resolution_version_id, review.trace_id,
                                   reviewed_version_id=review.annotation_version_id)
    elif resolution_version_id is not None:
        raise ConfigError("only an adjudicated resolution names a resolution version")
    if res == "excluded" and not resolution_evidence:
        raise ConfigError("an exclusion is resolved only with documented evidence (resolution_evidence=)")
    return UnresolvedReviewRecord(review_id=_rid(review.trace_id, review.origin, state, review.review_id,
                                                 resolution_version_id, None, review.attempt_id),
                                  trace_id=review.trace_id, attempt_id=review.attempt_id,
                                  annotation_version_id=review.annotation_version_id, lifecycle_id=review.lifecycle_id,
                                  origin=review.origin, state=state, resolution=res,
                                  evidence_refs=list(review.evidence_refs), policy=review.policy, reviewer=reviewer,
                                  disposition=disposition, resolution_evidence=list(resolution_evidence or []),
                                  resolution_version_id=resolution_version_id, previous_review_id=review.review_id,
                                  retention_obligation_id=review.retention_obligation_id, note=note,
                                  at=at or datetime.now(timezone.utc), provenance=provenance)


def _check_lifecycle_obligation(ledger, r: UnresolvedReviewRecord):
    """The obligation a disposing resolution closes must be the unresolved-candidate protection of THIS review's
    lifecycle (M6.3, D-284) - never another review's."""
    oid = r.retention_obligation_id
    e = ledger.index.get("obligation_event", f"{oid}.open")
    if e is None:
        raise ConfigError(f"{r.review_id}: its protection {oid} is not in the ledger")
    o = ledger._event(e)
    if o.purpose != "unresolved_candidate" or o.reference != review_reference(r.lifecycle_id):
        raise ConfigError(f"{r.review_id}: {oid} is not the protection of this review's lifecycle "
                          f"({o.purpose}, {o.reference!r}); another review's protection is never closed")
    return o


def reconcile_review_protection(log: "ReviewLog", ledger, *, history=None, fault=None,
                                lifecycle_id: Optional[str] = None) -> list[str]:
    """Close the protection of every DURABLE disposing resolution (adjudicated version or exclusion) whose obligation
    is still active (M6.2, D-277). Idempotent: run after a crash between publication and closure.

    M6.3 (D-284): each awaiting resolution is RE-VALIDATED first (identity, predecessor, lifecycle; an adjudicated
    resolution against the authoritative annotation history ``history=`` - without it, it fails closed) and the
    obligation must be its own lifecycle's protection. Validation of every awaiting resolution precedes any closure.
    ``lifecycle_id`` limits the reconciliation to one lifecycle."""
    todo = []
    for r in log.all():
        if r.state != "resolved" or r.resolution not in CLOSING_RESOLUTIONS or r.retention_obligation_id is None:
            continue
        if lifecycle_id is not None and r.lifecycle_id != lifecycle_id:
            continue
        if ledger.index.get("obligation_event", f"{r.retention_obligation_id}.close") is not None:
            continue
        log.validate(r, history=history, for_reconciliation=True)
        _check_lifecycle_obligation(ledger, r)
        todo.append(r)
    closed = []
    for r in todo:
        if fault:
            fault("before_close")
        ledger.close(r.retention_obligation_id, reason=f"unresolved review {r.resolution}", evidence=r.review_id)
        closed.append(r.retention_obligation_id)
    return closed


def open_generation_reviews(log: "ReviewLog", report, *, provenance: RecordProvenance, store=None,
                            trace_of: Optional[dict] = None, ledger=None, records: Optional[dict] = None,
                            at: Optional[datetime] = None) -> list:
    """Open a review for every unresolved generation completion of a collection report, from its STRUCTURED identity
    (``report.unresolved_attempts``; M6.2, D-278), citing the immutable attempt evidence and keeping the diagnostic.
    The attempt -> trace mapping is validated against the store (the attempt's own trace file, when readable) and any
    caller-supplied ``trace_of``; a missing, unreadable or conflicting mapping is recorded as AMBIGUOUS (the review
    names the attempt, trace_id None) for owner review. Nothing is accepted, completed, retried or regenerated;
    re-ingesting the same report is idempotent."""
    items = getattr(report, "unresolved_attempts", None)
    if items is None:
        raise ConfigError("the collection report carries no structured unresolved identity (unresolved_attempts)")
    out = []
    for it in sorted(items, key=lambda x: (x["attempt_id"] or "", x["entry"])):
        att = it["attempt_id"]
        if not att:
            raise ConfigError(f"unresolved entry without an attempt identity: {it['entry']!r}")
        found, why = None, []
        if store is not None:
            try:
                t = json.loads(store.trace_path(att).read_text(encoding="utf-8"))
                found = t.get("trace_id") if isinstance(t, dict) else None
                if found is None:
                    why.append("trace file names no trace")
            except FileNotFoundError:
                why.append("no trace file")
            except (OSError, ValueError, UnicodeDecodeError):
                why.append("trace file unreadable")
        supplied = (trace_of or {}).get(att)
        if supplied is not None and found is not None and supplied != found:
            why.append(f"supplied trace {supplied} disagrees with the attempt's trace {found}")
            tid = None
        else:
            tid = found or supplied
        ambiguous = tid is None or it.get("ambiguous") or (store is None and supplied is None)
        if it.get("ambiguous"):
            why.append("attempt not owned by exactly one stored assignment")
        if ambiguous and not why:
            why.append("no attempt -> trace mapping available (no store and none supplied)")
        refs = [f"attempt:{att}"] + ([f"assignment:{it['assignment_id']}"] if it.get("assignment_id") else [])
        note = f"diagnostic: {it['diagnostic']}" + (f"; ambiguous trace mapping: {'; '.join(why)}"
                                                   if ambiguous and why else "")
        rec = (records or {}).get(tid) if tid else None
        r = open_review(None if ambiguous else tid, "generation_unresolved_completion", provenance=provenance,
                        evidence_refs=refs, ledger=ledger if rec is not None else None, storage_record=rec,
                        at=at, attempt_id=att, note=note)
        existing = log.get(r.review_id)
        if existing is not None:
            out.append(existing)                     # idempotent re-ingestion (first record kept verbatim)
            continue
        log.put(r)
        out.append(r)
    return out


class ReviewLog:
    """Append-only review records under ``root`` (exclusive create; nothing rewritten)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def get(self, review_id: str) -> Optional[UnresolvedReviewRecord]:
        p = self.root / f"{review_id}.json"
        return UnresolvedReviewRecord.from_dict(json.loads(p.read_text("utf-8"))) if p.exists() else None

    def validate(self, r: UnresolvedReviewRecord, *, history=None, ledger=None,
                 for_reconciliation: bool = False) -> None:
        """The consequential checks of a record at the durable publication boundary (M6.3, D-284): predecessor and
        evidence consistency, re-derived identity, lifecycle, conflicting terminal records, adjudication against the
        authoritative history (REQUIRED for an adjudicated resolution) and, with ``ledger``, the protection link."""
        if r.previous_review_id is not None:
            pr = self.get(r.previous_review_id)
            if pr is None:
                raise ConfigError(f"{r.review_id}: its open review {r.previous_review_id} is not in the log")
            if (pr.trace_id, pr.attempt_id, pr.origin, pr.evidence_refs, pr.retention_obligation_id) != (
                    r.trace_id, r.attempt_id, r.origin, r.evidence_refs, r.retention_obligation_id):
                raise ConfigError(f"{r.review_id}: the resolution rewrites the original review evidence")
            if pr.state != "open":
                raise ConfigError(f"{r.review_id}: follows a {pr.state} record, not an open review")
            rivals = [x for x in self.all() if x.previous_review_id == r.previous_review_id
                      and x.review_id != r.review_id]
            if rivals:
                raise ConfigError(f"{r.review_id}: {r.previous_review_id} already has terminal record "
                                  f"{rivals[0].review_id} ({rivals[0].state}/{rivals[0].resolution}); conflicting "
                                  "resolutions are refused")
            if pr.annotation_version_id != r.annotation_version_id or pr.lifecycle_id != r.lifecycle_id:
                raise ConfigError(f"{r.review_id}: the resolution names another annotation version or review "
                                  "lifecycle than its open review")
        if r.review_id != expected_review_id(r):
            raise ConfigError(f"{r.review_id}: not the identity derived from the record's content "
                              f"({expected_review_id(r)}); a forged or altered record is refused")
        if not r.lifecycle_id:
            raise ConfigError(f"{r.review_id}: names no review lifecycle (its protection binding)")
        if r.state == "open" and r.reopens_review_id is not None:
            kept = self.get(r.reopens_review_id)
            if kept is None or (kept.state, kept.resolution) != ("resolved", "kept_unresolved"):
                raise ConfigError(f"{r.review_id}: reopens {r.reopens_review_id}, which is not a durable "
                                  "kept_unresolved resolution in the log")
            if (kept.trace_id, kept.origin, kept.attempt_id, kept.lifecycle_id) != (
                    r.trace_id, r.origin, r.attempt_id, r.lifecycle_id):
                raise ConfigError(f"{r.review_id}: a reopening continues the kept review's trace, origin and "
                                  "lifecycle")
            if kept.retention_obligation_id is not None and r.retention_obligation_id != kept.retention_obligation_id:
                raise ConfigError(f"{r.review_id}: a reopening keeps the lifecycle's protection "
                                  f"{kept.retention_obligation_id}")
            other = [x for x in self.all() if x.reopens_review_id == r.reopens_review_id and x.review_id != r.review_id]
            if other:
                raise ConfigError(f"{r.review_id}: {r.reopens_review_id} is already reopened by {other[0].review_id}")
        elif r.state == "open" and r.lifecycle_id != r.review_id:
            raise ConfigError(f"{r.review_id}: a first open review starts its own lifecycle")
        if r.resolution == "adjudicated_version":
            if history is None:
                raise ConfigError(f"{r.review_id}: an adjudicated resolution is published and reconciled only "
                                  "against the authoritative annotation history (history=); refused")
            from ..annotation.revised import verify_adjudicated_version

            verify_adjudicated_version(history, r.resolution_version_id, r.trace_id,
                                       reviewed_version_id=r.annotation_version_id)
        if ledger is not None and r.retention_obligation_id is not None:
            e = ledger.index.get("obligation_event", f"{r.retention_obligation_id}.open")
            if e is None:
                raise ConfigError(f"{r.review_id}: its protection {r.retention_obligation_id} is not in the ledger")
            o = ledger._event(e)
            if o.purpose != "unresolved_candidate" or o.reference != review_reference(r.lifecycle_id):
                raise ConfigError(f"{r.review_id}: {r.retention_obligation_id} is not this review lifecycle's "
                                  "protection")
            if r.state == "open" and not for_reconciliation and \
                    ledger.index.get("obligation_event", f"{r.retention_obligation_id}.close") is not None:
                raise ConfigError(f"{r.review_id}: its protection is closed; a closed obligation never protects an "
                                  "open review")

    def put(self, r: UnresolvedReviewRecord, *, history=None, ledger=None) -> None:
        """Publish one record after :meth:`validate` (M6.3: every pathway, including a deserialized record)."""
        from ..generation.natural import create_exclusive

        self.validate(r, history=history, ledger=ledger)
        p = self.root / f"{r.review_id}.json"
        if p.exists():
            if self.get(r.review_id) != r:
                raise ConfigError(f"{r.review_id} exists with different content")
            return
        create_exclusive(p, r.to_dict())

    def resolve(self, r: UnresolvedReviewRecord, *, ledger=None, history=None, fault=None) -> list[str]:
        """Publish a resolution DURABLY, then close its protection (M6.2 order). Every interruption leaves an open
        review with protection, a durable resolution with protection awaiting reconciliation, or a durable
        resolution with protection closed."""
        if r.retention_obligation_id is not None and ledger is None:
            raise ConfigError(f"{r.review_id} names protection {r.retention_obligation_id}: resolve it through the "
                              "obligation ledger (ledger=)")
        self.put(r, history=history, ledger=ledger)
        if fault:
            fault("after_resolution")
        return reconcile_review_protection(self, ledger, history=history, fault=fault,
                                           lifecycle_id=r.lifecycle_id) if ledger is not None else []

    def all(self) -> list[UnresolvedReviewRecord]:
        return sorted((UnresolvedReviewRecord.from_dict(json.loads(p.read_text("utf-8")))
                       for p in self.root.glob("urev_*.json")),
                      key=lambda r: (r.trace_id or "", r.attempt_id or "", r.at, r.review_id))

    def open_reviews(self) -> list[UnresolvedReviewRecord]:
        rs = self.all()
        closed = {r.previous_review_id for r in rs if r.previous_review_id}
        return [r for r in rs if r.state == "open" and r.review_id not in closed]

    def awaiting_reconciliation(self, ledger) -> list[UnresolvedReviewRecord]:
        """Durable disposing resolutions whose protection is still active (closed by the next reconciliation)."""
        return [r for r in self.all() if r.state == "resolved" and r.resolution in CLOSING_RESOLUTIONS
                and r.retention_obligation_id
                and ledger.index.get("obligation_event", f"{r.retention_obligation_id}.close") is None]


def review_origin_for(version=None, eligibility=None, selection_gap=None) -> Optional[str]:
    """The unresolved origin implied by an outcome, or None (nothing to review)."""
    if selection_gap is not None and selection_gap.reason == "conflicting_versions":
        return "conflicting_versions"
    if version is not None and version.escalation_state in ("unresolved", "escalated"):
        return "judge_" + version.escalation_state
    if eligibility is not None:
        if eligibility.scope == "semantic_only":
            return "alignment_unverified"
        if any(c.unresolved.count for c in eligibility.cells):
            return "label_unresolved"
    return None
