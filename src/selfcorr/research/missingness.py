"""Missingness accounting across the lifecycle (M6-D4, M6-D12; D-249, D-257, D-263).

One report per protocol and annotation selection: for each research role, how many assignments reached each stage
(generation accepted / failed, activation complete / partial / absent, annotation annotated / pending / abstained /
failed / deferred, alignment unverified, selection conflict, primary / auxiliary / not eligible) plus the
quota-class distribution among eligible traces. Counts come with a digest of the trace ids (auditable without
listing them). Pending annotation and activation unavailability are distinct missingness kinds, never negatives.

M6.1 (D-271): see :class:`MissingnessCounter` - distinct outcomes and units, no duplicate inflation, evidence
digests, per-task position states and per-layer unavailability. Descriptive counts only (no statistical model).

M6.2 (D-283): the duplicate check binds the canonical question and leakage group too (a repeat of an assignment
under another question or group is a conflict, never silently ignored); an accepted generation without a trace is
refused (it is not a failure); question and leakage-group cells carry the same evidence as their assignment, and a
cell without evidence references says so explicitly (``evidence_status="unavailable"``).
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Iterable, Optional

from ..contracts.common import RecordProvenance
from ..contracts.research import MissingnessCell, MissingnessReport
from ..storage.ids import artifact_id


MCAR_NOTE = ("observed counts only: no claim that missing observations are missing completely at random; "
             "unannotated cases are not no-event cases; statistical correction is deferred to pilot evidence")


GENERATION_OUTCOMES = ("accepted", "planned", "unresolved", "failed", "deferred")
ANNOTATION_OUTCOMES = ("annotated", "pending", "abstained", "failed", "deferred", "uncertain")
CAPTURE_STAGES = {"complete": "capture_complete", "incomplete": "capture_incomplete", "failed": "capture_failed",
                  "interrupted": "capture_interrupted"}


class MissingnessCounter:
    """M6.1 (D-271): every outcome keeps its own stage and unit; one observation per assignment (an identical repeat
    is ignored, a conflicting repeat refused - nothing is double counted); positions are counted per task/horizon and
    unavailability per layer; each cell carries the digest of its ids and of its evidence references."""

    def __init__(self):
        self._cells: dict = {}          # key -> set of unit ids
        self._evidence: dict = {}       # key -> set of evidence refs
        self._quota: dict = {}
        self._seen: dict = {}           # assignment id -> observation digest

    def add(self, stage: str, role: str, unit_id: str, *, unit: str = "traces", task=None, horizon=None,
            layer=None, evidence: Iterable[str] = ()) -> None:
        key = (stage, role, unit, task, horizon, layer)
        self._cells.setdefault(key, set()).add(unit_id)
        self._evidence.setdefault(key, set()).update(evidence)

    def add_quota(self, role: str, quota_class: Optional[str]) -> None:
        d = self._quota.setdefault(role, {})
        k = quota_class or "unknown"
        d[k] = d.get(k, 0) + 1

    def observe(self, *, role: str, assignment_id: str, trace_id: Optional[str], generation: str,
                storage_status: Optional[str], annotation: Optional[str], eligibility=None,
                selection_gap: Optional[str] = None, capture_status: Optional[str] = None,
                canonical_question_id: Optional[str] = None, leakage_group_id: Optional[str] = None,
                evidence: Iterable[str] = (), sampled_out_by: Optional[str] = None) -> None:
        """``generation``: accepted|planned|unresolved|failed|deferred; ``storage_status``: complete|partial|failed|
        None (absent); ``capture_status``: the capture evidence's status (independent of storage); ``annotation``:
        annotated|pending|abstained|failed|deferred|uncertain or None (not requested)."""
        from ..storage.ids import content_digest

        if generation not in GENERATION_OUTCOMES:
            raise ValueError(f"unknown generation outcome {generation!r}; known {list(GENERATION_OUTCOMES)}")
        if annotation is not None and annotation not in ANNOTATION_OUTCOMES:
            raise ValueError(f"unknown annotation outcome {annotation!r}")
        ev = sorted(set(evidence))
        if generation == "accepted" and trace_id is None:
            raise ValueError(f"{assignment_id}: an accepted generation names its trace (an accepted generation "
                             "without a trace is inconsistent evidence, not a generation failure)")
        sig = content_digest({"role": role, "trace": trace_id, "g": generation, "s": storage_status,
                              "c": capture_status, "a": annotation, "gap": selection_gap, "ev": ev,
                              "e": getattr(eligibility, "eligibility_id", None), "out": sampled_out_by,
                              "q": canonical_question_id, "lg": leakage_group_id})
        old = self._seen.get(assignment_id)
        if old is not None:
            if old != sig:
                raise ValueError(f"{assignment_id}: conflicting missingness observations (one outcome per "
                                 "assignment; re-observe only identical evidence)")
            return
        self._seen[assignment_id] = sig
        self.add("assigned", role, assignment_id, unit="assignments", evidence=ev)
        if canonical_question_id:
            self.add("assigned", role, canonical_question_id, unit="questions", evidence=ev)
        if leakage_group_id:
            self.add("assigned", role, leakage_group_id, unit="leakage_groups", evidence=ev)
        if generation != "accepted":
            self.add(f"generation_{generation}", role, assignment_id, unit="assignments", evidence=ev)
            return
        self.add("generation_accepted", role, trace_id, evidence=ev)
        if canonical_question_id:
            self.add("generation_accepted", role, canonical_question_id, unit="questions", evidence=ev)
        if leakage_group_id:
            self.add("generation_accepted", role, leakage_group_id, unit="leakage_groups", evidence=ev)
        if capture_status is not None:
            self.add(CAPTURE_STAGES.get(capture_status, "capture_unknown"), role, trace_id, evidence=ev)
        self.add({"complete": "activation_complete", None: "activation_absent", "failed": "storage_failed"}.get(
            storage_status, "activation_partial"), role, trace_id, evidence=ev)
        if selection_gap == "conflicting_versions":
            self.add("selection_conflict", role, trace_id)
        elif selection_gap == "basis_unverified":
            self.add("selection_basis_unverified", role, trace_id)
        if annotation is not None:                      # None: not yet requested (no annotation stage reached)
            self.add(f"annotation_{annotation}", role, trace_id, evidence=ev)
        if eligibility is not None:
            eid = [eligibility.eligibility_id] if getattr(eligibility, "eligibility_id", None) else []
            if eligibility.scope == "semantic_only":
                self.add("alignment_unverified", role, trace_id, evidence=eid)
            stage = {"primary": "eligible_primary", "auxiliary_partial": "eligible_auxiliary",
                     "not_eligible": "excluded_scientific"}.get(eligibility.scope)
            if stage is None and eligibility.scope not in ("pending_annotation",):
                stage = "not_eligible"
            if stage:
                self.add(stage, role, trace_id, evidence=eid)
            if eligibility.scope in ("primary", "auxiliary_partial"):
                self.add_quota(role, eligibility.quota_class)
            for c in getattr(eligibility, "cells", []):
                for st in ("censored", "uncertain", "unresolved", "ineligible", "activation_unavailable"):
                    for p in getattr(c, st).iter_positions():
                        self.add(f"positions_{st}", role, f"{trace_id}:{p}", unit="positions", task=c.task,
                                 horizon=c.horizon_tokens, evidence=eid)
        if sampled_out_by:
            self.add("excluded_sampling", role, trace_id, evidence=[sampled_out_by])

    def observe_unavailable_layers(self, *, role: str, trace_id: str, record, prompt_token_count: int,
                                   processed: int) -> None:
        """Per-layer activation unavailability of one trace from its storage record (positions not stored)."""
        from ..contracts.positions import PositionSet

        want = PositionSet.span(prompt_token_count, prompt_token_count + processed) if processed else \
            PositionSet.empty()
        for x in record.layers:
            for p in want.difference(x.stored).iter_positions():
                self.add("activation_unavailable_layer", role, f"{trace_id}:{p}", unit="positions", layer=x.layer,
                         evidence=[record.storage_record_id])

    def report(self, *, protocol_id: str, provenance: RecordProvenance, annotation_selection_id: Optional[str] = None,
               notes: Iterable[str] = (), created_at: Optional[datetime] = None) -> MissingnessReport:
        cells = []
        for key in sorted(self._cells, key=lambda k: tuple("" if v is None else str(v) for v in k)):
            stage, role, unit, task, horizon, layer = key
            ids = self._cells[key]
            h = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
            ev = self._evidence.get(key) or set()
            eh = hashlib.sha256("\n".join(sorted(ev)).encode()).hexdigest() if ev else None
            cells.append(MissingnessCell(stage=stage, research_role=role, count=len(ids), trace_ids_sha256=h,
                                         unit=unit, task=task, horizon_tokens=horizon, layer=layer,
                                         evidence_sha256=eh, evidence_status="recorded" if eh else "unavailable"))
        rid = artifact_id("missingness_report", {"protocol": protocol_id, "selection": annotation_selection_id,
                                                 "cells": [c.model_dump(mode="json") for c in cells]})
        return MissingnessReport(report_id=rid, protocol_id=protocol_id, annotation_selection_id=annotation_selection_id,
                                 cells=cells, by_quota_class={k: dict(sorted(v.items()))
                                                              for k, v in sorted(self._quota.items())},
                                 notes=list(notes) + [MCAR_NOTE], created_at=created_at or datetime.now(timezone.utc),
                                 provenance=provenance)
