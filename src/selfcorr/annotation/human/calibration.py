"""Calibration rounds: agreement on shared items, disagreement tracking across rounds, feedback (D-122).

Uses the original independent submissions only (never adjudicated labels) and the deterministic event matching.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from itertools import combinations
from typing import Optional, Sequence

from ...contracts.calibration import CalibrationRound
from ...contracts.common import RecordProvenance
from ...contracts.human_validation import HumanAnnotationSubmission
from ...storage.ids import content_digest
from ..evaluation.agreement import cohen_kappa, krippendorff_alpha_nominal, raw_agreement, structured_agreement
from .adjudication import find_disagreements


def _presence(ann, kind: str) -> str:
    return "yes" if any(e.kind == kind for e in ann.events) else "no"


def round_agreement(submissions: Sequence[HumanAnnotationSubmission]) -> tuple[dict, Counter]:
    by_item: dict[str, list[HumanAnnotationSubmission]] = {}
    for s in submissions:
        by_item.setdefault(s.annotation.subject_id, []).append(s)
    pair_stats, cats = [], Counter()
    kinds = ("original_error", "propagated_error", "explicit_recognition", "implicit_recognition",
             "correction_attempt", "successful_direct_repair", "successful_alternative_recovery", "failed_recovery")
    presence_units: dict[str, list[list[str]]] = {k: [] for k in kinds}
    status_a, status_b = [], []
    for item, subs in sorted(by_item.items()):
        subs = sorted(subs, key=lambda s: s.participant_id)
        if len(subs) < 2:
            continue
        for d in find_disagreements(subs):
            cats[d["category"]] += 1
        for a, b in combinations(subs, 2):
            status_a.append(a.annotation.status)
            status_b.append(b.annotation.status)
            if a.annotation.status == b.annotation.status == "annotated":
                pair_stats.append(structured_agreement(a.annotation, b.annotation))
        for k in kinds:
            presence_units[k].append([_presence(s.annotation, k) for s in subs if s.annotation.status == "annotated"])

    def mean(key):
        vals = [p[key] for p in pair_stats if p[key] is not None]
        return None if not vals else sum(vals) / len(vals)

    agreement = {
        "items": len([i for i, s in by_item.items() if len(s) >= 2]), "annotator_pairs": len(status_a),
        "status_raw_agreement": raw_agreement(status_a, status_b), "status_cohen_kappa": cohen_kappa(status_a, status_b),
        "mean_event_f1": mean("event_f1"), "mean_evidence_iou": mean("mean_evidence_iou"),
        "mean_relation_f1": mean("relation_f1"),
        "presence_alpha": {k: krippendorff_alpha_nominal(v) for k, v in presence_units.items()},
    }
    return agreement, cats


def build_round(*, round_index: int, rubric_version: str, rubric_sha256: str, plan_id: str, item_ids: Sequence[str],
                submissions: Sequence[HumanAnnotationSubmission], feedback: Sequence[dict] = (),
                proposals: Sequence[dict] = (), closed_at: Optional[datetime] = None,
                provenance: RecordProvenance) -> CalibrationRound:
    wrong = [s.submission_id for s in submissions if s.annotation.rubric_version != rubric_version]
    if wrong:
        raise ValueError(f"submissions made under another rubric version: {wrong[:3]}")
    agreement, cats = round_agreement(submissions) if submissions else ({}, Counter())
    return CalibrationRound.model_validate({
        "round_id": "cal_" + content_digest({"plan": plan_id, "index": round_index, "rubric": rubric_version})[:24],
        "round_index": round_index, "rubric_version": rubric_version, "rubric_sha256": rubric_sha256,
        "plan_id": plan_id, "item_ids": list(item_ids), "submission_ids": [s.submission_id for s in submissions],
        "agreement": agreement, "disagreement_counts": dict(cats), "feedback": list(feedback),
        "rubric_change_proposals": list(proposals), "status": "closed" if closed_at else "open",
        "closed_at": closed_at.isoformat() if closed_at else None, "provenance": provenance.model_dump(mode="json")})


def disagreement_trend(rounds: Sequence[CalibrationRound]) -> dict[str, list[int]]:
    """Category -> counts per round (in round order), to see whether rubric changes reduce disagreement."""
    ordered = sorted(rounds, key=lambda r: r.round_index)
    cats = sorted({c for r in ordered for c in r.disagreement_counts})
    return {c: [r.disagreement_counts.get(c, 0) for r in ordered] for c in cats}
