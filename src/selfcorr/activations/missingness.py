"""Capture missingness and failure evidence over one authoritative protocol history (M4; D-214).

Read-only: one row per attempt (failed, completed, unresolved, accepted), so attempted populations are never
silently reduced to the successful ones. Each row joins evidence already recorded by the collection store -
assignment (canonical question, leakage group, research role), attempt lifecycle and failure, completion record,
trace accounting and views, capture manifest coverage and failure evidence - without re-deriving or inferring
anything. Unknown values stay ``None`` (never zero); a missing capture is never a negative self-correction label.
Shared batch measurements are referenced by batch id, never divided per question (D-205).

M4.1 C5: per-layer detail is read back from the durable records, never from the in-process capture object:
``captured_by_layer``, ``missing_by_layer`` (known missing expected positions, with the failure that explains them),
``quarantined_by_layer``, ``processed_positions`` (forwards that completed) and ``unresolved_positions`` (forwards
attempted but not completed; never assumed processed). For interrupted attempts these come from the attempt
record's ``capture_evidence``; for completed generations from the capture manifest. Positions are ``PositionSet``.

Statistical analysis, weighting, failure thresholds and adaptive policies are later milestones and pilot work.
"""

from __future__ import annotations

from typing import Any, Optional


def capture_missingness_evidence(store) -> list[dict[str, Any]]:
    from ..generation.natural import StoreIntegrityError

    rows = []
    for a in store.assignments():
        marker = store.read_marker(a.protocol_id, a.canonical_question_id)
        for att in store.history(a):
            e = att.execution.extra
            row: dict[str, Any] = {
                "canonical_question_id": a.canonical_question_id, "leakage_group_id": a.leakage_group_id,
                "research_role": a.research_role, "covered_roles": list(a.covered_roles),
                "assignment_id": a.assignment_id, "attempt_id": att.attempt_id,
                "attempt_number": att.attempt_number, "status": att.status,
                "accepted": bool(marker and marker["attempt_id"] == att.attempt_id),
                "failure_reason": att.failure.reason_code if att.failure else None,
                "failure_origin": e.get("failure_origin"), "run_id": e.get("run_id"), "batch_id": e.get("batch_id"),
                "session_id": e.get("session_id"), "batch_size": att.execution.batch_size,
                "batch_row": att.execution.batch_row, "capture_plan_sha256": att.capture_plan_sha256,
                "emitted_generated_tokens": att.emitted_generated_tokens,
                "processed_generated_tokens": att.processed_generated_tokens, "termination": att.termination,
                "observation": e.get("observation"), "capture_status": None, "expected_coordinates": None,
                "captured_coordinates": None, "missing_layers": None, "failure_classifications": None,
                "failure_stages": None, "right_censored_views": None, "partial_generation": e.get("partial_generation"),
                "capture_evidence": e.get("capture_evidence"), "captured_by_layer": None,
                "missing_by_layer": None, "quarantined_by_layer": None, "processed_positions": None,
                "unresolved_positions": None}
            if e.get("capture_evidence"):
                _evidence_fields(row, e["capture_evidence"])
            try:
                comp = store.read_completion(att.attempt_id)
            except StoreIntegrityError:
                comp = None
                row["completion"] = "unreadable"
            if comp is not None:
                rec = comp[0]
                row.update(observation=rec["observation"], session_id=rec["session_id"],
                           batch_id=rec["batch_id"], emitted_generated_tokens=rec["emitted_generated_tokens"],
                           processed_generated_tokens=rec["processed_generated_tokens"],
                           termination=rec["termination"], completion_version=rec["version"])
                cid = rec.get("capture_manifest_id")
                if cid:
                    pair = store.read_capture_manifest(cid)
                    if pair is not None:
                        _manifest_fields(row, pair[0])
                try:
                    trace, _ = store.read_trace(att.attempt_id)
                    row["right_censored_views"] = [v.view_id for v in trace.views if v.right_censored]
                    row["activation_capture"] = trace.activation_capture
                except (OSError, ValueError):
                    row["activation_capture"] = None
            rows.append(row)
    return rows


def _ps(data):
    from ..contracts.positions import PositionSet

    return PositionSet.model_validate(data)


def _evidence_fields(row: dict, ev: dict) -> None:
    """Detailed coverage of an interrupted attempt from its durable failure evidence (M4.1 C5)."""
    row.update(captured_by_layer={int(L): _ps(v) for L, v in ev.get("captured_by_layer", {}).items()},
               processed_positions=_ps(ev["processed_positions"]) if "processed_positions" in ev else None,
               unresolved_positions=_ps(ev["unresolved_positions"]) if "unresolved_positions" in ev else None)
    missing: dict = {}
    quarantined: dict = {}
    for f in ev.get("failures", []):
        tag = {"failure_index": f["index"], "reason": f["reason"], "classification": f["classification"],
               "stage": f["stage"], "forward_index": f["forward_index"]}
        for L, v in f.get("missing_by_layer", {}).items():
            missing.setdefault(int(L), []).append({**tag, "positions": _ps(v)})
        for L, v in f.get("quarantined_by_layer", {}).items():
            quarantined.setdefault(int(L), []).append({**tag, "positions": _ps(v)})
    row.update(missing_by_layer=missing, quarantined_by_layer=quarantined)


def _manifest_fields(row: dict, m) -> None:
    from ..contracts.capture import captured_coordinate_count, expected_coordinate_count
    from ..contracts.positions import PositionSet

    fails = m.observation_failures
    missing: dict = {}
    quarantined: dict = {}
    for c in m.layers:
        for cf in c.failures:
            i = cf.observation_failure
            missing.setdefault(c.layer, []).append(
                {"failure_index": i, "reason": cf.reason, "positions": cf.positions,
                 "classification": fails[i].classification if i is not None else None,
                 "stage": fails[i].stage if i is not None else None,
                 "forward_index": fails[i].forward_index if i is not None else None})
    for i, f in enumerate(fails):
        for x in f.quarantined:
            quarantined.setdefault(x.layer, []).append({"failure_index": i, "reason": f.reason,
                                                        "classification": f.classification, "stage": f.stage,
                                                        "forward_index": f.forward_index, "positions": x.positions})
    row.update(captured_by_layer={c.layer: c.captured for c in m.layers}, missing_by_layer=missing,
               quarantined_by_layer=quarantined,
               processed_positions=PositionSet.span(0, m.prompt_token_count + m.processed_generated_tokens),
               unresolved_positions=PositionSet.empty())

    row.update(capture_status=m.capture_status, expected_coordinates=expected_coordinate_count(m),
               captured_coordinates=captured_coordinate_count(m),
               missing_layers=sorted(c.layer for c in m.layers if c.failures),
               failure_classifications=sorted({f.classification for f in m.observation_failures}),
               failure_stages=sorted({f.stage for f in m.observation_failures}),
               capture_manifest_id=m.capture_manifest_id, captured_dtype=m.captured_dtype)


def summarize(rows: list[dict]) -> dict[str, Optional[int]]:
    """Counts over the ATTEMPTED population (denominators include failures)."""
    return {"attempts": len(rows), "accepted": sum(r["accepted"] for r in rows),
            "failed_technical": sum(r["status"] == "failed_technical" for r in rows),
            "capture_failure_attempts": sum(r["failure_reason"] == "capture_failure" for r in rows),
            "accepted_capture_complete": sum(r["accepted"] and r["capture_status"] == "complete" for r in rows),
            "accepted_capture_incomplete_or_failed": sum(r["accepted"] and r["capture_status"] in
                                                         ("incomplete", "failed") for r in rows),
            "completed_not_accepted": sum(r["status"] == "completed" and not r["accepted"] for r in rows)}
