"""Append-only store for independent human submissions and adjudications, with reveal rules (D-115, D-116).

* A submission is accepted only for an assignment in the plan, by its own participant, once. Nothing is ever
  overwritten; a stored submission whose content hash no longer matches is a corruption error.
* :meth:`HumanAnnotationStore.view_for` releases other participants' answers for an item only after the requesting
  participant has submitted *and* every participant assigned to that item has submitted. Until then it raises
  :class:`IndependenceError`.
* Adjudications reference the originals by id and hash; they are stored separately and never replace them.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

from ...contracts.human_validation import AdjudicationRecord, AssignmentPlan, HumanAnnotationSubmission
from ...errors import IndependenceError, SchemaError
from ...storage.ids import content_digest


def _read(path: Path, cls) -> Iterator:
    if not path.exists():
        return
    raw = path.read_text(encoding="utf-8")
    if raw and not raw.endswith("\n"):
        raise SchemaError(f"{path} ends with a torn line; repair it before use")
    for n, line in enumerate(raw.splitlines(), 1):
        try:
            yield cls.from_json(line)
        except SchemaError as exc:
            raise SchemaError(f"{path}:{n}: {exc}") from exc


def _append(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(text + "\n")
        fh.flush()
        os.fsync(fh.fileno())


class HumanAnnotationStore:
    def __init__(self, root: Path, plan: AssignmentPlan):
        self.root, self.plan = Path(root), plan
        self.submissions_path = self.root / "submissions.jsonl"
        self.adjudications_path = self.root / "adjudications.jsonl"
        self._by_assignment = {a.assignment_id: a for a in plan.assignments}

    # ------------------------------------------------------------------ submissions
    def submissions(self) -> list[HumanAnnotationSubmission]:
        out = []
        for s in _read(self.submissions_path, HumanAnnotationSubmission):
            if content_digest(s.annotation.to_dict()) != s.annotation_sha256:  # pragma: no cover - contract checks too
                raise SchemaError(f"submission {s.submission_id} was altered")
            out.append(s)
        return out

    def submit(self, sub: HumanAnnotationSubmission) -> None:
        a = self._by_assignment.get(sub.assignment_id)
        if a is None or sub.plan_id != self.plan.plan_id:
            raise SchemaError(f"submission {sub.submission_id} is not for an assignment of plan {self.plan.plan_id}")
        if a.participant_id != sub.participant_id or a.item_id != sub.annotation.subject_id or a.purpose != sub.purpose:
            raise IndependenceError("a submission must come from the assigned participant for the assigned item")
        if any(s.assignment_id == sub.assignment_id for s in self.submissions()):
            raise SchemaError(f"assignment {sub.assignment_id} already has a submission; originals are never replaced")
        _append(self.submissions_path, sub.to_json())

    def assigned(self, item_id: str) -> set[str]:
        return {a.participant_id for a in self.plan.assignments if a.item_id == item_id}

    def for_item(self, item_id: str) -> list[HumanAnnotationSubmission]:
        return [s for s in self.submissions() if s.annotation.subject_id == item_id]

    def complete(self, item_id: str) -> bool:
        return {s.participant_id for s in self.for_item(item_id)} >= self.assigned(item_id)

    def view_for(self, participant_id: str, item_id: str) -> list[HumanAnnotationSubmission]:
        """Other participants' submissions for ``item_id``, released only after independent completion."""
        if participant_id not in self.assigned(item_id):
            raise IndependenceError(f"{participant_id} is not assigned to {item_id}")
        subs = self.for_item(item_id)
        if participant_id not in {s.participant_id for s in subs}:
            raise IndependenceError(f"{participant_id} has not submitted {item_id}; other answers stay hidden")
        if not self.complete(item_id):
            raise IndependenceError(f"{item_id}: other assigned participants have not all submitted yet")
        return [s for s in subs if s.participant_id != participant_id]

    def for_adjudication(self, item_id: str) -> list[HumanAnnotationSubmission]:
        if not self.complete(item_id):
            raise IndependenceError(f"{item_id}: adjudication waits for every independent submission")
        return self.for_item(item_id)

    # ------------------------------------------------------------------ adjudications
    def adjudications(self) -> list[AdjudicationRecord]:
        return list(_read(self.adjudications_path, AdjudicationRecord))

    def record_adjudication(self, adj: AdjudicationRecord) -> None:
        subs = {s.submission_id: s for s in self.for_adjudication(adj.subject_id)}
        for ref in adj.submissions:
            s = subs.get(ref.submission_id)
            if s is None or s.annotation_sha256 != ref.annotation_sha256 or s.participant_id != ref.participant_id:
                raise SchemaError(f"adjudication {adj.adjudication_id} references an unknown or altered submission")
        if any(a.adjudication_id == adj.adjudication_id for a in self.adjudications()):
            raise SchemaError(f"adjudication {adj.adjudication_id} already recorded")
        _append(self.adjudications_path, adj.to_json())
