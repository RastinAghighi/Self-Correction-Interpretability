"""PRM800K adapter (``prm800k-adapter-v1``, mapping ``prm800k-map-v1``).

Format audited at openai/prm800k ``7ecc7947`` (README data description): one JSON line per labelled solution with
``labeler``, ``timestamp``, ``generation``, ``is_quality_control_question``, ``is_initial_screening_question``,
``question`` (``problem``, ``ground_truth_solution``, ``ground_truth_answer``, phase 2 also ``pre_generated_steps``,
``pre_generated_answer``, ``pre_generated_verifier_score``) and ``label`` (``steps``, ``total_time``,
``finish_reason``). Each labelled step holds rated ``completions`` (``text``, ``rating`` in {-1, 0, +1} or null,
``flagged``), an optional ``human_completion`` and ``chosen_completion``.

Reasoning path:

* phase 2: the model's ``pre_generated_steps``; label step *i* annotates segment *i*. Steps after the last labelled
  step are recorded as ``unannotated`` (phase 2 stops labelling at the first error), never as correct or incorrect.
* phase 1: the chosen completion of each step (or the labeller-written ``human_completion``, kept with
  ``author: human``); a step without either ends the path.
* non-chosen completions are kept as ``alternatives`` with their ratings (``alternative_completion`` labels).

Mapping limitations (never resolved by inference): a -1 rating marks an incorrect step but does not distinguish an
original from a propagated error and says nothing about later recovery; 0 (neutral) has no counterpart in our
taxonomy; labellers saw the reference solution; nothing after the first error is assumed incorrect.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Optional

from ...contracts.external_annotation import ExternalAnnotationRecord
from .common import (
    AdapterContext,
    ExternalFormatError,
    SourceFile,
    UnrepresentableRecord,
    build_record,
    join_segments,
    read_jsonl,
    require_keys,
)

MAPPING_ID, MAPPING_VERSION = "prm800k-map", "prm800k-map-v1"
SEPARATOR = "\n"
NO_ORIGIN = "an incorrect-step rating does not distinguish an original error from a propagated one"
NO_RECOVERY = "the rating carries no information about later recognition or recovery"
SAW_REFERENCE = "labellers saw the reference solution and answer"
SPLITS = ("phase1_train", "phase1_test", "phase2_train", "phase2_test")


def _m(label_id: str, status: str, target: Optional[str] = None, *limits: str) -> dict:
    return {"source_label_id": label_id, "mapping_id": MAPPING_ID, "mapping_version": MAPPING_VERSION,
            "status": status, "target": target, "limitations": list(limits)}


def _completion_text(c: Any, where: str) -> str:
    if not isinstance(c, dict) or "text" not in c or "rating" not in c:
        raise ExternalFormatError(f"{where}: completion without text/rating")
    return c["text"]


def convert_row(row: dict, *, ctx: AdapterContext, sf: SourceFile, locator: str) -> ExternalAnnotationRecord:
    where = f"prm800k {sf.split} {locator}"
    require_keys(row, {"labeler", "timestamp", "question", "label"}, where)
    q, lab = row["question"], row["label"]
    require_keys(q, {"problem"}, where + " question")
    require_keys(lab, {"steps", "finish_reason"}, where + " label")
    phase = sf.split.split("_")[0]
    annotator = row["labeler"]
    pre = q.get("pre_generated_steps")
    labels: list[dict] = []
    mapping: list[dict] = []
    alternatives: list[dict] = []
    parts: list[tuple[str, str, str]] = []
    limitations = [NO_ORIGIN, NO_RECOVERY, SAW_REFERENCE]

    if pre is not None:
        if not isinstance(pre, list) or not all(isinstance(s, str) for s in pre):
            raise ExternalFormatError(f"{where}: pre_generated_steps must be a list of strings")
        parts = [(f"step_{i}", s, "model") for i, s in enumerate(pre)]
    path_index: dict[int, Optional[int]] = {}   # label step -> chosen completion index on the path (None = human)
    for i, step in enumerate(lab["steps"]):
        require_keys(step, {"completions", "chosen_completion"}, f"{where} step {i}")
        chosen = step["chosen_completion"]
        human = step.get("human_completion")
        if pre is not None:
            if i >= len(pre):
                raise ExternalFormatError(f"{where}: label step {i} beyond pre_generated_steps")
            # On the stored path exactly when its text equals the pre-generated step.
            match = [j for j, c in enumerate(step["completions"]) if _completion_text(c, where) == pre[i]]
            path_index[i] = match[0] if match else -1
        elif chosen is not None:
            parts.append((f"step_{i}", _completion_text(step["completions"][chosen], where), "model"))
            path_index[i] = chosen
        elif human is not None:
            text = human["text"] if isinstance(human, dict) else human
            if not isinstance(text, str):
                raise ExternalFormatError(f"{where}: human_completion has no text")
            parts.append((f"step_{i}", text, "human"))
            path_index[i] = None
        else:
            path_index[i] = -1  # all completions rejected: the path ends before this step
        if pre is None and i and path_index.get(i - 1) == -1 and path_index[i] != -1:
            raise ExternalFormatError(f"{where}: step {i} continues a path that ended at step {i - 1}")

    if not parts:
        raise UnrepresentableRecord(f"{where}: no reasoning path (finish_reason {lab['finish_reason']!r}; "
                                    "no chosen, human-written or pre-generated step)")
    text, segments = join_segments(parts, SEPARATOR)
    seg_of = {i: i for i in range(len(parts))}
    first_error_marked = False

    for i, step in enumerate(lab["steps"]):
        on_path = path_index.get(i, -1)
        for j, c in enumerate(step["completions"]):
            ctext = _completion_text(c, where)
            rating, flagged = c["rating"], c.get("flagged")
            lid = f"s{i}_c{j}_rating"
            is_path = on_path is not None and on_path == j and i in seg_of
            status = "missing" if rating is None else "annotated"
            if rating is not None and rating not in (-1, 0, 1):
                raise ExternalFormatError(f"{where}: rating {rating!r} outside -1/0/+1")
            if is_path:
                labels.append({"label_id": lid, "target": "segment", "segment_index": seg_of[i], "field": "rating",
                               "value": rating, "status": status, "method": "human", "annotator": annotator,
                               "source_target": f"steps[{i}].completions[{j}]"})
                if rating == 1:
                    mapping.append(_m(lid, "mapped", "step_valid", SAW_REFERENCE))
                elif rating == -1:
                    mapping.append(_m(lid, "partial", "step_invalid", NO_ORIGIN, NO_RECOVERY))
                    if not first_error_marked:
                        mapping.append(_m(lid, "partial", "first_labelled_error_segment", NO_ORIGIN, NO_RECOVERY,
                                          "later steps are not thereby incorrect"))
                        first_error_marked = True
                elif rating == 0:
                    mapping.append(_m(lid, "unmapped", None, "neutral (0) has no counterpart in our taxonomy"))
                else:
                    mapping.append(_m(lid, "unmapped", None, "rating field present but null"))
            else:
                alternatives.append({"step_index": i, "completion_index": j, "text": ctext,
                                     "chosen": step["chosen_completion"] == j})
                labels.append({"label_id": lid, "target": "alternative_completion", "step_index": i,
                               "completion_index": j, "field": "rating", "value": rating, "status": status,
                               "method": "human", "annotator": annotator,
                               "source_target": f"steps[{i}].completions[{j}]"})
                mapping.append(_m(lid, "unsupported", None,
                                  "alternative completion is not on the stored reasoning path"))
            if flagged is not None:
                fid = f"s{i}_c{j}_flagged"
                labels.append({"label_id": fid, "target": "alternative_completion" if not is_path else "segment",
                               "segment_index": seg_of[i] if is_path else None,
                               "step_index": None if is_path else i, "completion_index": None if is_path else j,
                               "field": "flagged", "value": flagged, "status": "flagged" if flagged else "annotated",
                               "method": "human", "annotator": annotator,
                               "source_target": f"steps[{i}].completions[{j}]"})
                mapping.append(_m(fid, "unmapped", None, "labeller uncertainty flag; no taxonomy counterpart"))
        if pre is not None and on_path == -1:
            uid = f"s{i}_path_unrated"
            labels.append({"label_id": uid, "target": "segment", "segment_index": i, "field": "rating",
                           "value": None, "status": "unannotated", "method": "human", "annotator": annotator,
                           "detail": "no rated completion equals the pre-generated step"})
            mapping.append(_m(uid, "unmapped", None, "the stored step itself was not rated"))
        if path_index.get(i, -1) is None:
            hid = f"s{i}_human"
            labels.append({"label_id": hid, "target": "segment", "segment_index": seg_of[i],
                           "field": "human_completion", "value": "labeller-written step", "status": "annotated",
                           "method": "human", "annotator": annotator, "source_target": f"steps[{i}].human_completion"})
            mapping.append(_m(hid, "unsupported", None, "human-written step, not model output"))

    if pre is not None:
        for i in range(len(lab["steps"]), len(pre)):
            uid = f"s{i}_unannotated"
            labels.append({"label_id": uid, "target": "segment", "segment_index": i, "field": "rating", "value": None,
                           "status": "unannotated", "method": "human", "annotator": annotator,
                           "detail": "not labelled by the source (labelling stopped earlier)"})
            mapping.append(_m(uid, "unmapped", None, "unlabelled step: neither valid nor invalid"))
        limitations.append("phase 2 labels stop at the first incorrect step; later steps are unannotated")
    labels.append({"label_id": "finish_reason", "target": "trace", "field": "finish_reason",
                   "value": lab["finish_reason"], "status": "annotated", "method": "human", "annotator": annotator})
    mapping.append(_m("finish_reason", "unmapped", None,
                      "labelling-process status; not a recovery or final-answer label"))
    if any(s["author"] == "human" for s in segments):
        limitations.append("the reasoning path contains labeller-written steps")

    meta_keys = ("generation", "is_quality_control_question", "is_initial_screening_question")
    meta = {k: row.get(k) for k in meta_keys}
    meta.update(timestamp=row["timestamp"], total_time_ms=lab.get("total_time"), finish_reason=lab["finish_reason"],
                pre_generated_answer=q.get("pre_generated_answer"),
                pre_generated_verifier_score=q.get("pre_generated_verifier_score"))
    has_ref = q.get("ground_truth_solution") is not None or q.get("ground_truth_answer") is not None
    body = {
        "problem_text": q["problem"], "reference_answer": q.get("ground_truth_answer"),
        "reference_solution": q.get("ground_truth_solution"),
        "reference_source": "MATH ground truth as distributed in PRM800K" if has_ref else None,
        "source_model": None, "reasoning_text": text, "text_reconstruction": "joined_steps",
        "join_separator": SEPARATOR, "segments": segments, "alternatives": alternatives, "domain": "math",
        "annotation_method": "human", "annotation_phase": phase, "source_labels": labels,
        "label_mapping": mapping, "mapping_limitations": limitations,
        "unmapped_fields": ["source_model (not recorded per row)", "label.total_time (kept as metadata)"],
        "source_metadata": meta,
    }
    return build_record(ctx, sf, source_record_id=f"{annotator}@{row['timestamp']}", record_locator=locator,
                        body=body)


def iter_records(ctx: AdapterContext, path: Path, split: str, *, verify_sha256: bool = False
                 ) -> Iterator[ExternalAnnotationRecord]:
    if split not in SPLITS:
        raise ExternalFormatError(f"unknown PRM800K split {split!r}")
    sf = SourceFile("prm800k", split, Path(path), verify_sha256)
    for line, row in read_jsonl(sf.path, ctx.max_records):
        try:
            yield convert_row(row, ctx=ctx, sf=sf, locator=f"line:{line}")
        except UnrepresentableRecord as exc:
            ctx.skip(sf, f"line:{line}", exc)
