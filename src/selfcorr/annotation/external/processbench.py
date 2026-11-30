"""ProcessBench adapter (``processbench-adapter-v1``, mapping ``processbench-map-v1``).

Format audited at ``Qwen/ProcessBench`` ``3bdcd537`` (Hub dataset; one JSON array per split ``gsm8k``, ``math``,
``olympiadbench``, ``omnimath``): ``id``, ``generator``, ``problem``, ``steps`` (paragraph list), ``final_answer_correct``,
``label`` (index of the earliest erroneous paragraph, ``-1`` = no error found).

Preserved: the paragraphs as source segments (joined with a blank line, the separator recorded), the earliest-error
label, the no-error case and ``final_answer_correct`` as a *separate* trace-level label.

Not inferred: anything about paragraphs after the earliest error (unannotated: neither valid nor invalid), whether
the error is original or propagated, and any later recognition or recovery. ProcessBench is reserved for independent
judge evaluation (role policy, D-112); ``gsm8k``/``math``/``omnimath`` derive from protected evaluation datasets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

from ...contracts.external_annotation import ExternalAnnotationRecord
from .common import AdapterContext, ExternalFormatError, SourceFile, build_record, join_segments, read_json_array, require_keys

MAPPING_ID, MAPPING_VERSION = "processbench-map", "processbench-map-v1"
SEPARATOR = "\n\n"
SPLITS = ("gsm8k", "math", "olympiadbench", "omnimath")
EARLIEST_ONLY = "only the earliest error is labelled; later paragraphs are unannotated (neither valid nor invalid)"
NO_RECOVERY = "earliest-error labels carry no recognition or recovery information; none may be inferred"
NO_ORIGIN = "the label does not distinguish an original from a propagated error"


def _m(label_id: str, status: str, target: Optional[str], *limits: str) -> dict:
    return {"source_label_id": label_id, "mapping_id": MAPPING_ID, "mapping_version": MAPPING_VERSION,
            "status": status, "target": target, "limitations": list(limits)}


def convert_row(row: dict, *, ctx: AdapterContext, sf: SourceFile, locator: str) -> ExternalAnnotationRecord:
    where = f"processbench {sf.split} {locator}"
    require_keys(row, {"id", "generator", "problem", "steps", "final_answer_correct", "label"}, where)
    steps, label = row["steps"], row["label"]
    if not isinstance(steps, list) or not steps or not all(isinstance(s, str) for s in steps):
        raise ExternalFormatError(f"{where}: steps must be a non-empty list of strings")
    if not isinstance(label, int) or isinstance(label, bool) or not -1 <= label < len(steps):
        raise ExternalFormatError(f"{where}: label {label!r} is not -1 or a paragraph index")
    if row["final_answer_correct"] not in (True, False):
        raise ExternalFormatError(f"{where}: final_answer_correct must be boolean")
    text, segments = join_segments([(f"paragraph_{i}", s, "model") for i, s in enumerate(steps)], SEPARATOR)
    labels, mapping = [], []
    if label == -1:
        labels.append({"label_id": "earliest_error", "target": "trace", "field": "label", "value": -1,
                       "status": "annotated", "method": "human"})
        mapping.append(_m("earliest_error", "partial", "no_error_identified",
                          "the source annotators found no erroneous paragraph",
                          "independent of final_answer_correct"))
    else:
        labels.append({"label_id": "earliest_error", "target": "segment", "segment_index": label, "field": "label",
                       "value": label, "status": "annotated", "method": "human"})
        mapping.append(_m("earliest_error", "partial", "earliest_error_segment", EARLIEST_ONLY, NO_RECOVERY, NO_ORIGIN))
    labels.append({"label_id": "final_answer_correct", "target": "trace", "field": "final_answer_correct",
                   "value": row["final_answer_correct"], "status": "annotated", "method": "unknown",
                   "detail": "how the source decided final-answer correctness is not stated per row"})
    mapping.append(_m("final_answer_correct", "mapped", "final_answer_correct",
                      "final-answer correctness is never local-recovery evidence (D-035)"))
    body = {
        "problem_text": row["problem"], "source_problem_id": None, "source_model": row["generator"],
        "reasoning_text": text, "text_reconstruction": "joined_steps", "join_separator": SEPARATOR,
        "segments": segments, "domain": "math", "annotation_method": "human", "annotation_phase": None,
        "source_labels": labels, "label_mapping": mapping,
        "mapping_limitations": [EARLIEST_ONLY, NO_RECOVERY, NO_ORIGIN],
        "unmapped_fields": ["reference answer/solution (not distributed)"],
        "source_metadata": {"id": row["id"]},
    }
    return build_record(ctx, sf, source_record_id=row["id"], record_locator=locator, body=body)


def prefix_validity(record: ExternalAnnotationRecord) -> list[str]:
    """Per-segment status implied by the source definition: ``valid`` before the earliest error, ``invalid`` at
    it, ``unannotated`` after it (all ``valid`` for a no-error label). Never ``valid`` after an error."""
    lab = next(lab for lab in record.source_labels if lab.label_id == "earliest_error")
    n = len(record.segments)
    if lab.value == -1:
        return ["valid"] * n
    k = int(lab.value)  # type: ignore[arg-type]
    return ["valid"] * k + ["invalid"] + ["unannotated"] * (n - k - 1)


def iter_records(ctx: AdapterContext, path: Path, split: str) -> Iterator[ExternalAnnotationRecord]:
    if split not in SPLITS:
        raise ExternalFormatError(f"unknown ProcessBench split {split!r}")
    sf = SourceFile("processbench", split, Path(path))
    for idx, row in read_json_array(sf.path, ctx.max_records):
        yield convert_row(row, ctx=ctx, sf=sf, locator=f"index:{idx}")
