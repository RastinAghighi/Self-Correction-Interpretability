"""ReasoningFlow adapter (``reasoningflow-adapter-v1``, mapping ``reasoningflow-map-v1``).

Format audited on ``jinulee-v/reasoningflow`` ``0b98f82b`` (Hub dataset, ``data/{train,test}.jsonl``; bounded
range reads of both files, 2026-11-30). The *served* field names differ from the dataset card: nodes carry ``label``
(card: ``type``) and edges ``source_node_id`` / ``dest_node_id`` (card: ``src`` / ``dst``). Each row has ``doc_id``,
``raw_text`` (``question``, ``response``), ``metadata`` (``generator``, ``annotator``, ``is_human_annotated``,
``domain``, optional ``correctness``, ``correct_answer``, ...), ``nodes`` (``id``, ``annotation``, ``start``, ``end``,
``label``, ``text``, ``source``) and ``edges`` (``id``, ``source_node_id``, ``dest_node_id``, ``label``).

Preserved: response nodes as source segments (offsets into ``raw_text.response``, checked against node text),
question nodes, every node and edge label with its original value, human vs automatic provenance per record
(31 human-annotated and 1,260 Gemini-annotated traces according to the card), the source model and domain.

Mapping is deliberately conservative: discourse labels become *behaviour cues* only. Reflection is not error
recognition; negative reflection does not make its target an error; backtracking does not establish recovery;
``validate:attack`` does not say which node is wrong. ReasoningFlow has no step-validity labels.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator, Optional

from ...contracts.external_annotation import ExternalAnnotationRecord
from .common import AdapterContext, ExternalFormatError, SourceFile, build_record, read_jsonl, require_keys

MAPPING_ID, MAPPING_VERSION = "reasoningflow-map", "reasoningflow-map-v1"
NODE_LABELS = frozenset({"context", "planning", "fact", "reasoning", "restatement", "assumption", "example",
                         "reflection", "conclusion"})
EDGE_LABELS = frozenset({"reason:infer", "reason:execute", "reason:restate", "reason:elaborate-fact",
                         "reason:exemplify", "plan:proceed", "plan:verify", "plan:decompose", "plan:backtrack",
                         "reflect:positive", "reflect:uncertain", "reflect:negative", "validate:support",
                         "validate:attack"})
NO_VALIDITY = "ReasoningFlow has no step-validity labels; discourse roles are not error annotations"
NODE_MAP = {
    "reflection": ("behavior_cue:reflection", ["reflection is not error recognition"]),
    "assumption": ("behavior_cue:assumption", ["an assumption is not an established exploratory error"]),
}
EDGE_MAP = {
    "reflect:negative": ("behavior_cue:negative_evaluation",
                         ["negative evaluation is not established recognition of a real error",
                          "the evaluated node is not thereby an error"]),
    "reflect:uncertain": ("behavior_cue:uncertainty", ["expressed uncertainty is at most suspicion, not recognition"]),
    "reflect:positive": ("behavior_cue:positive_evaluation", ["a positive evaluation does not verify validity"]),
    "plan:backtrack": ("behavior_cue:backtracking", ["backtracking does not establish successful recovery"]),
    "plan:verify": ("behavior_cue:verification_initiated", ["initiating verification says nothing about its result"]),
    "validate:attack": ("behavior_cue:contradiction", ["a contradiction does not identify which node is wrong"]),
    "validate:support": ("behavior_cue:agreement", ["agreement between nodes is not validity"]),
}


def _m(label_id: str, status: str, target: Optional[str], *limits: str) -> dict:
    return {"source_label_id": label_id, "mapping_id": MAPPING_ID, "mapping_version": MAPPING_VERSION,
            "status": status, "target": target, "limitations": list(limits)}


def _lid(prefix: str, raw: str) -> str:
    return (prefix + re.sub(r"[^a-z0-9_]", "_", str(raw).lower()))[:64]


def convert_row(row: dict, *, ctx: AdapterContext, sf: SourceFile, locator: str) -> ExternalAnnotationRecord:
    where = f"reasoningflow {sf.split} {locator}"
    require_keys(row, {"doc_id", "raw_text", "metadata", "nodes", "edges"}, where)
    raw, meta = row["raw_text"], row["metadata"]
    require_keys(raw, {"question", "response"}, where + " raw_text")
    require_keys(meta, {"generator", "is_human_annotated"}, where + " metadata")
    response, question = raw["response"], raw["question"]
    method = "human" if meta["is_human_annotated"] is True else "automatic"
    annotator = meta.get("annotator")

    nodes = {}
    for n in row["nodes"]:
        require_keys(n, {"id", "start", "end", "label", "text", "source"}, f"{where} node")
        if n["id"] in nodes:
            raise ExternalFormatError(f"{where}: duplicate node id {n['id']}")
        base = response if n["source"] == "response" else question if n["source"] == "question" else None
        if base is None:
            raise ExternalFormatError(f"{where}: node {n['id']} has unknown source {n['source']!r}")
        if base[n["start"]:n["end"]] != n["text"]:
            raise ExternalFormatError(f"{where}: node {n['id']} offsets do not reproduce its text")
        nodes[n["id"]] = n
    resp = sorted((n for n in nodes.values() if n["source"] == "response"), key=lambda n: n["start"])
    if not resp:
        raise ExternalFormatError(f"{where}: no response nodes")
    seg_of = {n["id"]: i for i, n in enumerate(resp)}
    segments = [{"index": i, "source_segment_id": n["id"], "char_start": n["start"], "char_end": n["end"],
                 "author": "model"} for i, n in enumerate(resp)]

    labels, mapping, seen = [], [], set()

    def add(label: dict, maps: list[dict]) -> None:
        if label["label_id"] in seen:
            raise ExternalFormatError(f"{where}: label id collision {label['label_id']}")
        seen.add(label["label_id"])
        labels.append(label)
        mapping.extend(maps)

    for n in sorted(nodes.values(), key=lambda n: (n["source"] != "question", n["start"])):
        lid = _lid("n_", n["id"])
        status = "annotated" if n.get("annotation", True) else "unannotated"
        lab = {"label_id": lid, "field": "node.label", "value": n["label"], "status": status, "method": method,
               "annotator": annotator, "source_target": n["id"]}
        lab.update({"target": "segment", "segment_index": seg_of[n["id"]]} if n["id"] in seg_of
                   else {"target": "problem_node"})
        if n["label"] not in NODE_LABELS:
            maps = [_m(lid, "unsupported", None, f"undocumented node label {n['label']!r}")]
        elif n["label"] in NODE_MAP and n["id"] in seg_of:
            target, limits = NODE_MAP[n["label"]]
            maps = [_m(lid, "partial", target, *limits, NO_VALIDITY)]
        else:
            maps = [_m(lid, "unmapped", None, "discourse role only")]
        add(lab, maps)
    for e in row["edges"]:
        require_keys(e, {"id", "source_node_id", "dest_node_id", "label"}, f"{where} edge")
        s, d = e["source_node_id"], e["dest_node_id"]
        if s not in nodes or d not in nodes:
            raise ExternalFormatError(f"{where}: edge {e['id']} references an unknown node")
        lid = _lid("e_", e["id"])
        lab = {"label_id": lid, "field": "edge.label", "value": e["label"], "status": "annotated", "method": method,
               "annotator": annotator, "source_target": f"{s}->{d}"}
        both = s in seg_of and d in seg_of
        lab.update({"target": "segment_pair", "segment_index": seg_of[s], "target_segment_index": seg_of[d]} if both
                   else {"target": "problem_node"})
        if e["label"] not in EDGE_LABELS:
            maps = [_m(lid, "unsupported", None, f"undocumented edge label {e['label']!r}")]
        elif e["label"] in EDGE_MAP and both:
            target, limits = EDGE_MAP[e["label"]]
            maps = [_m(lid, "partial", target, *limits, NO_VALIDITY)]
        else:
            maps = [_m(lid, "unmapped", None, "discourse relation only")]
        add(lab, maps)
    if "correctness" in meta:
        add({"label_id": "metadata_correctness", "target": "trace", "field": "metadata.correctness",
             "value": meta["correctness"], "status": "annotated" if meta["correctness"] is not None else "missing",
             "method": "unknown", "detail": "final-answer correctness as stated in the source metadata"},
            [_m("metadata_correctness", "mapped", "final_answer_correct",
                "final-answer correctness is never local-recovery evidence (D-035)")]
            if meta["correctness"] is not None else [_m("metadata_correctness", "unmapped", None, "no value")])
    answer = meta.get("correct_answer")
    body = {
        "problem_text": question, "source_problem_id": meta.get("question_id"),
        "reference_answer": answer, "reference_source": "ReasoningFlow metadata.correct_answer" if answer else None,
        "source_model": meta["generator"], "reasoning_text": response, "text_reconstruction": "source_text",
        "segments": segments, "domain": meta.get("domain"), "annotation_method": method,
        "annotation_phase": None, "source_labels": labels, "label_mapping": mapping,
        "mapping_limitations": [NO_VALIDITY, "reflection is not recognition; backtracking is not recovery"]
        + ([] if method == "human" else ["automatic (LLM) annotation, not human-verified"]),
        "unmapped_fields": [] if "correctness" in meta else ["metadata.correctness (absent)"],
        "source_metadata": {k: v for k, v in meta.items() if k not in ("correct_answer",)},
    }
    return build_record(ctx, sf, source_record_id=row["doc_id"], record_locator=locator, body=body)


def iter_records(ctx: AdapterContext, path: Path, split: str) -> Iterator[ExternalAnnotationRecord]:
    if split not in ("train", "test"):
        raise ExternalFormatError(f"unknown ReasoningFlow split {split!r}")
    sf = SourceFile("reasoningflow", split, Path(path))
    for line, row in read_jsonl(sf.path, ctx.max_records):
        yield convert_row(row, ctx=ctx, sf=sf, locator=f"line:{line}")
