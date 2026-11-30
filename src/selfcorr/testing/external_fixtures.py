"""SYNTHETIC rows in the audited upstream formats of PRM800K, ProcessBench and ReasoningFlow (hand-written for
tests; no upstream text is copied). Field names follow the formats actually served at the pinned revisions
(see the adapter docstrings), so the adapters are exercised on realistic structure, not on real data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def prm800k_phase2_row(**over: Any) -> dict:
    pre = ["Multiply first: 3 * 4 = 12.", "Then 2 + 12 = 15.", "So the answer is 15.\n\n# Answer\n\n15"]
    row = {
        "labeler": "00000000-0000-4000-8000-000000000001", "timestamp": "2023-01-01T00:00:00.000000",
        "generation": 3, "is_quality_control_question": False, "is_initial_screening_question": False,
        "question": {"problem": "What is $2 + 3 \\cdot 4$?", "ground_truth_solution": "$2 + 12 = 14$.",
                     "ground_truth_answer": "14", "pre_generated_steps": pre, "pre_generated_answer": "15",
                     "pre_generated_verifier_score": 0.1},
        "label": {"steps": [
            {"completions": [{"text": pre[0], "rating": 1, "flagged": None}], "human_completion": None,
             "chosen_completion": 0},
            {"completions": [{"text": pre[1], "rating": -1, "flagged": None},
                             {"text": "Then 2 + 12 = 14.", "rating": 1, "flagged": False}],
             "human_completion": None, "chosen_completion": None},
        ], "total_time": 12345, "finish_reason": "found_error"},
    }
    row.update(over)
    return row


def prm800k_phase1_row() -> dict:
    return {
        "labeler": "00000000-0000-4000-8000-000000000002", "timestamp": "2022-06-01T00:00:00.000000",
        "generation": None, "is_quality_control_question": False, "is_initial_screening_question": True,
        "question": {"problem": "Compute $7 - 2$.", "ground_truth_solution": "$7-2=5$.", "ground_truth_answer": "5"},
        "label": {"steps": [
            {"completions": [{"text": "We subtract: 7 - 2 = 4.", "rating": -1, "flagged": None},
                             {"text": "We subtract: 7 - 2 = 5.", "rating": None, "flagged": True}],
             "human_completion": None, "chosen_completion": 1},
            {"completions": [{"text": "The answer is 6.", "rating": -1, "flagged": None}],
             "human_completion": {"text": "The answer is 5.", "rating": None}, "chosen_completion": None},
        ], "total_time": 999, "finish_reason": "solution"},
    }


def processbench_rows() -> list[dict]:
    return [
        {"id": "math-0", "generator": "Synthetic-Generator-7B", "problem": "What is $2 + 3 \\cdot 4$?",
         "steps": ["We compute $3 \\cdot 4 = 12$.", "Then $2 + 12 = 15$.", "Wait, $2 + 12 = 14$. The answer is 14."],
         "final_answer_correct": True, "label": 1},
        {"id": "math-1", "generator": "Synthetic-Generator-7B", "problem": "Compute $7 - 2$.",
         "steps": ["$7 - 2 = 5$.", "The answer is $\\boxed{5}$."], "final_answer_correct": True, "label": -1},
    ]


def reasoningflow_row(*, human: bool = True, doc_id: str = "aime2024_0_SyntheticModel") -> dict:
    question = "Find $x$ if $2x = 6$."
    parts = ["Let me solve 2x = 6. ", "Maybe x = 4? ", "Hmm, 2*4 = 8, that's wrong. ",
             "Let me try again: x = 6/2 = 3. ", "So x = 3."]
    labels = ["planning", "assumption", "reflection", "reasoning", "conclusion"]
    response = "".join(parts)
    nodes = [{"id": "ctx0", "annotation": False, "start": 0, "end": len(question), "label": "context",
              "text": question, "source": "question"}]
    pos = 0
    for i, (p, lab) in enumerate(zip(parts, labels)):
        nodes.append({"id": f"resp{i}", "annotation": True, "start": pos, "end": pos + len(p), "label": lab,
                      "text": p, "source": "response"})
        pos += len(p)
    edges = [
        {"id": "e0", "source_node_id": "ctx0", "dest_node_id": "resp0", "label": "reason:restate"},
        {"id": "e1", "source_node_id": "resp1", "dest_node_id": "resp2", "label": "reflect:negative"},
        {"id": "e2", "source_node_id": "resp1", "dest_node_id": "resp3", "label": "plan:backtrack"},
        {"id": "e3", "source_node_id": "resp3", "dest_node_id": "resp4", "label": "reason:infer"},
    ]
    meta = {"batch": 0, "domain": "aime2024", "generator": "SyntheticModel",
            "annotator": "Human A" if human else "automatic-labeler", "is_human_annotated": human,
            "question_id": "aime2024-0", "correct_answer": "3", "correctness": True}
    return {"doc_id": doc_id, "raw_text": {"question": question, "response": response}, "metadata": meta,
            "nodes": nodes, "edges": edges}


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def write_json(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return path
