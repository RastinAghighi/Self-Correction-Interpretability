"""Synthetic fixture files in each registered dataset's real schema and file layout (offline tests only).

Every row here is invented for testing; nothing is copied from upstream datasets. Rows deliberately include the
edge cases observed in real samples (Stage 2): proof sentinels, missing answers, disjunctive answers, unparseable
LaTeX, protected-source tags, list answers, malformed metadata, grouped solution rows with conflicting answers,
composite ids, quoted multi-line CSV fields, and an attempt to smuggle a protection flag through row metadata.

``write_fixture(dataset_id, root)`` writes files at concrete paths matching the dataset's ``data_files`` patterns.
Parquet fixtures need ``pyarrow``; JSON Lines / CSV fixtures need only the standard library.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

PARQUET_DATASETS = {"numinamath_1_5", "deepmath_103k", "s1_full59k", "big_math_rl_verified", "openmathreasoning",
                    "gsm8k", "matharena_final_answer", "lemma", "humanevalplus"}

ALPACA = ("Below is an instruction that describes a task. Write a response that appropriately completes the request."
          "\n\n### Instruction:\n{q}\n\n### Response:")

ROWS: dict[str, dict[str, list[dict[str, Any]]]] = {
    "numinamath_1_5": {"data/train-00000-of-00001.parquet": [
        {"problem": "Compute 5 + 7.", "solution": "5+7=12, so \\boxed{12}.", "answer": "12", "problem_type": "Algebra",
         "question_type": "math-word-problem", "problem_is_valid": "Yes", "solution_is_valid": "Yes",
         "source": "olympiads", "synthetic": False},
        {"problem": "Prove that 2 is prime.", "solution": "Its only divisors are 1 and 2.", "answer": "proof",
         "problem_type": "Number Theory", "question_type": "proof", "problem_is_valid": "Yes",
         "solution_is_valid": "Yes", "source": "olympiads", "synthetic": False},
        {"problem": "Find x if the answer was lost.", "solution": "...", "answer": "notfound", "problem_type": "Algebra",
         "question_type": "math-word-problem", "problem_is_valid": "Yes", "solution_is_valid": "Yes",
         "source": "cn_k12", "synthetic": True},
        {"problem": "Which is even? (A) 3 (B) 4", "solution": "4 is even.", "answer": "B", "problem_type": "Other",
         "question_type": "MCQ", "problem_is_valid": "Yes", "solution_is_valid": "Yes", "source": "cn_k12",
         "synthetic": False},
        {"problem": "Incomplete statement", "solution": "", "answer": "3", "problem_type": "Other",
         "question_type": "math-word-problem", "problem_is_valid": "Incomplete", "solution_is_valid": "Yes",
         "source": "cn_k12", "synthetic": False},
        {"problem": "Compute 5 + 7.", "solution": "Duplicate text row.", "answer": "12", "problem_type": "Algebra",
         "question_type": "math-word-problem", "problem_is_valid": "Yes", "solution_is_valid": "Yes",
         "source": "orca_math", "synthetic": True},
        {"problem": None, "solution": "No question.", "answer": "1", "problem_type": "Other",
         "question_type": "math-word-problem", "problem_is_valid": "Yes", "solution_is_valid": "Yes",
         "source": "cn_k12", "synthetic": False},
    ]},
    "deepmath_103k": {"data/train-00000-of-00001.parquet": [
        {"question": "Evaluate \\(\\lim_{x\\to 0} \\frac{\\sin x}{x}\\).", "final_answer": "1", "difficulty": 4.5,
         "topic": "Mathematics -> Calculus -> Limits", "r1_solution_1": "Okay, ...", "r1_solution_2": "Hmm ...",
         "r1_solution_3": ""},
        {"question": "Simplify \\(\\frac{2}{4}\\).", "final_answer": "\\frac{1}{2}", "difficulty": 1.0,
         "topic": "Mathematics -> Algebra", "r1_solution_1": "x", "r1_solution_2": "y", "r1_solution_3": "z"},
        {"question": "Name the field of rational functions over C in t.", "final_answer": "\\mathbb{C}(t)",
         "difficulty": 7.0, "topic": "Mathematics -> Algebra -> Fields", "r1_solution_1": "a", "r1_solution_2": "b",
         "r1_solution_3": "c"},
    ]},
    "s1_full59k": {"data/train-00000-of-00001.parquet": [
        {"question": "What is 6 times 7?", "solution": "6*7=42", "cot_type": "math", "cot": None,
         "source_type": "qfq/openaimath/Prealgebra", "thinking_trajectories": ["6 sevens are 42"],
         "attempt": "42", "metadata": "{'answer': '42', 'subject': 'Prealgebra', 'level': 1, 'unique_id': 'train/x.json'}"},
        {"question": "Find the minimum of x^2 + 1.", "solution": "The minimum is \\boxed{1}.", "cot_type": "math",
         "cot": None, "source_type": "AI-MO/NuminaMath-CoT/aops_forum", "thinking_trajectories": ["..."],
         "attempt": "1", "metadata": "{'source': 'aops_forum', 'messages': [{'content': 'q', 'role': 'user'}]}"},
        {"question": "An olympiad problem also in a protected benchmark.", "solution": None, "cot_type": "math",
         "cot": None, "source_type": "KbsdJames/Omni-MATH", "thinking_trajectories": ["..."], "attempt": "5",
         "metadata": "{'answer': '5', 'difficulty': 6.0, 'domain': ['Mathematics -> Algebra'], 'source': 'imo'}"},
        {"question": "Broken metadata row.", "solution": None, "cot_type": "math", "cot": None,
         "source_type": "qfq/openaimath/Algebra", "thinking_trajectories": [], "attempt": "",
         "metadata": "{'answer': '3'"},
        {"question": "Which statement follows? (A)...(E)", "solution": None, "cot_type": "english", "cot": None,
         "source_type": "baber/agieval/lsat_lr", "thinking_trajectories": [], "attempt": "",
         "metadata": "{'label': 2, 'options': ['a', 'b', 'c']}"},
        {"question": "Give both roots of x^2 = 4.", "solution": None, "cot_type": "math", "cot": None,
         "source_type": "GAIR/OlympicArena/Math", "thinking_trajectories": [], "attempt": "",
         "metadata": "{'answer': ['2', '-2'], 'answer_type': 'NV'}"},
    ]},
    "deepscaler_difficulty": {"Qwen2.5-Math-7B--deepscaler--difficulty.csv": [
        {"": "0", "problem": "Compute $2^{10}$.", "ground_truth": "1024", "solved_percentage": "97.65625"},
        {"": "1", "problem": "A multi-line\nproblem, with a comma.", "ground_truth": "\\frac{\\sqrt{2}}{2}",
         "solved_percentage": "50.0"},
        {"": "2", "problem": "How many?", "ground_truth": "2, 3, or 4", "solved_percentage": "10.0"},
    ]},
    "big_math_rl_verified": {"data/train-00000-of-00001.parquet": [
        {"problem": "What is 9 squared?", "answer": "81", "source": "orca_math", "domain": ["Mathematics -> Algebra"],
         "llama8b_solve_rate": 0.9},
        {"problem": "Solve for x: 2x = 3.", "answer": "\\frac{3}{2}", "source": "cn_k12",
         "domain": ["Mathematics -> Algebra -> Linear"], "llama8b_solve_rate": None},
    ]},
    "mathscaleqa_2m": {"MathScaleQA-2M.jsonl": [
        {"prompt": ALPACA.format(q="Tom has 3 apples and buys 4 more. How many apples?"),
         "completion": "3 + 4 = 7\n\nThe answer is 7 apples."},
        {"prompt": ALPACA.format(q="Ann earns $12 an hour for 5/6 hour."),
         "completion": "5/6 * 12 = 10\n\nThe answer is Ann earned $10 for 50 minutes."},
        {"prompt": "No template here.", "completion": "The answer is 1."},
    ]},
    "openmathreasoning": {
        "data/cot-00000-of-00001.parquet": [
            {"expected_answer": "6", "problem_type": "has_answer_extracted", "problem_source": "aops_c4_high_school_math",
             "generation_model": "DeepSeek-R1", "pass_rate_72b_tir": "0.5", "problem": "Find 2 + 4.",
             "generated_solution": "<think>...</think> 6", "inference_mode": "cot", "used_in_kaggle": True},
            {"expected_answer": "6", "problem_type": "has_answer_extracted", "problem_source": "aops_c4_high_school_math",
             "generation_model": "QwQ-32B", "pass_rate_72b_tir": "0.5", "problem": "Find 2 + 4.",
             "generated_solution": "<think>...</think> six", "inference_mode": "cot", "used_in_kaggle": False},
            {"expected_answer": "3", "problem_type": "no_answer_extracted", "problem_source": "aops_c6_high_school_olympiads",
             "generation_model": "DeepSeek-R1", "pass_rate_72b_tir": "n/a", "problem": "A disputed problem.",
             "generated_solution": "...", "inference_mode": "cot", "used_in_kaggle": False},
        ],
        "data/tir-00000-of-00001.parquet": [
            {"expected_answer": "6", "problem_type": "has_answer_extracted", "problem_source": "aops_c4_high_school_math",
             "generation_model": "DeepSeek-R1", "pass_rate_72b_tir": "0.5", "problem": "Find 2 + 4.",
             "generated_solution": "```python\nprint(6)```", "inference_mode": "tir", "used_in_kaggle": False},
            {"expected_answer": "4", "problem_type": "no_answer_extracted", "problem_source": "aops_c6_high_school_olympiads",
             "generation_model": "QwQ-32B", "pass_rate_72b_tir": "n/a", "problem": "A disputed problem.",
             "generated_solution": "...", "inference_mode": "tir", "used_in_kaggle": False},
        ],
        "data/genselect-00000-of-00001.parquet": [
            {"expected_answer": "6", "problem_type": "has_answer_extracted", "problem_source": "aops_c4_high_school_math",
             "generation_model": "QwQ-32B", "pass_rate_72b_tir": "0.5", "problem": "Find 2 + 4.",
             "generated_solution": "select 1", "inference_mode": "genselect", "used_in_kaggle": False},
        ],
        "data/additional_problems-00000-of-00001.parquet": [
            {"expected_answer": "\\left( \\frac{b^3}{4}, b \\right)", "problem_type": "no_answer_extracted",
             "problem_source": "aops_c4_high_school_math", "generation_model": "n/a", "pass_rate_72b_tir": "n/a",
             "problem": "Find all pairs (a, b).", "generated_solution": "n/a", "inference_mode": "n/a",
             "used_in_kaggle": False},
        ],
    },
    "omni_math": {"test.jsonl": [
        {"domain": ["Mathematics -> Algebra -> Other"], "difficulty": 8.0, "problem": "Find the minimum m.",
         "solution": "...", "answer": "1 + \\left\\lceil \\frac{n}{2} \\right\\rceil", "source": "china_tst",
         "protected_evaluation": False},
        {"domain": ["Mathematics -> Algebra -> Functional Equations"], "difficulty": 7.0,
         "problem": "Find all f.", "solution": "...", "answer": "f(x) = 0 \\text{ or } f(x) = x", "source": "imo"},
        {"domain": ["Mathematics -> Geometry"], "difficulty": 6.5, "problem": "Show the lines.", "solution": "...",
         "answer": "\\text{ML} \\perp \\text{NK}", "source": "usa_tst"},
    ]},
    "gsm8k": {
        "main/train-00000-of-00001.parquet": [
            {"question": "Sam has 3 pens and gets 2 more. How many pens?", "answer": "3+2=<<3+2=5>>5\n#### 5"},
            {"question": "A malformed reference.", "answer": "The answer is five."},
        ],
        "main/test-00000-of-00001.parquet": [
            {"question": "Lee reads 4 pages a day for 3 days. Pages?", "answer": "4*3=<<4*3=12>>12\n#### 12"},
        ],
    },
    "math500": {"test.jsonl": [
        # Synthetic rows in the benchmark's format (no real benchmark problems, ids or answers).
        {"problem": "Convert the synthetic point $(0,5)$ to polar coordinates.", "solution": "...",
         "answer": "\\left( 5, \\frac{\\pi}{2} \\right)", "subject": "Precalculus", "level": 2,
         "unique_id": "test/precalculus/synthetic-1.json"},
        {"problem": "For the synthetic $g(x) = x + 8/3$, compute $g(1)$.", "solution": "...", "answer": "\\frac{11}{3}",
         "subject": "Algebra", "level": 3, "unique_id": "test/algebra/synthetic-2.json"},
    ]},
    "matharena_final_answer": {"data/train-00000-of-00001.parquet": [
        {"problem_idx": 1, "answer": "64", "problem_type": ["Number Theory"], "problem": "Synthetic number theory item.",
         "competition": "aime/aime_2025", "source": None},
        {"problem_idx": 1, "answer": "15", "problem_type": ["Algebra"], "problem": "Synthetic algebra item.",
         "competition": "hmmt/hmmt_feb_2025", "source": None},
    ]},
    "lemma": {"data/train-00000-of-00001.parquet": [
        {"instruction": "### Instruction:\nTom has 2 cats and 3 dogs. How many pets?", "input": "",
         "output": "2 + 3 = 6. Wait, 2 + 3 = 5.\nThe answer is: 5\n"},
        {"instruction": "### Instruction:\nCompute 10 / 2.", "input": "",
         "output": "10 / 2 = 5. Therefore, the final answer is: 5.he answer is: 5\n"},
    ]},
    "humanevalplus": {"data/test-00000-of-00001.parquet": [
        {"task_id": "HumanEval/0", "prompt": "def add(a, b):\n    \"\"\"Return a + b.\"\"\"\n",
         "canonical_solution": "    return a + b\n", "entry_point": "add",
         "test": "def check(candidate):\n    assert candidate(1, 2) == 3\n"},
    ]},
}

# Official Reasoning Gym entry format: {"question", "answer", "metadata"} (used where the library is unavailable).
REASONING_GYM_ENTRIES = [
    {"question": "Calculate 3 + 4.", "answer": "7", "metadata": {"expression": "3 + 4"}},
    {"question": "Find the GCD of 12 and 18.", "answer": "6", "metadata": {"numbers": [12, 18]}},
]


def fixture_rows(dataset_id: str) -> dict[str, list[dict[str, Any]]]:
    return ROWS[dataset_id]


def write_fixture(dataset_id: str, root: Path, extra: dict[str, list[dict[str, Any]]] | None = None) -> Path:
    """Write the fixture files for ``dataset_id`` under ``root`` (plus ``extra`` rows per file) and return ``root``."""
    root = Path(root)
    for rel, rows in ROWS[dataset_id].items():
        rows = rows + (extra or {}).get(rel, [])
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if rel.endswith(".parquet"):
            import pyarrow as pa
            import pyarrow.parquet as pq

            pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=2)
        elif rel.endswith(".jsonl"):
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        elif rel.endswith(".csv"):
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            path.write_text(buf.getvalue(), encoding="utf-8", newline="")
        else:  # pragma: no cover
            raise ValueError(rel)
    return root


# -- planted duplicates for global-dedup tests (Stage 3) -------------------------------------------------------------

GARDEN = ("A rectangular garden is 12 meters long and 7 meters wide. A path of uniform width 1 meter is built "
          "around the outside of the garden. {ask} the area of the path in square meters?")


def _numina(problem: str, answer: str) -> dict[str, Any]:
    return {"problem": problem, "solution": f"\boxed{{{answer}}}", "answer": answer, "problem_type": "Algebra",
            "question_type": "math-word-problem", "problem_is_valid": "Yes", "solution_is_valid": "Yes",
            "source": "olympiads", "synthetic": False}


def _deepmath(question: str, answer: str) -> dict[str, Any]:
    return {"question": question, "final_answer": answer, "difficulty": 2.0, "topic": "Mathematics -> Algebra",
            "r1_solution_1": "a", "r1_solution_2": "b", "r1_solution_3": "c"}


DEDUP_PLANTED: dict[str, dict[str, list[dict[str, Any]]]] = {
    "numinamath_1_5": {"data/train-00000-of-00001.parquet": [
        _numina("Sam has 3 pens and gets 2 more. How many pens?", "5"),            # exact dup of GSM8K train
        _numina("What is the sum of the first 10 positive integers?", "55"),       # cross-experiment (DeepMath wins)
        _numina(GARDEN.format(ask="Find").replace("?", "."), "42"),               # near dup of a MATH-500 problem
        _numina("How many edges does a cube have?", "12"),                         # unique: kept
    ]},
    "deepmath_103k": {"data/train-00000-of-00001.parquet": [
        _deepmath("  SAM has 3 pens and gets 2 more.   How many pens? ", "5"),     # normalized-exact dup of GSM8K
        _deepmath("What is the sum of the first 10 positive integers?", "55"),
        _deepmath("Lee owns 4 cats and 3 dogs. How many pets does Lee own?", "7"),  # semantic neighbour, judge: NO
    ]},
    "deepscaler_difficulty": {"Qwen2.5-Math-7B--deepscaler--difficulty.csv": [
        {"": "3", "problem": "Each day Lee gets through 4 pages; after 3 days how many pages has Lee read?",
         "ground_truth": "12", "solved_percentage": "50.0"},                      # paraphrase of GSM8K test: judge YES
    ]},
    "math500": {"test.jsonl": [
        {"problem": GARDEN.format(ask="What is"), "solution": "...", "answer": "42", "subject": "Geometry",
         "level": 2, "unique_id": "test/geometry/1.json"},
    ]},
}


def write_dedup_fixtures(root: Path, datasets: list[str]) -> Path:
    """One fixture directory per dataset (``root/<dataset id>/``) with the planted duplicates added."""
    root = Path(root)
    for ds_id in datasets:
        if ds_id in ROWS:
            write_fixture(ds_id, root / ds_id, DEDUP_PLANTED.get(ds_id))
    return root
