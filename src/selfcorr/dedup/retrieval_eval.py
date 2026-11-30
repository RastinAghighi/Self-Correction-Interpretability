"""Controlled evaluation of MinHash candidate retrieval on mathematical duplicate / non-duplicate pairs.

The cases are hand-written (no dataset content). "duplicate" means *the same task* (rephrasing, spacing, LaTeX
variants, boilerplate); "different" means a changed number, operator, condition or target, which MinHash is
expected to confuse with duplicates. All texts are retrieved together as one corpus, so pairs found between
different cases are reported as well. These numbers describe this small controlled set only, not full-scale
performance.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

from .minhash import MinHashCfg, datatrove_candidates, native_pairs

GARDEN = ("A rectangular garden is 12 meters long and 7 meters wide. A path of uniform width 1 meter is built around "
          "the outside of the garden. What is the area of the path in square meters?")
TRAIN = ("A train leaves the station at 3:00 pm traveling at 60 miles per hour. A second train leaves the same "
         "station at 4:00 pm traveling at 80 miles per hour on the same track. At what time does the second train "
         "catch up with the first?")
QUAD = "Find all real solutions of the equation $x^2 + 5x + 6 = 0$ and give the sum of the solutions."
COINS = ("Alice has 15 coins consisting of nickels and dimes. The total value of the coins is $1.10. How many dimes "
         "does Alice have?")
PROB = ("Two fair six-sided dice are rolled. What is the probability that the sum of the numbers shown is 8? Express "
        "your answer as a common fraction.")
SEQ = ("The first term of an arithmetic sequence is 3 and the common difference is 4. What is the sum of the first "
       "20 terms of the sequence?")

# (case id, text a, text b, label, category)
CASES: list[tuple[str, str, str, str, str]] = [
    ("dup_whitespace_case", GARDEN, "  " + GARDEN.upper().replace(". ", ".   "), "duplicate", "formatting"),
    ("dup_latex_spacing", QUAD, QUAD.replace("$x^2 + 5x + 6 = 0$", "$x^2+5x+6=0$"), "duplicate", "latex"),
    ("dup_dfrac", "Compute $\\frac{3}{4} + \\frac{5}{6}$ and simplify the result to lowest terms.",
     "Compute $\\dfrac{3}{4} + \\dfrac{5}{6}$ and simplify the result to lowest terms.", "duplicate", "latex"),
    ("dup_prefix_boilerplate", COINS, "Solve the following math problem. " + COINS, "duplicate", "boilerplate"),
    ("dup_suffix_instruction", PROB.replace(" Express your answer as a common fraction.", ""), PROB, "duplicate",
     "boilerplate"),
    ("dup_punctuation", TRAIN, TRAIN.replace(",", "").replace("?", " ?"), "duplicate", "formatting"),
    ("dup_sentence_order",
     "Each box holds 12 pencils. A teacher buys 7 boxes and gives away 30 pencils. How many pencils are left?",
     "A teacher buys 7 boxes and gives away 30 pencils. Each box holds 12 pencils. How many pencils are left?",
     "duplicate", "reordering"),
    ("dup_unicode_times", "Evaluate 17 × 23 − 4 × 9 and report the final integer value.",
     "Evaluate 17 \\times 23 - 4 \\times 9 and report the final integer value.", "duplicate", "notation"),
    ("dup_variable_rename", "Let $f(x) = 2x^3 - 3x + 1$. Compute $f(2) + f(-1)$.",
     "Let $g(t) = 2t^3 - 3t + 1$. Compute $g(2) + g(-1)$.", "duplicate", "renaming"),
    ("dup_paraphrase", SEQ, "An arithmetic progression starts at 3 and increases by 4 each step. Find the total of its "
     "first twenty terms.", "duplicate", "paraphrase"),
    ("dup_short_exact_case", "Compute 5 + 7.", "compute 5 + 7.", "duplicate", "short"),
    ("diff_number_changed", GARDEN, GARDEN.replace("12 meters", "13 meters"), "different", "number"),
    ("diff_operator", QUAD, QUAD.replace("+ 5x", "- 5x"), "different", "operator"),
    ("diff_target", GARDEN, GARDEN.replace("area of the path in square meters", "perimeter of the path in meters"),
     "different", "target"),
    ("diff_condition", SEQ, SEQ.replace("first 20 terms", "first 20 odd-indexed terms"), "different", "condition"),
    ("diff_exponent", QUAD, QUAD.replace("x^2", "x^3"), "different", "operator"),
    ("diff_dice_sum", PROB, PROB.replace("is 8?", "is 9?"), "different", "number"),
    ("diff_time", TRAIN, TRAIN.replace("4:00 pm", "5:00 pm"), "different", "number"),
    ("diff_short_template", "Compute 5 + 7.", "Compute 9 + 3.", "different", "short"),
    ("diff_shared_boilerplate",
     "What is the greatest common divisor of 84 and 126? Express your answer as an integer.",
     "How many positive divisors does 360 have? Express your answer as an integer.", "different", "boilerplate"),
]


def _corpus() -> tuple[list[str], dict[str, tuple[int, int]]]:
    texts: list[str] = []
    index: dict[str, int] = {}
    pairs: dict[str, tuple[int, int]] = {}
    for cid, a, b, _label, _cat in CASES:
        ids = []
        for t in (a, b):
            if t not in index:
                index[t] = len(texts)
                texts.append(t)
            ids.append(index[t])
        pairs[cid] = (min(ids), max(ids))
    return texts, pairs


def evaluate(cfg: Optional[MinHashCfg] = None, workdir: Optional[Path] = None) -> dict:
    """Retrieve candidates over the controlled corpus with both backends and score them against the labels."""
    from .engine import Normalization, normalize  # the engine normalizes before native signatures

    cfg = cfg or MinHashCfg()
    texts, pairs = _corpus()
    results: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(workdir or tmp)
        found = {
            "native": {(i, j): s for i, j, s in native_pairs([normalize(t, Normalization()) for t in texts],
                                                               cfg.native)},
            "datatrove": {(i, j): s for i, j, s in datatrove_candidates(iter(texts), cfg.datatrove, base / "dt",
                                                                        n_expected=len(texts))},
        }
    labelled = set(pairs.values())
    for name, cand in found.items():
        tp = fp = fn = tn = 0
        per_case = {}
        for cid, _a, _b, label, cat in CASES:
            hit = pairs[cid] in cand
            per_case[cid] = {"retrieved": hit, "score": cand.get(pairs[cid]), "label": label, "category": cat}
            if label == "duplicate":
                tp, fn = tp + hit, fn + (not hit)
            else:
                fp, tn = fp + hit, tn + (not hit)
        results[name] = {
            "precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "recall": round(tp / (tp + fn), 3) if tp + fn else None,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "unlabelled_pairs_retrieved": len(set(cand) - labelled),
            "cases": per_case,
        }
    disagreements = {cid: {n: results[n]["cases"][cid]["retrieved"] for n in found}
                     for cid, *_ in CASES
                     if len({results[n]["cases"][cid]["retrieved"] for n in found}) > 1}
    return {"corpus_texts": len(texts), "labelled_pairs": len(CASES),
            "duplicates": sum(1 for c in CASES if c[3] == "duplicate"),
            "backends": results, "disagreements": disagreements,
            "note": "controlled hand-written set; candidate retrieval only (not equivalence); not full-scale"}
