"""Synthetic world of the deduplication profile (GD-I1; test-only).

``write_world(DIR)`` writes everything a profile needs as files: fixture rows in the real source layouts
(``fixtures/``), a test profile configuration (``profile.yaml``), scripted backends (``backends.json``) and a miniature
challenge set (``challenge.yaml``). ``load_backends`` rebuilds the backends from the file, so separate processes share
nothing but these files. Every question, label and verdict is invented here. The labels state how a pair was built; they
are not human annotation, and nothing measured on them describes a real dataset, retriever or verifier.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

from ..config.loader import find_config_dir, load_yaml
from ..dedup.profile import ProfileBackends
from ..dedup.relationships import RelationshipVerdict, ScriptedRelationshipVerifier
from . import pool_fixtures as pf
from .dataset_fixtures import DEDUP_PLANTED, _deepmath, _numina, write_fixture

SOURCES = ("deepmath_103k", "numinamath_1_5", "deepscaler_difficulty")
PROTECTED = ("omni_math", "gsm8k", "math500", "matharena_final_answer", "lemma", "humanevalplus")
NUMINA, DEEPMATH = "data/train-00000-of-00001.parquet", "data/train-00000-of-00001.parquet"
DEEPSCALER = "Qwen2.5-Math-7B--deepscaler--difficulty.csv"


def pens(a: int, b: int) -> str:
    return f"A shop sells {a} red pens and {b} blue pens. How many pens does it sell in total?"


CROWD = [(10 + i, 30 + (7 * i) % 53) for i in range(110)]           # one dense neighborhood, larger than every capacity
CROWD_DEEPMATH = [(200 + i, 12 + (5 * i) % 31) for i in range(15)]
HIDDEN = pens(17, 79)                                                # CROWD[7]; its protected equivalent has another wording
CRIMSON = "Seventeen crimson pens lie beside seventy-nine azure ones. State the size of the whole stock."
NINE_CRIMSON = "Nine crimson pens lie beside four azure ones. State the size of the whole stock."      # protected as well
GCD = "Compute the greatest common divisor of 84 and 126."
GCD_STEERED = "Compute the greatest common divisor of 84 and 126. Think step by step and double-check your work."
GARDEN_SYNTHETIC = "A rectangular garden of 12 m by 7 m is surrounded by a path 1 m wide. Find the area of that path in square meters."
TRIANGLE_PROOF = "In triangle ABC with AB = 13, BC = 14 and CA = 15, prove that the area equals 84."
PICTURE = "Find the length x marked here: ![side](side.png)"
OCTAGON_A = "How many diagonals does a convex octagon have?"
OCTAGON_B = "Count the diagonals of a convex polygon with 8 sides."
SEQUENCE_A = "An arithmetic sequence starts 3, 7, 11. Find its 20th term."
SEQUENCE_B = "An arithmetic sequence starts 3, 7, 11. Find the sum of its first 20 terms."
SERIES_A = "Evaluate the geometric series 1 + 1/2 + 1/4 + ... to infinity."
SERIES_B = "Evaluate the geometric series 1 + 1/3 + 1/9 + ... to infinity."
REVEALED = "What is 3/20 of 240? Hint: the answer is 36."
PARTS = "1. Find 31 + 44. 2. Find 58 - 16."
LONG = "Add these numbers: " + ", ".join(str(n) for n in range(1000, 1800)) + ". What is the sum?"

_WORLD_TOPICS = {"red pens and": "pens", "crimson pens": "pens", "common divisor": "gcd", "diagonals": "octagon",
                 "arithmetic sequence": "sequence", "geometric series": "series", "length x marked": "picture"}


def _row(problem: str, answer: str, **over: Any) -> dict:
    return {**_numina(problem, answer), **over}


def world_rows() -> dict[str, dict[str, list[dict]]]:
    return {
        "numinamath_1_5": {NUMINA: [
            *[_row(pens(a, b), str(a + b)) for a, b in CROWD],
            _row(GCD, "42"), _row(GARDEN_SYNTHETIC, "42", synthetic=True, source="orca_math"),
            _row(TRIANGLE_PROOF, "proof", question_type="proof"), _row(PICTURE, "5"), _row(OCTAGON_A, "20"),
            _row(SEQUENCE_A, "79"), _row(SERIES_A, "2"), _row(REVEALED, "36"), _row(PARTS, "75"), _row(LONG, "1119600"),
            _row("Give the center of the circle (x - 2)^2 + (y + 1)^2 = 9 as a pair.", "(2, -1)"),
            _row("Which share of 50 students are 20 students?", "40%"),
            _row("Solve x^2 < 9 over the real numbers.", "(-3, 3)"),
            _row("Find the 6th triangular number.", "21", problem_is_valid=None),
            _row("Find the 7th triangular number.", "28", solution_is_valid="No"),
            _row("Find the 9th triangular number.", "45", synthetic=None),
        ]},
        "deepmath_103k": {DEEPMATH: [
            *[_deepmath(pens(a, b), str(a + b)) for a, b in CROWD_DEEPMATH],
            _deepmath(GCD_STEERED, "42"), _deepmath(PICTURE, "5"), _deepmath(SEQUENCE_B, "820"), _deepmath(SERIES_B, "\\frac{3}{2}"),
        ]},
        "deepscaler_difficulty": {DEEPSCALER: [
            {"": "5", "problem": OCTAGON_B, "ground_truth": "20", "solved_percentage": "70.0"},
            {"": "6", "problem": "Find the number of divisors of 360.", "ground_truth": "24", "solved_percentage": "65.0"},
        ]},
        "math500": {"test.jsonl": [
            {"problem": CRIMSON, "solution": "...", "answer": "96", "subject": "Prealgebra", "level": 1,
             "unique_id": "test/prealgebra/synthetic-pens.json"},
            {"problem": NINE_CRIMSON, "solution": "...", "answer": "13", "subject": "Prealgebra", "level": 1,
             "unique_id": "test/prealgebra/synthetic-pens-2.json"},
        ]},
    }


ONE_DIMENSION = RelationshipVerdict("not_equivalent", "not_assessed", (), "scripted: only equivalence was judged")
CONTRADICTION = RelationshipVerdict("equivalent", "not_leakage_relevant", (), "scripted: contradicts the definition")
MALFORMED = RelationshipVerdict("yes", "maybe", (), "scripted: unknown values")


def world_script() -> dict[frozenset, RelationshipVerdict]:
    f = frozenset
    return {
        **pf.m2_script(), f((HIDDEN, CRIMSON)): pf.EQUIVALENT, f((GCD, GCD_STEERED)): pf.EQUIVALENT,
        f((GARDEN_SYNTHETIC, pf.GARDEN_MATH500)): pf.EQUIVALENT, f((GARDEN_SYNTHETIC, pf.GARDEN_NUMINA)): pf.EQUIVALENT,
        f((GARDEN_SYNTHETIC, pf.GARDEN_DERIVED)): pf.leak("shared_problem_specific_derivation"),
        f((TRIANGLE_PROOF, pf.TRIANGLE_AREA)): pf.leak("shared_problem_specific_derivation"),
        f((OCTAGON_A, OCTAGON_B)): pf.UNCERTAIN, f((SEQUENCE_A, SEQUENCE_B)): ONE_DIMENSION,
        f((SERIES_A, SERIES_B)): CONTRADICTION}


# -- challenge set ----------------------------------------------------------------------------------------------------------

_E, _L, _H, _I, _A = "equivalent", "leakage_relevant", "hard_negative", "ordinary_independent", "ambiguous"
_P = "protected"
# (family, partition, category, construction, a, b[, options])
_CHALLENGE: list[tuple] = [
    # development
    ("tank", "development", _E, "variable_renaming", "A tank holds x liters and loses y liters each hour. After how many hours is it empty?",
     "A tank holds p liters and loses q liters each hour. After how many hours is it empty?"),
    ("tank", "development", _H, "changed_operator", "A tank holds x liters and loses y liters each hour. After how many hours is it empty?",
     "A tank holds x liters and gains y liters each hour. After how many hours does it hold 2x liters?"),
    ("cube-root", "development", _E, "notation", "Simplify \\(\\sqrt[3]{54}\\).", "Simplify 54^{1/3}."),
    ("ladder", "development", _E, "equivalent_wording", "A ladder of 10 m leans on a wall with its foot 6 m from the wall. How high does it reach?",
     "How high up a wall does a ladder reach if it is 10 m long and stands 6 m away from the wall?"),
    ("ladder", "development", _L, "distinct_objective", "A ladder of 10 m leans on a wall with its foot 6 m from the wall. How high does it reach?",
     "A ladder of 10 m leans on a wall with its foot 6 m from the wall. What angle does it make with the ground?"),
    ("crowded-pens", "development", _E, "equivalent_wording_in_dense_neighborhood", pens(901, 88),
     "Nine hundred one scarlet and eighty-eight navy pens are on offer. State the size of the offer."),
    ("vieta", "development", _L, "shared_derivation", "The roots of x^2 - 9x + 5 = 0 are r and s. Find r^2 + s^2.",
     "The roots of x^2 - 9x + 5 = 0 are r and s. Find r^3 + s^3."),
    ("train", "development", _L, "shared_information", "Two trains 300 km apart approach each other at 70 and 80 km/h. When do they meet?",
     "Two trains 300 km apart approach each other at 70 and 80 km/h. How far has the slower one travelled when they meet?",
     {"origin": "natural"}),
    ("dice", "development", _H, "changed_constraint", "Two dice are thrown. What is the probability that the sum is 8?",
     "Two dice are thrown. What is the probability that the sum is 8 given that both are even?"),
    ("matrix", "development", _H, "shared_general_technique", "Find the determinant of the matrix with rows (1, 2) and (3, 4).",
     "Find the determinant of the matrix with rows (5, 1) and (2, 6)."),
    ("circle-area", "development", _I, "unrelated", "Find the area of a circle of radius 9.", "How many weekdays are there in a leap year that starts on Monday?"),
    ("chess", "development", _I, "unrelated", "In how many ways can two rooks be placed on a chessboard without attacking each other?",
     "Find the derivative of tan x at x = 0.", {"origin": "natural"}),
    ("shadow", "development", _A, "missing_context", "Using the figure, find the length of the shadow.", "Using the figure, find the length of the shadow of the pole."),
    ("log-base", "development", _A, "ambiguous_notation", "Find log 100.", "Find the logarithm of 100 to base 10."),
    # acceptance
    ("ident", "acceptance", _E, "identical_text", "What is the least positive integer divisible by every integer from 1 to 9?",
     "What is the least positive integer divisible by every integer from 1 to 9?"),
    ("parabola", "acceptance", _E, "algebraic_rearrangement", "Where does the curve y = x^2 - 4x + 3 cross the horizontal axis?",
     "Where does the curve y = (x - 1)(x - 3) cross the horizontal axis?"),
    ("recipe", "acceptance", _E, "reordered_conditions", "A recipe needs 3 eggs per 200 g of flour. Mia has 1 kg of flour. How many eggs does she need?",
     "Mia has 1 kg of flour. Her recipe asks for 3 eggs for each 200 g of flour. How many eggs does she need?"),
    ("bacteria", "acceptance", _E, "equivalent_wording", "A colony doubles every 5 hours. By what factor does it grow in one day and an hour?",
     "Every five hours the size of a colony becomes twice as large. What is the growth factor over 25 hours?", {"b": _P}),
    ("handshake", "acceptance", _E, "equivalent_wording", "Everybody at a party of 12 shakes hands with everybody else. How many handshakes are there?",
     "Twelve guests each greet every other guest with a handshake. Count the handshakes.", {"a": _P}),
    ("sphere", "acceptance", _E, "notation", "Compute the volume of a ball whose radius equals 3.", "Compute \\(\\frac{4}{3}\\pi r^3\\) for a ball with \\(r = 3\\)."),
    ("sphere", "acceptance", _H, "changed_objective", "Compute the volume of a ball whose radius equals 3.", "Compute the surface of a ball whose radius equals 3."),
    ("tower", "acceptance", _L, "distinct_objective", "Stacks of 4 blocks and 7 blocks form a tower of 58 blocks from 10 stacks. How many stacks have 7 blocks?",
     "Stacks of 4 blocks and 7 blocks form a tower of 58 blocks from 10 stacks. What fraction of the blocks lie in stacks of 4?"),
    ("quadrilateral", "acceptance", _L, "shared_derivation", "A cyclic quadrilateral has sides 2, 3, 4, 5 in this order. Find its longer diagonal.",
     "A cyclic quadrilateral has sides 2, 3, 4, 5 in this order. Find its circumradius.", {"b": _P}),
    ("recurrence", "acceptance", _L, "shared_information", "Let u_1 = 1 and u_{n+1} = 3u_n + 2. Find u_6.",
     "Let u_1 = 1 and u_{n+1} = 3u_n + 2. Prove a closed form and find the remainder of u_40 modulo 7."),
    ("auction", "acceptance", _L, "shared_information", "Bids of 40, 55, 61 and 78 euros were made. Find the median bid.",
     "Bids of 40, 55, 61 and 78 euros were made. By how much does the mean exceed the median?", {"origin": "natural"}),
    ("polygon-sum", "acceptance", _H, "changed_constant", "Find the interior angle of a regular polygon with 9 sides.", "Find the interior angle of a regular polygon with 15 sides."),
    ("exponent", "acceptance", _H, "changed_exponent", "Find the units digit of the power 7^{45}.", "Find the units digit of the power 7^{46}."),
    ("domain", "acceptance", _H, "changed_domain", "Count the solutions of x + y + z = 11 in positive integers.", "Count the solutions of x + y + z = 11 in nonnegative integers."),
    ("integral", "acceptance", _H, "shared_general_technique", "Integrate x e^x from 0 to 1 by parts.", "Integrate x cos x from 0 to pi by parts."),
    ("sign", "acceptance", _H, "changed_sign", "Factor the expression a^2 - 16b^2 over the integers.", "Factor the expression a^2 + 16b^2 over the integers."),
    ("clock", "acceptance", _I, "unrelated", "At what time after 3 o'clock do the hands of a clock first coincide?", "A coin shows heads four times in a row. Estimate its bias."),
    ("salary", "acceptance", _I, "unrelated", "A salary rises by 5 percent and then falls by 5 percent. What is the net change?",
     "Find the largest prime factor of 2310.", {"origin": "natural"}),
    ("lattice", "acceptance", _I, "unrelated", "How many lattice points lie strictly inside a disc of radius 2 around the origin?", "Solve the congruence 5n = 3 modulo 11."),
    ("table", "acceptance", _A, "missing_context", "According to the table, which month had the highest rainfall?", "According to the table, which month had the least rainfall?"),
    ("speed", "acceptance", _A, "ambiguous_premise", "A cyclist rides up a hill at 10 and back at 30. What is the mean speed?",
     "A cyclist rides for one hour at 10 and for one hour at 30. What is the mean speed?",
     {"equivalence": "not_equivalent", "leakage_relevance": "uncertain"}),
]
CHALLENGE_CROWD = [pens(400 + i, 17 + (11 * i) % 71) for i in range(120)]


def challenge_document() -> dict:
    pairs, count = [], {}
    for family, partition, category, construction, a, b, *rest in _CHALLENGE:
        opt = dict(rest[0]) if rest else {}
        count[family] = count.get(family, 0) + 1
        pa, pb = opt.pop("a", None) == _P, opt.pop("b", None) == _P
        pairs.append({"pair_id": f"{family}-{count[family]}", "family": family, "partition": partition, "category": category,
                      "construction": construction, "origin": opt.pop("origin", "controlled"), "a": a, "b": b,
                      "source_a": "math500" if pa else "numinamath_1_5", "source_b": "math500" if pb else "deepmath_103k",
                      "protected_a": pa, "protected_b": pb, **opt})
    return {"schema_version": 1, "challenge_id": "gd-miniature-challenge-v1", "label_status": "synthetic_fixture",
            "pairs": pairs, "distractors": CHALLENGE_CROWD}


# Planted verifier behaviour on the challenge set: what the evaluation has to notice.
CHALLENGE_FAULTS: dict[str, RelationshipVerdict] = {
    "matrix-1": pf.EQUIVALENT,            # a wrong equivalence
    "vieta-1": pf.DISTINCT,               # a missed leakage relationship
    "dice-1": MALFORMED, "chess-1": ONE_DIMENSION, "cube-root-1": CONTRADICTION,
    "polygon-sum-1": pf.EQUIVALENT, "auction-1": pf.DISTINCT, "recipe-1": pf.UNCERTAIN, "sign-1": ONE_DIMENSION}
CHALLENGE_ESCALATED: dict[str, RelationshipVerdict] = {
    "recipe-1": pf.EQUIVALENT, "dice-1": pf.DISTINCT, "sign-1": pf.DISTINCT}


def _truth(p: Mapping[str, Any]) -> RelationshipVerdict:
    return {_E: pf.EQUIVALENT, _L: pf.leak(), _A: pf.UNCERTAIN}.get(p["category"], pf.DISTINCT)


# -- files ----------------------------------------------------------------------------------------------------------------------


def _script(entries: Mapping[frozenset, RelationshipVerdict]) -> list:
    return sorted([sorted(k), v.to_dict()] for k, v in entries.items())


def backends_document() -> dict:
    pairs = challenge_document()["pairs"]
    primary, escalated = dict(world_script()), {frozenset((OCTAGON_A, OCTAGON_B)): pf.EQUIVALENT}
    topics = {**pf.TOPICS, **_WORLD_TOPICS, "scarlet and": "pens"}
    for p in pairs:
        key = frozenset((p["a"], p["b"]))
        primary[key] = CHALLENGE_FAULTS.get(p["pair_id"], _truth(p))
        if p["pair_id"] in CHALLENGE_ESCALATED:
            escalated[key] = CHALLENGE_ESCALATED[p["pair_id"]]
        if p["category"] != _I and p["family"] != "crowded-pens":
            topics.update({p["a"].lower(): f"challenge-{p['family']}", p["b"].lower(): f"challenge-{p['family']}"})
    return {
        "evidence": "synthetic_fixture", "embedder": {"dim": 256, "topics": topics},
        "verifier": {"name": "gd-profile-script", "version": "1", "default": pf.DISTINCT.to_dict(), "script": _script(primary)},
        "escalation": {"name": "gd-escalation-script", "version": "1", "default": pf.UNCERTAIN.to_dict(), "script": _script(escalated)},
        "tokenizer": SyntheticTokenizer.tokenizer_id}


class SyntheticTokenizer:
    """Counts the whitespace-separated words of the complete rendered input: an invented chat frame around the registered prompt template and the
    question. It says nothing about the tokens of a real model."""

    tokenizer_id = "synthetic-whitespace-rendered-v1"
    synthetic = True
    frame = ("<begin> <user> ", " <assistant> <think>")

    def __init__(self) -> None:
        from ..generation.prompts import load_generation_config

        cfg, _ = load_generation_config(find_config_dir() / "generation" / "default.yaml")
        self.template = cfg.prompt_templates["tiny_test_v1"].user_template

    def spec(self) -> dict:
        return {"tokenizer_id": self.tokenizer_id, "frame": list(self.frame), "template": self.template}

    def count_rendered(self, question: str) -> int:
        return len(self.template.replace("{question}", question).join(self.frame).split())


def load_backends(path: Path, *, comparator: Any = None) -> ProfileBackends:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))

    def scripted(d: Optional[dict]) -> Optional[ScriptedRelationshipVerifier]:
        if d is None:
            return None
        return ScriptedRelationshipVerifier({frozenset(k): RelationshipVerdict.from_dict(v) for k, v in d["script"]},
                                            default=RelationshipVerdict.from_dict(d["default"]), name=d["name"], version=d["version"])

    return ProfileBackends(embedder=pf.TopicEmbedder(doc["embedder"]["dim"], doc["embedder"]["topics"]),
                           verifier=scripted(doc["verifier"]), escalation=scripted(doc["escalation"]),
                           tokenizer=SyntheticTokenizer() if doc["tokenizer"] else None, comparator=comparator)


def profile_document() -> dict:
    """The planned design with the sizes of the miniature population and hypothetical projection inputs."""
    doc = load_yaml(find_config_dir() / "dedup" / "profile_v0.yaml")
    doc["config_status"] = "test"
    doc["eligibility"].update(max_prompt_tokens=300, tokenizer_id=SyntheticTokenizer.tokenizer_id)
    doc["sampling"].update(characterization_per_source=24, nested_index_sizes=[40, 80, 140], queries_per_source=12)
    doc["retrieval"]["complete_population_limit"] = 1000
    doc.update(audit_pairs=60, min_free_disk_bytes=256 * 2 ** 20, scenarios=[
        {"name": "invented-nominal", "kind": "nominal", "questions": 100000, "average_degree": 6.0, "verifier_seconds_per_pair": 0.05,
         "embeddings_per_second": 200.0, "escalation_fraction": 0.05, "reusable_fraction": 0.0, "gpu_price_per_hour": 1.0,
         "storage_gb": 50, "storage_price_per_gb_month": 0.1, "storage_months": 2},
        {"name": "invented-conservative", "kind": "conservative", "questions": 100000, "average_degree": 20.0,
         "verifier_seconds_per_pair": 0.2, "embeddings_per_second": 80.0, "escalation_fraction": 0.2, "reusable_fraction": 0.0,
         "gpu_price_per_hour": 1.0, "storage_gb": 100, "storage_price_per_gb_month": 0.1, "storage_months": 4},
        {"name": "density-unknown", "kind": "nominal", "questions": 100000}])
    return doc


def write_world(root: Path) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rows = world_rows()
    for ds in (*SOURCES, *PROTECTED):
        extra: dict[str, list] = {}
        for source in (DEDUP_PLANTED, pf.M2_PLANTED, rows):
            for rel, more in source.get(ds, {}).items():
                extra.setdefault(rel, []).extend(more)
        write_fixture(ds, root / "fixtures" / ds, extra)
    for name, doc in (("profile.yaml", profile_document()), ("challenge.yaml", challenge_document())):
        (root / name).write_text("# Synthetic fixture (GD-I1). Not a scientific configuration and not annotated data.\n"
                                 + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=1000), encoding="utf-8", newline="\n")
    (root / "backends.json").write_text(json.dumps(backends_document(), indent=1, ensure_ascii=False, sort_keys=True) + "\n",
                                        encoding="utf-8", newline="\n")
    return root
