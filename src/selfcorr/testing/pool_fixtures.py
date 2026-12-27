"""Synthetic fixtures for the M2 shared master pool (test-only; every record lives in the ``test`` namespace).

Contents:

* scripted two-dimensional verdicts (:data:`EQUIVALENT`, :data:`DISTINCT`, :func:`leak`, :data:`UNCERTAIN`);
* :class:`TopicEmbedder` - a deterministic test-only embedder that maps planted topic keywords to shared vectors so
  semantic retrieval of planted pairs is controlled (cosine ~0.9), everything else lexical;
* :data:`M2_PLANTED` and :func:`write_m2_fixtures` - planted scenarios written through the real dataset adapters
  (cross-source identity, paraphrase, distinct leakage-relevant questions, general similarity, protected equivalents
  and derivatives, conflicting references, uncertain verification);
* :func:`m2_verifier` - the scripted relationship verifier for those scenarios;
* test-only master-pool and research-role configurations (``config_status: test``; synthetic admissions);
* lifecycle partitions, pure-pool items and a historical slot-era cleaned run (for compatibility tests).

These fixtures establish runtime behaviour on explicit synthetic evidence. They say nothing about the empirical
accuracy of any judge, the recall of retrieval or real-data scale.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

from ..config.target_schema import MasterPoolConfig, ResearchRolesConfig, load_target_configs
from ..contracts.annotation_lifecycle import EvaluationPartition
from ..contracts.pool import SourceMembership
from ..dedup.master_pool import SourceItem
from ..dedup.relationships import RelationshipVerdict, ScriptedRelationshipVerifier
from ..storage.ids import problem_id
from .builders import SYNTHETIC_REVISION, provenance
from .dataset_fixtures import DEDUP_PLANTED, GARDEN, ROWS, _deepmath, _numina, write_fixture

EQUIVALENT = RelationshipVerdict("equivalent", "leakage_relevant", ("mathematical_equivalence",), "scripted: same task")
DISTINCT = RelationshipVerdict("not_equivalent", "not_leakage_relevant", (), "scripted: different, no leakage")
UNCERTAIN = RelationshipVerdict("uncertain", "uncertain", (), "scripted: abstain")


def leak(basis: str = "shared_distinctive_information_or_structure") -> RelationshipVerdict:
    return RelationshipVerdict("not_equivalent", "leakage_relevant", (basis,), "scripted: distinct but leakage-relevant")


# -- planted M2 scenarios -----------------------------------------------------------------------------------------

MARBLES = "A bag holds 6 red and 4 blue marbles. What fraction of the marbles are red?"
PRODUCT_A = "Multiply 12 by 15. What is the result?"
PRODUCT_B = "What number do you get when 12 is multiplied by 15?"
TRIANGLE_AREA = "In triangle ABC with AB = 13, BC = 14 and CA = 15, find the area of the triangle."
TRIANGLE_ALTITUDE = "In triangle ABC with AB = 13, BC = 14 and CA = 15, find the length of the altitude from A."
LINEAR_A = "Solve the linear equation 2x + 3 = 11 for x."
LINEAR_B = "Solve the linear equation 5x - 2 = 13 for x."
PRIMES = "How many prime numbers are less than 20?"
BANANA_A = "In how many distinct ways can the letters of BANANA be arranged?"
BANANA_B = "In how many distinct ways can the letters of BANANA be arranged if the two Ns are adjacent?"
GARDEN_DERIVED = ("A rectangular garden is 12 meters long and 7 meters wide. A path of uniform width 1 meter is built "
                  "around the outside of the garden. What is the perimeter of the outer edge of the path?")
CASE_SENSITIVE_A = "Let X be the set of integers from 1 to 10 and x = 3. How many elements of X exceed x?"
CASE_SENSITIVE_B = "Let x be the set of integers from 1 to 10 and X = 3. How many elements of x exceed X?"
GSM8K_TEST = "Lee reads 4 pages a day for 3 days. Pages?"
LEE_PARAPHRASE = "Each day Lee gets through 4 pages; after 3 days how many pages has Lee read?"
LEE_DISTINCT = "Lee owns 4 cats and 3 dogs. How many pets does Lee own?"
SAM = "Sam has 3 pens and gets 2 more. How many pens?"
# M2.1 (D-177): identical displayed text that depends on an absent figure: never an automatic identity
FIGURE = "As shown in the figure, the shaded region is bounded by two arcs. Find the area of the shaded region."
SAM_VARIANT = "  SAM has 3 pens and gets 2 more.   How many pens? "   # normalized-exact candidate only
GARDEN_NUMINA = GARDEN.format(ask="Find").replace("?", ".")
GARDEN_MATH500 = GARDEN.format(ask="What is")

M2_PLANTED: dict[str, dict[str, list[dict[str, Any]]]] = {
    "numinamath_1_5": {"data/train-00000-of-00001.parquet": [
        _numina(MARBLES, "3/5"),                 # identical text in DeepMath; equivalent answer forms
        _numina(PRODUCT_A, "180"),               # paraphrase of the DeepScaleR row
        _numina(TRIANGLE_AREA, "84"),            # distinct but leakage-relevant to the altitude question
        _numina(LINEAR_B, "3"),                  # shares only a standard procedure with LINEAR_A
        _numina(PRIMES, "8"),                    # identical text in DeepMath with a conflicting answer
        _numina(BANANA_B, "20"),                 # uncertain relationship to BANANA_A
        _numina(CASE_SENSITIVE_A, "7"),          # NFKC/lowercase collision with CASE_SENSITIVE_B
        _numina(FIGURE, "2"),                    # identical text in DeepMath, but the figure is absent (M2.1)
    ]},
    "deepmath_103k": {"data/train-00000-of-00001.parquet": [
        _deepmath(MARBLES, "\\frac{3}{5}"),
        _deepmath(TRIANGLE_ALTITUDE, "\\frac{168}{14}"),
        _deepmath(LINEAR_A, "4"),
        _deepmath(PRIMES, "7"),
        _deepmath(BANANA_A, "60"),
        _deepmath(GARDEN_DERIVED, "46"),         # derivative of the protected MATH-500 garden problem
        _deepmath(CASE_SENSITIVE_B, "7"),
        _deepmath(FIGURE, r"\pi - 2"),           # same words, possibly a different figure: candidate only
    ]},
    "deepscaler_difficulty": {"Qwen2.5-Math-7B--deepscaler--difficulty.csv": [
        {"": "4", "problem": PRODUCT_B, "ground_truth": "180", "solved_percentage": "80.0"},
    ]},
}

# Topic keywords whose texts share an embedding direction (semantic candidates by construction).
TOPICS = {"triangle abc": "triangle", "banana": "banana", "linear equation": "linear", "12 by 15": "product",
          "12 is multiplied": "product", "rectangular garden": "garden", "set of integers": "caseset",
          "lee": "lee"}


def write_m2_fixtures(root: Path, datasets: Sequence[str], *, planted: bool = True) -> Path:
    """Every dataset's base fixture plus the Stage 3 planted duplicates and (``planted``) the M2 scenarios."""
    root = Path(root)
    for ds_id in datasets:
        if ds_id not in ROWS:
            continue
        extra: dict[str, list] = {}
        for source in (DEDUP_PLANTED, M2_PLANTED if planted else {}):
            for rel, rows in source.get(ds_id, {}).items():
                extra.setdefault(rel, []).extend(rows)
        write_fixture(ds_id, root / ds_id, extra)
    return root


def m2_script() -> dict[frozenset, RelationshipVerdict]:
    return {
        frozenset((PRODUCT_A, PRODUCT_B)): EQUIVALENT,
        frozenset((TRIANGLE_AREA, TRIANGLE_ALTITUDE)): leak(),
        frozenset((LINEAR_A, LINEAR_B)): DISTINCT,
        frozenset((BANANA_A, BANANA_B)): UNCERTAIN,
        frozenset((GARDEN_DERIVED, GARDEN_MATH500)): leak("shared_problem_specific_derivation"),
        frozenset((GARDEN_DERIVED, GARDEN_NUMINA)): leak("shared_problem_specific_derivation"),
        frozenset((GARDEN_NUMINA, GARDEN_MATH500)): EQUIVALENT,
        frozenset((LEE_PARAPHRASE, GSM8K_TEST)): EQUIVALENT,
        frozenset((LEE_DISTINCT, GSM8K_TEST)): DISTINCT,
        frozenset((LEE_DISTINCT, LEE_PARAPHRASE)): DISTINCT,
        frozenset((CASE_SENSITIVE_A, CASE_SENSITIVE_B)): DISTINCT,
        frozenset((SAM_VARIANT, SAM)): EQUIVALENT,
    }


def m2_verifier(*, default: Optional[RelationshipVerdict] = DISTINCT, overrides: Optional[Mapping] = None,
                version: str = "1") -> ScriptedRelationshipVerifier:
    """Scripted verifier for the planted scenarios. ``default`` decides unscripted retrieved pairs (the fixture's
    explicit synthetic statement that they are distinct); ``None`` makes them abstain (uncertain)."""
    script = {**m2_script(), **dict(overrides or {})}
    return ScriptedRelationshipVerifier(script, default=default if default is not None else UNCERTAIN,
                                        name="m2-fixture-script", version=version)


class TopicEmbedder:
    """Deterministic test-only embedder: texts containing a planted topic keyword share that topic's direction
    (cosine about 0.9 with each other); every other text gets a lexical character-trigram vector."""

    test_only = True

    def __init__(self, dim: int = 256, topics: Optional[Mapping[str, str]] = None):
        self.dim, self.topics = dim, dict(topics if topics is not None else TOPICS)
        self.calls = 0

    def spec(self) -> dict:
        return {"backend": "topic-fixture", "dim": self.dim, "test_only": True,
                "topics": [list(x) for x in self.topics.items()]}      # in their order: the first one that a text contains decides

    def _lexical(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        t = " ".join(text.lower().split())
        for j in range(max(1, len(t) - 2)):
            v[zlib.crc32(t[j:j + 3].encode("utf-8")) % self.dim] += 1.0
        return v / max(float(np.linalg.norm(v)), 1e-12)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += 1
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            low = text.lower()
            topic = next((t for k, t in self.topics.items() if k in low), None)
            lex = self._lexical(text)
            out[i] = lex if topic is None else self._lexical("topic::" + topic) * 3.0 + lex
            out[i] /= max(float(np.linalg.norm(out[i])), 1e-12)
        return out


# -- test configurations ------------------------------------------------------------------------------------------


def pool_config_for_test(registry, *, admitted: Iterable[str], excluded: Iterable[str] = ()) -> MasterPoolConfig:
    """The draft inventory with synthetic test admissions (``config_status: test``; test namespace only)."""
    base = load_target_configs(registry.config_dir)["master_pool"].model_dump(mode="json")
    admitted, excluded = set(admitted), set(excluded)
    for s in base["sources"]:
        if s["dataset_id"] in admitted:
            s["admission"] = "admitted"
        elif s["dataset_id"] in excluded:
            s["admission"] = "excluded"
    base.update(config_status="test", runtime_status="active")
    return MasterPoolConfig.model_validate(base)


def roles_config_for_test(registry, sizes: Mapping[str, Optional[int]], *, seed: int = 7,
                      policy_id: str = "m2-test-allocation") -> ResearchRolesConfig:
    base = load_target_configs(registry.config_dir)["research_roles"].model_dump(mode="json")
    base.update(config_status="test", runtime_status="active")
    base["allocation"].update(policy_id=policy_id, method="seeded_group_hash", seed=seed, stratification_keys=None,
                              role_sizes={**base["allocation"]["role_sizes"], **dict(sizes)})
    return ResearchRolesConfig.model_validate(base)


# -- pure-pool helpers ----------------------------------------------------------------------------------------------


def item(dataset: str, row: str, text: str, *, answer: Optional[str] = None, protected: bool = False,
         answer_status: Optional[str] = "parsed", reliability: str = "source_reported") -> SourceItem:
    import hashlib

    m = SourceMembership(source_record_id=problem_id(dataset, SYNTHETIC_REVISION, "default", "train", row),
                         dataset_id=dataset, dataset_revision=SYNTHETIC_REVISION, source_config="default",
                         source_split="train", original_row_id=row,
                         question_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(), question_text=text,
                         reference_answer=answer, protected=protected)
    return SourceItem(m, answer_status if answer is not None else None, reliability)


def pool_provenance() -> dict:
    return provenance()


def partition(pid: str, entries: Sequence[tuple[str, str]], *, release_id: Optional[str] = None) -> EvaluationPartition:
    """``entries``: (canonical question id, lifecycle role) pairs attributed through ``source_ids``."""
    rows = [{"item_id": f"{pid}-{i}", "source_kind": "external", "source_ids": {"canonical_question_id": q},
             "problem_group": f"{pid}-group-{i}", "group_key_source": "exact_normalized", "role": role}
            for i, (q, role) in enumerate(entries)]
    return EvaluationPartition.model_validate({
        "partition_id": pid, "entries": rows,
        "near_duplicate_protection": "final_dedup_release" if release_id else "pending_global_dedup",
        "dedup_release_id": release_id, "provenance": provenance()})


# -- historical slot-era cleaned run (compatibility) ----------------------------------------------------------------


def historical_cleaned_run(data_root: Path, registry, *, release: str = "infrastructure_test",
                           run_id: str = "dedup-0123456789ab") -> Path:
    """A slot-era dedup run directory (``cleaned/<dataset>/`` exports, ``run.json`` without an engine id) exactly as the
    retired engine wrote it: used to show that historical outputs stay readable and publishable for inspection."""
    from ..contracts.io import write_jsonl
    from ..data.store import atomic_write_json, sha256_file
    from .builders import make_problem

    run = Path(data_root) / "dedup" / run_id
    rev = registry.datasets["deepmath_103k"].source.revision
    for ds in ("deepmath_103k",):
        recs = [make_problem(source_dataset=ds, source_revision=rev, original_row_id=str(i), question=f"What is {i} + 2?",
                             duplicate_group_id=f"dg_{i:016x}", split="train", generation_clearance="cleared",
                             eligibility={"status": "accepted"}) for i in range(3)]
        d = run / "cleaned" / ds
        write_jsonl(d / "shards" / "part-00000.jsonl", recs)
        (d / "exclusions.jsonl").write_text("", encoding="utf-8")
        shard = d / "shards" / "part-00000.jsonl"
        atomic_write_json(d / "manifest.json", {
            "schema": "cleaned_dataset", "schema_version": 2, "dataset_id": ds, "run_id": run_id,
            "release_id": f"{run_id}-jabcdef12", "release": release,
            "release_blockers": [] if release == "final" else ["historical fixture"], "records": 3,
            "splits": {"train": 3}, "exclusions_sha256": sha256_file(d / "exclusions.jsonl"),
            "license": registry.datasets[ds].license.model_dump(),
            "shards": [{"relpath": "shards/part-00000.jsonl", "sha256": sha256_file(shard), "records": 3}]})
    atomic_write_json(run / "run.json", {
        "run_id": run_id, "created_at": "2026-11-30T00:00:00+00:00", "namespace": "test", "inputs": [],
        "stages": {s: "done" for s in ("collect", "exact", "minhash", "embed", "knn", "judge", "resolve", "export")},
        "missing_discovery": {}, "release": {"final": release == "final", "blockers": ["historical fixture"]},
        "release_id": f"{run_id}-jabcdef12"})
    return run


def json_dump(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=str)
