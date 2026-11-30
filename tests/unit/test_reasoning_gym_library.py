"""Reasoning Gym through the official library. Runs where reasoning-gym imports (Linux CI / RunPod).

On Windows, reasoning-gym 0.1.25 pins pycosat==0.6.6, which is published as source only and needs a C compiler,
so these tests are skipped there with that reason (reported as BLOCKED, not PASS).
"""

from __future__ import annotations

import pytest

from selfcorr.data.budget import DataBudget
from selfcorr.data.pipeline import PrepareRequest, prepare
from selfcorr.data.store import iter_prepared_records, list_prepared

rg = pytest.importorskip("reasoning_gym", reason="BLOCKED here: reasoning-gym (pycosat) is not installable")


def _run(registry, root):
    prepare(registry, PrepareRequest(dataset="reasoning_gym", limit_per_split=5), source=None, data_root=root,
            budget=DataBudget())
    return list(iter_prepared_records(list_prepared(root, "reasoning_gym")[0]))


def test_generation_is_reproducible_and_scored_by_the_official_scorer(registry, tmp_path):
    a, b = _run(registry, tmp_path / "a"), _run(registry, tmp_path / "b")
    assert [(r.problem_id, r.question, r.reference_answer) for r in a] == \
        [(r.problem_id, r.question, r.reference_answer) for r in b]
    families = {r.template_group_id for r in a}
    assert len(families) == len(registry.datasets["reasoning_gym"].source.validation_generators)
    for r in a:
        assert r.answer_check.method == "task_scorer" and r.answer_check.verifier.startswith("reasoning-gym==")
        assert "score=1.0" in r.answer_check.detail  # the official scorer accepts its own reference answer


def test_different_seeds_give_different_items():
    one = rg.create_dataset("basic_arithmetic", size=5, seed=1)
    two = rg.create_dataset("basic_arithmetic", size=5, seed=2)
    assert [one[i]["question"] for i in range(5)] != [two[i]["question"] for i in range(5)]
