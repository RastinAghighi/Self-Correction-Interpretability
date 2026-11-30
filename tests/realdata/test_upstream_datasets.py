"""Authorized, bounded REAL-DATA integration suite. Never part of the default suite or routine CI.

Run explicitly (network on, Hugging Face offline variables unset):

    python -m pytest -m network tests/realdata -rs

Each test retrieves a bounded sample of actual upstream rows at the pinned revision (byte budget enforced) into a
temporary data root outside the repository, standardizes it and checks the result. Outcomes are reported
separately from fixture results. Inaccessible resources are reported as BLOCKED (skip with reason), never PASS.
"""

from __future__ import annotations

import os

import pytest

from selfcorr.data.access import HubSource
from selfcorr.data.budget import DataBudget, MiB
from selfcorr.data.pipeline import PrepareRequest, prepare
from selfcorr.data.store import iter_prepared_records, list_prepared
from selfcorr.errors import AccessBlockedError, DependencyUnavailableError

pytestmark = pytest.mark.network
HUB_DATASETS = ["numinamath_1_5", "deepmath_103k", "s1_full59k", "deepscaler_difficulty", "big_math_rl_verified",
                "mathscaleqa_2m", "openmathreasoning", "omni_math", "gsm8k", "math500", "matharena_final_answer", "lemma",
                "humanevalplus"]


@pytest.fixture(autouse=True)
def _online(monkeypatch):
    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(key, raising=False)


@pytest.mark.parametrize("ds_id", HUB_DATASETS)
def test_bounded_upstream_sample(registry, tmp_path, request, ds_id):
    ds = registry.datasets[ds_id]
    budget = DataBudget(max_download_bytes=200 * MiB, max_retries=2)
    verifier = None if ds_id == "humanevalplus" else request.getfixturevalue("answer_verifier")
    source = HubSource(ds.source.repo_id, ds.source.revision, budget)
    try:
        manifest = prepare(registry, PrepareRequest(dataset=ds_id, limit_per_split=25, strategy="spread", seed=0),
                           source=source, data_root=tmp_path, budget=budget, verifier=verifier)
    except AccessBlockedError as exc:
        if ds.source.gated and not os.environ.get("HF_TOKEN"):
            pytest.skip(f"BLOCKED (gated; user must accept terms and set HF_TOKEN): {str(exc)[:160]}")
        raise
    assert manifest.data_origin == "upstream" and manifest.revision_verified and not manifest.provenance.synthetic
    assert manifest.status == "complete" and manifest.downloaded_bytes <= budget.max_download_bytes
    records = list(iter_prepared_records(list_prepared(tmp_path, ds_id)[0]))
    assert len(records) == manifest.stats["records"] > 0
    assert all(r.source_revision == ds.source.revision and r.protected_evaluation is ds.protected for r in records)
    assert {r.generation_clearance for r in records} == {"protected_eval" if ds.protected else "not_cleared"}


def test_reasoning_gym_official_generation(registry, tmp_path):
    try:
        manifest = prepare(registry, PrepareRequest(dataset="reasoning_gym", limit_per_split=10), source=None,
                           data_root=tmp_path, budget=DataBudget())
    except DependencyUnavailableError as exc:
        pytest.skip(f"BLOCKED (platform): {str(exc)[:200]}")
    assert manifest.data_origin == "procedural" and manifest.stats["records"] > 0


def test_humanevalplus_matches_the_official_evalplus_release(registry, capsys):
    from selfcorr.cli import main

    assert main(["dataset", "parity", "humanevalplus", "--online", "--json"]) == 0
    import json

    result = json.loads(capsys.readouterr().out)
    assert result["port_items"] == result["official_items"] == 164
    assert result["only_in_port"] == [] and result["only_in_official"] == []
    # Mismatch counts are findings to report, not to hide; the test pins that the comparison ran on every task.
    assert set(result["mismatch_counts"]) == {"prompt", "entry_point", "canonical_solution"}
