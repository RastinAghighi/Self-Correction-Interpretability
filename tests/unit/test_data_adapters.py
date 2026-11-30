"""Every registered adapter on synthetic fixtures in the real upstream schema (offline; no network).

Expected outcomes follow the class definitions in selfcorr.data.eligibility and real behaviour observed on bounded
upstream samples in Stage 2. These are fixture results, reported separately from real-data integration results.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from selfcorr.data.access import FixtureSource
from selfcorr.data.budget import DataBudget
from selfcorr.data.pipeline import PrepareRequest, prepare
from selfcorr.data.store import iter_prepared_records, list_prepared
from selfcorr.testing.dataset_fixtures import PARQUET_DATASETS, ROWS, write_fixture

HF_DATASETS = sorted(ROWS)


def run_fixture(registry, ds_id: str, tmp_path: Path, verifier, **kw):
    src = write_fixture(ds_id, tmp_path / "src")
    data_root = tmp_path / "data"
    manifest = prepare(registry, PrepareRequest(dataset=ds_id, **kw), source=FixtureSource(src), data_root=data_root,
                       budget=DataBudget(), verifier=verifier)
    prepared = list_prepared(data_root, ds_id)[0]
    records = {r.source_reference.locator: r for r in iter_prepared_records(prepared)}
    return manifest, records


def _verifier_for(ds_id, request):
    if ds_id == "humanevalplus":
        return None
    return request.getfixturevalue("answer_verifier")


@pytest.mark.parametrize("ds_id", HF_DATASETS)
def test_every_adapter_standardizes_its_fixture(registry, tmp_path, request, ds_id):
    if ds_id in PARQUET_DATASETS:
        request.getfixturevalue("needs_pyarrow")
    manifest, records = run_fixture(registry, ds_id, tmp_path, _verifier_for(ds_id, request))
    ds = registry.datasets[ds_id]
    assert manifest.status == "complete" and manifest.data_origin == "fixture"
    assert manifest.provenance.synthetic and manifest.provenance.namespace == "test"
    assert manifest.research_clearance == ("protected_eval_only" if ds.protected else "not_cleared_pending_dedup")
    assert sum(manifest.counts.values()) == len(records) > 0
    for r in records.values():
        assert r.schema_version == 2 and r.dataset_role == ds.role
        assert r.protected_evaluation is ds.protected
        assert r.generation_clearance == ("protected_eval" if ds.protected else "not_cleared")
        assert r.split == "unassigned"  # research splits are never assigned before global dedup
        assert r.eligibility is not None and r.answer_check is not None
        assert r.eligibility.status == "accepted" or r.eligibility.reasons
        assert r.source_revision == ds.source.revision


def _by_suffix(records, suffix):
    return next(r for loc, r in records.items() if loc.endswith(suffix))


def test_numinamath_answer_kinds_sentinels_and_duplicates(registry, tmp_path, answer_verifier, needs_pyarrow):
    _, rec = run_fixture(registry, "numinamath_1_5", tmp_path, answer_verifier)
    assert _by_suffix(rec, "#0").eligibility.status == "accepted"
    proof = _by_suffix(rec, "#1")
    assert (proof.answer_check.status, proof.eligibility.status) == ("proof", "unsupported")
    assert "proposed_exclusion:unverifiable_answer" in proof.eligibility.flags
    notfound = _by_suffix(rec, "#2")
    assert notfound.reference_answer is None and notfound.eligibility.reasons == ["missing_reference_answer"]
    mcq = _by_suffix(rec, "#3")
    assert mcq.answer_check.status == "choice" and mcq.answer_check.parsed == "B"
    invalid = _by_suffix(rec, "#4")
    assert invalid.eligibility.status == "accepted" and "proposed_exclusion:invalid_problem" in invalid.eligibility.flags
    dup = _by_suffix(rec, "#5")
    assert "duplicate_question_text_within_dataset" in dup.eligibility.flags
    assert dup.question_sha256 == _by_suffix(rec, "#0").question_sha256 and dup.problem_id != _by_suffix(rec, "#0").problem_id
    missing_q = _by_suffix(rec, "#6")
    assert missing_q.eligibility.status == "rejected" and "missing_question" in missing_q.eligibility.reasons
    assert missing_q.question_sha256 is None


def test_s1_metadata_answers_and_protected_source_quarantine(registry, tmp_path, answer_verifier, needs_pyarrow):
    _, rec = run_fixture(registry, "s1_full59k", tmp_path, answer_verifier)
    assert _by_suffix(rec, "#0").reference_answer == "42"
    boxed = _by_suffix(rec, "#1")
    assert boxed.reference_answer == "1" and boxed.source_metadata["answer_origin"] == "solution.last_boxed"
    omni = _by_suffix(rec, "#2")
    assert omni.eligibility.status == "quarantined" and "exclusion:protected_omni_math" in omni.eligibility.reasons
    assert omni.generation_clearance == "not_cleared"  # quarantined AND not cleared; metadata tags are not dedup
    assert "malformed_metadata" in _by_suffix(rec, "#3").eligibility.reasons
    lsat = _by_suffix(rec, "#4")
    assert lsat.answer_check.method == "choice_letter" and lsat.eligibility.status == "unsupported"
    assert "proposed_exclusion:non_math" in lsat.eligibility.flags
    listed = _by_suffix(rec, "#5")
    assert listed.answer_check.status == "multiple_candidates" and listed.eligibility.status == "quarantined"


def test_deepmath_reference_traces_are_never_subject_traces(registry, tmp_path, answer_verifier, needs_pyarrow):
    _, rec = run_fixture(registry, "deepmath_103k", tmp_path, answer_verifier)
    traces = _by_suffix(rec, "#0").source_metadata["reference_traces"]
    assert traces["non_empty"] is None and traces["read"] == []  # skipped while sampling: unknown, not zero
    assert "NOT generated by the subject model" in traces["origin"]
    assert _by_suffix(rec, "#0").reference_solution is None  # traces are pointed to, never copied
    assert _by_suffix(rec, "#2").eligibility.reasons == ["reference_answer_unparseable_by_math_verify"]
    _, heavy = run_fixture(registry, "deepmath_103k", tmp_path / "heavy", answer_verifier, include_heavy_columns=True)
    assert _by_suffix(heavy, "#0").source_metadata["reference_traces"]["non_empty"] == 2


def test_deepscaler_csv_ids_multiline_and_disjunction(registry, tmp_path, answer_verifier):
    _, rec = run_fixture(registry, "deepscaler_difficulty", tmp_path, answer_verifier)
    assert sorted(r.original_row_id for r in rec.values()) == ["0", "1", "2"]
    assert _by_suffix(rec, "#1").question == "A multi-line\nproblem, with a comma."  # notation preserved
    assert _by_suffix(rec, "#2").answer_check.status == "multiple_candidates"
    assert all("upstream_contains_protected_source" in r.eligibility.flags for r in rec.values())


def test_mathscaleqa_extraction_and_ambiguity(registry, tmp_path, answer_verifier):
    _, rec = run_fixture(registry, "mathscaleqa_2m", tmp_path, answer_verifier)
    first = _by_suffix(rec, "#0")
    assert first.question.startswith("Tom has 3 apples") and first.reference_answer == "7 apples"
    assert first.eligibility.status == "accepted"
    assert {"model_generated_reference", "answer_extracted_from_model_completion"} <= set(first.eligibility.flags)
    ambiguous = _by_suffix(rec, "#1")
    assert ambiguous.eligibility.status == "quarantined"
    assert "ambiguous_extracted_reference_answer" in ambiguous.eligibility.reasons
    assert "malformed_prompt_template" in _by_suffix(rec, "#2").eligibility.reasons


def test_openmathreasoning_groups_solutions_into_one_problem(registry, tmp_path, answer_verifier, needs_pyarrow):
    manifest, rec = run_fixture(registry, "openmathreasoning", tmp_path, answer_verifier)
    by_q = {r.question: r for r in rec.values()}
    assert len(by_q) == len(rec) == 3  # 7 solution rows -> 3 unique problems
    easy = by_q["Find 2 + 4."]
    assert easy.source_metadata["rows_in_group"] == 4
    assert easy.source_metadata["rows_per_split"] == {"cot": 2, "tir": 1, "genselect": 1}
    assert easy.source_split is None and easy.original_row_id.startswith("problem-sha256:")
    disputed = by_q["A disputed problem."]
    assert disputed.answer_check.status == "conflicting" and disputed.eligibility.status == "quarantined"
    assert "reference_is_majority_vote" in disputed.eligibility.flags
    assert manifest.stats["groups"]["multi_row_groups"] == 2


def test_omni_math_protection_cannot_be_overridden_by_row_metadata(registry, tmp_path, answer_verifier):
    _, rec = run_fixture(registry, "omni_math", tmp_path, answer_verifier)
    first = _by_suffix(rec, "#0")  # fixture row carries "protected_evaluation": False
    assert first.protected_evaluation is True and first.generation_clearance == "protected_eval"
    assert "protected_evaluation" not in first.source_metadata
    assert _by_suffix(rec, "#1").eligibility.reasons == ["multiple_candidate_reference_answers"]
    assert _by_suffix(rec, "#2").eligibility.status == "unsupported"


def test_gsm8k_final_answer_and_malformed_reference(registry, tmp_path, answer_verifier, needs_pyarrow):
    _, rec = run_fixture(registry, "gsm8k", tmp_path, answer_verifier)
    train = {r.original_row_id: r for r in rec.values() if r.source_split == "train"}
    good = next(r for r in train.values() if r.question.startswith("Sam"))
    assert good.reference_answer == "5" and "#### 5" in good.reference_solution
    bad = next(r for r in train.values() if r.question.startswith("A malformed"))
    assert bad.eligibility.status == "rejected" and "malformed_reference_answer:no_####_marker" in bad.eligibility.reasons
    assert {r.source_split for r in rec.values()} == {"train", "test"}


def test_math500_matharena_ids_and_metadata(registry, tmp_path, answer_verifier, needs_pyarrow):
    _, m500 = run_fixture(registry, "math500", tmp_path / "a", answer_verifier)
    assert {r.original_row_id for r in m500.values()} == {"test/precalculus/synthetic-1.json", "test/algebra/synthetic-2.json"}
    assert all(r.difficulty is not None and r.difficulty_scale for r in m500.values())
    _, arena = run_fixture(registry, "matharena_final_answer", tmp_path / "b", answer_verifier)
    ids = sorted(r.original_row_id for r in arena.values())
    assert ids == ["aime/aime_2025#1", "hmmt/hmmt_feb_2025#1"]  # problem_idx alone collides across competitions
    assert len({r.problem_id for r in arena.values()}) == 2


def test_lemma_hidden_reference_and_corrupted_tail(registry, tmp_path, answer_verifier, needs_pyarrow):
    _, rec = run_fixture(registry, "lemma", tmp_path, answer_verifier)
    first = _by_suffix(rec, "#0")
    assert first.question == "Tom has 2 cats and 3 dogs. How many pets?" and first.reference_answer == "5"
    assert "hidden reference" in first.source_metadata["reference_solution_role"]
    assert _by_suffix(rec, "#1").eligibility.reasons == ["missing_reference_answer"]  # strict: no guessing


def test_humanevalplus_is_never_executed(registry, tmp_path, needs_pyarrow):
    _, rec = run_fixture(registry, "humanevalplus", tmp_path, None, include_heavy_columns=True)
    r = next(iter(rec.values()))
    assert r.original_row_id == "HumanEval/0" and r.answer_check.status == "requires_unit_tests"
    assert {"code_never_executed_in_stage2", "verified_by_unit_tests_in_sandbox"} <= set(r.eligibility.flags)
    assert len(r.source_metadata["test_sha256"]) == 64 and "test" not in r.source_metadata


def test_big_math_fixture_only_schema(registry, tmp_path, answer_verifier, needs_pyarrow):
    _, rec = run_fixture(registry, "big_math_rl_verified", tmp_path, answer_verifier)
    assert {r.eligibility.status for r in rec.values()} == {"accepted"}
    assert _by_suffix(rec, "#0").topic == ["Mathematics -> Algebra"] and _by_suffix(rec, "#1").difficulty is None


def test_stable_ids_across_repeated_processing_and_strategies(registry, tmp_path, answer_verifier, needs_pyarrow):
    _, a = run_fixture(registry, "numinamath_1_5", tmp_path / "a", answer_verifier)
    _, b = run_fixture(registry, "numinamath_1_5", tmp_path / "b", answer_verifier)
    assert {k: v.problem_id for k, v in a.items()} == {k: v.problem_id for k, v in b.items()}
    _, s1 = run_fixture(registry, "numinamath_1_5", tmp_path / "c", answer_verifier, strategy="spread", seed=3,
                        limit_per_split=4)
    _, s2 = run_fixture(registry, "numinamath_1_5", tmp_path / "d", answer_verifier, strategy="spread", seed=3,
                        limit_per_split=4)
    assert sorted(s1) == sorted(s2)  # same seed -> same rows
    for loc, r in s1.items():  # a row's id does not depend on how it was selected
        assert r.problem_id == a[loc].problem_id


def test_reasoning_gym_entry_conversion_uses_official_format(registry):
    from selfcorr.data.adapters import SourceUnit, get_adapter
    from selfcorr.testing.dataset_fixtures import REASONING_GYM_ENTRIES

    ds = registry.datasets["reasoning_gym"]
    adapter = get_adapter("reasoning_gym")
    unit = adapter.units(ds, "validation")[0]
    assert unit.split == "basic_arithmetic" and unit.fmt == "procedural"
    d = adapter.convert_entry(REASONING_GYM_ENTRIES[0], unit, f"{unit.path}#0", ds)
    assert d.answer == "7" and d.answer_kind == "task_scorer" and d.template_group == "reasoning_gym:basic_arithmetic"
    assert d.original_row_id.startswith("basic_arithmetic:") and d.original_row_id.endswith(":0")
    with pytest.raises(Exception, match="OPEN"):
        adapter.units(ds, "research")  # the research generator distribution is not chosen (D-045)
