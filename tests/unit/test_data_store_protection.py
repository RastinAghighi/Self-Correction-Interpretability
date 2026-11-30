"""Cache integrity, interrupted processing and resume, revision isolation, protection bypass attempts, provisioning."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from selfcorr.contracts.io import read_jsonl, write_jsonl
from selfcorr.contracts.problem import ProblemRecord
from selfcorr.data.access import FixtureSource
from selfcorr.data.budget import DataBudget, check_free_disk
from selfcorr.data.dedup_interface import dedup_candidates
from selfcorr.data.pipeline import PrepareRequest, prepare
from selfcorr.data.provision import ProvisionPlan, execute_provision, plan_provision, verify_snapshot
from selfcorr.data.store import PreparedDir, iter_prepared_records, list_prepared, status_of, verify_shards
from selfcorr.data_cli import validate_prepared
from selfcorr.errors import BudgetExceededError, ConfigError, SafetyGateError, SchemaError
from selfcorr.testing.dataset_fixtures import write_fixture


def _prepare(registry, ds_id, tmp_path, verifier, *, data_root=None, **kw):
    src = write_fixture(ds_id, tmp_path / f"src-{ds_id}")
    data_root = data_root or tmp_path / "data"
    m = prepare(registry, PrepareRequest(dataset=ds_id, **kw), source=FixtureSource(src), data_root=data_root,
                budget=DataBudget(), verifier=verifier)
    return m, data_root


def test_interrupted_full_preparation_resumes_to_identical_output(registry, tmp_path, answer_verifier, needs_pyarrow):
    src = write_fixture("numinamath_1_5", tmp_path / "src")
    common = dict(dataset="numinamath_1_5", mode="full", limit_per_split=None, shard_size=2)

    reference_root = tmp_path / "reference"
    prepare(registry, PrepareRequest(**common), source=FixtureSource(src), data_root=reference_root,
            budget=DataBudget(), verifier=answer_verifier)
    expected = [r.to_json() for r in iter_prepared_records(list_prepared(reference_root, "numinamath_1_5")[0])]

    root = tmp_path / "interrupted"
    with pytest.raises(RuntimeError, match="simulated interruption"):
        prepare(registry, PrepareRequest(**common), source=FixtureSource(src), data_root=root, budget=DataBudget(),
                verifier=answer_verifier, crash_after_records=5)
    prepared = list_prepared(root, "numinamath_1_5")[0]
    assert not prepared.manifest.is_file()  # incomplete runs never look complete
    assert status_of(prepared)["manifest_status"].startswith("absent")
    with pytest.raises(ConfigError, match="--resume"):
        prepare(registry, PrepareRequest(**common), source=FixtureSource(src), data_root=root, budget=DataBudget(),
                verifier=answer_verifier)
    manifest = prepare(registry, PrepareRequest(**common, resume=True), source=FixtureSource(src), data_root=root,
                       budget=DataBudget(), verifier=answer_verifier)
    resumed = [r.to_json() for r in iter_prepared_records(prepared)]
    strip = lambda js: {k: v for k, v in json.loads(js).items() if k != "provenance"}  # noqa: E731
    assert [strip(x) for x in resumed] == [strip(x) for x in expected]  # no lost or duplicated records
    assert manifest.status == "complete" and not verify_shards(prepared, [s.model_dump() for s in manifest.shards])


def test_grouped_preparation_resumes_without_duplicate_groups(registry, tmp_path, answer_verifier, needs_pyarrow):
    src = write_fixture("openmathreasoning", tmp_path / "src")
    req = dict(dataset="openmathreasoning", mode="full", limit_per_split=None, shard_size=1)
    root = tmp_path / "data"
    with pytest.raises(RuntimeError):
        prepare(registry, PrepareRequest(**req), source=FixtureSource(src), data_root=root, budget=DataBudget(),
                verifier=answer_verifier, crash_after_records=2)
    prepare(registry, PrepareRequest(**req, resume=True), source=FixtureSource(src), data_root=root,
            budget=DataBudget(), verifier=answer_verifier)
    records = list(iter_prepared_records(list_prepared(root, "openmathreasoning")[0]))
    assert len(records) == len({r.problem_id for r in records}) == 3


def test_completed_runs_are_not_silently_rebuilt_and_refresh_never_deletes(registry, tmp_path, answer_verifier):
    _, root = _prepare(registry, "math500", tmp_path, answer_verifier)
    with pytest.raises(ConfigError, match="already exists"):
        _prepare(registry, "math500", tmp_path, answer_verifier, data_root=root)
    _prepare(registry, "math500", tmp_path, answer_verifier, data_root=root, refresh=True)
    base = root / "prepared" / "math500"
    superseded = [p for p in base.rglob("*") if ".superseded-" in p.name and p.is_dir()]
    assert len(superseded) == 1 and (superseded[0] / "manifest.json").is_file()  # renamed, not deleted


def test_cache_paths_isolate_revisions_and_adapter_versions(tmp_path):
    a = PreparedDir.for_run(tmp_path, "gsm8k", "a" * 40, "hf_gsm8k", "1", "full")
    b = PreparedDir.for_run(tmp_path, "gsm8k", "b" * 40, "hf_gsm8k", "1", "full")
    c = PreparedDir.for_run(tmp_path, "gsm8k", "a" * 40, "hf_gsm8k", "2", "full")
    assert len({a.path, b.path, c.path}) == 3


def test_tampered_shards_and_records_are_detected(registry, tmp_path, answer_verifier):
    _, root = _prepare(registry, "omni_math", tmp_path, answer_verifier)
    prepared = list_prepared(root, "omni_math")[0]
    assert validate_prepared(registry, prepared)["problems"] == []
    shard = next(prepared.shards.glob("*.jsonl"))
    rows = [json.loads(line) for line in shard.read_text(encoding="utf-8").splitlines()]
    rows[0]["protected_evaluation"] = False          # try to launder a protected record through the cache
    rows[0]["generation_clearance"] = "not_cleared"
    shard.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    problems = validate_prepared(registry, prepared)["problems"]
    assert any("checksum mismatch" in p for p in problems)
    assert any("implies a protected evaluation problem" in p for p in problems)  # reported, not a crash


def test_serialized_protected_record_cannot_be_reloaded_as_discovery(registry, tmp_path, answer_verifier):
    _, root = _prepare(registry, "omni_math", tmp_path, answer_verifier)
    record = next(iter(iter_prepared_records(list_prepared(root, "omni_math")[0])))
    data = record.to_dict()
    data.update(protected_evaluation=False, generation_clearance="not_cleared")
    with pytest.raises(Exception, match="implies a protected evaluation problem"):
        ProblemRecord.model_validate(data)  # the record's own role already contradicts the forgery
    data["dataset_role"] = None  # a forger who also strips the role passes record-level validation ...
    forged = ProblemRecord.model_validate(data)
    with pytest.raises(SchemaError, match="contradicts the registry"):
        list(dedup_candidates([forged], registry))  # ... but not the registry-derived checks used on reload/merge


def test_dedup_interface_derives_protection_from_the_registry(registry, tmp_path, answer_verifier, needs_pyarrow):
    _, root = _prepare(registry, "omni_math", tmp_path, answer_verifier)
    _, root = _prepare(registry, "s1_full59k", tmp_path, answer_verifier, data_root=root)
    records = [r for ds in ("omni_math", "s1_full59k") for r in iter_prepared_records(list_prepared(root, ds)[0])]
    cands = list(dedup_candidates(records, registry))
    assert {c.side for c in cands if c.dataset_id == "omni_math"} == {"protected"}
    assert {c.side for c in cands if c.dataset_id == "s1_full59k"} == {"discovery"}
    assert all(len(c.question_sha256) == 64 for c in cands)


def test_prepared_discovery_data_is_never_cleared_for_generation(registry, tmp_path, answer_verifier, needs_pyarrow):
    manifest, root = _prepare(registry, "s1_full59k", tmp_path, answer_verifier)
    assert manifest.research_clearance == "not_cleared_pending_dedup"
    records = list(iter_prepared_records(list_prepared(root, "s1_full59k")[0]))
    assert {r.generation_clearance for r in records} == {"not_cleared"}
    with pytest.raises(Exception, match="dedup gate"):
        ProblemRecord.model_validate({**records[0].to_dict(), "generation_clearance": "cleared"})


def test_disk_budget_is_enforced(tmp_path):
    with pytest.raises(BudgetExceededError, match="disk budget"):
        check_free_disk(tmp_path, 1, DataBudget(min_free_disk_bytes=10**18))


def test_atomic_writes_leave_no_partial_shard(tmp_path):
    target = tmp_path / "shards" / "part-00000.jsonl"
    with pytest.raises(Exception):
        write_jsonl(target, [object()])  # type: ignore[list-item]
    assert not target.exists() and not list((tmp_path / "shards").glob("*.tmp"))


def test_provisioning_plan_and_authorization(registry, tmp_path, needs_pyarrow):
    ds = registry.datasets["gsm8k"]
    src = FixtureSource(write_fixture("gsm8k", tmp_path / "src"))
    plan = plan_provision(ds, src, tmp_path / "data")
    assert [f["path"] for f in plan.files] == ["main/test-00000-of-00001.parquet", "main/train-00000-of-00001.parquet"]
    assert plan.total_bytes == sum(f["size"] for f in plan.files) and not plan.already_verified
    with pytest.raises(SafetyGateError, match="--authorize-download"):
        execute_provision(plan, authorize=False, max_download_bytes=None, budget=DataBudget())
    with pytest.raises(BudgetExceededError, match="exceed the authorized budget"):
        execute_provision(plan, authorize=True, max_download_bytes=10, budget=DataBudget())
    with pytest.raises(ConfigError, match="procedural"):
        plan_provision(registry.datasets["reasoning_gym"], src, tmp_path)


def test_snapshot_verification_detects_missing_resized_and_corrupted_files(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"abc")
    import hashlib

    good = {"path": "a.bin", "size": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
    assert verify_snapshot(tmp_path, [good]) == []
    assert verify_snapshot(tmp_path, [{**good, "path": "missing.bin"}]) == ["missing missing.bin"]
    assert "size mismatch" in verify_snapshot(tmp_path, [{**good, "size": 4}])[0]
    assert "sha256 mismatch" in verify_snapshot(tmp_path, [{**good, "sha256": "0" * 64}])[0]
    verified = ProvisionPlan("x", "a/b", "1" * 40, str(tmp_path), [good], 3, already_verified=True)
    assert execute_provision(verified, authorize=False, max_download_bytes=None, budget=DataBudget())["status"] == \
        "already_verified"  # an already verified snapshot is never downloaded again


def test_a_full_run_cannot_read_live_upstream(registry, tmp_path):
    pytest.importorskip("huggingface_hub")
    from selfcorr.data.access import HubSource

    src = HubSource("openai/gsm8k", registry.datasets["gsm8k"].source.revision, DataBudget())
    with pytest.raises(SafetyGateError, match="provisioned snapshot"):
        prepare(registry, PrepareRequest(dataset="gsm8k", mode="full", limit_per_split=None), source=src,
                data_root=tmp_path, budget=DataBudget())


def test_unknown_split_and_missing_files_are_explicit(registry, tmp_path, answer_verifier):
    src = write_fixture("math500", tmp_path / "src")
    with pytest.raises(ConfigError, match="unknown split"):
        prepare(registry, PrepareRequest(dataset="math500", splits=["validation"]), source=FixtureSource(src),
                data_root=tmp_path / "d1", budget=DataBudget(), verifier=answer_verifier)
    empty = tmp_path / "empty"
    empty.mkdir()
    from selfcorr.errors import SourceRevisionError

    with pytest.raises(SourceRevisionError, match="no file matches"):
        prepare(registry, PrepareRequest(dataset="math500"), source=FixtureSource(empty), data_root=tmp_path / "d2",
                budget=DataBudget(), verifier=answer_verifier)
