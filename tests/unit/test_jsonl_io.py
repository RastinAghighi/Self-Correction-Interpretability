"""JSON Lines persistence: round trips, atomic writes, line-numbered errors, no silent overwrite."""

from __future__ import annotations

import json

import pytest

from selfcorr.contracts import GenerationTrace, ProblemRecord, read_jsonl, read_jsonl_collect, write_jsonl
from selfcorr.errors import SchemaError
from selfcorr.testing import builders as b


def test_round_trip_mixed_records(tmp_path):
    path = tmp_path / "records.jsonl"
    records = [b.make_problem(), b.make_trace(), b.make_annotation()]
    assert write_jsonl(path, records) == 3
    assert read_jsonl(path) == records
    assert b"\r\n" not in path.read_bytes()  # LF on every platform


def test_existing_artifacts_are_not_overwritten(tmp_path):
    path = tmp_path / "records.jsonl"
    write_jsonl(path, [b.make_problem()])
    with pytest.raises(FileExistsError):
        write_jsonl(path, [b.make_trace()])
    assert read_jsonl(path) == [b.make_problem()]
    write_jsonl(path, [b.make_trace()], overwrite=True)
    assert read_jsonl(path) == [b.make_trace()]


def test_failed_write_leaves_no_partial_file(tmp_path):
    path = tmp_path / "records.jsonl"
    with pytest.raises(SchemaError, match="not a Record"):
        write_jsonl(path, [b.make_problem(), {"schema_name": "problem"}])  # type: ignore[list-item]
    assert list(tmp_path.iterdir()) == []


def test_malformed_and_invalid_lines_are_reported_with_line_numbers(tmp_path):
    good = b.make_problem().to_json()
    missing = b.make_problem().to_dict()  # persisted form, so the error is about the missing field itself
    del missing["question"]
    path = tmp_path / "bad.jsonl"
    path.write_text("\n".join([good, "{not json", "", json.dumps(missing, default=str), good]) + "\n", encoding="utf-8")
    records, errors = read_jsonl_collect(path)
    assert len(records) == 2
    assert len(errors) == 2
    assert f"{path}:2: malformed JSON" in errors[0]
    assert f"{path}:4:" in errors[1] and "question" in errors[1]
    with pytest.raises(SchemaError, match=":2: malformed JSON"):
        read_jsonl(path)


def test_expected_record_type_is_enforced(tmp_path):
    path = tmp_path / "problems.jsonl"
    write_jsonl(path, [b.make_problem(), b.make_trace()])
    with pytest.raises(SchemaError, match=":2: expected a 'problem' record"):
        read_jsonl(path, expected=ProblemRecord)
    records, errors = read_jsonl_collect(path, expected=GenerationTrace)
    assert [type(r) for r in records] == [GenerationTrace] and len(errors) == 1
