"""Stable artifact identifiers. Golden values were computed independently with sha256sum over the canonical JSON."""

from __future__ import annotations

import math
from datetime import datetime, timezone

import pytest

from selfcorr.errors import SchemaError
from selfcorr.storage.ids import (
    RUN_ID_RE,
    artifact_id,
    canonical_json,
    new_run_id,
    parse_artifact_id,
    problem_id,
    trace_id,
)

SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 0, "max_new_tokens": 32768}


def test_golden_artifact_id():
    # printf '%s' '{"kind":"problem","payload":{"a":"x","b":1}}' | sha256sum -> 54f5646f5f30fccfe4041c79...
    assert canonical_json({"kind": "problem", "payload": {"b": 1, "a": "x"}}) == '{"kind":"problem","payload":{"a":"x","b":1}}'
    assert artifact_id("problem", {"b": 1, "a": "x"}) == "prob_54f5646f5f30fccfe4041c79"


def test_golden_problem_id():
    pid = problem_id("deepmath_103k", "5cf055d1fe3d7a2eb19719ac020211469736ae44", "default", "train", "17")
    assert pid == "prob_2c5b90599512657f009c602e"
    # Integer row ids are normalized to strings, so 17 and "17" name the same problem.
    assert problem_id("deepmath_103k", "5cf055d1fe3d7a2eb19719ac020211469736ae44", "default", "train", 17) == pid


def test_key_order_does_not_matter_but_content_does():
    assert artifact_id("trace", {"a": 1, "b": [1, 2]}) == artifact_id("trace", {"b": [1, 2], "a": 1})
    assert artifact_id("trace", {"a": 1}) != artifact_id("trace", {"a": 2})
    assert artifact_id("trace", {"a": [1, 2]}) != artifact_id("trace", {"a": [2, 1]})


def test_kind_is_part_of_the_hash():
    a, b = artifact_id("probe", {"x": 1}), artifact_id("direction", {"x": 1})
    assert a.split("_", 1)[1] != b.split("_", 1)[1]


def test_trace_ids_distinguish_seed_sample_and_revision():
    pid = problem_id("gsm8k", "a" * 40, "main", "train", "0")
    base = trace_id(pid, "b" * 40, "tmpl-v1", SAMPLING, 1, 0)
    assert base == trace_id(pid, "b" * 40, "tmpl-v1", dict(reversed(list(SAMPLING.items()))), 1, 0)
    variants = {
        trace_id(pid, "b" * 40, "tmpl-v1", SAMPLING, 2, 0),
        trace_id(pid, "b" * 40, "tmpl-v1", SAMPLING, 1, 1),
        trace_id(pid, "c" * 40, "tmpl-v1", SAMPLING, 1, 0),
        trace_id(pid, "b" * 40, "tmpl-v2", SAMPLING, 1, 0),
        trace_id(pid, "b" * 40, "tmpl-v1", {**SAMPLING, "temperature": 0.7}, 1, 0),
    }
    assert base not in variants and len(variants) == 5


@pytest.mark.parametrize("bad", [{"x": math.nan}, {"x": math.inf}, {1: "int key"}, {"x": {1, 2}}, {"x": object()}])
def test_non_canonical_payloads_are_rejected(bad):
    with pytest.raises(SchemaError):
        artifact_id("problem", bad)


def test_unknown_kind_is_rejected():
    with pytest.raises(SchemaError, match="unknown artifact kind"):
        artifact_id("weights", {})


def test_parse_round_trip_and_malformed_ids():
    pid = artifact_id("annotation", {"t": 1})
    kind, digest = parse_artifact_id(pid)
    assert kind == "annotation" and pid.endswith(digest)
    for bad in ("ann_123", "ANN_" + "0" * 24, "zzz_" + "0" * 24, "prob-" + "0" * 24, "prob_" + "g" * 24):
        with pytest.raises(SchemaError):
            parse_artifact_id(bad)


def test_run_ids():
    digest = "e" * 64
    when = datetime(2026, 11, 26, 12, 30, 5, tzinfo=timezone.utc)
    rid = new_run_id(digest, when)
    assert RUN_ID_RE.match(rid) and rid.startswith("run_20261126T123005Z_eeeeeeee_")
    assert new_run_id(digest, when) != rid  # random suffix: two runs never collide by construction
    with pytest.raises(SchemaError, match="timezone-aware"):
        new_run_id(digest, datetime(2026, 1, 1))
    with pytest.raises(SchemaError, match="SHA-256"):
        new_run_id("not-a-digest", when)
