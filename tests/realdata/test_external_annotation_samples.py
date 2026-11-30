"""Bounded real-sample checks of the Stage 5B external adapters (network; deselected by default).

Each test reads a small prefix of a pinned upstream file (HTTP range request, at most ~0.6 MB) into pytest's
temporary directory, converts the complete records it contains and checks provenance and label preservation.
Nothing is written into the repository and nothing is redistributed.
"""

from __future__ import annotations

import json
import urllib.request

import pytest

from selfcorr.annotation.external import AdapterContext, prm800k, processbench, reasoningflow
from selfcorr.annotation.external.common import load_resources
from selfcorr.testing.annotation_fixtures import provenance_record

pytestmark = pytest.mark.network
RES = load_resources()


def _range(url: str, nbytes: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{nbytes - 1}", "User-Agent": "selfcorr-tests"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read(nbytes)


def _complete_lines(data: bytes) -> bytes:
    return data[: data.rfind(b"\n") + 1]


def test_reasoningflow_test_split_prefix(tmp_path):
    d = RES["reasoningflow"]["data"]
    url = f"https://huggingface.co/datasets/jinulee-v/reasoningflow/resolve/{d['revision']}/{d['files']['test']['path']}"
    path = tmp_path / "test.jsonl"
    path.write_bytes(_complete_lines(_range(url, 400_000)))
    recs = list(reasoningflow.iter_records(AdapterContext.create(provenance_record()), path, "test"))
    assert recs and all(r.reasoning_text and r.segments for r in recs)
    assert {r.annotation_method for r in recs} <= {"human", "automatic"}
    for r in recs:
        assert all(r.segment_text(s.index) for s in r.segments)
        assert r.source.data_revision == d["revision"] and r.counts_toward_quotas is False


def test_processbench_gsm8k_file(tmp_path):
    d = RES["processbench"]["data"]
    url = f"https://huggingface.co/datasets/Qwen/ProcessBench/resolve/{d['revision']}/{d['files']['gsm8k']['path']}"
    raw = _range(url, d["files"]["gsm8k"]["size_bytes"])
    assert len(raw) == d["files"]["gsm8k"]["size_bytes"]
    path = tmp_path / "gsm8k.json"
    path.write_bytes(raw)
    ctx = AdapterContext.create(provenance_record())
    recs = list(processbench.iter_records(ctx, path, "gsm8k"))
    rows = json.loads(raw)
    assert len(recs) == len(rows) > 0
    labels = [next(lab.value for lab in r.source_labels if lab.label_id == "earliest_error") for r in recs]
    assert -1 in labels and any(v >= 0 for v in labels)          # both error and no-error cases preserved
    assert all(r.declared_protected_overlap == ["gsm8k"] for r in recs)
    assert [r.source.source_record_id for r in recs] == [x["id"] for x in rows]


def test_prm800k_phase1_test_prefix(tmp_path):
    d = RES["prm800k"]["data"]
    url = f"https://media.githubusercontent.com/media/openai/prm800k/{d['revision']}/{d['files']['phase1_test']['path']}"
    path = tmp_path / "phase1_test.jsonl"
    path.write_bytes(_complete_lines(_range(url, 300_000)))
    ctx = AdapterContext.create(provenance_record())
    recs = list(prm800k.iter_records(ctx, path, "phase1_test"))
    assert recs
    assert all("no reasoning path" in s["reason"] for s in ctx.skipped)       # reported, never silent
    for r in recs:
        assert r.annotation_method == "human" and r.declared_protected_overlap == ["math500"]
        assert any(lab.field == "rating" for lab in r.source_labels)
