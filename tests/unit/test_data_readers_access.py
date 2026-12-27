"""Format readers, byte metering, retries, error mapping and offline/online separation."""

from __future__ import annotations

import io
import json

import pytest

from selfcorr.data.access import FixtureSource, HubSource, SnapshotSource, _meter_file, scrub, with_retries
from selfcorr.data.budget import ByteMeter, DataBudget, parse_size
from selfcorr.data.readers import iter_csv, iter_jsonl, iter_lines
from selfcorr.errors import (
    AccessBlockedError,
    BudgetExceededError,
    DataAccessError,
    SchemaError,
    SourceRevisionError,
    UpstreamUnavailableError,
)


class CountingReader(io.BytesIO):
    """Records every read request size (stands in for a remote file's range requests)."""

    def __init__(self, data: bytes):
        super().__init__(data)
        self.requested = 0
        self.calls = 0

    def read(self, n=-1):
        out = super().read(n)
        self.requested += len(out)
        self.calls += 1
        return out


def test_line_reading_fetches_each_byte_once():
    """Regression: per-line remote reads re-fetched a whole block per line (MATH-500: 26 MB for a 0.45 MB file)."""
    data = b"".join(json.dumps({"i": i, "pad": "x" * 50}).encode() + b"\n" for i in range(5000))
    f = CountingReader(data)
    rows = list(iter_jsonl(f, "f.jsonl"))
    assert len(rows) == 5000 and f.requested == len(data)
    assert rows[1234][0] == "f.jsonl#1234" and rows[1234][1]["i"] == 1234


def test_jsonl_locators_limits_resume_and_malformed():
    data = b'{"a": 1}\n\n{"a": 2}\n{"a": 3}\n'
    assert [loc for loc, _ in iter_jsonl(io.BytesIO(data), "x")] == ["x#0", "x#1", "x#2"]  # blank lines skipped
    assert [r["a"] for _, r in iter_jsonl(io.BytesIO(data), "x", start_row=1, max_rows=1)] == [2]
    with pytest.raises(SchemaError, match="x#1: malformed JSON"):
        list(iter_jsonl(io.BytesIO(b'{"a": 1}\n{oops\n'), "x"))
    with pytest.raises(SchemaError, match="not an object"):
        list(iter_jsonl(io.BytesIO(b"[1, 2]\n"), "x"))
    assert list(iter_lines(io.BytesIO(b"no newline at end"))) == [b"no newline at end"]


def test_csv_quoted_newlines_and_empty_index_header():
    data = b',problem,ground_truth\n0,"two\nlines, comma",1\n1,plain,2\n'
    rows = list(iter_csv(io.BytesIO(data), "d.csv"))
    assert rows[0][1] == {"": "0", "problem": "two\nlines, comma", "ground_truth": "1"} and rows[1][0] == "d.csv#1"


def test_byte_meter_refuses_before_fetching():
    meter = ByteMeter(limit=100)
    meter.reserve(60, "a")
    with pytest.raises(BudgetExceededError, match="needs 50 bytes, 60 of 100"):
        meter.reserve(50, "b")
    assert meter.consumed == 60 and meter.requests == 1


def test_metered_remote_file_never_fetches_over_budget():
    fetched = []

    class Cache:
        def fetcher(self, start, end):
            fetched.append((start, end))
            return b"x" * (end - start)

    class Handle:
        cache = Cache()

    class Src:
        budget = DataBudget(max_retries=0)
        repo_id, revision = "r", "v"

    meter = ByteMeter(limit=1000)
    handle = _meter_file(Handle(), meter, "f", Src())
    assert len(handle.cache.fetcher(0, 600)) == 600
    with pytest.raises(BudgetExceededError):
        handle.cache.fetcher(600, 1200)
    assert fetched == [(0, 600)]  # the over-budget range was never requested


class _Resp:
    def __init__(self, code):
        self.status_code = code


class _HTTPError(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.response = _Resp(code)


def test_transient_errors_retry_a_bounded_number_of_times():
    calls = []

    def flaky():
        calls.append(1)
        raise _HTTPError(503)

    with pytest.raises(UpstreamUnavailableError):
        with_retries(flaky, budget=DataBudget(max_retries=2), repo_id="r", revision="v" * 12, sleep=lambda s: None)
    assert len(calls) == 3  # first attempt + 2 retries, then stop (never infinite)


def test_budget_refusals_inside_a_retried_call_are_never_retried_or_relabelled():
    """Regression: a BudgetExceededError raised inside a retried request (e.g. the metered fetcher) must surface as a
    budget refusal immediately, not be retried or relabelled as an upstream outage."""
    calls = []
    meter = ByteMeter(limit=10)

    def over_budget():
        calls.append(1)
        meter.reserve(100, "big range")

    with pytest.raises(BudgetExceededError):
        with_retries(over_budget, budget=DataBudget(max_retries=3), repo_id="r", revision="v" * 12,
                     sleep=lambda s: None)
    assert len(calls) == 1


def test_auth_failures_are_not_retried_and_are_explicit():
    calls = []

    def denied():
        calls.append(1)
        raise _HTTPError(401)

    with pytest.raises(AccessBlockedError, match="credentials"):
        with_retries(denied, budget=DataBudget(max_retries=5), repo_id="r", revision="v" * 12, sleep=lambda s: None)
    assert len(calls) == 1


def test_gated_repo_error_gives_actionable_message_without_token():
    pytest.importorskip("huggingface_hub")
    import httpx2
    from huggingface_hub.errors import GatedRepoError

    response = httpx2.Response(401, request=httpx2.Request("GET", "https://huggingface.co/datasets/x"))

    def gated():
        raise GatedRepoError("Access denied for token hf_abcdefghijklmnopqrstuvwxyz123", response=response)

    with pytest.raises(AccessBlockedError) as excinfo:
        with_retries(gated, budget=DataBudget(), repo_id="SynthLabsAI/Big-Math-RL-Verified", revision="c" * 40)
    message = str(excinfo.value)
    assert "accept its terms" in message.lower() and "HF_TOKEN" in message
    assert "hf_abcdefghijkl" not in message and "hf_***" in message


def test_token_scrubbing():
    assert scrub("token hf_ABCDEF1234567890xyz in url") == "token hf_*** in url"


def test_online_access_under_the_network_block_fails_without_fallback():
    """The default suite blocks sockets: live access must raise, never return substitute data."""
    pytest.importorskip("huggingface_hub")
    src = HubSource("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", DataBudget(max_retries=0))
    with pytest.raises(DataAccessError):
        src.verify_revision()
    assert src.meter.consumed == 0


def test_hub_source_never_reaches_model_weights():
    """Datasets only, but for the two tokenizer files of the approved acquisition (GD-P1): no caller can name another file of a model repository."""
    import inspect

    import selfcorr.data.provision as provision

    for only in (None, frozenset(), frozenset({"config.json"}), frozenset({"tokenizer.json", "model-00001-of-000002.safetensors"})):
        with pytest.raises(AccessBlockedError, match="tokenizer_config.json"):
            HubSource("a/b", "1" * 40, DataBudget(), repo_type="model", only=only)
    text = inspect.getsource(provision)
    assert "model_info" not in text and "hf_hub_download" not in text
    assert 'repo_type="dataset"' in inspect.getsource(provision)  # snapshot downloads are dataset repos only


def test_snapshot_marker_must_match_the_pinned_revision(tmp_path):
    (tmp_path / ".selfcorr_snapshot.json").write_text(json.dumps({"repo_id": "a/b", "revision": "1" * 40}))
    with pytest.raises(SourceRevisionError, match="expected a/b@" + "2" * 40):
        SnapshotSource(tmp_path, "a/b", "2" * 40)
    assert SnapshotSource(tmp_path, "a/b", "1" * 40).origin == "upstream_snapshot"


def test_fixture_source_cannot_escape_its_root(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    src = FixtureSource(tmp_path)
    assert [f.path for f in src.list_files()] == ["a.txt"] and src.origin == "fixture"
    with pytest.raises(SourceRevisionError, match="escapes"):
        src.open("../outside.txt")


def test_size_parsing():
    assert parse_size("64MB") == 64 * 2**20 and parse_size("1.5GB") == int(1.5 * 2**30) and parse_size("2048") == 2048
