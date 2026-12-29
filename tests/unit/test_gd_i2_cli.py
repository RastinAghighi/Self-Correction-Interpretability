"""GD-I2 at the public entry points: ``selfcorr dedup v0``, its refusals and exit codes, and the end of silently cut inputs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

pytest.importorskip("numpy", reason="the V0 deduplication needs numpy")
pytest.importorskip("torch", reason="the V0 deduplication needs torch")

import numpy as np  # noqa: E402

from selfcorr.cli import main  # noqa: E402
from selfcorr.dedup.backends import OpenAIChatVerifier, SentenceTransformerEmbedder, UncutInputs  # noqa: E402
from selfcorr.dedup.relationships import OpenAIRelationshipVerifier  # noqa: E402
from selfcorr.errors import ConfigError, SafetyGateError  # noqa: E402
from selfcorr.testing import v0_world as W  # noqa: E402


@pytest.fixture
def cli(tmp_path, capsys):
    """(exit code, parsed output, messages) of one command; the inventory, settings and permissions are synthetic."""
    items = [W.item(W.question(f, m)) for f in (1, 2) for m in range(3)] + [W.item(W.question(2, 7), source="gsm8k"), W.item(W.question(9, 0), source="math500")]
    W.write_inventory(tmp_path / "i", items)
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(W.config().model_dump(mode="json")), encoding="utf-8")
    (tmp_path / "p.yaml").write_text(yaml.safe_dump(W.permission().model_dump(mode="json")), encoding="utf-8")

    def call(name, *argv, run="r"):
        base = ("--run", tmp_path / run, "--inventory", tmp_path / "i", "--config", tmp_path / "c.yaml") if name not in BARE else ()
        code = main(["dedup", "v0", name, *map(str, base), *map(str, argv), "--json"])
        got = capsys.readouterr()
        return code, json.loads(got.out) if got.out.strip().startswith("{") else None, got.err

    from selfcorr.dedup.v0.pipeline import Run
    from selfcorr.dedup.v0.scope import Inventory

    with Run(tmp_path / "r", Inventory(tmp_path / "i"), W.config(), create=True) as r:
        r.records(W.source(items))                                                   # the reading of acquired files is part of the demonstration
    call.root = tmp_path
    return call


BARE = ("plan", "design", "validate", "compare", "expansion", "pilot", "inventory", "demonstrate")


def test_the_workflow_through_the_command_line(cli):
    root = cli.root
    fixture, ev = ("--fixture-provider", root / "prov"), ("--evidence", root / "ev", "--campaign", "test-1", "--permissions", root / "p.yaml")
    assert cli("search")[0] != 0                                                     # nothing before its input
    code, _, err = cli("embed")
    assert code == 3 and "not acquired" in err
    assert cli("embed", "--fixture-embedder", "--stop-after", 1)[0] in (0, 6) and cli("embed", "--fixture-embedder")[0] == 0
    for s in ("search", "recover", "lexical", "pairs"):
        code, out, err = cli(s)
        assert code == 0, err
    code, plan, _ = cli("requests", *ev)
    assert code == 0 and plan["pairs"]["required"] > 0
    manifest, = cli("prepare", *ev, "--verifier", "small")[1]["manifests"]
    assert cli("submit", *ev, "--manifest", manifest)[0] == 3                        # no provider exists
    code, _, err = cli("submit", *ev, *fixture, "--manifest", manifest)
    assert code == 3 and "author" in err
    batch = cli("submit", *ev, *fixture, "--manifest", manifest, "--authorize-synthetic-test")[1]["id"]
    W.FakeProvider(root / "prov").finish()
    assert cli("inspect", *ev, *fixture)[0] == 0
    assert cli("import", *ev, *fixture, "--batch", batch, "--stop-after", 1)[0] == 6
    assert cli("import", *ev, *fixture, "--batch", batch)[0] == 0
    for name in ("middle", "large"):
        assert cli("prepare", *ev, "--verifier", name)[1]["manifests"] == []
    code, out, _ = cli("resolve", *ev)
    assert code == 0 and set(out["outcomes"]) == {"verified"} and out["spending"]["small"]["answers"] == plan["pairs"]["required"]
    assert cli("group", "--created-at", "2026-12-28")[0] == 2                        # a time without a zone
    assert cli("group")[0] == 0 and cli("blockers")[1] == {"blockers": []}
    code, rel, err = cli("release", "--to", root / "pub")
    assert code == 0, err
    assert rel["populations"]["retained"] == 3                                       # family 1; family 2 is related to a protected question
    code, seen, _ = cli("validate", rel["path"], "--inventory", root / "i")
    assert code == 0 and seen["compared_with_inventory"] and not seen["scientifically_approved"]
    assert cli("validate", rel["path"], "--require-scientific")[0] == 3
    assert cli("compare", rel["path"], rel["path"])[1]["unchanged"] == rel["populations"]["canonical_questions"]
    assert cli("release", "--to", root / "pub", "--previous", rel["path"])[0] == 2
    (root / "bad.json").write_text("{", encoding="utf-8")
    assert cli("release", "--to", root / "pub", "--previous", f"{rel['path']}={root / 'bad.json'}")[0] == 2
    assert cli("pilot", rel["path"], "--inventory", root / "i", "--questions", 1, "--draw")[1]["authorizes"] == []
    assert cli("expansion", root / "i", root / "i")[1]["counts"]["records_kept"] == 8
    assert cli("verify")[0] == 0 and all(s["finished"] for s in cli("status")[1]["stages"].values())
    f = Path(rel["path"]) / "retained.jsonl"
    f.write_bytes(f.read_bytes()[:-5])
    assert cli("validate", rel["path"])[0] not in (0, 6)


def test_an_interrupted_creation_can_be_repeated(tmp_path):
    from selfcorr.dedup.v0.state import State, holds_state

    args = ({"inventory": "x"}, {"one": {"thing": "a"}}, "CREATE TABLE IF NOT EXISTS thing (a INT);")
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / ".lock").write_bytes(b"")
    assert not holds_state(tmp_path / "s")
    State(tmp_path / "s", *args, create=True).close()
    assert holds_state(tmp_path / "s")
    with pytest.raises(SafetyGateError, match="exists already"):
        State(tmp_path / "s", *args, create=True)
    with State(tmp_path / "s", *args) as s:
        s.seal("one", "k")
        left = (tmp_path / "s" / "seals.json").read_bytes()
        s.reopen("one")
    (tmp_path / "s" / "seals.json").write_bytes(left)                                # the process ended before the seal file was written again
    with State(tmp_path / "s", *args) as s:
        assert s.verify() == {} and not s.done("one")


def test_a_prepared_manifest_can_be_given_up(cli):
    ev = ("--evidence", cli.root / "ev", "--campaign", "test-1", "--permissions", cli.root / "p.yaml")
    assert cli("embed", "--fixture-embedder")[0] == 0 and all(cli(s)[0] == 0 for s in ("search", "recover", "lexical", "pairs"))
    manifest, = cli("prepare", *ev, "--verifier", "small")[1]["manifests"]
    assert cli("retire", *ev, "--manifest", manifest)[1]["state"] == "retired" and cli("retire", *ev, "--manifest", manifest)[0] == 3
    again, = cli("prepare", *ev, "--verifier", "small")[1]["manifests"]
    assert again != manifest


def test_plan_and_design_change_nothing_and_authorize_nothing(cli):
    code, plan, _ = cli("plan", "--inventory", cli.root / "i", "--config", cli.root / "c.yaml", "--out", cli.root / "plan.json")
    assert code == 0 and json.loads((cli.root / "plan.json").read_text(encoding="utf-8")) == plan and plan["authorizes"] == []
    code, design, _ = cli("design", "--inventory", cli.root / "i", "--config", cli.root / "c.yaml", "--out", cli.root / "design.json")
    assert code == 0 and "rows" not in design["queries"] and json.loads((cli.root / "design.json").read_text(encoding="utf-8"))["queries"]["rows"]


def test_wrong_directories_and_foreign_inventories(cli, repo_root):
    assert cli("status", run="nothing")[0] in (2, 3)
    code, _, err = cli("plan", "--inventory", cli.root / "i", "--out", repo_root / "plan.json")
    assert code == 3 and "inside the repository" in err and not (repo_root / "plan.json").exists()
    shutil.rmtree(cli.root / "i")
    W.write_inventory(cli.root / "i", [W.item("one"), W.item("p", source="gsm8k")])
    code, _, err = cli("status")
    assert code != 0 and "inventory" in err


def test_the_shipped_permissions_allow_no_source_and_no_operation(repo_root):
    from selfcorr.dedup.v0.processing import load_external_processing

    p = load_external_processing(repo_root / "configs" / "dedup" / "external_processing.yaml")
    assert len(p.sources) == 7 and all(s.status == "unresolved" for s in p.sources.values())


# -- inputs are never cut -------------------------------------------------------------------------------------------------------------------------------------


class _Inner:
    test_only, closed = True, False

    def spec(self):
        return {"backend": "x"}

    def encode(self, texts):
        return np.ones((len(texts), 2), np.float32)

    def close(self):
        self.closed = True


def test_a_text_that_may_have_been_cut_is_refused():
    inner = _Inner()
    e = UncutInputs(inner, 10)
    assert e.encode(["a" * 9]).shape == (1, 2) and e.spec()["inputs_of_max_chars"] == "refused" and e.test_only
    with pytest.raises(SafetyGateError, match="1 questions .* nothing is cut silently"):
        e.encode(["a", "b" * 10])
    e.close()
    assert inner.closed


@pytest.mark.parametrize("kind", (OpenAIChatVerifier, OpenAIRelationshipVerifier))
def test_verifiers_send_complete_questions_or_nothing(kind, monkeypatch):
    from selfcorr.dedup import backends

    sent = []
    monkeypatch.setattr(backends, "_post_json", lambda url, payload, **kw: sent.append(payload) or {"choices": [{"message": {"content": "?"}}]})
    v = kind("http://127.0.0.1:9/v1", "m", max_chars=20)
    said = v._one(("a" * 21, "b"))
    assert not sent and "input_too_long" in str(said) and "uncertain" in str(said)
    v._one(("c" * 20, "d" * 20))
    text = json.dumps(sent)
    assert len(sent) == 1 and "c" * 20 in text and "d" * 20 in text and v.spec()["decoding"]["overlength"] == "refused, never cut"


def test_the_model_embedder_measures_tokens_and_never_cuts():
    e = SentenceTransformerEmbedder("m", max_seq_length=4)
    tokenizer = lambda texts, truncation, **kw: {"input_ids": [t.split() for t in texts]} if truncation is False else None  # noqa: E731
    e._refuse_overlength(tokenizer, ["a b c d"])
    with pytest.raises(ConfigError, match="1 inputs are longer than 4 tokens"):
        e._refuse_overlength(tokenizer, ["a b c d", "a b c d e"])
    assert SentenceTransformerEmbedder("m").max_seq_length == 8192 and e.spec()["overlength"] == "refused, never cut"
