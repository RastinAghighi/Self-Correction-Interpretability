"""GD-P1: acquisition of the approved files. OFFLINE / SYNTHETIC: a simulated publisher; no test may open a connection."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from selfcorr import cli
from selfcorr.config.registry import Registry
from selfcorr.data import access
from selfcorr.data import acquisition as A
from selfcorr.data.budget import DataBudget
from selfcorr.data.provision import MARKER, snapshot_problems
from selfcorr.errors import AccessBlockedError, BudgetExceededError, ConfigError, SafetyGateError, SourceRevisionError
from selfcorr.testing.guards import network_blocked

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "dedup" / "acquisition_v1.yaml"
# The approved list, written out a second time: (files, bytes, rows) of every source.
BY_HAND = {"numinamath_1_5": (3, 531_355_727, 896_215), "deepmath_103k": (10, 2_136_106_260, 103_022), "deepscaler_difficulty": (1, 10_934_764, 40_308),
           "omni_math": (1, 7_504_961, 4_428), "gsm8k": (2, 2_725_633, 8_792), "math500": (1, 446_564, 500), "matharena_final_answer": (1, 34_751, 139),
           "lemma": (1, 87_329_529, 88_904), "humanevalplus": (1, 2_902_210, 164), "tokenizer": (2, 9_087_551, None)}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """The guard of tests/conftest.py refuses every connection here. It is not patched again: a second patch could outlive it and reach later tests."""
    def deny(*a, **k):
        raise AssertionError("the real publisher was opened")

    assert network_blocked()
    monkeypatch.setattr(access, "HubSource", deny, raising=True)


@pytest.fixture(scope="module")
def registry():
    return Registry.load()


# -- the inventory (B1) ---------------------------------------------------------------------------------------------------------------------------------


def test_the_plan_is_complete_offline_and_needs_nothing(tmp_path):
    """A process in an empty directory in which every connection fails and the optional libraries cannot be imported."""
    code = ("import sys, socket\n"
            "def deny(*a, **k): raise SystemExit('network')\n"
            "socket.socket.connect = deny; socket.getaddrinfo = deny; socket.create_connection = deny\n"
            "for m in ('huggingface_hub', 'transformers', 'torch', 'pyarrow', 'tokenizers', 'numpy'): sys.modules[m] = None\n"
            "from selfcorr.cli import main\nsys.exit(main(['dedup', 'acquire', '--plan', '--json']))")
    env = {**{k: v for k, v in os.environ.items() if not k.startswith(("HF_", "SELFCORR_"))}, "PYTHONPATH": str(Path(A.__file__).resolve().parents[2]), "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8", timeout=100)
    assert p.returncode == 0, p.stderr
    d = json.loads(p.stdout)
    assert {i["id"]: (len(i["files"]), i["bytes"], i["expected_rows"] and sum(i["expected_rows"].values())) for i in d["items"]} == BY_HAND
    t = d["totals"]
    assert (t["all"]["files"], t["all"]["bytes"], t["datasets"]) == (23, 2_788_427_950, {"files": 21, "bytes": 2_779_340_399, "expected_rows": 1_142_472})
    assert t["discovery"] == {"files": 14, "bytes": 2_678_396_751, "expected_rows": 1_039_545} and t["protected"] == {"files": 7, "bytes": 100_943_648, "expected_rows": 102_927}
    assert d["payload_allowance_bytes"] == 3 * 1024 ** 3 and [i["id"] for i in d["items"]][0] == "numinamath_1_5" and list(tmp_path.iterdir()) == []


def test_terms_and_open_questions_stay_visible(registry):
    items = {i["id"]: i for i in A.describe(A.load_plan(registry))["items"]}
    assert "UNRESOLVED" in items["math500"]["terms"]["status"] and "MIT" in items["math500"]["provenance_note"] and items["math500"]["terms"]["licence_declared"] is None
    assert "GPT-4o" in items["deepmath_103k"]["provenance_note"] and "unconfirmed" in items["deepscaler_difficulty"]["provenance_note"]
    assert items["matharena_final_answer"]["terms"]["noncommercial"] and all(items[k]["kind"] == "protected" for k in ("lemma", "matharena_final_answer", "gsm8k"))
    paths = [f["path"] for i in items.values() for f in i["files"]]
    assert not [p for p in paths if "socratic" in p or p.endswith((".safetensors", "config.json")) and p != "tokenizer_config.json"]


@pytest.mark.parametrize("change, error, said", [
    (lambda d: d["discovery"]["numinamath_1_5"].update({"data/train-00000-of-00003.parquet": 195064201}), SafetyGateError, "not the approved one"),
    (lambda d: d.update(payload_allowance_bytes=4 * 1024 ** 3), SafetyGateError, "not the approved one"),
    (lambda d: d["protected"].pop("lemma"), ConfigError, "protected sources"),
    (lambda d: d["protected"]["gsm8k"].pop("main/train-00000-of-00001.parquet"), ConfigError, "no file"),
    (lambda d: d["protected"]["gsm8k"].update({"socratic/train-00000-of-00001.parquet": 5}), ConfigError, "0 registered splits"),
    (lambda d: d["discovery"].update(gsm8k=d["protected"].pop("gsm8k")), ConfigError, "not registered as a discovery"),
    (lambda d: d["discovery"]["deepmath_103k"].update({"data/train-*.parquet": 1}), ConfigError, "exact file"),
    (lambda d: d["discovery"]["deepmath_103k"].update({"data/../x": 1}), ConfigError, "exact file"),
    (lambda d: d["tokenizer"]["files"].update({"model.safetensors": 5}), ConfigError, "exactly"),
    (lambda d: d.update(rows={}), ConfigError, "registry")])
def test_a_changed_inventory_is_refused(tmp_path, registry, change, error, said):
    doc = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    change(doc)
    (tmp_path / "i.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(error, match=said):
        A.load_plan(registry, tmp_path / "i.yaml")


def test_a_registry_that_moved_on_is_not_the_approved_inventory(registry, monkeypatch):
    ds = registry.datasets["omni_math"]
    monkeypatch.setitem(registry.datasets, "omni_math", ds.model_copy(update={"source": ds.source.model_copy(update={"revision": "f" * 40})}))
    with pytest.raises(SafetyGateError, match="not the approved one"):
        A.load_plan(registry)


# -- the real transport, without a connection (EC4, B7) ----------------------------------------------------------------------------------------------------


def test_the_model_repository_is_open_for_two_files_only(monkeypatch, tmp_path):
    calls = []

    class Entry:
        def __init__(self, path, size, sha=None):
            self.path, self.size, self.blob_id, self.lfs = path, size, "b" * 40, None if sha is None else {"sha256": sha}

    class Api:
        def model_info(self, repo, revision, timeout):
            return type("I", (), {"sha": revision})()

        def list_repo_tree(self, repo, repo_type, revision, recursive):
            calls.append(repo_type)
            return [Entry("model-1.safetensors", 9, "a" * 64), Entry("tokenizer.json", 5, "c" * 64), Entry("tokenizer_config.json", 3)]

    hub = type("H", (), {"HfApi": Api, "HfFileSystem": lambda: None, "hf_hub_download": lambda *a, **k: calls.append((a, k))})
    monkeypatch.setattr(access, "_hub", lambda: (hub, None))
    source = REAL_HUB("a/b", "1" * 40, DataBudget(), repo_type="model", only=frozenset(A.TOKENIZER_FILES))
    assert source.verify_revision()["sha"] == "1" * 40
    by = {f.path: f for f in source.list_files()}
    assert (by["tokenizer.json"].sha256, by["tokenizer.json"].git_blob_sha1) == ("c" * 64, None) and by["tokenizer_config.json"].git_blob_sha1 == "b" * 40
    source.fetch("tokenizer.json", tmp_path)
    assert calls == ["model", (("a/b", "tokenizer.json"), {"repo_type": "model", "revision": "1" * 40, "local_dir": str(tmp_path)})]
    for go in (lambda: source.fetch("model-1.safetensors", tmp_path), lambda: source.open("tokenizer.json"), lambda: REAL_HUB("a/b", "1" * 40, DataBudget(), repo_type="model")):
        with pytest.raises(AccessBlockedError):
            go()


REAL_HUB = access.HubSource


# -- transfers from a simulated publisher (B2-B7) --------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    pytest.importorskip("pyarrow")
    from selfcorr.testing.acquisition_world import write_world

    return write_world(tmp_path_factory.mktemp("w"), 60)


class Desk:
    def __init__(self, built, root, registry):
        import shutil

        shutil.copytree(built, root / "w")
        self.world, self.data, self.registry = root / "w", root / "d", registry
        self.hub, self.plan = self.world / "hub", A.load_plan(registry, self.world / "inventory.yaml")
        self.total = sum(i.bytes for i in self.plan.items)

    def __call__(self, limit=None, only=None, authorize=True):
        from selfcorr.testing.acquisition_world import SimulatedPublisher

        return A.acquire(self.plan, self.registry, self.data, lambda i: SimulatedPublisher(self.hub, i.id), authorize=authorize,
                         max_payload_bytes=self.total if limit is None else limit, only=only)

    def publish(self, change):
        doc = json.loads((self.hub / "hub.json").read_text(encoding="utf-8"))
        change(doc)
        (self.hub / "hub.json").write_text(json.dumps(doc), encoding="utf-8")

    @property
    def asked(self):
        log = self.hub / "asked.log"
        return log.read_text(encoding="utf-8").splitlines() if log.exists() else []

    def place(self, name):
        return A.location(self.data, self.plan.item(name), self.registry)

    @property
    def files(self):
        return {p.relative_to(self.data).as_posix() for p in self.data.rglob("*") if p.is_file()} if self.data.exists() else set()


@pytest.fixture
def desk(built, tmp_path, registry):
    return Desk(built, tmp_path, registry)


def test_nobody_is_asked_without_permission_or_with_one_byte_too_little(desk):
    for kw, error in ((dict(authorize=False), SafetyGateError), (dict(limit=0), BudgetExceededError), (dict(limit=desk.total - 1), BudgetExceededError)):
        with pytest.raises(error):
            desk(**kw)
        assert desk.asked == [] and desk.files == set()
    r = desk(limit=desk.total)
    assert r["complete"] and r["transferred_payload_bytes"] == desk.total == r["expected_payload_bytes"] and r["measured_traffic_bytes"] is None
    n = len(desk.asked)
    again = desk(authorize=False, limit=0)                                          # everything is proven locally: no permission is needed and nobody is asked
    assert again["complete"] and (again["remaining_payload_bytes"], again["verified_existing_bytes"], len(desk.asked)) == (0, desk.total, n)


def test_the_allowance_of_the_inventory_is_never_exceeded(desk):
    desk.plan = A.AcquisitionPlan(desk.plan.inventory_id, True, desk.total - 1, desk.plan.items)
    with pytest.raises(BudgetExceededError, match=f"at most {desk.total - 1}"):
        desk(limit=10 ** 12)
    assert desk.asked == []


def _file(doc, name="omni_math", path="test.jsonl"):
    return doc[name]["files"][path]


@pytest.mark.parametrize("name, change, said", [
    ("gsm8k", lambda d: d["gsm8k"]["files"].update({"main/train-00001-of-00002.parquet": {"size": 5, "sha256": "a" * 64, "git_blob_sha1": None}}), "not in the inventory"),
    ("omni_math", lambda d: d["omni_math"].update(resolves_to="f" * 40), "resolved"),
    ("omni_math", lambda d: d["omni_math"].update(revision="f" * 40), "the source is not"),
    ("omni_math", lambda d: d["omni_math"].update(repo_id="other/copy"), "the source is not"),
    ("omni_math", lambda d: _file(d).update(size=_file(d)["size"] + 1), "bytes instead of"),
    ("omni_math", lambda d: d["omni_math"]["files"].pop("test.jsonl"), "is not published"),
    ("omni_math", lambda d: _file(d).update(git_blob_sha1=None), "nothing published identifies"),
    ("omni_math", lambda d: _file(d).update(git_blob_sha1="0" * 40), "git blob id"),
    ("lemma", lambda d: _file(d, "lemma", "data/train-00000-of-00001.parquet").update(sha256="0" * 64), "SHA-256"),
    ("tokenizer", lambda d: _file(d, "tokenizer", "tokenizer.json").update(sha256="0" * 64), "another digest than the registered")])
def test_what_is_not_the_approved_file_never_enters(desk, name, change, said):
    desk.publish(change)
    r = desk()
    assert not r["complete"] and r["results"][name]["status"] == "failed" and said in r["results"][name]["error"], r["results"][name]
    assert not desk.place(name).exists() and {k: v for k, v in r["state"].items() if v != "verified"} == {name: "missing"}       # every other part is finished
    if "digest" not in said and "SHA" not in said and "git blob" not in said:
        assert not [x for x in desk.asked if x.startswith(f"{name} file")]                                    # refused before one byte was transferred


def test_the_tokenizer_alone_brings_no_weights(desk):
    r = desk(only={"tokenizer"})
    assert r["complete"] and r["selected"] == ["tokenizer"] and {p.name for p in desk.place("tokenizer").iterdir()} == {*A.TOKENIZER_FILES, MARKER}
    assert [x for x in desk.asked if " file " in x] == [f"tokenizer file {f}" for f in A.TOKENIZER_FILES] and desk.data / "snapshots" not in list(desk.data.iterdir())


@pytest.mark.parametrize("state", ["kept", "partial"])
def test_after_an_interruption_only_what_is_proven_is_kept(desk, state):
    """deepmath: the first shard arrived, the second did not or in part. Neither is in the place of a finished dataset."""
    from selfcorr.testing.acquisition_world import SimulatedPublisher

    real, one, two = SimulatedPublisher.fetch, "data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"

    def fetch(self, path, directory):
        if path == two:
            if state == "partial":
                (Path(directory) / path).write_bytes((self.hub / self.name / path).read_bytes()[:-1])
            raise SourceRevisionError("the connection was lost")
        real(self, path, directory)

    SimulatedPublisher.fetch = fetch
    try:
        assert not desk(only={"deepmath_103k"})["complete"]
    finally:
        SimulatedPublisher.fetch = real
    assert not desk.place("deepmath_103k").exists() and A.local_state(desk.plan.item("deepmath_103k"), desk.plan, desk.place("deepmath_103k")).state == "missing"
    before = len(desk.asked)
    r = desk(only={"deepmath_103k"})["results"]["deepmath_103k"]
    assert (r["reused_files"], r["transferred_files"]) == ([one], [two]) and [x for x in desk.asked[before:] if " file " in x] == [f"deepmath_103k file {two}"]
    assert bool(list((desk.data / "staging").rglob("set-aside/*"))) == (state == "partial")                    # moved away and kept, never reused


@pytest.mark.parametrize("when", ["before the marker", "at the last step", "after a damaged target was moved"])
def test_an_interrupted_publication_transfers_nothing_twice(desk, when, monkeypatch):
    """The process ends, or Windows refuses a rename, after both shards arrived. The next run finds and compares them. One failure stops no other part."""
    import selfcorr.data.acquisition as M

    name, real = "deepmath_103k", Path.rename
    shards = {f.path for f in desk.plan.item(name).files}
    if when == "after a damaged target was moved":
        assert desk(only={name})["complete"]
        (desk.place(name) / "extra.txt").write_text("x", encoding="utf-8")
        first = M._published
        monkeypatch.setattr(M, "_published", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
        with pytest.raises(KeyboardInterrupt):
            desk(only={name})
        monkeypatch.setattr(M, "_published", first)
    elif when == "before the marker":
        first = M.atomic_write_json
        monkeypatch.setattr(M, "atomic_write_json", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
        with pytest.raises(KeyboardInterrupt):
            desk(only={name})
        monkeypatch.setattr(M, "atomic_write_json", first)
    else:
        def rename(self, target):
            if self.name.endswith(".incoming") and name in str(self) and "set-aside" not in str(target):
                raise PermissionError(13, "held open by another program")
            return real(self, target)

        monkeypatch.setattr(Path, "rename", rename)
        r = desk()
        monkeypatch.setattr(Path, "rename", real)
        assert r["results"][name]["status"] == "failed" and "PermissionError" in r["results"][name]["error"]
        assert [k for k, v in r["state"].items() if v != "verified"] == [name]
    assert not desk.place(name).exists()
    r = desk(only={name})["results"][name]
    assert set(r["reused_files"]) == shards and r["transferred_files"] == [] and desk_state(desk, name) == "verified"


@pytest.mark.parametrize("damage", ["content", "removed", "extra", "marker"])
def test_a_marker_never_stands_for_a_file(desk, damage):
    desk()
    place = desk.place("deepmath_103k")
    shard = place / "data" / "train-00001-of-00002.parquet"
    if damage == "content":
        raw = bytearray(shard.read_bytes())
        raw[50] ^= 1
        shard.write_bytes(bytes(raw))
    elif damage == "removed":
        shard.unlink()
    elif damage == "extra":
        (place / "data" / "train-00002-of-00002.parquet").write_bytes(b"x")
    else:
        (place / MARKER).write_text("{", encoding="utf-8")
    state = A.local_state(desk.plan.item("deepmath_103k"), desk.plan, place)
    assert state.state == "damaged" and state.problems
    if damage in ("content", "removed"):
        assert snapshot_problems(place)                                             # and the older commands see it as well
    with pytest.raises(SafetyGateError, match="unproven"):
        desk(authorize=False)
    before = len(desk.asked)
    r = desk()
    assert r["complete"] and r["results"]["numinamath_1_5"]["status"] == "already_verified"
    assert len([x for x in desk.asked[before:] if " file " in x]) == (1 if damage in ("content", "removed") else 0)     # the other bytes were still the published ones


def test_files_without_a_record_are_compared_and_not_trusted(desk):
    """Somebody copied the right files, or almost the right ones, to the final place."""
    from shutil import copytree

    for name in ("math500", "omni_math"):
        copytree(desk.hub / name, desk.place(name), ignore=lambda d, n: ["README.md"])
    bad = desk.place("omni_math") / "test.jsonl"
    bad.write_bytes(bad.read_bytes()[::-1])
    assert {desk_state(desk, n) for n in ("math500", "omni_math")} == {"unverified"}
    r = desk(only={"math500", "omni_math"})
    assert r["complete"] and r["results"]["math500"]["reused_files"] == ["test.jsonl"] and r["results"]["omni_math"]["transferred_files"] == ["test.jsonl"]


def desk_state(desk, name):
    return A.local_state(desk.plan.item(name), desk.plan, desk.place(name)).state


def test_a_link_is_no_file(desk, monkeypatch):
    desk(only={"math500"})
    real = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda p: p.name == "test.jsonl" or real(p))
    assert desk_state(desk, "math500") == "damaged"


def test_synthetic_and_approved_files_are_never_confused(desk, registry):
    desk()
    approved = A.load_plan(registry)
    with pytest.raises(SafetyGateError, match="never mixed"):
        A.survey(approved, registry, desk.data)
    ds = registry.datasets["math500"].source
    assert access.SnapshotSource(desk.place("math500"), ds.repo_id, ds.revision).origin == "fixture"


def test_the_command(desk, capsys, monkeypatch):
    """The entry point with its exit codes; the synthetic inventory cannot reach a real publisher, nor the approved one a simulated one."""
    from selfcorr.testing.acquisition_world import in_gib

    run = lambda *a: (cli.main(["dedup", "acquire", *map(str, a), "--json"]), capsys.readouterr())  # noqa: E731
    both = ["--inventory", desk.world / "inventory.yaml", "--fixtures", desk.hub, "--data-root", desk.data]
    assert run(*both[:2], "--plan")[0] == run("--plan", *both[2:4])[0] == run()[0] == run("--plan", "--only", "weights")[0] == 2
    assert run(*both)[0] == run(*both, "--authorize-download")[0] == run(*both, "--authorize-download", "--max-total-download-gb", in_gib(desk.total - 1))[0] == 3
    assert run("--data-root", desk.data)[0] == run("--data-root", desk.data, "--authorize-download", "--max-total-download-gb", "2.5")[0] == 3      # approved: refused before HubSource
    assert desk.asked == [] and run(*both, "--authorize-download", "--max-total-download-gb", "a lot")[0] == 2
    code, got = run(*both, "--authorize-download", "--max-total-download-gb", in_gib(desk.total))
    assert code == 0 and json.loads(got.out)["complete"] and run(*both, "--plan")[0] == 0
    desk.publish(lambda d: _file(d).update(size=1))
    (desk.place("omni_math") / "test.jsonl").unlink()
    assert run(*both, "--authorize-download", "--max-total-download-gb", "1")[0] == 6
    assert run("--data-root", Path(__file__).parent, "--plan")[0] == 2                  # inside the repository


def test_the_older_preparation_uses_no_changed_snapshot(desk, capsys):
    pytest.importorskip("math_verify")
    desk(only={"math500"})
    f = desk.place("math500") / "test.jsonl"
    f.write_bytes(f.read_bytes().replace(b"1", b"2", 1))
    code = cli.main(["dataset", "prepare", "math500", "--data-root", str(desk.data)])
    assert code == 2 and "no longer what was provisioned" in capsys.readouterr().err
