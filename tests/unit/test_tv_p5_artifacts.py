"""TV-1-P5: the seven files of the model, expected, observed and verified, and what stays the same. OFFLINE / SYNTHETIC: a random-weight model
that this process writes in two shards; its digests are invented expectations of a test and say nothing about the real files."""

from __future__ import annotations

import hashlib
import json
import shutil

import pytest

from selfcorr.config.registry import Registry
from selfcorr.testing import tv_execution_world as W
from selfcorr.testing import tv_researcher_command as C
from selfcorr.validation.technical import artifacts as A
from selfcorr.validation.technical import workflow as WF
from selfcorr.validation.technical.preflight import take_inventory

SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
FIRST, SECOND = "7e6b24744354ef4ba547547cc758339090f46ba2da917845cfc69f7d4ded9edb", "19fb83b79bd0d06d49b7cf6f86b83f5183cd292aa2c028d633ca4fceac1ae742"


@pytest.fixture(scope="module")
def world(needs_models, tmp_path_factory):
    """The miniature with its weights in two shards, and the manifest that lists exactly these files as published."""
    from safetensors.torch import load_file, save_file

    w = W.SyntheticCampaign(tmp_path_factory.mktemp("p5a"))
    whole, template = load_file(w.model_dir / "model.safetensors"), w.tokenizer_dir / "chat_template.jinja"
    config = json.loads((w.tokenizer_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    (w.tokenizer_dir / "tokenizer_config.json").write_text(json.dumps({**config, "chat_template": template.read_text(encoding="utf-8")}), encoding="utf-8")
    for p in w.tokenizer_dir.iterdir():                # the real one has its template in the configuration, and no third file
        if p.name not in ("tokenizer.json", "tokenizer_config.json"):
            p.unlink()
    w.model_config = w.model_config.model_copy(update={"hf_repo": "invented/model", "revision": "a" * 40, "tokenizer_revision": "a" * 40, "parameters": sum(
        t.numel() for t in whole.values()), "tokenizer_files_sha256": {f.path: f.sha256 for f in take_inventory(w.tokenizer_dir).files}})
    names = sorted(whole)
    halves = names[:len(names) // 2], names[len(names) // 2:]
    for file, half in zip(SHARDS, halves):
        save_file({k: whole[k].clone() for k in half}, w.model_dir / file, metadata={"format": "pt"})
    (w.model_dir / "model.safetensors").unlink()
    (w.model_dir / A.INDEX).write_text(json.dumps({"metadata": {"total_size": sum(t.nbytes for t in whole.values())}, "weight_map": {
        k: f for f, half in zip(SHARDS, halves) for k in half}}), encoding="utf-8")
    if not (w.model_dir / "generation_config.json").exists():
        (w.model_dir / "generation_config.json").write_text("{}", encoding="utf-8")
    return w


def manifest(w, **over):
    seen = {f.path: f.sha256 for d in (w.model_dir, w.tokenizer_dir) for f in take_inventory(d).files}
    names = {**A.NAMES, "shard_1": SHARDS[0], "shard_2": SHARDS[1]}
    return A.ArtifactManifest.model_validate({
        "format": "tv-model-artifacts/1", "repository": w.model_config.hf_repo, "revision": w.model_config.revision, "parameters": w.model_config.parameters, "dtype": "BF16",
        "files": [{"role": k, "name": A.NAMES[k], "place": "tokenizer" if k.startswith("tokenizer") else "model", "sha256": seen[n], "git_blob_sha1": None,
                   "source": "invented for an offline test", **over.get(k, {})} for k, n in names.items()]})


def copy(w, tmp_path):
    out = tmp_path / "m", tmp_path / "t"
    for a, b in zip((w.model_dir, w.tokenizer_dir), out):
        shutil.copytree(a, b)
    return out


def verify(w, m, places):
    return A.verify_files(m, w.model_config, *places, w.manifest.prompt_template)


def test_the_published_files_are_verified_and_nothing_is_granted(world, tmp_path):
    r = verify(world, manifest(world), copy(world, tmp_path))
    assert r["verified"] and r["problems"] == [] and r["permits"] == [] and {x["state"] for x in r["files"]} == {"verified"} and len(r["files"]) == 7
    assert [x["name"] for x in r["files"] if x["role"].startswith("shard")] == list(SHARDS)


def test_a_first_observation_is_no_expectation(world, tmp_path):
    m = manifest(world, config={"sha256": None, "source": None})
    r = verify(world, m, copy(world, tmp_path))
    row = next(x for x in r["files"] if x["role"] == "config")
    assert not r["verified"] and row["state"] == "unresolved" and row["observed_sha256"] and "proves nothing" in "; ".join(r["problems"])
    raw = (world.model_dir / "config.json").read_bytes()
    blob = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()                 # the id that a repository lists for a small file
    assert verify(world, manifest(world, config={"sha256": None, "git_blob_sha1": blob}), (tmp_path / "m", tmp_path / "t"))["verified"]
    assert not verify(world, manifest(world, config={"sha256": None, "git_blob_sha1": "0" * 40}), (tmp_path / "m", tmp_path / "t"))["verified"]
    unseen = verify(world, manifest(world), (None, None))
    assert {x["state"] for x in unseen["files"]} == {"not observed"} and not unseen["verified"]


def _index(d, change):
    data = json.loads((d / A.INDEX).read_text(encoding="utf-8"))
    change(data["weight_map"])
    (d / A.INDEX).write_text(json.dumps(data), encoding="utf-8")


DAMAGE = {
    "missing": (lambda m, t: (m / "generation_config.json").unlink(), "generation_config: the file is missing"),
    "missing shard": (lambda m, t: (m / SHARDS[1]).unlink(), "shard_2: the file is missing"),
    "additional": (lambda m, t: (m / "README.md").write_text("x"), "do not belong to the model"),
    "additional tokenizer file": (lambda m, t: (t / "added_tokens.json").write_text("{}"), "do not belong to the model"),
    "tampered config": (lambda m, t: (m / "config.json").write_bytes((m / "config.json").read_bytes() + b" "), "config.json is not the published file"),
    "tampered shard": (lambda m, t: (m / SHARDS[0]).write_bytes((m / SHARDS[0]).read_bytes()[:-1] + b"\x7f"), "is not the published file"),
    "exchanged shards": (lambda m, t: ((m / SHARDS[0]).rename(m / "x"), (m / SHARDS[1]).rename(m / SHARDS[0]), (m / "x").rename(m / SHARDS[1])), "is not the published file"),
    "one shard": (lambda m, t: _index(m, lambda x: x.update({k: SHARDS[0] for k in x})), "exactly the two numbered shards"),
    "another numbering": (lambda m, t: _index(m, lambda x: x.update({k: v.replace("00002.", "00003.") for k, v in x.items()})), "exactly the two numbered shards"),
    "a path": (lambda m, t: _index(m, lambda x: x.update({k: "../" + v for k, v in x.items()})), "exactly the two numbered shards"),
    "tokenizer": (lambda m, t: (t / "tokenizer.json").write_bytes((t / "tokenizer.json").read_bytes() + b"\n"), "tokenizer.json is not the published file"),
    "wrong membership": (lambda m, t: _index(m, lambda x: x.update({min(x): SHARDS[1]})), "model files")}


@pytest.mark.parametrize("name", list(DAMAGE))
def test_every_other_set_of_files_is_refused(world, tmp_path, name):
    places = copy(world, tmp_path)
    m = manifest(world)
    DAMAGE[name][0](*places)
    r = verify(world, m, places)
    said = "; ".join(r["problems"])
    assert not r["verified"] and (DAMAGE[name][1] in said or name == "wrong membership"), said


def test_a_link_is_no_ordinary_file(world, tmp_path, monkeypatch):
    """A link may need a right that this computer does not give; then the answer of the system about the file is replaced."""
    m, places = manifest(world), copy(world, tmp_path)
    file, target = places[0] / SHARDS[0], tmp_path / "elsewhere"
    shutil.copyfile(file, target)
    try:
        file.unlink()
        file.symlink_to(target)
    except OSError:
        shutil.copyfile(target, file)
        real = type(file).is_symlink
        monkeypatch.setattr(type(file), "is_symlink", lambda p: p.name == SHARDS[0] or real(p))
    r = verify(world, m, places)
    assert not r["verified"] and "link" in "; ".join(r["problems"]), r["problems"]


def test_the_workflow_asks_for_the_published_files(world, tmp_path):
    """The same check inside ``prepare``: a file that nobody published keeps the manifest incomplete, whatever its structure is."""
    w = C.world(tmp_path, base=world, supervised=True)
    w.inputs.model_dir, w.inputs.tokenizer_dir = copy(world, tmp_path / "c")
    w.inputs.artifacts = manifest(world)
    good = w.prepare()
    assert "model files" not in good.report["missing"] and "tokenizer files" not in good.report["missing"], good.report["missing"]
    assert good.manifest.artifact_manifest_sha256 == w.inputs.artifacts.sha256
    (w.inputs.model_dir / "notes.txt").write_text("x")
    assert "do not belong" in w.prepare().report["missing"]["model files"]
    w.inputs.artifacts = manifest(world).model_copy(update={"revision": "b" * 40})
    assert "another revision" in w.prepare().report["missing"]["tokenizer files"]


def test_the_real_manifest_states_what_is_known_and_what_is_not():
    m, model = A.load_artifacts(), Registry.load().model("deepseek_r1_distill_llama_8b")
    by = {f.role: f for f in m.files}
    assert A.model_problems(m, model) == [] and (m.repository, m.revision) == ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "6a6f4aa4197940add57724a7707d069478df56b1")
    assert (by["shard_1"].sha256, by["shard_2"].sha256, m.parameters, m.dtype) == (FIRST, SECOND, 8_030_261_248, "BF16")
    assert all(f.expected for f in m.files) and all(by[k].sha256 is None and by[k].git_blob_sha1 for k in ("config", "generation_config", "index"))      # TV-1-P6, MD2
    assert by["shard_1"].name is None and by["shard_2"].name is None and all("observed" not in (f.source or "") or "not observed" in f.source for f in m.files)
    with pytest.raises(ValueError, match="names where"):
        A.ArtifactManifest.model_validate({**m.model_dump(mode="json"), "files": [{**f.model_dump(mode="json"), "source": None} for f in m.files]})


def test_the_command_reports_an_absent_model(tmp_path, capsys):
    code = C.command(None)(["verify-model", "--out", str(tmp_path / "o")])
    out = capsys.readouterr().out
    r = json.loads((tmp_path / "o" / "model_files.json").read_text(encoding="utf-8"))
    assert code == 1 and "NOT VERIFIED" in out and "UNRESOLVED" not in out and "local files: missing" in out and r["permits"] == []     # TV-1-P6: known, and nothing is there


def test_identities_and_work_are_what_they_were():
    """Recalculated from the frozen files, not from the readiness report."""
    from selfcorr.validation.technical import numerics as N
    from selfcorr.validation.technical import qualification as Q
    from selfcorr.validation.technical.inspection import smoke_references

    i = WF.tv1_inputs()
    counted = [c for c in i.plan.cases if c.phase == "TV-1" and c.counted]
    refs = smoke_references(i.plan)
    assert (len(i.cases), sum(c.sampled_tokens * c.runs for c in counted)) == (33, 580)
    assert [tuple(refs[k]) for k in ("regular", "conservative", "conservative_with_one_retry")] == [(56, 9430), (128, 21276), (256, 42552)]
    assert tuple(i.configuration.reference_limit) == (56_358, 153_761_574)
    assert i.configuration.sha256.startswith("3419692f") and i.plan.plan_sha256.startswith("504749bc")
    assert i.manifest.manifest_sha256 and N.LIMITS.sha256 and Q.PROCEDURE_SHA256 and i.policy.scope.numerical_policy_sha256 == N.LIMITS.sha256
    assert len(i.manifest.prompts) == 32
