"""TV-1-P6: the published identities, the dependencies of the H200, and what the preparation costs before any execution. OFFLINE / SYNTHETIC: random-weight
model with invented digests, simulated answers of a provider. The commands, the workflow and the ledger are the production code.

800 cents an hour is the ceiling of an H200: an unused supervised allocation can cost 600 cents of the 700 of TV-1. Expected amounts are written out by hand."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from packaging.requirements import Requirement

import test_tv_p5_artifacts as F
import test_tv_p5_supervised as T
from selfcorr.errors import SchemaError
from selfcorr.testing import tv_researcher_command as C
from selfcorr.testing import tv_runpod_world as V
from selfcorr.validation.technical import artifacts as A
from selfcorr.validation.technical import workflow as WF

base, gate, desk, world, refused = T.base, T.gate, T.desk, F.world, T.refused
ROOT = Path(__file__).resolve().parents[2]
SMALL = {"config": ("cccf055d6f8f210387a248c91dc40e0c7a4bafab", 826), "generation_config": ("b0334803c2c033a8276ccec19455277343e0b5d3", 181),
         "index": ("a280ed71c93ae808a4fde848adcbee94fe5ee3d4", 24_240)}
SIX = ("model-00001-of-000002.safetensors", "model-00002-of-000002.safetensors")


# -- the specification and the local files (MD1-MD8; A1-A4) ------------------------------------------------------------------------------------


def test_the_specification_is_complete_and_describes_no_local_file():
    m = A.load_artifacts()
    by = {f.role: f for f in m.files}
    assert {k: (by[k].git_blob_sha1, by[k].size_bytes) for k in SMALL} == SMALL and all(by[k].sha256 is None and "TV-1-P6-D1" in by[k].source and
                                                                                       m.revision in by[k].source for k in SMALL)
    assert [by[k].size_bytes for k in ("shard_1", "shard_2", "tokenizer", "tokenizer_config")] == [8_667_826_246, 7_392_730_108, 9_084_480, 3_071]
    assert sum(f.size_bytes for f in m.files) == 16_069_669_152 and by["shard_1"].name is by["shard_2"].name is None
    r = A.verify_files(m, WF.tv1_inputs().model_config, None, None, "deepseek_r1_math_v1")
    assert (r["specification"], r["local"], r["verified"]) == ("established", "missing", False)


def test_a_blob_id_is_not_the_digest_of_the_raw_file(tmp_path):
    (tmp_path / "x").write_bytes(b"hello\n")                                       # `git hash-object` of these six bytes is known everywhere
    assert A._blob(tmp_path / "x") == "ce013625030ba8dba906f756967f9e9ca394464a" != hashlib.sha1(b"hello\n").hexdigest()


def six_digits(w, tmp_path):
    """The layout of the publisher: five digits for the shard, six for the total."""
    m, t = F.copy(w, tmp_path)
    for a, b in zip(F.SHARDS, SIX):
        (m / a).rename(m / b)
    F._index(m, lambda x: x.update({k: SIX[F.SHARDS.index(v)] for k, v in x.items()}))
    raw = (m / A.INDEX).read_bytes()
    size = {f.name: f.stat().st_size for d in (m, t) for f in d.iterdir()}
    over = {k: {"size_bytes": size[n]} for k, n in {**A.NAMES, "shard_1": SIX[0], "shard_2": SIX[1]}.items()}
    over["index"] |= {"sha256": None, "git_blob_sha1": hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()}
    return F.manifest(w, **over), (m, t)


def test_seven_correct_files_are_verified_also_with_six_digits(world, tmp_path):
    m, places = six_digits(world, tmp_path)
    r = F.verify(world, m, places)
    assert r["verified"] and r["local"] == "verified" and [x["name"] for x in r["files"] if x["role"].startswith("shard")] == list(SIX), r["problems"]


ADVERSE = {
    "wrong blob id": (lambda m, t: (m / "config.json").write_bytes((m / "config.json").read_bytes() + b"\n"), "invalid"),
    "wrong shard": (lambda m, t: (m / SIX[1]).write_bytes((m / SIX[1]).read_bytes()[:-1] + b"\x7f"), "invalid"),
    "shorter shard": (lambda m, t: (m / SIX[1]).write_bytes((m / SIX[1]).read_bytes()[:-8]), "invalid"),
    "changed membership": (lambda m, t: F._index(m, lambda x: x.update({min(x): SIX[1]})), "invalid"),
    "missing tokenizer": (lambda m, t: (t / "tokenizer.json").unlink(), None),
    "cache of a download tool": (lambda m, t: ((m / ".cache").mkdir(), (m / ".cache" / "x").write_text("x")), "invalid"),
    "a folder instead of a file": (lambda m, t: ((m / "config.json").unlink(), (m / "config.json").mkdir()), None)}


@pytest.mark.parametrize("name", list(ADVERSE))
def test_everything_else_is_refused_before_a_model_is_loaded(world, tmp_path, monkeypatch, name):
    import transformers

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: pytest.fail("a model was loaded"))
    m, places = six_digits(world, tmp_path)
    ADVERSE[name][0](*places)
    r = F.verify(world, m, places)
    assert not r["verified"] and r["problems"] and r["local"] != "verified" and ADVERSE[name][1] in (None, r["local"]), r


@pytest.mark.parametrize("role", ["config", "generation_config"])
def test_a_small_file_of_the_right_size_with_other_content_is_refused(world, tmp_path, role):
    """Only the git blob id tells them apart: the size is right, and the file still parses."""
    m, places = F.manifest(world), F.copy(world, tmp_path)
    path = places[0] / next(f.name for f in m.files if f.role == role)
    raw = path.read_bytes()
    m = F.manifest(world, **{role: {"sha256": None, "git_blob_sha1": hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest(), "size_bytes": len(raw)}})
    assert F.verify(world, m, places)["verified"]
    path.write_bytes(raw.replace(b"\n", b" ", 1))
    r = F.verify(world, m, places)
    assert path.stat().st_size == len(raw) and r["local"] == "invalid" and {f["role"]: f["state"] for f in r["files"]}[role] == "different"


def test_a_published_size_counts_and_an_unknown_identity_stays_unverified(world, tmp_path):
    m, places = six_digits(world, tmp_path)
    size = next(f.size_bytes for f in m.files if f.role == "config")
    assert F.verify(world, F.manifest(world, config={"size_bytes": size + 1}), F.copy(world, tmp_path / "a"))["local"] == "invalid"
    assert F.verify(world, F.manifest(world, config={"sha256": None, "source": None}), (tmp_path / "a" / "m", tmp_path / "a" / "t"))["local"] == "present_unverified"
    assert F.verify(world, m, (places[0], None))["local"] == "present_unverified"


# -- what an offline preparation says today (A1, A5, A6; FR12, FR17) ---------------------------------------------------------------------------


def test_the_real_preparation_says_what_is_resolved_and_starts_nothing(tmp_path):
    run = lambda *a: subprocess.run([sys.executable, str(ROOT / "scripts" / "tv.py"), *a, "--phase", "TV-1", "--no-standard-storage-boundary"],  # noqa: E731
                                    capture_output=True, text=True, encoding="utf-8", timeout=200, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    p = run("prepare", "--out", str(tmp_path / "o"))
    assert p.returncode == 0 and "INCOMPLETE, not executable" in p.stdout, p.stderr
    r = json.loads((tmp_path / "o" / "readiness.json").read_text(encoding="utf-8"))
    kinds, missing = r["readiness"], r["missing"]
    assert set(kinds) == set(WF.READINESS) and sorted(x for k in WF.READINESS[2:] for x in kinds[k]) == sorted(missing)
    assert "published digests" not in missing and "standard storage boundary" not in missing and kinds["blocker of the implementation"] == []
    assert "published identities of the seven model files" in kinds["resolved specification"] and {"model files", "tokenizer files"} == set(kinds["missing external artifact"])
    assert {"accounting history", "approval of the criteria"} <= set(kinds["missing real approval"])
    assert {"provider binding", "price quotation", "provisioning evidence"} == set(kinds["missing provider evidence"]) and "machine" in kinds["missing observation"]
    q = run("run", "--manifest", str(tmp_path / "o" / "run_manifest.json"), "--execute")
    assert q.returncode == 2 and "refused before anything was loaded" in q.stderr


def test_the_decision_about_the_boundary_takes_nothing_from_the_plan():
    """No additional standard boundary; every transition of the storage that the smoke itself has stays checked."""
    a, b = WF.tv1_inputs(), WF.tv1_inputs(standard_storage_boundary=WF.NO_BOUNDARY)
    assert WF.NO_BOUNDARY == "none applies to this phase" and "standard storage boundary" in WF.prepare(a).report["missing"]
    assert (a.plan, a.storage_config.digest(), list(a.cases)) == (b.plan, b.storage_config.digest(), list(b.cases))
    from selfcorr.validation.technical.proposal import RESEARCHER_ROUTES

    route = RESEARCHER_ROUTES["standard storage boundary"]
    assert route.status == "satisfied offline" and "TV-1 only" in route.how and "TV-5" in route.how


def test_an_entry_that_nobody_classified_is_a_blocker():
    got = WF.readiness(WF.tv1_inputs(), {"something new": "x", "machine": "y"})
    assert got["blocker of the implementation"] == ["something new"] and got["missing observation"] == ["machine"]


# -- dependencies of the machine (DE2, DE6, FR3, FR4) --------------------------------------------------------------------------------------------


def test_no_wheel_for_the_cpu_satisfies_the_requirements_of_the_h200():
    from selfcorr.validation.technical.environment import load_environment

    lines = [x.split("#")[0].strip() for x in (ROOT / "constraints" / "tv1-h200.txt").read_text(encoding="utf-8").splitlines()]
    options = [x for x in lines if x.startswith("-")]
    want = {(r := Requirement(x)).name: r.specifier for x in lines if x and not x.startswith("-")}
    spec = load_environment()
    assert options == ["--extra-index-url https://download.pytorch.org/whl/cu130", "-c models-test.lock.txt"]
    assert want["torch"].contains("2.14.0+cu130") and not any(want["torch"].contains(v) for v in ("2.14.0", "2.14.0+cpu", "2.14.0+cu126", "2.14.1+cu130"))
    assert {k: str(want[k]) for k in ("transformers", "tokenizers", "safetensors", "numpy")} == {
        k: f"=={spec.packages[k]}" for k in ("transformers", "tokenizers", "safetensors", "numpy")} and spec.torch_build == "cu130"
    lock = dict(x.split("==") for x in (ROOT / "constraints" / "models-test.lock.txt").read_text(encoding="utf-8").split("\n") if re.match(r"^[\w.-]+==", x))
    assert all(want[k].contains(lock[k]) for k in want if k != "torch") and Requirement(f"torch=={lock['torch']}").specifier.contains("2.14.0+cu130")


def test_the_container_invents_no_digest_and_carries_nothing_of_the_campaign():
    text = (ROOT / "containers" / "tv1-h200" / "Dockerfile").read_text(encoding="utf-8")
    code = [x for x in text.splitlines() if x and not x.startswith("#")]
    assert code[0] == "ARG BASE" and code[1] == "FROM ${BASE}" and not re.search(r"sha256:[0-9a-f]{64}", text)
    assert [x for x in code if x.startswith(("COPY", "ADD"))] == ["COPY tv1-h200.txt models-test.lock.txt /opt/tv1/"]
    assert "'2.14.0+cu130', '13.0'" in text and not re.search(r"(?i)api_key|token=|hf_[a-z0-9]{8}|snapshot_download", text)


# -- what the preparation cost (FR9; A7) ----------------------------------------------------------------------------------------------------------


CPU = f"cpu1@{V.quote('cpu1', -10_800).allocation_id.partition('@')[2]}"             # began three hours before the H200


def opened(desk, *more, rate=50, account=CPU):
    return desk("open-account", "--account", account, "--without-accelerator", "--minor-units-per-hour", rate, "--report", "console, read by hand", *more)


def closed(desk, end, account=CPU):
    return desk("reconcile", "--account", account, "--report", "console", "--ended-at", V.iso(end), "--released-at", V.iso(end))


def cpu_paid(desk, rate, seconds=7200):
    """The Pod prepared the files for ``seconds`` and is gone; now the H200 exists."""
    code, text = opened(desk.on(own="elsewhere"), rate=rate)
    assert code == 0 and '"paid_by": "TV-1"' in text, text
    code, text = closed(desk, -10_800 + seconds)
    assert code == 0, text
    return desk


@pytest.mark.parametrize("rate, said", [(50, None), (51, "money_minor_units: 702")])
def test_the_preparation_costs_its_money_and_no_gpu_time(desk, gate, rate, said):
    """Two hours at 50 cents are 100, beside the 600 that the H200 can cost: exactly 700. The 7,200 s are no GPU seconds; the approved 2,700 s stay."""
    got = cpu_paid(desk, rate).on().run()
    assert got[0] == "loading" if said is None else got[0] == 2 and said in got[1], got[1]
    m = desk.liabilities
    assert m.without_accelerator(CPU) and m.seconds(CPU, V.DAY) == 7200 and not m.without_accelerator(T.ACCOUNT)


def test_a_replaced_machine_gets_nothing_back_and_the_volume_counts_once(desk, gate):
    """The volume: one cent an hour from its creation 4 h before the H200, opened before any execution. At 3,700 s: 6 begun hours are 6 cents, from the
    shared money. The first H200 ran 100 s, 23 cents. Beside the 100 of the preparation 577 are left, which are 2,596 s: the second one may stop 2,296 s
    after its start, because 300 s are planned for the shutdown, and not a second later."""
    v = dict(volume=dict(minor_units_per_month=672, billed_since=V.iso(-14_400)))
    desk.on(quoted=v, own="elsewhere")
    code, text = desk("open-account", "--account", "volume:vol1", "--report", "console")
    assert code == 0 and '"paid_by": "shared"' in text, text
    code, text = desk("open-account", "--account", "volume:vol1", "--report", "again")
    assert code == 2 and "open already" in text
    cpu_paid(desk, 50)
    refused(desk.on(at=100, stop=2400, quoted=v, own="elsewhere"), "does not run on the Pod")
    assert T.ACCOUNT in desk.liabilities.machines
    code, text = desk.on(at=100, quoted=v, state=dict(simState="down"))("reconcile", "--account", T.ACCOUNT, "--report", "x", "--ended-at", V.iso(100), "--released-at", V.iso(100))
    assert code == 0, text
    code, text = desk.on("podB", 3700, 3700 + 2297, quoted=v).run()
    assert code == 2 and "money_minor_units: 701" in text, text
    got = desk.on("podB", 3700, 3700 + 2296, quoted=v).run()
    assert got[0] == "loading", got[1]
    x = desk.liabilities
    assert list(x.volumes) == ["volume:vol1"] and x.storage(V.DAY + T.timedelta(seconds=3700))["volume:vol1"][1] == 6
    assert sum("volume" in r and r["volume"] is not None for r in desk.records) == 1


def test_a_preparation_that_nobody_ended_keeps_costing(desk, gate):
    """Three hours at 34 cents until now are 102; and it would go on until the H200 has stopped."""
    code, text = opened(desk.on(own="elsewhere"), rate=34)
    assert code == 0 and "the end of its last life" in text
    code, text = desk.on().run()
    assert code == 2 and "money_minor_units" in text and "what the disk" not in text, text


def test_nothing_is_ever_executed_on_a_preparing_pod(desk, gate):
    """The same Pod with a perfect answer of the provider: a start on it is refused, and it never counts as a GPU machine or the reverse."""
    name = T.ACCOUNT
    code, text = opened(desk.on(own="elsewhere"), account=name)
    assert code == 0, text
    code, text = desk.on().run()
    assert code == 2 and "without an accelerator; nothing is executed on it" in text, text
    assert desk.liabilities.without_accelerator("podA@another-life")


def test_a_machine_that_was_seen_as_a_gpu_never_becomes_cheaper(desk, gate):
    refused(desk.on(at=100, own="elsewhere"), "does not run on the Pod")                              # recorded as what it is
    for account in (T.ACCOUNT, V.quote("podA", 500).allocation_id):
        code, text = opened(desk.on(at=600, own="elsewhere"), account=account)
        assert code == 2 and ("open already" in text or "stays one" in text), text


@pytest.mark.parametrize("argv, said", [
    (("--account", CPU, "--without-accelerator", "--report", "x"), "hourly price"),
    (("--account", CPU, "--without-accelerator", "--minor-units-per-hour", "0", "--report", "x"), "hourly price"),
    (("--account", "cpu1", "--without-accelerator", "--minor-units-per-hour", "5", "--report", "x"), "POD@"),
    (("--account", V.quote("cpu1", 5).allocation_id, "--without-accelerator", "--minor-units-per-hour", "5", "--report", "x"), "future"),
    (("--account", CPU, "--without-accelerator", "--minor-units-per-hour", "5", "--report", " "), "relies on"),
    (("--account", "volume:other", "--report", "x"), "a quotation names")])
def test_an_account_without_its_terms_is_not_opened(desk, argv, said):
    code, text = desk.on(own="elsewhere")("open-account", *argv)
    assert code == 2 and said in text and desk.records == [], text


def test_the_command_asks_for_the_statement(capsys):
    for argv in (["--account", CPU], ["--account", "volume:v", "--without-accelerator"]):
        with pytest.raises(SystemExit):
            C.command(None)(["open-account", "--phase", "TV-1", "--report", "x", *argv])
        assert "--without-accelerator is stated for a Pod" in capsys.readouterr().err


def test_a_bill_above_the_price_counts_and_a_lower_one_does_not(desk, gate):
    cpu_paid(desk, 50)
    assert desk("reconcile", "--account", CPU, "--report", "bill", "--billed-minor-units", "40")[0] == 0
    assert desk.on().run()[0] == "loading"
    assert desk("reconcile", "--account", CPU, "--report", "bill", "--billed-minor-units", "101")[0] == 0
    code, text = desk.on().run()
    assert code == 2 and "money_minor_units: 701" in text, text


@pytest.mark.parametrize("change", [{"without_accelerator": False}, {"without_accelerator": 1}, {"observed_minor_units_per_hour": 0}])
def test_a_malformed_statement_is_not_written(change):
    from selfcorr.authorization.liabilities import Liabilities

    m = {"scope": "c", "started_at": V.iso(0), "bounded_until": None, "ended_at": None, "released_at": None, "stopped_minor_units_per_hour": None,
         "observed_minor_units_per_hour": 5, "without_accelerator": True}
    row = {"allocation_id": "c@1", "allocated_seconds": None, "billed_minor_units": None, "fixed_minor_units": 0}
    assert Liabilities([{**row, "machine": m}]).without_accelerator("c@1")
    with pytest.raises(SchemaError, match="malformed"):
        Liabilities([{**row, "machine": {**m, **change}}])


def test_the_guide_agrees_with_the_configuration_and_the_commands():
    """Identities, sizes and constants of the guide are those of the configuration, and every option that it names exists."""
    import importlib.util
    import re

    import yaml

    root = Path(__file__).resolve().parents[2]
    guide = (root / "docs" / "TV_1_DEPLOYMENT_GUIDE.md").read_text(encoding="utf-8")
    m = yaml.safe_load((root / "configs/validation/tv_model_artifacts_v1.yaml").read_text(encoding="utf-8"))
    small = [f for f in m["files"] if f["git_blob_sha1"]]
    assert len(small) == 3 and all(f"| `{f['name']}` | {f['size_bytes']:,} | git blob `{f['git_blob_sha1']}` |" in guide for f in small)
    assert set(re.findall(r"\b[0-9a-f]{40}\b", guide)) == {m["revision"], *(f["git_blob_sha1"] for f in small)}
    assert f"{sum(f['size_bytes'] for f in m['files']):,} bytes together" in guide
    spec = importlib.util.spec_from_file_location("tv_command_for_the_guide", root / "scripts" / "tv.py")
    tv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tv)
    source = Path(tv.__file__).read_text(encoding="utf-8")
    commands = re.findall(r"scripts/tv\.py ([a-z-]+)([^`]*)`", guide)
    assert {c for c, _ in commands} >= {"prepare", "inspect-provider", "check-storage", "init-accounting", "open-account", "verify-model", "reconcile", "approve-criteria",
                                        "check-environment", "run", "analyze"}
    for name, rest in commands:
        assert f'"{name}"' in source, name
        for option in re.findall(r"(--[a-z0-9-]+)", rest):
            assert f'"{option}"' in source, (name, option)


@pytest.mark.parametrize("earlier", [{"allocated_seconds": 1500}, {"billed_minor_units": 40}, {"price": {"scope": "podX", "observed_minor_units_per_hour": 9}}])
def test_a_pod_that_was_charged_or_timed_before_never_loses_its_seconds(earlier):
    """Records of a Pod without lifecycle, as earlier formats have them: a later statement about its hardware takes nothing back."""
    from selfcorr.authorization.liabilities import Liabilities

    plain = {"allocation_id": "podX@1", "allocated_seconds": None, "billed_minor_units": None, "fixed_minor_units": None, **earlier}
    m = {"scope": "podX", "started_at": V.iso(0), "bounded_until": None, "ended_at": None, "released_at": None, "stopped_minor_units_per_hour": None,
         "observed_minor_units_per_hour": 5, "without_accelerator": True}
    stated = {"allocation_id": "podX@2", "allocated_seconds": None, "billed_minor_units": None, "fixed_minor_units": 0, "machine": m}
    assert Liabilities([plain]).seen_without_a_statement("podX") and not Liabilities([plain]).seen_without_a_statement("podY")
    with pytest.raises(SchemaError, match="malformed"):
        Liabilities([plain, stated])
    assert Liabilities([stated, {**plain, "allocation_id": "podX@2"}]).without_accelerator("podX@2")           # what was stated first stands


def test_empty_directories_are_missing_files_and_not_invalid_ones(tmp_path):
    (tmp_path / "m").mkdir(), (tmp_path / "t").mkdir()
    code = C.command(None)(["verify-model", "--model-dir", str(tmp_path / "m"), "--tokenizer-dir", str(tmp_path / "t"), "--out", str(tmp_path / "o")])
    r = json.loads((tmp_path / "o" / "model_files.json").read_text(encoding="utf-8"))
    assert code == 1 and r["local"] == "missing" and {f["state"] for f in r["files"]} == {"missing"} and not r["verified"]
