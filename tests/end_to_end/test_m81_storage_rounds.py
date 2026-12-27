"""M8.1 C5, workflows D and E: authorized rounds over ACTUAL small M5 payloads (D-350, D-351)."""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

import selfcorr
from selfcorr.activations.store.encoding import encoded_size_bound
from selfcorr.authorization.ledger import LedgerRefused
from selfcorr.authorization.verify import AuthorizationRefused
from selfcorr.errors import ConfigError
from selfcorr.research.authorized_rounds import activation_storage
from selfcorr.testing import m8_authorization as A
from selfcorr.testing import m81_fixtures as M


@pytest.fixture(scope="module")
def signer(tmp_path_factory):
    return A.DisposableSigner(tmp_path_factory.mktemp("key"))


@pytest.mark.parametrize("codec", [None, "zlib:6", "lzma:0", "shuffle-zlib:6"])
def test_real_encoded_rounds_stay_inside_the_reserved_bytes(tmp_path, signer, codec):
    r = M.stored_rounds_world(tmp_path, signer=signer, codec=codec)
    sel, cfg = r.env.executor.capture, r.env.executor.model.config
    layers, row = len(sel.layers(cfg.num_hidden_layers)), cfg.hidden_size * 4
    need = activation_storage(r.env, r.train, metadata_bytes=M.METADATA, copies=1)
    assert need.logical_payload >= 2 * layers * M.TOKENS * row               # attempts x layers x tokens x row bytes
    assert need.encoded_payload >= 2 * layers * M.TOKENS * encoded_size_bound(row, codec) or codec is None
    assert r.bound.storage_bytes == need.total == need.encoded_payload + M.METADATA
    assert M.stored_round(r).status == "ran"
    first, payload = r.led.usage()["storage_bytes"], M.payload_bytes(r)
    assert 2 * payload <= need.encoded_payload                                # one attempt; two are covered
    assert payload < first["settled"] <= r.bound.storage_bytes and first["outstanding"] == 0
    if codec is None:
        assert payload >= layers * (M.TOKENS - 1) * row                      # genuine bytes, not a callback figure
    assert M.stored_round(r).status == "ran"
    assert r.led.usage()["storage_bytes"]["settled"] > first["settled"]      # cumulative; nothing is given back


def test_rounds_are_refused_once_the_cumulative_storage_is_used(tmp_path, signer):
    r = M.stored_rounds_world(tmp_path, signer=signer, codec="zlib:6",
                              limits={"storage_bytes": _one_and_a_half(tmp_path / "probe", signer)})
    out = [M.stored_round(r, batch=1).status for _ in range(4)]
    assert out[0] == "ran" and out[-1] == "budget_exhausted"
    use = r.led.usage()["storage_bytes"]
    assert use["settled"] <= use["limit"] and use["remaining"] < r.bound.storage_bytes
    n = len(r.ctl.admitted_ids())
    assert M.stored_round(r).status == "budget_exhausted" and len(r.ctl.admitted_ids()) == n


def _one_and_a_half(root, signer):
    r = M.stored_rounds_world(root, signer=signer, codec="zlib:6")
    r.led.close()
    return r.bound.storage_bytes * 3 // 2


def test_a_killed_storing_round_is_charged_until_it_is_recovered(tmp_path, signer):
    r = M.stored_rounds_world(tmp_path, signer=signer, codec="zlib:6")
    r.led.close()
    p = subprocess.run([sys.executable, "-m", "selfcorr.testing.m81_fixtures", str(tmp_path), "after_collection", "zlib:6"],
                       capture_output=True, text=True, timeout=300, env={
        **os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(Path(selfcorr.__file__).resolve().parents[1])})
    assert p.returncode == 17, p.stderr[-2000:]
    r = M.stored_rounds_world(tmp_path, codec="zlib:6", take_over="the child process exited with code 17")
    assert r.led.usage()["storage_bytes"]["outstanding"] == r.bound.storage_bytes
    assert M.stored_round(r).status == "ran"
    use = r.led.usage()["storage_bytes"]
    assert use["outstanding"] == 0 and M.payload_bytes(r) < use["settled"] <= r.bound.storage_bytes
    assert len(r.ctl.admitted_ids()) == 1


def test_an_understated_bound_is_refused_before_anything_happens(tmp_path, signer):
    r = M.stored_rounds_world(tmp_path, signer=signer, codec="zlib:6")
    good = r.bound
    need = activation_storage(r.env, r.train, metadata_bytes=M.METADATA, copies=1)
    for storage in (1000, need.logical_payload, good.storage_bytes - 1):
        r.bound = dataclasses.replace(good, storage_bytes=storage)
        with pytest.raises(ConfigError, match="understated"):
            M.stored_round(r)
    r.bound = dataclasses.replace(good, metadata_bytes=None)
    with pytest.raises(ConfigError, match="metadata and indexes not established"):
        M.stored_round(r)
    r.bound = dataclasses.replace(good, copies=2)     # two copies need twice the bytes
    with pytest.raises(ConfigError, match="understated"):
        M.stored_round(r)
    assert not r.led._load()[0] and not r.ctl.admitted_ids()


def test_a_declared_allowance_that_proves_too_small_stops_further_admission(tmp_path, signer):
    """The declared metadata allowance is an assumption; measured use above the reservation ends its validity."""
    r = M.stored_rounds_world(tmp_path, signer=signer, metadata=0, limits={"storage_bytes": 10 ** 9})
    x = M.stored_round(r)
    use = r.led.usage()["storage_bytes"]
    if use["settled"] <= r.bound.storage_bytes:       # the unused retry covered it: make the excess explicit
        extra = r.act.root / "records" / "extra.json"
        extra.write_text("{}" + " " * r.bound.storage_bytes, "utf-8")
        x = M.stored_round(r)
    assert x.status == "ran" and r.led.overruns()
    n = len(r.ctl.admitted_ids())
    with pytest.raises(LedgerRefused, match="more than its approved per-question bound"):
        M.stored_round(r)
    assert len(r.ctl.admitted_ids()) == n and not r.led.outstanding()


def test_temporary_space_is_needed_during_a_round_and_reusable_after_it(tmp_path, signer):
    r = M.stored_rounds_world(tmp_path, signer=signer, codec="zlib:6")
    temporary = r.env.executor.capture_storage.config.temporary_bytes_bound
    one = r.bound.storage_bytes
    x = M.stored_round(r, batch=4, free_bytes=lambda: temporary + one - 1)
    assert x.status == "budget_exhausted" and "free disk space" in x.detail and not r.ctl.admitted_ids()
    for i in range(2):                                # the same temporary space serves every round, one at a time
        x = M.stored_round(r, batch=4, free_bytes=lambda: temporary + one)
        assert x.status == "ran" and x.reserved_questions == 1
    assert len(r.ctl.admitted_ids()) == 2


def test_removed_data_never_returns_budget(tmp_path, signer):
    """Released space is not subtracted: the charge is the largest amount that was ever stored."""
    r = M.stored_rounds_world(tmp_path, signer=signer)
    M.stored_round(r)
    before = r.led.usage()["storage_bytes"]["settled"]
    from selfcorr.research import authorized_rounds as R

    r.led.reserve("probe", {"questions": 0})
    use = {k: v["settled"] for k, v in r.led.usage().items()}
    R._settle(r.led, "probe", {**{k: use[k] for k in ("questions", "generation_attempts", "generated_tokens")},
                               "storage_bytes": 0}, "measured after a release")
    assert r.led.usage()["storage_bytes"]["settled"] == before


def test_a_plan_for_one_storage_configuration_does_not_cover_another(tmp_path, signer):
    r = M.stored_rounds_world(tmp_path, signer=signer, codec=None)
    r.led.close()
    with pytest.raises(AuthorizationRefused, match="config_sha256"):
        M.stored_rounds_world(tmp_path, codec="zlib:6")
