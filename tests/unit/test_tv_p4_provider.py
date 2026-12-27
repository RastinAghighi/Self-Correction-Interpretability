"""TV-1-P4: the adapter, the binding, the storage check and the environment by themselves. OFFLINE; no provider, no accelerator."""

from __future__ import annotations

import json
import os
from datetime import timedelta
from pathlib import Path

import pytest

from selfcorr.errors import SafetyGateError
from selfcorr.testing import tv_execution_world as W
from selfcorr.testing import tv_runpod_world as V
from selfcorr.validation.technical import environment as E
from selfcorr.validation.technical import monitor as M
from selfcorr.validation.technical import provider as P
from selfcorr.validation.technical import resources as Q
from selfcorr.validation.technical import storage_check as S


def machine(tmp_path, bill=None, at=100, **state):
    host = W.SimulatedProvider()
    host.seconds = at
    cloud = V.SimulatedRunpod(host.now)
    cloud.pod("podA", bill=bill, **state)
    return V.monitor(host, cloud, "podA", tmp_path), cloud, host


# -- the binding -----------------------------------------------------------------------------------------------------------------------------


def test_no_binding_is_claimed_and_a_simulated_one_never_counts(monkeypatch, tmp_path):
    import yaml

    assert P.load_binding() is None                    # the reviewed file states that nothing was verified
    file = tmp_path / "b.yaml"
    monkeypatch.setattr(P, "BINDING_FILE", file)
    file.write_text(yaml.safe_dump({"format": "tv-provider-binding/1", "binding": V.BINDING.model_dump(mode="json")}), encoding="utf-8")
    with pytest.raises(SafetyGateError, match="simulated binding"):
        P.load_binding()
    for bad in ("", "[]", "format: other\nbinding: null", "format: tv-provider-binding/1\nbinding: {pod_url: x}"):
        file.write_text(bad, encoding="utf-8")
        with pytest.raises(SafetyGateError):
            P.load_binding()


@pytest.mark.parametrize("change", [
    {"pod_url": "http://provider.invalid/{pod}"}, {"pod_url": "https://provider.invalid/"}, {"pod_url": "https://me:secret@provider.invalid/{pod}"},
    {"billing_url": "https://provider.invalid/{pod}/{key}"}, {"currency": "EUR"}, {"statements": {}}, {"credential_variable": "sk-live"}])
def test_a_binding_that_could_leak_or_leaves_something_out(change):
    with pytest.raises(ValueError):
        P.RunpodBinding.model_validate({**V.BINDING.model_dump(mode="json"), **change})


def test_only_the_untouched_adapter_with_the_reviewed_binding_is_believed(monkeypatch, tmp_path):
    real = V.BINDING.model_copy(update={"simulated": False})
    monkeypatch.setattr(P, "load_binding", lambda: real)
    good = P.RunpodMonitor(tmp_path, real, "podA")
    assert P.reviewed(good) and P.reviewed(P.RunpodMonitor(tmp_path, V.BINDING, "podA")) is False

    class Other(P.RunpodMonitor):
        pass

    m = P.RunpodMonitor(tmp_path, real, "podA")
    m.look = lambda: None
    t = P.RunpodMonitor(tmp_path, real, "podA")
    t.transport.get = lambda url: None
    h = P.RunpodMonitor(tmp_path, real, "podA")
    h.host.now = lambda: V.DAY
    cloud = V.SimulatedRunpod(lambda: V.DAY)
    for x in (m, t, h, Other(tmp_path, real, "podA"), P.RunpodMonitor(tmp_path, real, "podA", cloud), P.RunpodMonitor(tmp_path, real, "podA", own_pod=lambda: "podA"),
              P.RunpodMonitor(tmp_path, real, "podA", host=W.SimulatedProvider()), P.RunpodMonitor(tmp_path, real, "podA", device_free=lambda: 1 << 40)):
        assert not P.reviewed(x)
        assert M.missing_safeguards(x, synthetic=False, seen=M.Observation(M.Readings(*[None] * 7), None, ())) == [
            "only the reviewed monitor reports resources under the production identity"]
    monkeypatch.setattr(P, "load_binding", lambda: None)
    assert not P.reviewed(good)


# -- answers -----------------------------------------------------------------------------------------------------------------------------------


def test_the_readings_of_a_sound_machine(tmp_path):
    m, cloud, host = machine(tmp_path, bill=7)
    seen = M.observe(m)
    assert (seen.readings.allocated_seconds, seen.readings.billed_minor_units, seen.readings.external_shutdown_armed) == (100, 7, True)
    assert seen.readings.seconds_until_shutdown == 86_300 and seen.allocation == "podA@20261202T000000.000000Z"
    assert seen.problems == (M.NO_NOTICES,) and seen.against(M.Terms(False, True)) == []
    assert seen.lifecycle == M.Lifecycle("podA", V.DAY, V.DAY + timedelta(days=1), 800)


def test_silence_is_waived_and_a_wrong_answer_is_not(tmp_path):
    terms = M.Terms(True, True)
    m, cloud, host = machine(tmp_path)
    assert M.observe(m).against(terms) == [] and M.observe(m).against() == [M.NO_BILL, M.NO_NOTICES]
    asked = cloud.asked.count("bill")
    host.seconds += 30
    M.observe(m)
    assert cloud.asked.count("bill") == asked == 1     # neither an amount nor silence is asked for at every poll
    cloud.raw["bill"], host.seconds = b"{", host.seconds + 60
    seen = M.observe(m)
    assert "the answer of the provider is malformed" in seen.against(terms) and seen.known("allocated_seconds") == 190
    cloud.raw.clear()
    cloud.down = {"pod"}
    seen = M.observe(m)
    assert seen.allocation is None and seen.known("allocated_seconds") is None and "no source for allocated_seconds" in seen.against(terms)


def test_an_old_answer_bounds_nothing(tmp_path):
    m, cloud, _ = machine(tmp_path, stopAt=V.iso(3000))
    phase = type("Phase", (), {"protected_seconds": 120})
    fresh = Q.machine_terms(V.quote(), phase, M.observe(m))
    assert fresh["bounded_until"] == V.iso(3120)
    cloud.lag = 31
    seen = M.observe(m)
    assert seen.readings.external_shutdown_armed is False and Q.machine_terms(V.quote(), phase, seen)["bounded_until"] is None


@pytest.mark.parametrize("field", ["startedAt", "stopAt"])
@pytest.mark.parametrize("value", ["9999-12-31T23:59:59Z", "0001-01-01T00:00:00+01:00"])
def test_times_beyond_the_calendar_are_no_times(tmp_path, field, value):
    m, _, _ = machine(tmp_path, **{field: value})
    seen = M.observe(m)
    assert seen.against(M.Terms(True, True)) and Q.machine_terms(V.quote(), type("Phase", (), {"protected_seconds": 120}), seen) in (
        None, {"scope": "podA", "started_at": V.iso(0), "bounded_until": None, "ended_at": None, "released_at": None, "stopped_minor_units_per_hour": 0,
               "observed_minor_units_per_hour": 800})      # TV-1-P5.1: the price that the provider stated is kept


def test_a_slow_answer_does_not_hold_a_poll(monkeypatch):
    import time

    monkeypatch.setattr(P, "TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(P.HttpsTransport, "_get", lambda self, url: time.sleep(0.5))
    began = time.monotonic()
    with pytest.raises(P.ProviderUnavailable, match="in time"):
        P.HttpsTransport(V.BINDING).get("https://provider.invalid/x")
    assert time.monotonic() - began < 0.4


def test_an_unknown_beginning_is_unknown_and_never_zero(tmp_path):
    for start in (None, "yesterday", 5, "2026-12-02T00:00:00"):        # the last one names no zone
        m, _, _ = machine(tmp_path, bill=7, startedAt=start)
        seen = M.observe(m)
        assert seen.readings.allocated_seconds is None and seen.allocation is None and seen.lifecycle is None
        assert "no source for allocated_seconds" in seen.against(M.Terms(True, True)) and seen.known("billed_minor_units") is None


@pytest.mark.parametrize("raw", [b"", b"null", b"[]", b'{"a": NaN}', b'{"a": 1, "a": 1}', b"[" * 100_000, b"\xff\xfe"])
def test_malformed_answers(raw):
    if raw in (b"null", b"[]"):
        with pytest.raises(P.WrongAnswer):
            P.understand(V.BINDING, "podA", P.Answer(P.parse(raw), V.DAY), V.DAY)
    else:
        with pytest.raises(P.WrongAnswer):
            P.parse(raw)


def test_amounts_are_exact_and_rounded_against_the_project():
    rows = lambda *x: P.Answer({"simRows": [{"simPod": "p", "simHour": V.iso(i * 3600), "simAmount": P.parse(str(v).encode())} for i, v in enumerate(x)]}, V.DAY)
    now = V.DAY + timedelta(days=1)
    assert P.billed(V.BINDING, "p", rows("0.1", "0.2"), now) == 30     # binary fractions would give 31
    assert P.billed(V.BINDING, "p", rows("0.001"), now) == 1 and P.billed(V.BINDING, "p", rows(), now) == 0


@pytest.mark.parametrize("status, headers", [(401, {}), (302, {"Location": "https://elsewhere.invalid/"})])
def test_a_status_is_all_that_an_error_tells(monkeypatch, status, headers):
    """A local server, no provider: the credential goes to the address that was asked and to no other."""
    import urllib.request
    from email.message import Message
    from io import BytesIO
    from urllib.error import HTTPError

    monkeypatch.setenv(V.BINDING.credential_variable, V.CREDENTIAL)
    h = Message()
    for k, v in headers.items():
        h[k] = v
    asked = []

    def https_open(self, req):
        asked.append(req.full_url)
        from urllib.response import addinfourl

        r = addinfourl(BytesIO(V.CREDENTIAL.encode()), h, req.full_url, status)
        r.msg = "refused " + V.CREDENTIAL
        return r

    monkeypatch.setattr(urllib.request.HTTPSHandler, "https_open", https_open)
    with pytest.raises(P.ProviderUnavailable) as e:
        P.HttpsTransport(V.BINDING).get("https://provider.invalid/x")
    assert str(e.value) == f"the provider could not be asked: it answered with status {status}" and asked == ["https://provider.invalid/x"]
    assert not isinstance(e.value.__context__, HTTPError)
    monkeypatch.delenv(V.BINDING.credential_variable)
    with pytest.raises(P.ProviderUnavailable, match="holds no usable credential"):
        P.HttpsTransport(V.BINDING).get("https://provider.invalid/x")
    assert len(asked) == 1


def test_the_adapter_can_change_nothing():
    names = {n for n in dir(P.RunpodMonitor) + dir(P.HttpsTransport) if not n.startswith("_")}
    assert names == {"bill", "clock", "events", "get", "look", "now", "simulated", "state"}


# -- quotations and terms -------------------------------------------------------------------------------------------------------------------------


def test_a_quotation_keeps_its_form():
    q = V.quote(startup_minor_units=3, other_minor_units=4)
    assert Q.read_quote(json.loads(q.model_dump_json())) == q and type(Q.read_quote(q)) is Q.AllocationQuote and q.surcharge == 7
    assert type(Q.read_quote(W.QUOTE)) is Q.PriceQuote and Q.terms_of(W.QUOTE) == M.STRICT and Q.terms_of(None) == M.STRICT
    assert Q.terms_of(q) == M.Terms(True, True) and Q.terms_of(V.quote(other_minor_units=None)) == M.STRICT
    with pytest.raises(ValueError):
        V.quote(instance="one spot H200")
    with pytest.raises(ValueError):
        Q.read_quote({**json.loads(q.model_dump_json()), "version": "tv-price-quote/4"})


# -- storage -------------------------------------------------------------------------------------------------------------------------------------


def test_the_storage_check_leaves_everything_as_it_was(tmp_path):
    (tmp_path / "evidence.json").write_text("{}", encoding="utf-8")
    done = S.check_storage(tmp_path, thorough=True)
    assert done.problems == [] and len(done.results) == 12 and [p.name for p in tmp_path.iterdir()] == ["evidence.json"]
    assert done.record()["compatible"] is True and "not shown" in done.record()["replacement_of_the_machine"]
    assert done.filesystem["total_bytes"] > 0 and S.check_storage(tmp_path / "missing").problems


def _ignored_link(real):
    def link(a, b, **k):
        os.replace(a, b) if os.path.exists(b) else real(a, b)
        if not os.path.exists(a):
            Path(a).write_bytes(b"")
    return link


@pytest.mark.parametrize("name, said", [("overwriting link", "conflicting publication"), ("no link", "exclusive publication"), ("no sync", "exclusive publication"),
                                        ("no lock", "exclusive lock"), ("full", "exclusive publication")])
def test_a_filesystem_that_does_something_else_is_found(tmp_path, monkeypatch, name, said):
    from contextlib import nullcontext

    from selfcorr.authorization import ledger as L

    def fails(*a, **k):
        raise OSError(28, "no")

    if name == "overwriting link":
        monkeypatch.setattr(os, "link", _ignored_link(os.link))
    elif name == "no link":
        monkeypatch.setattr(os, "link", fails)
    elif name in ("no sync", "full"):
        monkeypatch.setattr(os, "fsync", fails)
    else:
        monkeypatch.setattr(L, "_os_lock", lambda *a, **k: nullcontext())
    done = S.check_storage(tmp_path)
    assert any(said in p for p in done.problems) and str(tmp_path) not in " ".join(done.problems) and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("kind", ["overlay", "tmpfs", None])
def test_a_place_that_ends_with_its_machine_is_refused(tmp_path, monkeypatch, kind):
    real = S.filesystem_identity
    monkeypatch.setattr(S, "filesystem_identity", lambda p: {**real(p), "type": kind})
    assert S.check_storage(tmp_path).problems == [] and "outliving the machine" in S.check_storage(tmp_path, lasting=True).problems[0]


def test_a_marker_shows_a_replacement_only_to_another_machine(tmp_path, monkeypatch):
    m = S.leave_marker(tmp_path)
    sha = S.digest_of(m)
    here = S.verify_marker(m, sha)
    assert here["unchanged"] and not here["another_machine"] and "nothing about a replacement" in here["shows"]
    monkeypatch.setattr(S, "machine_digest", lambda: "0" * 64)
    assert "survived the replacement" in S.verify_marker(m, sha)["shows"]
    m.write_bytes(m.read_bytes() + b" ")
    assert "missing or changed" in S.verify_marker(m, sha)["shows"] and not S.verify_marker(tmp_path / "x", sha)["unchanged"]


# -- environment ----------------------------------------------------------------------------------------------------------------------------------


def test_the_build_of_torch_is_the_one_that_it_reports(needs_torch):
    import torch

    assert E.installed_packages(E.load_environment())["torch"] == str(torch.__version__)


def test_the_environment_is_specified_and_not_claimed():
    spec = E.load_environment()
    lock = dict(x.split("==") for x in (Path(__file__).resolve().parents[2] / "constraints" / "models-test.lock.txt").read_text(
        encoding="utf-8").splitlines() if "==" in x and not x.startswith("#"))
    assert {k: lock[k] for k in spec.packages} == spec.packages and spec.python == "3.12" and spec.volume.size_gb == 100
    assert (spec.torch_build, spec.cuda_runtime, spec.os, spec.machine) == ("cu130", "13.0", "ubuntu 24.04", "x86_64")
    software = {"python": "3.12.9", "os": "ubuntu 24.04", "machine": "x86_64", "driver": "999.1", "driver_cuda": "13.1", "cuda_runtime": "13.0",
                "compute_capability": "9.0", "bf16": "native"}                                       # invented
    facts, good = {"device": "SIM H200"}, spec
    installed = {**spec.packages, "torch": spec.packages["torch"] + "+cu130"}
    assert E.environment_problems(good, software, facts, installed) == []
    for s, f, i, said in (({**software, "python": "3.13.1"}, facts, installed, "Python"), ({**software, "os": "ubuntu 22.04"}, facts, installed, "operating system"),
                          ({**software, "machine": "aarch64"}, facts, installed, "architecture"), ({**software, "driver_cuda": "12.8"}, facts, installed, "driver supports"),
                          ({**software, "driver_cuda": "unavailable"}, facts, installed, "unavailable"), ({**software, "bf16": "emulated"}, facts, installed, "BF16"),
                          ({**software, "cuda_runtime": "12.6"}, facts, installed, "CUDA runtime"), ({**software, "compute_capability": "8.0"}, facts, installed, "capability"),
                          ({**software, "driver": "none"}, facts, installed, "driver"), (software, {"device": "SIM H2000"}, installed, "accelerator"),
                          (software, facts, {**installed, "torch": "2.14.0+cpu"}, "torch build"), (software, facts, {**installed, "numpy": None}, "not installed")):
        assert [said in p for p in E.environment_problems(good, s, f, i)] == [True], said
    bare = {"python": "3.12.9", "os": "ubuntu 24.04", "machine": "x86_64"}         # nothing about the driver was observed: each lacks by itself
    assert len(E.environment_problems(spec, bare, facts, installed)) == 5 and "not inspected" in E.environment_problems(good, None, {})[-1]
