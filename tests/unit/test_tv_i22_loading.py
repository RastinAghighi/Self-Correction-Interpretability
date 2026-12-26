"""TV-I2.2: what a technical execution may load, and under whose authority. All files are synthetic."""

from __future__ import annotations

import json
import shutil
from datetime import timedelta
from types import SimpleNamespace

import pytest

from selfcorr.authorization.verify import AuthorizationRefused
from selfcorr.contracts.execution_plan import SignedApproval
from selfcorr.errors import SafetyGateError, SchemaError
from selfcorr.generation import authority as A
from selfcorr.generation.engine import DecodingSession, SequenceRequest
from selfcorr.testing import tv_execution_world as W
from selfcorr.testing.m8_authorization import T0, DisposableSigner, revoke
from selfcorr.validation.technical import execution as E
from selfcorr.validation.technical import monitor as M
from selfcorr.validation.technical import preflight as F

CASES = ["natural-tv1-ari-1"]


@pytest.fixture(scope="module")
def world(needs_models, tmp_path_factory):
    return W.SyntheticCampaign(tmp_path_factory.mktemp("load"), dtype="bfloat16")


@pytest.fixture(scope="module")
def ready(world):
    document, authority = world.signed("load-main", CASES)
    observed = world.observe(authority)
    return document, authority, observed


def load(world, document, authority, observed, root=None, architecture=None):
    return F.load_verified_model(authority, document, observed, root or world.model_dir, architecture or world.architecture)


def test_the_planned_fixture_loads_exactly(world, ready):
    import torch

    model = load(world, *ready)
    assert {p.dtype for p in model.parameters()} == {torch.bfloat16} and model.config._attn_implementation == "sdpa"
    r = A.verified_model(model)
    assert r is not None and r.authority is ready[1] and A.authorize_model(model) is r
    A.verify_weights(model)
    with torch.no_grad():
        model.lm_head.weight[0, 0] += 1
    with pytest.raises(SafetyGateError):
        A.verify_weights(model)


def test_every_state_of_a_binding_is_derived(world, ready):
    document, authority, observed = ready
    full = F.configuration_status(document, observed, authority)
    assert all(v == {"planned": True, "observed": True, "verified": True, "authorized": True,
                     "empirically_qualified": False} for v in full.values())
    assert not any(v["observed"] or v["verified"] or v["authorized"] for v in F.configuration_status(document).values())
    assert not any(v["authorized"] for v in F.configuration_status(document, observed, None).values())
    other = observed.model_copy(update={"device": "another"})
    got = F.configuration_status(document, other, authority)
    assert not got["device"]["verified"] and not any(v["authorized"] for v in got.values())


@pytest.mark.parametrize("damage, message", [
    (lambda d: (d / "model.safetensors").write_bytes((d / "model.safetensors").read_bytes()[:-8]), "truncated"),
    (lambda d: (d / "model.safetensors").unlink(), "no safetensors"),
    (lambda d: (d / "modeling.py").write_text("x"), "executable"),
    (lambda d: (d / "pytorch_model.bin").write_bytes(b"x"), "executable or pickled"),
    (lambda d: _edit(d, num_hidden_layers=5), "num_hidden_layers"),
    (lambda d: _edit(d, dtype="float32"), "precision is never converted"),
    (lambda d: _edit(d, auto_map={"AutoModel": "x.Y"}), "auto_map"),
    (lambda d: _edit(d, quantization_config={"bits": 4}), "quantization_config"),
    (lambda d: _edit(d, architectures=["MistralForCausalLM"]), "architectures"),
    (lambda d: _flip(d / "model.safetensors"), "not the planned ones"),
    (lambda d: (d / "extra.json").write_text("{}"), "not the planned ones")])
def test_changed_files_are_refused_before_anything_loads(world, ready, tmp_path, damage, message, monkeypatch):
    import transformers

    monkeypatch.setattr(transformers.LlamaForCausalLM, "from_pretrained", lambda *a, **k: pytest.fail("loaded"))
    d = tmp_path / "model"
    shutil.copytree(world.model_dir, d)
    damage(d)
    with pytest.raises((SafetyGateError, SchemaError), match=message):
        load(world, *ready, root=d)


def _edit(d, **kw):
    p = d / "config.json"
    p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), **kw}), encoding="utf-8")


def _flip(p):
    raw = bytearray(p.read_bytes())
    raw[-3] ^= 1
    p.write_bytes(bytes(raw))


def test_a_name_or_missing_directory_never_resolves_remotely(world, ready):
    for name in ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "tiny_llama_4l"):
        with pytest.raises((SafetyGateError, SchemaError)):
            load(world, *ready, root=name)
        with pytest.raises((SafetyGateError, SchemaError)):
            F.inspect_tokenizer(name, world.model_config, world.manifest.prompt_template)


def test_a_wrong_architecture_or_observation_is_refused(world, ready):
    document, authority, observed = ready
    with pytest.raises(SafetyGateError, match="architecture"):
        load(world, *ready, architecture={**world.architecture, "hidden_size": 128})
    for k, v in (("software_sha256", "0" * 64), ("device", "H200"), ("attention_backend", "eager"),
                 ("model_files_sha256", "0" * 64), ("tokenizer_files_sha256", "0" * 64), ("implementation_commit", "c" * 40)):
        with pytest.raises(SafetyGateError, match=k):
            load(world, document, authority, observed.model_copy(update={k: v}))
    with pytest.raises(SafetyGateError, match="nothing was observed"):
        load(world, document, authority, None)


def test_a_changed_tokenizer_is_another_configuration(world, tmp_path):
    d = tmp_path / "tok"
    shutil.copytree(world.tokenizer_dir, d)
    p = d / "tokenizer_config.json"
    p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(SafetyGateError, match="content differs"):
        F.inspect_tokenizer(d, world.model_config, world.manifest.prompt_template, expected=world.tokenizer.inventory)
    real = world.model_config.model_copy(update={"random_init": False, "tokenizer_files_sha256": None})
    with pytest.raises(SafetyGateError, match="pinned"):
        F.inspect_tokenizer(world.tokenizer_dir, real, world.manifest.prompt_template)


def test_real_prompt_lengths_are_measured_and_never_truncated(world):
    assert set(world.prompts) == {p.id for p in world.manifest.prompts}
    # the byte-level test tokenizer makes the long questions longer than planned; that is reported, not hidden
    assert world.prompt_problems and all(p.startswith("tv1-lng-") for p in world.prompt_problems)
    assert len(world.prompts["tv1-lng-4"].token_ids) > 4096


# -- authority ------------------------------------------------------------------------------------------------------------------


def test_nothing_runs_without_the_owners_current_approval(world, ready, tmp_path):
    document, authority, observed = ready
    model = load(world, *ready)
    signed = authority.approval
    ask = dict(synthetic_trust=world.trust, clock=world.provider.now)
    # a forged signature, another signer, an edited plan
    for bad in (SignedApproval(plan=signed.plan, signature=signed.signature.replace("A", "B", 3)),
                DisposableSigner(tmp_path / "other").approve(signed.plan)):
        with pytest.raises(AuthorizationRefused):
            A.TechnicalAuthority(bad, authority.context, **ask)
    # the production identity: none is enrolled, and a synthetic document is no production one
    with pytest.raises(SafetyGateError):
        A.TechnicalAuthority(signed, authority.context)
    # another operation than the signed one
    with pytest.raises(AuthorizationRefused, match="does not cover"):
        A.TechnicalAuthority(signed, authority.context.model_copy(update={"operation": "execution_configuration_validation"}), **ask)
    now = [T0 + timedelta(days=1)]
    timed = A.TechnicalAuthority(signed, authority.context, synthetic_trust=world.trust, clock=lambda: now[0])
    mine = load(world, document, timed, observed)
    req = [SequenceRequest(f"tatt_{0:024x}", f"coll_{0:024x}", (1, 5, 6), world.manifest.sampling_params(4), 4, 1)]
    now[0] = T0 + timedelta(days=31)
    for refused in (lambda: load(world, document, timed, observed), lambda: A.authorize_model(mine),
                    lambda: DecodingSession(mine, req, eos_token_ids=(2,), pad_token_id=0)):
        with pytest.raises(SafetyGateError):
            refused()
    A.authorize_model(model)                                       # the other authority is still in force
    # an approval that ends between two calls also ends a session that exists already
    now[0] = T0 + timedelta(days=1)
    session = DecodingSession(mine, req, eos_token_ids=(2,), pad_token_id=0)
    now[0] = T0 + timedelta(days=31)
    with pytest.raises(SafetyGateError):
        session.run()


def test_a_revocation_ends_the_authority(world, tmp_path):
    trust = world.signer.trust_directory(tmp_path / "trust")
    _, authority = world.signed("load-revoked", CASES)
    mine = A.TechnicalAuthority(authority.approval, authority.context, synthetic_trust=trust, clock=world.provider.now)
    revoke(trust, executions=["exec-load-revoked"])
    assert mine.problems() and "revoked" in mine.problems()[0]


def test_documents_and_identities_do_not_cross(world, ready):
    document, authority, observed = ready
    # the same content as a production document: its digest differs, and a synthetic identity does not open it
    data = {**document.model_dump(mode="json"), "version": "tv-execution/1"}
    with pytest.raises(ValueError, match="technical validation only"):
        E.PretrainedExecutionPlan.model_validate(data)
    data["execution"] = {**data["execution"], "purpose": "technical_validation"}
    real = E.PretrainedExecutionPlan.model_validate(data)
    assert real.binding_sha256 != document.binding_sha256
    with pytest.raises(SafetyGateError, match="synthetic identity"):
        load(world, real, authority, observed)
    # a second document under the signature of the first
    other = document.model_copy(update={"case_ids": ("natural-tv1-ari-2",)})
    with pytest.raises(SafetyGateError, match="another technical_execution_sha256"):
        load(world, other, authority, observed)
    for impostor in (None, True, object(), SimpleNamespace(synthetic=True, problems=lambda: [], check=lambda: None)):
        with pytest.raises(SafetyGateError, match="no technical authorization"):
            E.require_executable(document, observed, impostor)


def test_a_synthetic_identity_loads_only_what_this_process_exported(world, ready, monkeypatch):
    monkeypatch.setattr(F, "_EXPORTED", {})
    with pytest.raises(SafetyGateError, match="only a fixture that this process exported"):
        load(world, *ready)


def test_no_bypass_argument_exists():
    import inspect

    from selfcorr.validation.technical import campaign_ledger, runner

    names = set()
    for m in (A, E, F, M, campaign_ledger, runner):
        for _, f in inspect.getmembers(m, lambda x: inspect.isfunction(x) or inspect.isclass(x)):
            for g in ([f] if inspect.isfunction(f) else [x for _, x in inspect.getmembers(f, inspect.isfunction)]):
                if g.__module__ == m.__name__:
                    names |= set(inspect.signature(g).parameters)
    assert not names & {"skip_authorization", "force", "unsafe", "allow_pretrained", "no_check", "bypass", "trust_remote_code"}


# -- the accelerator, with a stand-in ----------------------------------------------------------------------------------------


def _cuda(**over):
    p = SimpleNamespace(name="NVIDIA H200", total_memory=141 << 30, major=9, minor=0)
    v = dict(is_available=lambda: True, device_count=lambda: 1, get_device_properties=lambda i: p, is_bf16_supported=lambda including_emulation: not including_emulation)
    return SimpleNamespace(cuda=SimpleNamespace(**{**v, **over}), version=SimpleNamespace(cuda="12.8"))      # no private part of torch (TV-1-P5, MA19)


def test_accelerator_facts_come_from_the_device_and_have_no_fallback():
    levels = dict(build=lambda: "570.1", level=lambda: "12.9")
    assert F.accelerator_facts(_cuda(), **levels) == ("NVIDIA H200", 141 << 30, "570.1", {
        "driver_cuda": "12.9", "cuda_runtime": "12.8", "bf16": "native", "compute_capability": "9.0"})
    unknown = F.accelerator_facts(_cuda(), build=lambda: F.UNAVAILABLE, level=lambda: F.UNAVAILABLE)
    assert (unknown.driver, unknown.details["driver_cuda"]) == ("unavailable",) * 2              # never derived from the runtime of torch
    for over in (dict(is_available=lambda: False), dict(device_count=lambda: 2), dict(is_bf16_supported=lambda including_emulation: including_emulation)):
        with pytest.raises(SafetyGateError):
            F.accelerator_facts(_cuda(**over))


def test_an_observation_needs_authority_and_its_commit_is_not_stated(world, ready, monkeypatch):
    with pytest.raises(SafetyGateError, match="technical authority"):
        F.observe(None, world.model_dir, world.tokenizer, attention="sdpa")
    monkeypatch.setattr("selfcorr.orchestration.provenance.git_state", lambda root: {"commit": "a" * 40, "dirty": True})
    with pytest.raises(SafetyGateError, match="unmodified commit"):
        F.implementation_commit()


# -- monitoring -----------------------------------------------------------------------------------------------------------------


def test_the_host_alone_never_satisfies_a_paid_execution(tmp_path):
    host = M.HostMonitor(tmp_path)
    r = host.read()
    assert r.storage_free_bytes and r.host_memory_free_bytes and r.billed_minor_units is None
    missing = M.missing_safeguards(host, synthetic=False)
    assert {f"no source for {k}" for k in ("allocated_seconds", "billed_minor_units", "external_shutdown_armed")} <= set(missing)
    simulated = W.SimulatedProvider()
    assert M.missing_safeguards(simulated, synthetic=True) == []
    assert M.missing_safeguards(simulated, synthetic=False) == [
        "only the reviewed monitor reports resources under the production identity"]
    simulated.armed = False
    assert "the external shutdown is not armed" in M.missing_safeguards(simulated, synthetic=True)


def test_the_guard_refuses_what_may_not_finish_and_stops_between_forwards():
    bound = M.OperationBound(100, 1 << 30, 1 << 20, 1 << 20)

    def guard(p, why=lambda: None):
        return M.OperationGuard(p, bound, why)

    p = W.SimulatedProvider()
    p.shutdown_after = 100 + M.SHUTDOWN_MARGIN_SECONDS - 1
    with pytest.raises(M.ExecutionStopped) as e:
        guard(p).before()
    assert e.value.failure == "resource_ceiling"
    for name in ("storage", "host", "device"):
        p = W.SimulatedProvider()
        setattr(p, name, 10)
        with pytest.raises(M.ExecutionStopped, match="bytes free"):
            guard(p).before()
    p, stop = W.SimulatedProvider(), []
    g = guard(p, lambda: ("owner_stop", "stop") if stop else None)
    g.before()
    g.during()
    p.seconds = 4
    stop.append(1)
    g.during()                                                     # within the polling interval nothing is asked
    p.seconds = 5
    with pytest.raises(M.ExecutionStopped, match="stop"):
        g.during()
    p.seconds = 100.5
    with pytest.raises(M.ExecutionStopped) as e:
        g.during()
    assert e.value.failure == "execution_time_limit" and g.seconds == 101
    with pytest.raises(SafetyGateError, match="one operation"):
        g.before()
