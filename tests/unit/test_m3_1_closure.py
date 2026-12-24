"""M3.1 closure: the historical research-model loading and ``generate()`` execution boundary (D-200 clarification).

Spies and mocks only: ``AutoModelForCausalLM.from_pretrained`` is replaced by a spy that records calls and never
loads anything, and forward pre-hooks count model calls. No pretrained weights, tokenizer files or network."""

from __future__ import annotations

import json
import types

import pytest

torch = pytest.importorskip("torch", reason="M3.1 closure tests need torch")
transformers = pytest.importorskip("transformers", reason="M3.1 closure tests need transformers")

from selfcorr.cli import main  # noqa: E402
from selfcorr.contracts.common import SamplingParams  # noqa: E402
from selfcorr.errors import SafetyGateError  # noqa: E402
from selfcorr.generation import models as gm  # noqa: E402
from selfcorr.generation.backends import GenerationRequest, HFTransformersBackend, VLLMBackend  # noqa: E402
from selfcorr.generation.engine import DecodingSession, SequenceRequest, TransformersExecutor  # noqa: E402
from selfcorr.generation.models import (PRETRAINED_OPERATIONS, authorize_execution_model,  # noqa: E402
                                        build_tiny_model, load_research_model, tiny_tokenizer)

GREEDY = SamplingParams(temperature=0.0, top_p=1.0, top_k=0, max_new_tokens=3)


@pytest.fixture(scope="module")
def tok():
    return tiny_tokenizer()


@pytest.fixture()
def from_pretrained_spy(monkeypatch):
    calls = []

    def spy(*args, **kwargs):  # pragma: no cover - reaching it is the failure the tests detect
        calls.append((args, kwargs))
        raise AssertionError("from_pretrained must never be reached")

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", spy)
    return calls


def _forward_counter(model):
    count = [0]
    model.register_forward_pre_hook(lambda *_: count.__setitem__(0, count[0] + 1))
    return count


def _prompt(tok):
    return tuple(tok("What is 2 + 3?", add_special_tokens=False)["input_ids"])


# -- authorized tiny-model execution remains available ----------------------------------------------------------------


def test_authorized_tiny_model_smoke_remains_available(capsys, tmp_path, registry, tok):
    capsys.readouterr()
    assert main(["generate", "smoke", "--artifact-root", str(tmp_path / "art"), "--model", "tiny_llama_4l"]) == 0
    smoke = json.loads(capsys.readouterr().out)
    assert smoke["layers"] == 4 and smoke["same_seed_reproduces"]
    m = build_tiny_model(registry.model("tiny_llama_4l"), tok)
    be = HFTransformersBackend(m, tok, precision="fp32")
    assert be.authorized_operation == "offline_tiny_model_generation"
    res = be.generate([GenerationRequest("t", _prompt(tok), GREEDY, 0)])[0]
    assert len(res.generated_token_ids) == 3


# -- unauthorized research-model loading is refused before from_pretrained ---------------------------------------------


@pytest.mark.parametrize("operation", PRETRAINED_OPERATIONS)
def test_research_model_loading_is_refused_for_every_pinned_operation(registry, from_pretrained_spy, operation):
    """Pilot profile (allow_research_weights: true) + pinned research model: previously the profile gate was the only
    check before from_pretrained. Now each pinned-model operation's readiness gate refuses first."""
    with pytest.raises(SafetyGateError, match="refused") as err:
        load_research_model(registry.model("deepseek_r1_distill_llama_8b"), registry.profile("pilot"), device="cpu",
                            operation=operation)
    assert "locally created authorization record is not permission" in str(err.value) \
        or "trusted owner-authorization" in str(err.value)
    assert from_pretrained_spy == []


def test_research_loading_without_or_with_a_wrong_operation_is_refused(registry, from_pretrained_spy):
    model, pilot = registry.model("deepseek_r1_distill_llama_8b"), registry.profile("pilot")
    for op in (None, "offline_tiny_model_generation", "offline_scripted_generation", "anything"):
        with pytest.raises(SafetyGateError, match="named pinned-model operation"):
            load_research_model(model, pilot, device="cpu", operation=op)
    with pytest.raises(SafetyGateError, match="forbids research model weights"):   # test profile
        load_research_model(model, registry.profile("test"), device="cpu",
                            operation="bounded_pretrained_generation_validation")
    assert from_pretrained_spy == []


def test_locally_constructed_records_do_not_authorize_loading(registry, from_pretrained_spy):
    """Records passed by the caller are evaluated, never trusted: the M3 refusal holds whatever is supplied."""
    from selfcorr.testing import target_builders as tb

    op = "bounded_pretrained_generation_validation"
    with pytest.raises(SafetyGateError, match="not executed in M3"):
        load_research_model(registry.model("deepseek_r1_distill_llama_8b"), registry.profile("full"), device="cpu",
                            operation=op, authorizations=[tb.readiness_authorization(op)])
    assert from_pretrained_spy == []


def test_loader_signature_has_no_override():
    import inspect

    params = set(inspect.signature(load_research_model).parameters)
    assert not {p for p in params if any(w in p for w in ("force", "override", "unsafe", "skip", "bypass"))}


# -- historical supported entry points cannot bypass the refusal -------------------------------------------------------


def test_cli_backend_research_branch_is_refused_before_loading(registry, tok, from_pretrained_spy):
    """The historical ``_backend`` research branch (unreachable from the CLI because ``_prepare`` refuses first) is
    itself fail-closed when called with a research model under a profile that permits research weights."""
    from selfcorr.generate_cli import _backend

    profile = registry.profile("pilot")
    ctx = {"spec": types.SimpleNamespace(backend="hf_transformers", max_context_tokens=None),
           "model": registry.model("deepseek_r1_distill_llama_8b"), "tokenizer": tok, "profile": profile, "batch": 1}
    with pytest.raises(SafetyGateError, match="bounded_pretrained_generation_validation refused"):
        _backend(ctx, types.SimpleNamespace())
    assert from_pretrained_spy == []


@pytest.mark.parametrize("argv,needle", [
    (["generate", "run", "--model", "deepseek_r1_distill_llama_8b"], "forbids research model weights"),
    (["generate", "run", "--mode", "pilot", "--model", "deepseek_r1_distill_llama_8b"],
     "legacy per-dataset pilot/full generation is retired"),
    (["generate", "plan", "--mode", "full", "--model", "deepseek_r1_distill_llama_8b"],
     "legacy per-dataset pilot/full generation is retired"),
    (["generate", "run", "--backend", "vllm"], "without vLLM"),
])
def test_cli_generation_commands_refuse_research_execution(capsys, tmp_path, from_pretrained_spy, argv, needle):
    capsys.readouterr()
    assert main(argv + ["--artifact-root", str(tmp_path / "art")]) == 3
    assert needle in capsys.readouterr().err and from_pretrained_spy == []


def test_generate_backend_refuses_unregistered_or_changed_models(registry, tok):
    cfg = build_tiny_model(registry.model("tiny_llama_4l"), tok).config
    stray = transformers.LlamaForCausalLM(cfg).eval()                 # same architecture, never registered
    count = _forward_counter(stray)
    with pytest.raises(SafetyGateError, match="only random-weight fixtures"):
        HFTransformersBackend(stray, tok, precision="fp32")
    labelled = build_tiny_model(registry.model("tiny_llama_4l"), tok)
    labelled.config._name_or_path = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
    with pytest.raises(SafetyGateError, match="pretrained name or path"):
        HFTransformersBackend(labelled, tok, precision="fp32")
    m = build_tiny_model(registry.model("tiny_llama_4l"), tok)
    mc = _forward_counter(m)
    be = HFTransformersBackend(m, tok, precision="fp32")
    with torch.no_grad():
        next(m.parameters()).add_(1.0)                                 # weights loaded/changed after construction
    with pytest.raises(SafetyGateError, match="fingerprint"):
        be.generate([GenerationRequest("t", _prompt(tok), GREEDY, 0)])
    assert count[0] == 0 and mc[0] == 0


def test_real_vllm_engine_is_refused_and_stubs_still_work():
    with pytest.raises(SafetyGateError, match="retired"):
        VLLMBackend(model="deepseek-ai/DeepSeek-R1-Distill-Llama-8B", revision="6a" * 20, tokenizer_revision="6a" * 20,
                    max_model_len=64)
    fake_real = types.ModuleType("vllm")
    fake_real.LLM = lambda **_: (_ for _ in ()).throw(AssertionError("engine constructed"))
    with pytest.raises(SafetyGateError, match="retired"):
        VLLMBackend(model="m", revision="a" * 40, tokenizer_revision="a" * 40, max_model_len=64, vllm_module=fake_real)


# -- revised execution restrictions remain intact ----------------------------------------------------------------------


def test_revised_engine_stays_fixture_only_even_for_a_research_registered_model(registry, tok, monkeypatch):
    """The historical backend's research registry (empty in M3) never widens the revised engine: DecodingSession and
    TransformersExecutor accept only authorized offline fixtures."""
    cfg = build_tiny_model(registry.model("tiny_llama_4l"), tok).config
    stray = transformers.LlamaForCausalLM(cfg).eval()
    count = _forward_counter(stray)
    assert len(gm._research_registry()) == 0                      # nothing is ever registered in M3
    monkeypatch.setitem(gm._research_registry(), stray, "bounded_pretrained_generation_validation")
    assert authorize_execution_model(stray) == "bounded_pretrained_generation_validation"
    req = SequenceRequest("att_x", "coll_x", _prompt(tok), GREEDY, standard_boundary=3, seed=0)
    with pytest.raises(SafetyGateError, match="only random-weight fixtures"):
        DecodingSession(stray, [req], eos_token_ids={tok.eos_token_id}, pad_token_id=tok.pad_token_id)
    with pytest.raises(SafetyGateError, match="only random-weight fixtures"):
        TransformersExecutor(stray, tok, precision="fp32", model_id="tiny_llama_4l", model_revision=None,
                             tokenizer_revision=None)
    assert count[0] == 0
