"""Research-tokenizer loading: the serialized ``tokenizer.json`` pipeline must survive loading (D-090).

Regression for the transformers 5.x defect in which ``AutoTokenizer`` maps ``tokenizer_class: LlamaTokenizerFast``
to a model-specific class that replaces the byte-level pipeline (huggingface/transformers#45488, #49252, #50448).
Uses an offline Llama-3-style tokenizer directory (``testing.tokenizer_fixtures``); nothing is downloaded. The
pinned DeepSeek files are checked by ``tests/realdata/test_deepseek_tokenizer_loading.py`` (network).
"""

from __future__ import annotations

import pytest

pytest.importorskip("transformers")

from selfcorr.errors import ConfigError, SafetyGateError  # noqa: E402
from selfcorr.generation.models import (ASSISTANT, BOS, EOS, GENERATION_SUFFIX, THINK_CLOSE, THINK_OPEN,  # noqa: E402
                                        load_research_tokenizer, pipeline_differences, tokenizer_file_hashes,
                                        tiny_tokenizer)
from selfcorr.generation.tokenizer_parity import compare_with_reference, vllm_tokenizer_mismatches  # noqa: E402
from selfcorr.testing.tokenizer_fixtures import write_llama3_style_tokenizer  # noqa: E402

MESSAGES = [{"role": "user", "content": "What is 1 + 1?"}]


@pytest.fixture(scope="module")
def tokdir(tmp_path_factory):
    d = tmp_path_factory.mktemp("llama3_style_tokenizer")
    ids = write_llama3_style_tokenizer(d)
    return d, ids


@pytest.fixture()
def model_cfg(registry, tokdir):
    d, ids = tokdir
    return registry.model("deepseek_r1_distill_llama_8b").model_copy(update={
        "special_tokens": {"bos": BOS, "eos": EOS, "bos_token_id": ids[BOS], "eos_token_id": ids[EOS],
                           "think_open_token_id": ids[THINK_OPEN], "think_close_token_id": ids[THINK_CLOSE]},
        "tokenizer_files_sha256": tokenizer_file_hashes(d)})


def _reference(d):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(d / "tokenizer.json"))


def _reload(directory):
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast.from_pretrained(directory, local_files_only=True)


def test_production_loader_preserves_the_serialized_pipeline(tokdir, model_cfg):
    d, ids = tokdir
    tok = load_research_tokenizer(model_cfg, local_dir=str(d))
    assert pipeline_differences(tok, d / "tokenizer.json") == []
    report = compare_with_reference(tok, _reference(d), chat_messages=MESSAGES, expected_suffix=GENERATION_SUFFIX,
                                    special_token_ids={THINK_OPEN: ids[THINK_OPEN], THINK_CLOSE: ids[THINK_CLOSE],
                                                       "bos_token_id": ids[BOS], "eos_token_id": ids[EOS]},
                                    reload=_reload)
    assert report["ok"], report["failed"]
    assert any(c.startswith("noncanonical") for c in report["cases"])
    assert {"save-reload", "batch-padding:left", "batch-padding:right", "truncated-multibyte-prefixes",
            "chat:single-bos-first", "chat:generation-suffix"} <= set(report["cases"])


def test_autotokenizer_pipeline_replacement_is_detected(tokdir):
    """Documents the upstream defect: if this transformers version rebuilds the pipeline, the guards catch it."""
    from transformers import AutoTokenizer

    d, _ = tokdir
    auto = AutoTokenizer.from_pretrained(str(d), local_files_only=True)
    diffs = pipeline_differences(auto, d / "tokenizer.json")
    if not diffs:
        pytest.skip(f"{type(auto).__name__} keeps tokenizer.json here (defect not present in this version)")
    assert "decoder" in diffs or "pre_tokenizer" in diffs
    assert not compare_with_reference(auto, _reference(d))["ok"]


def test_loader_refuses_a_replaced_pipeline(tokdir, model_cfg, monkeypatch):
    """Simulated replacement (independent of the installed transformers version)."""
    from tokenizers import decoders, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    d, _ = tokdir
    real = PreTrainedTokenizerFast.from_pretrained.__func__

    def replaced(cls, *a, **k):
        tok = real(cls, *a, **k)
        tok.backend_tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="first")
        tok.backend_tokenizer.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(),
                                                           decoders.Fuse(), decoders.Strip(" ", 1, 0)])
        return tok

    monkeypatch.setattr(PreTrainedTokenizerFast, "from_pretrained", classmethod(replaced))
    with pytest.raises(ConfigError, match=r"does not reproduce tokenizer.json components \['pre_tokenizer', 'decoder'\]"):
        load_research_tokenizer(model_cfg, local_dir=str(d))


def test_loader_refuses_wrong_hashes_special_ids_and_missing_files(tokdir, model_cfg, tmp_path):
    d, _ = tokdir
    bad_hash = model_cfg.model_copy(update={"tokenizer_files_sha256": {"tokenizer.json": "0" * 64}})
    with pytest.raises(ConfigError, match="differ from the pinned hashes"):
        load_research_tokenizer(bad_hash, local_dir=str(d))
    bad_ids = model_cfg.model_copy(update={"special_tokens": {**model_cfg.special_tokens, "eos_token_id": 128001}})
    with pytest.raises(ConfigError, match="eos_token_id"):
        load_research_tokenizer(bad_ids, local_dir=str(d))
    with pytest.raises(ConfigError, match="missing"):
        load_research_tokenizer(model_cfg, local_dir=str(tmp_path))


def test_loader_never_uses_autotokenizer(tokdir, model_cfg, monkeypatch):
    import transformers

    def boom(*a, **k):  # pragma: no cover - must not be reached
        raise AssertionError("AutoTokenizer must not be used for the research tokenizer")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", boom)
    d, _ = tokdir
    assert load_research_tokenizer(model_cfg, local_dir=str(d)).bos_token_id == model_cfg.special_tokens["bos_token_id"]


def test_single_bos_and_no_implicit_bos(tokdir, model_cfg):
    """tokenizer.json has no BOS template: the chat template inserts BOS once; plain encoding adds none."""
    d, ids = tokdir
    tok = load_research_tokenizer(model_cfg, local_dir=str(d))
    rendered = tok.apply_chat_template(MESSAGES, add_generation_prompt=True, tokenize=False)
    for add in (False, True):
        enc = tok.encode(rendered, add_special_tokens=add)
        assert enc.count(ids[BOS]) == 1 and enc[0] == ids[BOS]
    assert ids[BOS] not in tok.encode("x", add_special_tokens=True)
    assert tok.encode(ASSISTANT + THINK_OPEN + "\n", add_special_tokens=False)[:2] == [ids[ASSISTANT], ids[THINK_OPEN]]


def test_vllm_tokenizer_probe(tokdir, model_cfg):
    from transformers import AutoTokenizer

    d, _ = tokdir
    good = load_research_tokenizer(model_cfg, local_dir=str(d))
    assert vllm_tokenizer_mismatches(good, good) == []
    assert vllm_tokenizer_mismatches(tiny_tokenizer(), good)  # different vocabulary
    auto = AutoTokenizer.from_pretrained(str(d), local_files_only=True)
    if pipeline_differences(auto, d / "tokenizer.json"):
        assert vllm_tokenizer_mismatches(auto, good)


def test_vllm_backend_refuses_a_mismatched_or_missing_reference_tokenizer(tokdir, model_cfg):
    import types

    from selfcorr.generation.backends import VLLMBackend

    d, _ = tokdir
    good = load_research_tokenizer(model_cfg, local_dir=str(d))

    def stub(engine_tok):
        class LLM:
            def __init__(self, **kw):
                pass

            def get_tokenizer(self):
                return engine_tok

        return types.SimpleNamespace(LLM=LLM, SamplingParams=dict, __version__="stub")

    kw = dict(model="m", revision="a" * 40, tokenizer_revision="a" * 40, max_model_len=64)
    with pytest.raises(SafetyGateError, match="disagrees with the verified research tokenizer"):
        VLLMBackend(**kw, vllm_module=stub(tiny_tokenizer()), reference_tokenizer=good)
    with pytest.raises(SafetyGateError, match="needs reference_tokenizer"):
        VLLMBackend(**kw, vllm_module=stub(good))
    assert VLLMBackend(**kw, vllm_module=stub(good), reference_tokenizer=good).eos_ids == {good.eos_token_id}
