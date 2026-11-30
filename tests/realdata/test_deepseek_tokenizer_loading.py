"""Network: the production research-tokenizer loader on the pinned DeepSeek-R1-Distill-Llama-8B files (D-090).

Compares ``load_research_tokenizer`` (the loader Stage 4 generation uses) with ``tokenizers.Tokenizer.from_file``
on the same ``tokenizer.json``, and checks the chat template, special tokens and file hashes. Tokenizer files only;
never weights. To reuse files already on disk (no download), set ``SELFCORR_TOKENIZER_DIR`` to a directory holding
``tokenizer.json`` and ``tokenizer_config.json``:

    SELFCORR_TOKENIZER_DIR=... python -m pytest -m network tests/realdata/test_deepseek_tokenizer_loading.py -rs
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def deepseek_tokenizer_dir(tmp_path_factory):
    pytest.importorskip("transformers")
    local = os.environ.get("SELFCORR_TOKENIZER_DIR")
    if local:
        return local
    hub = pytest.importorskip("huggingface_hub")
    from selfcorr.config.registry import Registry

    model = Registry.load().model("deepseek_r1_distill_llama_8b")
    target = tmp_path_factory.mktemp("deepseek_tokenizer")
    with pytest.MonkeyPatch.context() as mp:
        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
            mp.delenv(key, raising=False)
        hub.snapshot_download(model.hf_repo, revision=model.tokenizer_revision,
                              allow_patterns=["tokenizer.json", "tokenizer_config.json"], local_dir=str(target))
    return str(target)


def test_production_loader_matches_tokenizer_json(registry, deepseek_tokenizer_dir):
    from selfcorr.generate_cli import validate_research_tokenizer

    model = registry.model("deepseek_r1_distill_llama_8b")
    report = validate_research_tokenizer(registry, model.id, local_dir=deepseek_tokenizer_dir)
    assert report["tokenizer_files_sha256"] == model.tokenizer_files_sha256
    assert report["parity"]["ok"], report["parity"]["failed"]
    assert report["template"]["ok"], report["template"]
    assert report["ok"]
    assert (report["bos_token_id"], report["eos_token_id"], report["pad_token_id"], report["vocab_size"]) == \
        (128000, 128001, 128001, 128256)
    assert report["template"]["prompt_tail_ids"][-3:] == [128012, 128013, 198]
