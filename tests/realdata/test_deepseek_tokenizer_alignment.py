"""Network: alignment parity with the pinned DeepSeek-R1-Distill-Llama-8B tokenizer (tokenizer files only).

The tokenizer is loaded with the Stage 4 production loader (``load_research_tokenizer``), the one generation uses,
and every case is also compared with ``tokenizers.Tokenizer.from_file`` on the same file. Run explicitly:

    python -m pytest -m network tests/realdata/test_deepseek_tokenizer_alignment.py -rs

Downloads only ``tokenizer.json`` and ``tokenizer_config.json`` at the pinned revision into a temporary directory,
unless ``SELFCORR_TOKENIZER_DIR`` names a directory already holding them (then nothing is downloaded).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.network


def test_pinned_tokenizer_alignment(tmp_path, registry, monkeypatch):
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer

    from selfcorr.annotation.tokenizer_validation import validate_alignment
    from selfcorr.generation.models import load_research_tokenizer

    model = registry.model("deepseek_r1_distill_llama_8b")
    local = os.environ.get("SELFCORR_TOKENIZER_DIR")
    if not local:
        hub = pytest.importorskip("huggingface_hub")
        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
            monkeypatch.delenv(key, raising=False)
        local = hub.snapshot_download(model.hf_repo, revision=model.tokenizer_revision,
                                      allow_patterns=["tokenizer.json", "tokenizer_config.json"],
                                      local_dir=str(tmp_path))
        assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == ["tokenizer.json", "tokenizer_config.json"]
    tok = load_research_tokenizer(model, local_dir=str(local))
    report = validate_alignment(tok, reference=Tokenizer.from_file(str(Path(local) / "tokenizer.json")))
    assert report["reference_checked"]
    assert report["ordinary_tokens_outside_byte_table"] == []
    assert report["ok"], [c for c in report["cases"] if c["status"] != "verified"]
    assert len(report["cases"]) == 12
    assert report["special_token_ids"].get("<think>") == 128013
    assert report["special_token_ids"].get("</think>") == 128014
