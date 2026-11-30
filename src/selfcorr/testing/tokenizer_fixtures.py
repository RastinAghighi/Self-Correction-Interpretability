"""Offline Llama-3-style tokenizer directory for tokenizer-loading regression tests (nothing downloaded).

``write_llama3_style_tokenizer`` writes ``tokenizer.json`` + ``tokenizer_config.json`` with the structure of the
DeepSeek-R1-Distill-Llama-8B files: byte-level BPE with merges, a ``Split`` (Llama-3 regex) + ``ByteLevel``
pre-tokenizer, ``ByteLevel`` decoder and post-processor, no normalizer, and a ``tokenizer_config.json`` declaring
``tokenizer_class: LlamaTokenizerFast`` / ``legacy: true`` / ``add_bos_token: true``, which is what triggers the
transformers 5.x pipeline replacement (huggingface/transformers#45488). The vocabulary is a small BPE trained
deterministically on a fixed corpus; it is not the DeepSeek vocabulary.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..generation.models import ASSISTANT, BOS, EOS, THINK_CLOSE, THINK_OPEN, TINY_CHAT_TEMPLATE, USER

LLAMA3_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*"
                r"|\s*[\r\n]+|\s+(?!\S)|\s+")
CORPUS = (
    "We compute 3 + 4 = 7. Wait, let me check: 3 + 4 = 7. The answer is 7.\n",
    "Let x = 12, then 2x - 5 = 19. Therefore the answer is \\boxed{19}.\n",
    "    indented line\n\nnew paragraph with the the the and and and\n",
    "Café naïve résumé 数学 题目 😀 ∑ √ π ≤ ≥ ×\n",
) * 20


def write_llama3_style_tokenizer(directory) -> dict:
    """Write the two files into ``directory``; returns the special-token ids."""
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers, processors, trainers

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE(ignore_merges=True))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(LLAMA3_SPLIT), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel(add_prefix_space=True, trim_offsets=True, use_regex=True)
    tok.post_processor = processors.ByteLevel(add_prefix_space=True, trim_offsets=False, use_regex=True)
    trainer = trainers.BpeTrainer(vocab_size=420, min_frequency=2, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(CORPUS, trainer=trainer)
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in (BOS, EOS, USER, ASSISTANT)])
    # As in DeepSeek-R1-Distill: <think>/</think> are added but not special, so they survive skip_special_tokens.
    tok.add_tokens([AddedToken(t, special=False, normalized=False) for t in (THINK_OPEN, THINK_CLOSE)])
    tok.save(str(directory / "tokenizer.json"))
    ids = {t: tok.token_to_id(t) for t in (BOS, EOS, USER, ASSISTANT, THINK_OPEN, THINK_CLOSE)}

    def added(content):
        return {"__type": "AddedToken", "content": content, "lstrip": False, "normalized": True, "rstrip": False,
                "single_word": False}

    config = {
        "add_bos_token": True, "add_eos_token": False, "bos_token": added(BOS), "eos_token": added(EOS),
        "pad_token": added(EOS), "clean_up_tokenization_spaces": False, "legacy": True, "model_max_length": 16384,
        "sp_model_kwargs": {}, "unk_token": None, "tokenizer_class": "LlamaTokenizerFast",
        "chat_template": TINY_CHAT_TEMPLATE,
    }
    (directory / "tokenizer_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2),
                                                     encoding="utf-8")
    return ids
