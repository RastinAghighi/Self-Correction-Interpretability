"""Model and tokenizer construction (Hugging Face Transformers + PyTorch).

* Tiny test models are real ``transformers.LlamaForCausalLM`` instances built from a ``LlamaConfig`` with the
  architecture in ``configs/models/tiny_llama_*.yaml``, randomly initialized under a fixed seed. Nothing is
  downloaded. Random weights cannot do mathematics or self-correct; their generations are infrastructure tests only.
* ``tiny_tokenizer`` is a real Hugging Face fast tokenizer (byte-level BPE without merges, so any text round-trips
  exactly) with DeepSeek-R1's special-token strings and the same chat-template structure, built in memory.
* Research models load with ``from_pretrained`` at the pinned revision, safetensors only, after
  ``guard_model_load`` (test profiles can never load them).

Design reference (not copied; D-030 is OPEN): RastinAghighi/Self-Correction-Steering @ 4e7238c ``tests/tiny.py``
(LlamaConfig-built tiny model, in-memory tokenizer, DeepSeek-like template).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from ..errors import ConfigError, SafetyGateError

if TYPE_CHECKING:  # pragma: no cover
    from ..config.schema import ModelConfig, ProfileConfig

BOS, EOS, PAD = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜▁pad▁｜>"
USER, ASSISTANT = "<｜User｜>", "<｜Assistant｜>"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
GENERATION_SUFFIX = ASSISTANT + THINK_OPEN + "\n"
# Same structure as DeepSeek-R1-Distill's template for a system-less conversation.
TINY_CHAT_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}"
    "{% if message['role'] == 'system' %}{{ message['content'] }}{% endif %}"
    "{% if message['role'] == 'user' %}" + USER + "{{ message['content'] }}{% endif %}"
    "{% if message['role'] == 'assistant' %}" + ASSISTANT + "{{ message['content'] }}" + EOS + "{% endif %}"
    "{% endfor %}{% if add_generation_prompt %}" + ASSISTANT + THINK_OPEN + "\n{% endif %}"
)
TINY_VOCAB_SIZE = 264  # 256 byte tokens + 7 added tokens, rounded up


def _torch():
    try:
        import torch
        import transformers
    except ImportError as exc:  # pragma: no cover - the models extra is installed where this runs
        raise ConfigError("model code needs `pip install -e .[models]` (torch, transformers)") from exc
    return torch, transformers


def tiny_tokenizer():
    """In-memory byte-level fast tokenizer: exact round trip for any text, DeepSeek special tokens, chat template."""
    _torch()
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import PreTrainedTokenizerFast

    alphabet = ByteLevel.alphabet()
    vocab = {ch: i for i, ch in enumerate(sorted(alphabet, key=lambda c: ord(c)))}
    assert len(vocab) == 256
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[], fuse_unk=False))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.decoder = decoders.ByteLevel()
    specials = [BOS, EOS, PAD, USER, ASSISTANT]
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in specials])
    # <think>/</think> are ordinary added tokens: single ids that survive skip_special_tokens decoding.
    tok.add_tokens([AddedToken(t, special=False, normalized=False) for t in (THINK_OPEN, THINK_CLOSE)])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token=BOS, eos_token=EOS, pad_token=PAD)
    fast.chat_template = TINY_CHAT_TEMPLATE
    fast.padding_side = "left"
    if len(fast) > TINY_VOCAB_SIZE:  # pragma: no cover - guarded by construction
        raise ConfigError(f"tiny tokenizer has {len(fast)} tokens > {TINY_VOCAB_SIZE}")
    return fast


def build_tiny_model(model_cfg: "ModelConfig", tokenizer: Any = None, *, seed: Optional[int] = None,
                     dtype: str = "float32"):
    """A randomly initialized LlamaForCausalLM with the configured architecture (deterministic for a seed)."""
    torch, _ = _torch()
    from transformers import LlamaConfig, LlamaForCausalLM

    if not model_cfg.random_init or model_cfg.architecture is None:
        raise ConfigError(f"{model_cfg.id} is not a locally initialized test model")
    arch = model_cfg.architecture
    tokenizer = tokenizer or tiny_tokenizer()
    if arch.vocab_size is None or len(tokenizer) > arch.vocab_size:
        raise ConfigError(f"{model_cfg.id}: vocab_size {arch.vocab_size} < tokenizer size {len(tokenizer)}")
    config = LlamaConfig(
        vocab_size=arch.vocab_size, hidden_size=arch.hidden_size, intermediate_size=arch.intermediate_size,
        num_hidden_layers=arch.num_hidden_layers, num_attention_heads=arch.num_attention_heads,
        num_key_value_heads=arch.num_key_value_heads, max_position_embeddings=arch.max_position_embeddings,
        bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id, tie_word_embeddings=False,
    )
    seed = model_cfg.random_seed if seed is None else seed
    with torch.random.fork_rng(devices=[]):  # deterministic init without disturbing the caller's RNG
        torch.manual_seed(int(seed))
        model = LlamaForCausalLM(config)
    return model.to(getattr(torch, dtype)).eval()


def decoder_layers(model) -> list:
    """The decoder layers in order (layer L = ``resid_post`` site L, D-022)."""
    return list(model.model.layers)


def load_research_model(model_cfg: "ModelConfig", profile: "ProfileConfig", *, device: str,
                        dtype: str = "bfloat16"):  # pragma: no cover - research weights are never loaded in tests
    """``from_pretrained`` at the pinned revision; safetensors only (no pickle), after the profile gate."""
    from ..orchestration.gates import guard_model_load

    guard_model_load(model_cfg, profile)
    torch, _ = _torch()
    from transformers import AutoModelForCausalLM

    if not model_cfg.revision:
        raise SafetyGateError(f"{model_cfg.id}: research weights need a pinned revision")
    return AutoModelForCausalLM.from_pretrained(model_cfg.hf_repo, revision=model_cfg.revision,
                                                dtype=getattr(torch, dtype), use_safetensors=True).to(device).eval()


TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")
PIPELINE_COMPONENTS = ("normalizer", "pre_tokenizer", "model", "decoder", "post_processor", "added_tokens")


def tokenizer_snapshot(model_cfg: "ModelConfig", *, local_dir: Optional[str] = None,
                       local_files_only: bool = False):
    """Directory holding ONLY the pinned tokenizer files (downloaded on demand; never weights)."""
    from pathlib import Path

    if local_dir is not None:
        path = Path(local_dir)
    else:  # pragma: no cover - network
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(model_cfg.hf_repo, revision=model_cfg.tokenizer_revision,
                                      allow_patterns=list(TOKENIZER_FILES), local_files_only=local_files_only))
    missing = [f for f in TOKENIZER_FILES if not (path / f).is_file()]
    if missing:
        raise ConfigError(f"{model_cfg.id}: tokenizer files {missing} missing in {path}")
    return path


def tokenizer_file_hashes(path) -> dict[str, str]:
    import hashlib
    from pathlib import Path

    return {f: hashlib.sha256((Path(path) / f).read_bytes()).hexdigest() for f in TOKENIZER_FILES}


def pipeline_differences(tokenizer: Any, tokenizer_json) -> list[str]:
    """Pipeline components of ``tokenizer`` that differ from ``tokenizer.json`` (empty = identical).

    The reference is the file loaded directly by the Rust library and re-serialized, so that format-only differences
    (e.g. merges stored as ``"a b"`` strings vs ``["a", "b"]`` pairs) are not reported.
    """
    import json

    from tokenizers import Tokenizer

    reference = json.loads(Tokenizer.from_file(str(tokenizer_json)).to_str())
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return ["<no Rust backend tokenizer>"]
    actual = json.loads(backend.to_str())
    return [c for c in PIPELINE_COMPONENTS if actual.get(c) != reference.get(c)]


def load_research_tokenizer(model_cfg: "ModelConfig", *, local_files_only: bool = False,
                            local_dir: Optional[str] = None):
    """The pinned tokenizer, exactly as serialized in its ``tokenizer.json`` (tokenizer files only; no weights).

    ``AutoTokenizer`` is NOT used: transformers 5.x maps ``tokenizer_class: LlamaTokenizerFast`` to a model-specific
    class that rebuilds the pipeline (Metaspace / SentencePiece-style decoder) instead of loading the serialized
    byte-level one, which changes token ids and decoded text (huggingface/transformers#45488, #49252, #50448).
    The generic fast backend (``PreTrainedTokenizerFast``; ``TokenizersBackend`` in 5.x) loads ``tokenizer.json``
    as-is together with ``tokenizer_config.json`` (special tokens, chat template). Loading fails unless the file
    hashes (when pinned), every pipeline component, the chat template and the special-token ids match.
    """
    import json

    _torch()
    from transformers import PreTrainedTokenizerFast

    if not model_cfg.hf_repo or not model_cfg.tokenizer_revision:
        raise ConfigError(f"{model_cfg.id}: no pinned tokenizer")
    path = tokenizer_snapshot(model_cfg, local_dir=local_dir, local_files_only=local_files_only)
    hashes = tokenizer_file_hashes(path)
    expected = model_cfg.tokenizer_files_sha256 or {}
    wrong = {f: hashes.get(f) for f, h in expected.items() if hashes.get(f) != h}
    if wrong:
        raise ConfigError(f"{model_cfg.id}: tokenizer files differ from the pinned hashes: {wrong}")
    tok = PreTrainedTokenizerFast.from_pretrained(str(path), local_files_only=True)
    diffs = pipeline_differences(tok, path / "tokenizer.json")
    if diffs:
        raise ConfigError(f"{model_cfg.id}: loaded tokenizer ({type(tok).__name__}) does not reproduce tokenizer.json "
                          f"components {diffs}")
    cfg = json.loads((path / "tokenizer_config.json").read_text(encoding="utf-8"))
    if cfg.get("chat_template") is not None and tok.chat_template != cfg["chat_template"]:
        raise ConfigError(f"{model_cfg.id}: loaded chat template differs from tokenizer_config.json")
    specials = model_cfg.special_tokens or {}
    for name in ("bos", "eos"):
        want = specials.get(f"{name}_token_id")
        got = getattr(tok, f"{name}_token_id")
        if want is not None and got != want:
            raise ConfigError(f"{model_cfg.id}: {name}_token_id {got} != configured {want}")
    return tok


def library_versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for pkg in ("torch", "transformers", "tokenizers", "vllm"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            pass
    return out
