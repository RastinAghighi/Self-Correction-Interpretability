"""Tokenizer-only validation of character -> original-token alignment (D-108).

:func:`validate_alignment` checks, for a Hugging Face fast tokenizer, that the alignment's reconstruction equals the
tokenizer's own ``decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)`` (the Stage 4 rule)
on *original token sequences*: canonical encodings, noncanonical re-splittings of the same text (byte tokens and
sub-merges), Unicode, LaTeX, whitespace, special/thinking tokens and a truncated multibyte tail. It also audits the
vocabulary (every ordinary token mappable through the byte table) and the added-token list.

It needs only tokenizer files. It does not cover vLLM's incremental detokenizer or pretrained replay parity
(GPU validation items). Offline use: tiny test tokenizer (unit tests). Pinned DeepSeek tokenizer, loaded with the
Stage 4 production loader ``generation.models.load_research_tokenizer``: ``scripts/validate_tokenizer_alignment.py``
or ``pytest -m network tests/realdata/test_deepseek_tokenizer_alignment.py``.
"""

from __future__ import annotations

from typing import Any

from .alignment import UnsupportedTokenizer, _gpt2_byte_decoder, align_tokens, hf_byte_level_adapter

DECODE = {"skip_special_tokens": False, "clean_up_tokenization_spaces": False}
TEXTS = {
    "ascii_math": "We compute 3 + 4 = 8. Wait, 3 + 4 = 7, not 8.",
    "unicode": "Café × 2 ≥ 9 — naïve 😀 数学 ∑ ∫",
    "latex": "Thus \\[ \\frac{a}{b} = \\sqrt{x^2 + 1} \\] and $\\boxed{7}$.",
    "whitespace": "a  b\tc\n\n  d   \n e ",
    "leading_space_newlines": "\n\n Step 1:\n\n  x = 2",
}


def _bytes_tokens(tokenizer: Any, token_string: str) -> list[int]:
    """Ids of the single-byte tokens spelling ``token_string`` (None if a byte token is missing)."""
    ids = []
    for ch in token_string:
        tid = tokenizer.convert_tokens_to_ids(ch)
        if tid is None or tid == tokenizer.unk_token_id:
            return []
        ids.append(tid)
    return ids


def noncanonical(tokenizer: Any, ids: list[int]) -> list[int]:
    """Same decoded text, different ids: split every multi-character ordinary token into its byte tokens."""
    added = set(int(i) for i in tokenizer.added_tokens_decoder)
    out = []
    for tid in ids:
        s = tokenizer.convert_ids_to_tokens(tid)
        split = _bytes_tokens(tokenizer, s) if tid not in added and len(s) > 1 else []
        out.extend(split or [tid])
    return out


def validate_alignment(tokenizer: Any, *, special_token_ids: dict[str, int] | None = None,
                       reference: Any = None) -> dict:
    """``reference`` (optional): a ``tokenizers.Tokenizer`` loaded directly from the same ``tokenizer.json``. When
    given, every case also requires ``tokenizer.decode`` to equal the reference's decode of the same ids, so a
    tokenizer whose pipeline was replaced on loading cannot pass by being self-consistent."""
    report: dict = {"cases": [], "ok": True, "reference_checked": reference is not None}
    try:
        adapter = hf_byte_level_adapter(tokenizer, getattr(tokenizer, "name_or_path", None))
    except UnsupportedTokenizer as exc:
        return {"ok": False, "unsupported": str(exc), "cases": []}
    table = _gpt2_byte_decoder()
    added = {int(i): t.content for i, t in tokenizer.added_tokens_decoder.items()}
    ordinary_bad = [i for i in range(len(tokenizer)) if i not in added
                    and (s := tokenizer.convert_ids_to_tokens(i)) is not None and not all(c in table for c in s)]
    report["vocab_size"] = len(tokenizer)
    report["ordinary_tokens_outside_byte_table"] = ordinary_bad[:20]
    report["added_tokens"] = len(added)
    report["added_tokens_mapped_through_byte_table"] = sorted(
        c for c in added.values() if all(ch in table for ch in c))[:50]

    specials = dict(special_token_ids or {})
    for name in ("bos_token_id", "eos_token_id"):
        if getattr(tokenizer, name, None) is not None:
            specials.setdefault(name, getattr(tokenizer, name))
    for t in ("<think>", "</think>"):
        tid = tokenizer.convert_tokens_to_ids(t)
        if tid is not None and tid != tokenizer.unk_token_id:
            specials.setdefault(t, tid)

    def check(name: str, ids: list[int], quotes: tuple[str, ...] = ()) -> None:
        decoded = tokenizer.decode(ids, **DECODE)
        m = align_tokens(ids, decoded, adapter)
        case = {"case": name, "n_tokens": len(ids), "status": m.status, "detail": m.detail}
        if reference is not None and decoded != reference.decode(list(ids), skip_special_tokens=False):
            case["status"], case["detail"] = "reference_mismatch", "decode differs from tokenizer.json reference"
        if m.verified:
            for qt in quotes:
                k = decoded.find(qt)
                if k < 0:
                    continue
                ts, te, kind = m.span(k, k + len(qt))
                sub = tokenizer.decode(ids[ts:te], **DECODE)
                if qt not in sub and kind == "exact":
                    case["status"] = "span_mismatch"
                    case["detail"] = f"{qt!r} not in decode of its token span"
        report["cases"].append(case)
        report["ok"] &= case["status"] == "verified"

    for name, text in TEXTS.items():
        ids = tokenizer.encode(text, add_special_tokens=False)
        quotes = tuple(w for w in text.split() if len(w) > 1)[:6]
        check(name, ids, quotes)
        nc = noncanonical(tokenizer, ids)
        if nc != ids:
            check(name + ":noncanonical", nc, quotes)
    body = tokenizer.encode("x = 1. Wait, x = 2.", add_special_tokens=False)
    framed = [specials[k] for k in ("<think>",) if k in specials] + body + \
        [specials[k] for k in ("</think>",) if k in specials] + tokenizer.encode("\n\\boxed{2}", add_special_tokens=False)
    if "eos_token_id" in specials:
        framed.append(specials["eos_token_id"])
    check("special_tokens", framed, ("Wait,", "\\boxed{2}"))
    emoji = noncanonical(tokenizer, tokenizer.encode("ok 😀", add_special_tokens=False))
    check("truncated_multibyte_tail", emoji[:-1])
    report["special_token_ids"] = specials
    return report
