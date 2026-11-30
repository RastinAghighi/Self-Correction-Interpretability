"""Parity of a production tokenizer against an independent reference (``tokenizers.Tokenizer.from_file``).

The reference is the serialized ``tokenizer.json`` run by the Rust library directly; the candidate is whatever the
pipeline actually uses (``load_research_tokenizer``, or the tokenizer vLLM loaded). Every case compares the two;
``ok`` is false if any case differs. Passing establishes tokenizer parity only, not pretrained generation,
vLLM incremental detokenization or activation replay parity.
"""

from __future__ import annotations

import tempfile
from typing import Any, Optional, Sequence

DECODE = {"skip_special_tokens": False, "clean_up_tokenization_spaces": False}

PROBE_TEXTS: tuple[str, ...] = (
    "We compute 3 + 4 = 8. Wait, 3 + 4 = 7.",
    "Let x = 12, then 2x - 5 = 19 and x^2 = 144.",
    "  leading spaces,   repeated   spaces, trailing  ",
    "line one\nline two\n\n\nafter blank lines\r\nwindows line",
    "def f(x):\n    return x * 2\n\tindented with a tab",
    "∑_{i=1}^{n} i = n(n+1)/2, √2 ≈ 1.414, π ≠ 3, ∀x ∈ ℝ, a ≤ b ⇒ a·c ≤ b·c, ∞ − ∞",
    "\\[ \\frac{a}{b} + \\sqrt{x^{2}} = \\int_0^1 f(t)\\,dt \\]  and $\\boxed{42}$",
    "数学 题目: 求 x 的值。 Café naïve façade über résumé × ÷ ±",
    "emoji 😀👍🏽 🧮 and ZWJ 👨‍👩‍👧 sequence",
    "<think>\nFirst, 2 + 2 = 4.\n</think>\n\nThe answer is \\boxed{4}.",
    "",
    " ",
    "\n",
)
MULTIBYTE = "数😀é"


def _ids(enc) -> list[int]:
    return list(enc.ids)


def _case(cases: list, name: str, ok: bool, **detail) -> None:
    cases.append({"case": name, "ok": bool(ok), **({} if ok else detail)})


def _byte_split(reference: Any, ids: Sequence[int]) -> Optional[list[int]]:
    """A noncanonical sequence for ``ids``: each ordinary token split into single-character byte-level tokens."""
    out: list[int] = []
    for i in ids:
        piece = reference.id_to_token(i)
        if piece is None:
            return None
        if len(piece) == 1 or reference.token_to_id(piece[0]) is None:
            out.append(i)
            continue
        parts = [reference.token_to_id(ch) for ch in piece]
        if any(p is None for p in parts):
            return None
        out.extend(parts)
    return out


def compare_with_reference(tokenizer: Any, reference: Any, *, special_token_ids: Optional[dict] = None,
                           texts: Sequence[str] = PROBE_TEXTS, chat_messages: Optional[list] = None,
                           expected_suffix: Optional[str] = None, reload: Any = None) -> dict:
    """Compare ``tokenizer`` (HF) with ``reference`` (``tokenizers.Tokenizer``) case by case.

    ``reload(directory) -> tokenizer`` enables the save/reload case (pass the production loader's class method).
    """
    cases: list[dict] = []
    # -- encoding and decoding ----------------------------------------------------------------------------------
    for t in texts:
        ref = _ids(reference.encode(t, add_special_tokens=False))
        got = tokenizer.encode(t, add_special_tokens=False)
        _case(cases, f"encode:{t[:24]!r}", got == ref, got=got[:16], reference=ref[:16])
        ref_sp = _ids(reference.encode(t, add_special_tokens=True))
        got_sp = tokenizer.encode(t, add_special_tokens=True)
        _case(cases, f"encode+special:{t[:24]!r}", got_sp == ref_sp, got=got_sp[:16], reference=ref_sp[:16])
        dec_ref = reference.decode(ref, skip_special_tokens=False)
        dec = tokenizer.decode(ref, **DECODE)
        _case(cases, f"decode:{t[:24]!r}", dec == dec_ref == t, got=dec, reference=dec_ref, text=t)
        dec_skip = tokenizer.decode(ref, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        _case(cases, f"decode-skip:{t[:24]!r}", dec_skip == reference.decode(ref, skip_special_tokens=True),
              got=dec_skip)
        nonc = _byte_split(reference, ref)
        if nonc is not None and nonc != ref:
            got_nc = tokenizer.decode(nonc, **DECODE)
            _case(cases, f"noncanonical:{t[:24]!r}", got_nc == reference.decode(nonc, skip_special_tokens=False) == t,
                  got=got_nc)
    # -- truncated multibyte: every prefix of the byte-split sequence decodes like the reference --------------------
    mb = _byte_split(reference, _ids(reference.encode(MULTIBYTE, add_special_tokens=False))) or []
    bad = [k for k in range(1, len(mb) + 1)
           if tokenizer.decode(mb[:k], **DECODE) != reference.decode(mb[:k], skip_special_tokens=False)]
    _case(cases, "truncated-multibyte-prefixes", bool(mb) and not bad, failing_prefix_lengths=bad)
    # -- special tokens -----------------------------------------------------------------------------------------
    for tok_str in ("<think>", "</think>"):
        ref = reference.token_to_id(tok_str)
        got = tokenizer.convert_tokens_to_ids(tok_str)
        single = tokenizer.encode(tok_str, add_special_tokens=False)
        want = (special_token_ids or {}).get(tok_str, ref)
        _case(cases, f"special:{tok_str}", ref is not None and got == ref == want and single == [ref]
              and tok_str in tokenizer.decode(single, skip_special_tokens=True), got=got, reference=ref)
    for role in ("bos", "eos", "pad"):
        tid, tstr = getattr(tokenizer, f"{role}_token_id"), getattr(tokenizer, f"{role}_token")
        want = (special_token_ids or {}).get(f"{role}_token_id")
        ok = tid is not None and reference.token_to_id(str(tstr)) == tid and (want is None or tid == want)
        _case(cases, f"special:{role}", ok, got=tid, token=str(tstr), expected=want)
    bos = tokenizer.bos_token_id
    plain = tokenizer.encode("x", add_special_tokens=True)
    _case(cases, "no-implicit-bos", plain == _ids(reference.encode("x", add_special_tokens=True)), got=plain)
    # -- chat template ------------------------------------------------------------------------------------------
    if chat_messages is not None:
        text = tokenizer.apply_chat_template(chat_messages, add_generation_prompt=True, tokenize=False)
        out = tokenizer.apply_chat_template(chat_messages, add_generation_prompt=True, tokenize=True,
                                            return_dict=True)
        ids = list(out["input_ids"])
        direct = _ids(reference.encode(text, add_special_tokens=False))
        _case(cases, "chat:tokenized==reference(rendered text)", ids == direct, got=ids[:12], reference=direct[:12])
        _case(cases, "chat:decode(ids)==rendered", tokenizer.decode(ids, **DECODE) == text)
        _case(cases, "chat:single-bos-first", bos is not None and ids[:1] == [bos] and ids.count(bos) == 1,
              bos_count=ids.count(bos) if bos is not None else None)
        if expected_suffix is not None:
            suffix = _ids(reference.encode(expected_suffix, add_special_tokens=False))
            _case(cases, "chat:generation-suffix", text.endswith(expected_suffix) and ids[-len(suffix):] == suffix,
                  tail=ids[-6:], suffix=suffix)
    # -- batch encoding, padding, attention mask ----------------------------------------------------------------
    batch_texts = list(texts[:4])
    for side in ("left", "right"):
        old = tokenizer.padding_side
        tokenizer.padding_side = side
        try:
            enc = tokenizer(batch_texts, padding=True, add_special_tokens=False)
        finally:
            tokenizer.padding_side = old
        ok = True
        for t, row, mask in zip(batch_texts, enc["input_ids"], enc["attention_mask"]):
            ref = _ids(reference.encode(t, add_special_tokens=False))
            kept = [i for i, m in zip(row, mask) if m == 1]
            pads = [i for i, m in zip(row, mask) if m == 0]
            edge_ok = (mask[: len(pads)] == [0] * len(pads)) if side == "left" else (
                mask[len(mask) - len(pads):] == [0] * len(pads))
            ok &= kept == ref and sum(mask) == len(ref) and all(p == tokenizer.pad_token_id for p in pads) and edge_ok
        _case(cases, f"batch-padding:{side}", ok)
    # -- save / reload ------------------------------------------------------------------------------------------
    if reload is not None:
        with tempfile.TemporaryDirectory() as d:
            tokenizer.save_pretrained(d)
            again = reload(d)
            same = again.backend_tokenizer.to_str() == tokenizer.backend_tokenizer.to_str()
            enc_same = all(again.encode(t, add_special_tokens=False) == tokenizer.encode(t, add_special_tokens=False)
                           for t in texts)
            _case(cases, "save-reload", same and enc_same and again.chat_template == tokenizer.chat_template
                  and again.bos_token_id == tokenizer.bos_token_id, reloaded_class=type(again).__name__)
    failed = [c for c in cases if not c["ok"]]
    return {"ok": not failed, "n_cases": len(cases), "n_failed": len(failed), "failed": failed,
            "cases": [c["case"] for c in cases]}


def vllm_tokenizer_mismatches(candidate: Any, reference_tokenizer: Any, texts: Sequence[str] = PROBE_TEXTS) -> list:
    """Probe texts on which a (vLLM-loaded) HF tokenizer disagrees with the verified research tokenizer."""
    bad = []
    for t in texts:
        ref = reference_tokenizer.encode(t, add_special_tokens=False)
        got = candidate.encode(t, add_special_tokens=False)
        dec = candidate.decode(ref, **DECODE)
        if got != ref or dec != reference_tokenizer.decode(ref, **DECODE):
            bad.append({"text": t[:40], "ids_equal": got == ref, "decoded": dec[:60]})
    for attr in ("bos_token_id", "eos_token_id"):
        if getattr(candidate, attr, None) != getattr(reference_tokenizer, attr, None):
            bad.append({attr: [getattr(candidate, attr, None), getattr(reference_tokenizer, attr, None)]})
    return bad
