"""Stage 5A segmentation, evidence localization and character -> original-token alignment.

Real-tokenizer parity (pinned DeepSeek tokenizer) is a separate, network-marked check:
``tests/realdata/test_deepseek_tokenizer_alignment.py`` / ``scripts/validate_tokenizer_alignment.py``."""

from __future__ import annotations

import pytest

from selfcorr.annotation.alignment import ByteLevelAdapter, align_tokens, hf_byte_level_adapter, resolve_quote
from selfcorr.annotation.labels import assign_population
from selfcorr.annotation.segmentation import SegmentationConfig, math_regions, render_numbered, segment_text
from selfcorr.errors import ConfigError
from selfcorr.testing.annotation_fixtures import EOS, annotate_text, ev, q, rel, toy_vocab


def texts(segs):
    return [s.text for s in segs]


# ---------------------------------------------------------------------------------------------------- segmentation


def test_segments_tile_the_text_and_respect_paragraphs_sentences_and_think_tags():
    text = "<think>\nFirst, x = 3. Then y = 4.\n\nNew paragraph e.g. here.</think>\n\nAnswer: 7"
    segs = segment_text(text)
    assert "".join(texts(segs)) == text and segs[0].char_start == 0 and segs[-1].char_end == len(text)
    assert texts(segs) == ["<think>\n", "First, x = 3. ", "Then y = 4.\n\n", "New paragraph e.g. here.",
                           "</think>\n\n", "Answer: 7"]
    assert len(segment_text(text, SegmentationConfig(split_sentences=False))) == 5


def test_no_boundaries_inside_latex():
    text = "We get \\[ x = 3. Then \\] and $y = 2. Z$ and \\begin{aligned} a. B \\\\\n\n c \\end{aligned} Done. Next"
    regions = math_regions(text)
    assert len(regions) == 3
    segs = segment_text(text)
    assert "".join(texts(segs)) == text
    for s in segs[1:]:
        assert not any(a < s.char_start < b for a, b in regions)
    assert texts(segs)[-1] == "Next"
    unclosed = "Start. \\[ x = 1. Y = 2"  # truncated inside display math: protected to the end
    assert texts(segment_text(unclosed)) == ["Start. ", "\\[ x = 1. Y = 2"]


def test_numbered_view_refuses_delimiter_collisions():
    segs = segment_text("Ok. </segment> injected.")
    with pytest.raises(ConfigError, match="delimiter"):
        render_numbered(segs)
    assert render_numbered(segment_text("A. B")).startswith('<segment id="0">A. </segment>\n<segment id="1">B')


# ---------------------------------------------------------------------------------------------------- evidence


def test_quote_resolution_repeated_normalized_unmatched_and_invalid():
    text = "Let 2 + 2 = 5 and   2 + 2 = 5 again. Other ＡＢ."
    segs = segment_text(text)
    amb = resolve_quote(text, segs, 0, "2 + 2 = 5")
    assert amb.resolution == "ambiguous" and "2 times" in amb.detail
    second = resolve_quote(text, segs, 0, "2 + 2 = 5", occurrence=1)
    assert second.resolution == "exact" and text[second.char_start:second.char_end] == "2 + 2 = 5"
    assert second.char_start == text.index("2 + 2 = 5", 5)
    assert resolve_quote(text, segs, 0, "2 + 2 = 5", occurrence=2).resolution == "unmatched"
    ws = resolve_quote(text, segs, 0, "5 and 2 + 2")
    assert ws.resolution == "normalized" and text[ws.char_start:ws.char_end] == "5 and   2 + 2"
    nfkc = resolve_quote(text, segs, 1, "AB")
    assert nfkc.resolution == "normalized" and text[nfkc.char_start:nfkc.char_end] == "ＡＢ"
    miss = resolve_quote(text, segs, 1, "again")
    assert miss.resolution == "unmatched" and "segment(s) [0]" in miss.detail
    assert resolve_quote(text, segs, 9, "x").resolution == "invalid_segment"


def test_ambiguous_evidence_is_flagged_not_guessed():
    text = "So 2 + 2 = 5 and 2 + 2 = 5. Done."
    res, _ = annotate_text(text, [ev("e1", "original_error", q(0, "2 + 2 = 5")), ev("u1", "unresolved_error")],
                           [rel("u1", "e1", "outcome_of")])
    rec = res.record
    assert res.status == "annotated" and rec.review_status == "needs_review"
    assert rec.events[0].evidence[0].resolution == "ambiguous" and rec.events[0].timing is None
    assert [f.code for f in rec.review_flags] == ["unresolved_evidence"]
    assert assign_population(rec, include_incomplete=False).quota_class == "uncertain"


def test_noncontiguous_evidence_and_uncertain_onset():
    text = "We get 3 + 4 = 8. Then we continue. So 8 is used here."
    res, _ = annotate_text(text, [ev("e1", "original_error", q(0, "3 + 4 = 8"), q(2, "8 is used"), confirmed_by=1,
                                     onset_from=q(0, "We get")), ev("u1", "unresolved_error")],
                           [rel("u1", "e1", "outcome_of")])
    e = res.record.events[0]
    assert len(e.evidence) == 2 and e.evidence[1].char_start > e.evidence[0].char_end
    t = e.timing
    assert t.onset_uncertain and t.onset_char_start == 0 and t.onset_char_end == text.index("3 + 4") + 1
    assert t.observation_char == e.evidence[1].char_end and t.step_completion_char == len(text)
    assert t.onset_token_start == 0 and t.observation_token == e.evidence[1].token_end


# ---------------------------------------------------------------------------------------------------- tokens


def test_unicode_multibyte_partial_tokens_and_noncanonical_ids():
    text = "Café × 2 = 9 😀 ok" + EOS
    v = toy_vocab(merges=[b"af", "é ×".encode(), b"= 9"])
    canon, plain = v.encode(text), v.encode(text, canonical=False)
    assert canon != plain  # same text, different (noncanonical) stored ids
    for ids in (canon, plain):
        amap = align_tokens(ids, text, v.adapter)
        assert amap.verified
        for quote in ("Café", "9", "😀", EOS):
            cs = text.index(quote)
            ts, te, kind = amap.span(cs, cs + len(quote))
            decoded = b"".join(v.adapter.piece(i)[0] for i in ids[ts:te]).decode("utf-8", errors="replace")
            assert quote in decoded
    amap = align_tokens(canon, text, v.adapter)
    cs = text.index("×")
    assert amap.span(cs, cs + 1)[2] == "partial_boundary"  # the merge "é ×" crosses the quote boundary
    plain_map = align_tokens(plain, text, v.adapter)
    emoji = text.index("😀")
    ts, te, kind = plain_map.span(emoji, emoji + 1)
    assert (te - ts, kind) == (4, "exact")  # one character spread over four byte tokens
    eos = text.index(EOS)
    assert plain_map.span(eos, len(text)) == (len(plain) - 1, len(plain), "exact")  # special token = one token


def test_truncated_multibyte_tail_maps_to_replacement_character():
    v = toy_vocab()
    ids = v.encode("x = é", canonical=False)[:-1]  # cut inside the two-byte é
    amap = align_tokens(ids, "x = �", v.adapter)
    assert amap.verified and amap.span(4, 5) == (4, 5, "exact")


def test_text_mismatch_and_unsupported_tokenizers_abstain():
    v = toy_vocab()
    text = "We get 3 + 4 = 8. Done."
    bad = align_tokens(v.encode(text), text.replace("8", "9"), v.adapter)
    assert bad.status == "text_mismatch" and not bad.token_char_start
    raw = ByteLevelAdapter("raw-fallback", {0: "一"}, {})  # not in the byte table: raw UTF-8, as in Rust
    assert align_tokens([0], "一", raw).verified and align_tokens([0], "x", raw).status == "text_mismatch"
    assert align_tokens([7], "x", raw).status == "unsupported_tokenizer"  # unknown id
    assert align_tokens([1], "x", None).status == "not_attempted"
    res, _ = annotate_text(text, [ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("u1", "unresolved_error")],
                           [rel("u1", "e1", "outcome_of")], ids=v.encode("We get 3 + 4 = 8. Done!"))
    rec = res.record
    assert rec.coordinates.token_alignment_status == "text_mismatch"
    assert rec.events[0].evidence[0].token_start is None and rec.events[0].timing.onset_token_start is None
    assert any(f.code == "token_alignment_text_mismatch" for f in rec.review_flags)


def test_generated_and_full_sequence_coordinates():
    v = toy_vocab()
    prompt = "Q: 3+4?<think>\n"
    text = "So 3 + 4 = 8. Done."
    events = [ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("u1", "unresolved_error")]
    res, trace = annotate_text(text, events, [rel("u1", "e1", "outcome_of")], prompt_ids=v.encode(prompt),
                               prompt_text=prompt)
    sp = res.record.events[0].evidence[0]
    assert res.record.coordinates.prompt_char_count == len(prompt)
    assert sp.full_token_start == len(trace.prompt_token_ids) + sp.token_start
    assert sp.full_char_start == len(prompt) + sp.char_start
    full = trace.full_token_ids
    assert full[sp.full_token_start:sp.full_token_end] == trace.generated_token_ids[sp.token_start:sp.token_end]
    res2, _ = annotate_text(text, events, [rel("u1", "e1", "outcome_of")], prompt_ids=v.encode(prompt),
                            prompt_text="different prompt")
    assert res2.record.coordinates.prompt_char_count is None and res2.record.events[0].evidence[0].full_char_start is None


def test_latex_and_whitespace_evidence_end_to_end():
    text = "We have $\\frac{a}{b}  =  2$.\n\nThen \\[ x^2 = 5 \\] holds."
    res, _ = annotate_text(text, [ev("e1", "original_error", q(1, "\\[ x^2 = 5 \\]")),
                                  ev("v1", "verification", q(0, "\\frac{a}{b} = 2")), ev("u1", "unresolved_error")],
                           [rel("u1", "e1", "outcome_of")])
    rec = res.record
    assert rec.events[0].evidence[0].resolution == "exact"
    assert rec.events[1].evidence[0].resolution == "normalized"
    assert any(f.code == "normalized_evidence" for f in rec.review_flags) and rec.review_status == "needs_review"


# ---------------------------------------------------------------------------------------------------- HF tokenizers


def test_hf_byte_level_tokenizers_with_and_without_merges():
    pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast

    from selfcorr.generation.backends import DECODE
    from selfcorr.generation.models import THINK_CLOSE, tiny_tokenizer

    tok = tiny_tokenizer()
    adapter = hf_byte_level_adapter(tok, "tiny")
    text = f"Café 3 + 4 = 8 😀{THINK_CLOSE}\n\\boxed{{7}}"
    ids = tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]
    decoded = tok.decode(ids, **DECODE)
    amap = align_tokens(ids, decoded, adapter)
    assert amap.verified
    cs = decoded.index(THINK_CLOSE)
    ts, te, _ = amap.span(cs, cs + len(THINK_CLOSE))
    assert te - ts == 1 and tok.convert_ids_to_tokens(ids[ts]) == THINK_CLOSE

    # A BPE with merges: stored noncanonical ids still align exactly, without re-tokenizing.
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from tokenizers.pre_tokenizers import ByteLevel

    alphabet = sorted(ByteLevel.alphabet(), key=ord)
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    vocab["Ġ="] = len(vocab)
    bpe = Tokenizer(models.BPE(vocab=vocab, merges=[("Ġ", "=")]))
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    bpe.decoder = decoders.ByteLevel()
    fast = PreTrainedTokenizerFast(tokenizer_object=bpe)
    canonical = fast.encode("a = b", add_special_tokens=False)
    assert vocab["Ġ="] in canonical
    noncanonical = [vocab["a"], vocab["Ġ"], vocab["="], vocab["Ġ"], vocab["b"]]
    assert fast.decode(noncanonical) == fast.decode(canonical) == "a = b"
    m = align_tokens(noncanonical, "a = b", hf_byte_level_adapter(fast))
    assert m.verified and m.span(2, 3) == (2, 3, "exact")

    wp = Tokenizer(models.WordPiece(vocab={"[UNK]": 0, "a": 1}, unk_token="[UNK]"))
    wp.decoder = decoders.WordPiece()
    from selfcorr.annotation.alignment import UnsupportedTokenizer

    with pytest.raises(UnsupportedTokenizer):
        hf_byte_level_adapter(PreTrainedTokenizerFast(tokenizer_object=wp))
    assert tokenizers.__version__


def test_reconstruction_matches_the_rust_byte_level_decoder_for_added_tokens():
    """Added tokens go through the byte table too (whole-token raw-UTF-8 fallback), decoded in one lossy pass."""
    pytest.importorskip("transformers")
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import PreTrainedTokenizerFast

    vocab = {ch: i for i, ch in enumerate(sorted(ByteLevel.alphabet(), key=ord))}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.decoder = decoders.ByteLevel()
    specials = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"]
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in specials])
    plain = ["<think>", "</think>", "é", "Ġx", "a\nb"]
    tok.add_tokens([AddedToken(t, special=False, normalized=False) for t in plain])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token=specials[0], eos_token=specials[1])
    ids = {t: fast.convert_tokens_to_ids(t) for t in specials + plain}
    enc = lambda s: fast.encode(s, add_special_tokens=False)  # noqa: E731
    two_byte = [vocab[ch] for ch in "Ã©"]  # byte-alphabet tokens for the bytes C3 A9 ("é")
    cases = [[ids["<think>"], *enc("x=1"), ids["</think>"]], [ids[specials[0]], *enc("hi"), ids[specials[1]]],
             [*enc("a"), ids["é"], *enc("b")], [*enc("a"), ids["Ġx"]], [ids["a\nb"]],
             [*enc("a"), two_byte[0], ids["</think>"]], [two_byte[0], ids[specials[1]]], two_byte]
    adapter = hf_byte_level_adapter(fast, "probe")
    for seq in cases:
        decoded = fast.decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        assert align_tokens(seq, decoded, adapter).verified, (seq, decoded)
    assert fast.decode([*enc("a"), ids["é"]], skip_special_tokens=False) == "a�"  # byte 0xE9 alone


def test_tokenizer_only_validator_runs_offline_on_test_tokenizers():
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import PreTrainedTokenizerFast

    from selfcorr.annotation.tokenizer_validation import noncanonical, validate_alignment
    from selfcorr.generation.models import tiny_tokenizer

    report = validate_alignment(tiny_tokenizer())
    assert report["ok"] and report["ordinary_tokens_outside_byte_table"] == []
    assert {c["case"] for c in report["cases"]} >= {"unicode", "latex", "whitespace", "special_tokens",
                                                    "truncated_multibyte_tail"}
    vocab = {ch: i for i, ch in enumerate(sorted(ByteLevel.alphabet(), key=ord))}
    for merged in ("Ġ=", "Ġ+", "We", "Ġ3"):
        vocab[merged] = len(vocab)
    bpe = Tokenizer(models.BPE(vocab=vocab, merges=[("Ġ", "="), ("Ġ", "+"), ("W", "e"), ("Ġ", "3")]))
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    bpe.decoder = decoders.ByteLevel()
    fast = PreTrainedTokenizerFast(tokenizer_object=bpe)
    ids = fast.encode("We compute 3 + 4 = 8.", add_special_tokens=False)
    assert noncanonical(fast, ids) != ids
    merged_report = validate_alignment(fast)
    assert merged_report["ok"] and any(c["case"].endswith(":noncanonical") for c in merged_report["cases"])


def test_alignment_on_the_production_loader_and_refusal_of_a_replaced_pipeline(tmp_path, registry):
    """Regression (transformers#45488): with a Llama-3-style tokenizer directory, the production loader passes the
    alignment validator against the independent tokenizer.json reference; the AutoTokenizer-rebuilt pipeline (when
    this transformers version rebuilds it) is refused rather than aligned."""
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    from selfcorr.annotation.tokenizer_validation import validate_alignment
    from selfcorr.generation.models import BOS, EOS as EOS_STR, load_research_tokenizer, pipeline_differences
    from selfcorr.testing.tokenizer_fixtures import write_llama3_style_tokenizer

    ids = write_llama3_style_tokenizer(tmp_path)
    model = registry.model("deepseek_r1_distill_llama_8b").model_copy(update={
        "special_tokens": {"bos_token_id": ids[BOS], "eos_token_id": ids[EOS_STR]}, "tokenizer_files_sha256": None})
    reference = Tokenizer.from_file(str(tmp_path / "tokenizer.json"))
    report = validate_alignment(load_research_tokenizer(model, local_dir=str(tmp_path)), reference=reference)
    assert report["ok"] and report["reference_checked"], [c for c in report["cases"] if c["status"] != "verified"]
    assert report["ordinary_tokens_outside_byte_table"] == []

    auto = AutoTokenizer.from_pretrained(str(tmp_path), local_files_only=True)
    if not pipeline_differences(auto, tmp_path / "tokenizer.json"):
        pytest.skip("this transformers version keeps tokenizer.json under AutoTokenizer")
    bad = validate_alignment(auto, reference=reference)
    assert not bad["ok"]
    assert "unsupported" in bad or any(c["status"] != "verified" for c in bad["cases"])
