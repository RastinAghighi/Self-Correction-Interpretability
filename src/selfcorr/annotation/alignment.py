"""Evidence resolution and tokenizer-aware character/token alignment over the *original stored* token ids.

Token alignment never re-tokenizes text. It rebuilds the generated text from the stored ids, token by token, with
the decoding rule Stage 4 used (``decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)``, see
``generation/backends.py``), and keeps the result only when it equals ``generated_text`` exactly. Otherwise
alignment abstains (``text_mismatch`` / ``unsupported_tokenizer``) and every token coordinate stays absent.

Supported tokenizer family: Hugging Face fast tokenizers with a plain ``ByteLevel`` decoder and no normalizer
(GPT-2 byte alphabet: Llama-3 / DeepSeek-R1-Distill-Llama, the tiny test tokenizer). The reconstruction mirrors the
Rust ``ByteLevel`` decoder (``decode_chain``), verified empirically against tokenizers 0.23.3 (see
``tests/unit/test_annotation_alignment.py``): every token string, *including added tokens* such as ``<think>`` or
EOS, is mapped through the byte table when all of its characters belong to it, and contributes its raw UTF-8 bytes
otherwise; the concatenated bytes are decoded once with replacement of invalid UTF-8. A multibyte character split
across tokens therefore maps to every token holding one of its bytes, and a truncated trailing sequence maps to
U+FFFD. Parity with the pinned DeepSeek tokenizer is checked by ``scripts/validate_tokenizer_alignment.py``
(tokenizer files only); vLLM detokenization parity is a separate GPU item (docs/ANNOTATION_METHODOLOGY.md §6).
"""

from __future__ import annotations

import codecs
import hashlib
import json
import threading
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from .segmentation import TextSegment


class UnsupportedTokenizer(Exception):
    pass


# ---------------------------------------------------------------------------------------------- tokenizer adapters


def _gpt2_byte_decoder() -> dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


@dataclass
class ByteLevelAdapter:
    """``piece(id)`` -> (bytes, is_added). ``token_strings`` maps id -> token string for ordinary tokens;
    ``added`` maps id -> content for added tokens. Both go through the Rust ``ByteLevel`` byte mapping."""

    tokenizer_id: str
    token_strings: Mapping[int, str]
    added: Mapping[int, str]
    _decoder: dict[str, int] = field(default_factory=_gpt2_byte_decoder, repr=False)

    def piece(self, token_id: int) -> tuple[bytes, bool]:
        added = token_id in self.added
        s = self.added[token_id] if added else self.token_strings.get(token_id)
        if s is None:
            raise UnsupportedTokenizer(f"token id {token_id} is not in the vocabulary")
        if all(ch in self._decoder for ch in s):
            return bytes(self._decoder[ch] for ch in s), added
        return s.encode("utf-8"), added  # Rust fallback: the whole token as raw UTF-8


class _LazyVocab(Mapping[int, str]):
    def __init__(self, tokenizer: Any):
        self._tok, self._cache = tokenizer, {}

    def __getitem__(self, key: int) -> str:
        if key not in self._cache:
            value = self._tok.convert_ids_to_tokens(int(key))
            if value is None:
                raise KeyError(key)
            self._cache[key] = value
        return self._cache[key]

    def get(self, key, default=None):  # type: ignore[override]
        try:
            return self[key]
        except (KeyError, IndexError, TypeError):
            return default

    def __iter__(self):  # pragma: no cover - not needed
        raise NotImplementedError

    def __len__(self) -> int:  # pragma: no cover - not needed
        return len(self._tok)


def hf_byte_level_adapter(tokenizer: Any, tokenizer_id: Optional[str] = None) -> ByteLevelAdapter:
    """Adapter for a Hugging Face *fast* tokenizer whose decoder is ``ByteLevel`` (refuses anything else)."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        raise UnsupportedTokenizer("only Hugging Face fast tokenizers are supported")
    spec = json.loads(backend.to_str())
    decoder = spec.get("decoder") or {}
    kinds = [decoder.get("type")] + [d.get("type") for d in decoder.get("decoders", []) or []]
    if "ByteLevel" not in kinds or any(k not in ("ByteLevel", "Sequence", None) for k in kinds):
        raise UnsupportedTokenizer(f"decoder {kinds} is not a plain ByteLevel decoder")
    if spec.get("normalizer") is not None:
        raise UnsupportedTokenizer("tokenizers with a normalizer are not supported (decode is not byte-exact)")
    added = {int(i): t.content for i, t in tokenizer.added_tokens_decoder.items()}
    name = tokenizer_id or getattr(tokenizer, "name_or_path", None) or "hf-fast-byte-level"
    return ByteLevelAdapter(str(name), _LazyVocab(tokenizer), added)


# ---------------------------------------------------------------------------------------------- alignment


_ERRORS = threading.local()


def _record_error(exc: UnicodeDecodeError):
    _ERRORS.items.append((exc.start, exc.end))
    return "�", exc.end


codecs.register_error("selfcorr-align-record", _record_error)


def _lossy_chars(data: bytes) -> tuple[str, list[int]]:
    """Decode UTF-8 with replacement; return (text, char index of every byte)."""
    _ERRORS.items = []
    text = data.decode("utf-8", errors="selfcorr-align-record")
    err = dict(_ERRORS.items)
    char_of_byte, pos = [0] * len(data), 0
    for k, ch in enumerate(text):
        end = err.pop(pos) if pos in err else pos + len(ch.encode("utf-8"))
        for b in range(pos, end):
            char_of_byte[b] = k
        pos = end
    if pos != len(data):  # pragma: no cover - guarded by construction
        raise UnsupportedTokenizer("byte/char accounting failed")
    return text, char_of_byte


@dataclass(frozen=True)
class TokenAlignmentMap:
    """Per stored token: the half-open character range of the decoded text it contributes to."""

    status: str                         # verified | text_mismatch | unsupported_tokenizer | not_attempted
    detail: str
    tokenizer_id: Optional[str]
    token_char_start: tuple[int, ...] = ()
    token_char_end: tuple[int, ...] = ()
    prompt_char_count: Optional[int] = None

    @property
    def verified(self) -> bool:
        return self.status == "verified"

    def span(self, cs: int, ce: int) -> tuple[int, int, str]:
        """Token span covering characters [cs, ce): (start, end, 'exact' | 'partial_boundary')."""
        hit = [i for i, (a, b) in enumerate(zip(self.token_char_start, self.token_char_end)) if a < ce and b > cs]
        if not hit:
            raise ValueError(f"no token covers characters [{cs}, {ce})")
        ts, te = hit[0], hit[-1] + 1
        exact = all(cs <= self.token_char_start[i] and self.token_char_end[i] <= ce for i in range(ts, te))
        return ts, te, "exact" if exact else "partial_boundary"

    def first_token_at(self, char: int) -> int:
        """Earliest token that contributes to character ``char`` or later (onset token)."""
        for i, b in enumerate(self.token_char_end):
            if b > char:
                return i
        return len(self.token_char_end)

    def prefix_tokens(self, char: int) -> int:
        """Smallest t such that tokens[:t] decode to at least characters [0, char) (observation boundaries)."""
        t = 0
        for i, a in enumerate(self.token_char_start):
            if a < char and self.token_char_end[i] > a:
                t = i + 1
        return t


def _char_ranges(ids: Sequence[int], adapter: ByteLevelAdapter) -> tuple[str, list[int], list[int]]:
    """One lossy UTF-8 decode over all token bytes; per-token half-open character ranges."""
    data, bounds = bytearray(), []
    for tid in ids:
        piece, _ = adapter.piece(tid)
        bounds.append((len(data), len(data) + len(piece)))
        data += piece
    text, char_of_byte = _lossy_chars(bytes(data))
    starts, ends = [], []
    for b0, b1 in bounds:
        if b1 > b0:
            starts.append(char_of_byte[b0])
            ends.append(char_of_byte[b1 - 1] + 1)
        else:  # zero-byte token: empty range at the current position
            at = char_of_byte[b0] if b0 < len(char_of_byte) else len(text)
            starts.append(at)
            ends.append(at)
    return text, starts, ends


def align_tokens(generated_ids: Sequence[int], generated_text: str, adapter: Optional[ByteLevelAdapter], *,
                 prompt_ids: Sequence[int] = (), prompt_text: Optional[str] = None) -> TokenAlignmentMap:
    if adapter is None:
        return TokenAlignmentMap("not_attempted", "no tokenizer adapter supplied", None)
    try:
        rebuilt, starts, ends = _char_ranges(list(generated_ids), adapter)
        prompt_chars = None
        if prompt_text is not None and prompt_ids:
            prompt_rebuilt, _, _ = _char_ranges(list(prompt_ids), adapter)
            prompt_chars = len(prompt_text) if prompt_rebuilt == prompt_text else None
    except UnsupportedTokenizer as exc:
        return TokenAlignmentMap("unsupported_tokenizer", str(exc), adapter.tokenizer_id)
    if rebuilt != generated_text:
        k = next((j for j, (a, b) in enumerate(zip(rebuilt, generated_text)) if a != b),
                 min(len(rebuilt), len(generated_text)))
        return TokenAlignmentMap("text_mismatch", f"decoded stored ids differ from generated_text at char {k}",
                                 adapter.tokenizer_id)
    return TokenAlignmentMap("verified", "", adapter.tokenizer_id, tuple(starts), tuple(ends), prompt_chars)


# ---------------------------------------------------------------------------------------------- evidence


@dataclass(frozen=True)
class ResolvedQuote:
    resolution: str                    # exact | normalized | ambiguous | unmatched | invalid_segment
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    detail: str = ""


def _occurrences(hay: str, needle: str) -> list[int]:
    out, k = [], hay.find(needle)
    while k != -1:
        out.append(k)
        k = hay.find(needle, k + 1)
    return out


def _normalize_with_map(s: str) -> tuple[str, list[int]]:
    """Whitespace runs -> one space, per-character NFKC; returns (normalized, original index of each char)."""
    out, idx, i = [], [], 0
    while i < len(s):
        if s[i].isspace():
            j = i
            while j < len(s) and s[j].isspace():
                j += 1
            out.append(" ")
            idx.append(i)
            i = j
            continue
        for ch in unicodedata.normalize("NFKC", s[i]):
            out.append(ch)
            idx.append(i)
        i += 1
    return "".join(out), idx


def _pick(positions: list[int], occurrence: Optional[int]) -> tuple[Optional[int], str]:
    if occurrence is None:
        if len(positions) == 1:
            return positions[0], ""
        return None, f"quote occurs {len(positions)} times in the segment and no occurrence was given"
    if occurrence < len(positions):
        return positions[occurrence], ""
    return None, f"occurrence {occurrence} requested but the quote occurs {len(positions)} time(s)"


def resolve_quote(text: str, segments: Sequence[TextSegment], segment_id: int, quote: str,
                  occurrence: Optional[int] = None) -> ResolvedQuote:
    """Exact match inside the named segment; a whitespace/NFKC-normalized match is accepted only as a flagged
    ``normalized`` resolution. Ambiguity and absence are reported, never guessed."""
    if not 0 <= segment_id < len(segments):
        return ResolvedQuote("invalid_segment", detail=f"segment {segment_id} does not exist")
    seg = segments[segment_id]
    hay = text[seg.char_start:seg.char_end]
    hits = _occurrences(hay, quote)
    if hits:
        at, why = _pick(hits, occurrence)
        if at is None:
            return ResolvedQuote("ambiguous" if occurrence is None else "unmatched", detail=why)
        return ResolvedQuote("exact", seg.char_start + at, seg.char_start + at + len(quote))
    norm_hay, index = _normalize_with_map(hay)
    norm_q, _ = _normalize_with_map(quote.strip())
    if not norm_q.strip():
        return ResolvedQuote("unmatched", detail="quote is empty after normalization")
    hits = _occurrences(norm_hay, norm_q)
    if not hits:
        where = [s.segment_id for s in segments if quote in text[s.char_start:s.char_end]]
        hint = f"; found verbatim in segment(s) {where}" if where else ""
        return ResolvedQuote("unmatched", detail="quote not found in the segment" + hint)
    at, why = _pick(hits, occurrence)
    if at is None:
        return ResolvedQuote("ambiguous" if occurrence is None else "unmatched", detail="normalized match: " + why)
    start = index[at]
    last = index[at + len(norm_q) - 1]
    end = last + 1
    while end < len(hay) and hay[last].isspace() and hay[end].isspace():
        end += 1
    return ResolvedQuote("normalized", seg.char_start + start, seg.char_start + end,
                         detail="matched after whitespace/NFKC normalization")


def sha256_ids(ids: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

