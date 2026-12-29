"""Near-duplicate candidate retrieval with MinHash-LSH. Two interchangeable backends:

* ``datatrove`` - the official DataTrove implementation (huggingface/datatrove, Apache-2.0, pinned 0.10.1):
  ``MinhashDedupSignature`` (stage 1) and ``MinhashDedupBuckets`` (stage 2) from
  ``datatrove/pipeline/dedup/minhash.py``, run unmodified. A pair is a candidate when its signatures collide in at
  least one LSH bucket; the score is the fraction of buckets that collide. Configured for mathematics: DataTrove's
  default text normalization maps every number to "0" and strips punctuation (so ``5+7`` and ``9-3`` become
  identical), which is turned off here, and a math-symbol word tokenizer replaces the spaCy default.
* ``native``    - a self-contained numpy MinHash over character shingles with an estimated-Jaccard check, kept for
  comparison (``selfcorr.dedup.minhash.native_candidates``).

MinHash retrieves *candidates*; it is not evidence of equivalence. Every candidate goes to the equivalence judge
(``engine`` ``judge`` stage) unless the configuration explicitly auto-accepts, which blocks a final release.
"""

from __future__ import annotations

import json
import re
import shutil
import struct
import zlib
from pathlib import Path
from typing import Callable, Iterable, Iterator, Literal, Optional, Sequence

import numpy as np
from pydantic import Field

from ..config.schema import StrictModel
from ..errors import ConfigError

DATATROVE_VERSION = "0.10.1"
_MATH_TOKEN = re.compile(r"\w+|[^\w\s]")


class NativeMinHashCfg(StrictModel):
    shingle_chars: int = Field(5, ge=1)
    num_perm: int = Field(128, ge=8)
    bands: int = Field(32, ge=1)
    jaccard_threshold: float = Field(0.75, gt=0, le=1)
    max_bucket: int = Field(200, ge=2)
    chunk_size: int = Field(50000, ge=1)


class DataTroveTextNorm(StrictModel):
    lowercase: bool = True
    norm_whitespace: bool = True
    remove_punctuation: bool = False      # DataTrove default True: would erase + - = ^ ( ) etc.
    norm_unicode_diacritics: bool = False
    norm_numbers: bool = False            # DataTrove default True: would map every number to 0
    norm_weekdays: bool = False
    norm_monthnames: bool = False


class DataTroveMinHashCfg(StrictModel):
    n_grams: int = Field(3, ge=1)
    num_buckets: int = Field(14, ge=1)
    hashes_per_bucket: int = Field(8, ge=1)
    seed: int = 1
    hash_fc: Literal["sha1", "xxhash"] = "sha1"
    precision: Literal[32, 64] = 64
    tokenizer: Literal["math_symbols"] = "math_symbols"
    norm: DataTroveTextNorm = DataTroveTextNorm()


class MinHashCfg(StrictModel):
    enabled: bool = True
    backend: Literal["datatrove", "native"] = "datatrove"
    native: NativeMinHashCfg = NativeMinHashCfg()
    datatrove: DataTroveMinHashCfg = DataTroveMinHashCfg()


def backend_spec(cfg: MinHashCfg) -> dict:
    if cfg.backend == "datatrove":
        return {"backend": "datatrove", "version": _datatrove_version(), "license": "Apache-2.0",
                "steps": ["MinhashDedupSignature", "MinhashDedupBuckets"]}
    return {"backend": "native"}


def _datatrove_version() -> str:
    try:
        from importlib.metadata import version

        return version("datatrove")
    except Exception:  # pragma: no cover - not installed
        return "not-installed"


# -- native -------------------------------------------------------------------------------------------------------


def native_params(cfg: NativeMinHashCfg) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1234567)
    a = rng.integers(1, 2 ** 63, size=cfg.num_perm, dtype=np.uint64) | np.uint64(1)
    b = rng.integers(0, 2 ** 63, size=cfg.num_perm, dtype=np.uint64)
    return a, b


def native_signature(text: str, a: np.ndarray, b: np.ndarray, k: int) -> np.ndarray:
    data = text.encode("utf-8")
    shingles = {data[i:i + k] for i in range(max(1, len(data) - k + 1))}
    x = np.fromiter((zlib.crc32(s) for s in shingles), dtype=np.uint64, count=len(shingles))
    h = (a[:, None] * x[None, :] + b[:, None]) >> np.uint64(32)
    return h.min(axis=1).astype(np.uint32)


def _note_cap(stats: Optional[dict], members: Iterable[int], cap: int) -> None:
    """GD-I1: a collision group above the cap is searched only in part. The omission is counted, never silent."""
    if stats is None:
        return
    members = [int(m) for m in members]
    size = len(members)
    affected = stats.setdefault("members_of_capped_groups", [])
    stats["cap"] = cap
    stats["largest_group"] = max(stats.get("largest_group", 0), size)
    stats.setdefault("capped_groups", 0)
    stats.setdefault("group_pairs_not_compared", 0)      # per collision group; one pair can be missed in several groups
    if size > cap:
        stats["capped_groups"] += 1
        stats["members_of_capped_groups"] = sorted(set(affected) | set(members))
        stats["group_pairs_not_compared"] += size * (size - 1) // 2 - cap * (cap - 1) // 2


def native_band_pairs(sig: np.ndarray, cfg: NativeMinHashCfg, band: int, note: Callable[[Sequence[int]], None]) -> Iterator[tuple[int, int, float]]:
    """The candidate pairs ``(i, j, estimate)``, ``i < j``, of one band. ``note`` gets the members of every collision group before the cap is applied."""
    n, rows, mult = sig.shape[0], cfg.num_perm // cfg.bands, np.uint64(0x9E3779B97F4A7C15)
    key = np.zeros(n, dtype=np.uint64)
    for j in range(band * rows, (band + 1) * rows):
        key = (key * mult) ^ sig[:, j].astype(np.uint64)
    order = np.argsort(key, kind="stable")
    sk = key[order]
    bounds = np.flatnonzero(np.diff(sk)) + 1
    for s, e in zip(np.concatenate([[0], bounds]), np.concatenate([bounds, [n]])):
        if e - s < 2:
            continue
        note(order[s:e])
        members = order[s:min(e, s + cfg.max_bucket)]
        # all pairs inside the bucket (capped): comparing only to the first member would let one dissimilar
        # first member hide duplicates among the others
        m = sig[members]
        est = (m[:, None, :] == m[None, :, :]).mean(axis=2)
        for x, y in zip(*np.nonzero(np.triu(est >= cfg.jaccard_threshold, k=1))):
            i, j = sorted((int(members[x]), int(members[y])))
            yield i, j, float(est[x, y])


def native_candidates(sig: np.ndarray, cfg: NativeMinHashCfg, stats: Optional[dict] = None) -> list[tuple[int, int, float]]:
    """LSH over precomputed signatures (row i = item i, 0-based); keeps pairs whose estimated Jaccard passes.
    ``stats`` receives what the ``max_bucket`` cap left out."""
    edges: dict[tuple[int, int], float] = {}
    for band in range(cfg.bands):
        for i, j, est in native_band_pairs(sig, cfg, band, lambda members: _note_cap(stats, members, cfg.max_bucket)):
            edges[(i, j)] = max(edges.get((i, j), 0.0), est)
    return [(i, j, s) for (i, j), s in sorted(edges.items())]


def native_pairs(texts: list[str], cfg: NativeMinHashCfg, stats: Optional[dict] = None) -> list[tuple[int, int, float]]:
    """Texts must already be normalized the way the engine normalizes them (``engine.normalize``)."""
    """Convenience for evaluation: signatures + LSH for an in-memory list (0-based indices)."""
    if not texts:
        return []
    a, b = native_params(cfg)
    sig = np.stack([native_signature(t, a, b, cfg.shingle_chars) for t in texts])
    return native_candidates(sig, cfg, stats)


# -- DataTrove ----------------------------------------------------------------------------------------------------


def _datatrove_objects(cfg: DataTroveMinHashCfg):
    try:
        from datatrove.pipeline.dedup.minhash import MinhashConfig
        from datatrove.utils.hashing import HashConfig
        from datatrove.utils.logging import logger
        from datatrove.utils.text import TextNormConfig
        from datatrove.utils.word_tokenizers import WordTokenizer
    except ImportError as exc:
        raise ConfigError("the datatrove MinHash backend needs `pip install -e .[dedup]` (datatrove==0.10.1, regex, "
                          "tokenizers)") from exc
    logger.disable("datatrove")  # its per-bucket INFO logging is very verbose

    class MathSymbolTokenizer(WordTokenizer):
        """Words, numbers and each mathematical symbol as separate tokens (no spaCy dependency)."""

        def word_tokenize(self, text: str) -> list[str]:
            return _MATH_TOKEN.findall(text)

        def sent_tokenize(self, text: str) -> list[str]:
            return [text]

        def span_tokenize(self, text: str) -> list[tuple[int, int]]:
            return [m.span() for m in _MATH_TOKEN.finditer(text)]

    mc = MinhashConfig(n_grams=cfg.n_grams, num_buckets=cfg.num_buckets, hashes_per_bucket=cfg.hashes_per_bucket,
                       seed=cfg.seed, norm_config=TextNormConfig(**cfg.norm.model_dump()),
                       hash_config=HashConfig(precision=cfg.precision, hash_fc=cfg.hash_fc))
    return mc, MathSymbolTokenizer()


def datatrove_stages(texts: Iterable[str], cfg: DataTroveMinHashCfg, workdir: Path, n_expected: Optional[int] = None):
    """DataTrove MinHash stages 1-2 over ``texts`` (item i = i-th text, 0-based) in ``workdir``. Returns (configuration, number of documents).

    Resumable: each stage writes into ``*.partial`` and is renamed with a completion marker, so an interrupted
    stage is redone from scratch and a completed one is reused."""
    from datatrove.data import Document
    from datatrove.pipeline.dedup.minhash import MinhashDedupBuckets, MinhashDedupSignature

    mc, tokenizer = _datatrove_objects(cfg)
    workdir.mkdir(parents=True, exist_ok=True)
    sigs, buckets = workdir / "sigs", workdir / "buckets"
    marker = workdir / "stages.json"
    done = json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else {}
    if not done.get("signatures"):
        tmp = workdir / "sigs.partial"
        for d in (tmp, sigs):
            if d.exists():
                shutil.rmtree(d)
        step = MinhashDedupSignature(output_folder=str(tmp), config=mc, language=tokenizer)
        n = 0

        def docs():
            nonlocal n
            for i, t in enumerate(texts):
                n += 1
                yield Document(text=t, id=str(i))

        step.run(docs(), rank=0, world_size=1)
        if n_expected is not None and n != n_expected:
            raise ConfigError(f"datatrove signatures: read {n} texts, expected {n_expected}")
        tmp.rename(sigs)
        done = {"signatures": True, "documents": n}
        marker.write_text(json.dumps(done), encoding="utf-8")
    if not done.get("buckets"):
        tmp = workdir / "buckets.partial"
        for d in (tmp, buckets):
            if d.exists():
                shutil.rmtree(d)
        for bucket in range(mc.num_buckets):
            MinhashDedupBuckets(input_folder=str(sigs), output_folder=str(tmp), config=mc).run(
                None, rank=bucket, world_size=mc.num_buckets)
        tmp.rename(buckets)
        done["buckets"] = True
        marker.write_text(json.dumps(done), encoding="utf-8")
    return mc, done["documents"]


def datatrove_unsigned(workdir: Path, mc, documents: int) -> list[int]:
    """Texts that are too short for one n-gram: they have no signature and meet nobody here (GD-I1.1)."""
    width = np.dtype([("hashes", mc.hash_config.np_dtype, (mc.hashes_per_bucket,)), ("item", "<u4")])
    signed = np.zeros(documents, dtype=bool)
    for p in sorted((workdir / "sigs" / "bucket_000").glob("*.minhash.sig")):
        signed[np.frombuffer(p.read_bytes(), dtype=width)["item"]] = True
    return [int(i) for i in np.flatnonzero(~signed)]


def datatrove_groups(workdir: Path) -> Iterator[tuple[int, list[list[int]]]]:
    """(bucket, collision groups). Each .dups file lists *consecutive* equal signatures of one bucket (a chain a-b, b-c). All members of a
    chain share that bucket signature, so the chain is one group."""
    for number, path in enumerate(sorted((workdir / "buckets").glob("*.dups"))):
        parent: dict[int, int] = {}

        def find(x: int) -> int:
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for _f1, d1, _f2, d2 in struct.iter_unpack("<4I", path.read_bytes()):
            ra, rb = find(d1), find(d2)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
        groups: dict[int, list[int]] = {}
        for x in list(parent):
            groups.setdefault(find(x), []).append(x)
        yield number, [sorted(m) for m in groups.values()]


def datatrove_candidates(texts: Iterable[str], cfg: DataTroveMinHashCfg, workdir: Path,
                         n_expected: Optional[int] = None, max_group: int = 200,
                         stats: Optional[dict] = None) -> list[tuple[int, int, float]]:
    """Every pair of a collision group (capped at ``max_group`` members); the score is the fraction of buckets in which a pair collides.
    ``stats`` receives what the cap left out and which texts have no signature."""
    mc, documents = datatrove_stages(texts, cfg, workdir, n_expected)
    if stats is not None:
        stats["members_without_signature"] = datatrove_unsigned(workdir, mc, documents)
    hits: dict[tuple[int, int], int] = {}
    for _, groups in datatrove_groups(workdir):
        for members in groups:
            _note_cap(stats, members, max_group)
            members = members[:max_group]
            for x in range(len(members)):
                for y in range(x + 1, len(members)):
                    key = (members[x], members[y])
                    hits[key] = hits.get(key, 0) + 1
    return [(i, j, round(c / mc.num_buckets, 6)) for (i, j), c in sorted(hits.items())]
