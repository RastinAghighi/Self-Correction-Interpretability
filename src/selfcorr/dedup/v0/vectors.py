"""Dense vectors of complete task renderings (SR1-SR10).

Every input is measured with the tokenizer of the embedding model, with its special tokens. An input that does not fit is **recorded as
unsearchable** and never cut; a longer context is never used silently. Vectors are normalized and stored as FP32. One vector serves every node with
the same complete input, and nothing else is shared: the key is the digest of the text under one fixed embedding identity.

A shard is a plain ``.npy`` file; a sidecar names its rows, shape, data type, coverage and embedding identity. Nothing is read before the file has
been compared with its digest."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Protocol, Sequence

import numpy as np

from ...data.store import atomic_write_json, sha256_file
from ...errors import ConfigError, SafetyGateError
from ...storage.ids import content_digest
from ..references import describes_itself
from .config import EmbeddingCfg
from .records import RENDERING, text_of
from .state import State, StateError, rows_digest

VECTORS = "gd-v0-vectors-v1"
NORM_LIMIT = 1e-6                                                                # a normalized FP32 vector of a few thousand dimensions is far closer to 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS vector (rendering TEXT PRIMARY KEY, shard TEXT, row INT, tokens INT, status TEXT, unit TEXT) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS shard (name TEXT PRIMARY KEY, rows INT, dim INT, dtype TEXT, sha TEXT, order_sha TEXT, norm_error REAL, identity TEXT) WITHOUT ROWID;
"""
TABLES = {"vector": "rendering", "shard": "name"}


class CompleteEmbedder(Protocol):
    test_only: bool

    def spec(self) -> dict: ...

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Tokens of the complete model input, special tokens included, without any truncation."""
        ...

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


def embedding_identity(embedder: Any, cfg: EmbeddingCfg) -> dict:
    """What decides a vector. Shards of another identity are never used."""
    if not describes_itself(embedder, "encode", "count_tokens", on_object=False):
        raise ConfigError("the embedder does not describe itself; its vectors could not be told apart from others")
    d = {"version": VECTORS, "rendering": RENDERING, "instruction": None, "model": cfg.model, "revision": cfg.revision, "representation": cfg.representation,
         "dimension": cfg.dimension, "max_input_tokens": cfg.max_input_tokens, "overlength": "unsearchable, never cut", "normalized": "l2", "dtype": "float32",
         "embedder": embedder.spec()}
    return {**d, "sha256": content_digest(d)}


def normalized(raw: Any, rows: int, dim: int) -> tuple[np.ndarray, float]:
    """Checked and normalized FP32 rows with the largest deviation of a stored norm from 1."""
    raw = np.asarray(raw)
    if raw.dtype not in (np.float32, np.float64):
        raise ConfigError(f"vectors of type {raw.dtype} are refused: reduced precision is not used")
    if raw.shape != (rows, dim):
        raise ConfigError(f"the embedder returned {raw.shape}, expected {(rows, dim)}")
    x = raw.astype(np.float64)
    if not np.isfinite(x).all():
        raise ConfigError("a vector holds a non-finite value")
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if (norm == 0).any() or not np.isfinite(norm).all():
        raise ConfigError("a vector is zero or too large: its direction is undefined")
    out = (x / norm).astype(np.float32)
    return out, norm_error(out)


def norm_error(m: np.ndarray) -> float:
    if not np.isfinite(m).all():
        raise StateError("a stored vector holds a non-finite value")
    err = float(np.abs(np.linalg.norm(m.astype(np.float64), axis=1) - 1).max()) if len(m) else 0.0
    if not err <= NORM_LIMIT:
        raise StateError("a stored vector is not normalized")
    return err


def _save(path: Path, m: np.ndarray) -> str:
    tmp = path.with_name(path.name + ".partial")
    with open(tmp, "wb") as fh:
        np.save(fh, m)
        fh.flush()
        os.fsync(fh.fileno())
    sha = sha256_file(tmp)
    os.replace(tmp, path)
    return sha


class ReusableVectors:
    """Shards of an earlier run with the same embedding identity (IA15). Any other identity gives nothing."""

    def __init__(self, directory: Path, identity: str):
        self.where: dict[str, tuple[Path, int]] = {}
        self.open: dict[Path, np.ndarray] = {}
        self.reused = 0
        for side in sorted(Path(directory).glob("*.json")):
            s = json.loads(side.read_text(encoding="utf-8"))
            f = side.with_suffix(".npy")
            if s.get("identity") != identity or not f.is_file() or sha256_file(f) != s["sha256"]:
                continue
            for i, r in enumerate(s["renderings"]):
                self.where[r] = (f, i)

    def get(self, rendering: str) -> Optional[np.ndarray]:
        if rendering not in self.where:
            return None
        f, i = self.where[rendering]
        if f not in self.open:
            self.open.clear()                                                    # one shard at a time: the order of the new shards follows the digests
            self.open[f] = np.load(f, mmap_mode="r", allow_pickle=False)
        self.reused += 1
        return np.asarray(self.open[f][i], dtype=np.float32)


def _units(state: State, size: int, key: str) -> dict[str, str]:
    """``size`` consecutive renderings in the order of their digests."""
    n = state.db.execute("SELECT COUNT(DISTINCT rendering) FROM node").fetchone()[0]
    return {f"v{i:06d}": key for i in range(math.ceil(n / size))}


def store(state: State, cfg: EmbeddingCfg, embedder: Any, *, reuse: Optional[ReusableVectors] = None, stop_after: Optional[int] = None, log: Any = lambda m: None) -> dict:
    """Stage ``vectors``. A unit is one shard: its file is complete and synchronized before the transaction that names it."""
    identity = embedding_identity(embedder, cfg)
    key = content_digest([state.require("records")["sha256"], identity["sha256"], cfg.shard_rows])
    if state.done("vectors"):
        out = state.require("vectors", key)
        open_shards(state)
        return out
    folder = state.root / "vectors"
    folder.mkdir(exist_ok=True)
    expected = _units(state, cfg.shard_rows, key)
    done = 0
    for unit in state.pending("vectors", expected):
        if stop_after is not None and done >= stop_after:
            raise Interrupted(f"stopped after {done} shards, as requested")
        i = int(unit[1:])
        shas = [r[0] for r in state.db.execute("SELECT DISTINCT rendering FROM node ORDER BY rendering LIMIT ? OFFSET ?", (cfg.shard_rows, i * cfg.shard_rows))]
        texts = [text_of(state, s) for s in shas]
        tokens = []
        for s in range(0, len(texts), cfg.batch_size):
            part = embedder.count_tokens(texts[s:s + cfg.batch_size])
            if len(part) != len(texts[s:s + cfg.batch_size]) or any(not isinstance(x, int) or isinstance(x, bool) or x < 1 for x in part):
                raise ConfigError("the tokenizer did not measure every input")
            tokens += part
        fits = [j for j, n in enumerate(tokens) if n <= cfg.max_input_tokens]
        mat = np.zeros((len(fits), cfg.dimension), dtype=np.float32)
        ask = []
        for r, j in enumerate(fits):
            old = reuse.get(shas[j]) if reuse else None
            if old is None:
                ask.append((r, j))
            elif old.shape != (cfg.dimension,):
                raise StateError("a reusable vector has another dimension")
            else:
                mat[r] = old
        for s in range(0, len(ask), cfg.batch_size):
            part = ask[s:s + cfg.batch_size]
            got, _ = normalized(embedder.encode([texts[j] for _, j in part]), len(part), cfg.dimension)
            mat[[r for r, _ in part]] = got
        err = norm_error(mat)
        rows = [shas[j] for j in fits]
        f = folder / f"{unit}.npy"
        sha = _save(f, mat)
        order = content_digest(rows)
        atomic_write_json(f.with_suffix(".json"), {"version": VECTORS, "renderings": rows, "shape": list(mat.shape), "dtype": "float32", "sha256": sha, "identity": identity["sha256"],
                                                   "not_searchable": [shas[j] for j in range(len(shas)) if j not in set(fits)]})
        place = {j: r for r, j in enumerate(fits)}
        out = [(shas[j], unit if j in place else None, place.get(j), tokens[j], "embedded" if j in place else "too_long", unit) for j in range(len(shas))]
        n, d = rows_digest(out)
        with state.transaction() as db:
            db.executemany("INSERT INTO vector VALUES (?,?,?,?,?,?)", out)
            db.execute("INSERT INTO shard VALUES (?,?,?,?,?,?,?,?)", (unit, len(rows), cfg.dimension, "float32", sha, order, err, identity["sha256"]))
            state.put_unit(db, "vectors", unit, key, n, d)
        done += 1
        log(f"[v0] {unit}: {len(rows)} vectors, {len(shas) - len(rows)} inputs too long")
    audit(state)
    state.check_units("vectors", lambda u: state.stream("SELECT * FROM vector WHERE unit = ? ORDER BY rendering", (u,)))
    c = state.db.execute("SELECT COUNT(*), SUM(status = 'too_long'), MAX(tokens), SUM(tokens) FROM vector").fetchone()
    state.seal("vectors", key, {"identity": identity, "inputs": c[0], "too_long": c[1], "longest_input_tokens": c[2], "input_tokens": c[3],
                                "norm_error": state.db.execute("SELECT COALESCE(MAX(norm_error), 0) FROM shard").fetchone()[0]}, expected_units=expected)
    s = state.require("vectors", key)
    return {**s, "detail": {**s["detail"], "reused": reuse.reused if reuse else 0}}  # how the vectors were obtained is reported, and is no part of their identity


class Interrupted(SafetyGateError):
    """An orderly interruption that the caller asked for."""


def audit(state: State) -> None:
    """Every rendering of a node has exactly one entry, and every shard holds exactly its rows."""
    a = state.db.execute("SELECT COUNT(*) FROM (SELECT DISTINCT rendering FROM node EXCEPT SELECT rendering FROM vector)").fetchone()[0]
    b = state.db.execute("SELECT COUNT(*) FROM (SELECT rendering FROM vector EXCEPT SELECT rendering FROM node)").fetchone()[0]
    if a or b:
        raise StateError(f"vectors: {a} renderings have no entry, {b} entries belong to no node")
    for name, rows, order in state.db.execute("SELECT name, rows, order_sha FROM shard").fetchall():
        have = [r[0] for r in state.db.execute("SELECT rendering FROM vector WHERE shard = ? ORDER BY row", (name,))]
        if len(have) != rows or content_digest(have) != order:
            raise StateError(f"vectors: the rows of the shard {name} were changed")


def open_shards(state: State) -> dict[str, np.ndarray]:
    """Memory-mapped shards after a comparison with their digests."""
    out = {}
    for name, rows, dim, dtype, sha in state.db.execute("SELECT name, rows, dim, dtype, sha FROM shard ORDER BY name"):
        f = state.root / "vectors" / f"{name}.npy"
        if not f.is_file() or sha256_file(f) != sha:
            raise StateError(f"vectors: the shard {name} is missing or damaged")
        m = np.load(f, mmap_mode="r", allow_pickle=False)
        if m.shape != (rows, dim) or str(m.dtype) != dtype:
            raise StateError(f"vectors: the shard {name} has another shape or type")
        out[name] = m
    return out


class NodeVectors:
    """The vectors of nodes in the order of their numbers, gathered in blocks. In memory: three small integers per node."""

    def __init__(self, state: State, shards: Mapping[str, np.ndarray], kind: str):
        names = sorted(shards)
        index = {n: i for i, n in enumerate(names)}
        self.shards = [shards[n] for n in names]
        self.dim = self.shards[0].shape[1] if names else 0
        n = state.db.execute(f"SELECT COUNT(*) FROM node JOIN vector USING (rendering) WHERE node.{kind} = 1 AND vector.status = 'embedded'").fetchone()[0]
        self.num, self.shard, self.row = np.empty(n, np.int64), np.empty(n, np.int32), np.empty(n, np.int64)
        for i, (num, s, r) in enumerate(state.stream(f"SELECT num, shard, row FROM node JOIN vector USING (rendering) WHERE node.{kind} = 1 AND vector.status = 'embedded' ORDER BY num")):
            self.num[i], self.shard[i], self.row[i] = num, index[s], r

    def __len__(self) -> int:
        return len(self.num)

    def subset(self, nums: Sequence[int]) -> "NodeVectors":
        out = object.__new__(NodeVectors)
        out.shards, out.dim = self.shards, self.dim
        want = np.asarray(sorted(nums), dtype=np.int64)
        at = np.searchsorted(self.num, want)
        if len(want) and (at >= len(self.num)).any() or (len(want) and (self.num[np.minimum(at, max(len(self.num) - 1, 0))] != want).any()):
            raise StateError("a node of the subset has no vector")
        out.num, out.shard, out.row = self.num[at], self.shard[at], self.row[at]
        return out

    def block(self, lo: int, hi: int) -> np.ndarray:
        return self.gather(np.arange(lo, min(hi, len(self))))

    def gather(self, at: np.ndarray) -> np.ndarray:
        out = np.empty((len(at), self.dim), dtype=np.float32)
        shard, row = self.shard[at], self.row[at]
        for s in np.unique(shard):
            pick = np.flatnonzero(shard == s)
            out[pick] = self.shards[s][row[pick]]
        return out


def too_long(state: State) -> Iterator[tuple[int, int, int]]:
    """(node, holds discovery records, holds protected records) of everything that could not be embedded."""
    return state.stream("SELECT num, discovery, protected FROM node JOIN vector USING (rendering) WHERE vector.status = 'too_long' ORDER BY num")


class LocalDenseEncoder:
    """Dense vectors of BGE-M3 (the normalized state of the first token) from verified local files. It downloads nothing; the files are acquired and checked
    in a separate, separately permitted step. Full FP32, no truncation, no sparse or multi-vector heads."""

    test_only = False

    def __init__(self, directory: Path, files: Mapping[str, Mapping[str, Any]], *, model: str, revision: str, device: str = "cpu"):
        from ..backends import manifest_digest, verify_model_files

        self.directory, self.device, self.model_id, self.revision = Path(directory), device, model, revision
        if not files:
            raise SafetyGateError("the files of the embedding model are not pinned")
        if problems := verify_model_files(self.directory, files):
            raise SafetyGateError(f"the files of the embedding model are not the approved ones: {problems}")
        self.files_sha256 = manifest_digest(files)
        self._loaded: Any = None

    def spec(self) -> dict:
        return {"backend": "transformers-dense-first-token", "model": self.model_id, "revision": self.revision, "files_sha256": self.files_sha256, "dtype": "float32", "device": self.device}

    def _load(self) -> tuple[Any, Any]:
        if self._loaded is None:
            import torch
            from transformers import AutoModel, AutoTokenizer

            from ..backends import require_safe_pickle_loading

            require_safe_pickle_loading()
            tokenizer = AutoTokenizer.from_pretrained(str(self.directory), local_files_only=True, trust_remote_code=False)
            model = AutoModel.from_pretrained(str(self.directory), local_files_only=True, trust_remote_code=False, dtype=torch.float32).to(self.device).eval()
            self._loaded = tokenizer, model
        return self._loaded

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        tokenizer, _ = self._load()
        return [len(x) for x in tokenizer(list(texts), truncation=False, add_special_tokens=True, verbose=False)["input_ids"]]

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        from .search import full_precision

        tokenizer, model = self._load()
        batch = tokenizer(list(texts), truncation=False, padding=True, return_tensors="pt", verbose=False)
        with full_precision():
            return model(**{k: v.to(self.device) for k, v in batch.items()}).last_hidden_state[:, 0].float().cpu().numpy()
