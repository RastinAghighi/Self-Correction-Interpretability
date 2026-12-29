"""Semantic-dedup backends: embeddings, nearest-neighbour search and equivalence verification.

Real backends (RunPod):

* ``SentenceTransformerEmbedder`` - in-process dense embeddings (e.g. BAAI/bge-m3) via ``sentence-transformers``.
* ``OpenAIEmbeddingClient``       - any OpenAI-compatible ``/v1/embeddings`` server (vLLM pooling runner, TEI).
* ``OpenAIChatVerifier``          - any OpenAI-compatible ``/v1/chat/completions`` server (e.g. ``vllm serve``
  with a judge model) that answers YES/NO to "are these the same problem?".
* ``knn_pairs``                   - blocked exact cosine search on the GPU with torch when available, else numpy.

``HashingEmbedder`` is a lexical, test-only embedder for bounded fixtures; runs over scientific inputs refuse it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, Sequence

import numpy as np

from ..errors import ConfigError, SafetyGateError

PICKLE_SUFFIXES = (".bin", ".pt", ".pth", ".pkl", ".ckpt")


class EmbeddingBackend(Protocol):
    test_only: bool

    def spec(self) -> dict: ...

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class Verifier(Protocol):
    def spec(self) -> dict: ...

    def verify(self, pairs: Sequence[tuple[str, str]]) -> list[tuple[str, str]]: ...


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


class HashingEmbedder:
    """Character-trigram feature hashing. Deterministic and dependency-free; for offline tests only."""

    test_only = True

    def __init__(self, dim: int = 256):
        self.dim = dim

    def spec(self) -> dict:
        return {"backend": "hashing", "dim": self.dim, "test_only": True}

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            t = " ".join(t.lower().split())
            for j in range(max(1, len(t) - 2)):
                out[i, zlib.crc32(t[j:j + 3].encode("utf-8")) % self.dim] += 1.0
        return _normalize_rows(out)


class UncutInputs:
    """Refuses inputs that the caller may have cut (GD-I2, SR5). The engine of M2 cuts texts at ``max_chars`` before it asks for vectors, so a text of exactly
    this length cannot be told apart from the beginning of a longer one. The V0 pipeline measures complete inputs with the tokenizer instead."""

    def __init__(self, inner: Any, max_chars: int):
        self.inner, self.max_chars, self.test_only = inner, max_chars, inner.test_only

    def spec(self) -> dict:
        return {**self.inner.spec(), "inputs_of_max_chars": "refused", "max_chars": self.max_chars}

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        n = sum(len(t) >= self.max_chars for t in texts)
        if n:
            raise SafetyGateError(f"{n} questions have {self.max_chars} or more characters and would be embedded in part; nothing is cut silently. "
                                  "Use `selfcorr dedup v0`, which measures complete inputs and records what cannot be searched for")
        return self.inner.encode(texts)

    def close(self) -> None:
        close = getattr(self.inner, "close", None)
        if close is not None:
            close()


def git_blob_sha1(path: Path) -> str:
    """The Git object id of a file (what the Hub reports as ``blob_id`` for non-LFS files)."""
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_model_files(directory: Path, files: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Integrity problems of a downloaded model directory against the pinned manifest (empty = intact).

    Each entry has ``size`` and either ``sha256`` (LFS files, as published by the Hub) or ``git_sha1``.
    """
    problems = []
    for rel, meta in files.items():
        path = directory / rel
        if not path.is_file():
            problems.append(f"missing {rel}")
            continue
        if path.stat().st_size != meta["size"]:
            problems.append(f"size mismatch {rel}: {path.stat().st_size} != {meta['size']}")
            continue
        if "sha256" in meta and _sha256(path) != meta["sha256"]:
            problems.append(f"sha256 mismatch {rel}")
        elif "git_sha1" in meta and git_blob_sha1(path) != meta["git_sha1"]:
            problems.append(f"git blob mismatch {rel}")
        elif "sha256" not in meta and "git_sha1" not in meta:
            problems.append(f"{rel}: no pinned hash")
    return problems


def manifest_digest(files: Mapping[str, Mapping[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def require_safe_pickle_loading() -> None:
    """Pickle weights are accepted only with torch's weights-only unpickler (no arbitrary code execution)."""
    try:
        import torch  # type: ignore
    except ImportError as exc:  # pragma: no cover - RunPod has torch
        raise ConfigError("loading pickle weights needs torch") from exc
    major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    if (major, minor) < (2, 6):  # pragma: no cover - the gpu extra pins 2.14
        raise SafetyGateError(f"torch {torch.__version__} < 2.6: weights-only unpickling is not the default")
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"


class SentenceTransformerEmbedder:
    """In-process embeddings from a pinned, integrity-checked local copy of the model.

    Loading (RunPod only): exactly the files in ``files`` are downloaded at the pinned ``revision`` into
    ``cache_dir``. Each one is checked against its pinned size and hash, and the model is then loaded from that
    directory with network access off. Pickle weights (BGE-M3 publishes only ``pytorch_model.bin``) additionally
    require torch's weights-only unpickler. The model loads lazily on the first ``encode`` and is released by
    ``close`` (sequential GPU phases).
    """

    test_only = False

    def __init__(self, model: str, revision: Optional[str] = None, device: Optional[str] = None,
                 batch_size: int = 64, max_seq_length: int = 8192,
                 files: Optional[Mapping[str, Mapping[str, Any]]] = None, cache_dir: Optional[Path] = None):
        self.model_id, self.revision, self.device = model, revision, device
        self.batch_size, self.max_seq_length = batch_size, max_seq_length
        self.files = dict(files or {})
        self.cache_dir = cache_dir
        self._model = None

    def spec(self) -> dict:
        pickled = sorted(f for f in self.files if f.endswith(PICKLE_SUFFIXES))
        return {"backend": "sentence-transformers", "model": self.model_id, "revision": self.revision,
                "max_seq_length": self.max_seq_length, "overlength": "refused, never cut",
                "files_manifest_sha256": manifest_digest(self.files) if self.files else None,
                "pickle_files": pickled, "pickle_loading": "torch weights_only" if pickled else None}

    def local_dir(self) -> Path:
        if self.cache_dir is None:
            raise ConfigError("SentenceTransformerEmbedder needs cache_dir to hold the verified model copy")
        return self.cache_dir / self.model_id.replace("/", "--") / str(self.revision)

    def prepare_files(self) -> Path:  # pragma: no cover - downloads; exercised on RunPod
        if not self.files or not self.revision:
            raise SafetyGateError(f"{self.model_id}: a pinned revision and a pinned file manifest are required")
        from huggingface_hub import snapshot_download

        target = self.local_dir()
        if verify_model_files(target, self.files):
            snapshot_download(repo_id=self.model_id, revision=self.revision, allow_patterns=sorted(self.files),
                              local_dir=str(target))
        problems = verify_model_files(target, self.files)
        if problems:
            raise SafetyGateError(f"{self.model_id}@{self.revision}: model files failed verification: {problems}")
        return target

    def _load(self):  # pragma: no cover - exercised on RunPod
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ConfigError("the sentence-transformers backend needs `pip install -e .[gpu,dedup-gpu]`") from exc
        target = self.prepare_files()
        if any(f.endswith(PICKLE_SUFFIXES) for f in self.files):
            require_safe_pickle_loading()
        previous = os.environ.get("HF_HUB_OFFLINE")
        os.environ["HF_HUB_OFFLINE"] = "1"  # load only the verified local copy
        try:
            model = SentenceTransformer(str(target), device=self.device, local_files_only=True)
        finally:
            if previous is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = previous
        model.max_seq_length = self.max_seq_length
        return model

    def encode(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover - exercised on RunPod
        if self._model is None:
            self._model = self._load()
        self._refuse_overlength(self._model.tokenizer, texts)
        emb = self._model.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)
        return _normalize_rows(emb)

    def _refuse_overlength(self, tokenizer: Any, texts: Sequence[str]) -> None:
        """The library cuts longer inputs without a word (GD-I2, SR5): an input that does not fit is refused instead."""
        ids = tokenizer(list(texts), truncation=False, add_special_tokens=True, verbose=False)["input_ids"]
        n = sum(len(x) > self.max_seq_length for x in ids)
        if n:
            raise ConfigError(f"{n} inputs are longer than {self.max_seq_length} tokens; they are not embedded in part")

    def close(self) -> None:
        if self._model is not None:  # pragma: no cover - exercised on RunPod
            self._model = None
            _release_gpu()


def _release_gpu() -> None:  # pragma: no cover - exercised on RunPod
    import gc

    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _post_json(url: str, payload: dict, *, timeout: float, retries: int = 3, api_key: Optional[str] = None) -> Any:
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    last: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code < 500 and exc.code != 429:
                raise ConfigError(f"{url}: HTTP {exc.code}: {exc.read()[:300]!r}") from exc
            last = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last = exc
        if attempt < retries:
            time.sleep(min(2 ** attempt, 30))
    raise ConfigError(f"{url}: request failed after {retries + 1} attempts: {last}")


def _get_json(url: str, *, timeout: float = 30.0, api_key: Optional[str] = None) -> Any:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _endpoint(base_url: str, path: str) -> str:
    base = base_url.rstrip("/")
    return base + (path if base.endswith("/v1") else "/v1" + path)


class OpenAIEmbeddingClient:
    test_only = False

    def __init__(self, base_url: str, model: str, batch_size: int = 256, timeout: float = 300.0,
                 api_key_env: str = "SELFCORR_EMBEDDING_API_KEY", revision: Optional[str] = None):
        self.url, self.model, self.batch_size, self.timeout = _endpoint(base_url, "/embeddings"), model, batch_size, timeout
        self.api_key = os.environ.get(api_key_env)
        self.revision = revision  # declared: the revision the server was started with (cannot be checked remotely)

    def spec(self) -> dict:
        return {"backend": "openai-embeddings", "model": self.model, "revision": self.revision,
                "revision_declared_not_verified": True, "files_manifest_sha256": None}

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start:start + self.batch_size])
            resp = _post_json(self.url, {"model": self.model, "input": batch}, timeout=self.timeout, api_key=self.api_key)
            data = sorted(resp["data"], key=lambda d: d["index"])
            if len(data) != len(batch):
                raise ConfigError(f"embedding server returned {len(data)} vectors for {len(batch)} inputs")
            rows.extend(d["embedding"] for d in data)
        return _normalize_rows(np.array(rows, dtype=np.float32))


VERIFIER_PROMPT = (
    "You are checking a math dataset for duplicates. Two problems are DUPLICATES if solving one is the same task "
    "as solving the other: identical up to rephrasing, notation, variable names, formatting, or answer-choice "
    "order. They are NOT duplicates if any quantity, condition, or the thing asked for differs.\n\n"
    "Problem A:\n{a}\n\nProblem B:\n{b}\n\nAnswer with exactly one word: YES (duplicates) or NO (different)."
)
_VERDICT = re.compile(r"\b(YES|NO)\b", re.IGNORECASE)


PARSER_VERSION = "yes_no_first_match_v1"


class OpenAIChatVerifier:
    """Equivalence judge over an OpenAI-compatible chat API. ``spec`` is the judge's complete identity: model,
    declared revision, the full prompt hash, decoding configuration and parser version. Any change produces a new
    judge fingerprint, which invalidates cached verdicts and every downstream stage."""

    def __init__(self, base_url: str, model: str, max_workers: int = 16, timeout: float = 300.0,
                 max_tokens: int = 8, extra_body: Optional[dict] = None, max_chars: int = 4000,
                 api_key_env: str = "SELFCORR_VERIFIER_API_KEY", revision: Optional[str] = None):
        self.base_url = base_url
        self.url, self.model = _endpoint(base_url, "/chat/completions"), model
        self.max_workers, self.timeout, self.max_tokens, self.max_chars = max_workers, timeout, max_tokens, max_chars
        self.extra_body = extra_body or {}
        self.revision = revision  # declared: the revision the server was started with
        self.api_key = os.environ.get(api_key_env)

    def spec(self) -> dict:
        return {"backend": "openai-chat", "model": self.model, "revision": self.revision,
                "revision_declared_not_verified": True,
                "prompt_sha256": hashlib.sha256(VERIFIER_PROMPT.encode("utf-8")).hexdigest(),
                "decoding": {"temperature": 0, "max_tokens": self.max_tokens, "max_chars": self.max_chars,
                             "overlength": "refused, never cut", "extra_body": self.extra_body},
                "parser": PARSER_VERSION}

    def server_info(self) -> dict:
        """What the server reports about itself (supplementary provenance; vLLM lists model ``id`` and ``root``)."""
        try:
            data = _get_json(_endpoint(self.base_url, "/models"), api_key=self.api_key)
            return {"models": [{k: m.get(k) for k in ("id", "root", "owned_by", "max_model_len")}
                               for m in data.get("data", [])]}
        except Exception as exc:  # noqa: BLE001 - provenance is recorded, not required
            return {"error": f"{type(exc).__name__}: {exc}"[:300]}

    def _one(self, pair: tuple[str, str]) -> tuple[str, str]:
        a, b = pair
        if max(len(a), len(b)) > self.max_chars:
            return "uncertain", f"input_too_long: more than {self.max_chars} characters; not asked, not cut"
        payload = {"model": self.model, "temperature": 0, "max_tokens": self.max_tokens,
                   "messages": [{"role": "user", "content": VERIFIER_PROMPT.format(a=a, b=b)}], **self.extra_body}
        resp = _post_json(self.url, payload, timeout=self.timeout, api_key=self.api_key)
        text = (resp["choices"][0]["message"].get("content") or "").strip()
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        m = _VERDICT.search(text)
        verdict = "uncertain" if m is None else ("duplicate" if m.group(1).upper() == "YES" else "distinct")
        return verdict, text[:200]

    def verify(self, pairs: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(self._one, pairs))


def knn_pairs(emb: np.ndarray, top_k: int, threshold: float, block: int = 1024,
              device: Optional[str] = None) -> list[tuple[int, int, float]]:
    """All (i, j, cosine) with i < j, j among i's top_k neighbours and cosine >= threshold (exact search)."""
    n = emb.shape[0]
    k = min(top_k + 1, n)
    out: dict[tuple[int, int], float] = {}
    try:
        import torch  # type: ignore
    except ImportError:
        torch = None
    if torch is not None and n > 0:  # pragma: no cover - exercised on RunPod
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        allv = torch.from_numpy(np.ascontiguousarray(emb)).to(dev, dtype=torch.float32)   # no reduced precision on any device (GD-I2, SR9)
        for start in range(0, n, block):
            sims = allv[start:start + block] @ allv.T
            vals, idx = torch.topk(sims.float(), k, dim=1)
            _collect(out, start, vals.cpu().numpy(), idx.cpu().numpy(), threshold)
        del allv
        _release_gpu()
        return [(i, j, s) for (i, j), s in sorted(out.items())]
    allv = np.asarray(emb, dtype=np.float32)
    for start in range(0, n, block):
        sims = allv[start:start + block] @ allv.T
        idx = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        vals = np.take_along_axis(sims, idx, axis=1)
        _collect(out, start, vals, idx, threshold)
    return [(i, j, s) for (i, j), s in sorted(out.items())]


def knn_pairs_blocked(parts: Sequence[Path], top_k: int, threshold: float, *, block_rows: int = 4096,
                      stats: Optional[dict] = None) -> list[tuple[int, int, float]]:
    """Exact top-k cosine search over memory-mapped embedding parts without materializing the full matrix (M2).

    Same candidate semantics as :func:`knn_pairs` on CPU (float32 dot products of the stored rows, top ``top_k``
    neighbours per row including ties broken by ``argpartition``, ``cosine >= threshold``, symmetric pairs kept once
    with their maximum score). Peak memory is ``O(block_rows^2 + block_rows * top_k)`` floats plus one key block,
    instead of the ``N x d`` float32 copy (and its duplicate) of the full-matrix path. Values are computed per block
    in float32 from the stored float16 rows, exactly as the full-matrix path casts them; summation order inside a
    BLAS block can differ in the last float32 bit, so a score exactly at the threshold or a tie at the k-th neighbour
    could resolve differently. Nothing is converted to a lower precision."""
    mats = [np.load(p, mmap_mode="r") for p in parts]
    offsets, n = [], 0
    for m in mats:
        offsets.append(n)
        n += m.shape[0]
    k = min(top_k + 1, n)
    out: dict[tuple[int, int], float] = {}
    peak = 0

    def rows(lo: int, hi: int) -> np.ndarray:
        chunks = []
        for m, off in zip(mats, offsets):
            a, b = max(lo, off), min(hi, off + m.shape[0])
            if a < b:
                chunks.append(np.asarray(m[a - off:b - off], dtype=np.float32))
        return np.concatenate(chunks) if len(chunks) > 1 else chunks[0]

    for qs in range(0, n, block_rows):
        q = rows(qs, min(qs + block_rows, n))
        best_v = np.full((q.shape[0], 0), -np.inf, dtype=np.float32)
        best_i = np.zeros((q.shape[0], 0), dtype=np.int64)
        for ks in range(0, n, block_rows):
            key = rows(ks, min(ks + block_rows, n))
            sims = q @ key.T
            peak = max(peak, q.nbytes + key.nbytes + sims.nbytes + best_v.nbytes * 2)
            cand_v = np.concatenate([best_v, sims], axis=1)
            cand_i = np.concatenate([best_i, np.broadcast_to(np.arange(ks, ks + key.shape[0]), sims.shape)], axis=1)
            kk = min(k, cand_v.shape[1])
            sel = np.argpartition(-cand_v, kk - 1, axis=1)[:, :kk]
            best_v = np.take_along_axis(cand_v, sel, axis=1)
            best_i = np.take_along_axis(cand_i, sel, axis=1)
        _collect(out, qs, best_v, best_i, threshold)
    if stats is not None:
        stats.update({"rows": n, "block_rows": block_rows, "peak_block_bytes": int(peak),
                      "full_matrix_float32_bytes": int(n * (mats[0].shape[1] if mats else 0) * 4)})
    return [(i, j, s) for (i, j), s in sorted(out.items())]


def _collect(out: dict, start: int, vals: np.ndarray, idx: np.ndarray, threshold: float) -> None:
    rows, cols = np.nonzero(vals >= threshold)  # vectorized filter: only candidates reach the Python loop
    for r, c in zip(rows.tolist(), cols.tolist()):
        i, j = start + r, int(idx[r, c])
        if j == i:
            continue
        key = (i, j) if i < j else (j, i)
        out[key] = max(out.get(key, -1.0), round(min(float(vals[r, c]), 1.0), 6))


def make_embedder(kind: str, *, model: Optional[str], revision: Optional[str], url: Optional[str],
                  batch_size: int, device: Optional[str], files: Optional[Mapping] = None,
                  cache_dir: Optional[Path] = None) -> Optional[EmbeddingBackend]:
    if kind == "none":
        return None
    if kind == "hashing":
        return HashingEmbedder()
    if not model:
        raise ConfigError(f"--embedding-model is required for the {kind} backend")
    if kind == "sentence-transformers":
        return SentenceTransformerEmbedder(model, revision=revision, device=device, batch_size=batch_size,
                                           files=files, cache_dir=cache_dir)
    if kind == "openai":
        if not url:
            raise ConfigError("--embedding-url is required for the openai embedding backend")
        return OpenAIEmbeddingClient(url, model, batch_size=batch_size, revision=revision)
    raise ConfigError(f"unknown embedding backend {kind!r}")


def make_verifier(kind: Optional[str], *, model: Optional[str], url: Optional[str], workers: int,
                  extra_body: Optional[str], revision: Optional[str] = None) -> Optional[Verifier]:
    if kind in (None, "none"):
        return None
    if kind == "openai":
        if not (model and url):
            raise ConfigError("--verifier-model and --verifier-url are required for the openai verifier")
        return OpenAIChatVerifier(url, model, max_workers=workers, revision=revision,
                                  extra_body=json.loads(extra_body) if extra_body else None)
    raise ConfigError(f"unknown verifier backend {kind!r}")
