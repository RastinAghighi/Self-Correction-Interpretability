"""Source access: where rows physically come from.

Three explicitly different access paths (never substituted for one another):

* ``HubSource``      - live, bounded reads from the Hugging Face Hub at the pinned revision (online validation).
* ``SnapshotSource`` - files already provisioned on disk by ``provision`` (full preparation; no network).
* ``FixtureSource``  - hand-made test files in a local directory (offline tests). Records are marked synthetic.

If a live read fails, the error propagates (``DataAccessError`` subclasses). Nothing ever falls back to fixtures.

Hub access uses the official ``huggingface_hub`` client. A model repository is opened only for the two tokenizer files
(``FROM_A_MODEL_REPOSITORY``, GD-P1); nothing here can download weights. Tokens are read by ``huggingface_hub`` from ``HF_TOKEN``; they are never logged or stored, and
error messages are scrubbed of anything token-like.
"""

from __future__ import annotations

import fnmatch
import io
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Callable, Optional

from ..errors import (
    SelfCorrError,
    AccessBlockedError,
    DependencyUnavailableError,
    SourceRevisionError,
    UpstreamUnavailableError,
)
from .budget import ByteMeter, DataBudget

TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{8,}")
RANGE_BLOCK = 256 * 1024


def scrub(text: str) -> str:
    """Remove anything that looks like an access token from a message."""
    return TOKEN_RE.sub("hf_***", text)


@dataclass(frozen=True)
class SourceFile:
    path: str          # path relative to the repository / snapshot / fixture root, POSIX separators
    size: Optional[int]
    sha256: Optional[str] = None  # LFS content hash when the Hub provides one
    git_blob_sha1: Optional[str] = None  # git's name of a file that is not in LFS; not the SHA-1 of its content


class SourceAccess:
    """Interface shared by all access paths."""

    origin: str = "abstract"  # "upstream" | "upstream_snapshot" | "fixture"
    repo_id: Optional[str] = None
    revision: Optional[str] = None
    meter: Optional[ByteMeter] = None

    def list_files(self) -> list[SourceFile]:
        raise NotImplementedError

    def open(self, path: str) -> IO[bytes]:
        raise NotImplementedError

    def verify_revision(self) -> dict:
        raise NotImplementedError

    def fetch(self, path: str, directory: Path) -> None:
        """Transfer one complete file to ``directory/path``. Only for an acquisition (:mod:`.acquisition`)."""
        raise NotImplementedError

    def match(self, pattern: str) -> list[SourceFile]:
        return sorted((f for f in self.list_files() if fnmatch.fnmatchcase(f.path, pattern)), key=lambda f: f.path)


# -- local paths ---------------------------------------------------------------------------------------------------


class _LocalDirSource(SourceAccess):
    def __init__(self, root: Path):
        self.root = Path(root)
        if not self.root.is_dir():
            raise SourceRevisionError(f"{self.root} does not exist")

    def list_files(self) -> list[SourceFile]:
        return [SourceFile(p.relative_to(self.root).as_posix(), p.stat().st_size)
                for p in sorted(self.root.rglob("*")) if p.is_file() and not p.name.startswith(".")]

    def open(self, path: str) -> IO[bytes]:
        full = (self.root / path).resolve()
        if self.root.resolve() not in full.parents:
            raise SourceRevisionError(f"{path!r} escapes the source root")
        return open(full, "rb")


class FixtureSource(_LocalDirSource):
    """Offline test files. Every record built from them is marked synthetic in the test namespace."""

    origin = "fixture"

    def __init__(self, root: Path, repo_id: Optional[str] = None, revision: Optional[str] = None):
        super().__init__(root)
        self.repo_id, self.revision = repo_id, revision


class SnapshotSource(_LocalDirSource):
    """A provisioned snapshot directory for exactly one (repo, revision)."""

    origin = "upstream_snapshot"

    def __init__(self, root: Path, repo_id: str, revision: str):
        super().__init__(root)
        self.repo_id, self.revision = repo_id, revision
        marker = self.root / ".selfcorr_snapshot.json"
        if marker.is_file():
            import json

            meta = json.loads(marker.read_text(encoding="utf-8"))
            if meta.get("repo_id") != repo_id or meta.get("revision") != revision:
                raise SourceRevisionError(
                    f"snapshot at {self.root} is {meta.get('repo_id')}@{meta.get('revision')}, expected {repo_id}@{revision}"
                )
            if (meta.get("acquisition") or {}).get("origin") == "fixture":
                self.origin = "fixture"                 # invented files keep their origin, wherever they lie (GD-P1)


# -- Hugging Face Hub ----------------------------------------------------------------------------------------------


def _hub():
    try:
        import huggingface_hub
        from huggingface_hub import errors as hub_errors
    except ImportError as exc:  # pragma: no cover - exercised in the minimal environment
        raise DependencyUnavailableError(
            "online dataset access needs the 'data' extra: pip install -e \".[data]\""
        ) from exc
    return huggingface_hub, hub_errors


def map_hub_error(exc: BaseException, repo_id: str, revision: str) -> Exception:
    """Translate huggingface_hub/HTTP exceptions into selfcorr errors with actionable, token-free messages.

    Works without huggingface_hub installed (then only HTTP status and exception names are used), so error
    classification and bounded retries never depend on the optional client being importable.
    """
    try:
        from huggingface_hub import errors as hub_errors
    except ImportError:
        hub_errors = None
    msg = scrub(str(exc))[:400]
    if isinstance(exc, getattr(hub_errors, "GatedRepoError", ())):
        return AccessBlockedError(
            f"{repo_id} is gated. Accept its terms at https://huggingface.co/datasets/{repo_id} with your own "
            f"account and provide a token via the HF_TOKEN environment variable. (upstream: {msg})"
        )
    if isinstance(exc, getattr(hub_errors, "RevisionNotFoundError", ())):
        return SourceRevisionError(f"pinned revision {revision} of {repo_id} was not found (upstream: {msg})")
    if isinstance(exc, getattr(hub_errors, "RepositoryNotFoundError", ())):
        return AccessBlockedError(
            f"{repo_id} not found or not accessible with the current credentials (upstream: {msg})"
        )
    if isinstance(exc, getattr(hub_errors, "OfflineModeIsEnabled", ())):
        return UpstreamUnavailableError(
            "Hugging Face offline mode is enabled (HF_HUB_OFFLINE=1); online validation needs it unset in this shell"
        )
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in (401, 403):
        return AccessBlockedError(f"{repo_id}: HTTP {status}, credentials missing or not authorized (upstream: {msg})")
    return UpstreamUnavailableError(f"{repo_id}@{revision[:12]}: {type(exc).__name__}: {msg}")


def _retryable(exc: BaseException) -> bool:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is not None:
        return status == 429 or status >= 500
    name = type(exc).__name__.lower()
    return any(k in name for k in ("timeout", "connection", "remoteprotocol", "readerror"))


def with_retries(fn: Callable, *, budget: DataBudget, repo_id: str, revision: str, sleep=time.sleep):
    """Call ``fn`` with at most ``budget.max_retries`` retries for transient failures. Never retries forever."""
    attempt = 0
    while True:
        try:
            return fn()
        except SelfCorrError:
            raise  # our own errors (budget, access, revision) are never retried or relabelled
        except Exception as exc:  # noqa: BLE001 - mapped below
            mapped = map_hub_error(exc, repo_id, revision)
            if isinstance(mapped, UpstreamUnavailableError) and _retryable(exc) and attempt < budget.max_retries:
                attempt += 1
                sleep(min(2 ** attempt, 20))
                continue
            raise mapped from None


FROM_A_MODEL_REPOSITORY = frozenset({"tokenizer.json", "tokenizer_config.json"})


class HubSource(SourceAccess):
    """Bounded, metered reads of one dataset repository at one pinned revision."""

    origin = "upstream"

    def __init__(self, repo_id: str, revision: str, budget: DataBudget, meter: Optional[ByteMeter] = None, *, repo_type: str = "dataset",
                 only: Optional[frozenset[str]] = None):
        if repo_type != "dataset" and not (only and only <= FROM_A_MODEL_REPOSITORY):
            raise AccessBlockedError(f"a model repository is opened only for {sorted(FROM_A_MODEL_REPOSITORY)} (GD-P1)")
        self.repo_id, self.revision, self.budget, self.repo_type, self.only = repo_id, revision, budget, repo_type, only
        self.meter = meter or ByteMeter(budget.max_download_bytes)
        hub, _ = _hub()
        self._api = hub.HfApi()
        self._fs = hub.HfFileSystem()
        self._files: Optional[list[SourceFile]] = None
        self.info: dict = {}

    def _call(self, fn):
        return with_retries(fn, budget=self.budget, repo_id=self.repo_id, revision=self.revision)

    def verify_revision(self) -> dict:
        """Resolve the pinned revision through the Hub API; refuse a mismatch (no silent substitution)."""
        about = self._api.dataset_info if self.repo_type == "dataset" else self._api.model_info
        info = self._call(lambda: about(self.repo_id, revision=self.revision, timeout=self.budget.request_timeout_s))
        if getattr(info, "sha", None) != self.revision:
            raise SourceRevisionError(f"{self.repo_id}: requested {self.revision}, Hub resolved {getattr(info, 'sha', None)}")
        self.info = {"sha": info.sha, "gated": getattr(info, "gated", None),
                     "last_modified": str(getattr(info, "last_modified", "")), "private": getattr(info, "private", None)}
        return self.info

    def list_files(self) -> list[SourceFile]:
        if self._files is None:
            entries = self._call(lambda: list(self._api.list_repo_tree(
                self.repo_id, repo_type=self.repo_type, revision=self.revision, recursive=True)))
            self._files = sorted((SourceFile(e.path, getattr(e, "size", None), _lfs_sha(e), None if getattr(e, "lfs", None) else getattr(e, "blob_id", None))
                                  for e in entries
                                  if getattr(e, "size", None) is not None), key=lambda f: f.path)
        return self._files

    def fetch(self, path: str, directory: Path) -> None:
        if self.only is not None and path not in self.only:
            raise AccessBlockedError(f"{path} is not one of the files that were named")
        hub, _ = _hub()
        self._call(lambda: hub.hf_hub_download(self.repo_id, path, repo_type=self.repo_type, revision=self.revision, local_dir=str(directory)))

    def open(self, path: str) -> IO[bytes]:
        if self.repo_type != "dataset":
            raise AccessBlockedError("only a dataset is read in ranges")
        url = f"datasets/{self.repo_id}@{self.revision}/{path}"
        handle = self._call(lambda: self._fs.open(url, "rb", block_size=RANGE_BLOCK, cache_type="none"))
        return _meter_file(handle, self.meter, path, self)


def _lfs_sha(entry) -> Optional[str]:
    lfs = getattr(entry, "lfs", None)
    if lfs is None:
        return None
    return getattr(lfs, "sha256", None) or (lfs.get("sha256") if isinstance(lfs, dict) else None)


def _meter_file(handle, meter: ByteMeter, path: str, source: HubSource):
    """Count (and pre-authorize) every network range request made by an uncached fsspec file."""
    cache = getattr(handle, "cache", None)
    fetcher = getattr(cache, "fetcher", None)
    if fetcher is None:  # pragma: no cover - defensive: unknown fsspec internals must not silently skip metering
        raise DependencyUnavailableError("cannot meter this fsspec file implementation; refusing unmetered reads")

    def metered(start: int, end: int):
        meter.reserve(max(0, end - start), f"{path}[{start}:{end}]")
        return with_retries(lambda: fetcher(start, end), budget=source.budget, repo_id=source.repo_id,
                            revision=source.revision)

    cache.fetcher = metered
    return handle


def fetch_url_bytes(url: str, meter: ByteMeter, budget: DataBudget) -> bytes:
    """Bounded GET of a small official artifact (e.g. EvalPlus's HumanEval+ release) with a hard byte cap."""
    hub, _ = _hub()
    from huggingface_hub.utils import get_session

    def go():
        with get_session().stream("GET", url, follow_redirects=True, timeout=budget.request_timeout_s) as resp:
            resp.raise_for_status()
            buf = io.BytesIO()
            for chunk in resp.iter_bytes():
                meter.reserve(len(chunk), url)
                buf.write(chunk)
            return buf.getvalue()

    return with_retries(go, budget=budget, repo_id=url, revision="-")
