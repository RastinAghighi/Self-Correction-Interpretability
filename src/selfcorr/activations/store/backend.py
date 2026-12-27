"""Provider-independent activation store interface and the local reference backend (M5-D1; D-220, D-231).

The logical identity of stored activations never depends on where they live: blocks carry logical ids, shards are
referenced as ``<store_id>:shards/<shard_id>.shard`` (no absolute path, no provider object name), and the trace-level
:class:`~selfcorr.contracts.activation_storage.ActivationStorageRecord` binds the capture evidence, not a location.

:class:`LocalActivationStore` is the only implemented backend (one local directory tree)::

    <root>/store.json                         store identity (random id), declared role and failure domain
    <root>/staging/<shard>.shard              unpublished, append-only staging shard (never read by readers)
    <root>/journal/<shard>/<seq>.json         BlockCommitRecord per durable block (exclusive, fsynced, immutable)
    <root>/journal/<shard>/group-<a>-<b>.json  GroupCommitRecord committing blocks a..b at once (P1-D2, same rules)
    <root>/shards/<shard>.shard               published immutable shard (hard link of the fsynced staging file)
    <root>/shards/<shard>.json                ShardManifest (published after the shard data)
    <root>/indexes/<aidx_...>.json            ActivationIndex (published after every referenced shard)
    <root>/records/<cap_...>.json             ActivationStorageRecord: publishing it makes the artifact visible
    <root>/quarantine/                        unresolved/conflicting evidence moved aside, never deleted

Guarantees of THIS backend (:attr:`LocalActivationStore.capabilities`): immutable records and shards become visible
atomically and exclusively via ``os.link`` of a fully written, fsynced file (the M3 ``hardlink-exclusive-atomic/1``
mechanism, reused: :func:`selfcorr.generation.natural.create_exclusive`); identical re-publication is idempotent and
different content is refused (never overwritten); without hard links publication fails closed. Established: atomic
visibility and process-crash recovery on one local filesystem. NOT established: persistence after OS failure or power
loss (directory entries are not fsynced; Windows cannot fsync a directory), network/distributed or object storage
semantics, multi-host concurrency. Other providers must declare their own capabilities; the interface does not imply
equivalent atomicity or durability.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Protocol

from ...contracts.activation_storage import (GROUP_FILE_PREFIX, SHARD_ID_PATTERN, STORE_FORMAT,
                                             SUPPORTED_JOURNAL_FORMATS, ActivationStorageRecord, BlockCommitRecord,
                                             GroupCommitRecord, ShardManifest, commit_id_of, group_file_name,
                                             parse_provider_ref)
from ...contracts.capture import ActivationIndex
from ...errors import ConfigError, SafetyGateError, SchemaError
from ...storage.paths import NAMESPACES

_SHARD = re.compile(SHARD_ID_PATTERN)
_CHUNK = 1 << 20


class ActivationStoreError(SafetyGateError):
    """An inconsistency in stored activation evidence; the operation refuses rather than guesses."""


class PublicationConflict(ActivationStoreError):
    """A different artifact already occupies the immutable publication slot (never overwritten)."""


class CorruptActivationData(ActivationStoreError):
    """Stored bytes do not verify against their authoritative checksums (fail closed)."""


class FaultPoints:
    """Explicit fault-injection seam for tests (crash/exception at named publication boundaries). Production code
    constructs it empty; nothing here is reachable through configuration."""

    def __init__(self, points: Optional[dict[str, Callable[..., None]]] = None):
        self.points = dict(points or {})

    def __call__(self, name: str, **ctx: Any) -> None:
        fn = self.points.get(name)
        if fn is not None:
            fn(**ctx)


@dataclass(frozen=True)
class StorageCapabilities:
    atomic_exclusive_publication: bool
    file_fsync: bool
    directory_fsync: bool
    durability_scope: str
    notes: str


class ActivationStoreBackend(Protocol):
    """What the storage pipeline needs from a provider. A backend states its own guarantees in ``capabilities``."""

    store_id: str
    capabilities: StorageCapabilities

    def open_staging_shard(self, shard_id: str) -> "StagingShard": ...
    def commit_block(self, record: BlockCommitRecord) -> bool: ...
    def commit_group(self, record: GroupCommitRecord, *, faults: Optional[FaultPoints] = None) -> bool: ...
    def journal(self, shard_id: str) -> list[BlockCommitRecord]: ...
    def publish_shard(self, shard: "StagingShard", blocks: list) -> ShardManifest: ...
    def read_range(self, shard_id: str, offset: int, length: int) -> bytes: ...
    def publish_index(self, index: ActivationIndex) -> str: ...
    def publish_record(self, record: ActivationStorageRecord) -> str: ...


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_bytes(data: Any) -> bytes:
    from ...generation.natural import _bytes

    return _bytes(data)


def create_exclusive(path: Path, data: Any) -> bool:
    """The accepted M3 publication primitive (fsynced temporary + ``os.link``; identical content idempotent,
    different content refused, no weaker fallback). Its store-level error is translated into
    :class:`PublicationConflict`."""
    return create_exclusive_bytes(path, _json_bytes(data))


def create_exclusive_bytes(path: Path, payload: bytes, *, before_link: Optional[Callable[[], None]] = None) -> bool:
    """:func:`create_exclusive` for an already serialized canonical payload: the exact bytes given are published (and
    compared on an idempotent re-publication), so their digest is the digest of the published file (O4)."""
    from ...generation.natural import PublicationUnsupported, StoreIntegrityError
    from ...generation.natural import create_exclusive_bytes as _create

    try:
        return _create(path, payload, before_link=before_link)
    except PublicationUnsupported:
        raise
    except StoreIntegrityError as exc:
        raise PublicationConflict(str(exc)) from None


def serialized(data: Any) -> tuple[bytes, str]:
    """Canonical publication bytes of ``data`` and their SHA-256 (computed once, from exactly those bytes)."""
    payload = _json_bytes(data)
    return payload, hashlib.sha256(payload).hexdigest()


class StagingShard:
    """An unpublished, append-only shard file owned by one writer. Bytes here are never authoritative: only a block
    with a published commit record (per-block or group) is evidence.

    Truncation protection (M5-P2 C1): ``protected_end`` is raised to the end of every block range BEFORE its
    publication is attempted and is lowered only when the journal positively shows the attempt published nothing.
    :meth:`truncate` refuses to cut below ``max(committed end, protected_end)``, so in-memory bookkeeping that missed
    a commitment (an exception between the journal publication and ``blocks.append``) can never authorize the
    destruction of bytes an authoritative record may reference. A ``sealed`` shard (commitment outcome uncertain or
    conflicting) is never truncated, appended to or published by the writer; it is left for recovery."""

    def __init__(self, store: "LocalActivationStore", shard_id: str):
        self.store, self.shard_id = store, shard_id
        self.path = store.staging_path(shard_id)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "xb")            # exclusive: a staging shard id is never reused
        self.size = 0
        self.sequence = 0                           # next block sequence number
        self.blocks: list = []                      # ShardBlockEntry of committed blocks, in order
        self.closed = False
        self.protected_end = 0                      # bytes covered by an attempted (not disproved) publication
        self.sealed: Optional[str] = None           # reason: commitment uncertain -> left for recovery

    @property
    def committed_end(self) -> int:
        return max((b.offset + b.length for b in self.blocks), default=0)

    def append(self, data: bytes, *, fault: Optional[FaultPoints] = None, job: Any = None) -> int:
        """Write ``data`` at the current end; returns its offset. The caller fsyncs before committing."""
        if self.sealed:
            raise ActivationStoreError(f"shard {self.shard_id} is sealed ({self.sealed}); nothing is appended")
        off = self.size
        self._fh.seek(off)
        if fault is not None and len(data) > 1:
            half = len(data) // 2
            self._fh.write(data[:half])
            self._fh.flush()
            fault("mid_block_write", shard=self, job=job)
            self._fh.write(data[half:])
        else:
            self._fh.write(data)
        self.size = off + len(data)
        return off

    def fsync(self) -> None:
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def truncate(self, size: int) -> None:
        """Discard uncommitted trailing bytes (staging data only; committed blocks are never truncated)."""
        if self.sealed:
            raise ActivationStoreError(f"refusing to truncate sealed shard {self.shard_id} ({self.sealed})")
        if size < self.committed_end:
            raise ActivationStoreError("refusing to truncate committed staging data")
        if size < self.protected_end:
            raise ActivationStoreError("refusing to truncate staging data whose commitment was attempted "
                                       f"({size} < protected end {self.protected_end})")
        self._fh.flush()
        self._fh.truncate(size)
        self._fh.seek(size)
        self.size = size

    def read_back(self, offset: int, length: int) -> bytes:
        self._fh.flush()
        with open(self.path, "rb") as fh:
            fh.seek(offset)
            return fh.read(length)

    def close(self) -> None:
        if not self.closed:
            self._fh.flush()
            os.fsync(self._fh.fileno())
            self._fh.close()
            self.closed = True


class LocalActivationStore:
    """Local reference backend (see the module docstring for the layout and the exact guarantees)."""

    capabilities = StorageCapabilities(
        atomic_exclusive_publication=True, file_fsync=True, directory_fsync=False,
        durability_scope="process-crash recovery on one local filesystem",
        notes="hard-link exclusive publication of fsynced files; directory entries are not fsynced; persistence "
              "after OS failure or power loss, network/object storage and multi-host concurrency are NOT established")

    def __init__(self, root: Path, *, create: bool = False, role: str = "primary",
                 failure_domain: Optional[str] = None, faults: Optional[FaultPoints] = None,
                 namespace: Optional[str] = None):
        self.root = Path(root)
        self.faults = faults or FaultPoints()
        # TV-1-P2: asked with (kind, exact bytes) before a metadata record is written; it raises where none is left
        self.room: Optional[Callable[[str, int], None]] = None
        path = self.root / "store.json"
        if not path.exists():
            if not create:
                raise ConfigError(f"{self.root} is not an activation store (no store.json)")
            if role not in ("primary", "working_copy", "backup", "cache", "retention_subset"):
                raise ConfigError(f"unknown store role {role!r}")
            if namespace is not None and namespace not in NAMESPACES:
                raise ConfigError(f"unknown namespace {namespace!r}")
            self.root.mkdir(parents=True, exist_ok=True)
            from ...generation.natural import probe_publication

            probe_publication(self.root)             # fail closed before any write without exclusive publication
            create_exclusive(path, {"kind": "activation_store", "version": 1, "format": STORE_FORMAT,
                                    "store_id": "astore_" + uuid.uuid4().hex, "role": role,
                                    "failure_domain": failure_domain, "created_at": _now(),
                                    **({"namespace": namespace} if namespace is not None else {})})
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            ok = (data.get("kind") == "activation_store" and data.get("format") == STORE_FORMAT and
                  re.fullmatch(r"astore_[0-9a-f]{32}", str(data.get("store_id"))) is not None)
        except (OSError, ValueError):
            ok = False
        if not ok:
            raise ActivationStoreError(f"{path}: malformed activation-store record")
        self.store_id: str = data["store_id"]
        self.role: str = data["role"]
        self.failure_domain: Optional[str] = data.get("failure_domain")   # declared, never inferred from a path
        # TV-I2.1 (P7): one store holds one namespace. A store that declares none predates this and holds test records.
        self.namespace: str = data.get("namespace") or "test"
        if namespace is not None and namespace != self.namespace:
            raise ActivationStoreError(f"{self.root}: a {self.namespace} store was opened as {namespace}")

    def require_namespace(self, record) -> None:
        """Called before every index and record publication, whoever publishes: capture, copy, subset or recovery."""
        if record.provenance.namespace != self.namespace:
            raise ActivationStoreError(f"{self.store_id} holds {self.namespace} activations; a record of the "
                                       f"{record.provenance.namespace!r} namespace is refused")

    def _publish(self, kind: str, path: Path, payload: bytes, *, before_link: Optional[Callable[[], None]] = None) -> bool:
        if self.room is not None:
            self.room(kind, len(payload))
        return create_exclusive_bytes(path, payload, before_link=before_link)

    # -- layout (store-relative keys only) -------------------------------------------------------------------------
    def _p(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    def staging_path(self, shard_id: str) -> Path:
        return self._p("staging", f"{_shard(shard_id)}.shard")

    def shard_path(self, shard_id: str) -> Path:
        return self._p("shards", f"{_shard(shard_id)}.shard")

    def shard_manifest_path(self, shard_id: str) -> Path:
        return self._p("shards", f"{_shard(shard_id)}.json")

    def journal_dir(self, shard_id: str) -> Path:
        return self._p("journal", _shard(shard_id))

    def index_path(self, index_id: str) -> Path:
        if not re.fullmatch(r"aidx_[0-9a-f]{24}", index_id):
            raise ActivationStoreError(f"unsafe index id {index_id!r}")
        return self._p("indexes", f"{index_id}.json")

    def record_path(self, capture_manifest_id: str) -> Path:
        if not re.fullmatch(r"cap_[0-9a-f]{24}", capture_manifest_id):
            raise ActivationStoreError(f"unsafe capture manifest id {capture_manifest_id!r}")
        return self._p("records", f"{capture_manifest_id}.json")

    def resolve_shard_ref(self, provider_ref: str) -> str:
        """Shard id of a provider reference of THIS store (refuses other stores and unsafe references)."""
        try:
            store_id, shard_id = parse_provider_ref(provider_ref)
        except ValueError as exc:
            raise ActivationStoreError(str(exc)) from None
        if store_id != self.store_id:
            raise ActivationStoreError(f"shard reference {provider_ref!r} belongs to another store")
        return shard_id

    @staticmethod
    def new_shard_id() -> str:
        return "shard_" + uuid.uuid4().hex

    # -- staging and block commits -----------------------------------------------------------------------------------
    def open_staging_shard(self, shard_id: str) -> StagingShard:
        if self.shard_path(shard_id).exists():
            raise ActivationStoreError(f"shard {shard_id} is already published")
        return StagingShard(self, shard_id)

    def commit_block(self, record: BlockCommitRecord) -> bool:
        """Publish the block's journal entry (after its bytes were fsynced). Identical re-commit is idempotent."""
        path = self.journal_dir(record.shard_id) / f"{record.sequence:08d}.json"
        return self._publish("journal", path, _json_bytes(record.model_dump(mode="json")))

    def commit_group(self, record: GroupCommitRecord, *, faults: Optional[FaultPoints] = None) -> bool:
        """Publish ONE group-commit record (P1-D2) with the same exclusive, fsynced, immutable primitive (after every
        constituent's bytes were fsynced). Identical re-commit is idempotent; different content is refused. The
        ``group_journal_tmp_written`` fault seam lies between the fsynced temporary file and the link."""
        path = self.journal_dir(record.shard_id) / group_file_name(record.first_sequence, record.last_sequence)
        seam = faults or self.faults
        return self._publish("journal", path, _json_bytes(record.model_dump(mode="json")),
                             before_link=lambda: seam("group_journal_tmp_written", path=path))

    def journal(self, shard_id: str) -> list[BlockCommitRecord]:
        """Validated commit records of a shard, by sequence - independent of how they were committed. Per-block files
        (``<seq>.json``, ``activation_block_commit/1``) and group files (``group-<a>-<b>.json``,
        ``activation_group_commit/1``) are both read; a group is validated as a whole and expanded into its
        constituent per-block records, so downstream readers never need to know the synchronization mode. Any other
        kind or version, a malformed or misnamed entry, or a sequence committed twice raises (fails closed; never
        skipped, never reinterpreted)."""
        d = self.journal_dir(shard_id)
        out: dict[int, BlockCommitRecord] = {}
        for p in sorted(d.glob("*.json")) if d.is_dir() else []:
            try:
                data = json.loads(p.read_bytes().decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as exc:
                raise ActivationStoreError(f"{p}: unreadable journal entry ({exc})") from None
            fmt = (data.get("kind"), data.get("version")) if isinstance(data, dict) else (None, None)
            if fmt not in SUPPORTED_JOURNAL_FORMATS:
                raise ActivationStoreError(f"{p}: unsupported journal entry format {fmt[0]!r} version {fmt[1]!r} "
                                           "(fails closed)")
            if fmt[0] == "activation_block_commit":
                try:
                    rec = BlockCommitRecord.model_validate(data)
                except ValueError as exc:
                    raise ActivationStoreError(f"{p}: malformed block commit record ({exc})") from None
                if p.name.startswith(GROUP_FILE_PREFIX) or p.stem != f"{rec.sequence:08d}" or \
                        rec.shard_id != shard_id or rec.store_id != self.store_id:
                    raise ActivationStoreError(f"{p}: commit record names another sequence, shard or store")
                if rec.commit_id != commit_id_of(rec):          # pragma: no cover - validated by the contract
                    raise ActivationStoreError(f"{p}: commit id mismatch")
                recs = [rec]
            else:
                try:
                    g = GroupCommitRecord.model_validate(data)
                except ValueError as exc:
                    raise ActivationStoreError(f"{p}: invalid group commit record ({exc})") from None
                if p.name != group_file_name(g.first_sequence, g.last_sequence) or g.shard_id != shard_id or \
                        g.store_id != self.store_id:
                    raise ActivationStoreError(f"{p}: group record names another sequence range, shard or store")
                recs = g.records
            for r in recs:
                if r.sequence in out:
                    raise ActivationStoreError(f"{p}: sequence {r.sequence} of {shard_id} is committed twice")
                out[r.sequence] = r
        return [out[s] for s in sorted(out)]

    def journal_lookup(self, shard_id: str, records: list[BlockCommitRecord]) -> dict[int, str]:
        """Authoritative commitment state of ``records`` (by sequence): ``present`` (an identical record is
        committed), ``absent`` (no record for that sequence) or ``conflict`` (another record holds the sequence).
        Raises :class:`ActivationStoreError` when the journal cannot be read (the outcome is then uncertain)."""
        on_disk = {r.sequence: r for r in self.journal(shard_id)}
        out = {}
        for r in records:
            got = on_disk.get(r.sequence)
            out[r.sequence] = "absent" if got is None else ("present" if got.commit_id == r.commit_id else "conflict")
        return out

    # -- shards ------------------------------------------------------------------------------------------------------
    def publish_shard(self, shard: StagingShard, blocks: list) -> ShardManifest:
        """Finalize a staging shard: fsync, checksum, exclusive link to ``shards/`` and then its manifest. The shard
        becomes readable only through an index that references it."""
        shard.close()
        sha, size = file_sha256(shard.path)
        manifest = ShardManifest(store_id=self.store_id, shard_id=shard.shard_id, size_bytes=size, sha256=sha,
                                 blocks=blocks)
        return self.publish_staged_file(shard.path, manifest)

    def publish_staged_file(self, staged: Path, manifest: ShardManifest) -> ShardManifest:
        final, entry = self.shard_path(manifest.shard_id), _json_bytes(manifest.model_dump(mode="json"))
        if self.room is not None:                    # before the link: no shard is published whose manifest has no room
            self.room("manifest", len(entry))
        final.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(staged, final)
        except FileExistsError:
            if file_sha256(final)[0] != manifest.sha256:
                raise PublicationConflict(f"{final} exists with different content; never overwritten") from None
        except OSError as exc:
            from ...generation.natural import PublicationUnsupported

            raise PublicationUnsupported(f"{final}: exclusive publication needs hard links ({exc})") from exc
        self.faults("after_shard_link", shard_id=manifest.shard_id)
        create_exclusive_bytes(self.shard_manifest_path(manifest.shard_id), entry)
        self.faults("after_shard_manifest", shard_id=manifest.shard_id)
        self._drop_staging_name(staged, final)
        return manifest

    def _drop_staging_name(self, staged: Path, final: Path) -> None:
        """Remove the redundant staging NAME of a published shard (the data stay under the published name). Only when
        both names are the same file; otherwise both are preserved."""
        if staged.exists() and os.path.samefile(staged, final):
            staged.unlink()

    def shard_manifest(self, shard_id: str) -> ShardManifest:
        path = self.shard_manifest_path(shard_id)
        try:
            m = ShardManifest.model_validate(json.loads(path.read_bytes().decode("utf-8")))
        except FileNotFoundError:
            raise ActivationStoreError(f"shard {shard_id} has no published manifest") from None
        except (ValueError, UnicodeDecodeError) as exc:
            raise ActivationStoreError(f"{path}: malformed shard manifest ({exc})") from None
        if m.shard_id != shard_id or m.store_id != self.store_id:
            raise ActivationStoreError(f"{path}: manifest names another shard or store")
        return m

    def published_shards(self) -> list[str]:
        d = self._p("shards")
        return sorted(p.stem for p in d.glob("shard_*.shard")) if d.is_dir() else []

    def staging_shards(self) -> list[str]:
        d = self._p("staging")
        return sorted(p.stem for p in d.glob("shard_*.shard")) if d.is_dir() else []

    def read_range(self, shard_id: str, offset: int, length: int, *, size_bytes: Optional[int] = None) -> bytes:
        """Exactly ``length`` bytes of a published shard. Out-of-bounds references and truncation raise."""
        path = self.shard_path(shard_id)
        if offset < 0 or length <= 0:
            raise CorruptActivationData(f"invalid byte range ({offset}, {length}) in {shard_id}")
        if size_bytes is not None and offset + length > size_bytes:
            raise CorruptActivationData(f"byte range [{offset}, {offset + length}) exceeds shard {shard_id} "
                                        f"({size_bytes} bytes)")
        try:
            with open(path, "rb") as fh:
                fh.seek(offset)
                data = fh.read(length)
        except FileNotFoundError:
            raise CorruptActivationData(f"shard {shard_id} is missing") from None
        if len(data) != length:
            raise CorruptActivationData(f"shard {shard_id} truncated: read {len(data)} of {length} bytes at {offset}")
        return data

    # -- indexes and trace-level records ------------------------------------------------------------------------------
    def publish_index(self, index: ActivationIndex) -> str:
        """Publish the index; returns the SHA-256 of exactly the bytes published (serialized once, O4)."""
        self.require_namespace(index)
        payload, digest = serialized(index.to_dict())
        self._publish("index", self.index_path(index.index_id), payload)
        return digest

    def read_index(self, index_id: str) -> tuple[ActivationIndex, str]:
        path = self.index_path(index_id)
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            raise ActivationStoreError(f"index {index_id} is missing") from None
        try:
            idx = ActivationIndex.from_dict(json.loads(data.decode("utf-8")))
        except (ValueError, SchemaError, UnicodeDecodeError) as exc:
            raise ActivationStoreError(f"{path}: unreadable activation index ({exc})") from None
        if idx.index_id != index_id:
            raise ActivationStoreError(f"{path}: file name and index id disagree")
        return idx, hashlib.sha256(data).hexdigest()

    def publish_record(self, record: ActivationStorageRecord) -> str:
        """Publish the trace-level record; returns the SHA-256 of exactly the bytes published (serialized once)."""
        self.require_namespace(record)
        payload, digest = serialized(record.to_dict())
        self._publish("record", self.record_path(record.capture_manifest_id), payload)
        return digest

    def read_record(self, capture_manifest_id: str) -> Optional[tuple[ActivationStorageRecord, str]]:
        path = self.record_path(capture_manifest_id)
        if not path.exists():
            return None
        data = path.read_bytes()
        try:
            rec = ActivationStorageRecord.from_dict(json.loads(data.decode("utf-8")))
        except (ValueError, SchemaError, UnicodeDecodeError) as exc:
            raise ActivationStoreError(f"{path}: unreadable activation storage record ({exc})") from None
        if rec.capture_manifest_id != capture_manifest_id or rec.store_id != self.store_id:
            raise ActivationStoreError(f"{path}: record names another capture or store")
        return rec, hashlib.sha256(data).hexdigest()

    def records(self) -> Iterator[str]:
        d = self._p("records")
        for p in sorted(d.glob("cap_*.json")) if d.is_dir() else []:
            yield p.stem

    # -- quarantine (move aside, never delete) -------------------------------------------------------------------------
    def quarantine(self, path: Path, reason: str) -> Path:
        dest = self._p("quarantine", f"{int(time.time() * 1e6)}-{path.name}")
        note = _json_bytes({"original": str(path.relative_to(self.root)), "reason": reason, "at": _now()})
        if self.room is not None:                    # before the file moves: it never lies there without its reason
            self.room("quarantine", len(note))
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), dest)
        create_exclusive_bytes(dest.parent / f"{dest.name}.reason.json", note)
        return dest

    def quarantined(self) -> list[str]:
        d = self._p("quarantine")
        return sorted(p.name for p in d.iterdir() if not p.name.endswith(".reason.json")) if d.is_dir() else []

    def disk_usage(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for area in ("staging", "journal", "shards", "indexes", "records", "quarantine"):
            d = self._p(area)
            out[area] = sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) if d.is_dir() else 0
        return out


def _shard(shard_id: str) -> str:
    if not _SHARD.fullmatch(shard_id or ""):
        raise ActivationStoreError(f"unsafe shard id {shard_id!r}")
    return shard_id


def file_sha256(path: Path) -> tuple[str, int]:
    h, n = hashlib.sha256(), 0
    with open(path, "rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n
