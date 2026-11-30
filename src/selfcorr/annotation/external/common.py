"""Shared adapter infrastructure for external annotation resources (D-110).

Adapters read *local* copies of the pinned files (``read_jsonl`` / ``read_json_array``, bounded by
``max_records``); nothing here downloads. Every record is built through :func:`build_record`, which fills the
source reference, the licence status from ``configs/annotation/external_resources.yaml`` and the problem group key,
and validates the result as an :class:`ExternalAnnotationRecord`.

The problem group key is the SHA-256 of the problem text normalized like the global-dedup exact stage (D-068:
NFKC, lowercase, whitespace collapsed). It detects *exact* normalized overlaps only; near-duplicate overlap needs
the global deduplication run, which is not executed in Stage 5B.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

import yaml
from pydantic import ValidationError

from ...config.loader import find_config_dir, format_validation_error
from ...contracts.common import RecordProvenance
from ...contracts.external_annotation import ExternalAnnotationRecord, external_record_id
from ...errors import ConfigError, ExternalResourceUnavailable, SchemaError

class ExternalFormatError(SchemaError):
    """A source row does not have the documented / audited upstream format."""


class UnrepresentableRecord(ExternalFormatError):
    """A well-formed source row with nothing to represent (e.g. a PRM800K ``give_up`` row whose first step has no
    chosen, rated or human-written completion). Adapters record it in ``AdapterContext.skipped``; never dropped
    silently."""


def normalize_problem(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def problem_group_key(text: str) -> str:
    return hashlib.sha256(normalize_problem(text).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_resources(path: Optional[Path] = None) -> dict[str, dict]:
    path = Path(path) if path else find_config_dir() / "annotation" / "external_resources.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 2:
        raise ConfigError("external_resources.yaml must have schema_version 2")
    return data["resources"]


@dataclass(frozen=True)
class SourceFile:
    """A local copy of one pinned upstream file. ``split`` is the key under ``data.files``."""

    resource: str
    split: str
    path: Path
    verify_sha256: bool = False


@dataclass
class AdapterContext:
    provenance: RecordProvenance
    resources: dict[str, dict]
    max_records: Optional[int] = None
    skipped: list[dict] = field(default_factory=list)   # {resource, split, locator, reason}

    @classmethod
    def create(cls, provenance: RecordProvenance, *, max_records: Optional[int] = None,
               config_path: Optional[Path] = None) -> "AdapterContext":
        return cls(provenance, load_resources(config_path), max_records)

    def skip(self, sf: "SourceFile", locator: str, exc: Exception) -> None:
        self.skipped.append({"resource": sf.resource, "split": sf.split, "locator": locator, "reason": str(exc)})

    def resource(self, name: str) -> dict:
        try:
            res = self.resources[name]
        except KeyError:
            raise ConfigError(f"unknown external resource {name!r}") from None
        if res["adapter"]["status"] != "implemented":
            raise ExternalResourceUnavailable(f"{name}: no adapter (status {res['adapter']['status']!r})")
        return res


def _bounded(items: Iterator[tuple[int, Any]], max_records: Optional[int]) -> Iterator[tuple[int, Any]]:
    for n, item in enumerate(items):
        if max_records is not None and n >= max_records:
            return
        yield item


def read_jsonl(path: Path, max_records: Optional[int] = None) -> Iterator[tuple[int, dict]]:
    """(1-based line number, object). Blank lines are skipped; malformed lines are format errors."""

    def gen() -> Iterator[tuple[int, dict]]:
        with open(path, encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ExternalFormatError(f"{path.name}:{n}: not JSON ({exc})") from exc
                if not isinstance(obj, dict):
                    raise ExternalFormatError(f"{path.name}:{n}: expected a JSON object")
                yield n, obj

    return _bounded(gen(), max_records)


def read_json_array(path: Path, max_records: Optional[int] = None) -> Iterator[tuple[int, dict]]:
    """(0-based index, object) from a file holding one JSON array (ProcessBench)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
        raise ExternalFormatError(f"{Path(path).name}: expected a JSON array of objects")
    return _bounded(iter(enumerate(data)), max_records)


def require_keys(obj: dict, keys: set[str], where: str) -> None:
    missing = keys - set(obj)
    if missing:
        raise ExternalFormatError(f"{where}: missing field(s) {sorted(missing)}")


def build_record(ctx: AdapterContext, sf: SourceFile, *, source_record_id: str, record_locator: str,
                 body: dict[str, Any]) -> ExternalAnnotationRecord:
    res = ctx.resource(sf.resource)
    data = res["data"]
    if sf.split not in data["files"]:
        raise ConfigError(f"{sf.resource}: unknown split {sf.split!r}; known {sorted(data['files'])}")
    meta = data["files"][sf.split]
    digest = None
    if sf.verify_sha256:
        digest = file_sha256(sf.path)
        pinned = meta.get("lfs_sha256")
        if pinned and digest != pinned:
            raise ExternalFormatError(f"{sf.path.name}: sha256 {digest} differs from the pinned {pinned}")
    source = {
        "resource": sf.resource, "adapter_version": res["adapter"]["version"], "code_repo": res["repo"],
        "code_revision": res["revision"], "data_repo": data["repo"], "data_revision": data["revision"],
        "data_file": meta["path"], "data_file_sha256": digest, "source_split": sf.split,
        "source_record_id": source_record_id, "record_locator": record_locator,
    }
    lic = {"code_license": res["code_license"], "data_license": data["license"],
           "redistribution": data["redistribution"],
           "notes": "Not vendored or redistributed by this project; local research use only (D-107)."}
    payload = {
        "external_record_id": external_record_id(sf.resource, data["revision"], sf.split, source_record_id),
        "source": source, "license": lic, "problem_group_key": problem_group_key(body["problem_text"]),
        "declared_protected_overlap": list((data.get("declared_protected_overlap") or {}).get(sf.split, [])),
        "provenance": ctx.provenance.model_dump(mode="json"), **body,
    }
    try:
        return ExternalAnnotationRecord.model_validate(payload)
    except ValidationError as exc:
        raise ExternalFormatError(f"{sf.resource} {record_locator}: {format_validation_error(exc)}") from exc


def join_segments(parts: list[tuple[str, str, str]], separator: str) -> tuple[str, list[dict]]:
    """``parts`` = (source_segment_id, text, author). Returns the joined text and segment dicts."""
    text, segs, pos = [], [], 0
    for i, (sid, part, author) in enumerate(parts):
        if i:
            text.append(separator)
            pos += len(separator)
        segs.append({"index": i, "source_segment_id": sid, "char_start": pos, "char_end": pos + len(part),
                     "author": author})
        text.append(part)
        pos += len(part)
    empty = [s["source_segment_id"] for s in segs if s["char_end"] == s["char_start"]]
    if empty:
        raise ExternalFormatError(f"empty source step(s) {empty}")
    return "".join(text), segs
