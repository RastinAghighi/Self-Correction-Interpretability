"""JSON Lines persistence for records: atomic writes, line-numbered validation errors."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Iterable, Optional, Union

from ..errors import SchemaError
from .base import Record, load_record


def write_jsonl(path: Union[str, Path], records: Iterable[Record], *, overwrite: bool = False) -> int:
    """Write records atomically (temp file + rename). Refuses to replace an existing file unless overwrite=True."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; refusing to overwrite an artifact (pass overwrite=True deliberately)")
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                if not isinstance(record, Record):
                    raise SchemaError(f"cannot write {type(record).__name__}: not a Record")
                handle.write(record.to_json())
                handle.write("\n")
                count += 1
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    return count


def write_json_record(path: Union[str, Path], record: Record, *, overwrite: bool = False) -> Path:
    """Write one record as pretty-printed JSON, atomically."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; refusing to overwrite (pass overwrite=True deliberately)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(record.to_dict(), handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    return path


def read_json_record(path: Union[str, Path], expected: Optional[type[Record]] = None) -> Record:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SchemaError(f"{path}: malformed JSON: {exc.msg}") from exc
    try:
        return load_record(data, expected=expected)
    except SchemaError as exc:
        raise type(exc)(f"{path}: {exc}") from exc


def read_jsonl(path: Union[str, Path], expected: Optional[type[Record]] = None) -> list[Record]:
    """Read and validate every line; the first invalid line raises SchemaError naming ``path:line``."""
    records, errors = read_jsonl_collect(path, expected)
    if errors:
        raise SchemaError(errors[0])
    return records


def read_jsonl_collect(path: Union[str, Path], expected: Optional[type[Record]] = None) -> tuple[list[Record], list[str]]:
    """Read every line, returning (valid records, error messages) instead of stopping at the first error."""
    path = Path(path)
    records: list[Record] = []
    errors: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{path}:{lineno}: malformed JSON: {exc.msg}")
                continue
            try:
                records.append(load_record(data, expected=expected))
            except SchemaError as exc:
                errors.append(f"{path}:{lineno}: {exc}")
    return records, errors
