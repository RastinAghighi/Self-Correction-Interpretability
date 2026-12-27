"""Format readers over file-like objects (remote metered files, provisioned snapshots or fixtures).

Every row gets a stable locator ``<file path>#<0-based row index within that file>``. Locators depend only on the
pinned file contents, never on iteration order, sampling strategy or batch boundaries.

Parquet needs ``pyarrow`` (the ``data`` extra). JSON Lines and CSV use the standard library.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from typing import IO, Any, Callable, Iterator, Optional, Sequence

from ..errors import DependencyUnavailableError, SchemaError

Row = dict[str, Any]


def _pq():
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - minimal environment
        raise DependencyUnavailableError("reading Parquet needs the 'data' extra (pyarrow)") from exc
    return pq


@dataclass(frozen=True)
class RowGroupInfo:
    index: int
    first_row: int
    num_rows: int
    column_bytes: dict[str, int]  # compressed bytes per top-level column

    def bytes_for(self, columns: Optional[Sequence[str]]) -> int:
        cols = self.column_bytes if columns is None else {c: self.column_bytes.get(c, 0) for c in columns}
        return sum(cols.values())


@dataclass(frozen=True)
class ParquetLayout:
    num_rows: int
    columns: list[str]
    row_groups: list[RowGroupInfo]
    schema: dict[str, str]  # column -> arrow type string


def parquet_layout(fileobj: IO[bytes]) -> tuple[Any, ParquetLayout]:
    """Read only the footer; return (ParquetFile, layout) so callers can plan bytes before reading data."""
    pq = _pq()
    pf = pq.ParquetFile(fileobj)
    md = pf.metadata
    arrow_schema = pf.schema_arrow
    top = [f.name for f in arrow_schema]
    groups, first = [], 0
    for i in range(md.num_row_groups):
        rg = md.row_group(i)
        per: dict[str, int] = {}
        for j in range(rg.num_columns):
            col = rg.column(j)
            name = col.path_in_schema.split(".")[0]
            per[name] = per.get(name, 0) + col.total_compressed_size
        groups.append(RowGroupInfo(i, first, rg.num_rows, per))
        first += rg.num_rows
    schema = {f.name: str(f.type) for f in arrow_schema}
    return pf, ParquetLayout(md.num_rows, top, groups, schema)


def iter_parquet(pf, layout: ParquetLayout, path: str, *, row_groups: Sequence[int], columns: Optional[Sequence[str]],
                 max_rows: Optional[int] = None, start_row: int = 0, batch_rows: Optional[int] = None) -> Iterator[tuple[str, Row]]:
    """Yield (locator, row) for the given row groups, one row group in memory at a time; with ``batch_rows`` only so many rows of it as
    Python objects, decoded one batch after the other (GD-P1)."""
    emitted = 0
    for gi in row_groups:
        g = layout.row_groups[gi]
        if g.first_row + g.num_rows <= start_row:
            continue
        if batch_rows is not None:
            row_index = g.first_row
            for batch in pf.iter_batches(batch_size=batch_rows, row_groups=[gi], columns=list(columns) if columns is not None else None, use_threads=False):
                skip = min(max(0, start_row - row_index), batch.num_rows)
                for offset, row in enumerate(batch.slice(skip).to_pylist(), start=skip):
                    yield f"{path}#{row_index + offset}", row
                    emitted += 1
                    if max_rows is not None and emitted >= max_rows:
                        return
                row_index += batch.num_rows
            continue
        table = pf.read_row_group(gi, columns=list(columns) if columns is not None else None)
        skip = max(0, start_row - g.first_row)
        for offset, row in enumerate(table.slice(skip).to_pylist(), start=skip):
            yield f"{path}#{g.first_row + offset}", row
            emitted += 1
            if max_rows is not None and emitted >= max_rows:
                return


TEXT_CHUNK = 256 * 1024
NEWLINE = bytes([10])


def iter_lines(fileobj: IO[bytes], chunk: int = TEXT_CHUNK) -> Iterator[bytes]:
    """Lines (with terminators) from sequential, non-overlapping reads.

    Regression (Stage 2): iterating an uncached remote file line by line re-fetched a full block per line (MATH-500:
    26 MB transferred for a 0.45 MB file). Reading fixed chunks fetches every byte exactly once.
    """
    rest = b""
    while True:
        block = fileobj.read(chunk)
        if not block:
            break
        data = rest + block
        lines = data.split(NEWLINE)
        rest = lines.pop()
        for line in lines:
            yield line + NEWLINE
    if rest:
        yield rest


def iter_jsonl(fileobj: IO[bytes], path: str, *, max_rows: Optional[int] = None,
               start_row: int = 0, malformed: Optional[Callable[[str], Row]] = None) -> Iterator[tuple[str, Row]]:
    """Yield (locator, row); the row index counts non-blank lines. Malformed lines raise SchemaError, or become what ``malformed`` makes of
    the reason, so that a characterization counts them."""
    index = 0
    emitted = 0
    for raw in iter_lines(fileobj):
        if not raw.strip():
            continue
        if index >= start_row:
            try:
                row = json.loads(raw)
                wrong = None if isinstance(row, dict) else "JSON line is not an object"
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                row, wrong = None, f"malformed JSON line: {getattr(exc, 'msg', None) or exc.reason}"
            if wrong is not None:
                if malformed is None:
                    raise SchemaError(f"{path}#{index}: {wrong}")
                row = malformed(wrong)
            yield f"{path}#{index}", row
            emitted += 1
            if max_rows is not None and emitted >= max_rows:
                return
        index += 1


def iter_csv(fileobj: IO[bytes], path: str, *, max_rows: Optional[int] = None,
             start_row: int = 0) -> Iterator[tuple[str, Row]]:
    text = (line.decode("utf-8") for line in iter_lines(fileobj))  # csv handles quoted newlines across lines
    emitted = 0
    for index, row in enumerate(csv.DictReader(text)):
        if index < start_row:
            continue
        yield f"{path}#{index}", dict(row)
        emitted += 1
        if max_rows is not None and emitted >= max_rows:
            return


def text_schema(rows: Sequence[Row]) -> dict[str, str]:
    """Observed field -> python type names (union over the rows seen)."""
    seen: dict[str, set[str]] = {}
    for r in rows:
        for k, v in r.items():
            seen.setdefault(k, set()).add(type(v).__name__)
    return {k: "|".join(sorted(v)) for k, v in sorted(seen.items())}
