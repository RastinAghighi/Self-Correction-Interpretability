"""Explicit resource budgets for data operations.

Budgets are checked *before* work happens: a byte meter refuses a network range request that would exceed the
budget instead of noticing afterwards. Row limits alone are not byte limits (one Parquet row group of
DeepMath-103K is ~21 MB for 1,000 rows), so bounded retrieval also plans bytes from file metadata.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..errors import BudgetExceededError

MiB = 1024 * 1024
GiB = 1024 * MiB


@dataclass(frozen=True)
class DataBudget:
    max_download_bytes: int = 64 * MiB  # network payload bytes for this operation
    max_rows_per_split: int = 100
    max_files: int = 8                  # source files opened per split
    max_retries: int = 2                # per request, after the first attempt
    request_timeout_s: float = 60.0
    min_free_disk_bytes: int = 1 * GiB  # refuse to write if the data root would drop below this

    def __post_init__(self) -> None:
        for name in ("max_download_bytes", "max_rows_per_split", "max_files"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.max_retries < 0 or self.request_timeout_s <= 0:
            raise ValueError("max_retries must be >= 0 and request_timeout_s > 0")


@dataclass
class ByteMeter:
    """Counts network payload bytes and refuses requests that would exceed the budget."""

    limit: int
    consumed: int = 0
    requests: int = 0
    log: list[tuple[str, int]] = field(default_factory=list)

    def reserve(self, nbytes: int, what: str = "") -> None:
        if nbytes < 0:
            raise ValueError("negative byte count")
        if self.consumed + nbytes > self.limit:
            raise BudgetExceededError(
                f"download budget exceeded: {what or 'request'} needs {nbytes} bytes, {self.consumed} of "
                f"{self.limit} already used (raise --max-bytes deliberately, or project fewer columns)"
            )
        self.consumed += nbytes
        self.requests += 1
        if len(self.log) < 1000:
            self.log.append((what, nbytes))

    @property
    def remaining(self) -> int:
        return self.limit - self.consumed


def check_free_disk(path: Path, needed_bytes: int, budget: DataBudget) -> None:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if free - needed_bytes < budget.min_free_disk_bytes:
        raise BudgetExceededError(
            f"disk budget: writing ~{needed_bytes} bytes under {path} would leave {free - needed_bytes} bytes free "
            f"(minimum {budget.min_free_disk_bytes})"
        )


def directory_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def parse_size(text: Optional[str]) -> Optional[int]:
    """'64MB' / '1.5GB' / '1048576' -> bytes (binary units)."""
    if text is None:
        return None
    s = str(text).strip().upper().replace("IB", "B")
    for suffix, mult in (("GB", GiB), ("MB", MiB), ("KB", 1024), ("B", 1)):
        if s.endswith(suffix):
            return int(float(s[: -len(suffix)]) * mult)
    return int(float(s))
