"""Resource measurements and projections of the deduplication profile (GD-I1).

Every number carries its basis: ``measured`` (observed in this run), ``estimated`` (computed from measurements),
``hypothetical`` (a value somebody assumed in a scenario) or ``unknown``. A calculation is never better than its worst
input, and an unknown input gives an unknown result; no price, throughput or density is supplied by the code. Projections
are advice for the researcher. They stop nothing, approve nothing and purchase nothing.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator, Literal, Optional, Sequence

from pydantic import Field

from ..config.schema import StrictModel

BASES = ("measured", "estimated", "hypothetical", "unknown")


def quantity(value: Optional[float], unit: str, basis: str, source: str) -> dict:
    if basis not in BASES:
        raise ValueError(f"unknown basis {basis!r}")
    if value is None:
        basis = "unknown"
    return {"value": value, "unit": unit, "basis": basis, "source": source}


def derive(value_of, unit: str, source: str, *inputs: dict) -> dict:
    """A quantity computed from others: unknown if one input is unknown, else at best ``estimated``."""
    if any(q["value"] is None for q in inputs):
        return quantity(None, unit, "unknown", source)
    basis = "hypothetical" if any(q["basis"] == "hypothetical" for q in inputs) else "estimated"
    return quantity(value_of(*(q["value"] for q in inputs)), unit, basis, source)


class Scenario(StrictModel):
    """Assumptions of one projection. Everything is optional; what is missing stays unknown."""

    name: str
    kind: Literal["nominal", "conservative"]
    questions: Optional[int] = Field(None, ge=0)
    average_degree: Optional[float] = Field(None, ge=0)              # neighbors per question in the consolidated graph
    verifier_seconds_per_pair: Optional[float] = Field(None, ge=0)
    embeddings_per_second: Optional[float] = Field(None, gt=0)
    escalation_fraction: Optional[float] = Field(None, ge=0, le=1)
    reusable_fraction: Optional[float] = Field(None, ge=0, le=1)
    gpu_price_per_hour: Optional[float] = Field(None, ge=0)
    external_price_per_pair: Optional[float] = Field(None, ge=0)
    storage_gb: Optional[float] = Field(None, ge=0)
    storage_price_per_gb_month: Optional[float] = Field(None, ge=0)
    storage_months: Optional[float] = Field(None, ge=0)


def pairs_from_degree(questions: float, average_degree: float) -> float:
    """P = N * d / 2, with d the average number of neighbors in the consolidated undirected graph (never top-k)."""
    return questions * average_degree / 2


def project(s: Scenario) -> dict:
    def given(name: str, unit: str) -> dict:
        return quantity(getattr(s, name), unit, "hypothetical", f"scenario {s.name}")

    n, d = given("questions", "questions"), given("average_degree", "neighbors/question")
    pairs = derive(pairs_from_degree, "pairs", "N * d / 2", n, d)
    remaining = derive(lambda p, r: p * (1 - r), "pairs", "pairs * (1 - reusable fraction)", pairs, given("reusable_fraction", "1"))
    escalated = derive(lambda p, e: p * e, "pairs", "remaining pairs * escalation fraction", remaining,
                       given("escalation_fraction", "1"))
    requests = derive(lambda a, b: a + b, "requests", "remaining + escalated", remaining, escalated)
    verify = derive(lambda r, t: r * t / 3600, "hours", "requests * seconds per pair", requests,
                    given("verifier_seconds_per_pair", "s/pair"))
    embed = derive(lambda q, r: q / r / 3600, "hours", "questions / throughput", n, given("embeddings_per_second", "questions/s"))
    compute = derive(lambda a, b: a + b, "hours", "embedding + verification, one after the other", embed, verify)
    gpu = derive(lambda h, p: h * p, "currency units", "hours * price", compute, given("gpu_price_per_hour", "currency units/h"))
    external = derive(lambda r, p: r * p, "currency units", "requests * price", requests,
                      given("external_price_per_pair", "currency units/pair"))
    storage = derive(lambda g, p, m: g * p * m, "currency units", "GB * price * months", given("storage_gb", "GB"),
                     given("storage_price_per_gb_month", "currency units/GB/month"), given("storage_months", "months"))
    return {"scenario": s.name, "kind": s.kind, "candidate_pairs": pairs, "remaining_obligations": remaining,
            "escalated_pairs": escalated, "verifier_requests": requests, "embedding_hours": embed,
            "verification_hours": verify, "compute_hours": compute, "gpu_expenditure": gpu,
            "external_verifier_expenditure": external, "storage_expenditure": storage,
            "note": "GPU and external-verifier expenditure are alternatives for the verification part and are not added; "
                    "a projection is advice and approves no spending"}


class Meter:
    """Wall time and peak memory per stage of this process. Kept outside the compared artifacts."""

    def __init__(self) -> None:
        self.stages: list[dict[str, Any]] = []

    @contextmanager
    def stage(self, name: str) -> Iterator[dict]:
        from ..activations.store.benchmark import peak_working_set_bytes

        row: dict[str, Any] = {"stage": name}
        cpu, start = time.process_time(), time.perf_counter()
        yield row
        row["wall"] = quantity(time.perf_counter() - start, "s", "measured", "perf_counter")
        row["cpu"] = quantity(time.process_time() - cpu, "s", "measured", "process_time")
        row["peak_process_memory"] = quantity(peak_working_set_bytes(), "bytes", "measured", "peak since process start")
        row["gpu"] = quantity(0, "s", "measured", "no GPU is used")
        self.stages.append(row)


def throughput(items: int, seconds: Optional[float], unit: str) -> dict:
    return quantity(items / seconds if seconds else None, unit, "estimated", "items / measured wall time; fixture hardware and "
                    "fixture backends, so it predicts no real model")


def remaining_time(pending: Sequence, done: int, seconds: Optional[float]) -> dict:
    """Time left at the observed rate. Nothing observed yet: unknown."""
    return quantity(len(pending) * seconds / done if done and seconds is not None else None, "s", "estimated",
                    "pending items * observed seconds per item")
