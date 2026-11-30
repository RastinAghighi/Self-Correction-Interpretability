"""Cost and throughput instrumentation (Stage 5C, D-129).

:class:`UsageRecord` captures one annotation request or one human annotation session: tokens (measured or
estimated, labelled), context length, latency, batch size, retries, escalations, human seconds, and optional GPU
type, utilization and peak memory. :class:`CostEntry` is either ``measured`` (an invoice or meter), ``estimated``
(a stated price × usage, with the price source) or ``unknown``; the kinds are never mixed in one total.

Environment profiles (Kaggle pilot, RunPod production, local CPU) carry **no prices** by default. Prices must be
supplied with a source and date; none are invented here. :func:`summarize` reports cost per accepted annotation
and per reliably annotated event *only* from known costs, and lists what is missing.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Literal, Optional, Sequence

from pydantic import Field, model_validator

from ..contracts.base import ContractModel

Quantity = Literal["measured", "estimated", "unknown"]


class CostEntry(ContractModel):
    kind: Quantity
    amount: Optional[float] = Field(default=None, ge=0)
    currency: Optional[str] = None
    price_source: Optional[str] = None       # e.g. "RunPod price page, 2026-12-01" (estimated) or invoice id (measured)

    @model_validator(mode="after")
    def _check(self) -> "CostEntry":
        if (self.kind == "unknown") != (self.amount is None):
            raise ValueError("an amount is given exactly for measured or estimated costs")
        if self.kind != "unknown" and (not self.currency or not self.price_source):
            raise ValueError("measured and estimated costs need a currency and a source")
        return self


class EnvironmentProfile(ContractModel):
    name: Literal["kaggle_pilot", "runpod_production", "local_cpu", "manual_frontier", "human"]
    gpu_type: Optional[str] = None
    gpu_count: Optional[int] = Field(default=None, ge=0)
    price_per_gpu_hour: Optional[float] = Field(default=None, ge=0)   # unset unless sourced
    price_source: Optional[str] = None
    currency: Optional[str] = None

    @model_validator(mode="after")
    def _check(self) -> "EnvironmentProfile":
        if self.price_per_gpu_hour is not None and not (self.price_source and self.currency):
            raise ValueError("a price needs its source and currency")
        return self


class UsageRecord(ContractModel):
    request_id: str = Field(min_length=1)
    subject_id: str = Field(min_length=1)
    judge_id: str = Field(min_length=1)
    environment: str
    input_tokens: Optional[int] = Field(default=None, ge=0)
    output_tokens: Optional[int] = Field(default=None, ge=0)
    token_count_kind: Quantity = "unknown"
    context_length: Optional[int] = Field(default=None, ge=0)
    latency_seconds: Optional[float] = Field(default=None, ge=0)
    batch_size: Optional[int] = Field(default=None, ge=1)
    retries: int = Field(default=0, ge=0)
    escalations: int = Field(default=0, ge=0)
    human_seconds: Optional[float] = Field(default=None, ge=0)
    gpu_type: Optional[str] = None
    gpu_utilization: Optional[float] = Field(default=None, ge=0, le=1)
    peak_memory_bytes: Optional[int] = Field(default=None, ge=0)
    cost: CostEntry = CostEntry(kind="unknown")
    outcome: Literal["accepted", "escalated", "abstained", "unresolved", "failed", "pending"] = "pending"
    reliable_events: Optional[int] = Field(default=None, ge=0)   # events of this annotation passing QC/agreement

    @model_validator(mode="after")
    def _check(self) -> "UsageRecord":
        if (self.input_tokens is None and self.output_tokens is None) != (self.token_count_kind == "unknown"):
            raise ValueError("token_count_kind is 'unknown' exactly when no token counts are given")
        return self


def estimate_gpu_cost(usage: UsageRecord, profile: EnvironmentProfile) -> CostEntry:
    """Estimated cost = latency × GPUs × price per GPU-hour, only when every input is known."""
    if profile.price_per_gpu_hour is None or usage.latency_seconds is None or not profile.gpu_count:
        return CostEntry(kind="unknown")
    amount = usage.latency_seconds / 3600 * profile.gpu_count * profile.price_per_gpu_hour
    return CostEntry(kind="estimated", amount=amount, currency=profile.currency, price_source=profile.price_source)


def summarize(records: Sequence[UsageRecord]) -> dict:
    by_judge: dict[str, list[UsageRecord]] = defaultdict(list)
    for r in records:
        by_judge[r.judge_id].append(r)
    out = {}
    for judge, rs in sorted(by_judge.items()):
        accepted = [r for r in rs if r.outcome == "accepted"]
        totals: dict[str, dict[str, float]] = {}
        for kind in ("measured", "estimated"):
            ks = [r for r in rs if r.cost.kind == kind]
            per_cur: dict[str, float] = defaultdict(float)
            for r in ks:
                per_cur[r.cost.currency] += r.cost.amount  # type: ignore[index, operator]
            totals[kind] = dict(per_cur)
        unknown = sum(r.cost.kind == "unknown" for r in rs)
        reliable = sum(r.reliable_events or 0 for r in accepted)
        lat = [r.latency_seconds for r in rs if r.latency_seconds is not None]
        out[judge] = {
            "requests": len(rs), "accepted": len(accepted),
            "retry_rate": sum(r.retries for r in rs) / len(rs), "escalation_rate": sum(r.escalations > 0 for r in rs) / len(rs),
            "input_tokens": sum(r.input_tokens or 0 for r in rs), "output_tokens": sum(r.output_tokens or 0 for r in rs),
            "token_counts_estimated": sum(r.token_count_kind == "estimated" for r in rs),
            "mean_latency_seconds": None if not lat else sum(lat) / len(lat),
            "human_hours": sum(r.human_seconds or 0 for r in rs) / 3600,
            "cost_totals": totals, "requests_with_unknown_cost": unknown,
            # per-unit costs only when every request's cost is known and of one kind and currency
            "cost_per_accepted": _per_unit(rs, len(accepted)), "cost_per_reliable_event": _per_unit(rs, reliable),
            "peak_memory_bytes": max((r.peak_memory_bytes for r in rs if r.peak_memory_bytes is not None), default=None),
        }
    return out


def _per_unit(rs: Sequence[UsageRecord], units: int) -> Optional[dict]:
    kinds = {r.cost.kind for r in rs}
    currencies = {r.cost.currency for r in rs}
    if not units or "unknown" in kinds or len(kinds) != 1 or len(currencies) != 1:
        return None
    total = sum(r.cost.amount for r in rs)  # type: ignore[misc]
    return {"kind": kinds.pop(), "currency": currencies.pop(), "amount": total / units}
