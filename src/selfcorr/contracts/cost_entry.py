"""Monetary cost entry and quantity kinds (D-129, D-157), as a dependency-free contract leaf.

M7 (D-298): these definitions previously lived in :mod:`selfcorr.annotation.costs`, which imports
:mod:`selfcorr.contracts.base`; that import initializes :mod:`selfcorr.contracts`, whose ``compute`` module imported
``CostEntry`` back from the partially initialized ``annotation.costs`` - importing ``selfcorr.annotation.costs`` first
in a fresh interpreter failed. The classes are defined here once and re-exported unchanged by
:mod:`selfcorr.annotation.costs` (same objects, same validation, same serialized form).
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field, model_validator

from .base import ContractModel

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
