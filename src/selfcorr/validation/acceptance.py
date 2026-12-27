"""The structured offline outcome of the integrated validation (M8; D-322, D-344).

Validation level 1 of D-153 only: contracts and offline behaviour. The twelve areas are fixed; an area nobody
reported is ``not_performed``, and only ``passed`` counts as passed. The outcome says what was shown offline; it
grants nothing. M8.1 (D-353): all twelve areas are mandatory for completeness. ``not_applicable``, ``deferred``,
``blocked``, ``failed`` and ``not_performed`` stay distinguishable and none of them completes the validation; a check
that legitimately does not apply is recorded INSIDE its area (:class:`SubCheck`), never instead of it. Whether a
scientific operation may run is decided by the readiness gates and a signed owner approval.
"""

from __future__ import annotations

from typing import Literal, Sequence

from pydantic import Field, model_validator

from ..contracts.base import ContractModel

Outcome = Literal["passed", "failed", "blocked", "not_performed", "deferred", "not_applicable"]
AREAS = {
    "regression": "Regression integrity", "workflows": "Integrated workflows", "lineage": "Evidence lineage",
    "invariants": "Independent scientific invariants", "readiness": "Operation-specific readiness",
    "authorization": "Trusted authorization verification", "freshness": "Evidence freshness and conflicts",
    "leakage": "Leakage protection", "recovery": "Failure and recovery", "preflight": "Resource preflight",
    "release": "Release reproducibility", "transition": "Documentation and transition readiness"}
STATES = ("infrastructure implemented", "offline validated", "methodology specified",
          "empirical validation required", "human evaluation required", "owner authorization required", "blocked")


class SubCheck(ContractModel):
    """One check inside an area. ``not_applicable`` states why and does not lower the area."""

    name: str = Field(min_length=1)
    outcome: Outcome
    reason: str = ""

    @model_validator(mode="after")
    def _check(self) -> "SubCheck":
        if self.outcome != "passed" and not self.reason:
            raise ValueError(f"{self.name}: a check that did not pass states why")
        return self


class AreaResult(ContractModel):
    area: str
    outcome: Outcome
    summary: str = Field(min_length=1)
    evidence: list[str] = []                         # test files, commands or report sections
    checks: list[SubCheck] = []                      # optional detail; one outcome per name

    @model_validator(mode="after")
    def _check(self) -> "AreaResult":
        if self.area not in AREAS:
            raise ValueError(f"unknown acceptance area {self.area!r}")
        if self.outcome in ("passed", "failed") and not self.evidence:
            raise ValueError(f"{self.area}: a performed check names its evidence")
        if len({c.name for c in self.checks}) != len(self.checks):
            raise ValueError(f"{self.area}: a check was reported twice")
        if self.outcome == "passed" and self.checks and (
                any(c.outcome not in ("passed", "not_applicable") for c in self.checks)
                or not any(c.outcome == "passed" for c in self.checks)):
            raise ValueError(f"{self.area}: an area passes only if every applicable check passed (and one did)")
        return self


class CapabilityState(ContractModel):
    capability: str
    states: list[Literal[STATES]] = Field(min_length=1)          # type: ignore[valid-type]
    note: str = ""


class OfflineAcceptance(ContractModel):
    level: Literal["offline_level_1"] = "offline_level_1"
    areas: list[AreaResult]
    capabilities: list[CapabilityState] = []
    authorizes_scientific_operation: Literal[False] = False
    accepted_by_owner: Literal[False] = False        # acceptance is the owner's, recorded elsewhere

    @model_validator(mode="after")
    def _check(self) -> "OfflineAcceptance":
        if [a.area for a in self.areas] != list(AREAS):
            raise ValueError("every acceptance area appears exactly once, in order")
        return self

    @property
    def offline_complete(self) -> bool:
        """All twelve mandatory areas were performed and passed. Nothing else counts as complete."""
        return all(a.outcome == "passed" for a in self.areas)

    @property
    def incomplete_areas(self) -> dict[str, str]:
        """Area -> outcome, for every mandatory area that did not pass."""
        return {a.area: a.outcome for a in self.areas if a.outcome != "passed"}

    def text(self) -> str:
        out = [f"{AREAS[a.area]}: {a.outcome.replace('_', ' ').upper()} - {a.summary}" for a in self.areas]
        out.append("Offline validation level 1: " + ("complete" if self.offline_complete else "NOT complete"))
        out += [f"{c.capability}: {', '.join(c.states)}{' - ' + c.note if c.note else ''}" for c in self.capabilities]
        out.append("This outcome authorizes no scientific operation. Independent acceptance is pending.")
        return "\n".join(out) + "\n"


def offline_acceptance(results: Sequence[AreaResult], capabilities: Sequence[CapabilityState] = ()
                       ) -> OfflineAcceptance:
    by = {}
    for r in results:
        if r.area in by:
            raise ValueError(f"{r.area} was reported twice")
        by[r.area] = r
    return OfflineAcceptance(areas=[by.get(a) or AreaResult(area=a, outcome="not_performed",
                                                          summary="no result was reported") for a in AREAS],
                             capabilities=list(capabilities))
