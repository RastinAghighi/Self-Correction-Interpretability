"""Direct comparisons of the three paths and the evidence built from them (TV-I2.2; RE13, RE18-RE22).

A is the cached original execution (activations read back from the store, final states and logits as the validator saw
them), B an isolated prefix, C one complete causal forward. A-B, A-C and B-C are compared directly and never inferred
from each other. Classification belongs to :mod:`.numerics` and its unchanged provisional limits."""

from __future__ import annotations

import math
from typing import Any, Mapping, NamedTuple, Optional, Sequence

from ...errors import SchemaError
from . import numerics as N
from .bounded import Spill, _numpy_rows
from .reference import METHODS, CacheFreeState, nucleus_scores

# name, reference, candidate. An undefined metric is no pass: it fails the method that needed it.
PATHS = (("A-B", "isolated_prefix", "cached"), ("A-C", "complete_causal", "cached"),
         ("B-C", "complete_causal", "isolated_prefix"))
OUTCOME = {"green": "verified", "investigate": "investigate", "undefined": "failed", "fail": "failed"}
_KEEP = 200                                            # rows that are not green are listed up to here and always counted


class Distribution(NamedTuple):
    """The approved transformation of the evaluated configuration."""

    temperature: float
    top_p: float


def compare_logits(ref, got, transform: Distribution, limits: N.Limits = N.LIMITS) -> dict[str, Any]:
    """Raw and transformed distributions over the whole vocabulary."""
    raw = N.compare_distribution(ref, got, kind="raw", limits=limits)
    top = N.compare_distribution(*(nucleus_scores(x, temperature=transform.temperature, top_p=transform.top_p)
                                   for x in (ref, got)), kind="transformed", limits=limits)
    return {"what": "distribution", "layer": "logits", "zone": N.worst([raw.zone, top.zone]),
            "raw_tv": raw.total_variation, "transformed_tv": top.total_variation, "logit_max_abs": raw.logit_max_abs}


def compare_states(ref: CacheFreeState, got: CacheFreeState, transform: Distribution, limits: N.Limits = N.LIMITS
                   ) -> list[dict[str, Any]]:
    """Every layer, both final states and both distributions at one position. What is absent is a finding."""
    def missing(what: str, layer) -> dict[str, Any]:
        return {"what": what, "layer": layer, "zone": "undefined", "missing": True}

    out = [missing("distribution", "logits") if ref.logits is None or got.logits is None else
           compare_logits(ref.logits, got.logits, transform, limits)]
    parts = [(L, ref.blocks.get(L), got.blocks.get(L)) for L in sorted({*ref.blocks, *got.blocks})]
    parts += [("raw final output", ref.norm_input, got.norm_input), ("normalized final", ref.norm_output, got.norm_output)]
    for layer, x, y in parts:
        if x is None or y is None:
            out.append(missing("activation", layer))
            continue
        a = N.compare_activation(x, y, limits)
        out.append({"what": "activation", "layer": layer, "zone": a.zone, "identical": N.same_bits(x, y),
                    **{k: getattr(a, k) for k in (*N.ACTIVATION_METRICS, "max_abs")}})
    return out


def outcome_of(rows: Sequence[Mapping[str, Any]]) -> str:
    return "missing" if any(r.get("missing") for r in rows) else OUTCOME[N.worst(r["zone"] for r in rows)]


class Tally:
    """Counts, worst values and every row that is not green, without keeping the green ones."""

    def __init__(self) -> None:
        self.zones = dict.fromkeys(N.SEVERITY, 0)
        self.comparisons = self.identical = self.missing = 0
        self.worst: dict[str, Optional[float]] = {}
        self.not_green: list[dict[str, Any]] = []

    def add(self, row: Mapping[str, Any], **at: Any) -> None:
        self.comparisons += 1
        self.zones[row["zone"]] += 1
        self.identical += bool(row.get("identical"))
        self.missing += bool(row.get("missing"))
        for k in (*N.ACTIVATION_METRICS, "max_abs", "raw_tv", "transformed_tv", "logit_max_abs"):
            v = row.get(k)
            if v is not None:
                old = self.worst.get(k)
                self.worst[k] = v if old is None else (min if k == "cosine" else max)(old, v)
        if row["zone"] != "green" and len(self.not_green) < _KEEP:
            self.not_green.append({**at, **row})

    def add_equal(self, n: int) -> None:
        """``n`` finite rows above the RMS floor whose bits are equal: the definition of every metric gives these."""
        if n:
            self.comparisons += n
            self.zones["green"] += n
            self.identical += n
            for k, v in (("relative_l2", 0.0), ("cosine", 1.0), ("normalized_peak", 0.0), ("max_abs", 0.0)):
                self.worst[k] = (min if k == "cosine" else max)(self.worst.get(k, v), v)              # type: ignore[type-var]

    @property
    def zone(self) -> str:
        return N.worst(z for z, n in self.zones.items() if n)

    def report(self) -> dict[str, Any]:
        return {"comparisons": self.comparisons, "zone": self.zone, "zones": dict(self.zones), "worst": dict(self.worst),
                "bitwise_identical": self.identical, "missing": self.missing, "not_green": list(self.not_green),
                "not_green_listed_completely": self.comparisons - self.zones["green"] == len(self.not_green)}


def compare_layer(ref, got, layer, tally: Tally, limits: N.Limits = N.LIMITS, *, first: int = 0) -> None:
    """All rows of one layer. Rows with equal bits need no arithmetic on their difference; every other row, and every
    row whose own size or finiteness matters, goes through :func:`~.numerics.compare_activation`."""
    import torch

    if ref.dtype != got.dtype or ref.shape != got.shape:
        raise SchemaError(f"layer {layer}: {tuple(got.shape)} {got.dtype} against {tuple(ref.shape)} {ref.dtype}")
    if not ref.shape[0]:
        return
    equal = torch.from_numpy((_numpy_rows(ref) == _numpy_rows(got)).all(axis=1))
    wide = ref.to(torch.float64)
    rms = wide.norm(dim=1) / math.sqrt(ref.shape[1])
    plain = equal & torch.isfinite(wide).all(dim=1) & (rms > limits.reference_rms_floor)
    tally.add_equal(int(plain.sum()))
    for k in torch.nonzero(~plain).flatten().tolist():
        a = N.compare_activation(ref[k], got[k], limits)
        tally.add({"what": "activation", "layer": layer, "zone": a.zone, "identical": bool(equal[k]),
                   **{m: getattr(a, m) for m in (*N.ACTIVATION_METRICS, "max_abs")}}, position=first + k)


class LayerComparison:
    """A visitor for the second of two forwards: rows ``[0, rows)`` of each layer against the spilled first one."""

    def __init__(self, first: Spill, limits: N.Limits = N.LIMITS):
        self.first, self.limits, self.tally, self.layers = first, limits, Tally(), 0

    def __call__(self, layer, view) -> None:
        compare_layer(self.first.read(layer), view[:self.first.rows].detach().to("cpu"), layer, self.tally, self.limits)
        self.layers += 1


def sequence_outcomes(states: Mapping[str, Mapping[int, CacheFreeState]], selection: Mapping[str, Any], exact: Mapping[
                      str, Mapping[int, str]], transform: Distribution, limits: N.Limits = N.LIMITS
                      ) -> tuple[dict[str, dict[int, str]], dict[tuple[str, int], str], dict[str, Tally]]:
    """``states``: cached | isolated_prefix | complete_causal -> generated index -> state. ``exact``: same_forward and
    storage outcomes per index. Returns (method -> index -> outcome, (pair, index) -> outcome, pair -> tally). An absent
    state gives ``missing``; no path stands in for another one."""
    got: dict[str, dict[int, str]] = {m: {} for m in METHODS}
    pairs: dict[tuple[str, int], str] = {}
    tally = {name: Tally() for name, _, _ in PATHS}
    for r in selection["required"]:
        i = r["index"]
        for m in ("same_forward", "storage"):
            got[m][i] = exact.get(m, {}).get(i, "missing")
        for name, ref, cand in PATHS:
            if "isolated_prefix" in (ref, cand) and "isolated_prefix" not in r["methods"]:
                continue
            x, y = states.get(ref, {}).get(i), states.get(cand, {}).get(i)
            if x is None or y is None:
                pairs[(name, i)] = "missing"
                continue
            rows = compare_states(x, y, transform, limits)
            pairs[(name, i)] = outcome_of(rows)
            for row in rows:
                tally[name].add(row, index=i)
        if "complete_causal" in r["methods"]:
            got["complete_causal"][i] = pairs[("A-C", i)]
        if "isolated_prefix" in r["methods"]:
            got["isolated_prefix"][i] = pairs[("A-B", i)]
    return got, pairs, tally
