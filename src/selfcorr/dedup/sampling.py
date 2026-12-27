"""Reproducible sampling for the deduplication profile (GD-I1; D-186). Standard library only.

A record's place in every draw is a hash of (seed, purpose, stable source-record id). The draw therefore depends on
neither the input order nor the process, and

* a **characterization sample** is a stratified sample without replacement inside each source;
* the **reference indexes** are prefixes of one global order: each is a simple random sample of the whole discovery
  frame and the smaller ones are contained in the larger ones by construction;
* the **query samples** are simple random samples of each source and are the same for every index size, so differences
  between the sizes are paired.

A source that is too small is taken completely and the shortfall is recorded. Nothing is drawn twice, replaced or
moved to another source. No outcome of the subject model may define a stratum.
"""

from __future__ import annotations

import hashlib
import heapq
import math
from typing import Callable, Iterable, Mapping, Optional, Sequence

from ..errors import ConfigError, SafetyGateError, SchemaError
from ..storage.ids import content_digest

DESIGN_VERSION = "gd-sampling-v1"
CENSUS, SAMPLE, SHORT, EMPTY = "census", "sample", "insufficient_population", "empty_frame"
# Record properties that exist before any generation. Everything else is refused as a stratum.
STRATUM_KEYS = ("difficulty_band", "topic", "config", "split", "meta:question_type", "meta:synthetic", "meta:source")


def check_strata(keys: Iterable[str]) -> None:
    bad = sorted(set(keys) - set(STRATUM_KEYS))
    if bad:
        raise ConfigError(f"strata {bad} are not permitted: a stratum is a source property recorded before generation "
                          f"({', '.join(STRATUM_KEYS)}), never an outcome of the subject model")


def draw_order(ids: Iterable[str], *, seed: int, purpose: str) -> list[str]:
    ids = list(ids)
    if len(set(ids)) != len(ids):
        raise SchemaError("a sampling frame lists a record twice")
    return sorted(ids, key=lambda i: (hashlib.sha256(f"{DESIGN_VERSION}|{seed}|{purpose}|{i}".encode()).digest(), i))


def allocate(sizes: Mapping[str, int], n: int) -> dict[str, int]:
    """Proportional allocation by largest remainders, at least one record per non-empty stratum when ``n`` allows it.
    Never more than a stratum holds; the total is ``min(n, sum of sizes)``."""
    sizes = {k: v for k, v in sizes.items() if v > 0}
    total = sum(sizes.values())
    if n >= total:
        return dict(sizes)
    exact = {k: n * v / total for k, v in sizes.items()}
    out = {k: int(x) for k, x in exact.items()}
    for k in sorted(sizes, key=lambda k: (out[k] - exact[k], k))[:n - sum(out.values())]:
        out[k] += 1
    if n >= len(sizes):
        for k in sorted(k for k in sizes if not out[k]):
            out[max(out, key=lambda j: (out[j] - exact[j], out[j], j) if out[j] > 1 else (-math.inf, 0, j))] -= 1
            out[k] = 1
    return out


def stratified_sample(frame: Mapping[str, str], n: int, *, seed: int, purpose: str) -> dict:
    """``frame``: record id -> stratum. Returns the drawn ids with the inclusion probability n_h / N_h and the weight."""
    by: dict[str, list[str]] = {}
    for rid, stratum in frame.items():
        by.setdefault(stratum, []).append(rid)
    take = allocate({k: len(v) for k, v in by.items()}, n)
    strata, rows = [], []
    for stratum in sorted(by):
        got = draw_order(by[stratum], seed=seed, purpose=f"{purpose}|{stratum}")[:take.get(stratum, 0)]
        big = len(by[stratum])
        strata.append({"stratum": stratum, "population": big, "sampled": len(got),
                       "inclusion_probability": len(got) / big})
        rows += [{"record_id": r, "stratum": stratum, "inclusion_probability": len(got) / big, "weight": big / len(got)}
                 for r in got]
    return {"purpose": purpose, "requested": n, "achieved": len(rows), "frame_size": len(frame),
            "shortfall": max(0, n - len(rows)), "state": _state(n, len(frame)), "strata": strata,
            "rows": sorted(rows, key=lambda r: r["record_id"])}


def stream_stratified_sample(frame: Callable[[], Iterable[tuple[str, str]]], n: int, *, seed: int, purpose: str) -> dict:
    """:func:`stratified_sample` for a frame that does not fit into memory: ``frame`` gives (record id, stratum) twice, every id once. The result
    is the same; only the drawn ids are held."""
    sizes: dict[str, int] = {}
    for _, stratum in frame():
        sizes[stratum] = sizes.get(stratum, 0) + 1
    take: dict[str, int] = allocate(sizes, n)
    best: dict[str, list[tuple[int, str]]] = {k: [] for k in sizes}
    for rid, stratum in frame():
        if k := take.get(stratum, 0):
            place = int.from_bytes(hashlib.sha256(f"{DESIGN_VERSION}|{seed}|{purpose}|{stratum}|{rid}".encode()).digest(), "big")
            (heapq.heappush if len(best[stratum]) < k else heapq.heappushpop)(best[stratum], (-place, rid))
    drawn = {rid: stratum for stratum, rows in best.items() for _, rid in rows}
    if len(drawn) != sum(take.values()):
        raise SchemaError("a sampling frame lists a record twice")
    strata = [{"stratum": k, "population": sizes[k], "sampled": len(best[k]), "inclusion_probability": len(best[k]) / sizes[k]} for k in sorted(sizes)]
    return {"purpose": purpose, "requested": n, "achieved": len(drawn), "frame_size": sum(sizes.values()), "shortfall": max(0, n - len(drawn)),
            "state": _state(n, sum(sizes.values())), "strata": strata,
            "rows": [{"record_id": r, "stratum": s, "inclusion_probability": len(best[s]) / sizes[s], "weight": sizes[s] / len(best[s])} for r, s in sorted(drawn.items())]}


def _state(n: int, frame: int) -> str:
    return EMPTY if not frame else SHORT if frame < n else CENSUS if frame == n else SAMPLE


def build_design(records: Sequence[Mapping], *, seed: int, sources: Sequence[str], characterization_per_source: int,
                 nested_index_sizes: Sequence[int], queries_per_source: int) -> dict:
    """``records``: ``record_id``, ``dataset_id``, ``protected``, ``participates`` and ``stratum`` of every record.

    Frames: the characterization frame of a source holds all its records, eligible or not; the index and query frames
    hold the records that take part in retrieval (they have a question text). The protected index is complete."""
    if list(nested_index_sizes) != sorted(set(nested_index_sizes)) or not nested_index_sizes or nested_index_sizes[0] < 1:
        raise ConfigError("nested index sizes must be positive and strictly increasing")
    ids = [r["record_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise SchemaError("a record id occurs twice in the population")
    unknown = sorted({r["dataset_id"] for r in records if not r["protected"]} - set(sources))
    if unknown:
        raise SafetyGateError(f"records of sources outside the profiled inventory: {unknown}")
    discovery = [r for r in records if not r["protected"]]
    active = [r for r in discovery if r["participates"]]
    order = draw_order((r["record_id"] for r in active), seed=seed, purpose="reference-index")
    source_of = {r["record_id"]: r["dataset_id"] for r in active}
    indexes = []
    for size in nested_index_sizes:
        members = order[:size]
        by_source = {s: 0 for s in sources}
        for m in members:
            by_source[source_of[m]] += 1
        indexes.append({"name": f"index-{size}", "requested": size, "achieved": len(members), "frame_size": len(order),
                        "shortfall": size - len(members), "state": _state(size, len(order)),
                        "inclusion_probability": len(members) / len(order) if order else None,
                        "by_source": by_source, "members": sorted(members)})
    design = {
        "design_version": DESIGN_VERSION, "seed": seed,
        "population_sha256": content_digest({"records": sorted([r["record_id"], r["dataset_id"], bool(r["protected"]),
                                                                bool(r["participates"]), r["stratum"]] for r in records)}),
        "characterization": {s: stratified_sample({r["record_id"]: r["stratum"] for r in discovery if r["dataset_id"] == s},
                                                  characterization_per_source, seed=seed, purpose=f"characterization|{s}")
                             for s in sources},
        "indexes": indexes,
        "queries": {s: stratified_sample({r["record_id"]: "all" for r in active if r["dataset_id"] == s},
                                         queries_per_source, seed=seed, purpose=f"query|{s}") for s in sources},
        "protected_index": {"state": "complete", "members": sorted(r["record_id"] for r in records
                                                                    if r["protected"] and r["participates"])},
        "populations": {
            "characterization": "all records of a source, eligible or not",
            "reference_index": "discovery records that take part in retrieval; simple random sample of all sources together",
            "queries": "discovery records that take part in retrieval; simple random sample of each source separately, so "
                       "an average over the sources needs source weights",
            "protected_index": "every protected record that takes part in retrieval"}}
    problems = nesting_problems(design)
    if problems:  # pragma: no cover - prefixes of one order are nested
        raise SchemaError("; ".join(problems))
    return {**design, "design_sha256": content_digest(design)}


def nesting_problems(design: Mapping) -> list[str]:
    out = []
    ix = design["indexes"]
    for i in ix:
        if len(set(i["members"])) != len(i["members"]) or len(i["members"]) != i["achieved"]:
            out.append(f"{i['name']}: members are repeated or miscounted")
    for a, b in zip(ix, ix[1:]):
        lost = set(a["members"]) - set(b["members"])
        if lost:
            out.append(f"{a['name']} is not contained in {b['name']} ({len(lost)} members are missing)")
    return out


def design_problems(design: Mapping, records: Sequence[Mapping], **parameters) -> list[str]:
    """A stored design against the population and the parameters it claims: digest, nesting and a complete new draw."""
    out = nesting_problems(design)
    if content_digest({k: v for k, v in design.items() if k != "design_sha256"}) != design.get("design_sha256"):
        out.append("the content does not match its own digest")
    if build_design(records, **parameters)["design_sha256"] != design.get("design_sha256"):
        out.append("a new draw from the same population, seed and sizes gives another design")
    return out


def exposure_records(design: Mapping) -> list[dict]:
    """Which records a profile has looked at, and for what. A later independent use has to exclude or disclose them."""
    uses: dict[str, set[str]] = {}
    for kind in ("characterization", "queries"):
        for s in design[kind].values():
            for row in s["rows"]:
                uses.setdefault(row["record_id"], set()).add("characterization" if kind == "characterization" else "query")
    for i in design["indexes"]:
        for m in i["members"]:
            uses.setdefault(m, set()).add(i["name"])
    for m in design["protected_index"]["members"]:
        uses.setdefault(m, set()).add("protected_index")
    return [{"record_id": r, "exposed_to": "global_dedup_profiling", "uses": sorted(u), "research_role": None,
             "design_sha256": design["design_sha256"]} for r, u in sorted(uses.items())]


def source_weighted_mean(means: Mapping[str, Optional[float]], population: Mapping[str, int]) -> Optional[float]:
    """Average over sources that were sampled separately, weighted by their frame sizes. ``None`` when a non-empty
    source has no value: the remaining sources never stand in for it."""
    total = sum(population.values())
    if not total or any(means.get(s) is None for s, n in population.items() if n):
        return None
    return sum(means[s] * n for s, n in population.items() if n) / total  # type: ignore[operator]
