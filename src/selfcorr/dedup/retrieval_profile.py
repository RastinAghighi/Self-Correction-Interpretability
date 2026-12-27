"""Measured candidate retrieval for the deduplication profile (GD-I1; D-177, D-182, D-186).

The search here is the **miniature correctness reference**: every query is compared with every reference in float64 on
the CPU. It exists to measure limits (saturation, omissions, ties) exactly, not to process a production corpus.

One ranked list per query serves the whole evaluation grid: it holds the ``k_max + 1`` best references and, for every
threshold, the exact number of references at or above it. Scores are rounded to nine decimals, equal scores are ordered
by record id, and a record never retrieves itself. The three directions (discovery to discovery, discovery to protected,
protected to discovery) are separate searches, each with its own capacity.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Optional, Sequence

import numpy as np

from ..errors import ConfigError

SEARCH_ID = "exact-cosine-float64-round9-v1"
DIRECTIONS = ("discovery_to_discovery", "discovery_to_protected", "protected_to_discovery")
DECIMALS = 9
_CHUNK = 256


def rank(vectors: Mapping[str, np.ndarray], queries: Iterable[str], references: Iterable[str], *, k_max: int,
         thresholds: Sequence[float]) -> list[dict]:
    """``above[t]`` counts all references with a score >= t, also those beyond the list."""
    if k_max < 1 or not thresholds or list(thresholds) != sorted(set(thresholds)):
        raise ConfigError("need k_max >= 1 and strictly increasing thresholds")
    refs, qs = sorted(set(references)), sorted(set(queries))
    if not qs:
        return []
    if not refs:
        return [{"query": q, "available": 0, "neighbors": [], "above": [0] * len(thresholds)} for q in qs]
    mat = _unit(np.stack([vectors[r] for r in refs]))
    pos = {r: i for i, r in enumerate(refs)}
    out = []
    for s in range(0, len(qs), _CHUNK):
        part = qs[s:s + _CHUNK]
        scores = np.round(_unit(np.stack([vectors[q] for q in part])) @ mat.T, DECIMALS)
        for q, row in zip(part, scores):
            row = row.copy()
            own = pos.get(q)
            if own is not None:
                row[own] = -np.inf
            best = np.argsort(-row, kind="stable")[:k_max + 1]          # stable + refs in id order: ties by id
            out.append({"query": q, "available": len(refs) - (own is not None),
                        "neighbors": [[refs[i], float(row[i])] for i in best if np.isfinite(row[i])],
                        "above": [int((row >= t).sum()) for t in thresholds]})
    return out


def _unit(m: np.ndarray) -> np.ndarray:
    m = m.astype(np.float64)
    if not np.isfinite(m).all():
        raise ConfigError("an embedding holds a non-finite value")
    norm = np.linalg.norm(m, axis=1, keepdims=True)
    if (norm == 0).any():
        raise ConfigError("an embedding is a zero vector: its similarity is undefined")
    return m / norm


def pairs_at(rows: Sequence[Mapping], k: int, threshold: float) -> dict[tuple[str, str], float]:
    """Unique undirected pairs returned with this capacity and threshold."""
    out: dict[tuple[str, str], float] = {}
    for r in rows:
        for ref, score in r["neighbors"][:k]:
            if score < threshold:
                break
            a, b = sorted((r["query"], ref))
            out[(a, b)] = max(score, out.get((a, b), -1.0))
    return out


def cell(rows: Sequence[Mapping], k: int, threshold: float, t_index: int) -> dict:
    """One combination of the grid. ``omitted`` counts references that pass the threshold and are lost to the capacity."""
    directed = omitted = saturated = ties = short = 0
    for r in rows:
        above = r["above"][t_index]
        kept = min(above, k)
        directed += kept
        omitted += above - kept
        saturated += above > k
        short += r["available"] < k
        n = r["neighbors"]
        ties += len(n) > k and n[k][1] >= threshold and n[k - 1][1] == n[k][1]
    q = len(rows)
    return {"top_k": k, "threshold": threshold, "queries": q, "directed_neighbors": directed,
            "neighbors_per_query": directed / q if q else None, "saturated_queries": saturated,
            "omitted_above_threshold": omitted, "queries_with_tie_at_capacity": ties,
            "queries_with_fewer_references_than_k": short, "unique_pairs": len(pairs_at(rows, k, threshold))}


def grid(rows: Sequence[Mapping], top_k: Sequence[int], thresholds: Sequence[float]) -> list[dict]:
    return [cell(rows, k, t, i) for k in top_k for i, t in enumerate(thresholds)]


def dense_neighborhoods(rows: Sequence[Mapping], thresholds: Sequence[float], limit: int = 20) -> list[dict]:
    """The queries with the most references above the lowest threshold (complete counts, not list lengths)."""
    ranked = sorted((r for r in rows if r["above"][0]), key=lambda r: (-r["above"][0], r["query"]))[:limit]
    return [{"record_id": r["query"], "above": dict(zip(map(str, thresholds), r["above"]))} for r in ranked]


def lost_in_joint_search(discovery_rows: Sequence[Mapping], protected_rows: Sequence[Mapping], top_k: Sequence[int],
                         threshold: float) -> dict:
    """What the separate protected search recovers: protected references above the threshold that one search over
    discovery and protected data together would have pushed out of its ``k`` places. Exact while the list is long enough:
    a protected reference at joint position p has p - 1 better references, at most ``k_max`` of them listed."""
    by_query = {r["query"]: r for r in discovery_rows}
    lost = {str(k): 0 for k in top_k}
    total = 0
    for r in protected_rows:
        better_d = by_query.get(r["query"], {"neighbors": []})["neighbors"]
        for i, (ref, score) in enumerate(r["neighbors"]):
            if score < threshold:
                break
            total += 1
            position = i + 1 + sum((-s, d) < (-score, ref) for d, s in better_d)
            for k in top_k:
                lost[str(k)] += position > k
    return {"threshold": threshold, "protected_neighbors": total, "lost_by_top_k": lost}


def merge_channels(channels: Mapping[str, Mapping[tuple[str, str], Optional[float]]],
                   representative: Mapping[str, str]) -> tuple[dict[tuple[str, str], list[dict]], dict]:
    """Record pairs of all channels -> one entry per pair of identity representatives, with every piece of evidence.

    The report gives the pairs before and after consolidation, the overlap and what only one channel found."""
    merged: dict[tuple[str, str], dict[str, dict]] = {}
    raw = {name: len(pairs) for name, pairs in channels.items()}
    record_pairs: set[tuple[str, str]] = set()
    inside_identity = 0
    for name in sorted(channels):
        for (a, b), score in channels[name].items():
            if not a < b:
                raise ConfigError(f"channel {name}: pair ({a}, {b}) is not ordered")
            record_pairs.add((a, b))
            ra, rb = sorted((representative[a], representative[b]))
            if ra == rb:
                inside_identity += 1
                continue
            old = merged.setdefault((ra, rb), {}).get(name)
            if old is None:
                merged[(ra, rb)][name] = {"channel": name, "score": score, "record_pairs": 1}
            else:
                old["record_pairs"] += 1
                if score is not None and (old["score"] is None or score > old["score"]):
                    old["score"] = score
    found = {p: frozenset(ev) for p, ev in merged.items()}
    combos: dict[str, int] = {}
    for names in found.values():
        combos["+".join(sorted(names))] = combos.get("+".join(sorted(names)), 0) + 1
    report = {
        "record_pairs_by_channel": raw, "record_pairs_all_channels": sum(raw.values()),
        "unique_record_pairs": len(record_pairs), "evidence_inside_identity_classes": inside_identity,
        "unique_representative_pairs": len(merged),
        "representative_pairs_by_channel": {n: sum(n in f for f in found.values()) for n in sorted(channels)},
        "found_by_one_channel_only": {n: sum(f == {n} for f in found.values()) for n in sorted(channels)},
        "channel_combinations": dict(sorted(combos.items(), key=lambda kv: (-kv[1], kv[0]))),
        "note": "'only' measures the marginal contribution to candidates, not to correct relationships"}
    return {p: [ev[n] for n in sorted(ev)] for p, ev in sorted(merged.items())}, report
