"""Exhaustive blockwise cosine search with exact decisions (SR7-SR20).

**Score.** For stored FP32 vectors ``a`` and ``b``: ``round(dot / sqrt(|a|^2 |b|^2), 9)`` in FP64. The products of two FP32 numbers are exact in FP64;
the sums are taken in FP64 and, whenever the result is within 1e-11 of a place where the rounding would turn, again with ``math.fsum``, which is exact
up to one rounding. The score therefore depends neither on the block sizes nor on the hardware. ``>=`` compares it with a threshold; equal scores are
ordered by record id; a node never finds itself. These are the decisions of the accepted reference ``exact-cosine-float64-round9-v1``.

**Speed.** Blocks are multiplied in FP32 with PyTorch. The FP32 value only decides what is far from every boundary. For ``d`` dimensions, unit
roundoff ``u = 2**-24`` and stored norms within ``1 +- e``, any order of summation (with or without fused operations) stays within
``g = d u / (1 - d u)`` times the product of the norms, so that

    |fp32 value - score| <= g (1 + e)^2 + ((1 + e)^2 - 1) + 1e-9.

This is the classical bound for inner products and no tuned tolerance. Everything inside the bound of a threshold or of the k-th place is computed
exactly. The bound supposes IEEE single precision: TF32, autocast and lower precisions are switched off, and an accelerator is refused until equal
decisions were shown on it.

**Capacity.** The number of neighbors above every threshold is counted completely, whatever is listed. A crowded query is enumerated again by
:func:`recover`; that policy has an identity of its own, and what it does not finish stays an open gap."""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from typing import Any, Iterator, Optional, Sequence

import numpy as np

from ...errors import ConfigError, SafetyGateError
from ...storage.ids import content_digest
from ..retrieval_profile import DECIMALS, DIRECTIONS
from .config import RetrievalCfg, SearchCfg
from .state import State, StateError, rows_digest
from .vectors import NORM_LIMIT, Interrupted, NodeVectors, open_shards

SEARCH = "gd-v0-blockwise-fp32-exact-boundary-v1"
RECOVERY = "gd-v0-complete-enumeration-v1"
SIDES = {"discovery_to_discovery": ("discovery", "discovery"), "discovery_to_protected": ("discovery", "protected"), "protected_to_discovery": ("protected", "discovery")}
PAIR_CHUNK = 4096                                                                # pairs that are recomputed at once
MASK_ROWS = 1 << 18                                                              # listed places of one block that are held at once

SCHEMA = """
CREATE TABLE IF NOT EXISTS hit (direction TEXT, q INT, available INT, above TEXT, listed INT, unit TEXT, PRIMARY KEY (direction, q)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS neighbor (direction TEXT, q INT, rank INT, ref INT, score REAL, unit TEXT, PRIMARY KEY (direction, q, rank)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS neighbor_unit ON neighbor (unit);
CREATE INDEX IF NOT EXISTS hit_unit ON hit (unit);
CREATE TABLE IF NOT EXISTS crowded (direction TEXT, q INT, above INT, state TEXT, unit TEXT, PRIMARY KEY (direction, q)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS recovered (direction TEXT, q INT, ref INT, score REAL, unit TEXT, PRIMARY KEY (direction, q, ref)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS recovered_unit ON recovered (unit);
"""
SEARCH_TABLES = {"hit": "direction, q", "neighbor": "direction, q, rank"}
RECOVERY_TABLES = {"crowded": "direction, q", "recovered": "direction, q, ref"}


def error_bound(dim: int, norm_error: float) -> float:
    if not 0 <= norm_error <= NORM_LIMIT:
        raise StateError("the vectors are not normalized")
    du = dim * 2.0 ** -24
    if du >= 0.01:
        raise ConfigError("the dimension is too large for a useful FP32 bound")
    w = (1 + norm_error) ** 2
    return du / (1 - du) * w + (w - 1) + 10.0 ** -DECIMALS


def exact_scores(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The score of the rows ``a[i]``, ``b[i]`` (FP32)."""
    x, y = a.astype(np.float64), b.astype(np.float64)
    dot, na, nb = np.einsum("ij,ij->i", x, y), np.einsum("ij,ij->i", x, x), np.einsum("ij,ij->i", y, y)
    s = dot / np.sqrt(na * nb)
    scaled = s * 10.0 ** DECIMALS
    for i in np.flatnonzero(np.abs(scaled - np.floor(scaled) - 0.5) < 0.01):
        p, q = x[i].tolist(), y[i].tolist()
        s[i] = math.fsum(u * v for u, v in zip(p, q)) / math.sqrt(math.fsum(u * u for u in p) * math.fsum(v * v for v in q))
    return np.round(s, DECIMALS)


@contextmanager
def full_precision() -> Iterator[Any]:
    """PyTorch without reduced matrix precision; the settings of the process come back afterwards."""
    import torch

    try:
        before = torch.get_float32_matmul_precision()
    except RuntimeError as exc:                                                  # set through two interfaces that contradict each other
        raise SafetyGateError("the matrix precision of this process is ambiguous; the search needs a process of its own") from exc
    torch.set_float32_matmul_precision("highest")                                # also turns TF32 off for matrix products
    if torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision() != "highest":
        torch.set_float32_matmul_precision(before)
        raise SafetyGateError("TF32 could not be turned off")
    try:
        with torch.inference_mode(), torch.autocast(device_type="cpu", enabled=False), torch.autocast(device_type="cuda", enabled=False):
            yield torch
    finally:
        torch.set_float32_matmul_precision(before)


def numerics(cfg: SearchCfg, dim: int, norm_error: float) -> dict:
    """The explicit numerical configuration. A device other than the CPU needs evidence of equal decisions."""
    if cfg.device != "cpu" and not cfg.accelerator_equivalence_evidence:
        raise SafetyGateError(f"the search on {cfg.device!r} is not qualified: equal decisions of the accelerator are not established (SR11)")
    return {"search": SEARCH, "score": "exact-cosine-float64-round9-v1", "block_dtype": "float32", "tf32": False, "autocast": False, "float32_matmul_precision": "highest",
            "device": cfg.device, "accelerator_equivalence_evidence": cfg.accelerator_equivalence_evidence, "fp32_error_bound": error_bound(dim, norm_error)}


def _under(x: float) -> float:
    return float(np.nextafter(np.float32(x), np.float32(-np.inf)))


def _over(x: float) -> float:
    return float(np.nextafter(np.float32(x), np.float32(np.inf)))


def search_block(torch: Any, queries: np.ndarray, query_nums: np.ndarray, refs: NodeVectors, *, keep: Optional[int], thresholds: Sequence[float], bound: float, block: int,
                 device: str = "cpu") -> Iterator[tuple[str, Any]]:
    """Compare one block of queries with all references.

    With ``keep``: yields one ``("result", (above, (query, reference, score)))`` with complete counts and the best ``keep`` neighbors above the lowest
    threshold. Without: yields ``("part", (query, reference, score))`` for every neighbor above the lowest threshold, block by block, and nothing else."""
    n, t = len(query_nums), np.asarray(thresholds, dtype=np.float64)
    low, high = [_under(x - bound) for x in t], [_over(x + bound) for x in t]
    above = np.zeros((n, len(t)), dtype=np.int64)
    best = (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float64))
    kth = np.full(n, -np.inf)
    q32 = torch.from_numpy(queries).to(device)
    for lo in range(0, len(refs), block):
        r = refs.block(lo, lo + block)
        nums = refs.num[lo:lo + block]
        s = q32 @ torch.from_numpy(r).to(device).T
        if s.dtype != torch.float32:
            raise StateError("the block product is not FP32")
        own = np.searchsorted(nums, query_nums)
        hit = np.flatnonzero((own < len(nums)) & (nums[np.minimum(own, len(nums) - 1)] == query_nums))
        if len(hit):
            s[torch.from_numpy(hit).to(device), torch.from_numpy(own[hit]).to(device)] = -2.0
        if keep is None:
            mask = s >= low[0]
        else:
            for j in range(len(t)):
                above[:, j] += (s >= high[j]).sum(dim=1).cpu().numpy()
            cut = np.full(n, low[0])
            if s.shape[1] > keep:
                place = torch.topk(s, keep, dim=1).values[:, -1].double().cpu().numpy()
                cut = np.maximum(cut, place - 2 * bound)
            cut = np.maximum(cut, kth - bound)
            down = np.nextafter(cut.astype(np.float32), np.float32(-np.inf))
            mask = s >= torch.from_numpy(down).to(device)[:, None]
            for j in range(len(t)):
                mask |= (s >= low[j]) & (s < high[j])
        found = [best] if keep is not None else []
        counts = mask.sum(dim=1).cpu().numpy()
        start = 0
        while start < n:                                                         # groups of queries whose listed places fit into the bound
            stop, size = start + 1, int(counts[start])
            while stop < n and size + counts[stop] <= MASK_ROWS:
                size += int(counts[stop])
                stop += 1
            if size:
                part = mask[start:stop].nonzero()
                qi, ri = part[:, 0].cpu().numpy() + start, part[:, 1].cpu().numpy()
                fast = s[start:stop][mask[start:stop]].cpu().numpy()
                for c in range(0, len(qi), PAIR_CHUNK):
                    a, b, f = qi[c:c + PAIR_CHUNK], ri[c:c + PAIR_CHUNK], fast[c:c + PAIR_CHUNK]
                    e = exact_scores(queries[a], r[b])
                    if np.abs(e - f).max() > bound:
                        raise StateError("an FP32 value is farther from the exact score than the bound allows; the device does not compute as supposed")
                    good = e >= t[0]
                    if keep is None:
                        if good.any():
                            yield "part", (query_nums[a[good]], nums[b[good]], e[good])
                        continue
                    for j in range(len(t)):
                        np.add.at(above[:, j], a[(f >= low[j]) & (f < high[j]) & (e >= t[j])], 1)
                    found.append((a[good], nums[b[good]], e[good]))
                    if sum(len(x[0]) for x in found) > 4 * MASK_ROWS:
                        found = [_best(found, keep)]
            start = stop
        if keep is not None:
            best = _best(found, keep)
            q, _, e = best
            last = np.flatnonzero(np.r_[q[1:] != q[:-1], True]) if len(q) else np.empty(0, np.int64)
            full = np.bincount(q, minlength=n) >= keep
            kth = np.full(n, -np.inf)
            kth[q[last]] = np.where(full[q[last]], e[last], -np.inf)
    if keep is not None:
        yield "result", (above, best)


def _best(parts: Sequence[tuple], keep: int) -> tuple:
    q, r, e = (np.concatenate([p[i] for p in parts]) for i in range(3))
    order = np.lexsort((r, -e, q))
    q, r, e = q[order], r[order], e[order]
    first = np.searchsorted(q, q, side="left")
    good = np.arange(len(q)) - first < keep
    return q[good], r[good], e[good]


def _sides(state: State, direction: str, shards: Any) -> tuple[NodeVectors, NodeVectors]:
    a, b = SIDES[direction]
    return NodeVectors(state, shards, a), NodeVectors(state, shards, b)


def _setting(cfg: SearchCfg, retrieval: RetrievalCfg, state: State) -> tuple[dict, dict, str]:
    seal = state.require("vectors")
    num = numerics(cfg, seal["detail"]["identity"]["dimension"], seal["detail"]["norm_error"])
    grid = {"top_k": retrieval.top_k, "thresholds": retrieval.thresholds}
    # block sizes are no part of the key: they decide nothing. They decide the units, though, so that a run continues only with the same ones
    # and the seal, and with it the identity of a release, names them: other sizes give the same content under another identity
    return num, grid, content_digest([seal["sha256"], num, grid])


def store(state: State, cfg: SearchCfg, retrieval: RetrievalCfg, *, stop_after: Optional[int] = None, log: Any = lambda m: None) -> dict:
    """Stage ``search``: the three directions one after the other, each with its own capacity."""
    num, grid, key = _setting(cfg, retrieval, state)
    if state.done("search"):
        return state.require("search", key)
    shards = open_shards(state)
    sizes = {d: state.db.execute(f"SELECT COUNT(*) FROM node JOIN vector USING (rendering) WHERE node.{SIDES[d][0]} = 1 AND status = 'embedded'").fetchone()[0] for d in DIRECTIONS}
    unit_key = content_digest([key, cfg.query_block])
    expected = {f"{d}/{i:06d}": unit_key for d in DIRECTIONS for i in range(math.ceil(sizes[d] / cfg.query_block))}
    todo, done = state.pending("search", expected), 0
    keep = retrieval.top_k[-1] + 1
    with full_precision() as torch:
        sides, now = None, None
        for unit in todo:
            if stop_after is not None and done >= stop_after:
                raise Interrupted(f"stopped after {done} blocks, as requested")
            direction, i = unit.split("/")[0], int(unit.split("/")[1])
            if direction != now:
                sides, now = _sides(state, direction, shards), direction
            queries, refs = sides                                                # type: ignore[misc]
            lo = i * cfg.query_block
            nums = queries.num[lo:lo + cfg.query_block]
            (_, (above, (q, r, e))), = search_block(torch, queries.block(lo, lo + cfg.query_block), nums, refs, keep=keep, thresholds=retrieval.thresholds,
                                                    bound=num["fp32_error_bound"], block=cfg.reference_block, device=cfg.device)
            own = np.isin(nums, refs.num)
            listed = np.bincount(q, minlength=len(nums))
            hits = [(direction, int(x), len(refs) - int(own[k]), json.dumps(above[k].tolist()), int(listed[k]), unit) for k, x in enumerate(nums)]
            rank = np.arange(len(q)) - np.searchsorted(q, q, side="left")
            rows = [(direction, int(nums[a]), int(k), int(b), float(s), unit) for a, k, b, s in zip(q, rank, r, e)]
            n, d = rows_digest([*hits, *rows])
            with state.transaction() as db:
                db.executemany("INSERT INTO hit VALUES (?,?,?,?,?,?)", hits)
                db.executemany("INSERT INTO neighbor VALUES (?,?,?,?,?,?)", rows)
                state.put_unit(db, "search", unit, unit_key, n, d)
            done += 1
    audit(state, retrieval, sizes)

    def rows_of(unit: str) -> Iterator[tuple]:
        yield from state.stream("SELECT * FROM hit WHERE unit = ? ORDER BY direction, q", (unit,))
        yield from state.stream("SELECT * FROM neighbor WHERE unit = ? ORDER BY direction, q, rank", (unit,))

    state.check_units("search", rows_of)
    state.seal("search", key, {"numerics": num, "grid": grid, "queries": sizes, "cells": cells(state, retrieval)}, expected_units=expected)
    log("[v0] search finished")
    return state.require("search", key)


def audit(state: State, retrieval: RetrievalCfg, sizes: dict[str, int]) -> None:
    """Every node with a vector was asked in every direction that concerns it, and the lists agree with the complete counts."""
    keep = retrieval.top_k[-1] + 1
    for d in DIRECTIONS:
        side = SIDES[d][0]
        want = f"SELECT num FROM node JOIN vector USING (rendering) WHERE node.{side} = 1 AND status = 'embedded'"
        missing = state.db.execute(f"SELECT COUNT(*) FROM ({want} EXCEPT SELECT q FROM hit WHERE direction = ?)", (d,)).fetchone()[0]
        extra = state.db.execute(f"SELECT COUNT(*) FROM (SELECT q FROM hit WHERE direction = ? EXCEPT {want})", (d,)).fetchone()[0]
        if missing or extra or state.db.execute("SELECT COUNT(*) FROM hit WHERE direction = ?", (d,)).fetchone()[0] != sizes[d]:
            raise StateError(f"search: {d} lacks {missing} queries and has {extra} foreign ones")
    bad = state.db.execute("""SELECT COUNT(*) FROM hit LEFT JOIN (SELECT direction, q, COUNT(*) AS c, MAX(rank) AS m FROM neighbor GROUP BY direction, q) USING (direction, q)
        WHERE COALESCE(c, 0) != listed OR listed != MIN(json_extract(above, '$[0]'), ?) OR COALESCE(m, -1) != listed - 1""", (keep,)).fetchone()[0]
    if bad or state.db.execute("SELECT COUNT(*) FROM (SELECT direction, q FROM neighbor EXCEPT SELECT direction, q FROM hit)").fetchone()[0]:
        raise StateError(f"search: {bad} lists do not agree with their counts")


def cells(state: State, retrieval: RetrievalCfg) -> dict[str, list[dict]]:
    """The 24 combinations per direction: counts of the complete search, never estimates (SR15-SR17). Nothing is selected."""
    out: dict[str, list[dict]] = {}
    for d in DIRECTIONS:
        rows = out[d] = []
        for i, t in enumerate(retrieval.thresholds):
            for k in retrieval.top_k:
                q, directed, omitted, saturated, short = state.db.execute(
                    f"SELECT COUNT(*), COALESCE(SUM(MIN(a, :k)), 0), COALESCE(SUM(MAX(a - :k, 0)), 0), COALESCE(SUM(a > :k), 0), COALESCE(SUM(available < :k), 0) "
                    f"FROM (SELECT json_extract(above, '$[{i}]') AS a, available FROM hit WHERE direction = :d)", {"k": k, "d": d}).fetchone()
                ties = state.db.execute("SELECT COUNT(*) FROM neighbor a JOIN neighbor b ON b.direction = a.direction AND b.q = a.q AND b.rank = a.rank + 1 "
                                        "WHERE a.direction = ? AND a.rank = ? AND a.score = b.score AND b.score >= ?", (d, k - 1, t)).fetchone()[0]
                pairs = state.db.execute("SELECT COUNT(*) FROM (SELECT DISTINCT MIN(q, ref), MAX(q, ref) FROM neighbor WHERE direction = ? AND rank < ? AND score >= ?)", (d, k, t)).fetchone()[0]
                rows.append({"top_k": k, "threshold": t, "queries": q, "directed_neighbors": directed, "neighbors_per_query": directed / q if q else None, "saturated_queries": saturated,
                             "omitted_above_threshold": omitted, "queries_with_tie_at_capacity": ties, "queries_with_fewer_references_than_k": short, "unique_pairs": pairs})
        rows.sort(key=lambda c: (c["top_k"], c["threshold"]))
    return out


# -- recovery -----------------------------------------------------------------------------------------------------------------------------------------


def candidate_policy(retrieval: RetrievalCfg) -> dict:
    """The identity under which candidates are evaluated. With recovery it is another policy than top-k alone."""
    if retrieval.selected is None:
        raise SafetyGateError("no retrieval capacity and threshold are selected: candidates need a decision after a retrieval qualification")
    c, r = retrieval.selected, retrieval.recovery
    d = {"top_k": c.top_k, "threshold": c.threshold, "recovery": None if not r.enabled else {"method": RECOVERY, "max_neighbors_per_query": r.max_neighbors_per_query}}
    return {**d, "sha256": content_digest(d)}


def recover(state: State, cfg: SearchCfg, retrieval: RetrievalCfg, *, stop_after: Optional[int] = None) -> dict:
    """Stage ``recovery``: all neighbors above the selected threshold of every query that has more of them than places. A query with more neighbors
    than the bound allows is recorded as not recovered and keeps blocking."""
    policy = candidate_policy(retrieval)
    num, _, searched = _setting(cfg, retrieval, state)
    key = content_digest([state.require("search", searched)["sha256"], policy["sha256"]])
    if state.done("recovery"):
        return state.require("recovery", key)
    k, t = retrieval.selected.top_k, retrieval.selected.threshold                # type: ignore[union-attr]
    i, limit, size = retrieval.thresholds.index(t), retrieval.recovery.max_neighbors_per_query, retrieval.recovery.queries_per_unit
    unit_key = content_digest([key, size])
    crowd = "SELECT q, json_extract(above, '$[%d]') AS a FROM hit WHERE direction = ? AND a > ? ORDER BY q" % i
    expected = {f"{d}/{u:06d}": unit_key for d in DIRECTIONS for u in range(math.ceil(state.db.execute(f"SELECT COUNT(*) FROM ({crowd})", (d, k)).fetchone()[0] / size))}
    done, shards = 0, open_shards(state) if expected else {}
    with full_precision() as torch:
        for unit in state.pending("recovery", expected):
            if stop_after is not None and done >= stop_after:
                raise Interrupted(f"stopped after {done} units, as requested")
            direction, u = unit.split("/")[0], int(unit.split("/")[1])
            rows = state.db.execute(crowd + " LIMIT ? OFFSET ?", (direction, k, size, u * size)).fetchall()
            take = [q for q, a in rows if retrieval.recovery.enabled and a <= limit]
            queries, refs = _sides(state, direction, shards)
            sub = queries.subset(take)
            with state.transaction() as db:
                if take:
                    for _, (q, r, e) in search_block(torch, sub.block(0, len(sub)), sub.num, refs, keep=None, thresholds=[t], bound=num["fp32_error_bound"], block=cfg.reference_block,
                                                     device=cfg.device):
                        db.executemany("INSERT INTO recovered VALUES (?,?,?,?,?)", ((direction, int(a), int(b), float(s), unit) for a, b, s in zip(q, r, e)))
                found = dict(db.execute("SELECT q, COUNT(*) FROM recovered WHERE unit = ? GROUP BY q", (unit,)))
                for q, a in rows:
                    if q in take and found.get(q, 0) != a:
                        raise StateError(f"recovery: {found.get(q, 0)} neighbors of a query were enumerated, {a} were counted")
                    db.execute("INSERT INTO crowded VALUES (?,?,?,?,?)", (direction, q, a, "recovered" if q in take else "too_many" if retrieval.recovery.enabled else "not_attempted", unit))
                n, sha = rows_digest([*db.execute("SELECT * FROM crowded WHERE unit = ? ORDER BY direction, q", (unit,)),
                                      *db.execute("SELECT * FROM recovered WHERE unit = ? ORDER BY direction, q, ref", (unit,))])
                state.put_unit(db, "recovery", unit, unit_key, n, sha)
            done += 1
    state.check_units("recovery", lambda x: [*state.db.execute("SELECT * FROM crowded WHERE unit = ? ORDER BY direction, q", (x,)),
                                             *state.db.execute("SELECT * FROM recovered WHERE unit = ? ORDER BY direction, q, ref", (x,))])
    for d in DIRECTIONS:
        want = state.db.execute(f"SELECT COUNT(*) FROM ({crowd})", (d, k)).fetchone()[0]
        if want != state.db.execute("SELECT COUNT(*) FROM crowded WHERE direction = ?", (d,)).fetchone()[0]:
            raise StateError(f"recovery: {d} does not account for every crowded query")
    summary = {d: dict(state.db.execute("SELECT state, COUNT(*) FROM crowded WHERE direction = ? GROUP BY state", (d,)).fetchall()) for d in DIRECTIONS}
    state.seal("recovery", key, {"policy": policy, "crowded": summary, "neighbors_recovered": state.db.execute("SELECT COUNT(*) FROM recovered").fetchone()[0]}, expected_units=expected)
    return state.require("recovery", key)
