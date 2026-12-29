"""Observations of all retrieval channels and the consolidated pairs (GA6-GA10, SR13-SR20).

An **observation** says that one channel, in one direction and from one query, brought two nodes together. It is never overwritten by another channel. A
**pair** has one stable identity, the two nodes in ascending order, and exists once however often it was observed. Neither a score nor a match
of normalized text establishes equivalence or independence.

What a channel did not compare is stored as a **gap** with its reason and its scope.

``local``: closed when the named discovery records leave the retained population. A collision group above the cap names *every* member, so both ends of
each comparison that was left out are named. A crowded discovery query names itself, and since the score is symmetric, the other end of each neighbor
it lost either listed the pair or is crowded and named too. A discovery input that could not be searched for names itself.

``global``: a protected question that could not be searched for, or a protected query that was not recovered. Every discovery question could overlap with
it, so that nothing smaller than the whole release is affected.

``restriction``: a protected question too short for a DataTrove signature. The channel has nothing to compare; the exhaustive semantic search and the
native signatures cover the question. It is reported as a limit of that one channel.

:data:`GAP_SCOPE` lists every combination that exists. The validator of releases judges the rows of a release by this table and not by their labels."""

from __future__ import annotations

import hashlib
import json
import shutil
from typing import Any, Iterator, Optional

import numpy as np

from ...data.store import sha256_file
from ...storage.ids import content_digest
from .config import RetrievalCfg
from .state import State, StateError, batches, rows_digest

LEXICAL = "gd-v0-lexical-v1"
DETERMINISTIC = ("identical_text", "exact_normalized", "template_group")
CHANNELS = (*DETERMINISTIC, "minhash_datatrove", "minhash_native")
GROUP_CAP = 200                                                                  # the accepted cap of a DataTrove collision group
NATIVE_COMPLETE = 5000                                                           # native buckets up to this size are compared completely instead of being cut at the accepted cap

SCHEMA = """
CREATE TABLE IF NOT EXISTS observation (a INT, b INT, channel TEXT, q INT, score REAL, hits INT, PRIMARY KEY (a, b, channel, q)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS lexical_gap (channel TEXT, reason TEXT, num INT, PRIMARY KEY (channel, reason, num)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS pair (a INT, b INT, required INT, blocked TEXT, crossing INT, evidence TEXT, PRIMARY KEY (a, b)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS gap (channel TEXT, reason TEXT, num INT, scope TEXT, PRIMARY KEY (channel, reason, num)) WITHOUT ROWID;
"""
LEXICAL_TABLES = {"observation": "a, b, channel, q", "lexical_gap": "channel, reason, num"}
PAIR_TABLES = {"pair": "a, b", "gap": "channel, reason, num"}


def _put(db: Any, channel: str, rows: Iterator[tuple[int, int, Optional[float]]], add: bool = False) -> None:
    """``add``: the score counts collisions; otherwise the best score stays."""
    keep = "score = COALESCE(score, 0) + COALESCE(excluded.score, 0)" if add else "score = MAX(COALESCE(score, -1), COALESCE(excluded.score, -1))"
    for part in batches(rows):
        db.executemany(f"INSERT INTO observation VALUES (?, ?, '{channel}', 0, ?, 1) ON CONFLICT DO UPDATE SET {keep}, hits = hits + 1", part)


def _rows(db: Any, channel: str) -> Iterator[tuple]:
    """Everything that one channel has stored: its observations and its gaps."""
    yield from db.execute("SELECT * FROM observation WHERE channel = ? ORDER BY a, b, q", (channel,))
    yield from db.execute("SELECT * FROM lexical_gap WHERE channel = ? ORDER BY reason, num", (channel,))


# (channel, reason) -> (scope for a discovery class, scope for a class with a protected record)
GAP_SCOPE = {
    ("semantic", "semantic_search_not_possible_too_long"): ("local", "global"),
    ("semantic_discovery_to_discovery", "retrieval_capacity_exceeded"): ("local", "local"),
    ("semantic_discovery_to_protected", "retrieval_capacity_exceeded"): ("local", "local"),
    ("semantic_protected_to_discovery", "retrieval_capacity_exceeded"): (None, "global"),
    ("minhash_datatrove", "lexical_search_not_possible_too_short"): ("local", "restriction"),
    ("minhash_datatrove", "lexical_group_cap_exceeded"): ("local", "local"),
    ("minhash_native", "lexical_group_cap_exceeded"): ("local", "local")}


def lexical_identity(dedup_cfg: Any) -> dict:
    from ..minhash import backend_spec

    d = {"version": LEXICAL, "minhash": dedup_cfg.minhash.model_dump(mode="json"), "backend": backend_spec(dedup_cfg.minhash), "normalization": dedup_cfg.normalization.model_dump(mode="json"),
         "group_cap": GROUP_CAP, "native_complete_up_to": NATIVE_COMPLETE}
    return {**d, "sha256": content_digest(d)}


def native_pairs_of_band(sig: np.ndarray, cfg: Any, band: int, note: Any) -> Iterator[tuple[int, int, float]]:
    """The accepted pairs of one band, and the pairs that its cap leaves out as long as a bucket has at most ``NATIVE_COMPLETE`` members. ``note`` gets the larger buckets."""
    from ..minhash import native_band_pairs

    large: list[np.ndarray] = []

    def look(members: Any) -> None:
        if len(members) > cfg.max_bucket:
            note(members) if len(members) > NATIVE_COMPLETE else large.append(np.asarray(members))

    yield from native_band_pairs(sig, cfg, band, look)
    for members in large:
        m = np.asarray(sig[members])
        for lo in range(0, len(m), 64):
            est = (m[lo:lo + 64, None, :] == m[None, lo:, :]).mean(axis=2)
            x, y = np.nonzero(est >= cfg.jaccard_threshold)
            for i, j, s in zip(x.tolist(), y.tolist(), est[x, y].tolist()):
                a, b = i + lo, j + lo
                if a < b and b >= cfg.max_bucket:                                # pairs of the first members were given above
                    yield (*sorted((int(members[a]), int(members[b]))), float(s))  # type: ignore[misc]


def _texts(state: State) -> Iterator[str]:
    for (t,) in state.stream("SELECT text FROM node JOIN content ON content.sha = node.rendering ORDER BY num"):
        yield t


def store_lexical(state: State, dedup_cfg: Any, *, log: Any = lambda m: None) -> dict:
    """Stage ``lexical``: identical and normalized text, templates and both MinHash channels over all nodes, discovery and protected together."""
    from ..engine import normalize
    from ..minhash import datatrove_groups, datatrove_stages, datatrove_unsigned, native_params, native_signature

    identity = lexical_identity(dedup_cfg)
    key = content_digest([state.require("records")["sha256"], identity["sha256"]])
    if state.done("lexical"):
        return state.require("lexical", key)
    mc, n = dedup_cfg.minhash, state.db.execute("SELECT COUNT(*) FROM node").fetchone()[0]
    expected = {c: key for c in CHANNELS}                                        # one transaction per channel, so that its rows can be compared with their digest
    todo = state.pending("lexical", expected)
    work = state.root / "lexical_work"
    work.mkdir(exist_ok=True)

    discovery = np.zeros(n + 1, dtype=bool)
    for (i,) in state.stream("SELECT num FROM node WHERE discovery"):
        discovery[i] = True

    def capped(db: Any, channel: str, members: Any, cap: int) -> None:
        if len(members) > cap and discovery[np.asarray(members) + 1].any():      # comparisons among protected questions alone are not required (D-182)
            db.executemany("INSERT OR IGNORE INTO lexical_gap VALUES (?, 'lexical_group_cap_exceeded', ?)", ((channel, int(m) + 1) for m in members))

    sources = {"identical_text": "SELECT x.num, y.num, 1.0 FROM node x JOIN node y ON x.rendering = y.rendering AND x.num < y.num",
               "exact_normalized": "SELECT x.num, y.num, 1.0 FROM node x JOIN node y ON x.n = y.n AND x.num < y.num AND x.rendering != y.rendering",
               "template_group": "SELECT f.num, o.num, NULL FROM (SELECT template, MIN(num) AS num FROM record JOIN node_of USING (id) WHERE template IS NOT NULL GROUP BY template) f "
                                 "JOIN (SELECT DISTINCT template, num FROM record JOIN node_of USING (id) WHERE template IS NOT NULL) o ON o.template = f.template AND o.num > f.num"}
    if set(DETERMINISTIC) & set(todo):
        state.db.execute("CREATE INDEX IF NOT EXISTS node_n ON node (n)")
        state.db.execute("CREATE INDEX IF NOT EXISTS node_rendering ON node (rendering)")
    for c in DETERMINISTIC:
        if c in todo:
            with state.transaction() as db:
                _put(db, c, state.stream(sources[c]))
                state.put_unit(db, "lexical", c, key, *rows_digest(_rows(db, c)))
    if "minhash_datatrove" in todo and n:
        folder = work / f"datatrove-{key[:12]}"
        dt, documents = datatrove_stages(_texts(state), mc.datatrove, folder, n_expected=n)
        unsigned = datatrove_unsigned(folder, dt, documents)
        groups = dict(datatrove_groups(folder))
        with state.transaction() as db:
            db.executemany("INSERT OR IGNORE INTO lexical_gap VALUES ('minhash_datatrove', 'lexical_search_not_possible_too_short', ?)", ((u + 1,) for u in unsigned))
            for b in range(mc.datatrove.num_buckets):
                for members in groups.get(b, []):
                    capped(db, "minhash_datatrove", members, GROUP_CAP)
                    m = members[:GROUP_CAP]
                    _put(db, "minhash_datatrove", ((x + 1, y + 1, 1.0) for i, x in enumerate(m) for y in m[i + 1:]), add=True)
            state.put_unit(db, "lexical", "minhash_datatrove", key, *rows_digest(_rows(db, "minhash_datatrove")))
        log("[v0] MinHash (DataTrove) finished")
    if "minhash_native" in todo and n:
        f = work / f"native-{key[:12]}.npy"
        marker = f.with_suffix(".json")
        if not marker.is_file() or json.loads(marker.read_text(encoding="utf-8")) != {"rows": n, "sha256": sha256_file(f) if f.is_file() else None}:
            sig = np.lib.format.open_memmap(f, mode="w+", dtype=np.uint32, shape=(n, mc.native.num_perm))
            p, q = native_params(mc.native)
            for i, t in enumerate(_texts(state)):
                sig[i] = native_signature(normalize(t, dedup_cfg.normalization), p, q, mc.native.shingle_chars)
            sig.flush()
            del sig
            marker.write_text(json.dumps({"rows": n, "sha256": sha256_file(f)}), encoding="utf-8")
        sig = np.load(f, mmap_mode="r")
        with state.transaction() as db:
            for b in range(mc.native.bands):
                _put(db, "minhash_native", ((i + 1, j + 1, s) for i, j, s in native_pairs_of_band(sig, mc.native, b, lambda m: capped(db, "minhash_native", m, NATIVE_COMPLETE))))
            state.put_unit(db, "lexical", "minhash_native", key, *rows_digest(_rows(db, "minhash_native")))
        del sig
        log("[v0] MinHash (native) finished")
    if not n:
        with state.transaction() as db:
            for u in (x for x in todo if x not in DETERMINISTIC):
                state.put_unit(db, "lexical", u, key, 0, hashlib.sha256().hexdigest())
    bad = state.db.execute("SELECT COUNT(*) FROM observation WHERE a >= b OR a < 1 OR b > (SELECT MAX(num) FROM node)").fetchone()[0]
    bad += state.db.execute(f"SELECT (SELECT COUNT(*) FROM observation WHERE channel NOT IN ({','.join('?' * len(CHANNELS))})) + (SELECT COUNT(*) FROM lexical_gap WHERE channel NOT IN "
                            f"({','.join('?' * len(CHANNELS))}))", (*CHANNELS, *CHANNELS)).fetchone()[0]
    if bad:
        raise StateError("lexical: the observations are not the ones that were committed")
    state.check_units("lexical", lambda c: _rows(state.db, c))
    counts = {c: state.db.execute("SELECT COUNT(*) FROM observation WHERE channel = ?", (c,)).fetchone()[0] for c in CHANNELS}
    gaps = {f"{c}: {r}": k for c, r, k in state.db.execute("SELECT channel, reason, COUNT(*) FROM lexical_gap GROUP BY channel, reason")}
    state.seal("lexical", key, {"identity": identity, "observations": counts, "gaps": gaps}, expected_units=expected)
    shutil.rmtree(work)                                                          # signatures of this stage; it made them itself
    return state.require("lexical", key)


SEMANTIC = """SELECT 'semantic_' || n.direction AS channel, n.q AS q, n.ref AS ref, n.score AS score FROM neighbor n
  LEFT JOIN crowded c ON c.direction = n.direction AND c.q = n.q AND c.state = 'recovered' WHERE c.q IS NULL AND n.rank < :k AND n.score >= :t
  UNION ALL SELECT 'semantic_' || direction, q, ref, score FROM recovered"""


def consolidate(state: State, retrieval: RetrievalCfg) -> dict:
    """Stage ``pairs``: one row per pair with its evidence by channel, what has to be verified, and every gap."""
    s = [state.require(x)["sha256"] for x in ("lexical", "recovery")]
    policy = state.require("recovery")["detail"]["policy"]
    key = content_digest([*s, policy["sha256"]])
    if state.done("pairs"):
        return state.require("pairs", key)
    args = {"k": policy["top_k"], "t": policy["threshold"]}
    with state.transaction() as db:
        db.execute("CREATE TEMP TABLE seen (a INT, b INT, channel TEXT, score REAL, n INT)")
        db.execute(f"INSERT INTO seen SELECT MIN(q, ref), MAX(q, ref), channel, MAX(score), COUNT(*) FROM ({SEMANTIC}) GROUP BY 1, 2, 3", args)
        # the share of buckets in which a pair collides, as the accepted channel reports it
        buckets = float(state.seal_of("lexical")["detail"]["identity"]["minhash"]["datatrove"]["num_buckets"])
        db.execute("INSERT INTO seen SELECT a, b, channel, CASE channel WHEN 'minhash_datatrove' THEN ROUND(score / ?, 6) ELSE score END, hits FROM observation", (buckets,))
        db.execute("""INSERT INTO pair SELECT s.a, s.b, NOT (x.protected AND y.protected),
            CASE WHEN x.rendering = y.rendering THEN 'missing_context: identical text with absent or different task context cannot be decided from the text' END,
            x.protected != y.protected, json_group_array(json_object('channel', s.channel, 'score', s.score, 'observations', s.n) ORDER BY s.channel)
            FROM seen s JOIN node x ON x.num = s.a JOIN node y ON y.num = s.b GROUP BY s.a, s.b""")
        db.execute("DROP TABLE temp.seen")
        db.execute("""INSERT INTO gap SELECT g.channel, g.reason, g.num, CASE WHEN g.reason = 'lexical_search_not_possible_too_short' AND node.protected THEN 'restriction' ELSE 'local' END
            FROM lexical_gap g JOIN node USING (num)""")
        db.execute("""INSERT INTO gap SELECT 'semantic', 'semantic_search_not_possible_too_long', num, CASE WHEN protected THEN 'global' ELSE 'local' END
            FROM node JOIN vector USING (rendering) WHERE status = 'too_long'""")
        db.execute("""INSERT INTO gap SELECT 'semantic_' || direction, 'retrieval_capacity_exceeded', q, CASE WHEN direction = 'protected_to_discovery' THEN 'global' ELSE 'local' END
            FROM crowded WHERE state != 'recovered'""")
    db = state.db
    lost = db.execute(f"SELECT COUNT(*) FROM (SELECT MIN(q, ref) AS a, MAX(q, ref) AS b FROM ({SEMANTIC}) UNION SELECT a, b FROM observation EXCEPT SELECT a, b FROM pair)", args).fetchone()[0]
    extra = db.execute(f"SELECT COUNT(*) FROM (SELECT a, b FROM pair EXCEPT SELECT * FROM (SELECT MIN(q, ref) AS a, MAX(q, ref) AS b FROM ({SEMANTIC}) UNION SELECT a, b FROM observation))",
                       args).fetchone()[0]
    if lost or extra:
        raise StateError(f"pairs: {lost} observed pairs are missing, {extra} pairs were never observed")
    c = dict(zip(("pairs", "required", "deferred_protected_internal", "crossing", "blocked"), db.execute(
        "SELECT COUNT(*), COALESCE(SUM(required), 0), COALESCE(SUM(1 - required), 0), COALESCE(SUM(crossing), 0), COALESCE(SUM(blocked IS NOT NULL), 0) FROM pair").fetchone()))
    nodes = db.execute("SELECT COUNT(*) FROM node").fetchone()[0]
    state.seal("pairs", key, {"policy": policy, **c, "average_degree": 2 * c["pairs"] / nodes if nodes else None,
                              "gaps": {f"{ch}: {r} ({sc})": k for ch, r, sc, k in db.execute("SELECT channel, reason, scope, COUNT(*) FROM gap GROUP BY channel, reason, scope")}})
    return state.require("pairs", key)
