"""GD-I2: records, vectors, the blockwise search, recovery, lexical channels and consolidated pairs, compared with the accepted small implementations."""

from __future__ import annotations

import json
import random
import sqlite3
from contextlib import closing

import pytest

np = pytest.importorskip("numpy", reason="the V0 retrieval needs numpy")
torch = pytest.importorskip("torch", reason="the V0 retrieval needs torch")

from selfcorr.dedup import retrieval_profile as rp  # noqa: E402
from selfcorr.dedup.engine import load_dedup_config, normalize  # noqa: E402
from selfcorr.dedup.v0 import candidates, search, vectors  # noqa: E402
from selfcorr.dedup.v0 import scope as S  # noqa: E402
from selfcorr.dedup.v0.config import EmbeddingCfg, SearchCfg, load_pipeline_config, open_decisions  # noqa: E402
from selfcorr.dedup.v0.pipeline import SCHEMA, STAGES, Run  # noqa: E402
from selfcorr.dedup.v0.state import State, StateError  # noqa: E402
from selfcorr.errors import ConfigError, SafetyGateError, SchemaError  # noqa: E402
from selfcorr.testing import v0_world as W  # noqa: E402


class TableEmbedder(W.FamilyEmbedder):
    """Vectors from a table: chosen geometry."""

    def __init__(self, table, dim, tokens=None):
        super().__init__(dim)
        self.table, self.tokens = table, tokens or {}

    def spec(self):
        return {"backend": "table", "dim": self.dim, "test_only": True}

    def count_tokens(self, texts):
        return [self.tokens.get(t, 5) for t in texts]

    def encode(self, texts):
        self.encoded += len(texts)
        return np.stack([np.asarray(self.table[t], dtype=np.float32) for t in texts])


def _items(n_active, n_protected):
    return [W.item(f"alpha {i} task") for i in range(n_active)] + [W.item(f"beta {i} task", source=W.PROTECTED[i % 2]) for i in range(n_protected)]


def _run(tmp, items, cfg, name="run", inv=None, records=True):
    inv = inv or W.write_inventory(tmp / f"inv-{name}", items)
    r = Run(tmp / name, inv, cfg, create=True)
    if records:
        r.records(W.source(items))
    return r


def _names(r):
    return dict(r.state.db.execute("SELECT num, id FROM node").fetchall())


def _vectors(r):
    """The stored vectors: the normalized FP32 rows are what every score is defined on."""
    shards = vectors.open_shards(r.state)
    return {i: shards[s][k] for i, s, k in r.state.db.execute("SELECT node.id, shard, row FROM node JOIN vector USING (rendering)")}


def _geometry(seed, n, dim=6):
    """Repeated directions (ties), directions on a threshold and random ones."""
    rng = random.Random(seed)
    base = [[rng.choice([-2, -1, 0, 1, 2, 3]) for _ in range(dim)] for _ in range(max(3, n // 3))]
    base += [[3, 4, 0, 0, 0, 0], [4, 3, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [4, 3, 0, 0, 0, 1e-7]]        # 0.96, 0.8 and 0.6 up to rounding
    out = []
    for _ in range(n):
        v = list(rng.choice(base))
        out.append([x * rng.choice([1, 2, 0.5]) for x in v] if any(v) else [1] + [0] * (dim - 1))
    return out


@pytest.mark.parametrize("seed, qb, rb", [(0, 7, 5), (1, 1, 3), (2, 64, 64), (3, 5, 1), (4, 13, 200), (5, 3, 11)])
def test_the_search_equals_the_accepted_reference_in_every_cell(tmp_path, seed, qb, rb):
    items = _items(34, 12)
    vec = {x["text"]: v for x, v in zip(items, _geometry(seed, len(items)))}
    cfg = W.config(embedding={"dimension": 6, "shard_rows": 9, "batch_size": 4}, search={"query_block": qb, "reference_block": rb},
                   retrieval={"top_k": [10, 25, 50, 100]})
    with _run(tmp_path, items, cfg) as r:
        r.embed(TableEmbedder(vec, 6))
        got = r.search()["detail"]["cells"]
        by_id = _vectors(r)
        name = _names(r)
        for d, (a, b) in search.SIDES.items():
            side = {k: [i for i, in r.state.db.execute(f"SELECT id FROM node WHERE {k} = 1")] for k in ("discovery", "protected")}
            want = rp.rank(by_id, side[a], side[b], k_max=100, thresholds=cfg.retrieval.thresholds)
            for w in want:
                num = r.state.db.execute("SELECT num FROM node WHERE id = ?", (w["query"],)).fetchone()[0]
                available, above = r.state.db.execute("SELECT available, above FROM hit WHERE direction = ? AND q = ?", (d, num)).fetchone()
                assert (available, json.loads(above)) == (w["available"], w["above"])
                have = [[name[x], s] for x, s in r.state.db.execute("SELECT ref, score FROM neighbor WHERE direction = ? AND q = ? ORDER BY rank", (d, num))]
                assert have == [x for x in w["neighbors"] if x[1] >= cfg.retrieval.thresholds[0]]
            grid = {(c["top_k"], c["threshold"]): c for c in rp.grid(want, cfg.retrieval.top_k, cfg.retrieval.thresholds)}
            assert len(got[d]) == 24
            for c in got[d]:
                w = grid[c["top_k"], c["threshold"]]
                assert all(c[k] == w[k] for k in ("directed_neighbors", "saturated_queries", "omitted_above_threshold", "queries_with_tie_at_capacity",
                                                  "queries_with_fewer_references_than_k", "unique_pairs")), (d, c, w)


def test_small_capacities_ties_and_complete_recovery(tmp_path):
    items = _items(60, 3)
    vec = {x["text"]: [1, 0, 0] if i % 2 else [1, 0.1, 0] for i, x in enumerate(items)}               # everything is a neighbor of everything
    cfg = W.config(embedding={"dimension": 3, "shard_rows": 9}, search={"query_block": 11, "reference_block": 7})
    with _run(tmp_path, items, cfg) as r:
        r.embed(TableEmbedder(vec, 3))
        cells = {(c["top_k"], c["threshold"]): c for c in r.search()["detail"]["cells"]["discovery_to_discovery"]}
        c = cells[10, 0.8]
        assert (c["saturated_queries"], c["directed_neighbors"], c["omitted_above_threshold"]) == (60, 600, 60 * 49) and c["queries_with_tie_at_capacity"] == 60
        assert r.recover()["detail"]["crowded"]["protected_to_discovery"] == {"recovered": 3}          # its own capacity and its own recovery
        r.lexical()
        assert r.pairs()["detail"]["pairs"] == 60 * 59 // 2 + 60 * 3
        channels = {x["channel"] for (e,) in r.state.db.execute("SELECT evidence FROM pair WHERE crossing") for x in json.loads(e)}
        assert channels >= {"semantic_discovery_to_protected", "semantic_protected_to_discovery"}


@pytest.mark.parametrize("recovery, state", [({"enabled": True, "max_neighbors_per_query": 20, "queries_per_unit": 4}, "too_many"), ({"enabled": False, "max_neighbors_per_query": 20, "queries_per_unit": 4}, "not_attempted")])
def test_an_incomplete_recovery_stays_a_gap(tmp_path, recovery, state):
    items = _items(30, 2)
    cfg = W.config(embedding={"dimension": 2}, retrieval={"recovery": recovery})
    with _run(tmp_path, items, cfg) as r:
        r.embed(TableEmbedder({x["text"]: [1, 0] for x in items}, 2))
        r.search()
        d = r.recover()["detail"]
        assert d["crowded"]["discovery_to_discovery"] == {state: 30} and d["crowded"]["protected_to_discovery"] == {state: 2}
        r.lexical()
        gaps = r.pairs()["detail"]["gaps"]
        assert gaps["semantic_discovery_to_discovery: retrieval_capacity_exceeded (local)"] == 30
        assert gaps["semantic_protected_to_discovery: retrieval_capacity_exceeded (global)"] == 2


def test_the_policy_with_recovery_has_its_own_identity_and_needs_a_decision():
    a, b = W.config().retrieval, W.config(retrieval={"recovery": {"enabled": False, "max_neighbors_per_query": 5, "queries_per_unit": 1}}).retrieval
    assert search.candidate_policy(a)["sha256"] != search.candidate_policy(b)["sha256"]
    with pytest.raises(SafetyGateError, match="no retrieval capacity"):
        search.candidate_policy(W.config(retrieval={"selected": None}).retrieval)


def test_scores_at_a_threshold_are_decided_exactly():
    """Pairs whose exact score lies within 1e-9 of 0.8: FP32 cannot separate them, the recomputation does."""
    rng = np.random.default_rng(3)
    dim, rows = 64, []
    for k in range(-20, 21):
        c = 0.8 + k * 1e-9
        a, b = np.linalg.qr(rng.standard_normal((dim, 2)))[0].T
        rows.append((a, c * a + (1 - c * c) ** 0.5 * b))
    q = np.stack([x for x, _ in rows]).astype(np.float64)
    r = np.stack([y for _, y in rows]).astype(np.float64)
    q32, _ = vectors.normalized(q, len(q), dim)
    r32, _ = vectors.normalized(r, len(r), dim)
    got = search.exact_scores(q32, r32)
    for i in range(len(rows)):                                                       # independent: exact rational arithmetic of the stored values
        from fractions import Fraction
        x, y = [Fraction(float(v)) for v in q32[i]], [Fraction(float(v)) for v in r32[i]]
        dot, nn = sum(u * v for u, v in zip(x, y)), sum(u * u for u in x) * sum(v * v for v in y)
        n = round(got[i] * 10 ** 9)
        lo, hi = Fraction(2 * n - 1, 2 * 10 ** 9), Fraction(2 * n + 1, 2 * 10 ** 9)
        assert lo * lo * nn <= dot * dot <= hi * hi * nn
    assert (got >= 0.8).any() and (got < 0.8).any()


def test_a_better_neighbor_in_a_later_block_survives_the_error_of_the_fast_value():
    """The fast product understates the later, better neighbor by less than the proven bound; the ranking has to see it all the same."""
    bound = 1e-6
    q = vectors.normalized(np.array([[1.0, 0, 0, 0]]), 1, 4)[0]
    row = lambda c: [c, (1 - c * c) ** 0.5, 0, 0]  # noqa: E731
    r = vectors.normalized(np.array([row(0.9), row(0.9 + 4e-7)]), 2, 4)[0]
    exact = search.exact_scores(np.repeat(q, 2, 0), r)
    assert exact[1] > exact[0]

    class Refs:
        num = np.arange(2) + 10

        def __len__(self):
            return 2

        def rows(self, places):
            return r[places]

        def block(self, lo, hi):
            return r[lo:hi]

    class Understated(torch.Tensor):
        """A device whose product errs downwards within the bound."""

        def __matmul__(self, other):
            return torch.Tensor(torch.matmul(self.as_subclass(torch.Tensor), other)) - 8e-7

    class Device:
        def __getattr__(self, name):
            return getattr(torch, name)

        @staticmethod
        def from_numpy(x):
            t = torch.from_numpy(x)
            return t.as_subclass(Understated) if x is q else t

    (_, (above, (_, found, score))), = search.search_block(Device(), q, np.array([1]), Refs(), keep=1, thresholds=[0.7], bound=bound, block=1, device="cpu")
    assert above.tolist() == [[2]] and found.tolist() == [11] and score[0] == exact[1]


def test_the_fp32_bound_holds_and_a_wrong_device_is_noticed():
    rng = np.random.default_rng(0)
    a, ea = vectors.normalized(rng.standard_normal((300, 1024)).astype(np.float32), 300, 1024)
    b, eb = vectors.normalized(a + 0.2 * rng.standard_normal(a.shape).astype(np.float32) / 32, 300, 1024)
    bound = search.error_bound(1024, max(ea, eb))
    fast = (torch.from_numpy(a) @ torch.from_numpy(b).T).numpy()
    assert np.abs(np.diag(fast) - search.exact_scores(a, b)).max() < bound < 1e-4

    class Refs:
        num = np.arange(300) + 1000
        __len__ = lambda s: 300  # noqa: E731
        block = lambda s, lo, hi: b[lo:hi]  # noqa: E731

    class Wrong:                                                                     # a product that is a little off
        float32 = torch.float32
        topk = staticmethod(torch.topk)
        from_numpy = staticmethod(lambda x: torch.from_numpy(x * np.float32(1.001)) if x.dtype == np.float32 and x.ndim == 2 else torch.from_numpy(x))

    ok = list(search.search_block(torch, a, np.arange(300), Refs(), keep=5, thresholds=[0.5], bound=bound, block=64))
    assert ok[0][0] == "result"
    with pytest.raises(StateError, match="farther from the exact score"):
        list(search.search_block(Wrong, a, np.arange(300), Refs(), keep=5, thresholds=[0.5], bound=bound, block=64))
    with pytest.raises(ConfigError, match="too large"):
        search.error_bound(200_000, 0.0)


def test_only_the_cpu_is_qualified_and_reduced_precision_is_off():
    cfg = SearchCfg(query_block=4, reference_block=4, device="cuda")
    with pytest.raises(SafetyGateError, match="not qualified"):
        search.numerics(cfg, 1024, 0.0)
    before = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("medium")
        with search.full_precision():
            assert torch.get_float32_matmul_precision() == "highest" and not torch.backends.cuda.matmul.allow_tf32 and not torch.is_autocast_enabled("cpu")
        assert torch.get_float32_matmul_precision() == "medium"
    finally:
        torch.set_float32_matmul_precision(before)


@pytest.mark.parametrize("raw, text", [
    (np.full((2, 3), np.nan, np.float32), "non-finite"), (np.array([[1, 0, np.inf], [1, 0, 0]], np.float32), "non-finite"), (np.zeros((2, 3), np.float32), "zero"), (np.ones((2, 4), np.float32), "expected"),
    (np.ones((1, 3), np.float32), "expected"), (np.ones((2, 3), np.float16), "reduced precision"), (np.ones((2, 3), np.int64), "reduced precision")])
def test_bad_vectors_are_refused(raw, text):
    with pytest.raises(ConfigError, match=text):
        vectors.normalized(raw, 2, 3)


def test_interrupted_and_reordered_runs_give_the_same_content(tmp_path):
    items = W.population(25, 12)
    cfg = W.config(embedding={"shard_rows": 13}, search={"query_block": 9, "reference_block": 10})
    inv = W.write_inventory(tmp_path / "inv", items)
    seals = []
    for name in ("a", "b"):
        with Run(tmp_path / name, inv, cfg, create=True) as r:
            r.records(W.source(items if name == "a" else items[:], units=3))
        steps = 0
        for step in ("embed", "search", "recover"):
            while True:
                with Run(tmp_path / name, inv, cfg) as r:                            # every attempt is a new process as far as the state is concerned
                    call = getattr(r, step)
                    args = [W.FamilyEmbedder()] if step == "embed" else []
                    try:
                        call(*args, **({"stop_after": 1} if name == "b" else {}))
                        break
                    except vectors.Interrupted:
                        steps += 1
        with Run(tmp_path / name, inv, cfg) as r:
            r.lexical()
            r.pairs()
            r.state.verify()
            seals.append({k: v["sha256"] for k, v in r.status()["stages"].items() if v["finished"]})
        assert steps > 5 if name == "b" else steps == 0
    assert seals[0] == seals[1]


def test_inputs_are_measured_completely_and_never_cut(tmp_path):
    items = _items(4, 2)
    tokens = {"alpha 1 task": 201, "alpha 2 task": 200, "beta 0 task": 5000}
    embedder = TableEmbedder({x["text"]: [1, i] for i, x in enumerate(items)}, 2, tokens)
    with _run(tmp_path, items, W.config(embedding={"dimension": 2, "max_input_tokens": 200})) as r:
        d = r.embed(embedder)["detail"]
        assert (d["inputs"], d["too_long"], d["longest_input_tokens"]) == (6, 2, 5000) and embedder.encoded == 4
        r.search()
        r.recover()
        r.lexical()
        gaps = r.pairs()["detail"]["gaps"]
        assert gaps["semantic: semantic_search_not_possible_too_long (local)"] == 1 and gaps["semantic: semantic_search_not_possible_too_long (global)"] == 1


def test_damaged_and_substituted_shards_are_noticed(tmp_path):
    items = _items(10, 2)
    with _run(tmp_path, items, W.config(embedding={"shard_rows": 5})) as r:
        r.embed(W.FamilyEmbedder())
        files = sorted((tmp_path / "run" / "vectors").glob("*.npy"))
        a, b = files[0].read_bytes(), files[1].read_bytes()
        files[0].write_bytes(b)                                                      # another shard of the same shape
        with pytest.raises(StateError, match="missing or damaged"):
            r.search()
        files[0].write_bytes(a[:-4] + b"\0\0\0\0")
        with pytest.raises(StateError, match="missing or damaged"):
            r.search()
        files[0].unlink()
        with pytest.raises(StateError, match="missing or damaged"):
            r.search()
        files[0].write_bytes(a)
        r.search()


def test_vectors_are_reused_only_under_the_same_identity(tmp_path):
    items = _items(10, 2)
    cfg = W.config()
    with _run(tmp_path, items, cfg, "one") as r:
        r.embed(W.FamilyEmbedder())
    with _run(tmp_path, items + [W.item("a new question", row=99)], cfg, "two") as r:
        e = W.FamilyEmbedder()
        assert r.embed(e, reuse=tmp_path / "one" / "vectors")["detail"]["reused"] == 12 and e.encoded == 1
    with _run(tmp_path, items, cfg, "three") as r:
        e = W.FamilyEmbedder(version="2")
        assert r.embed(e, reuse=tmp_path / "one" / "vectors")["detail"]["reused"] == 0 and e.encoded == 12
    keys = {vectors.embedding_identity(W.FamilyEmbedder(), EmbeddingCfg.model_validate({**cfg.embedding.model_dump(), **c}))["sha256"] for c in ({}, {"revision": "1" * 40}, {"max_input_tokens": 7})}
    assert len(keys) == 3


# -- lexical -----------------------------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("cap, threshold", [(4, 0.3), (2, 0.5), (200, 0.75)])
def test_native_pairs_beyond_the_cap_are_complete(cap, threshold):
    from selfcorr.dedup.minhash import NativeMinHashCfg, native_candidates

    rng = np.random.default_rng(cap)
    base = rng.integers(0, 50, (6, 128)).astype(np.uint32)
    sig = np.stack([np.where(rng.random(128) < 0.12, rng.integers(0, 50, 128), base[i % 6]) for i in range(60)]).astype(np.uint32)
    cfg = NativeMinHashCfg(max_bucket=cap, jaccard_threshold=threshold)
    big = []
    got = {}
    for band in range(cfg.bands):
        for a, b, s in candidates.native_pairs_of_band(sig, cfg, band, big.append):
            got[a, b] = s
    width = 128 // cfg.bands
    want = {}
    for a in range(60):
        for b in range(a + 1, 60):
            s = float((sig[a] == sig[b]).mean())
            if s >= threshold and any((sig[a, w * width:(w + 1) * width] == sig[b, w * width:(w + 1) * width]).all() for w in range(cfg.bands)):
                want[a, b] = s
    assert got == want and not big
    assert set((a, b) for a, b, _ in native_candidates(sig, cfg)) <= set(got)       # the accepted channel is contained


def test_lexical_channels_equal_the_accepted_ones(tmp_path):
    from selfcorr.dedup.minhash import datatrove_candidates, native_pairs

    items = W.population(30, 10) + [W.item("Compute  THIS sum of one and two."), W.item("compute this sum of one and two."), W.item("Compute this sum of one and two.", source="gsm8k"), W.item("x")]
    dc = load_dedup_config()[0]
    with _run(tmp_path, items, W.config()) as r:
        r.embed(W.FamilyEmbedder())
        r.search()
        r.recover()
        r.lexical()
        r.pairs()
        texts = [t for (t,) in r.state.db.execute("SELECT text FROM node JOIN content ON sha = rendering ORDER BY num")]
        have = {c: {(a - 1, b - 1): s for a, b, s in r.state.db.execute("SELECT a, b, score FROM observation WHERE channel = ?", (c,))} for c in candidates.CHANNELS}
        assert have["minhash_native"] == {(i, j): s for i, j, s in native_pairs([normalize(t, dc.normalization) for t in texts], dc.minhash.native)}
        want = {(i, j): s for i, j, s in datatrove_candidates(texts, dc.minhash.datatrove, tmp_path / "dt")}
        got = {(a - 1, b - 1): x["score"] for a, b, e in r.state.db.execute("SELECT a, b, evidence FROM pair") for x in json.loads(e) if x["channel"] == "minhash_datatrove"}
        assert got == want and want
        assert len(have["exact_normalized"]) == 3                                    # three wordings that differ in case and spaces
        short = r.state.db.execute("SELECT COUNT(*) FROM gap WHERE reason LIKE '%too_short'").fetchone()[0]
        assert short == r.state.db.execute("SELECT COUNT(*) FROM lexical_gap").fetchone()[0] >= 1


def test_capped_groups_name_every_member_and_only_if_discovery_is_concerned(tmp_path, monkeypatch):
    monkeypatch.setattr(candidates, "GROUP_CAP", 5)
    monkeypatch.setattr(candidates, "NATIVE_COMPLETE", 5)
    from selfcorr.dedup import minhash

    same = "the same long sentence about many things that are counted again and again in one town near the sea with number"
    items = [W.item(f"{same} {i}") for i in range(12)]
    for name, source, gaps in (("d", W.ACTIVE, True), ("p", "gsm8k", False)):
        rows = [{**x, "source": source} for x in items] + ([W.item("an unrelated and entirely different question of arithmetic, fully on its own today")] if name == "p" else [W.item("x y z of p", source="gsm8k")])
        cfg = load_dedup_config()[0]
        cfg = cfg.model_copy(update={"minhash": cfg.minhash.model_copy(update={"native": minhash.NativeMinHashCfg(**{**cfg.minhash.native.model_dump(), "max_bucket": 3, "jaccard_threshold": 0.5})})})
        with _run(tmp_path, rows, W.config(), name) as r:
            r.embed(W.FamilyEmbedder())
            r.search()
            r.recover()
            r.lexical(cfg)
            capped = r.state.db.execute("SELECT channel, COUNT(*) FROM lexical_gap WHERE reason = 'lexical_group_cap_exceeded' GROUP BY channel").fetchall()
            assert (dict(capped).get("minhash_datatrove") == 12) is gaps and bool(capped) is gaps


# -- records and state ---------------------------------------------------------------------------------------------------------------------------------------------


def test_equal_text_with_absent_context_is_never_decided_and_equal_tasks_share_one_node(tmp_path):
    items = [W.item("the same words"), W.item("the same words", source="gsm8k"), W.item("the same words", context="missing_files"), W.item("other words", source="math500")]
    with _run(tmp_path, items, W.config()) as r:
        assert r.state.db.execute("SELECT COUNT(*), SUM(discovery AND protected) FROM node").fetchone() == (3, 1)
        assert r.state.db.execute("SELECT COUNT(*) FROM node_of").fetchone()[0] == 4                        # every membership is kept
        r.embed(W.FamilyEmbedder())
        r.search()
        r.recover()
        r.lexical()
        assert r.pairs()["detail"]["blocked"] == 1


@pytest.mark.parametrize("change", ["missing", "other_text", "foreign", "other_collection", "unprotected"])
def test_records_that_are_not_those_of_the_inventory_are_refused(tmp_path, change):
    items = _items(6, 3)
    inv = W.write_inventory(tmp_path / "inv", items)
    bad = [dict(x, row=i) for i, x in enumerate(items)]
    if change == "missing":
        bad = bad[:-1]
    if change == "other_text":
        bad[0]["text"] = "something else"
    if change == "foreign":
        bad.append(W.item("new", row=77))
    if change == "other_collection":
        bad[0]["collection"] = "cn_k12"
    rows = [("u", iter(list(W.rows_of(bad))))]
    if change == "unprotected":
        rows = [("u", ({**r, "membership": {**r["membership"], "protected": False}} for r in W.rows_of(bad)))]
    with Run(tmp_path / "run", inv, W.config(), create=True) as r:
        with pytest.raises(StateError, match="records"):
            r.records(rows)
        assert not r.state.done("records")
        with pytest.raises(StateError, match="not finished"):
            r.embed(W.FamilyEmbedder())


ATTACKS = {
    "deleted": "DELETE FROM neighbor WHERE rowid IN (SELECT 1)", "row": "DELETE FROM pair WHERE a = (SELECT MIN(a) FROM pair)", "score": "UPDATE pair SET evidence = replace(evidence, '0.', '1.')",
    "vector": "UPDATE vector SET shard = 'v000001', row = 0 WHERE rendering = (SELECT MIN(rendering) FROM vector)", "count": "UPDATE hit SET above = '[0,0,0,0,0,0]'",
    "extra": "INSERT INTO neighbor VALUES ('discovery_to_discovery', 1, 99, 2, 0.9, 'x')", "unit": "DELETE FROM unit WHERE stage = 'search' AND unit LIKE '%000000'",
    "member": "UPDATE node SET protected = 0", "seal": "UPDATE stage SET key = 'x' WHERE stage = 'pairs'", "finished": "INSERT INTO stage SELECT 'verdicts', key, replace(seal, '\"pairs\"', '\"verdicts\"') FROM stage WHERE stage = 'pairs'"}


@pytest.mark.parametrize("name", [k for k in ATTACKS if k != "deleted"])
def test_changed_rows_and_invented_completion_are_noticed(tmp_path, name):
    items = W.population(20, 8)
    cfg = W.config(embedding={"shard_rows": 9})
    with _run(tmp_path, items, cfg) as r:
        for step in ("embed", "search", "recover", "lexical", "pairs"):
            getattr(r, step)(*([W.FamilyEmbedder()] if step == "embed" else []))
        inv, path = r.inventory, next((tmp_path / "run").glob("*.sqlite"))
    with closing(sqlite3.connect(path)) as db:
        assert db.execute(ATTACKS[name]).rowcount
        db.commit()
    with Run(tmp_path / "run", inv, cfg) as r, pytest.raises(StateError):
        r.state.verify()


@pytest.mark.parametrize("change", ("other seal", "stage removed"))
def test_a_changed_seal_file_is_noticed(tmp_path, change):
    items = W.population(12, 4)
    with _run(tmp_path, items, W.config()) as r:
        r.embed(W.FamilyEmbedder())
        r.search()
        inv = r.inventory
    path = tmp_path / "run" / "seals.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    if change == "other seal":
        d["vectors"]["sha256"] = "0" * 64
    else:
        del d["vectors"]
    path.write_text(json.dumps(d), encoding="utf-8")
    with Run(tmp_path / "run", inv, W.config()) as r, pytest.raises(StateError, match="seal file does not confirm"):
        r.recover()


def test_a_state_belongs_to_one_inventory_and_one_implementation(tmp_path):
    items = _items(5, 2)
    with _run(tmp_path, items, W.config()) as r:
        identity = dict(r.identity)
    other = W.write_inventory(tmp_path / "other", _items(6, 2))
    with pytest.raises(StateError):
        Run(tmp_path / "run", other, W.config())
    with pytest.raises(StateError):
        State(tmp_path / "run", {**identity, "implementation_sha256": "0" * 64}, STAGES, SCHEMA)
    with pytest.raises((StateError, SafetyGateError)):
        Run(tmp_path / "run", W.write_inventory(tmp_path / "again", items), W.config(), create=True)


def test_a_changed_setting_takes_back_exactly_what_depends_on_it(tmp_path):
    items = W.population(20, 8)
    with _run(tmp_path, items, W.config()) as r:
        for step in ("embed", "search", "recover", "lexical", "pairs"):
            getattr(r, step)(*([W.FamilyEmbedder()] if step == "embed" else []))
        before = {k: v["sha256"] for k, v in r.status()["stages"].items() if v["finished"]}
        inv = r.inventory
    with Run(tmp_path / "run", inv, W.config(retrieval={"selected": {"top_k": 25, "threshold": 0.75}})) as r:
        e = W.FamilyEmbedder()
        r.embed(e)
        r.search()
        r.recover()
        assert [k for k, v in r.status()["stages"].items() if v["finished"]] == ["records", "vectors", "search", "recovery"] and e.encoded == 0
        after = {k: v["sha256"] for k, v in r.status()["stages"].items() if v["finished"]}
        assert all(before[k] == after[k] for k in ("records", "vectors", "search")) and before["recovery"] != after["recovery"]


# -- settings and the real encoder ---------------------------------------------------------------------------------------------------------------------------------------


def test_the_shipped_settings_select_nothing_and_cannot_run(tmp_path, repo_root):
    cfg = load_pipeline_config(repo_root / "configs" / "dedup" / "v0_pipeline.yaml")
    assert cfg.config_status == "draft" and cfg.retrieval.selected is None and cfg.verification.systematic_failure is None
    assert (cfg.embedding.model, cfg.embedding.revision) == ("BAAI/bge-m3", load_dedup_config()[0].semantic.revision) if hasattr(load_dedup_config()[0].semantic, "revision") else True
    assert cfg.retrieval.top_k == [10, 25, 50, 100] and cfg.retrieval.thresholds == [0.7, 0.75, 0.8, 0.85, 0.9, 0.95] and len(open_decisions(cfg)) >= 5
    with pytest.raises(SafetyGateError, match="draft configuration"):
        Run(tmp_path / "run", W.write_inventory(tmp_path / "inv", _items(3, 1)), cfg, create=True)
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("change", [{"retrieval": {"top_k": [25, 10]}}, {"retrieval": {"selected": {"top_k": 11, "threshold": 0.8}}}, {"embedding": {"dimension": 0}}, {"search": {"query_block": 0}}])
def test_invalid_settings(change):
    with pytest.raises((ValueError, SchemaError)):
        W.config(**change)


def test_the_local_encoder_equals_the_first_token_state_and_cuts_nothing(tmp_path, needs_models):
    from transformers import AutoModel, PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaModel

    from selfcorr.data.store import sha256_file

    tokenizers = pytest.importorskip("tokenizers")
    words = {w: i for i, w in enumerate(["<s>", "<pad>", "</s>", "<unk>", *[f"w{i}" for i in range(40)]])}
    t = tokenizers.Tokenizer(tokenizers.models.WordLevel(words, unk_token="<unk>"))
    t.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    t.post_processor = tokenizers.processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
    d = tmp_path / "m"
    PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", unk_token="<unk>", model_max_length=8).save_pretrained(d)
    torch.manual_seed(0)
    XLMRobertaModel(XLMRobertaConfig(vocab_size=44, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32, max_position_embeddings=64)).save_pretrained(d)
    files = {p.name: {"sha256": sha256_file(p), "size": p.stat().st_size} for p in d.iterdir()}
    e = vectors.LocalDenseEncoder(d, files, model="tiny", revision="0" * 40)
    texts = [" ".join(f"w{(i * j) % 40}" for j in range(n)) for i, n in ((1, 3), (3, 30), (7, 12))]
    assert e.count_tokens(texts) == [5, 32, 14]                                      # more than the length that the tokenizer names
    got = e.encode(texts)
    model = AutoModel.from_pretrained(d, dtype=torch.float32).eval()
    for text, row in zip(texts, got):
        ids = torch.tensor([[0, *[words[w] for w in text.split()], 2]])
        with torch.no_grad():
            assert np.allclose(model(ids).last_hidden_state[0, 0].numpy(), row, atol=1e-5)
    assert got.dtype == np.float32 and e.spec()["dtype"] == "float32" and e.test_only is False
    with pytest.raises(SafetyGateError, match="not the approved ones"):
        vectors.LocalDenseEncoder(d, {**files, "config.json": {"sha256": "0" * 64, "size": 1}}, model="tiny", revision="0" * 40)
    with pytest.raises(SafetyGateError, match="not pinned"):
        vectors.LocalDenseEncoder(d, {}, model="tiny", revision="0" * 40)
    with _run(tmp_path, _items(3, 1), W.config()) as r, pytest.raises(SafetyGateError, match="test-only embedder"):
        r.embed(e)


# -- findings of the internal review ------------------------------------------------------------------------------------------------------------------------


def test_stages_of_another_configuration_are_never_continued(tmp_path):
    items = W.population(12, 4)
    with _run(tmp_path, items, W.config()) as r:
        W.retrieve(r, items)
        policy = r.state.require("pairs")["detail"]["policy"]
    d = W.config().model_dump(mode="json")
    changes = ({"retrieval": {**d["retrieval"], "selected": {"top_k": 100, "threshold": 0.7}}}, {"embedding": {**d["embedding"], "revision": "f" * 40}})
    for change in changes:
        with Run(tmp_path / "run", S.Inventory(tmp_path / "inv-run"), type(W.config()).model_validate({**d, **change})) as r:
            for step in (r.pairs, lambda: r.group(None, created_at="2026-12-28T00:00:00+00:00"), lambda: r.release(tmp_path / "x", created_at="2026-12-28T00:00:00+00:00")):
                with pytest.raises(SafetyGateError, match="made with other settings"):
                    step()
            assert r.state.require("pairs")["detail"]["policy"] == policy
    with Run(tmp_path / "run", S.Inventory(tmp_path / "inv-run"), type(W.config()).model_validate({**d, "embedding": {**d["embedding"], "batch_size": 3}})) as r:
        r.pairs()                                                                    # the size of a batch decides nothing
        assert r.cfg.deciding_sha256() == W.config().deciding_sha256() != type(W.config()).model_validate({**d, **changes[0]}).deciding_sha256()


@pytest.mark.parametrize("sql", ("DELETE FROM observation", "DELETE FROM lexical_gap", "INSERT INTO lexical_gap VALUES ('minhash_datatrove', 'invented', 2)", "UPDATE observation SET score = 0.5, hits = hits"))
def test_lexical_rows_changed_before_the_seal_are_noticed(tmp_path, monkeypatch, sql):
    items = W.population(12, 4) + [W.item("x")]
    with _run(tmp_path, items, W.config()) as r:
        r.embed(W.FamilyEmbedder())
        r.search()
        r.recover()
        with monkeypatch.context() as mp:
            mp.setattr(candidates, "native_pairs_of_band", lambda *a: (_ for _ in ()).throw(RuntimeError("stop")))
            with pytest.raises(RuntimeError):
                r.lexical()
        assert set(r.state.units("lexical")) == {*candidates.DETERMINISTIC, "minhash_datatrove"}
        r.state.db.execute(sql)
        with pytest.raises(StateError, match="lexical"):
            r.lexical()
        assert not r.state.done("lexical")


@pytest.mark.parametrize("change", ("wording_rank = 10", "answer_status = 'proof'", "reliability = 'majority_vote'", "membership = replace(membership, 'question', 'q')"))
def test_records_changed_before_the_seal_are_noticed(tmp_path, change):
    items = W.population(12, 4)
    with _run(tmp_path, items, W.config(), records=False) as r:
        units = W.source(items, units=2)
        first = next(iter(units))
        with pytest.raises(RuntimeError):
            r.records(iter_then_stop(first))
        r.state.db.execute(f"UPDATE record SET {change}")
        with pytest.raises(StateError, match="records: the rows of the unit"):
            r.records(W.source(items, units=2))


def iter_then_stop(first):
    yield first
    raise RuntimeError("stop")


def test_a_run_cannot_reuse_the_files_it_replaces(tmp_path):
    items = W.population(12, 4)
    with _run(tmp_path, items, W.config()) as r:
        r.embed(W.FamilyEmbedder())
        with pytest.raises(SafetyGateError, match="its own vector files"):
            r.embed(W.FamilyEmbedder(), reuse=tmp_path / "run" / "vectors")


def test_no_function_stores_records_of_a_genuine_inventory(tmp_path):
    from selfcorr.data.store import atomic_write_json
    from selfcorr.dedup.v0 import pipeline, records
    from selfcorr.dedup.v0.state import State
    from selfcorr.storage.ids import content_digest

    items = [W.item("one"), W.item("p", source="gsm8k")]
    h = {k: v for k, v in W.write_inventory(tmp_path / "g", items).header.items() if k != "inventory_sha256"}
    h["scope"] = {**h["scope"], "evidence_status": "genuine_upstream_files"}
    atomic_write_json(tmp_path / "g" / "inventory.json", {**h, "inventory_sha256": content_digest(h)})
    inv = S.Inventory(tmp_path / "g")
    for evidence in ("genuine_upstream_files", "synthetic_fixture"):
        with State(tmp_path / evidence, {"inventory_sha256": inv.sha256, "evidence": evidence}, pipeline.STAGES, pipeline.SCHEMA, create=True) as s:
            with pytest.raises(SafetyGateError, match="not authorized"):
                records.store(s, inv, W.source(items))
