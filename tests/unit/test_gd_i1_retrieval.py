"""GD-I1 retrieval measurement against a plain-Python search that shares no code with it, and the MinHash group caps."""

from __future__ import annotations

import math
import random

import pytest

np = pytest.importorskip("numpy", reason="retrieval profiling needs numpy")

from selfcorr.dedup import retrieval_profile as rp  # noqa: E402
from selfcorr.dedup.minhash import NativeMinHashCfg, native_pairs  # noqa: E402
from selfcorr.errors import ConfigError  # noqa: E402

KS, TS = [1, 3, 8, 20], [-0.5, 0.0, 0.5, 0.7, 0.9, 1.0]


def _cos(a, b):
    return round(sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a)) / math.sqrt(sum(y * y for y in b)), 9)


def _world(seed):
    rng = random.Random(seed)
    base = [[rng.choice([-2, -1, 0, 1, 2]) for _ in range(4)] for _ in range(14)]
    vec = {}
    for i in range(40):                                       # repeated vectors give exact ties and scores of 1
        v = rng.choice(base)
        vec[f"r{i:02d}"] = np.array(v if any(v) else [1, 0, 0, 0], dtype=np.float32)
    ids = list(vec)
    rng.shuffle(ids)
    return vec, ids[:18], ids[8:]                              # queries and references overlap


@pytest.mark.parametrize("seed", range(6))
def test_grid_equals_an_independent_search(seed):
    vec, queries, refs = _world(seed)
    rows = rp.rank(vec, queries, refs, k_max=KS[-1], thresholds=TS)
    cells = {(c["top_k"], c["threshold"]): c for c in rp.grid(rows, KS, TS)}
    assert len(cells) == len(KS) * len(TS)
    truth = {q: sorted(((-_cos(vec[q].tolist(), vec[r].tolist()), r) for r in refs if r != q)) for q in queries}
    for (k, t), c in cells.items():
        above = {q: [(s, r) for s, r in v if -s >= t] for q, v in truth.items()}
        pairs = {tuple(sorted((q, r))) for q, v in above.items() for _, r in v[:k]}
        assert set(rp.pairs_at(rows, k, t)) == pairs and c["unique_pairs"] == len(pairs)
        assert c["directed_neighbors"] == sum(min(k, len(v)) for v in above.values())
        assert c["omitted_above_threshold"] == sum(max(0, len(v) - k) for v in above.values())
        assert c["saturated_queries"] == sum(len(v) > k for v in above.values())
        assert c["queries_with_tie_at_capacity"] == sum(len(v) > k and v[k - 1][0] == v[k][0] for v in above.values())
        assert c["queries_with_fewer_references_than_k"] == sum(len(v) < k for v in truth.values())


def test_ties_self_matches_boundaries_and_order():
    vec = {k: np.array(v, dtype=np.float32) for k, v in {"q": [1, 0], "b": [2, 0], "a": [3, 0], "c": [0, 1], "d": [3, 4]}.items()}
    row, = rp.rank(vec, ["q"], ["d", "c", "b", "a", "q"], k_max=2, thresholds=[0.6, 1.0])
    assert row["neighbors"] == [["a", 1.0], ["b", 1.0], ["d", 0.6]] and row["above"] == [3, 2]     # 0.6 is inside its threshold
    assert row["available"] == 4
    cell = rp.cell([row], 1, 1.0, 1)
    assert (cell["saturated_queries"], cell["queries_with_tie_at_capacity"], cell["omitted_above_threshold"]) == (1, 1, 1)
    again, = rp.rank(dict(reversed(vec.items())), ["q"], ["a", "q", "b", "c", "d"], k_max=2, thresholds=[0.6, 1.0])
    assert again == row
    assert rp.rank(vec, ["q"], [], k_max=2, thresholds=[0.5])[0]["neighbors"] == []


def test_unusable_vectors_and_grids_are_refused():
    vec = {"a": np.zeros(2), "b": np.ones(2), "c": np.array([np.nan, 1])}
    for q in ("a", "c"):
        with pytest.raises(ConfigError):
            rp.rank(vec, [q], ["b"], k_max=1, thresholds=[0.5])
    for kw in (dict(k_max=0, thresholds=[0.5]), dict(k_max=1, thresholds=[0.9, 0.5])):
        with pytest.raises(ConfigError):
            rp.rank(vec, ["b"], ["b"], **kw)


def test_joint_search_loses_what_the_separate_search_finds():
    vec = {f"d{i}": np.array([1, 0.001 * i]) for i in range(30)}
    vec["q"], vec["p"] = np.array([1.0, 0.0]), np.array([1.0, 0.5])
    d = rp.rank(vec, ["q"], [f"d{i}" for i in range(30)], k_max=20, thresholds=[0.7])
    p = rp.rank(vec, ["q"], ["p"], k_max=20, thresholds=[0.7])
    assert rp.lost_in_joint_search(d, p, [5, 20], 0.7) == {"threshold": 0.7, "protected_neighbors": 1, "lost_by_top_k": {"5": 1, "20": 1}}
    d = rp.rank(vec, ["q"], ["d1", "d2"], k_max=20, thresholds=[0.7])
    assert rp.lost_in_joint_search(d, p, [2, 3], 0.7)["lost_by_top_k"] == {"2": 1, "3": 0}


def test_one_entry_per_representative_pair_with_every_channel():
    rep = {"a": "a", "a2": "a", "b": "b", "c": "c"}
    merged, report = rp.merge_channels({"x": {("a", "b"): 0.5, ("a2", "b"): 0.9, ("a", "a2"): 1.0}, "y": {("a2", "b"): None}, "z": {("b", "c"): 0.1}}, rep)
    assert list(merged) == [("a", "b"), ("b", "c")]
    assert merged[("a", "b")] == [{"channel": "x", "score": 0.9, "record_pairs": 2}, {"channel": "y", "score": None, "record_pairs": 1}]
    assert (report["record_pairs_all_channels"], report["unique_record_pairs"], report["unique_representative_pairs"]) == (5, 4, 2)
    assert report["evidence_inside_identity_classes"] == 1 and report["found_by_one_channel_only"] == {"x": 0, "y": 0, "z": 1}


def test_minhash_group_caps_are_reported_and_change_no_candidate():
    texts = ["the very same question about seven apples"] * 6 + ["something entirely different here"]
    cfg = NativeMinHashCfg(max_bucket=4)
    stats: dict = {}
    pairs = native_pairs(texts, cfg, stats)
    assert pairs == native_pairs(texts, cfg) and len(pairs) == 6                       # 4 of 6 members were compared
    assert stats["members_of_capped_groups"] == list(range(6)) and stats["capped_groups"] == cfg.bands
    assert stats["group_pairs_not_compared"] == cfg.bands * (15 - 6)
    free: dict = {}
    assert len(native_pairs(texts, NativeMinHashCfg(), free)) == 15 and free["capped_groups"] == 0


def test_datatrove_group_cap_is_reported(tmp_path):
    pytest.importorskip("datatrove", reason="needs the 'dedup' extra")
    from selfcorr.dedup.minhash import DataTroveMinHashCfg, datatrove_candidates

    texts = ["Find the sum of the first seven even positive integers now."] * 5
    stats: dict = {}
    got = datatrove_candidates(texts, DataTroveMinHashCfg(), tmp_path / "w", max_group=3, stats=stats)
    assert len(got) == 3 and stats["members_of_capped_groups"] == [0, 1, 2, 3, 4] and stats["capped_groups"] > 0
