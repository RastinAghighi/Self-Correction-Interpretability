"""TV-I2.1 corrective tasks F1 (exact BOS) and F2 (empty storage boundaries are not planning defaults)."""

from __future__ import annotations

import pytest

from selfcorr.errors import SchemaError
from selfcorr.validation.technical import reference as R
from selfcorr.validation.technical import supplement as S
from selfcorr.validation.technical.fixture import load_manifest

BOS, EOS, PAD = 1, 2, 3
SPECIAL = {"bos_id": BOS, "special_ids": {BOS, EOS, PAD}}


@pytest.fixture(scope="module")
def supplement():
    return S.load_supplement(load_manifest())


def _stream(s, first=BOS, fill=7, cap=None):
    return [first, *([fill] * (s.starting_context_tokens + (cap or s.assigned_caps[-1]) - 1))]


# -- F1 ------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("first", [EOS, PAD, 7, 0])
def test_only_the_exact_bos_id_opens_a_stream(supplement, first):
    assert S.stream_problems(supplement, _stream(supplement), **SPECIAL) == []
    assert S.stream_problems(supplement, _stream(supplement, first), **SPECIAL) == ["the stream does not start with BOS"]


@pytest.mark.parametrize("inside", [BOS, EOS, PAD])
def test_no_special_id_is_accepted_after_the_first_position(supplement, inside):
    for at in (1, 4096, 36863):
        ids = _stream(supplement)
        ids[at] = inside
        assert S.stream_problems(supplement, ids, **SPECIAL) == [f"special ids inside the material at [{at}]"]


@pytest.mark.parametrize("bos,special", [
    (None, {1, 2}), (True, {1, 2}), (1.0, {1, 2}), ("1", {1, 2}), (-1, {-1}), (9, {1, 2}), (1, ()), (1, {1, None}), (1, {1, -2})])
def test_an_unestablished_bos_or_special_id_fails_closed(supplement, bos, special):
    assert S.stream_problems(supplement, _stream(supplement), bos_id=bos, special_ids=special)


@pytest.mark.parametrize("ids", [[], [BOS], [True, 7], [BOS, 7.0], [BOS, -1], "1777", b"\x01\x07"])
def test_malformed_or_short_streams_fail_closed(supplement, ids):
    assert S.stream_problems(supplement, ids, **SPECIAL)


def test_the_bos_id_is_a_required_argument(supplement):
    with pytest.raises(TypeError, match="bos_id"):
        S.stream_problems(supplement, _stream(supplement), special_ids={1, 2})


def test_a_genuinely_shared_special_id_is_allowed_at_the_start_only(supplement):
    shared = {"bos_id": 5, "special_ids": {5}}         # one id serves as BOS and EOS in this synthetic configuration
    assert S.stream_problems(supplement, _stream(supplement, 5), **shared) == []
    ids = _stream(supplement, 5)
    ids[100] = 5
    assert "special ids inside" in S.stream_problems(supplement, ids, **shared)[0]


@pytest.mark.parametrize("which,first,at", [("original", EOS, None), ("changed-suffix", EOS, None),
                                            ("original", BOS, 50), ("changed-suffix", BOS, 5000), ("changed-suffix", BOS, 50)])
def test_both_streams_of_the_suffix_control_are_validated(supplement, which, first, at):
    good, other = _stream(supplement), _stream(supplement, fill=9)
    assert S.changed_suffix(supplement, good, other, 8192, **SPECIAL)[1] == 4095
    bad = good if which == "original" else other
    bad[0] = first
    if at is not None:
        bad[at] = EOS
    with pytest.raises(SchemaError, match=f"{which} stream"):
        S.changed_suffix(supplement, good, other, 8192, **SPECIAL)


def test_a_regime_needs_its_own_length_only(supplement):
    short, other = _stream(supplement, cap=8192), _stream(supplement, fill=9, cap=8192)
    assert S.changed_suffix(supplement, short, other, 8192, **SPECIAL)
    assert "are needed" in S.stream_problems(supplement, short, **SPECIAL)[0]
    with pytest.raises(SchemaError):
        S.changed_suffix(supplement, short, other, 16384, **SPECIAL)
    with pytest.raises(SchemaError, match="no regime"):
        S.stream_problems(supplement, short, cap=100, **SPECIAL)


# -- F2 ------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("empty", [{}, {"block_transition": ()}, {"block_transition": [], "shard_transition": []}])
def test_an_explicitly_empty_boundary_set_stays_empty(supplement, empty):
    sel = S.regime_selection(supplement, 8192, boundaries=empty)
    assert sel["sentinels"] == sel["eligible_boundaries"] == [] and not any(v for _, v in sel["basis"].boundaries)
    assert dict(sel["basis"].boundaries).keys() == empty.keys()       # a named empty category stays distinguishable
    assert not any("block_transition" in r["reasons"] for r in sel["required"])


def test_none_alone_means_planning_defaults(supplement):
    assert S.regime_selection(supplement, 8192)["sentinels"] == [32, 4096, 8160]
    assert S.regime_selection(supplement, 8192, boundaries={"block_transition": (40, 80)})["sentinels"] == [40, 80]


def _observed(processed=8191, rows=32, shards=()):
    return {"block_transition": range(rows, processed, rows), "shard_transition": shards}


def test_realized_boundaries_follow_the_observation(supplement):
    got = S.realized_selection(supplement, 8192, _observed(shards=(64,)), processed=8191)
    assert got["sentinels"] == [32, 4096, 8160] and dict(got["basis"].boundaries)["shard_transition"] == (64,)
    early = {"block_transition": [5, *range(37, 8191, 32)], "shard_transition": []}     # a block closed early
    assert S.realized_selection(supplement, 8192, early, processed=8191)["sentinels"][0] == 5
    longer = S.realized_selection(supplement, 8192, _observed(32767), processed=32767)  # nested in the longest execution
    assert longer["sentinels"] == got["sentinels"]


@pytest.mark.parametrize("observed,why", [
    (None, "are required"), ({}, "are required"), ({"block_transition": range(32, 8191, 32)}, "are required"),
    ({**_observed(), "extension": ()}, "are required"),
    ({"block_transition": (), "shard_transition": ()}, "without a boundary after"),
    ({"block_transition": [*range(32, 4000, 32), *range(4096, 8191, 32)], "shard_transition": ()}, "without a boundary after"),
    ({"block_transition": [*range(32, 8191, 32), 8191], "shard_transition": ()}, "no processed positions"),
    ({"block_transition": [0, *range(32, 8191, 32)], "shard_transition": ()}, "no processed positions"),
    ({"block_transition": [True, *range(32, 8191, 32)], "shard_transition": ()}, "no processed positions"),
    (_observed(shards=(65,)), "where no block does")])
def test_missing_or_contradictory_realized_boundaries_are_refused(supplement, observed, why):
    with pytest.raises(SchemaError, match=why):
        S.realized_selection(supplement, 8192, observed, processed=8191)


def test_an_empty_observation_is_accepted_where_nothing_could_close(supplement):
    data = supplement.model_dump(mode="json")
    small = {**data, "assigned_caps": [16, 32], "starting_context_tokens": 16, "supplement_id": "synthetic-small"}
    s = S.LongDecodeSupplement.model_validate({**small, "supplement_sha256": S.supplement_digest(small)})
    policy = R.HybridReferencePolicy(min_assigned_cap=8)
    none = {"block_transition": (), "shard_transition": ()}
    assert S.realized_selection(s, 32, none, processed=31, policy=policy)["sentinels"] == []
    for processed in (30, True, None):
        with pytest.raises(SchemaError, match="do not cover"):
            S.realized_selection(s, 32, none, processed=processed, policy=policy)


def test_the_supplement_and_policy_identities_are_unchanged(supplement):
    assert supplement.supplement_sha256 == "70126130602cbd66c8f7fca932699aa5296e60864ba127778fac1a913e5a242a"
    assert R.HYBRID.sha256 == "88182476684ab16040a0a08fe6313fedad5dab344ef79c5e0a5a65375e639be4"
