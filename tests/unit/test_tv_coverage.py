"""TV-I1.3 R8: hybrid coverage is judged from the authoritative obligations of a sequence, and fails closed."""

from __future__ import annotations

import itertools
import json
import random

import pytest
from pydantic import ValidationError

from selfcorr.errors import SchemaError
from selfcorr.testing import tv_reference_fixtures as X
from selfcorr.validation.technical import reference as R

# the expected status of a REQUIRED outcome, written out independently of the implementation
STATUS = {"verified": "complete", "investigate": "investigate", "missing": "incomplete", "blocked": "incomplete",
          "not_reached": "incomplete", "not_applicable": "incomplete", "failed": "failed"}
ORDER = ("failed", "incomplete", "investigate", "complete")


def select(processed, boundaries=(), *, cap=40, policy=X.MINI_HYBRID):
    return policy.select(processed, cap=cap, seed=1, sequence_id="s", boundaries={"block_transition": boundaries})


def valid(sel):
    return {m: {r["index"]: "verified" for r in sel["required"] if m in r["methods"]} for m in R.METHODS}


def cover(sel, evidence):
    return R.hybrid_coverage(sel, evidence, sequence_id="s")


def pairs(sel):
    return [(m, r["index"]) for r in sel["required"] for m in r["methods"]]


def test_an_asserted_inapplicability_discharges_no_requirement():
    """The two reviewer defects about status, on every method."""
    sel = select(1)
    for m, word in itertools.product(R.METHODS, ("not_applicable", "not_reached")):
        c = cover(sel, {**valid(sel), m: {0: word}})
        assert c.status == "incomplete" and c.problems == (f"index 0 {m}: {word} was asserted for a required check",)


@pytest.mark.parametrize("index", [1, 2, 39, 40, 999_999, 2**70, -1, -(2**70)])
def test_evidence_outside_the_processed_positions_is_never_ignored(index):
    """The third reviewer defect. Index 1 is the token emitted last, which has no state."""
    sel = select(1)
    for m, outcome in itertools.product(R.METHODS, STATUS):
        good = valid(sel)
        c = cover(sel, {**good, m: {**good[m], index: outcome}})
        assert c.status == "failed" and [o.index for o in c.rejected] == [index]
        assert any("never processed" in p and str(index) in p for p in c.problems)


def test_every_required_pair_needs_a_verified_outcome():
    for processed, boundaries in ((1, ()), (2, (1,)), (10, (4, 8, 20)), (39, (4, 8, 16, 20, 30))):
        sel = select(processed, boundaries)
        good = valid(sel)
        assert cover(sel, good).status == "complete" and cover(sel, good).problems == ()
        for m, i in pairs(sel):
            without = {**good, m: {k: v for k, v in good[m].items() if k != i}}
            assert cover(sel, without).status == "incomplete"
            for outcome, status in STATUS.items():
                c = cover(sel, {**good, m: {**good[m], i: outcome}})
                assert c.status == status and bool(c.problems) == (outcome != "verified"), (m, i, outcome)


def test_simultaneous_defects_take_the_worst_status_and_are_all_reported():
    sel = select(10, (4, 8))
    all_pairs, good = pairs(sel), valid(sel)
    a, b, c = all_pairs[0], all_pairs[len(all_pairs) // 2], all_pairs[-1]
    for words in itertools.product(STATUS, repeat=3):
        ev = {m: dict(v) for m, v in good.items()}
        for (m, i), w in zip((a, b, c), words):
            ev[m][i] = w
        got = cover(sel, ev)
        assert got.status == min((STATUS[w] for w in words), key=ORDER.index), words
        assert len(got.problems) == sum(w != "verified" for w in words)


def test_random_evidence_agrees_with_an_independent_rule():
    rng = random.Random(8)
    for _ in range(400):
        n = rng.randrange(0, 14)
        sel = select(n, tuple(b for b in range(1, 14) if rng.random() < .3), cap=14)
        required, words = set(pairs(sel)), list(STATUS)
        ev = {m: {} for m in R.METHODS}
        for m, i in required:
            w = rng.choices(words, [60, 1, 1, 1, 1, 1, 1])[0]
            if rng.random() < .98:
                ev[m][i] = w
        for _ in range(rng.randrange(3)):
            ev[rng.choice(R.METHODS)].setdefault(rng.randrange(-1, 15), rng.choices(words, [6, 1, 1, 1, 1, 1, 1])[0])
        flat = {(m, i): w for m, v in ev.items() for i, w in v.items()}
        found = [STATUS[flat.get(p, "missing")] for p in required]
        found += [STATUS[w] if 0 <= i < n else "failed" for (m, i), w in flat.items() if (m, i) not in required]
        want = min(found, key=ORDER.index) if found else "complete"
        if want == "complete" and not required:
            want = "not_applicable"
        assert cover(sel, ev).status == want, (n, flat)


def test_empty_sequences_and_absent_evidence_are_no_success():
    empty = select(0, (4,))
    c = cover(empty, {})
    assert c.status == "not_applicable" and {o for r in c.rows for o in r.outcomes.values()} == {"not_reached"}
    assert cover(empty, {"storage": {0: "verified"}}).status == "failed"
    for n in (1, 2, 10):
        for nothing in ({}, {m: {} for m in R.METHODS}):
            c = cover(select(n), nothing)
            assert c.status == "incomplete" and len(c.problems) == len(pairs(select(n)))


def test_early_termination_keeps_planned_positions_apart():
    sel = select(10, (4, 20))
    c = cover(sel, valid(sel))
    late = [r for r in c.rows if r.index >= 10]
    assert c.status == "complete" and {19, 20, 15, 31} <= {r.index for r in late}
    assert all(set(r.outcomes.values()) == {"not_reached"} for r in late)
    assert (c.basis.cap, c.basis.processed) == (40, 10) and {0, 9} <= {r.index for r in c.rows}
    ev = valid(sel)
    ev["complete_causal"][20] = "verified"             # planned, but never processed
    assert cover(sel, ev).status == "failed"


@pytest.mark.parametrize("index", [True, False, "0", 0.0, None, (0,)])
def test_only_integers_are_generated_indices(index):
    with pytest.raises(SchemaError, match="no generated index"):
        cover(select(3), {"storage": [(index, "verified")]})


@pytest.mark.parametrize("outcome", ["surprise", "", "Verified", None, True, 1, ["verified"]])
def test_malformed_outcomes_and_unknown_methods_are_refused(outcome):
    with pytest.raises(SchemaError, match="is no outcome"):
        cover(select(3), {"storage": {0: outcome}})
    with pytest.raises(SchemaError, match="unknown reference methods"):
        cover(select(3), {**valid(select(3)), "storage ": {}})


def test_repeated_observations_never_resolve_to_the_better_one():
    sel = select(3)
    good = valid(sel)
    for first, second in itertools.product(STATUS, repeat=2):
        c = cover(sel, {**good, "storage": [*good["storage"].items(), (0, first), (0, second)]})
        assert c.status == "failed" and len(c.rejected) == 2
        assert any("more than once" in p for p in c.problems)


def test_additional_dense_observations_are_kept_and_hide_nothing():
    sel = select(39, (4, 8, 16, 20, 30))
    good = valid(sel)
    dense = {**good, "complete_causal": {i: "verified" for i in range(39)}}
    c = cover(sel, dense)
    assert c.status == "complete" and len(c.additional) == 39 - len(good["complete_causal"]) > 0
    extra = c.additional[0].index
    for word, status in STATUS.items():
        c = cover(sel, {**dense, "complete_causal": {**dense["complete_causal"], extra: word}})
        assert c.status == status and bool(c.problems) == (word != "verified")
    # an extra observation by one method satisfies nothing another method owes
    i = sel["selected"][0]["index"]
    less = {**dense, "isolated_prefix": {k: v for k, v in good["isolated_prefix"].items() if k != i}}
    assert cover(sel, less).status == "incomplete"


def test_the_evidence_and_the_selection_cannot_define_the_obligations():
    sel = select(10, (4, 8))
    good = valid(sel)
    fewer = {**sel, "required": sel["required"][:1]}
    loose = {**sel, "required": [{**r, "methods": ["storage"]} for r in sel["required"]]}
    for changed in (fewer, loose, {**sel, "unreached": []}, {**sel, "selected": []}, {**sel, "sentinels": []}):
        with pytest.raises(SchemaError, match="not the one its basis gives"):
            cover(changed, good)
    with pytest.raises(SchemaError, match="belongs to s"):
        R.hybrid_coverage(sel, good, sequence_id="other")
    with pytest.raises(SchemaError, match="another policy"):
        R.hybrid_coverage(sel, good, sequence_id="s", policy=R.HYBRID)
    unchecked = sel["basis"].model_copy(update={"processed": 99})             # skips validation; the rule does not
    with pytest.raises(SchemaError, match="under a cap of"):
        cover({**sel, "basis": unchecked}, good)


def test_a_record_cannot_state_what_its_content_does_not_support():
    sel = select(10, (4, 8, 20))
    good = valid(sel)
    records = [cover(sel, good), cover(sel, {}), cover(sel, {**good, "storage": {**good["storage"], 0: "failed"}}),
               cover(sel, {**good, "storage": {**good["storage"], 0: "investigate"}}),
               cover(sel, {**good, "storage": {**good["storage"], 11: "verified"}}), cover(select(0), {})]
    assert [r.status for r in records] == ["complete", "incomplete", "failed", "investigate", "failed", "not_applicable"]
    for rec in records:
        data = json.loads(rec.model_dump_json())
        assert R.HybridCoverage.model_validate_json(rec.model_dump_json()) == rec and rec.qualifies is False
        forged = [{**data, "status": s} for s in ("complete", "incomplete", "investigate", "failed", "not_applicable")
                  if s != rec.status]
        forged += [{**data, "problems": [*data["problems"], "x"]}, {**data, "qualifies": True},
                   {**data, "policy_status": "qualified"}, {**data, "rows": data["rows"][:-1]},
                   {**data, "rows": [*data["rows"], data["rows"][0]]}, {**data, "policy_sha256": "0" * 64},
                   {**data, "sequence_id": "t"}, {**data, "approved": True},
                   {**data, "basis": {**data["basis"], "processed": 9 if rec.basis.processed else 1}}]
        if data["problems"]:
            forged.append({**data, "problems": []})
        if data["rejected"]:
            forged.append({**data, "rejected": [], "status": "failed"})
        for f in forged:
            with pytest.raises(ValidationError):
                R.HybridCoverage.model_validate(f)
            with pytest.raises(ValidationError):
                R.HybridCoverage(**f)
    for word in set(STATUS) - {"verified"}:            # each outcome of a complete record, one at a time
        data = json.loads(records[0].model_dump_json())
        for r in data["rows"]:
            for m in R.METHODS:
                old, r["outcomes"][m] = r["outcomes"][m], word
                if word != old:
                    with pytest.raises(ValidationError):
                        R.HybridCoverage.model_validate(data)
                r["outcomes"][m] = old
    with pytest.raises(ValidationError):
        records[0].status = "failed"                   # immutable


def test_an_additional_observation_of_a_record_is_checked_too():
    sel = select(39, (4, 8, 16, 20, 30))
    good = valid(sel)
    free = next(i for i in range(39) if i not in good["complete_causal"])
    data = json.loads(cover(sel, {**good, "complete_causal": {**good["complete_causal"], free: "verified"}}).model_dump_json())
    ok = data["additional"][0]
    for bad in ({**ok, "index": 39}, {**ok, "index": -1}, {**ok, "index": 0}, {**ok, "outcome": "failed"},
                {**ok, "why": "that was never processed"}, {**ok, "index": True}):
        with pytest.raises(ValidationError):
            R.HybridCoverage.model_validate({**data, "additional": [bad]})
    with pytest.raises(ValidationError, match="listed twice"):
        R.HybridCoverage.model_validate({**data, "additional": [ok, ok]})


def test_a_loaded_record_is_compared_with_the_realized_sequence():
    """A shorter sequence has a self-consistent record of its own; only the execution knows the realized length."""
    short, real = select(5, (4,)), select(10, (4, 8))
    record = cover(short, valid(short))
    assert record.status == "complete"
    with pytest.raises(SchemaError, match="another processed, boundaries"):
        record.check_basis(real["basis"])
    cover(real, valid(real)).check_basis(real["basis"])
