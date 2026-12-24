"""TV-I1.3: the long-decode calibration supplement (LC1-LC8) and conservative admission accounting (RC1-RC7)."""

from __future__ import annotations

import itertools
import json
import random
import re

import pytest
from pydantic import ValidationError

from selfcorr.errors import SafetyGateError, SchemaError
from selfcorr.testing import tv_reference_fixtures as X
from selfcorr.validation.technical import accounting as A
from selfcorr.validation.technical import fixture as F
from selfcorr.validation.technical import plan as P
from selfcorr.validation.technical import reference as R
from selfcorr.validation.technical import supplement as S
from tests.unit.test_repo_hygiene import REPO_ROOT

H = "a" * 64
SPECIAL = {"bos_id": 1, "special_ids": {1, 2}}     # TV-I2.1 F1: the BOS id is explicit
SUPPLEMENT = "70126130602cbd66c8f7fca932699aa5296e60864ba127778fac1a913e5a242a"


@pytest.fixture(scope="module")
def manifest():
    return F.load_manifest()


@pytest.fixture(scope="module")
def plans(manifest):
    return {"isolated": P.build_plan(manifest), "hybrid": P.build_plan(manifest, reference_policy=R.HYBRID)}


@pytest.fixture(scope="module")
def supplement(manifest):
    return S.load_supplement(manifest)


@pytest.fixture(scope="module")
def table(manifest, supplement):
    return A.scenarios(manifest, supplement)


@pytest.fixture(scope="module", params=["float32", "bfloat16"])
def nested(needs_models, request, tmp_path_factory):
    return request.param, X.nested_regimes(tmp_path_factory.mktemp("long") / "store", request.param)


# -- RC1: ceilings against brute force ----------------------------------------------------------------------------------------


def every(prompt, n):
    """Oracle: one forward per processed position, counted one by one."""
    return R.ReferenceWork(sum(1 for _ in range(n)), sum(len(range(prompt + i + 1)) for i in range(n)))


SPARSE = R.CheckpointPolicy(early=(0,), geometric_start=5, random=1)
SPARSE_HYBRID = R.HybridReferencePolicy(min_assigned_cap=2, isolated=SPARSE)


def test_the_isolated_ceiling_counts_every_prefix_once():
    for p, n in itertools.product(range(1, 9), range(0, 30)):
        assert R.CheckpointPolicy.every_prefix(p, n) == every(p, n)
    assert R.CheckpointPolicy.every_prefix(7, 0) == (0, 0) and R.CheckpointPolicy.every_prefix(7, 1) == (1, 8)
    assert R.CheckpointPolicy.every_prefix(4096, 32767) == (32767, 32767 * 4096 + 32767 * 32768 // 2)
    for bad in ((0, 1), (1, -1)):
        with pytest.raises(SchemaError):
            R.CheckpointPolicy.every_prefix(*bad)


@pytest.mark.parametrize("policy", [R.CHECKPOINTS, SPARSE], ids=["approved", "sparse"])
def test_no_block_schedule_exceeds_the_isolated_ceiling(policy):
    """Every set of boundaries of every length up to 9, with an execution event at every place beside them."""
    for n in range(0, 10):
        places = range(1, max(n, 1))
        for k in range(len(places) + 1):
            for b in itertools.combinations(places, k):
                both = [i for x in b for i in (x - 1, x)]
                for e in range(0, n + 1):
                    got = R.select_checkpoints(n, cap=n + 1, seed=k, sequence_id="s", policy=policy, events={
                        "block_transition": both, "shard_transition": both[:2], "extension": [e]})["selected"]
                    w = R.reference_work(3, got)
                    assert len({c["index"] for c in got}) == w.forwards <= n and w.tokens <= every(3, n).tokens
    full = R.select_checkpoints(9, cap=10, seed=0, sequence_id="s", policy=policy,
                                events={"block_transition": range(9)})["selected"]
    assert R.reference_work(3, full) == every(3, 9)                             # the ceiling is attained


def test_no_block_schedule_exceeds_the_hybrid_ceiling():
    for cap in range(2, 11):
        isolated, one = SPARSE_HYBRID.bound(3, cap, unplaced=2)
        assert one == (1, 3 + cap - 1)
        for n in range(0, cap):
            places = range(1, max(n, 1))
            for k in range(len(places) + 1):
                for b in itertools.combinations(places, k):
                    for e in range(0, n, 2):
                        s = SPARSE_HYBRID.select(n, cap=cap, seed=k, sequence_id="s", boundaries={
                            "block_transition": b, "shard_transition": b[::2]}, events={"extension": [e, e + 1]})
                        w = R.reference_work(3, s["selected"])
                        assert len(s["sentinels"]) <= 3 and w.forwards <= isolated.forwards and w.tokens <= isolated.tokens


def test_random_early_closures_at_long_lengths_stay_below_both_ceilings():
    rng = random.Random(13)
    for cap in (8192, 16384, 32768):
        for share in (.001, .05, .5, 1):
            n = rng.randrange(cap // 2, cap)
            layers = [{b for b in range(1, n) if rng.random() < share / 2} for _ in range(2)]    # layers may coincide
            union = sorted(set().union(*layers))
            alone = R.select_checkpoints(n, cap=cap, seed=1, sequence_id="s", events={
                "block_transition": [i for b in union for i in (b - 1, b)]})["selected"]
            top = R.CheckpointPolicy.every_prefix(4096, cap - 1)
            assert all(x <= y for x, y in zip(R.reference_work(4096, alone), top))
            s = R.HYBRID.select(n, cap=cap, seed=1, sequence_id="s", boundaries={"block_transition": union},
                                events={"extension": [n // 3, n // 3 + 1]})
            assert all(x <= y for x, y in zip(R.reference_work(4096, s["selected"]), R.HYBRID.bound(4096, cap, unplaced=2)[0]))


def test_each_case_is_charged_by_its_own_policy(plans):
    """Mixed plan: the hybrid ceilings replace exactly the six long cases, everything else is unchanged."""
    a, b = plans["isolated"], plans["hybrid"]
    by = {c.case_id: c for c in a.cases}
    whole = {c.compare_with[0] for c in b.cases if c.settings.get("reference_method") == "complete_causal"}
    assert len(whole) == 6 and {by[k].sampled_tokens for k in whole} == {8192, 16384, 32768}

    def ceiling(plan):
        """Oracle by case: isolated sequences position by position, everything else as planned."""
        total, cases = R.ReferenceWork(0, 0), {c.case_id: c for c in plan.cases}
        for c in plan.cases:
            if c.requirement == "optional" or not c.reference_forwards:
                continue
            w = R.ReferenceWork(c.reference_forwards, c.reference_tokens)
            if c.group == "cache_free" and not c.settings.get("reference_method"):
                src, n = cases[c.compare_with[0]], c.reference_sequences
                prefix = (src.natural_prompt_tokens + src.controlled_prefix_tokens) // n
                steps = src.fed_decode_tokens // n or src.sampled_tokens // n - 1
                w = R.ReferenceWork(n * steps, n * sum(range(prefix + 1, prefix + steps + 1)))
            total = total + R.ReferenceWork(c.runs * w.forwards, c.runs * w.tokens)
        return total

    for plan in (a, b):
        assert sum(P.reference_envelope(plan).values(), R.ReferenceWork(0, 0)) == ceiling(plan)
    assert ceiling(a) == (109802, 1088753992) and ceiling(b) == (28059, 75379152)


# -- RC3, RC4: obligations and reuse --------------------------------------------------------------------------------------------


def identity(**kw):
    base = dict(input_binding="seq", input_ids_sha256=H, prefix_tokens=5, coordinate=4, method="isolated_prefix",
                model_files_sha256=H, tokenizer_files_sha256=H, configuration_sha256=H, dtype="bfloat16", attention="sdpa")
    return R.ReferenceIdentity(**{**base, **kw})


def test_a_reference_is_reused_only_for_an_equal_and_known_identity():
    assert R.reuse_problems(identity(), identity()) == []
    other = {"input_binding": "x", "input_ids_sha256": "b" * 64, "model_files_sha256": "b" * 64, "dtype": "float32",
             "tokenizer_files_sha256": "b" * 64, "configuration_sha256": "b" * 64, "attention": "eager", "independent_run": 1}
    for k, v in other.items():
        assert R.reuse_problems(identity(), identity(**{k: v})) == [f"{k} differs"], k
    for k in ("input_binding", "input_ids_sha256", "model_files_sha256", "tokenizer_files_sha256", "configuration_sha256",
              "attention"):
        for pair in ((identity(**{k: None}), identity()), (identity(), identity(**{k: None})),
                     (identity(**{k: None}), identity(**{k: None}))):
            assert R.reuse_problems(*pair) == [f"{k} is not known"], k
    whole = identity(method="complete_causal", coordinate=None)
    assert {"method differs"} <= set(R.reuse_problems(whole, identity()))
    longer = identity(prefix_tokens=6, coordinate=5)   # a longer forward never replaces a shorter one
    assert "prefix_tokens differs" in R.reuse_problems(longer, identity())
    for bad in ({"coordinate": 3}, {"coordinate": None}, {"method": "complete_causal"}, {"cache": "dynamic"}):
        with pytest.raises(ValidationError):
            identity(**bad)


def test_merging_keeps_all_reasons_and_never_merges_the_unproven():
    ob = lambda why, **kw: R.ReferenceObligation(identity=identity(**kw), reasons=(why,))    # noqa: E731
    got = R.merge_obligations([ob("early"), ob("last"), ob("early"), ob("x", prefix_tokens=9, coordinate=8)])
    assert [o.reasons for o in got] == [("early", "last"), ("x",)] and R.obligation_work(got) == (2, 14)
    assert len(R.merge_obligations([ob("a", input_binding=None), ob("a", input_binding=None)])) == 2
    apart = [ob("a"), ob("a", input_binding="same length, other text"), ob("a", dtype="float32"), ob("a", independent_run=1),
             ob("a", configuration_sha256="b" * 64), ob("a", configuration_sha256=None)]
    assert len(R.merge_obligations(apart)) == len(apart)


def test_coinciding_events_cost_one_forward():
    sel = R.HYBRID.select(8191, cap=8192, seed=1, sequence_id="s", boundaries={
        "block_transition": [32, 4096, 8160], "shard_transition": [32, 4096, 8160]}, events={"extension": [31, 32]})
    items = R.isolated_obligations(10, sel, binding="s", dtype="bfloat16")
    assert R.obligation_work(R.merge_obligations(items)) == R.reference_work(10, sel["selected"])
    assert {"block_transition", "early", "extension", "shard_transition"} <= set(
        next(o for o in items if o.identity.coordinate == 10 + 31).reasons)


# -- RC2, RC5, RC6: scenarios, multiplicity, basis --------------------------------------------------------------------------------


def test_repetitions_multiply_and_unspecified_retries_stay_unknown():
    once = R.ReferenceWork(3, 50)
    assert A.execution_ceiling(once, repetitions=1, retries=0) == once
    assert A.execution_ceiling(once, repetitions=2, retries=0) == (6, 100)
    assert A.execution_ceiling(once, repetitions=2, retries=3) == (24, 400)
    assert A.execution_ceiling(once, repetitions=1, retries=None) is None
    for bad in ({"repetitions": 0, "retries": 0}, {"repetitions": 1, "retries": -1}, {"repetitions": True, "retries": 0},
                {"repetitions": 1, "retries": True}):
        with pytest.raises(SchemaError):
            A.execution_ceiling(once, **bad)


def test_the_accepted_totals_are_reproduced_and_the_supplement_stays_apart(table, plans):
    r = table["rows"]
    pick = lambda k: tuple(r[k][x] for x in ("reference_forwards", "reference_tokens", "reference_forwards_ceiling",  # noqa: E731
                                             "reference_tokens_ceiling"))
    assert pick("isolated baseline") == (8346, 72809876, 109802, 1088753992)
    assert pick("hybrid candidate") == (3331, 10280078, 28059, 75379152)
    assert pick("RP11 calibration (proposal)") == (30, 215764, 30, 215764)
    base = r["isolated baseline"]
    assert (base["natural_prompt_tokens"], base["controlled_prefix_tokens"], base["sampled_tokens"],
            base["controlled_incremental_tokens"], base["stored_payload_bound_bytes"]) == \
        (34934, 1618108, 117444, 61954, 60182716160)
    assert plans["isolated"].plan_sha256.startswith("00ae0db2") and plans["hybrid"].plan_sha256.startswith("504749bc")
    extra = [r["RP11 calibration (proposal)"], r["long-decode supplement (proposal)"]]
    for name, main in (("isolated", "isolated baseline"), ("hybrid", "hybrid candidate")):
        for k, v in r[f"{name} with both calibrations"].items():
            assert v == r[main][k] + sum(e[k] for e in extra), k
    assert r["separately scoped hardware comparison"] is None and set(table["unknown_everywhere"].values()) == {None}


def test_regular_work_never_exceeds_its_ceiling_and_the_parts_add_up(table):
    for name, row in table["rows"].items():
        if row is None:
            continue
        assert row["reference_forwards"] <= row["reference_forwards_ceiling"], name
        assert row["reference_tokens"] <= row["reference_tokens_ceiling"], name
        for unit in ("forwards", "tokens"):
            assert row[f"reference_{unit}"] == sum(row[f"{k}_{unit}"] for k in ("isolated", "complete", "hidden_state")), name
    a, b = table["rows"]["isolated baseline"], table["rows"]["hybrid with both calibrations"]
    assert b["reference_tokens"] < a["reference_tokens"] / 6 and b["reference_tokens_ceiling"] < a["reference_tokens_ceiling"] / 14


def test_a_changed_assumption_makes_the_resource_figures_stale(plans, supplement):
    basis = A.planning_basis(plans["hybrid"], supplement)
    real = dict(prompt_lengths_sha256=H, prefix_composition_sha256=H, model_files_sha256=H, tokenizer_files_sha256=H,
                execution_configuration_sha256=H, reuse_enforced_by="runner", retry_allowance=0, authorized_plan_id="p")
    assert set(basis.provisional) == set(real)
    with pytest.raises(SafetyGateError, match="provisional"):
        A.require_current(basis, basis)                # equal, and still not established
    final = basis.model_copy(update=real)
    A.require_current(final, final)
    with pytest.raises(SafetyGateError, match="stale: prompt_lengths_sha256"):
        A.require_current(basis, final)                # the planning figures never become final by themselves
    for k in A.ResourceBasis.model_fields:
        value = {"retry_allowance": 2, "reuse_enforced_by": "x", "authorized_plan_id": "q"}.get(k, "b" * 64)
        with pytest.raises(SafetyGateError, match=f"stale: {k} changed"):
            A.require_current(final, final.model_copy(update={k: value}))
    assert basis.sha256 != A.planning_basis(plans["hybrid"]).sha256 != A.planning_basis(plans["isolated"]).sha256


# -- RC7: what still blocks ----------------------------------------------------------------------------------------------------------


def test_bounding_early_closure_clears_no_other_blocker(manifest, plans, supplement):
    for name, extra in (("isolated", None), ("hybrid", supplement)):
        s = A.admission_status(manifest, plans[name], extra)
        assert s["admitted"] is False and all(s["open_by_stage"][k] for k in A.STAGES)
        # TV-I2.2 implemented three of them; their review, the provider and every real fact stay open
        built = ["reference reuse and deduplication enforced at run time", "G2 gated pretrained runner",
                 "G3 technical-only purpose identity",
                 # TV-I2.3 added these two; until then they blocked qualification here
                 "G1 multi-metric qualification gate", "reconciliation bound to incident evidence (R7)"]
        assert [i["item"] for i in s["items"] if i["status"] != "open"] == ["reference work under early block closure", *built]
        for item in ("GPU time", "financial cost", "peak device memory", "storage metadata bound", "real prompt lengths",
                     "model and tokenizer files", "hardware and software environment", "owner identity", "retry allowance",
                     "signed execution authorization", "provider safeguards",
                     "independent review of the TV-I2 implementation"):
            assert all(item in s["open_by_stage"][k] for k in A.STAGES), item
        old = P.admission_blockers(manifest, plans[name])
        for text in ("gpu_seconds", "money_minor_units", "metadata", "prompt_token_lengths", "G1", "G3", "no owner authorization",
                     "retries"):
            assert any(text in b for b in old), text
    hybrid = A.admission_status(manifest, plans["hybrid"], supplement)["open_by_stage"]
    # no stage waits for its own result, and smoke waits for no calibration or qualification
    for item in ("results of smoke and calibration", "RP11 calibration of the hybrid candidate", "owner review after calibration"):
        assert item in hybrid["TV-4 qualification"] and item not in hybrid["TV-1 smoke"] + hybrid["calibration"], item
    assert "token stream of the supplement" in hybrid["calibration"] and \
        "token stream of the supplement" not in hybrid["TV-1 smoke"]
    assert "independent qualification on natural outputs" not in hybrid["TV-4 qualification"]


# -- LC: the supplement ----------------------------------------------------------------------------------------------------------------


def test_the_supplement_is_separate_bound_and_frozen(manifest, supplement, tmp_path):
    assert supplement.supplement_sha256 == SUPPLEMENT and manifest.manifest_sha256.startswith("0744c30c")
    assert supplement.fixture_sha256 == manifest.manifest_sha256 and supplement.hybrid_policy_sha256 == R.HYBRID.sha256
    data = supplement.model_dump(mode="json")
    for change in ({"assigned_caps": [8192, 16384, 32767]}, {"starting_context_tokens": 4000}, {"repetitions": 2},
                   {"material": {**data["material"], "offset": 42}}):
        with pytest.raises(ValidationError, match="does not match its digest"):
            S.LongDecodeSupplement.model_validate({**data, **change})
    for change in ({"unresolved": {**data["unresolved"], "token_ids": "verified"}}, {"outcomes": "present"},
                   {"partition": "qualification"}, {"status": "approved"}, {"comparisons": ["A-B", "A-C"]},
                   {"token_ids": [1, 2]}, {"scientific_eligibility": "pilot"}):
        with pytest.raises(ValidationError):
            S.LongDecodeSupplement.model_validate({**data, **change})
    for change, why in (({"fixture_sha256": "0" * 64}, "fixture: bound to"), ({"hybrid_policy_sha256": "0" * 64}, "hybrid"),
                        ({"numerical_policy_sha256": "0" * 64}, "numerical"), ({"assigned_caps": [8192, 16384]}, "regimes"),
                        ({"checkpoint_policy_sha256": "0" * 64}, "checkpoint"),
                        ({"starting_context_tokens": 4097}, "exceeds the candidate context")):
        other = {**data, **change}                     # a consistent digest does not make another design the approved one
        s = S.LongDecodeSupplement.model_validate({**other, "supplement_sha256": S.supplement_digest(other)})
        with pytest.raises(SchemaError, match=why):
            S.check_supplement(s, manifest)


def test_the_material_is_new_calibration_text(manifest, supplement):
    texts = [supplement.material.expand(), supplement.changed_suffix_material.expand()]
    lines = {x for t in texts for x in t.splitlines()}
    for p in manifest.prompts:
        assert not lines & set(p.raw_text.splitlines()), p.id
    assert not any(p.id == supplement.sequence_id for p in manifest.prompts)
    assert all(p.partition == "qualification" for p in manifest.prompts if p.cap >= 8192)       # nothing was moved


def test_the_hybrid_policy_is_exercised_without_being_widened(plans, supplement):
    assert not R.HYBRID.applies(32768, natural=False)
    assert all(supplement.sequence_id not in c.case_id for p in plans.values() for c in p.cases)


def test_processed_lengths_and_workload_follow_from_the_specification(supplement):
    w, p = S.supplement_workload(supplement), 4096
    distinct, separate, top = {}, 0, R.ReferenceWork(0, 0)
    for cap in (8192, 16384, 32768):
        r = w["regimes"][str(cap)]
        n = r["processed_positions"]
        assert (r["assigned_positions"], n, r["largest_context"]) == (cap, cap - 1, p + cap - 1) and p + cap <= 36864
        # oracle: the rule written out again; only the four seeded indices are taken from the selection
        blocks = [b for b in range(32, n, 32)]
        assert r["sentinel_boundaries"] == [blocks[0], blocks[(len(blocks) - 1) // 2], blocks[-1]] == [32, cap // 2, cap - 32]
        want = {0, 1, 2, 3, 7, 15, 31, n - 1} | {i for b in r["sentinel_boundaries"] for i in (b - 1, b)}
        g = 63
        while g < n:
            want.add(g)
            g = 2 * g + 1
        sel = S.regime_selection(supplement, cap)
        rand = {c["index"] for c in sel["selected"] if c["reasons"] == ["random"]}
        assert len(rand) == 4 and {c["index"] for c in sel["selected"]} == want | rand
        assert {"early", "geometric", "random", "last_processed", "block_transition"} == {
            x for c in sel["selected"] for x in c["reasons"]}
        separate += len(want | rand)
        distinct |= {i: p + i + 1 for i in want | rand}
        top = top + R.HYBRID.bound(p, cap, unplaced=2)[0] + R.ReferenceWork(2, 2 * (p + cap - 1))
    whole = sum(p + c - 1 for c in (8192, 16384, 32768))
    assert w["regular"]["parts"]["isolated_prefixes"] == {"forwards": len(distinct), "tokens": sum(distinct.values())}
    assert w["regular"]["isolated_before_sharing_between_regimes"]["forwards"] == separate > len(distinct)
    assert w["regular"]["total"] == {"forwards": len(distinct) + 6, "tokens": sum(distinct.values()) + 2 * whole}
    assert w["conservative"]["total"] == top._asdict()
    assert w["regular"]["total"] == {"forwards": 43, "tokens": 611021}
    assert (w["sampled_tokens"], w["controlled_incremental_tokens"], w["controlled_prefix_tokens"]) == (0, 32767, 4096)
    assert w["stored_payload_bytes"] == 32767 * 32 * 4096 * 2 and {"retries", "gpu_seconds", "token_ids"} <= set(w["unknown"])


def test_repetitions_and_warmups_of_the_supplement_multiply(supplement):
    data = supplement.model_dump(mode="json")
    more = {**data, "warmups": 1, "repetitions": 2, "reference_repetitions": 2}
    s = S.LongDecodeSupplement.model_validate({**more, "supplement_sha256": S.supplement_digest(more)})
    a, b = S.supplement_workload(supplement), S.supplement_workload(s)
    for k in ("controlled_incremental_tokens", "controlled_prefix_tokens", "stored_payload_bytes"):
        assert b[k] == 3 * a[k]
    for k in ("regular", "conservative"):
        assert b[k]["total"] == {u: 2 * v for u, v in a[k]["total"].items()}


def test_the_token_stream_is_never_forced_past_an_end_of_sequence(supplement):
    need = 4096 + 32768
    good = [1, *([7] * (need - 1))]
    assert S.stream_problems(supplement, good, **SPECIAL) == []
    assert "are needed" in S.stream_problems(supplement, good[:-1], **SPECIAL)[0]
    assert "BOS" in S.stream_problems(supplement, [7, *good[1:]], **SPECIAL)[0]
    assert "special ids inside" in S.stream_problems(supplement, [*good[:500], 2, *good[501:]], **SPECIAL)[0]
    assert S.stream_problems(supplement, [1, True, *good[2:]], **SPECIAL) and \
        S.stream_problems(supplement, [], **SPECIAL)
    f = S.regime_facts(supplement, good, 8192)
    assert (len(f.prompt_ids), len(f.emitted_ids), f.processed_generated, len(f.logical_ids)) == (4096, 8192, 8191, 12287)
    other = [1, *([9] * (need - 1))]
    changed, last = S.changed_suffix(supplement, good, other, 8192, **SPECIAL)
    assert last == 4095 and len(changed.logical_ids) == 12287
    assert [i for i, (a, b) in enumerate(zip(f.logical_ids, changed.logical_ids)) if a != b] == list(range(4096 + 4096, 12287))
    for bad, why in ((good, "suffix unchanged"), (other[:8000], "changed-suffix stream: 8000 ids, 12288 are needed")):
        with pytest.raises(SchemaError, match=why):
            S.changed_suffix(supplement, good, bad, 8192, **SPECIAL)
    with pytest.raises(SchemaError, match="no regime"):
        S.regime_facts(supplement, good, 4096)


def test_shorter_evidence_never_covers_a_longer_case(plans, supplement):
    todo = lambda *done: S.unsupported_cases(supplement, plans["hybrid"], done)                       # noqa: E731
    cap = {c.case_id: c.sampled_tokens for c in plans["hybrid"].cases}
    everything = todo()
    assert sorted(cap[k] for k in everything) == [8192] * 4 + [16384, 32768]
    for done in itertools.chain.from_iterable(itertools.combinations(S.REGIMES, k) for k in range(4)):
        assert {cap[k] for k in todo(*done)} == set(S.REGIMES) - set(done)
    assert S.unsupported_cases(supplement, plans["isolated"], ()) == {}
    with pytest.raises(SchemaError, match="no regimes"):
        todo(4096)


def test_the_miniature_supplement_exercises_every_comparison(nested):
    dtype, r = nested
    assert r["mechanics"] == "pass" and r["problems"] == []
    assert [v["processed_positions"] for v in r["regimes"].values()] == [31, 63, 127]
    assert set(r["pairs"]) == {"A-B", "A-C", "B-C"} and all(len(v["sentinels"]) == 3 for v in r["regimes"].values())
    for x in r["pairs"].values():
        assert x["activation_comparisons"] and x["distribution_comparisons"] and not x["zones"]["fail"]
    same = r["changed_suffix_equal_length"]
    assert same["bitwise_identical_activations"] == same["activation_comparisons"] > 0
    assert r["realized_reference_work"] == r["planned"]["regular"]
    for v in r["regimes"].values():
        rec = R.HybridCoverage.model_validate_json(json.dumps(v["coverage"]))
        assert rec.status == ("complete" if dtype == "float32" else rec.status) in ("complete", "investigate")
        assert rec.qualifies is False


def test_the_report_maps_every_requirement_to_existing_tests(table, supplement):
    text = (REPO_ROOT / "docs/TV_I1_3_COVERAGE_AND_RESOURCE_REPORT.md").read_text(encoding="utf-8")
    rows = dict(re.findall(r"^\| (R8|LC\d|RC\d) \| (.+) \|$", text, re.M))
    assert set(rows) == {"R8", *(f"LC{i}" for i in range(1, 9)), *(f"RC{i}" for i in range(1, 8))}
    sources = "".join(p.read_text(encoding="utf-8") for p in (REPO_ROOT / "tests/unit").glob("test_tv_*.py"))
    for k, v in rows.items():
        named = re.findall(r"`(test_\w+)`", v)
        assert named and not [n for n in named if f"def {n}(" not in sources], k
    assert supplement.supplement_sha256 in text and "@@" not in text
    names = ("isolated baseline", "hybrid candidate", "RP11 calibration (proposal)", "long-decode supplement (proposal)",
             "isolated with both calibrations", "hybrid with both calibrations", "optional cases, in addition")
    for label, key in (("Reference tokens, regular", "reference_tokens"), ("Reference tokens, ceiling", "reference_tokens_ceiling"),
                       ("Reference forwards, regular", "reference_forwards"), ("Isolated tokens, regular", "isolated_tokens"),
                       ("Reference forwards, ceiling", "reference_forwards_ceiling"),
                       ("Complete causal tokens", "complete_tokens"), ("Dense capture, bytes", "dense_capture_bytes"),
                       ("Stored payload bound, bytes", "stored_payload_bound_bytes"),
                       ("Processed generated positions", "processed_generated_positions")):
        assert f"| {label} | " + " | ".join(f"{table['rows'][n][key]:,}" for n in names) + " |" in text, label
