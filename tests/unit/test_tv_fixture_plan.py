"""TV-I1 fixture, plan, coverage and resource reconciliation (no model is executed here)."""

from __future__ import annotations

import copy
import re

import pytest
import yaml

from selfcorr.config.registry import Registry
from selfcorr.contracts.execution_plan import LIMIT_DIMENSIONS
from selfcorr.contracts.operation_readiness import OPERATION_GATES
from selfcorr.errors import ConfigError, SafetyGateError, SchemaError
from selfcorr.testing.tv_fixtures import mini_manifest
from selfcorr.validation.technical import fixture as F
from selfcorr.validation.technical import plan as P
from selfcorr.validation.technical.numerics import LIMITS, Limit
from tests.unit.test_repo_hygiene import REPO_ROOT

PATH = REPO_ROOT / "configs" / "validation" / F.MANIFEST_NAME


@pytest.fixture(scope="module")
def manifest():
    return F.load_manifest()


@pytest.fixture(scope="module")
def plan(manifest):
    return P.build_plan(manifest)


def _write(tmp_path, change):
    data = yaml.safe_load(PATH.read_text(encoding="utf-8"))
    change(data)
    p = tmp_path / "m.yaml"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return p


# -- fixture --------------------------------------------------------------------------------------------------------------


def test_the_suite_has_32_prompts_and_99456_capped_emissions(manifest):
    assert len(manifest.prompts) == 32
    assert 32 * 4 + 128 * 8 + 512 * 8 + 2048 * 6 + 8192 * 4 + 16384 + 32768 == manifest.capped_emissions == 99_456
    cal, qual = manifest.partition("calibration"), manifest.partition("qualification")
    assert (len(cal), len(qual)) == (8, 24) and {p.category for p in cal} == set(F.CATEGORIES)
    assert not {p.raw_sha256 for p in cal} & {p.raw_sha256 for p in qual}
    assert max(p.cap for p in cal) < 8192 and max(p.target_prompt_tokens or 0 for p in cal) < 3968


def test_long_inputs_are_deterministic_and_the_text_is_raw(manifest):
    p = manifest.prompt("tv1-lng-1")
    lines = p.raw_text.splitlines()
    assert lines[1] == "Entry 1: deposit 49 units." and lines[2] == "Entry 2: deposit 86 units."       # 37i+11 mod 90 +1
    assert len([x for x in lines if x.startswith("Entry")]) == 100
    for q in manifest.prompts:                         # no template, control token or correction cue in the raw text
        assert not re.search(r"boxed|step by step|<think>|<｜|\b(wait|double-check|reconsider|re-check)\b", q.raw_text, re.I)


def test_seeds_follow_the_existing_policy_and_differ_per_prompt(manifest):
    seeds = {p.id: manifest.seed(p.id) for p in manifest.prompts}
    assert len(set(seeds.values())) == 32
    assert seeds["tv1-ari-1"] == manifest.seed_policy.seed_for(
        protocol_id="tv_technical_fixture/1", assignment_id="tv1-ari-1", attempt_number=2)     # repetitions never reseed


@pytest.mark.parametrize("change", [
    lambda d: d["prompts"][0].update(text="A different question?"),
    lambda d: d["prompts"][0].update(cap=128),
    lambda d: d["prompts"][28]["construction"].update(count=101),
    lambda d: d["prompts"].reverse(),
    lambda d: d.update(checkpoint_seed=1)])
def test_a_changed_manifest_is_refused(tmp_path, change):
    with pytest.raises(ConfigError, match="frozen digest"):
        F.load_manifest(_write(tmp_path, change))


@pytest.mark.parametrize("change, why", [
    (lambda d: d["prompts"].append(copy.deepcopy(d["prompts"][0])), "listed twice"),
    (lambda d: d["prompts"].append({**d["prompts"][0], "id": "tv1-ari-9", "partition": "qualification"}), "text is listed"),
    (lambda d: d["unverified"].update(prompt_token_lengths=[17]), "unverified"),
    (lambda d: d["prompts"][0].update(prompt_token_ids=[1, 2, 3]), "prompt_token_ids")])
def test_partition_overlap_and_invented_ids_are_refused(tmp_path, change, why):
    with pytest.raises(ConfigError, match=why):
        F.load_manifest(_write(tmp_path, change))


def test_a_valid_miniature_is_not_the_approved_suite():
    with pytest.raises(SchemaError, match="approved design"):
        F.check_approved_design(mini_manifest())


def test_qualification_results_stay_sealed_until_calibration_closes_under_frozen_criteria():
    m = mini_manifest()
    box = F.PartitionedOutcomes(m, LIMITS.sha256)
    box.record("mini-num-1", {"worst": 0.4})           # a qualification result
    box.record("mini-ari-1", 1)
    assert box.calibration() == {"mini-ari-1": 1}
    with pytest.raises(SafetyGateError, match="sealed"):
        box.qualification(LIMITS.sha256)
    with pytest.raises(SafetyGateError, match="incomplete"):
        box.close_calibration()
    box.record("mini-alg-1", 2)
    box.close_calibration()
    relaxed = LIMITS.model_copy(update={"relative_l2": Limit(green=0.5, fail=0.6)})
    with pytest.raises(SafetyGateError, match="criteria changed"):
        box.qualification(relaxed.sha256)
    assert box.qualification(LIMITS.sha256) == {"mini-num-1": {"worst": 0.4}}
    with pytest.raises(SchemaError, match="never replaced"):
        box.record("mini-num-1", {"worst": 0.0})
    with pytest.raises(SchemaError, match="not part"):
        box.record("other", 1)


# -- plan -----------------------------------------------------------------------------------------------------------------------


def test_the_plan_is_deterministic_and_bound_to_fixture_and_criteria(manifest, plan):
    assert P.build_plan(manifest) == plan
    P.check_plan(plan, manifest)
    with pytest.raises(SchemaError, match="another fixture"):
        P.check_plan(plan, mini_manifest())
    with pytest.raises(SchemaError, match="other numerical criteria"):
        P.check_plan(plan, manifest, LIMITS.model_copy(update={"raw_tv": Limit(green=0.1, fail=0.2)}))


def _altered(plan, cases):
    return P.TechnicalPlan(fixture_sha256=plan.fixture_sha256, limits_sha256=plan.limits_sha256, cases=cases,
                           plan_sha256=P._digest(plan.fixture_sha256, plan.limits_sha256, cases))


def test_undercounted_or_shortened_plans_are_refused(manifest, plan):
    k = next(i for i, c in enumerate(plan.cases) if c.case_id == "natural-tv1-lng-4")
    fewer = [c.model_copy(update={"sampled_tokens": 512}) if i == k else c for i, c in enumerate(plan.cases)]
    with pytest.raises(SchemaError, match="natural-tv1-lng-4"):
        P.check_plan(_altered(plan, fewer), manifest)
    with pytest.raises(SchemaError, match="recovery-low_disk"):
        P.check_plan(_altered(plan, [c for c in plan.cases if c.case_id != "recovery-low_disk"]), manifest)
    with pytest.raises(ValueError, match="does not match its digest"):
        P.TechnicalPlan(**{**plan.model_dump(), "cases": fewer})


def test_natural_suite_counts_and_matrix_sizes(plan):
    natural = plan.group("natural")
    assert len(natural) == 32 and sum(c.sampled_tokens for c in natural) == 99_456
    assert sum(c.stored_positions for c in natural) == 99_456 - 32       # the last emitted token is never processed
    cells = {x for c in plan.cases for x in c.covers if x.startswith("batch:")}
    assert len(cells) == 28 and "batch:36864x2" in cells and "batch:8192x16" not in cells
    assert (len(P.PADDING_CASES), len(P.REMOVAL_CASES), len(P.EDGE_CASES), len(P.RETRIEVAL), len(P.RECOVERY)) == \
        (8, 12, 16, 6, 14)
    assert P.REMOVAL_CASES["repeated_to_one"] == tuple(sorted(P.REMOVAL_CASES["repeated_to_one"]))
    assert len({c.settings["size"] + c.case_id for c in plan.group("hidden_states")}) == 10


def test_phases_partitions_and_dependencies(plan):
    by = {c.case_id: c for c in plan.cases}

    def closure(cid):
        out, todo = set(), [cid]
        while todo:
            for d in by[todo.pop()].depends_on:
                if d not in out:
                    out.add(d)
                    todo.append(d)
        return out

    for c in plan.cases:
        if c.partition == "qualification":             # only after calibration and the owner's review
            assert c.phase == "TV-4" and "owner-review-after-calibration" in closure(c.case_id)
        else:
            assert not any(by[d].partition == "qualification" for d in closure(c.case_id))
        if c.phase == "TV-1":
            assert c.partition != "qualification"
        assert c.operation is None or OPERATION_GATES[c.operation].scientific
        if c.sampled_tokens or c.fed_decode_tokens or c.reference_tokens or c.stored_positions:
            assert c.operation, c.case_id
    core = [c for c in plan.group("batch") if c.partition == "calibration" and c.requirement == "required"]
    assert len(core) == 24 and all((c.warmups, c.repetitions) == (1, 3) for c in core)       # matched A/B of 12 cells
    assert {c.requirement for c in plan.cases if c.group == "hardware"} == {"scoped_separately"}


# -- coverage and resources --------------------------------------------------------------------------------------------------


def test_every_approved_item_is_planned_and_a_removed_case_shows_as_missing(plan):
    items = P.coverage(plan)
    assert not [c.item for c in items if c.status == "missing"] and all(c.real_result == "not_run" for c in items)
    less = _altered(plan, [c for c in plan.cases if "retrieval:window" not in c.covers])
    assert [c.item for c in P.coverage(less) if c.status == "missing"] == ["retrieval:window"]


def test_offline_evidence_names_existing_tests():
    for ref in P.OFFLINE_EVIDENCE.values():
        path, _, name = ref.partition("::")
        text = (REPO_ROOT / path).read_text(encoding="utf-8")
        assert not name or re.search(rf"^def {name}\(", text, re.M), ref


def test_payload_arithmetic_and_subject_dimensions():
    arch = Registry.load().model("deepseek_r1_distill_llama_8b")
    a, d = arch.architecture, P.DIMS
    assert (a.num_hidden_layers, a.hidden_size, a.num_key_value_heads, a.vocab_size, arch.parameters) == \
        (d.layers, d.hidden_size, d.kv_heads, d.vocab_size, d.parameters)
    assert d.head_dim == a.hidden_size // a.num_attention_heads
    assert 4096 * 2 == P.ROW_BYTES == 8192 and 32 * 8192 == P.POSITION_BYTES == 262_144


def test_reconciliation_counts_everything_and_never_guesses(manifest, plan):
    est = P.reconcile(plan)
    assert tuple(est) == LIMIT_DIMENSIONS
    by_hand = sum((c.warmups + c.repetitions) * (c.sampled_tokens + c.fed_decode_tokens) for c in plan.cases
                  if c.requirement in ("required", "target"))
    assert est["generated_tokens"].known_total == by_hand > 99_456 and est["generated_tokens"].fits
    assert est["gpu_seconds"].fits is None and est["money_minor_units"].fits is None and est["storage_bytes"].unknown
    assert est["external_calls"].known_total == 0 and est["external_calls"].fits
    tight = P.reconcile(plan, ceilings={"generated_tokens": 50_000})["generated_tokens"]
    assert tight.fits is False and tight.known_total == by_hand          # reported, never shortened
    blockers = " ".join(P.admission_blockers(manifest, plan))
    for word in ("prompt_token_lengths", "model_file_sha256", "gpu_seconds", "money_minor_units", "owner authorization",
                 "4096 new tokens"):
        assert word in blockers


def test_codec_cases_are_charged_their_worst_case(plan):
    by = {c.settings.get("x", c.case_id): c for c in plan.group("storage")}
    raw = by["codec-none"].encoded_bytes
    assert raw == 2047 * 262_144
    assert all(by[f"codec-{k}"].encoded_bytes > raw for k in ("zlib-6", "lzma-6", "shuffle-zlib-6"))


@pytest.mark.parametrize("share, zone", [(0.79, "target"), (0.80, "investigate"), (0.90, "investigate"),
                                         (0.91, "restricted")])
def test_occupancy_zones(share, zone):
    assert P.occupancy_zone(int(share * 1000), 1000) == zone
    assert P.occupancy_zone(10, 1000, out_of_memory=True) == "fail" and P.occupancy_zone(None, 1000) == "not_measured"


def test_asynchronous_transfer_is_undecided_without_matched_measurements():
    full = dict(seconds_per_token_inference=0.010, seconds_per_token_with_capture=0.014, removable_fraction=0.5,
                near_term_tokens=1_000_000, implementation_seconds=900.0, testing_seconds=300.0, qualification_seconds=200.0,
                maintenance_and_delay_seconds=100.0)
    for k in full:
        got = P.async_transfer_decision(**{**full, k: None})
        assert got == {"decision": "undecided", "missing": [k]}
    assert P.async_transfer_decision(**full)["net_seconds_saved"] == pytest.approx(500.0)
    assert P.async_transfer_decision(**{**full, "testing_seconds": 801.0})["decision"] == "not_worthwhile"
