"""TV-1-P2 without a model: the envelope of the smoke, the approved figures, bounds of metadata, prices and loading."""

from __future__ import annotations

import math
import os

import pytest

from selfcorr.errors import SchemaError
from selfcorr.validation.technical import metadata as M
from selfcorr.validation.technical import plan as P
from selfcorr.validation.technical import resources as R
from selfcorr.validation.technical import sizing as Z
from selfcorr.validation.technical.campaign import approved_campaign
from selfcorr.validation.technical.fixture import load_manifest
from selfcorr.validation.technical.inspection import inspect_smoke, smoke_cases, smoke_documents, smoke_references, summary
from selfcorr.validation.technical.monitor import ExecutionStopped, Readings
from selfcorr.validation.technical.reference import HYBRID
from selfcorr.validation.technical.supplement import load_supplement

GIB = 1 << 30


@pytest.fixture(scope="module")
def world():
    m = load_manifest()
    plan, s = P.build_plan(m, reference_policy=HYBRID), load_supplement(m)
    configuration, calibration = approved_campaign(m, plan, s)
    return m, plan, s, configuration, calibration, R.approved_resources(m, plan, configuration)


# -- correction 1: the conservative reference workload ------------------------------------------------------------------------------


def test_the_smoke_shows_planned_and_conservative_reference_work_apart(world):
    m, plan, s = world[:3]
    refs = {k: tuple(v) for k, v in smoke_references(plan).items()}
    assert refs == {"regular": (56, 9430), "conservative": (128, 21276), "conservative_with_one_retry": (256, 42552)}
    forwards = tokens = 0                              # again by hand: every prefix of four prompts with 31 processed tokens
    for c in smoke_cases(plan):
        if c.group == "natural":
            for i in range(c.sampled_tokens - 1):
                forwards, tokens = forwards + 1, tokens + c.natural_prompt_tokens + i + 1
    hidden = [c for c in smoke_cases(plan) if c.group == "hidden_states"]
    assert (forwards, tokens) == (124, 20553)
    assert (forwards + len(hidden), tokens + sum(c.reference_tokens for c in hidden)) == refs["conservative"]
    view = inspect_smoke(m, plan, s)
    assert view["work"]["reference_forwards"] == 56 and view["reference_workload"]["conservative"] == {"forwards": 128, "tokens": 21276}
    assert "128 forwards over 21276 tokens" in summary(view)


def test_the_envelope_by_phase_adds_up_to_that_of_the_plan(world):
    plan = world[1]
    whole = P.reference_envelope(plan)
    parts = [P.reference_envelope(plan, phase=p) for p in sorted({c.phase for c in plan.cases})]
    assert {k: tuple(map(sum, zip(*(p[k] for p in parts if k in p)))) for k in whole} == {k: tuple(v) for k, v in whole.items()}


# -- the approved policy ---------------------------------------------------------------------------------------------------------------


def test_the_policy_holds_the_approved_figures_beside_an_unchanged_campaign(world):
    configuration, policy = world[3], world[5]
    assert configuration.sha256 == policy.predecessor_sha256 == "3419692fee9a9e39cc3751753d7fe51309738397442c95890194892aa1076085"
    assert "provisional" in configuration.metadata_status and policy.metadata_status == "enforced limit inside the storage limit"
    p, x = policy.phase, policy.profile
    assert (policy.metadata_primary_bytes, policy.metadata_retry_bytes) == (9_663_676_416, 1_073_741_824)
    assert (p.primary.metadata_bytes, p.retry_reserve.metadata_bytes) == (966_367_641, 107_374_183)
    assert p.primary.metadata_bytes + p.retry_reserve.metadata_bytes == GIB
    a, b = p.primary.amounts, p.retry_reserve.amounts
    assert (a.questions, a.generation_attempts, a.generated_tokens, a.gpu_seconds, a.money_minor_units, a.storage_bytes, a.external_calls) == (
        4, 22, 580, 2700, 700, 6 * GIB, 0)
    assert (b.questions, b.generation_attempts, b.generated_tokens, b.gpu_seconds, b.money_minor_units, b.storage_bytes, b.external_calls) == (
        0, 22, 580, 900, 300, 2 * GIB, 0)
    assert tuple(p.primary.references) == tuple(p.retry_reserve.references) == (128, 21_276)
    y = x.limits
    assert (y.session_seconds, y.base_seconds, y.decode_steps_per_second_floor, y.context_tokens_per_second_floor, y.money_minor_units_per_hour,
            y.metadata_bytes_per_sequence, y.validator_host_bytes, y.reference_host_bytes, y.temporary_disk_bytes) == (
        300, 10, 4, 128, 800, 524_288, 268_435_456, 536_870_912, GIB)
    assert (y.host_memory_bytes, y.device_memory_bytes, x.host_free_before_loading_bytes, x.device_free_before_loading_bytes,
            x.workspace_free_before_execution_bytes, x.preferred_host_memory_bytes) == tuple(n * GIB for n in (32, 32, 48, 64, 16, 64))
    assert (x.poll_seconds, x.shutdown_margin_seconds, p.protected_seconds, len(p.case_ids)) == (5, 120, 300, 33)
    assert policy.infrastructure.money_minor_units == 1_000 and policy.version == "tv-campaign-resources/2"          # TV-1-P5, FO3


def test_a_policy_that_leaves_its_campaign_is_refused(world):
    configuration, policy = world[3], world[5]
    assert policy.nesting_problems(configuration) == []

    def changed(**over):
        return policy.model_copy(update=over).nesting_problems(configuration)

    def phase(**amounts):
        pool = policy.phase.primary
        return policy.phase.model_copy(update={"primary": pool.model_copy(update={"amounts": pool.amounts.model_copy(update=amounts)})})

    assert changed(predecessor_sha256="0" * 64) == ["the policy belongs to another campaign configuration"]
    assert changed(metadata_primary_bytes=policy.metadata_primary_bytes + 1) == ["the metadata pools are more than the campaign set aside for metadata"]
    assert "primary gpu_seconds" in changed(phase=phase(gpu_seconds=64_801))[0]
    assert "primary external_calls" in changed(phase=phase(external_calls=1))[0]
    with pytest.raises(ValueError, match="inside the storage"):
        R.Pool(amounts=policy.phase.primary.amounts.model_copy(update={"storage_bytes": 10}), reference_forwards=1, reference_tokens=1, metadata_bytes=11)
    with pytest.raises(ValueError, match="the reserve holds none"):
        R.PhaseAllocation.model_validate({**policy.phase.model_dump(mode="json"), "retry_reserve": policy.phase.primary.model_dump(mode="json")})


def test_a_changed_dependency_makes_the_approval_stale(world):
    m, plan, policy = world[0], world[1], world[5]
    good = dict(fixture_sha256=m.manifest_sha256, plan=plan, storage_sha256=policy.scope.storage_config_sha256, phase="TV-1")
    for d in smoke_documents(m, plan).values():
        assert policy.scope_problems(d, **good) == []
        for change, name in (({"model_revision": "x"}, "model revision"), ({"numerical_policy_sha256": "0" * 64}, "numerical policy"),
                             ({"case_ids": (*d.case_ids, "natural-tv1-lng-1")}, "natural-tv1-lng-1: not a case"),
                             ({"environment": d.environment.model_copy(update={"attention_backend": "flash_attention_2"})}, "attention"),
                             ({"workload": d.workload.model_copy(update={"batch_rows": 2})}, "batch rows")):
            assert name in "; ".join(policy.scope_problems(d.model_copy(update=change), **good)), name
        assert policy.scope_problems(d, **{**good, "phase": "TV-2"}) == ["another phase than the approved one"]
        assert policy.scope_problems(d, **{**good, "storage_sha256": "0" * 64}) == ["another storage configuration than the approved one"]


# -- time and price ------------------------------------------------------------------------------------------------------------------------


def test_the_times_of_the_smoke_from_the_rate_floors(world):
    plan, policy = world[1], world[5]
    t = Z.time_scenarios(Z.smoke_operations(plan, policy.profile.limits), policy)
    assert {k: tuple(v.values()) for k, v in t["groups"].items()} == {
        "natural": (4, 79, 79), "cache_free": (4, 109, 202), "control": (18, 327, 327), "hidden_states": (4, 48, 48)}
    assert (t["operations"], t["regular_seconds"], t["conservative_seconds"], t["largest_reference_operation_seconds"]) == (30, 563, 656, 61)
    assert (t["session_seconds"], t["combined_seconds"], t["left_seconds"], t["left_after_protection_seconds"]) == (900, 1556, 1144, 844)
    assert (t["publication_seconds"], t["planned_seconds"], t["preparation_margin_seconds"], t["latest_stop_seconds"]) == (120, 1976, 724, 2400)
    assert t["money_minor_units"] == {"regular": 141, "conservative": 161, "sessions": 201, "protected": 67}
    # one operation by hand: 169 prompt tokens and 32 steps
    assert policy.profile.limits.seconds(steps=32, tokens=169) == 10 + 8 + 2


QUOTE = dict(simulated=True, provider="p", currency="USD", hourly_minor_units=800, storage_minor_units_per_hour=0, billing_increment_seconds=1,
             minimum_seconds=0, startup_minor_units=0, transfer_minor_units=0, shutdown_minor_units=0, commitment_minor_units=0)


@pytest.mark.parametrize("change", [{}, {"billing_increment_seconds": 60}, {"billing_increment_seconds": 3600}, {"minimum_seconds": 600},
                                    {"startup_minor_units": 7, "shutdown_minor_units": 5, "minimum_seconds": 90, "billing_increment_seconds": 60},
                                    {"hourly_minor_units": 333, "storage_minor_units_per_hour": 17}])
def test_a_bill_never_exceeds_the_linear_price_and_the_surcharge(change):
    q = R.PriceQuote(**{**QUOTE, **change})
    for s in [*range(0, 7300, 7), 59, 60, 61, 3599, 3600, 3601]:
        assert q.cost(s) <= math.ceil(s * q.rate / 3600) + q.surcharge
        billed = max(math.ceil(s / q.billing_increment_seconds) * q.billing_increment_seconds, q.minimum_seconds)
        assert q.cost(s) == q.fixed + math.ceil(billed * q.rate / 3600)


def test_unknown_foreign_dear_or_simulated_prices_are_refused(world):
    policy = world[5]
    x, p = policy.profile.limits, policy.phase

    def ask(synthetic=True, currency="USD", **over):
        return R.quote_problems(R.PriceQuote(**{**QUOTE, **over}), x, p, synthetic=synthetic, currency=currency)

    assert ask() == [] and R.quote_problems(None, x, p, synthetic=True, currency="USD") == ["no price quotation"]
    for k in ("hourly_minor_units", "minimum_seconds", "transfer_minor_units", "shutdown_minor_units"):
        assert ask(**{k: None}) == [f"unknown charge: {k}"]
        with pytest.raises(SchemaError, match="unknown charges"):
            R.PriceQuote(**{**QUOTE, k: None}).cost(1)
    assert ask(synthetic=False) == ["a simulated quotation is no price"] and ask(currency="EUR") == ["quoted in USD, limited in EUR"]
    assert ask(hourly_minor_units=801) and ask(hourly_minor_units=790, storage_minor_units_per_hour=11) and not ask(hourly_minor_units=790, storage_minor_units_per_hour=10)
    assert "exceed the primary budget" in ask(billing_increment_seconds=3600)[0]


def test_nothing_is_loaded_without_free_memory_and_workspace(world):
    x = world[5].profile
    good = Readings(0, 0, 16 * GIB, 48 * GIB, 64 * GIB, True, 9999)
    assert R.loading_problems(x, good, device_memory_bytes=64 * GIB) == []
    for field in ("storage_free_bytes", "host_memory_free_bytes", "device_memory_free_bytes"):
        for value in (getattr(good, field) - 1, None, 0):
            assert len(R.loading_problems(x, good._replace(**{field: value}))) == 1
    assert "the device has" in R.loading_problems(x, good, device_memory_bytes=48 * GIB)[0]
    with pytest.raises(ValueError, match="at least what is free afterwards"):
        R.OperationProfile.model_validate({**x.model_dump(mode="json"), "device_free_before_loading_bytes": GIB})


# -- metadata ---------------------------------------------------------------------------------------------------------------------------------


def test_the_bound_covers_every_family_and_fits_the_approved_pools(world):
    m, plan, s, _, cal, policy = world
    r = Z.metadata_report(plan, s, cal, policy)
    assert [k.split()[0] for k in r["inventory"]] == [f"M{i}" for i in range(1, 13)] and all(all(v.values()) for v in r["inventory"].values())
    smoke = r["smoke"]
    assert smoke["metadata_bytes"] == sum(smoke["families"].values()) == sum(x["metadata_bytes"] for x in smoke["rows"])
    assert smoke["primary_fits"] and smoke["primary_needed_bytes"] <= 966_367_641 and not smoke["one_retry_of_everything_fits"]
    assert smoke["retries_that_fit"]["each_alone"] == 30 and smoke["retries_that_fit"]["of_the_largest_at_the_bound"] >= 1
    assert smoke["storage"]["primary_needed_bytes"] <= 6 * GIB and smoke["storage"]["retry_needed_bytes"] <= 2 * GIB
    a = smoke["allowance_per_sequence"]
    assert a["operations_that_fit"] + a["operations_that_need_more"] == 30 and a["operations_that_need_more"] > 0
    assert r["campaign"]["everything_fits"] is False and r["measured_real_bytes"] is None
    text = Z.metadata_text(r)
    assert "no promise that all planned work fits" in text and all(k in text for k in r["inventory"])


def test_the_bound_grows_with_rows_and_never_with_a_square(world):
    unit = Z._unit("c", "isolated_prefix", coordinate=9)
    one, ten = (M.reference_need([unit] * n, positions=n).total for n in (1000, 10_000))
    assert ten < 10.1 * one
    config = Z.STORAGE

    def need(rows):
        return M.generation_need([Z._unit("c", "generation")], [M.SequenceShape(10, rows + 1, rows, rows, 0)], layers=32, hidden=4096, dtype="bfloat16",
                                 element=2, config=config)

    s = M.store_sizes(config, dtype="bfloat16", layers=32, hidden=4096)
    assert need(2).families["M2 block and group journals"] == 64 * s.journal and need(3).total > need(2).total
    n = need(31)
    assert n.total == n.work + n.ending + n.recovery and min(n.work, n.ending, n.recovery) > 0


def test_sizes_are_those_of_the_canonical_bytes():
    assert M.size({"a": "é\U0001f600"}) == len('{"a":"é\U0001f600"}'.encode()) and M.size([9, 10]) == 6 and M.size("\x00") == 8
    assert M.TOKEN == M.size([999_999, 999_999]) - M.size([999_999])


def test_the_meter_admits_an_exact_fit_and_refuses_one_byte_more():
    m = M.MetadataMeter(10, "x")
    m("journal", 4)
    m("index", 6)
    assert (m.used, m.by, m.refused) == (10, {"journal": 4, "index": 6}, None)
    with pytest.raises(ExecutionStopped, match="1 bytes for record, 0 of 10 are left") as e:
        m("record", 1)
    assert e.value.failure == "resource_ceiling" and m.used == 10 and m.refused
    with pytest.raises(SchemaError):
        M.MetadataMeter(-1, "x")


def test_two_names_of_one_file_count_once_and_two_copies_twice(tmp_path):
    (tmp_path / "a.json").write_bytes(b"x" * 5000)
    os.link(tmp_path / "a.json", tmp_path / "b.json")
    (tmp_path / "c.json").write_bytes(b"x" * 5000)
    (tmp_path / "d.shard").write_bytes(b"y" * 7)
    (tmp_path / "e.safetensors").write_bytes(b"y" * 8)
    h = M.held([tmp_path, tmp_path / "a.json", tmp_path / "absent"])
    assert (h.metadata, h.payload, h.files, h.allocated) == (10_000, 15, 4, 2 * 8192 + 2 * 4096)


def test_a_session_record_stays_inside_what_is_kept_for_it():
    import json

    longest = json.dumps({"plan_id": "xplan_" + "0" * 24, "number": 1, "took_over": None, "reason": "\U0001f600" * R.REASON_CHARACTERS,
                          "accounting_only": False, "at": "2026-01-01T00:00:00+00:00"})
    assert len(longest) <= R.session_record_bytes()
