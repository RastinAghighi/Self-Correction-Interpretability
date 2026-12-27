"""TV-I2.1 foundations: pretrained execution plan, allocations and retries, incidents and sequence evidence."""

from __future__ import annotations

import hashlib
from datetime import timedelta

import pytest
from pydantic import ValidationError

from selfcorr.authorization import trust as T
from selfcorr.contracts.base import load_record
from selfcorr.contracts.purpose import ExecutionIdentity
from selfcorr.errors import SafetyGateError, SchemaError
from selfcorr.generation.engine import OFFLINE_WORKLOAD_LIMITS
from selfcorr.testing import m8_authorization as A
from selfcorr.testing import target_builders as tb
from selfcorr.testing import tv_reference_fixtures as RX
from selfcorr.testing.builders import provenance
from selfcorr.validation.technical import accounting, budget as B, execution as E, plan as P, records as I
from selfcorr.validation.technical import reference as R, supplement as S, work as W
from selfcorr.validation.technical.fixture import load_manifest

H = {k: hashlib.sha256(k.encode()).hexdigest() for k in ("plan", "arch", "gen", "cap", "num", "ref", "a", "b", "c")}
TECH = ExecutionIdentity(purpose="technical_validation", input_origin="natural_sampled")
FEED = ExecutionIdentity(purpose="technical_validation", input_origin="controlled_incremental_feed")
SYN = ExecutionIdentity(purpose="synthetic_test", input_origin="synthetic_fixture")


def xplan(**over):
    return E.PretrainedExecutionPlan(**{**dict(
        execution=TECH, operation="bounded_pretrained_validation", technical_plan_sha256=H["plan"], case_ids=("a", "b"),
        model_id="m", model_revision="a" * 40, tokenizer_revision="b" * 40, architecture_sha256=H["arch"],
        generation_config_sha256=H["gen"], capture_config_sha256=H["cap"], numerical_policy_sha256=H["num"],
        reference_policy_sha256=H["ref"], workload=E.Workload(natural_prompt_tokens=100, generated_positions=200)),
        **over})


TOKENS = E.SpecialTokens(bos_id=1, eos_ids=(2,), all_special_ids=(1, 2, 3))
COMPLETE = dict(model_files_sha256=H["a"], tokenizer_files_sha256=H["b"], special_tokens=TOKENS,
                prompt_template_sha256=H["c"], implementation_commit="d" * 40, software_sha256=H["a"], device="H200",
                device_memory_bytes=10, attention_backend="sdpa")


# -- execution plan (section 7) ------------------------------------------------------------------------------------------


def test_a_plan_lists_what_is_unresolved_and_never_becomes_executable():
    p = xplan()
    assert {f"environment.{k}" for k in COMPLETE} <= set(p.unresolved)
    full = xplan(environment=E.EnvironmentIdentity(**COMPLETE), resource_allocation_sha256=B.CAMPAIGN.sha256,
                 authorization_plan_id="xplan_" + "0" * 24,
                 workload=E.Workload(natural_prompt_tokens=100, generated_positions=200, allocated_context=300))
    assert full.unresolved == []
    assert E.execution_problems(full, None) == ["nothing was observed: the plan is a declaration"]
    seen = E.ObservedEnvironment(**COMPLETE, observed_by="test")
    assert E.execution_problems(full, seen) == []
    other = E.ObservedEnvironment(**{**COMPLETE, "model_files_sha256": H["c"], "device": None}, observed_by="test")
    assert len(E.execution_problems(full, other)) == 2
    with pytest.raises(SafetyGateError, match="no technical authorization can be verified"):
        E.require_executable(full, seen)                              # complete, matching, and still refused
    with pytest.raises(ValidationError):
        xplan(verified=True)


def test_every_dependency_changes_the_identity():
    base = xplan()
    variants = [xplan(execution=FEED, workload=E.Workload(natural_prompt_tokens=0, controlled_context_tokens=100,
                                                          generated_positions=200))]
    variants += [xplan(**{k: "e" * 64}) for k in ("technical_plan_sha256", "architecture_sha256", "generation_config_sha256",
                                                 "capture_config_sha256", "numerical_policy_sha256", "reference_policy_sha256")]
    variants += [xplan(model_revision="c" * 40), xplan(case_ids=("a",)),
                 *(xplan(environment=E.EnvironmentIdentity(**{k: v})) for k, v in COMPLETE.items())]
    assert len({v.sha256 for v in (base, *variants)}) == len(variants) + 1
    assert E.PretrainedExecutionPlan.model_validate_json(base.model_dump_json()).sha256 == base.sha256


def test_only_technical_purposes_and_matching_inputs_are_described():
    for identity in (ExecutionIdentity(purpose="scientific_collection", input_origin="natural_sampled"), SYN):
        with pytest.raises(ValidationError, match="technical validation only"):
            xplan(execution=identity)
    with pytest.raises(ValidationError, match="no controlled context"):
        xplan(workload=E.Workload(natural_prompt_tokens=1, controlled_context_tokens=1, generated_positions=1))
    with pytest.raises(ValidationError, match="starts from controlled context"):
        xplan(execution=FEED)
    with pytest.raises(ValidationError):
        xplan(operation="pilot_2k")


def test_the_envelope_is_bounded_and_does_not_widen_the_offline_limits():
    before = dict(OFFLINE_WORKLOAD_LIMITS)
    top = E.Workload(natural_prompt_tokens=4096, generated_positions=32768, allocated_context=36864)
    assert top.context == 36864 and top.offline_problems() == ["max_new_tokens: 32768 exceeds the offline limit 4096"]
    assert E.Workload(natural_prompt_tokens=10, generated_positions=20, allocated_context=64).offline_problems() == []
    for bad in (dict(natural_prompt_tokens=4097, generated_positions=1), dict(natural_prompt_tokens=1, generated_positions=32769),
                dict(natural_prompt_tokens=0, generated_positions=1),
                dict(natural_prompt_tokens=0, controlled_context_tokens=8192, generated_positions=32768),
                dict(natural_prompt_tokens=10, generated_positions=20, allocated_context=29),
                dict(natural_prompt_tokens=1, generated_positions=1, allocated_context=36865)):
        with pytest.raises(ValidationError):
            E.Workload(**bad)
    assert OFFLINE_WORKLOAD_LIMITS == before == {"max_batch_rows": 64, "max_new_tokens": 4096, "max_prompt_tokens": 4096}


def test_an_inventory_is_checked_against_the_files_that_exist(tmp_path):
    (tmp_path / "sub").mkdir()
    files = {"config.json": b"{}", "sub/weights.bin": b"synthetic bytes"}
    for k, v in files.items():
        (tmp_path / k).write_bytes(v)
    inv = E.FileInventory(files=[E.FileEntry(path=k, size_bytes=len(v), sha256=hashlib.sha256(v).hexdigest())
                                 for k, v in sorted(files.items())])
    assert E.inventory_problems(inv, tmp_path) == []
    (tmp_path / "sub/weights.bin").write_bytes(b"synthetic Bytes")
    (tmp_path / "extra").write_bytes(b"")
    (tmp_path / "config.json").unlink()
    assert E.inventory_problems(inv, tmp_path) == ["extra: not listed", "config.json: missing", "sub/weights.bin: content differs"]
    for path in ("../x", "C:/x", "a\\b"):
        with pytest.raises((ValidationError, SchemaError, ValueError)):
            E.FileInventory(files=[E.FileEntry(path=path, size_bytes=0, sha256="0" * 64)])


def test_special_tokens_name_one_bos():
    for bad in (dict(bos_id=9), dict(eos_ids=(4,)), dict(eos_ids=()), dict(all_special_ids=(3, 2, 1))):
        with pytest.raises(ValidationError):
            E.SpecialTokens(**{**TOKENS.model_dump(), **bad})


# -- allocations and accounting (section 8) --------------------------------------------------------------------------------


def test_the_approved_campaign_totals():
    t = B.CAMPAIGN.total
    assert (t.money_minor_units, t.gpu_seconds, t.generated_tokens, t.storage_bytes, t.external_calls) == (
        15_000, 20 * 3600, 1_000_000, 500 * 2**30, 0)
    assert t.unresolved == ["questions", "generation_attempts"]          # no figure was approved: not zero, not unlimited
    with pytest.raises(SafetyGateError, match="unresolved amounts are no limits"):
        t.limits("USD")
    ok = B.ZERO.model_copy(update={"generated_tokens": 5}).limits(None)
    assert ok.generated_tokens == 5 and ok.questions == 0 and ok.currency is None
    c = B.CAMPAIGN
    with pytest.raises(ValidationError, match="10%"):
        B.CampaignAllocation(primary=c.primary, retry_reserve=c.primary, currency="USD")
    with pytest.raises(ValidationError, match="names its currency"):
        B.CampaignAllocation(primary=c.primary, retry_reserve=c.retry_reserve)


def test_unresolved_is_neither_zero_nor_unlimited():
    need, free = B.Amounts(**{**B.ZERO.model_dump(), "gpu_seconds": None}), B.CAMPAIGN.primary
    assert B.shortfalls(need, free) == ["gpu_seconds: the bound is unresolved"]
    assert B.shortfalls(B.ZERO, free) == []
    assert B.shortfalls(B.ZERO.model_copy(update={"questions": 1}), free) == ["questions: the limit is unresolved"]
    assert B.shortfalls(B.ZERO.model_copy(update={"external_calls": 1}), free) == ["external_calls: 1 needed, 0 available"]
    assert (B.ZERO + need).gpu_seconds is None and (B.ZERO + need).questions == 0
    for bad in (-1, 1.0, True, "1"):
        with pytest.raises(ValidationError):
            B.Amounts(gpu_seconds=bad)


def test_the_kinds_of_work_stay_apart():
    def w(kind, value, figure="planned"):
        return B.Work(kind=kind, figure=figure, value=value, source="test")

    items = [w("sampled_tokens", 5), w("controlled_feed_tokens", 7), w("controlled_context_tokens", 100),
             w("reference_tokens", 1000), w("cumulative_written_bytes", 10), w("cumulative_written_bytes", 10),
             w("temporary_peak_bytes", 8), w("temporary_peak_bytes", 6), w("retained_bytes", 4)]
    out = B.combine(items)
    assert out["temporary_peak_bytes"] == 8 and out["cumulative_written_bytes"] == 20    # a peak is no sum
    a = B.charged(items, gpu_seconds=None, external_calls=0)
    assert (a.generated_tokens, a.storage_bytes, a.gpu_seconds, a.external_calls, a.questions) == (12, 20, None, 0, None)
    assert B.combine([w("sampled_tokens", 5), w("sampled_tokens", None)]) == {"sampled_tokens": None}
    with pytest.raises(SchemaError, match="not added up"):
        B.combine([w("sampled_tokens", 5), w("sampled_tokens", 5, "consumed")])
    with pytest.raises(SchemaError, match="given twice"):
        B.charged(items, generated_tokens=3)


def test_the_retry_aware_estimate_stands_beside_the_unchanged_ones():
    m = load_manifest()
    s = S.load_supplement(m)
    rows = accounting.scenarios(m, s)["rows"]
    r = rows["hybrid with both calibrations"]
    basis = accounting.planning_basis(P.build_plan(m, reference_policy=R.HYBRID), s)
    before = basis.sha256
    est = B.retry_aware(basis, generated_tokens=r["sampled_tokens"] + r["controlled_incremental_tokens"],
                        reference_ceiling=R.ReferenceWork(r["reference_forwards_ceiling"], r["reference_tokens_ceiling"]))
    assert basis.sha256 == before == est.without_retries_basis_sha256 == (
        "51410752a302a3c86ad4f478f27f2f2d34dc903e1020e77b07a31298c92b180a")
    assert basis.retry_allowance is None and est.basis.retry_allowance == 1 and est.basis.sha256 != before
    assert (est.generated_tokens, est.generated_tokens_with_retries) == (212_165, 312_165)
    assert est.reference_ceiling == (28_179, 76_880_787) and est.reference_ceiling_with_retries == (56_358, 153_761_574)
    assert {"gpu_seconds", "peak_device_bytes", "metadata_bytes"} <= set(est.unresolved)
    with pytest.raises(SchemaError):
        B.retry_aware(est.basis, generated_tokens=1, reference_ceiling=R.ReferenceWork(1, 1))


# -- retries (RT1-RT10) -----------------------------------------------------------------------------------------------------


MANIFEST = load_manifest()
PLAN = P.build_plan(MANIFEST, reference_policy=R.HYBRID)
SUPPLEMENT = S.load_supplement(MANIFEST)
WORK = W.PlannedWork(PLAN, SUPPLEMENT)
CASE = "batch-cal-512-b4"                                                # four planned runs of four fed sequences
REF = ExecutionIdentity(purpose="technical_validation", input_origin="reference_computation")


def unit(**over):
    slot = dict(campaign_id="campaign", case_id=CASE, run_index=0, sequence_index=0, method="controlled_feed")
    data = dict(execution=FEED, planned_by_sha256=PLAN.plan_sha256, seed=1, input_sha256=H["a"], configuration_sha256=H["b"])
    slot.update({k: over.pop(k) for k in list(over) if k in B.LogicalUnit.model_fields["slot"].annotation.model_fields})
    return W.LogicalUnit(slot=W.WorkSlot(**slot), **{**data, **over})


def natural(question="tv1-ari-1", case="natural-{}", **over):
    return unit(**{**dict(case_id=case.format(question), method="generation", execution=TECH, question_id=question,
                          seed=MANIFEST.seed(question)), **over})


SMALL = B.CampaignAllocation(primary=B.Amounts(**{k: 0 for k in B.LIMIT_DIMENSIONS} | {"generated_tokens": 90, "gpu_seconds": 90, "generation_attempts": 9, "questions": 2}),
                             retry_reserve=B.Amounts(**{k: 0 for k in B.LIMIT_DIMENSIONS} | {"generated_tokens": 10, "gpu_seconds": 10, "generation_attempts": 9}))


def need(tokens, seconds=0, attempts=1):
    return B.ZERO.model_copy(update={"generated_tokens": tokens, "gpu_seconds": seconds, "generation_attempts": attempts})


def admit(u, bound, history, allocation=None, phases=(), realized=(), work=WORK):
    return B.attempt_problems(u, bound, history, allocation or SMALL, work, phases, realized)


def att(u, number=1, state="failed", failure="hardware_fault", reserved=None, consumed=None, **over):
    n = u.generation_attempts
    data = dict(unit=u, number=number, attempt_id=B.attempt_id(u, number), execution_plan_sha256=H["c"], state=state,
                reserved=reserved or need(10, attempts=n), retries_attempt_id=B.attempt_id(u, 1) if number == 2 else None,
                consumed=None if state == "reserved" else consumed or need(1, attempts=n))
    if state == "failed":
        data.update(failure=failure, failure_evidence_sha256=H["a"])
    return B.UnitAttempt(**{**data, **over})


def test_one_retry_after_a_documented_transient_failure_only():
    u, bound = unit(), need(10)
    assert admit(u, bound, []) == []
    for failure in B.FailureClass.__args__:
        problems = admit(u, bound, [att(u, failure=failure)])
        assert (problems == []) == (failure in ("hardware_fault", "process_interrupted", "infrastructure_timeout")), failure
    done = [att(u), att(u, 2)]
    assert any("needs the owner" in p for p in admit(u, bound, done))
    assert any("no recorded outcome" in p for p in admit(u, bound, [att(u, state="reserved")]))
    assert any("never repeated" in p for p in admit(u, bound, [att(u, state="completed")]))
    with pytest.raises(ValidationError, match="one automatic retry at most"):
        att(u, 3)


def test_the_retry_unit_cannot_be_renewed():
    u = unit()
    assert u.unit_id == unit().unit_id                                 # no process, time or attempt is part of it
    spent = [att(u), att(u, 2)]
    for change in (dict(seed=2), dict(input_sha256=H["c"]), dict(configuration_sha256=H["c"])):
        other = unit(**change)
        assert other.unit_id == u.unit_id and other.provenance_sha256 != u.provenance_sha256
        problems = admit(other, need(1), spent)
        assert any("already attempted" in p for p in problems) and any("already had its automatic" in p for p in problems)
        with pytest.raises(SchemaError, match="already attempted"):          # and in a replayed history
            B.balances(SMALL, [spent[0], att(other, 2)])
    assert admit(unit(run_index=1), need(1), spent) == []                   # a planned repetition is other work
    again = att(u, 1, execution_plan_sha256=H["b"])                      # a resumed process with another plan
    with pytest.raises(SchemaError, match="recorded twice"):
        admit(u, need(1), [*spent, again])
    with pytest.raises(SchemaError, match="without its original"):
        B.balances(SMALL, spent[1:])
    with pytest.raises(SchemaError, match="no transient failure"):
        B.balances(SMALL, [att(u, failure="numerical"), att(u, 2)])
    for bad in (dict(attempt_id="tatt_" + "0" * 24), dict(retries_attempt_id=None), dict(failure_evidence_sha256=None)):
        with pytest.raises(ValidationError):
            att(u, 2, **bad)


def test_failed_work_is_charged_and_the_reserve_is_shared():
    a, b, c = (unit(sequence_index=i) for i in range(3))
    history = [att(a, consumed=need(4)), att(a, 2, state="completed", consumed=need(6)),
               att(b, consumed=B.Amounts(generated_tokens=3)), att(c, state="reserved")]
    primary, reserve = B.balances(SMALL, history)
    assert primary.charged.generated_tokens == 4 + 3 + 10 and primary.outstanding.generated_tokens == 10
    assert reserve.charged.generated_tokens == 6 and reserve.remaining.generated_tokens == 4
    assert admit(b, need(4), history) == []
    assert admit(b, need(5), history) == ["retry reserve: generated_tokens: 5 needed, 4 available"]
    unknown = B.Amounts(**{**need(0).model_dump(), "gpu_seconds": None})
    u = att(b, consumed=unknown, reserved=need(10, 50))                  # an unknown part keeps its whole reservation
    assert u.charge.gpu_seconds == 50 and u.charge.generated_tokens == 0
    over = [att(a, consumed=need(95))]
    assert any(p.startswith("overdrawn") for p in admit(b, need(1), over))
    assert admit(a, need(1), [], B.CAMPAIGN) == ["generation_attempts: the limit is unresolved"]     # no approved figure
    assert len(admit(a, B.Amounts(), [], B.CAMPAIGN)) == 6                # nothing known, nothing admitted


def test_a_phase_limit_narrows_the_campaign_and_counts_retries():
    u, other = unit(), unit(sequence_index=1)
    phase = B.PhaseLimit(name="smoke", case_ids=(CASE,), limits=need(12, attempts=2))
    assert admit(u, need(10), [], phases=[phase]) == []
    assert admit(u, need(10), [att(u, consumed=need(4))], phases=[phase]) == [
        "phase smoke: generated_tokens: 14 needed, 12 available"]
    assert admit(other, need(3), [att(u, consumed=need(4)), att(u, 2, consumed=need(6))], phases=[phase]) == [
        f"phase smoke: {k}" for k in ("generation_attempts: 3 needed, 2 available", "generated_tokens: 13 needed, 12 available")]
    assert admit(natural(), need(1), [], phases=[phase]) == ["natural-tv1-ari-1: no phase limit names this case"]


# -- correction A: attempts and histories --------------------------------------------------------------------------------------


def test_failure_fields_belong_to_failed_attempts_and_to_nothing_else():
    u, evidence_sha = unit(), H["a"]
    for state in ("completed", "reserved"):
        for extra in (dict(failure="hardware_fault"), dict(failure_evidence_sha256=evidence_sha),
                      dict(failure="hardware_fault", failure_evidence_sha256=evidence_sha)):
            with pytest.raises(ValidationError, match="and only that"):
                B.UnitAttempt(**{**att(u, state=state).model_dump(), **extra})
    for part in (dict(failure=None), dict(failure_evidence_sha256=None), dict(failure_evidence_sha256="not a digest"),
                 dict(failure="something else")):
        with pytest.raises(ValidationError):
            B.UnitAttempt(**{**att(u).model_dump(), **part})
    good = att(u, state="completed")
    assert B.UnitAttempt.model_validate_json(good.model_dump_json()) == good
    with pytest.raises(ValidationError, match="and only that"):              # reload
        B.UnitAttempt.model_validate({**good.model_dump(mode="json"), "failure": "hardware_fault"})
    forged = good.model_copy(update={"failure": "hardware_fault"})           # a copy skips validation; the history does not
    for use in (lambda: B.balances(SMALL, [forged, att(u, 2)]), lambda: admit(u, need(1), [forged])):
        with pytest.raises(ValidationError, match="and only that"):
            use()


def test_a_history_retries_only_a_transient_failure_that_stands_before_it():
    u = unit()
    assert B.balances(SMALL, [att(u), att(u, 2)])
    for first, why in ((att(u, state="completed"), "no transient failure"), (att(u, state="reserved"), "no transient failure"),
                       (att(u, failure="runtime_exception"), "no transient failure"),
                       (att(u, failure="out_of_memory"), "no transient failure")):
        with pytest.raises(SchemaError, match=why):
            B.balances(SMALL, [first, att(u, 2)])
    with pytest.raises(SchemaError, match="before it"):
        B.balances(SMALL, [att(u, 2), att(u)])
    with pytest.raises(SchemaError, match="mixes campaigns"):
        B.balances(SMALL, [att(u), att(unit(campaign_id="other"))])


# -- correction B: slots of the frozen plan -------------------------------------------------------------------------------------


def test_a_changed_plan_neither_renews_a_retry_nor_continues_silently():
    spent, revised = [att(unit()), att(unit(), 2)], P.build_plan(MANIFEST)              # another accepted plan, same case
    after, new = W.PlannedWork(revised), unit(planned_by_sha256=revised.plan_sha256)
    assert new.unit_id == unit().unit_id                                    # the slot survives an equivalent revision
    problems = admit(new, need(1), spent, work=after)
    assert any("already had its automatic retry" in p for p in problems) and any("no approved mapping" in p for p in problems)
    other = unit(planned_by_sha256=revised.plan_sha256, sequence_index=1)   # not attempted, but nobody mapped the plans
    assert all("no approved mapping" in p for p in admit(other, need(1), spent, work=after)) and admit(other, need(1), spent, work=after)
    assert any("no approved mapping" in p for p in admit(new, need(1), spent))          # nor under the old plan
    assert admit(new, need(1), [], work=after) == []
    with pytest.raises(SchemaError, match="other plan"):                    # a replayed history
        B.balances(SMALL, [att(unit()), att(new, 2)])
    assert admit(unit(campaign_id="another"), need(1), spent) == ["the history belongs to another campaign"]


def test_only_slots_of_the_plan_exist():
    assert all(admit(unit(run_index=r, sequence_index=q), need(1), []) == [] for r in range(4) for q in range(4))
    for change in (dict(run_index=4), dict(sequence_index=4), dict(case_id="renamed"), dict(case_id="hardware-b300-comparison"),
                   dict(case_id="smoke-complete"), dict(method="storage"), dict(planned_by_sha256=SUPPLEMENT.supplement_sha256)):
        assert admit(unit(**change), need(1, attempts=None), []), change
        assert B.history_problems([att(unit(**change))], WORK), change          # and none enters through a replay
    optional = next(c for c in PLAN.cases if c.requirement == "optional" and c.sequences)
    extra = unit(case_id=optional.case_id)
    assert extra.unit_id != unit().unit_id
    assert admit(extra, need(1), [att(unit()), att(unit(), 2)]) == [
        f"{optional.case_id} run 0 sequence 0: optional or separately scoped work needs its own authorization"]
    assert admit(natural(), need(1), []) == []
    assert any("another seed" in p for p in admit(natural(seed=5), need(1), []))
    assert any("another question" in p for p in admit(natural(question_id="tv1-alg-1"), need(1), []))
    with pytest.raises(ValidationError, match="input origin"):
        natural(execution=FEED)
    with pytest.raises(ValidationError, match="names its question"):
        natural(question_id=None)


def reference(index, case="cache-free-batch-cal-512", **over):
    return unit(**{**dict(case_id=case, method="isolated_prefix", coordinate=index, execution=REF, seed=None,
                          input_sha256=hashlib.sha256(f"prefix {index}".encode()).hexdigest()), **over})


def realized(case="cache-free-batch-cal-512", cap=129, processed=128, seed=1, blocks=(64,), index=0):
    return W.RealizedSequence(case_id=case, sequence_index=index, sequence_id="s", seed=seed, cap=cap, processed=processed,
                              boundaries=(("block_transition", blocks), ("shard_transition", ())))


def test_every_required_prefix_of_a_sequence_is_its_own_work():
    real, ref = [realized()], need(0, attempts=0)
    a, b = reference(3), reference(64)                                       # early; a storage boundary
    assert a.unit_id != b.unit_id and admit(a, ref, [], realized=real) == []
    done = [att(a, state="completed")]
    assert admit(b, ref, done, realized=real) == []
    assert admit(a, ref, done, realized=real) == ["the unit is complete; a finished execution is never repeated"]
    spent = [att(b), att(b, 2)]
    assert any("already had" in p for p in admit(b, ref, spent, realized=real))
    assert any("already attempted" in p for p in admit(reference(64, input_sha256=H["c"]), ref, spent, realized=real))
    assert admit(a, ref, spent, realized=real) == []
    never = next(i for i in range(128) if i not in real[0].coordinates(None))
    assert admit(reference(never), ref, [], realized=real) == [
        f"cache-free-batch-cal-512 run 0 sequence 0: no obligation asks for a prefix at index {never}"]
    assert "no realized sequence" in admit(a, ref, [])[0]                    # planning defaults establish nothing
    assert "realized twice" in admit(a, ref, [], realized=real * 2)[0]
    assert "does not fit" in admit(a, ref, [], realized=[realized(cap=4096)])[0]
    with pytest.raises(SchemaError, match="absent one as empty"):
        admit(a, ref, [], realized=[real[0].model_copy(update={"boundaries": ()})])
    for bad in (dict(coordinate=None), dict(method="complete_causal"), dict(regime=8192)):
        with pytest.raises(ValidationError):
            reference(3, **bad)


def test_natural_references_and_the_supplement_have_their_own_slots():
    ref, q = need(0, attempts=0), "tv1-alg-4"
    case, cap = f"cache-free-{q}", next(p.cap for p in MANIFEST.prompts if p.id == q)
    real = realized(case, cap, cap - 1, MANIFEST.seed(q), blocks=tuple(range(64, cap - 1, 64)))
    assert len(real.coordinates(R.HYBRID)) < len(real.coordinates(None))     # sentinels, not every boundary
    assert admit(reference(0, case), ref, [], realized=[real]) == []
    assert "does not fit" in admit(reference(0, case), ref, [], realized=[real.model_copy(update={"seed": 1})])[0]
    whole = reference(None, f"complete-causal-{q}", method="complete_causal")
    assert admit(whole, ref, []) == []

    mine = dict(case_id=SUPPLEMENT.supplement_id, planned_by_sha256=SUPPLEMENT.supplement_sha256)
    assert admit(unit(**mine), need(1), []) == []
    assert admit(unit(**mine, run_index=1), need(1), [])
    forwards = [unit(**mine, execution=REF, method=m, regime=c) for m in ("complete_causal", "changed_suffix")
                for c in SUPPLEMENT.assigned_caps]
    assert len({f.unit_id for f in forwards}) == 6 and all(admit(f, ref, []) == [] for f in forwards)
    assert admit(unit(**mine, execution=REF, method="changed_suffix", regime=4096), ref, [])
    small = SUPPLEMENT.assigned_caps[0]
    run = W.RealizedSequence(case_id=SUPPLEMENT.supplement_id, sequence_index=0, sequence_id=SUPPLEMENT.sequence_id,
                             seed=SUPPLEMENT.checkpoint_seed, cap=small, processed=small - 1,
                             boundaries=(("block_transition", (64,)), ("shard_transition", ())))
    assert admit(unit(
        **mine, execution=REF, method="isolated_prefix", coordinate=64), ref, [], realized=[run]) == []
    assert admit(unit(**mine, execution=REF, method="isolated_prefix", coordinate=640), ref, [], realized=[run])


# -- correction D: allocation and derived counts ------------------------------------------------------------------------------------


def proposed():
    """The PROPOSED counts beside the approved allocations. A test scenario, approved by nobody."""
    c = B.CAMPAIGN
    return B.CampaignAllocation(primary=c.primary.model_copy(update={"questions": 32, "generation_attempts": 668}),
                                retry_reserve=c.retry_reserve.model_copy(update={"questions": 0, "generation_attempts": 668}),
                                currency="USD")


def test_the_counts_follow_from_the_selected_plan():
    for plan in (PLAN, P.build_plan(MANIFEST)):
        counted = [c for c in plan.cases if c.requirement in ("required", "target")]
        by_hand = sum((c.warmups + c.repetitions) * c.sequences for c in counted)
        assert by_hand == 667 == P.reconcile(plan)["generation_attempts"].known_total
        assert W.PlannedWork(plan).counts() == (32, 667, 667)
        assert W.PlannedWork(plan, SUPPLEMENT).counts() == (32, 668, 668)
    assert len({p.id for p in MANIFEST.prompts}) == 32
    a = proposed()
    assert (a.total.questions, a.total.generation_attempts) == (32, 1336) and a.total.unresolved == []
    assert B.CAMPAIGN.total.unresolved == ["questions", "generation_attempts"]             # the campaign itself is untouched
    assert B.CAMPAIGN.sha256 == "d10ef75327237dffe8d315b28bd8f75fe52c6b0600a6167164ad44e844bfa5dc"


def test_the_ten_percent_rule_covers_exactly_the_approved_dimensions():
    for k in ("generated_tokens", "storage_bytes", "gpu_seconds", "money_minor_units"):
        a = proposed()
        with pytest.raises(ValidationError, match=f"{k}: the reserve is 10%"):
            B.CampaignAllocation(primary=a.primary, currency="USD", retry_reserve=a.retry_reserve.model_copy(
                update={k: getattr(a.retry_reserve, k) + 1}))
    a = proposed()
    with pytest.raises(ValidationError, match="no external inference"):
        B.CampaignAllocation(primary=a.primary.model_copy(update={"external_calls": 9}), currency="USD",
                             retry_reserve=a.retry_reserve.model_copy(update={"external_calls": 1}))
    with pytest.raises(ValidationError, match="repeats its question"):
        B.CampaignAllocation(primary=a.primary, retry_reserve=a.retry_reserve.model_copy(update={"questions": 4}), currency="USD")
    with pytest.raises(ValidationError, match="resolved together"):
        B.CampaignAllocation(primary=a.primary, retry_reserve=a.retry_reserve.model_copy(update={"questions": None}), currency="USD")


def test_a_question_is_counted_once_across_controls_phases_retries_and_resumptions():
    q = "tv1-ari-1"
    history = [att(natural(q)), att(natural(q), 2, state="completed"), att(natural(q, "no-capture-{}"), state="completed"),
               att(unit(case_id="intended-cal", method="generation", execution=TECH, question_id=q, seed=None), state="reserved")]
    primary, reserve = B.balances(proposed(), history)
    assert (primary.charged.questions, reserve.charged.questions, primary.outstanding.questions) == (1, 0, 1)
    assert (primary.charged.generation_attempts, reserve.charged.generation_attempts) == (3, 1)
    assert B.balances(proposed(), history) == (primary, reserve)             # replaying adds nothing
    two = SMALL.model_copy(update={"primary": SMALL.primary.model_copy(update={"questions": 1})})
    assert admit(natural(q, "greedy-{}", seed=None), need(1), history[:1], two) == []          # the same question again
    assert admit(natural("tv1-alg-1"), need(1), history[:1], two) == ["questions: 1 needed, 0 available"]
    phase = B.PhaseLimit(name="p", case_ids=("natural-tv1-alg-1",), limits=need(50).model_copy(update={"questions": 0}))
    assert admit(natural("tv1-alg-1"), need(1), [], phases=[phase]) == ["phase p: questions: 1 needed, 0 available"]


def test_no_caller_can_understate_an_attempt():
    u, r = unit(), reference(3)
    assert (u.generation_attempts, natural().generation_attempts, r.generation_attempts) == (1, 1, 0)
    for change in (dict(reserved=need(5, attempts=0)), dict(reserved=need(5, attempts=None)), dict(consumed=need(1, attempts=0)),
                   dict(reserved=need(5).model_copy(update={"questions": 1}))):
        with pytest.raises(ValidationError, match="generation attempts, whatever|never stated"):
            att(u, **change)
    with pytest.raises(ValidationError, match="counts as 0"):
        att(r, reserved=need(5, attempts=1))
    assert att(u, consumed=B.Amounts()).charge.generation_attempts == 1       # unknown consumption still was an attempt
    assert admit(u, need(1, attempts=0), []) == ["the unit counts as 1 generation attempts, not 0"]
    assert admit(u, need(1).model_copy(update={"questions": 1}), []) == [
        "questions are counted from the units, never stated by a caller"]
    full = SMALL.model_copy(update={"primary": SMALL.primary.model_copy(update={"generation_attempts": 1})})
    assert admit(unit(sequence_index=1), need(1, attempts=None), [att(u)], full) == ["generation_attempts: 1 needed, 0 available"]
    assert admit(u, need(1), [att(u)], full) == []                           # the retry uses the shared reserve


# -- incidents (section 9) ----------------------------------------------------------------------------------------------------


OP, REQ = "offline_infrastructure_tests", "offline_suite"


def evidence(status="passed", **kw):
    return tb.readiness_evidence(OP, REQ, "offline_regression", sci=False, status=status, **kw)


def incident(failed, **over):
    data = dict(execution=SYN, category="F1", severity=1, disposition="failure", summary="injected",
                execution_plan_sha256=H["c"], technical_plan_sha256=H["plan"], operation=OP, requirement_id=REQ,
                failed_evidence_id=failed.evidence_id if failed else None, scope=I.Scope(resolved=False),
                configuration_sha256=H["b"], numerical_policy_sha256=H["num"], reference_policy_sha256=H["ref"],
                consumed=B.Amounts(), provenance=provenance())
    return I.build_incident(**{**data, **over})


@pytest.fixture
def owner(tmp_path):
    s = A.DisposableSigner(tmp_path / "k")
    return s, T.load_synthetic_trust(s.trust_directory(tmp_path / "t"))


def test_only_a_signed_decision_about_the_exact_failure_settles_an_incident(owner, tmp_path):
    signer, trust = owner
    bad, ok = evidence("failed"), evidence()
    x, now = incident(bad), A.T0 + timedelta(days=1)
    decision = signer.decide(A.failure_decision(bad, ok))

    def state(ev=(bad, ok), decisions=(decision,), t=trust, inc=x):
        return I.incident_state(inc, ev, decisions, t, now=now)

    s = state()
    assert (s.state, s.decision_id, s.corrective_evidence_id) == (
        "resolved_by_verified_decision", decision.decision.reconciliation_id, ok.evidence_id)
    assert state(decisions=()).state == "open"                             # a newer success alone changes nothing
    assert state(t=None).state == "open" and state(ev=(ok,)).state == "open" and state(ev=(bad,)).state == "open"
    other = A.DisposableSigner(tmp_path / "o")
    assert state(decisions=[other.decide(A.failure_decision(bad, ok))]).state == "open"
    bad2 = evidence("failed", report_ref="docs/other.md")
    assert bad2.evidence_id != bad.evidence_id
    assert state(ev=(bad, bad2, ok), decisions=[signer.decide(A.failure_decision(bad2, ok))]).state == "open"
    assert state(inc=incident(ok)).state == "open"                         # it names a passing record
    assert load_record(x.to_dict()) == x
    A.revoke(trust.directory, decisions=[decision.decision.reconciliation_id])
    assert state().state == "open"


def test_open_questions_and_diagnostics(owner):
    signer, trust = owner
    for d in ("investigation", "undefined", "incomplete", "blocked", "missing"):
        x = incident(None, disposition=d, severity=3)
        assert x.blocks and I.incident_state(x, []).state == "open", d       # no severity makes it harmless
    note = incident(None, disposition="diagnostic", severity=3)
    assert not note.blocks and I.incident_state(note, []).state == "not_blocking"
    held = incident(None, disposition="diagnostic", severity=3, blocking_rule="R7")
    assert held.blocks and I.incident_state(held, []).state == "open"
    with pytest.raises(ValidationError, match="names its failed evidence"):
        incident(None)
    with pytest.raises(ValidationError, match="no mere diagnostic"):
        incident(evidence("failed"), severity=3)


def test_an_incident_is_bound_to_its_complete_content():
    x = incident(evidence("failed"))
    for k, v in (("summary", "resolved"), ("severity", 3), ("scope", {"resolved": True, "cells": ["c"], "basis": "b"}),
                 ("configuration_sha256", H["c"]), ("failed_evidence_id", evidence().evidence_id)):
        with pytest.raises(ValidationError):
            I.TechnicalIncident.model_validate({**x.model_dump(mode="json"), k: v})
        with pytest.raises(ValidationError):
            I.incident_state(x.model_copy(update={k: I.Scope(**v) if k == "scope" else v}), [])
    with pytest.raises(ValidationError):                                    # a scientific execution has no technical incident
        incident(evidence("failed"), execution=ExecutionIdentity(purpose="scientific_collection", input_origin="natural_sampled"))


def test_an_unresolved_scope_covers_everything():
    assert I.Scope(resolved=False).covers("anything")
    s = I.Scope(resolved=True, cells=("a",), basis="only this cell used the kernel")
    assert s.covers("a") and not s.covers("b")
    for bad in (dict(resolved=True), dict(resolved=True, cells=("a",)), dict(resolved=False, cells=("a",), basis="x")):
        with pytest.raises(ValidationError):
            I.Scope(**bad)


def test_retention_defaults_to_mandatory():
    assert I.retention_category("reference_activations") == "C" and I.retention_category("debug_log") == "B"
    assert {I.retention_category(k) for k in ("original_activations", "incident", "resource_history", "never heard of")} == {"A"}
    assert I.retention_category("reference_activations", failed=True) == "A"


# -- sequence evidence (section 10) ----------------------------------------------------------------------------------------------


def sequence(processed=10, boundaries=(4, 8), outcomes="verified", pairs="verified", **over):
    sel = RX.MINI_HYBRID.select(processed, cap=40, seed=1, sequence_id="s", boundaries={"block_transition": boundaries})
    cov = R.hybrid_coverage(sel, {m: {r["index"]: outcomes for r in sel["required"] if m in r["methods"]} for m in R.METHODS},
                            sequence_id="s")
    direct = sorted({(p, r["index"]) for r in sel["required"] for p in (
        ("A-B", "A-C", "B-C") if "isolated_prefix" in r["methods"] else ("A-C",))})
    data = dict(execution=TECH, execution_plan_sha256=H["c"], attempt_id=B.attempt_id(unit(), 1),
                numerical_policy_sha256=H["num"], configuration_sha256=H["b"], basis=sel["basis"], coverage=cov,
                comparisons=[I.DirectComparison(pair=p, index=i, outcome=pairs) for p, i in direct])
    return I.SequenceEvidence(**{**data, **over})


def test_direct_pairs_are_separate_obligations_and_nothing_qualifies():
    full = sequence()
    assert full.coverage.status == "complete" and full.outstanding == [] and full.qualification == "none"
    assert {c.pair for c in full.comparisons} == {"A-B", "A-C", "B-C"}
    without = sequence(comparisons=())
    assert without.coverage.status == "complete" and len(without.outstanding) == len(full.comparisons)
    assert sequence(pairs="investigate").outstanding and sequence(outcomes="investigate").outstanding
    with pytest.raises(ValidationError, match="no obligation asks"):
        sequence(comparisons=[I.DirectComparison(pair="A-B", index=39, outcome="verified")])
    with pytest.raises(ValidationError):
        sequence(qualification="passed")
    with pytest.raises(ValidationError, match="confirm itself"):
        sequence(independent_configurations=(H["b"],))


def test_the_receiver_uses_its_own_basis():
    e = sequence()
    assert e.receive(e.basis) == e
    for other in (sequence(processed=9), sequence(boundaries=(4,))):
        with pytest.raises(SchemaError, match="judged for another"):
            e.receive(other.basis)
        with pytest.raises(ValidationError, match="judged for another"):
            sequence(basis=other.basis)


def test_empty_outstanding_is_no_success():
    """Correction C: every obligation verified, and still failed or open evidence."""
    full = sequence(processed=39, boundaries=(8, 16, 24, 32))
    assert full.blockers(full.basis) == [] and full.require_successful(full.basis) == full and full.qualification == "none"
    sel = full.basis.selection()
    base = {m: {r["index"]: "verified" for r in sel["required"] if m in r["methods"]} for m in R.METHODS}
    free = next(i for i in range(39) if i not in base["isolated_prefix"])

    def judged(method, index, outcome):
        got = R.hybrid_coverage(sel, {**base, method: {**base[method], index: outcome}}, sequence_id="s")
        return full.model_validate({**full.model_dump(mode="json"), "coverage": got.model_dump(mode="json")}).receive(full.basis)                    # receivable, also when it failed

    for method, index, outcome, status in (("storage", 999_999, "verified", "failed"), ("storage", -1, "verified", "failed"),
                                           ("isolated_prefix", free, "failed", "failed"),
                                           ("isolated_prefix", free, "investigate", "investigate"),
                                           ("isolated_prefix", free, "missing", "incomplete")):
        e = judged(method, index, outcome)
        assert e.outstanding == [] and e.coverage.status == status
        why = e.blockers(full.basis)
        assert why[0] == f"coverage: {status}" and len(why) == 2 and str(index) in why[1]
        again = I.SequenceEvidence.model_validate_json(e.model_dump_json())
        assert again == e and again.blockers(full.basis) == why
        with pytest.raises(SafetyGateError, match="no successful evidence"):
            again.require_successful(full.basis)
    ok = judged("isolated_prefix", free, "verified")
    assert ok.coverage.additional and ok.blockers(full.basis) == []          # an additional verified observation is harmless


def test_success_needs_the_direct_pairs_the_receivers_basis_and_some_work():
    full = sequence()
    without = sequence(comparisons=full.comparisons[1:])
    assert without.coverage.status == "complete" and without.blockers(full.basis) == [
        f"{full.comparisons[0].pair} {full.comparisons[0].index}: missing"]
    assert len(sequence(pairs="failed").blockers(full.basis)) == len(full.comparisons)
    other = sequence(processed=9)
    assert "judged for another" in full.blockers(other.basis)[0]
    with pytest.raises(SafetyGateError, match="judged for another"):
        full.require_successful(other.basis)
    empty = sequence(processed=0, boundaries=())
    assert empty.outstanding == [] and empty.blockers(empty.basis) == [
        "coverage: not_applicable"]
    forged = without.model_copy(update={"qualification": "passed"})
    assert forged.blockers(full.basis)[0].startswith("not the evidence of this execution")


def test_a_reference_artifact_is_never_an_original():
    ident = R.ReferenceIdentity(prefix_tokens=5, coordinate=4, method="isolated_prefix", dtype="bfloat16", input_ids_sha256=H["a"])
    ref = ExecutionIdentity(purpose="technical_validation", input_origin="reference_computation")
    kw = dict(identity=ident, produced_by_attempt=B.attempt_id(unit(), 1))
    assert I.ReferenceArtifact(execution=ref, **kw).origin == "technical_reference_never_an_original"
    with pytest.raises(ValidationError, match="reference computation"):
        I.ReferenceArtifact(execution=TECH, **kw)
    with pytest.raises(ValidationError):
        I.ReferenceArtifact(execution=ref, origin="original_generation", **kw)
    with pytest.raises(ValidationError, match="exact ids"):
        I.ReferenceArtifact(execution=ref, **{**kw, "identity": ident.model_copy(update={"input_ids_sha256": None})})
