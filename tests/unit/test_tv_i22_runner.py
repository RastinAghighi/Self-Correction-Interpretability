"""TV-I2.2: the bounded runner on a random-weight fixture: the complete planned smoke, controlled feeds, references,
calibration, supplement, interruption and corrupted evidence. OFFLINE / SYNTHETIC."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.authorization.eligibility import require_scientific
from selfcorr.contracts.collection import CollectionAssignment
from selfcorr.contracts.reasoning_trace import ReasoningTrace
from selfcorr.errors import SafetyGateError, SchemaError
from selfcorr.testing import tv_execution_world as W
from selfcorr.testing.tv_crash import CRASH_EXIT
from selfcorr.validation.technical import runner as X
from selfcorr.validation.technical.campaign_ledger import CampaignRefused
from selfcorr.validation.technical.execution import Workload

FEED = "controlled_incremental_feed"


def fails(call, kind, message=None):
    with pytest.raises(X.OperationFailed, match=message) as e:
        call()
    assert e.value.failure == kind, e.value
    return e.value


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    """The complete counted TV-1 smoke except the two eager controls, in the order of the plan (FP32)."""
    w = W.SyntheticCampaign(tmp_path_factory.mktemp("smoke"), dtype="float32")
    w.runners = w.run_smoke()
    return w


# -- A: natural generation ------------------------------------------------------------------------------------------------------


def test_the_smoke_completes_in_planned_order_and_unlocks_the_next_stage(smoke):
    r = smoke.runners[-1]
    done = [c.case_id for c in smoke.plan.cases if c.phase == "TV-1" and c.counted and c.evidence != "verification" and
            "eager" not in c.case_id]
    assert len(done) == 32 and all(r.successful(c) for c in done)
    assert r.dependency_problems("solo-pad-cal-32") == []
    assert any("owner's review" in p for p in r.dependency_problems("natural-tv1-ari-2"))        # held-out prompts stay closed
    report = r.ledger.report()
    assert report["states"]["failed"] == report["states"]["reserved"] == 0
    assert report["primary"]["charged"]["questions"] == 4 and report["primary"]["charged"]["generation_attempts"] == 20
    first, again = r.ledger.references_charged
    planned = [c for c in smoke.plan.cases if c.phase == "TV-1" and c.reference_forwards]
    assert again == (0, 0) and first.forwards <= sum(c.reference_forwards for c in planned) and \
        first.tokens <= sum(c.reference_tokens for c in planned)


def test_a_natural_attempt_leaves_complete_verified_records(smoke):
    r = smoke.runners[-1]
    (result,) = r.successful("natural-tv1-ari-1")
    row, v = result.content["sequences"][0], result.content["verification"]
    a, t = CollectionAssignment.model_validate(row["assignment"]), ReasoningTrace.model_validate(row["trace"])
    n = t.generation_length
    assert (t.generation_kind, t.processed_generated_tokens, v["draws"]) == ("natural", n - 1, n)
    assert v["execution"] == [] and v["store"]["status"] == "pass" and v["store"]["verified"] == 4 * (n - 1)
    b = row["binding"]
    assert (b["execution"]["purpose"], b["execution"]["input_origin"]) == ("synthetic_test", "natural_sampled")
    assert (b["prompt_id"], b["phase"], b["case_id"], b["warmup"]) == ("tv1-ari-1", "TV-1", "natural-tv1-ari-1", False)
    assert b["technical_plan_sha256"] == smoke.plan.plan_sha256 and b["execution_sha256"] == smoke.runners[0].document.binding_sha256
    assert a.provenance.namespace == "test" and t.binding.attempt_id == row["attempt"]["attempt_id"]
    with pytest.raises(SafetyGateError):                           # and it is no scientific record for any consumer
        require_scientific(a, None, t, None, None)


def test_controls_reproduce_the_trajectory_of_their_source(smoke):
    r = smoke.runners[-1]
    for p in ("ari", "alg", "num", "tok"):
        for c in (f"no-capture-tv1-{p}-1", f"hf-generate-tv1-{p}-1"):
            assert r.successful(c)[0].content["control"]["same_ids"] is True
        assert "capture" not in r.successful(f"no-capture-tv1-{p}-1")[0].content["sequences"][0]
        greedy = r.successful(f"greedy-tv1-{p}-1")[0].content
        assert greedy["sequences"][0]["binding"]["configuration_sha256"] != r.successful(
            f"natural-tv1-{p}-1")[0].content["sequences"][0]["binding"]["configuration_sha256"]


def test_eager_attention_is_another_verified_configuration(smoke):
    ids = ["eager-tv1-ari-1", "eager-tv1-alg-1"]
    with pytest.raises(SafetyGateError, match="needs eager attention"):
        q = smoke.execution("wrong-attention", ids, operation="bounded_pretrained_generation_validation")
        try:
            q.run_case(ids[0])
        finally:
            q.close()
    r = smoke.execution("eager", ids, operation="bounded_pretrained_generation_validation", attention="eager")
    assert r.model.config._attn_implementation == "eager"
    for c in ids:
        (x,) = r.run_case(c)
        assert x.content["sequences"][0]["successful"] and x.content["control"]["binding"] is False
        assert isinstance(x.content["control"]["same_ids"], bool)  # a finding to read, never a pass by itself
    assert r.document.binding_sha256 != smoke.runners[-1].document.binding_sha256
    r.close()


# -- D: hybrid references --------------------------------------------------------------------------------------------------------


def test_the_references_judge_three_direct_pairs_and_stay_unqualified(smoke):
    r = smoke.runners[-1]
    (result,) = r.successful("cache-free-tv1-ari-1")
    c = result.content
    assert set(c["comparisons"]) == {"A-B", "A-C", "B-C"} and c["blockers"] == []
    assert all(x["zones"]["green"] == sum(x["zones"].values()) for x in c["comparisons"].values())
    assert c["reference_method_status"] == "unqualified candidate" and c["evidence"]["coverage"]["status"] == "complete"


def test_the_evidence_needs_a_result_that_the_ledger_settled(smoke):
    r = smoke.runners[-1]
    key, d = r.settled("natural-tv1-num-1")[0]
    p = r.results.directory(key) / "result.json"
    raw = p.read_bytes()
    try:
        p.write_bytes(raw.replace(b'"successful": true', b'"successful":  true') if b'"successful": true' in raw else raw + b" ")
        with pytest.raises(SchemaError, match="not the one that was settled"):
            r.establish("natural-tv1-num-1", 0)
        with pytest.raises(SchemaError):
            r.dependency_problems("cache-free-tv1-num-1")
    finally:
        p.write_bytes(raw)
    assert r.establish("natural-tv1-num-1", 0).result_sha256 == d["result_sha256"]


# -- B, C: controlled feeds and their isolated references -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def fed(smoke):
    ids = ["solo-pad-cal-64", "cache-free-pad-cal-64", "solo-pad-cal-128", "cache-free-pad-cal-128", "padding-cal-half",
           "extension-cal-uninterrupted", "cache-free-extension-cal", "extension-cal-live", "removal-cal-immediate_eos"]
    r = smoke.execution("fed", ids, origin=FEED)
    for c in ids:
        r.run_case(c)
    return r


def test_a_controlled_feed_is_a_real_execution_of_predetermined_ids(fed):
    (first, *_) = fed.successful("solo-pad-cal-64")
    row, f = first.content["sequences"][0], first.content["facts"][0]
    t = ReasoningTrace.model_validate(row["trace"])
    assert t.generation_kind == "controlled" and t.seed_scope is None and len(f["emitted"]) == 64
    assert row["binding"]["execution"]["input_origin"] == FEED and row["binding"]["prompt_id"] is None
    assert first.content["verification"]["draws"] == 0 and first.content["verification"]["store"]["status"] == "pass"
    special = set(fed.assignments.special.all_special_ids)
    assert f["prompt"][0] == fed.assignments.special.bos_id and not special & {*f["prompt"][1:], *f["emitted"]}
    seqs = fed.assignments.controlled("solo-pad-cal-64")[0][0]
    assert tuple(f["emitted"]) == seqs.fed and seqs.unit.question_id is None


def test_a_batch_row_is_compared_with_its_solo_twin_without_new_forwards(fed):
    before = fed.ledger.references_charged
    assert fed.twin("padding-cal-half", 0) == ("solo-pad-cal-64", 0) and fed.twin("padding-cal-half", 1) == ("solo-pad-cal-128", 0)
    for case, row in (("padding-cal-half", 0), ("padding-cal-half", 1), ("extension-cal-live", 0)):
        out = fed.compare_twin(case, row)
        assert out["blockers"] == [] and out["comparisons"]["A-B"]["zones"]["green"] > 100
    assert fed.ledger.references_charged == before
    # a row that emitted one id and processed none verifies nothing, and an absent reference is missing
    e = fed.establish("removal-cal-immediate_eos", 1)
    assert e.facts.processed_generated == 0 and len(e.facts.emitted_ids) == 1
    with pytest.raises(SafetyGateError):
        fed.compare_twin("removal-cal-immediate_eos", 0)          # its solo twin was not run


def test_every_coordinate_is_its_own_identity_and_equal_work_is_done_once(fed):
    forwards = {}
    for key, d in fed.settled("cache-free-pad-cal-128"):
        for u, (n, tokens) in zip(d["units"], d["references"]):
            forwards[(u["unit"]["slot"]["sequence_index"], u["unit"]["slot"]["coordinate"])] = (n, tokens)
    assert len({s for s, _ in forwards}) == 2 and len(forwards) > 20
    assert all(tokens == n * (128 + c + 1) for (_, c), (n, tokens) in forwards.items())
    # the uninterrupted extension run reads the first row of the same text: its references exist already
    reused = [x for _, d in fed.settled("cache-free-extension-cal") for x in d["references"]]
    assert reused.count([0, 0]) >= 10 and all(n in (0, 1) for n, _ in reused) and fed.successful("cache-free-extension-cal")


def test_a_document_covers_one_origin_its_cases_and_its_workload(smoke, fed):
    with pytest.raises(SafetyGateError, match="not in the scope"):
        fed.run_case("solo-pad-cal-32")
    r = smoke.execution("narrow", ["natural-tv1-com-1", "solo-pad-cal-32"], workload=Workload(
            natural_prompt_tokens=50, generated_positions=16, allocated_context=66))
    try:
        with pytest.raises(SafetyGateError, match="exceed the workload"):
            r.run_case("natural-tv1-com-1")
        with pytest.raises(SafetyGateError, match="controlled_incremental_feed input"):
            r.run_case("solo-pad-cal-32")
        assert not r.ledger.open_operations()
    finally:
        r.close()


def test_the_long_decode_mechanics_nested_regimes_and_rp11(smoke):
    s = smoke.supplement
    r = smoke.execution("long", [s.supplement_id], origin=FEED)
    before = r.ledger.references_charged[0]
    run, *regimes = r.run_supplement(*smoke.streams)
    r.close()
    assert run.content["sequences"][0]["successful"] and run.content["facts"][0]["cap"] == s.assigned_caps[-1]
    assert [x.content["regime"] for x in regimes] == list(s.assigned_caps)
    for x in regimes:
        c = x.content
        assert c["blockers"] == [] and c["suffix"]["zones"]["green"] == sum(c["suffix"]["zones"].values()) > 0
        assert {k: v["zones"]["green"] == sum(v["zones"].values()) for k, v in c["comparisons"].items()} == dict.fromkeys(
            ("A-B", "A-C", "B-C"), True)
    assert regimes[1].content["reused_forwards"] and regimes[2].content["reused_forwards"]
    from selfcorr.testing.tv_reference_fixtures import MINI_HYBRID
    from selfcorr.validation.technical.supplement import supplement_workload

    after, plan = r.ledger.references_charged[0], supplement_workload(s, MINI_HYBRID)["regular"]["total"]
    assert (after.forwards - before.forwards, after.tokens - before.tokens) == (plan["forwards"], plan["tokens"])
    # RP11 of one calibration sequence: complete and changed-suffix forward, and no new generation attempt
    cal = smoke.calibration
    q = smoke.execution("rp11", [cal.calibration_id])
    attempts = q.ledger.report()["primary"]["charged"]["generation_attempts"]
    c = q.run_calibration(0, smoke.prompts["tv1-pro-1"].token_ids).content
    assert c["blockers"] == [] and c["suffix"]["zones"]["green"] > 100
    assert q.ledger.report()["primary"]["charged"]["generation_attempts"] == attempts
    assert q.ledger.references_charged[0].forwards == after.forwards + 2
    with pytest.raises(CampaignRefused):
        q.run_calibration(0, smoke.prompts["tv1-pro-1"].token_ids)
    q.close()


# -- E: interruption and recovery -----------------------------------------------------------------------------------------------------


NAT = "natural-tv1-ari-1"


class Killed(BaseException):
    pass


def kill_at(point, provider=None, notice=None):
    def fault(name):
        if name == point:
            if notice:
                provider.seconds += 1
                provider.report(notice)
            raise Killed
    return fault


@pytest.fixture
def campaign(tmp_path):
    return W.SyntheticCampaign(tmp_path / "w", dtype="float32")


def test_a_reported_interruption_is_retried_once_from_the_reserve(campaign):
    p = campaign.provider
    r = campaign.execution("main", [NAT], fault=kill_at("generated", p, "process_interrupted"))
    with pytest.raises(Killed):
        r.run_case(NAT)
    r.ledger._session = None
    r = campaign.execution("main", [NAT], take_over="test", fault=kill_at("stored", p, "hardware_fault"))
    assert list(r.recover().values()) == ["failed: process_interrupted"]
    with pytest.raises(Killed):
        r.run_case(NAT)
    r.ledger._session = None
    r = campaign.execution("main", [NAT], take_over="test")
    assert list(r.recover().values()) == ["failed: hardware_fault"]
    with pytest.raises(CampaignRefused):
        r.run_case(NAT)                                            # a second retry
    c = r.ledger.report()
    assert c["states"]["failed"] == 2 and c["retry_reserve"]["charged"]["generation_attempts"] == 1
    assert c["primary"]["charged"]["generated_tokens"] == c["retry_reserve"]["charged"]["generated_tokens"] == 32


def test_a_retry_runs_the_same_work_and_completes(campaign):
    r = campaign.execution("main", [NAT], fault=kill_at("generated", campaign.provider, "infrastructure_timeout"))
    with pytest.raises(Killed):
        r.run_case(NAT)
    r.ledger._session = None
    r = campaign.execution("main", [NAT], take_over="test")
    r.recover()
    (x,) = r.run_case(NAT)
    row = x.content["sequences"][0]
    assert row["successful"] and row["attempt"]["attempt_number"] == 2
    assert row["attempt"]["retry"]["reason"]["reason_code"] == "infrastructure_timeout"
    with pytest.raises(CampaignRefused, match="already had its automatic retry"):
        r.run_case(NAT)


def test_an_interruption_without_a_notice_is_never_retried(campaign):
    r = campaign.execution("main", [NAT], fault=kill_at("stored"))
    with pytest.raises(Killed):
        r.run_case(NAT)
    r.ledger._session = None
    r = campaign.execution("main", [NAT], take_over="test")
    assert list(r.recover().values()) == ["failed: runtime_exception"]
    with pytest.raises(CampaignRefused):
        r.run_case(NAT)


@pytest.mark.parametrize("point, outcome", [("published", "continued from its durable result"),
                                            ("generated", "failed: runtime_exception")])
def test_a_process_that_really_ends_is_recovered_from_its_records(tmp_path, point, outcome):
    root = tmp_path / "w"
    env = {**os.environ, "PYTHONPATH": "src", "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1"}
    done = subprocess.run([sys.executable, "-m", "selfcorr.testing.tv_crash", str(root), point, NAT], env=env, timeout=110,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert done.returncode == CRASH_EXIT
    w = W.SyntheticCampaign(root, dtype="float32", reopen=True)
    r = w.execution("crash", [NAT], take_over="the child process ended")
    assert list(r.recover().values()) == [outcome] and r.recover() == {}
    if point == "published":
        assert r.successful(NAT)
        with pytest.raises(CampaignRefused, match="complete"):
            r.run_case(NAT)
        assert r.ledger.report()["primary"]["charged"]["gpu_seconds"] < 60                     # what was unused is free again
    else:
        assert r.ledger.report()["primary"]["charged"]["gpu_seconds"] >= 60


# -- failures while an operation runs -------------------------------------------------------------------------------------------------


def test_stops_and_failures_have_their_own_classes_and_no_retry(campaign):
    import torch

    p = campaign.provider
    names = [f"natural-tv1-{x}-1" for x in ("ari", "alg", "num", "tok", "com", "geo")]
    r = campaign.execution("main", names)
    r._unmet = lambda name: []                                     # this test needs no prepared smoke
    hooks = X.OperationGuard.during
    bound = r.generation_bound(r.assignments.natural(names[1]), "generated_processed", True)[0]

    def with_forward(n, action):
        count = [0]

        def pre(m, a):
            count[0] += 1
            if count[0] == n:
                action()
        return r.model.register_forward_pre_hook(pre)

    def boom(exc):
        def act():
            raise exc
        return act

    cases = [(boom(torch.cuda.OutOfMemoryError("CUDA out of memory")), "out_of_memory"),
             (lambda: setattr(p, "seconds", p.seconds + bound - 0.05), "execution_time_limit"),    # less than one step is left
             (lambda: ((r.ledger.campaign_root / "owner-stop").touch(), setattr(p, "seconds", p.seconds + 6)), "owner_stop"),
             (boom(RuntimeError("?")), "runtime_exception")]
    for case, (action, kind) in zip(names, cases):
        h = with_forward(5, action)
        try:
            e = fails(lambda: r.run_case(case), kind)
        finally:
            h.remove()
        (r.ledger.campaign_root / "owner-stop").unlink(missing_ok=True)
        assert r.ledger.next_step(r.assignments.natural(case)[0].unit) == "refused: needs an owner decision"
        assert not r.ledger.open_operations() and e.key
        assert not r.model._forward_pre_hooks and not r.model.model.layers[0]._forward_hooks           # nothing stays attached
        with pytest.raises(CampaignRefused):
            r.run_case(case)
    assert X.OperationGuard.during is hooks
    p.shutdown_after = p.seconds + 60
    fails(lambda: r.run_case(names[4]), "resource_ceiling")
    p.shutdown_after = None                                        # the source disappears: nothing starts at all
    with pytest.raises(CampaignRefused, match="seconds_until_shutdown"):
        r.run_case(names[5])


def test_a_partly_failed_batch_keeps_the_finished_rows_and_repeats_none(campaign):
    case = "removal-cal-middle"                                    # row 1 ends after 16 steps, the others after 64
    r = campaign.execution("main", [case, "solo-removal-cal"], origin=FEED)
    r._unmet = lambda name: []
    count = [0]

    def pre(m, a):
        count[0] += 1
        if count[0] == 30:
            raise RuntimeError("late failure")

    h = r.model.register_forward_pre_hook(pre)
    try:
        (x,) = r.run_case(case)
    finally:
        h.remove()
    c = x.content
    assert [s["failure"] for s in c["settlement"]] == ["runtime_exception", None, "runtime_exception", "runtime_exception"]
    assert [s["successful"] for s in c["sequences"]] == [False, True, False, False]
    assert "trace" in c["sequences"][1] and "trace" not in c["sequences"][0]
    assert c["verification"]["execution"] == [] and c["interruption"]["class"] == "runtime_exception"
    assert not r.successful(case)                                  # a case needs all its rows
    assert r.establish(case, 1).facts.processed_generated == 15
    with pytest.raises(SafetyGateError, match="no completed durable result"):
        r.establish(case, 0)
    with pytest.raises(CampaignRefused):
        r.run_case(case)


# -- G: evidence integrity ---------------------------------------------------------------------------------------------------------------


@pytest.fixture
def executed(campaign):
    cases = [NAT, "cache-free-tv1-ari-1", "complete-causal-tv1-ari-1"]
    r = campaign.execution("main", cases)
    r.run_case(NAT)
    return r


def test_a_changed_capture_is_found_in_the_same_forward(campaign, monkeypatch):
    """The production observer stores another row than the model computed; the validator saw the real one."""
    from selfcorr.activations.store.sink import StorageBackedCaptureSink as Sink

    r, stage, count = campaign.execution("main", [NAT]), Sink.stage, [0]

    def other(self, forward_id, coord, source, nbytes):
        count[0] += 1
        return stage(self, forward_id, coord, source + 1 if count[0] == 30 else source, nbytes)

    monkeypatch.setattr(Sink, "stage", other)
    (x,) = r.run_case(NAT)
    c = x.content
    assert c["verification"]["store"]["status"] == "fail" and c["settlement"][0]["failure"] == "integrity"
    assert not c["sequences"][0]["successful"] and not r.successful(NAT)
    with pytest.raises(CampaignRefused):
        r.run_case(NAT)


def test_a_corrupted_store_is_a_failure_and_never_filled_from_a_reference(executed):
    r = executed
    shard = r.store.shard_path(r.store.published_shards()[0])
    raw = bytearray(shard.read_bytes())
    raw[-100] ^= 1
    os.chmod(shard, 0o600)
    shard.write_bytes(bytes(raw))
    try:
        (x,) = r.run_case("cache-free-tv1-ari-1")
    except X.OperationFailed as e:
        assert e.failure in ("checksum_failure", "storage_write_failure", "integrity")
        return
    c = x.content
    assert any("storage" in b and "failed" in b for b in c["blockers"]) and not c["sequences"][0]["successful"]


def test_a_missing_original_stays_missing(executed, monkeypatch):
    r = executed
    e = r.establish(NAT, 0)
    cut = e._replace(kept=[i for i in e.kept if i != 30])
    monkeypatch.setattr(r, "establish", lambda *a, **k: cut)
    (x,) = r.run_case("cache-free-tv1-ari-1")
    b = x.content["blockers"]
    assert any("30" in p and "missing" in p for p in b) and not x.content["sequences"][0]["successful"]
    assert not r.successful("cache-free-tv1-ari-1")


def test_a_reference_of_a_wrong_layer_or_other_ids_blocks(executed, monkeypatch):
    r = executed
    real = X.bounded_forward

    def swapped(model, ids, positions, **k):
        s = real(model, ids, positions, **k)
        return s._replace(blocks={**s.blocks, 1: s.blocks[2].clone()})

    monkeypatch.setattr(X, "bounded_forward", swapped)
    (x,) = r.run_case("cache-free-tv1-ari-1")
    c = x.content
    assert c["comparisons"]["A-B"]["zones"]["fail"] and c["comparisons"]["A-C"]["zones"]["fail"]
    assert not c["comparisons"]["B-C"]["zones"]["fail"]            # both references are wrong alike: one pair hides nothing
    assert c["blockers"] and not c["sequences"][0]["successful"]


def test_a_failed_reference_is_not_stored_and_not_reused(executed, monkeypatch):
    r = executed
    real, calls = X.bounded_forward, []

    def failing(model, ids, positions, **k):
        calls.append(len(ids))
        if len(calls) == 3:
            raise RuntimeError("reference failed")
        return real(model, ids, positions, **k)

    monkeypatch.setattr(X, "bounded_forward", failing)
    fails(lambda: r.run_case("cache-free-tv1-ari-1"), "runtime_exception")
    assert len(list(r.ledger.campaign_root.glob("reference-*.json"))) == 2
    e = r.establish(NAT, 0)
    ids = e.facts.logical_ids[:calls[2]]
    assert r.references.record(r.identity(ids, "isolated_prefix", "x")) is None
    # complete identities only: another configuration, method or environment is other work
    ids = e.facts.logical_ids[:calls[0]]
    mine = r.identity(ids, "isolated_prefix", "x")
    assert r.references.record(mine) is not None
    for k, v in (("configuration_sha256", "1" * 64), ("attention", "eager"), ("dtype", "bfloat16"),
                 ("tokenizer_files_sha256", "1" * 64)):
        assert r.references.record(mine.model_copy(update={k: v})) is None
    with pytest.raises(SafetyGateError, match="unknown"):
        r.references.record(mine.model_copy(update={"configuration_sha256": None}))


def test_a_changed_reference_file_is_refused(executed):
    r = executed
    r.run_case("cache-free-tv1-ari-1")
    e = r.establish(NAT, 0)
    ids = e.facts.logical_ids[:len(e.facts.prompt_ids) + 1]
    name = r.identity(ids, "isolated_prefix", "x")
    p = r.references.root / f"{r.references.record(name)['sha256']}.safetensors"
    raw = bytearray(p.read_bytes())
    raw[-1] ^= 1
    p.write_bytes(bytes(raw))
    with pytest.raises(SchemaError, match="not the recorded one"):
        r.references.state(name, len(ids) - 1)


def test_a_runner_is_bound_to_its_document(campaign):
    import dataclasses

    document, authority = campaign.signed("main", [NAT])
    ledger = campaign.ledger(authority)
    kw = dict(authority=authority, document=document, observed=campaign.observe(authority), manifest=campaign.manifest,
              plan=campaign.plan, work=campaign.work, ledger=ledger, model_dir=campaign.model_dir,
              architecture=campaign.architecture, tokenizer=campaign.tokenizer.tokenizer,
              assignments=campaign.assignments(document), limits=campaign.limits, storage_config=campaign.storage_config,
              store=campaign.store, results=campaign.root / "results", monitor=campaign.provider)
    more = campaign.limits.model_copy(update={"base_seconds": 10_000})
    for wrong in (dict(limits=more), dict(authority=None), dict(observed=None),
                  dict(storage_config=dataclasses.replace(campaign.storage_config, block_rows=5))):
        with pytest.raises(SafetyGateError):
            X.TechnicalRunner(**{**kw, **wrong})
    with pytest.raises(SafetyGateError, match="planned for blocks"):
        X.TechnicalRunner(**kw, supplement=campaign.supplement.model_copy(update={"block_rows": 7}))
    assert ledger.report()["events"] == 0                          # refused before any machine time was reserved
    with pytest.raises(SafetyGateError, match="architecture"):
        X.TechnicalRunner(**{**kw, "architecture": {**campaign.architecture, "hidden_size": 8}})
    assert ledger.report()["events"] == 2 and ledger.overhead.gpu_seconds == 0       # reserved, and settled as used


def test_loading_and_idle_time_are_charged_and_bounded(campaign):
    p = campaign.provider
    r = campaign.execution("main", [NAT, "natural-tv1-alg-1"])
    assert r.ledger.overhead.gpu_seconds == 300
    p.seconds += 100
    r.run_case(NAT)
    p.seconds += 205
    with pytest.raises(X.ExecutionStopped, match="outside its operations"):
        r.run_case("natural-tv1-alg-1")
    assert not r.ledger.open_operations()
    r.close()
    assert 305 >= r.ledger.overhead.gpu_seconds > 300 and r.ledger.overhead.money_minor_units >= 8


def test_later_runs_measure_exactly_their_profile(campaign):
    """Run 0 is the evidence run; what follows it is a timing sample without the validator and, where planned, without
    storage or capture (H13)."""
    cases = ["batch-cal-512-b1", "batch-cal-512-b1-inference"]
    r = campaign.execution("main", cases, origin=FEED, workload=Workload(
        natural_prompt_tokens=0, controlled_context_tokens=384, generated_positions=128, allocated_context=512))
    r._unmet = lambda name: []
    (a,), (b,), (c,) = r.run_case(cases[0], 0), r.run_case(cases[0], 1), r.run_case(cases[1], 1)
    seen = [(x.content["verification"]["observed"], x.content["verification"]["durable"], "capture" in x.content["sequences"][0])
            for x in (a, b, c)]
    assert seen == [(True, True, True), (False, False, True), (False, False, False)]
    assert a.content["sequences"][0]["binding"]["warmup"] and a.content["facts"][0]["emitted"] == b.content["facts"][0]["emitted"]
    unit = r.assignments.controlled(cases[0], 0)[0][0].unit
    assert unit.unit_id != r.assignments.controlled(cases[0], 1)[0][0].unit.unit_id


def test_bf16_with_asynchronous_storage_reports_what_it_finds(tmp_path):
    """The same path in the planned precision. A value in the middle zone stays a finding: it blocks and is not renamed."""
    import dataclasses

    w = W.SyntheticCampaign(tmp_path / "w", dtype="bfloat16")
    w.storage_config = dataclasses.replace(w.storage_config, writer="async", transfer="simulated_async")
    cases = ["natural-tv1-alg-1", "cache-free-tv1-alg-1", "complete-causal-tv1-alg-1"]
    r = w.execution("main", cases)
    (n,), (x,) = r.run_case(cases[0]), r.run_case(cases[1])
    assert n.content["verification"]["store"]["status"] == "pass" and n.content["sequences"][0]["successful"]
    c = x.content
    zones = {k: v["zones"] for k, v in c["comparisons"].items()}
    assert zones["B-C"]["investigate"] and not any(z["fail"] or z["undefined"] for z in zones.values())
    assert any("investigate" in b for b in c["blockers"]) and not c["sequences"][0]["successful"]
    assert c["evidence"]["coverage"]["status"] != "complete" and not r.successful(cases[1])
    r.close()


# -- what TV-I2.3 receives ------------------------------------------------------------------------------------------------------


def test_consumption_is_kept_by_kind_and_timings_are_never_added(smoke):
    r = smoke.runners[0]
    (n,), (x,) = r.successful("natural-tv1-ari-1"), r.successful("cache-free-tv1-ari-1")
    a, b = n.content["accounting"], x.content["accounting"]
    work = {w["kind"]: w["value"] for w in a["work"]}
    f = n.content["facts"][0]
    assert work["natural_prompt_tokens"] == len(f["prompt"]) and work["sampled_tokens"] == len(f["emitted"])
    assert work["dense_capture_bytes"] == 4 * (len(f["emitted"]) - 1) * r.hidden * r.element
    assert work["retained_bytes"] == sum(a["growth_bytes"].values()) > 0 and a["observed_metadata_bytes"] > 0
    assert a["metadata_bound"] is None and a["device_peak_bytes"] is None       # unknown stays unknown
    refs = {w["kind"]: w["value"] for w in b["work"]}
    assert refs["reference_forwards"] == sum(s["references"][0] for s in x.content["settlement"]) and "sampled_tokens" not in refs
    (p,) = smoke.runners[0].successful("prefill-tv1-ari-1")
    more = {w["kind"]: w["value"] for w in p.content["accounting"]["work"]}
    assert more["dense_capture_bytes"] == 4 * (len(f["prompt"]) + p.content["facts"][0]["emitted"].__len__() - 1) * r.hidden * r.element
    t = n.content["timing_seconds"]
    assert {"prefill", "decode", "capture", "device_to_host_transfer", "compression", "storage", "end_to_end_generation"} <= set(t)
    assert all(v is None or v >= 0 for k, v in t.items() if k != "note") and "never added" in t["note"]
    session = next((r.results.root.parent / "sessions").glob("*smoke.json"))
    assert {"initialization_seconds", "idle_seconds", "end_to_end_seconds"} <= set(json.loads(session.read_text()))
    assert r.findings() == []


def test_every_failure_and_open_question_becomes_one_blocking_incident(campaign, monkeypatch):
    from selfcorr.contracts.operation_readiness import GateEvidence
    from selfcorr.validation.technical.records import TechnicalIncident, incident_state

    names = [NAT, "cache-free-tv1-ari-1", "complete-causal-tv1-ari-1", "natural-tv1-alg-1"]
    r = campaign.execution("main", names)
    r.run_case(NAT)
    h = r.model.register_forward_pre_hook(lambda m, a: (_ for _ in ()).throw(RuntimeError("unknown")))
    try:
        fails(lambda: r.run_case(names[3]), "runtime_exception")
    finally:
        h.remove()
    e, honest = r.establish(NAT, 0), r.establish
    monkeypatch.setattr(r, "establish", lambda *a, **k: e._replace(kept=[i for i in e.kept if i != 30]))
    r.run_case(names[1])
    monkeypatch.setattr(r, "establish", honest)
    found = r.findings()
    assert [(f.incident.category, f.incident.disposition) for f in found] == [("F5", "failure"), ("F11", "incomplete")]
    assert found[1].incident.coordinates[0].position == 30
    assert found == r.findings() and all(f.incident.blocks for f in found)      # derived, so the same again
    assert found[0].evidence.status == "failed" and found[0].incident.failed_evidence_id == found[0].evidence.evidence_id
    assert found[1].evidence is None
    r.close()
    root = r.results.root.parent / "incidents"
    assert len(list(root.glob("tinc_*.json"))) == 2 and len(list(root.glob("gev_*.json"))) == 1
    again = [TechnicalIncident.model_validate(json.loads(p.read_text(encoding="utf-8"))) for p in root.glob("tinc_*.json")]
    assert {i.incident_id for i in again} == {f.incident.incident_id for f in found}
    assert GateEvidence.model_validate(json.loads(next(root.glob("gev_*.json")).read_text(encoding="utf-8"))) == found[0].evidence
    assert callable(incident_state)                                 # the only place that answers whether one is settled
