"""TV-I2.2: attempts to obtain work, retries, reuse or evidence that nobody approved (review list of the increment)."""

from __future__ import annotations

import json
import threading

import pytest

pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.errors import SafetyGateError, SchemaError
from selfcorr.testing import tv_execution_world as W
from selfcorr.testing.m8_authorization import revoke
from selfcorr.validation.technical import runner as X
from selfcorr.validation.technical.campaign_ledger import CampaignRefused
from selfcorr.validation.technical.work import RealizedSequence

NAT, REF = "natural-tv1-ari-1", "cache-free-tv1-ari-1"
SCOPE = [NAT, REF, "complete-causal-tv1-ari-1", "natural-tv1-alg-1"]


@pytest.fixture
def w(tmp_path):
    return W.SyntheticCampaign(tmp_path / "w", dtype="float32")


@pytest.fixture
def r(w):
    return w.execution("main", SCOPE)


def hooks(model):
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())


def test_changing_a_frozen_record_in_place_stops_all_work(w, r):
    case = r.cases[NAT]
    for box, key, value in ((case.settings, "batch", 9), (w.manifest.sampling, "temperature", 9.0)):
        old = box.get(key)
        box[key] = value
        try:
            with pytest.raises((SafetyGateError, SchemaError, CampaignRefused)):
                r.run_case(NAT)
        finally:
            if old is None:
                del box[key]
            else:
                box[key] = old
    assert r.ledger.report()["attempts"] == 0
    r.run_case(NAT)


def test_an_approval_that_ends_between_operations_ends_the_work(w, r):
    r.run_case(NAT)
    before = r.ledger.report()["attempts"]
    revoke(w.trust, executions=["exec-main"])
    for c in (REF, "natural-tv1-alg-1"):
        with pytest.raises(SafetyGateError):
            r.run_case(c)
    assert r.ledger.report()["attempts"] == before
    r.close()                                                       # what was used is still accounted for


def test_an_approval_that_ends_during_an_operation_ends_it(w, r):
    count = [0]

    def pre(m, a):
        count[0] += 1
        if count[0] == 6:
            revoke(w.trust, executions=["exec-main"])
            w.provider.seconds += 6

    h = r.model.register_forward_pre_hook(pre)
    try:
        with pytest.raises(X.OperationFailed) as e:
            r.run_case(NAT)
    finally:
        h.remove()
    assert e.value.failure not in ("hardware_fault", "process_interrupted", "infrastructure_timeout")
    assert count[0] < 12 and not r.ledger.open_operations()


@pytest.mark.parametrize("change", [
    dict(boundaries=(("block_transition", ()), ("shard_transition", ()))), dict(processed=30), dict(boundaries=()),
    dict(events=(("batch_compaction", (5,)),)), dict(boundaries=(("block_transition", (4, 4, 99)), ("shard_transition", ())))])
def test_fabricated_boundaries_give_no_reference_work_and_no_success(w, r, change, monkeypatch):
    r.run_case(NAT)
    real = r.realized(r.establish(NAT, 0), REF)
    calls = [0]

    def forged(self, e, case_id, *, cap=None):                      # the first answer is forged, the check asks again
        calls[0] += 1
        true = honest(self, e, case_id, cap=cap)
        return RealizedSequence.model_construct(**{**dict(true), **change}) if calls[0] <= 2 else true

    honest = X.TechnicalRunner.realized
    monkeypatch.setattr(X.TechnicalRunner, "realized", forged)
    try:
        (x,) = r.run_case(REF)
    except (SafetyGateError, SchemaError, CampaignRefused, KeyError, ValueError):
        assert not r.successful(REF)
        return
    assert not x.content["sequences"][0]["successful"] and not r.successful(REF) and real.boundaries


def test_a_failed_publication_after_execution_is_no_success_and_no_retry(r, monkeypatch):
    def broken(key, sha256, size):
        raise OSError("disk full")

    monkeypatch.setattr(r.results, "publish", broken)
    with pytest.raises(OSError):
        r.run_case(NAT)
    monkeypatch.undo()
    (op,) = r.ledger.open_operations()                              # the reservation stays until the outcome is known
    assert r.results.read(op.key) is None and not r.successful(NAT)
    with pytest.raises(CampaignRefused):
        r.run_case(NAT)
    assert hooks(r.model) == 0


@pytest.mark.parametrize("writer", ["sync", "async"])
def test_cancellation_while_writes_are_pending_leaves_nothing_running(w, writer):
    import dataclasses

    w.storage_config = dataclasses.replace(w.storage_config, writer=writer)
    r = w.execution("cancel", SCOPE)
    before, count = threading.active_count(), [0]
    r.run_case("natural-tv1-alg-1")
    assert threading.active_count() == before                       # neither does a normal end

    def pre(m, a):
        count[0] += 1
        if count[0] == 14:
            raise KeyboardInterrupt

    h = r.model.register_forward_pre_hook(pre)
    try:
        with pytest.raises(KeyboardInterrupt):
            r.run_case(NAT)
    finally:
        h.remove()
    assert hooks(r.model) == 0 and len(r.ledger.open_operations()) == 1
    for t in threading.enumerate():
        if t is not threading.main_thread() and not t.daemon:
            t.join(5)
    assert threading.active_count() <= before
    r.ledger._session = None
    again = w.execution("cancel", SCOPE, take_over="cancelled by the operator")
    assert list(again.recover().values()) == ["failed: runtime_exception"]
    with pytest.raises(CampaignRefused):
        again.run_case(NAT)


def test_an_owner_stop_is_never_followed_by_a_retry(w, r):
    def pre(m, a):
        (r.ledger.campaign_root / "owner-stop").touch()
        w.provider.seconds += 6
        w.provider.report("hardware_fault")

    h = r.model.register_forward_pre_hook(pre)
    try:
        with pytest.raises(X.OperationFailed) as e:
            r.run_case(NAT)
    finally:
        h.remove()
    assert e.value.failure == "owner_stop"
    (r.ledger.campaign_root / "owner-stop").unlink()
    with pytest.raises(CampaignRefused):
        r.run_case(NAT)


def test_a_partial_calibration_or_supplement_is_not_successful(w, r, monkeypatch):
    s, cal = w.supplement, w.calibration

    def fake(case_ids):
        rows = [{"case_id": c, "sequence_index": i, "successful": True} for c, i in case_ids]
        monkeypatch.setattr(r, "_evidence", lambda c, run: [("k", type("R", (), {"content": {"sequences": rows}})())])

    fake([(s.supplement_id, 0)])
    assert r.successful(s.supplement_id) == []                      # the feed alone; its regimes were not judged
    fake([(s.supplement_id, 0), *((f"{s.supplement_id}@{c}", 0) for c in s.assigned_caps)])
    assert r.successful(s.supplement_id)
    fake([(cal.calibration_id, 0)])
    assert r.successful(cal.calibration_id) == []
    fake([(cal.calibration_id, i) for i in range(len(cal.sequences))])
    assert r.successful(cal.calibration_id)
    fake([("no-such-case", 0)])
    assert r.successful("no-such-case") == []


def test_tensors_of_a_killed_process_do_not_block_the_reference(w, monkeypatch):
    """The process ended between a reference's tensors and its completion, and the next forward is not bit-identical."""
    class Killed(BaseException):
        pass

    def fault(name):
        if name == "before_reference":
            w.provider.seconds += 1
            w.provider.report("process_interrupted")
            raise Killed

    r = w.execution("main", SCOPE, ledger_fault=fault)
    r.run_case(NAT)
    with pytest.raises(Killed):
        r.run_case(REF)
    r.ledger._session = None
    (left,) = r.references.root.glob("*.safetensors")
    again = w.execution("main", SCOPE, take_over="test")
    assert list(again.recover().values()) == ["failed: process_interrupted"]
    e = again.establish(NAT, 0)
    p0, real = len(e.facts.prompt_ids), X.bounded_forward
    name = again.identity(e.facts.logical_ids[:p0 + 1], "isolated_prefix", "x")
    assert again.references.record(name) is None

    def other_bits(*a, **k):
        s = real(*a, **k)
        return s._replace(logits=s.logits * (1 + 1e-6))

    monkeypatch.setattr(X, "bounded_forward", other_bits)
    (x,) = again.run_case(REF)
    assert x.content["reused_forwards"] == 0
    assert again.references.state(name, p0) is not None and left.exists()
    assert again.references.record(name)["sha256"] != left.stem


@pytest.mark.parametrize("renamed", [False, True])
def test_a_result_copied_from_another_operation_is_not_taken_over(w, r, renamed):
    r.run_case(NAT)
    (key, _), = r.settled(NAT)

    class Killed(BaseException):
        pass

    def fault(name):
        if name == "admitted":
            raise Killed

    r._fault = fault
    with pytest.raises(Killed):
        r.run_case("natural-tv1-alg-1")
    (op,) = r.ledger.open_operations()
    r.ledger._session = None
    d = r.results.directory(op.key)
    d.mkdir(parents=True)
    data = json.loads((r.results.directory(key) / "result.json").read_text(encoding="utf-8"))
    again = w.execution("main", SCOPE, take_over="test")
    (d / "result.json").write_text(json.dumps({**data, "operation": op.key} if renamed else data), encoding="utf-8")
    assert again.recover() == {op.key: "failed: runtime_exception (a result without a commitment was not used)"}
    assert not again.successful("natural-tv1-alg-1") and again.successful(NAT)
    assert again.ledger.history()[-1]["amounts"]["gpu_seconds"] == op.attempts[0].reserved.gpu_seconds
    with pytest.raises(CampaignRefused):
        again.run_case("natural-tv1-alg-1")


def test_equal_reference_work_is_charged_once(r):
    r.run_case(NAT)
    r.run_case(REF)
    first = r.ledger.references_charged
    with pytest.raises(CampaignRefused):
        r.run_case(REF)
    with pytest.raises(CampaignRefused):
        r.run_case("complete-causal-tv1-ari-1") if r.cases["complete-causal-tv1-ari-1"].group == "cache_free" else r.run_case(NAT)
    assert r.ledger.references_charged == first and hooks(r.model) == 0


def test_a_capture_that_stays_in_memory_fits_the_approved_memory(tmp_path):
    from selfcorr.validation.technical.execution import Workload

    w = W.SyntheticCampaign(tmp_path / "w", dtype="float32", limits=W.LIMITS.model_copy(update={"host_memory_bytes": 100_000}))
    case = "batch-cal-512-b1"
    r = w.execution("memory", [case], origin="controlled_incremental_feed", workload=Workload(
        natural_prompt_tokens=0, controlled_context_tokens=384, generated_positions=128, allocated_context=512))
    r._unmet = lambda name: []
    with pytest.raises(SafetyGateError, match="activations in host memory"):
        r.run_case(case, 1)                                         # synchronous capture without a store
    assert r.ledger.report()["attempts"] == 0                       # refused before anything was reserved
