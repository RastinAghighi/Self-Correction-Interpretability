"""TV-I2.2.1, R2-R5 at the campaign ledger: commitments, provenance of realized facts, attribution of interruptions and
their single observation. No model runs here."""

import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.storage.ids import content_digest  # noqa: E402
from selfcorr.testing import tv_execution_world as W  # noqa: E402
from selfcorr.validation.technical.budget import Amounts  # noqa: E402
from selfcorr.validation.technical.campaign_ledger import (NONE, CampaignRefused, UnitRequest, UnitResult,  # noqa: E402
                                                           record_bytes)
from selfcorr.validation.technical.reference import ReferenceWork  # noqa: E402
from selfcorr.validation.technical.work import RealizedSequence  # noqa: E402

A, B, C = "natural-tv1-ari-1", "natural-tv1-alg-1", "natural-tv1-num-1"
REF = "cache-free-tv1-ari-1"
SCOPE = [A, B, C, REF, "complete-causal-tv1-ari-1"]
BOUND = Amounts(generated_tokens=32, storage_bytes=1 << 20, gpu_seconds=60, external_calls=0, money_minor_units=10)
USED = Amounts(generated_tokens=20, storage_bytes=1000, gpu_seconds=5, external_calls=0, money_minor_units=1)
SHA = "a" * 64


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return W.SyntheticCampaign(tmp_path_factory.mktemp("base"), dtype="float32")


@pytest.fixture
def w(base, tmp_path):
    return base.fresh(tmp_path)


class Session:
    def __init__(self, w, name="main", take_over=None, fault=None):
        self.w = w
        self.document, authority = w.signed(name, SCOPE)
        self.plans = w.assignments(self.document)
        self.ledger = w.ledger(authority, take_over=take_over, fault=fault)
        self.root = self.ledger.campaign_root

    def admit(self, *cases, bound=BOUND):
        return self.ledger.admit([UnitRequest(self.plans.natural(c)[0].unit, bound) for c in cases],
                                 execution_plan_sha256=self.document.binding_sha256)

    def record(self, op, out=None, **kw):
        return self.ledger.commitment(op, out or [UnitResult("completed", USED)] * len(op.attempts),
                                      **{"result_sha256": SHA, "result_bytes": 10, **kw})

    def next(self, case):
        return self.ledger.next_step(self.plans.natural(case)[0].unit)

    def end(self):
        self.ledger._session = None


def failed(kind, sha=SHA):
    return UnitResult("failed", USED, failure=kind, failure_evidence_sha256=sha)


def facts(attempt, **over):
    slot = attempt.unit.slot
    return {"attempt_id": attempt.attempt_id, "case_id": slot.case_id, "run_index": 0, "sequence_index": 0,
            "sequence_id": attempt.attempt_id, "prompt_tokens": 1, "prompt_sha256": "1" * 64, "emitted_tokens": 32,
            "emitted_sha256": "2" * 64, "processed": 31, "logical_sha256": "3" * 64, "cap": 32, "standard_boundary": 32,
            "termination": "max_new_tokens", "capture_id": "cap", "events": [],
            "boundaries": [["block_transition", [4, 8, 12]], ["shard_transition", []]], **over}


# -- R2: commitments ----------------------------------------------------------------------------------------------------------------


def test_nothing_is_complete_without_the_commitment_of_its_execution(w):
    s = Session(w)
    op = s.admit(A)
    done = [UnitResult("completed", USED)]
    for sha in (None, SHA):
        with pytest.raises(CampaignRefused, match="committed to no result"):
            s.ledger.settle_operation(op, done, evidence="x", result_sha256=sha)
    with pytest.raises(CampaignRefused, match="committed to no result"):         # nor does a failure release anything
        s.ledger.settle_operation(op, [failed("numerical")], evidence="x")
    s.ledger.commit(op, s.record(op))
    s.ledger.commit(op, s.record(op))                              # the same again, at another time, changes nothing
    assert len(list(s.ledger.root.glob("commit-*.json"))) == 1
    for wrong in (dict(result_sha256="b" * 64), dict(result_sha256=None)):
        with pytest.raises(CampaignRefused, match="another outcome"):
            s.ledger.settle_operation(op, done, evidence="x", **wrong)
    for other in (UnitResult("completed", USED.model_copy(update={"storage_bytes": 1})), failed("numerical")):
        with pytest.raises(CampaignRefused, match="another outcome"):
            s.ledger.settle_operation(op, [other], evidence="x", result_sha256=SHA)
    assert s.ledger.evidence_of(SHA) is None                       # committed is not yet settled
    s.ledger.settle_operation(op, done, evidence="x", result_sha256=SHA)
    s.ledger.settle_operation(op, done, evidence="x", result_sha256=SHA)
    assert s.ledger.evidence_of(SHA)["key"] == op.key and s.ledger.report()["primary"]["charged"]["gpu_seconds"] == 5


@pytest.mark.parametrize("change", [
    dict(key="op-" + "0" * 24), dict(execution_id="exec-other"), dict(campaign_id="other"), dict(number=9), dict(session=7),
    dict(execution_plan_sha256="0" * 64), dict(reservation_sha256="0" * 64), dict(result={"sha256": "x", "bytes": 1}),
    dict(result={"sha256": SHA, "bytes": None}), dict(settlement=[]), dict(format="tv-commitment/0"), "reorder", "transient",
    "forged fact", "fact of a failed unit"], ids=str)
def test_a_commitment_binds_exactly_its_reservation(w, change):
    s = Session(w)
    op = s.admit(A, B)
    d = s.record(op)
    if change == "reorder":
        d["settlement"].reverse()
    elif change == "transient":
        d = s.record(op, [failed("hardware_fault"), UnitResult("completed", USED)])
    elif change == "forged fact":
        d["sequences"] = [facts(op.attempts[0], case_id=B)]
    elif change == "fact of a failed unit":
        d = s.record(op, [failed("numerical"), UnitResult("completed", USED)], sequences=[facts(op.attempts[0])])
    else:
        d |= change
    with pytest.raises(CampaignRefused):
        s.ledger.commit(op, d)
    assert not list(s.ledger.root.glob("commit-*"))


@pytest.mark.parametrize("over", [dict(processed=30), dict(emitted_tokens=33, processed=32), dict(termination="stopped"),
                                  dict(emitted_tokens=20, processed=19), dict(extra=1), dict(run_index=1),
                                  dict(boundaries=[["block_transition", [31]], ["shard_transition", []]]),
                                  dict(boundaries=[["block_transition", [8, 4]], ["shard_transition", []]]),
                                  dict(boundaries=[["block_transition", [4]]])], ids=str)
def test_impossible_facts_of_a_sequence_are_not_committed(w, over):
    s = Session(w)
    op = s.admit(A)
    with pytest.raises(CampaignRefused):
        s.ledger.commit(op, s.record(op, sequences=[facts(op.attempts[0], **over)]))


def test_only_the_executing_session_commits(w):
    s = Session(w)
    op = s.admit(A)
    d = s.record(op)
    s.end()
    later = Session(w, take_over="test")
    for record in (d, later.record(op)):
        with pytest.raises(CampaignRefused, match="only the session that executed|no commitment to this operation"):
            later.ledger.commit(op, record)
    with pytest.raises(CampaignRefused, match="nobody committed"):
        later.ledger.recover(op, SHA)
    assert later.ledger.recover(op)[0].state == "failed"


@pytest.mark.parametrize("damage", ["result", "outcome", "facts", "removed", "number"])
def test_an_altered_or_withheld_commitment_stops_the_campaign(w, damage):
    s = Session(w)
    op = s.admit(A)
    s.ledger.commit(op, s.record(op, sequences=[facts(op.attempts[0])]))
    s.ledger.settle_operation(op, [UnitResult("completed", USED)], evidence="x", result_sha256=SHA)
    s.ledger.close()
    (p,) = s.ledger.root.glob("commit-*.json")
    d = json.loads(p.read_text())
    if damage == "result":
        d["result"]["sha256"] = "b" * 64
    elif damage == "outcome":
        d["settlement"][0]["consumed"]["gpu_seconds"] = 1
    elif damage == "facts":
        d["sequences"][0]["prompt_sha256"] = "9" * 64
    if damage in ("removed", "number"):
        p.rename(p.with_name("commit-000009.json" if damage == "number" else "kept.json"))
    else:
        p.write_text(json.dumps(d))
    with pytest.raises(CampaignRefused):
        Session(w)


def test_a_settlement_from_before_commitments_keeps_its_charge_and_proves_nothing(w):
    """TV-I2.2 wrote no commitment. Its record is read as what it is."""
    s = Session(w)
    op = s.admit(A)
    s.ledger.commit(op, s.record(op))
    s.ledger.settle_operation(op, [UnitResult("completed", USED)], evidence="x", result_sha256=SHA)
    s.ledger.close()
    (c,), (p,) = s.ledger.root.glob("commit-*.json"), s.ledger.root.glob("settle-*.json")
    c.unlink()
    d = json.loads(p.read_text())
    del d["detail"]["commitment_sha256"]
    p.write_text(json.dumps(d))
    event = sorted(s.root.glob("event-*.json"))[-1]
    from selfcorr.validation.technical.campaign_ledger import _sha

    event.write_text(json.dumps({**json.loads(event.read_text()), "sha256": _sha(d)}))
    again = Session(w)
    r = again.ledger.report()
    assert r["primary"]["charged"]["gpu_seconds"] == 5 and r["results_without_commitment"] == 1
    assert again.ledger.evidence_of(SHA) is None
    with pytest.raises(CampaignRefused):
        again.admit(A)                                             # and it is not repeated either


@pytest.mark.parametrize("point", ["before_commit", "after_commit", "before_settle", "after_settle"])
def test_a_process_may_end_around_the_commitment_and_the_settlement(w, point):
    def fault(name):
        if name == point:
            raise W.Killed

    s = Session(w, fault=fault)
    op = s.admit(A)
    with pytest.raises(W.Killed):
        s.ledger.commit(op, s.record(op))
        s.ledger.settle_operation(op, [UnitResult("completed", USED)], evidence="x", result_sha256=SHA)
    s.end()
    later = Session(w, take_over="test")
    if point == "after_settle":
        assert later.ledger.open_operations() == []
    else:
        assert later.ledger.open_operations() == [op]
        committed = point != "before_commit"
        done = later.ledger.recover(op, SHA if committed else None)
        assert done[0].state == ("completed" if committed else "failed")
    assert later.ledger.report()["primary"]["charged"]["gpu_seconds"] == (60 if point == "before_commit" else 5)
    assert (later.ledger.evidence_of(SHA) is not None) == (point != "before_commit")


def test_the_closing_records_are_at_most_as_long_as_computed(w):
    s = Session(w)
    op = s.admit(A, B, C)
    out = [UnitResult("completed", USED), failed("numerical"), UnitResult("completed", USED)]
    d = s.record(op, out, sequences=[facts(op.attempts[0])], result_bytes=10**17)
    commitment, settlement = s.ledger.closing_bytes(op, d)
    mark = s.ledger.recorded_bytes
    s.ledger.commit(op, d)
    (p,) = s.ledger.root.glob("commit-*.json")
    assert p.stat().st_size == record_bytes(d) == commitment == s.ledger.recorded_bytes - mark
    s.ledger.settle_operation(op, out, evidence=f"result {SHA}", result_sha256=SHA)
    n = json.loads(p.read_text())["number"]
    files = [s.ledger.root / f"settle-{n:06d}.json", sorted(s.root.glob("event-*.json"))[-1]]
    actual = sum(x.stat().st_size for x in files)                  # direct byte count of the written files
    assert s.ledger.recorded_bytes - mark - commitment == actual <= settlement <= actual + 40


# -- R3: realized facts ---------------------------------------------------------------------------------------------------------------


def real(w, **over):
    return RealizedSequence(**{**dict(case_id=REF, sequence_index=0, sequence_id="tv1-ari-1", seed=w.manifest.checkpoint_seed,
                                      cap=32, processed=31, boundaries=(("block_transition", (4, 8, 12)), ("shard_transition", ()))),
                               **over})


def ask(s, established_by, realized):
    unit = s.plans.reference(case_id=REF, method="isolated_prefix", ids=(1, 2), planned_by=s.w.plan.plan_sha256, coordinate=0)
    return s.ledger.admit([UnitRequest(unit, BOUND.model_copy(update={"generated_tokens": 0}), ReferenceWork(1, 2))],
                          execution_plan_sha256=s.document.binding_sha256, realized=[realized], established_by=established_by)


def generated(s, case, sha, out=None, **over):
    op = s.admit(case)
    out = out or [UnitResult("completed", USED)]
    s.ledger.commit(op, s.record(op, out, result_sha256=sha, sequences=[
        facts(op.attempts[0], **over)] if out[0].state == "completed" else []))
    s.ledger.settle_operation(op, out, evidence="x", result_sha256=sha)


def test_realized_facts_are_those_of_the_generating_execution(w):
    s = Session(w)
    generated(s, A, SHA)
    generated(s, B, "b" * 64)
    for sha in (None, "c" * 64, "b" * 64):                         # none, unknown, a valid result of another question
        with pytest.raises(CampaignRefused):
            ask(s, sha, real(w))
    for wrong in (dict(processed=30), dict(cap=31, processed=30), dict(boundaries=(("block_transition", (4, 8)), ("shard_transition", ()))),
                  dict(events=(("row_change", (3,)),)), dict(sequence_index=1), dict(seed=1)):
        with pytest.raises((CampaignRefused, ValueError)):
            ask(s, SHA, real(w, **wrong))
    assert ask(s, SHA, real(w))
    s.end()
    assert Session(w, take_over="test").ledger.open_operations()   # verified again from the records


@pytest.mark.parametrize("how", ["failed", "uncaptured", "ended early"])
def test_a_result_that_did_not_generate_it_establishes_nothing(w, how):
    s = Session(w)
    kw = {"failed": dict(out=[failed("numerical")]), "uncaptured": dict(capture_id=None), "ended early": dict(
        emitted_tokens=20, processed=19, termination="eos")}[how]
    generated(s, A, SHA, **kw)
    with pytest.raises(CampaignRefused):
        ask(s, SHA, real(w))


def test_a_reservation_with_other_realized_facts_is_found_on_reload(w):
    from selfcorr.validation.technical.campaign_ledger import _sha

    s = Session(w)
    generated(s, A, SHA)
    ask(s, SHA, real(w))
    s.end()
    p = sorted(s.ledger.root.glob("reserve-*.json"))[-1]
    d = json.loads(p.read_text())
    d["detail"]["realized"][0]["boundaries"][0][1] = [4]
    p.write_text(json.dumps(d))
    e = sorted(s.root.glob("event-*.json"))[-1]
    e.write_text(json.dumps({**json.loads(e.read_text()), "sha256": _sha(d)}))      # even with a matching event
    with pytest.raises(CampaignRefused, match="storage boundaries"):
        Session(w, take_over="test")


# -- R3: completions of references --------------------------------------------------------------------------------------------------------


def test_a_reference_is_completed_by_its_own_running_unit(w):
    from selfcorr.validation.technical.reference import REFERENCE_ORIGIN, ReferenceIdentity

    s = Session(w)
    generated(s, A, SHA)
    op = ask(s, SHA, real(w))
    a = op.attempts[0]
    identity = ReferenceIdentity(
        input_binding="x", input_ids_sha256=a.unit.input_sha256, prefix_tokens=2, coordinate=1, method="isolated_prefix",
        model_files_sha256="1" * 64, tokenizer_files_sha256="2" * 64, configuration_sha256=a.unit.configuration_sha256,
        dtype="float32", attention="sdpa").model_dump(mode="json")
    key = content_digest({k: v for k, v in identity.items() if k != "input_binding"})
    good = {"origin": REFERENCE_ORIGIN, "identity": identity, "positions": [1], "sha256": SHA, "bytes": 5, "method": "isolated_prefix"}
    refused = [("tatt_" + "0" * 24, key, good), (a.attempt_id, "0" * 64, good)]
    refused += [(a.attempt_id, key, {**good, **x}) for x in (
        dict(method="complete_causal"), dict(positions=[0]), dict(positions=[0, 1]), dict(sha256="x"), dict(origin="original"),
        dict(identity={**identity, "prefix_tokens": 3}), dict(identity={**identity, "input_ids_sha256": "4" * 64}))]
    generation = s.admit(B).attempts[0].attempt_id
    for args in [*refused, (generation, key, good)]:
        with pytest.raises(CampaignRefused):
            s.ledger.commit_reference(*args)
    assert s.ledger.reference(key) is None
    s.ledger.commit_reference(a.attempt_id, key, good)
    assert s.ledger.reference(key)["operation"] == op.key
    with pytest.raises(CampaignRefused, match="exists"):
        s.ledger.commit_reference(a.attempt_id, key, good)
    s.end()
    later = Session(w, take_over="test")
    later.ledger.recover(op)                                       # the operation failed; the finished forward was charged and stays
    assert later.ledger.reference(key)["sha256"] == SHA
    p = s.root / f"reference-{key}.json"
    text = p.read_text()
    for change in (dict(attempt_id=generation), dict(positions=[0]), dict(campaign_id="x"), dict(method="complete_causal"),
                   dict(identity={**identity, "dtype": "bfloat16"})):
        p.write_text(json.dumps({**json.loads(text), **change}))
        with pytest.raises(CampaignRefused, match="contradicts"):
            later.ledger.reference(key)


# -- R4: which event explains which interruption ---------------------------------------------------------------------------------------


def interrupted(w, event=None, wait=5.0, late=0.0, stop=False, committed=None):
    """An operation of 60 reserved seconds whose process ended; ``event`` was reported after ``wait`` seconds and it is
    recovered ``late`` seconds after that."""
    s = Session(w)
    w.provider.seconds += 100
    op = s.admit(A)
    if committed:
        s.ledger.commit(op, s.record(op, committed))
    w.provider.seconds += wait
    for e in event or ():
        w.provider.report(**e)
    if stop:
        (s.root / "owner-stop").touch()
    s.end()
    w.provider.seconds += late
    return Session(w, take_over="test"), op


KINDS = ("hardware_fault", "process_interrupted", "infrastructure_timeout")
OURS = dict(kind="hardware_fault")


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("late", [0, 10**6])
def test_an_applicable_event_counts_however_late_it_is_read(w, kind, late):
    s, op = interrupted(w, [dict(kind=kind)], late=late)
    assert s.ledger.recover(op)[0].failure == kind and s.next(A) == "automatic retry"


@pytest.mark.parametrize("event", [
    dict(affected=("exec-main/000009",)), dict(affected=("exec-other/000000",)), dict(affected=()), dict(allocation_id=None),
    dict(allocation_id="sim-allocation-2")], ids=str)
def test_an_event_of_other_work_or_of_nothing_named_explains_nothing(w, event):
    s, op = interrupted(w, [{**OURS, **event}])
    assert s.ledger.recover(op)[0].failure == "runtime_exception" and s.next(A).startswith("refused")


@pytest.mark.parametrize("wait, fits", [(0, False), (1, True), (60, True), (60.001, False), (6 * 3600, False)])
def test_the_event_lies_in_the_time_that_was_approved_for_the_operation(w, wait, fits):
    s, op = interrupted(w, [OURS], wait=wait, late=100)
    assert (s.ledger.recover(op)[0].failure == "hardware_fault") == fits


def test_events_that_contradict_each_other_explain_nothing(base, tmp_path):
    for i, events in enumerate(([OURS, dict(kind="infrastructure_timeout")], [dict(OURS, event_id="e"), dict(
            OURS, event_id="e", detail="other")], [dict(OURS, event_id="e"), dict(kind="infrastructure_timeout", event_id="e", affected=())])):
        w = base.fresh(tmp_path / str(i))
        s, op = interrupted(w, events)
        assert s.ledger.recover(op)[0].failure == "runtime_exception"
    w = base.fresh(tmp_path / "same")
    s, op = interrupted(w, [dict(OURS, event_id="a"), dict(OURS, event_id="b")])
    assert s.ledger.recover(op)[0].failure == "hardware_fault"     # two notices of one kind agree


def test_one_event_may_explain_two_executions_that_it_names(w):
    s, t = Session(w), Session(w, "second")
    names = [f"exec-main/{s.ledger.session:06d}", f"exec-second/{t.ledger.session:06d}"]
    x, y = s.admit(A), t.admit(B)
    w.provider.seconds += 5
    w.provider.report("hardware_fault", affected=tuple(names))
    s.end(), t.end()
    assert Session(w, take_over="test").ledger.recover(x)[0].failure == "hardware_fault"
    assert Session(w, "second", take_over="test").ledger.recover(y)[0].failure == "hardware_fault"


@pytest.mark.parametrize("notices", [None, []])
def test_missing_evidence_is_no_evidence(w, notices):
    s, op = interrupted(w)
    w.provider.notices = notices
    assert s.ledger.recover(op)[0].failure == "runtime_exception"


@pytest.mark.parametrize("kind", ["numerical", "scientific", "integrity", "out_of_memory", "authorization_ended",
                                  "execution_time_limit", "resource_ceiling"])
def test_an_event_changes_no_failure_that_was_established(w, kind):
    s, op = interrupted(w, [OURS], committed=[failed(kind)])
    with pytest.raises(CampaignRefused):
        s.ledger.recover(op)                                       # it cannot be passed over
    assert s.ledger.recover(op, SHA)[0].failure == kind and s.next(A).startswith("refused")


def test_an_owner_stop_with_an_event_is_an_owner_stop(w):
    s, op = interrupted(w, [OURS], stop=True)
    assert s.ledger.recover(op)[0].failure == "owner_stop"


def test_a_result_that_nobody_committed_to_prevents_an_automatic_retry(w):
    s, op = interrupted(w, [OURS])
    assert s.ledger.recover(op, uncommitted=True)[0].failure == "runtime_exception"


def test_an_exception_needs_an_event_from_after_the_last_progress(w):
    s = Session(w)
    op = s.admit(A)
    w.provider.seconds += 10
    w.provider.report("hardware_fault")
    w.provider.seconds += 10
    assert s.ledger.interrupted(op, progressed_at=w.provider.now())[0].failure == "runtime_exception"
    op = s.admit(B)
    w.provider.seconds += 10
    seen = w.provider.now()
    w.provider.seconds += 1
    w.provider.report("hardware_fault")
    assert s.ledger.interrupted(op, progressed_at=seen)[0].failure == "hardware_fault"


def test_use_beyond_the_reservation_survives_a_second_crash(w):
    def fault(name):
        if name == "before_settle":
            raise W.Killed

    s = Session(w, fault=fault)
    op = s.admit(A)
    with pytest.raises(W.Killed):
        s.ledger.interrupted(op, used=[Amounts(gpu_seconds=10_000)])
    s.end()
    t = Session(w, take_over="test")
    t.ledger.recover(op)
    charged = t.ledger.report()["primary"]["charged"]
    assert (charged["gpu_seconds"], charged["generated_tokens"]) == (10_000, 32) and t.ledger.overruns()


def test_two_attempts_and_no_third(w):
    s, op = interrupted(w, [OURS])
    s.ledger.recover(op)
    again = s.admit(A)
    w.provider.seconds += 5
    w.provider.report("hardware_fault")
    s.end()
    t = Session(w, take_over="test")
    assert t.ledger.recover(again)[0].failure == "hardware_fault"
    with pytest.raises(CampaignRefused):
        t.admit(A)
    r = t.ledger.report()
    assert (r["primary"]["charged"]["gpu_seconds"], r["retry_reserve"]["charged"]["gpu_seconds"]) == (60, 60)


def test_the_shared_reserve_is_consumed_once_and_then_refuses(w):
    """Repeated recovery and a retry after the reserve of two hours is used up."""
    big = BOUND.model_copy(update={"gpu_seconds": 7200})
    s = Session(w)
    ops = [s.admit(A, bound=big), s.admit(B, bound=big)]
    w.provider.seconds += 5
    w.provider.report("hardware_fault")
    s.end()
    s = Session(w, take_over="test")
    for op in ops:
        assert s.ledger.recover(op)[0].failure == "hardware_fault"
        with pytest.raises(CampaignRefused):
            s.ledger.recover(op)
    s.admit(A, bound=big)
    for _ in range(2):
        with pytest.raises(CampaignRefused, match="retry reserve"):
            s.admit(B, bound=big)
    s.end()
    r = Session(w, take_over="test").ledger.report()
    assert (r["primary"]["charged"]["gpu_seconds"], r["retry_reserve"]["charged"]["gpu_seconds"]) == (14400, 7200)


# -- R5: one observation ----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("point", ["before_observation", "after_observation", "before_settle", "after_settle"])
@pytest.mark.parametrize("event", [True, False])
def test_recovery_may_itself_be_interrupted_anywhere(w, point, event):
    s, op = interrupted(w, [OURS] if event else None)
    s.end()
    hits = []

    def fault(name):
        if name == point:
            hits.append(name)
            raise W.Killed

    seen = []
    for _ in range(3):                                             # three processes end at the same place
        t = Session(w, take_over="test", fault=fault)
        w.provider.seconds += 1000
        w.provider.report("infrastructure_timeout")                # a later event reclassifies nothing
        if t.ledger.open_operations():
            try:
                t.ledger.recover(op)
            except W.Killed:
                pass
            else:                                                  # it read the observation that the first one made
                assert point == "after_observation" and len(hits) == 1
        t.end()
        seen.append([p.read_bytes() for p in s.root.glob("observation-*")])
    last = Session(w, take_over="test")
    if last.ledger.open_operations():
        last.ledger.recover(op)
    (p,) = s.root.glob("observation-*.json")
    if point != "before_observation":
        assert seen == [[p.read_bytes()]] * 3 and len(hits) == (3 if point == "before_settle" else 1)
    d = json.loads(p.read_text())
    assert d["classified_as"] == ("hardware_fault" if event else "runtime_exception") and d["reserved_in_session"] == 0
    r = last.ledger.report()
    assert r["primary"]["charged"]["gpu_seconds"] == 60 and r["events"] == 2 and r["retry_reserve"]["charged"]["gpu_seconds"] == 0
    assert last.next(A) == ("automatic retry" if event else "refused: needs an owner decision")
    with pytest.raises(CampaignRefused, match="no open operation"):
        last.ledger.recover(op)


@pytest.mark.parametrize("change", [
    dict(operation="op-" + "1" * 24), dict(execution_id="exec-x"), dict(reserved_in_session=5), dict(classified_as="process_interrupted"),
    dict(reservation_sha256="0" * 64), dict(allocation_id="m"), dict(notices=[]), dict(format="tv-observation/9"),
    dict(interval=["2020-01-01T00:00:00+00:00", "2040-01-01T00:00:00+00:00"]), "unreadable"], ids=str)
def test_a_wrong_observation_is_neither_used_nor_replaced(w, change):
    s, op = interrupted(w, [OURS])
    s.end()
    t = Session(w, take_over="test", fault=lambda name: (_ for _ in ()).throw(W.Killed()) if name == "after_observation" else None)
    with pytest.raises(W.Killed):
        t.ledger.recover(op)
    t.end()
    (p,) = s.root.glob("observation-*.json")
    p.write_text("{" if change == "unreadable" else json.dumps({**json.loads(p.read_text()), **change}))
    kept = p.read_bytes()
    last = Session(w, take_over="test")
    with pytest.raises(CampaignRefused):
        last.ledger.recover(op)
    assert p.read_bytes() == kept and last.ledger.open_operations() == [op]
    assert last.ledger.report()["primary"]["outstanding"]["gpu_seconds"] == 60 and NONE == (0, 0)


def test_an_observation_of_the_earlier_format_is_read_only_where_it_claims_nothing(w):
    s, op = interrupted(w)
    begun = s.ledger.history()[-1]["detail"]["at"]
    old = {"operation": op.key, "execution_id": "exec-main", "reserved_in_session": 0, "observed_in_session": 1,
           "interrupted_session": 0, "reserved_at": begun, "observed_at": begun, "owner_stop": False, "notices": []}
    p = s.root / f"observation-{op.key}.json"
    p.write_text(json.dumps({**old, "classified_as": "hardware_fault"}))
    with pytest.raises(CampaignRefused, match="before notices"):
        s.ledger.recover(op)
    p.write_text(json.dumps({**old, "classified_as": "runtime_exception"}))
    assert s.ledger.recover(op)[0].failure == "runtime_exception"
