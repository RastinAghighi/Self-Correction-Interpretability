"""M8.1 C2 and workflow A: authorization, ledger and recovery with the actual controller and killed processes (D-347).

``calls`` counts the executor's generations (forwards) in this process; the killed process is a real child."""

from __future__ import annotations

from datetime import timedelta

import pytest

pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.authorization.ledger import LedgerRefused
from selfcorr.authorization.verify import AuthorizationRefused
from selfcorr.testing import m8_authorization as A
from selfcorr.testing import m8_crash as C
from tests.end_to_end.test_m8_recovery import _finish, _limits, _summary, child

LATE = lambda: A.T0 + timedelta(days=31)                                                            # noqa: E731
TAKE = "the child process exited with code 17"


@pytest.fixture(scope="module")
def signer(tmp_path_factory):
    return A.DisposableSigner(tmp_path_factory.mktemp("key"))


@pytest.fixture(scope="module")
def clean(tmp_path_factory, signer):
    r = C.rounds_world(tmp_path_factory.mktemp("clean"), limits=_limits(3), signer=signer)
    _finish(r)
    return _summary(r)


def killed(root, signer, stage):
    C.rounds_world(root, limits=_limits(3), signer=signer).led.close()
    child("rounds", root, stage)


def attempts(r):
    return sum(len(r.w.store.history(a)) for a in r.w.train)


#: stage of the termination -> how many of the two reserved questions the killed process had generated
STAGES = {"after_reserve": 0, "before_round": 0, "after_intent": 0, "after_collection": 2, "after_commit": 2,
          "before_settlement": 2}


@pytest.mark.parametrize("stage", list(STAGES))
def test_after_a_revocation_finished_work_is_accounted_and_nothing_starts(tmp_path, signer, clean, stage):
    done = STAGES[stage]
    killed(tmp_path, signer, stage)
    A.revoke(tmp_path / "trust", executions=["exec-rounds"])
    with pytest.raises(AuthorizationRefused):
        C.rounds_world(tmp_path, limits={}, take_over=TAKE)
    r = C.rounds_world(tmp_path, limits={}, take_over=TAKE, accounting_only=True)
    before = attempts(r), r.ctl.admitted_ids()
    x = C.one_round(r)
    assert x.status == "not_authorized" and not r.w.ex.calls
    assert (attempts(r), r.ctl.admitted_ids()) == before and before[0] == done
    use = r.led.usage()["questions"]
    assert (use["settled"], use["outstanding"]) == ((2, 0) if done else (0, 2))          # unknown stays reserved
    if done:
        with pytest.raises(AuthorizationRefused):     # nothing left to account for: no new round either
            C.one_round(r)
    r.led.close()
    # a valid approval again: the same work resumes, once, to the uninterrupted result
    A.revoke(tmp_path / "trust")
    r = C.rounds_world(tmp_path, limits={})
    _finish(r)
    got = _summary(r)
    assert got == clean


@pytest.mark.parametrize("stage", ["after_intent", "after_collection"])
def test_after_expiry_the_same_rules_hold(tmp_path, signer, stage):
    killed(tmp_path, signer, stage)
    with pytest.raises(AuthorizationRefused):
        C.rounds_world(tmp_path, limits={}, take_over=TAKE, now=LATE)
    r = C.rounds_world(tmp_path, limits={}, take_over=TAKE, now=LATE, accounting_only=True)
    assert C.one_round(r).status == "not_authorized" and not r.w.ex.calls
    assert r.led.usage()["questions"]["outstanding"] == (0 if STAGES[stage] else 2)


def test_a_partly_executed_round_settles_nothing_until_all_of_it_is_known(tmp_path, signer, clean):
    """One of two admitted questions was generated before the interruption."""
    r = C.rounds_world(tmp_path, limits=_limits(3), signer=signer)
    inner, n = r.w.ex.execute, []

    def execute(requests):
        if n:
            raise KeyboardInterrupt
        n.append(1)
        return inner(requests)
    r.w.ex.execute = execute
    with pytest.raises(KeyboardInterrupt):
        C.one_round(r)
    A.revoke(tmp_path / "trust", executions=["exec-rounds"])
    calls = len(r.w.ex.calls)
    r.w.ex.execute = None                             # any forward now would be an error
    x = C.one_round(r)                                # the still open session may only reconcile
    assert x.status == "not_authorized" and len(r.w.ex.calls) == calls == 1
    assert r.led.usage()["questions"]["outstanding"] == 2 and len(r.ctl.admitted_ids()) == 2
    A.revoke(tmp_path / "trust")
    r.w.ex.execute = inner
    y = C.one_round(r)                                # finishes the two admitted questions and admits no third
    assert y.status == "ran" and len(r.ctl.admitted_ids()) == 2 and not r.led.outstanding()
    _finish(r)
    assert _summary(r)["admitted"] == clean["admitted"] and _summary(r)["accepted"] == clean["accepted"]


def test_revocation_between_reservation_and_execution_stops_the_round(tmp_path, signer):
    r = C.rounds_world(tmp_path, limits=_limits(3), signer=signer)
    x = C.one_round(r, fault=lambda s: A.revoke(tmp_path / "trust", executions=["exec-rounds"])
                    if s == "before_round" else None)
    assert x.status == "not_authorized" and not r.ctl.admitted_ids() and not r.w.ex.calls
    assert r.led.usage()["questions"]["outstanding"] == C.BATCH


def test_the_original_instance_is_powerless_after_a_takeover(tmp_path, signer, clean):
    old = C.rounds_world(tmp_path, limits=_limits(3), signer=signer)

    class Stop(Exception):
        pass

    def stop(s):
        if s == "after_intent":
            raise Stop
    with pytest.raises(Stop):
        C.one_round(old, fault=stop)
    new = C.rounds_world(tmp_path, limits={}, take_over="the first attempt stopped")
    with pytest.raises(LedgerRefused, match="superseded"):
        C.one_round(old)
    old.led.close()
    assert not old.w.ex.calls and len(old.ctl.admitted_ids()) == 2
    _finish(new)
    assert _summary(new) == clean


def test_no_takeover_while_the_original_is_executing(tmp_path, signer):
    r = C.rounds_world(tmp_path, limits=_limits(3), signer=signer)
    seen = []

    def during(s):
        if s == "after_intent":
            with pytest.raises(LedgerRefused, match="executing right now"):
                C.rounds_world(tmp_path, limits={}, take_over="wrongly believed ended")
            seen.append(s)
    assert C.one_round(r, fault=during).status == "ran" and seen


def test_the_whole_execution_has_one_budget_whatever_happens_to_it(tmp_path, signer):
    """Workflow A: rounds, interruption, resumption, exhaustion - and no way around it."""
    r = C.rounds_world(tmp_path, limits=_limits(3), signer=signer)
    assert C.one_round(r, batch=1).status == "ran"
    r.led.close()
    child("rounds", tmp_path, "after_collection")
    r = C.rounds_world(tmp_path, limits={}, take_over=TAKE)
    x = _finish(r)
    assert x[-1].status == "budget_exhausted" and len(r.ctl.admitted_ids()) == 3
    elsewhere = type(r.led)(tmp_path / "ledger-2", r.led.approval, r.led.trust, r.led.context, clock=r.led._clock)
    with pytest.raises(LedgerRefused, match="another directory"):
        elsewhere.open(take_over="new location")
    old = r
    r = C.rounds_world(tmp_path, limits={}, take_over="the earlier session was abandoned")
    with pytest.raises(LedgerRefused, match="superseded"):
        C.one_round(old)
    assert C.one_round(r).status == "budget_exhausted" and len(r.ctl.admitted_ids()) == 3
    use = r.led.usage()
    A.revoke(tmp_path / "trust", executions=["exec-rounds"])
    r.led.close()
    s = C.rounds_world(tmp_path, limits={}, accounting_only=True)
    assert s.led.usage() == use                       # revocation erases no accounting
