"""TV-1-P2.2: the defect R3 with the figures of the independent review, and the same pattern in two neighbouring paths. A source of
interruption notices that fails must not take valid consumption with it. Every test whose name does not say ``control`` failed on
the source of TV-1-P2.1. OFFLINE / SYNTHETIC: random-weight model, simulated provider."""

from __future__ import annotations

import pytest

from selfcorr.testing import tv_execution_world as W
from selfcorr.validation.technical import runner as X
from selfcorr.validation.technical.campaign_ledger import CampaignRefused
from selfcorr.validation.technical.monitor import observe

A, B = "natural-tv1-ari-1", "natural-tv1-alg-1"


@pytest.fixture(scope="module")
def base(needs_models, tmp_path_factory):
    return W.SyntheticCampaign(tmp_path_factory.mktemp("p22"), dtype="float32")


@pytest.fixture
def w(base, tmp_path):
    out = base.fresh(tmp_path)
    out.quote, out.resources = W.QUOTE, W.mini_resources(out, primary={"money_minor_units": 700, "gpu_seconds": 1800})
    return out


def broken(*_):
    raise TimeoutError("the notices did not arrive")


def charged(w):
    """(GPU seconds, minor units) of the phase as another process reads them from the disk."""
    _, authority = w.signed("main", [A, B], accounting_only=True)
    with w.ledger(authority, take_over="reader") as ledger:
        used = ledger.phase_use(w.resources.phase)[0]
    return used.gpu_seconds, used.money_minor_units


def after_the_reservation(w, fails: bool):
    """300 s and 67 cents are reserved, nothing else is charged; then the machine reports 1,801 s and 701 cents."""
    _, authority = w.signed("main", [A, B])
    ledger = w.ledger(authority)
    key = ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=67)
    assert (ledger.overhead.gpu_seconds, ledger.overhead.money_minor_units) == (300, 67)
    w.provider.seconds, w.provider.billed = 1801, 701
    if fails:
        w.provider.events = broken
    return ledger, key


SOURCES = pytest.mark.parametrize("fails", [pytest.param(False, id="control"), pytest.param(True, id="notices fail")])


@SOURCES
def test_r3_the_use_of_a_session(w, fails):
    ledger, key = after_the_reservation(w, fails)
    use = ledger._session_use(key, 0, 0)
    assert (use["gpu_seconds"], use["money_minor_units"]) == (1801, 701)
    ledger.close()


@SOURCES
def test_r3_the_settlement_of_a_session(w, fails):
    ledger, key = after_the_reservation(w, fails)
    ledger.settle_overhead(key, gpu_seconds=0, money_minor_units=0, evidence="test")
    ledger.close()
    assert charged(w) == (1801, 701)


@SOURCES
def test_r3_the_final_charge_of_the_machine(w, fails):
    _, authority = w.signed("main", [A, B])
    ledger = w.ledger(authority)
    w.provider.seconds, w.provider.billed = 1801, 701
    if fails:
        w.provider.events = broken
    out = ledger.charge_allocation("final")
    ledger.close()
    assert (out.gpu_seconds, out.money_minor_units) == charged(w) == (1801, 701)


@SOURCES
def test_r3_a_poll_writes_the_overrun_down(w, fails):
    ledger, _ = after_the_reservation(w, fails)
    assert ledger.consumption_problem(observe(w.provider))
    ledger._session = None                             # the process ends before anything is settled
    w.provider.read = broken
    assert charged(w) == (1801, 701)


@SOURCES
def test_r3_the_last_bill_of_a_run_without_a_policy(base, tmp_path, fails):
    w = base.fresh(tmp_path)
    r = w.execution("main", [A])
    w.provider.billed = 40                             # more than the 9 cents of the reservation
    if fails:
        w.provider.events = broken
    r.close()
    assert r.ledger.overhead.money_minor_units == 40


# -- the same pattern beside it, found by the self-review ------------------------------------------------------------------------------


@pytest.mark.parametrize("notices", [pytest.param([], id="control"), pytest.param(None, id="no notices"), pytest.param(broken, id="notices fail")])
def test_s1_a_refused_session_does_not_forget_the_machine(w, notices):
    """The first machine cost 1,801 s and 701 cents. Another one renews nothing."""
    _, authority = w.signed("main", [A, B])
    ledger = w.ledger(authority)
    w.provider.seconds, w.provider.billed = 1801, 701
    if callable(notices):
        w.provider.events = notices
    w.provider.notices = None if notices is None else []
    with pytest.raises(CampaignRefused):
        ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=9)
    ledger.close()
    assert charged(w) == (1801, 701)
    w.provider.__dict__.pop("events", None)
    w.provider.notices, w.provider.machine, w.provider.seconds, w.provider.billed = [], "sim-allocation-2", 0, None
    with w.ledger(w.signed("main", [A, B])[1]) as ledger, pytest.raises(CampaignRefused, match="1801 used"):
        ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=9)


@pytest.mark.parametrize("later", ["control", "notices fail"])
def test_s2_a_failure_of_the_work_does_not_become_an_interruption(w, later):
    """A notice came, the work demonstrably went on, then it failed by itself. If the notices cannot be read at that moment, a later
    process must not take the old notice for the cause and repeat the work."""
    r = w.execution("main", [A])
    seen = [0]

    def hook(*_):
        seen[0] += 1
        if seen[0] == 2:
            w.provider.seconds += 1
            w.provider.report()
            w.provider.seconds += 6                    # the next forward polls: the work went on after the notice
        if seen[0] == 4:
            if later != "control":
                w.provider.events = broken
            raise RuntimeError("a defect of the work")

    r.model.register_forward_hook(hook)
    with pytest.raises(X.OperationFailed, match="runtime_exception"):
        r.run_case(A)
    w.provider.__dict__.pop("events", None)
    assert [a.state for a in r.ledger.attempts] == ["failed"] and not r.ledger.open_operations()
    assert r.ledger.next_step(r.ledger.attempts[0].unit) == "refused: needs an owner decision"
    r.close()
