"""TV-1-P2.1: the defects R1 and R2 as the independent review reproduced them, through the ledger and the real runner.
Every test here failed on the source of TV-1-P2. OFFLINE / SYNTHETIC: random-weight model, simulated provider."""

from __future__ import annotations

import pytest

from selfcorr.errors import SelfCorrError
from selfcorr.testing import tv_execution_world as W
from selfcorr.validation.technical import runner as X
from selfcorr.validation.technical.campaign_ledger import CampaignRefused

A = "natural-tv1-ari-1"


@pytest.fixture(scope="module")
def base(needs_models, tmp_path_factory):
    return W.SyntheticCampaign(tmp_path_factory.mktemp("p21"), dtype="float32")


@pytest.fixture
def w(base, tmp_path):
    out = base.fresh(tmp_path)
    out.quote, out.resources = W.QUOTE, W.mini_resources(out, primary={"money_minor_units": 700, "gpu_seconds": 1800})
    return out


def lose_after(w, first: int, **missing):
    """The provider answers ``first`` times as it is and then without ``missing``."""
    real, asked = w.provider.read, [0]

    def read():
        asked[0] += 1
        return real() if asked[0] <= first else real()._replace(**missing)

    w.provider.read = read


def charged(w):
    """(GPU seconds, minor units) of the phase as another process reads them from the disk."""
    _, authority = w.signed("main", [A], accounting_only=True)
    with w.ledger(authority, take_over="reader") as ledger:
        used = ledger.phase_use(w.resources.phase)[0]
    return used.gpu_seconds, used.money_minor_units


GONE = {"both": dict(allocated_seconds=None, billed_minor_units=None), "time": dict(allocated_seconds=None), "bill": dict(billed_minor_units=None)}


@pytest.mark.parametrize("gone", list(GONE))
def test_r1_a_session_is_not_reserved_on_a_reading_that_disappeared(w, gone):
    _, authority = w.signed("main", [A])
    ledger = w.ledger(authority)
    w.provider.seconds, w.provider.billed = (0 if gone == "bill" else 1801), (0 if gone == "time" else 701)
    lose_after(w, 1, **GONE[gone])
    with pytest.raises(CampaignRefused):               # 1,801 s or 701 cents are more than the phase has
        ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=9)
    ledger.close()


@pytest.mark.parametrize("gone", list(GONE))
def test_r1_the_final_charge_does_not_forget_a_valid_reading(w, gone):
    _, authority = w.signed("main", [A])
    ledger = w.ledger(authority)
    w.provider.seconds, w.provider.billed = 1801, 701
    lose_after(w, 1, **GONE[gone])
    out = ledger.charge_allocation("final")
    ledger.close()
    assert (out.gpu_seconds, out.money_minor_units) == charged(w) == (1801, 701)


def at_forward(r, n: int, act):
    seen = [0]

    def hook(*_):
        seen[0] += 1
        if seen[0] == n:
            act()

    r.model.register_forward_hook(hook)
    return seen


@pytest.mark.parametrize("field, value", [("billed", 1001), ("seconds", 1801)])
def test_r2_a_limit_exceeded_at_a_poll_ends_the_work(w, field, value):
    r = w.execution("main", [A])

    def jump():
        clock = w.provider.clock
        start, w.provider.seconds = w.provider.seconds, w.provider.seconds + 6       # the next forward polls
        if field == "billed":
            w.provider.billed = value
        else:                                          # the machine ran longer than this process knows
            read = w.provider.read
            w.provider.read = lambda: read()._replace(allocated_seconds=value)
        assert clock() >= start

    seen = at_forward(r, 3, jump)
    with pytest.raises(X.OperationFailed, match="resource_ceiling"):
        r.run_case(A)
    assert seen[0] == 3                                # no forward followed
    assert not r.successful(A)
    r.close()
    assert charged(w)[field == "billed"] == value


@pytest.mark.parametrize("change", [dict(armed=False), dict(shutdown_after=1.0)], ids=["disarmed", "one second left"])
def test_r2_nothing_is_loaded_when_a_safeguard_goes_after_the_reservation(w, monkeypatch, change):
    monkeypatch.setattr(W.TechnicalRunner, "_load", lambda *a, **k: pytest.fail("a model was loaded"))
    real = W.CampaignLedger.reserve_overhead

    def then(self, *a, **k):
        out = real(self, *a, **k)
        for name, value in change.items():
            setattr(w.provider, name, value)
        return out

    monkeypatch.setattr(W.CampaignLedger, "reserve_overhead", then)
    with pytest.raises(SelfCorrError, match="no model is loaded"):
        w.execution("main", [A])
