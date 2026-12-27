"""TV-1-P2.3: the defect R4 with the figures of the independent review, and the same loss in the neighbouring paths. What one machine is
known to have cost stays charged when the work moves to another machine, whether the first one answers again or not. Every test whose
name or id does not say ``control`` failed on the source of TV-1-P2.2. OFFLINE / SYNTHETIC: simulated provider, random-weight model.

The approved rate is 800 cents for an hour: 300 s are 67 cents, the 120 s kept for the shutdown are 27. The limits are 1,800 s and 700
cents."""

from __future__ import annotations

import pytest

from selfcorr.errors import SelfCorrError
from selfcorr.testing import tv_execution_world as W
from selfcorr.validation.technical import runner as X
from selfcorr.validation.technical.budget import Amounts
from selfcorr.validation.technical.campaign_ledger import CampaignRefused, UnitRequest
from selfcorr.validation.technical.monitor import observe

A, B = "natural-tv1-ari-1", "natural-tv1-alg-1"


@pytest.fixture(scope="module")
def base(needs_models, tmp_path_factory):
    return W.SyntheticCampaign(tmp_path_factory.mktemp("p23"), dtype="float32")


def priced(base, root, **primary):
    """The rate, the session and the limits of the approved smoke on the miniature plan."""
    out = base.fresh(root)
    out.limits = W.LIMITS.model_copy(update={"money_minor_units_per_hour": 800})
    out.quote = W.QUOTE.model_copy(update={"hourly_minor_units": 800})
    out.resources = W.mini_resources(out, primary={"gpu_seconds": 1800, "money_minor_units": 700, **primary}, limits=out.limits)
    return out


@pytest.fixture
def w(base, tmp_path):
    return priced(base, tmp_path)


def on(w, machine, seconds=0, bill=0, notices=(), **missing):
    """The provider now answers for ``machine``; ``missing`` replaces figures of its readings."""
    p = w.provider
    p.machine, p.seconds, p.billed, p.notices = machine, seconds, bill, None if notices is None else list(notices)
    p.read = lambda: W.SimulatedProvider.read(p)._replace(**missing)


def opened(w, name="main", **kw):
    document, authority = w.signed(name, [A, B], accounting_only=kw.pop("accounting_only", False))
    ledger = w.ledger(authority, **kw)
    ledger.document = document
    return ledger


def session(ledger):
    return ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=67)


def dies(ledger):
    """The process ends: nothing is settled, its memory is gone."""
    ledger._session = None


def on_disk(w, name="main"):
    with opened(w, name, accounting_only=True, take_over="reader") as ledger:
        x = ledger.phase_use(w.resources.phase)[0]
    return x.gpu_seconds, x.money_minor_units


ONE = {"control": ({}, dict(notices=[])), "bill": (dict(allocated_seconds=None), dict(notices=None)),
       "bill, notices there": (dict(allocated_seconds=None), dict(notices=[]))}


@pytest.mark.parametrize("then", ["the same process", "a restart", "another document"])
@pytest.mark.parametrize("known", list(ONE))
def test_r4_650_and_67_and_27_are_744(w, known, then):
    """A: 650 cents, its time unknown, refused. B asks for 67; 27 are kept for the shutdown; 700 are approved."""
    missing, notices = ONE[known]
    on(w, "A", 0, 650, **notices, **missing)
    ledger = opened(w)
    if known == "control":                             # everything is known, and there is no room: this was always kept
        w.provider.seconds = 1700
    with pytest.raises(CampaignRefused):
        session(ledger)
    if then != "the same process":
        dies(ledger)
        ledger = opened(w, "main" if then == "a restart" else "second", take_over="ended" if then == "a restart" else None)
    on(w, "B")
    with pytest.raises(CampaignRefused, match="money_minor_units: 744" if known != "control" else "money_minor_units"):
        session(ledger)
    ledger.close()


@pytest.mark.parametrize("notices", [None, []], ids=["no notices", "notices there"])
def test_r4_1500_and_300_and_120_are_1920(w, notices):
    """The same with a known time and an unknown bill. The time costs 334 cents at the approved rate."""
    on(w, "A", 1500, 0, notices, billed_minor_units=None)
    ledger = opened(w)
    with pytest.raises(CampaignRefused):
        session(ledger)
    dies(ledger)
    assert on_disk(w) == (1500, 334)
    on(w, "B")
    ledger = opened(w, take_over="ended")
    with pytest.raises(CampaignRefused, match="gpu_seconds: 1920"):
        session(ledger)
    ledger.close()


def test_r4_the_same_partial_figure_is_recorded_once(w):
    on(w, "A", 0, 650, None, allocated_seconds=None)
    for i in range(3):
        ledger = opened(w, take_over="ended" if i else None)
        for _ in range(2):
            with pytest.raises(CampaignRefused):
                session(ledger)
            assert ledger.phase_use(w.resources.phase)[0].money_minor_units == 650
        dies(ledger)
    assert on_disk(w) == (0, 650)
    assert len(list(ledger.root.glob("reserve-*.json"))) == 1


def test_r4_through_the_real_runner(w, monkeypatch):
    """Two launches of the bounded runner on two machines. Neither may reach the loading of a model."""
    monkeypatch.setattr(W.TechnicalRunner, "_load", lambda *a, **k: pytest.fail("a model was loaded"))
    on(w, "A", 0, 650, None, allocated_seconds=None)
    with pytest.raises(CampaignRefused):
        w.execution("main", [A, B])
    on(w, "B")
    with pytest.raises(CampaignRefused, match="744"):
        w.execution("main", [A, B], take_over="ended")


# -- the same loss beside it ---------------------------------------------------------------------------------------------------------------


def moved(w, ledger, expected="744"):
    """The process ends and the work goes to another machine; the first one never answers again."""
    dies(ledger)
    on(w, "B")
    ledger = opened(w, "second")
    with pytest.raises(CampaignRefused, match=expected):
        session(ledger)
    ledger.close()


def test_s1_a_launch_refused_before_its_reservation(w, monkeypatch):
    """Too little memory for a model; the same look knew the bill."""
    ledgers, real = [], W.CampaignLedger.open
    monkeypatch.setattr(W.CampaignLedger, "open", lambda self, **k: ledgers.append(self) or real(self, **k))
    on(w, "A", 0, 650)
    w.provider.host = 1
    with pytest.raises(SelfCorrError, match="no model is loaded"):
        w.execution("main", [A, B])
    w.provider.host = 64 * W.GIB
    moved(w, ledgers[0])


def test_s7_the_provider_becomes_silent_between_two_looks_of_a_launch(w):
    on(w, "A", 0, 650)
    read, asked = w.provider.read, [0]

    def once():
        asked[0] += 1
        if asked[0] > 1:
            raise TimeoutError("the provider did not answer")
        return read()

    w.provider.read = once
    with pytest.raises(CampaignRefused):
        w.execution("main", [A, B])
    assert asked == [2] and on_disk(w) == (0, 650)


@pytest.mark.parametrize("why", ["owner stop", "no quotation"])
def test_s2_a_session_refused_for_another_reason(w, why):
    if why == "no quotation":
        quote, w.quote = w.quote, None
    on(w, "A", 0, 650)
    ledger = opened(w)
    if why == "owner stop":
        (ledger.campaign_root / "owner-stop").touch()
    with pytest.raises(CampaignRefused):
        session(ledger)
    if why == "owner stop":
        (ledger.campaign_root / "owner-stop").unlink()
    else:
        w.quote = quote
    moved(w, ledger)


def request(w, ledger, case=A):
    unit = w.assignments(ledger.document).natural(case)[0].unit
    return [UnitRequest(unit, Amounts(generated_tokens=32, storage_bytes=1 << 20, gpu_seconds=60, external_calls=0, money_minor_units=14),
                        metadata=100_000)]


@pytest.mark.parametrize("admitted", [True, False], ids=["admitted", "refused"])
def test_s3_the_admission_of_an_operation(w, admitted):
    on(w, "A")
    ledger = opened(w)
    session(ledger)
    on(w, "A", 0, 650, **({} if admitted else dict(allocated_seconds=None)))
    if admitted:
        ledger.admit(request(w, ledger), execution_plan_sha256=ledger.document.binding_sha256)
    else:
        with pytest.raises(CampaignRefused):
            ledger.admit(request(w, ledger), execution_plan_sha256=ledger.document.binding_sha256)
    moved(w, ledger)


def test_s3_a_poll_within_the_limits(w):
    on(w, "A")
    ledger = opened(w)
    session(ledger)
    on(w, "A", 0, 650)
    assert ledger.consumption_problem(observe(w.provider)) is None
    moved(w, ledger)


def test_s4_another_machine_seen_at_the_settlement(w):
    """The session ran on A. When it is settled, the provider answers for C."""
    on(w, "A")
    ledger = opened(w)
    key = session(ledger)
    on(w, "C", 0, 600)
    ledger.settle_overhead(key, gpu_seconds=0, money_minor_units=0, evidence="test")
    moved(w, ledger, "761")                            # 67 kept for A, 600, 67 and 27


@pytest.mark.parametrize("what, signed, bill, kept", [("session", 660, 606, (0, 606)), ("operation", 80, 75, (300, 75))])
def test_s6_a_refusal_by_the_signed_limits(w, monkeypatch, what, signed, bill, kept):
    """The phase would admit the work; the document of the owner holds less. That refusal comes last and from another place."""
    real = W.plan_for
    monkeypatch.setattr(W, "plan_for", lambda *a, limits, **k: real(*a, limits={**limits, "money_minor_units": signed}, **k))
    on(w, "A")
    ledger = opened(w)
    if what == "operation":
        session(ledger)                                # 67 cents
    on(w, "A", 0, bill)
    with pytest.raises(SelfCorrError, match="nothing was admitted"):
        session(ledger) if what == "session" else ledger.admit(request(w, ledger), execution_plan_sha256=ledger.document.binding_sha256)
    dies(ledger)
    assert not ledger.attempts and on_disk(w) == kept


def test_s5_time_that_was_recorded_early_is_not_charged_again(w):
    """The machine idled for 1,801 s and a refused admission wrote it down. Its session does not add the same time."""
    on(w, "A")
    ledger = opened(w)
    key = session(ledger)
    on(w, "A", 1801, 401)
    with pytest.raises(CampaignRefused):
        ledger.admit(request(w, ledger), execution_plan_sha256=ledger.document.binding_sha256)
    ledger.settle_overhead(key, gpu_seconds=1801, money_minor_units=401, evidence="the clock of the process")
    ledger.close()
    assert on_disk(w) == (1801, 401)
