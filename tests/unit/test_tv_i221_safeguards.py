"""TV-I2.2.1, R1: the safeguards that admission requires hold until the work is over, and no forward starts that may not
end in time. Offline: simulated provider, tiny random-weight CPU model."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.testing.m8_authorization import revoke  # noqa: E402
from selfcorr.testing import tv_execution_world as W  # noqa: E402
from selfcorr.validation.technical import monitor as M  # noqa: E402
from selfcorr.validation.technical import runner as X  # noqa: E402
from selfcorr.validation.technical.campaign_ledger import CampaignRefused  # noqa: E402

NAT, REF = "natural-tv1-ari-1", "cache-free-tv1-ari-1"
SCOPE = [NAT, REF, "complete-causal-tv1-ari-1", "natural-tv1-alg-1"]


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return W.SyntheticCampaign(tmp_path_factory.mktemp("base"), dtype="float32")


@pytest.fixture
def w(base, tmp_path):
    return base.fresh(tmp_path)


def guard(p, seconds=100):
    g = M.OperationGuard(p, M.OperationBound(seconds, 1, 1, 1), lambda: None)
    g.before()
    return g


# -- the guard alone --------------------------------------------------------------------------------------------------------------

LOST = {
    "shutdown not armed": lambda p: setattr(p, "armed", False), "shutdown unknown": lambda p: setattr(p, "armed", None),
    "no deadline": lambda p: setattr(p, "shutdown_after", None),
    "deadline moved": lambda p: setattr(p, "shutdown_after", p.seconds + 100),
    "negative deadline": lambda p: setattr(p, "shutdown_after", p.seconds - 1),
    "no notices": lambda p: setattr(p, "notices", None), "no allocation": lambda p: setattr(p, "machine", None),
    "another allocation": lambda p: setattr(p, "machine", "sim-allocation-2"),
}
READINGS = ("allocation_seconds", "billed_minor_units", "storage_free_bytes", "host_memory_free_bytes")


@pytest.mark.parametrize("what", LOST)
def test_a_lost_safeguard_stops_at_the_next_poll_and_for_good(what):
    p = W.SimulatedProvider()
    g, kept = guard(p), dict(vars(p))
    p.seconds = 4.9
    LOST[what](p)
    g.during()                                                     # polled every five seconds, not at every token (H13)
    p.seconds = 5
    with pytest.raises(M.ExecutionStopped) as e:
        g.during()
    assert e.value.failure == "resource_ceiling" and g.checks == 2
    vars(p).update(kept, seconds=6)
    for again in (g.during, lambda: (_ for _ in ()).throw(g.complete())):
        with pytest.raises(M.ExecutionStopped):                    # a safeguard that returns does not reopen the operation
            again()


@pytest.mark.parametrize("name", READINGS)
@pytest.mark.parametrize("value", [None, -1, 1.5, True])
def test_an_absent_or_impossible_observation_is_a_lost_one(name, value, monkeypatch):
    p = W.SimulatedProvider()
    g, real = guard(p), p.read
    monkeypatch.setattr(p, "read", lambda: real()._replace(**{name: value}))
    p.seconds = 5
    with pytest.raises(M.ExecutionStopped, match=name):
        g.during()
    with pytest.raises(M.ExecutionStopped, match=name):
        guard(p)                                                   # nor does anything start with it


def test_a_monitor_that_fails_is_no_permission(monkeypatch):
    p = W.SimulatedProvider()
    g = guard(p)

    def broken():
        raise OSError("no answer")

    monkeypatch.setattr(p, "read", broken)
    p.seconds = 5
    with pytest.raises(M.ExecutionStopped, match="cannot be read"):
        g.during()


@pytest.mark.parametrize("used, need, starts", [(99, 1, True), (99.5, 0.5, True), (99.5, 0.6, False), (100, 0, False),
                                                (100, 0.1, False), (100.01, 0, False), (0, 100, True), (0, 100.1, False)])
def test_a_forward_starts_only_if_it_fits_into_the_time_that_is_left(used, need, starts):
    p = W.SimulatedProvider()
    g = guard(p)
    p.seconds = used
    if starts:
        return g.during(need)
    with pytest.raises(M.ExecutionStopped) as e:
        g.during(need)
    assert e.value.failure == "execution_time_limit"


@pytest.mark.parametrize("used, ok", [(100, True), (100.01, False)])
def test_finished_work_counts_only_within_its_time(used, ok):
    p = W.SimulatedProvider()
    g = guard(p)
    p.seconds = used
    assert (g.complete() is None) == ok


def test_the_completion_asks_whatever_the_last_poll_said():
    p = W.SimulatedProvider()
    g = guard(p)
    p.seconds, p.armed = 1, False                                  # the interval has not passed
    assert g.complete().failure == "resource_ceiling"


def test_an_uninterrupted_operation_is_polled_and_never_stopped():
    p = W.SimulatedProvider()
    g = guard(p)
    for i in range(1000):
        p.seconds = i / 10
        g.during(0.1)
    assert g.complete() is None and g.checks == 21                 # start, every five seconds, end


def test_the_approved_bound_covers_every_forward_at_the_approved_floors():
    """Independent sum: a prefill, all decode steps, and any set of reference prefixes."""
    x = W.LIMITS
    for rows, prompt, cap in ((1, 37, 32), (4, 300, 128)):
        spent = x.forward_seconds(rows, prompt) + sum(x.forward_seconds(rows, 1) for _ in range(cap - 1))
        assert spent <= x.seconds(steps=cap, tokens=rows * prompt) - x.base_seconds
    prefixes = range(3, 200, 7)
    assert sum(x.forward_seconds(1, n) for n in prefixes) <= x.seconds(tokens=sum(prefixes)) - x.base_seconds


# -- real operations ---------------------------------------------------------------------------------------------------------------


def run(r, case, at, action, *, after=False):
    """(exception, result, forwards that ran). ``action`` happens before or after forward number ``at``."""
    count = [0]

    def pre(*_):
        if not after and count[0] + 1 == at:
            action()

    def post(*_):
        count[0] += 1
        if after and count[0] == at:
            action()

    # registered first, so the guard of the operation is asked after the action
    hooks = [r.model.register_forward_pre_hook(pre), r.model.register_forward_hook(post)]
    try:
        try:
            return None, r.run_case(case)[0], count[0]
        except X.OperationFailed as exc:
            return exc, None, count[0]
    finally:
        [h.remove() for h in hooks]


@pytest.mark.parametrize("prepare", ["natural", "references"])
@pytest.mark.parametrize("lost", ["shutdown not armed", "no deadline", "deadline moved", "no notices", "no allocation"])
def test_no_forward_follows_a_lost_safeguard(w, prepare, lost):
    r, case = w.execution("main", SCOPE), NAT
    if prepare == "references":
        r.run_case(NAT)
        case = REF

    def lose():
        w.provider.seconds += 6
        LOST[lost](w.provider)

    exc, _, forwards = run(r, case, 3, lose)
    assert exc.failure == "resource_ceiling" and forwards == 2
    assert not r.successful(case) and not r.ledger.open_operations()
    settled = r.ledger.history()[-1]["detail"]
    assert {u["failure"] for u in settled["units"]} == {"resource_ceiling"}
    assert r.results.require(exc.key, settled["result_sha256"]).content["failure"]["class"] == "resource_ceiling"      # evidence stays


@pytest.mark.parametrize("stop, kind", [("owner", "owner_stop"), ("revoked", "authorization_ended")])
def test_an_owner_stop_and_an_ended_authorization_stop_running_work(w, stop, kind):
    r = w.execution("main", SCOPE)

    def act():
        w.provider.seconds += 6
        (r.ledger.campaign_root / "owner-stop").touch() if stop == "owner" else revoke(w.trust, executions=["exec-main"])

    exc, _, forwards = run(r, NAT, 5, act)
    assert exc.failure == kind and forwards == 4
    assert r.ledger.next_step(r.assignments.natural(NAT)[0].unit) == "refused: needs an owner decision"


def test_the_final_forward_may_not_cross_the_limit_and_still_succeed(w):
    r = w.execution("main", SCOPE)
    _, x, forwards = run(r, NAT, 32, lambda: setattr(w.provider, "seconds", w.provider.seconds + 1e4), after=True)
    c = x.content
    assert forwards == 32 and not c["sequences"][0]["successful"] and not r.successful(NAT)
    assert c["settlement"][0]["failure"] == "execution_time_limit" and c["stopped"]["class"] == "execution_time_limit"
    assert "trace" in c["sequences"][0] and c["sequences"][0]["original"]["file"]                    # the evidence is kept
    assert c["settlement"][0]["consumed"]["gpu_seconds"] >= 1e4    # as it was, not cut to the reservation
    with pytest.raises(CampaignRefused):                           # neither repeated nor believed
        r.run_case("natural-tv1-alg-1")


def test_time_beyond_the_reservation_is_charged_when_an_operation_is_stopped(w):
    r = w.execution("main", SCOPE)
    exc, _, _ = run(r, NAT, 5, lambda: setattr(w.provider, "seconds", w.provider.seconds + 1e4))
    assert exc.failure == "execution_time_limit"
    r.close()
    assert r.ledger.overruns() and r.ledger.report()["primary"]["charged"]["gpu_seconds"] >= 1e4


def test_a_safeguard_lost_after_the_last_forward_prevents_success(w):
    r = w.execution("main", SCOPE)
    r.run_case(NAT)
    n = len(r.realized(r.establish(NAT, 0), REF).coordinates(r.plan.reference_policy)) + 1
    _, x, forwards = run(r, REF, n, lambda: setattr(w.provider, "armed", False), after=True)
    assert forwards == n and not x.content["sequences"][0]["successful"] and x.content["evidence"]
    assert {s["failure"] for s in x.content["settlement"]} == {"resource_ceiling"} and not r.successful(REF)


def test_admission_needs_the_same_safeguards(w):
    r = w.execution("main", SCOPE)
    for what in ("shutdown not armed", "shutdown unknown", "no deadline", "no notices", "no allocation"):
        kept = dict(vars(w.provider))
        LOST[what](w.provider)
        with pytest.raises(CampaignRefused):
            r.run_case(NAT)
        vars(w.provider).update(kept)
    assert not r.ledger.open_operations() and r.run_case(NAT)[0].content["sequences"][0]["successful"]


def test_the_time_of_one_poll_costs_no_device_synchronization(w, monkeypatch):
    """H13: the guard reads host sources only, once per interval."""
    r = w.execution("main", SCOPE)
    asked, real = [], w.provider.read
    monkeypatch.setattr(w.provider, "read", lambda: (asked.append(1), real())[1])
    import torch

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: (_ for _ in ()).throw(AssertionError("synchronized")))
    r.run_case(NAT)
    assert len(asked) <= 8                                         # 32 forwards; admission, start and end
