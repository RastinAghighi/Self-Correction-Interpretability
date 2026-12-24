"""TV-I2.3, R7: the time a safeguard poll takes counts before the next forward is admitted, and before finished work
counts. Everything here runs through the runner's own forward hook. Offline: simulated clock and provider."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

import torch  # noqa: E402

from selfcorr.testing import tv_execution_world as W  # noqa: E402
from selfcorr.validation.technical import monitor as M  # noqa: E402

NAT, REF = "natural-tv1-ari-1", "cache-free-tv1-ari-1"
SCOPE = [NAT, REF, "complete-causal-tv1-ari-1"]
LIMIT, TOKENS = 10, 200                                            # 200 columns take 2 s at the approved floor


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return W.SyntheticCampaign(tmp_path_factory.mktemp("base"), dtype="float32")


@pytest.fixture(scope="module")
def runner(base, tmp_path_factory):
    r = base.fresh(tmp_path_factory.mktemp("r7")).execution("main", SCOPE)
    assert r.limits.forward_seconds(1, TOKENS) == 2
    yield r
    r.close()


class Slow(W.SimulatedProvider):
    """The provider answers after ``delay`` seconds."""

    delay = 0.0

    def read(self):
        self.seconds += self.delay
        return super().read()


def hooked(runner, *, at, delay, columns=TOKENS, every=5.0, lose=None, stopped=False):
    """(times at which forwards began, stop or None, polls) of one attempted forward ``at`` seconds into the operation."""
    p, begun = Slow(), []
    g = M.OperationGuard(p, M.OperationBound(LIMIT, 1, 1, 1), lambda: None, every_seconds=every)
    g.before()
    if stopped:
        with pytest.raises(M.ExecutionStopped):
            g.during(LIMIT + 1)
    p.seconds, p.delay = at, delay
    if lose:
        lose(p)
    stop = None
    with runner._watched(g):
        # registered after the guard's hook, so it counts forwards that the guard let through
        h = runner.model.register_forward_pre_hook(lambda *a: begun.append(p.seconds))
        try:
            with torch.inference_mode():
                runner.model(input_ids=torch.ones((1, columns), dtype=torch.long), use_cache=False)
        except M.ExecutionStopped as exc:
            stop = exc
        finally:
            h.remove()
    return begun, stop, g


@pytest.mark.parametrize("delay, begins", [(0, [8]), (1, []), (2, []), (3, [])])
def test_the_time_of_a_poll_counts_before_the_forward(runner, delay, begins):
    begun, stop, g = hooked(runner, at=8, delay=delay)
    assert begun == begins and g.checks == 2                       # one poll, never a second one for the same forward
    assert (stop is None) == bool(begins)
    if stop is not None:
        assert stop.failure == "execution_time_limit" and g.complete() is stop and g.stopped is stop


@pytest.mark.parametrize("at, delay, every, begins, checks", [
    (7, 1, 5, [8], 2),                                             # the poll ends exactly where the forward still fits
    (7, 1.001, 5, [], 2), (8, 3, 60, [8], 1),                      # without a poll nothing is read and nothing is slow
    (8.001, 0, 60, [], 1), (10, 0, 5, [], 1), (11, 0, 5, [], 1)])  # refused before anything is asked
def test_exact_fit_missing_headroom_and_a_reached_deadline(runner, at, delay, every, begins, checks):
    begun, stop, g = hooked(runner, at=at, delay=delay, every=every)
    assert (begun, g.checks) == (begins, checks) and (stop is None) == bool(begins)


def test_a_single_token_at_the_deadline_never_begins(runner):
    """2 s of poll end exactly at the limit. Not even the shortest forward starts there."""
    begun, stop, _ = hooked(runner, at=8, delay=2, columns=1)
    assert begun == [] and stop.failure == "execution_time_limit"


def test_a_lost_safeguard_keeps_its_own_reason(runner):
    begun, stop, g = hooked(runner, at=8, delay=3, lose=lambda p: setattr(p, "armed", False))
    assert begun == [] and stop.failure == "resource_ceiling" and g.complete().failure == "resource_ceiling"


def test_a_stopped_guard_stays_stopped(runner):
    begun, stop, g = hooked(runner, at=1, delay=0, stopped=True)
    assert begun == [] and stop is g.stopped and stop.failure == "execution_time_limit"


@pytest.mark.parametrize("at, delay, ok", [(10, 0, True), (9, 1, True), (9, 1.5, False), (10.01, 0, False)])
def test_finished_work_counts_only_if_its_last_check_ended_in_time(at, delay, ok):
    p = Slow()
    g = M.OperationGuard(p, M.OperationBound(LIMIT, 1, 1, 1), lambda: None)
    g.before()
    p.seconds, p.delay = at, delay
    stop = g.complete()
    assert (stop is None) == ok and (ok or stop.failure == "execution_time_limit")


@pytest.mark.parametrize("case, first", [(NAT, ()), (REF, (NAT,))])
def test_a_slow_poll_ends_a_real_operation(base, tmp_path, case, first):
    """Generation and references through the public entry: a poll that uses up the operation is its last act."""
    w = base.fresh(tmp_path)
    r = w.execution("main", SCOPE)
    for c in first:
        r.run_case(c)
    p, read, begun, slow = w.provider, w.provider.read, [], []

    def reading():
        if len(begun) == 3 and not slow:
            slow.append(p.seconds)
            p.seconds += 10_000
        return read()

    p.read = reading
    p.on_clock = lambda q: setattr(q, "seconds", q.seconds + 5) if begun and not slow else None      # a poll at every forward
    h = r.model.register_forward_pre_hook(lambda *a: begun.append(p.seconds))
    with pytest.raises(Exception, match="execution_time_limit") as e:
        r.run_case(case)
    h.remove()
    assert slow and len(begun) == 3, "a forward began after the poll had used up the time"
    assert "execution_time_limit" in str(e.value) and not r.successful(case)
