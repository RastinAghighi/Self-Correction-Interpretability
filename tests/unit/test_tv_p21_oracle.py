"""TV-1-P2.1: the charges of random histories against a second account that shares no code with the ledger. It knows only the
rules of the resource policy as they are written down, plain integers and a list of lines. OFFLINE / SYNTHETIC."""

from __future__ import annotations

import random

import pytest

from selfcorr.errors import SelfCorrError
from selfcorr.storage.ids import content_digest
from selfcorr.testing import tv_execution_world as W
from selfcorr.validation.technical.budget import Amounts
from selfcorr.validation.technical.campaign_ledger import CampaignRefused, UnitRequest, UnitResult
from selfcorr.validation.technical.monitor import observe

CASES = [f"natural-tv1-{k}-1" for k in ("ari", "alg", "num", "tok")]


class Paper:
    """Lines of [machine, pool, seconds, cents]. For each machine the highest clock and the highest bill that anybody saw."""

    def __init__(self):
        self.lines, self.top = [], {}

    def look(self, machine, clock, bill):
        a, b = self.top.get(machine, (0, 0))
        self.top[machine] = (max(a, clock or 0), max(b, bill or 0))

    def on(self, machine, but=None):
        mine = [x for x in self.lines if x[0] == machine and x is not but]
        return sum(x[2] for x in mine), sum(x[3] for x in mine)

    def missing(self, machine):
        """Seconds and cents that no line covers. A machine costs its bill, or 100 cents for each hour of its clock."""
        s, c = self.on(machine)
        clock, bill = self.top[machine]
        return max(clock - s, 0), max((clock * 100 + 3599) // 3600 - c, bill - c, 0)

    def cover(self, machine):
        s, c = self.missing(machine)
        if s or c:
            self.lines.append([machine, "first", s, c])

    def total(self, pool):
        s, c = (sum(x[i] for x in self.lines if x[1] == pool) for i in (2, 3))
        if pool == "first":
            for m in self.top:
                a, b = self.missing(m)
                s, c = s + a, c + b
        return s, c


@pytest.fixture(scope="module")
def base(needs_models, tmp_path_factory):
    return W.SyntheticCampaign(tmp_path_factory.mktemp("p21o"), dtype="float32")


class History:
    """Every step is done by the ledger and written on the paper; after each both must say the same."""

    def __init__(self, base, root, seed):
        self.rng, self.paper = random.Random(seed), Paper()
        self.w = base.fresh(root)
        self.w.quote = W.QUOTE
        self.w.resources = W.mini_resources(self.w, primary={"gpu_seconds": 40_000, "money_minor_units": 9_000},
                                            retry={"gpu_seconds": 3_000, "money_minor_units": 500})
        self.p, self.names, self.ledger, self.steps = self.w.provider, 0, None, []
        self.left, self.lost, self.machines = list(CASES), [], 1
        self.p.shutdown_after = 10 ** 7
        self.extra = 0

    def bill(self):
        return int(self.p.seconds * 100 / 3600) + self.extra

    def seen(self, clock=True, bill=True):
        real = type(self.p).read
        self.p.billed = self.bill()
        self.p.read = lambda: real(self.p)._replace(**({} if clock else {"allocated_seconds": None}),
                                                    **({} if bill else {"billed_minor_units": None}))
        self.paper.look(self.p.machine, int(self.p.seconds) if clock else None, self.bill() if bill else None)

    def check(self, step):
        self.steps.append(step)
        for retry, pool in ((False, "first"), (True, "again")):
            x = self.ledger.phase_use(self.w.resources.phase, retry)[0]
            assert (x.gpu_seconds, x.money_minor_units) == self.paper.total(pool), (pool, self.steps)

    def start(self):
        """A session of a new process. It pays 300 s and 9 cents and what the machine cost before."""
        self.p.seconds += self.rng.choice([0, 0, 13, 170])
        self.extra += self.rng.choice([0, 0, 4])
        self.document, authority = self.w.signed("main", CASES)
        self.ledger = self.w.ledger(authority, take_over="ended" if self.names else None)
        self.names += 1
        if self.rng.random() < 0.25:                   # refused: one figure is missing
            what = self.rng.choice(["clock", "bill"])
            self.seen(what != "clock", what != "bill")
            with pytest.raises(CampaignRefused):
                self.ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=9)
            self.paper.cover(self.p.machine)           # the other figure stays charged (TV-1-P2.3, R4)
            self.check("refused")
        self.seen()
        self.before = self.paper.missing(self.p.machine)
        self.key = self.ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=9)
        self.line = [self.p.machine, "first", 300 + self.before[0], 9 + self.before[1]]
        self.paper.lines.append(self.line)
        self.began, self.spent = self.p.seconds, 0
        self.check("start")
        for op, line in self.lost:                     # recovered: the notice makes a second attempt possible
            assert self.ledger.recover(op)[0].state == "failed"
            self.left.append(op.attempts[0].unit.slot.case_id)
            self.check("recover")
        self.lost = []

    def work(self):
        case = self.left.pop(self.rng.randrange(len(self.left)))
        again = any(a.unit.slot.case_id == case for a in self.ledger.attempts)
        unit = self.w.assignments(self.document).natural(case)[0].unit
        if again:
            unit = next(a.unit for a in self.ledger.attempts if a.unit.slot.case_id == case)
        self.seen()
        op = self.ledger.admit([UnitRequest(unit, Amounts(generated_tokens=32, storage_bytes=1 << 20, gpu_seconds=60, external_calls=0,
                                                          money_minor_units=2), metadata=100_000)],
                               execution_plan_sha256=self.document.binding_sha256)
        line = [self.p.machine, "again" if again else "first", 60, 2]
        self.paper.lines.append(line)
        self.check(f"admit {case}{' again' if again else ''}")
        took = self.rng.randrange(1, 60)
        self.p.seconds += took
        end = "settle" if again else self.rng.choice(["settle", "settle", "unknown", "dies"])
        if end == "dies":
            self.p.report()
            self.ledger._session = None                # the end of the process: session and operation stay reserved
            self.lost.append((op, line))
            self.ledger = None
            self.steps.append("dies")
            return
        charge = took if end == "settle" else 60       # an unknown use keeps the reservation
        used = Amounts(generated_tokens=20, storage_bytes=1000, external_calls=0, **(
            dict(gpu_seconds=took, money_minor_units=2) if end == "settle" else dict(gpu_seconds=None, money_minor_units=None)))
        out, sha = [UnitResult("completed", used)], content_digest(op.key)
        self.ledger.commit(op, self.ledger.commitment(op, out, result_sha256=sha, result_bytes=1))
        self.ledger.settle_operation(op, out, evidence="oracle", result_sha256=sha)
        line[2], self.spent = charge, self.spent + charge
        self.check(f"{end} {took}")

    def stop(self, last):
        self.p.seconds += self.rng.randrange(0, 40)
        self.extra += self.rng.choice([0, 6])
        if last and self.rng.random() < 0.6:           # longer than its reservation, and seen: no session follows such a one
            self.p.seconds += 700
            self.seen()
            assert self.ledger.consumption_problem(observe(self.p)) is None
            self.check("idle seen")
        clock, bill = self.rng.choice([(True, True), (True, True), (False, True), (True, False), (False, False)])
        self.seen(clock, bill)
        own = max(int(self.p.seconds - self.began) - self.spent, 0)
        s, c = self.paper.on(self.p.machine, but=self.line)
        if self.steps[-1] == "idle seen" and not clock:
            own = 0                                    # the process forgot its own time as well
        clock_, bill_ = self.paper.top[self.p.machine]
        top = clock_, max(bill_, (clock_ * 100 + 3599) // 3600)
        want = [max(own + self.before[0], top[0] - s, 0 if clock else self.line[2]), max(self.before[1], top[1] - c, 0 if bill else self.line[3])]
        self.ledger.settle_overhead(self.key, gpu_seconds=own, money_minor_units=0, evidence="oracle")
        self.line[2:] = want
        self.check(f"stop {clock} {bill}")
        for _ in range(2):                             # the late bill, and the same again
            self.extra += 3 if _ == 0 else 0
            self.seen()
            self.paper.cover(self.p.machine)
            self.ledger.charge_allocation("late")
            self.check("late")
        self.ledger.close()
        self.ledger = None
        if self.rng.random() < 0.5:                    # the next session rents another machine
            self.machines += 1
            self.p.machine, self.p.seconds, self.extra = f"sim-allocation-{self.machines}", self.p.seconds, 0

    def run(self):
        for i in range(5):
            self.start()
            while self.ledger is not None and self.left and self.rng.random() < 0.7:
                self.work()
            if self.ledger is not None:
                self.stop(i == 4)
        _, authority = self.w.signed("main", CASES, accounting_only=True)
        self.p.read = lambda: (_ for _ in ()).throw(OSError("no provider any more"))
        self.ledger = self.w.ledger(authority, take_over="reader")
        self.check("another process, without a provider")
        self.ledger.close()


@pytest.fixture(scope="module")
def histories(base, tmp_path_factory):
    """Each history once: (history, what went wrong or ``None``)."""
    out = []
    for seed in range(24):
        h, wrong = History(base, tmp_path_factory.mktemp(f"h{seed}"), seed), None
        try:
            h.run()
        except (AssertionError, SelfCorrError) as exc:
            wrong = f"{type(exc).__name__}: {exc}; {h.steps}"
        out.append((h, wrong))
    return out


@pytest.mark.parametrize("seed", range(24))
def test_the_ledger_and_the_paper_agree(histories, seed):
    h, wrong = histories[seed]
    assert wrong is None, wrong
    for machine, (clock, bill) in h.paper.top.items():         # and never less than what was seen of any machine
        s, c = h.paper.on(machine)
        assert s >= clock and c >= bill


def test_the_histories_contain_what_they_are_for(histories):
    text = "\n".join(x for h, _ in histories for x in [*h.steps, f"{h.machines} machines"])
    for what in ("again", "unknown", "dies", "recover", "stop False False", "stop True False", "stop False True", "late", "idle seen", "2 machines", "3 machines"):
        assert what in text, what
