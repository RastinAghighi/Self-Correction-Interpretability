"""TV-1-P2: phases, sessions, metadata and paid time in the campaign ledger. No model runs; the provider is simulated."""

from __future__ import annotations

import json

import pytest

from selfcorr.authorization.verify import AuthorizationRefused
from selfcorr.errors import SelfCorrError
from selfcorr.storage.ids import content_digest
from selfcorr.testing import tv_execution_world as W
from selfcorr.validation.technical.budget import Amounts, PhaseLimit
from selfcorr.validation.technical.campaign_ledger import CampaignLedger, CampaignRefused, UnitRequest, UnitResult
from selfcorr.validation.technical.metadata import session_bytes
from selfcorr.validation.technical.resources import REASON_CHARACTERS

A, B, C, D = (f"natural-tv1-{k}-1" for k in ("ari", "alg", "num", "tok"))
SCOPE, ADMIN = [A, B, C, D], 1 << 20
SESSION = session_bytes()


@pytest.fixture(scope="module")
def base(needs_models, tmp_path_factory):
    return W.SyntheticCampaign(tmp_path_factory.mktemp("p2"), dtype="float32")


class Campaign:
    def __init__(self, base, root, **limits):
        self.w = base.fresh(root)
        self.w.quote = W.QUOTE
        self.w.resources = W.mini_resources(self.w, administrative=ADMIN, **limits)

    def open(self, name="main", take_over=None, session=True, **kw):
        self.document, self.authority = self.w.signed(name, SCOPE)
        self.plans = self.w.assignments(self.document)
        self.ledger = self.w.ledger(self.authority, take_over=take_over, **kw)
        if session:
            self.key = self.ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=9)
        return self.ledger

    def request(self, case, metadata=100_000, **over):
        bound = dict(generated_tokens=32, storage_bytes=1 << 20, gpu_seconds=60, external_calls=0, money_minor_units=2)
        return UnitRequest(self.plans.natural(case)[0].unit, Amounts(**{**bound, **over}), metadata=metadata)

    def admit(self, *requests):
        return self.ledger.admit(list(requests), execution_plan_sha256=self.document.binding_sha256)

    def settle(self, op, *out):
        sha = content_digest(op.key)
        self.ledger.commit(op, self.ledger.commitment(op, list(out), result_sha256=sha, result_bytes=1))
        return self.ledger.settle_operation(op, list(out), evidence="test", result_sha256=sha)

    def close(self, seconds=0):
        self.ledger.settle_overhead(self.key, gpu_seconds=seconds, money_minor_units=0, evidence="test")
        self.ledger.close()

    def use(self, retry=False):
        return self.ledger.phase_use(self.w.resources.phase, retry)


USED = Amounts(generated_tokens=20, storage_bytes=1000, gpu_seconds=5, external_calls=0, money_minor_units=1)


# -- correction 2: the overhead of sessions belongs to a phase -----------------------------------------------------------------------------


def test_a_phase_pays_for_its_sessions_also_without_a_policy(base, tmp_path):
    """The reproduced omission: four sessions had used 1,200 s of a phase of 1,000 s, and the phase saw none of them."""
    w = base.fresh(tmp_path)
    ids = tuple(c.case_id for c in w.plan.cases if c.phase == "TV-1")
    phase = PhaseLimit(name="TV-1", case_ids=ids, limits=w.configuration.allocation.total.model_copy(update={"gpu_seconds": 1000}))
    document, authority = w.signed("main", SCOPE)
    for _ in range(3):
        with w.ledger(authority, phases=[phase]) as ledger:
            ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=10)
    with w.ledger(authority, phases=[phase]) as ledger:
        with pytest.raises(CampaignRefused, match="phase TV-1: gpu_seconds: 1200 needed, 1000 available"):
            ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=10)
        unit = w.assignments(document).natural(A)[0].unit

        def ask(seconds):
            return ledger.admission_problems([UnitRequest(unit, USED.model_copy(update={"gpu_seconds": seconds}))])

        assert ask(100) == [] and any("phase TV-1" in p for p in ask(101))
        assert ledger.report()["primary"]["remaining"]["gpu_seconds"] > 60_000        # the campaign had plenty left


def test_overhead_without_a_phase_counts_against_each_and_a_wrong_name_is_refused(base, tmp_path):
    w = base.fresh(tmp_path)
    limits = w.configuration.allocation.total.model_copy(update={"gpu_seconds": 500})
    phases = [PhaseLimit(name=n, case_ids=(c,), limits=limits) for n, c in (("one", A), ("two", B))]
    document, authority = w.signed("main", SCOPE)
    with w.ledger(authority) as old:                   # as it was recorded before: nobody said for which phase
        old.reserve_overhead("session", gpu_seconds=300, money_minor_units=1)
    ledger = CampaignLedger(authority, w.configuration, w.work, monitor=w.provider)
    ledger.open()
    ledger.phases = tuple(phases)
    assert [ledger.overhead_of(p.name).gpu_seconds for p in phases] == [300, 300] and ledger.overhead.gpu_seconds == 300
    with pytest.raises(CampaignRefused, match="belongs to one phase"):
        ledger.reserve_overhead("session", gpu_seconds=1, money_minor_units=1)
    ledger.reserve_overhead("session", gpu_seconds=200, money_minor_units=1, phase="one")
    assert [ledger.overhead_of(p.name).gpu_seconds for p in phases] == [500, 300]
    unit = w.assignments(document).natural(A)[0].unit
    assert any("phase one" in p for p in ledger.admission_problems([UnitRequest(unit, USED)]))
    ledger.close()


def test_restarts_and_other_names_renew_nothing_and_never_use_the_retry_pool(base, tmp_path):
    c = Campaign(base, tmp_path, primary={"gpu_seconds": 1000})
    for name in ("main", "second"):
        c.open(name)
        c.w.provider.seconds += 250
        c.close(250)
    with pytest.raises(CampaignRefused, match="phase TV-1, primary: gpu_seconds"):       # 500 + 300 + 120 kept, and 100 passed unused
        c.w.provider.seconds += 100
        c.open("third")
    c.ledger.close()
    assert c.use(True) == (c.use(True)[0], (0, 0), 0) and c.use(True)[0].gpu_seconds == 0


# -- paid time of one allocation ----------------------------------------------------------------------------------------------------------------


def test_time_between_sessions_is_charged_once(base, tmp_path):
    c = Campaign(base, tmp_path)
    c.w.provider.seconds = 40                          # the machine runs before anything starts
    c.open()
    assert c.use()[0].gpu_seconds == 340
    c.w.provider.seconds += 100
    c.close(100)
    assert c.use()[0].gpu_seconds == 140
    c.w.provider.seconds += 60                         # nobody works
    c.open("second")
    assert c.use()[0].gpu_seconds == 140 + 60 + 300
    op = c.admit(c.request(A))
    c.w.provider.seconds += 5
    c.settle(op, UnitResult("completed", USED, metadata=10))
    c.w.provider.seconds += 10
    c.close(10)
    assert c.use()[0].gpu_seconds == c.w.provider.seconds == 215
    c.w.provider.machine, c.w.provider.seconds = "sim-allocation-2", 30          # a new machine has a clock of its own
    c.open("third")
    c.close(0)
    assert c.use()[0].gpu_seconds == 245


def test_time_after_the_last_session_and_a_late_bill_are_charged_once(base, tmp_path):
    c = Campaign(base, tmp_path, primary={"gpu_seconds": 500, "money_minor_units": 60})
    c.open()
    c.w.provider.seconds += 30
    c.close(30)
    c.open("last", session=False)
    c.w.provider.seconds += 90
    assert c.ledger.charge_allocation("shutdown").gpu_seconds == 90 and c.use()[0].gpu_seconds == 120
    assert c.ledger.charge_allocation("again") == c.ledger.charge_allocation("again") and c.use()[0].gpu_seconds == 120
    c.w.provider.billed = 70                           # the final bill is above the limit of 60: recorded, and nothing follows
    assert c.ledger.charge_allocation("final bill").money_minor_units > 0 and c.use()[0].money_minor_units == 70
    with pytest.raises(CampaignRefused, match="money_minor_units"):
        c.ledger.reserve_overhead("session", gpu_seconds=1, money_minor_units=0)
    assert c.ledger.resources()["overhead"]["money_minor_units"] == 70
    c.w.provider.billed = None                         # the simulated bill follows the clock again
    read = c.w.provider.read
    for field in ("allocated_seconds", "billed_minor_units"):
        c.w.provider.read = lambda f=field: read()._replace(**{f: None})
        with pytest.raises(CampaignRefused, match="no source for"):
            c.ledger.charge_allocation("unreadable")
    c.w.provider.read = read
    c.ledger.close()
    c.open("reader", session=False)
    assert c.use()[0].money_minor_units == 70 and c.use()[0].gpu_seconds == 120
    c.ledger.close()


def test_a_bill_above_the_signed_limits_is_still_recorded_whole(base, tmp_path):
    c = Campaign(base, tmp_path)
    c.open(session=False)
    c.w.provider.billed = 10**6
    assert c.ledger.usage()["money_minor_units"]["limit"] < 10**6
    c.ledger.charge_allocation("final bill")
    assert c.use()[0].money_minor_units == 10**6 and c.ledger.usage()["money_minor_units"]["over_limit"] > 0
    c.ledger.close()
    c.open("reader", session=False)
    assert c.use()[0].money_minor_units == 10**6
    with pytest.raises(CampaignRefused, match="money_minor_units"):
        c.ledger.reserve_overhead("session", gpu_seconds=1, money_minor_units=0)
    c.ledger.close()


def test_the_bill_counts_where_it_is_higher_and_an_unreadable_one_keeps_the_reservation(base, tmp_path):
    c = Campaign(base, tmp_path, primary={"money_minor_units": 1000})
    c.w.provider.billed = 50
    c.open()
    assert c.use()[0].money_minor_units == 59
    c.w.provider.billed = 80
    c.close()
    assert c.use()[0].money_minor_units == 80
    c.open("second")
    reserved = c.use()[0]
    c.w.provider.seconds, c.w.provider.billed = 3, 81
    c.w.provider.machine = None                        # the provider no longer says which machine this is
    c.close()
    assert c.use()[0] == reserved


def test_a_minimum_charge_is_reserved_once_for_each_machine(base, tmp_path):
    c = Campaign(base, tmp_path)
    c.w.quote = W.QUOTE.model_copy(update={"startup_minor_units": 40, "minimum_seconds": 720})
    for name, want in (("main", 9 + 40 + 20), ("second", 60 + 9)):
        c.open(name)
        assert c.use()[0].money_minor_units == want
        c.close()
        c.w.provider.billed = 60
    assert c.use()[0].money_minor_units == 60


# -- metadata pools ---------------------------------------------------------------------------------------------------------------------------------


def test_an_exact_fit_is_admitted_and_one_byte_more_is_not(base, tmp_path):
    room = 100_000
    c = Campaign(base, tmp_path, primary_metadata_bytes=ADMIN + SESSION + room)
    c.open()
    assert c.ledger.admission_problems([c.request(A, room)]) == []
    assert c.ledger.admission_problems([c.request(A, room + 1)]) == [
        f"phase TV-1, primary: metadata_bytes: {ADMIN + SESSION + room + 1} needed with everything charged and kept, at most {ADMIN + SESSION + room}"]
    c.admit(c.request(A, room - 10))                   # outstanding reservations compete
    assert c.ledger.admission_problems([c.request(B, 10)]) == [] and c.ledger.admission_problems([c.request(B, 11)])
    assert any("no metadata bound" in p for p in c.ledger.admission_problems([c.request(B, None)]))
    assert any("no metadata bound" in p for p in c.ledger.admission_problems([c.request(B, (1 << 20) + 1)]))
    c.close()


def test_the_pool_of_the_campaign_binds_while_the_phase_has_room(base, tmp_path):
    c = Campaign(base, tmp_path, primary_metadata_bytes=ADMIN + 200_000, campaign_primary_metadata=ADMIN + 200_000)
    c.open()
    c.ledger.policy = c.w.resources.model_copy(update={"metadata_primary_bytes": ADMIN + 50_000})
    problems = c.ledger.admission_problems([c.request(A, 100_000)])
    assert len(problems) == 1 and problems[0].startswith("campaign, primary: metadata_bytes")
    c.close()


def test_success_returns_metadata_and_a_failure_keeps_it(base, tmp_path):
    c = Campaign(base, tmp_path)
    c.open()
    one = c.admit(c.request(A))
    c.settle(one, UnitResult("completed", USED, metadata=700))
    two = c.admit(c.request(B))
    c.settle(two, UnitResult("failed", USED, failure="out_of_memory", failure_evidence_sha256="0" * 64))
    assert c.use()[2] == SESSION + 700 + 100_000
    more = c.admit(c.request(C, 500))
    c.settle(more, UnitResult("completed", USED, metadata=501))
    assert any("more metadata than their bound" in p for p in c.ledger.admission_problems([c.request(D)]))
    before = c.ledger.resources()["pools"]
    c.close()
    c.open("second", session=False)
    assert c.ledger.resources()["pools"]["retry"] == before["retry"] and c.use()[2] == SESSION + 700 + 100_000 + 501
    c.ledger.close()


def test_a_removed_or_changed_metadata_entry_is_found_on_replay(base, tmp_path):
    c = Campaign(base, tmp_path)
    c.open()
    c.settle(c.admit(c.request(A)), UnitResult("completed", USED, metadata=700))
    c.close()
    files = [p for p in tmp_path.rglob("*.json") if '"metadata":[' in p.read_text(encoding="utf-8")]
    assert len(files) >= 2
    for p in files:
        raw = p.read_bytes()
        d = json.loads(raw)
        d["detail"].pop("metadata")
        p.write_text(json.dumps(d, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
        with pytest.raises(SelfCorrError):
            c.open("reader", session=False)
        p.write_bytes(raw)


def test_administrative_growth_stops_admission_and_leaves_room_to_finish(base, tmp_path):
    c = Campaign(base, tmp_path)
    c.open()
    room = ADMIN - c.ledger.administrative()
    report = tmp_path / "reports"
    report.mkdir()
    c.ledger.administrative_roots = (report,)
    c.ledger.admit_administrative(1000, "a report")
    with pytest.raises(CampaignRefused, match="administrative metadata: a report"):
        c.ledger.admit_administrative(room, "a report")
    (report / "big.json").write_bytes(b"x" * room)
    assert any("administrative metadata" in p for p in c.ledger.admission_problems([c.request(A)]))
    c.ledger.administrative_roots = ()
    c.close()
    with pytest.raises(CampaignRefused, match=f"at most {REASON_CHARACTERS} characters"):
        c.open("main", take_over="x" * (REASON_CHARACTERS + 1))


# -- who may use the limits -----------------------------------------------------------------------------------------------------------------------------


def test_the_owner_signs_the_policy_and_the_phase(base, tmp_path):
    c = Campaign(base, tmp_path)
    w = c.w

    def opened(policies=None, **kw):
        _, authority = w.signed("main", SCOPE, policies=policies)
        w.ledger(authority, **kw)

    with pytest.raises(AuthorizationRefused, match="another resource policy"):
        opened({"resource_policy_sha256": "0" * 64})
    with pytest.raises(AuthorizationRefused, match="for phase 'TV-2'"):
        opened({"campaign_phase": "TV-2"})
    with pytest.raises(AuthorizationRefused, match="was not given"):
        opened(policy=None)
    with pytest.raises(AuthorizationRefused, match="another price quotation"):
        opened(quote=W.QUOTE.model_copy(update={"provider": "cheaper"}))
    with pytest.raises(AuthorizationRefused, match="another resource policy"):
        opened(policy=W.mini_resources(w, administrative=ADMIN, primary={"gpu_seconds": 5999}))
    with pytest.raises(AuthorizationRefused, match="no others are added"):
        opened(phases=[PhaseLimit(name="x", case_ids=(A,), limits=w.configuration.allocation.total)])


def test_the_earlier_provisional_allowance_admits_no_real_work(base, tmp_path):
    w = base.fresh(tmp_path)
    _, authority = w.signed("main", SCOPE)
    ledger = CampaignLedger(authority, w.configuration, w.work, monitor=w.provider)
    assert ledger._policy_problems() == []

    class Production:
        synthetic = False

    ledger.authority = Production()
    assert "provisional metadata allowance" in ledger._policy_problems()[0]


def test_a_campaign_with_a_policy_never_continues_without_or_with_another(base, tmp_path):
    c = Campaign(base, tmp_path)
    c.open()
    c.close()
    c.w.resources = W.mini_resources(c.w, administrative=ADMIN, primary={"gpu_seconds": 5999})
    with pytest.raises(CampaignRefused):
        c.open("second")
    c.w.resources = None
    with pytest.raises(CampaignRefused):
        c.open("third")


def test_no_work_without_the_session_and_none_of_another_phase(base, tmp_path):
    c = Campaign(base, tmp_path)
    c.open(session=False)
    assert "the machine time of this session was never reserved" in c.ledger.admission_problems([c.request(A)])
    c.ledger.reserve_overhead("session", gpu_seconds=300, money_minor_units=9)
    other = c.w.resources.phase.model_copy(update={"case_ids": (B,)})
    c.ledger.policy = c.w.resources.model_copy(update={"phase": other})
    assert any("not a case of TV-1" in p for p in c.ledger.admission_problems([c.request(A)]))
    c.ledger.close()
