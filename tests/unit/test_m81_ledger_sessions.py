"""M8.1 C1 and C2.1: one registered ledger per approved execution, one current session (D-346, D-347)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest

import selfcorr
from selfcorr.authorization import trust as T
from selfcorr.authorization.ledger import BudgetExhausted, ExecutionLedger, LedgerRefused
from selfcorr.authorization.verify import AuthorizationRefused
from selfcorr.testing import m8_authorization as A
from selfcorr.testing import target_builders as tb
from tests.unit.test_m8_readiness import BOUND

Q = {"questions": 10}


@pytest.fixture(scope="module")
def owner(tmp_path_factory):
    return A.DisposableSigner(tmp_path_factory.mktemp("key"))


@pytest.fixture
def make(owner, tmp_path):
    trust = T.load_synthetic_trust(owner.trust_directory(tmp_path / "trust"))
    ctx = tb.readiness_context("bounded_pretrained_validation", bound=BOUND)
    now = [A.T0 + timedelta(days=1)]

    def f(directory="A", *, approval=None, accounting_only=False, **plan):
        ap = approval or owner.approve(A.plan_for(ctx, limits=Q, **plan))
        return ExecutionLedger(tmp_path / directory, ap, trust, ctx, clock=lambda: now[0],
                               accounting_only=accounting_only)
    f.trust, f.now, f.root = trust, now, tmp_path
    return f


# ------------------------------------------------------------------------------------------------ C1
def test_another_directory_never_renews_the_limit(make):
    a = make("A").open()
    a.reserve("r", Q)
    for d in ("B", "A/inner"):
        with pytest.raises(LedgerRefused, match="another directory"):
            make(d).open(take_over="new location")
        assert not (make.root / d / "execution.json").exists()
    a.close()
    with pytest.raises(LedgerRefused, match="another directory"):            # also after a clean end
        make("B").open()


def test_a_copy_of_the_records_is_not_the_ledger(make):
    a = make("A").open()
    a.close()
    shutil.copytree(make.root / "A", make.root / "copy")
    make("A").open().reserve("r", Q)
    with pytest.raises(LedgerRefused, match="another directory"):
        make("copy").open()


def test_an_alternative_path_to_the_same_directory_is_the_same_ledger(make):
    a = make("A").open()
    a.reserve("r", {"questions": 4})
    a.close()
    (make.root / "x").mkdir()
    b = make("x/../A").open()
    assert b.remaining("questions") == 6 and list(b.outstanding()) == ["r"]
    b.close()
    link = make.root / "alias"
    made = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(make.root / "A")], capture_output=True) \
        if os.name == "nt" else os.symlink(make.root / "A", link)
    assert link.exists(), made
    c = make("alias").open()
    assert c.remaining("questions") == 6
    with pytest.raises(BudgetExhausted):
        c.reserve("s", {"questions": 7})


def test_registered_accounting_that_is_gone_is_never_recreated(make):
    a = make("A").open()
    a.reserve("r", Q)
    a.close()
    kept = make.root / "kept"
    (make.root / "A").rename(kept)
    for d in ("A", "B"):
        with pytest.raises(LedgerRefused, match="missing"):
            make(d).open()
    (make.root / "A").mkdir()
    with pytest.raises(LedgerRefused, match="missing"):
        make("A").open()
    (make.root / "A").rmdir()
    kept.rename(make.root / "A")                      # restored
    assert make("A").open().remaining("questions") == 0


def test_a_removed_last_reservation_is_noticed(make):
    a = make("A").open()
    a.reserve("r", {"questions": 1})
    a.reserve("s", {"questions": 2})
    a.close()
    (make.root / "A" / "reserve-000001.json").unlink()
    with pytest.raises(LedgerRefused, match="reservation record is missing"):
        make("A").open().usage()


def test_records_nobody_registered_are_refused(make):
    make("A").open().close()
    shutil.rmtree(make.trust.accounting_root)
    with pytest.raises(LedgerRefused, match="not registered"):
        make("A").open()


def test_a_changed_plan_neither_inherits_nor_resets(make):
    a = make("A").open()
    a.reserve("r", {"questions": 9})
    a.close()
    for d in ("A", "B"):
        with pytest.raises(LedgerRefused, match="changed plan"):
            make(d, title="a changed plan").open()
    assert make("A").open().remaining("questions") == 1


def test_different_approved_executions_are_independent(make):
    a, b = make("A").open(), make("B", execution_id="exec-other").open()
    a.reserve("r", Q)
    assert b.remaining("questions") == 10


def test_a_launch_interrupted_before_any_work_can_start_again(make):
    a = make("A")
    a.registry.mkdir(parents=True)
    a._publish = lambda *_: (_ for _ in ()).throw(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        a.open()
    assert (a.registry / "registration.json").exists() and not (make.root / "A" / "execution.json").exists()
    b = make("A").open()
    b.reserve("r", Q)


def test_the_production_accounting_location_is_fixed_and_required(owner, tmp_path, monkeypatch):
    d = owner.trust_directory(tmp_path / "p", purpose="production")
    monkeypatch.setattr(T, "production_trust_directory", lambda: d)
    monkeypatch.setattr(T, "_writable", lambda _d: False)       # a disposable stand-in; no owner identity is involved
    monkeypatch.setattr(T, "production_accounting_directory", lambda: tmp_path / "none")
    trust = T.load_production_trust()
    with pytest.raises(T.TrustRefused, match="accounting directory does not exist"):
        trust.accounting_root
    monkeypatch.undo()
    assert T.production_accounting_directory().is_absolute()


CHILD = """
import sys
from datetime import timedelta
from pathlib import Path
from selfcorr.authorization.ledger import ExecutionLedger
from selfcorr.authorization.trust import load_synthetic_trust
from selfcorr.contracts.execution_plan import SignedApproval
from selfcorr.testing import m8_authorization as A, target_builders as tb
root = Path(sys.argv[1]); ap = SignedApproval.model_validate_json((root / "ap.json").read_text("utf-8"))
ctx = tb.readiness_context("bounded_pretrained_validation", bound=ap.plan.bound.model_dump(exclude_none=True))
led = ExecutionLedger(root / sys.argv[2], ap, load_synthetic_trust(root / "trust"), ctx,
                      clock=lambda: A.T0 + timedelta(days=1))
while not (root / "go").exists(): pass
try:
    led.open(); led.reserve(sys.argv[2], {"questions": 10}); print("reserved")
except Exception as e: print("refused", type(e).__name__)
"""


@pytest.mark.parametrize("dirs", [("A", "B"), ("A", "A")], ids=["two_directories", "one_directory"])
def test_competing_launches_of_one_execution_yield_one_owner_of_the_budget(make, dirs):
    led = make("A")
    (make.root / "ap.json").write_text(led.approval.model_dump_json(), "utf-8")
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONPATH": str(Path(selfcorr.__file__).resolve().parents[1])}
    ps = [subprocess.Popen([sys.executable, "-c", CHILD, str(make.root), d], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, text=True, env=env) for d in dirs]
    (make.root / "go").touch()
    out = [p.communicate(timeout=120) for p in ps]
    assert sorted(o.split()[0] for o, _ in out) == ["refused", "reserved"], out


# ------------------------------------------------------------------------------------------------ C2.1
def test_a_superseded_session_can_change_nothing(make):
    old = make("A").open()
    old.reserve("r", {"questions": 1})
    new = make("A").open(take_over="the earlier process was observed to end")
    files = sorted(p.name for p in (make.root / "A").iterdir())
    for change in (lambda: old.reserve("late", {"questions": 1}), lambda: old.reserve("r", {"questions": 1}),
                   lambda: old.settle("r", {"questions": 1}, evidence="x"), lambda: old.working().__enter__(),
                   lambda: old.baseline("b", 1)):
        with pytest.raises(LedgerRefused, match="superseded"):
            change()
    old.close()
    assert sorted(p.name for p in (make.root / "A").iterdir()) == files
    with pytest.raises(LedgerRefused, match="already has an open session"):  # the replacement is still the open one
        make("A").open()
    new.settle("r", {"questions": 1}, evidence="records")
    new.reserve("n", {"questions": 9})
    new.close()
    assert make("A").open().remaining("questions") == 0


def test_nobody_takes_over_from_a_session_that_is_executing(make):
    a = make("A").open()
    with a.working():
        with pytest.raises(LedgerRefused, match="executing right now"):
            make("A").open(take_over="I believe it ended")
        a.reserve("r", {"questions": 1})
    assert make("A").open(take_over="it stopped").remaining("questions") == 9


# ------------------------------------------------------------------------------------------------ C2.2 (ledger part)
@pytest.mark.parametrize("end", ["expired", "revoked"])
def test_an_ended_approval_opens_only_for_accounting(make, end):
    a = make("A").open()
    a.reserve("done", {"questions": 2})
    a.reserve("unknown", {"questions": 3})
    a.close()
    resume = make("A")                                # constructed while still valid
    if end == "expired":
        make.now[0] = A.T0 + timedelta(days=31)
    else:
        A.revoke(make.trust.directory, executions=["exec-test-001"])
    with pytest.raises(AuthorizationRefused):
        resume.open()
    with pytest.raises(AuthorizationRefused):
        make("A")
    s = make("A", accounting_only=True).open()
    for key in ("done", "new"):
        with pytest.raises(AuthorizationRefused):
            s.reserve(key, {"questions": 2})
    s.settle("done", {"questions": 1}, evidence="durable records")
    assert list(s.outstanding()) == ["unknown"] and s.outstanding()["unknown"]["questions"] == 3 and s.remaining("questions") == 6
    assert s.authorization_problems()


def test_accounting_needs_an_execution_that_was_started_and_an_authentic_approval(make):
    with pytest.raises(LedgerRefused, match="never started"):
        make("A", accounting_only=True).open()
    ap = make("A").approval
    forged = ap.model_copy(update={"plan": A.plan_for(make("A").context, limits={"questions": 99})})
    with pytest.raises(AuthorizationRefused):
        make("A", approval=forged, accounting_only=True)


def test_settled_use_above_its_reservation_is_reported(make):
    a = make("A").open()
    a.reserve("r", {"questions": 1, "storage_bytes": 10})
    a.settle("r", {"questions": 1, "storage_bytes": 25}, evidence="measured")
    assert a.overruns() == {"r": {"storage_bytes": 15}}
    assert json.loads(next((make.root / "A").glob("settle-*.json")).read_text("utf-8"))["amounts"]["storage_bytes"] == 25
