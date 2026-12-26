"""TV-1-P4.1, R2 and D3: what an account has found is kept whatever becomes of the statements about it. OFFLINE / SYNTHETIC.

Every request is one of the researcher's command on a real workspace; ``desk.on`` is a new process that knows only what is on disk. Expected
amounts are written out by hand: 800 cents an hour, the replacement of 540 s costs 120 cents, 700 are allowed."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

import test_tv_p4_reconciliation as K
import test_tv_p4_workflow as T
from selfcorr.authorization import researcher as A
from selfcorr.authorization.liabilities import UNCONFIRMED, Liabilities
from selfcorr.testing import tv_execution_world as W
from selfcorr.testing import tv_runpod_world as V
from selfcorr.validation.technical import workflow as WF

base, desk, gate = T.base, T.desk, T.gate
reconcile, lost, refused, ACCOUNT = K.reconcile, K.lost, T.refused, K.ACCOUNT
RUNNING = "the provider says that this machine is running"


def books(desk):
    """The account as a new process reads it."""
    return Liabilities(A.load_workspace(desk.w.workspace).consumption(desk.w.inputs.configuration.plan_sha256))


def highest(desk, account=ACCOUNT):
    return max((r["billed_minor_units"] or 0 for r in desk.records if r["allocation_id"] == account), default=0)


def replacement(desk, at=9000, **kw):
    """(exit code or "loading", text) of a machine that takes the place of the other one."""
    return desk.on("podB", at, at + 420, **kw).run()


# -- the reproduction ------------------------------------------------------------------------------------------------------------------------


def test_a_bill_of_1001_cents_survives_the_refused_finalization(desk, gate):
    """10 cents are recorded. The provider now says 1,001 and that the Pod runs; the account is called final. It is not, and 1,001 are kept."""
    lost(desk, bill=10)
    assert highest(desk) == 10
    launches = desk.launches
    desk.on(at=200, bill=1001)
    assert RUNNING in reconcile(desk, ACCOUNT, "--final", code=2)
    assert highest(desk) == 1001                       # read from the files again
    assert books(desk).outstanding("podA") == ["the end of its last life", UNCONFIRMED] and "podA" not in books(desk).final
    assert all(r.get("final_reference") is None and (r.get("machine") or {}).get("ended_at") is None for r in desk.records)
    n = len(desk.records)
    desk.on(at=200, bill=1001)
    assert RUNNING in reconcile(desk, ACCOUNT, "--final", code=2) and len(desk.records) == n             # the same again adds nothing
    code, text = replacement(desk)                     # and a later process may start nothing: 1,001 + 120
    assert code == 2 and "money_minor_units: 1121" in text and desk.launches[:len(launches)] == launches


# -- every way to be refused ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("more, state, said", [
    (["--final"], {}, RUNNING), (["--ended-at", V.iso(150)], {}, RUNNING), (["--released-at", V.iso(150)], {}, RUNNING),
    (["--ended-at", V.iso(20)], dict(simState="down"), "its end lies before"), (["--ended-at", V.iso(4000)], dict(simState="down"), "or in the future"),
    (["--released-at", V.iso(20)], dict(simState="down"), "its release lies before"), (["--released-at", V.iso(4000)], dict(simState="down"), "or in the future"),
    (["--ended-at", V.iso(100), "--released-at", V.iso(4000), "--final"], dict(simState="down"), "its release lies before"),
    (["--final"], dict(simState="down", simLocked=None, simId="podB"), "not about the Pod"), (["--final"], dict(simState="down", stopAt=None), None)])
def test_no_refusal_loses_the_bill(desk, gate, more, state, said):
    lost(desk, bill=10)
    desk.on(at=200, bill=590, state=state)
    if said is None:                                   # complete: it ended, nothing is stored, the bill is there
        assert reconcile(desk, ACCOUNT, *more)["observed_minor_units"] == 590 and "podA" in books(desk).final
    else:
        assert said in reconcile(desk, ACCOUNT, *more, code=2)
        assert books(desk).machines[ACCOUNT].ended_at is None and books(desk).machines[ACCOUNT].released_at is None and "podA" not in books(desk).final
    assert highest(desk) == 590
    code, text = replacement(desk)
    assert code == 2 and "money_minor_units: 710" in text      # 590 + 120, never 590 twice or 600


def test_what_a_person_read_is_kept_beside_a_refused_statement(desk, gate):
    """Nobody answers; the invoice says 590 cents and the stated end is impossible."""
    lost(desk, bill=10)
    desk.on(at=200, down=["pod", "bill"])
    assert "or in the future" in reconcile(desk, ACCOUNT, "--billed-minor-units", 590, "--ended-at", V.iso(4000), code=2)
    assert highest(desk) == 590 and books(desk).machines[ACCOUNT].ended_at is None


@pytest.mark.parametrize("down, raw, kept, said", [
    (["bill"], None, 0, "running"), (["pod"], None, 590, "it lacks the end"), ([], "pod", 590, "malformed"), ([], "bill", 0, "malformed")])
def test_one_silent_or_wrong_source_takes_nothing_of_the_other(desk, gate, down, raw, kept, said):
    lost(desk)
    desk.on(at=200, bill=590, down=down)
    if raw:
        desk.cloud.raw[raw] = b"{"
    assert said in reconcile(desk, ACCOUNT, "--final", code=2)
    assert highest(desk) == kept
    # seen running at 200 s, unless nobody said so
    assert books(desk).machines[ACCOUNT].observed_seconds == (60 if "pod" in down or raw == "pod" else 200)


def test_an_answer_that_nobody_expected_loses_nothing(desk, gate, monkeypatch):
    lost(desk)
    desk.on(at=200, bill=590)
    monkeypatch.setattr(type(desk.w.inputs.monitor), "state", lambda *a: 1 / 0)
    text = reconcile(desk, ACCOUNT, "--final", code=2)
    assert "could not be read (ZeroDivisionError)" in text and highest(desk) == 590


@pytest.mark.parametrize("rows, said", [
    ([{"simPod": "podB", "simHour": V.iso(0), "simAmount": 10.01}], "another Pod"), ([{"simPod": "podA", "simHour": V.iso(0), "simAmount": -1}], "invalid"),
    ([{"simPod": "podA", "simHour": V.iso(7200), "simAmount": 1}], "invalid"), ({"no": "rows"}, "malformed")])
def test_a_wrong_or_foreign_bill_is_never_recorded(desk, gate, rows, said):
    lost(desk, bill=10)
    desk.on(at=200, state=dict(simState="down"))
    desk.cloud.rows["podA"] = rows
    assert said in reconcile(desk, ACCOUNT, "--final", code=2)
    desk.on(at=200, state=dict(simState="down"))
    desk.cloud.rows["podA"] = rows
    out = reconcile(desk, ACCOUNT)
    assert said in out["not_answered"]["bill"] and highest(desk) == 10


def test_an_old_bill_is_no_bill(desk, gate):
    lost(desk, bill=10)
    desk.on(at=200, bill=590)
    desk.cloud.lag = 31
    reconcile(desk, ACCOUNT)
    assert highest(desk) == 10 and books(desk).machines[ACCOUNT].observed_seconds == 60


# -- higher, lower, repeated, late ------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("bills, kept", [((10, 590, 40, 590), 590), ((590, 10), 590), ((None, 590, None), 590), ((0, 0), 0)])
def test_the_highest_bill_counts_once(desk, gate, bills, kept):
    lost(desk)
    T.ends(desk, 60)
    for i, b in enumerate(bills):
        desk.on(at=200 + i, bill=b, state=dict(simState="down"))
        reconcile(desk, ACCOUNT)
    assert highest(desk) == kept
    code, text = replacement(desk)
    assert code == "loading" if kept < 581 else code == 2 and f"money_minor_units: {kept + 120}" in text
    assert T.expenditure(desk)["podA"]["retained_minor_units"] == max(kept, 14)          # 60 s are 14


def final(desk, bill, at=200, code=0):
    desk.on(at=at, bill=bill, state=dict(simState="down"))
    return reconcile(desk, ACCOUNT, "--final", code=code)


def test_a_higher_bill_after_the_last_word_opens_the_account_again(desk, gate):
    """D3. A lower or an equal one does not. With the same reference it can be called final again."""
    lost(desk)
    assert "podA" not in final(desk, 50)["outstanding"]
    for bill in (50, 40, None):
        desk.on(at=300, bill=bill, state=dict(simState="down"))
        assert "podA" not in reconcile(desk, ACCOUNT)["outstanding"]
    desk.on(at=400, bill=51, state=dict(simState="down"))
    assert reconcile(desk, ACCOUNT)["outstanding"]["podA"] == [UNCONFIRMED]
    assert "podA" not in final(desk, 51, at=500)["outstanding"] and "podA" in books(desk).final
    n = len(desk.records)
    final(desk, 51, at=500)
    assert len(desk.records) == n


def test_a_machine_that_runs_after_its_last_word_opens_it_too(desk, gate):
    lost(desk)
    final(desk, 50)
    desk.on(at=1000, bill=50)                          # the provider says it runs, and has done so since its beginning
    assert reconcile(desk, ACCOUNT)["outstanding"]["podA"] == ["the end of its last life", UNCONFIRMED]
    assert books(desk).machines[ACCOUNT].observed_seconds == 1000


def test_a_request_to_execute_opens_it_too(desk, gate):
    lost(desk)
    final(desk, 50)
    desk.on(at=1000, bill=90, own="elsewhere")
    refused(desk, "does not run on the Pod")
    assert "podA" not in books(desk).final and highest(desk) == 90


# -- what is seen while an account is asked for ---------------------------------------------------------------------------------------------------------


def test_a_shutdown_that_was_removed_bounds_nothing_any_more(desk, gate):
    """Recorded with a shutdown at 600 s. Later it runs without one: its cost goes on, also after 720 s."""
    lost(desk, stop=600)
    assert books(desk).seconds(ACCOUNT, _at(5000)) == 720
    desk.on(at=300, stop=600)
    reconcile(desk, ACCOUNT)
    assert books(desk).seconds(ACCOUNT, _at(5000)) == 720      # still armed: the bound stays
    desk.on(at=310, state=dict(stopAt=None))
    assert RUNNING in reconcile(desk, ACCOUNT, "--final", code=2)
    assert books(desk).seconds(ACCOUNT, _at(5000)) == 5000


def test_another_life_that_runs_is_known_from_then_on(desk, gate):
    """Only the old life has a record. The provider shows one that began at 1,000 s: at 2,000 s both have cost 60 (it ended at 60) and 1,000 s."""
    lost(desk)
    T.ends(desk, 60)
    desk.on(start=1000, at=1500, bill=20)
    assert RUNNING in reconcile(desk, ACCOUNT, "--final", code=2)
    x, other = books(desk), V.quote("podA", 1000).allocation_id
    assert (x.seconds(ACCOUNT, _at(2000)), x.seconds(other, _at(2000))) == (60, 1000) and x.outstanding("podA")[0] == "the end of its last life"


def _at(seconds):
    from datetime import timedelta

    return V.DAY + timedelta(seconds=seconds)


# -- interruptions --------------------------------------------------------------------------------------------------------------------------------------------


def test_the_process_ends_between_the_bill_and_the_last_word(desk, gate, monkeypatch):
    lost(desk, bill=10)
    desk.on(at=200, bill=590, state=dict(simState="down"))
    real = A.record_consumption

    def dies(*a, **k):
        if "final_reference" in k or (k.get("machine") or {}).get("ended_at"):
            raise W.Killed
        return real(*a, **k)

    monkeypatch.setattr(WF.W, "record_consumption", dies)
    with pytest.raises(W.Killed):
        reconcile(desk, ACCOUNT, "--final")
    monkeypatch.setattr(WF.W, "record_consumption", real)
    assert highest(desk) == 590 and books(desk).outstanding("podA") == ["the end of its last life", UNCONFIRMED]
    code, text = replacement(desk)
    assert code == 2 and "money_minor_units: 710" in text
    desk.on(at=9500, bill=590, state=dict(simState="down"))
    assert "podA" not in reconcile(desk, ACCOUNT, "--final")["outstanding"] and highest(desk) == 590


def test_a_bill_that_cannot_be_written_is_told(desk, gate, monkeypatch):
    lost(desk, bill=10)
    desk.on(at=200, bill=590)

    def full(*a, **k):
        raise OSError(28, "no space")

    monkeypatch.setattr(WF.W, "record_consumption", full)
    text = reconcile(desk, ACCOUNT, code=2)
    assert "unresolved consumption" in text and "590 minor units" in text


def test_a_volume_keeps_its_bill_beside_a_refused_release(desk, gate):
    v = dict(volume=dict(minor_units_per_month=672))
    lost(desk, quoted=v)
    desk.on(at=7200, down=["pod", "bill"], quoted=v)
    assert "or in the future" in reconcile(desk, "volume:vol1", "--billed-minor-units", 9, "--released-at", V.iso(9000), code=2)
    assert highest(desk, "volume:vol1") == 9 and books(desk).volumes["volume:vol1"].released_at is None
    assert "a volume is released" in reconcile(desk, "volume:vol1", "--billed-minor-units", 11, "--ended-at", V.iso(7000), code=2)
    assert highest(desk, "volume:vol1") == 11


def test_the_reproduction_in_processes_of_their_own(needs_models, tmp_path):
    """The first request, the refused account and the replacement each in a process that shares nothing but the workspace."""
    root, env = tmp_path / "x", {**os.environ, "PYTHONPATH": str(T.ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}

    def step(rented, *argv):
        r = subprocess.run([sys.executable, "-m", "selfcorr.testing.tv_researcher_command", str(root), json.dumps(
            {"machine": "x", "primary": T.SMOKE, "rented": rented}), argv[0], "--phase", "TV-1", *map(str, argv[1:])],
            capture_output=True, text=True, env=env, timeout=300)
        return r.returncode, r.stdout + r.stderr

    assert step(dict(at=60, bill=10, own="elsewhere"), "prepare", "--out", root / "m")[0] == 0
    code, text = step(dict(at=60, bill=10, own="elsewhere"), "run", "--manifest", root / "m" / "run_manifest.json", "--execute")
    assert code == 2 and "does not run on the Pod" in text
    code, text = step(dict(at=200, bill=1001), "reconcile", "--account", ACCOUNT, "--report", "invoice", "--final")
    assert code == 2 and RUNNING in text and "the bill is recorded" in text
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / "workspace" / "consumption").glob("*.json"))]
    assert max(r["billed_minor_units"] or 0 for r in records) == 1001
    b = dict(pod="podB", start=9000, stop=9420)
    assert step(b, "prepare", "--out", root / "n")[0] == 0
    code, text = step(b, "run", "--manifest", root / "n" / "run_manifest.json", "--execute")
    assert code == 2 and "money_minor_units: 1121" in text and "a model is loaded" not in text
