"""TV-1-P4: the account of a machine after its use, interruptions around it, and work that is complete while its provider changes.
OFFLINE / SYNTHETIC, through the commands of the researcher."""

from __future__ import annotations

import json

import pytest

import test_tv_p4_workflow as T
from selfcorr.authorization import researcher as A
from selfcorr.testing import tv_execution_world as W
from selfcorr.testing import tv_runpod_world as V
from selfcorr.validation.technical import workflow as WF

base, desk, gate = T.base, T.desk, T.gate
refused, ends, expenditure = T.refused, T.ends, T.expenditure
ACCOUNT = V.quote("podA").allocation_id


def reconcile(desk, account, *more, code=0):
    got, text = desk("reconcile", "--account", account, "--report", "invoice 7", *more)
    assert got == code, text
    return json.loads(text) if code == 0 else text


def lost(desk, bill=None, at=60, **kw):
    """A machine that was refused after ``at`` seconds."""
    desk.on(at=at, bill=bill, own="elsewhere", **kw)
    refused(desk, "does not run on the Pod")


def test_an_account_is_completed_step_by_step_and_permits_nothing(desk, gate):
    lost(desk)
    launches = desk.launches
    out = reconcile(desk, ACCOUNT)                     # the provider says it runs and has no bill
    assert out["not_answered"]["running"] is True and "bill" in out["not_answered"] and out["permits"] == []
    assert out["outstanding"]["podA"] == ["the end of its last life", "a bill", "the confirmation that the bill is final"]
    assert "running" in reconcile(desk, ACCOUNT, "--ended-at", V.iso(60), code=2)
    desk.on(at=200)
    desk.cloud.pods["podA"]["simState"] = "down"       # it has ended; seen at 200 s
    assert "it lacks a bill" in reconcile(desk, ACCOUNT, "--final", code=2)
    assert desk.records[-1]["machine"]["ended_at"] == V.iso(200)         # kept, though the account is not complete
    desk.on(at=90_000, down=["pod", "bill"])           # deleted: nobody answers, the researcher read the invoice
    done = reconcile(desk, ACCOUNT, "--billed-minor-units", 50, "--final")
    assert "podA" not in done["outstanding"] and done["observed_minor_units"] == 50 and "volume:vol1" in done["outstanding"]
    assert desk.launches == launches and len({r["number"] for r in desk.records}) == len(desk.records)
    n = len(desk.records)
    reconcile(desk, ACCOUNT, "--billed-minor-units", 50, "--final")
    assert len(desk.records) == n                      # the same again writes nothing


def test_reconciliation_lowers_no_observed_figure_and_opens_no_machine(desk, gate):
    lost(desk, bill=650)
    ends(desk, 60)
    desk.on(at=100, down=["pod", "bill"])
    reconcile(desk, ACCOUNT, "--billed-minor-units", 10, "--final")
    code, text = desk.on("podB", 1000, 1420).run()
    assert code == 2 and "money_minor_units: 770" in text      # 650 + 120 (TV-1-P4.1, D4)
    desk.on(at=2000, stop=2420)                                   # the machine whose account is final: the same limits hold, and it runs longer now
    code, text = desk.run()
    assert code == 2 and "at most 1800" in text


@pytest.mark.parametrize("more, said", [
    (["--ended-at", V.iso(20)], "before the last observation"), (["--ended-at", V.iso(4000)], "in the future"), (["--billed-minor-units", -1], "whole number")])
def test_an_impossible_account_is_refused(desk, gate, more, said):
    lost(desk)
    desk.on(at=100, down=["pod", "bill"])
    n = len(desk.records)
    assert said in reconcile(desk, ACCOUNT, *more, code=2) and len(desk.records) == n
    assert "no record of a machine" in reconcile(desk, "podZ@1", code=2)
    assert "released, it does not end" in reconcile(desk, "volume:vol1", "--ended-at", V.iso(90), code=2)


def test_a_contradiction_is_no_silence(desk, gate):
    """A bill of another Pod, an answer about another Pod, an old answer and a Pod that runs again: nothing is final."""
    lost(desk)
    stated = ("--ended-at", V.iso(60), "--released-at", V.iso(60), "--billed-minor-units", 20, "--final")
    desk.on(at=100, state=dict(simState="down"))
    desk.cloud.rows["podA"] = [{"simPod": "podB", "simHour": V.iso(0), "simAmount": 1}]
    assert "another Pod" in reconcile(desk, ACCOUNT, *stated, code=2)
    desk.on(at=100, state=dict(simId="podB"))
    assert "not about the Pod" in reconcile(desk, ACCOUNT, *stated, code=2)
    desk.on(at=100, start=80)
    assert "is running" in reconcile(desk, ACCOUNT, *stated, code=2)
    desk.on(at=100, state=dict(simState="down"))
    desk.cloud.lag = 86_400
    assert "stale" in reconcile(desk, ACCOUNT, *stated, code=2)
    reconcile(desk, ACCOUNT)
    assert all(r.get("machine", {}).get("ended_at") is None for r in desk.records)        # an old answer shows no end


def test_a_late_bill_binds_after_a_restart(desk, gate):
    lost(desk)
    ends(desk, 60)
    assert desk.on("podB", 1000, 1420).run()[0] == "loading"
    desk.on(at=2000, state=dict(simState="down"), bill=690)
    out = reconcile(desk, ACCOUNT)
    assert out["observed_minor_units"] == 690
    x = expenditure(desk)["podA"]
    assert (x["observed_minor_units"], x["retained_minor_units"], x["basis"]) == (690, 690, "observed bill")
    code, text = desk.on("podC", 3000, 3420).run(None, "--take-over", "it ended at the gate")
    assert code == 2 and "at most 700" in text


def test_a_released_volume_costs_no_more(desk, gate):
    v = dict(volume=dict(minor_units_per_month=672))
    lost(desk, quoted=v)
    desk.on(at=10 * 3600, down=["pod", "bill"], quoted=v)
    ends(desk, 60)
    out = reconcile(desk, "volume:vol1", "--released-at", V.iso(5 * 3600), "--billed-minor-units", 4, "--final")
    assert out["outstanding"] == {"podA": ["a bill", "the confirmation that the bill is final"]}
    x = json.loads(json.dumps(_scopes(desk, 500 * 3600)))
    assert x["volume:vol1"]["retained_minor_units"] == 5 and x["volume:vol1"]["reconciliation"] == "confirmed"


def _scopes(desk, at):
    """The expenditure at a later time, without any launch: from the ledger's own derivation."""
    from selfcorr.authorization.liabilities import Liabilities
    from datetime import timedelta

    records = A.load_workspace(desk.w.workspace).consumption(desk.w.inputs.configuration.plan_sha256)
    x = Liabilities(records)
    return {k: {"retained_minor_units": max(c, x.volumes[k].observed_bill or 0), "reconciliation": "confirmed" if not x.outstanding(k) else "outstanding"}
            for k, (_, c) in x.storage(V.DAY + timedelta(seconds=at)).items() if k in x.volumes}


@pytest.mark.parametrize("where", ["before the record", "after the record"])
def test_the_process_ends_around_the_record(desk, gate, monkeypatch, where):
    """Nothing starts without the record, and nothing is counted twice with it."""
    file = desk.on(at=600, bill=300).prepare()
    real = A.record_consumption

    def dies(*a, **k):
        if where == "after the record":
            real(*a, **k)
        if k["allocation_id"] == ACCOUNT:
            raise W.Killed

    monkeypatch.setattr(WF.W, "record_consumption", dies)
    with pytest.raises(W.Killed):
        desk.run(file)
    monkeypatch.setattr(WF.W, "record_consumption", real)
    assert desk.launches == [] and sum(r["allocation_id"] == ACCOUNT for r in desk.records) == (where == "after the record")
    desk.on(at=600, bill=300)
    assert desk.run(file)[0] == "loading"
    assert expenditure(desk)["podA"]["observed_minor_units"] == 300


def test_another_process_holds_the_accounting(desk, gate, monkeypatch):
    from contextlib import contextmanager

    from selfcorr.authorization import ledger as L

    file, real = desk.on().prepare(), L._os_lock

    @contextmanager
    def busy(path, **k):
        if path.name == "consumption.lock":
            raise L.LedgerRefused("busy")
        with real(path, **k):
            yield

    monkeypatch.setattr(L, "_os_lock", busy)
    refused(desk, "unresolved consumption", manifest=file)


def test_finished_work_stays_finished_when_the_machine_changes(needs_models, base, tmp_path, capsys):
    """Everything is complete; then the Pod is restarted, locked and replaced. Nothing is computed again and nothing is lost."""
    d = T.Desk(base, tmp_path, capsys, primary=None)
    d.on(bill=30)
    file = d.prepare()
    code, text = d.run(file)
    assert code == 0, text
    before = _analysis(d, bill=30, at=50)
    _, text = d.on(start=500, bill=30, state=dict(simLocked=True)).run()
    assert "locked" in text
    code, text = d.on("podB", 1000).run()
    assert code == 0 and '"launches": []' in text, text
    after = _analysis(d, pod="podB", start=1000)
    assert before["state"] == after["state"] == "complete" and before["cases"] == after["cases"]
    old, new = (x["resources"]["expenditure"]["scopes"]["podA"]["retained_minor_units"] for x in (before, after))
    assert new >= old >= 30


def _analysis(d, pod="podA", start=0, **kw):
    out = d.root / f"a-{pod}-{len(list(d.root.glob('a-*')))}"
    code, text = d.on(pod, start, **kw)("analyze", "--out", out)
    assert code == 0, text
    return json.loads((out / "analysis.json").read_text(encoding="utf-8"))
