"""M8.2 R1: free space is measured again before work reserved earlier continues (D-354).

Everything real except the disk: a disposable signed approval, the cumulative ledger, the M6 controller, the tiny model
with its capture hooks, an M5 store and killed child processes. ``free_bytes`` simulates the free space."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

import selfcorr
from selfcorr.activations.store.reader import ActivationReader
from selfcorr.authorization.ledger import LedgerRefused
from selfcorr.authorization.verify import AuthorizationRefused
from selfcorr.research.authorized_rounds import remaining_storage
from selfcorr.testing import m8_authorization as A
from selfcorr.testing import m81_fixtures as M

CODEC, TAKE, PLENTY = "zlib:6", "the child process exited with code 17", 10 ** 12
LATE = lambda: A.T0 + timedelta(days=31)                                                            # noqa: E731
LAYERS = 4


@pytest.fixture(scope="module")
def signer(tmp_path_factory):
    return A.DisposableSigner(tmp_path_factory.mktemp("key"))


def killed(root, signer, stage, *, batch=2, **kw):
    """An execution whose real child process was terminated at ``stage`` of its first round."""
    M.stored_rounds_world(root, signer=signer, codec=CODEC, **kw).led.close()
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONPATH": str(Path(selfcorr.__file__).resolve().parents[1])}
    p = subprocess.run([sys.executable, "-m", "selfcorr.testing.m81_fixtures", str(root), stage, CODEC, str(batch)],
                       capture_output=True, text=True, timeout=300, env=env)
    assert p.returncode == 17, p.stderr[-2000:]


def reopen(root, **kw):
    kw.setdefault("take_over", TAKE)
    r = counted(M.stored_rounds_world(root, codec=CODEC, **kw))
    if r.store._p("protocol.lock").exists():          # left by a process killed while it generated; the operator who saw
        r.store.acquire(break_lock=True)              # it end breaks the lock explicitly (the rule since M3)
        r.store.release()
    return r


def counted(r):
    r.forwards = []
    inner = r.env.executor.execute

    def execute(requests):
        r.forwards.append(len(requests))
        return inner(requests)
    r.env.executor.execute = execute
    return r


def interrupt():
    raise KeyboardInterrupt


class Disk:
    """Simulated free space; remembers how often it was measured."""

    def __init__(self, free):
        self.free, self.measured = free, 0

    def __call__(self):
        self.measured += 1
        return self.free


def go(r, free, **kw):
    disk = free if isinstance(free, Disk) else Disk(free)
    return M.stored_round(r, batch=kw.pop("batch", 2), free_bytes=disk, **kw)


def staging(r):
    return r.env.executor.capture_storage.config.temporary_bytes_bound


def one_attempt(r):
    """Encoded payload of one attempt at its token limit, from the bound of a question with two attempts."""
    per_question = r.bound.storage_bytes // r.bound.copies - M.METADATA
    assert r.bound.generation_attempts == 2 and per_question % 2 == 0
    return per_question // 2


def attempts(r):
    return {a.assignment_id: [(t.attempt_id, t.status) for t in r.store.history(a)] for a in r.train}


def shards(r):
    return {s: r.act.shard_path(s).read_bytes() for s in r.act.published_shards()}


def evidence(r):
    """All a pause must leave as it is."""
    return SimpleNamespace(admitted=r.ctl.admitted_ids(), reservations=r.led._load()[0], usage=r.led.usage(),
                           shards=shards(r)).__dict__


def science(r):
    """Accepted generations and every stored vector, by question."""
    reader, out = ActivationReader(r.act, strict=True), {}
    for a in r.train:
        m = r.store.read_marker(a.protocol_id, a.canonical_question_id)
        if m is None:
            continue
        trace, _ = r.store.read_trace(m["attempt_id"])
        man, = r.store.latest_attempt(m["attempt_id"]).capture_manifest_ids
        out[a.canonical_question_id] = (a.ordering.position, tuple(trace.generated_token_ids),
                                        {x: reader.read_layer(man, x).rows for x in range(LAYERS)})
    return out


def same_science(a, b):
    assert a.keys() == b.keys() and a
    for q in a:
        assert a[q][:2] == b[q][:2]
        for layer, rows in a[q][2].items():
            other = b[q][2][layer]
            assert rows and rows.keys() == other.keys() and all(torch.equal(v, other[p]) for p, v in rows.items())


@pytest.fixture(scope="module")
def clean(tmp_path_factory, signer):
    """Two rounds without any interruption."""
    r = counted(M.stored_rounds_world(tmp_path_factory.mktemp("clean"), signer=signer, codec=CODEC))
    assert [go(r, PLENTY).status for _ in range(2)] == ["ran", "ran"]
    return SimpleNamespace(science=science(r), admitted=r.ctl.admitted_ids(), usage=r.led.usage())


# ------------------------------------------------------------------------------- R1.1, R1.2, R1.5, R1.6, R1.8
@pytest.mark.parametrize("stage,admitted", [("after_reserve", 0), ("before_round", 0), ("after_intent", 2)])
def test_unstarted_work_waits_for_space_and_then_equals_the_uninterrupted_run(tmp_path, signer, clean, stage, admitted):
    killed(tmp_path, signer, stage)
    r = reopen(tmp_path)
    before = evidence(r)
    assert len(before["admitted"]) == admitted and len(before["reservations"]) == 1
    assert r.led.usage()["storage_bytes"]["outstanding"] == 2 * r.bound.storage_bytes
    need = 2 * r.bound.storage_bytes
    records = []
    # no space; durable space without staging; staging without durable space; one byte short; again and again
    for free in (0, need, staging(r), need + staging(r) - 1, need + staging(r) - 1, 0):
        x = go(r, free)
        assert x.status == "insufficient_storage" and "reservation stays charged" in x.detail, x
        assert f"{need} bytes" in x.detail and f"{staging(r)} bytes of staging" in x.detail
        assert evidence(r) == before and not r.forwards and not any(attempts(r).values())
        records.append(len(r.ctl.rounds()))
    assert len(set(records)) == 1                     # repeating a pause adds no record
    r.led.close()                                     # neither does another process
    r = reopen(tmp_path, take_over=None)
    assert go(r, need + staging(r) - 1).status == "insufficient_storage" and evidence(r) == before
    x = go(r, need + staging(r))                      # exactly enough: same approval, same reservation
    assert x.status == "ran" and len(r.forwards) == 2 and len(r.led._load()[0]) == 1 and not r.led.outstanding()
    assert len(r.ctl.admitted_ids()) == 2 and r.led.usage()["questions"]["settled"] == 2
    assert go(r, PLENTY).status == "ran"
    assert r.ctl.admitted_ids() == clean.admitted and len(r.forwards) == 4
    same_science(science(r), clean.science)
    for k in ("questions", "generation_attempts", "generated_tokens"):
        assert r.led.usage()[k] == clean.usage[k]


# ------------------------------------------------------------------------------------------------- R1.3, R1.5
def test_partly_executed_work_needs_only_what_it_may_still_write(tmp_path, signer, clean):
    """Question 1 is complete and question 2 was cut off in its first of two attempts."""
    killed(tmp_path, signer, "question-2")
    r = reopen(tmp_path)
    first, second = r.train[:2]
    done = attempts(r)
    assert len(done[first.assignment_id]) == len(done[second.assignment_id]) == 1
    before, kept = evidence(r), science(r)
    assert len(kept) == 1 and before["shards"]
    # by hand: one more attempt of question 2 and its whole metadata allowance; nothing for question 1
    need = one_attempt(r) + M.METADATA
    assert remaining_storage(r.ctl, r.store, r.env, r.train, r.bound) == need
    assert need < r.bound.storage_bytes < r.led.outstanding()["round-000000"]["storage_bytes"]
    rounds = []
    for _ in range(3):
        x = go(r, need + staging(r) - 1)
        assert x.status == "insufficient_storage" and "1 admitted question(s) are unfinished" in x.detail
        assert evidence(r) == before and not r.forwards            # nothing settled, lost, repeated or handed back
        assert [s for _, s in attempts(r)[second.assignment_id]] == ["failed_technical"]
        assert attempts(r)[first.assignment_id] == done[first.assignment_id]
        same_science(science(r), kept)
        rounds.append(len(r.ctl.rounds()))
    assert rounds[1] == rounds[2]                     # the first pause records the reconciliation, repeating it nothing
    # the reconciled attempt changes nothing about the requirement
    assert remaining_storage(r.ctl, r.store, r.env, r.train, r.bound) == need
    x = go(r, need + staging(r))
    assert x.status == "ran" and len(r.forwards) == 1              # only the second attempt of question 2
    assert attempts(r)[first.assignment_id] == done[first.assignment_id]
    assert [s for _, s in attempts(r)[second.assignment_id]] == ["failed_technical", "completed"]
    use = r.led.usage()
    assert use["questions"]["settled"] == 2 and use["generation_attempts"]["settled"] == 3
    assert not r.led.outstanding() and len(r.led._load()[0]) == len(r.led._load()[1]) == 1
    assert use["storage_bytes"]["settled"] <= 2 * r.bound.storage_bytes
    assert {k: v for k, v in shards(r).items() if k in before["shards"]} == before["shards"]
    assert go(r, PLENTY).status == "ran" and r.ctl.admitted_ids() == clean.admitted
    same_science(science(r), clean.science)


# ------------------------------------------------------------------------------------------------- R1.4, R1.7
@pytest.mark.parametrize("stage", ["after_collection", "after_commit", "before_settlement"])
def test_finished_work_is_settled_whatever_the_free_space(tmp_path, signer, stage):
    killed(tmp_path, signer, stage)
    r, disk = reopen(tmp_path), Disk(0)
    assert r.led.outstanding() and remaining_storage(r.ctl, r.store, r.env, r.train, r.bound) == 0
    done, kept = attempts(r), shards(r)
    x = go(r, disk)
    # nothing left to write: no measurement for it. "before_settlement" goes on to ask for a new round, which is refused
    assert (x.status, disk.measured) == (("budget_exhausted", 1) if stage == "before_settlement" else ("ran", 0))
    assert not r.forwards and attempts(r) == done and shards(r) == kept
    use = r.led.usage()["questions"]
    assert (use["settled"], use["outstanding"]) == (2, 0)
    assert go(r, 0).status == "budget_exhausted" and len(r.ctl.admitted_ids()) == 2 and not r.forwards


@pytest.mark.parametrize("why", ["expired", "revoked"])
def test_space_does_not_replace_a_valid_approval(tmp_path, signer, why):
    killed(tmp_path, signer, "question-2")
    r = reopen(tmp_path)
    assert go(r, 0).status == "insufficient_storage"
    r.led.close()
    if why == "revoked":
        A.revoke(tmp_path / "trust", executions=["exec-stored"])
    now = dict(now=LATE) if why == "expired" else {}
    with pytest.raises(AuthorizationRefused):
        reopen(tmp_path, take_over=None, **now)
    r, disk = reopen(tmp_path, take_over=None, accounting_only=True, **now), Disk(PLENTY)
    before = evidence(r)
    assert go(r, disk).status == "not_authorized" and disk.measured == 0
    assert evidence(r) == before and not r.forwards and r.led.usage()["questions"]["outstanding"] == 2


def test_a_revocation_during_the_pause_stops_the_open_session_and_finished_work_is_still_settled(tmp_path, signer):
    killed(tmp_path / "a", signer, "after_intent")
    r = reopen(tmp_path / "a")
    assert go(r, 0).status == "insufficient_storage"
    A.revoke(tmp_path / "a" / "trust", executions=["exec-stored"])
    assert go(r, PLENTY).status == "not_authorized" and not r.forwards
    A.revoke(tmp_path / "a" / "trust")                # valid again: the pause has lost nothing
    assert go(r, PLENTY).status == "ran" and len(r.forwards) == 2 and len(r.led._load()[0]) == 1
    killed(tmp_path / "b", signer, "after_collection")
    A.revoke(tmp_path / "b" / "trust", executions=["exec-stored"])
    r = reopen(tmp_path / "b", accounting_only=True)
    assert go(r, 0).status == "not_authorized" and not r.forwards
    assert r.led.usage()["questions"]["settled"] == 2 and not r.led.outstanding()


def test_a_superseded_session_gains_nothing_from_restored_space(tmp_path, signer):
    killed(tmp_path, signer, "after_reserve")
    old = reopen(tmp_path)
    assert go(old, 0).status == "insufficient_storage"
    new = reopen(tmp_path, take_over="the paused session was abandoned")
    with pytest.raises(LedgerRefused, match="superseded"):
        go(old, PLENTY)
    assert not old.forwards and not new.ctl.admitted_ids()
    assert go(new, PLENTY).status == "ran" and len(new.forwards) == 2 and len(new.led._load()[0]) == 1


def test_space_does_not_extend_an_exhausted_authorization(tmp_path, signer):
    killed(tmp_path, signer, "after_intent", limits={"questions": 2})
    r = reopen(tmp_path)
    for _ in range(3):
        assert go(r, 0).status == "insufficient_storage"
    assert r.led.usage()["questions"]["remaining"] == 0             # a pause returns nothing
    assert go(r, PLENTY).status == "ran"
    x = go(r, PLENTY)
    assert x.status == "budget_exhausted" and "questions" in x.detail
    assert len(r.ctl.admitted_ids()) == len(r.forwards) == 2


# -------------------------------------------------------------------------------- the requirement and its limits
def test_further_copies_remain_part_of_the_commitment(tmp_path, signer):
    r = counted(M.stored_rounds_world(tmp_path, signer=signer, codec=CODEC, copies=2))
    M.before_question(r, 2, interrupt)
    with pytest.raises(KeyboardInterrupt):
        go(r, PLENTY)
    assert len(r.forwards) == 1 and r.led.outstanding()
    one = one_attempt(r)
    # question 2: both copies of two attempts less the copy its first attempt has written; question 1: its second copy
    need = (r.bound.storage_bytes - one) + (one + M.METADATA)
    assert remaining_storage(r.ctl, r.store, r.env, r.train, r.bound) == need
    assert go(r, need + staging(r) - 1).status == "insufficient_storage" and len(r.forwards) == 1
    assert go(r, need + staging(r)).status == "ran" and len(r.forwards) == 2


def test_work_beyond_its_reservation_pauses_because_its_need_is_not_established(tmp_path, signer):
    killed(tmp_path, signer, "question-2")
    r = reopen(tmp_path)
    extra = r.act.root / "records" / "extra.json"
    extra.write_text("{}" + " " * 2 * r.bound.storage_bytes, "utf-8")
    x = go(r, PLENTY)
    assert x.status == "insufficient_storage" and "bound does not hold" in x.detail and not r.forwards
    assert r.led.usage()["questions"]["outstanding"] == 2 and len(science(r)) == 1


def test_unreadable_completion_evidence_is_not_proof_of_finished_work(tmp_path, signer):
    killed(tmp_path, signer, "after_intent", batch=1)
    r = reopen(tmp_path)
    a = r.train[0]
    whole = remaining_storage(r.ctl, r.store, r.env, r.train, r.bound)
    assert whole == r.bound.storage_bytes
    M.before_question(r, 1, interrupt)
    with pytest.raises(KeyboardInterrupt):
        go(r, PLENTY)
    last = r.store.state(a).last
    assert last.status == "running"
    need = whole - one_attempt(r)
    assert remaining_storage(r.ctl, r.store, r.env, r.train, r.bound) == need
    path = r.store.completion_path(last.attempt_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{ damaged", "utf-8")
    assert remaining_storage(r.ctl, r.store, r.env, r.train, r.bound) == need


def test_the_volume_of_the_activation_store_is_measured(tmp_path, signer, monkeypatch):
    """Without the test seam: the established measurement, taken again for the resumed reservation."""
    killed(tmp_path, signer, "after_reserve")
    r = reopen(tmp_path)
    asked, need = [], 2 * r.bound.storage_bytes + staging(r)

    def disk_usage(path):
        asked.append(Path(path))
        return SimpleNamespace(total=PLENTY, used=0, free=need - (len(asked) == 1))
    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    assert M.stored_round(r, batch=2).status == "insufficient_storage" and not r.forwards
    assert M.stored_round(r, batch=2).status == "ran" and len(r.forwards) == 2
    assert asked == [r.act.root] * 2
