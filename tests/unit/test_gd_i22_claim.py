"""GD-I2.2 (R6): nobody can change a run between the last look at its version and the committed claim of a manifest. Every interleaving is placed at one SQL statement; nothing here waits."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing

import pytest

pytest.importorskip("numpy", reason="the V0 deduplication needs numpy")
pytest.importorskip("torch", reason="the V0 deduplication needs torch")

from selfcorr.dedup.v0.state import StateBusy, StateError  # noqa: E402
from test_gd_i22_memberships import MEMBERSHIP, make  # noqa: E402, F401


@pytest.mark.parametrize("boundary", ("UPDATE MANIFEST", "COMMIT"))
def test_no_other_writer_gets_between_the_last_look_and_the_claim(make, boundary):  # noqa: F811
    w = make()
    v = w.v()
    m, = v.prepare("small")["manifests"]
    seen, events = [], []                                                            # sqlite may swallow what a callback raises: it only records

    def trace(sql):
        sql = sql.strip().upper()
        if events or not (sql.startswith("UPDATE MANIFEST SET STATE = 'SUBMITTING'") or seen):
            return
        seen.append(sql)                                                             # from the claim on: the COMMIT below is the one of the claim
        if sql.startswith(boundary):
            try:
                w.outside(MEMBERSHIP)
            except sqlite3.OperationalError as exc:
                events.append(exc.sqlite_errorcode)
            else:
                events.append("committed")

    create = w.provider.create

    def transport(data, **kw):
        w.ev.db.set_trace_callback(None)
        with closing(sqlite3.connect(w.ev.path, timeout=0)) as db:                   # another connection sees the claim: it is committed
            events.append(db.execute("SELECT state FROM manifest WHERE id = ?", (m,)).fetchone())
        w.outside("UPDATE record SET source = source")                               # and the run can be written again
        return create(data, **kw)

    w.provider.create = transport
    w.ev.db.set_trace_callback(trace)
    try:
        w.submit(v, m)
    finally:
        w.ev.db.set_trace_callback(None)
    assert events == [sqlite3.SQLITE_BUSY, ("submitting",)], events
    assert len(w.sent) == 1 and w.manifests() == [(m, "submitted")]


def test_a_change_directly_before_the_reservation_is_seen_by_the_last_look(make, monkeypatch):  # noqa: F811
    """The version has to be compared under the reservation: compared before it, this change would pass."""
    w = make()
    v = w.v()
    m, = v.prepare("small")["manifests"]
    connect, events = sqlite3.connect, []

    def trace(sql):
        if sql.strip().upper().startswith("BEGIN IMMEDIATE") and not events:
            events.append("reserving")
            w.outside(MEMBERSHIP)
            events.append("committed")

    def traced(database, *a, **kw):
        db = connect(database, *a, **kw)
        if "mode=rw" in str(database):
            db.set_trace_callback(trace)
        return db

    monkeypatch.setattr(sqlite3, "connect", traced)
    with pytest.raises(StateError, match="changed while its permissions were checked"):
        w.submit(v, m)
    assert events == ["reserving", "committed"] and w.sent == [] and w.manifests() == [(m, "prepared")]


def test_a_run_that_is_being_written_is_not_submitted(make):  # noqa: F811
    w = make()
    v = w.v()
    m, = v.prepare("small")["manifests"]
    with closing(sqlite3.connect(w.out / "state.sqlite", isolation_level=None)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        with pytest.raises(StateBusy, match="nothing was sent"):
            w.submit(v, m)
    assert w.sent == [] and w.manifests() == [(m, "prepared")]
    w.submit(v, m)
    assert len(w.sent) == 1


def test_a_run_that_cannot_be_written_is_not_submitted(make):  # noqa: F811
    """sqlite opens such a file for reading only and says nothing, and a BEGIN IMMEDIATE on it succeeds without keeping anybody out. A connection opened earlier can still write."""
    w = make()
    v = w.v()
    m, = v.prepare("small")["manifests"]
    path, deleted = w.out / "state.sqlite", []
    with closing(sqlite3.connect(path, timeout=0, isolation_level=None)) as writer:
        writer.execute("SELECT COUNT(*) FROM record").fetchone()
        path.chmod(0o444)
        try:
            if os.access(path, os.W_OK):
                pytest.skip("this account can write files that are read-only")
            w.ev.db.set_trace_callback(lambda sql: deleted.append(writer.execute(MEMBERSHIP).rowcount) if sql.startswith("UPDATE manifest SET state = 'submitting'") else None)
            with pytest.raises(StateBusy, match="readonly.*nothing was sent"):
                w.submit(v, m)
        finally:
            w.ev.db.set_trace_callback(None)
            path.chmod(0o644)
    assert deleted == [] and w.sent == [] and w.manifests() == [(m, "prepared")]
    w.submit(v, m)
    assert len(w.sent) == 1


def _the_claim_was_given_back(w, v, m):
    assert w.sent == [] and not w.ev.db.in_transaction and w.manifests() == [(m, "prepared")]
    w.outside(MEMBERSHIP)                                                            # nobody holds the run any more
    with pytest.raises(StateError):
        w.submit(v, m)
    assert w.sent == []


def test_a_failed_claim_gives_the_run_back(make):  # noqa: F811
    w = make()
    v = w.v()
    m, = v.prepare("small")["manifests"]
    w.ev.db.execute("CREATE TEMP TRIGGER fail BEFORE UPDATE ON manifest BEGIN SELECT RAISE(ABORT, 'forced refusal'); END")
    with pytest.raises(sqlite3.IntegrityError, match="forced refusal"):
        w.submit(v, m)
    _the_claim_was_given_back(w, v, m)


def test_a_claim_whose_commit_fails_is_taken_back(make):  # noqa: F811
    """sqlite leaves the transaction open when its COMMIT is refused: the claim would stay visible to this process, and the evidence locked for all others."""
    w = make()
    v = w.v()
    m, = v.prepare("small")["manifests"]
    w.ev.db.executescript("PRAGMA foreign_keys = ON; CREATE TEMP TABLE one (x PRIMARY KEY); CREATE TEMP TABLE two (x REFERENCES one (x) DEFERRABLE INITIALLY DEFERRED);"
                          "CREATE TEMP TRIGGER fail AFTER UPDATE ON manifest BEGIN INSERT INTO two VALUES (1); END;")
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        w.submit(v, m)
    _the_claim_was_given_back(w, v, m)


def test_a_missing_run_is_not_created_by_its_reservation(make, tmp_path, monkeypatch):  # noqa: F811
    w, empty = make(), tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(w.run.state, "root", empty)
    with pytest.raises(sqlite3.OperationalError, match="unable to open"):
        with w.run.state.watched():
            pass
    assert list(empty.iterdir()) == []
