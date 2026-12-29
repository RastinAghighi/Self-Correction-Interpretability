"""GD-I2.1: stale verification evidence (R1), integrity of request manifests (R2), identity of provider answers (R3) and the independent validation of releases (R4)."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from collections import Counter
from contextlib import closing
from datetime import date

import pytest

pytest.importorskip("numpy", reason="the V0 deduplication needs numpy")
pytest.importorskip("torch", reason="the V0 deduplication needs torch")

from selfcorr.config.registry import Registry  # noqa: E402
from selfcorr.contracts.scoped_release import PROCESSING_STAGES, scoped_release_id  # noqa: E402
from selfcorr.data.store import atomic_write_json, sha256_file  # noqa: E402
from selfcorr.dedup.references import ScriptedComparator  # noqa: E402
from selfcorr.dedup.release import ReleaseValidationError  # noqa: E402
from selfcorr.dedup.v0 import processing as P  # noqa: E402
from selfcorr.dedup.v0 import records as records_module  # noqa: E402
from selfcorr.dedup.v0 import release as R  # noqa: E402
from selfcorr.dedup.v0.candidates import GAP_SCOPE  # noqa: E402
from selfcorr.dedup.v0.pipeline import STAGES, Run  # noqa: E402
from selfcorr.dedup.v0.state import StateError  # noqa: E402
from selfcorr.errors import ConfigError, SafetyGateError  # noqa: E402
from selfcorr.testing import v0_world as W  # noqa: E402

NOW = "2026-12-28T00:00:00+00:00"
LENIENT = {"systematic_failure": {"min_pairs": 1, "max_unresolved_fraction": 1.0}}
PAIR = [W.item(W.question(1, 0)), W.item(W.question(1, 1)), W.item(W.question(9, 0), source="gsm8k")]


def everybody(script):
    return {f"fake-{n}": dict(script) for n in ("small", "middle", "large")}


class World:
    def __init__(self, root, items, script=None, cfg=None, name="run", evidence=None, provider=None):
        self.root, self.items, self.name = root, items, name
        self.cfg = cfg or W.config(verification=LENIENT)
        self.inv = W.write_inventory(root / f"inv-{name}", items)
        self.run = Run(root / name, self.inv, self.cfg, create=True)
        W.retrieve(self.run, items)
        self.ev = evidence or P.Evidence(root / f"ev-{name}" / "e.sqlite")
        self.provider = provider or W.FakeProvider(root / f"provider-{name}")
        if provider is None:
            self.provider.set(script=everybody(script or {}))
        self.sent = Counter()
        create = self.provider.create

        def counted(data, **kw):
            self.sent["calls"] += 1
            self.last = data
            return create(data, **kw)

        self.provider.create = counted

    def v(self, allowed=None, campaign="test-1"):
        return P.Verification(self.run.state, self.ev, self.cfg, allowed or W.permission(), campaign=campaign, today=date(2026, 12, 28))

    def verified(self):
        self.verification = W.verify(self.run, self.ev, self.provider)
        self.group()
        return self

    def group(self):
        return self.run.group(ScriptedComparator({}), created_at=NOW)

    def release(self, to="out"):
        return self.run.release(self.root / to, created_at=NOW)

    def submit(self, v, m):
        return v.submit(m, self.provider, authorization=P.SubmissionAuthorization(manifest=m, synthetic_test=True))

    def sent_batch(self, v=None, name="small"):
        """One submitted and finished batch, not imported yet: (verification, batch, its lines)."""
        v = v or self.v()
        batch = self.submit(v, v.prepare(name)["manifests"][0])["id"]
        self.provider.finish()
        v.inspect(self.provider)
        return v, batch, list(self.provider.results(batch))

    def again(self, verdict, tag="1.0|1.1", batch="batch_0000"):
        """The same request answered once more with another verdict."""
        self.verification.import_results(batch, [said(x, verdict) for x in self.provider.results(batch)])

    def close(self):
        self.run.close()
        self.ev.close()


def said(line, verdict):
    d = json.loads(line)
    d["response"]["body"]["choices"][0]["message"]["content"] = json.dumps(verdict)
    return json.dumps(d).encode()


@pytest.fixture
def make(tmp_path):
    made = []

    def build(items=PAIR, script=None, **kw):
        made.append(World(tmp_path, items, script, **kw))
        return made[-1]

    yield build
    for w in made:
        w.close()


# -- R1: verdicts and the evidence they came from -----------------------------------------------------------------------------------------------------------------


STALE = "evidence changed after the verdicts"


def test_a_contradicting_answer_stops_everything_until_it_is_resolved(make):
    w = make(script={"1.0|1.1": W.DIFFERENT}).verified()
    old = w.release()
    before = {p.name: p.read_bytes() for p in old.directory.iterdir()}
    assert old.manifest.populations["retained"].count == 2
    w.again(W.SAME)
    for step in (w.group, w.run.blockers, w.release, w.run.verify, lambda: w.release("elsewhere")):
        with pytest.raises(SafetyGateError, match=STALE):
            step()
    assert not (w.root / "elsewhere").exists()
    w.verification.resolve()
    with pytest.raises(StateError, match="not finished"):                            # the groups of the older verdicts are gone
        w.release()
    w.group()
    assert w.release("new").manifest.populations["retained"].count == 0
    assert {p.name: p.read_bytes() for p in old.directory.iterdir()} == before      # history is not touched
    with pytest.raises(SafetyGateError, match="names each of them"):                # and is no part of the new course by itself
        w.release()


DAMAGE = {
    "raw answer": ("UPDATE response SET raw = replace(raw, 'not_equivalent', 'equivalent')", "answer was changed"),
    "status": ("UPDATE response SET status = 'uncertain'", "answer was changed"),
    "answer deleted": ("DELETE FROM response", "missing|not complete"),
    "task exchanged": ("UPDATE task SET b = a", "does not belong"), "task deleted": ("DELETE FROM task", "missing"),
    "request moved": ("UPDATE request SET key = 'x'", "missing"), "request deleted": ("DELETE FROM request", "missing"),
    "receipt of another manifest": ("UPDATE receipt SET manifest = 'm-x'", "does not belong"), "receipt deleted": ("DELETE FROM receipt", "does not belong"),
    "manifest of another verifier": ("UPDATE manifest SET verifier = 'x'", "does not belong"),
    "request open again": ("UPDATE request SET state = 'open'", "do not agree"), "request called failed": ("UPDATE request SET state = 'failed'", "do not agree"),
    "content of the batch": ("UPDATE receipt SET content = 'x'", "not complete any more"), "frozen model": ("UPDATE verifier SET returned_model = 'y' WHERE returned_model IS NOT NULL", "does not belong"),
    "verifier deleted": ("DELETE FROM verifier", "identity is missing")}


@pytest.mark.parametrize("name", DAMAGE)
def test_damaged_evidence_is_found_although_everything_was_finished(make, name):
    sql, text = DAMAGE[name]
    w = make(script={"1.0|1.1": W.DIFFERENT}).verified()
    with closing(sqlite3.connect(w.ev.path)) as db:                                  # from outside, without a word to the run
        db.execute(sql)
        db.commit()
    for step in (w.verification.resolve, w.group, w.run.blockers, w.release, w.run.verify):
        with pytest.raises(StateError, match=text):
            step()


def test_one_of_two_answers_cannot_vanish(make):
    """Without the entry of the batch, only the remaining verdict would be seen."""
    w = make(script={"1.0|1.1": W.DIFFERENT}).verified()
    w.again(W.SAME)
    w.ev.db.execute("DELETE FROM response WHERE verdict LIKE '%not_equivalent%'")
    with pytest.raises(StateError, match="not complete any more"):
        w.verification.resolve()
    with pytest.raises(StateError, match="not complete any more"):
        w.again(W.SAME)                                                              # an import does not cover the loss either


def test_equal_answers_costs_other_campaigns_and_other_questions_change_nothing(make):
    w = make(script={"1.0|1.1": W.DIFFERENT}).verified()
    sealed = w.verification.resolve()["sha256"]
    first = w.release()
    line, = w.provider.results("batch_0000")
    d = json.loads(line)
    d["response"]["body"]["usage"]["completion_tokens"] = 99                         # the same verdict in another line
    w.verification.import_results("batch_0000", [json.dumps(d).encode(), b"no json"])
    other = w.v(campaign="other")
    _, batch, lines = w.sent_batch(other)
    other.import_results(batch, [said(x, W.SAME) for x in lines])
    larger = make([W.item(W.question(1, m)) for m in range(3)] + PAIR[2:], name="larger", evidence=w.ev, provider=w.provider)     # the same campaign asks about other pairs
    W.verify(larger.run, w.ev, larger.provider)
    assert w.verification.resolve()["sha256"] == sealed and w.ev.db.execute("SELECT COUNT(*) FROM response").fetchone()[0] == 5
    assert w.release().manifest.release_id == first.manifest.release_id


def test_an_interrupted_import_is_no_finished_evidence(make):
    items = [W.item(W.question(1, m)) for m in range(3)] + PAIR[2:]
    w = make(items, {f"1.{a}|1.{b}": W.DIFFERENT for a in range(3) for b in range(3)}).verified()
    lines = list(w.provider.results("batch_0000"))
    with pytest.raises(P.ImportInterrupted):                                         # an equal verdict first: the decisions are the same, but the batch holds more
        w.verification.import_results("batch_0000", [lines[0], json.dumps(json.loads(lines[1])).replace(": 40", ": 41").encode(), said(lines[2], W.SAME)],
                                      per_transaction=1, stop_after=2)
    assert any("not completely imported" in b for b in w.run.blockers())
    with pytest.raises(SafetyGateError, match="not completely imported"):
        w.release()
    w.verification.import_results("batch_0000", [said(lines[2], W.SAME)])
    with pytest.raises(SafetyGateError, match=STALE):
        w.release()
    w.verification.resolve()
    w.group()
    assert w.run.blockers() == [] and w.release().manifest.populations["retained"].count < 3


def test_evidence_that_changes_while_a_release_is_made_stops_it(make, monkeypatch):
    from selfcorr.dedup.v0 import pipeline

    w = make(script={"1.0|1.1": W.DIFFERENT}).verified()
    build = pipeline.build

    def slow(*a, **kw):
        out = build(*a, **kw)
        w.again(W.SAME)                                                              # another process imports while the files are written
        return out

    with monkeypatch.context() as mp:
        mp.setattr(pipeline, "build", slow)
        with pytest.raises(SafetyGateError, match=STALE):
            w.release()
    assert list((w.root / "out").iterdir()) == []


def test_nobody_writes_evidence_at_the_moment_of_publication(make, monkeypatch):
    from pathlib import Path

    w = make(script={"1.0|1.1": W.DIFFERENT}).verified()
    seen, rename = [], Path.rename

    def watched(self, target):
        if self.name.startswith("drel_"):
            with closing(sqlite3.connect(w.ev.path, timeout=0, isolation_level=None)) as db:
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    db.execute("UPDATE receipt SET status = 'x'")
            seen.append(self.name)
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", watched)
    w.release()
    assert len(seen) == 1


def test_a_resolution_sees_one_state_of_the_evidence(make, monkeypatch):
    items = [W.item(W.question(1, m)) for m in range(3)] + PAIR[2:]
    w = make(items, {f"1.{a}|1.{b}": W.DIFFERENT for a in range(3) for b in range(3)}).verified()
    v = w.verification
    w.run.state.reopen("verdicts")
    decide, calls = v._decide, []

    def slow(*a):
        if not calls:
            with P.Evidence(w.ev.path) as other:                                     # another process imports after the first decision began
                late = P.Verification(w.run.state, other, w.cfg, W.permission(), campaign="test-1", today=v.today)
                late.import_results("batch_0000", [said(x, W.SAME) for x in w.provider.results("batch_0000")])
        calls.append(a)
        return decide(*a)

    monkeypatch.setattr(v, "_decide", slow)
    assert v.resolve()["detail"]["outcomes"] == {"verified": 3}                      # all from the state before the import, none mixed
    with pytest.raises(SafetyGateError, match=STALE):
        w.group()
    monkeypatch.undo()
    assert v.resolve()["detail"]["outcomes"] == {"unverified": 3}


@pytest.mark.parametrize("sql", ("UPDATE verdict SET verdict = replace(verdict, 'mathematical', 'x')", "UPDATE verdict SET outcome = 'uncertain'"))
def test_changed_verdicts_are_found_although_this_process_checked_them(make, sql):
    w = make(script={"1.0|1.1": W.SAME}).verified()
    with closing(sqlite3.connect(w.root / "run" / "state.sqlite")) as db:
        assert db.execute(sql).rowcount
        db.commit()
    for step in (w.verification.resolve, w.group, w.run.blockers, w.release, w.run.verify):
        with pytest.raises(StateError, match="not the ones that were sealed"):
            step()
    assert not (w.root / "out").exists()


@pytest.mark.parametrize("late", (False, True))
def test_changed_rows_of_groups_or_records_are_in_no_release(make, monkeypatch, late):
    from selfcorr.dedup.v0 import pipeline

    w = make(script={"1.0|1.1": W.DIFFERENT}).verified()

    def change():
        with closing(sqlite3.connect(w.root / "run" / "state.sqlite")) as db:
            db.execute(f"UPDATE {'question' if late else 'record'} SET {'grp' if late else 'collection'} = 'x'")
            db.commit()

    build = pipeline.build
    monkeypatch.setattr(pipeline, "build", lambda *a, **kw: (build(*a, **kw), change())[0])
    if not late:
        change()
    with pytest.raises(StateError, match="not the ones that were sealed"):
        w.release()
    assert not (w.root / "out").exists() or list((w.root / "out").iterdir()) == []


@pytest.mark.parametrize("sql", ("UPDATE question SET grp = 'x'", "UPDATE pair SET required = 0", "UPDATE record SET collection = 'x'"))
def test_every_step_reads_the_finished_stages_again(make, sql):
    w = make(script={"1.0|1.1": W.DIFFERENT}).verified()
    assert w.run.blockers() == []
    with closing(sqlite3.connect(w.root / "run" / "state.sqlite")) as db:
        db.execute(sql)
        db.commit()
    for step in (w.group, w.run.blockers, w.release, w.run.verify, *([] if "question" in sql or "record" in sql else [w.verification.resolve])):
        with pytest.raises(StateError, match="not the ones that were sealed"):
            step()


def test_the_long_check_runs_before_the_evidence_is_held(make, monkeypatch):
    w = make(script={"1.0|1.1": W.DIFFERENT}).verified()
    state, held = P.evidence_state, []

    def watched(s, ev, *a):
        held.append(_locked(w))
        return state(s, ev, *a)

    monkeypatch.setattr(P, "evidence_state", watched)
    with w.run.current(hold=True):
        assert _locked(w)
    assert held == [False]
    inner = P.Evidence.held

    def slow(self):
        w.again(W.SAME)                                                              # after the long check, before the hold
        return inner(self)

    monkeypatch.setattr(P.Evidence, "held", slow)
    with pytest.raises(SafetyGateError, match=STALE):
        with w.run.current(hold=True):
            raise AssertionError("not reached")
    assert held == [False, False, True]


def _locked(w):
    with closing(sqlite3.connect(w.ev.path, timeout=0, isolation_level=None)) as db:
        try:
            db.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError:
            return True
        db.execute("ROLLBACK")
        return False


def test_a_held_database_is_a_readable_refusal_and_a_confirmed_batch_is_reconciled(make):
    w = make(THREE)
    v = w.v()
    m, = v.prepare("small")["manifests"]
    w.ev.db.execute("PRAGMA busy_timeout = 0")
    with closing(sqlite3.connect(w.ev.path, timeout=0, isolation_level=None)) as other:
        other.execute("BEGIN IMMEDIATE")
        with pytest.raises(StateError, match="another process is writing") as caught:
            w.submit(v, m)
        assert not isinstance(caught.value, P.AmbiguousSubmission) and not w.sent     # known not to have been sent
        w.v()                                                                        # known verifiers need no write
        with pytest.raises(StateError, match="another process is writing"):
            w.v(campaign="new")
        other.execute("ROLLBACK")
        create = w.provider.create

        def held(data, **kw):
            got = create(data, **kw)
            other.execute("BEGIN IMMEDIATE")
            return got

        w.provider.create = held
        with pytest.raises(P.AmbiguousSubmission, match="could not be stored"):
            w.submit(v, m)
        other.execute("ROLLBACK")
    assert v._manifest(m)["state"] == "submitting" and w.sent["calls"] == 1
    with pytest.raises((StateError, SafetyGateError)):
        w.submit(v, m)
    v.reconcile(m, w.provider)
    assert v._manifest(m)["state"] == "submitted" and w.sent["calls"] == 1
    with closing(sqlite3.connect(w.ev.path, timeout=0, isolation_level=None)) as other:
        other.execute("BEGIN IMMEDIATE")
        with pytest.raises(StateError, match="another process is writing"):
            v.inspect(w.provider)


def _process(w, *argv):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    return subprocess.run([sys.executable, "-m", "selfcorr", "dedup", "v0", *map(str, argv), "--json"], cwd=w.root, env=env, capture_output=True, text=True, encoding="utf-8", timeout=100)


def test_other_processes_find_the_change_too(make):
    import yaml

    w = make(script={"1.0|1.1": W.DIFFERENT}).verified()
    w.again(W.SAME)
    w.close()                                                                        # the run is over; nothing of it is in memory any more
    (w.root / "c.yaml").write_text(yaml.safe_dump(w.cfg.model_dump(mode="json")), encoding="utf-8")
    base = ("--run", w.root / "run", "--inventory", w.inv.directory, "--config", w.root / "c.yaml")
    for argv in (("group", *base), ("blockers", *base), ("release", *base, "--to", w.root / "out"), ("verify", *base)):
        p = _process(w, *argv)
        assert p.returncode == 3 and STALE in p.stderr, (argv[0], p.returncode, p.stderr[-500:])
    assert not (w.root / "out").exists()


def test_evidence_that_was_moved_has_to_be_named_again(make):
    w = make(script={"1.0|1.1": W.DIFFERENT}).verified()
    sealed = w.verification.resolve()["sha256"]
    w.ev.close()
    w.ev.path.parent.rename(w.root / "moved")
    with pytest.raises(StateError, match="evidence is missing"):
        w.release()
    assert not w.ev.path.exists()                                                    # looking for it creates nothing
    w.ev = P.Evidence(w.root / "moved" / "e.sqlite")
    assert w.v().resolve()["sha256"] == sealed                                       # the place is no content
    w.release()


# -- R2: what is submitted ------------------------------------------------------------------------------------------------------------------------------------------------


def _less(source=W.ACTIVE, **change):
    d = W.permission().model_dump(mode="json")
    d["sources"][source] = {**d["sources"][source], **(change or {"status": "refused"})}
    return P.ExternalProcessing.model_validate(d)


THREE = [W.item(W.question(1, m)) for m in range(3)] + PAIR[2:]
ROWS = {
    "every request deleted": "DELETE FROM request", "one request deleted": "DELETE FROM request WHERE custom_id = (SELECT MIN(custom_id) FROM request)",
    "every task deleted": "DELETE FROM task", "one task deleted": "DELETE FROM task WHERE key = (SELECT MIN(key) FROM task)",
    "a request added": "INSERT INTO request SELECT 'r-x', manifest, 'k', 1, line_sha, 'open' FROM request LIMIT 1",
    "a request of another manifest": "UPDATE request SET manifest = 'm-x' WHERE custom_id = (SELECT MIN(custom_id) FROM request)",
    "another judgment": "UPDATE request SET key = 'k' WHERE custom_id = (SELECT MIN(custom_id) FROM request)", "another attempt": "UPDATE request SET attempt = 7",
    "another task": "UPDATE task SET a = (SELECT MAX(b) FROM task), b = (SELECT MAX(b) FROM task) WHERE key = (SELECT MIN(key) FROM task)",
    "another verifier of a task": "UPDATE task SET verifier = 'x'", "a request that is not open": "UPDATE request SET state = 'answered' WHERE custom_id = (SELECT MIN(custom_id) FROM request)",
    "another digest of a line": "UPDATE request SET line_sha = 'x'", "a false count": "UPDATE manifest SET requests = 2", "a count of nothing": "UPDATE manifest SET requests = 0",
    "a false size": "UPDATE manifest SET bytes = bytes + 1", "another digest of the file": "UPDATE manifest SET sha = 'x'", "another file": "UPDATE manifest SET file = '../x.jsonl'"}


@pytest.mark.parametrize("name", ROWS)
@pytest.mark.parametrize("refused", (False, True))
def test_a_manifest_and_its_entries_describe_the_same_requests(make, name, refused):
    w = make(THREE)
    m, = w.v().prepare("small")["manifests"]
    w.ev.db.execute(ROWS[name])
    with pytest.raises((StateError, SafetyGateError)):
        w.submit(w.v(_less()) if refused else w.v(), m)
    assert not w.sent and w.ev.db.execute("SELECT state FROM manifest").fetchall() == [("prepared",)]   # known not to have been sent


def _reseal(w, m, data):
    """The file changed, and the entries of the evidence repaired by somebody who knows the format."""
    import hashlib

    from selfcorr.storage.ids import content_digest

    sha = hashlib.sha256(data).hexdigest()
    ident, = w.ev.db.execute("SELECT verifier FROM manifest").fetchone()
    new = "m-" + content_digest([ident, sha])[:32]
    (w.v().folder / f"{new}.jsonl").write_bytes(data)
    w.ev.db.execute("UPDATE manifest SET id = ?, file = ?, sha = ?, bytes = ?", (new, f"{new}.jsonl", sha, len(data)))
    w.ev.db.execute("UPDATE request SET manifest = ?", (new,))
    for x in data.splitlines(keepends=True):
        w.ev.db.execute("UPDATE request SET line_sha = ? WHERE custom_id = ?", (hashlib.sha256(x).hexdigest(), json.loads(x)["custom_id"]))
    return new


@pytest.mark.parametrize("change, text", [
    (lambda x: [x[0].replace(b"How many", b"How often", 1), *x[1:]], "complete texts"), (lambda x: [x[0].replace(b"equivalence", b"equivalenze", 1), *x[1:]], "complete texts"),
    (lambda x: x[:-1], "different requests"), (lambda x: [*x, x[0].replace(b'"r-', b'"q-', 1)], "different requests"),
    (lambda x: [x[0][:-2] + b',"custom_id":"r-x"}\n', *x[1:]], "cannot be read"), (lambda x: [x[0].replace(b"max_completion_tokens", b"max_completion_tokenz"), *x[1:]], "complete texts")])
def test_the_lines_are_the_complete_texts_of_the_tasks(make, change, text):
    w = make(THREE)
    v = w.v()
    m, = v.prepare("small")["manifests"]
    lines = (v.folder / f"{m}.jsonl").read_bytes().splitlines(keepends=True)
    new = _reseal(w, m, b"".join(change(lines)))
    with pytest.raises((StateError, ConfigError), match=text):
        w.submit(v, new)
    assert not w.sent


def test_the_bytes_that_were_checked_are_the_bytes_that_are_sent(make, monkeypatch):
    w = make(THREE)
    v = w.v()
    m, = v.prepare("small")["manifests"]
    f = v.folder / f"{m}.jsonl"
    good, check = f.read_bytes(), v._check_again

    def slow(*a):
        check(*a)
        f.write_bytes(b"something else")                                             # after the check, before the submission

    monkeypatch.setattr(v, "_check_again", slow)
    w.submit(v, m)
    assert w.last == good and w.sent["calls"] == 1


def test_entries_that_change_between_check_and_claim_stop_the_submission(make, monkeypatch):
    w = make(THREE)
    v = w.v()
    m, = v.prepare("small")["manifests"]
    check = v._check_again
    monkeypatch.setattr(v, "_check_again", lambda *a: (check(*a), w.ev.db.execute("UPDATE request SET state = 'retired' WHERE custom_id = (SELECT MIN(custom_id) FROM request)")))
    with pytest.raises(StateError, match="while they were checked"):
        w.submit(v, m)
    assert not w.sent


@pytest.mark.parametrize("allowed", [_less(), _less("gsm8k"), _less(status="unresolved"), _less(revision="1" * 40), _less(providers=["other"]), _less(expires="2026-12-27"), _less(expires=None), _less(basis=None)])
def test_a_revoked_permission_of_either_endpoint_sends_nothing(make, allowed):
    w = make([W.item(W.question(1, 0)), W.item(W.question(1, 1), source="gsm8k")])
    m, = w.v().prepare("small")["manifests"]
    with pytest.raises(SafetyGateError, match="not permitted"):
        w.submit(w.v(allowed), m)
    assert not w.sent
    w.submit(w.v(), m)                                                               # refused before anything was sent: no reconciliation is needed
    assert w.sent["calls"] == 1


def test_permission_is_asked_for_the_day_of_the_submission(make):
    w = make(THREE)
    v = w.v(_less(expires="2026-12-31"))
    m, = v.prepare("small")["manifests"]
    v.today = date(2027, 1, 1)
    with pytest.raises(SafetyGateError, match="not permitted"):
        w.submit(v, m)
    assert not w.sent


def test_an_answer_that_names_no_batch_is_ambiguous(make):
    w = make(THREE)
    v = w.v()
    m, = v.prepare("small")["manifests"]
    w.provider.create = lambda data, **kw: {"id": None}
    with pytest.raises(P.AmbiguousSubmission, match="unknown whether"):
        w.submit(v, m)
    assert v._manifest(m)["state"] == "submitting"


def test_lost_entries_are_not_prepared_over_an_existing_manifest(make):
    w = make(THREE)
    v = w.v()
    v.prepare("small")
    w.ev.db.execute("DELETE FROM request")
    with pytest.raises(StateError, match="exists already"):
        v.prepare("small")


# -- R3: which request a line answers ---------------------------------------------------------------------------------------------------------------------------------------


def _twice(line, inner, value=None):
    """The line with the first occurrence of a field repeated beside itself, as text."""
    text = line.decode().strip()
    at = text.index(f'"{inner}":')
    end = json.JSONDecoder().raw_decode(text[at + len(inner) + 3:].lstrip())[1]
    start = at + len(inner) + 3
    start += len(text[start:]) - len(text[start:].lstrip())
    field = text[at:start + end]
    return (text[:at] + (field if value is None else f'"{inner}": {json.dumps(value)}') + ", " + text[at:]).encode()


@pytest.mark.parametrize("field", ("custom_id", "response", "error", "status_code", "body", "model", "choices", "message", "content", "finish_reason", "usage", "prompt_tokens"))
def test_a_field_that_occurs_twice_makes_the_line_nobodys_answer(make, field):
    w = make(THREE)
    v, batch, lines = w.sent_batch()
    c = v.import_results(batch, [_twice(lines[0], field), *lines[1:]])["counts"]
    assert (c["stray_duplicate_field"], c["verified"], c["without_result"]) == (1, 2, 1)
    assert w.ev.db.execute("SELECT COUNT(*) FROM response").fetchone()[0] == 2


@pytest.mark.parametrize("escaped", (False, True))
def test_a_second_id_answers_neither_request(make, escaped):
    w = make(THREE)
    v, batch, lines = w.sent_batch()
    a, b = (json.loads(x)["custom_id"] for x in lines[:2])
    bad = lines[0].strip()[:-1] + b', "' + (b"custom\\u005fid" if escaped else b"custom_id") + b'": "' + b.encode() + b'"}'
    c = v.import_results(batch, [bad, *lines[2:]])["counts"]
    assert c == {"lines": 2, "stray_duplicate_field": 1, "verified": 1, "without_result": 2}
    assert {r[0] for r in w.ev.db.execute("SELECT custom_id FROM response")}.isdisjoint({a, b})
    assert v.plan()["pairs"]["open_for_small"] == 2 and v.prepare("small")["counts"]["prepared"] == 2       # both can be asked again
    assert not w.ev.db.execute("SELECT 1 FROM verifier WHERE returned_model IS NOT NULL AND name != 'small'").fetchone()


def test_malformed_lines_are_kept_as_they_came_and_cost_no_neighbor(make):
    w = make(THREE)
    v, batch, lines = w.sent_batch()
    invalid = lines[0].strip().replace(b'"role"', b'"r\xffle"')
    bad = [invalid, _twice(lines[0], "custom_id"), lines[0].strip().replace(b": 40", b": NaN")]
    for _ in range(2):                                                               # a repeated import changes nothing
        c = v.import_results(batch, [*bad, *lines[1:]])["counts"]
        assert (c["stray_unreadable"], c["stray_duplicate_field"]) == (2, 1)
        assert w.ev.db.execute("SELECT COUNT(*) FROM stray").fetchone()[0] == 3
    assert invalid in [r[0] for r in w.ev.db.execute("SELECT raw FROM stray")]
    s = v.spending()["small"]
    assert (s["answers"], s["lines_without_a_request"]) == (2, 3)
    v.resolve()
    assert v.import_results(batch, [lines[0]])["counts"]["verified"] == 1           # the true answer still comes in
    assert v.spending()["small"]["answers"] == 3 and v.resolve()["detail"]["outcomes"] == {"verified": 3}


def _edit(line, change):
    d = json.loads(line)
    change(d, d["response"]["body"])
    return json.dumps(d).encode()


@pytest.mark.parametrize("change, status", [
    (lambda d, b: d.update(error={"code": "x"}), "malformed"), (lambda d, b: b.update(error={"message": "x"}), "malformed"), (lambda d, b: d["response"].update(body=[b]), "malformed"),
    (lambda d, b: b.update(object="response"), "malformed"), (lambda d, b: b["choices"][0]["message"].update(role="user"), "malformed"),
    (lambda d, b: b["choices"][0]["message"].update(tool_calls=[{"id": "x"}]), "malformed"), (lambda d, b: d["response"].update(status_code=True), "error"),
    (lambda d, b: d["response"].update(status_code="200"), "error"), (lambda d, b: d["response"].update(status_code=200.0), "error"), (lambda d, b: d.update(response=[]), "error"),
    (lambda d, b: d.update(custom_id=[d["custom_id"]]), "stray_unknown_request")])
def test_an_envelope_of_another_form_decides_nothing(make, change, status):
    w = make(THREE)
    v, batch, lines = w.sent_batch()
    c = v.import_results(batch, [_edit(lines[0], change), *lines[1:]])["counts"]
    assert c[status] == 1 and c["verified"] == 2
    assert v.plan()["pairs"] == {"required": 3, "decided": 2, "open_for_small": 1}


def test_results_are_imported_only_into_intact_entries(make):
    w = make(THREE)
    v, batch, lines = w.sent_batch()
    w.ev.db.execute("UPDATE task SET a = (SELECT MIN(a) FROM task), b = (SELECT MAX(b) FROM task)")
    with pytest.raises(StateError, match="not bound"):
        v.import_results(batch, lines)
    assert w.ev.db.execute("SELECT COUNT(*) FROM response").fetchone()[0] == 0


# -- R4: what a release says about itself --------------------------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def published(tmp_path_factory):
    """Local gaps, a restriction of one channel, identical tasks, open pairs of every kind and a deferred pair."""
    long, short = " x" * 300, "Why?"
    items = [W.item(W.question(2, 0)), W.item(W.question(2, 1)), W.item(W.question(3, 0)), W.item(W.question(3, 1)), W.item(W.question(4, 0)), W.item(W.question(4, 1)), W.item(W.question(5, 0) + long),
             W.item(W.question(5, 0) + long), W.item(W.question(6, 0)), W.item(W.question(7, 0)), W.item(W.question(7, 5), source="math500"), W.item(W.question(8, 0), source="gsm8k"),
             W.item(W.question(8, 1), source="math500"), W.item(short, source="gsm8k")]
    script = everybody({"2.0|2.1": W.UNSURE})
    script["fake-small"]["3.0|3.1"], script["fake-middle"]["3.0|3.1"] = W.answer("not_equivalent", "uncertain", [], "insufficient_information"), W.SAME
    script["fake-small"]["4.0|4.1"] = {"equivalence": "equivalent", "leakage_relevance": "not_leakage_relevant", "leakage_basis": [], "reason": W.DIFFERENT["reason"]}
    w = World(tmp_path_factory.mktemp("i21"), items)
    w.provider.set(script=script)
    w.verified()
    yield w, w.release()
    w.close()


def forge(source, root, change):
    """A copy whose content was changed and whose digests, identity and index were all made to fit again."""
    import hashlib
    import shutil

    d = root / "forged"
    shutil.copytree(source, d)
    rows = {p: [json.loads(x) for x in (d / f).read_text(encoding="utf-8").splitlines()] for p, f in R.FILE.items()}
    m = json.loads((d / R.MANIFEST_FILE).read_text(encoding="utf-8"))
    change(rows, m)
    for p, content in rows.items():
        m["populations"][p] = {"count": len(content), "content_sha256": hashlib.sha256(b"".join(R._canonical(R._strip(r)).encode() + b"\n" for r in content)).hexdigest()}
    m["release_id"] = scoped_release_id(m)
    for p, content in rows.items():
        (d / R.FILE[p]).write_text("".join(R._canonical({**r, "dedup_release_id": m["release_id"]} if "dedup_release_id" in r else r) + "\n" for r in content), encoding="utf-8", newline="\n")
    atomic_write_json(d / R.MANIFEST_FILE, m)
    index = json.loads((d / R.INDEX_FILE).read_text(encoding="utf-8"))
    atomic_write_json(d / R.INDEX_FILE, {**index, "release_id": m["release_id"], "files": {n: sha256_file(d / n) for n in index["files"]}})
    return d.rename(root / m["release_id"])


def _record(rows, protected, **want):
    return next(m["source_record_id"] for q in rows["canonical_questions"] if all(q[k] == v for k, v in want.items()) for m in q["members"] if m["protected"] == protected)


def _gap(protected, channel, reason, scope):
    def change(rows, m):
        q = next(q for q in rows["canonical_questions"] if q["protected_overlap"] == protected and (protected or q["pool_status"] == "eligible"))
        rows["gaps"] = sorted([*rows["gaps"], *({"record_id": x["source_record_id"], "channel": channel, "reason": reason, "scope": scope} for x in q["members"])], key=lambda g: (g["record_id"], g["channel"], g["reason"]))
    return change


def _open(rows, begins, required=True):
    return next(u for u in rows["unresolved"] if u["reason"].startswith(begins) and u["required"] == required)


def _set(begins, **values):
    return lambda rows, m: _open(rows, begins).update(values)


def _outcome_everywhere(rows, m):
    """The outcome changed in the list and in the reasons of both questions."""
    u = _open(rows, "unresolved after")
    u["outcome"] = "unverified"
    for r in [*rows["canonical_questions"], *rows["exclusions"]]:
        k = "status_reasons" if "status_reasons" in r else "reasons"
        r[k] = [t.replace(f"{u['relationship_id']} (uncertain)", f"{u['relationship_id']} (unverified)") for t in r[k]]


def _shorter(rows, m):
    u = _open(rows, "unresolved after 3")
    u.update(attempts=u["attempts"][:1], reason="unresolved after 1 verifier(s): uncertain")


def _forbidden(why):
    def change(rows, m):
        u = _open(rows, "unresolved after 3")
        u.update(attempts=u["attempts"][:1], reason=why)
    return change


def _attempt(begins, i, **values):
    return lambda rows, m: _open(rows, begins)["attempts"][i].update(values)


TOO_LONG = "semantic_search_not_possible_too_long"
FORGERIES = {
    "A protected overlength called local": (_gap(True, "semantic", TOO_LONG, "local"), "concerns the whole release"),
    "A protected overlength called restriction": (_gap(True, "semantic", TOO_LONG, "restriction"), "concerns the whole release"),
    "A protected query called local": (_gap(True, "semantic_protected_to_discovery", "retrieval_capacity_exceeded", "local"), "concerns the whole release"),
    "discovery overlength called restriction": (lambda r, m: [g.update(scope="restriction") for g in r["gaps"] if g["reason"] == TOO_LONG], "discovery record|another scope"),
    "short protected text called local": (lambda r, m: [g.update(scope="local") for g in r["gaps"] if g["scope"] == "restriction"], "must be excluded|another scope"),
    "protected group above the cap called restriction": (_gap(True, "minhash_native", "lexical_group_cap_exceeded", "restriction"), "another scope"),
    "unknown channel": (_gap(True, "keyword", TOO_LONG, "restriction"), "unknown or impossible"), "unknown reason": (_gap(True, "minhash_datatrove", "skipped", "restriction"), "unknown or impossible"),
    "reason of another channel": (_gap(True, "semantic", "lexical_search_not_possible_too_short", "restriction"), "unknown or impossible"),
    "discovery query of a protected task": (_gap(True, "semantic_discovery_to_discovery", "retrieval_capacity_exceeded", "local"), "unknown or impossible"),
    "gap of one of two identical records": (lambda r, m: r["gaps"].remove(next(g for g in r["gaps"] if g["reason"] == TOO_LONG)), "every record of an identical task"),
    "gap not named by its question": (lambda r, m: r.update(gaps=[g for g in r["gaps"] if g["reason"] != TOO_LONG]), "does not have"),
    "B unfinished work": (_set("unresolved after", reason="not_processed: open for small"), "not processed to the end"),
    "B unfinished work without its reason": (_shorter, "not every verifier was asked"),
    "B unfinished work called missing context": (_set("unresolved after", reason=P.BLOCKED, attempts=[], outcome="unverified"), "different verdicts|missing context|open point"),
    "C called verified": (_set("unresolved after", outcome="verified"), "impossible outcome"), "unknown outcome": (_set("unresolved after", outcome="settled"), "impossible outcome"),
    "required pair called deferred": (_set("unresolved after", outcome="deferred"), "impossible outcome"), "outcome without its attempts": (_outcome_everywhere, "its attempts say something else"),
    "deferred pair called unverified": (lambda r, m: _open(r, P.DEFERRED, False).update(outcome="unverified"), "impossible outcome"),
    "deferred pair with another reason": (lambda r, m: _open(r, P.DEFERRED, False).update(reason="independent"), "another reason"),
    "invented reason": (_set("unresolved after", reason="too difficult"), "another reason"), "another contradiction": (_set("verifier_disagreement", reason="unresolved after 2 verifier(s): verified"), "another reason"),
    "attempt after the end": (lambda r, m: (u := _open(r, "contradictory_answer"))["attempts"].append(u["attempts"][0]), "after its end"),
    "attempts in another order": (lambda r, m: _open(r, "unresolved after 3")["attempts"].reverse(), "chain of verifiers"), "unknown verifier": (_attempt("unresolved after 3", 0, verifier="nobody"), "chain of verifiers"),
    "unknown state": (_attempt("unresolved after 3", 1, state="skipped"), "impossible state"), "verified attempt": (_attempt("unresolved after 3", 2, state="verified", verdict={**P.DISAGREEMENT.to_dict(), "equivalence": "not_equivalent", "leakage_relevance": "not_leakage_relevant"}), "was decided"),
    "attempt without a verdict": (lambda r, m: _open(r, "unresolved after 3")["attempts"][2].pop("verdict"), "without its verdict"),
    "invalid verdict": (_attempt("unresolved after 3", 2, verdict={**P.DISAGREEMENT.to_dict(), "leakage_basis": ["mathematical_equivalence"]}), "invalid verdict"),
    "another verdict than the record": (_attempt("unresolved after 3", 2, verdict={**P.DISAGREEMENT.to_dict(), "equivalence": "not_equivalent"}), "different verdicts"),
    "permission without a source": (_forbidden(f"{P.FORBIDDEN} (nobody: refused)"), "no valid reason"), "permission without a cause": (_forbidden(f"{P.FORBIDDEN} (gsm8k: later)"), "no valid reason"),
    "forbidden after the last verifier": (_set("unresolved after 3", reason=f"{P.FORBIDDEN} (numinamath_1_5: refused)"), "no valid reason"),
    "no seals": (lambda r, m: m["processing"].update(stages={}), "seal of every stage"), "a seal is missing": (lambda r, m: m["processing"]["stages"].pop("verdicts"), "seal of every stage"),
    "no chain": (lambda r, m: m["processing"].update(verifier_chain=[]), "verifier_chain"), "longer chain": (lambda r, m: m["processing"]["verifier_chain"].append("fourth"), "not every verifier was asked"),
    "more required pairs than there are": (lambda r, m: m["processing"].update(required_relationships=m["processing"]["required_relationships"] + 100), "differs from the relationships"),
    "failure of the verifier": (lambda r, m: m["processing"].update(systematic_failure_max_fraction=0.0), "failure of the verifier")}


@pytest.mark.parametrize("name", FORGERIES)
def test_no_label_passes_that_the_content_contradicts(published, tmp_path, name):
    change, text = FORGERIES[name]
    d = forge(published[1].directory, tmp_path, change)
    for inventory in (None, published[0].inv):
        with pytest.raises(ReleaseValidationError, match=text):
            R.load(d, inventory=inventory)


def test_legitimate_uncertainty_restrictions_and_deferral_pass(published, tmp_path):
    w, release = published
    gaps = Counter((g["channel"], g["reason"], g["scope"]) for g in release.rows("gaps"))
    assert gaps[("semantic", TOO_LONG, "local")] == 2 and gaps[("minhash_datatrove", "lexical_search_not_possible_too_short", "restriction")] == 1
    kinds = Counter((u["outcome"], u["reason"].split(":")[0]) for u in release.rows("unresolved"))
    assert kinds == {("uncertain", "unresolved after 3 verifier(s)"): 1, ("uncertain", "verifier_disagreement"): 1, ("uncertain", "contradictory_answer"): 1, ("deferred", "both questions are protected (D-182)"): 1}
    assert release.manifest.populations["retained"].count == 1                      # everything else touches an open point or a protected question
    same = forge(release.directory, tmp_path, lambda rows, m: None)
    assert R.load(same, inventory=w.inv).manifest.release_id == release.manifest.release_id


ANSWERS = {"no usable answer": ("no json", "unverified"), "refused": ({"refusal": "x"}, "unverified"), "input_too_long": (None, "unverified"), "forbidden": (None, "unverified"), "conflicting": (None, "unverified")}


@pytest.mark.parametrize("name", ANSWERS)
def test_every_kind_of_open_pair_that_a_run_makes_is_accepted(make, name):
    answer, outcome = ANSWERS[name]
    cfg = W.config(verification={**LENIENT, "max_attempts": 1})
    if name == "input_too_long":
        limits = cfg.model_dump(mode="json")["verification"]["verifiers"]
        cfg = W.config(verification={**LENIENT, "verifiers": {n: {**x, "max_input_tokens": 300} for n, x in limits.items()}})
    w = make(PAIR, {"1.0|1.1": answer} if answer else {}, cfg=cfg)
    if name == "forbidden":
        w.v(_less()).resolve()
    else:
        w.verification = W.verify(w.run, w.ev, w.provider)
        if name == "conflicting":
            w.again(W.DIFFERENT)
            w.verification.resolve()
    w.group()
    u, = w.release().rows("unresolved")
    assert u["outcome"] == outcome


def test_an_open_pair_may_rest_on_the_fallback(tmp_path):
    names = {"d": {"relationship_id": "x", "required": True, "outcome": "uncertain", "attempts": [{"verifier": "local", "state": "uncertain", "verdict": P.DISAGREEMENT.to_dict()}], "reason": "unresolved after 1 verifier(s): uncertain"}}
    assert R._why_open(names["d"], ["small"], ["local"], set()) == (False, "uncertain", "uncertain", "uncertain")


def test_a_use_of_a_known_record_cannot_be_called_unmatched(make, tmp_path):
    from selfcorr.dedup.v0 import lineage as L

    w = make(script={"1.0|1.1": W.DIFFERENT}).verified()
    old = w.release()
    q = next(old.rows("retained"))["canonical_question_id"]
    exposure = L.ExposureRecord.model_validate({"schema_version": 1, "release_id": old.manifest.release_id, "complete": True, "uses": [{"canonical_question_id": q, "use": "generated", "reference": "synthetic"}]})
    new = w.run.release(w.root / "next", created_at=NOW, previous=[(old, exposure)])

    def hide(rows, m):
        r, = rows["restrictions"]
        record, = (x["source_record_id"] for c in rows["canonical_questions"] if c["canonical_question_id"] == r["canonical_question_id"] for x in c["members"])
        r.update(unmatched_records=[{"record_id": record, **r["direct"][0]}], direct=[], group_uses=[], forbids=[], conflict=False)

    with pytest.raises(ReleaseValidationError, match="listed as unmatched"):
        R.load(forge(new.directory, tmp_path, hide))


@pytest.mark.parametrize("name", ("gaps", "manifest", "index"))
def test_a_field_that_occurs_twice_is_refused_in_a_release_too(published, tmp_path, name):
    d = forge(published[1].directory, tmp_path, lambda rows, m: None)
    index = json.loads((d / R.INDEX_FILE).read_text(encoding="utf-8"))
    f, old, new = {"gaps": (R.FILE["gaps"], '"scope":', '"scope":"global","scope":'), "manifest": (R.MANIFEST_FILE, '"scientifically_approved":', '"scientifically_approved": true, "scientifically_approved":'),
                   "index": (R.INDEX_FILE, '"schema_version":', '"schema_version": 2, "schema_version":')}[name]
    text = (d / f).read_text(encoding="utf-8")
    assert old in text
    (d / f).write_text(text.replace(old, new, 1), encoding="utf-8", newline="\n")
    if name != "index":
        atomic_write_json(d / R.INDEX_FILE, {**index, "files": {**index["files"], f: sha256_file(d / f)}})
    with pytest.raises(ReleaseValidationError, match="canonical form|occurs twice|no readable release index"):
        R.load(d)


def test_the_table_of_gaps_is_the_one_that_the_run_uses(repo_root):
    """Every scope that the consolidation writes is in the table, with the same value."""
    text = (repo_root / "src/selfcorr/dedup/v0/candidates.py").read_text(encoding="utf-8")
    written = {(c, r) for c, r in GAP_SCOPE if f"'{r}'" in text}
    assert written == set(GAP_SCOPE) and all(s in ("local", "global", "restriction", None) for v in GAP_SCOPE.values() for s in v)
    assert {k for k, v in GAP_SCOPE.items() if "global" in v} == {("semantic", TOO_LONG), ("semantic_protected_to_discovery", "retrieval_capacity_exceeded")}


def test_the_contract_names_the_stages_of_a_run():
    assert tuple(STAGES) == PROCESSING_STAGES


def test_the_sources_with_text_in_their_context_are_named():
    adapters = {k: d.adapter for k, d in Registry.load().datasets.items()}
    assert {k for k, a in adapters.items() if a in records_module.TEXT_CONTEXT} == set(records_module.TEXT_CONTEXT_SOURCES)
