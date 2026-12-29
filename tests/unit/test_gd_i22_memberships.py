"""GD-I2.2 (R5): no text leaves on the word of a damaged membership. The run is changed through another connection while the same objects stay in use."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="the V0 deduplication needs numpy")
pytest.importorskip("torch", reason="the V0 deduplication needs torch")

from selfcorr.dedup.v0 import processing as P  # noqa: E402
from selfcorr.dedup.v0.pipeline import Run  # noqa: E402
from selfcorr.dedup.v0.state import State, StateError  # noqa: E402
from selfcorr.errors import SafetyGateError  # noqa: E402
from selfcorr.testing import v0_world as W  # noqa: E402

TODAY = date(2026, 12, 28)
PRODUCTION = Path(__file__).resolve().parents[2] / "configs" / "dedup" / "external_processing.yaml"
ASKED = W.question(1, 50)                                                            # the wording of the protected question
FAMILY = [W.item(W.question(1, 0)), W.item(ASKED, source="gsm8k"), W.item(W.question(2, 0)), W.item(W.question(3, 0), source="math500")]
SHARED = {"one task": [*FAMILY, W.item(ASKED)], "another task context": [*FAMILY, W.item(ASKED, context="unknown")]}
ONLY_ACTIVE = W.permission(W.ACTIVE)
SEALED = "not the ones that were sealed"


class World:
    def __init__(self, root, items):
        self.items, self.cfg, self.sent = items, W.config(), []
        self.inv, self.out = W.write_inventory(root / "inv", items), root / "run"
        self.run = Run(self.out, self.inv, self.cfg, create=True)
        W.retrieve(self.run, items)
        self.ev, self.provider = P.Evidence(root / "ev" / "e.sqlite"), W.FakeProvider(root / "provider")
        create = self.provider.create
        self.provider.create = lambda data, **kw: (self.sent.append(data), create(data, **kw))[1]

    def v(self, allowed=None):
        return P.Verification(self.run.state, self.ev, self.cfg, allowed or W.permission(), campaign="test-1", today=TODAY)

    def submit(self, v, m):
        return v.submit(m, self.provider, authorization=P.SubmissionAuthorization(manifest=m, synthetic_test=True))

    def outside(self, *sql):
        """Another connection, which commits at once and waits for nobody."""
        with closing(sqlite3.connect(self.out / "state.sqlite", timeout=0)) as db:
            for x in sql:
                assert db.execute(x).rowcount, x
            db.commit()

    def files(self):
        return sorted(p.name for p in self.ev.path.parent.rglob("*") if p.is_file() and not p.name.startswith("e.sqlite"))

    def manifests(self):
        return self.ev.db.execute("SELECT id, state FROM manifest ORDER BY id").fetchall()

    def num(self, source):
        return self.run.state.db.execute("SELECT MIN(num) FROM node_of JOIN record USING (id) WHERE source = ? AND rendering = ?", (source, P.hashlib.sha256(ASKED.encode()).hexdigest())).fetchone()[0]


@pytest.fixture
def make(tmp_path):
    made = []

    def build(items=FAMILY):
        made.append(World(tmp_path / f"w{len(made)}", items))
        return made[-1]

    yield build
    for w in made:
        w.run.close()
        w.ev.close()


MEMBERSHIP = "DELETE FROM node_of WHERE id IN (SELECT id FROM record WHERE source = 'gsm8k')"
RECORD = "DELETE FROM record WHERE source = 'gsm8k'"
DAMAGE = {
    "protected membership deleted": [MEMBERSHIP], "protected record deleted": [RECORD], "both deleted": [MEMBERSHIP, RECORD],
    "discovery membership deleted": ["DELETE FROM node_of WHERE id IN (SELECT id FROM record WHERE source = 'numinamath_1_5')"],
    "membership of another node": ["UPDATE node_of SET num = (SELECT num FROM node_of JOIN record USING (id) WHERE source = 'math500') WHERE id IN (SELECT id FROM record WHERE source = 'gsm8k')"],
    "membership of no node": ["UPDATE node_of SET num = 999 WHERE id IN (SELECT id FROM record WHERE source = 'gsm8k')"],
    "membership of an unknown record": ["UPDATE node_of SET id = 'x' WHERE id IN (SELECT id FROM record WHERE source = 'gsm8k')"],
    "source exchanged": ["UPDATE record SET source = 'numinamath_1_5' WHERE source = 'gsm8k'"],
    "source exchanged in the membership too": ["UPDATE record SET source = 'numinamath_1_5', membership = replace(membership, 'gsm8k', 'numinamath_1_5') WHERE source = 'gsm8k'"],
    "revision exchanged": ["UPDATE record SET membership = replace(membership, '\"dataset_revision\": \"0', '\"dataset_revision\": \"1')"],
    "node deleted": ["DELETE FROM node WHERE num IN (SELECT num FROM node_of JOIN record USING (id) WHERE source = 'gsm8k')"],
    "node with another text": ["UPDATE node SET rendering = (SELECT rendering FROM record WHERE source = 'math500') WHERE num IN (SELECT num FROM node_of JOIN record USING (id) WHERE source = 'gsm8k')"],
    "text changed": ["UPDATE content SET text = text || ' '"], "text deleted": ["DELETE FROM content"],
    "pair not required": ["UPDATE pair SET required = 0"], "pair of other questions": ["UPDATE pair SET b = b + 1000"], "pair with other evidence": ["UPDATE pair SET evidence = 'x'"]}


# -- the four reproductions of the independent review ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("damage", (MEMBERSHIP, RECORD), ids=("A membership", "B record"))
def test_a_refused_submission_stays_refused_after_the_rows_are_deleted(make, damage):
    w = make()
    m, = w.v().prepare("small")["manifests"]
    v = w.v(ONLY_ACTIVE)
    with pytest.raises(SafetyGateError, match="gsm8k: no entry"):
        w.submit(v, m)
    w.outside(damage)
    for verification in (v, w.v(ONLY_ACTIVE)):
        with pytest.raises(StateError, match=SEALED):
            w.submit(verification, m)
    assert w.sent == [] and w.manifests() == [(m, "prepared")]


@pytest.mark.parametrize("items", (FAMILY, *SHARED.values()), ids=("C", "D one task", "D another task context"))
@pytest.mark.parametrize("damage", (MEMBERSHIP, RECORD), ids=("membership", "record"))
def test_nothing_is_prepared_after_the_rows_are_deleted(make, items, damage):
    w = make(items)
    v = w.v(ONLY_ACTIVE)
    first = v.prepare("small")
    assert first["manifests"] == [] and first["counts"]["external_processing_not_permitted"] > 0
    w.outside(damage)
    for verification in (v, w.v(ONLY_ACTIVE)):
        with pytest.raises(StateError, match=SEALED):
            verification.prepare("small")
    assert w.files() == [] and w.manifests() == []


# -- every damage, every operation ----------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", DAMAGE)
def test_no_operation_works_with_damaged_rows_that_were_checked_before(make, name):
    w = make([*FAMILY, W.item(W.question(1, 1))])
    v = w.v()
    m = v.prepare("small", limit=1)["manifests"][0]                                  # everything was read and allowed once, by this very object
    v.plan()
    before = w.files(), w.manifests()
    w.outside(*DAMAGE[name])
    for verification in (v, w.v(), w.v(ONLY_ACTIVE)):
        for step in (verification.plan, lambda: verification.prepare("small"), lambda: w.submit(verification, m), verification.resolve):
            with pytest.raises(StateError):
                step()
    assert w.sent == [] and (w.files(), w.manifests()) == before


@pytest.mark.parametrize("name", ("protected membership deleted", "protected record deleted", "source exchanged"))
def test_a_later_process_prepares_nothing_either(make, name):
    """It has no result of an earlier check, and has to read the records all the same."""
    w = make()
    w.run.close()
    w.outside(*DAMAGE[name])
    w.run = Run(w.out, w.inv, w.cfg)
    v = w.run.verification(w.ev, ONLY_ACTIVE, campaign="test-1", today=TODAY)
    for step in (v.plan, lambda: v.prepare("small")):
        with pytest.raises(StateError, match=SEALED):
            step()
    assert w.files() == []


def test_a_change_by_the_connection_of_the_run_itself_is_found(make):
    w = make()
    v = w.v()
    m, = v.prepare("small")["manifests"]
    w.run.state.db.execute(MEMBERSHIP)
    with pytest.raises(StateError, match=SEALED):
        w.submit(v, m)
    assert w.sent == []


def test_repaired_rows_can_be_used_again(make):
    w = make()
    v = w.v()
    m, = v.prepare("small")["manifests"]
    rows = w.run.state.db.execute("SELECT id, num FROM node_of JOIN record USING (id) WHERE source = 'gsm8k'").fetchall()
    w.outside(MEMBERSHIP)
    with pytest.raises(StateError):
        w.submit(v, m)
    w.outside(*(f"INSERT INTO node_of VALUES ('{i}', {n})" for i, n in rows))
    w.submit(v, m)                                                                   # refused before anything was sent: no reconciliation is needed
    assert len(w.sent) == 1 and w.manifests() == [(m, "submitted")]


# -- the lookup itself: nothing follows from what is not there ----------------------------------------------------------------------------------------------------------


@pytest.fixture
def unsealed(monkeypatch):
    """As if every seal fitted: only the lookup is left."""
    monkeypatch.setattr(State, "require", lambda self, stage, *a, **kw: self.seal_of(stage))


@pytest.mark.parametrize("items", SHARED.values(), ids=SHARED)
@pytest.mark.parametrize("name", ("protected membership deleted", "protected record deleted", "both deleted", "membership of another node", "membership of no node", "membership of an unknown record",
                                  "source exchanged"))
def test_an_incomplete_lookup_gives_no_permission(make, unsealed, items, name):
    w = make(items)
    v = w.v()
    num = w.num(W.ACTIVE)
    assert v.sources(num) == [("gsm8k", "0" * 40), (W.ACTIVE, "0" * 40)]
    w.outside(*DAMAGE[name])
    with pytest.raises(StateError, match="no permission follows"):
        v.sources(num)
    with pytest.raises(StateError):
        w.v(ONLY_ACTIVE).prepare("small")
    assert w.files() == []


@pytest.mark.parametrize("value", ("NULL", "7", "''"))
def test_a_membership_without_a_revision_gives_no_permission(make, unsealed, value):
    w = make()
    w.outside(f"UPDATE record SET membership = json_set(membership, '$.dataset_revision', {value}) WHERE source = 'gsm8k'")
    with pytest.raises(StateError, match="no permission follows"):
        w.v().sources(w.num("gsm8k"))


def test_a_question_that_the_run_does_not_know_has_no_permission(make, unsealed):
    w = make()
    with pytest.raises(StateError, match="has no text"):
        w.v().not_permitted(999, "fake")


def test_a_record_is_found_by_its_own_text_too(make, unsealed):
    """Whatever text its node carries: this wording is the one of a protected record."""
    w = make(SHARED["another task context"])
    mine, other = w.num(W.ACTIVE), w.num("gsm8k")
    assert mine != other
    w.outside(f"UPDATE node SET rendering = 'x' WHERE num = {other}")
    assert w.v().sources(mine) == [("gsm8k", "0" * 40), (W.ACTIVE, "0" * 40)]
    w.outside(MEMBERSHIP)                                                            # now it belongs to no node, and no count of a node with this text shows it
    with pytest.raises(StateError, match="no permission follows"):
        w.v().sources(mine)


def test_every_source_and_every_revision_of_a_wording_is_asked(make, unsealed):
    w = make([*SHARED["another task context"], W.item(ASKED, source="math500", context="unknown")])
    num = w.num(W.ACTIVE)
    assert [s for s, _ in w.v().sources(num)] == ["gsm8k", "math500", W.ACTIVE]
    for left in ("gsm8k", "math500", W.ACTIVE):
        allowed = W.permission(*({"gsm8k", "math500", W.ACTIVE} - {left}))
        assert w.v(allowed).not_permitted(num, "fake") == f"{left}: no entry"
    w.outside("UPDATE record SET membership = replace(membership, '\"dataset_revision\": \"0', '\"dataset_revision\": \"1') WHERE source = 'math500'")
    assert w.v().not_permitted(num, "fake") == "math500: approved for another revision"


# -- changes at the worst moment --------------------------------------------------------------------------------------------------------------------------------------


def _after_the_check(monkeypatch, w, sql):
    """The rows change directly after both stages were compared with their seals, before the first permission is looked up."""
    require, done = State.require, []

    def slow(self, stage, *a, **kw):
        out = require(self, stage, *a, **kw)
        if stage == "pairs" and self.db.in_transaction and not done:
            done.append(stage)
            w.outside(sql)                                                           # commits at once: the snapshot keeps nobody from writing
        return out

    monkeypatch.setattr(State, "require", slow)
    return done


@pytest.mark.parametrize("damage", (MEMBERSHIP, RECORD, "UPDATE record SET source = 'numinamath_1_5', membership = replace(membership, 'gsm8k', 'numinamath_1_5')"))
@pytest.mark.parametrize("items", (FAMILY, SHARED["one task"]), ids=("alone", "shared"))
def test_permissions_are_decided_on_the_rows_that_were_checked(make, monkeypatch, damage, items):
    w = make(items)
    v = w.v(ONLY_ACTIVE)
    done = _after_the_check(monkeypatch, w, damage)
    out = v.prepare("small")
    assert done and out["manifests"] == [] and out["counts"]["external_processing_not_permitted"] > 0 and w.files() == []
    with pytest.raises(StateError, match=SEALED):                                    # the next operation reads the change
        v.prepare("small")


@pytest.mark.parametrize("allowed, text", ((None, "changed while its permissions were checked"), (ONLY_ACTIVE, "not permitted")))
def test_a_run_that_changes_during_the_check_sends_nothing(make, monkeypatch, allowed, text):
    w = make()
    m, = w.v().prepare("small")["manifests"]
    done = _after_the_check(monkeypatch, w, MEMBERSHIP)
    with pytest.raises((StateError, SafetyGateError), match=text):
        w.submit(w.v(allowed), m)
    assert done and w.sent == [] and w.manifests() == [(m, "prepared")]


def test_a_run_that_changes_between_check_and_claim_sends_nothing(make, monkeypatch):
    w = make()
    v = w.v()
    m, = v.prepare("small")["manifests"]
    check = v._check_again
    monkeypatch.setattr(v, "_check_again", lambda *a: (check(*a), w.outside(MEMBERSHIP)))
    with pytest.raises(StateError, match="nothing was sent"):
        w.submit(v, m)
    assert w.sent == [] and w.manifests() == [(m, "prepared")]


def test_the_run_is_not_held_while_the_provider_is_asked(make):
    w = make()
    v = w.v()
    m, = v.prepare("small")["manifests"]
    create, seen = w.provider.create, []

    def slow(data, **kw):
        seen.append((w.run.state.db.in_transaction, w.ev.db.in_transaction))
        return create(data, **kw)

    w.provider.create = slow
    w.submit(v, m)
    assert seen == [(False, False)]


@pytest.mark.parametrize("damage", (MEMBERSHIP, RECORD, "UPDATE content SET text = text || ' '"))
def test_an_unfinished_query_does_not_hide_a_later_change(make, damage):
    """Such a query keeps its connection at the old state of the database."""
    w = make([*FAMILY, *(W.item(W.question(1, m)) for m in range(1, 5))])
    v = w.v()
    m = v.prepare("small", limit=2)["manifests"][0]
    half, raw = v.pairs(), w.run.state.db.execute("SELECT * FROM pair")
    next(half), raw.fetchone()
    w.outside(damage)
    for step in (v.plan, lambda: v.prepare("small"), lambda: w.submit(v, m)):
        with pytest.raises(StateError, match=SEALED):
            step()
    assert next(half) and w.sent == [] and w.manifests() == [(m, "prepared")]


def test_an_unfinished_query_does_not_hide_a_change_during_the_check(make, monkeypatch):
    w = make([*FAMILY, *(W.item(W.question(1, m)) for m in range(1, 5))])
    v = w.v()
    m, = v.prepare("small")["manifests"]
    half = v.pairs()
    next(half)
    done = _after_the_check(monkeypatch, w, MEMBERSHIP)
    with pytest.raises(StateError, match="nothing was sent"):
        w.submit(v, m)
    assert done and next(half) and w.sent == []


def test_a_snapshot_is_never_older_than_its_check(make):
    w = make()
    with w.run.state.transaction():
        with pytest.raises(StateError, match="inside a transaction"):
            w.v().prepare("small")
    with pytest.raises(ZeroDivisionError):
        with w.run.state.snapshot():
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                w.run.state.db.execute(MEMBERSHIP)
            raise ZeroDivisionError
    assert not w.run.state.db.in_transaction and len(w.v().prepare("small")["manifests"]) == 1


def test_no_operation_uses_a_permission_that_an_earlier_one_looked_up(make):
    w = make()
    v = w.v()
    m, = v.prepare("small")["manifests"]
    v.permission = ONLY_ACTIVE                                                       # the same object, another permission
    with pytest.raises(SafetyGateError, match="gsm8k: no entry"):
        w.submit(v, m)
    v.permission = W.permission()
    v.retire(m)
    assert v.plan()["not_permitted"] == {}
    v.permission = ONLY_ACTIVE
    assert v.prepare("small")["manifests"] == [] and v.plan()["not_permitted"] == {"gsm8k: no entry": 1}
    v.permission = W.permission()
    v.resolve()
    assert w.run.state.db.execute("SELECT reason FROM verdict").fetchall() == [("not_processed: open for small",)] and w.sent == []


def test_the_rows_are_read_once_per_operation_and_not_per_pair(make, monkeypatch):
    w = make([W.item(W.question(1, m)) for m in range(8)] + [W.item(ASKED, source="gsm8k")])
    read, content = [], State._content
    monkeypatch.setattr(State, "_content", lambda self, stage: (read.append(stage), content(self, stage))[1])
    v = w.v()
    out = v.prepare("small")
    assert out["counts"]["prepared"] == 36 and read == ["records", "pairs"]
    read.clear()
    w.submit(v, out["manifests"][0])
    assert read == ["records", "pairs"]


# -- what stays possible, and what stays refused -----------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("items", (FAMILY, *SHARED.values()), ids=("alone", *SHARED))
def test_intact_and_completely_permitted_work_goes_through(make, items):
    w = make(items)
    v = w.v()
    m, = v.prepare("small")["manifests"]
    f, = w.files()
    batch = w.submit(v, m)["id"]
    assert w.sent == [(v.folder / f).read_bytes()]
    with pytest.raises(SafetyGateError, match="spent twice"):
        w.submit(v, m)
    w.provider.finish()
    v.inspect(w.provider)
    v.import_results(batch, w.provider.results(batch))
    v.resolve()
    assert w.run.state.db.execute("SELECT DISTINCT outcome FROM verdict JOIN pair USING (a, b) WHERE required AND blocked IS NULL").fetchall() == [("verified",)]
    assert v.prepare("small")["manifests"] == [] and len(w.sent) == 1


def test_the_name_of_the_directory_does_not_matter(tmp_path):
    root = tmp_path / "a#1 100%25"
    root.mkdir()
    w = World(root, FAMILY)
    try:
        m, = w.v().prepare("small")["manifests"]
        w.submit(w.v(), m)
        w.run.close()
        with Run(w.out, w.inv, w.cfg, writer=False) as reader, P.Evidence(w.ev.path, existing=True, writer=False) as ev:
            assert reader.verification(ev, W.permission(), campaign="test-1", today=TODAY).plan()["pairs"]["required"] == 1
        assert sorted(p.name for p in tmp_path.iterdir()) == [root.name]             # nothing was made under a name that was cut off
    finally:
        w.run.close()
        w.ev.close()


def test_the_seven_unresolved_permissions_of_production_send_nothing(make):
    production = P.load_external_processing(PRODUCTION)
    assert len(production.sources) == 7 and {p.status for p in production.sources.values()} == {"unresolved"}
    w = make(SHARED["one task"])
    v = w.v(production)
    out = v.prepare("small")
    assert out["manifests"] == [] and set(out["counts"]) == {"external_processing_not_permitted"} and w.files() == []
    m, = w.v().prepare("small")["manifests"]
    with pytest.raises(SafetyGateError, match="unresolved"):
        w.submit(v, m)
    assert w.sent == []
