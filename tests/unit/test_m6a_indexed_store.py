"""M6-A: indexed authoritative collection history (D-206 prerequisite, D-256, D-258).

Offline only: synthetic infrastructure-test pool, scripted fixtures, real child-process crashes. The filesystem
records stay the single authority; the SQLite index is derived, verified and rebuildable.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys

import pytest

pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.contracts.collection import CollectionAssignment, collection_assignment_id
from selfcorr.contracts.common import RecordProvenance
from selfcorr.generation.assignments import build_assignments
from selfcorr.generation.engine import ScriptedExecutor
from selfcorr.generation.indexed_store import IndexedCollectionStore, audit_indexed_store
from selfcorr.generation.natural import CollectionAuthority, StoreIntegrityError, run_collection, verify_store
from selfcorr.storage.evidence_index import IndexInconsistent
from selfcorr.testing import generation_fixtures as gf

PROV = RecordProvenance(**gf.PROV)


class Crash(BaseException):
    pass


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    return gf.fixture_pool(tmp_path_factory.mktemp("m6apool"))


@pytest.fixture(scope="module")
def tok():
    from selfcorr.generation.models import tiny_tokenizer

    return tiny_tokenizer()


def _bound(root, pool, tok, *, indexed=True, protocol_id="m6a", failures=None, retry_limit=2, fault=None):
    auth = CollectionAuthority(root, create=True)
    proto = gf.test_protocol(pool, protocol_id=protocol_id, retry_limit=retry_limit, authority_id=auth.authority_id)
    ex = ScriptedExecutor(gf.scripted_scripts(pool, proto, tok), eos_token_id=tok.eos_token_id,
                          model_id="tiny_llama_4l", failures=failures)
    env = gf.tiny_environment(pool, proto, executor=ex, tokenizer=tok)
    store = IndexedCollectionStore(auth, protocol_id, fault=fault) if indexed else auth.protocol_store(protocol_id)
    return auth, env, ex, store, build_assignments(pool, proto, PROV)


def _later_round(a: CollectionAssignment) -> CollectionAssignment:
    data = {**a.to_dict(), "round": {"round_id": "round-1", "kind": "adaptive", "index": 1}}
    data["assignment_id"] = collection_assignment_id(a.protocol_id, a.canonical_question_id, a.role_manifest_id,
                                                     "round-1", research_role=a.research_role,
                                                     generation_policy=a.generation_policy,
                                                     covered_roles=a.covered_roles)
    return CollectionAssignment.model_validate(data)


def _evidence_digests(store) -> dict:
    out = {}
    for p in sorted(store.root.rglob("*.json")):
        rel = p.relative_to(store.root).as_posix()
        if not rel.startswith(("index/", "quarantine/", "runs/")):
            out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def test_indexed_collection_matches_plain_store_and_audits(pool, tok, tmp_path):
    _, env, _, store, asg = _bound(tmp_path / "i", pool, tok)
    rep = run_collection(store, env, asg)
    _, env2, _, plain, asg2 = _bound(tmp_path / "p", pool, tok, indexed=False)
    rep2 = run_collection(plain, env2, asg2)
    assert rep.accepted == rep2.accepted == len(asg)
    for a, b in zip(asg, asg2):
        t1, _ = store.read_trace(store.history(a)[0].attempt_id)
        t2, _ = plain.read_trace(plain.history(b)[0].attempt_id)
        assert t1.generated_token_ids == t2.generated_token_ids
    store.acquire()
    try:
        c = store.counts()
        assert c["assignments"] == c["claims"] == c["accepted"] == len(asg) and c["open"] == 0
        audit = audit_indexed_store(store, pool, render=env.render, batch=2)
        assert audit["accepted"] == len(asg) and audit["batches"] >= 2
        assert audit["index"]["evidence_items"] == audit["index"]["index_rows"]
    finally:
        store.release()
    # the plain verifier reads the same authoritative history and agrees
    assert verify_store(store, pool, render=env.render)["accepted"] == len(asg)


def test_duplicate_canonical_assignment_refused_by_claim(pool, tok, tmp_path):
    _, env, ex, store, asg = _bound(tmp_path / "a", pool, tok)
    run_collection(store, env, asg)
    later = _later_round(next(a for a in asg if a.research_role == "training"))
    calls = len(ex.calls)
    with pytest.raises(StoreIntegrityError, match="already claimed"):
        run_collection(store, env, [later])
    assert len(ex.calls) == calls and not (store.root / "assignments" / f"{later.assignment_id}.json").exists()


def test_insertion_does_not_scan_prior_assignments(pool, tok, tmp_path, monkeypatch):
    _, env, _, store, asg = _bound(tmp_path / "s", pool, tok)
    from selfcorr.generation import natural as nat

    monkeypatch.setattr(nat.NaturalCollectionStore, "assignments",
                        lambda self: (_ for _ in ()).throw(AssertionError("history scan")))
    store.acquire()
    try:
        reads = []
        for a in asg:
            before = store.index.ops["evidence_reads"]
            store.put_assignment(a)
            reads.append(store.index.ops["evidence_reads"] - before)
        assert set(reads) == {0}                         # no evidence re-read per insertion, at any history size
        for a in asg:                                    # idempotent re-insertion (resume)
            store.put_assignment(a)
        assert store.counts()["assignments"] == len(asg)
        hit = store.assignment_for_question(asg[-1].canonical_question_id)
        assert hit == asg[-1]
    finally:
        store.release()


def test_stale_or_missing_index_rows_never_admit_a_duplicate(pool, tok, tmp_path):
    _, env, _, store, asg = _bound(tmp_path / "st", pool, tok)
    run_collection(store, env, asg)
    before = _evidence_digests(store)
    db = sqlite3.connect(str(store.root / "index" / "collection_index.sqlite"))
    db.execute("DELETE FROM entries")                    # simulate a completely stale index
    db.commit()
    db.close()
    # M6.1 (D-264): the stale index is detected when the session opens - nothing is decided from it and the lock
    # is not held (M6 detected it only lazily, at the first lookup)
    with pytest.raises(IndexInconsistent, match="no index row"):
        store.acquire()
    assert not (store.root / "protocol.lock").exists()
    store.acquire(repair_index=True)                     # explicit operator recovery from the evidence
    try:
        assert store.session_report["rebuild_reason"] == "explicit_repair"
        assert store.session_report["inconsistencies"]
        cq = asg[0].canonical_question_id
        assert store.assignment_for_question(cq) == asg[0]
        with pytest.raises(StoreIntegrityError, match="already claimed"):     # claims survive the rebuild
            store.put_assignment(_later_round(next(a for a in asg if a.research_role == "training")))
        assert store.verify_index()["evidence_items"] > 0
    finally:
        store.release()
    assert _evidence_digests(store) == before          # rebuild never changes the scientific history


@pytest.mark.parametrize("damage", ["row_digest", "evidence_bytes", "orphan_row"])
def test_conflicting_index_or_evidence_is_detected(damage, pool, tok, tmp_path):
    _, env, _, store, asg = _bound(tmp_path / damage, pool, tok)
    run_collection(store, env, asg)
    dbp = store.root / "index" / "collection_index.sqlite"
    a = asg[0]
    if damage == "row_digest":
        db = sqlite3.connect(str(dbp))
        db.execute("UPDATE entries SET sha256=? WHERE kind='assignment' AND key=?", ("0" * 64, a.assignment_id))
        db.commit()
        db.close()
    elif damage == "evidence_bytes":
        p = store.root / "assignments" / f"{a.assignment_id}.json"
        p.write_bytes(p.read_bytes().replace(b'"provenance"', b'"provenance" '))
    else:
        db = sqlite3.connect(str(dbp))
        db.execute("INSERT INTO entries (kind, key, relpath, sha256) VALUES ('marker', 'cq_x', 'accepted/x.json', ?)",
                   ("1" * 64,))
        db.commit()
        db.close()
    with pytest.raises(IndexInconsistent):              # M6.1: refused at session open (D-264)
        store.acquire()
    reader = IndexedCollectionStore(store.authority, store.protocol_id)
    if damage != "orphan_row":                           # a lock-free reader also fails closed on the row
        with pytest.raises(IndexInconsistent):
            reader.assignment(a.assignment_id)
    if damage == "evidence_bytes":                       # the evidence itself changed: a rebuild cannot hide it
        store.acquire(repair_index=True)
        try:
            assert store.verify_index()
        finally:
            store.release()


@pytest.mark.parametrize("stage", ["after_intent", "after_evidence", "after_apply"])
def test_in_process_interruption_is_reconciled(stage, pool, tok, tmp_path):
    def fault(what, s):
        if (what, s) == ("assignment", stage):
            raise Crash(stage)

    auth, env, _, store, asg = _bound(tmp_path / stage, pool, tok, fault=fault)
    store.acquire()
    with pytest.raises(Crash):
        store.put_assignment(asg[0])
    store.index.close()                                  # simulated death: no clean session end
    store.index = None
    store.release()
    fresh = IndexedCollectionStore(auth, env.protocol.protocol_id)
    fresh.acquire()
    try:
        rep = fresh.session_report
        assert rep["unclean_previous_session"]
        exists = (fresh.root / "assignments" / f"{asg[0].assignment_id}.json").exists()
        assert exists == (stage != "after_intent")
        fresh.put_assignment(asg[0])                     # resume completes the same assignment idempotently
        fresh.verify_index()
        assert fresh.assignment_for_question(asg[0].canonical_question_id) == asg[0]
    finally:
        fresh.release()


@pytest.mark.parametrize("stage", ["after_intent", "after_evidence", "after_apply"])
def test_real_child_process_crash_is_reconciled(stage, pool, tok, tmp_path):
    auth, env, _, store, asg = _bound(tmp_path / ("c" + stage), pool, tok)
    store.acquire()
    store.release()                                      # index created, clean session
    path = tmp_path / "asg.json"
    a = next(x for x in asg if x.research_role == "training")
    path.write_text(json.dumps(a.to_dict()), encoding="utf-8")
    proc = subprocess.run([sys.executable, "-m", "selfcorr.testing.m6_crash", str(auth.root),
                           env.protocol.protocol_id, str(path), "assignment", stage],
                          capture_output=True, timeout=120)
    assert proc.returncode == 17, proc.stderr.decode()[-2000:]
    (store.root / "protocol.lock").unlink()             # the dead child left its lock (operator break_lock)
    fresh = IndexedCollectionStore(auth, env.protocol.protocol_id)
    fresh.acquire()
    try:
        assert fresh.session_report["unclean_previous_session"]
        fresh.put_assignment(a)
        assert fresh.verify_index()
        with pytest.raises(StoreIntegrityError, match="already claimed"):
            fresh.put_assignment(_later_round(a))
    finally:
        fresh.release()


def test_legacy_history_migrates_and_plain_writers_are_refused(pool, tok, tmp_path):
    auth, env, _, plain, asg = _bound(tmp_path / "m", pool, tok, indexed=False)
    run_collection(plain, env, asg[:3])
    before = _evidence_digests(plain)
    idx = IndexedCollectionStore(auth, env.protocol.protocol_id)
    rep = run_collection(idx, env, asg)                   # migration on first indexed open, then resume
    assert rep.accepted == len(asg)
    assert {k: v for k, v in _evidence_digests(idx).items() if k in before} == before
    with pytest.raises(StoreIntegrityError, match="indexed"):
        auth.protocol_store(env.protocol.protocol_id).put_assignment(asg[0])


def test_run_scope_is_given_plus_open_history(pool, tok, tmp_path, monkeypatch):
    _, env, _, store, asg = _bound(tmp_path / "scope", pool, tok)
    run_collection(store, env, asg[:2])
    from selfcorr.generation import natural as nat

    seen = []
    real = nat.recover
    monkeypatch.setattr(nat, "recover", lambda s, e, a: seen.append(a.assignment_id) or real(s, e, a))
    rep = run_collection(store, env, asg[2:4])
    assert rep.accepted == 2 and sorted(seen) == sorted(a.assignment_id for a in asg[2:4])
