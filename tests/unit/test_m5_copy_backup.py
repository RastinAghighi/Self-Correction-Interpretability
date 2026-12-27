"""M5 group I: logical identity separate from location - verified copies, lossless repacking, backup evidence and the
fail-closed release check (no deletion function exists)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

torch = pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.activations.store import copying
from selfcorr.activations.store.copying import (CopyRefused, backup_evidence, check_release,
                                                failure_domain_statement, verified_copy, verify_copy)
from selfcorr.activations.store.reader import ActivationReader
from selfcorr.testing.storage_fixtures import new_store, provenance_model, storage_config, stored_run


@pytest.fixture()
def source(tmp_path):
    store = new_store(tmp_path / "primary", failure_domain="disk-a")
    run, _sink, ms, recs = stored_run(store, scfg=storage_config(block_rows=4))
    return store, run, ms, recs


def _snapshot(store):
    return {p.relative_to(store.root).as_posix(): p.read_bytes() for p in store.root.rglob("*") if p.is_file()}


def test_verified_copy_keeps_logical_identity(tmp_path, source):
    src, run, ms, recs = source
    dst = new_store(tmp_path / "backup", role="backup", failure_domain="disk-b")
    for rec in recs:
        out = verified_copy(src, dst, rec.capture_manifest_id, provenance=provenance_model())
        assert out.representation.kind == "verified_copy" and out.representation.source_store_id == src.store_id
        assert out.logical_content_sha256 == rec.logical_content_sha256 and out.store_id == dst.store_id
        assert verified_copy(src, dst, rec.capture_manifest_id, provenance=provenance_model()) == out   # idempotent
        check = verify_copy(src, dst, rec.capture_manifest_id)
        assert not check["same_physical_file"]
        r = ActivationReader(dst, strict=True).read(rec.capture_manifest_id, 1, rec.layers[1].stored.iter_positions())
        o = next(o for o in run.outcomes if o.sequence_id == rec.attempt_id)
        assert all(torch.equal(r.rows[p], o.capture.vector(1, p)) for p in r.positions)
    assert failure_domain_statement(src, dst).startswith("declared distinct")


@pytest.mark.parametrize("kw", [dict(block_rows=1), dict(codec="zlib:9"), dict(container="bits", codec="lzma:1"),
                                dict(block_rows=7, codec="shuffle-zlib:3")])
def test_lossless_repack_never_deletes_its_source(tmp_path, source, kw):
    src, _run, _ms, recs = source
    before = _snapshot(src)
    dst = new_store(tmp_path / "repack", role="working_copy")
    rec = recs[0]
    out = verified_copy(src, dst, rec.capture_manifest_id, provenance=provenance_model(), **kw)
    assert out.representation.kind == "repack" and out.logical_content_sha256 == rec.logical_content_sha256
    assert [x.content_sha256 for x in out.layers] == [x.content_sha256 for x in rec.layers]
    assert _snapshot(src) == before                         # the source is untouched (bytes and file set)
    verify_copy(src, dst, rec.capture_manifest_id)


def test_backup_evidence_requires_a_distinct_verified_backup(tmp_path, source, monkeypatch):
    src, _run, _ms, recs = source
    rec = recs[0]
    with pytest.raises(CopyRefused, match="itself|same store"):
        verified_copy(src, src, rec.capture_manifest_id, provenance=provenance_model())
    work = new_store(tmp_path / "work", role="working_copy")
    verified_copy(src, work, rec.capture_manifest_id, provenance=provenance_model())
    with pytest.raises(CopyRefused, match="role"):
        backup_evidence(src, work, rec.capture_manifest_id, verified_by="owner")    # a working copy is no backup
    bak = new_store(tmp_path / "bak", role="backup")
    verified_copy(src, bak, rec.capture_manifest_id, provenance=provenance_model())
    ev = backup_evidence(src, bak, rec.capture_manifest_id, verified_by="owner")
    later = datetime.now(timezone.utc) + timedelta(seconds=5)
    assert ev.is_verified_original_copy(rec.logical_content_sha256, at=later,
                                        artifact_location_ref=f"{src.store_id}:records/{rec.capture_manifest_id}")
    assert failure_domain_statement(src, bak).startswith("unknown")
    monkeypatch.setattr(copying.os.path, "samefile", lambda a, b: True)
    with pytest.raises(CopyRefused, match="hard link"):
        backup_evidence(src, bak, rec.capture_manifest_id, verified_by="owner")


def test_release_is_refused_without_authorization_or_for_the_last_copy(tmp_path, source):
    src, _run, _ms, recs = source
    rec = recs[0]
    before = _snapshot(src)
    auth = {"kind": "release_authorized", "decided_by": "research owner"}
    assert any("authorization" in x for x in check_release(rec, copies=[]))
    assert any("last recoverable" in x for x in check_release(rec, copies=[], authorization=auth))
    work = new_store(tmp_path / "work", role="working_copy")
    verified_copy(src, work, rec.capture_manifest_id, provenance=provenance_model())
    assert any("last recoverable" in x for x in check_release(rec, copies=[(work, "working_copy")],
                                                               authorization=auth))
    bak = new_store(tmp_path / "bak", role="backup")
    verified_copy(src, bak, rec.capture_manifest_id, provenance=provenance_model())
    assert check_release(rec, copies=[(bak, "backup")], authorization=auth) == []
    assert _snapshot(src) == before and not hasattr(copying, "delete") and not hasattr(copying, "release")
