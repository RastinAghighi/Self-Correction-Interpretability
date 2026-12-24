"""M6-E: fresh streaming copy verification, verified subset repack, orphan inventory, coordinate-scoped
multi-obligation retention and non-destructive release planning. Random-weight tiny-model captures (CPU) only.
Nothing in this module deletes original activation data; deletion is unavailable."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

import selfcorr.testing.generation_fixtures as gf
from selfcorr.activations.store import FaultPoints, LocalActivationStore
from selfcorr.activations.store.copying import (CopyRefused, backup_evidence, check_release, verified_copy,
                                                verify_copy)
from selfcorr.activations.store.inventory import inventory_store
from selfcorr.activations.store.reader import ActivationReader
from selfcorr.activations.store.retention_plan import (ObligationLedger, ReleaseUnavailable, execute_release,
                                                       obligations_for_eligibility, obligations_for_pending,
                                                       obligations_for_reservoir, plan_retention, release_binding,
                                                       simulate_release)
from selfcorr.activations.store.streaming_verify import CopyVerificationFailed, verify_surviving_copy
from selfcorr.activations.store.subset import positions_scope, subset_copy
from selfcorr.contracts.positions import PositionSet
from selfcorr.contracts.research import TaskCell
from selfcorr.contracts.retention_obligations import ActivationSubsetRecord, LayerScope, RetentionObligationEvent
from selfcorr.generation.models import tiny_tokenizer
from selfcorr.testing import m6_fixtures as mf

SRC = Path(__file__).resolve().parents[2] / "src"
AUTH = {"kind": "release_authorized", "decided_by": "owner", "scope": "test"}


def _tree(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def cap(tmp_path_factory):
    root = tmp_path_factory.mktemp("m6e")
    tok = tiny_tokenizer()
    pool = gf.fixture_pool(root / "pool")
    env, store, act, asg, rep = mf.captured_collection(root, pool, tok, max_new_tokens=12, n=4, block_rows=4)
    assert rep.accepted == 4 and not rep.storage_problems
    recs = [mf.storage_record_for(store, act, a) for a in asg]
    return SimpleNamespace(root=root, act=act, recs=recs)


def _backup(cap, name, role="backup", domain="disk-B"):
    return LocalActivationStore(cap.root / name, create=True, role=role, failure_domain=domain)


# ------------------------------------------------------------------------------------------------ streaming


def test_streaming_verification_is_block_bounded(cap):
    rec = cap.recs[0]
    v = verify_surviving_copy(cap.act, rec.capture_manifest_id, verified_by="test")
    idx = ActivationReader(cap.act, strict=True)._resolve(rec.capture_manifest_id)[1]
    assert v.blocks_verified == len(idx.blocks) and v.validity == "point_in_time"
    biggest = max(b.positions.count for b in idx.blocks)
    layer_rows = max(x.stored.count for x in rec.layers)
    assert biggest < layer_rows                                         # several blocks per layer
    per_row = rec.hidden_size * 4
    assert v.peak_payload_bytes <= biggest * per_row * 2 < layer_rows * per_row   # bounded by ONE block
    assert [x.layer for x in v.layers] == [x.layer for x in rec.layers]
    assert {x.layer: x.stored for x in v.layers} == {x.layer: x.stored for x in rec.layers}


def test_existing_copy_checks_never_materialize_layers(cap, monkeypatch):
    dst = _backup(cap, "bk_stream")
    rec = cap.recs[1]
    verified_copy(cap.act, dst, rec.capture_manifest_id, provenance=mf.PROV)

    def boom(*a, **k):
        raise AssertionError("read_layer materializes a whole layer")
    monkeypatch.setattr(ActivationReader, "read_layer", boom)
    again = verified_copy(cap.act, dst, rec.capture_manifest_id, provenance=mf.PROV)   # verify_existing_copy path
    assert again.logical_content_sha256 == rec.logical_content_sha256
    assert verify_copy(cap.act, dst, rec.capture_manifest_id)["logical_content_sha256"] == rec.logical_content_sha256
    assert backup_evidence(cap.act, dst, rec.capture_manifest_id, verified_by="t").kind == "verified_backup_copy"


def test_streaming_verification_detects_corruption_and_conflicts(cap, tmp_path):
    rec = cap.recs[2]
    dst = _backup(cap, "bk_corrupt")
    verified_copy(cap.act, dst, rec.capture_manifest_id, provenance=mf.PROV)
    with pytest.raises(CopyVerificationFailed, match="conflicts with the authoritative"):
        verify_surviving_copy(dst, rec.capture_manifest_id, verified_by="t", expected=cap.recs[0])
    ok = verify_surviving_copy(dst, rec.capture_manifest_id, verified_by="t", expected=rec, source_store=cap.act)
    assert ok.compared_with_source_record and not ok.same_physical_files_as_source
    idx = ActivationReader(dst, strict=True)._resolve(rec.capture_manifest_id)[1]
    shard = dst.shard_path(idx.blocks[-1].shard_id)
    saved = shard.read_bytes()
    try:
        b = bytearray(saved)
        loc = idx.blocks[-1].locator
        b[int(loc["offset"]) + 1] ^= 0xFF
        os.chmod(shard, 0o666)
        shard.write_bytes(bytes(b))
        with pytest.raises(CopyVerificationFailed):
            verify_surviving_copy(dst, rec.capture_manifest_id, verified_by="t")
    finally:
        os.chmod(shard, 0o666)
        shard.write_bytes(saved)
    verify_surviving_copy(dst, rec.capture_manifest_id, verified_by="t")


# ------------------------------------------------------------------------------------------------ subsets


def test_verified_subset_is_exact_and_never_a_backup(cap):
    rec = cap.recs[0]
    before = _tree(cap.act.root)
    sub = _backup(cap, "subset", role="retention_subset", domain="disk-C")
    P = rec.prompt_token_count
    scope = positions_scope([rec.layers[0].layer, rec.layers[-1].layer], PositionSet.of([P, P + 2, P + 3]))
    s = subset_copy(cap.act, sub, rec.capture_manifest_id, scope, provenance=mf.PROV, verified_by="t", block_rows=2)
    assert isinstance(s, ActivationSubsetRecord) and s.is_full_backup is False and s.source_rows_verified == 6
    srec = sub.read_record(rec.capture_manifest_id)[0]
    assert srec.representation.kind == "verified_subset" and srec.representation.source_record_id == \
        rec.storage_record_id
    r_src, r_sub = ActivationReader(cap.act, strict=True), ActivationReader(sub, strict=True)
    for sc in scope:
        a = r_src.read(rec.capture_manifest_id, sc.layer, sc.positions.iter_positions())
        b = r_sub.read(rec.capture_manifest_id, sc.layer, sc.positions.iter_positions())
        assert all((a.rows[p] == b.rows[p]).all() for p in sc.positions.iter_positions())
    assert _tree(cap.act.root) == before                               # the source is never modified
    with pytest.raises(CopyRefused, match="never backup evidence"):
        backup_evidence(cap.act, sub, rec.capture_manifest_id, verified_by="t")
    assert any("last recoverable" in p for p in check_release(rec, copies=[(sub, sub.role)], authorization=AUTH))
    # M6.1 (D-269): the subset evidence is published durably; repeating the same parent and scope is idempotent
    # recovery (returns the published record), any OTHER scope for the held trace is still refused
    assert subset_copy(cap.act, sub, rec.capture_manifest_id, scope, provenance=mf.PROV, verified_by="t") == s
    assert (sub.root / "subsets" / f"{s.subset_id}.json").exists()
    with pytest.raises(CopyRefused, match="already holds"):
        subset_copy(cap.act, sub, rec.capture_manifest_id, scope[:1], provenance=mf.PROV, verified_by="t")
    with pytest.raises(CopyRefused, match="not stored in the source"):
        subset_copy(cap.act, _backup(cap, "subset2", role="retention_subset"), rec.capture_manifest_id,
                    positions_scope([rec.layers[0].layer], PositionSet.of([10_000])), provenance=mf.PROV,
                    verified_by="t")
    with pytest.raises(CopyRefused, match="retention_subset"):
        subset_copy(cap.act, _backup(cap, "notsubset"), rec.capture_manifest_id, scope, provenance=mf.PROV,
                    verified_by="t")
    with pytest.raises(ValueError, match="copy, not a subset"):
        ActivationSubsetRecord.model_validate({**s.model_dump(mode="json"),
                                               "subset_logical_content_sha256": s.parent_logical_content_sha256})


# ------------------------------------------------------------------------------------------------ inventory


def test_orphan_inventory_is_read_only(cap):
    rec = cap.recs[3]

    def crash(**_):
        raise RuntimeError("injected: crash after index publication, before the record")
    dst = LocalActivationStore(cap.root / "orph", create=True, role="backup", failure_domain="disk-D",
                               faults=FaultPoints({"after_index_publish": crash}))
    with pytest.raises(RuntimeError, match="injected"):
        verified_copy(cap.act, dst, rec.capture_manifest_id, provenance=mf.PROV)
    before = _tree(dst.root)
    inv = inventory_store(dst)
    s = inv.summary()
    assert s["records"] == 0 and s["orphan_candidate_shards"]["shards"] >= 1 and s["unreferenced_indexes"] == 1
    assert s["modified"] is False and _tree(dst.root) == before
    full = inventory_store(cap.act).summary()
    assert full["records"] == 4 and full["orphan_candidate_shards"]["shards"] == 0


# ------------------------------------------------------------------------------------------------ obligations


def _elig_for(rec, anchors, layers):
    c = TaskCell(task="P2", positive=PositionSet.of(anchors[:1]), negative=PositionSet.of(anchors[1:]))
    return SimpleNamespace(cells=[c], required_layers=layers)


def test_obligations_are_independent_append_only_and_coordinate_exact(cap, tmp_path):
    led = ObligationLedger(tmp_path / "obl")
    rec = cap.recs[0]
    layers = [x.layer for x in rec.layers]
    p = obligations_for_pending(led, rec, reference="annreq_x")
    s = obligations_for_eligibility(led, rec, _elig_for(rec, [0, 3], layers[:2]), purpose="selected_population",
                                    reference="rpop_x")
    assert p.all_layers_and_positions and not s.all_layers_and_positions
    P = rec.prompt_token_count
    assert [sc.positions.positions() for sc in s.scope] == [[P, P + 3]] * 2
    d0 = led.state_digest()
    led.close(p.obligation_id, reason="annotation selected", evidence="annsel_y")
    assert [o.obligation_id for o in led.active_for(rec.capture_manifest_id)] == [s.obligation_id]
    assert led.state_digest() != d0
    with pytest.raises(Exception, match="already closed"):
        led.close(p.obligation_id, reason="again", evidence="x")
    with pytest.raises(Exception, match="no such open obligation"):
        led.close("robl_" + "0" * 24, reason="x", evidence="y")
    with pytest.raises(ValueError, match="close event"):
        RetentionObligationEvent.model_validate({**p.model_dump(mode="json"), "event": "close"})
    assert led.verify()["evidence_items"] == 3
    led.close_ledger()
    reopened = ObligationLedger(tmp_path / "obl")
    assert [o.obligation_id for o in reopened.active_for(rec.capture_manifest_id)] == [s.obligation_id]
    reopened.close_ledger()


@pytest.mark.parametrize("stage", ["after_intent", "after_evidence", "after_apply"])
def test_child_crash_during_obligation_event_reconciles(cap, tmp_path, stage):
    rec = cap.recs[1]
    led = ObligationLedger(tmp_path / "obl")
    first = obligations_for_pending(led, rec, reference="annreq_a")
    led.close_ledger()
    ev = RetentionObligationEvent.model_validate({
        **first.model_dump(mode="json"), "event": "close", "closure_reason": "selected", "closure_evidence": "annsel_z"})
    path = tmp_path / "ev.json"
    path.write_text(json.dumps(ev.to_dict()), encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "selfcorr.testing.m6_crash", "obligation", str(tmp_path / "obl"),
                        str(path), stage], env={**os.environ, "PYTHONPATH": str(SRC)}, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 17, r.stderr
    led2 = ObligationLedger(tmp_path / "obl")
    assert led2.verify()["evidence_items"] == (1 if stage == "after_intent" else 2)
    active = led2.active_for(rec.capture_manifest_id)
    assert (active == []) == (stage != "after_intent")                 # the close is applied iff its evidence exists
    led2.close_ledger()


def test_reservoir_obligations_cover_entries_only(cap, tmp_path):
    led = ObligationLedger(tmp_path / "obl")
    rec = cap.recs[2]
    # M6.3 (D-286): this M6 stand-in had no evidence of the sampled trace and trusted the trace -> record mapping;
    # the protection is now bound to the reservoir's own member evidence, the original record and a checkpoint
    from selfcorr.contracts.research import ReservoirMember
    from selfcorr.errors import ConfigError
    v = verify_surviving_copy(cap.act, rec.capture_manifest_id, verified_by="test")
    entries = [SimpleNamespace(trace_id=rec.trace_id, position=1), SimpleNamespace(trace_id=rec.trace_id, position=4)]
    with pytest.raises(ConfigError, match="records no evidence"):
        obligations_for_reservoir(led, {rec.trace_id: rec}, SimpleNamespace(
            entries=entries, reservoir_id="saeres_" + "1" * 24, layers=[rec.layers[0].layer]))
    member = ReservoirMember(trace_id=rec.trace_id, capture_manifest_id=rec.capture_manifest_id,
                             storage_record_id=rec.storage_record_id, verification_id=v.verification_id,
                             verification_method=v.method, prompt_token_count=rec.prompt_token_count)
    res = SimpleNamespace(entries=entries, members=[member], reservoir_id="saeres_" + "1" * 24,
                          layers=[rec.layers[0].layer])
    (o,) = obligations_for_reservoir(led, {rec.trace_id: rec}, res, verifications_by_trace={rec.trace_id: v})
    P = rec.prompt_token_count
    assert o.purpose == "sae_reservoir" and o.scope == [LayerScope(layer=rec.layers[0].layer,
                                                                   positions=PositionSet.of([P + 1, P + 4]))]
    led.close_ledger()


# ------------------------------------------------------------------------------------------------ planning


def test_plan_is_dry_run_with_shared_shard_and_last_copy_protection(cap, tmp_path):
    led = ObligationLedger(tmp_path / "obl")
    a, b, c, d = cap.recs
    layers = [x.layer for x in a.layers]
    obligations_for_pending(led, a, reference="annreq_a")                                   # keeps everything
    # M6.1 (D-269): release candidacy needs POSITIVE lifecycle evidence - the intake (pending-annotation)
    # protection was established and then closed with evidence; artifacts without it stay protected
    for r in (b, c, d):
        o = obligations_for_pending(led, r, reference=f"annreq_{r.capture_manifest_id[-4:]}")
        led.close(o.obligation_id, reason="annotation selected", evidence="annsel_" + "1" * 24)
    obligations_for_eligibility(led, b, _elig_for(b, [0, 2], layers), purpose="selected_population",
                                reference="rpop_b")                                         # keeps 2 positions
    bk = _backup(cap, "bk_plan")
    verified_copy(cap.act, bk, c.capture_manifest_id, provenance=mf.PROV)
    vc = verify_surviving_copy(bk, c.capture_manifest_id, verified_by="t", expected=c, source_store=cap.act,
                               policy_state_sha256=led.state_digest())
    before = _tree(cap.act.root)
    plan = plan_retention(cap.act, led, other_copies=[bk], verifications=[vc])
    assert _tree(cap.act.root) == before and plan.execution == "unavailable"
    by = {x.capture_manifest_id: x for x in plan.artifacts}
    pa, pb, pc, pd = (by[r.capture_manifest_id] for r in (a, b, c, d))
    assert pa.release_class == "none" and pa.retained_coordinates == pa.stored_coordinates
    assert pb.retained_coordinates == 2 * len(layers) and pb.required_new_copy is not None
    assert pb.release_class == "last_recoverable_copy_review_candidate"
    assert pb.required_new_copy_bytes_estimate == 2 * len(layers) * b.hidden_size * 4
    assert pc.release_class == "redundant_copy_candidate" and pc.verified_full_copies == [vc.verification_id]
    assert any("last recoverable" in p for p in pd.protections)
    shared = [s for s in plan.shards if len(s.traces) > 1]
    for s in shared:
        if set(s.traces) & {a.capture_manifest_id, b.capture_manifest_id}:
            assert s.classification != "fully_unobligated"                # a shared shard is never reclaimable
    assert plan.potential_reclaimable_bytes_estimate == sum(s.bytes for s in plan.shards
                                                            if s.classification == "fully_unobligated")
    bound = {**AUTH, **release_binding(plan, c.capture_manifest_id, "working_copy")}
    sim = simulate_release(plan, c.capture_manifest_id, requested_scope="working_copy", authorization=bound,
                           current_state_sha256=led.state_digest())
    assert sim.executed is False and sim.eligible_for_owner_review and sim.denial_reasons == []
    assert any("not evidence of genuine owner consent" in n for n in sim.details["notices"])
    assert any("execution unavailable" in n for n in sim.details["notices"])
    stale = simulate_release(plan, c.capture_manifest_id, requested_scope="working_copy", authorization=AUTH,
                             current_state_sha256=led.state_digest())
    assert any("(stale)" in r for r in stale.denial_reasons)
    # a NEW obligation after the authorization invalidates it (D-164 temporal semantics)
    obligations_for_pending(led, c, reference="annreq_late")
    later = simulate_release(plan, c.capture_manifest_id, requested_scope="working_copy", authorization=bound,
                             current_state_sha256=led.state_digest())
    assert not later.eligible_for_owner_review and any("re-plan" in r for r in later.denial_reasons) and \
        any("(stale)" in r for r in later.denial_reasons)
    sim2 = simulate_release(plan, b.capture_manifest_id, requested_scope="last_recoverable_copy",
                            authorization=None, current_state_sha256="0" * 64)
    assert not sim2.eligible_for_owner_review and any("re-plan" in r for r in sim2.denial_reasons)
    assert any("verified subset copy" in r for r in sim2.denial_reasons)
    assert any("no explicit owner release authorization" in r for r in sim2.denial_reasons)
    for scope in ("working_copy", "last_recoverable_copy"):
        with pytest.raises(ReleaseUnavailable):
            execute_release(plan, c.capture_manifest_id, scope, authorization=AUTH)
    assert _tree(cap.act.root) == before
    led.close_ledger()
