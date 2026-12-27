"""M5-P2 integrated offline collection with the supported grouped commitment (mode C, provisional offline settings) on
the random-weight tiny model (section 15 groups E and F).

Generation is never changed by the storage mode: tokens, acceptance and captured originals equal the per-block and the
storage-free references; storage failures stay isolated; nothing is regenerated; committed originals of interrupted
attempts are recoverable; per-block and grouped artifacts coexist and read identically; a changed commitment
configuration is never silently resumed. Faults are INJECTED where marked.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

import selfcorr.testing.generation_fixtures as gf
from selfcorr.activations.capture import CaptureConfig, validate_capture
from selfcorr.activations.store import CaptureStorage, CaptureStorageConfig, FaultPoints, LocalActivationStore
from selfcorr.activations.store.reader import ActivationReader
from selfcorr.activations.store.recovery import check_recovery_clean, recover_store
from selfcorr.config.registry import Registry
from selfcorr.contracts.common import RecordProvenance
from selfcorr.generation.assignments import build_assignments
from selfcorr.generation.engine import ENGINE, TransformersExecutor
from selfcorr.generation.models import build_tiny_model, tiny_tokenizer
from selfcorr.generation.natural import run_collection

PROV = RecordProvenance(**gf.PROV)
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 0, "max_new_tokens": 6}
# provisional offline mode C, scaled to the tiny model so that several groups, blocks and shards occur
MODE_C = CaptureStorageConfig.provisional_offline(block_target_bytes=1024, shard_max_bytes=16 << 10,
                                                  sync_group_blocks=4)


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    return gf.fixture_pool(tmp_path_factory.mktemp("m5p2pool"))


@pytest.fixture(scope="module")
def tok():
    return tiny_tokenizer()


def _setup(pool, tok, root, *, scfg=None, faults=None, batch_size=2, n=None, storage=True, act=None):
    config = CaptureConfig(policy=gf.capture_policy())
    proto = gf.test_protocol(pool, backend="hf_transformers", engine=ENGINE, sampling=SAMPLING, protocol_id="m5p2",
                             capture_policy_id=config.policy.policy_id)
    if storage and act is None:
        act = LocalActivationStore(root / "activations", create=True, faults=faults)
    model = build_tiny_model(Registry.load().model("tiny_llama_4l"), tok)
    ex = TransformersExecutor(model, tok, batch_size=batch_size, precision="fp32", model_id="tiny_llama_4l",
                              model_revision=None, tokenizer_revision=None, capture=config,
                              capture_storage=CaptureStorage(act, scfg or MODE_C) if storage else None)
    env = gf.tiny_environment(pool, proto, tokenizer=tok, executor=ex)
    store = gf.store_for(root / "collection", env)
    asg = build_assignments(pool, env.protocol, PROV)
    return env, store, act, asg[:n] if n else asg


def test_grouped_storage_never_changes_generation_or_original_activations(pool, tok, tmp_path):
    env, store, act, asg = _setup(pool, tok, tmp_path / "c")
    rep = run_collection(store, env, asg)
    a_env, a_store, a_act, a_asg = _setup(pool, tok, tmp_path / "a", scfg=CaptureStorageConfig(block_rows=4))
    a_rep = run_collection(a_store, a_env, a_asg)
    m_env, m_store, _, m_asg = _setup(pool, tok, tmp_path / "m", storage=False)
    m_rep = run_collection(m_store, m_env, m_asg)
    assert rep.accepted == a_rep.accepted == m_rep.accepted == len(asg) and not rep.storage_problems
    reader = ActivationReader(act, strict=True)
    for a, aa, ma in zip(asg, a_asg, m_asg):
        (att,), (a_att,), (m_att,) = store.history(a), a_store.history(aa), m_store.history(ma)
        toks = [s.read_trace(x.attempt_id)[0].generated_token_ids for s, x in
                ((store, att), (a_store, a_att), (m_store, m_att))]
        assert toks[0] == toks[1] == toks[2]                       # token (and hence RNG) parity
        comp, _ = store.read_completion(att.attempt_id)
        m, msha = store.read_capture_manifest(comp["capture_manifest_id"])
        out = rep.storage[att.attempt_id]
        assert out["storage_status"] == "complete" and att.acceptance.status == "accepted"
        validate_capture(rep.captures[att.attempt_id], m)
        rec = reader.record(m.capture_manifest_id)
        assert rec.capture_evidence.sha256 == msha
        ref = m_rep.captures[m_att.attempt_id]
        for x in rec.layers:
            assert x.stored == x.captured                         # exact logical coordinate coverage
            res = reader.read(m.capture_manifest_id, x.layer, x.stored.iter_positions(), manifest=m)
            assert all(torch.equal(res.rows[p], ref.vector(x.layer, p)) for p in res.positions)
            assert res.stack().dtype == ref.vector(x.layer, next(iter(res.positions))).dtype
        a_comp, _ = a_store.read_completion(a_att.attempt_id)
        a_rec = ActivationReader(a_act).record(a_comp["capture_manifest_id"])
        assert [x.content_sha256 for x in rec.layers] == [x.content_sha256 for x in a_rec.layers]
        assert rec.logical_content_sha256 == a_rec.logical_content_sha256   # identical logical corpus (A vs C)
    groups = [p for p in (act.root / "journal").rglob("group-*.json")]
    assert groups and not list((act.root / "journal").rglob("0*.json"))  # mode C wrote only group records
    assert check_recovery_clean(act) == [] and not recover_store(act).changed()


def test_isolated_group_failure_keeps_acceptance_and_is_never_regenerated(pool, tok, tmp_path):
    n = {"k": 0}

    def disk_full(**_):
        n["k"] += 1
        if n["k"] == 2:
            raise OSError(28, "No space left on device")
    env, store, act, asg = _setup(pool, tok, tmp_path / "s", faults=FaultPoints({"before_group_sync": disk_full}),
                                  n=4)
    rep = run_collection(store, env, asg)
    assert rep.accepted == len(asg) and not rep.deferred_capture and not rep.failed_awaiting_policy
    assert {o["storage_status"] for o in rep.storage.values()} & {"partial", "failed"}
    for a in asg:
        (att,) = store.history(a)
        comp, _ = store.read_completion(att.attempt_id)
        assert comp["capture_status"] == "complete" and att.acceptance.status == "accepted"
        rec = ActivationReader(act).record(comp["capture_manifest_id"])
        if rec.storage_status != "complete":                       # complete capture, incomplete storage
            assert rec.storage_failures and all(f.isolated_from_generation for f in rec.storage_failures)
    assert run_collection(store, env, asg).attempts_executed == 0  # no replacement generation for storage


def test_unclassified_group_failure_fails_closed_and_committed_originals_recover(pool, tok, tmp_path):
    def bug(**_):
        raise ValueError("unexpected storage bug after the group record")
    env, store, act, asg = _setup(pool, tok, tmp_path / "s", faults=FaultPoints({"after_group_commit": bug}), n=2)
    rep = run_collection(store, env, asg, max_new_attempts=2)
    assert rep.accepted == 0
    for a in asg:
        assert store.history(a)[-1].status == "failed_technical"
    committed = sum(len(act.journal(s)) for s in set(act.published_shards()) | set(act.staging_shards()))
    assert committed > 0                                            # the group WAS committed before the bug
    recover_store(act)
    assert check_recovery_clean(act) == []
    reader = ActivationReader(act)
    for o in rep.storage.values():
        rec = reader.record(o["capture_manifest_id"])
        assert rec.capture_evidence.capture_status == "interrupted"
        stored = sum(x.stored.count for x in rec.layers)
        if stored:                                                  # committed originals of the interrupted attempt
            x = next(x for x in rec.layers if x.stored.count)
            res = ActivationReader(act, strict=True).read(o["capture_manifest_id"], x.layer,
                                                          x.stored.iter_positions())
            assert len(res.available()) == x.stored.count


def test_mixed_per_block_and_group_artifacts_read_identically(pool, tok, tmp_path):
    """Historical per-block artifacts and new group-committed ones coexist in one store; readers do not need to know
    the synchronization mode."""
    env, store, act, asg = _setup(pool, tok, tmp_path / "a", scfg=CaptureStorageConfig(block_rows=4), n=2)
    run_collection(store, env, asg)
    env2, store2, _, asg2 = _setup(pool, tok, tmp_path / "c", act=act, n=2)
    run_collection(store2, env2, asg2)
    kinds = {p.name.startswith("group-") for p in (act.root / "journal").rglob("*.json")}
    assert kinds == {True, False}
    reader = ActivationReader(act, strict=True)
    for s, a in [(store, asg[0]), (store2, asg2[0])]:
        (att,) = s.history(a)
        comp, _ = s.read_completion(att.attempt_id)
        rec = reader.record(comp["capture_manifest_id"])
        assert rec.storage_status == "complete"
        for x in rec.layers:
            assert len(reader.read_layer(comp["capture_manifest_id"], x.layer).available()) == x.stored.count
    assert not recover_store(act).changed()


def test_changed_commitment_configuration_refuses_silent_resume(pool, tok, tmp_path):
    env, store, act, asg = _setup(pool, tok, tmp_path / "s", scfg=CaptureStorageConfig(block_rows=4), n=1)
    run_collection(store, env, asg)
    for scfg in (CaptureStorageConfig(block_rows=4, sync_mode="group_commit", sync_group_blocks=4),
                 CaptureStorageConfig(block_rows=4, block_target_bytes=1024)):
        model = build_tiny_model(Registry.load().model("tiny_llama_4l"), tok)
        ex = TransformersExecutor(model, tok, batch_size=2, precision="fp32", model_id="tiny_llama_4l",
                                  model_revision=None, tokenizer_revision=None,
                                  capture=CaptureConfig(policy=gf.capture_policy()),
                                  capture_storage=CaptureStorage(act, scfg))
        env2 = gf.tiny_environment(pool, env.protocol, tokenizer=tok, executor=ex)
        with pytest.raises(Exception, match="identity"):
            run_collection(store, env2, build_assignments(pool, env.protocol, PROV)[:2])
