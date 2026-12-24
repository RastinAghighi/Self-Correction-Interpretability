"""M5 integrated offline collection with transactional activation storage on the random-weight tiny model.

Storage is a separate, later stage: generation acceptance (D-208) never depends on it, the completion and acceptance
records are never rewritten, and the trace-level storage record is bound to the published capture manifest digest.
Faults are INJECTED where marked. Nothing here establishes pretrained-model behaviour, GPU transfer, production
throughput or scientific eligibility.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

import selfcorr.testing.generation_fixtures as gf
from selfcorr.activations.capture import CaptureConfig, validate_capture
from selfcorr.activations.store import CaptureStorage, CaptureStorageConfig, FaultPoints, LocalActivationStore
from selfcorr.activations.store.reader import ActivationReader
from selfcorr.config.registry import Registry
from selfcorr.contracts.common import RecordProvenance
from selfcorr.generation.assignments import build_assignments
from selfcorr.generation.engine import ENGINE, TransformersExecutor
from selfcorr.generation.models import build_tiny_model, tiny_tokenizer
from selfcorr.generation.natural import run_collection, verify_store

PROV = RecordProvenance(**gf.PROV)
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 0, "max_new_tokens": 6}


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    return gf.fixture_pool(tmp_path_factory.mktemp("m5pool"))


@pytest.fixture(scope="module")
def tok():
    return tiny_tokenizer()


def _setup(pool, tok, root, *, scfg=None, config=None, faults=None, batch_size=2, n=None, storage=True,
           protocol_id="m5"):
    config = config or CaptureConfig(policy=gf.capture_policy())
    proto = gf.test_protocol(pool, backend="hf_transformers", engine=ENGINE, sampling=SAMPLING,
                             protocol_id=protocol_id, capture_policy_id=config.policy.policy_id)
    act = LocalActivationStore(root / "activations", create=True, faults=faults) if storage else None
    model = build_tiny_model(Registry.load().model("tiny_llama_4l"), tok)
    ex = TransformersExecutor(model, tok, batch_size=batch_size, precision="fp32", model_id="tiny_llama_4l",
                              model_revision=None, tokenizer_revision=None, capture=config,
                              capture_storage=CaptureStorage(act, scfg or CaptureStorageConfig(block_rows=4))
                              if storage else None)
    env = gf.tiny_environment(pool, proto, tokenizer=tok, executor=ex)
    store = gf.store_for(root / "collection", env)
    asg = build_assignments(pool, env.protocol, PROV)
    return env, store, act, asg[:n] if n else asg


def test_collection_publishes_bound_storage_records_without_changing_generation(pool, tok, tmp_path):
    env, store, act, asg = _setup(pool, tok, tmp_path / "s")
    rep = run_collection(store, env, asg)
    ref_env, ref_store, _, ref_asg = _setup(pool, tok, tmp_path / "m", storage=False)
    ref = run_collection(ref_store, ref_env, ref_asg)
    assert rep.accepted == ref.accepted == len(asg) and not rep.storage_problems
    ident, ref_ident = store.identity(), ref_store.identity()
    assert "capture_storage_config_sha256" in ident and "capture_storage_config_sha256" not in ref_ident
    per_store = ("capture_storage", "storage_authority_id", "protocol_digest")     # bound to each collection store
    assert {k: v for k, v in ident.items() if not k.startswith(per_store)} ==         {k: v for k, v in ref_ident.items() if not k.startswith(per_store)}
    reader = ActivationReader(act, strict=True)
    for a, ra in zip(asg, ref_asg):
        (att,) = store.history(a)
        (ref_att,) = ref_store.history(ra)
        trace, _ = store.read_trace(att.attempt_id)
        ref_trace, _ = ref_store.read_trace(ref_att.attempt_id)
        assert trace.generated_token_ids == ref_trace.generated_token_ids      # storage never alters generation
        comp, _ = store.read_completion(att.attempt_id)
        m, msha = store.read_capture_manifest(comp["capture_manifest_id"])
        assert m.details["storage"] == "local_activation_store"
        out = rep.storage[att.attempt_id]
        assert out["storage_status"] == "complete" and out["capture_manifest_id"] == m.capture_manifest_id
        rec = reader.record(m.capture_manifest_id)
        assert rec.capture_evidence.sha256 == msha == comp["capture_manifest_sha256"]
        assert att.acceptance.status == "accepted"
        validate_capture(rep.captures[att.attempt_id], m)
        ref_cap = ref.captures[ref_att.attempt_id]
        for x in rec.layers:
            res = reader.read(m.capture_manifest_id, x.layer, x.stored.iter_positions(), manifest=m)
            assert all(torch.equal(res.rows[p], ref_cap.vector(x.layer, p)) for p in res.positions)
    v = verify_store(store, pool, render=env.render)
    assert {x["capture_status"] for x in v["accepted_captures"].values()} == {"complete"}
    metrics = {m.metric for m in store.measurements()}
    assert {"storage_write_throughput", "activation_transfer_overhead", "storage_consumption"} <= metrics
    assert not [p for p in store.root.rglob("*") if p.suffix in (".shard", ".pt", ".safetensors", ".npy")]


def test_storage_failure_never_blocks_acceptance_or_rewrites_records(pool, tok, tmp_path):
    n = {"k": 0}

    def disk_full(**_):
        n["k"] += 1
        if n["k"] == 3:
            raise OSError(28, "No space left on device")

    env, store, act, asg = _setup(pool, tok, tmp_path / "s", faults=FaultPoints({"before_block_write": disk_full}),
                                  n=4)
    rep = run_collection(store, env, asg)
    assert rep.accepted == len(asg) and not rep.deferred_capture and not rep.failed_awaiting_policy
    statuses = {o["storage_status"] for o in rep.storage.values()}
    assert statuses & {"partial", "failed"}
    for a in asg:
        (att,) = store.history(a)
        comp, _ = store.read_completion(att.attempt_id)
        assert comp["capture_status"] == "complete" and att.acceptance.status == "accepted"
        rec = ActivationReader(act).record(comp["capture_manifest_id"])
        if rec.storage_status != "complete":
            assert rec.storage_failures and all(f.isolated_from_generation for f in rec.storage_failures)
    assert run_collection(store, env, asg).attempts_executed == 0          # nothing regenerated for storage


def test_unclassified_storage_failure_fails_the_attempt_closed(pool, tok, tmp_path):
    def bug(**_):
        raise ValueError("unexpected storage bug")

    env, store, act, asg = _setup(pool, tok, tmp_path / "s", faults=FaultPoints({"after_block_fsync": bug}), n=2)
    rep = run_collection(store, env, asg, max_new_attempts=2)
    assert rep.accepted == 0
    for a in asg:
        last = store.history(a)[-1]
        assert last.status == "failed_technical"
        assert last.execution.extra.get("failure_origin") in ("observer_after_forward", "observer_close", "execution")
    kinds = {o["evidence"] for o in rep.storage.values()}
    assert kinds == {"interrupted_attempt_evidence"} and not rep.storage_problems
    for o in rep.storage.values():
        assert ActivationReader(act).record(o["capture_manifest_id"]).capture_evidence.capture_status == "interrupted"


def test_changed_storage_configuration_refuses_silent_resume(pool, tok, tmp_path):
    env, store, act, asg = _setup(pool, tok, tmp_path / "s", n=1)
    run_collection(store, env, asg)
    cfg = CaptureConfig(policy=gf.capture_policy())
    model = build_tiny_model(Registry.load().model("tiny_llama_4l"), tok)
    ex = TransformersExecutor(model, tok, batch_size=2, precision="fp32", model_id="tiny_llama_4l",
                              model_revision=None, tokenizer_revision=None, capture=cfg,
                              capture_storage=CaptureStorage(act, CaptureStorageConfig(block_rows=9)))
    env2 = gf.tiny_environment(pool, env.protocol, tokenizer=tok, executor=ex)
    with pytest.raises(Exception, match="identity"):
        run_collection(store, env2, build_assignments(pool, env.protocol, PROV)[:2])
