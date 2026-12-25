"""TV-1-P2 through the real runner, storage, ledger and recovery on a random-weight model. OFFLINE / SYNTHETIC."""

from __future__ import annotations

import shutil

import pytest

from selfcorr.errors import SafetyGateError, SelfCorrError
from selfcorr.testing import tv_execution_world as W
from selfcorr.testing import tv_resource_scenarios as Q

A, PREFILL = "natural-tv1-ari-1", "prefill-tv1-ari-1"


@pytest.fixture(scope="module")
def base(needs_models, tmp_path_factory):
    return W.SyntheticCampaign(tmp_path_factory.mktemp("p2r"), dtype="float32")


def campaign(base, root, storage=None, **limits):
    w = base.fresh(root)
    if storage is not None:
        w.storage_config, w.supplement = storage, None     # the supplement is planned for blocks of four rows
    w.quote, w.resources = W.QUOTE, W.mini_resources(w, **limits)
    return w


def on_disk(w):
    """Independent of the production counters: everything that is no tensor, each file once."""
    seen, out = set(), 0
    for root in (w.root / "results", w.root / "store", w.root / "trust"):
        for p in root.rglob("*"):
            s = p.stat()
            if p.is_file() and p.suffix not in (".shard", ".safetensors") and s.st_ino not in seen:
                seen.add(s.st_ino)
                out += s.st_size
    return out


@pytest.mark.parametrize("name", list(Q.SCENARIOS))
def test_scenario(base, tmp_path, name):
    d = Q.run(base, tmp_path, name)
    assert d["as_expected"], (d["observed"], d["refusal"])
    assert d["conserved_after_a_restart"], (d["settled"], d["after_a_restart"])


@pytest.mark.parametrize("over", [{"block_rows": 1}, {"block_rows": 1, "writer": "async"}, {"block_rows": 1, "sync_mode": "group_commit", "sync_group_blocks": 1},
                                  {"block_rows": 64}], ids=lambda x: "-".join(map(str, x.values())))
def test_real_bytes_stay_inside_the_bound_when_every_row_is_its_own_block(base, tmp_path, over):
    from selfcorr.activations.store import CaptureStorageConfig

    w = campaign(base, tmp_path, CaptureStorageConfig(shard_max_bytes=16 << 10, **over))
    r = w.execution("main", w.cases("bounded_pretrained_validation"))
    for case in (A, PREFILL):
        before = on_disk(w)
        x = r.run_case(case)[0].content
        grown, s, b = on_disk(w) - before, x["accounting"]["storage"], x["accounting"]["metadata_bound"]
        assert x["sequences"][0]["successful"] and grown <= s["metadata_bytes"] <= b["bound_bytes"] - b["kept_for_the_end_bytes"] - b["kept_for_recovery_bytes"]
        assert s["total_bytes"] <= s["reserved_bytes"] and s["metadata_reserved_bytes"] == b["bound_bytes"] == sum(b["families"].values())
    charged = r.ledger.phase_use(w.resources.phase)
    r.close()
    assert charged[2] <= charged[0].storage_bytes
    assert on_disk(w) - r.ledger.administrative() <= r.ledger.phase_use(w.resources.phase)[2] + 4096      # the disposable owner directory


def test_every_family_of_the_store_stays_inside_its_own_bound(base, tmp_path):
    from selfcorr.activations.store import CaptureStorageConfig

    w = campaign(base, tmp_path, CaptureStorageConfig(shard_max_bytes=16 << 10, block_rows=1))
    r = w.execution("main", w.cases("bounded_pretrained_validation"))
    r.run_case(A)
    b = r.run_case(PREFILL)[0].content["accounting"]["metadata_bound"]["families"]
    areas = {"M2": "journal", "M4": "indexes", "M5": "records"}
    single = {k: max((p.stat().st_size for p in (w.root / "store" / a).rglob("*.json")), default=0) for k, a in areas.items()}
    assert 0 < single["M4"] <= b["M4"] and 0 < single["M5"] <= b["M5"]
    rows = b["M2"] // (4 * r.cases[PREFILL].stored_positions)
    assert 0 < single["M2"] <= rows                    # the largest journal entry against the bound of one
    r.close()


@pytest.mark.parametrize("writer", ["sync", "async"])
def test_a_store_record_without_room_is_not_written_and_the_failure_is(base, tmp_path, monkeypatch, writer):
    from selfcorr.activations.store import CaptureStorageConfig
    from selfcorr.validation.technical import runner as X

    w = campaign(base, tmp_path, CaptureStorageConfig(shard_max_bytes=16 << 10, block_rows=4, writer=writer))
    r = w.execution("main", w.cases("bounded_pretrained_validation"))
    real, seen = X.MetadataMeter, []

    def small(limit, what):
        m = real(6000 if what.startswith("the store") else limit, what)
        seen.append(m)
        return m

    monkeypatch.setattr(X, "MetadataMeter", small)
    with pytest.raises(X.OperationFailed, match="resource_ceiling"):
        r.run_case(A)
    meter = next(m for m in seen if m.refused)
    written = sum(p.stat().st_size for p in (w.root / "store" / "journal").rglob("*.json"))
    assert 0 < written <= meter.used <= 6000
    failed = [a for a in r.ledger.attempts if a.state == "failed"]
    assert len(failed) == 1 and failed[0].failure == "resource_ceiling" and w.store.room is None and r.ledger.room is None
    assert r.ledger.next_step(failed[0].unit) == "refused: needs an owner decision"
    kept = r.ledger.resources()["pools"]["primary"]["metadata"]["charged"]
    r.close()
    assert list((w.root / "results" / "incidents").glob("*.json")) and on_disk(w) - r.ledger.administrative() <= kept + 4096


def crashed(base, root, **over):
    """A campaign whose process ended while a shard was open, with bytes of a block that was never committed behind it. The
    store is copied at that moment: ending the process inside this one would still close the shard."""
    from selfcorr.activations.store import CaptureStorageConfig, LocalActivationStore

    w = campaign(base, root / "c", CaptureStorageConfig(shard_max_bytes=1 << 20, block_rows=1), **over)
    images, publish = [], w.store.publish_shard

    def observed(shard, entries):                      # every block is committed, the shard is still open
        images.append(root / f"image-{len(images)}")
        shutil.copytree(w.store.root, images[-1])
        return publish(shard, entries)

    w.store.publish_shard = observed
    w.killed(PREFILL, "generated", [A, PREFILL], first=[A])
    shutil.rmtree(w.store.root)
    shutil.copytree(images[-1], w.root / "store")
    w.store = LocalActivationStore(w.root / "store")
    (staged,) = [w.store.staging_path(x) for x in w.store.staging_shards()]
    with open(staged, "ab") as f:
        f.write(b"unfinished")
    return w


def test_a_repair_without_room_leaves_the_operation_open(base, tmp_path, monkeypatch):
    from selfcorr.validation.technical import runner as X

    w = crashed(base, tmp_path)
    r = w.execution("main", [A, PREFILL], take_over="test")
    monkeypatch.setattr(r.ledger, "unused_metadata", lambda roots: 0)
    with pytest.raises(X.ExecutionStopped, match="this recovery"):
        r.recover()
    assert len(r.ledger.open_operations()) == 1 and w.store.room is None
    monkeypatch.undo()
    assert len(r.recover()) == 1 and r.ledger.open_operations() == [] and r.recover() == {}
    r.close()


def test_an_interrupted_repair_and_the_next_one_stay_inside_what_was_kept(base, tmp_path, monkeypatch):
    """The first repair copies the open shard and ends before it publishes; the second copies the original and that part."""
    w = crashed(base, tmp_path)
    before, tensors = on_disk(w), sum(p.stat().st_size for p in w.store.root.rglob("*.shard"))
    r = w.execution("main", [A, PREFILL], take_over="first")
    start = on_disk(w)
    op = r.ledger.open_operations()[0]
    need = r._generation_need(r.assignments.natural(PREFILL, 0), "prompt_and_generated_processed", True, True)
    assert sum(op.metadata) == need.total

    def ended(shard, entries):
        shard.close()
        raise W.Killed

    monkeypatch.setattr(w.store, "publish_shard", ended)
    with pytest.raises(W.Killed):
        r.recover()
    monkeypatch.undo()
    r.ledger._session = None
    copy = max((w.store.staging_path(x) for x in w.store.staging_shards()), key=lambda p: p.stat().st_mtime)
    with open(copy, "ab") as f:
        f.write(b"unfinished")
    middle = on_disk(w)
    r = w.execution("main", [A, PREFILL], take_over="second")
    after_session = on_disk(w)
    assert "failed" in r.recover()[op.key]
    grown = middle - start + on_disk(w) - after_session
    rows = 4 * r.cases[PREFILL].stored_positions
    assert middle - start > rows * 500 and rows * 1500 < grown <= need.recovery + need.ending         # really three copies
    assert len(list((w.store.root / "quarantine").glob("*.reason.json"))) == 2 and before < start
    payload = sum(p.stat().st_size for p in w.store.root.rglob("*") if p.is_file() and p.suffix != ".json")
    assert payload - tensors <= sum(a.reserved.storage_bytes for a in op.attempts) - need.total
    assert on_disk(w) - r.ledger.administrative() <= r.ledger.phase_use(w.resources.phase)[2] + 4096
    r.close()


# -- before a model is loaded --------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("field, least", [("host", 48 << 20), ("device", 2 << 20), ("storage", W.GIB)])
def test_the_model_is_not_loaded_without_free_memory(base, tmp_path, monkeypatch, field, least):
    w = campaign(base, tmp_path)
    monkeypatch.setattr(W.TechnicalRunner, "_load", lambda *a, **k: pytest.fail("a model was loaded"))
    for value in (least - 1, None):
        setattr(w.provider, field, value)
        with pytest.raises(SelfCorrError, match="no model is loaded"):
            w.execution(f"main-{value is None}".lower(), Q.SCOPE)
    accounts = [p for p in w.root.rglob("*.json") if '"overhead"' in p.read_text(encoding="utf-8")]
    assert accounts == []                              # and no time was reserved


def test_memory_that_goes_away_after_the_reservation_also_stops_the_loading(base, tmp_path, monkeypatch):
    w = campaign(base, tmp_path)
    monkeypatch.setattr(W.TechnicalRunner, "_load", lambda *a, **k: pytest.fail("a model was loaded"))
    real = W.CampaignLedger.reserve_overhead

    def then_less(self, *a, **k):
        out = real(self, *a, **k)
        w.provider.device = 1
        return out

    monkeypatch.setattr(W.CampaignLedger, "reserve_overhead", then_less)
    with pytest.raises(SelfCorrError, match="device memory: 1 bytes free before loading"):
        w.execution("main", Q.SCOPE)


# -- another profile, plan or scope after the signature ---------------------------------------------------------------------------------------------------


def test_a_cheaper_profile_after_the_signature_is_refused(base, tmp_path):
    w = campaign(base, tmp_path)
    document, authority = w.signed("main", Q.SCOPE)
    observed, ledger = w.observe(authority, "sdpa"), w.ledger(authority)

    def runner(**over):
        kw = dict(authority=authority, document=document, observed=observed, manifest=w.manifest, plan=w.plan, work=w.work, ledger=ledger,
                  model_dir=w.model_dir, architecture=w.architecture, tokenizer=w.tokenizer.tokenizer, assignments=w.assignments(document),
                  limits=w.limits, storage_config=w.storage_config, store=w.store, results=w.root / "results", monitor=w.provider)
        return W.TechnicalRunner(**{**kw, **over})

    with pytest.raises(SafetyGateError, match="another resource allocation"):
        runner(limits=w.limits.model_copy(update={"base_seconds": 1}))
    ledger.close()
    cheap = w.limits.model_copy(update={"base_seconds": 1})
    honest, w.limits = w.limits, cheap                 # signed together with other limits than those of the policy
    try:
        w.resources = w.resources.model_copy(update={"profile": w.resources.profile.model_copy(update={"limits": honest})})
        with pytest.raises(SafetyGateError, match="other operation limits than the approved profile"):
            w.execution("other", Q.SCOPE)
    finally:
        w.limits = honest


def test_the_policy_of_the_smoke_permits_no_later_phase(base, tmp_path):
    w = campaign(base, tmp_path)
    with pytest.raises(SafetyGateError, match="solo-pad-cal-64: not a case of TV-1"):
        w.execution("later", ["solo-pad-cal-64"], origin="controlled_incremental_feed")
