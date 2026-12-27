"""M4.1 independent-review corrections at the collection level: C1 (no false acceptance after an unexplained
decoder-invocation anomaly, no regeneration), C4.3 (internally inconsistent capture evidence with valid digests is
rejected by the unified validator at completion, recovery/resume and audit), C5 (interrupted-attempt evidence is
detailed and durable) and C6 (effective sink limits bound to the execution identity).

INJECTED faults are marked; generation is actual random-weight tiny CPU execution.
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

import selfcorr.activations.capture as capmod
import selfcorr.testing.generation_fixtures as gf
from selfcorr.activations.capture import CaptureConfig
from selfcorr.activations.missingness import capture_missingness_evidence, summarize
from selfcorr.contracts.capture import CaptureManifest
from selfcorr.contracts.collection import generation_attempt_id
from selfcorr.contracts.common import RecordProvenance
from selfcorr.generation.assignments import build_assignments
from selfcorr.generation.engine import ENGINE
from selfcorr.generation.models import tiny_tokenizer
from selfcorr.generation.natural import (AcceptanceError, check_generation_acceptance, run_collection, verify_store)

PROV = RecordProvenance(**gf.PROV)
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 0, "max_new_tokens": 6}


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    return gf.fixture_pool(tmp_path_factory.mktemp("m41pool"))


@pytest.fixture(scope="module")
def tok():
    return tiny_tokenizer()


def _setup(pool, tok, root, *, config=None, batch_size=2, n=None, protocol_id="m41"):
    config = config or CaptureConfig(policy=gf.capture_policy())
    proto = gf.test_protocol(pool, backend="hf_transformers", engine=ENGINE, sampling=SAMPLING,
                             protocol_id=protocol_id, capture_policy_id=config.policy_id)
    env = gf.tiny_environment(pool, proto, tokenizer=tok, batch_size=batch_size, capture=config)
    store = gf.store_for(root, env)
    asg = build_assignments(pool, env.protocol, PROV)
    return env, store, asg[:n] if n else asg


# == C1 ================================================================================================================


def test_c1_decoder_execution_anomaly_never_yields_an_accepted_generation(pool, tok, tmp_path):
    env, store, asg = _setup(pool, tok, tmp_path / "a", n=4)
    model = env.executor.model
    real = model.model.layers
    calls = {"n": 0}

    def pre(module, args, kwargs):                               # INJECTED: the 2nd batch's 3rd model call skips
        calls["n"] += 1                                          # decoder block 3 (model.forward still returns)
        if calls["n"] == 11:
            module.model.layers = torch.nn.ModuleList(list(real)[:3])

    def post(module, args, kwargs, output):
        module.model.layers = real
    hs = [model.register_forward_pre_hook(pre, with_kwargs=True), model.register_forward_hook(post, with_kwargs=True)]
    try:
        rep = run_collection(store, env, asg)
    finally:
        for h in hs:
            h.remove()
        model.model.layers = real
    failed = [a for a in asg if store.history(a)[0].status == "failed_technical"]
    assert len(failed) == 2 and rep.accepted == 2              # the first batch (6 calls + 4) was unaffected
    assert sorted(rep.failed_awaiting_policy) == sorted(a.assignment_id for a in failed)
    for a in failed:
        (att,) = store.history(a)
        e = att.execution.extra
        assert att.failure.reason_code == "capture_failure" and e["failure_origin"] == "observer_after_forward"
        assert att.acceptance.status != "accepted" and not store.trace_path(att.attempt_id).exists()
        (f,) = e["capture_evidence"]["failures"]
        assert (f["classification"], f["reason"]) == ("unclassified", "decoder_invocation_anomaly")
        assert e["capture_evidence"]["captured_coordinates"] > 0           # earlier valid captures preserved
        with pytest.raises(AcceptanceError):
            check_generation_acceptance(store, a, att.attempt_id, pool=pool, render=env.render)
    again = run_collection(store, env, asg)                    # no automatic capture-related regeneration
    assert again.attempts_executed == 0 and all(len(store.history(a)) == 1 for a in asg)


# == C4.3 ==============================================================================================================


def _inconsistent(kind):
    """Builds the real manifest, then makes it internally inconsistent while keeping it contract-valid; the runtime
    validate_capture is bypassed so that the unified ACCEPTANCE validator is what must reject it (INJECTED)."""
    real_build = capmod.build_capture_manifest

    def build(cap, **kw):
        m = real_build(cap, **kw)
        d = json.loads(m.to_json())
        f0 = d["observation_failures"][0] if d["observation_failures"] else None
        if kind == "captured_after_disable" and f0 is not None:
            # move the LAST missing position of the first affected layer to "captured" in coverage and in the
            # failure's own scope: each record stays self-consistent, but a coordinate of a later forward is now
            # captured after the capture had been disabled
            from selfcorr.contracts.positions import PositionSet
            lay = next(x for x in d["layers"] if x["failures"])
            cf = lay["failures"][0]
            gone = PositionSet.model_validate(cf["positions"])
            p = gone.positions()[-1]
            rest = gone.difference(PositionSet.span(p, p + 1))
            lay["captured"] = PositionSet.model_validate(lay["captured"]).union(PositionSet.span(p, p + 1)).model_dump(
                mode="json")
            scope = next(x for x in f0["missing"] if x["layer"] == lay["layer"])
            if rest.is_empty:
                lay["failures"].pop(0)
                f0["missing"].remove(scope)
            else:
                cf["positions"] = scope["positions"] = rest.model_dump(mode="json")
            f0["layers"] = [x["layer"] for x in f0["missing"]]
            union = PositionSet.empty()
            for x in f0["missing"]:
                union = union.union(PositionSet.model_validate(x["positions"]))
            f0["positions"] = union.model_dump(mode="json")
            total = len(d["layers"]) * PositionSet.model_validate(d["expected_positions"]).count
            got = sum(PositionSet.model_validate(x["captured"]).count for x in d["layers"])
            d["capture_status"] = "complete" if got == total else "incomplete"
        elif kind == "foreign_session" and f0 is not None:
            for f in d["observation_failures"]:
                f["forward_id"] = "xsess_" + "0" * 24 + "#" + str(f["forward_index"])
        elif kind == "sink_bounds":
            d["details"]["sink_bounds"] = {"max_vectors": 10 ** 9, "max_bytes": 10 ** 12}
        elif kind == "unclassified_as_isolated" and f0 is not None:
            # relabel consistently (records AND coverage reasons) so the contract accepts the manifest; the
            # completion still declares isolated_failure - only the acceptance validator can catch this
            for f in d["observation_failures"]:
                f.update(classification="unclassified", stage="after_forward", component_disabled="none",
                         reason="decoder_invocation_anomaly")
            for lay in d["layers"]:
                for cf in lay["failures"]:
                    cf["reason"] = "decoder_invocation_anomaly"
        return CaptureManifest.model_validate(d)
    return build


@pytest.mark.parametrize("kind,why", [
    ("captured_after_disable", "captured after failure 0 disabled the capture"),
    ("foreign_session", "names a forward of another session"),
    ("sink_bounds", "capture sink limits"),
    ("unclassified_as_isolated", "shared isolation rules"),
])
def test_c4_internally_inconsistent_evidence_is_rejected_everywhere(kind, why, pool, tok, tmp_path, monkeypatch):
    env, store, asg = _setup(pool, tok, tmp_path / "a", n=2,
                             config=CaptureConfig(policy=gf.capture_policy(), max_vectors=30))
    monkeypatch.setattr(capmod, "build_capture_manifest", _inconsistent(kind))
    monkeypatch.setattr(capmod, "validate_capture", lambda *a, **k: None)
    rep = run_collection(store, env, asg)
    bad = [u for u in rep.unresolved if "does not validate" in u]
    assert bad and rep.accepted == len(asg) - len(bad) and all(why in u for u in bad)
    for u in bad:
        att_id = u.split(": ")[1]
        a = next(x for x in asg if generation_attempt_id(x.assignment_id, 1) == att_id)
        comp, _ = store.read_completion(att_id)
        assert comp["observation"] == "isolated_failure"         # self-declared, but not established
        with pytest.raises(AcceptanceError):                     # audit: same validator
            check_generation_acceptance(store, a, att_id, pool=pool, render=env.render)
        assert store.read_marker(a.protocol_id, a.canonical_question_id) is None
    monkeypatch.undo()
    again = run_collection(store, env, asg)                    # recovery/resume: same validator, still unresolved
    assert again.attempts_executed == 0 and sum("does not validate" in u for u in again.unresolved) == len(bad)
    assert all(len(store.history(a)) == 1 for a in asg)
    v = verify_store(store, pool, render=env.render)
    assert v["accepted"] == len(asg) - len(bad)


# == C5 ================================================================================================================


def test_c5_interrupted_attempts_with_equal_counts_remain_distinguishable(pool, tok, tmp_path):
    env, store, asg = _setup(pool, tok, tmp_path / "a", n=2, batch_size=1)
    att = [generation_attempt_id(a.assignment_id, 1) for a in asg]
    fail_at = {att[0]: 6, att[1]: 7}                             # forward 2: layer 1 vs layer 2
    sink = env.executor.capture_sink
    orig, seen = sink.stage, {}

    def stage(fid, coord, src, nbytes):                          # INJECTED unclassified failure inside the hook
        seen[coord.attempt_id] = seen.get(coord.attempt_id, 0) + 1
        if seen[coord.attempt_id] == fail_at[coord.attempt_id]:
            raise RuntimeError("injected device error")
        return orig(fid, coord, src, nbytes)
    sink.stage = stage
    run_collection(store, env, asg)
    sink.release()                                               # in-process capture objects no longer exist
    rows = {r["attempt_id"]: r for r in capture_missingness_evidence(store)}
    r0, r1 = rows[att[0]], rows[att[1]]
    assert r0["capture_evidence"]["captured_coordinates"] == r1["capture_evidence"]["captured_coordinates"] == 4
    for r in (r0, r1):
        P = r["capture_evidence"]["prompt_tokens"]
        assert {L: ps.positions() for L, ps in r["captured_by_layer"].items()} == {L: [P] for L in range(4)}
        assert r["processed_positions"].positions() == list(range(P + 1))
        assert r["unresolved_positions"].positions() == [P + 1]
        assert {L: [x["positions"].positions() for x in v] for L, v in r["missing_by_layer"].items()} == \
            {L: [[P + 1]] for L in range(4)}
    assert {L: x[0]["positions"].positions() for L, x in r0["quarantined_by_layer"].items()} == \
        {0: [r0["capture_evidence"]["prompt_tokens"] + 1]}
    assert sorted(r1["quarantined_by_layer"]) == [0, 1]
    assert r0["captured_by_layer"] != r1["captured_by_layer"] or r0["quarantined_by_layer"] != \
        r1["quarantined_by_layer"]
    s = summarize(list(rows.values()))
    assert s["attempts"] == 2 and s["capture_failure_attempts"] == 2


def test_c5_completed_generations_expose_the_same_detail_from_the_manifest(pool, tok, tmp_path):
    env, store, asg = _setup(pool, tok, tmp_path / "a", n=2, config=CaptureConfig(policy=gf.capture_policy(),
                                                                                   max_vectors=30))
    run_collection(store, env, asg)
    env.executor.capture_sink.release()
    for r in capture_missingness_evidence(store):
        assert set(r["captured_by_layer"]) == {0, 1, 2, 3} and r["unresolved_positions"].is_empty
        for L, entries in r["missing_by_layer"].items():
            assert all(x["failure_index"] is not None and x["classification"] == "isolated_capture_only"
                       for x in entries)


# == C6 ================================================================================================================


@pytest.mark.parametrize("change", [{"max_vectors": 123_456}, {"max_bytes": 7 * 1024 * 1024}])
def test_c6_effective_sink_limits_are_part_of_the_execution_identity(change, pool, tok, tmp_path):
    env, store, asg = _setup(pool, tok, tmp_path / "a", n=1)
    run_collection(store, env, asg)
    ident = store.identity()
    sink = env.executor.capture_sink
    assert (ident["capture_sink_max_vectors"], ident["capture_sink_max_bytes"]) == (sink.max_vectors, sink.max_bytes)
    cfg = CaptureConfig(policy=gf.capture_policy(), **change)
    env2 = gf.tiny_environment(pool, env.protocol, tokenizer=tok, batch_size=2, capture=cfg)
    assert env2.identity()["capture_plan_sha256"] == ident["capture_plan_sha256"]   # plan stays policy-specific
    forwards = []
    h = env2.executor.model.register_forward_pre_hook(lambda *a: forwards.append(1))
    try:
        with pytest.raises(Exception, match="identity"):     # silent resume with other capacity is refused
            run_collection(store, env2, build_assignments(pool, env.protocol, PROV)[:2])
    finally:
        h.remove()
    assert forwards == [] and len(store.history(asg[0])) == 1


def test_c6_capture_disabled_identity_is_unchanged(pool, tok, tmp_path):
    proto = gf.test_protocol(pool, backend="hf_transformers", engine=ENGINE, sampling=SAMPLING, protocol_id="m3id")
    env = gf.tiny_environment(pool, proto, tokenizer=tok)
    assert not any(k.startswith("capture") for k in env.identity())


def test_m41_unbuildable_manifest_defers_the_completed_generation_instead_of_crashing(pool, tok, tmp_path,
                                                                                      monkeypatch):
    """Latent M4 defect found while testing C4: when no consistent manifest could be built for a completed
    generation, the v2 completion record (plan bound, no manifest) was rejected by the record-shape check and the
    collection crashed. It is now recorded as an unclassified observation failure: preserved, deferred, not
    accepted, not regenerated."""
    env, store, asg = _setup(pool, tok, tmp_path / "a", n=2)

    def broken(cap, **kw):                                       # INJECTED: manifest construction fails
        raise capmod.CaptureIntegrityError(["injected inconsistency"])
    monkeypatch.setattr(capmod, "build_capture_manifest", broken)
    rep = run_collection(store, env, asg)
    assert rep.accepted == 0 and len(rep.deferred_capture) == 2
    for a in asg:
        (att,) = store.history(a)
        comp, _ = store.read_completion(att.attempt_id)
        assert comp["observation"] == "failed" and comp["capture_manifest_id"] is None
        assert comp["capture_plan_sha256"] == env.executor.capture_plan_sha256
        assert store.trace_path(att.attempt_id).exists() and att.acceptance.status == "not_decided"
    monkeypatch.undo()
    assert run_collection(store, env, asg).attempts_executed == 0
