"""M7.2 integrated end-to-end (offline, groups A-D through public interfaces).

Real chain on a random-weight tiny CPU model (M4 capture, M5 storage and streaming verification, real source-linked
retained subsets, M6 annotation, eligibility, populations, complete-trace core and token reservoir): the matched
layer world of the M7 integrated tests (eligibility on layer 0; trace 3 retains a subset WITHOUT layer 2, trace 1 a
subset with layer 3 only at generated positions 0..4). Forged evidence is built explicitly and internally consistent
(recomputed content ids) where a check is about authority rather than integrity; this is stated at each use.
Nothing here is scientific evidence; production remains NO-GO.
"""

from __future__ import annotations

import dataclasses
import hashlib
import weakref
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from pydantic import ValidationError

from selfcorr.activations.store.reader import ActivationReader
from selfcorr.activations.store.retention_plan import ObligationLedger
from selfcorr.contracts.compute import ComputeMeasurement, HardwareConfig
from selfcorr.contracts.cost_entry import CostEntry
from selfcorr.contracts.positions import PositionSet
from selfcorr.contracts.retention_obligations import CopyVerificationRecord, copy_verification_id
from selfcorr.downstream import instrumentation as I
from selfcorr.downstream import normalization as N
from selfcorr.downstream import ordering as Ord
from selfcorr.downstream import streaming as S
from selfcorr.downstream import temporal as TP
from selfcorr.downstream import weighting as W
from selfcorr.downstream.observations import (ObservationRefused, common_layer_coverage, dataset_view,
                                              view_observations)
from selfcorr.downstream.retrieval import ActivationRetriever, request_for
from selfcorr.generation.models import tiny_tokenizer
from selfcorr.research.eligibility import SYNTHETIC_FIXTURE_METHOD
from selfcorr.research.reservoir import build_complete_trace_core, build_reservoir, frame_item
from selfcorr.storage.ids import artifact_id
from selfcorr.testing import m6_fixtures as mf
from selfcorr.testing import m7_fixtures as m7

PROV = m7.PROV
SAFE = N.SafeguardPolicy(absolute_floor=1e-6, relative_floor=1e-9)
SUBSETS = {3: {0: None, 1: None, 3: None}, 1: {0: None, 1: None, 2: None, 3: list(range(5))}}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return m7.real_world(tmp_path_factory.mktemp("m72"), tiny_tokenizer(), required_layers=[0], subsets=SUBSETS)


@pytest.fixture(scope="module")
def train(world):
    return m7.observations_for(world, world.pop("trace_balanced_training", "training"))


def _view(obs, rep, *, comparison=None, normalization=None):
    return dataset_view(obs, rep, weighting=W.TRACE_BALANCED, ordering=Ord.SEQUENTIAL, provenance=PROV,
                        comparison=comparison, normalization=normalization)


def _weights(v, obs, cmp_=None):
    return W.weights_for(view_observations(v, obs, cmp_), v.weighting, membership_sha256=v.membership_sha256)


def _stream(world, v, obs, rep, cmp_=None, *, weights=None, normalization=None, batch_size=4, **kw):
    return S.stream_view(v, obs, ActivationRetriever(m7.bindings(world), rep, **kw), batch_size=batch_size,
                         comparison=cmp_, weights=weights, normalization=normalization)


def _fit(world, v, obs, rep, cmp_=None, kind="standardize"):
    st = _stream(world, v, obs, rep, cmp_, weights=_weights(v, obs, cmp_))
    return N.fit_normalization(st, view=v, obs_set=obs, kind=kind, provenance=PROV, safeguard=SAFE,
                               comparison=cmp_)


# ============================================================================ A: matched statistical fitting (R1)
def test_a_matched_comparison_normalization(world, train):
    cmp_ = common_layer_coverage(train, world.vers, [2, 3], provenance=PROV)
    excluded = {x.observation_id for x in cmp_.excluded}
    assert excluded and cmp_.common_ids and len(cmp_.common_ids) + len(excluded) == len(train.observations)
    matched = [o for o in train.observations if o.observation_id in set(cmp_.common_ids)]
    arts = {}
    for L in (2, 3):                                   # independent single-layer views, identical matched membership
        rep = m7.representation(world, [L])
        v = _view(train, rep, comparison=cmp_)
        assert v.membership_sha256 == cmp_.common_membership_sha256 and v.count == len(matched)
        w = _weights(v, train, cmp_)
        n = {}
        for o in matched:
            n[o.trace_id] = n.get(o.trace_id, 0) + 1
        assert w.n_by_trace == dict(sorted(n.items()))                      # recomputed AFTER the intersection
        assert all(w.weight(o.observation_id) == pytest.approx(1.0 / n[o.trace_id]) for o in matched)
        art = _fit(world, v, train, rep, cmp_)
        arts[L] = art
        # independent weighted reference over exactly the matched observations (direct strict fetch)
        x = ActivationRetriever(m7.bindings(world), rep).fetch([request_for(o) for o in matched]).x
        x = x.to(torch.float64).reshape(len(matched), -1)
        ww = torch.tensor([1.0 / n[o.trace_id] for o in matched], dtype=torch.float64)
        mu = (ww[:, None] * x).sum(0) / ww.sum()
        var = (ww[:, None] * (x - mu) ** 2).sum(0) / ww.sum()
        assert art.count == len(matched) and art.sum_weights == pytest.approx(float(ww.sum()))
        assert torch.allclose(torch.tensor(art.mean, dtype=torch.float64), mu, atol=1e-9)
        assert torch.allclose(torch.tensor(art.variance, dtype=torch.float64), var, atol=1e-9)
        if L == 2:   # trace 1's excluded positions (no layer 3) ARE readable at layer 2: including them would differ
            t1 = world.subs[1].trace_id
            extra = [o for o in train.observations if o.observation_id in excluded and o.trace_id == t1]
            assert extra
            alln = {**n, t1: n.get(t1, 0) + len(extra)}
            ox = ActivationRetriever(m7.bindings(world), rep).fetch([request_for(o) for o in matched + extra]).x
            ox = ox.to(torch.float64).reshape(len(matched) + len(extra), -1)
            ow = torch.tensor([1.0 / alln[o.trace_id] for o in matched + extra], dtype=torch.float64)
            unmatched_mu = (ow[:, None] * ox).sum(0) / ow.sum()
            assert not torch.allclose(unmatched_mu, mu, atol=1e-6)        # so the exclusion is observable
    assert arts[2].normalization_id != arts[3].normalization_id and arts[2].mean != arts[3].mean   # never shared
    # compatible application of the frozen statistics to authorized held-out data (development validation)
    dev = m7.observations_for(world, world.pop("development_validation", "development_validation"))
    rep2 = m7.representation(world, [2])
    held = [b.x for b in _stream(world, _view(dev, rep2, normalization=arts[2]), dev, rep2,
                                 normalization=arts[2]).batches()]
    raw = ActivationRetriever(m7.bindings(world), rep2).fetch([request_for(o) for o in dev.observations]).x
    assert torch.allclose(torch.cat(held), N.apply_normalization(raw, arts[2],
                                                                 representation_id=rep2.representation_id))


def test_a_matched_comparison_without_exclusions_and_ordinary_fit(world, train):
    cmp_ = common_layer_coverage(train, world.vers, [0, 1], provenance=PROV)
    assert not cmp_.excluded and len(cmp_.common_ids) == len(train.observations)
    rep = m7.representation(world, [1])
    with_cmp = _fit(world, _view(train, rep, comparison=cmp_), train, rep, cmp_)
    plain = _fit(world, _view(train, rep), train, rep)                  # ordinary non-comparison fitting preserved
    assert with_cmp.mean == plain.mean and with_cmp.count == plain.count == len(train.observations)


def test_a_comparison_evidence_is_never_ignored(world, train):
    cmp_ = common_layer_coverage(train, world.vers, [2, 3], provenance=PROV)
    rep = m7.representation(world, [3])
    v = _view(train, rep, comparison=cmp_)
    st = lambda: _stream(world, v, train, rep, cmp_, weights=_weights(v, train, cmp_))  # noqa: E731
    fit = lambda s, **kw: N.fit_normalization(s, view=v, obs_set=train, kind="standardize",  # noqa: E731
                                              provenance=PROV, safeguard=SAFE, **kw)
    with pytest.raises(ObservationRefused, match="comparison view was not supplied"):
        fit(st())                                                          # missing comparison
    other = common_layer_coverage(train, world.vers, [0, 3], provenance=PROV)
    with pytest.raises(ObservationRefused, match="comparison view was not supplied"):
        fit(st(), comparison=other)                                        # incorrect comparison
    dev = m7.observations_for(world, world.pop("development_validation", "development_validation"))
    foreign = common_layer_coverage(dev, world.vers, [2, 3], provenance=PROV)
    with pytest.raises(ObservationRefused):
        fit(st(), comparison=foreign)                                      # another observation set
    plain = _view(train, m7.representation(world, [1]))
    with pytest.raises(ObservationRefused, match="comparison view was not supplied"):
        N.fit_normalization(_stream(world, plain, train, m7.representation(world, [1]), weights=_weights(
            plain, train)), view=plain, obs_set=train, kind="standardize", provenance=PROV, safeguard=SAFE,
            comparison=cmp_)                                               # a comparison for a view without one
    v2 = _view(train, m7.representation(world, [2]), comparison=cmp_)
    s2 = _stream(world, v2, train, m7.representation(world, [2]), cmp_, weights=_weights(v2, train, cmp_))
    with pytest.raises(N.NormalizationRefused):
        fit(s2, comparison=cmp_)                                           # a stream of another view
    used = st()
    list(used.batches())
    with pytest.raises((N.NormalizationRefused, S.StreamRefused)):
        fit(used, comparison=cmp_)                                         # fresh-stream requirement preserved
    assert fit(st(), comparison=cmp_).count == len(cmp_.common_ids)


# ============================================================================ B: retention authority (R2)
def _physical(world, t):
    """The record actually holding trace ``t``'s activations: the original, or its retained subset."""
    r = world.recs[t]
    if world.stores[t] is world.act:
        return r
    return ActivationReader(world.subset_store, strict=True).record(r.capture_manifest_id)


def _sources(world):
    return {world.recs[t].capture_manifest_id: TP.coverage_source(_physical(world, t), world.vers[t])
            for t in world.recs}


def _edited_record(rec, **changes):
    """A storage record edited in place WITHOUT a valid content id (stands for any substituted / tampered record)."""
    return rec.model_copy(update=changes)


def _forge_verification(v, **changes):
    """An internally consistent but DIFFERENT checkpoint (content id recomputed): checks of authority, not of
    integrity. The checkpoint contract cannot prove that such a record was produced by a real verification run;
    what is checked is that it is evidence about THIS record (see the M7.2 report)."""
    d = {k: getattr(v, k) for k in CopyVerificationRecord.model_fields
         if k not in ("verification_id", "schema_name", "schema_version", "validity")}
    d.update(changes)
    return CopyVerificationRecord(verification_id=copy_verification_id(d), **d)


@pytest.fixture(scope="module")
def sae(world, tmp_path_factory):
    by = {a.assignment_id: a for a in world.asg}
    tsub = [s for s in world.subs if s.revised_subject.research_role == "training"]
    layers = [0, 1]
    frame = [frame_item(s, world.vers[s.trace_id], layers, assignment=by[s.revised_subject.collection_assignment_id])
             for s in tsub]
    pool = world.root / "pool"
    core = build_complete_trace_core([dataclasses.replace(f, complete_trace=True) for f in frame], capacity=len(frame),
                                     salt="m72", layers=layers, provenance=PROV, lifecycle_exposure=world.exposure,
                                     definition=mf.frame_definition(pool, world.env.protocol.protocol_id, layers))
    res = build_reservoir(frame, capacity=9, salt="m72", layers=layers, provenance=PROV,
                          lifecycle_exposure=world.exposure,
                          definition=mf.frame_definition(pool, world.env.protocol.protocol_id, layers,
                                                         frame="available_positions"))
    return core, res


def _tree_digest(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(x for x in Path(root).rglob("*") if x.is_file()):
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def test_b_core_and_reservoir_requirements_come_from_authoritative_membership(world, sae, tmp_path):
    core, res = sae
    req = TP.requirement_from_core(core, world.recs)
    assert [i.trace_id for i in req.items] == [m.trace_id for m in core.members]
    for it, m in zip(req.items, core.members):
        assert it.generated_positions == list(range(m.processed_positions))
        assert it.capture_manifest_id == m.capture_manifest_id
        assert it.prompt_token_count == world.recs[m.trace_id].prompt_token_count
    a, b = core.members[0].trace_id, next(t for t in world.recs if t != core.members[0].trace_id)
    with pytest.raises(TP.CoverageEvidenceRefused, match="another trace"):
        TP.requirement_from_core(core, {**world.recs, a: world.recs[b]})              # A mapped to record B
    ra = world.recs[a]
    other_cap = world.recs[b].capture_manifest_id
    for bad in (_edited_record(ra, capture_manifest_id=other_cap),                  # correct trace, wrong capture
                _edited_record(ra, prompt_token_count=ra.prompt_token_count + 1),     # wrong prompt offset
                _edited_record(ra, processed_generated_tokens=ra.processed_generated_tokens - 1)):   # shorter
        with pytest.raises(TP.CoverageEvidenceRefused, match="integrity check"):
            TP.requirement_from_core(core, {**world.recs, a: bad})
    t3 = world.subs[3].trace_id                                     # same trace and capture, other physical record
    assert t3 in {m.trace_id for m in core.members}
    with pytest.raises(TP.CoverageEvidenceRefused, match="another storage record"):
        TP.requirement_from_core(core, {**world.recs, t3: _physical(world, t3)})
    rr = TP.requirement_from_reservoir(res, world.recs)
    assert [i.item_id for i in rr.items] == [f"{e.trace_id}@{e.position}" for e in res.entries]
    assert rr.items == TP.requirement_from_reservoir(res).items                       # sampling unchanged
    m0 = res.members[0]
    shifted = res.model_copy(update={"members": [m0.model_copy(update={"prompt_token_count":
                                                                        m0.prompt_token_count + 1})]
                                     + list(res.members[1:])})
    with pytest.raises(TP.CoverageEvidenceRefused, match="prompt-coordinate offset"):
        TP.requirement_from_reservoir(shifted, world.recs)                           # substituted member evidence
    with pytest.raises(TP.CoverageEvidenceRefused, match="prompt offset"):            # caught at planning too
        TP.plan_coverage([TP.requirement_from_reservoir(shifted)], _sources(world), provenance=PROV)
    with pytest.raises(TP.CoverageEvidenceRefused, match="another trace"):
        TP.requirement_from_reservoir(res, {**world.recs, m0.trace_id: world.recs[
            next(t for t in world.recs if t != m0.trace_id)]})
    it0 = req.items[0]
    conflict = TP.CoverageRequirement(requirement_id="x", kind="complete_trajectory", layers=[0], items=[
        it0, it0.model_copy(update={"item_id": "y", "trace_id": b})])
    with pytest.raises(TP.CoverageEvidenceRefused, match="trace"):
        TP.plan_coverage([conflict], _sources(world), provenance=PROV)              # one capture, two traces
    # read-only planning: correct outcomes, union counted once, nothing on disk or in the ledger changes
    led = ObligationLedger(tmp_path / "led")
    before_led, before_disk = led.state_digest(), _tree_digest(world.root)
    rep = TP.plan_coverage([req, rr], _sources(world), provenance=PROV, ledger=led)
    r = {x.requirement_id: x for x in rep.requirements}
    assert r[req.requirement_id].complete_items == len(core.members)                  # layers 0-1 verified
    assert r[rr.requirement_id].complete_items == len(res.entries)
    coords = {(i.capture_manifest_id, L, i.prompt_token_count + p) for q in (req, rr) for i in q.items
              for L in q.layers for p in i.generated_positions}
    assert rep.union_coordinates == len(coords) and rep.overlap_coordinates == \
        rep.summed_requirement_coordinates - len(coords)
    assert rep.union_by_status["verified"] == len(coords)
    assert led.state_digest() == before_led and _tree_digest(world.root) == before_disk


def test_b_verified_status_needs_authoritative_checkpoint(world):
    full = [t for t in world.recs if world.stores[t] is world.act]
    t, u = full[0], full[1]
    rec, ver = world.recs[t], world.vers[t]
    cap = rec.capture_manifest_id
    P = rec.prompt_token_count
    req = TP.requirement_complete_trajectories("traj", [rec], [0])
    plan = lambda src: TP.plan_coverage([req], {cap: src}, provenance=PROV)  # noqa: E731
    good = plan(TP.coverage_source(rec, ver))
    assert good.union_by_status["verified"] == rec.processed_generated_tokens and \
        good.details["verification_basis"][cap] == "verified_current"
    hist = plan(TP.coverage_source(rec))                                               # historical storage only
    assert hist.union_by_status["verified"] == 0 and hist.union_by_status["stored_unverified"] == \
        rec.processed_generated_tokens
    unverified = TP.coverage_source(rec)
    for forged in (unverified.model_copy(update={"verified": dict(unverified.stored)}),          # hand-filled
                   unverified.model_copy(update={"verified": dict(unverified.stored),
                                                 "verification_id": "cverif_" + "0" * 24}),     # invented id
                   TP.coverage_source(rec, ver).model_copy(update={"verification_basis": "verified_current",
                                                                    "stored": {0: PositionSet.span(P, P + 99)}})):
        with pytest.raises(TP.CoverageEvidenceRefused, match="hand-filled, invented or mutated"):
            plan(forged)
    with pytest.raises(ValidationError):
        TP.CoverageSource(capture_manifest_id=cap, stored={0: PositionSet.span(P, P + 1)},
                          verified={0: PositionSet.span(P, P + 1)})                              # no evidence at all
    mutated = TP.coverage_source(rec, ver)
    mutated.verified[0] = PositionSet.span(0, 10 ** 6)                                 # mutated after construction
    with pytest.raises(TP.CoverageEvidenceRefused):
        plan(mutated)
    tampered = ver.model_copy(update={"trace_id": world.recs[u].trace_id})            # id no longer matches content
    with pytest.raises((ValidationError, ValueError)):
        TP.coverage_source(rec, tampered)
    for bad, why in ((_forge_verification(ver, method="write-time-verification/1"), "not a supported current"),
                     (world.vers[u], "another trace"),
                     (_forge_verification(ver, capture_manifest_id=world.recs[u].capture_manifest_id),
                      "another capture"),
                     (_forge_verification(ver, storage_record_id=world.recs[u].storage_record_id),
                      "another storage record"),
                     (_forge_verification(ver, logical_content_sha256="0" * 64), "different logical content")):
        with pytest.raises(TP.CoverageEvidenceRefused, match=why):
            TP.coverage_source(rec, bad)
    synth = plan(TP.coverage_source(rec, _forge_verification(ver, method=SYNTHETIC_FIXTURE_METHOD)))
    assert synth.union_by_status["verified"] == 0 and synth.details["synthetic_fixture_coordinates"] == \
        rec.processed_generated_tokens and synth.details["verification_basis"][cap] == "synthetic_fixture"
    with pytest.raises(TP.CoverageEvidenceRefused, match="synthetic fixture availability is refused"):
        TP.check_source(cap, TP.coverage_source(rec, _forge_verification(ver, method=SYNTHETIC_FIXTURE_METHOD)),
                        synthetic=False)


def test_b_retained_subset_evidence(world):
    t1, t3 = world.subs[1].trace_id, world.subs[3].trace_id
    s1, s3 = _physical(world, t1), _physical(world, t3)
    assert s1.representation.kind == s3.representation.kind == "verified_subset"
    src1 = TP.coverage_source(s1, world.vers[t1])
    assert src1.verification_basis == "retained_subset"
    o1 = world.recs[t1]
    # a valid source-linked subset with sufficient coverage satisfies the requirement (layers 0-2 complete)
    full = TP.plan_coverage([TP.requirement_complete_trajectories("t1", [o1], [0, 1, 2])],
                            {o1.capture_manifest_id: src1}, provenance=PROV)
    assert full.requirements[0].complete_items == 1
    # an insufficient subset leaves the requirement incomplete (layer 3 only at positions 0..4; trace 3 no layer 2)
    part = TP.plan_coverage([TP.requirement_complete_trajectories("t1", [o1], [3])],
                            {o1.capture_manifest_id: src1}, provenance=PROV)
    assert part.requirements[0].complete_items == 0 and part.requirements[0].by_status["verified"] == 5
    o3 = world.recs[t3]
    gap = TP.plan_coverage([TP.requirement_complete_trajectories("t3", [o3], [2])],
                           {o3.capture_manifest_id: TP.coverage_source(s3, world.vers[t3])}, provenance=PROV)
    assert gap.requirements[0].complete_items == 0 and gap.requirements[0].by_status["verified"] == 0
    # an unrelated retained subset is refused
    with pytest.raises(TP.CoverageEvidenceRefused):
        TP.coverage_source(s3, world.vers[t1])
    with pytest.raises(TP.CoverageEvidenceRefused, match="another storage record"):
        TP.coverage_source(o1, world.vers[t1])                         # subset checkpoint for the original record


# ============================================================================ C: computational compatibility (R3)
def _cm(sid, metric, unit, *, value=None, cost=None, scope="inference_time", quantity="measured", **kw):
    d = dict(cost_scope=scope, subject_kind="run", subject_id=sid, metric=metric, quantity=quantity, value=value,
             unit=unit, measurement_scope="synthetic run", cost=cost, provenance=PROV, **kw)
    mid = artifact_id("compute_measurement", {"subject": ["run", sid], "metric": metric, "scope": scope,
                                              "measurement_scope": "synthetic run"})
    return ComputeMeasurement(measurement_id=mid, **d)


def test_c_d157_measurements_through_m7_adaptation(world):
    cfg = "a" * 64
    hw = lambda cpu: HardwareConfig(cpu=cpu, gpu_count=0)  # noqa: E731

    def cond(c, sid, v, cpu, *, tokens=40.0, mcfg=cfg):
        lat = I.from_compute_measurement(_cm(sid, "classifier_monitoring_overhead", "seconds", value=v,
                                             timing_method="perf_counter", hardware=hw(cpu),
                                             execution_config_sha256=mcfg),
                                         aggregation_basis="population_total")             # M7.3 (F1)
        return I.ConditionMeasurement(condition=c, workload="fixed_workload", workload_id="wl", population_id="p",
                                      config_sha256=cfg, latency=lat,
                                      generated_tokens=I.counter(c + "t", "generated_tokens", tokens, "tokens",
                                                                 "model_execution", "s",
                                                                 aggregation_basis="population_total"))  # M7.3 (F1)
    ok = I.overhead(cond("baseline", "b1", 1.0, "cpu-A"), cond("detector_only", "d1", 1.3, "cpu-A"))
    assert ok["absolute_latency_change"].value == pytest.approx(0.3) and ok["execution_evidence"]["status"] == \
        "consistent"
    with pytest.raises(I.InstrumentationRefused, match="different hardware"):
        I.overhead(cond("baseline", "b2", 1.0, "cpu-A"), cond("detector_only", "d2", 1.3, "cpu-B"))
    with pytest.raises(I.InstrumentationRefused, match="contradicts the condition"):
        I.overhead(cond("baseline", "b3", 1.0, "cpu-A"), cond("detector_only", "d3", 1.3, "cpu-A", mcfg="b" * 64))
    # real D-157 records of the fixture collection: generated tokens are research-development expenditure
    real_tokens = [x for x in map(I.from_compute_measurement, world.store.measurements())
                   if x.quantity == "generated_tokens"]
    assert real_tokens and all(x.scope_kind == "research_development" for x in real_tokens)
    money = lambda sid, amt, cur: I.from_compute_measurement(_cm(  # noqa: E731
        sid, "monetary_cost", "currency", quantity="estimated", estimation_basis="fixture price",
        cost=CostEntry(kind="estimated", amount=amt, currency=cur, price_source="fixture price list")))
    out = lambda c, k, cost, basis="population_total": I.EvaluationOutcome(  # noqa: E731
        condition=c, question_ids_sha256="q" * 64, evaluated=10, correct=k, cost=cost, cost_basis=basis,
        paired=True, pairing_sha256="p" * 64)
    d = I.incremental_cost_per_correct(out("b", 4, money("m1", 10.0, "USD")), out("t", 6, money("m2", 14.0, "USD")))
    assert d.status == "defined" and d.value == pytest.approx(2.0) and d.unit == "USD per additional correct"
    assert I.incremental_cost_per_correct(out("b", 4, money("m3", 10.0, "USD")),
                                          out("t", 6, money("m4", 14.0, "CAD"))).status == "incompatible"
    mixed = I.incremental_cost_per_correct(out("b", 4, money("m5", 1.0, "USD"), "per_question"),
                                           out("t", 6, money("m6", 14.0, "USD")))
    assert mixed.status == "incompatible" and "aggregation bases" in mixed.reason


# ============================================================================ D: payload ownership (R4)
class Probe:
    """Weak-reference ownership probe around the REAL retriever: at the start of each fetch, which previously
    fetched / delivered tensors are still alive (the caller has already released its own reference)."""

    def __init__(self, inner):
        self.inner, self.rep, self.counters = inner, inner.rep, inner.counters
        self.max_cache_bytes, self.mode = inner.max_cache_bytes, inner.mode
        self.watch, self.alive = [], []

    def fetch(self, requests):
        callers = [r() for n, r in self.watch if n == "caller"]
        row, o = [], None
        for n, r in self.watch:          # an alias of a caller-retained tensor (native delivery) is caller-owned
            o = r()
            if o is not None:
                row.append("caller" if any(o is c for c in callers) else n)
        del callers, o
        self.alive.append(row)
        self.watch = [(n, r) for n, r in self.watch if n == "caller"]
        res = self.inner.fetch(requests)
        self.watch.append(("fetched", weakref.ref(res.x)))
        return res


@pytest.mark.parametrize("comp,normalized,cache", [("native", False, 0), ("native", False, 1 << 20),
                                                   ("float64", False, 0), ("native", True, 0),
                                                   ("native", True, 1 << 20)])
def test_d_real_retriever_payload_ownership(world, train, comp, normalized, cache):
    rep = m7.representation(world, [0, 1], computation_dtype=comp)
    art = _fit(world, _view(train, rep), train, rep) if normalized else None
    v = _view(train, rep, normalization=art)
    probe = Probe(ActivationRetriever(m7.bindings(world), rep, max_cache_bytes=cache))
    st = S.stream_view(v, train, probe, batch_size=4, normalization=art)
    kept, sizes = [], []
    gen = st.batches()
    n = 0
    for b in gen:                                 # every other batch is retained by the caller, the rest released
        sizes.append((len(b.keys), b.x.numel() * b.x.element_size()))
        if n % 2 == 0:
            kept.append((b, b.x.clone()))
            probe.watch.append(("caller", weakref.ref(b.x)))
        else:
            probe.watch.append(("delivered", weakref.ref(b.x)))
        del b
        n += 1
    gen.close()
    assert n >= 3 and sizes[-1][0] <= 4
    assert all(set(names) <= {"caller"} for names in probe.alive)       # only caller-owned tensors survive
    width = 8 if (normalized or comp == "float64") else 4
    row = len(rep.layers) * rep.hidden_size * width
    assert all(nb == rows * row for rows, nb in sizes)                   # independent element-count measurement
    assert st.payload["delivered_batch_bytes"] == 4 * row and st.payload["previous_batch_pipeline_owned_bytes"] == 0
    assert st.payload["declared_cache_bytes"] == cache
    direct = ActivationRetriever(m7.bindings(world), rep)
    by = {o.observation_id: o for o in train.observations}
    for b, snap in kept:                                                 # caller-retained data valid and unchanged
        assert torch.equal(b.x, snap)
        ref = direct.fetch([request_for(by[k]) for k in b.keys]).x
        exp = N.apply_normalization(ref, art, representation_id=rep.representation_id) if normalized else ref
        assert torch.equal(b.x, exp)
    assert st.require_complete().delivered == len(train.observations)
