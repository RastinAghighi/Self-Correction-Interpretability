"""M8 workflow A: from synthetic source files to a downstream dataset through every real component (D-323).

Synthetic: the source files and admissions, the deterministic embedder and relationship verdicts, the judge, the
fixture acceptance and the random-weight tiny CPU model. Real: preparation, global deduplication, leakage groups, release
and role publication, assignment, generation, the M4 hooks, M5 storage and verification, alignment, eligibility,
populations, retrieval, statistics and compute instrumentation. The model says nothing meaningful, so nothing here
expects natural termination, a correction or an accepted judge."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

pytest.importorskip("numpy", reason="global dedup needs the 'dedup' extra (numpy)")
pytest.importorskip("pyarrow", reason="Parquet fixtures need the 'data' extra")
pytest.importorskip("math_verify", reason="preparation and reference comparison need the 'verify' extra")

from selfcorr.cli import main  # noqa: E402
from selfcorr.config.registry import Registry  # noqa: E402
from selfcorr.contracts.roles import AllocationPolicyRef, partition_digest  # noqa: E402
from selfcorr.dedup.engine import DedupEngine, load_dedup_config, scope_datasets  # noqa: E402
from selfcorr.dedup.references import MathVerifyComparator  # noqa: E402
from selfcorr.dedup.release import load_release  # noqa: E402
from selfcorr.downstream import instrumentation as I  # noqa: E402
from selfcorr.downstream import normalization as N  # noqa: E402
from selfcorr.downstream import ordering as Ord  # noqa: E402
from selfcorr.downstream import streaming as S  # noqa: E402
from selfcorr.downstream import weighting as W  # noqa: E402
from selfcorr.downstream.observations import dataset_view, view_observations  # noqa: E402
from selfcorr.downstream.retrieval import ActivationRetriever  # noqa: E402
from selfcorr.generation.models import build_tiny_model, tiny_tokenizer  # noqa: E402
from selfcorr.research.populations import LifecycleExposure  # noqa: E402
from selfcorr.roles.access import ValidatedMasterPool  # noqa: E402
from selfcorr.roles.assignment import (AllocationRequest, LifecycleEvidence, allocate_roles,  # noqa: E402
                                       publish_role_manifest)
from selfcorr.testing import m7_fixtures as m7  # noqa: E402
from selfcorr.testing import pool_fixtures as pf  # noqa: E402
from selfcorr.validation.leakage import audit_isolation  # noqa: E402
from selfcorr.validation.lineage import LineageBundle, audit_lineage, collection_records  # noqa: E402

PROV = m7.PROV
SOURCES = ["big_math_rl_verified", "deepmath_103k", "deepscaler_difficulty", "mathscaleqa_2m", "numinamath_1_5",
           "openmathreasoning", "s1_full59k"]


@pytest.fixture(scope="module")
def chain(tmp_path_factory, answer_verifier):
    base = tmp_path_factory.mktemp("m8a")
    reg = Registry.load()
    pool_cfg = pf.pool_config_for_test(reg, admitted=SOURCES, excluded=["reasoning_gym"])
    discovery, protected = scope_datasets(reg, pool_cfg)
    pf.write_m2_fixtures(base / "fx", discovery + protected)
    assert main(["dataset", "prepare-all", "--fixtures", str(base / "fx"), "--data-root", str(base / "data"),
                 "--json"]) == 0
    cfg, sha = load_dedup_config()
    eng = DedupEngine(reg, base / "data", cfg, sha, pool_cfg=pool_cfg, embedder=pf.TopicEmbedder(),
                      verifier=pf.m2_verifier(overrides={frozenset((pf.BANANA_A, pf.BANANA_B)): pf.leak(
                          "shared_distinctive_information_or_structure")}),
                      reference_comparator=MathVerifyComparator(answer_verifier),
                      cache_path=base / "data" / "dedup" / "cache.sqlite", log=lambda m: None)
    state = eng.run(eng.open_run(resume=False))
    release = Path(state["release"]["path"])
    bundle = load_release(release)
    q = {m.question_text: x for x in bundle.questions for m in x.members}
    parts = [pf.partition("dev", [(q[pf.TRIANGLE_AREA].canonical_question_id, "judge_development")],
                          release_id=bundle.manifest.release_id),
             pf.partition("acc", [(q[pf.LINEAR_A].canonical_question_id, "independent_acceptance")],
                          release_id=bundle.manifest.release_id)]
    lc = LifecycleEvidence(parts, {p.partition_id: partition_digest(p) for p in parts})
    prov = bundle.manifest.provenance.model_dump(mode="json")
    sizes = {"natural_final_evaluation": 2, "development_validation": 2, "training": 4,
             "natural_training_reservoir": 2}
    res = allocate_roles(bundle, AllocationRequest(policy=AllocationPolicyRef(
        policy_id="m8", policy_version="1", method="test_fixture", seed=5), requested_sizes=sizes), lifecycle=lc,
        provenance=prov)
    path = publish_role_manifest(res, base / "pool" / "roles", release=bundle, lifecycle=lc)
    pool = ValidatedMasterPool.open(release, path, lc)
    # The release id covers the prepared files and differs in every run, so the sampling seeds do too, and one chain in
    # about 27 drew the end-of-sequence id first for some question: a legitimately empty capture (CI-1). An id outside the
    # vocabulary cannot be drawn, so every question processes tokens whatever its seed; the tokens still differ in every run. The empty case has its own test,
    # test_ci1_immediate_eos.py.
    never = Registry.load().model("tiny_llama_4l").architecture.vocab_size
    w = m7.real_world(base, tiny_tokenizer(), pool=pool, intervals={0: 2}, eos_token_id=never,
                      exposure=LifecycleExposure.from_manifest(res.manifest, parts))
    w.bundle, w.q, w.parts = bundle, q, parts
    return w


def test_questions_reach_generation_only_through_release_groups_and_roles(chain):
    w = chain
    groups = {x.canonical_question_id: x for x in w.bundle.questions}
    assert w.asg and all(a.dedup_release_id == w.bundle.manifest.release_id for a in w.asg)
    seen = {}
    for a in w.asg:
        question = groups[a.canonical_question_id]
        assert question.pool_status == "eligible" and not question.protected_overlap
        assert a.leakage_group_id == question.leakage_group_id
        assert seen.setdefault(a.leakage_group_id, a.research_role) == a.research_role
    used = {a.canonical_question_id for a in w.asg}
    for text in (pf.SAM, pf.GARDEN_DERIVED, pf.PRIMES, pf.LINEAR_A):       # protected, derived, disputed, acceptance
        assert w.q[text].canonical_question_id not in used
    roles = {a.research_role for a in w.asg}
    assert roles == {"training", "development_validation", "natural_final_evaluation"}


def test_one_real_chain_from_generation_to_a_weighted_normalized_stream(chain):
    w = chain
    assert all(r.storage_status == "complete" for r in w.recs.values())
    for t, s in w.by_trace.items():                    # and complete means something: 12 emitted, 11 processed, 4 layers
        P, r = len(s.prompt_token_ids), w.recs[t]
        assert (s.trace.termination, len(s.generated_token_ids), s.processed_generated_tokens) == ("max_new_tokens", 12, 11)
        assert w.mans[t].capture_status == "complete" and w.mans[t].expected_positions.positions() == list(range(P, P + 11))
        assert [(x.layer, x.stored.positions()) for x in r.layers] == [(L, list(range(P, P + 11))) for L in range(4)]
    obs = m7.observations_for(w, w.pop("trace_balanced_training", "training"))
    rep = m7.representation(w, [1, 3])
    view = dataset_view(obs, rep, weighting=W.TRACE_BALANCED, ordering=Ord.permutation(2), provenance=PROV)
    table = W.weights_for(view_observations(view, obs), view.weighting, membership_sha256=view.membership_sha256)
    # an independent full forward of the same random-weight model (numerical, not bitwise: no cache, one pass)
    model = build_tiny_model(Registry.load().model("tiny_llama_4l"), w.tok)
    hidden = {}
    for t, s in w.by_trace.items():
        got = {}
        hooks = [model.model.layers[i].register_forward_hook(
            lambda _m, _a, o, i=i: got.__setitem__(i, (o[0] if isinstance(o, tuple) else o)[0])) for i in (1, 3)]
        with torch.inference_mode():
            model(input_ids=torch.tensor([list(s.prompt_token_ids) + list(
                s.generated_token_ids[:s.processed_generated_tokens])]), use_cache=False)
        for h in hooks:
            h.remove()
        hidden[t] = got
    by, rows = obs.by_id(), 0
    ret = ActivationRetriever(m7.bindings(w), rep, instrument=True)
    st = S.stream_view(view, obs, ret, batch_size=4, weights=table)
    for b in st.batches():
        for j, k in enumerate(b.keys):
            o = by[k]
            P = len(w.by_trace[o.trace_id].prompt_token_ids)
            for i, layer in enumerate((1, 3)):
                assert torch.allclose(b.x[j, i], hidden[o.trace_id][layer][P + o.generated_position], atol=2e-5)
            rows += 1
    st.require_complete()
    assert rows == len(obs.observations)
    art = N.fit_normalization(S.stream_view(view, obs, ActivationRetriever(m7.bindings(w), rep), batch_size=4,
                                            weights=table), view=view, obs_set=obs, kind="standardize",
                              provenance=PROV, safeguard=N.SafeguardPolicy(absolute_floor=1e-6, relative_floor=1e-9))
    assert art.count == rows and art.sum_weights == pytest.approx(len({o.trace_id for o in obs.observations}))
    for s in w.subs:                                                    # counters come from the trace's own accounting
        c = {m.quantity: m for m in I.generation_counters(s)}
        assert c["prompt_tokens"].value == len(s.prompt_token_ids)
        assert c["model_forwards"].value == 1 + s.processed_generated_tokens
        assert c["end_to_end_duration"].status == "unknown"


def test_the_whole_chain_has_consistent_lineage_and_isolation(chain):
    w = chain
    pops = [w.pop(k, r) for k, r in (("trace_balanced_training", "training"),
                                     ("natural_final_evaluation", "natural_final_evaluation"),
                                     ("development_validation", "development_validation"))]
    base = dict(release=w.bundle, partitions=w.parts, role_manifest=w.role_manifest, **collection_records(w.store),
                storage=list(w.recs.values()), verifications=list(w.vers.values()), selections=[w.sel],
                anchors=list(w.anchors.values()), eligibilities=list(w.eligs.values()), populations=pops)
    r = audit_lineage(LineageBundle(**base), max_records=5000)
    assert r.clean, r.text()
    assert "annotations" in r.not_supplied and w.exposure.scientific      # exposure from authoritative partitions
    # an assignment whose question is absent from the release, and evidence the manifest was not built with
    gone = w.asg[0].canonical_question_id
    fewer = dataclasses.replace(w.bundle, questions=[x for x in w.bundle.questions if x.canonical_question_id != gone])
    assert "dangling_reference" in audit_lineage(LineageBundle(**{**base, "release": fewer}), max_records=5000).kinds()
    assert not audit_lineage(LineageBundle(**{**base, "partitions": w.parts[:1]}), max_records=5000).clean
    leak = audit_isolation(role_manifest=w.role_manifest, populations=pops, exposure=w.exposure.groups)
    assert leak.isolated, leak.text()
