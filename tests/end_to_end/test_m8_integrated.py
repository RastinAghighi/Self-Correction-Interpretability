"""M8 workflows B and C, lineage and isolation over one integrated offline world (D-323, D-324, D-329).

Real: pool, collection, M4 capture hooks, M5 storage and verification, annotation history, selection, eligibility,
populations, M7 retrieval. Scripted: the emitted tokens (hand-written texts) and the judge. Expected outcomes come
from the hand-marked stories, never from production code. See :mod:`selfcorr.testing.m8_fixtures`."""

from __future__ import annotations

import dataclasses
import hashlib
from datetime import timedelta

import pytest

torch = pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.downstream import ordering as Ord
from selfcorr.downstream import sae as SA
from selfcorr.downstream import streaming as S
from selfcorr.downstream import weighting as W
from selfcorr.downstream.observations import common_layer_coverage, dataset_view, view_observations
from selfcorr.downstream.retrieval import ActivationRetriever, RetrievalRefused, bind_source, request_for
from selfcorr.generation.models import tiny_tokenizer
from selfcorr.research.populations import PopulationRefused, balanced_final_evaluation, freeze_balanced_policy
from selfcorr.research.reservoir import build_complete_trace_core, build_reservoir, frame_item
from selfcorr.testing import m6_fixtures as mf
from selfcorr.testing import m7_fixtures as m7
from selfcorr.testing import m8_fixtures as F
from selfcorr.validation.leakage import audit_isolation
from selfcorr.validation.lineage import audit_lineage

PROV = F.PROV
TASK_IDS = [t for t, _ in F.TASKS]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return F.integrated_world(tmp_path_factory.mktemp("m8"), tiny_tokenizer())


def _view(obs, rep, *, weighting=W.TRACE_BALANCED, ordering=Ord.SEQUENTIAL, comparison=None):
    return dataset_view(obs, rep, weighting=weighting, ordering=ordering, provenance=PROV, comparison=comparison)


# ================================================================================== workflow B: semantics
def test_every_scenario_has_the_hand_written_trace_level_outcome(world):
    w = world
    assert set(w.trace_of) == set(F.BY_NAME) and w.report.accepted == len(F.STORIES)
    for name, story in F.BY_NAME.items():
        t = w.trace_of[name]
        s, e = w.by_trace[t], w.eligs[t]
        assert s.generated_text.startswith(F.text_of(story))
        assert s.termination == ("eos" if story.complete else "max_new_tokens"), name
        if story.pending:
            assert e.scope == "pending_annotation" and e.cells == [] and w.sel.version_for(t) is None
            continue
        assert e.quota_class == story.quota, name
        ann = w.hist.version(w.sel.version_for(t)).annotation
        assert (ann["final_answer"]["status"] == "correct") == story.correct, name
        assert e.scope == ("primary" if story.complete else "auxiliary_partial"), name


@pytest.mark.parametrize("task,h", F.TASKS, ids=TASK_IDS)
def test_every_position_label_matches_the_hand_marked_spans(world, task, h):
    states = set()
    for t, story in world.story.items():
        if story.pending:
            continue
        cell = world.eligs[t].cell(task, h)
        n = world.by_trace[t].processed_generated_tokens
        assert [x.position for x in cell.evidence] == list(range(n))                     # every processed token once
        for x in cell.evidence:
            assert x.semantic_state == F.oracle(story, task, x.position, h), (story.name, task, x.position)
            states.add(x.semantic_state)
            if x.semantic_state == "positive" and h:                                     # D4.2: p < onset <= p + h
                assert x.position < x.target_onset_token <= x.position + h
    assert {"positive", "negative"} <= states


def _state(w, name, task, p):
    h = dict(F.TASKS)[task]
    return next(x for x in w.eligs[w.trace_of[name]].cell(task, h).evidence if x.position == p).semantic_state


def test_boundaries_of_the_prediction_window(world):
    """Exact positions around one event, written out by hand."""
    s = F.BY_NAME["local_correction"]
    wait, fix = F.span(s, "Wait,")[0], F.span(s, "3 + 4 = 7")[0]
    err_end, fix_end = F.span(s, "3 + 4 = 8")[1], F.span(s, "3 + 4 = 7")[1]
    assert _state(world, s.name, "P4", wait - 1) == "positive"               # immediately before the onset
    assert _state(world, s.name, "P4", wait) == "ineligible"                 # at the onset
    assert _state(world, s.name, "P4", wait + 2) == "ineligible"             # already begun
    assert _state(world, s.name, "P4", wait + 4) == "negative"               # over: nothing further follows
    late = F.BY_NAME["two_errors_one_repair"]
    onset = F.span(late, "1 + 1 = 2")[0]
    assert _state(world, late.name, "P1", onset - F.H) == "positive"         # exactly at the horizon
    assert _state(world, late.name, "P1", onset - F.H - 1) == "negative"     # one token beyond
    assert _state(world, s.name, "P1", fix - 1) == "positive" and _state(world, s.name, "P1", fix) == "ineligible"
    assert _state(world, s.name, "P2", err_end - 2) == "uncertain"           # the error is still being written
    assert _state(world, s.name, "P2", err_end - 1) == "positive"
    assert _state(world, s.name, "P2", fix_end - 1) == "negative"            # previously repaired, no longer active
    assert _state(world, s.name, "P5", fix_end - 1) == "ineligible"
    u = F.BY_NAME["uncertain_onset"]
    since, wait = F.span(u, "Hmm,")[0], F.span(u, "Wait,")[0]
    assert _state(world, u.name, "P4", since - 1) == "positive"              # wholly inside the window
    assert _state(world, u.name, "P4", since) == _state(world, u.name, "P4", wait - 1) == "uncertain"
    assert since <= F.H and _state(world, u.name, "P4", 0) == (
        "positive" if wait <= F.H else "uncertain")                          # interval crossing the horizon
    c = F.BY_NAME["cut_off"]
    last = world.by_trace[world.trace_of[c.name]].processed_generated_tokens - 1
    assert last == F.CAP - 2                                                 # the final emitted token has no activation
    assert _state(world, c.name, "P4", last) == "censored" and _state(world, c.name, "P4", 100) == "negative"
    assert _state(world, "directly_correct", "P4", 70) == "negative"         # closed by natural termination


def test_attempts_successes_reconsideration_and_validity_stay_distinct(world):
    def has(name, task):
        return "positive" in {x.semantic_state for x in
                              world.eligs[world.trace_of[name]].cell(task, dict(F.TASKS)[task]).evidence}
    table = {  # scenario: P1 success, P2 active error, P3 recognition, P4 reconsideration, P5 recovery
        "local_correction": (1, 1, 1, 1, 1), "directly_correct": (0, 0, 0, 0, 0), "never_recognized": (0, 1, 0, 0, 0),
        "propagated": (0, 1, 0, 0, 0), "recognized_only": (0, 1, 1, 0, 0), "failed_attempt": (0, 1, 0, 1, 0),
        "needless_reconsideration": (0, 0, 0, 1, 0), "verified_only": (0, 0, 0, 0, 0),
        "became_wrong": (0, 1, 0, 1, 0), "two_errors_one_repair": (1, 1, 0, 1, 1), "other_route": (1, 1, 0, 0, 1)}
    for name, want in table.items():
        assert tuple(int(has(name, t)) for t in TASK_IDS) == want, name
    # the repair is linked to one error only: the other stays active after it
    s = F.BY_NAME["two_errors_one_repair"]
    after = F.span(s, "1 + 1 = 2")[1]
    ev = next(x for x in world.eligs[world.trace_of[s.name]].cell("P2").evidence if x.position == after)
    assert ev.semantic_state == "positive" and ev.target_event_ids == ["e2"]
    # and local recovery is independent of the final answer
    assert not s.correct and world.eligs[world.trace_of[s.name]].quota_class == "successful_correction"


def test_collection_accounting_against_hand_counts(world):
    """D4.7: every assignment has one outcome per stage; pending work and unknown positions are never negatives."""
    from selfcorr.research.missingness import MissingnessCounter

    w, m = world, MissingnessCounter()
    for a, s in zip(w.asg, w.subs):
        t = s.trace_id
        m.observe(role=a.research_role, assignment_id=a.assignment_id, trace_id=t, generation="accepted",
                  storage_status=w.recs[t].storage_status, capture_status=w.mans[t].capture_status,
                  annotation="annotated" if w.sel.version_for(t) else "pending", eligibility=w.eligs[t],
                  canonical_question_id=a.canonical_question_id, leakage_group_id=a.leakage_group_id)
    rep = m.report(protocol_id="m8", provenance=PROV)
    total = {}
    for c in rep.cells:
        if c.unit in ("assignments", "traces"):
            total[c.stage] = total.get(c.stage, 0) + c.count
    pending = sum(s.pending for s in F.STORIES)
    cut = sum(not s.complete for s in F.STORIES)
    n = len(F.STORIES)
    assert (n, pending, cut) == (18, 1, 1)
    assert total == {"assigned": n, "generation_accepted": n, "capture_complete": n, "activation_complete": n,
                     "annotation_annotated": n - pending, "annotation_pending": pending,
                     "eligible_primary": n - pending - cut, "eligible_auxiliary": cut}
    # positions: the five states partition the processed tokens of every annotated trace, for every task
    for t, story in w.story.items():
        for c in w.eligs[t].cells:
            sizes = [getattr(c, k).count for k in ("positive", "negative", "censored", "uncertain", "unresolved",
                                                   "ineligible", "activation_unavailable")]
            assert sum(sizes) == w.by_trace[t].processed_generated_tokens
            assert c.negative.count == sum(F.oracle(story, c.task, p, c.horizon_tokens) == "negative"
                                           for p in range(w.by_trace[t].processed_generated_tokens))


def test_labels_do_not_depend_on_the_future_beyond_the_window(world):
    """Prefix invariance: two texts sharing a prefix have the same boundaries and P2 labels inside it."""
    from selfcorr.annotation.causal_boundaries import detect_boundaries

    a, b = F.BY_NAME["local_correction"], F.BY_NAME["dev_correction"]
    ad = mf.adapter_for(world.tok)

    def bounds(text):
        ids = world.tok.encode(text, add_special_tokens=False)
        return detect_boundaries(ids, text, ad, processed_generated_tokens=len(ids)).anchors

    for s in (a, b):
        full = bounds(s.text)
        assert full
        for cut in (25, 45, 60):
            kept = [x for x in bounds(s.text[:cut] + " something else entirely.") if x < cut - 2]
            assert kept == [x for x in full if x < cut - 2]
    # both begin "First, x + y = z." with the error at the same characters; what follows differs only later
    end = F.span(a, "3 + 4 = 8")[1]
    assert end == F.span(b, "1 + 6 = 8")[1]
    for p in range(end + 5):
        assert _state(world, a.name, "P2", p) == _state(world, b.name, "P2", p)


def test_human_disagreement_and_adjudication_take_precedence_without_erasing_the_judge(world, tmp_path):
    from tests.unit.test_m6b_annotation_integration import _human_world
    from types import SimpleNamespace

    from selfcorr.annotation.revised import AnnotationHistoryStore, record_adjudicated, select_authoritative

    col = tmp_path / "col"
    pool = F.gf.fixture_pool(col / "pool")
    _, env, _, store, asg = mf.scripted_collection(col / "auth", pool, world.tok, protocol_id="m8h")
    from selfcorr.annotation.revised import accepted_subject
    from selfcorr.generation.natural import run_collection

    run_collection(store, env, asg)
    subs = [accepted_subject(store, a, pool, render=env.render) for a in asg]
    s, one, two, dis, adj = _human_world(SimpleNamespace(subs=subs), world.tok, tmp_path)
    assert dis and one.participant_id != two.participant_id and adj.outcome == "resolved"
    hist = AnnotationHistoryStore(tmp_path / "h")
    v = record_adjudicated(hist, adj, s, submissions=[one, two], provenance=PROV)
    sel = select_authoritative(hist, [s.trace_id], acceptance=mf.FIXTURE_ACCEPTANCE, release_label="h",
                               provenance=PROV)
    assert sel.version_for(s.trace_id) == v.annotation_version_id and v.source == "human_adjudication"
    hist.close()


# ================================================================================== workflow C: genuine storage
def test_stored_activations_are_the_original_ones_at_the_right_coordinates(world):
    """D4.1: another hook in the same forwards is the reference (bitwise); neighbours, layers and traces differ."""
    w = world
    for name in ("local_correction", "cut_off", "awaiting_judge"):
        t = w.trace_of[name]
        P = len(w.by_trace[t].prompt_token_ids)
        n = w.by_trace[t].processed_generated_tokens
        assert w.recs[t].storage_status == "complete" and w.recs[t].prompt_token_count == P
        reader = bind_source(w.act, w.recs[t].capture_manifest_id, verification=w.vers[t], manifest=w.mans[t]).reader
        for layer in range(4):
            got = reader.read_layer(w.recs[t].capture_manifest_id, layer)
            assert sorted(got.rows) == list(range(P, P + n)) or sorted(got.rows) == list(range(P + n))
            for g in (0, n // 2, n - 1):
                ref = F.reference_payload(w, t, layer, g)
                assert torch.equal(got.rows[P + g], ref)
                assert not torch.equal(got.rows[P + g], F.reference_payload(w, t, (layer + 1) % 4, g))
                if g:
                    assert not torch.equal(got.rows[P + g], F.reference_payload(w, t, layer, g - 1))
        emitted = len(w.by_trace[t].generated_token_ids)
        assert P + emitted - 1 not in got.rows                          # emitted last, never processed
    # the final layer is stored BEFORE the final normalization
    from selfcorr.config.registry import Registry
    from selfcorr.generation.models import build_tiny_model

    t = w.trace_of["directly_correct"]
    s = w.by_trace[t]
    model = build_tiny_model(Registry.load().model("tiny_llama_4l"), w.tok)
    ids = torch.tensor([list(s.prompt_token_ids) + list(s.generated_token_ids[:s.processed_generated_tokens])])
    with torch.inference_mode():
        normed = model(input_ids=ids, use_cache=False, output_hidden_states=True).hidden_states[-1][0]
    g = 5
    pre = F.reference_payload(w, t, 3, g)
    assert torch.allclose(model.model.norm(pre), normed[len(s.prompt_token_ids) + g], atol=1e-5)     # numerical
    assert not torch.allclose(pre, normed[len(s.prompt_token_ids) + g], atol=1e-2)


@pytest.mark.parametrize("task,h", F.TASKS, ids=TASK_IDS)
def test_every_task_is_delivered_from_real_storage_with_its_own_labels(world, task, h):
    w = world
    pop = w.pop("trace_balanced_training", "training", task, h)
    obs = m7.observations_for(w, pop)
    assert w.trace_of["awaiting_judge"] not in {m.trace_id for m in pop.members}
    rep = m7.representation(w, list(F.LAYERS))
    view = _view(obs, rep, ordering=Ord.permutation(5))
    table = W.weights_for(view_observations(view, obs), view.weighting, membership_sha256=view.membership_sha256)
    ret = ActivationRetriever(m7.bindings(w), rep, max_cache_bytes=1 << 20)
    st = S.stream_view(view, obs, ret, batch_size=64, weights=table)
    # independent expectation: definite oracle labels of the member traces
    want = {}
    for m in pop.members:
        story = w.story[m.trace_id]
        for p in range(w.by_trace[m.trace_id].processed_generated_tokens):
            lab = F.oracle(story, task, p, h)
            if lab in ("positive", "negative"):
                want[(m.trace_id, p)] = int(lab == "positive")
    per_trace = {}
    for (t, _), _y in want.items():
        per_trace[t] = per_trace.get(t, 0) + 1
    by, got, order = obs.by_id(), {}, []
    for b in st.batches():
        for j, k in enumerate(b.keys):
            o = by[k]
            key = (o.trace_id, o.generated_position)
            assert key not in got
            got[key] = int(b.labels[j])
            order.append(k)
            assert float(b.weights[j]) == pytest.approx(1 / per_trace[o.trace_id])
            for i, layer in enumerate(F.LAYERS):
                assert torch.equal(b.x[j, i], F.reference_payload(w, o.trace_id, layer, o.generated_position))
    st.require_complete()
    assert got == want and set(want.values()) == {0, 1}
    assert order == Ord.order_ids(sorted(by), view.ordering, population_id=view.population_id)
    assert obs.counts["positives"] == sum(want.values())


def test_a_wrong_trace_binding_never_delivers_a_payload(world):
    w = world
    obs = m7.observations_for(w, w.pop("trace_balanced_training", "training", "P2"))
    a, b = w.trace_of["local_correction"], w.trace_of["never_recognized"]
    o = next(x for x in obs.observations if x.trace_id == a)
    rep = m7.representation(w, [0])
    with pytest.raises(RetrievalRefused):
        ActivationRetriever({a: m7.bindings(w, [b])[b]}, rep).fetch([request_for(o)])
    for change in ({"prompt_token_count": o.prompt_token_count + 1}, {"storage_record_id": w.recs[b].storage_record_id},
                   {"verification_id": w.vers[b].verification_id}):
        with pytest.raises(RetrievalRefused):
            ActivationRetriever(m7.bindings(w, [a]), rep).fetch([dataclasses.replace(request_for(o), **change)])


def _frame(w, layers):
    by = {a.assignment_id: a for a in w.asg}
    return [frame_item(s, w.vers[s.trace_id], layers, assignment=by[s.revised_subject.collection_assignment_id])
            for s in w.subs if s.revised_subject.research_role == "training"]


def test_complete_trace_core_takes_only_complete_traces_and_real_payload(world):
    w = world
    layers = list(range(4))
    frame = _frame(w, layers)
    cut = w.trace_of["cut_off"]
    assert {f.trace_id for f in frame if not f.complete_trace} == {cut}
    core = build_complete_trace_core(frame, capacity=len(frame), salt="m8", layers=layers, provenance=PROV,
                                     lifecycle_exposure=w.exposure,
                                     definition=mf.frame_definition(w.root / "pool", "m8", layers))
    names = {w.story[m.trace_id].name for m in core.members}
    assert "cut_off" not in names and "awaiting_judge" in names            # truncation excludes, annotation does not
    refs = SA.core_references(core, w.recs)
    rep = m7.representation(w, [2])
    view = SA.sae_view(core, refs, rep, provenance=PROV)
    n = 0
    for b in SA.sae_stream(view, refs, ActivationRetriever(m7.bindings(w), rep), source=core, batch_size=128).batches():
        for j, k in enumerate(b.keys):
            r = refs[n]
            n += 1
            assert k == r.key and torch.equal(b.x[j, 0], F.reference_payload(w, r.trace_id, 2, r.generated_position))
    assert n == sum(w.by_trace[m.trace_id].processed_generated_tokens for m in core.members)


def test_reservoir_is_independent_of_outcomes_and_batching(world, tmp_path):
    """D4.6: correction outcomes, annotation and arrival order change nothing; the sampling probability is known."""
    w = world
    layers = [0, 1]
    frame = _frame(w, layers)
    make = lambda items: build_reservoir(items, capacity=40, salt="m8", layers=layers, provenance=PROV,  # noqa: E731
                                         lifecycle_exposure=w.exposure,
                                         definition=mf.frame_definition(w.root / "pool", "m8", layers,
                                                                        frame="available_positions"))
    r = make(frame)
    total = sum(w.by_trace[f.trace_id].processed_generated_tokens for f in frame)
    assert r.candidates_seen == total and r.inclusion_probability == pytest.approx(40 / total)
    assert [e.key for e in make(list(reversed(frame))).entries] == [e.key for e in r.entries]
    # change every correction outcome (a judge that finds nothing anywhere) and select again from the store
    from selfcorr.annotation.judges import ScriptedJudgeBackend
    from selfcorr.annotation.revised import (AnnotationHistoryStore, AnnotationItem, accepted_subject,
                                             annotate_accepted)
    from selfcorr.testing.annotation_fixtures import judge_json

    subs = [accepted_subject(w.store, a, w.pool, render=w.env.render) for a in w.asg]
    hist = AnnotationHistoryStore(tmp_path / "other-judge")
    annotate_accepted(hist, [AnnotationItem(s, w.context(s)) for s in subs], config=w.config, provenance=PROV,
                      adapter=mf.adapter_for(w.tok),
                      backend=ScriptedJudgeBackend({s.trace_id: judge_json() for s in subs}))
    t = w.trace_of["local_correction"]
    (v,) = hist.versions_for(t)
    assert v.annotation["events"] == [] and w.hist.versions_for(t)[0].annotation["events"]
    hist.close()
    by = {a.assignment_id: a for a in w.asg}
    again = make([frame_item(s, w.vers[s.trace_id], layers,
                             assignment=by[s.revised_subject.collection_assignment_id])
                  for s in subs if s.revised_subject.research_role == "training"])
    assert again.entries_sha256 == r.entries_sha256 and again.reservoir_id == r.reservoir_id
    # the published rule recomputed here: the lowest sha256(salt | trace | position), nothing else
    ranked = sorted((hashlib.sha256(f"m8\x1f{f.trace_id}\x1f{g}".encode()).hexdigest(), f.trace_id, g) for f in frame
                    for g in range(w.by_trace[f.trace_id].processed_generated_tokens))
    assert [(e.key, e.trace_id, e.position) for e in r.entries] == ranked[:40]
    # a larger sample contains the smaller one
    small = build_reservoir(frame, capacity=10, salt="m8", layers=layers, provenance=PROV, lifecycle_exposure=w.exposure,
                            definition=mf.frame_definition(w.root / "pool", "m8", layers, frame="available_positions"))
    key = lambda e: (e.trace_id, e.position)                              # noqa: E731
    assert {key(e) for e in small.entries} < {key(e) for e in r.entries}


# ================================================================================== D3: lineage
@pytest.fixture(scope="module")
def chain(world):
    w = world
    pops = [w.pop("trace_balanced_training", "training", "P2"), w.pop("natural_final_evaluation",
                                                                      "natural_final_evaluation", "P2")]
    obs = [m7.observations_for(w, p) for p in pops]
    rep = m7.representation(w, [0])
    cmp_ = common_layer_coverage(obs[0], w.vers, [0, 1], provenance=PROV)
    views = [_view(o, rep) for o in obs] + [_view(obs[0], rep, comparison=cmp_)]
    layers = list(range(4))
    core = build_complete_trace_core(_frame(w, layers), capacity=3, salt="m8", layers=layers, provenance=PROV,
                                     lifecycle_exposure=w.exposure,
                                     definition=mf.frame_definition(w.root / "pool", "m8", layers))
    return dict(populations=pops, observation_sets=obs, comparisons=[cmp_], views=views, sae_selections=[core])


def _audit(w, chain, **over):
    return audit_lineage(F.lineage_bundle(w, **{**chain, **over}), max_records=5000)


def test_a_complete_chain_is_clean_and_unsupplied_sections_are_named(world, chain):
    r = _audit(world, chain)
    assert r.clean, r.text()
    assert r.checked["traces"] == len(F.STORIES) and "normalizations" in r.not_supplied
    assert "Not examined" in r.text()
    from selfcorr.errors import ConfigError

    with pytest.raises(ConfigError, match="exceed the audit bound"):
        audit_lineage(F.lineage_bundle(world, **chain), max_records=10)


def test_lineage_defects_are_found_by_kind(world, chain):
    w = world
    a, b = w.trace_of["local_correction"], w.trace_of["never_recognized"]
    recs, vers = list(w.recs.values()), list(w.vers.values())

    def found(section, kind, **over):
        r = _audit(w, chain, **over)
        assert any(p.section == section and p.kind == kind for p in r.problems), (section, kind, r.text())
        return r

    found("verifications", "dangling_reference", storage=[r for r in recs if r.trace_id != a])
    found("storage", "duplicate_claim", storage=[*recs, w.recs[a]])
    # an eligibility of one trace presented with another trace's identity
    e = w.eligs[a].model_copy(update={"storage_record_id": w.recs[b].storage_record_id})
    found("eligibilities", "invalid_record", eligibilities=[e, *(x for t, x in w.eligs.items() if t != a)])
    found("eligibilities", "wrong_ownership", eligibilities=[e, *(x for t, x in w.eligs.items() if t != a)])
    # a later selection: earlier eligibilities and populations do not silently move to it
    from selfcorr.annotation.revised import select_authoritative

    sel2 = select_authoritative(w.hist, [t for t in w.recs if t != b], acceptance=mf.FIXTURE_ACCEPTANCE,
                                release_label="m8-later", provenance=PROV)
    found("populations", "dangling_reference", selections=[sel2])
    # an observation set replaced under an existing view
    other = m7.observations_for(w, w.pop("trace_balanced_training", "training", "P4", F.H))
    found("views", "dangling_reference", observation_sets=[other])
    # another release
    rm = w.role_manifest.model_copy(update={"dedup_release_id": "drel_" + "9" * 24})
    found("assignments", "cross_release", role_manifest=rm)
    # a wrong coordinate map
    r0 = w.recs[a].model_copy(update={"prompt_token_count": w.recs[a].prompt_token_count + 1})
    found("storage", "wrong_coordinate_map", storage=[r0, *(r for r in recs if r.trace_id != a)])
    # old point-in-time verification
    old = audit_lineage(F.lineage_bundle(w, **chain), max_records=5000, now=vers[0].verified_at + timedelta(days=40),
                        max_verification_age=timedelta(days=30))
    assert old.kinds() == {"stale_verification"} and len(old.problems) == len(vers)


def test_retention_obligations_are_part_of_the_chain(world, chain, tmp_path):
    from selfcorr.activations.store.retention_plan import ObligationLedger
    from selfcorr.research.reservoir import publish_sae_selection

    w = world
    led = ObligationLedger(tmp_path / "led")
    core = chain["sae_selections"][0]
    publish_sae_selection(core, directory=tmp_path / "sel", ledger=led, records_by_trace=w.recs,
                          verifications_by_trace=w.vers)
    events = [e for r in w.recs.values() for e in led.history_for(r.capture_manifest_id)]
    assert len(events) >= len(core.members)
    assert _audit(w, chain, obligations=events).clean
    caps = {k: v for k, v in F.lineage_bundle(w).captures.items() if k != events[0].capture_manifest_id}
    r = _audit(w, chain, obligations=events, captures=caps)
    assert any(p.section == "obligations" and p.kind == "dangling_reference" for p in r.problems)
    closed = led.close(events[0].obligation_id, reason="test", evidence="test")
    assert _audit(w, chain, obligations=[*events, closed]).clean
    r = _audit(w, chain, obligations=[*events[1:], closed])
    assert any("closed without" in p.problem for p in r.problems)
    led.close_ledger()


def test_the_audit_changes_nothing(world, chain):
    files = lambda: {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in world.root.rglob("*")     # noqa: E731
                     if p.is_file() and p.suffix not in (".sqlite", ".sqlite-wal", ".sqlite-shm", ".db")
                     and "sqlite" not in p.name and "-wal" not in p.name and "-shm" not in p.name}
    before = files()
    _audit(world, chain)
    assert files() == before


# ================================================================================== D8: isolation
def test_isolation_across_every_use(world, chain):
    w = world
    train, final = chain["populations"]
    dev = w.pop("development_validation", "development_validation", "P2")
    group = {t: s.revised_subject.leakage_group_id for t, s in w.by_trace.items()}
    base = dict(role_manifest=w.role_manifest, populations=[train, dev, final], exposure=w.exposure.groups,
                sae_selections=chain["sae_selections"], group_of_trace=group,
                fitted=[("normalization", train.population_id)])
    r = audit_isolation(**base)
    assert r.isolated, r.text()                                          # training + SAE reuse is authorized
    assert "recall" in r.limitation

    def broken(rule, **over):
        r = audit_isolation(**{**base, **over})
        assert any(p.rule == rule for p in r.problems), (rule, r.text())

    g_train, g_final = group[train.members[0].trace_id], group[final.members[0].trace_id]
    broken("role_isolation", extra_uses={"training": [g_final]})
    broken("role_isolation", extra_uses={"independent_confirmation": [g_train]})
    broken("fitted_outside_training", fitted=[("direction", final.population_id)])
    broken("fitted_on_evaluation_group", extra_uses={"natural_final_evaluation": [g_train]})
    exp = dict(w.exposure.groups)
    broken("lifecycle_isolation", exposure={**exp, g_final: {"judge_development"}})    # exposed to development
    broken("lifecycle_isolation", exposure={**exp, g_train: {"independent_acceptance"}})
    broken("lifecycle_isolation", exposure={**exp, g_train: {"never_heard_of"}})
    broken("unknown_lifecycle", exposure={g: v for g, v in exp.items() if g != g_train})
    broken("population_substitution", role_manifest=w.role_manifest.model_copy(
        update={"manifest_id": "rolemf_" + "0" * 24}))
    broken("unknown_group", group_of_trace={})
    prot = next(a.leakage_group_id for a in w.role_manifest.assignments if a.protected)
    broken("protected_group", extra_uses={"training": [prot]})
    # judge development data may be reused for classifier training (D-161) but never for final evaluation
    dev_reuse = {**base, "sae_selections": (), "exposure": {**exp, g_train: {"judge_development"}}}
    assert audit_isolation(**dev_reuse).isolated


def test_the_balanced_evaluation_is_nested_frozen_and_never_a_replication(world, chain):
    w = world
    final = chain["populations"][1]
    eligs = [e for e in w.eligs.values() if e.research_role == "natural_final_evaluation"]
    quotas = {"successful_correction": 1, "directly_correct": 1}
    policy = freeze_balanced_policy(parent_manifest=w.role_manifest, parent_population=final, quotas=quotas,
                                    label_source="fixture", seed=3, policy_id="m8", policy_version="1",
                                    provenance=PROV)
    draw = lambda **kw: balanced_final_evaluation(policy, final, eligs, provenance=PROV,     # noqa: E731
                                                  parent_manifest=w.role_manifest, lifecycle_exposure=w.exposure,
                                                  **{"quotas": quotas, **kw})[1]
    bal = draw()
    assert draw().membership_sha256 == bal.membership_sha256
    with pytest.raises(PopulationRefused, match="differs from the one frozen"):
        draw(quotas={"successful_correction": 2, "directly_correct": 1})
    r = audit_isolation(role_manifest=w.role_manifest, populations=[final, bal], exposure=w.exposure.groups)
    assert r.isolated and r.nested[0]["independent"] is False and r.nested[0]["shared_groups"] == len(bal.members)
    assert "not an independent replication" in r.text()
    alone = audit_isolation(role_manifest=w.role_manifest, populations=[bal], exposure=w.exposure.groups)
    assert any(p.rule == "nested_evaluation" for p in alone.problems)
