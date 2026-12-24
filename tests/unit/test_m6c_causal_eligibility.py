"""M6-C: prefix-only causal boundaries, P1-P5 eligibility with storage availability, research populations, nested
balanced evaluation and the natural SAE reservoir (offline; scripted traces, tiny tokenizer)."""

from __future__ import annotations

import random
from datetime import datetime, timezone
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

from selfcorr.annotation.causal_boundaries import (causal_boundary_anchor_set, detect_boundaries,
                                                   every_token_anchor_set, fixed_interval_anchor_set,
                                                   full_sequence_positions)
from selfcorr.annotation.judges import ScriptedJudgeBackend
from selfcorr.annotation.labels import load_label_config
from selfcorr.annotation.pipeline import AnnotationContext
from selfcorr.annotation.revised import (AnnotationHistoryStore, AnnotationItem, accepted_subject, annotate_accepted,
                                         select_authoritative, selected_annotation, selected_binding)
from selfcorr.contracts.causal_positions import AnchorSetRecord
from selfcorr.contracts.positions import PositionSet
from selfcorr.contracts.research import PolicyRef
from selfcorr.errors import ConfigError
from selfcorr.generation.models import tiny_tokenizer
from selfcorr.generation.natural import run_collection
from selfcorr.research.eligibility import TERMINATION_CONVENTION_V1, task_eligibility
from selfcorr.research.populations import (PopulationRefused, balanced_final_evaluation, freeze_balanced_policy,
                                           natural_population)
from selfcorr.research.reservoir import Reservoir, build_reservoir
from selfcorr.testing.annotation_fixtures import MOCK_CORRECT, judge_json, run_config

if find_spec("numpy"):  # reached through the dedup engine: tests that use these ask for needs_numpy
    import selfcorr.testing.generation_fixtures as gf
    from selfcorr.testing import m6_fixtures as mf

LAYERS = [0, 2]
CFG = {"derivation_version": "probe-label-derivation-v2", "anchors": {"kind": "segment_end"},
       "tasks": [{"task": "P1", "horizons_tokens": [64]}, {"task": "P2"},
                 {"task": "P3", "horizons_tokens": [64], "include_suspicion": False},
                 {"task": "P4", "horizons_tokens": [64]}, {"task": "P5", "horizons_tokens": [64]}],
       "include_incomplete_traces": True}


@pytest.fixture(scope="module")
def tok(needs_models):
    return tiny_tokenizer()


@pytest.fixture(scope="module")
def ad(tok):
    return mf.adapter_for(tok)


def _ids(tok, text):
    return list(tok.encode(text, add_special_tokens=False))


def _det(tok, ad, text, processed=None):
    ids = _ids(tok, text)
    return ids, detect_boundaries(ids, text, ad, processed_generated_tokens=len(ids) if processed is None
                                  else processed)


# ------------------------------------------------------------------------------------------------ detector


def test_boundary_established_at_confirming_token_never_backdated(tok, ad):
    text = "First 3 + 4 = 8.\n\nWait, that is wrong. Then 7! Done? Yes</think>Answer"
    ids, r = _det(tok, ad, text)
    assert r.status == "verified" and r.workload["tokens_processed"] == len(ids)
    for e in r.events:                                         # the anchor token CONTAINS the confirming char
        before = tok.decode(ids[:e.token], clean_up_tokenization_spaces=False)
        upto = tok.decode(ids[:e.token + 1], clean_up_tokenization_spaces=False)
        assert len(before) <= e.char < len(upto)
    rules = [e.rule for e in r.events]
    assert rules.count("paragraph") == 1 and "think_close" in rules and rules.count("sentence") >= 4


def test_prefix_invariance_no_future_dependence(tok, ad):
    text = "Let x = 2.5. Then $a. b$ is math. 1. Item one.\n2. e.g. here.\n\nAnd so on! Fine?"
    ids, full = _det(tok, ad, text)
    for k in range(len(ids) + 1):
        pre_text = tok.decode(ids[:k], clean_up_tokenization_spaces=False)
        r = detect_boundaries(ids[:k], pre_text, ad, processed_generated_tokens=k)
        if r.status != "verified":                             # a split multi-byte char: never guessed
            continue
        assert r.anchors == [a for a in full.anchors if a < k]


def test_math_enumeration_and_abbreviation_suppression(tok, ad):
    _, r = _det(tok, ad, "Compute $3.5. x$ and \\(a. b\\) now")
    assert r.anchors == [] and not r.events
    _, r = _det(tok, ad, "1. first\n12. second e.g. more")
    assert not r.events and {e.rule for e in r.suppressed} == {"sentence_suppressed_enumeration",
                                                               "sentence_suppressed_abbreviation"}


def test_multibyte_utf8_and_unprocessed_terminal_token(tok, ad):
    text = "Café é. Next"
    ids, r = _det(tok, ad, text)
    assert r.status == "verified" and len(ids) > len(text)          # multi-byte characters span tokens
    (e,) = r.events
    assert text[e.char - 1] == "." and e.token == len(tok.encode("Café é.", add_special_tokens=False))
    text2 = "One. Two."
    ids2 = _ids(tok, text2) + _ids(tok, " ")
    r2 = detect_boundaries(ids2, text2 + " ", ad, processed_generated_tokens=len(ids2) - 1)
    assert r2.excluded_unprocessed == [len(ids2) - 1] and len(ids2) - 1 not in r2.anchors


def test_alignment_mismatch_abstains(tok, ad):
    ids = _ids(tok, "One. Two. Three.")
    r = detect_boundaries(ids, "One. Two. Three!", ad, processed_generated_tokens=len(ids))
    assert r.status == "alignment_unverified" and r.anchors == []
    assert detect_boundaries(ids, "x", None, processed_generated_tokens=3).status == "alignment_unverified"
    assert detect_boundaries(ids, "x", ad, processed_generated_tokens=None).status == "processed_tokens_unknown"


@pytest.fixture(scope="module")
def world(tmp_path_factory, tok, ad):
    root = tmp_path_factory.mktemp("m6c")
    pool = gf.fixture_pool(root / "pool")
    auth, env, ex, store, asg = mf.scripted_collection(root / "auth", pool, tok)
    assert run_collection(store, env, asg).accepted == len(asg)
    subs = [accepted_subject(store, a, pool, render=env.render) for a in asg]
    hist = AnnotationHistoryStore(root / "ann")
    evs, rels = mf.correction_events()
    backend = ScriptedJudgeBackend({s.trace_id: judge_json(evs, rels) if mf.TEXT_CORRECTION in s.generated_text
                                    else judge_json() for s in subs})
    annotate_accepted(hist, [AnnotationItem(s, AnnotationContext(s.problem_text, MOCK_CORRECT)) for s in subs],
                      config=run_config(), backend=backend, provenance=mf.PROV, adapter=ad)
    sel = select_authoritative(hist, [s.trace_id for s in subs], acceptance=mf.FIXTURE_ACCEPTANCE, release_label="m6c", provenance=mf.PROV)
    anchors = {s.trace_id: causal_boundary_anchor_set(s, trace_sha256=s.revised_subject.trace_sha256, adapter=ad)
               for s in subs}
    yield SimpleNamespace(root=root, pool=pool, env=env, asg=asg, subs=subs, hist=hist, sel=sel, anchors=anchors)
    hist.close()                                             # release the module's SQLite connection


def _full_availability(s, layers=LAYERS):
    P = len(s.prompt_token_ids)
    span = PositionSet.span(P, P + s.processed_generated_tokens)
    return mf.Availability(s.trace_id, {L: span for L in layers})


def _elig(world, s, **kw):
    kw.setdefault("verification", _full_availability(s))
    ver = kw["verification"]
    if ver is not None and "storage_record" not in kw:      # M6.1: capture evidence of the same synthetic artifact
        kw["storage_record"] = ver.storage_record(s, captured=_full_availability(s).stored)
    if isinstance(ver, mf.Availability):                    # M6.2 (D-272): its real synthetic checkpoint
        kw["verification"] = ver.verification(s)
    return task_eligibility(subject=s, anchor_set=world.anchors[s.trace_id], label_config=load_label_config(CFG),
                            provenance=mf.PROV, **selected_binding(world.hist, world.sel, s.trace_id),
                            required_layers=LAYERS, **kw)


def test_anchor_set_records_and_selectors(world):
    s = world.subs[0]
    a = world.anchors[s.trace_id]
    assert a.status == "verified" and not a.anchors.is_empty and a.anchors.max < s.processed_generated_tokens
    assert a.excluded_emitted_unprocessed.positions() == list(range(s.processed_generated_tokens,
                                                                     s.generation_length))
    assert full_sequence_positions(a).ranges[0][0] == a.anchors.ranges[0][0] + len(s.prompt_token_ids)
    fi = fixed_interval_anchor_set(s, trace_sha256=s.revised_subject.trace_sha256, interval=8)
    ev = every_token_anchor_set(s, trace_sha256=s.revised_subject.trace_sha256)
    assert fi.anchors.positions() == list(range(7, s.processed_generated_tokens, 8))
    assert ev.anchors.count == s.processed_generated_tokens
    with pytest.raises(ValueError, match="p < processed_generated_tokens"):
        AnchorSetRecord.model_validate({**a.model_dump(mode="json"),
                                        "anchors": {"ranges": [[s.generation_length - 1, s.generation_length]]},
                                        "excluded_emitted_unprocessed": {"ranges": []}})


def test_eligibility_primary_labels_and_storage_intersection(world):
    s = next(x for x in world.subs if mf.TEXT_CORRECTION in x.generated_text)
    e = _elig(world, s)
    assert e.scope == "primary" and e.quota_class == "successful_correction"
    assert e.cell("P2").positive.count >= 1 and e.cell("P3", 64).positive.count >= 1
    anchors = world.anchors[s.trace_id].anchors
    for c in e.cells:
        states = PositionSet.empty()
        for st in ("positive", "negative", "censored", "ineligible", "uncertain", "unresolved",
                   "activation_unavailable"):
            states = states.union(getattr(c, st))
        assert states == anchors                                # every causal anchor, exactly one state
    # remove ONE anchor's activation in ONE required layer: it becomes unavailable, never negative
    P = len(s.prompt_token_ids)
    first = anchors.positions()[0]
    av = _full_availability(s)
    av.stored[2] = av.stored[2].difference(PositionSet.of([P + first]))
    e2 = _elig(world, s, verification=av)
    assert e2.scope == "auxiliary_partial" and "lack an original activation" in e2.reason
    for c in e2.cells:
        assert first in c.activation_unavailable and first not in c.negative and first not in c.positive


def test_pending_semantic_and_termination_convention(world, ad):
    s = world.subs[1]
    p = task_eligibility(subject=s, anchor_set=world.anchors[s.trace_id], label_config=load_label_config(CFG),
                         provenance=mf.PROV, pending=True, required_layers=LAYERS)
    assert p.scope == "pending_annotation" and not p.cells
    with pytest.raises(ConfigError, match="owner decision"):
        _elig(world, s, termination_convention=PolicyRef(policy_id="x", policy_version="1", provisional=True))
    with pytest.raises(ConfigError, match="explicitly"):
        task_eligibility(subject=s, anchor_set=world.anchors[s.trace_id], label_config=load_label_config(CFG),
                         provenance=mf.PROV, required_layers=[])
    assert TERMINATION_CONVENTION_V1.provisional


def test_full_horizon_only_alternative_censors_naturally_closed_windows(world):
    from selfcorr.research.eligibility import TERMINATION_FULL_HORIZON_ONLY
    s = next(x for x in world.subs if mf.TEXT_DIRECT in x.generated_text)
    rec = _elig(world, s)
    alt = _elig(world, s, termination_convention=TERMINATION_FULL_HORIZON_ONLY)
    ls = __import__("selfcorr.annotation.labels", fromlist=["x"]).derive_labels(
        selected_annotation(world.hist, world.sel, s.trace_id),
        load_label_config(CFG).model_copy(update={"anchors": __import__("selfcorr.annotation.labels", fromlist=["x"])
                                                  .AnchorPolicy(kind="explicit", positions=world.anchors[
                                                      s.trace_id].anchors.positions())}), mf.PROV,
        group_id=s.revised_subject.leakage_group_id)
    closed = {(c.task, c.horizon_tokens, c.activation_token) for c in ls.candidates
              if c.state == "negative" and c.window_status == "closed_by_natural_termination"}
    assert closed                                              # the recommended convention keeps them negative
    for t, h, p in closed:
        assert p in rec.cell(t, h).negative and p in alt.cell(t, h).censored and p not in alt.cell(t, h).negative
    assert alt.eligibility_id != rec.eligibility_id


def _all_eligibility(world):
    return [_elig(world, s) for s in world.subs]


def test_populations_fail_closed_on_roles(world):
    els = _all_eligibility(world)
    train = [e for e in els if e.research_role == "training"]
    nfe = [e for e in els if e.research_role == "natural_final_evaluation"]
    rm = mf.role_manifest(world.root / "pool")
    fx = lambda exp=None: mf.fixture_exposure(world.root / "pool", exp)            # noqa: E731
    kw = dict(role_manifest_id=rm.manifest_id, dedup_release_id=rm.dedup_release_id, provenance=mf.PROV,
              lifecycle_exposure=fx())
    pop = natural_population("natural_training", train, task="P2", **kw)
    assert pop.policy.params["lifecycle_basis"] == "unvalidated_fixture_assertion"
    assert {m.trace_id for m in pop.members} == {e.trace_id for e in train}
    with pytest.raises(PopulationRefused, match="admits roles"):
        natural_population("natural_final_evaluation", els, **kw)
    with pytest.raises(PopulationRefused, match="admits roles"):
        natural_population("natural_training", nfe, **kw)
    with pytest.raises(ConfigError, match="oversampling policy"):
        natural_population("oversampled_training", train, **kw)
    tb = natural_population("trace_balanced_training", train, **kw)
    assert all(m.weight == 1.0 for m in tb.members)
    # D-161 lifecycle compatibility from authoritative partition evidence (group-level, fail closed)
    acc = {train[0].leakage_group_id: {"independent_acceptance"}}
    with pytest.raises(PopulationRefused, match="judge-acceptance groups stay protected"):
        natural_population("natural_training", train, **{**kw, "lifecycle_exposure": fx(acc)})
    dev = {nfe[0].leakage_group_id: {"judge_development"}}
    with pytest.raises(PopulationRefused, match="never enters independent final evaluation"):
        natural_population("natural_final_evaluation", nfe, **{**kw, "lifecycle_exposure": fx(dev)})
    natural_population("natural_training", train, **{**kw, "lifecycle_exposure": fx({train[0].leakage_group_id:
                                                                                       {"judge_development"}})})
    with pytest.raises(PopulationRefused, match="fail closed"):
        natural_population("natural_training", train, **{**kw, "lifecycle_exposure": fx({train[0].leakage_group_id:
                                                                                           {"new_role"}})})
    with pytest.raises(PopulationRefused, match="bare mapping"):          # M6.1: no unbound exposure mapping
        natural_population("natural_training", train, **{**kw, "lifecycle_exposure": {}})


def test_balanced_final_evaluation_is_nested_and_policy_frozen_first(world):
    els = _all_eligibility(world)
    nfe = [e for e in els if e.research_role == "natural_final_evaluation"]
    rm = mf.role_manifest(world.root / "pool")
    ex = mf.fixture_exposure(world.root / "pool")
    kw = dict(role_manifest_id=rm.manifest_id, dedup_release_id=rm.dedup_release_id, provenance=mf.PROV,
              lifecycle_exposure=ex)
    parent = natural_population("natural_final_evaluation", nfe, **kw)
    t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
    classes = sorted({e.quota_class for e in nfe})
    fz = dict(parent_manifest=rm, parent_population=parent, label_source="rubric-v1/annsel", seed=11,
              policy_id="bfe", policy_version="v1", provenance=mf.PROV, frozen_at=t0)
    with pytest.raises(ConfigError, match="quotas must be supplied"):      # M6.1: quotas are frozen first
        freeze_balanced_policy(quotas={}, **fz)
    stage = freeze_balanced_policy(quotas={classes[0]: 1}, **fz)
    derived, rec = balanced_final_evaluation(stage, parent, nfe, parent_manifest=rm, quotas={classes[0]: 1},
                                             provenance=mf.PROV, frozen_at=t0, lifecycle_exposure=ex)
    assert rec.kind == "balanced_final_evaluation" and rec.independent_of_parent is False
    assert {m.trace_id for m in rec.members} <= {m.trace_id for m in parent.members}
    assert derived.stage == "membership_frozen" and rec.derived_population_id == derived.population_id
    assert "classifier" not in " ".join(derived.selection_policy.selection_inputs)
    again = balanced_final_evaluation(stage, parent, list(reversed(nfe)), parent_manifest=rm,
                                      quotas={classes[0]: 1}, provenance=mf.PROV, frozen_at=t0, lifecycle_exposure=ex)
    assert again[1].membership_sha256 == rec.membership_sha256       # deterministic, order-independent
    with pytest.raises(PopulationRefused):
        balanced_final_evaluation(stage, natural_population("natural_training", [e for e in els
                                  if e.research_role == "training"], **kw), nfe, parent_manifest=rm,
                                  quotas={classes[0]: 1}, provenance=mf.PROV, lifecycle_exposure=ex)


# ------------------------------------------------------------------------------------------------ reservoir


def _cands(n_traces=30, seed=0):
    rnd = random.Random(seed)
    return [(f"rtrace_{i:024x}", PositionSet.of(rnd.sample(range(500), rnd.randint(1, 60)))) for i in range(n_traces)]


@pytest.mark.parametrize("variant", ["token_uniform_bottom_k", "trace_balanced_es"])
def test_reservoir_is_order_and_batch_independent(variant):
    c = _cands()
    a = Reservoir(50, "salt-1", variant)
    for t, ps in c:
        a.offer_trace(t, ps)
    b = Reservoir(50, "salt-1", variant)
    rev = list(reversed(c))
    for t, ps in rev[:10] + rev[10:] + rev[:5]:                  # different order, a resumed batch re-offered
        b.offer_trace(t, ps)
    assert a.entries() == b.entries() and len(a.entries()) == 50
    assert len(a._heap) <= 50 and len(a._members) <= 50              # O(capacity) state


def test_trace_balanced_reservoir_reduces_long_trace_dominance():
    c = [("rtrace_" + "a" * 24, PositionSet.span(0, 5000))] + \
        [(f"rtrace_{i:024x}", PositionSet.span(0, 5)) for i in range(100)]
    share = {}
    for v in ("token_uniform_bottom_k", "trace_balanced_es"):
        r = Reservoir(200, "s", v)
        for t, ps in c:
            r.offer_trace(t, ps)
        share[v] = sum(1 for e in r.entries() if e.trace_id == "rtrace_" + "a" * 24) / 200
    assert share["token_uniform_bottom_k"] > 0.8 and share["trace_balanced_es"] < 0.2


def test_reservoir_frame_is_annotation_free_training_only_and_reports_missingness(world):
    from selfcorr.research.reservoir import frame_item
    asg = {a.assignment_id: a for a in world.asg}
    fi = lambda s, src: frame_item(s, src.verification(s) if isinstance(src, mf.Availability) else src,  # noqa
                                   LAYERS, assignment=asg[s.revised_subject.collection_assignment_id])  # M6.2
    train = [s for s in world.subs if s.revised_subject.research_role == "training"]
    frame = [fi(s, _full_availability(s)) for s in train]
    P0 = len(train[0].prompt_token_ids)
    partial = _full_availability(train[0])
    partial.stored[2] = partial.stored[2].difference(PositionSet.span(P0, P0 + 5))   # 5 unavailable positions
    frame[0] = fi(train[0], partial)
    # M6.1 correction (D-267): M6 APPENDED a second, conflicting item for train[1] (no storage evidence) while its
    # fully available item stayed in the frame - two contradictory availability claims for one trace, which M6
    # silently summed into the denominator. The intended scenario is a trace WITHOUT storage evidence, so train[1]'s
    # item is REPLACED; the conflicting duplicate is now refused (tested in test_m6_1_corrections).
    frame[1] = fi(train[1], None)                                                    # no storage evidence at all
    ex = mf.fixture_exposure(world.root / "pool")
    fd = mf.frame_definition(world.root / "pool", world.env.protocol.protocol_id, LAYERS, frame="available_positions")
    kw = dict(layers=LAYERS, provenance=mf.PROV, lifecycle_exposure=ex, definition=fd)
    rec = build_reservoir(frame, capacity=20, salt="m6", **kw)
    assert rec.source_roles == ["training"] and len(rec.entries) == 20 and rec.frame_traces == len(train)
    assert rec.unavailable_positions == 5 + train[1].processed_generated_tokens
    assert rec.traces_without_available_positions == [train[1].trace_id]
    frame_n = sum(f.available.count for f in frame)
    assert rec.inclusion_probability == pytest.approx(20 / frame_n)
    P = {s.trace_id: s for s in train}
    assert all(e.position < P[e.trace_id].processed_generated_tokens for e in rec.entries)
    assert not any(e.trace_id == train[0].trace_id and e.position < 5 for e in rec.entries)   # never substituted
    again = build_reservoir(list(reversed(frame)), capacity=20, salt="m6", **kw)
    assert again.entries == rec.entries and again.frame_sha256 == rec.frame_sha256
    nfe = [s for s in world.subs if s.revised_subject.research_role == "natural_final_evaluation"]
    with pytest.raises(ConfigError, match="training-only natural frame"):
        build_reservoir([fi(nfe[0], _full_availability(nfe[0]))], capacity=5, salt="m6", **kw)
    with pytest.raises(PopulationRefused, match="judge-acceptance"):
        build_reservoir(frame, capacity=5, salt="m6", **{**kw, "lifecycle_exposure": mf.fixture_exposure(
            world.root / "pool", {train[0].revised_subject.leakage_group_id: {"independent_acceptance"}})})
    with pytest.raises(ConfigError, match="no defaults"):
        build_reservoir(frame, capacity=0, salt="", **kw)



def test_shifted_coordinates_and_missing_originals_never_replaced(world):
    s = next(x for x in world.subs if mf.TEXT_CORRECTION in x.generated_text)
    fake = SimpleNamespace(trace_id=s.trace_id, storage_record_id="astor_" + "1" * 24, storage_status="complete",
                           prompt_token_count=len(s.prompt_token_ids) + 1,
                           processed_generated_tokens=s.processed_generated_tokens, layers=[])
    with pytest.raises(ConfigError, match="shifted activation coordinates"):
        _elig(world, s, verification=None, storage_record=fake)
    none = _elig(world, s, verification=None)                       # no storage evidence: replay never substitutes
    assert none.scope == "auxiliary_partial" and "no storage evidence" in none.reason
    for c in none.cells:
        assert c.positive.is_empty and c.negative.is_empty and c.activation_unavailable == world.anchors[
            s.trace_id].anchors


@pytest.mark.parametrize("chunk", [1, 2, 3, 7])
def test_chunked_processing_equals_one_pass(tok, ad, chunk):
    from selfcorr.annotation.causal_boundaries import PrefixBoundaryDetector
    text = "First step. Second step!\n\nThird: 3.14 and e.g. pi. Done?</think> Answer."
    ids, full = _det(tok, ad, text)
    d = PrefixBoundaryDetector(ad)
    seen = []
    for i in range(0, len(ids), chunk):                      # a processing chunk boundary every `chunk` tokens
        for t in ids[i:i + chunk]:
            seen += [e.token for e in d.feed(t)]
        assert seen == [a for a in full.anchors if a < i + len(ids[i:i + chunk])]
    assert seen == full.anchors and d.finish_text() == text


def test_think_close_duplicated_quotes_and_ambiguous_dots(tok, ad):
    text = "Wait, Wait, 3.5 is it... maybe</think>Wait, Wait, done"
    ids, r = _det(tok, ad, text)
    kinds = [e.rule for e in r.events]
    assert kinds.count("think_close") == 1
    close = next(e for e in r.events if e.rule == "think_close")
    assert text[:close.char + 1].endswith("</think>")
    assert not any(text[e.char] == "." and text[e.char - 1].isdigit() and text[e.char + 1:e.char + 2].isdigit()
                   for e in r.events)                        # 3.5 is never a sentence end
    dots = [e for e in r.events if text[e.char] == "."]
    assert len(dots) <= 1                                    # an ellipsis is at most one boundary, at its end
    # identical quoted fragments occur twice; each event is located by its own token position, never conflated
    assert len({e.token for e in r.events}) == len(r.events)
