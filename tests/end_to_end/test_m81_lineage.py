"""M8.1 C7.2 and workflow F: exhaustive membership derived from genuine M6-M7 evidence (D-352)."""

from __future__ import annotations

import pytest

pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.downstream import observations as O
from selfcorr.generation.models import tiny_tokenizer
from selfcorr.testing import m7_fixtures as m7
from selfcorr.testing import m8_fixtures as F
from selfcorr.validation.lineage import audit_lineage


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    w = F.integrated_world(tmp_path_factory.mktemp("m81"), tiny_tokenizer())
    pop = w.pop("natural_training", "training", "P2")
    return w, pop, m7.observations_for(w, pop)


def rebuilt(obs, observations, **over):
    """An internally CONSISTENT set of ``observations``: every digest, count and identity is computed again."""
    md = {(o.trace_id, o.generated_position): m for o, m in zip(obs.observations, obs.metadata)}
    any_ = obs.metadata[0]
    meta = [md.get((o.trace_id, o.generated_position), any_).model_copy(update={"observation_id": o.observation_id})
            for o in observations]
    d = {f: getattr(obs, f) for f in type(obs).model_fields if f not in ("schema_name", "schema_version")}
    d.update(observations=list(observations), metadata=meta, **over)
    d["membership_sha256"] = O.membership_digest([o.observation_id for o in observations])
    d["observations_sha256"] = O.observations_digest(observations)
    d["counts"] = {**obs.counts, "observations": len(observations), "positives": sum(o.label for o in observations),
                   "negatives": sum(1 - o.label for o in observations), "traces": len({o.trace_id for o in observations})}
    d["observation_set_id"] = O.observation_set_id_of(d)
    return O.ObservationSet(**d)


def edited(o, **over):
    d = {**o.model_dump(), **over}
    d["observation_id"] = O.observation_id(d)
    return O.ScientificObservation(**d)


def audit(w, pop, s, **over):
    return audit_lineage(F.lineage_bundle(w, **{**dict(populations=[pop], observation_sets=[s]), **over}),
                         max_records=100_000)


def expected_by_hand(w, pop):
    """From the stories' hand-marked spans, not from an eligibility record or a builder."""
    out = set()
    for m in pop.members:
        for p in range(w.by_trace[m.trace_id].processed_generated_tokens):
            s = F.oracle(w.story[m.trace_id], "P2", p, None)
            if s in ("positive", "negative"):
                out.add((m.trace_id, p, int(s == "positive")))
    return out


def test_a_complete_set_is_established_as_exhaustive(world):
    w, pop, obs = world
    r = audit(w, pop, obs)
    assert r.clean and r.exhaustive_membership_established, r.text()
    hand = expected_by_hand(w, pop)
    assert r.membership[0].expected == len(hand) == len(obs.observations)
    assert {(o.trace_id, o.generated_position, o.label) for o in obs.observations} == hand


def test_consistent_but_wrong_membership_is_found(world):
    w, pop, obs = world
    all_, mid = obs.observations, obs.observations[len(obs.observations) // 2]

    def found(kind, observations, **over):
        r = audit(w, pop, rebuilt(obs, observations, **over))
        assert kind in {p.kind for p in r.problems if p.section == "observation_sets"}, r.text()
        assert not r.exhaustive_membership_established
        return " ".join(p.problem for p in r.problems)

    text = found("missing_member", [o for o in all_ if o is not mid])
    assert mid.trace_id in text and str(mid.generated_position) in text
    assert mid.trace_id in found("missing_member", [o for o in all_ if o.trace_id != mid.trace_id])
    swap = lambda new: [new if o is mid else o for o in all_]                                       # noqa: E731
    found("incompatible", swap(edited(mid, label=1 - mid.label, label_state="negative" if mid.label else "positive")))
    other = next(e.eligibility_id for t, e in w.eligs.items() if t != mid.trace_id)
    found("unexpected_member", swap(edited(mid, eligibility_id=other)))
    found("incompatible", swap(edited(mid, target_onset_token=(mid.target_onset_token or 0) + 1)))
    # a position whose label is not definite, presented as an observation
    for m in pop.members:
        cell = w.eligs[m.trace_id].cell("P2")
        free = [p for s in (cell.uncertain, cell.ineligible, cell.censored) for p in s.positions()]
        if free:
            t, p = next(o for o in all_ if o.trace_id == m.trace_id), free[0]
            extra = edited(t, generated_position=p, full_sequence_position=t.prompt_token_count + p)
            found("unexpected_member", sorted([*all_, extra], key=lambda o: (o.trace_id, o.generated_position)))
            break
    else:
        pytest.fail("the fixture has no indefinite position")


def test_a_set_of_another_task_or_horizon_is_not_this_population(world):
    w, pop, obs = world
    p4 = w.pop("natural_training", "training", "P4", F.H)
    other = m7.observations_for(w, p4)
    moved = [edited(o, population_id=pop.population_id) for o in other.observations]
    s = rebuilt(other, moved, population_id=pop.population_id, population_membership_sha256=pop.membership_sha256)
    r = audit(w, pop, s)
    assert {"incompatible"} <= r.kinds() and any("task" in p.problem for p in r.problems)
    assert audit(w, p4, other).exhaustive_membership_established


def test_matched_layers_keep_their_explicit_exclusions(world):
    w, pop, obs = world
    c = O.common_layer_coverage(obs, w.vers, [0, 1], provenance=F.PROV)
    assert audit(w, pop, obs, comparisons=[c]).clean
    # a verification that lacks layer 1 for one trace: its observations are explicit exclusions, and that is clean
    t = obs.observations[0].trace_id
    short = O.common_layer_coverage(obs, {k: v for k, v in w.vers.items() if k != t}, [0, 1], provenance=F.PROV)
    assert short.excluded and audit(w, pop, obs, comparisons=[short]).clean
    # an observation that silently disappears from both lists
    from selfcorr.storage.ids import artifact_id

    ids = c.common_ids[1:]
    d = {f: getattr(c, f) for f in type(c).model_fields if f not in ("schema_name", "schema_version")}
    sha = O.membership_digest(ids)
    d.update(common_ids=ids, common_membership_sha256=sha, intended_count=len(ids), comparison_id=artifact_id(
        "comparison_view", {"set": c.observation_set_id, "layers": c.layers, "common": sha}))
    r = audit(w, pop, obs, comparisons=[type(c)(**d)])
    assert any(p.section == "comparisons" and p.kind == "missing_member" for p in r.problems)


def test_a_partial_audit_says_what_it_did_not_establish(world):
    w, pop, obs = world
    r = audit(w, pop, obs, eligibilities=None)
    assert r.clean and not r.exhaustive_membership_established
    assert any("eligibilities not supplied" in u for u in r.membership[0].unestablished)
    r = audit(w, pop, obs, populations=None)
    assert r.clean and r.membership[0].expected is None and "NOT established" in r.text()
    r = audit(w, pop, obs, anchors=None, verifications=None)
    assert r.clean and len(r.membership[0].unestablished) == 2 and "every label" in " ".join(r.membership[0].established)
    # an omission is found although other sections are missing
    assert not audit(w, pop, rebuilt(obs, obs.observations[1:]), anchors=None, verifications=None).clean


def test_a_member_that_is_not_verified_is_reported(world):
    w, pop, obs = world
    from selfcorr.testing.m8_fixtures import lineage_bundle

    t = pop.members[0].trace_id
    v = w.vers[t]
    layers = [x.model_copy(update={"stored": type(x.stored).empty()}) for x in v.layers]
    bad = v.model_copy(update={"layers": layers})
    b = lineage_bundle(w, populations=[pop], observation_sets=[obs],
                       verifications=[bad, *(x for k, x in w.vers.items() if k != t)])
    r = audit_lineage(b, max_records=100_000)
    assert any("not verified in required layer" in p.problem for p in r.problems)
