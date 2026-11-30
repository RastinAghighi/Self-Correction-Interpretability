"""Stage 5C eligibility roles: natural discovery, primary probe training, original ids, annotation alignment,
technical replay and supplementary intervention analysis are evaluated separately."""

from __future__ import annotations

import pytest

from selfcorr.annotation.eligibility import activation_eligibility, eligibility_profile
from selfcorr.annotation.external import AdapterContext, processbench
from selfcorr.annotation.sources import external_source, intervention_source, natural_source
from selfcorr.contracts.reasoning_source import InterventionProvenance
from selfcorr.errors import SchemaError
from selfcorr.testing import external_fixtures as xf
from selfcorr.testing.annotation_fixtures import annotate_text, ev, provenance_record, q, rel, synthetic_trace, toy_vocab

V = toy_vocab()
TEXT = "We compute 3 + 4 = 8. Wait, 3 + 4 = 7, not 8. So the answer is 7."
PIN = "a" * 40
EVENTS = ([ev("e1", "original_error", q(0, "3 + 4 = 8")), ev("a1", "correction_attempt", q(1, "3 + 4 = 7")),
           ev("o1", "successful_direct_repair", q(1, "3 + 4 = 7, not 8."))],
          [rel("a1", "e1", "attempts_repair"), rel("o1", "e1", "outcome_of"), rel("o1", "a1", "realized_by")])


def _pinned(tmp_path, backend="hf_transformers"):
    """A trace with pinned revisions from a (pretend) real backend, still in the test namespace."""
    res, trace = annotate_text(TEXT, *EVENTS, raw_root=tmp_path, vocab=V)
    from selfcorr.testing import builders as b

    pinned = b.make_trace(**{**trace.model_dump(exclude={"trace_id"}), "model_revision": PIN, "tokenizer_revision": PIN,
                             "backend": backend, "synthetic_fixture_id": None,
                             "provenance": {**trace.provenance.model_dump(mode="json")}})
    return res.record, trace, pinned


def _iv(trace, **over):
    pre = len(V.encode(TEXT[:22]))
    n = len(V.encode("Wait,"))
    data = dict(intervention_id="iv1", condition="periodic_insertion", method="insert_wait",
                inserted_spans=[{"char_start": 22, "char_end": 27}],
                inserted_token_spans=[{"token_start": pre, "token_end": pre + n,
                                       "token_ids": trace.generated_token_ids[pre:pre + n]}],
                generation_budget_tokens=4096, frequency={"every_n_tokens": 16}, implementation_revision="b" * 40,
                model_revision=trace.model_revision, tokenizer_revision=trace.tokenizer_revision)
    data.update(over)
    return InterventionProvenance(**data)


def test_natural_trace_roles(tmp_path):
    ann, trace, pinned = _pinned(tmp_path)
    prof = eligibility_profile(natural_source(trace), trace=trace, annotation=ann)
    assert prof["natural_discovery_population"].status == "eligible"
    assert prof["primary_probe_training"].status == "eligible"
    assert prof["annotation_token_alignment"].status == "eligible" and prof["original_token_ids"].status == "eligible"
    assert prof["technical_activation_replay"].status == "ineligible"            # unpinned scripted fixture
    assert prof["supplementary_intervention"].status == "not_applicable"
    p2 = eligibility_profile(natural_source(pinned), trace=pinned)
    assert p2["technical_activation_replay"].status == "pending_validation"     # replay parity not established
    assert eligibility_profile(natural_source(pinned), trace=pinned, replay_validated=True)[
        "technical_activation_replay"].status == "eligible"
    assert p2["primary_probe_training"].status == "ineligible"                   # no annotation


def test_intervention_traces_are_excluded_from_primary_roles_but_not_from_supplementary_analysis(tmp_path):
    ann, trace, pinned = _pinned(tmp_path)
    src = intervention_source(pinned, _iv(pinned))
    prof = eligibility_profile(src, trace=pinned, annotation=ann.model_copy(update={"trace_id": pinned.trace_id}))
    assert prof["natural_discovery_population"].status == "ineligible"
    assert prof["primary_probe_training"].status == "ineligible" and "future" in prof["primary_probe_training"].reasons[0]
    assert prof["supplementary_intervention"].status == "pending_validation"
    assert eligibility_profile(src, trace=pinned, replay_validated=True)["supplementary_intervention"].status == "eligible"
    assert not activation_eligibility(ann, intervention_source(trace, _iv(trace))).eligible
    # incomplete or inconsistent intervention metadata blocks supplementary analysis, with reasons
    bad = eligibility_profile(intervention_source(pinned, _iv(pinned, model_revision="c" * 40,
                                                              implementation_revision=None)), trace=pinned)
    reasons = " ".join(bad["supplementary_intervention"].reasons)
    assert bad["supplementary_intervention"].status == "ineligible" and "provenance does not match" in reasons \
        and "implementation revision" in reasons
    wrong_ids = _iv(pinned).model_dump()
    wrong_ids["inserted_token_spans"][0]["token_ids"] = [0] * len(wrong_ids["inserted_token_spans"][0]["token_ids"])
    bad2 = eligibility_profile(intervention_source(pinned, InterventionProvenance(**wrong_ids)), trace=pinned)
    assert any("differ from the stored ids" in r for r in bad2["supplementary_intervention"].reasons)


def test_external_records_are_ineligible_for_original_generation_roles(tmp_path):
    (rec,) = list(processbench.iter_records(AdapterContext.create(provenance_record()),
                                            xf.write_json(tmp_path / "m.json", xf.processbench_rows()[:1]), "math"))
    prof = eligibility_profile(external_source(rec))
    for role in ("natural_discovery_population", "primary_probe_training", "original_token_ids",
                 "annotation_token_alignment", "technical_activation_replay"):
        assert prof[role].status == "ineligible", role
    assert prof["supplementary_intervention"].status == "not_applicable"


def test_source_and_trace_must_match(tmp_path):
    ann, trace, pinned = _pinned(tmp_path)
    with pytest.raises(SchemaError, match="different trace"):
        eligibility_profile(natural_source(trace), trace=pinned)
