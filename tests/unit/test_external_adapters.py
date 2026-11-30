"""Stage 5B external annotation adapters: schema conversion, provenance, missing/unannotated labels, first-error
labels without recovery, human vs automatic provenance, quota exclusion. Synthetic rows in the audited formats."""

from __future__ import annotations

import json

import pytest
import yaml

from selfcorr.annotation.external import AdapterContext, prm800k, processbench, reasoningflow, spare
from selfcorr.annotation.external.common import ExternalFormatError, problem_group_key
from selfcorr.annotation.sources import count_natural_quota, natural_source
from selfcorr.contracts.external_annotation import ExternalAnnotationRecord
from selfcorr.contracts.probe_labels import TracePopulation
from selfcorr.errors import ExternalResourceUnavailable, LeakageError, SchemaError
from selfcorr.testing import external_fixtures as xf
from selfcorr.testing.annotation_fixtures import provenance_record


@pytest.fixture
def ctx():
    return AdapterContext.create(provenance_record())


def _labels(rec):
    return {lab.label_id: lab for lab in rec.source_labels}


def _maps(rec, label_id):
    return [m for m in rec.label_mapping if m.source_label_id == label_id]


def test_config_records_code_and_data_separately(repo_root, registry):
    data = yaml.safe_load((repo_root / "configs/annotation/external_resources.yaml").read_text(encoding="utf-8"))
    assert data["schema_version"] == 2
    res = data["resources"]
    assert set(res) == {"prm800k", "processbench", "reasoningflow", "spare"}
    for name, r in res.items():
        assert r["counts_toward_quotas"] is False and name not in registry.datasets
        assert len(r["revision"]) == 40 and "license" in r["data"] and "redistribution" in r["data"]
    assert res["processbench"]["data"]["revision"] != res["processbench"]["revision"]   # Hub data vs GitHub code
    assert res["processbench"]["code_license"] == "none_declared"
    assert res["processbench"]["data"]["license"].startswith("Apache-2.0")
    assert res["spare"]["adapter"]["status"] == "unavailable" and res["spare"]["data"]["files"] == {}


def test_prm800k_phase2_preserves_steps_labels_and_unannotated_tail(ctx, tmp_path):
    path = xf.write_jsonl(tmp_path / "phase2_train.jsonl", [xf.prm800k_phase2_row()])
    (rec,) = list(prm800k.iter_records(ctx, path, "phase2_train"))
    assert isinstance(rec, ExternalAnnotationRecord)
    assert rec.subject_model_generated is False and rec.counts_toward_quotas is False
    assert rec.source.resource == "prm800k" and rec.source.data_revision == "7ecc794703b2877f63226f2477a49b34f9b25163"
    assert rec.source.record_locator == "line:1" and rec.annotation_method == "human" and rec.annotation_phase == "phase2"
    assert rec.license.code_license == "MIT" and rec.license.redistribution == "permitted_with_notice"
    assert [rec.segment_text(i) for i in range(3)] == xf.prm800k_phase2_row()["question"]["pre_generated_steps"]
    assert rec.join_separator == "\n" and rec.text_reconstruction == "joined_steps"
    labs = _labels(rec)
    assert labs["s0_c0_rating"].value == 1 and labs["s0_c0_rating"].segment_index == 0
    assert labs["s1_c0_rating"].value == -1 and labs["s1_c0_rating"].target == "segment"
    assert labs["s1_c1_rating"].target == "alternative_completion"   # non-chosen alternative preserved
    assert labs["s2_unannotated"].status == "unannotated" and labs["s2_unannotated"].value is None
    assert [a.text for a in rec.alternatives] == ["Then 2 + 12 = 14."]
    # -1 is an incorrect step, nothing more: partial mapping with explicit limitations, no recovery claims.
    targets = {m.target: m for m in _maps(rec, "s1_c0_rating")}
    assert set(targets) == {"step_invalid", "first_labelled_error_segment"}
    assert all(m.status == "partial" and any("original" in x for x in m.limitations) for m in targets.values())
    assert _maps(rec, "s2_unannotated")[0].status == "unmapped"          # never "valid" or "invalid"
    assert not any(m.target and ("recover" in m.target or "propagated" in m.target) for m in rec.label_mapping)
    assert rec.declared_protected_overlap == []
    assert rec.problem_group_key == problem_group_key("what is $2 + 3 \\cdot 4$?")


def test_prm800k_phase1_missing_flagged_and_human_written_steps(ctx, tmp_path):
    path = xf.write_jsonl(tmp_path / "p1.jsonl", [xf.prm800k_phase1_row()])
    (rec,) = list(prm800k.iter_records(ctx, path, "phase1_test"))
    labs = _labels(rec)
    assert labs["s0_c1_rating"].status == "missing" and labs["s0_c1_rating"].value is None
    assert labs["s0_c1_flagged"].status == "flagged"
    assert rec.segments[1].author == "human" and rec.segment_text(1) == "The answer is 5."
    assert _maps(rec, "s1_human")[0].status == "unsupported"
    assert rec.declared_protected_overlap == ["math500"]            # PRM800K test split = MATH-500 source
    assert any("labeller-written" in x for x in rec.mapping_limitations)


def test_processbench_first_error_without_recovery_and_no_error_case(ctx, tmp_path):
    path = xf.write_json(tmp_path / "math.json", xf.processbench_rows())
    err, ok = list(processbench.iter_records(ctx, path, "math"))
    assert err.source.source_record_id == "math-0" and err.source_model == "Synthetic-Generator-7B"
    assert err.source.data_repo.endswith("Qwen/ProcessBench") and err.license.code_license == "none_declared"
    assert err.join_separator == "\n\n" and err.segment_text(2).startswith("Wait")
    (m,) = _maps(err, "earliest_error")
    assert m.target == "earliest_error_segment" and m.status == "partial"
    assert any("recovery" in x for x in m.limitations)
    # The third paragraph visibly repairs the error, but ProcessBench says nothing about it: unannotated.
    assert processbench.prefix_validity(err) == ["valid", "invalid", "unannotated"]
    assert _maps(ok, "earliest_error")[0].target == "no_error_identified"
    assert processbench.prefix_validity(ok) == ["valid", "valid"]
    fa = _labels(err)["final_answer_correct"]
    assert fa.value is True and fa.target == "trace"     # separate from local recovery
    assert err.declared_protected_overlap == ["math500"]


def test_processbench_rejects_inconsistent_rows(ctx, tmp_path):
    bad = xf.processbench_rows()[:1]
    bad[0]["label"] = 7
    with pytest.raises(ExternalFormatError, match="paragraph index"):
        list(processbench.iter_records(ctx, xf.write_json(tmp_path / "x.json", bad), "math"))


def test_reasoningflow_human_vs_automatic_and_conservative_mapping(ctx, tmp_path):
    path = xf.write_jsonl(tmp_path / "test.jsonl", [xf.reasoningflow_row(human=True),
                                                    xf.reasoningflow_row(human=False, doc_id="aime2024_0_Other")])
    human, auto = list(reasoningflow.iter_records(ctx, path, "test"))
    assert human.annotation_method == "human" and auto.annotation_method == "automatic"
    assert all(lab.method == "human" for lab in human.source_labels if lab.field != "metadata.correctness")
    assert any("automatic" in x for x in auto.mapping_limitations)
    assert human.reasoning_text == xf.reasoningflow_row()["raw_text"]["response"]
    assert human.text_reconstruction == "source_text" and len(human.segments) == 5
    assert [s.source_segment_id for s in human.segments] == [f"resp{i}" for i in range(5)]
    labs = _labels(human)
    assert labs["n_ctx0"].target == "problem_node" and labs["n_ctx0"].status == "unannotated"
    assert labs["e_e1"].target == "segment_pair" and labs["e_e1"].value == "reflect:negative"
    neg = _maps(human, "e_e1")[0]
    assert neg.target == "behavior_cue:negative_evaluation" and neg.status == "partial"
    assert any("not established recognition" in x for x in neg.limitations)
    back = _maps(human, "e_e2")[0]
    assert back.target == "behavior_cue:backtracking" and any("recovery" in x for x in back.limitations)
    # No ReasoningFlow label ever becomes a validity, recognition or recovery label.
    for m in human.label_mapping:
        assert m.target is None or m.target.startswith("behavior_cue:") or m.target == "final_answer_correct"


def test_reasoningflow_rejects_dataset_card_field_names(ctx, tmp_path):
    row = xf.reasoningflow_row()
    for e in row["edges"]:
        e["src"], e["dst"] = e.pop("source_node_id"), e.pop("dest_node_id")
    with pytest.raises(ExternalFormatError, match="source_node_id"):
        list(reasoningflow.iter_records(ctx, xf.write_jsonl(tmp_path / "t.jsonl", [row]), "test"))


def test_reasoningflow_rejects_offsets_that_do_not_reproduce_text(ctx, tmp_path):
    row = xf.reasoningflow_row()
    row["nodes"][2]["end"] += 1
    with pytest.raises(ExternalFormatError, match="offsets"):
        list(reasoningflow.iter_records(ctx, xf.write_jsonl(tmp_path / "t.jsonl", [row]), "test"))


def test_external_records_have_no_token_ids_and_reject_fabrication(ctx, tmp_path):
    (rec,) = list(processbench.iter_records(ctx, xf.write_json(tmp_path / "m.json", xf.processbench_rows()[:1]), "math"))
    data = rec.to_dict()
    assert not any("token" in k for k in data)
    with pytest.raises(SchemaError):
        ExternalAnnotationRecord.from_dict({**data, "generated_token_ids": [1, 2, 3]})
    with pytest.raises(SchemaError):
        ExternalAnnotationRecord.from_dict({**data, "subject_model_generated": True})
    with pytest.raises(SchemaError):
        ExternalAnnotationRecord.from_dict({**data, "counts_toward_quotas": True})
    assert ExternalAnnotationRecord.from_json(rec.to_json()) == rec


def test_every_source_label_needs_an_explicit_mapping(ctx, tmp_path):
    (rec,) = list(processbench.iter_records(ctx, xf.write_json(tmp_path / "m.json", xf.processbench_rows()[:1]), "math"))
    data = rec.to_dict()
    data["label_mapping"] = [m for m in data["label_mapping"] if m["source_label_id"] != "final_answer_correct"]
    with pytest.raises(SchemaError, match="explicit mapping"):
        ExternalAnnotationRecord.from_dict(data)
    data = rec.to_dict()
    data["label_mapping"][0]["limitations"] = []
    with pytest.raises(SchemaError, match="limitations"):
        ExternalAnnotationRecord.from_dict(data)


def test_external_records_never_count_toward_natural_quotas(ctx, tmp_path):
    (rec,) = list(processbench.iter_records(ctx, xf.write_json(tmp_path / "m.json", xf.processbench_rows()[:1]), "math"))
    pop = TracePopulation(quota_class="successful_correction", positive_subtypes=["direct_repair"],
                          policy_id="trace-population-v2-provisional")
    with pytest.raises(LeakageError, match="external"):
        count_natural_quota([(rec, pop)])
    from selfcorr.testing.annotation_fixtures import synthetic_trace, toy_vocab

    v = toy_vocab()
    t = synthetic_trace("We compute 3 + 4 = 7.", v.encode("We compute 3 + 4 = 7."))
    assert count_natural_quota([(natural_source(t), pop)])["successful_correction"] == 1


def test_spare_has_no_corpus_and_no_adapter(ctx):
    assert spare.STATUS["annotation_corpus_available"] is False
    with pytest.raises(ExternalResourceUnavailable, match="no released annotation corpus"):
        spare.iter_records()
    with pytest.raises(ExternalResourceUnavailable):
        ctx.resource("spare")


def test_bounded_reading_and_pinned_hash_check(ctx, tmp_path):
    rows = [xf.prm800k_phase2_row(timestamp=f"2023-01-0{i}T00:00:00") for i in range(1, 4)]
    path = xf.write_jsonl(tmp_path / "phase2_train.jsonl", rows)
    bounded = AdapterContext.create(provenance_record(), max_records=2)
    assert len(list(prm800k.iter_records(bounded, path, "phase2_train"))) == 2
    with pytest.raises(ExternalFormatError, match="differs from the pinned"):
        list(prm800k.iter_records(ctx, path, "phase2_train", verify_sha256=True))
    with pytest.raises(ExternalFormatError, match="not JSON"):
        path.write_text("{broken\n", encoding="utf-8")
        list(prm800k.iter_records(ctx, path, "phase2_train"))


def test_ids_are_stable_and_source_scoped(ctx, tmp_path):
    path = xf.write_json(tmp_path / "m.json", xf.processbench_rows())
    a = [r.external_record_id for r in processbench.iter_records(ctx, path, "math")]
    b = [r.external_record_id for r in processbench.iter_records(ctx, path, "math")]
    c = [r.external_record_id for r in processbench.iter_records(ctx, path, "gsm8k")]
    assert a == b and not set(a) & set(c) and len(set(a)) == 2
    assert json.loads(next(processbench.iter_records(ctx, path, "gsm8k")).to_json())["declared_protected_overlap"] == ["gsm8k"]
