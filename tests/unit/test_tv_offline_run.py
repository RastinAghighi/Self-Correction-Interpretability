"""TV-I1 end to end on a CPU fixture: engine, capture, storage, read-back, independent checks, summary, gates."""

from __future__ import annotations

import dataclasses
import json
import os
import re
import subprocess
import sys

import pytest

from selfcorr.contracts.operation_readiness import OPERATION_GATES, evaluate_operation, prerequisite_closure
from selfcorr.errors import SafetyGateError
from selfcorr.testing import guards
from selfcorr.testing import target_builders as tb
from selfcorr.testing import tv_fixtures as T
from selfcorr.validation.technical import BANNER
from selfcorr.validation.technical import evidence as E
from selfcorr.validation.technical import numerics as N
from selfcorr.validation.technical import reference as R
from selfcorr.validation.technical.plan import build_plan
from selfcorr.validation.technical.fixture import load_manifest
from tests.unit.test_repo_hygiene import REPO_ROOT

SCRIPT = REPO_ROOT / "scripts" / "tv_offline_validation.py"
REPORT = REPO_ROOT / "docs" / "TV_I1_TECHNICAL_VALIDATION_REPORT.md"
SUBJECT_OPERATIONS = ("bounded_pretrained_generation_validation", "bounded_pretrained_validation",
                      "execution_configuration_validation", "target_storage_validation", "original_activation_capture")


@pytest.fixture(scope="module")
def run(needs_models, tmp_path_factory):
    return T.mini_run(tmp_path_factory.mktemp("tv") / "store")


@pytest.fixture(scope="module")
def cli(needs_models, tmp_path_factory):
    """The documented entry point, once, in its own process with a hostile environment."""
    out = tmp_path_factory.mktemp("tv-cli") / "out"
    env = {k: v for k, v in os.environ.items() if k not in guards.OFFLINE_ENV}
    env.update(CUDA_VISIBLE_DEVICES="0", HF_TOKEN="not-a-token", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, str(SCRIPT), "--out", str(out)], capture_output=True, text=True, env=env,
                       timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr
    return out, p.stdout


def execution(run, facts=None, seen=None):
    return R.check_execution(seen or run.seen, facts or run.facts, eos_ids=[run.eos], num_layers=run.num_layers)


def test_the_mini_run_verifies_every_coordinate(run):
    a, b, c = run.facts
    assert len({len(f.prompt_ids) for f in run.facts}) == 3 and len(b.emitted_ids) < len(a.emitted_ids) == T.MINI_CAP
    assert b.emitted_ids[-1] == run.eos and len(run.seen[-1].blocks[0]) == 2
    assert execution(run) == []
    rep = R.verify_coordinates(run.seen, run.facts, run.fetch, run.stored, num_layers=run.num_layers)
    want = 4 * sum(len(f.emitted_ids) - 1 for f in run.facts)
    assert rep == R.CoordinateReport(want, want, [], want) and rep.status == "pass"
    terminal = len(b.logical_ids)                      # the emitted end-of-sequence token was never processed
    assert terminal not in run.stored[(b.sequence_id, 0)] and run.fetch(b.sequence_id, 0, terminal) is None
    blocks = {i for t in run.transitions.values() for i in t["block_transition"]}
    shards = {i for t in run.transitions.values() for i in t["shard_transition"]}
    assert shards and shards < blocks


@pytest.mark.usefixtures("needs_models")
def test_native_bf16_bits_survive_capture_storage_and_read_back(tmp_path):
    import torch

    bf = T.mini_run(tmp_path / "store", dtype="bfloat16")
    rep = R.verify_coordinates(bf.seen, bf.facts, bf.fetch, bf.stored, num_layers=bf.num_layers)
    assert rep.verified == rep.expected > 0 and not rep.problems and execution(bf) == []
    assert bf.fetch(bf.facts[0].sequence_id, 0, len(bf.facts[0].prompt_ids)).dtype == torch.bfloat16
    assert T.replay(bf).problems == []


def test_every_injected_error_is_detected(run):
    found = T.sensitivity(run)
    assert set(T.injected_faults(run)) < set(found) == E.OFFLINE_FAULTS and all(found.values()), found


def test_wrong_execution_records_are_detected(run):
    import torch

    def changed(i, **kw):
        return [dataclasses.replace(o, **kw) if k == i else o for k, o in enumerate(run.seen)]

    o = run.seen[0]
    removal = next(i for i, x in enumerate(run.seen) if x.cache_before is not None)
    assert len(run.seen[removal].input_ids) == 2
    cache = [(k.clone(), v.clone()) for k, v in run.seen[removal].cache_before]
    cache[1][0][0, 0, -1, 0] += 1
    cases = {"attention mask": changed(0, attention_mask=torch.ones_like(o.attention_mask)),
             "position ids": changed(3, position_ids=run.seen[3].position_ids + 1),
             "cache length": changed(3, cache_length_before=1),
             "surviving cache rows": changed(removal, cache_before=cache),
             "not observed": changed(removal, previous_cache_after=None),
             "final RMSNorm input": changed(2, norm_input=run.seen[2].norm_output),
             "observed blocks": changed(2, blocks={0: run.seen[2].blocks[0]}),
             "forwards ran": run.seen[:-1]}
    for text, seen in cases.items():
        assert any(text in p for p in execution(run, seen=seen)), text
    longer = dataclasses.replace(run.facts[1], emitted_ids=(*run.facts[1].emitted_ids, 5))
    assert any("after its end-of-sequence" in p for p in execution(run, facts=[run.facts[0], longer, run.facts[2]]))


def test_cache_free_prefixes_and_a_first_divergence(run):
    rows, marks = T.cache_free_rows(run, 7)
    assert N.summarize(rows)["zone"] == "green" and {r["batch"] for r in rows} == {2, 3}
    reasons = {x for m in marks.values() for c in m["selected"] for x in c["reasons"]}
    assert {"early", "random", "last_processed", "before_removal", "after_removal", "next_after_removal", "row_change",
            "extension", "block_transition", "shard_transition"} <= reasons
    # a wrong prefix (one other token) is a different state, not a rounding error
    f = run.facts[0]
    ids = list(f.logical_ids)
    ids[-1] = (ids[-1] + 1) % 256
    bad = N.compare_activation(R.cache_free_state(run.model, ids).blocks[0],
                               run.fetch(f.sequence_id, 0, len(ids) - 1))
    assert bad.zone == "fail"
    good = T.replay(run)
    d = N.first_divergence(f.emitted_ids, (*f.emitted_ids[:5], 999, *f.emitted_ids[6:]),
                           reference_rng=good.rng_before[f.sequence_id], candidate_rng=good.rng_before[f.sequence_id])
    assert d.index == 5 and d.rng_state_equal and N.divergence_zone(d, aligned_inputs_identical=True) == "fail"


# -- the entry point and its output --------------------------------------------------------------------------------------------


def test_the_entry_point_is_labelled_reproducible_and_claims_nothing(cli):
    out, stdout = cli
    assert BANNER in stdout and "offline mechanics pass" in stdout
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    assert plan == build_plan(load_manifest()).model_dump(mode="json")
    s = E.OfflineSummary.model_validate_json((out / "evidence_summary.json").read_text(encoding="utf-8"))
    assert s.offline_ok and s.label == BANNER and s.coverage["verified"] == s.coverage["expected"] > 0
    assert {v for k, v in s.levels_established.items() if k != "1"} == {"unestablished"}
    assert set(s.acceptance_real.values()) == set(s.evidence_real.values()) == {"not_run"}
    assert not any(g["ready"] or g["authorized_for_execution"] for g in s.gates.values()) and s.blockers
    assert {c.status for c in s.checks if c.needs_real_run} == {"blocked", "not_run"}
    for name in ("coverage.md", "evidence_summary.md", "resources.txt"):
        assert BANNER in (out / name).read_text(encoding="utf-8")
    assert "schema_name\": \"gate_evidence" not in "".join(p.read_text(encoding="utf-8") for p in out.iterdir())


def test_the_entry_point_writes_the_supplement_and_the_accounting(cli):
    """TV-I1.3: separate files; nothing in them is an outcome, an admission or a real token id."""
    out, stdout = cli
    read = lambda name: json.loads((out / name).read_text(encoding="utf-8"))                     # noqa: E731
    spec, admission, rows = read("supplement.json"), read("admission.json"), read("resource_accounting.json")["rows"]
    assert spec["specification"]["outcomes"] == "absent" and "(proposal): miniature mechanics pass" in stdout
    assert spec["specification"]["unresolved"]["token_ids"] == "unverified"
    assert admission["isolated"]["admitted"] is admission["hybrid"]["admitted"] is False
    assert rows["isolated baseline"]["reference_tokens_ceiling"] == 1088753992
    assert {v["mechanics"] for k, v in read("supplement_mechanics.json").items() if k != "label"} == {"pass"}
    for name in ("supplement.json", "supplement_mechanics.json", "resource_accounting.json", "resource_accounting.md",
                 "admission.json"):
        assert BANNER in (out / name).read_text(encoding="utf-8")


def test_the_entry_point_refuses_the_repository_and_existing_output(cli, capsys):
    import importlib.util

    spec = importlib.util.spec_from_file_location("tv_offline_validation", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for target, why in ((REPO_ROOT / "tv_out", "outside"), (cli[0], "already exists")):
        with pytest.raises(SystemExit) as e:
            mod.main(["--out", str(target)])
        assert e.value.code == 2 and why in capsys.readouterr().err
    assert not (REPO_ROOT / "tv_out").exists()


@pytest.mark.usefixtures("needs_torch")
def test_isolation_fails_closed(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    T.require_isolation()
    monkeypatch.setattr(T, "network_blocked", lambda: False)
    with pytest.raises(SafetyGateError, match="network"):
        T.require_isolation()
    monkeypatch.undo()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(SafetyGateError, match="GPUs are visible"):
        T.require_isolation()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    with pytest.raises(SafetyGateError, match="HF_HUB_OFFLINE"):
        T.require_isolation()


# -- synthetic evidence and the scientific gates --------------------------------------------------------------------------------


def _records(sci):
    out = []
    for op, g in OPERATION_GATES.items():
        for r in (*g.requirements, *g.results):
            if r.kind == "authorization":
                continue
            data = {"thresholds_applied": {k: 0.8 for k in r.threshold_keys}} if r.threshold_keys else {}
            if r.comparisons:
                data["measurements"] = {c.measurement_key: 0.1 for c in r.comparisons}
            offline = r.kind in ("implementation", "offline_regression")
            out.append(tb.readiness_evidence(op, r.requirement_id, r.kind, sci=sci and not offline, **data))
    return out


@pytest.mark.parametrize("op", SUBJECT_OPERATIONS)
def test_synthetic_evidence_never_satisfies_a_scientific_gate(op, request):
    evaluate = tb.with_intact_reports(evaluate_operation)

    def ctx(o):
        g = OPERATION_GATES[o]
        return tb.readiness_context(o, **{k: 0.8 for r in (*g.requirements, *g.results) for k in r.threshold_keys})

    contexts = {o: ctx(o) for o in prerequisite_closure(op)}
    rep = evaluate(ctx(op), _records(sci=False), (), contexts)
    assert not rep.authorized_for_execution and rep.result_state != "passed"
    needs_real = [c for c in rep.checks if c["kind"] not in ("implementation", "offline_regression", "authorization")]
    if needs_real or rep.missing_prerequisites:
        assert not rep.ready
    for c in [*needs_real, *rep.results]:
        assert not c["passed"] and "synthetic" in " ".join(c["reasons"])
    request.getfixturevalue("derivable_qualification")       # TV-I2.3: a stand-in, for the control alone
    control = evaluate(ctx(op), _records(sci=True), (), contexts)            # the refusal is about synthetic evidence
    assert control.ready and not control.authorized_for_execution


def test_an_offline_summary_is_not_evidence(cli):
    s = json.loads((cli[0] / "evidence_summary.json").read_text(encoding="utf-8"))
    op = "bounded_pretrained_validation"
    with pytest.raises(TypeError, match="GateEvidence"):
        evaluate_operation(tb.readiness_context(op), [s])
    for change in ({"synthetic": False}, {"namespace": "scientific"}, {"scientific_execution": "GO"},
                   {"levels_established": {**s["levels_established"], "2": "passed"}}, {"label": "VALIDATED"}):
        with pytest.raises(ValueError):
            E.OfflineSummary.model_validate({**s, **change})


def test_status_mapping_never_strengthens_an_outcome():
    from selfcorr.contracts.operation_readiness import GateEvidence
    from selfcorr.validation.acceptance import SubCheck

    allowed = GateEvidence.model_fields["status"].annotation.__args__
    for status, (gate, outcome) in E.CONTRACT_STATES.items():
        assert (gate == "passed") == (outcome == "passed") == (status == "pass") and gate in (*allowed, None)
        SubCheck(name=status, outcome=outcome, reason="r")
    with pytest.raises(ValueError, match="states why"):
        E.Check(check="x", area="A1", status="incomplete")
    with pytest.raises(ValueError, match="cannot report an outcome"):
        E.Check(check="x", area="A8", status="pass", needs_real_run=True)


def test_incident_categories_and_the_blocking_rule():
    note = E.Incident(category="F12", severity=3, summary="slow")
    rule = E.Incident(category="F10", severity=3, summary="report missing", blocking_rule="E4 is mandatory")
    assert not note.blocks and rule.blocks and rule.action == "record diagnostics"
    assert len(E.INCIDENTS) == 12 and len(E.EVIDENCE) == len(E.ACCEPTANCE) == 8


# -- traceability ---------------------------------------------------------------------------------------------------------------


def expected_ids():
    n = {"D1.": 10, "R": 12, "C": 14, "N": 18, "B": 20, "S": 22, "H": 26, "V": 26}
    return [f"{k}{i}" for k, count in n.items() for i in range(1, count + 1)]


def test_the_traceability_table_covers_all_148_conditions_with_real_references():
    text = REPORT.read_text(encoding="utf-8")
    rows = re.findall(r"^\| ((?:D1\.|[RCNBSHV])\d+) \| ([a-z ]+) \| (.+) \|$", text, re.M)
    assert [r[0] for r in rows] == expected_ids() and len(rows) == 148
    assert {r[1] for r in rows} <= {"offline", "partial", "planned", "conditional", "gap"}
    tests = {}
    for p in (REPO_ROOT / "tests").rglob("test_*.py"):
        tests[p.name] = p.read_text(encoding="utf-8")
    for ident, _, body in rows:
        for name in re.findall(r"`(test_\w+\.py)", body):
            assert name in tests, (ident, name)
        for name, fn in re.findall(r"`(test_\w+\.py)::(test_\w+)`", body):
            assert re.search(rf"def {fn}\(", tests[name]), (ident, fn)
        for path in re.findall(r"`((?:src|configs|scripts|docs)/[\w./]+)`", body):
            assert (REPO_ROOT / path).exists(), (ident, path)
