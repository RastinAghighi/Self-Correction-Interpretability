"""GD-I1 end to end: the acceptance scenarios A to W on serialized artifacts, through the commands and in own processes.

One world is written and prepared once; one complete profile of it is computed once and copied where a test changes it.
Every question, label and verdict is synthetic: the tests show how the workflow behaves, not how good a retriever or
verifier is."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

np = pytest.importorskip("numpy", reason="deduplication needs numpy")
pytest.importorskip("pyarrow", reason="Parquet fixtures need the 'data' extra")
pytest.importorskip("math_verify", reason="preparation needs the 'verify' extra")
pytest.importorskip("datatrove", reason="the primary lexical channel needs datatrove")

import yaml  # noqa: E402

from selfcorr.cli import main  # noqa: E402
from selfcorr.config.registry import Registry  # noqa: E402
from selfcorr.dedup.challenge import load_challenge  # noqa: E402
from selfcorr.dedup.profile import (STAGES, CheckedCache, PairTask, ProfileBackends, ProfileRun, evaluate_challenge,  # noqa: E402
                                    load_profile_config, resolve_pairs)
from selfcorr.dedup.relationships import RelationshipVerdict, ScriptedRelationshipVerifier  # noqa: E402
from selfcorr.errors import ConfigError, LeakageError, SafetyGateError  # noqa: E402
from selfcorr.testing import pool_fixtures as pf  # noqa: E402
from selfcorr.testing import profile_world as pw  # noqa: E402


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> Path:
    base = tmp_path_factory.mktemp("gd")
    pw.write_world(base / "world")
    assert main(["dataset", "prepare-all", "--fixtures", str(base / "world" / "fixtures"), "--data-root", str(base / "data"),
                 "--only", ",".join((*pw.SOURCES, *pw.PROTECTED)), "--json"]) == 0
    return base


def _run(world, out, answers=None, *, config=None, backends=None, **kw) -> ProfileRun:
    cfg, sha = load_profile_config(config or world / "world" / "profile.yaml")
    from selfcorr.dedup.references import MathVerifyComparator

    b = backends or pw.load_backends(world / "world" / "backends.json", comparator=answers and MathVerifyComparator(answers))
    return ProfileRun(Registry.load(), kw.pop("data", world / "data"), out, cfg, sha, b, **kw)


@pytest.fixture(scope="module")
def done(world, answer_verifier) -> Path:
    out = world / "full"
    assert _run(world, out, answer_verifier).run()["status"] == "complete"
    return out


def _copy(done, tmp_path) -> Path:
    shutil.copytree(done, tmp_path / "p")
    return tmp_path / "p"


def _json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _jsonl(p: Path):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="module")
def tables(done) -> dict:
    pop = {r["record_id"]: r for r in _jsonl(done / "population.jsonl")}
    by_text: dict[str, list[str]] = {}
    for i, r in pop.items():
        by_text.setdefault(r["membership"]["question_text"], []).append(i)
    questions = _jsonl(done / "questions.jsonl")
    return {"pop": pop, "ids": by_text, "questions": questions, "of": {m: q for q in questions for m in q["members"]},
            "report": _json(done / "report.json"), "verdicts": {v["key"]: v for v in _jsonl(done / "verdicts.jsonl")},
            "obligations": {(o["a"], o["b"]): o for o in _jsonl(done / "obligations.jsonl")}}


def _q(t, text, source=None):
    return t["of"][next(i for i in t["ids"][text] if source is None or t["pop"][i]["dataset_id"] == source)]


def _codes(t, text, source=None):
    i = next(i for i in t["ids"][text] if source is None or t["pop"][i]["dataset_id"] == source)
    return {r["code"] for r in t["pop"][i]["assessment"]["reasons"]}


# -- A, B, C, D, F, G, H, I, J --------------------------------------------------------------------------------------------------


def test_a_complete_population_adds_up(done, tables):
    state, report = _json(done / "state.json"), tables["report"]
    assert state["status"] == "complete" and list(sorted(state["stages"])) == sorted(STAGES)
    assert sum(i["records"] for i in report["inputs"]["inputs"]) == len(tables["pop"])
    assert sorted(m for q in tables["questions"] for m in q["members"]) == sorted(i for i, r in tables["pop"].items() if r["participates"])
    assert report["safety_targets"] == {"silent_candidate_truncation": 0, "silent_acceptance_of_unresolved_pairs": 0}
    assert {i["origin"] for i in report["inputs"]["inputs"]} == {"fixture"}


def test_b_cross_source_equivalents_share_one_question_with_all_memberships(tables):
    q = _q(tables, pf.MARBLES)
    assert q["sources"] == ["deepmath_103k", "numinamath_1_5"] and len(q["members"]) == 2
    q = _q(tables, pw.OCTAGON_A)                                     # the first verifier abstained, the escalation decided
    assert set(q["members"]) == set(tables["ids"][pw.OCTAGON_A] + tables["ids"][pw.OCTAGON_B])
    key = "|".join(sorted(tables["ids"][pw.OCTAGON_A] + tables["ids"][pw.OCTAGON_B]))
    v = tables["verdicts"][key]
    assert v["decided_by"] == "escalation" and [a["state"] for a in v["attempts"]] == ["uncertain", "verified"]


def test_c_similar_wording_is_not_merged(tables):
    for a, b in ((pf.LINEAR_A, pf.LINEAR_B), (pf.CASE_SENSITIVE_A, pf.CASE_SENSITIVE_B), (pw.pens(11, 37), pw.pens(12, 44))):
        qa, qb = _q(tables, a), _q(tables, b)
        assert qa["canonical_question_id"] != qb["canonical_question_id"] and qa["leakage_group_id"] != qb["leakage_group_id"]
        assert tuple(sorted((tables["ids"][a][0], tables["ids"][b][0]))) in tables["obligations"]      # it was a candidate


def test_d_distinct_questions_share_a_leakage_group_and_keep_their_identity(tables, done):
    three = [_q(tables, t) for t in (pf.TRIANGLE_AREA, pf.TRIANGLE_ALTITUDE, pw.TRIANGLE_PROOF)]
    assert len({q["canonical_question_id"] for q in three}) == 3 and len({q["leakage_group_id"] for q in three}) == 1
    pool = _json(done / "pool.json")
    group = next(g for g in pool["diagnostics"]["group_structure"]["largest"] if g["leakage_group_id"] == three[0]["leakage_group_id"])
    assert (group["direct_verified_edges"], group["transitive_only_pairs"]) == (2, 1)
    assert [b["bridge_question"] for b in pool["bridges"]["bridge_questions"]] == [three[0]["canonical_question_id"]]
    # the proof and the pending altitude question block the eligible one: the whole group counts (D-184)
    assert three[0]["own_blockers"] == [] and three[0]["group_blockers"] == ["no_eligible_member"] and not three[0]["usable_in_version_0"]


def test_f_missing_context_blocks_automatic_equivalence(tables):
    for text in (pf.FIGURE, pw.PICTURE):
        a, b = sorted(tables["ids"][text])
        assert tables["of"][a]["canonical_question_id"] != tables["of"][b]["canonical_question_id"]
        v = tables["verdicts"][f"{a}|{b}"]
        assert v["decided_by"] is None and v["attempts"] == [] and v["reason"].startswith("missing_context")
        assert tables["of"][a]["pool_status"] == "pending_review"


def test_g_conflicting_references_are_quarantined(tables):
    q = _q(tables, pf.PRIMES)
    assert (q["pool_status"], q["reference_agreement"]) == ("quarantined", "unresolved_disagreement") and not q["usable_in_version_0"]
    assert _q(tables, pf.MARBLES)["reference_agreement"] == "verified_agreement"            # 3/5 and \frac{3}{5}


def test_h_excluded_records_keep_their_leakage_evidence(tables):
    assert "synthetic_origin" in _codes(tables, pw.GARDEN_SYNTHETIC)
    garden = _q(tables, pw.GARDEN_SYNTHETIC)
    assert garden["protected_overlap"] and garden["canonical_question_id"] == _q(tables, pf.GARDEN_MATH500)["canonical_question_id"]
    assert _q(tables, pf.GARDEN_DERIVED)["leakage_group_id"] == garden["leakage_group_id"]
    assert _q(tables, pf.GARDEN_DERIVED)["pool_status"] == "excluded"
    assert "proof_only" in _codes(tables, pw.TRIANGLE_PROOF)
    assert "multiple_choice" in _codes(tables, "Which is even? (A) 3 (B) 4")
    assert "answer_revealing_hint" in _codes(tables, pw.REVEALED) and "several_questions_in_one_task" in _codes(tables, pw.PARTS)
    missing = [r for r in tables["pop"].values() if not r["participates"]]
    assert missing and all("missing_question" in {x["code"] for x in r["assessment"]["reasons"]} for r in missing)
    unresolved = {r["assessment"]["disposition"] for r in tables["pop"].values() if r["dataset_id"] == "deepmath_103k"}
    assert "eligible" not in unresolved                                                    # unknown origin is never assumed


def test_i_exclusions_are_not_inflated(tables):
    for name, s in tables["report"]["eligibility"]["sources"].items():
        rows = [r["assessment"] for r in tables["pop"].values() if r["dataset_id"] == name]
        assert s["records"] == len(rows) and s["dispositions"] == {
            d: sum(r["disposition"] == d for r in rows) for d in ("eligible", "excluded", "quarantined", "pending")}
        assert sum(s["reason_combinations"].values()) == len(rows)
        assert s["reasons"] == dict(Counter(c for r in rows for c in {x["code"] for x in r["reasons"]}))


def test_j_reflection_wording_is_never_the_canonical_wording(tables):
    q = _q(tables, pw.GCD)
    steered, = tables["ids"][pw.GCD_STEERED]
    assert steered in q["members"] and q["wording_record_id"] in tables["ids"][pw.GCD]
    for q in tables["questions"]:
        codes = {r["code"] for r in tables["pop"][q["wording_record_id"]]["assessment"]["reasons"]}
        assert "artificial_reasoning_instruction" not in codes or "no_natural_wording" in q["own_blockers"]


def test_j_no_seed_prefers_the_steered_or_the_excluded_wording(world, tables, tmp_path, answer_verifier):
    from types import SimpleNamespace

    run = _run(world, tmp_path / "p", answer_verifier)
    natural, steered = tables["ids"][pw.GCD], tables["ids"][pw.GCD_STEERED]
    equal = sorted(i for i, r in tables["pop"].items() if r["assessment"]["disposition"] == "eligible" and not r["assessment"]["reasons"])[:3]
    drawn = set()
    for seed in range(40):                                              # one seed can be right by luck
        policy = run.cfg.representative_policy.model_copy(update={"seed": seed})
        run.cfg = run.cfg.model_copy(update={"representative_policy": policy})
        choose = run._representative(tables["pop"])
        pick = lambda ids: choose([SimpleNamespace(record_id=i) for i in ids]).record_id  # noqa: E731
        assert pick(steered + natural) in natural and pick(natural + steered) in natural
        assert pick(equal) == pick(equal[::-1])
        drawn.add(pick(equal))
    assert drawn == set(equal)                                          # equally suitable variants all have a chance


def test_a_question_with_natural_and_synthetic_members_says_so(tables):
    q = _q(tables, "Compute 5 + 7.")
    assert q["mixed_origin"] and q["member_dispositions"][q["wording_record_id"]] == "eligible"


# -- E, K, L, O, P ----------------------------------------------------------------------------------------------------------------


def test_e_protected_equivalent_behind_a_crowd_is_found_by_the_protected_search(tables, done):
    a, b = sorted(tables["ids"][pw.HIDDEN] + tables["ids"][pw.CRIMSON])
    channels = {e["channel"] for e in tables["obligations"][(a, b)]["evidence"]}
    assert "semantic_discovery_to_protected" in channels <= {"semantic_discovery_to_protected", "semantic_protected_to_discovery"}
    hidden = tables["ids"][pw.HIDDEN][0]
    ranks = _json(done / "ranks.json")
    row = next(r for r in ranks["discovery_to_discovery"] if r["query"] == hidden)
    score = next(r for r in ranks["discovery_to_protected"] if r["query"] == hidden)["neighbors"][0][1]
    assert row["above"][0] > 100 and all(s > score for _, s in row["neighbors"][:100])     # 100 better discovery neighbors
    joint = tables["report"]["retrieval"]["separate_protected_search"][0]
    assert joint["lost_by_top_k"]["100"] > 0
    assert _q(tables, pw.HIDDEN)["protected_overlap"] and "pool_status_excluded" in _q(tables, pw.HIDDEN)["own_blockers"]


def test_k_one_obligation_per_pair_with_all_channels(tables, done):
    keys = [(o["a"], o["b"]) for o in _jsonl(done / "obligations.jsonl")]
    assert len(keys) == len(set(keys)) == tables["report"]["candidates"]["unique_representative_pairs"]
    many = [o for o in tables["obligations"].values() if len(o["evidence"]) >= 4]
    assert many and all(len({e["channel"] for e in o["evidence"]}) == len(o["evidence"]) for o in many)
    measured = _json(done / "state.json")["measurements"]["verification"]
    assert measured["verifier_work"]["asked"]["primary"] <= measured["items"]
    g = tables["report"]["candidates"]["graph"]
    assert g["pairs"] == len(keys) == pytest.approx(g["pairs_from_degree"])
    assert tables["report"]["candidates"]["record_pairs_all_channels"] > len(keys)


def test_protected_internal_pairs_are_deferred_and_never_called_distinct(tables, done):
    a, b = sorted(tables["ids"][pw.CRIMSON] + tables["ids"][pw.NINE_CRIMSON])
    assert not tables["obligations"][(a, b)]["required"] and f"{a}|{b}" not in tables["verdicts"]
    d = _json(done / "pool.json")["diagnostics"]["protected_internal_relationships"]
    assert (d["candidates"], d["verified"], d["deferred"]) == (1, 0, 1)


def test_l_uncertain_malformed_and_one_sided_answers_never_mean_independence(tables):
    for a, b in ((pf.BANANA_A, pf.BANANA_B), (pw.SEQUENCE_A, pw.SEQUENCE_B), (pw.SERIES_A, pw.SERIES_B)):
        v = tables["verdicts"]["|".join(sorted((tables["ids"][a][0], tables["ids"][b][0])))]
        assert v["decided_by"] is None and len(v["attempts"]) == 2
        for t in (a, b):
            assert _q(tables, t)["pool_status"] == "pending_review" and not _q(tables, t)["usable_in_version_0"]


def test_p_saturation_blocks_the_affected_questions(tables, done):
    cap = tables["report"]["candidates"]["semantic_capacity"]
    assert cap["directed_neighbors_omitted"]["discovery_to_discovery"] > 0
    for record in cap["queries_over_capacity"]["discovery_to_discovery"]:
        assert "retrieval_capacity_exceeded" in tables["of"][record]["own_blockers"]
    long, = tables["ids"][pw.LONG]
    assert _json(done / "embeddings.json")["not_embedded_too_long"] == [long]
    assert "semantic_search_not_possible_too_long" in tables["of"][long]["own_blockers"]
    grid = tables["report"]["retrieval"]["sampled"][0]["sources"]["numinamath_1_5"]["grid"]
    assert len(grid) == 24 and any(c["omitted_above_threshold"] for c in grid)


def test_o_the_grid_agrees_with_a_direct_calculation(done, tables):
    meta, vec = _json(done / "embeddings.json"), np.load(done / "embeddings.npy").astype(np.float64)
    at = {r: i for i, r in enumerate(meta["record_ids"])}
    unit = vec / np.sqrt((vec * vec).sum(axis=1))[:, None]
    design = _json(done / "design.json")
    for s in tables["report"]["retrieval"]["sampled"]:
        if s["direction"] != "discovery_to_discovery":
            continue
        members = [m for m in next(i for i in design["indexes"] if i["name"] == s["index"])["members"] if m in at]
        for source, got in s["sources"].items():
            queries = [r["record_id"] for r in design["queries"][source]["rows"] if r["record_id"] in at]
            for c in got["grid"]:
                counts = [sum(round(float(unit[at[q]] @ unit[at[m]]), 9) >= c["threshold"] for m in members if m != q) for q in queries]
                assert c["directed_neighbors"] == sum(min(n, c["top_k"]) for n in counts)
                assert c["omitted_above_threshold"] == sum(max(0, n - c["top_k"]) for n in counts)


# -- M, S, T, U ---------------------------------------------------------------------------------------------------------------------


CHILD = """
import os, sys
from pathlib import Path
from selfcorr.config.registry import Registry
from selfcorr.dedup.profile import ProfileRun, load_profile_config
from selfcorr.testing.profile_world import load_backends
base, out, die_after = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
cfg, sha = load_profile_config(base / "world" / "profile.yaml")
b = load_backends(base / "world" / "backends.json")
ask, calls = b.verifier.verify, []
def verify(pairs):
    calls.append(len(pairs))
    if die_after and len(calls) > die_after:
        os._exit(17)
    return ask(pairs)
b.verifier.verify = verify
run = ProfileRun(Registry.load(), base / "data", out, cfg, sha, b, batch_size=500)
state = run.run(resume=out.exists())
print("ASKED", sum(calls), state["result_sha256"])
"""


def _child(world, out, die_after):
    return subprocess.run([sys.executable, "-c", CHILD, str(world), str(out), str(die_after)], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")})


def test_m_s_a_killed_process_loses_and_repeats_nothing(world, tmp_path):
    whole = _child(world, tmp_path / "whole", 0)
    assert whole.returncode == 0, whole.stderr
    killed = _child(world, tmp_path / "cut", 5)
    assert killed.returncode == 17
    state = _json(tmp_path / "cut" / "state.json")
    assert state["status"] == "running" and "verification" not in state["stages"]
    design = (tmp_path / "cut" / "design.json").read_bytes()
    again = _child(world, tmp_path / "cut", 0)
    assert again.returncode == 0, again.stderr
    asked, asked_again = int(whole.stdout.split()[1]), int(again.stdout.split()[1])
    assert asked - asked_again == 2500                                    # five committed batches are not asked again
    assert whole.stdout.split()[2] == again.stdout.split()[2]              # the same artifacts, byte for byte
    assert design == (tmp_path / "whole" / "design.json").read_bytes()
    state = _json(tmp_path / "cut" / "state.json")
    assert state["events"] == [] and state["measurements"]["verification"]["verifier_work"]["from_cache"]["primary"] == 2500


@pytest.mark.parametrize("artifact,stage", [("design.json", "design"), ("embeddings.npy", "embeddings"), ("verdicts.jsonl", "verification"),
                                            ("report.json", "report")])
@pytest.mark.parametrize("how", ["missing", "changed"])
def test_t_missing_or_changed_artifacts_are_computed_again(world, done, tmp_path, answer_verifier, artifact, stage, how):
    out = _copy(done, tmp_path)
    before = _json(out / "state.json")["result_sha256"]
    if how == "missing":
        (out / artifact).unlink()
    else:
        data = bytearray((out / artifact).read_bytes())
        data[len(data) // 2] ^= 1
        (out / artifact).write_bytes(bytes(data))
    state = _run(world, out, answer_verifier).run(resume=True)
    assert state["result_sha256"] == before and state["status"] == "complete"
    assert [e["stage"] for e in state["events"]] == list(STAGES[STAGES.index(stage):])
    assert artifact in state["events"][0]["computed_again_because"]


def test_t_a_damaged_verdict_cache_is_asked_again(world, done, tmp_path, answer_verifier):
    out = _copy(done, tmp_path)
    before = _json(out / "state.json")["result_sha256"]
    (out / "verdicts.jsonl").unlink()
    with sqlite3.connect(out / "verdict_cache.sqlite") as db:                 # one stored verdict is turned into its opposite
        key, v = db.execute("SELECT key, verdict FROM verdicts WHERE verdict LIKE '%\"not_equivalent\"%not_leakage%' LIMIT 1").fetchone()
        db.execute("UPDATE verdicts SET verdict = ? WHERE key = ?", (json.dumps(pf.EQUIVALENT.to_dict()), key))
    db.close()
    state = _run(world, out, answer_verifier).run(resume=True)
    m = state["measurements"]["verification"]
    assert state["result_sha256"] == before and m["cache"]["damaged_entries"] == 1 and m["verifier_work"]["asked"]["primary"] == 1
    (out / "verdicts.jsonl").unlink()
    (out / "verdict_cache.sqlite").write_bytes(b"this is no database" * 100)
    state = _run(world, out, answer_verifier).run(resume=True)
    assert state["result_sha256"] == before and state["measurements"]["verification"]["cache"]["rebuilt"]


def test_t_changed_inputs_and_foreign_directories_are_refused(world, done, tmp_path, answer_verifier):
    data = tmp_path / "data"
    shutil.copytree(world / "data", data)
    shard = next((data / "prepared" / "numinamath_1_5").rglob("*.jsonl"))
    text = shard.read_text(encoding="utf-8")
    shard.write_text(text.replace("red pens", "red pins", 1), encoding="utf-8", newline="")
    with pytest.raises(SafetyGateError, match="failed verification"):
        _run(world, _copy(done, tmp_path), answer_verifier, data=data).run(resume=True)
    with pytest.raises(ConfigError, match="--resume"):
        _run(world, tmp_path / "p", answer_verifier).run()
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "notes.txt").write_text("mine")
    with pytest.raises(ConfigError, match="holds no profile"):
        _run(world, tmp_path / "other", answer_verifier).run(resume=True)
    assert (tmp_path / "other" / "notes.txt").read_text() == "mine"


def test_u_changed_identities_invalidate_exactly_what_depends_on_them(world, done, tmp_path, answer_verifier):
    out = _copy(done, tmp_path)
    doc = _json(world / "world" / "backends.json")
    doc["verifier"]["version"] = "2"
    (tmp_path / "b.json").write_text(json.dumps(doc), encoding="utf-8")
    from selfcorr.dedup.references import MathVerifyComparator

    other = pw.load_backends(tmp_path / "b.json", comparator=MathVerifyComparator(answer_verifier))
    state = _run(world, out, backends=other).run(resume=True)
    assert [e["stage"] for e in state["events"]] == ["verification", "grouping", "report"]
    assert state["measurements"]["verification"]["verifier_work"]["asked"]["primary"] > 5000     # no verdict of version 1 is reused
    cfg = yaml.safe_load((world / "world" / "profile.yaml").read_text(encoding="utf-8"))
    cfg["sampling"]["seed"] += 1
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    before = (out / "design.json").read_bytes()
    state = _run(world, out, backends=other, config=tmp_path / "c.yaml", stop_after="design").run(resume=True)
    assert state["status"] == "running" and set(state["stages"]) == {"inputs", "population", "design"}
    assert (out / "design.json").read_bytes() != before


def test_the_order_of_the_inputs_changes_nothing(world, done, tmp_path, answer_verifier):
    import hashlib

    data = tmp_path / "data"
    shutil.copytree(world / "data", data)
    for m in (data / "prepared").rglob("manifest.json"):
        doc = _json(m)
        for s in doc["shards"]:
            lines = (m.parent / s["relpath"]).read_bytes().splitlines(keepends=True)
            raw = b"".join(reversed(lines))
            (m.parent / s["relpath"]).write_bytes(raw)
            s["sha256"] = hashlib.sha256(raw).hexdigest()
        m.write_text(json.dumps(doc), encoding="utf-8")
    assert _run(world, tmp_path / "p", answer_verifier, data=data).run()["status"] == "complete"
    for name in ("population.jsonl", "design.json", "ranks.json", "obligations.jsonl", "verdicts.jsonl", "questions.jsonl", "groups.jsonl"):
        assert (tmp_path / "p" / name).read_bytes() == (done / name).read_bytes(), name


def test_an_equivalent_configuration_file_repeats_no_measurement(world, done, tmp_path, answer_verifier):
    out = _copy(done, tmp_path)
    cfg = yaml.safe_load((world / "world" / "profile.yaml").read_text(encoding="utf-8"))
    (tmp_path / "c.yaml").write_text(json.dumps(cfg, sort_keys=True), encoding="utf-8")       # the same content, written differently
    state = _run(world, out, answer_verifier, config=tmp_path / "c.yaml").run(resume=True)
    assert [e["stage"] for e in state["events"]] == ["grouping", "report"]                     # these name the file in their provenance
    pick = lambda p: [(q["members"], q["usable_in_version_0"]) for q in _jsonl(p / "questions.jsonl")]  # noqa: E731
    assert sorted(pick(out)) == sorted(pick(done))


def test_two_processes_cannot_profile_into_one_directory(world, tmp_path, answer_verifier):
    from selfcorr.authorization.ledger import _os_lock

    (tmp_path / "p").mkdir()
    with _os_lock(tmp_path / "p" / ".lock", wait_seconds=0, busy="x"):
        with pytest.raises(SafetyGateError, match="another process"):
            _run(world, tmp_path / "p", answer_verifier).run()


# -- Q, V ---------------------------------------------------------------------------------------------------------------------------


def test_q_weighted_results_match_a_direct_calculation(done, tables):
    design, report = _json(done / "design.json"), tables["report"]
    for s, sample in design["characterization"].items():
        ok = {i for i, r in tables["pop"].items() if r["assessment"]["disposition"] == "eligible"}
        by_hand = sum(r["weight"] for r in sample["rows"] if r["record_id"] in ok) / sample["frame_size"]
        got = report["sampling"]["estimates"][s]
        assert got["eligible_fraction_estimated_from_sample"]["estimate"] == pytest.approx(by_hand)
    for s in report["retrieval"]["sampled"]:
        if s["direction"] == "protected_to_discovery":
            continue
        frames = {n: design["queries"][n]["frame_size"] for n in s["sources"]}
        for i, w in enumerate(s["source_weighted_neighbors_per_query"]):
            by_hand = sum(frames[n] * v["grid"][i]["neighbors_per_query"] for n, v in s["sources"].items()) / sum(frames.values())
            assert w["value"] == pytest.approx(by_hand)


def test_v_every_resource_number_states_its_basis(world, done, answer_verifier):
    run = _run(world, done, answer_verifier)
    run.state = _json(done / "state.json")
    r = run.resources()
    assert all(m["wall"]["basis"] == m["peak_process_memory"]["basis"] == "measured" for m in r["stages"].values())
    assert r["verification_throughput"]["basis"] == "estimated" and r["storage"]["value"] > 0
    nominal, conservative, unknown = r["projections"]
    assert nominal["gpu_expenditure"]["basis"] == "hypothetical" and nominal["external_verifier_expenditure"]["basis"] == "unknown"
    assert conservative["verification_hours"]["value"] > nominal["verification_hours"]["value"]
    assert unknown["candidate_pairs"] == {"value": None, "unit": "pairs", "basis": "unknown", "source": "N * d / 2"}


def test_the_audit_sample_is_a_probability_sample_without_labels(done, tables):
    rows, audit = _jsonl(done / "audit_sample.jsonl"), tables["report"]["audit"]
    assert len(rows) == audit["achieved"] == 60 and all(r["human_label"] is None for r in rows)
    assert sum(r["weight"] for r in rows) == pytest.approx(audit["frame_size"]) and "recall" in audit["does_not_support"]


# -- N, R: challenge ------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def evaluation(world, tmp_path_factory):
    out = tmp_path_factory.mktemp("ev")
    cfg, sha = load_profile_config(world / "world" / "profile.yaml")
    c = load_challenge(world / "world" / "challenge.yaml")
    return out, {p: evaluate_challenge(c, p, cfg, sha, pw.load_backends(world / "world" / "backends.json"), out)
                 for p in ("development", "acceptance")}


def test_planted_verifier_faults_are_all_noticed(evaluation):
    _, ev = evaluation
    wrong = {e["pair_id"] for p in ev.values() for e in p["errors"]}
    assert wrong == {"matrix-1", "vieta-1", "chess-1", "cube-root-1", "polygon-sum-1", "auction-1"}   # escalation settled the others
    dev = ev["development"]
    assert dev["verification"]["equivalence"]["precision"]["successes"] == 3 and dev["verification"]["equivalence"]["precision"]["trials"] == 4
    assert dev["targets"]["verifier_equivalence_precision"]["state"] == "below_target"
    assert set(dev["composition"]["all"]["categories"]) == set(dev["composition"]["planned"]["categories"])
    assert dev["composition"]["missing_for_plan"]["equivalent"] > 0


def test_recall_depends_on_the_capacity_and_crossing_pairs_are_searched_separately(evaluation):
    _, ev = evaluation
    recall = {c["top_k"]: c["semantic"]["equivalence_recall"]["successes"] for c in ev["development"]["grid"] if c["threshold"] == 0.7}
    assert recall[10] == 3 < recall[100] == 4                                          # the pens pair lies behind its crowd
    acc = ev["acceptance"]
    assert acc["retrieval"]["protected_equivalence_recall"]["trials"] == 2 and acc["retrieval"]["exact_identity_recall"]["estimate"] == 1
    assert acc["identity_pairs_decided_by_rule"] == 1 and set(acc["subgroups"]["origin"]) == {"controlled", "natural"}


def test_r_no_evaluation_qualifies_anything(evaluation):
    _, ev = evaluation
    for p in ev.values():
        assert not any(t["qualified"] for t in p["targets"].values())
        assert not any(t["state"] == "estimate_and_individual_bound_meet_target" for t in p["targets"].values())
        assert p["evidence"] == "synthetic_fixture"
    assert ev["development"]["targets"]["protected_equivalence_retrieval"]["state"] == "no_evidence"


def test_n_acceptance_is_separate_and_used_under_one_identity(world, evaluation, tmp_path):
    out, ev = evaluation
    cfg, sha = load_profile_config(world / "world" / "profile.yaml")
    c = load_challenge(world / "world" / "challenge.yaml")
    b = pw.load_backends(world / "world" / "backends.json")
    assert evaluate_challenge(c, "acceptance", cfg, sha, b, out) == ev["acceptance"]
    b.verifier.version = "tuned-after-the-look"
    with pytest.raises(SafetyGateError, match="already used"):
        evaluate_challenge(c, "acceptance", cfg, sha, b, out)
    evaluate_challenge(c, "development", cfg, sha, b, out)
    assert [json.loads(x)["partition"] for x in (out / "challenge_exposure.jsonl").read_text().splitlines()] == [
        "development", "acceptance", "acceptance", "development"]
    doc = yaml.safe_load((world / "world" / "challenge.yaml").read_text(encoding="utf-8"))
    leaked = dict(next(p for p in doc["pairs"] if p["partition"] == "acceptance"), pair_id="copy", family="copy", partition="development")
    doc["pairs"].append(leaked)
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(LeakageError):
        load_challenge(tmp_path / "bad.yaml")


# -- verification details --------------------------------------------------------------------------------------------------------------


def test_contradicting_verifiers_and_long_inputs_stay_unresolved(tmp_path):
    first = ScriptedRelationshipVerifier({frozenset(("a", "b")): pw.ONE_DIMENSION, frozenset(("a", "c")): pf.UNCERTAIN})
    second = ScriptedRelationshipVerifier({}, default=pf.EQUIVALENT, name="second")
    first.max_chars = second.max_chars = 10
    cache = CheckedCache(tmp_path / "c.sqlite")
    rows, work = resolve_pairs([PairTask("1", "a", "b"), PairTask("2", "a", "c"), PairTask("3", "c", "a"), PairTask("4", "a", "x" * 11)],
                               ProfileBackends(None, first, second), cache)
    cache.close()
    assert rows["1"]["decided_by"] is None and rows["1"]["reason"].startswith("verifier_disagreement")
    assert [a["verdict"]["equivalence"] for a in rows["1"]["attempts"]] == ["not_equivalent", "equivalent"]
    assert rows["2"]["decided_by"] == rows["3"]["decided_by"] == "escalation" and work["asked"] == {"primary": 2, "escalation": 2}
    assert rows["4"]["verdict"] is None and rows["4"]["reason"].endswith("input_too_long")
    assert not any("x" * 5 in t for p in first.calls + second.calls for t in p)


def test_a_protected_question_that_cannot_be_searched_blocks_every_discovery_question(world, tmp_path, answer_verifier):
    from selfcorr.dedup.engine import load_dedup_config

    cfg, sha = load_dedup_config()
    longest = 150                                                              # the garden problem of MATH-500 is longer
    assert len(pf.GARDEN_MATH500) > longest
    small = cfg.model_copy(update={"semantic": cfg.semantic.model_copy(update={"max_chars": longest})})
    run = _run(world, tmp_path / "p", answer_verifier, dedup_cfg=small, dedup_sha=sha, stop_after="grouping")
    run.run()
    rows = _jsonl(tmp_path / "p" / "questions.jsonl")
    assert all("protected_screening_incomplete" in q["own_blockers"] for q in rows if set(q["sources"]) & set(pw.SOURCES))
    assert not any(q["usable_in_version_0"] for q in rows)


def test_the_profile_agrees_with_the_existing_engine(world, tables, answer_verifier, tmp_path):
    from selfcorr.dedup.engine import DedupEngine, load_dedup_config
    from selfcorr.dedup.references import MathVerifyComparator
    from selfcorr.dedup.release import load_release

    reg = Registry.load()
    shutil.copytree(world / "data", tmp_path / "d")
    pool = pf.pool_config_for_test(reg, admitted=pw.SOURCES, excluded=[
        "big_math_rl_verified", "mathscaleqa_2m", "openmathreasoning", "s1_full59k", "reasoning_gym"])
    cfg, sha = load_dedup_config()
    b = pw.load_backends(world / "world" / "backends.json")
    truth = {frozenset((pw.OCTAGON_A, pw.OCTAGON_B)): pf.EQUIVALENT}
    script = ScriptedRelationshipVerifier({**b.verifier.script, **truth}, default=pf.DISTINCT)
    engine = DedupEngine(reg, tmp_path / "d", cfg, sha, pool_cfg=pool, embedder=b.embedder, verifier=script,
                         reference_comparator=MathVerifyComparator(answer_verifier), log=lambda m: None)
    state = engine.run(engine.open_run(resume=False))
    assert state["metrics"]["minhash_group_cap"]["capped_groups"] == 0
    release = load_release(Path(state["release"]["path"]))
    kept = {m.source_record_id for q in release.questions for m in q.members}
    # the engine sees only accepted records and ten neighbors: whatever it joins, the profile joins too, and for the kept
    # records the profile adds only the pair that the engine's smaller capacity cannot reach
    for q in release.questions:
        assert len({tables["of"][m.source_record_id]["canonical_question_id"] for m in q.members}) == 1
    mine = {frozenset(m for m in q["members"] if m in kept) for q in tables["questions"]} - {frozenset()}
    theirs = {frozenset(m.source_record_id for m in q.members) for q in release.questions}
    assert {t for s in mine - theirs for t in s} <= set(tables["ids"][pw.HIDDEN] + tables["ids"][pw.CRIMSON])


# -- W: nothing is opened -----------------------------------------------------------------------------------------------------------------


def test_w_synthetic_evidence_opens_no_scientific_operation(world, tables, tmp_path, answer_verifier, capsys):
    capsys.readouterr()
    assert main(["dedup", "readiness", "--json"]) == 0
    ops = json.loads(capsys.readouterr().out)["operations"]
    assert not any(o["ready"] or o["authorized_for_execution"] for o in ops.values() if o["scientific"])
    r = tables["report"]["separate_questions"]
    assert r["scientific_readiness"] is False and r["release"] is None
    assert not any(p.name.startswith("drel_") for p in (world / "full").rglob("*"))
    draft = world / "draft.yaml"
    shutil.copy(Path(__file__).resolve().parents[2] / "configs" / "dedup" / "profile_v0.yaml", draft)
    with pytest.raises(SafetyGateError, match="draft"):
        _run(world, tmp_path / "x", answer_verifier, config=draft).run()
    b = pw.load_backends(world / "world" / "backends.json")
    b.verifier.test_only = False
    with pytest.raises(SafetyGateError, match="not a test-only"):
        _run(world, tmp_path / "x", backends=b).run()
    assert not (tmp_path / "x").exists()


@pytest.mark.parametrize("change", [{"data_origin": "upstream_snapshot"}, {"namespace": "scientific"}])
def test_w_relabelled_inputs_reach_the_scientific_gate_and_stop(world, tmp_path, answer_verifier, change):
    data = tmp_path / "data"
    shutil.copytree(world / "data", data)
    for m in (data / "prepared").rglob("manifest.json"):
        doc = _json(m)
        if "data_origin" in change:
            doc.update(change)
        else:
            doc["provenance"]["namespace"] = "scientific"
        m.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(SafetyGateError, match="bounded_dedup_validation refused"):
        _run(world, tmp_path / "x", answer_verifier, data=data).run()
    assert not (tmp_path / "x").exists()


def test_commands(world, tmp_path, capsys):
    capsys.readouterr()
    assert main(["dedup", "profile", "--plan", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["sampling"]["characterization_records"] == 6000
    common = ["--profile-config", str(world / "world" / "profile.yaml"), "--fixture-backends", str(world / "world" / "backends.json")]
    run = ["dedup", "profile", *common, "--data-root", str(world / "data"), "--out", str(tmp_path / "p"), "--json"]
    assert main([*run, "--stop-after", "design"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "running"
    assert main(run) == 2                                                                 # an existing profile needs --resume
    assert main(["dedup", "profile", "--data-root", str(world / "data"), "--json"]) == 2
    inside = Path(__file__).resolve().parents[2] / "somewhere"
    assert main([*run[:-2], str(inside), "--json"]) == 2 and not inside.exists()
    assert main(["dedup", "evaluate", *common, "--challenge", str(world / "world" / "challenge.yaml"), "--partition", "development",
                 "--out", str(tmp_path / "e"), "--json"]) == 0
    assert RelationshipVerdict.from_dict(pf.EQUIVALENT.to_dict()) == pf.EQUIVALENT
