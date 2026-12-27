"""GD-I1.1: every channel that gives candidates says what it left out (B-R1), and a stored grouping belongs to the comparator that made it (B-R2).
OFFLINE / SYNTHETIC, on serialized artifacts and through the real resume. Which questions have to be blocked is derived here without the product."""

from __future__ import annotations

import json
import shutil
from collections import defaultdict

import pytest

import test_gd_i1_profile as G
from selfcorr.dedup import profile as PR
from selfcorr.dedup.engine import load_dedup_config
from selfcorr.dedup.profile import ProfileRun
from selfcorr.dedup.relationships import ScriptedRelationshipVerifier
from selfcorr.dedup.references import MathVerifyComparator, ScriptedComparator, comparator_identity
from selfcorr.testing import pool_fixtures as pf
from selfcorr.testing import profile_world as pw

world = G.world
UPSTREAM = PR.STAGES[:PR.STAGES.index("grouping")]
CAPPED = "lexical_group_cap_exceeded"
SHORT = "Factor 391"
SIBLING = "Compute the greatest common divisor of 84 and 126, and square it."
SMALL = dict(max_bucket=2, shingle_chars=5, bands=64)       # two members of each collision group are compared


def capped(**native):
    cfg, sha = load_dedup_config()
    m = cfg.minhash
    return cfg.model_copy(update={"minhash": m.model_copy(update={"native": m.native.model_copy(update=native)})}), sha


def backends(world, comparator, **changes):
    b = pw.load_backends(world / "world" / "backends.json", comparator=comparator)
    for k, v in changes.items():
        setattr(b, k, v)
    return b


def run(world, out, comparator, *, resume=False, cfg=None, given=None, **kw) -> ProfileRun:
    r = G._run(world, out, backends=given or backends(world, comparator), **({} if cfg is None else {"dedup_cfg": cfg[0], "dedup_sha": cfg[1]}), **kw)
    r.run(resume=resume)
    return r


def outcomes(world_pop, word):
    """An explicit script for every pair of references of the world."""
    raw = sorted({r["membership"]["reference_answer"] for r in world_pop if r["membership"]["reference_answer"]})
    return {frozenset((a, b)): word for i, a in enumerate(raw) for b in raw[i:]}


def read(out, name):
    return G._jsonl(out / f"{name}.jsonl")


def usable(out):
    return {q["canonical_question_id"] for q in read(out, "questions") if q["usable_in_version_0"]}


@pytest.fixture(scope="module")
def measured(world):
    """Everything before the grouping, once; the tests continue copies of it."""
    out = world / "measured"
    run(world, out, None, stop_after="verification")
    return out


@pytest.fixture(scope="module")
def population(measured):
    return read(measured, "population")


def copy(measured, tmp_path, name="p"):
    return shutil.copytree(measured, tmp_path / name)


# -- B-R1 ---------------------------------------------------------------------------------------------------------------------------------------


def collisions(out, native):
    """Record ids in a native collision group with more than ``max_bucket`` members: grouped here by plain dictionaries over the signatures."""
    from selfcorr.dedup.engine import normalize
    from selfcorr.dedup.minhash import native_params, native_signature

    n = native[0].minhash.native
    a, b = native_params(n)
    width, bands, hit = n.num_perm // n.bands, defaultdict(set), set()
    for r in read(out, "population"):
        if r["participates"]:
            sig = native_signature(normalize(r["membership"]["question_text"], native[0].normalization), a, b, n.shingle_chars)
            for k in range(n.bands):
                bands[k, tuple(sig[k * width:(k + 1) * width])].add(r["record_id"])
    for members in bands.values():
        if len(members) > n.max_bucket:
            hit |= members
    return hit


def closed(rows, affected):
    """Questions that have to be closed: an affected member closes its question, and a closed question its whole leakage group (D-184)."""
    direct = {q["canonical_question_id"] for q in rows if affected & set(q["members"])}
    groups = {q["leakage_group_id"] for q in rows if q["canonical_question_id"] in direct}
    return direct, {q["canonical_question_id"] for q in rows if q["leakage_group_id"] in groups}


@pytest.fixture(scope="module")
def partly(world, population, tmp_path_factory):
    """The native channel compared only a part, through the complete workflow with everything else unchanged."""
    out, cfg = tmp_path_factory.mktemp("partly") / "p", capped(**SMALL)
    run(world, out, ScriptedComparator(outcomes(population, "equivalent")), cfg=cfg)
    return out, cfg


def test_a_capped_native_search_blocks_every_member_it_did_not_compare(partly):
    out, cfg = partly
    caps, rows = G._json(out / "candidates.json")["lexical"]["caps"], read(out, "questions")
    affected = collisions(out, cfg)
    assert affected == set(caps["minhash_native"]["members_of_capped_groups"]) and affected and not caps["minhash_datatrove"]["members_of_capped_groups"]
    direct, all_closed = closed(rows, affected)
    assert {q["canonical_question_id"] for q in rows if CAPPED in q["own_blockers"]} == direct
    assert not all_closed & usable(out)
    report = G._json(out / "report.json")
    said, = [g for g in report["pool"]["incomplete_search"]["reported"] if g["channel"] == "minhash_native"]
    assert set(said["records"]) == affected and said["reason"] == CAPPED and said["questions"] == len(direct)
    assert report["safety_targets"] == {"silent_candidate_truncation": 0, "silent_acceptance_of_unresolved_pairs": 0}
    assert report["candidates"]["lexical"]["contributing"] == ["minhash_datatrove", "minhash_native"] and report["candidates"]["lexical"]["diagnostic_only"] == []


def test_the_comparison_without_a_cap_closes_nothing_for_this_reason(world, population, measured, partly, tmp_path):
    out = copy(measured, tmp_path)
    run(world, out, ScriptedComparator(outcomes(population, "equivalent")), resume=True)
    rows = read(out, "questions")
    assert not any(CAPPED in q["own_blockers"] + q["group_blockers"] for q in rows) and collisions(out, capped()) == set()
    lost = usable(out) - usable(partly[0])
    assert lost and lost <= closed(read(partly[0], "questions"), collisions(*partly))[1]


def test_every_kind_of_member_and_a_sibling_close_what_depends_on_them(partly):
    """The member that supplies the wording, one that does not, and a question whose own members were searched completely."""
    out, cfg = partly
    affected, rows = collisions(out, cfg), read(out, "questions")
    mine = [q for q in rows if affected & set(q["members"])]
    assert [q for q in mine if q["wording_record_id"] in affected] and [q for q in mine if set(q["members"]) - affected and len(q["sources"]) > 1]
    for wanted in (lambda q: q["wording_record_id"] in affected, lambda q: len(q["members"]) > 1):
        assert all(CAPPED in q["own_blockers"] and not q["usable_in_version_0"] for q in mine if wanted(q))


def own_world(base, texts):
    """The world without its dense neighborhood, with ``texts`` and a usable question that shares its derivation with a usable one of two sources."""
    rows, script = pw.world_rows(), pw.world_script()
    (name, numina), = rows["numinamath_1_5"].items()
    rows["numinamath_1_5"] = {name: [*[r for r in numina if "red pens" not in r["problem"]], *[pw._row(t, "7") for t in texts], pw._row(SIBLING, "1764"), pw._row(SHORT, "391")]}
    script.update({frozenset((SIBLING, t)): pf.leak("shared_problem_specific_derivation") for t in (pw.GCD, pw.GCD_STEERED)})
    with pytest.MonkeyPatch.context() as m:
        m.setattr(pw, "world_rows", lambda: rows)
        m.setattr(pw, "world_script", lambda: script)
        pw.write_world(base / "world")
    assert G.main(["dataset", "prepare-all", "--fixtures", str(base / "world" / "fixtures"), "--data-root", str(base / "data"),
                   "--only", ",".join((*pw.SOURCES, *pw.PROTECTED)), "--json"]) == 0
    run(base, base / "measured", None, stop_after="verification")
    return base


@pytest.fixture(scope="module")
def siblings(tmp_path_factory):
    return own_world(tmp_path_factory.mktemp("siblings"), [])


@pytest.fixture(scope="module")
def crowded(tmp_path_factory):
    """205 spellings of one question that differ in capital letters only, more than the 200 members that either lexical search compares."""
    words = "determine how many marbles remain after nine are lost".split()
    texts = [" ".join(w.capitalize() if n >> i & 1 else w for i, w in enumerate(words)) + "?" for n in range(205)]
    return own_world(tmp_path_factory.mktemp("crowd"), texts), set(texts)


@pytest.mark.parametrize("which", ["wording", "other"])
@pytest.mark.parametrize("channel", ["minhash_native", "minhash_datatrove"])
def test_one_incomplete_member_closes_question_and_group(siblings, tmp_path, channel, which):
    """The stored caps name exactly one record: the wording of a usable question of two sources, or its other member. Its usable sibling is
    closed with it."""
    world = siblings
    out = copy(world / "measured", tmp_path)
    C = ScriptedComparator(outcomes(read(out, "population"), "equivalent"))
    run(world, out, C, resume=True, stop_after="grouping")
    q = next(q for q in read(out, "questions") if q["group_size"] == 2 and len(q["members"]) == 2 and q["usable_in_version_0"])
    assert sum(x["leakage_group_id"] == q["leakage_group_id"] and x["usable_in_version_0"] for x in read(out, "questions")) == 2
    one = q["wording_record_id"] if which == "wording" else next(m for m in q["members"] if m != q["wording_record_id"])
    cand = G._json(out / "candidates.json")
    assert cand["lexical"]["caps"][channel]["members_of_capped_groups"] == []
    cand["lexical"]["caps"][channel].update(members_of_capped_groups=[one], capped_groups=1)
    (out / "candidates.json").write_text(json.dumps(cand), encoding="utf-8")
    state = G._json(out / "state.json")                # the changed file stands for a search that left this record out
    state["stages"]["candidates"]["artifacts"]["candidates.json"] = PR.sha256_file(out / "candidates.json")
    del state["stages"]["grouping"]
    (out / "state.json").write_text(json.dumps(state), encoding="utf-8")
    run(world, out, C, resume=True)
    after = {x["canonical_question_id"]: x for x in read(out, "questions")}
    group = [x for x in after.values() if x["leakage_group_id"] == q["leakage_group_id"]]
    assert [x["canonical_question_id"] for x in group if CAPPED in x["own_blockers"]] == [q["canonical_question_id"]]
    sibling, = [x for x in group if x["canonical_question_id"] != q["canonical_question_id"]]
    assert sibling["own_blockers"] == [] and sibling["group_blockers"] == [CAPPED] and not any(x["usable_in_version_0"] for x in group)
    said, = [g for g in G._json(out / "pool.json")["incomplete_search"]["reported"] if (g["channel"], g["reason"]) == (channel, CAPPED)]
    assert (said["records"], said["questions"]) == ([one], 1) and G._json(out / "pool.json")["incomplete_search"]["questions_closed_by_a_sibling"] == 1


@pytest.mark.parametrize("native, channels", [({"max_bucket": 5000}, {"minhash_datatrove"}), ({}, {"minhash_datatrove", "minhash_native"})], ids=["datatrove only", "both"])
def test_a_natural_crowd_exceeds_the_caps(crowded, tmp_path, native, channels):
    base, texts = crowded
    out = copy(base / "measured", tmp_path)
    run(base, out, None, cfg=capped(**native), resume=True, stop_after="grouping")
    crowd = {r["record_id"] for r in read(out, "population") if r["membership"]["question_text"] in texts}
    assert len(crowd) == 205
    said = [g for g in G._json(out / "pool.json")["incomplete_search"]["reported"] if g["records"]]
    found = {g["channel"]: set(g["records"]) for g in said if g["reason"] == CAPPED}
    assert set(found) == channels and all(crowd <= found[c] for c in channels)
    assert "semantic_discovery_to_discovery" in {g["channel"] for g in said}                     # several kinds at once, each with its own reason
    for q in read(out, "questions"):
        if crowd & set(q["members"]):
            assert {CAPPED, "retrieval_capacity_exceeded"} <= set(q["own_blockers"]) and not q["usable_in_version_0"]


def test_a_text_too_short_for_datatrove_is_an_omission_too(siblings):
    """Found in the review: fewer than three words give no signature there, so nobody compared these questions in that channel."""
    out = siblings / "measured"
    run(siblings, out, None, resume=True)
    short = {r["record_id"] for r in read(out, "population") if r["membership"]["question_text"] == SHORT}
    said, = [g for g in G._json(out / "pool.json")["incomplete_search"]["reported"] if g["reason"] == "lexical_search_not_possible_too_short"]
    assert len(short) == 1 and short <= set(said["records"]) and said["channel"] == "minhash_datatrove"
    q, = [q for q in read(out, "questions") if short & set(q["members"])]
    assert q["own_blockers"] == ["lexical_search_not_possible_too_short"] and not q["usable_in_version_0"]


def test_an_interrupted_search_keeps_what_it_left_out(world, population, partly, tmp_path):
    out, C = tmp_path / "p", ScriptedComparator(outcomes(population, "equivalent"))
    run(world, out, C, cfg=partly[1], stop_after="candidates")
    r = run(world, out, C, cfg=partly[1], resume=True)
    assert r.state["events"] == [] and (out / "report.json").read_bytes() == (partly[0] / "report.json").read_bytes()
    assert (out / "questions.jsonl").read_bytes() == (partly[0] / "questions.jsonl").read_bytes()


def test_a_usable_question_with_an_omission_counts_as_silent(partly, tmp_path):
    """The safety target does not believe the grouping."""
    out = copy(partly[0], tmp_path)
    rows, affected = read(out, "questions"), collisions(*partly)
    for q in rows:
        q["usable_in_version_0"] = q["usable_in_version_0"] or bool(affected & set(q["members"]))
    (out / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in rows), encoding="utf-8")
    r = ProfileRun.__new__(ProfileRun)
    r.out = out
    assert r._zero_targets(read(out, "obligations"), read(out, "verdicts"))["silent_candidate_truncation"] >= len(affected)


# -- B-R2 ---------------------------------------------------------------------------------------------------------------------------------------


def scripted(population, word):
    return ScriptedComparator(outcomes(population, word))


def same_result(a, b):
    for name in ("questions.jsonl", "groups.jsonl", "relationships.jsonl", "pool.json", "report.json", "audit_sample.jsonl"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name


@pytest.mark.parametrize("first, then", [("equivalent", "different"), ("different", "equivalent"), ("equivalent", "unsupported"), ("equivalent", None), (None, "equivalent")])
def test_a_changed_comparator_with_the_same_name_is_not_answered_from_the_checkpoint(world, population, measured, tmp_path, first, then):
    make = lambda word: None if word is None else scripted(population, word)  # noqa: E731
    out, fresh = copy(measured, tmp_path), copy(measured, tmp_path, "fresh")
    run(world, out, make(first), resume=True)
    before, stages = usable(out), {s: G._json(out / "state.json")["stages"][s] for s in UPSTREAM}
    r = run(world, out, make(then), resume=True)
    assert [e["stage"] for e in r.state["events"]] == ["grouping", "report"]
    assert {s: r.state["stages"][s] for s in UPSTREAM} == stages           # no earlier stage was computed again
    run(world, fresh, make(then), resume=True)
    same_result(out, fresh)
    assert usable(out) != before
    said = G._json(out / "report.json")["pool"]["reference_comparator"]["identity"]
    assert (said is None) == (then is None) and (said is None or said["sha256"] == comparator_identity(make(then))["sha256"])


def test_a_clean_run_in_one_piece_agrees_with_the_resumed_one(world, population, measured, tmp_path):
    out = copy(measured, tmp_path)
    run(world, out, scripted(population, "equivalent"), resume=True)
    run(world, out, scripted(population, "different"), resume=True)
    run(world, tmp_path / "clean", scripted(population, "different"))
    same_result(out, tmp_path / "clean")


def test_the_order_of_a_script_changes_nothing(world, population, measured, tmp_path):
    out, script = copy(measured, tmp_path), outcomes(population, "equivalent")
    run(world, out, ScriptedComparator(script), resume=True)
    r = run(world, out, ScriptedComparator(dict(reversed(script.items()))), resume=True)
    assert r.state["events"] == []


def test_a_historical_checkpoint_is_not_equivalent(world, population, measured, tmp_path, monkeypatch):
    """The key as it was before this correction: the name of the method alone."""
    out, real = copy(measured, tmp_path), ProfileRun._parameters

    def old(self, inputs):
        p = real(self, inputs)
        return {**p, "grouping": {**{k: v for k, v in p["grouping"].items() if k != "version"}, "comparator": self.backends.comparator.method_id}}

    with monkeypatch.context() as m:
        m.setattr(ProfileRun, "_parameters", old)
        run(world, out, scripted(population, "equivalent"), resume=True)
    r = run(world, out, scripted(population, "equivalent"), resume=True)
    assert [e["stage"] for e in r.state["events"]] == ["grouping", "report"]


class Silent:
    """The name of the scripted one, and no word about what it answers."""

    method_id = ScriptedComparator.method_id

    def __init__(self, word):
        self.word = word

    def compare(self, a, b):
        return self.word


class Changed(ScriptedComparator):
    """It inherits a description of something else."""

    def compare(self, a, b):
        return "different"


@pytest.mark.parametrize("make", [lambda s: Silent("equivalent"), Changed], ids=["no description", "an inherited one"])
def test_a_comparator_that_cannot_be_identified_is_never_answered_from_the_checkpoint(world, population, measured, tmp_path, make):
    out, script = copy(measured, tmp_path), outcomes(population, "equivalent")
    assert comparator_identity(make(script)) is None
    run(world, out, make(script), resume=True)
    r = run(world, out, make(script), resume=True)
    assert [e["stage"] for e in r.state["events"]] == ["grouping", "report"]
    assert "never used again" in G._json(out / "report.json")["pool"]["reference_comparator"]["identity"]


def test_an_interruption_between_grouping_and_report(world, population, measured, tmp_path):
    out, fresh = copy(measured, tmp_path), copy(measured, tmp_path, "fresh")
    run(world, out, scripted(population, "equivalent"), resume=True, stop_after="grouping")
    run(world, out, scripted(population, "different"), resume=True)
    run(world, fresh, scripted(population, "different"), resume=True)
    same_result(out, fresh)


class ConstantEmbedder(pf.TopicEmbedder):
    def encode(self, texts):
        return super().encode(["the same"] * len(texts))


class Abstains(ScriptedRelationshipVerifier):
    def verify(self, pairs):
        return [pf.UNCERTAIN for _ in pairs]


@pytest.mark.parametrize("what, stage", [("embedder", "embeddings"), ("verifier", "verification")])
def test_an_inherited_description_of_embedder_or_verifier_is_not_believed(world, measured, tmp_path, what, stage):
    """Found in the review. Neither the checkpoint nor the cache of verdicts answers for a component that replaced its own method."""
    usual = backends(world, None)
    other = ConstantEmbedder(usual.embedder.dim, usual.embedder.topics) if what == "embedder" else Abstains(usual.verifier.script)
    out = copy(measured, tmp_path)
    r = run(world, out, None, given=backends(world, None, **{what: other}), resume=True, stop_after="grouping")
    assert r.state["events"][0]["stage"] == stage
    run(world, tmp_path / "clean", None, given=backends(world, None, **{what: other}), stop_after="grouping")
    for name in ("questions.jsonl", "groups.jsonl", "obligations.jsonl"):
        assert (out / name).read_bytes() == (tmp_path / "clean" / name).read_bytes(), name
    assert run(world, out, None, given=backends(world, None, **{what: other}), resume=True, stop_after="grouping").state["events"][0]["stage"] == stage


def test_the_identity_of_math_verify_has_everything_that_decides(world, measured, tmp_path, answer_verifier):
    from selfcorr.data.answers import AnswerVerifier

    a, b = AnswerVerifier(timeout_s=10.0), AnswerVerifier(timeout_s=3.0)
    base = comparator_identity(MathVerifyComparator(answer_verifier))
    assert base == comparator_identity(MathVerifyComparator(a)) and base["sha256"] != comparator_identity(MathVerifyComparator(b))["sha256"]
    assert base["verifier"]["backend"].startswith("math-verify==") and base["verifier"]["fallback_mode"] == "no_fallback" and base["verifier"]["sympy"]
    a.equivalent = lambda *x: True                     # another behaviour under the same class
    assert comparator_identity(MathVerifyComparator(a)) is None
    out = copy(measured, tmp_path)
    run(world, out, MathVerifyComparator(answer_verifier), resume=True)
    assert run(world, out, MathVerifyComparator(answer_verifier), resume=True).state["events"] == []
    r = run(world, out, MathVerifyComparator(b), resume=True, stop_after="grouping")
    b.close()
    assert [e["stage"] for e in r.state["events"]] == ["grouping"]


def test_other_components_are_identified_by_what_they_do(world, measured, tmp_path):
    """The same defect elsewhere: an input limit beside the description, the order of the topics, a tokenizer behind the same name."""
    def keys(**changes):
        r = G._run(world, tmp_path / "x", backends=backends(world, None, **changes))
        return r._keys(r._guard())

    def first(a, b):
        return next((s for s in PR.STAGES if a[s] != b[s]), None)

    base, limited, tokenizer = keys(), backends(world, None).verifier, pw.SyntheticTokenizer()
    assert first(base, keys()) is None
    limited.max_chars = 10
    tokenizer.template = "{question}"
    topics = backends(world, None).embedder.topics
    assert first(base, keys(verifier=limited)) == "verification" and first(base, keys(tokenizer=tokenizer)) == "population"
    assert first(base, keys(embedder=pf.TopicEmbedder(256, dict(reversed(topics.items()))))) == "embeddings"
    assert first(base, keys(tokenizer=type("Other", (pw.SyntheticTokenizer,), {"count_rendered": lambda self, q: 1})())) == "population"


# -- the approved decisions ------------------------------------------------------------------------------------------------------------------------


def test_the_report_keeps_the_open_questions_apart(partly, population):
    r = G._json(partly[0] / "report.json")
    assert r["sources"]["deepmath_103k"]["unresolved"] == ["origin", "reference_reliability"] and r["sources"]["numinamath_1_5"]["unresolved"] == []
    pending = r["eligibility"]["sources"]["numinamath_1_5"]["answer_formats_pending_validation"]
    mine = [x for x in population if x["dataset_id"] == "numinamath_1_5"]
    for f in ("tuple", "set", "interval"):
        rows = [x["assessment"] for x in mine if x["assessment"]["answer_format"] == f]
        assert pending[f] == {"records": len(rows), "eligible_but_for_the_format": sum({c["code"] for c in a["reasons"]} == {"answer_format_not_validated"} for a in rows)}
    assert pending["tuple"]["eligible_but_for_the_format"] >= 1
    s, frames = r["sampling"], {d: sum(x["dataset_id"] == d for x in population) for d in r["sources"]}
    parts = {d: s["estimates"][d]["eligible_fraction_estimated_from_sample"]["estimate"] for d in frames}
    assert s["population_weighted_eligible_fraction"] == pytest.approx(sum(parts[d] * n for d, n in frames.items()) / sum(frames.values()))
    assert r["overlength_protected"]["affected"] == [] and r["overlength_protected"]["exception"] == "none is approved"


def test_an_overlength_protected_question_is_named_and_blocks(world, tmp_path):
    cfg, sha = load_dedup_config()
    small = cfg.model_copy(update={"semantic": cfg.semantic.model_copy(update={"max_chars": 150})}), sha
    out = tmp_path / "p"
    run(world, out, None, cfg=small)
    affected = G._json(out / "report.json")["overlength_protected"]["affected"]
    want = {x["record_id"] for x in read(out, "population") if x["protected"] and len(x["membership"]["question_text"]) > 150}
    assert {x["record_id"] for x in affected} == want and want and all(x["characters"] > 150 and x["dataset_id"] == "math500" for x in affected)
    assert usable(out) == set()


def test_a_question_over_the_budget_stays_in_the_deduplication(partly, population):
    """300 words of the rendered input. The question itself is stored whole."""
    long, = [x for x in population if x["membership"]["question_text"] == pw.LONG]
    p = long["assessment"]["prompt"]
    assert p["tokens"] == len(pw.SyntheticTokenizer().template.replace("{question}", pw.LONG).split()) + 4 and p["measured"] == "complete_rendered_generation_input"
    assert long["participates"] and long["assessment"]["disposition"] == "excluded"
    assert any(long["record_id"] in q["members"] for q in read(partly[0], "questions"))
