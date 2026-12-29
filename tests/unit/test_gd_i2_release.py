"""GD-I2: grouping at scale against the accepted small construction, conservative exclusion, the release contract, publication and continuity between versions."""

from __future__ import annotations

import json
import random
import shutil
from collections import Counter, defaultdict

import pytest

pytest.importorskip("numpy", reason="the V0 deduplication needs numpy")
pytest.importorskip("torch", reason="the V0 deduplication needs torch")

from selfcorr.contracts.pool import RetrievalEvidence, VerificationEvidence  # noqa: E402
from selfcorr.contracts.scoped_release import ScopedReleaseManifest, scoped_release_id  # noqa: E402
from selfcorr.data.store import atomic_write_json, sha256_file  # noqa: E402
from selfcorr.dedup.master_pool import PairEvidence, SourceItem, build_master_pool  # noqa: E402
from selfcorr.dedup.references import ScriptedComparator  # noqa: E402
from selfcorr.dedup.relationships import RelationshipVerdict  # noqa: E402
from selfcorr.dedup.release import ReleaseConflictError, ReleaseValidationError  # noqa: E402
from selfcorr.dedup.v0 import lineage as L  # noqa: E402
from selfcorr.dedup.v0 import processing as P  # noqa: E402
from selfcorr.dedup.v0 import qualify as Q  # noqa: E402
from selfcorr.dedup.v0 import release as R  # noqa: E402
from selfcorr.dedup.v0.config import load_pipeline_config  # noqa: E402
from selfcorr.dedup.v0.grouping import bridges  # noqa: E402
from selfcorr.dedup.v0.pipeline import OPERATIONS, Run, outside_repository, permissions, require_operation  # noqa: E402
from selfcorr.dedup.v0.state import StateError  # noqa: E402
from selfcorr.errors import SafetyGateError, SchemaError  # noqa: E402
from selfcorr.contracts.pool import SourceMembership  # noqa: E402
from selfcorr.testing import v0_world as W  # noqa: E402

NOW = "2026-12-28T00:00:00+00:00"
LENIENT = {"systematic_failure": {"min_pairs": 1, "max_unresolved_fraction": 1.0}}


class World:
    def __init__(self, root, items, script=None, cfg=None, comparator=None, name="run", permission=None, embedder=None):
        self.root, self.items = root, items
        self.inv = W.write_inventory(root / f"inv-{name}", items)
        self.run = Run(root / name, self.inv, cfg or W.config(verification=LENIENT), create=True)
        W.retrieve(self.run, items, embedder)
        self.ev = P.Evidence(root / f"ev-{name}" / "e.sqlite")
        self.provider = W.FakeProvider(root / f"provider-{name}")
        self.provider.set(script=script or {})
        self.v = W.verify(self.run, self.ev, self.provider, allowed=permission)
        self.comparator = comparator or ScriptedComparator({})
        self.diagnostics = self.run.group(self.comparator, created_at=NOW)["detail"]["diagnostics"]

    def release(self, to="out", **kw):
        return self.run.release(self.root / to, created_at=NOW, **kw)

    def questions(self):
        """text tag -> (question id, group, status, own status, reasons)"""
        out = {}
        for text, *row, reasons in self.run.state.db.execute("SELECT text, q.id, q.grp, q.status, q.own_status, q.reasons FROM question q JOIN component c ON c.root = q.root JOIN node n ON n.num = c.num JOIN content ON sha = n.rendering"):
            out[W.TAG.search(text.lower()).group(1) + "." + W.TAG.search(text.lower()).group(2)] = (*row, json.loads(reasons))
        return out

    def close(self):
        self.run.close()
        self.ev.close()


@pytest.fixture
def make(tmp_path):
    made = []

    def build(*a, **kw):
        made.append(World(tmp_path, *a, **kw))
        return made[-1]

    yield build
    for w in made:
        w.close()


def everybody(script):
    return {f"fake-{n}": script for n in ("small", "middle", "large")}


# -- the accepted construction ----------------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_groups_and_statuses_equal_the_accepted_construction(make, seed):
    rng = random.Random(seed)
    items, answers = [], ["7", "8", None]
    for f in range(6):
        for m in range(rng.choice([2, 3, 5])):
            items.append(W.item(W.question(f, m), source=rng.choice([W.ACTIVE, W.ACTIVE, W.ACTIVE, "gsm8k", "math500"]), answer=rng.choice(answers)))
    items += [W.item(W.question(8, 0), source="gsm8k"), W.item(W.question(9, 0)), dict(items[0]), {**items[3], "source": W.ACTIVE}]          # identical tasks in two records
    script = {f"{f}.{a}|{f}.{b}": rng.choice([W.SAME, W.LEAK, W.LEAK, W.DIFFERENT, W.UNSURE]) for f in range(6) for a in range(5) for b in range(a + 1, 5)}
    comparator = ScriptedComparator({frozenset(("7", "8")): rng.choice(["different", "equivalent", "unsupported"])})
    w = make(items, everybody(script), comparator=comparator)
    db = w.run.state.db
    prov = w.run.provenance(NOW)
    src = {i: SourceItem(SourceMembership.model_validate_json(m), s, r) for i, m, s, r in db.execute("SELECT id, membership, answer_status, reliability FROM record")}
    text = dict(db.execute("SELECT record.id, text FROM record JOIN content ON sha = record.rendering").fetchall())
    ids = dict(db.execute("SELECT num, id FROM node").fetchall())
    pairs = []
    for a, b, required in db.execute("SELECT a, b, required FROM pair").fetchall():
        x, y = sorted((ids[a], ids[b]))
        said = script.get("|".join(sorted(W.TAG.search(text[i].lower()).group(0)[5:] for i in (x, y)))) or W.truth(text[x], text[y])
        v = RelationshipVerdict(said["equivalence"], said["leakage_relevance"], tuple(said["leakage_basis"]), "") if required else None
        got = _evidence(db, a, b)
        pairs.append(PairEvidence(x, y, retrieval=got, verdict=v, verification=VerificationEvidence(method="equivalence_judge", verifier_id="x") if v else None, required=bool(required)))
    for num, node, rec in db.execute("SELECT o.num, n.id, o.id FROM node_of o JOIN node n USING (num) WHERE n.id != o.id").fetchall():
        pairs.append(PairEvidence(node, rec, identity=True))
    want = build_master_pool(list(src.values()), pairs, provenance=prov, comparator=comparator)
    release = w.release()
    have = {q["canonical_question_id"]: q for q in release.rows("canonical_questions")}
    status = {q.canonical_question_id: q.pool_status for q in want.questions}
    group = {m: g for g in want.groups for m in g.members}
    assert set(have) == set(status) and {g["leakage_group_id"]: g["members"] for g in release.rows("leakage_groups")} == {g.leakage_group_id: g.members for g in want.groups}
    for q in want.questions:
        i, h = q.canonical_question_id, have[q.canonical_question_id]
        assert [m["source_record_id"] for m in h["members"]] == [m.source_record_id for m in q.members] and h["protected_overlap"] == q.protected_overlap
        assert h["references"] == q.references.model_dump(mode="json") and len(h["equivalence_relationship_ids"]) == len(q.equivalence_relationship_ids)
        # the refinement: an open question also closes the rest of its group; nothing else differs
        opened = any(status[m] in ("pending_review", "quarantined") for m in group[i].members)
        assert h["pool_status"] == ("excluded" if status[i] == "eligible" and opened else status[i])
    assert Counter(status.values())["eligible"] >= release.manifest.populations["retained"].count
    assert {r["relationship_id"] for r in release.rows("unresolved")} <= {r["relationship_id"] for r in release.rows("relationships")}


def _evidence(db, a, b):
    r = json.loads(db.execute("SELECT body FROM relation WHERE a = ? AND b = ?", (a, b)).fetchone()[0])
    return [RetrievalEvidence.model_validate(e) for k, v in r.items() if isinstance(v, list) and v and isinstance(v[0], dict) and "method" in v[0] for e in v]


# -- conservative exclusion ---------------------------------------------------------------------------------------------------------------------------------------------------


def test_uncertainty_closes_both_endpoints_and_their_complete_groups_and_nothing_more(make):
    # family 1: 0-1 leak, 1-2 leak, 0-2 different; family 2 the same; the only bridge 1.2|2.0 is not a candidate. 3.0|3.1 is unresolved, 3.1|3.2 leak
    items = [W.item(W.question(f, m)) for f in (1, 2, 3) for m in range(3)] + [W.item(W.question(9, 0), source="gsm8k")]
    script = {"3.0|3.1": W.UNSURE, "3.0|3.2": W.DIFFERENT, "1.0|1.2": W.DIFFERENT}
    w = make(items, everybody(script))
    q = w.questions()
    assert q["3.0"][2:4] == q["3.1"][2:4] == ("pending_review", "pending_review") and q["3.2"][2:4] == ("excluded", "eligible")
    assert any("conservative_exclusion" in r for r in q["3.2"][4]) and any("unresolved_relationship" in r for r in q["3.0"][4])
    assert all(q[f"{f}.{m}"][2] == "eligible" for f in (1, 2) for m in range(3)) and q["1.0"][1] == q["1.2"][1]      # transitive: one group although the two differ
    s = w.diagnostics["structure"]
    assert s["transitive_only_pairs"] == 1 and s["bridge_questions"] >= 1
    r = w.release()
    row, = r.rows("unresolved")
    assert row["required"] and [a["verifier"] for a in row["attempts"]] == ["small", "middle", "large"] and {a["verdict"]["equivalence"] for a in row["attempts"]} == {"uncertain"}
    assert (r.manifest.populations["retained"].count, r.manifest.processing.unresolved_required_relationships) == (6, 1)
    assert r.manifest.retained_population == "complete_after_conservative_exclusion" and not r.manifest.scientifically_qualified


def test_contradictions_references_and_protection_close_groups(make):
    items = [W.item(W.question(1, m)) for m in range(3)]                             # 0=1, 1=2, 0 and 2 verified different: a transitive contradiction
    items += [W.item(W.question(2, 0), answer="7"), W.item(W.question(2, 0, 1), answer="8"), W.item(W.question(2, 1))]          # equal questions with different references
    items += [W.item(W.question(3, 0)), W.item(W.question(3, 1)), W.item(W.question(3, 2), source="math500"), W.item(W.question(9, 0), source="gsm8k")]
    script = {"1.0|1.1": W.SAME, "1.1|1.2": W.SAME, "1.0|1.2": W.DIFFERENT, "3.0|3.2": W.DIFFERENT}                               # 3.0 touches the protected question only through 3.1
    w = make(items, everybody(script), comparator=ScriptedComparator({frozenset(("7", "8")): "different"}))
    q = w.questions()
    assert q["1.0"][0] == q["1.2"][0] and q["1.0"][2] == "pending_review" and any("inconsistent_equivalence" in r for r in q["1.0"][4])
    assert q["2.0"][2] == "quarantined" and q["2.1"][2] == "excluded"
    assert q["3.0"][2] == q["3.1"][2] == q["3.2"][2] == "excluded" and any("protected_leakage_group" in r for r in q["3.0"][4])
    assert w.diagnostics["inconsistent_equivalence"] == 1 and w.release().manifest.populations["retained"].count == 0


def test_conflicting_leakage_between_the_same_questions_joins_and_is_reported(make):
    items = [W.item(W.question(1, 0)), W.item(W.question(1, 1)), W.item(W.question(1, 2)), W.item(W.question(9, 0), source="gsm8k")]
    w = make(items, everybody({"1.0|1.1": W.SAME, "1.0|1.2": W.LEAK, "1.1|1.2": W.DIFFERENT}))
    q = w.questions()
    assert w.diagnostics["question_pairs_with_conflicting_leakage"] == 1 and q["1.0"][1] == q["1.2"][1]
    w.release()


def test_the_wording_is_an_eligible_original_and_never_repaired(make):
    items = [W.item(W.question(1, 0), rank=10), W.item(W.question(1, 0, 1), rank=0), W.item(W.question(1, 0, 2), rank=0), W.item(W.question(2, 0), rank=10), W.item(W.question(9, 0), source="gsm8k")]
    w = make(items)
    q = w.questions()
    texts = dict(w.run.state.db.execute("SELECT id, text FROM record JOIN content ON sha = rendering"))
    chosen = w.run.state.db.execute("SELECT wording FROM question WHERE id = ?", (q["1.0"][0],)).fetchone()[0]
    from hashlib import sha256

    good = [i for i, t in texts.items() if t in (W.question(1, 0, 1), W.question(1, 0, 2))]
    assert chosen == min(good, key=lambda i: sha256(f"representative|20261225|{i}".encode()).hexdigest())            # the accepted seeded draw among suitable wordings
    assert q["1.0"][2] == "eligible" and q["2.0"][2] == "excluded" and "no_eligible_original_wording" in q["2.0"][4]


def test_a_local_search_gap_closes_its_group(make):
    items = [W.item(W.question(1, 0) + " x" * 300), W.item(W.question(1, 1)), W.item(W.question(2, 0)), W.item(W.question(9, 0), source="gsm8k")]
    w = make(items)
    q = w.questions()
    assert "search_incomplete" in " ".join(q["1.0"][4]) and q["1.0"][2] == "pending_review" and q["2.0"][2] == "eligible"
    assert [g["scope"] for g in w.release().rows("gaps")] == ["local"]


# -- what refuses the whole release ---------------------------------------------------------------------------------------------------------------------------------------------


def test_global_blockers_are_never_treated_as_local(make):
    base = [W.item(W.question(1, 0)), W.item(W.question(1, 1)), W.item(W.question(9, 0), source="gsm8k")]
    long = make(base + [W.item(W.question(7, 0) + " y" * 300, source="math500")], name="long")
    assert any("protected questions" in b and "too_long" in b for b in long.run.blockers())
    no_text = make(base + [W.item(None, source="math500")], name="text")
    assert any("no question text" in b for b in no_text.run.blockers())
    bad = make(base, everybody({"1.0|1.1": W.UNSURE}), cfg=W.config(verification={"systematic_failure": {"min_pairs": 1, "max_unresolved_fraction": 0.5}}), name="fail")
    assert any("systematic verifier failure" in b for b in bad.run.blockers())
    undefined = make(base, cfg=W.config(verification={"systematic_failure": None}), name="none")
    assert any("extent of the uncertainty is undefined" in b for b in undefined.run.blockers())
    crowd = make([W.item(W.question(1, m)) for m in range(12)] + base[2:] + [W.item(W.question(1, 20), source="math500")], name="crowd",
                 cfg=W.config(verification=LENIENT, retrieval={"recovery": {"enabled": False, "max_neighbors_per_query": 5, "queries_per_unit": 5}}))
    assert any("retrieval_capacity_exceeded" in b for b in crowd.run.blockers())
    for w in (long, no_text, bad, undefined, crowd):
        with pytest.raises(ReleaseValidationError, match="refused"):
            w.release()
        assert not (w.root / "out").exists() or not any((w.root / "out").iterdir())


def test_unfinished_verification_is_no_local_uncertainty(make):
    w = make([W.item(W.question(1, 0)), W.item(W.question(1, 1)), W.item(W.question(9, 0), source="gsm8k")], everybody({}))
    larger = make([W.item(W.question(1, m)) for m in range(3)] + [W.item(W.question(9, 0), source="gsm8k")], name="open")
    v = larger.run.verification(w.ev, W.permission(), campaign="test-1")             # evidence for one of three pairs
    v.resolve()
    larger.run.group(larger.comparator, created_at=NOW)
    with pytest.raises(ReleaseValidationError, match="2 required relationships were not processed"):
        larger.release()


def test_a_forbidden_comparison_excludes_both_questions(make):
    d = W.permission().model_dump(mode="json")
    d["sources"]["math500"] = {"status": "unresolved"}
    items = [W.item(W.question(1, 0)), W.item(W.question(1, 1)), W.item(W.question(1, 9), source="math500"), W.item(W.question(2, 0)), W.item(W.question(9, 0), source="gsm8k")]
    w = make(items, permission=P.ExternalProcessing.model_validate(d))
    q = w.questions()
    assert q["1.0"][2] == q["1.1"][2] == "pending_review" and q["2.0"][2] == "eligible"
    assert all("not permitted" in r["reason"] for r in w.release().rows("unresolved"))


# -- validation ---------------------------------------------------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def published(tmp_path_factory):
    root = tmp_path_factory.mktemp("published")
    items = [W.item(W.question(1, m)) for m in range(3)] + [W.item(W.question(1, 0, 1)), W.item(W.question(2, 0)), W.item(W.question(2, 1)), W.item(W.question(3, 0)), W.item(W.question(3, 5), source="gsm8k"),
                                                            W.item(W.question(4, 0)), W.item(W.question(4, 0)), W.item(W.question(5, 0), source="gsm8k"), W.item(W.question(5, 1), source="math500")]
    items += [W.item(W.question(6, m)) for m in range(3)]                            # 6.2 has no open relationship itself, only its group has
    w = World(root, items, everybody({"2.0|2.1": W.UNSURE, "6.0|6.1": W.UNSURE, "6.1|6.2": W.LEAK, "6.0|6.2": W.DIFFERENT}))
    release = w.release()
    yield w, release
    w.close()


def forge(source, root, change):
    """A copy whose content was changed by somebody who also repairs every digest and the identity of the release."""
    d = root / "forged"
    shutil.copytree(source, d)
    rows = {p: [json.loads(x) for x in (d / f).read_text(encoding="utf-8").splitlines()] for p, f in R.FILE.items()}
    m = json.loads((d / R.MANIFEST_FILE).read_text(encoding="utf-8"))
    change(rows, m)
    import hashlib

    for p, content in rows.items():
        m["populations"][p] = {"count": len(content), "content_sha256": hashlib.sha256(b"".join(R._canonical(R._strip(r)).encode() + b"\n" for r in content)).hexdigest()}
    m["release_id"] = scoped_release_id(m)
    for p, content in rows.items():
        (d / R.FILE[p]).write_text("".join(R._canonical({**r, "dedup_release_id": m["release_id"]} if "dedup_release_id" in r else r) + "\n" for r in content), encoding="utf-8", newline="\n")
    atomic_write_json(d / R.MANIFEST_FILE, m)
    index = json.loads((d / R.INDEX_FILE).read_text(encoding="utf-8"))
    atomic_write_json(d / R.INDEX_FILE, {**index, "release_id": m["release_id"], "files": {n: sha256_file(d / n) for n in index["files"]}})
    final = root / m["release_id"]
    d.rename(final)
    return final


def _find(rows, name, **want):
    return next(r for r in rows[name] if all(r.get(k) == v for k, v in want.items()))


def _retain(rows, m, status):
    """Move a question that must stay excluded into the retained population, consistently."""
    q = _find(rows, "canonical_questions", pool_status=status)
    w = next(x for x in q["members"] if x["source_record_id"] == q["wording"]["source_record_id"])
    q.update(pool_status="eligible", status_reasons=[])
    rows["exclusions"] = [r for r in rows["exclusions"] if r["canonical_question_id"] != q["canonical_question_id"]]
    rows["retained"] = sorted([*rows["retained"], {"canonical_question_id": q["canonical_question_id"], "leakage_group_id": q["leakage_group_id"], "wording_record_id": w["source_record_id"], "source": w["dataset_id"],
                                                   "collection": None}], key=lambda r: r["canonical_question_id"])
    m["status_counts"][status] -= 1
    m["status_counts"]["eligible"] += 1


def _retain_neighbor(rows, m):
    """A question without any open relationship of its own whose group contains an open one."""
    open_groups = {g for u in rows["unresolved"] for g in u["groups"]}
    named = {q for u in rows["unresolved"] for q in u["questions"]}
    q = next(q for q in rows["canonical_questions"] if q["leakage_group_id"] in open_groups and q["canonical_question_id"] not in named and q["pool_status"] == "excluded" and not q["protected_overlap"])
    rows["canonical_questions"].sort(key=lambda x: x is not q)
    _retain(rows, m, "excluded")
    rows["canonical_questions"].sort(key=lambda x: x["canonical_question_id"])


def _drop_unresolved(rows, m):
    gone = next(r for r in rows["unresolved"] if r["required"])
    rows["unresolved"].remove(gone)
    m["processing"]["unresolved_required_relationships"] -= 1


def _hide_unresolved(rows, m):
    gone = next(r for r in rows["unresolved"] if r["required"])
    _drop_unresolved(rows, m)
    rows["relationships"] = [r for r in rows["relationships"] if r["relationship_id"] != gone["relationship_id"]]


def _global_gap(rows, m):
    rows["gaps"] = [{"record_id": rows["canonical_questions"][0]["members"][0]["source_record_id"], "channel": "semantic", "reason": "x", "scope": "global"}]


def _claim_restriction(rows, m):
    q = _find(rows, "canonical_questions", pool_status="eligible")
    rows["gaps"] = [{"record_id": q["members"][0]["source_record_id"], "channel": "minhash_datatrove", "reason": "x", "scope": "restriction"}]


def _lose_member(rows, m):
    next(q for q in rows["canonical_questions"] if len(q["members"]) > 1)["members"].pop()


FORGERIES = {
    "nothing": (lambda rows, m: None, None), "open question retained": (lambda r, m: _retain(r, m, "pending_review"), "must be excluded|not marked as open"),
    "closed neighbor or protected retained": (lambda r, m: _retain(r, m, "excluded"), "must be excluded|eligible"), "neighbor of an open question retained": (_retain_neighbor, "a retained question belongs to a group that must be excluded"), "unresolved relationship not listed": (_drop_unresolved, "unresolved"),
    "unresolved relationship called verified": (lambda r, m: _find(r, "relationships", status="uncertain").update(status="verified"), "."),
    "global gap": (_global_gap, "whole release"), "restriction claimed for discovery": (_claim_restriction, "claimed for a discovery record"), "lost membership": (_lose_member, "."),
    "group split": (lambda r, m: next(g for g in r["leakage_groups"] if len(g["members"]) > 1)["members"].pop(), "."),
    "protection removed": (lambda r, m: _find(r, "canonical_questions", protected_overlap=True).update(protected_overlap=False), "."),
    "relationship dropped": (lambda r, m: r["relationships"].remove(_find(r, "relationships", status="verified", subject_kind="canonical_question")), "."),
    "wording of another question": (lambda r, m: r["retained"][0].update(wording_record_id=r["retained"][1]["wording_record_id"]), "retained list differs"),
    "source missing": (lambda r, m: m["source_inventory"].remove(next(s for s in m["source_inventory"] if s["dataset_id"] == "math500")), "."),
    "source count": (lambda r, m: next(s for s in m["source_inventory"] if s["dataset_id"] == "gsm8k").update(records=99), "source inventory"),
    "approved": (lambda r, m: m.update(scientifically_approved=True), "."), "scientific": (lambda r, m: m.update(release_kind="scientific"), "infrastructure_test"),
    "restriction of a stranger": (lambda r, m: (r["restrictions"].append({"canonical_question_id": "cq_" + "0" * 24, "leakage_group_id": "lg_x", "direct": [], "group_uses": ["generated"], "unmatched_records": [], "forbids": [], "conflict": False}), m["lineage"].update(questions_with_restrictions=1)), "unknown question"),
    "reasons rewritten": (lambda r, m: r["exclusions"][0].update(reasons=["fine"]), "list of exclusions differs")}


@pytest.mark.parametrize("name", FORGERIES)
def test_a_consistent_forgery_does_not_pass(published, tmp_path, name):
    change, text = FORGERIES[name]
    d = forge(published[1].directory, tmp_path, change)
    if text is None:
        assert R.load(d, inventory=published[0].inv).manifest.release_id == published[1].manifest.release_id
        return
    with pytest.raises(ReleaseValidationError, match=text):
        R.load(d)


def _eligible(rows):
    return _find(rows, "canonical_questions", pool_status="eligible")["members"][0]["source_record_id"]


HOLES = {
    "gap without scope": lambda r, m: r["gaps"].append({"record_id": _eligible(r), "channel": "semantic", "reason": "x", "scope": None}),
    "empty retained row": lambda r, m: r["retained"][0].update(leakage_group_id=None, wording_record_id=None, source=None),
    "empty exclusion": lambda r, m: r["exclusions"][0].update(status=None, leakage_group_id=None),
    "impossible status": lambda r, m: r["exclusions"][0].update(own_status="nonsense"),
    "surplus field": lambda r, m: r["retained"][0].update(note="x"), "missing field": lambda r, m: r["unresolved"][0].pop("attempts"),
    "required relationships": lambda r, m: m["processing"].update(required_relationships=1), "other collection": lambda r, m: r["retained"][0].update(collection="amc_aime")}


@pytest.mark.parametrize("name", HOLES)
def test_empty_values_do_not_switch_a_comparison_off(published, tmp_path, name):
    d = forge(published[1].directory, tmp_path, HOLES[name])
    with pytest.raises(ReleaseValidationError, match="another form|required relationships|other collections|status before the closure"):
        R.load(d, inventory=published[0].inv)


def test_a_new_release_beside_unnamed_earlier_ones_is_refused(make):
    items = [W.item(W.question(1, 0)), W.item(W.question(1, 1)), W.item(W.question(9, 0), source="gsm8k")]
    r1 = make(items, name="old").release("same")
    new = make(items, everybody({"1.0|1.1": W.DIFFERENT}), name="new")
    with pytest.raises(SafetyGateError, match="names each of them"):
        new.release("same")
    assert new.release("same", previous=[(r1, _uses(r1))]).manifest.lineage.previous_release_ids == [r1.manifest.release_id]


def test_a_dropped_unresolved_pair_needs_the_processing_evidence_to_be_seen(published, tmp_path):
    """If somebody removes a relationship everywhere, the files alone are consistent. The endpoints stay excluded; the identity of the release and of its stages is another one."""
    d = forge(published[1].directory, tmp_path, _hide_unresolved)
    try:
        other = R.load(d)
    except ReleaseValidationError:
        return
    assert other.manifest.release_id != published[1].manifest.release_id


@pytest.mark.parametrize("name", [*R.FILE.values(), R.DIAGNOSTICS, R.MANIFEST_FILE])
def test_truncated_missing_and_foreign_files(published, tmp_path, name):
    d = tmp_path / published[1].directory.name
    shutil.copytree(published[1].directory, d)
    f = d / name
    data = f.read_bytes()
    f.write_bytes(data[:-1] if data else b"{}\n")
    with pytest.raises(ReleaseValidationError):
        R.load(d)
    f.unlink()
    with pytest.raises(ReleaseValidationError):
        R.load(d)
    f.write_bytes(data)
    R.load(d)
    (d / "notes.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ReleaseValidationError, match="not listed"):
        R.load(d)


def test_other_inventory_other_name_and_changes_after_loading(published, tmp_path):
    w, release = published
    other = W.write_inventory(tmp_path / "other", [W.item(W.question(1, 0)), W.item("x", source="gsm8k")])
    with pytest.raises(ReleaseValidationError, match="another inventory"):
        R.load(release.directory, inventory=other)
    d = tmp_path / "drel_000000000000000000000000"
    shutil.copytree(release.directory, d)
    with pytest.raises(ReleaseValidationError, match="name of its release"):
        R.load(d)
    d2 = tmp_path / release.directory.name
    d.rename(d2)
    again = R.load(d2)
    f = d2 / R.FILE["retained"]
    f.write_bytes(f.read_bytes().replace(b"olympiads", b"olympiadz", 1))
    with pytest.raises(ReleaseValidationError, match="changed after"):
        list(again.rows("retained"))


def test_status_is_four_separate_statements_and_scientific_use_is_refused(published):
    s = R.status(published[1])
    assert s["structurally_valid"] and s["retained_population"].startswith("complete") and not s["scientifically_qualified"] and not s["scientifically_approved"]
    with pytest.raises(SafetyGateError, match="no approval"):
        R.require_scientific(published[1])
    m = json.loads((published[1].directory / R.MANIFEST_FILE).read_text(encoding="utf-8"))
    for bad in ({"scientifically_qualified": True}, {"retained_population": "complete"}, {"contract": "strict"}):
        with pytest.raises((SchemaError, ValueError)):
            ScopedReleaseManifest.from_dict({**m, **bad})


def test_the_strict_contract_keeps_its_meaning(published):
    """D-172: the earlier loader does not accept the new contract, and a strict complete manifest still allows nothing unresolved."""
    from selfcorr.dedup import release as strict

    loaders = [getattr(strict, n) for n in ("load_release", "load", "validate_release") if hasattr(strict, n)]
    assert loaders
    with pytest.raises(Exception):  # noqa: B017 - whichever refusal, it is refused
        loaders[0](published[1].directory)


# -- publication --------------------------------------------------------------------------------------------------------------------------------------------------------------------


def test_interrupted_repeated_and_conflicting_publication(published, tmp_path):
    w, release = published
    with pytest.raises(RuntimeError, match="simulated interruption"):
        w.run.release(tmp_path / "r", created_at=NOW, _fail_before_commit=True)
    left = [p.name for p in (tmp_path / "r").iterdir()]
    assert len(left) == 1 and not left[0].startswith("drel_") or left[0] != release.manifest.release_id                # nothing has the name of a release
    with pytest.raises(ReleaseValidationError):
        R.load(tmp_path / "r" / left[0])
    done = w.run.release(tmp_path / "r", created_at=NOW)
    assert done.manifest.release_id == release.manifest.release_id and [p.name for p in (tmp_path / "r").iterdir()] == [release.manifest.release_id]
    before = {p.name: p.read_bytes() for p in done.directory.iterdir()}
    w.run.release(tmp_path / "r", created_at=NOW)                                    # the same content again: kept
    assert {p.name: p.read_bytes() for p in done.directory.iterdir()} == before
    f = done.directory / R.FILE["gaps"]
    f.write_bytes(b"{}\n")
    with pytest.raises(ReleaseConflictError, match="kept as it is"):
        w.run.release(tmp_path / "r", created_at=NOW)
    assert f.read_bytes() == b"{}\n"


def test_the_identity_does_not_depend_on_time_order_or_interruption(make):
    items = W.population(15, 6)
    a = make(items, name="a")
    ra = a.release("ra")
    b = Run(a.root / "b", a.inv, a.run.cfg, create=True)
    try:
        b.records(W.source(items, units=3))
        while True:
            try:
                b.embed(W.FamilyEmbedder(), stop_after=1)
                break
            except SafetyGateError:
                pass
        for s in ("search", "recover", "lexical", "pairs"):
            getattr(b, s)()
        with P.Evidence(a.root / "evb" / "e.sqlite") as ev:
            provider = W.FakeProvider(a.root / "pb")
            provider.set(order=5, answer_share=0.4)
            v = b.verification(ev, W.permission(), campaign="test-1")
            for k in range(12):
                for m in v.prepare("small")["manifests"]:
                    batch = v.submit(m, provider, authorization=P.SubmissionAuthorization(manifest=m, synthetic_test=True))["id"]
                    provider.finish()
                    v.inspect(provider)
                    v.import_results(batch, provider.results(batch))
                provider.set(order=k, answer_share=0.4 if k < 2 else 1.0)
            v.resolve()
        later = "2027-03-01T00:00:00+00:00"
        b.group(a.comparator, created_at=later)
        rb = b.release(a.root / "rb", created_at=later)
    finally:
        b.close()
    assert ra.manifest.release_id == rb.manifest.release_id and ra.manifest.provenance != rb.manifest.provenance
    assert {p: x.content_sha256 for p, x in ra.manifest.populations.items()} == {p: x.content_sha256 for p, x in rb.manifest.populations.items()}


def test_groups_are_rebuilt_after_an_interruption_and_changes_are_noticed(make, monkeypatch):
    w = make(W.population(10, 4))
    first = w.run.status()["stages"]["groups"]["sha256"]
    w.run.state.reopen("groups")
    from selfcorr.dedup.v0 import grouping

    with monkeypatch.context() as mp:
        mp.setattr(grouping, "_close", lambda state: (_ for _ in ()).throw(RuntimeError("stop")))
        with pytest.raises(RuntimeError):
            w.run.group(w.comparator, created_at=NOW)
    with pytest.raises(StateError, match="not finished"):
        w.release()
    w.run.group(w.comparator, created_at=NOW)
    assert w.run.status()["stages"]["groups"]["sha256"] == first
    w.run.state.db.execute("UPDATE question SET status = 'eligible'")
    w.run.state._checked.clear()
    with pytest.raises(StateError, match="not the ones that were sealed"):
        w.release()


# -- continuity ----------------------------------------------------------------------------------------------------------------------------------------------------------------------


def _uses(release, *uses, complete=True):
    return L.ExposureRecord.model_validate({"schema_version": 1, "release_id": release.manifest.release_id, "complete": complete,
                                            "uses": [{"canonical_question_id": q, "use": u, "reference": "record-1"} for q, u in uses]})


def test_earlier_uses_survive_a_new_grouping(make, tmp_path):
    items = [W.item(W.question(1, 0)), W.item(W.question(1, 1)), W.item(W.question(1, 2)), W.item(W.question(2, 0)), W.item(W.question(9, 0), source="gsm8k")]
    old = make(items, everybody({"1.0|1.1": W.DIFFERENT, "1.0|1.2": W.DIFFERENT, "1.1|1.2": W.DIFFERENT}), name="old")
    r1 = old.release("r1")
    q = old.questions()
    new = make(items, everybody({"1.0|1.1": W.SAME, "1.0|1.2": W.DIFFERENT, "1.1|1.2": W.LEAK}), name="new")
    r2 = new.release("r2", previous=[(r1, _uses(r1, (q["1.0"][0], "training"), (q["1.0"][0], "generated"), (q["1.2"][0], "natural_evaluation")))])
    rows = {r["canonical_question_id"]: r for r in r2.rows("restrictions")}
    n = new.questions()
    merged, other = rows[n["1.0"][0]], rows[n["1.2"][0]]
    assert n["1.0"][0] == n["1.1"][0] and n["1.0"][0] not in {x[0] for x in q.values()}              # a new identity
    assert {x["use"] for x in merged["direct"]} == {"training", "generated"} and merged["group_uses"] == ["generated", "natural_evaluation", "training"]
    assert merged["forbids"] == ["fitting", "independent_evaluation", "new_generation"] and other["forbids"] == ["fitting", "independent_evaluation"] and other["conflict"] and merged["conflict"]
    assert n["2.0"][0] not in rows and r2.manifest.lineage.previous_release_ids == [r1.manifest.release_id]
    assert L.compare(r1, r2) == {"old": r1.manifest.release_id, "new": r2.manifest.release_id, "unchanged": 3, "split": 0, "merged_into": 1, "records_only_in_old": 0, "records_only_in_new": 0}
    # a restriction is derived again from the uses: none of its statements can be softened
    for k, (change, text) in enumerate((
            (lambda r, m: r["restrictions"][0].update(forbids=[]), "what follows"), (lambda r, m: r["restrictions"][0].update(leakage_group_id="lg_nonsense"), "another group"),
            (lambda r, m: r["restrictions"][0].update(conflict=False), "what follows"), (lambda r, m: [x.update(group_uses=["generated"], **dict(zip(("forbids", "conflict"), R.consequences({y["use"] for y in x["direct"]}, {"generated"}))))
                                                                                                       for x in r["restrictions"]], "earlier uses of its group"),
            (lambda r, m: (r["restrictions"].pop(), m["lineage"].update(questions_with_restrictions=len(r["restrictions"]))), "no restriction|earlier uses"),
            (lambda r, m: next(x for x in r["restrictions"] if x["direct"])["direct"][0].update(release_id="drel_x"), "no predecessor"))):
        with pytest.raises(ReleaseValidationError, match=text):
            (tmp_path / str(k)).mkdir()
            R.load(forge(r2.directory, tmp_path / str(k), change), inventory=new.inv)
    # a question that is restricted only by its group cannot be left out either
    r2b = new.release("r2b", previous=[(r1, _uses(r1, (q["1.0"][0], "training")))])
    assert sorted(bool(x["direct"]) for x in r2b.rows("restrictions")) == [False, True]
    (tmp_path / "neighbor").mkdir()
    with pytest.raises(ReleaseValidationError, match="has no restriction"):
        R.load(forge(r2b.directory, tmp_path / "neighbor", lambda r, m: (r.update(restrictions=[x for x in r["restrictions"] if x["direct"]]), m["lineage"].update(questions_with_restrictions=1))), inventory=new.inv)
    # a third version has to know both
    third = make(items[:4] + [W.item(W.question(9, 0), source="gsm8k", row=4)], name="third")
    with pytest.raises(SafetyGateError, match="history has to be complete"):
        third.release("r3", previous=[(r2, _uses(r2))])
    r3 = third.release("r3", previous=[(r1, _uses(r1)), (r2, _uses(r2))])
    assert {u["use"] for r in r3.rows("restrictions") for u in r["direct"]} == {"training", "generated", "natural_evaluation"}                    # inherited through the second release


def test_uses_of_records_outside_the_new_scope_are_kept(make):
    items = [W.item(W.question(1, 0)), W.item(W.question(2, 0)), W.item(W.question(9, 0), source="gsm8k", row=50)]
    old = make(items, name="old")
    r1 = old.release("r1")
    q = old.questions()
    smaller = make([dict(items[0], row=0), items[2]], name="smaller")
    uses = _uses(r1, (q["1.0"][0], "generated"), (q["2.0"][0], "generated"))
    r2 = smaller.release("r2", previous=[(r1, uses)])
    lost = [x for r in r2.rows("restrictions") for x in r["unmatched_records"]]
    assert len(lost) == 1 and lost[0]["use"] == "generated"
    with pytest.raises(SafetyGateError, match="reconcile the versions"):
        smaller.release("r3", previous=[(r1, _uses(r1, (q["2.0"][0], "generated")))])
    with pytest.raises(SafetyGateError, match="not declared complete"):
        smaller.release("r3", previous=[(r1, _uses(r1, complete=False))])
    with pytest.raises(SchemaError, match="does not contain"):
        smaller.release("r3", previous=[(r1, _uses(r1, ("cq_" + "0" * 24, "generated")))])
    with pytest.raises(SchemaError, match="another release"):
        smaller.release("r3", previous=[(r1, uses), (r2, uses)])


def test_the_plan_of_an_expansion_counts_and_decides_nothing(tmp_path):
    a = W.write_inventory(tmp_path / "a", [W.item("one", row=0), W.item("two", row=1), W.item("p", source="gsm8k", row=2)])
    b = W.write_inventory(tmp_path / "b", [W.item("one", row=0), W.item("other", row=1), W.item("three", row=5), W.item("p", source="gsm8k", row=2)])
    p = L.expansion_plan(a, b)
    assert p["counts"] == {"records_added": 1, "records_changed": 1, "records_kept": 2, "records_removed": 0} and p["authorizes"] == [] and len(p["required_before_release"]) == 3


# -- permissions ----------------------------------------------------------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def genuine(tmp_path):
    """A header that calls itself genuine. Its records are invented all the same; it exists to be refused."""
    inv = W.write_inventory(tmp_path / "g", [W.item("one"), W.item("p", source="gsm8k")])
    from selfcorr.dedup.v0.scope import Inventory
    from selfcorr.storage.ids import content_digest

    h = {k: v for k, v in inv.header.items() if k != "inventory_sha256"}
    h["scope"] = {**h["scope"], "evidence_status": "genuine_upstream_files"}
    atomic_write_json(tmp_path / "g" / "inventory.json", {**h, "inventory_sha256": content_digest(h)})
    return Inventory(tmp_path / "g")


@pytest.mark.parametrize("name", OPERATIONS)
def test_every_scientific_operation_is_refused_by_itself(genuine, name):
    with pytest.raises(SafetyGateError, match=f"{name} is not authorized"):
        require_operation(name, genuine)
    assert permissions(genuine)[name]["state"] == "not authorized"


def test_no_state_is_created_for_a_genuine_inventory(genuine, tmp_path):
    with pytest.raises(SafetyGateError, match="not authorized"):
        Run(tmp_path / "run", genuine, W.config(), create=True)
    assert not (tmp_path / "run").exists() and len(OPERATIONS) == 9
    with pytest.raises(SafetyGateError, match="unknown operation"):
        require_operation("everything", genuine)


def test_nothing_private_goes_into_the_repository(repo_root):
    with pytest.raises(SafetyGateError, match="inside the repository"):
        outside_repository(repo_root / "runs" / "x")


# -- qualification designs ---------------------------------------------------------------------------------------------------------------------------------------------------------------


def test_the_retrieval_design_is_nested_proportional_and_repeatable(tmp_path):
    items = [W.item(f"question {i}", collection="cn_k12" if i % 4 else "olympiads") for i in range(80)] + [W.item(f"p {i}", source="gsm8k") for i in range(7)]
    inv, cfg = W.write_inventory(tmp_path / "i", items), W.config()
    d = Q.retrieval_design(inv, cfg)
    assert d == Q.retrieval_design(inv, cfg) and d["protected_index"] == {"records": 7, "complete": True} and d["authorizes"] == [] and d["grid"]["combinations"] == 24
    assert [(x["requested"], x["achieved"], x["shortfall"], x["complete_active_population"]) for x in d["indexes"]] == [(10, 10, 0, False), (30, 30, 0, False), (100000, 80, 99920, True)]
    small, large = (set(Q.index_members(inv, cfg, n)) for n in (10, 30))
    assert small < large and Counter(r["stratum"] for r in d["queries"]["rows"]) == {"cn_k12": 15, "olympiads": 5}
    assert sum(r["weight"] for r in d["queries"]["rows"]) == pytest.approx(80)
    values = {r["record_id"]: float(r["stratum"] == "olympiads") for r in d["queries"]["rows"]}
    assert Q.weighted_mean(d, values)["estimate"] == pytest.approx(0.25)
    values.popitem()
    assert Q.weighted_mean(d, values)["estimate"] is None


def test_the_shipped_design_has_the_approved_sizes(repo_root):
    q = load_pipeline_config(repo_root / "configs" / "dedup" / "v0_pipeline.yaml").qualification
    assert (q.seed, q.queries, q.nested_index_sizes) == (20261225, 1000, [10000, 50000, 200000]) and sum(Q.CHALLENGE.values()) == 2000


def test_the_workload_separates_measured_from_unknown(tmp_path):
    inv, cfg = W.write_inventory(tmp_path / "i", [W.item(f"q {i}") for i in range(10)] + [W.item("p", source="gsm8k")]), W.config()
    w = Q.workload(inv, cfg, {})
    assert w["records"]["value"] == 11 and w["candidate_pairs"]["value"] is None and w["candidate_pairs"]["basis"] == "unknown" and w["cost"]["small"]["value"] is None
    known = {"candidate_pairs_per_active_record": 2, "escalated_share": 0.1, "input_tokens_per_pair": 1e6, "output_tokens_per_pair": 1e6}
    w = Q.workload(inv, cfg, {k: {"value": v, "basis": "hypothetical", "source": "test"} for k, v in known.items()})
    assert w["cost"]["small"]["value"] == pytest.approx(20 * 3) and w["cost"]["large"]["value"] == pytest.approx(2 * 3) and w["cost"]["small"]["basis"] == "hypothetical"
    assert w["vector_products"]["value"] == 100 + 20


def test_the_frozen_rule_needs_every_metric_and_fresh_evidence():
    from selfcorr.dedup.statistics import proportion

    ident = {"challenge_sha256": "a" * 64, "pipeline_sha256": "b" * 64, "verifiers": {"small": "c"}, "candidate_policy_sha256": "d" * 64}
    f = Q.freeze_acceptance(metrics={"recall": 0.9, "precision": 0.9}, sampling="independent_families", **ident)
    good, weak, bad = (proportion([i < k for i in range(n)], range(n)) for k, n in ((400, 400), (28, 30), (200, 400)))
    judge = lambda **r: Q.judge_acceptance(f, r, identity=ident, looked_before=False)["outcome"]  # noqa: E731
    assert judge(recall=good, precision=good) == "all_tests_passed" and judge(recall=good, precision=bad) == "not_passed"
    assert judge(recall=good, precision=weak) == judge(recall=good) == "insufficient"
    assert Q.judge_acceptance(f, {"recall": good, "precision": good}, identity=ident, looked_before=False)["accepted"] is False
    w = Q.freeze_acceptance(metrics={"recall": 0.9}, sampling="weighted", **ident)
    assert Q.judge_acceptance(w, {"recall": good}, identity=ident, looked_before=False)["outcome"].startswith("insufficient")
    for kw in ({"identity": {**ident, "pipeline_sha256": "e" * 64}, "looked_before": False}, {"identity": ident, "looked_before": True}):
        with pytest.raises(SafetyGateError, match="fresh acceptance evidence"):
            Q.judge_acceptance(f, {"recall": good, "precision": good}, **kw)
    with pytest.raises(SafetyGateError, match="was changed"):
        Q.judge_acceptance({**f, "metrics": {"recall": 0.1}}, {"recall": good}, identity=ident, looked_before=False)


def test_the_audit_design_covers_retrieved_pairs_only():
    d = Q.audit_design([(f"p{i:04d}", "discovery" if i % 5 else "protected") for i in range(1000)], pairs=200)
    drawn = Counter(r["stratum"] for r in d["rows"])
    assert drawn == {"discovery": 160, "protected": 40} and "recall" in d["does_not_support"] and d["labels"] is None
    assert Q.audit_estimate(d, {})["estimate"] is None
    assert Q.audit_estimate(d, {r["record_id"]: r["stratum"] == "discovery" for r in d["rows"]})["estimate"] == pytest.approx(0.8)


def test_the_pilot_design_is_group_aware_and_leaves_used_questions_out(published, make):
    w, r = published
    d = Q.pilot_design(r, questions=2)
    kept = list(r.rows("retained"))
    assert "questions" not in d and d["frame_groups"] == len({x["leakage_group_id"] for x in kept}) < len(kept) and sum(d["allocation"].values()) == 2
    p = Q.pilot_design(r, questions=2, draw=True)["questions"]
    group = {x["canonical_question_id"]: x["leakage_group_id"] for x in kept}
    assert len({group[q] for q in p}) == 2 and p == Q.pilot_design(r, questions=2, draw=True)["questions"]
    assert (d["generations_per_question"], d["max_generated_tokens"], d["added_instructions"], d["adaptive_replacement"], d["annotation"]) == (1, 4096, None, False, {"annotators": 7, "questions_each": 100})


def test_bridges_and_chains_against_removal():
    rng = random.Random(4)
    for _ in range(30):
        n = rng.randint(2, 9)
        edges = {(a, b) for a in range(n) for b in range(a + 1, n) if rng.random() < 0.35} | {(i, i + 1) for i in range(n - 1)}
        named = [(f"n{a}", f"n{b}") for a, b in edges]

        def parts(skip):
            nodes = [i for i in range(n) if i != skip]
            seen, count = set(), 0
            near = defaultdict(set)
            for a, b in edges:
                if skip not in (a, b):
                    near[a].add(b)
                    near[b].add(a)
            for s in nodes:
                if s not in seen:
                    count += 1
                    todo = [s]
                    while todo:
                        x = todo.pop()
                        if x not in seen:
                            seen.add(x)
                            todo += near[x]
            return count

        assert bridges(named)[0] == {f"n{i}" for i in range(n) if n > 2 and parts(i) > 1}
