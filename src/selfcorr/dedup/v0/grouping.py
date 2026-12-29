"""Canonical questions, leakage groups and the conservative exclusion, in bounded memory (GA11-GA16, GR7-GR18).

The semantics are those of :func:`selfcorr.dedup.master_pool.build_master_pool`: components of verified equivalence become canonical questions,
components of verified leakage relevance between them become groups, and the two never share a union-find. Relationship and reference records are built by
the accepted functions; only the bookkeeping differs. In memory: two integers per node, and one canonical question or one group at a time.

After that comes the closure ``conservative-closure-v1`` (GR14-GR18). A canonical question is *open* if a required relationship of it is unresolved, its
equivalence evidence contradicts itself, its references are not settled, or a search left it out. An open question closes its whole leakage group: nothing of
the group is retained. The question itself stays ``pending_review`` or ``quarantined`` with its reasons and is never called verified; the others are ``excluded`` with
the reason. What touches a protected question is excluded as before. No group is ever split, however suspicious it looks."""

from __future__ import annotations

import hashlib
import json
from array import array
from collections import Counter
from itertools import groupby
from operator import itemgetter
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence

from ...contracts.pool import QuestionRelationship, ReferenceAnswerSet, RetrievalEvidence, SourceMembership, VerificationEvidence, canonical_question_id, leakage_group_id
from ...errors import ConfigError
from ...storage.ids import content_digest
from ..master_pool import LIFT_RULE, PairEvidence, SourceItem, _reference_set, _relationship, _source_relationship
from ..references import comparator_identity
from ..relationships import RelationshipVerdict
from ..task_context import TASK_CONTEXT_VERSION
from .state import State, StateError, batches

GROUPING = "gd-v0-grouping-v1"
EXCLUSION = "conservative-closure-v1"
LISTED = 100                                                                     # examples in a diagnostic list; every count covers everything
BRIDGE_LIMIT = 20000                                                             # questions of one group whose edges are held for the search for bridges
METHOD = {"exact_normalized": "exact_normalized", "identical_text": "exact_normalized", "template_group": "template_group", "minhash_datatrove": "minhash", "minhash_native": "minhash"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS component (num INTEGER PRIMARY KEY, root INT);
CREATE INDEX IF NOT EXISTS component_root ON component (root);
CREATE TABLE IF NOT EXISTS relation (a INT, b INT, id TEXT, outcome TEXT, equivalence TEXT, leakage TEXT, body TEXT, PRIMARY KEY (a, b)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS lifted (a TEXT, b TEXT, id TEXT, body TEXT, PRIMARY KEY (a, b)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS question (root INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, grp TEXT, members INT, protected INT, wording TEXT, refs TEXT, agreement TEXT, own_status TEXT, status TEXT, reasons TEXT);
CREATE INDEX IF NOT EXISTS question_grp ON question (grp, id);
"""
TABLES = {"component": "num", "relation": "a, b", "lifted": "a, b", "question": "root"}


class IntUnion:
    """Union-find over the numbers 1..n with the lowest member as root. Four bytes per entry."""

    def __init__(self, n: int):
        self.p = array("i", range(n + 1))

    def find(self, x: int) -> int:
        p = self.p
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)



def _evidence(rows: Sequence[Mapping], config: str) -> list[RetrievalEvidence]:
    return [RetrievalEvidence(method="semantic_embedding" if r["channel"].startswith("semantic") else METHOD[r["channel"]], score=r["score"], config_id=f"{r['channel']}:{config}")
            for r in rows]


def relationship(a: str, b: str, evidence: Sequence[Mapping], outcome: str, verdict: Optional[dict], decided_by: Optional[str], verifiers: Mapping[str, dict], returned: Mapping[str, Optional[str]],
                 required: bool, config: str, provenance: dict) -> tuple[QuestionRelationship, str]:
    """One record by the accepted rules. An outcome without a verdict is a candidate and claims nothing."""
    ver = None
    if verdict is not None:
        name = decided_by or "chain"
        i = verifiers.get(name)
        ver = VerificationEvidence(method="equivalence_judge", verifier_id=i["model"] if i else "verification-chain", verifier_revision=(i["snapshot"] or returned.get(name)) if i else None,
                                   backend=i["provider"] if i else None, config_sha256=i["sha256"] if i else content_digest({k: v["sha256"] for k, v in verifiers.items()}),
                                   notes=("campaign " + i["campaign"] + ("" if i["snapshot"] else "; mutable model name, frozen by campaign") if i else "no verifier decided the pair"))
    p = PairEvidence(a, b, _evidence(evidence, config), RelationshipVerdict.from_dict(verdict) if verdict else None, ver, required=required)
    rel, out = _source_relationship(p, provenance)
    if (out if out != "incomplete" else "uncertain") != outcome:
        raise StateError(f"a relationship became {out}, the stored outcome is {outcome}")
    return rel, out


def identity_relationship(node: str, member: str, provenance: dict) -> QuestionRelationship:
    """A member of an identity class and its first record: identical and complete task context (D-177)."""
    a, b = sorted((node, member))
    same = RetrievalEvidence(method="other", score=1.0, config_id=f"identical-complete-task-context:{TASK_CONTEXT_VERSION}")
    return _source_relationship(PairEvidence(a, b, [same], None, None, identity=True), provenance)[0]


def draw(seed: int, record_id: str) -> str:
    return hashlib.sha256(f"representative|{seed}|{record_id}".encode()).hexdigest()


def _content(rel: QuestionRelationship) -> str:
    """The relationship without its provenance. When a run took place is no content: the release adds its own provenance to every record."""
    return json.dumps({k: v for k, v in rel.to_dict().items() if k != "provenance"}, sort_keys=True, ensure_ascii=False)


def store(state: State, *, seed: int, provenance: dict, comparator: Any, resolutions: Optional[Mapping] = None, high_degree: Optional[int] = None, log: Callable = lambda m: None) -> dict:
    """Stage ``groups``, in one transaction per step. The stage is rebuilt completely if it was interrupted; it reads only sealed stages."""
    identity = comparator_identity(comparator) if comparator is not None else None
    if comparator is not None and identity is None:
        raise ConfigError("the reference comparator does not say what decides its outcomes")
    before = state.require("verdicts")
    resolutions = dict(resolutions or {})
    key = content_digest([before["sha256"], GROUPING, EXCLUSION, seed, identity, {k: v.model_dump(mode="json") for k, v in sorted(resolutions.items())},
                          {k: v for k, v in provenance.items() if k not in ("created_at", "run_id")}])
    if state.done("groups"):
        if state.seal_of("groups")["key"] == key:
            return state.require("groups", key)
        state.reopen("groups")
    db = state.db
    with state.transaction():
        for table in TABLES:
            db.execute(f"DELETE FROM {table}")
    n = db.execute("SELECT COALESCE(MAX(num), 0) FROM node").fetchone()[0]
    verifiers, returned = before["detail"]["verifiers"], before["detail"]["returned_models"]
    config = state.require("pairs")["detail"]["policy"]["sha256"][:16]

    # 1. relationship records and verified equivalence
    eq = IntUnion(n)

    def relations() -> Iterator[tuple]:
        for a, b, ia, ib, required, evidence, outcome, verdict, by in state.stream(
                "SELECT p.a, p.b, x.id, y.id, p.required, p.evidence, v.outcome, v.verdict, v.decided_by FROM pair p JOIN verdict v ON v.a = p.a AND v.b = p.b "
                "JOIN node x ON x.num = p.a JOIN node y ON y.num = p.b ORDER BY p.a, p.b"):
            rel, _ = relationship(ia, ib, json.loads(evidence), outcome, None if verdict is None else json.loads(verdict), by, verifiers, returned, bool(required), config, provenance)
            if rel.is_verified_equivalence:
                eq.union(a, b)
            yield a, b, rel.relationship_id, outcome, rel.equivalence, rel.leakage_relevance, _content(rel)

    with state.transaction():
        for part in batches(relations()):
            db.executemany("INSERT INTO relation VALUES (?,?,?,?,?,?,?)", part)
        for part in batches((i, eq.find(i)) for i in range(1, n + 1)):
            db.executemany("INSERT INTO component VALUES (?, ?)", part)
    log("[v0] relationships recorded")

    # 2. canonical questions
    members = "SELECT c.root, o.id FROM component c JOIN node_of o ON o.num = c.num ORDER BY c.root, o.id"
    with state.transaction():
        for part in batches((root, canonical_question_id(r[1] for r in rows)) for root, rows in groupby(state.stream(members), itemgetter(0))):
            db.executemany("INSERT INTO question (root, id) VALUES (?, ?)", part)

    # 3. verified leakage between different questions, one record per pair of questions, and the groups
    leak = IntUnion(n)
    lift = """SELECT MIN(x.id, y.id) AS ca, MAX(x.id, y.id) AS cb, MIN(r.id), COUNT(*), x.root, y.root FROM relation r JOIN component k ON k.num = r.a JOIN component l ON l.num = r.b
      JOIN question x ON x.root = k.root JOIN question y ON y.root = l.root
      WHERE r.outcome = 'verified' AND r.leakage = 'leakage_relevant' AND k.root != l.root GROUP BY ca, cb ORDER BY ca, cb"""

    def lifted() -> Iterator[tuple]:
        for ca, cb, ref, count, ra, rb in state.stream(lift):
            leak.union(ra, rb)
            basis = json.loads(db.execute("SELECT body FROM relation WHERE id = ?", (ref,)).fetchone()[0])["leakage_basis"]
            ver = VerificationEvidence(method="rule", verifier_id=LIFT_RULE, raw_verdict_ref=ref, notes=f"lifted from {count} verified source-record relationship(s) between members of the two "
                                                                                                        "canonical questions")
            rel = _relationship("canonical_question", ca, cb, status="verified", equivalence="not_equivalent", leakage="leakage_relevant", basis=basis, candidates=[], verification=ver,
                                provenance=provenance)
            yield ca, cb, rel.relationship_id, _content(rel)

    db.execute("CREATE INDEX IF NOT EXISTS relation_id ON relation (id)")
    with state.transaction():
        for part in batches(lifted()):
            db.executemany("INSERT INTO lifted VALUES (?,?,?,?)", part)
        db.execute("CREATE TEMP TABLE groot (root INTEGER PRIMARY KEY, g INT)")
        for part in batches((r, leak.find(r)) for (r,) in state.stream("SELECT root FROM question")):
            db.executemany("INSERT INTO groot VALUES (?, ?)", part)
        for part in batches((leakage_group_id(r[1] for r in rows), g) for g, rows in groupby(state.stream("SELECT g, id FROM groot JOIN question USING (root) ORDER BY g, id"), itemgetter(0))):
            db.executemany("UPDATE question SET grp = ? WHERE root IN (SELECT root FROM groot WHERE g = ?)", part)
        db.execute("DROP TABLE temp.groot")

    # 4. what is open, per question
    db.execute("CREATE TEMP TABLE why (root INT, n INT, text TEXT, PRIMARY KEY (root, n, text)) WITHOUT ROWID")
    try:
        db.execute("INSERT INTO why SELECT DISTINCT k.root, 0, 'inconsistent_equivalence_evidence: ' || r.id || ' is verified not-equivalent inside a verified-equivalence cluster' FROM relation r "
                   "JOIN component k ON k.num = r.a JOIN component l ON l.num = r.b WHERE k.root = l.root AND r.outcome = 'verified' AND r.equivalence = 'not_equivalent'")
        for side in ("a", "b"):
            db.execute(f"INSERT OR IGNORE INTO why SELECT k.root, 1, 'unresolved_relationship: ' || r.id || ' (' || r.outcome || ')' FROM relation r JOIN pair p ON p.a = r.a AND p.b = r.b "
                       f"JOIN component k ON k.num = r.{side} WHERE p.required AND r.outcome != 'verified'")
        db.execute("INSERT OR IGNORE INTO why SELECT DISTINCT k.root, 2, 'search_incomplete: ' || g.channel || ' ' || g.reason FROM gap g JOIN component k USING (num) WHERE g.scope != 'restriction'")
        with state.transaction():
            for part in batches(_questions(state, seed, comparator, resolutions), 1000):
                db.executemany("UPDATE question SET members = ?, protected = ?, wording = ?, refs = ?, agreement = ?, own_status = ?, reasons = ? WHERE root = ?", part)
    finally:
        db.execute("DROP TABLE temp.why")
    # 5. protection of groups, then the closure
    with state.transaction():
        _close(state)
    diagnostics = diagnose(state, high_degree)
    state.seal("groups", key, {"grouping": GROUPING, "exclusion_policy": EXCLUSION, "comparator": identity, "seed": seed, "diagnostics": diagnostics})
    return state.require("groups", key)


def _questions(state: State, seed: int, comparator: Any, resolutions: Mapping) -> Iterator[tuple]:
    rows = state.stream("SELECT c.root, r.id, r.membership, r.answer_status, r.reliability, r.wording_rank FROM component c JOIN node_of o ON o.num = c.num JOIN record r ON r.id = o.id ORDER BY c.root, r.id")
    for root, part in groupby(rows, itemgetter(0)):
        items, ranks = [], {}
        for _, rid, m, status, reliability, rank in part:
            items.append(SourceItem(SourceMembership.model_validate_json(m), status, reliability))
            ranks[rid] = rank
        cq = state.db.execute("SELECT id FROM question WHERE root = ?", (root,)).fetchone()[0]
        refs, open_ref = _reference_set(cq, items, comparator, resolutions)
        why = [t for (t,) in state.db.execute("SELECT text FROM why WHERE root = ? ORDER BY n, text", (root,))]
        if open_ref:
            why.append(open_ref)
        prot = sorted({i.membership.dataset_id for i in items if i.membership.protected})
        wording = min(items, key=lambda i: (ranks[i.record_id], draw(seed, i.record_id))).record_id
        status = "pending_review" if why else "quarantined" if refs.quarantine == "quarantined" else "excluded" if prot else "eligible"
        reasons = why + ([refs.quarantine_reason] if refs.quarantine_reason else [])
        if prot:
            reasons.append(f"protected_evaluation_overlap: {','.join(prot)}")
        elif ranks[wording] >= 10:                                               # no member is an eligible original wording; none is written or repaired
            reasons.append("no_eligible_original_wording")
            status = "excluded" if status == "eligible" else status
        yield len(items), int(bool(prot)), wording, json.dumps(refs.model_dump(mode="json"), sort_keys=True, ensure_ascii=False), refs.agreement, status, json.dumps(reasons, ensure_ascii=False), root


def _close(state: State) -> None:
    """``status`` from ``own_status``: the protected precedence of the accepted pool, then the closure over whole groups."""
    db = state.db
    db.execute("UPDATE question SET status = own_status")
    sources = "SELECT DISTINCT r.source || '[' || COALESCE(json_extract(r.membership, '$.source_split'), '?') || ']' FROM question q JOIN component c ON c.root = q.root JOIN node_of o ON o.num = c.num " \
              "JOIN record r ON r.id = o.id WHERE q.grp = ? AND r.protected ORDER BY 1"
    for (g,) in db.execute("SELECT grp FROM question GROUP BY grp HAVING MAX(protected) = 1 AND MIN(protected) = 0 ORDER BY grp").fetchall():
        reason = f"protected_leakage_group: {g} (protected sources {', '.join(r[0] for r in db.execute(sources, (g,)))}; verified leakage-relevant to protected evaluation data, D-181)"
        db.execute("UPDATE question SET reasons = json_insert(reasons, '$[#]', ?), status = CASE status WHEN 'eligible' THEN 'excluded' ELSE status END WHERE grp = ? AND NOT protected", (reason, g))
    for g, k in db.execute("SELECT grp, SUM(own_status IN ('pending_review', 'quarantined')) AS k FROM question GROUP BY grp HAVING k > 0 AND COUNT(*) > 1 ORDER BY grp").fetchall():
        reason = f"conservative_exclusion: {EXCLUSION}; {k} question(s) of the leakage group {g} are open, so that the independence of the group is not established"
        db.execute("UPDATE question SET reasons = json_insert(reasons, '$[#]', ?), status = CASE status WHEN 'eligible' THEN 'excluded' ELSE status END "
                   "WHERE grp = ? AND own_status NOT IN ('pending_review', 'quarantined')", (reason, g))


# -- diagnostics -------------------------------------------------------------------------------------------------------------------------------------------


def _histogram(db: Any, sql: str) -> dict[str, int]:
    return {str(k): v for k, v in db.execute(f"SELECT n, COUNT(*) FROM ({sql}) GROUP BY n ORDER BY n")}


def diagnose(state: State, high_degree: Optional[int]) -> dict:
    """Reported for review and never acted on (D-180): sizes, degrees, bridges, chains, composition, crossings and conflicts."""
    db = state.db
    degree = "SELECT num, COUNT(*) AS n FROM (SELECT a AS num FROM relation UNION ALL SELECT b FROM relation) GROUP BY num"
    composition = Counter()
    for (s,) in state.stream("SELECT GROUP_CONCAT(source, '+') FROM (SELECT DISTINCT q.grp AS grp, r.source AS source FROM question q JOIN component c ON c.root = q.root JOIN node_of o ON o.num = c.num "
                             "JOIN record r ON r.id = o.id ORDER BY 1, 2) GROUP BY grp HAVING COUNT(*) > 1"):
        composition[s] += 1
    collections = Counter()
    for (s,) in state.stream("SELECT GROUP_CONCAT(c, '+') FROM (SELECT DISTINCT q.grp AS grp, r.collection AS c FROM question q JOIN component k ON k.root = q.root JOIN node_of o ON o.num = k.num "
                             "JOIN record r ON r.id = o.id WHERE r.collection IS NOT NULL ORDER BY 1, 2) GROUP BY grp HAVING COUNT(*) > 1"):
        collections[s] += 1
    one = lambda sql, *a: db.execute(sql, a).fetchone()[0]                       # noqa: E731
    return {
        "source_records": one("SELECT COALESCE(SUM(members), 0) FROM question"), "canonical_questions": one("SELECT COUNT(*) FROM question"),
        "leakage_groups": one("SELECT COUNT(DISTINCT grp) FROM question"), "pair_outcomes": dict(db.execute("SELECT outcome, COUNT(*) FROM relation GROUP BY outcome").fetchall()),
        "status": dict(db.execute("SELECT status, COUNT(*) FROM question GROUP BY status").fetchall()),
        "own_status": dict(db.execute("SELECT own_status, COUNT(*) FROM question GROUP BY own_status").fetchall()),
        "reference_agreement": dict(db.execute("SELECT agreement, COUNT(*) FROM question GROUP BY agreement").fetchall()),
        "question_size_histogram": _histogram(db, "SELECT members AS n FROM question"), "group_size_histogram": _histogram(db, "SELECT COUNT(*) AS n FROM question GROUP BY grp"),
        "relationships_per_node_histogram": _histogram(db, degree),
        "high_degree_nodes": None if high_degree is None else [list(r) for r in db.execute(f"SELECT x.id, d.n FROM ({degree}) d JOIN node x ON x.num = d.num WHERE d.n > ? ORDER BY d.n DESC, x.id LIMIT ?",
                                                                                          (high_degree, LISTED))],
        "inconsistent_equivalence": one("SELECT COUNT(*) FROM relation r JOIN component k ON k.num = r.a JOIN component l ON l.num = r.b WHERE k.root = l.root AND r.outcome = 'verified' "
                                        "AND r.equivalence = 'not_equivalent'"),
        # members of the same two questions were judged differently: the relevant verdict joins the groups, the other one is only counted here
        "question_pairs_with_conflicting_leakage": one("SELECT COUNT(*) FROM (SELECT 1 FROM relation r JOIN component k ON k.num = r.a JOIN component l ON l.num = r.b WHERE k.root != l.root "
                                                       "AND r.outcome = 'verified' GROUP BY MIN(k.root, l.root), MAX(k.root, l.root) HAVING COUNT(DISTINCT r.leakage) > 1)"),
        "protected_crossings_verified": one("SELECT COUNT(*) FROM relation JOIN pair USING (a, b) WHERE crossing AND outcome = 'verified' AND leakage = 'leakage_relevant'"),
        "groups_with_protected_and_discovery": one("SELECT COUNT(*) FROM (SELECT 1 FROM question GROUP BY grp HAVING MAX(protected) = 1 AND MIN(protected) = 0)"),
        "groups_across_sources": dict(sorted(composition.items())), "groups_across_collections": dict(sorted(collections.items())[:LISTED]),
        "structure": structure(state), "action": "review only; no group is split and no size excludes anything"}


def structure(state: State) -> dict:
    """Direct and only transitive pairs, bridges and chain lengths of the groups with several questions, one group at a time."""
    out: dict[str, Any] = {"multi_question_groups": 0, "direct_pairs": 0, "transitive_only_pairs": 0, "bridge_questions": 0, "groups_too_large_for_bridges": 0, "chain_length_histogram": Counter(), "largest": []}
    for g, size in state.stream("SELECT grp, COUNT(*) AS n FROM question GROUP BY grp HAVING n > 1 ORDER BY n DESC, grp"):
        edges = state.db.execute("SELECT a, b FROM lifted WHERE a IN (SELECT id FROM question WHERE grp = ?)", (g,)).fetchall()
        row = {"leakage_group_id": g, "questions": size, "direct_pairs": len(edges), "transitive_only_pairs": size * (size - 1) // 2 - len(edges)}
        if size <= BRIDGE_LIMIT:
            cuts, length = bridges(edges)
            row.update(bridge_questions=len(cuts), chain_length=length, bridges=sorted(cuts)[:10])
            out["bridge_questions"] += len(cuts)
            out["chain_length_histogram"][length] += 1
        else:
            out["groups_too_large_for_bridges"] += 1
        out["multi_question_groups"] += 1
        out["direct_pairs"] += len(edges)
        out["transitive_only_pairs"] += row["transitive_only_pairs"]
        if len(out["largest"]) < LISTED:
            out["largest"].append(row)
    out["chain_length_histogram"] = {str(k): v for k, v in sorted(out["chain_length_histogram"].items())}
    return out


def bridges(edges: Iterable[tuple[str, str]]) -> tuple[set[str], int]:
    """(questions whose removal splits the connected graph, length of a longest shortest path found by a double sweep: a lower bound of the diameter)."""
    near: dict[str, list[str]] = {}
    for a, b in edges:
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)
    start = min(near)
    order, low, parent, cuts, children = {start: 0}, {start: 0}, {start: None}, set(), 0
    stack = [(start, iter(near[start]))]
    while stack:                                                                 # iterative: a chain may be longer than the recursion limit
        x, it = stack[-1]
        y = next(it, None)
        if y is None:
            stack.pop()
            p = parent[x]
            if p is not None:
                low[p] = min(low[p], low[x])
                if p == start:
                    children += 1
                elif low[x] >= order[p]:
                    cuts.add(p)
        elif y not in order:
            order[y] = low[y] = len(order)
            parent[y] = x                                                        # type: ignore[assignment]
            stack.append((y, iter(near[y])))
        elif y != parent[x]:
            low[x] = min(low[x], order[y])
    if children > 1:
        cuts.add(start)

    def farthest(x: str) -> tuple[str, int]:
        dist, layer = {x: 0}, [x]
        while layer:
            following = []
            for u in layer:
                for v in near[u]:
                    if v not in dist:
                        dist[v] = dist[u] + 1
                        following.append(v)
            layer = following
        return max(dist.items(), key=lambda kv: (kv[1], kv[0]))

    return cuts, farthest(farthest(start)[0])[1]


def reference_set(text: str) -> ReferenceAnswerSet:
    return ReferenceAnswerSet.model_validate_json(text)


