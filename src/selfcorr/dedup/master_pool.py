"""Canonical master-pool construction from verified relationship evidence (M2.3, M2.4; D-133..D-136).

Two separate grouping structures are built from *verified* pairwise evidence only:

1. **mathematical-equivalence clusters** - connected components of verified ``equivalent`` source-record edges.
   Each cluster becomes one :class:`~selfcorr.contracts.pool.CanonicalQuestion` with every source membership kept.
2. **leakage-prevention groups** - connected components of verified ``leakage_relevant`` edges between *distinct*
   canonical questions. Each becomes a :class:`~selfcorr.contracts.pool.LeakageGroup`; members keep separate
   canonical identities.

The two structures never share a union-find. Group membership is a transitive allocation restriction: it does not
claim that every member pair was verified equivalent or directly leakage-relevant (the directly verified edges are
kept individually as :class:`~selfcorr.contracts.pool.QuestionRelationship` records). Connected components are the
M2 *candidate mechanism* (``grouping_method_id``), not a scientific definition (D-135); large or suspicious groups are
reported, never truncated or split.

Fail-closed rules (no thresholds are invented here):

* a required candidate pair without a complete two-dimensional verdict (unverified, uncertain, malformed or only one
  dimension assessed) makes both endpoint questions ``pending_review``;
* inconsistent equivalence evidence (A=B, B=C verified, A!=C verified) is detected and the affected question is
  ``pending_review`` with the conflicting relationships named - it is never silently collapsed and never adjudicated
  automatically;
* protected membership excludes a question from discovery; a distinct question in a protected leakage group is
  excluded too (conservative default while D-008 is OPEN);
* reference answers keep every claim; disagreement is quarantined; an unassessable comparison stays pending; no first
  answer is ever selected.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Optional, Protocol, Sequence

from ..contracts.pool import (AgreementEvidence, CanonicalQuestion, CanonicalWording, LeakageGroup,
                              QuestionRelationship, ReferenceAnswerSet, ReferenceClaim, ReferenceResolution,
                              RetrievalEvidence, SourceMembership, VerificationEvidence, canonical_question_id,
                              leakage_group_id, relationship_id)
from ..errors import SchemaError
from .relationships import RelationshipVerdict

PLACEHOLDER_RELEASE = "drel_" + "0" * 24
IDENTITY_RULE = "identical-complete-task-context-v1"   # M2.1 (D-177)
LIFT_RULE = "lift-source-relationship-to-canonical-v1"
DEFAULT_GROUPING_METHOD = "verified-edge-connected-components-v1"
DEFAULT_REPRESENTATIVE_POLICY = "lowest-source-record-id-v1"


# -- inputs -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceItem:
    """One source record entering the pool: its membership (provenance) plus reference metadata."""

    membership: SourceMembership
    answer_status: Optional[str] = None            # AnswerCheck.status of the record (parsed, choice, proof, ...)
    reliability: str = "unknown"                   # source_reported | model_generated | majority_vote | unknown

    @property
    def record_id(self) -> str:
        return self.membership.source_record_id


@dataclass
class PairEvidence:
    """A unique candidate pair (``a < b``) with all its retrieval evidence and its verification outcome."""

    a: str
    b: str
    retrieval: list[RetrievalEvidence] = field(default_factory=list)
    verdict: Optional[RelationshipVerdict] = None
    verification: Optional[VerificationEvidence] = None
    required: bool = True                          # False: verification not required (e.g. protected-internal)
    identity: bool = False                         # byte-identical question text: verified by rule

    def __post_init__(self) -> None:
        if not self.a < self.b:
            raise SchemaError(f"pair endpoints must be distinct and ordered ({self.a}, {self.b})")


class ReferenceComparator(Protocol):
    method_id: str

    def compare(self, a: tuple[str, Optional[str]], b: tuple[str, Optional[str]]) -> str:
        """(answer, answer_status) pairs -> ``equivalent`` | ``different`` | ``unsupported``."""
        ...


@dataclass
class PoolPolicy:
    grouping_method_id: str = DEFAULT_GROUPING_METHOD
    representative_policy_id: str = DEFAULT_REPRESENTATIVE_POLICY
    representative: Optional[Callable[[Sequence[SourceItem]], SourceItem]] = None
    exclude_protected_group_members: bool = True   # approved (D5 / D-181): never disabled for discovery training
    large_equivalence_cluster: Optional[int] = None    # diagnostics only (provisional), never a cut-off
    large_leakage_group: Optional[int] = None
    many_sources: Optional[int] = None
    high_degree_record: Optional[int] = None


@dataclass
class MasterPool:
    questions: list[CanonicalQuestion]
    groups: list[LeakageGroup]
    relationships: list[QuestionRelationship]
    diagnostics: dict
    verification_log: list[dict]


# -- helpers ----------------------------------------------------------------------------------------------------


class _UF:
    def __init__(self, nodes: Iterable[str]):
        self.p = {n: n for n in nodes}

    def find(self, x: str) -> str:
        root = x
        while self.p[root] != root:
            root = self.p[root]
        while self.p[x] != root:
            self.p[x], x = root, self.p[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)

    def groups(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for n in self.p:
            out.setdefault(self.find(n), []).append(n)
        return {k: sorted(v) for k, v in out.items()}


def lowest_source_record_id(members: Sequence[SourceItem]) -> SourceItem:
    """Provisional fixture policy: the member with the smallest source record id (content-independent, stable).
    Never synthesizes wording; the chosen member's exact original text is used."""
    return min(members, key=lambda m: m.record_id)


def _relationship(kind: str, a: str, b: str, *, status: str, equivalence: str, leakage: str, basis: Sequence[str],
                  candidates: Sequence[RetrievalEvidence], verification: Optional[VerificationEvidence],
                  provenance: dict) -> QuestionRelationship:
    rid = relationship_id(kind, a, b, verification, status=status, equivalence=equivalence, leakage_relevance=leakage,
                          leakage_basis=basis, candidate_evidence=candidates)
    return QuestionRelationship.model_validate({
        "relationship_id": rid, "subject_kind": kind, "subject_a": a, "subject_b": b, "status": status,
        "equivalence": equivalence, "leakage_relevance": leakage, "leakage_basis": list(basis),
        "candidate_evidence": [c.model_dump(mode="json") for c in candidates],
        "verification": None if verification is None else verification.model_dump(mode="json"),
        "provenance": provenance})


def _source_relationship(p: PairEvidence, provenance: dict) -> tuple[QuestionRelationship, str]:
    """(record, outcome) with outcome in verified | uncertain | incomplete | unverified | deferred.

    ``deferred``: an unverified pair whose verification is not required for discovery isolation (both sides
    protected, D-182); it stays a candidate relationship and is never presented as verified distinct."""
    if p.identity:
        ver = VerificationEvidence(method="rule", verifier_id=IDENTITY_RULE, leakage_assessment="derived_from_equivalence",
                                   notes="identical complete task-defining representation (task context complete on "
                                         "both records, D-177); leakage relevance follows from equivalence (D-178)")
        return _relationship("source_record", p.a, p.b, status="verified", equivalence="equivalent",
                             leakage="leakage_relevant", basis=["mathematical_equivalence"], candidates=p.retrieval,
                             verification=ver, provenance=provenance), "verified"
    v = p.verdict
    if v is None or p.verification is None or v.state == "incomplete":
        if not p.retrieval:
            raise SchemaError(f"pair ({p.a}, {p.b}) has neither a verdict nor retrieval evidence")
        outcome = ("deferred" if not p.required else "unverified") if v is None else "incomplete"
        return _relationship("source_record", p.a, p.b, status="candidate", equivalence="not_assessed",
                             leakage="not_assessed", basis=[], candidates=p.retrieval, verification=None,
                             provenance=provenance), outcome
    status = "verified" if v.state == "verified" else "uncertain"
    ver = p.verification.model_copy(update={"leakage_assessment": v.leakage_source})
    return _relationship("source_record", p.a, p.b, status=status, equivalence=v.equivalence,
                         leakage=v.leakage_relevance, basis=list(v.leakage_basis), candidates=p.retrieval,
                         verification=ver, provenance=provenance), status


def _reference_set(cq: str, members: Sequence[SourceItem], comparator: Optional[ReferenceComparator],
                   resolutions: Mapping[str, ReferenceResolution]) -> tuple[ReferenceAnswerSet, Optional[str]]:
    """All claims; agreement only from explicit comparison. Returns (set, pending reason or None)."""
    claims = [ReferenceClaim(source_record_id=m.record_id, answer=m.membership.reference_answer,
                             solution_available=m.membership.reference_solution_available,
                             reliability=m.reliability if m.reliability in ("source_reported", "model_generated",
                                                                            "majority_vote") else "unknown")
              for m in sorted(members, key=lambda m: m.record_id)]
    answered = [m for m in sorted(members, key=lambda m: m.record_id) if m.membership.reference_answer]
    if not answered:
        return ReferenceAnswerSet(claims=claims, agreement="no_reference"), None
    if len(answered) == 1:
        return ReferenceAnswerSet(claims=claims, agreement="single_claim"), None
    distinct: dict[str, SourceItem] = {}
    for m in answered:
        distinct.setdefault(m.membership.reference_answer.strip(), m)  # type: ignore[union-attr]
    caveat = ("claims agree with each other; agreement among (possibly derived) sources is not an independent "
              "verification that the answer is correct")
    if len(distinct) == 1:
        return ReferenceAnswerSet(claims=claims, agreement="verified_agreement", agreement_evidence=AgreementEvidence(
            method="identical-reference-text-v1", detail=caveat)), None
    outcomes = []
    if comparator is not None:
        items = list(distinct.values())
        first = items[0]
        for other in items[1:]:
            outcomes.append(comparator.compare((first.membership.reference_answer, first.answer_status),
                                               (other.membership.reference_answer, other.answer_status)))
    if comparator is not None and outcomes and all(o == "equivalent" for o in outcomes):
        return ReferenceAnswerSet(claims=claims, agreement="verified_agreement", agreement_evidence=AgreementEvidence(
            method=comparator.method_id, detail=caveat)), None
    if comparator is not None and any(o == "different" for o in outcomes):
        res = resolutions.get(cq)
        if res is not None:
            return ReferenceAnswerSet(claims=claims, agreement="independently_resolved", resolution=res), None
        return ReferenceAnswerSet(claims=claims, agreement="unresolved_disagreement", quarantine="quarantined",
                                  quarantine_reason=f"reference answers disagree under {comparator.method_id}; "
                                                    "independent resolution required (D-136)"), None
    res = resolutions.get(cq)
    if res is not None:
        return ReferenceAnswerSet(claims=claims, agreement="independently_resolved", resolution=res), None
    why = "no reference comparator" if comparator is None else "comparison unsupported for these answer formats"
    return ReferenceAnswerSet(claims=claims, agreement="not_assessed"), f"reference_agreement_not_assessed: {why}"


# -- construction -----------------------------------------------------------------------------------------------


def build_master_pool(items: Sequence[SourceItem], pairs: Sequence[PairEvidence], *, provenance: dict,
                      policy: Optional[PoolPolicy] = None, comparator: Optional[ReferenceComparator] = None,
                      resolutions: Optional[Mapping[str, ReferenceResolution]] = None,
                      release_id: str = PLACEHOLDER_RELEASE) -> MasterPool:
    """Deterministic: identical items, pairs, policy, comparator, resolutions and provenance give identical records."""
    policy = policy or PoolPolicy()
    resolutions = dict(resolutions or {})
    by_id: dict[str, SourceItem] = {}
    for it in items:
        if it.record_id in by_id:
            raise SchemaError(f"duplicate source record {it.record_id}")
        by_id[it.record_id] = it
    seen_pairs: set[tuple[str, str]] = set()
    for p in pairs:
        if (p.a, p.b) in seen_pairs:
            raise SchemaError(f"duplicate pair ({p.a}, {p.b}); merge its retrieval evidence instead")
        seen_pairs.add((p.a, p.b))
        if p.a not in by_id or p.b not in by_id:
            raise SchemaError(f"pair ({p.a}, {p.b}) relates a record that is not in the pool input")

    # 1. source-level relationship evidence
    src_rels: list[tuple[PairEvidence, QuestionRelationship, str]] = []
    log: list[dict] = []
    for p in sorted(pairs, key=lambda p: (p.a, p.b)):
        rel, outcome = _source_relationship(p, provenance)
        src_rels.append((p, rel, outcome))
        log.append({"a": p.a, "b": p.b, "relationship_id": rel.relationship_id, "outcome": outcome,
                    "required": p.required, "identity": p.identity,
                    "retrieval": [r.model_dump(mode="json") for r in p.retrieval],
                    "verdict": None if p.verdict is None else p.verdict.to_dict()})

    # 2. equivalence clusters (verified equivalence only)
    eq = _UF(by_id)
    for p, rel, _ in src_rels:
        if rel.is_verified_equivalence:
            eq.union(p.a, p.b)
    clusters = sorted(eq.groups().values())
    cq_of: dict[str, str] = {}
    for members in clusters:
        cid = canonical_question_id(members)
        for m in members:
            cq_of[m] = cid

    reasons: dict[str, list[str]] = {canonical_question_id(m): [] for m in clusters}
    pending: dict[str, list[str]] = {k: [] for k in reasons}
    conflicts = []
    for p, rel, outcome in src_rels:
        ca, cb = cq_of[p.a], cq_of[p.b]
        if rel.status == "verified" and rel.equivalence == "not_equivalent" and ca == cb:
            conflicts.append({"canonical_question_id": ca, "not_equivalent_relationship_id": rel.relationship_id})
            pending[ca].append(f"inconsistent_equivalence_evidence: {rel.relationship_id} is verified not-equivalent "
                               "inside a verified-equivalence cluster")
        if p.required and outcome != "verified":
            for c in {ca, cb}:
                pending[c].append(f"unresolved_relationship: {rel.relationship_id} ({outcome})")

    # 3. canonical-level leakage relationships (lifted from verified source evidence) and leakage groups
    lifted: dict[tuple[str, str], QuestionRelationship] = {}
    lifted_src: dict[tuple[str, str], list[str]] = {}
    for p, rel, _ in src_rels:
        ca, cb = cq_of[p.a], cq_of[p.b]
        if ca == cb or not rel.is_verified_leakage_relevance:
            continue
        key = tuple(sorted((ca, cb)))
        lifted_src.setdefault(key, []).append(rel.relationship_id)
    by_rel = {rel.relationship_id: rel for _, rel, _ in src_rels}
    for key, src_ids in sorted(lifted_src.items()):
        ref = by_rel[min(src_ids)]
        ver = VerificationEvidence(method="rule", verifier_id=LIFT_RULE, raw_verdict_ref=ref.relationship_id,
                                   notes=f"lifted from {len(src_ids)} verified source-record relationship(s) between "
                                         "members of the two canonical questions")
        lifted[key] = _relationship("canonical_question", key[0], key[1], status="verified",
                                    equivalence="not_equivalent", leakage="leakage_relevant",
                                    basis=list(ref.leakage_basis), candidates=[], verification=ver,
                                    provenance=provenance)
    lg = _UF(reasons)
    for (ca, cb) in lifted:
        lg.union(ca, cb)
    group_members = sorted(lg.groups().values())
    group_of = {q: leakage_group_id(ms) for ms in group_members for q in ms}

    # 4. canonical questions (two passes: statuses depend on group protection)
    cluster_of = {canonical_question_id(m): m for m in clusters}
    representative = policy.representative or lowest_source_record_id
    protected_q = {cid: any(by_id[m].membership.protected for m in ms) for cid, ms in cluster_of.items()}
    cluster_items = {cid: [by_id[m].membership for m in ms] for cid, ms in cluster_of.items()}
    group_of_members = {leakage_group_id(ms): ms for ms in group_members}
    group_protected = {leakage_group_id(ms): any(protected_q[q] for q in ms) for ms in group_members}
    questions: dict[str, CanonicalQuestion] = {}
    ref_counts: dict[str, int] = {}
    eq_ids_of: dict[str, list[str]] = {}                       # one pass (linear), not one scan per question
    for p, rel, _ in src_rels:
        if rel.is_verified_equivalence:
            eq_ids_of.setdefault(cq_of[p.a], []).append(rel.relationship_id)
    for cid, members in sorted(cluster_of.items()):
        its = [by_id[m] for m in members]
        rep = representative(its)
        if rep.record_id not in members:
            raise SchemaError(f"{cid}: representative policy chose a non-member")
        eq_ids = sorted(eq_ids_of.get(cid, []))
        refs, ref_pending = _reference_set(cid, its, comparator, resolutions)
        ref_counts[refs.agreement] = ref_counts.get(refs.agreement, 0) + 1
        why = list(dict.fromkeys(pending[cid]))
        if ref_pending:
            why.append(ref_pending)
        excluded = []
        if protected_q[cid]:
            ds = sorted({by_id[m].membership.dataset_id for m in members if by_id[m].membership.protected})
            excluded.append(f"protected_evaluation_overlap: {','.join(ds)}")
        elif group_protected[group_of[cid]] and policy.exclude_protected_group_members:
            prot = sorted({f"{m.dataset_id}[{m.source_split or '?'}]" for q in group_of_members[group_of[cid]]
                           for m in cluster_items[q] if m.protected})
            excluded.append(f"protected_leakage_group: {group_of[cid]} (protected sources {', '.join(prot)}; "
                            "verified leakage-relevant to protected evaluation data, D-181)")
        if why:
            status = "pending_review"
        elif refs.quarantine == "quarantined":
            status = "quarantined"
        elif excluded:
            status = "excluded"
        else:
            status = "eligible"
        all_reasons = why + ([refs.quarantine_reason] if refs.quarantine_reason else []) + excluded
        questions[cid] = CanonicalQuestion.model_validate({
            "canonical_question_id": cid, "dedup_release_id": release_id,
            "members": [m.membership.model_dump(mode="json") for m in its],
            "wording": {"source_record_id": rep.record_id, "question_sha256": rep.membership.question_sha256,
                        "selection_rule_id": policy.representative_policy_id},
            "equivalence_relationship_ids": eq_ids, "leakage_group_id": group_of[cid],
            "protected_overlap": protected_q[cid], "references": refs.model_dump(mode="json"),
            "pool_status": status, "status_reasons": all_reasons, "provenance": provenance})

    groups = []
    just_of: dict[str, list[str]] = {}
    for k, rel in lifted.items():
        just_of.setdefault(group_of[k[0]], []).append(rel.relationship_id)
    for ms in group_members:
        gid = leakage_group_id(ms)
        just = sorted(just_of.get(gid, []))
        psrc = sorted({mem.dataset_id for q in ms for mem in questions[q].members if mem.protected})
        groups.append(LeakageGroup.model_validate({
            "leakage_group_id": gid, "dedup_release_id": release_id, "members": ms,
            "justification_relationship_ids": just, "protected": bool(psrc), "protected_sources": psrc,
            "grouping_method_id": policy.grouping_method_id, "provenance": provenance}))

    relationships = [rel for _, rel, _ in src_rels] + [lifted[k] for k in sorted(lifted)]
    diagnostics = pool_diagnostics(list(questions.values()), groups, src_rels, conflicts, ref_counts, policy)
    return MasterPool(questions=[questions[k] for k in sorted(questions)], groups=groups,
                      relationships=relationships, diagnostics=diagnostics, verification_log=log)


def pool_diagnostics(questions: Sequence[CanonicalQuestion], groups: Sequence[LeakageGroup], src_rels, conflicts,
                     ref_counts: dict, policy: PoolPolicy) -> dict:
    """Reported, never enforced: no group is truncated or split, and thresholds are provisional diagnostics."""
    by_q = {q.canonical_question_id: q for q in questions}
    cluster_sizes = sorted((len(q.members) for q in questions), reverse=True)
    group_sizes = sorted((len(g.members) for g in groups), reverse=True)
    degree: dict[str, int] = {}
    outcomes: dict[str, int] = {}
    for p, rel, outcome in src_rels:
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        for x in (p.a, p.b):
            degree[x] = degree.get(x, 0) + 1

    def hist(sizes):
        h: dict[str, int] = {}
        for s in sizes:
            h[str(s)] = h.get(str(s), 0) + 1
        return dict(sorted(h.items(), key=lambda kv: int(kv[0])))

    def flag(threshold, rows):
        return None if threshold is None else [r for r in rows if r[1] > threshold]

    group_sources = [(g.leakage_group_id, len({m.dataset_id for q in g.members for m in by_q[q].members}))
                     for g in groups]
    conflicting_refs = [g.leakage_group_id for g in groups
                        if any(by_q[q].references.agreement == "unresolved_disagreement" for q in g.members)]
    unresolved_groups = [g.leakage_group_id for g in groups if any(by_q[q].pool_status == "pending_review"
                                                                    for q in g.members)]
    status_counts: dict[str, int] = {}
    for q in questions:
        status_counts[q.pool_status] = status_counts.get(q.pool_status, 0) + 1
    return {
        "source_records": sum(len(q.members) for q in questions),
        "canonical_questions": len(questions), "leakage_groups": len(groups),
        "multi_member_canonical_questions": sum(1 for s in cluster_sizes if s > 1),
        "multi_question_leakage_groups": sum(1 for s in group_sizes if s > 1),
        "equivalence_cluster_size_histogram": hist(cluster_sizes),
        "leakage_group_size_histogram": hist(group_sizes),
        "largest_equivalence_cluster": cluster_sizes[0] if cluster_sizes else 0,
        "largest_leakage_group": group_sizes[0] if group_sizes else 0,
        "pair_outcomes": dict(sorted(outcomes.items())),
        "verified_equivalence_edges": sum(1 for _, r, _ in src_rels if r.is_verified_equivalence),
        "verified_leakage_edges_non_equivalent": sum(1 for _, r, _ in src_rels
                                                    if r.is_verified_leakage_relevance and not r.is_verified_equivalence),
        "inconsistent_equivalence": conflicts,
        "protected_internal_relationships": {
            "candidates": sum(1 for p, _, _ in src_rels if not p.required),
            "verified": sum(1 for p, _, o in src_rels if not p.required and o == "verified"),
            "deferred": sum(1 for _, _, o in src_rels if o == "deferred"),
            "status": "verification not required for discovery isolation (D-182); deferred pairs are candidates, "
                      "never verified distinct: protected benchmarks are not established as mutually independent"},
        "group_structure": group_structure(questions, groups, src_rels),
        "pool_status_counts": dict(sorted(status_counts.items())),
        "reference_agreement_counts": dict(sorted(ref_counts.items())),
        "protected_groups": sum(1 for g in groups if g.protected),
        "protected_overlap_questions": sum(1 for q in questions if q.protected_overlap),
        "groups_with_conflicting_references": conflicting_refs,
        "groups_touching_unresolved_evidence": unresolved_groups,
        "diagnostic_thresholds": {"status": "provisional_diagnostics_only", "large_equivalence_cluster":
                                  policy.large_equivalence_cluster, "large_leakage_group": policy.large_leakage_group,
                                  "many_sources": policy.many_sources, "high_degree_record": policy.high_degree_record},
        "large_equivalence_clusters": flag(policy.large_equivalence_cluster,
                                           [(q.canonical_question_id, len(q.members)) for q in questions]),
        "large_leakage_groups": flag(policy.large_leakage_group, [(g.leakage_group_id, len(g.members)) for g in groups]),
        "groups_spanning_many_sources": flag(policy.many_sources, group_sources),
        "high_degree_records": flag(policy.high_degree_record, sorted(degree.items())),
    }


def group_structure(questions: Sequence[CanonicalQuestion], groups: Sequence[LeakageGroup], src_rels,
                    limit: int = 100) -> dict:
    """Chaining and composition diagnostics for multi-question groups (D-180): direct verified leakage edges versus
    member pairs that are related only transitively, source composition and protection. Report-only; the listed
    groups are the ``limit`` largest (the counts cover every group)."""
    by_q = {q.canonical_question_id: q for q in questions}
    cq_of = {m.source_record_id: q.canonical_question_id for q in questions for m in q.members}
    direct: dict[str, set] = {}
    for p, rel, _ in src_rels:
        a, b = cq_of.get(p.a), cq_of.get(p.b)
        if a and b and a != b and rel.is_verified_leakage_relevance:
            direct.setdefault(by_q[a].leakage_group_id, set()).add(tuple(sorted((a, b))))
    rows = []
    for g in groups:
        n = len(g.members)
        if n < 2:
            continue
        edges = len(direct.get(g.leakage_group_id, ()))
        rows.append({"leakage_group_id": g.leakage_group_id, "size": n, "direct_verified_edges": edges,
                     "transitive_only_pairs": n * (n - 1) // 2 - edges, "protected": g.protected,
                     "sources": sorted({m.dataset_id for q in g.members for m in by_q[q].members})})
    rows.sort(key=lambda r: (-r["size"], r["leakage_group_id"]))
    return {"multi_question_groups": len(rows),
            "groups_with_transitive_only_pairs": sum(1 for r in rows if r["transitive_only_pairs"] > 0),
            "largest": rows[:limit]}


def items_digest(items: Sequence[SourceItem]) -> str:
    h = hashlib.sha256()
    for it in sorted(items, key=lambda i: i.record_id):
        h.update(it.membership.model_dump_json().encode())
    return h.hexdigest()
