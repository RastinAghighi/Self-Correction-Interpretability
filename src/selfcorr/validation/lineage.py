"""Bounded, read-only lineage audit across components (M8; D-324, D-340).

Every component already validates its own records; what no component checks is that records obtained separately
belong TOGETHER: an eligibility derived from another annotation version, a population over another release, a view
of an observation set that was since replaced, a storage record of another generation. :func:`audit_lineage` follows
the references between the supplied records and reuses the existing cross-record validators. It checks identity and
scientific compatibility (same trace content, same coordinate map, same hidden size, allowed role), and reports every
problem instead of stopping at the first.

It reads records only: no payload, no coordinate expansion (positions stay range sets), nothing is repaired,
quarantined or written. The number of records is bounded explicitly. A section that was not supplied is reported as
``not_supplied`` - never as clean.

M8.1 (D-352): an observation set claims EVERY definite, available position of EVERY member of its population. Its own
digests and counts only show that it is consistent with itself, so the expected membership is derived here from the
population and the eligibility records - never from the set or its builder - and compared in both directions. Positions
the eligibility lists as censored, uncertain or unavailable are not expected. A matched-layer comparison keeps its
explicit exclusions, which are derived again from the verification checkpoints. What the supplied records do not allow
to establish is listed per set in :attr:`LineageReport.membership`: a clean partial audit is no exhaustive one.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal, Mapping, Optional, Sequence

from ..contracts.base import ContractModel
from ..contracts.capture import check_manifest_against_attempt, check_manifest_against_trace
from ..contracts.collection import (check_assignment_against_manifest, check_attempt_history,
                                    check_single_accepted_generation)
from ..contracts.positions import PositionSet
from ..contracts.purpose import ORIGIN_KINDS, scope_of
from ..contracts.roles import check_manifest_against_release, partition_digest
from ..errors import ConfigError
from ..research.populations import USAGE_ROLE

Kind = Literal["invalid_record", "dangling_reference", "missing_member", "unexpected_member", "duplicate_claim",
               "conflicting_identity", "wrong_ownership", "cross_release", "stale_verification",
               "wrong_coordinate_map", "incompatible"]

SECTIONS = ("release", "role_manifest", "partitions", "assignments", "attempts", "traces", "captures", "storage",
            "verifications", "requests", "annotations", "selections", "anchors", "eligibilities", "populations",
            "sae_selections", "obligations", "observation_sets", "comparisons", "normalizations", "views",
            "evaluation_specs", "measurements")


class LineageProblem(ContractModel):
    kind: Kind
    section: str
    record_id: str
    problem: str


class MembershipCoverage(ContractModel):
    """What the audit could establish about the completeness of ONE observation set."""

    observation_set_id: str
    expected: Optional[int] = None                  # observations its population and eligibilities require
    established: list[str] = []
    unestablished: list[str] = []


class LineageReport(ContractModel):
    checked: dict[str, int]                         # section -> records examined
    not_supplied: list[str]
    problems: list[LineageProblem]
    membership: list[MembershipCoverage] = []

    @property
    def clean(self) -> bool:
        return not self.problems

    @property
    def exhaustive_membership_established(self) -> bool:
        """Every supplied observation set is free of problems and nothing about its membership remained open."""
        return self.clean and bool(self.membership) and not any(m.unestablished for m in self.membership)

    def kinds(self) -> set[str]:
        return {p.kind for p in self.problems}

    def text(self) -> str:
        n = sum(self.checked.values())
        out = [f"Lineage audit: {n} records in {len(self.checked)} sections, {len(self.problems)} problem(s)."]
        out += [f"  {p.section} {p.record_id}: {p.problem} [{p.kind}]" for p in self.problems]
        if self.not_supplied:
            out.append(f"  Not examined (not supplied): {', '.join(self.not_supplied)}")
        for m in self.membership:
            n = "not derivable" if m.expected is None else f"{m.expected} observations expected"
            out.append(f"  Membership of {m.observation_set_id}: {n}; established: "
                       f"{'; '.join(m.established) or 'nothing'}")
            out += [f"    NOT established: {u}" for u in m.unestablished]
        return "\n".join(out) + "\n"


@dataclass
class LineageBundle:
    """Records to audit together. ``traces`` and ``captures`` map an id to ``(record, digest of the stored file)``."""

    release: Optional[object] = None                # ReleaseBundle: .manifest, .questions, .groups
    role_manifest: Optional[object] = None
    partitions: Optional[Sequence] = None
    assignments: Optional[Sequence] = None
    attempts: Optional[Sequence] = None             # every published attempt state
    traces: Optional[Mapping] = None
    captures: Optional[Mapping] = None
    storage: Optional[Sequence] = None              # originals, copies and subsets
    verifications: Optional[Sequence] = None
    requests: Optional[Sequence] = None
    annotations: Optional[Sequence] = None          # AnnotationVersionRecord
    selections: Optional[Sequence] = None
    anchors: Optional[Sequence] = None
    eligibilities: Optional[Sequence] = None
    populations: Optional[Sequence] = None
    sae_selections: Optional[Sequence] = None
    obligations: Optional[Sequence] = None          # RetentionObligationEvent, in publication order
    observation_sets: Optional[Sequence] = None
    comparisons: Optional[Sequence] = None
    normalizations: Optional[Sequence] = None
    views: Optional[Sequence] = None
    evaluation_specs: Optional[Sequence] = None
    measurements: Optional[Sequence] = None         # ComputeMeasurement
    adjudications: Sequence[str] = field(default_factory=tuple)


_ID = {"assignments": "assignment_id", "storage": "storage_record_id", "verifications": "verification_id",
       "requests": "request_id", "annotations": "annotation_version_id", "selections": "selection_id",
       "anchors": "anchor_set_id", "eligibilities": "eligibility_id", "populations": "population_id",
       "observation_sets": "observation_set_id", "comparisons": "comparison_id",
       "normalizations": "normalization_id", "views": "view_id", "evaluation_specs": "spec_id",
       "partitions": "partition_id", "measurements": "measurement_id"}


def collection_records(store) -> dict:
    """The collection sections of a bundle from an open collection store (read-only)."""
    traces, captures = {}, {}
    attempts = store.all_attempts()
    for att in attempts:
        if att.status != "completed" or att.trace_id is None:
            continue
        trace, sha = store.read_trace(att.attempt_id)
        traces[trace.trace_id] = (trace, sha)
        for cid in att.capture_manifest_ids:
            got = store.read_capture_manifest(cid)
            if got is not None:
                captures[cid] = got
    return dict(assignments=store.assignments(), attempts=attempts, traces=traces, captures=captures,
                measurements=store.measurements())


class _Audit:
    def __init__(self, b: LineageBundle, max_records: int, max_age: Optional[timedelta], now: Optional[datetime]):
        self.b, self.problems, self.max_age, self.now = b, [], max_age, now
        self.checked: dict[str, int] = {}
        self.membership: list[MembershipCoverage] = []
        for s in SECTIONS:
            v = getattr(b, s)
            if v is not None:
                self.checked[s] = len(v) if hasattr(v, "__len__") else 1
        if sum(self.checked.values()) > max_records:
            raise ConfigError(f"{sum(self.checked.values())} records exceed the audit bound of {max_records}; audit "
                              "a smaller scope or raise the bound explicitly")
        self.idx: dict[str, dict] = {}

    def add(self, kind: str, section: str, rid, problem: str) -> None:
        self.problems.append(LineageProblem(kind=kind, section=section, record_id=str(rid), problem=problem))

    def call(self, section: str, rid, kind: str, fn, *a) -> None:
        try:
            fn(*a)
        except Exception as exc:  # noqa: BLE001 - the existing validators raise their own error types
            self.add(kind, section, rid, " ".join(str(exc).split())[:300])

    def same(self, section, rid, what: str, a, b, kind: str = "conflicting_identity") -> bool:
        if a != b:
            self.add(kind, section, rid, f"{what} is {a}, expected {b}")
        return a == b

    def ref(self, section, rid, what: str, target_section: str, target):
        """The referenced record; None when its section was not supplied (reported there) or it is dangling."""
        if target is None or target_section not in self.idx:
            return None
        got = self.idx[target_section].get(target)
        if got is None:
            self.add("dangling_reference", section, rid, f"{what} {target} is not among the supplied "
                                                        f"{target_section}")
        return got

    def index(self) -> None:
        for s, key in _ID.items():
            recs = getattr(self.b, s)
            if recs is None:
                continue
            out: dict[str, object] = {}
            for r in recs:
                rid = getattr(r, key)
                if hasattr(r, "to_dict"):            # copies and unvalidated objects do not pass as records
                    self.call(s, rid, "invalid_record", lambda r=r: type(r).from_dict(r.to_dict()))
                if rid in out:
                    self.add("duplicate_claim" if out[rid] == r else "conflicting_identity", s, rid,
                             "the same identity was supplied twice" + ("" if out[rid] == r else
                                                                      " with different content"))
                out[rid] = r
            self.idx[s] = out
        for s in ("traces", "captures"):
            m = getattr(self.b, s)
            if m is not None:
                self.idx[s] = {k: v[0] for k, v in m.items()}
                attr = "trace_id" if s == "traces" else "capture_manifest_id"
                for k, v in self.idx[s].items():
                    self.same(s, k, attr, getattr(v, attr), k)

    # -- sections
    def pool(self) -> None:
        rel, rm = self.b.release, self.b.role_manifest
        if rel is not None and rm is not None:
            self.call("role_manifest", rm.manifest_id, "cross_release", check_manifest_against_release, rm,
                      rel.manifest, rel.groups)
        if rel is not None:
            owners = Counter(q for g in rel.groups for q in g.members)
            for q in rel.questions:
                if owners.get(q.canonical_question_id, 0) != 1:
                    self.add("missing_member" if not owners.get(q.canonical_question_id) else "duplicate_claim",
                             "release", q.canonical_question_id,
                             f"belongs to {owners.get(q.canonical_question_id, 0)} leakage groups")
            for q in sorted(set(owners) - {q.canonical_question_id for q in rel.questions}):
                self.add("dangling_reference", "release", q, "a leakage group names an unknown question")
        if rm is not None and self.b.partitions is not None:
            bound = {e.partition_id: e.partition_sha256 for e in rm.lifecycle_evidence}
            for p in self.b.partitions:
                if p.partition_id not in bound:
                    self.add("unexpected_member", "partitions", p.partition_id, "not bound to the role manifest")
                elif partition_digest(p) != bound[p.partition_id]:
                    self.add("conflicting_identity", "partitions", p.partition_id,
                             "differs from the version bound to the role manifest")
            for x in sorted(set(bound) - {p.partition_id for p in self.b.partitions}):
                self.add("missing_member", "partitions", x, "bound to the role manifest but not supplied")

    def generation(self) -> None:
        b, asg = self.b, self.idx.get("assignments", {})
        for a in asg.values():
            if b.role_manifest is not None:
                self.call("assignments", a.assignment_id, "cross_release" if a.dedup_release_id !=
                          b.role_manifest.dedup_release_id else "wrong_ownership",
                          check_assignment_against_manifest, a, b.role_manifest)
        if b.attempts is not None:
            latest = {}
            for t in b.attempts:
                a = self.ref("attempts", t.attempt_id, "assignment", "assignments", t.assignment_id)
                if a is not None:
                    self.same("attempts", t.attempt_id, "canonical question", t.canonical_question_id,
                              a.canonical_question_id, "wrong_ownership")
                latest[t.attempt_id] = t             # states are published in order
            self.idx["attempts"] = latest
            if asg:
                for a in asg.values():
                    mine = [t for t in latest.values() if t.assignment_id == a.assignment_id]
                    if mine:
                        self.call("attempts", a.assignment_id, "conflicting_identity", check_attempt_history, a, mine)
                known = [t for t in latest.values() if t.assignment_id in asg]
                self.call("attempts", "all", "duplicate_claim", check_single_accepted_generation,
                          list(asg.values()), known)
        for t in self.idx.get("traces", {}).values():
            bd = t.binding
            if bd is None:
                self.add("incompatible", "traces", t.trace_id, "no revised-pipeline binding")
                continue
            att = self.ref("traces", t.trace_id, "attempt", "attempts", bd.attempt_id)
            if att is not None:
                self.same("traces", t.trace_id, "the attempt's trace", att.trace_id, t.trace_id)
            a = self.ref("traces", t.trace_id, "assignment", "assignments", bd.collection_assignment_id)
            if a is not None:
                self.same("traces", t.trace_id, "the namespace of its assignment", scope_of(t), scope_of(a),
                          "wrong_ownership")
                if a.execution is not None and t.generation_kind not in ORIGIN_KINDS[a.execution.input_origin]:
                    self.add("incompatible", "traces", t.trace_id, f"a {t.generation_kind} generation from "
                             f"{a.execution.input_origin} input")
                for f in ("canonical_question_id", "leakage_group_id", "research_role", "role_manifest_id",
                          "dedup_release_id"):
                    self.same("traces", t.trace_id, f, getattr(bd, f), getattr(a, f),
                              "cross_release" if f == "dedup_release_id" else "wrong_ownership")
        # TV-I2.1: one audited corpus has one purpose; a mixture is reported on every assignment that differs
        first = next(iter(asg.values()), None)
        for a in asg.values():
            if (a.execution, scope_of(a)) != (first.execution, scope_of(first)):
                self.add("incompatible", "assignments", a.assignment_id, "its purpose or input origin differs from "
                         f"that of {first.assignment_id}")
        for m in self.idx.get("captures", {}).values():
            t = self.ref("captures", m.capture_manifest_id, "trace", "traces", m.trace_id)
            if t is not None:
                self.call("captures", m.capture_manifest_id, "wrong_coordinate_map", check_manifest_against_trace, m, t)
            att = self.ref("captures", m.capture_manifest_id, "attempt", "attempts", m.attempt_id)
            if att is not None:
                self.call("captures", m.capture_manifest_id, "conflicting_identity", check_manifest_against_attempt,
                          m, att)
        for m in self.idx.get("measurements", {}).values():
            sec = {"generation_attempt": "attempts", "reasoning_trace": "traces",
                   "capture_manifest": "captures"}.get(m.subject_kind)
            if sec:
                self.ref("measurements", m.measurement_id, m.subject_kind.replace("_", " "), sec, m.subject_id)

    def storage(self) -> None:
        recs = self.idx.get("storage", {})
        originals = Counter()
        for r in recs.values():
            rid = r.storage_record_id
            m = self.ref("storage", rid, "capture manifest", "captures", r.capture_manifest_id)
            if m is not None:
                self.same("storage", rid, "trace", r.trace_id, m.trace_id, "wrong_ownership")
                self.same("storage", rid, "attempt", r.attempt_id, m.attempt_id, "wrong_ownership")
                self.same("storage", rid, "namespace", scope_of(r), scope_of(m), "wrong_ownership")
                self.same("storage", rid, "hidden size", r.hidden_size, m.hidden_size, "incompatible")
                for f in ("prompt_token_count", "processed_generated_tokens"):
                    if getattr(r, f) is not None:
                        self.same("storage", rid, f, getattr(r, f), getattr(m, f), "wrong_coordinate_map")
                if r.capture_evidence.kind == "capture_manifest":
                    self.same("storage", rid, "capture evidence digest", r.capture_evidence.sha256,
                              self.b.captures[r.capture_manifest_id][1])
                cap = {x.layer: x.captured for x in m.layers}
                for x in r.layers:
                    if not x.stored.issubset(cap.get(x.layer, PositionSet.empty())):
                        self.add("wrong_coordinate_map", "storage", rid,
                                 f"layer {x.layer} stores positions its capture never recorded")
            if r.representation.kind == "original_write":
                originals[(r.store_id, r.capture_manifest_id)] += 1
            else:
                src = self.ref("storage", rid, "source record", "storage", r.representation.source_record_id)
                if src is not None:
                    self.same("storage", rid, "capture of the source record", src.capture_manifest_id,
                              r.capture_manifest_id, "wrong_ownership")
                    if r.representation.kind != "verified_subset":
                        self.same("storage", rid, "logical content", r.logical_content_sha256,
                                  src.logical_content_sha256)
        for (s, c), n in originals.items():
            if n > 1:
                self.add("duplicate_claim", "storage", c, f"{n} original records of one capture in store {s}")
        for v in self.idx.get("verifications", {}).values():
            r = self.ref("verifications", v.verification_id, "storage record", "storage", v.storage_record_id)
            if r is not None:
                for f, k in (("capture_manifest_id", "wrong_ownership"), ("trace_id", "wrong_ownership"),
                             ("store_id", "conflicting_identity"),
                             ("logical_content_sha256", "stale_verification")):
                    self.same("verifications", v.verification_id, f, getattr(v, f), getattr(r, f), k)
                stored = r.stored_coverage()
                for x in v.layers:
                    if x.stored != stored.get(x.layer, PositionSet.empty()):
                        self.add("stale_verification", "verifications", v.verification_id,
                                 f"layer {x.layer}: verified positions differ from the stored ones")
            if self.max_age is not None and self.now - v.verified_at > self.max_age:
                self.add("stale_verification", "verifications", v.verification_id,
                         f"verified {(self.now - v.verified_at).days} day(s) ago; a point-in-time check")

    def annotation(self) -> None:
        def subject(section, rid, r):
            t = self.ref(section, rid, "trace", "traces", r.trace_id)
            if t is not None:
                self.same(section, rid, "annotated trace content", r.subject.trace_sha256,
                          self.b.traces[r.trace_id][1])

        for r in self.idx.get("requests", {}).values():
            subject("requests", r.request_id, r)
        for v in self.idx.get("annotations", {}).values():
            vid = v.annotation_version_id
            subject("annotations", vid, v)
            if v.source == "automated_judge":
                q = self.ref("annotations", vid, "request", "requests", v.basis_id)
                if q is not None:
                    self.same("annotations", vid, "trace of the request", q.trace_id, v.trace_id, "wrong_ownership")
                    self.same("annotations", vid, "judge configuration", v.config_digest, q.config_digest,
                              "incompatible")
            elif self.b.adjudications and v.basis_id not in self.b.adjudications:
                self.add("dangling_reference", "annotations", vid, f"adjudication {v.basis_id} is not supplied")
            if v.supersedes:
                old = self.ref("annotations", vid, "superseded version", "annotations", v.supersedes)
                if old is not None:
                    self.same("annotations", vid, "trace of the superseded version", old.trace_id, v.trace_id,
                              "wrong_ownership")
        for s in self.idx.get("selections", {}).values():
            for e in s.entries:
                v = self.ref("selections", s.selection_id, "annotation version", "annotations",
                             e.annotation_version_id)
                if v is not None:
                    self.same("selections", s.selection_id, f"trace of {e.annotation_version_id}", e.trace_id,
                              v.trace_id, "wrong_ownership")
                    self.same("selections", s.selection_id, f"content of {e.annotation_version_id}",
                              e.annotation_sha256, v.annotation_sha256)
            for g in s.gaps:
                self.ref("selections", s.selection_id, "unselected trace", "traces", g.trace_id)

    def research(self) -> None:
        for e in self.idx.get("eligibilities", {}).values():
            eid = e.eligibility_id
            t = self.ref("eligibilities", eid, "trace", "traces", e.trace_id)
            if t is not None:
                self.same("eligibilities", eid, "trace content", e.trace_sha256, self.b.traces[e.trace_id][1])
                if t.binding is not None:
                    for f in ("leakage_group_id", "canonical_question_id", "research_role"):
                        self.same("eligibilities", eid, f, getattr(e, f), getattr(t.binding, f), "wrong_ownership")
                    a = self.idx.get("assignments", {}).get(t.binding.collection_assignment_id)
                    if a is not None:                  # a missing one is already reported on its trace
                        self.same("eligibilities", eid, "purpose and input origin", e.execution, a.execution,
                                  "wrong_ownership")
            v = self.ref("eligibilities", eid, "annotation version", "annotations", e.annotation_version_id)
            if v is not None:
                self.same("eligibilities", eid, "trace of the annotation", v.trace_id, e.trace_id, "wrong_ownership")
                self.same("eligibilities", eid, "annotation content", e.annotation_sha256, v.annotation_sha256)
            s = self.ref("eligibilities", eid, "selection", "selections", e.annotation_selection_id)
            if s is not None and e.annotation_version_id is not None and e.annotation_version_id not in {
                    x.annotation_version_id for x in s.entries}:
                self.add("incompatible", "eligibilities", eid, "its annotation version is not the selected one")
            a = self.ref("eligibilities", eid, "anchor set", "anchors", e.anchor_set_id)
            if a is not None:
                self.same("eligibilities", eid, "trace of the anchor set", a.trace_id, e.trace_id, "wrong_ownership")
            r = self.ref("eligibilities", eid, "storage record", "storage", e.storage_record_id)
            if r is not None:
                self.same("eligibilities", eid, "trace of the stored activations", r.trace_id, e.trace_id,
                          "wrong_ownership")
                self.same("eligibilities", eid, "stored content", e.logical_content_sha256, r.logical_content_sha256,
                          "stale_verification")
            ver = self.ref("eligibilities", eid, "verification", "verifications", e.verification_id)
            if ver is not None:
                self.same("eligibilities", eid, "storage record of the verification", ver.storage_record_id,
                          e.storage_record_id, "stale_verification")
        rm = self.b.role_manifest
        for p in self.idx.get("populations", {}).values():
            pid = p.population_id
            if rm is not None:
                self.same("populations", pid, "role manifest", p.role_manifest_id, rm.manifest_id, "cross_release")
                self.same("populations", pid, "deduplication release", p.dedup_release_id, rm.dedup_release_id,
                          "cross_release")
            self.ref("populations", pid, "selection", "selections", p.annotation_selection_id)
            role = USAGE_ROLE.get(p.kind)
            for m in p.members:
                e = self.ref("populations", pid, "eligibility", "eligibilities", m.eligibility_id)
                if e is None:
                    continue
                for f in ("trace_id", "canonical_question_id", "leakage_group_id"):
                    self.same("populations", pid, f"member {f}", getattr(m, f), getattr(e, f), "wrong_ownership")
                self.same("populations", pid, "annotation selection of a member", e.annotation_selection_id,
                          p.annotation_selection_id, "incompatible")
                if role in ("training", "development_validation", "natural_calibration", "natural_final_evaluation"):
                    self.same("populations", pid, "role of a member", e.research_role, role, "incompatible")
            if p.parent_population_id is not None:
                parent = self.ref("populations", pid, "parent population", "populations", p.parent_population_id)
                if parent is not None:
                    extra = {m.trace_id for m in p.members} - {m.trace_id for m in parent.members}
                    for t in sorted(extra):
                        self.add("unexpected_member", "populations", pid, f"{t} is not in the parent population")

    def protection(self) -> None:
        for s in self.b.sae_selections or ():
            sid = getattr(s, "core_id", None) or s.reservoir_id
            self.call("sae_selections", sid, "invalid_record", lambda s=s: type(s).from_dict(s.to_dict()))
            for m in s.members:
                r = self.ref("sae_selections", sid, "storage record", "storage", m.storage_record_id)
                if r is not None:
                    self.same("sae_selections", sid, "trace of a member", m.trace_id, r.trace_id, "wrong_ownership")
                    self.same("sae_selections", sid, "capture of a member", m.capture_manifest_id,
                              r.capture_manifest_id, "wrong_ownership")
                self.ref("sae_selections", sid, "verification", "verifications", m.verification_id)
                t = self.ref("sae_selections", sid, "trace", "traces", m.trace_id)
                if t is not None and t.binding is not None and rm_role(t) not in ("training",
                                                                                  "natural_training_reservoir"):
                    self.add("incompatible", "sae_selections", sid, f"{m.trace_id} has role {rm_role(t)}")
        opened: dict[str, object] = {}
        for ev in self.b.obligations or ():
            m = self.ref("obligations", ev.obligation_id, "capture manifest", "captures", ev.capture_manifest_id)
            if m is not None and "storage" in self.idx:
                own = {r.logical_content_sha256 for r in self.idx["storage"].values()
                       if r.capture_manifest_id == ev.capture_manifest_id}
                if ev.logical_content_sha256 not in own:
                    self.add("dangling_reference", "obligations", ev.obligation_id,
                             "protects stored content that no supplied storage record holds")
            if ev.event == "close" and ev.obligation_id not in opened:
                self.add("dangling_reference", "obligations", ev.obligation_id, "closed without having been opened")
            if ev.event == "open":
                opened[ev.obligation_id] = ev

    # -- exhaustive membership (M8.1, D-352)
    def expected_members(self, o, p) -> None:
        """Compare ``o`` with what its population and their eligibility records require, in both directions."""
        done, still_open = [], []
        expected = self._expected_members(o, p, done, still_open)
        self.membership.append(MembershipCoverage(observation_set_id=o.observation_set_id, expected=expected,
                                                  established=done, unestablished=still_open))

    def _expected_members(self, o, p, done: list, still_open: list) -> Optional[int]:
        oid, sec = o.observation_set_id, "observation_sets"
        have: dict[str, dict[int, object]] = {}
        for x in o.observations:
            have.setdefault(x.trace_id, {})[x.generated_position] = x
        for s, what in (("populations", "which members the set must contain"),
                        ("eligibilities", "which positions and labels each member contributes")):
            if s not in self.idx:
                still_open.append(f"{what} ({s} not supplied)")
        if p is None or "eligibilities" not in self.idx:
            if p is None and "populations" in self.idx:
                still_open.append("which members the set must contain (its population is missing)")
            return None
        expected, open_members, unproven = 0, 0, set()
        for m in p.members:
            e, mine = self.idx["eligibilities"].get(m.eligibility_id), have.get(m.trace_id, {})
            cell = None if e is None else e.cell(p.task, p.horizon_tokens)
            if cell is None:
                open_members += 1
                if e is not None:
                    self.add("missing_member", sec, oid, f"{m.trace_id}: its eligibility has no {p.task}/"
                                                         f"{p.horizon_tokens} labels")
                continue
            definite = cell.positive.union(cell.negative)
            expected += definite.count
            got = PositionSet.of(mine)
            lost, extra = definite.difference(got), got.difference(definite)
            if lost.count:
                self.add("missing_member", sec, oid, f"{m.trace_id}: {lost.count} of {definite.count} labelled and "
                                                     f"available positions are absent ({_some(lost)})")
            if extra.count:
                self.add("unexpected_member", sec, oid, f"{m.trace_id}: {extra.count} position(s) without a definite, "
                                                        f"available label ({_some(extra)})")
            self.member_content(oid, p, e, cell, mine)
            unproven |= self.member_evidence(oid, e, definite, cell)
        if open_members:
            still_open.append(f"positions and labels of {open_members} member(s) (eligibility missing)")
        else:
            done += ["every member of the population", "every definite available position, in both "
                     "directions", "every label against its eligibility record"]
        for s, what in (("anchors", "that the labelled positions cover the complete anchor sets"),
                        ("verifications", "that every position is verified in the required layers"),
                        ("storage", "the coordinate map of the stored traces")):
            if s in self.idx and s not in unproven:
                done.append(what)
            else:
                still_open.append(f"{what} ({s} not supplied or incomplete)")
        for s, what in (("annotations", "the annotation versions behind the labels"),
                        ("traces", "the accepted traces behind the labels")):
            if s in self.idx:
                done.append(what)
            else:
                still_open.append(f"{what} ({s} not supplied)")
        return expected

    def member_content(self, oid, p, e, cell, mine) -> None:
        """Label and evidence references of the observations of one member, against its eligibility record."""
        ev = {x.position: x for x in cell.evidence}
        for pos, x in sorted(mine.items()):
            label = 1 if pos in cell.positive else 0 if pos in cell.negative else None
            if label is not None and (x.label, x.label_state) != (label, "positive" if label else "negative"):
                self.add("incompatible", "observation_sets", oid, f"{x.observation_id}: label {x.label} at position "
                                                                  f"{pos} of {x.trace_id}, but its eligibility says "
                                                                  f"{label}")
            wrong = [f for f in _FROM_ELIGIBILITY if getattr(x, f) != getattr(e, f)]
            wrong += [f for f in ("task", "horizon_tokens", "population_id") if getattr(x, f) != getattr(p, f)]
            if x.termination_convention != e.termination_convention.key:
                wrong.append("termination_convention")
            if pos in ev:
                wrong += [f for f in ("window_status", "target_event_ids", "target_onset_token")
                          if getattr(x, f) != getattr(ev[pos], f)]
            if wrong:
                self.add("incompatible", "observation_sets", oid, f"{x.observation_id}: {', '.join(wrong)} differ from "
                                                                  "its eligibility record or population")

    def member_evidence(self, oid, e, definite, cell) -> set[str]:
        """Check the eligibility's positions against anchors, stored prompt length and verification; returns the
        sections that could not be used for this member."""
        open_: set[str] = set()
        a = self.idx.get("anchors", {}).get(e.anchor_set_id)
        if a is None:
            open_.add("anchors")
        else:
            states = PositionSet.empty()
            for s in ("positive", "negative", "censored", "ineligible", "uncertain", "unresolved",
                      "activation_unavailable"):
                states = states.union(getattr(cell, s))
            if states != a.anchors:
                gap = a.anchors.difference(states).union(states.difference(a.anchors))
                self.add("missing_member", "observation_sets", oid, f"{e.trace_id}: the labelled positions and the "
                                                                    f"anchor set differ ({_some(gap)})")
        r = self.idx.get("storage", {}).get(e.storage_record_id)
        v = self.idx.get("verifications", {}).get(e.verification_id)
        if r is None or r.prompt_token_count is None:
            return open_ | {"storage", "verifications"}
        if v is None:
            return open_ | {"verifications"}
        n = r.prompt_token_count
        full = PositionSet(ranges=[(s + n, t + n) for s, t in definite.ranges])
        for layer in e.required_layers:
            gap = full.difference(v.stored_positions(layer))
            if gap.count:
                self.add("incompatible", "observation_sets", oid, f"{e.trace_id}: {gap.count} labelled position(s) are "
                                                                  f"not verified in required layer {layer}")
        return open_

    def comparison_members(self, c, o) -> None:
        """Common membership and exclusions of a matched-layer comparison, derived again from the verifications."""
        sec, cid = "comparisons", c.comparison_id
        ids = [x.observation_id for x in o.observations]
        out = {x.observation_id: x for x in c.excluded}
        claimed = Counter([*c.common_ids, *out])
        for i in sorted(set(ids) - set(claimed)):
            self.add("missing_member", sec, cid, f"{i} is neither common nor an explicit exclusion")
        for i in sorted(k for k, n in claimed.items() if n > 1 or k not in set(ids)):
            self.add("unexpected_member", sec, cid, f"{i} is listed twice or is not in the observation set")
        if "verifications" not in self.idx:
            return
        for x in o.observations:
            v = self.idx["verifications"].get(x.verification_id)
            if v is None or x.observation_id not in claimed:
                continue
            missing = [L for L in c.layers if x.full_sequence_position not in v.stored_positions(L)]
            ex = out.get(x.observation_id)
            if ex is None and missing:
                self.add("unexpected_member", sec, cid, f"{x.observation_id} is called common but is not verified in "
                                                        f"layer(s) {missing}")
            elif ex is not None and not missing and ex.missing_layers != c.layers:
                self.add("missing_member", sec, cid, f"{x.observation_id} is excluded for layer(s) {ex.missing_layers}, "
                                                     "where it is verified")

    def downstream(self) -> None:
        for o in self.idx.get("observation_sets", {}).values():
            oid = o.observation_set_id
            p = self.ref("observation_sets", oid, "population", "populations", o.population_id)
            self.expected_members(o, p)
            if p is not None:
                self.same("observation_sets", oid, "population membership", o.population_membership_sha256,
                          p.membership_sha256, "incompatible")
                for f in ("role_manifest_id", "annotation_selection_id", "task", "horizon_tokens"):
                    self.same("observation_sets", oid, f, getattr(o, f), getattr(p, f), "incompatible")
                members = {m.trace_id: m.eligibility_id for m in p.members}
                for t, e in sorted({(x.trace_id, x.eligibility_id) for x in o.observations}):
                    if members.get(t) != e:
                        self.add("unexpected_member", "observation_sets", oid, f"{t} with {e} is not a member of "
                                                                                "its population")
            for x in o.observations:
                r = self.ref("observation_sets", oid, "storage record", "storage", x.storage_record_id)
                bad = x.full_sequence_position != x.prompt_token_count + x.generated_position
                if r is not None:
                    if r.trace_id != x.trace_id or r.capture_manifest_id != x.capture_manifest_id:
                        self.add("wrong_ownership", "observation_sets", oid,
                                 f"{x.observation_id} points to the activations of {r.trace_id}")
                    bad = bad or (r.prompt_token_count is not None and r.prompt_token_count != x.prompt_token_count)
                if bad:
                    self.add("wrong_coordinate_map", "observation_sets", oid,
                             f"{x.observation_id}: prompt length and positions disagree with the stored trace")
        for c in self.idx.get("comparisons", {}).values():
            o = self.ref("comparisons", c.comparison_id, "observation set", "observation_sets", c.observation_set_id)
            if o is not None:
                self.same("comparisons", c.comparison_id, "intended membership", c.intended_membership_sha256,
                          o.membership_sha256, "incompatible")
                self.comparison_members(c, o)
        for v in self.idx.get("views", {}).values():
            o = self.ref("views", v.view_id, "observation set", "observation_sets", v.observation_set_id)
            c = self.ref("views", v.view_id, "comparison", "comparisons", v.comparison_id)
            if o is not None:
                want = c.common_membership_sha256 if c is not None else o.membership_sha256
                if v.comparison_id is None or c is not None:
                    self.same("views", v.view_id, "membership", v.membership_sha256, want, "incompatible")
                self.same("views", v.view_id, "population", v.population_id, o.population_id, "incompatible")
            if self.idx.get("captures"):
                sizes = {(m.model_id, m.hidden_size, m.num_layers) for m in self.idx["captures"].values()}
                rep = v.representation
                if (rep.model_id, rep.hidden_size, rep.num_layers) not in sizes:
                    self.add("incompatible", "views", v.view_id, "its representation describes another model")
            n = self.ref("views", v.view_id, "normalization", "normalizations", v.normalization_id)
            if n is not None:
                self.same("views", v.view_id, "representation of the normalization", n.representation_id,
                          v.representation_id, "incompatible")
        for n in self.idx.get("normalizations", {}).values():
            v = self.ref("normalizations", n.normalization_id, "fitting view", "views", n.view_id)
            if v is not None:
                self.same("normalizations", n.normalization_id, "purpose of the fitting view", v.purpose, "training",
                          "incompatible")
                self.same("normalizations", n.normalization_id, "membership of the fitting view",
                          n.membership_sha256, v.membership_sha256, "incompatible")
        for s in self.idx.get("evaluation_specs", {}).values():
            v = self.ref("evaluation_specs", s.spec_id, "view", "views", s.view_id)
            if v is not None:
                self.same("evaluation_specs", s.spec_id, "population kind", s.population_kind, v.population_kind,
                          "incompatible")


_FROM_ELIGIBILITY = ("trace_sha256", "canonical_question_id", "leakage_group_id", "research_role", "eligibility_id",
                     "annotation_selection_id", "annotation_version_id", "annotation_sha256", "anchor_set_id",
                     "capture_manifest_id", "storage_record_id", "verification_id", "logical_content_sha256",
                     "availability_basis")


def _some(ps: PositionSet) -> str:
    """At most three ranges, for messages (never the expanded positions)."""
    parts = [str(a) if b == a + 1 else f"{a}-{b - 1}" for a, b in ps.ranges[:3]]
    return "positions " + ", ".join(parts) + (", ..." if len(ps.ranges) > 3 else "")


def rm_role(trace) -> str:
    return trace.binding.research_role


def audit_lineage(bundle: LineageBundle, *, max_records: int, max_verification_age: Optional[timedelta] = None,
                  now: Optional[datetime] = None) -> LineageReport:
    """Audit the supplied records together. ``max_records`` bounds the work explicitly; ``max_verification_age``
    (with ``now``) additionally reports point-in-time copy verifications older than that."""
    if max_verification_age is not None and now is None:
        raise ConfigError("a verification age limit needs the time to compare with")
    a = _Audit(bundle, max_records, max_verification_age, now)
    a.index()
    for step in (a.pool, a.generation, a.storage, a.annotation, a.research, a.protection, a.downstream):
        step()
    seen: dict[tuple, LineageProblem] = {}
    for p in a.problems:                             # one shared wrong reference is one finding
        seen.setdefault((p.kind, p.section, p.record_id, p.problem), p)
    return LineageReport(checked=a.checked, not_supplied=[s for s in SECTIONS if s not in a.checked],
                         problems=list(seen.values()), membership=a.membership)
