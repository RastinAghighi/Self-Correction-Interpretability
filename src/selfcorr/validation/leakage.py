"""Population isolation audit over complete leakage groups (M8; D-329, D-341).

Each population builder checks its own members. This audit looks at all uses together, at the level of leakage
groups, with the approved pair policies: research roles by :func:`~selfcorr.contracts.roles.roles_compatible`
(authorized reuse such as training and the natural SAE reservoir stays allowed) and judge-lifecycle exposure by
:func:`~selfcorr.contracts.roles.lifecycle_compatibility` (``undecided`` is not permission). Fitted quantities are
followed to the groups they were fitted on.

It enforces isolation of the relationships the deduplication release KNOWS. Whether deduplication found every related
question is a separate empirical question (recall; D-185) that no audit of recorded groups can answer; the report
says so every time.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping, Optional, Sequence

from ..contracts.base import ContractModel
from ..contracts.roles import lifecycle_compatibility, roles_compatible
from ..research.populations import KNOWN_LIFECYCLE, USAGE_ROLE

RECALL_NOTE = ("Isolation is enforced for the leakage relations recorded in the release. Deduplication recall on real "
               "data is not measured here (D-185).")

# uses that must never influence, or be influenced by, a final evaluation or protected group
EVALUATION_USES = frozenset({"natural_final_evaluation", "balanced_final_evaluation",
                             "independent_confirmation", "protected_external_evaluation", "natural_calibration",
                             "development_validation"})

NESTED = frozenset({"natural_final_evaluation", "balanced_final_evaluation"})


class IsolationProblem(ContractModel):
    rule: str
    leakage_group_id: str
    uses: list[str]
    detail: str


class IsolationReport(ContractModel):
    groups_checked: int
    uses: dict[str, int]                              # use -> leakage groups
    nested: list[dict]                                # recorded overlap of nested evaluations with their parents
    problems: list[IsolationProblem]
    limitation: str = RECALL_NOTE

    @property
    def isolated(self) -> bool:
        return not self.problems

    def text(self) -> str:
        out = [f"Isolation audit: {self.groups_checked} leakage groups, {len(self.problems)} problem(s)."]
        out += [f"  {p.leakage_group_id}: {p.detail} [{p.rule}]" for p in self.problems]
        out += [f"  Nested: {n['population_id']} uses {n['shared_groups']} group(s) of its parent; it is not an "
                "independent replication." for n in self.nested]
        return "\n".join([*out, f"  Limitation: {self.limitation}"]) + "\n"


def audit_isolation(*, role_manifest, populations: Sequence = (), exposure: Optional[Mapping[str, Iterable[str]]] = None,
                    sae_selections: Sequence = (), group_of_trace: Optional[Mapping[str, str]] = None,
                    fitted: Sequence = (), extra_uses: Optional[Mapping[str, Iterable[str]]] = None
                    ) -> IsolationReport:
    """``populations`` are research populations; ``exposure`` maps a leakage group to its judge-lifecycle roles
    (every group of the manifest must be listed: missing evidence is not absence); ``fitted`` are
    ``(name, population_id)`` pairs of statistics or directions and the population they were fitted on;
    ``extra_uses`` maps a research role to groups used outside a population record (e.g.
    ``independent_confirmation``; an intervention evaluation uses the role of the population it evaluates)."""
    problems: list[IsolationProblem] = []
    uses: dict[str, set[str]] = defaultdict(set)      # group -> research roles it is used for
    via: dict[tuple, set[str]] = defaultdict(set)
    known = {a.leakage_group_id: a for a in role_manifest.assignments}
    question_group = {q: a.leakage_group_id for a in role_manifest.assignments for q in a.canonical_question_ids}

    def bad(rule, g, us, detail):
        problems.append(IsolationProblem(rule=rule, leakage_group_id=g, uses=sorted(us), detail=detail))

    def use(g, role, name):
        uses[g].add(role)
        via[(g, role)].add(name)

    by_id = {p.population_id: p for p in populations}
    nested = []
    for p in populations:
        role = USAGE_ROLE[p.kind]
        if p.dedup_release_id != role_manifest.dedup_release_id or p.role_manifest_id != role_manifest.manifest_id:
            bad("population_substitution", "-", [role], f"{p.population_id} was built over another release or role "
                                                       "manifest")
        for m in p.members:
            g = question_group.get(m.canonical_question_id)
            if g != m.leakage_group_id:
                bad("population_substitution", m.leakage_group_id, [role],
                    f"{p.population_id}: question {m.canonical_question_id} belongs to group {g}")
            use(g or m.leakage_group_id, role, p.population_id)
        if p.parent_population_id is not None:
            parent = by_id.get(p.parent_population_id)
            mine = {m.leakage_group_id for m in p.members}
            if parent is None:
                bad("nested_evaluation", "-", [role], f"{p.population_id}: its parent population is not supplied")
            else:
                shared = mine & {m.leakage_group_id for m in parent.members}
                nested.append({"population_id": p.population_id, "parent_population_id": parent.population_id,
                               "shared_groups": len(shared), "independent": False})
                for g in sorted(mine - shared):
                    bad("nested_evaluation", g, [role], f"{p.population_id} contains a group outside its parent")
            if p.independent_of_parent is not False:
                bad("nested_evaluation", "-", [role], f"{p.population_id} is presented as independent of its parent")
    for s in sae_selections:
        sid = getattr(s, "core_id", None) or s.reservoir_id
        for t in ({m.trace_id for m in s.members}):
            g = (group_of_trace or {}).get(t)
            if g is None:
                bad("unknown_group", "-", ["natural_training_reservoir"], f"{sid}: the group of {t} is not known")
            else:
                use(g, "natural_training_reservoir", sid)
    for role, groups in (extra_uses or {}).items():
        for g in groups:
            use(g, role, "declared use")

    for g, roles in sorted(uses.items()):
        a = known.get(g)
        if a is None:
            bad("unknown_group", g, roles, "the group is not part of the role manifest")
            continue
        seen = set()
        for r in sorted(roles):
            for q in sorted(set(a.roles) | roles):
                # the balanced evaluation is nested in the natural one by definition; its nesting is checked above
                pair = frozenset({r, q})
                if pair != NESTED and pair not in seen and not roles_compatible(r, q):
                    seen.add(pair)
                    bad("role_isolation", g, {r, q}, f"used for {r} ({', '.join(sorted(via[(g, r)]))}) and "
                                                     f"{'assigned to' if q in a.roles else 'also used for'} {q}")
        if a.protected and roles - {"protected_external_evaluation"}:
            bad("protected_group", g, roles, "a protected benchmark group is used outside protected evaluation")
        if exposure is None or g not in exposure:
            bad("unknown_lifecycle", g, roles, "its judge-development and acceptance exposure is not established")
            continue
        for life in sorted(set(exposure[g]) | set(a.lifecycle_roles)):
            for r in sorted(roles):
                verdict = lifecycle_compatibility(life, r) if life in KNOWN_LIFECYCLE else "undecided"
                if life != "excluded" and verdict != "compatible_pending_eligibility":
                    bad("lifecycle_isolation", g, {r}, f"exposed to {life.replace('_', ' ')} and used for {r} "
                                                       f"({verdict})")

    for name, pid in fitted:
        p = by_id.get(pid)
        if p is None:
            bad("fitted_on_unknown_population", "-", [], f"{name} was fitted on {pid}, which is not supplied")
            continue
        role = USAGE_ROLE[p.kind]
        if role != "training":
            bad("fitted_outside_training", "-", [role], f"{name} was fitted on {role} data ({pid})")
        for g in sorted({m.leakage_group_id for m in p.members}):
            hit = uses[g] & EVALUATION_USES
            if hit:
                bad("fitted_on_evaluation_group", g, hit, f"{name} includes a group used for {', '.join(sorted(hit))}")
    counts: dict[str, int] = defaultdict(int)
    for roles in uses.values():
        for r in roles:
            counts[r] += 1
    return IsolationReport(groups_checked=len(uses), uses=dict(sorted(counts.items())), nested=nested,
                           problems=problems)
