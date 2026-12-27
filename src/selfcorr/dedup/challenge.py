"""Challenge-set evaluation of retrieval and relationship verification (GD-I1; D-178, D-186).

A challenge pair belongs to a **family**: everything derived from one underlying problem. A family lives in exactly one
partition, ``development`` (may be looked at and tuned on) or ``acceptance`` (used once, under a frozen identity). Two
families of different partitions that share a wording, or a wording up to numbers and letters, are refused.

The evaluation separates retrieval (is the pair proposed?), verification given the pair, and both together. Abstentions
and unusable answers are misses of recall, never negatives. Precision on such a set describes this set: production
precision needs a probability sample of the pairs that retrieval really proposes.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any, Literal, Mapping, Optional, Sequence

from pydantic import Field, model_validator

from ..config.schema import StrictModel
from ..errors import LeakageError, SafetyGateError
from ..storage.ids import content_digest
from .relationships import EQUIVALENCE, LEAKAGE, RelationshipVerdict
from .statistics import against_target, confusion, proportion

CATEGORIES = ("equivalent", "leakage_relevant", "hard_negative", "ordinary_independent", "ambiguous")
PARTITIONS = ("development", "acceptance")
EVALUATION_VERSION = "gd-challenge-evaluation-v1"
_GOLD = {"equivalent": ("equivalent", "leakage_relevant"), "leakage_relevant": ("not_equivalent", "leakage_relevant"),
         "hard_negative": ("not_equivalent", "not_leakage_relevant"),
         "ordinary_independent": ("not_equivalent", "not_leakage_relevant"), "ambiguous": ("uncertain", "uncertain")}


class ChallengePair(StrictModel):
    pair_id: str
    family: str
    partition: Literal["development", "acceptance"]
    category: Literal["equivalent", "leakage_relevant", "hard_negative", "ordinary_independent", "ambiguous"]
    construction: str                               # for example variable_renaming, changed_constant, missing_context
    origin: Literal["controlled", "natural"]
    a: str = Field(min_length=1)
    b: str = Field(min_length=1)
    source_a: str
    source_b: str
    protected_a: bool = False
    protected_b: bool = False
    # Ambiguous pairs may have one definite dimension; everything else follows from the category.
    equivalence: Optional[Literal["equivalent", "not_equivalent", "uncertain"]] = None
    leakage_relevance: Optional[Literal["leakage_relevant", "not_leakage_relevant", "uncertain"]] = None

    @model_validator(mode="after")
    def _consistent(self) -> "ChallengePair":
        gold = self.gold
        if self.category == "ambiguous":
            if "uncertain" not in gold:
                raise ValueError(f"{self.pair_id}: an ambiguous pair has at least one uncertain dimension")
        elif gold != _GOLD[self.category]:
            raise ValueError(f"{self.pair_id}: label {gold} contradicts the category {self.category}")
        if gold[0] == "equivalent" and gold[1] != "leakage_relevant":
            raise ValueError(f"{self.pair_id}: equivalent questions are leakage-relevant by definition")
        if self.protected_a and self.protected_b:
            raise ValueError(f"{self.pair_id}: protected-internal pairs are deferred and not part of a challenge")
        return self

    @property
    def gold(self) -> tuple[str, str]:
        e, lk = _GOLD[self.category]
        return self.equivalence or e, self.leakage_relevance or lk

    @property
    def protected_crossing(self) -> bool:
        return self.protected_a != self.protected_b


class ChallengeSet(StrictModel):
    schema_version: Literal[1]
    challenge_id: str
    label_status: Literal["synthetic_fixture", "human_verified"]
    pairs: list[ChallengePair]
    distractors: list[str] = []                     # discovery questions that crowd the search

    @model_validator(mode="after")
    def _unique(self) -> "ChallengeSet":
        ids = [p.pair_id for p in self.pairs]
        if len(set(ids)) != len(ids):
            raise ValueError("a pair id occurs twice")
        return self

    @property
    def digest(self) -> str:
        return content_digest(self.model_dump(mode="json"))


def load_challenge(path: Path) -> ChallengeSet:
    from ..config.loader import parse_config

    out = parse_config(path, ChallengeSet)
    check_partitions(out)
    return out


# -- partitions -----------------------------------------------------------------------------------------------------------

_TOKEN = re.compile(r"\\[A-Za-z]+|[^\W\d_]+|\d+(?:\.\d+)?|[^\w\s]")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(unicodedata.normalize("NFKC", text).lower())


def skeleton(text: str) -> str:
    """Numbers and single letters are masked and punctuation is dropped: renamed variables and changed constants keep it."""
    out = []
    for t in _tokens(text):
        if t[0].isdigit():
            out.append("#")
        elif len(t) == 1 and t.isalpha():
            out.append("v")
        elif t[0].isalpha() or t[0] == "\\" or t in "+-*/^=<>":
            out.append(t)
    return " ".join(out)


def _overlap(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def partition_problems(pairs: Sequence[ChallengePair], *, max_overlap: float = 0.7) -> list[str]:
    """Families in several partitions, or wordings that reappear across the partitions. Pattern-based: a finding is
    decisive, silence is not a proof that two families are unrelated."""
    out = []
    where: dict[str, set[str]] = {}
    for p in pairs:
        where.setdefault(p.family, set()).add(p.partition)
    out += [f"family {f} is in several partitions" for f, s in sorted(where.items()) if len(s) > 1]
    texts: dict[str, list[tuple[str, str]]] = {k: [] for k in PARTITIONS}
    for p in pairs:
        texts[p.partition] += [(p.pair_id, p.a), (p.pair_id, p.b)]
    acc = [(i, " ".join(_tokens(t)), skeleton(t)) for i, t in texts["acceptance"]]
    for i, t in texts["development"]:
        norm, skel = " ".join(_tokens(t)), skeleton(t)
        for j, norm2, skel2 in acc:
            if norm == norm2:
                out.append(f"{i} and {j}: the same question in both partitions")
            elif skel == skel2:
                out.append(f"{i} and {j}: the same question up to numbers and letters in both partitions")
            elif _overlap(set(skel.split()), set(skel2.split())) >= max_overlap and len(skel.split()) >= 6:
                out.append(f"{i} and {j}: nearly the same wording in both partitions")
    return list(dict.fromkeys(out))


def check_partitions(challenge: ChallengeSet) -> None:
    problems = partition_problems(challenge.pairs)
    if problems:
        raise LeakageError("development and acceptance are not separate:\n  - " + "\n  - ".join(problems[:20]))


def composition(challenge: ChallengeSet, planned: Mapping[str, int]) -> dict:
    out = {}
    for part in (*PARTITIONS, "all"):
        rows = [p for p in challenge.pairs if part in (p.partition, "all")]
        out[part] = {"pairs": len(rows), "families": len({p.family for p in rows}),
                     "categories": {c: sum(p.category == c for p in rows) for c in CATEGORIES}}
    out["planned"] = {"pairs": sum(planned.values()), "categories": dict(planned)}
    out["missing_for_plan"] = {c: max(0, planned.get(c, 0) - out["all"]["categories"][c]) for c in CATEGORIES}
    return out


# -- metrics ---------------------------------------------------------------------------------------------------------------


def outcome(v: Optional[RelationshipVerdict]) -> tuple[str, str]:
    """What a pair counts as: only a complete, accepted verdict decides. Everything else is ``unresolved``."""
    if v is None or v.problems() or v.state != "verified":
        return "unresolved", "unresolved"
    return v.equivalence, v.leakage_relevance


def _rate(rows: Sequence[ChallengePair], good) -> dict:
    return proportion([bool(good(p)) for p in rows], [p.family for p in rows])


def dimension_metrics(pairs: Sequence[ChallengePair], pred: Mapping[str, tuple[str, str]], dim: int, positive: str) -> dict:
    """Precision counts a definite positive on an ambiguous pair as wrong: the label says that it cannot be decided."""
    said = [p for p in pairs if pred[p.pair_id][dim] == positive]
    real = [p for p in pairs if p.gold[dim] == positive]
    resolved = [p for p in real if pred[p.pair_id][dim] != "unresolved"]
    return {"precision": _rate(said, lambda p: p.gold[dim] == positive),
            "recall": _rate(real, lambda p: pred[p.pair_id][dim] == positive),
            "recall_among_resolved": _rate(resolved, lambda p: pred[p.pair_id][dim] == positive),
            "resolved_positives": _rate(real, lambda p: pred[p.pair_id][dim] != "unresolved")}


def verification_metrics(pairs: Sequence[ChallengePair], verdicts: Mapping[str, Optional[RelationshipVerdict]]) -> dict:
    pred = {p.pair_id: outcome(verdicts.get(p.pair_id)) for p in pairs}
    distinct = [p for p in pairs if p.gold == ("not_equivalent", "leakage_relevant")]
    states: dict[str, int] = {}
    for p in pairs:
        v = verdicts.get(p.pair_id)
        s = "not_asked" if v is None else "malformed" if v.problems() else v.state
        states[s] = states.get(s, 0) + 1
    ambiguous = [p for p in pairs if p.category == "ambiguous"]
    return {
        "pairs": len(pairs), "families": len({p.family for p in pairs}), "verdict_states": dict(sorted(states.items())),
        "resolved": _rate(pairs, lambda p: pred[p.pair_id][0] != "unresolved"),
        "equivalence": dimension_metrics(pairs, pred, 0, "equivalent"),
        "leakage": dimension_metrics(pairs, pred, 1, "leakage_relevant"),
        "distinct_leakage_recall": _rate(distinct, lambda p: pred[p.pair_id][1] == "leakage_relevant"),
        "ambiguous_left_unresolved": _rate(ambiguous, lambda p: pred[p.pair_id][0] == "unresolved"),
        "confusion": {"equivalence": confusion([p.gold[0] for p in pairs], [pred[p.pair_id][0] for p in pairs]),
                      "leakage": confusion([p.gold[1] for p in pairs], [pred[p.pair_id][1] for p in pairs])}}


def retrieval_metrics(pairs: Sequence[ChallengePair], found: set[str]) -> dict:
    def recall(rows):
        return _rate(rows, lambda p: p.pair_id in found)

    eq = [p for p in pairs if p.gold[0] == "equivalent"]
    leak = [p for p in pairs if p.gold == ("not_equivalent", "leakage_relevant")]
    return {"equivalence_recall": recall(eq), "distinct_leakage_recall": recall(leak),
            "protected_equivalence_recall": recall([p for p in eq if p.protected_crossing]),
            "exact_identity_recall": recall([p for p in eq if p.a == p.b]),
            "proposed_by_category": {c: sum(p.pair_id in found for p in pairs if p.category == c) for c in CATEGORIES}}


def end_to_end_metrics(pairs: Sequence[ChallengePair], found: set[str],
                       verdicts: Mapping[str, Optional[RelationshipVerdict]]) -> dict:
    """A relationship counts only if retrieval proposed the pair and the verdict recognised it."""
    pred = {p.pair_id: outcome(verdicts.get(p.pair_id)) if p.pair_id in found else ("unresolved",) * 2 for p in pairs}
    return {"equivalence_recall": dimension_metrics(pairs, pred, 0, "equivalent")["recall"],
            "leakage_recall": dimension_metrics(pairs, pred, 1, "leakage_relevant")["recall"]}


def subgroups(pairs: Sequence[ChallengePair], verdicts: Mapping[str, Optional[RelationshipVerdict]], found: set[str]) -> dict:
    """Descriptive tables; controlled and natural pairs are never pooled into one claim."""
    groups = {"origin": lambda p: p.origin, "protected_crossing": lambda p: str(p.protected_crossing),
              "sources": lambda p: " / ".join(sorted((p.source_a, p.source_b))), "category": lambda p: p.category,
              "construction": lambda p: p.construction}
    out: dict[str, dict] = {}
    for name, key in groups.items():
        rows: dict[str, list] = {}
        for p in pairs:
            rows.setdefault(key(p), []).append(p)
        out[name] = {k: {"pairs": len(v), "families": len({p.family for p in v}), "proposed": sum(p.pair_id in found for p in v),
                         "resolved": sum(outcome(verdicts.get(p.pair_id))[0] != "unresolved" for p in v),
                         "correct_in_both_dimensions": sum(outcome(verdicts.get(p.pair_id)) == p.gold for p in v)}
                     for k, v in sorted(rows.items())}
    return out


def target_table(retrieval: Mapping, verification: Mapping, targets: Mapping[str, Any]) -> dict:
    rows = {"exact_identity_retrieval": retrieval["exact_identity_recall"],
            "equivalence_retrieval_recall": retrieval["equivalence_recall"],
            "leakage_retrieval_recall": retrieval["distinct_leakage_recall"],
            "protected_equivalence_retrieval": retrieval["protected_equivalence_recall"],
            "verifier_equivalence_precision": verification["equivalence"]["precision"],
            "verifier_equivalence_recall": verification["equivalence"]["recall"],
            "verifier_leakage_precision": verification["leakage"]["precision"],
            "verifier_leakage_recall": verification["leakage"]["recall"]}
    return {k: against_target(v, targets[k]) for k, v in rows.items()}


# -- frozen acceptance ------------------------------------------------------------------------------------------------------


def acceptance_identity(*, challenge: ChallengeSet, config_sha256: str, dedup_config_sha256: str, verifier: Mapping,
                        escalation: Optional[Mapping], embedder: Mapping) -> dict:
    out = {"evaluation": EVALUATION_VERSION, "challenge_sha256": challenge.digest, "config_sha256": config_sha256,
           "dedup_config_sha256": dedup_config_sha256, "verifier": dict(verifier), "escalation_verifier": None if escalation is None else dict(escalation),
           "embedder": dict(embedder)}
    return {**out, "identity_sha256": content_digest(out)}


def check_acceptance(previous: Optional[Mapping], identity: Mapping) -> None:
    """The acceptance partition answers one frozen question. Another configuration, verifier or challenge set after a look
    at it is refused; the same identity may be recomputed."""
    if previous is None:
        return
    if content_digest({k: v for k, v in previous.items() if k != "identity_sha256"}) != previous.get("identity_sha256"):
        raise SafetyGateError("the record of the frozen acceptance identity is damaged")
    if previous["identity_sha256"] != identity["identity_sha256"]:
        changed = sorted(k for k in identity if k != "identity_sha256" and previous.get(k) != identity[k])
        raise SafetyGateError(f"the acceptance partition was already used under another identity (changed: {changed}); "
                              "a new acceptance set of new families is needed")


assert set(_GOLD) == set(CATEGORIES) and {g[0] for g in _GOLD.values()} <= set(EQUIVALENCE) \
    and {g[1] for g in _GOLD.values()} <= set(LEAKAGE)
