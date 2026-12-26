"""Bounded deduplication profile over a small synthetic population (GD-I1; D-185, D-186, D-326).

``ProfileRun`` measures the whole chain with the existing components: prepared inputs, Version 0 eligibility, sampling
design, embeddings, directional retrieval over nested indexes and the complete miniature population, consolidated
verification obligations, verdicts with optional escalation, canonical questions and leakage groups, and a report.

It is an engineering operation on fixtures. Inputs of any other origin go to the gate of ``bounded_dedup_validation``,
which refuses; a draft configuration can only be planned. Completing a profile authorizes, qualifies and releases nothing.

Restart: every stage has a key that binds its parameters and, through the keys before it, everything it was computed
from. A finished stage is reused only if its key and the checksum of each artifact match; otherwise it and all later
stages are computed again. Verdicts are committed batch by batch, so an interrupted verification asks nothing twice.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Literal, Mapping, Optional, Sequence

from pydantic import Field, model_validator

from ..config.loader import parse_config
from ..config.schema import StrictModel
from ..contracts.io import read_jsonl
from ..contracts.pool import RetrievalEvidence, SourceMembership, VerificationEvidence
from ..contracts.problem import ProblemRecord
from ..data.store import atomic_write_json, sha256_file
from ..errors import ConfigError, SafetyGateError, SchemaError
from ..storage.ids import content_digest
from . import sampling
from .projection import Meter, Scenario, pairs_from_degree, project, quantity, remaining_time, throughput
from .references import comparator_identity, describes_itself
from .question_eligibility import (ELIGIBILITY_VERSION, ELIGIBLE, FORMATS, INSTRUCTION_REASONS, Assessment, assess_record,
                                   eligibility_report, suitable_wording)
from .relationships import (RelationshipVerdict, VerificationCache, sanitize, verifier_fingerprint)
from .statistics import stratified_estimate, trials_for_all_success

if TYPE_CHECKING:  # pragma: no cover
    from ..config.registry import Registry
    from .challenge import ChallengeSet

PROFILE_VERSION = "gd-profile-v1"
GROUPING_VERSION = "gd-grouping-v2"                     # 2: every contributing channel states what it left out, and the comparator is identified
STAGES = ("inputs", "population", "design", "embeddings", "retrieval", "candidates", "verification", "grouping", "report")
TARGET_KEYS = ("exact_identity_retrieval", "equivalence_retrieval_recall", "leakage_retrieval_recall",
               "protected_equivalence_retrieval", "verifier_equivalence_precision", "verifier_equivalence_recall",
               "verifier_leakage_precision", "verifier_leakage_recall")
ZERO_TARGETS = ("silent_candidate_truncation", "silent_acceptance_of_unresolved_pairs")
NOTHING_ESTABLISHED = ("synthetic fixture evidence: no characterization of a real dataset, no qualified retrieval or "
                       "verifier, no scientific deduplication and no release follows from it")


# GD-I1.1, D5: nothing here is implemented as an exemption
OVERLENGTH_PROTECTED = {
    "rule": "an unresolved protected question that is too long for the semantic search blocks every discovery question",
    "exception": "none is approved",
    "a_future_exception_needs": ["every affected protected record identified", "its original content preserved",
                                 "their number, sources and lengths measured",
                                 "an alternative over the full context, or a retrieval procedure that was validated independently"],
    "until_then": "an unresolved gap blocks a scientific release; nothing is cut, left out silently or exempted"}
# GD-I1.1, D6
QUALIFICATION = {
    "now": "exact one-sided 95 % bounds for single metrics where independent families support them; design-based estimates for weighted samples; "
           "controlled and natural evidence apart. Individual bounds are no simultaneous statement",
    "before_a_formal_qualification": ["the jointly required metrics are fixed before the data are seen",
                                      "a procedure for a simultaneous statement is fixed as well"],
    "qualified": False}


# -- configuration ------------------------------------------------------------------------------------------------------


class InventoryPlan(StrictModel):
    version: Literal[0]
    core: list[str]
    conditional: list[str] = []
    expansion_candidates: list[str] = []
    deferred: list[str] = []
    outside_version_0: list[str] = []
    separate_investigation: list[str] = []
    outside_discovery_admission: list[str] = []
    historical_rows: dict[str, int] = {}
    historical_protected_rows: Optional[int] = None
    admission_requirements: list[str] = []

    @property
    def profiled(self) -> list[str]:
        return [*self.core, *self.conditional]

    @model_validator(mode="after")
    def _disjoint(self) -> "InventoryPlan":
        names = [d for f in ("core", "conditional", "expansion_candidates", "deferred", "outside_version_0",
                             "separate_investigation", "outside_discovery_admission") for d in getattr(self, f)]
        twice = sorted(n for n, c in Counter(names).items() if c > 1)
        if twice or not self.core:
            raise ValueError(f"a source has exactly one place in the inventory and the core is not empty: {twice}")
        return self


class RowRule(StrictModel):
    basis: Literal["unresolved", "row_field", "source_statement"]
    field: Optional[str] = None
    accepted: list[str] = []
    rejected: list[str] = []
    note: str = ""

    @model_validator(mode="after")
    def _complete(self) -> "RowRule":
        if (self.basis == "row_field") != bool(self.field and self.accepted):
            raise ValueError("a row_field rule names its field and the accepted values; no other rule does")
        if self.basis != "row_field" and not self.note:
            raise ValueError(f"a rule with basis {self.basis!r} states why in its note")
        return self


class ValidityRule(StrictModel):
    field: str
    accepted: list[str] = Field(min_length=1)


class SourceRules(StrictModel):
    origin: RowRule
    reference: RowRule
    validity: Optional[ValidityRule] = None


class PromptPolicy(StrictModel):
    """The approved budget of a discovery prompt (GD-I1.1, D3). The identity of the tokenizer, its files and its special tokens stay in the
    registered model, the template in the generation configuration; only their names stand here."""

    model: str
    prompt_template: str
    measured: Literal["complete_rendered_generation_input"]
    truncation_or_rewriting: Literal["never"]
    overlength: Literal["excluded_from_generation_and_kept_in_deduplication"]


class EligibilityPlan(StrictModel):
    prompt_policy: Optional[PromptPolicy] = None
    max_prompt_tokens: Optional[int] = Field(None, ge=1)
    tokenizer_id: Optional[str] = None
    supported_formats: list[Literal[FORMATS]]        # type: ignore[valid-type]
    validated_formats: list[Literal[FORMATS]] = []   # type: ignore[valid-type]
    sources: dict[str, SourceRules]


class SamplingPlan(StrictModel):
    seed: int
    characterization_per_source: int = Field(ge=1)
    strata: dict[str, list[str]]
    difficulty_band_width: dict[str, float] = {}
    nested_index_sizes: list[int] = Field(min_length=1)
    queries_per_source: int = Field(ge=1)


class RetrievalPlan(StrictModel):
    top_k: list[int] = Field(min_length=1)
    similarity_thresholds: list[float] = Field(min_length=1)
    complete_population_limit: int = Field(ge=1)

    @model_validator(mode="after")
    def _ordered(self) -> "RetrievalPlan":
        for v in (self.top_k, self.similarity_thresholds):
            if list(v) != sorted(set(v)):
                raise ValueError("grid values must be strictly increasing")
        if self.top_k[0] < 1 or not -1 <= self.similarity_thresholds[0] <= self.similarity_thresholds[-1] <= 1:
            raise ValueError("grid values out of range")
        return self


class ChallengePlan(StrictModel):
    composition: dict[Literal["equivalent", "leakage_relevant", "hard_negative", "ordinary_independent", "ambiguous"], int]
    development_pairs: int
    acceptance_pairs: int

    @model_validator(mode="after")
    def _sums(self) -> "ChallengePlan":
        if sum(self.composition.values()) != self.development_pairs + self.acceptance_pairs:
            raise ValueError("the categories and the partitions of the challenge plan have different totals")
        return self


class RepresentativePlan(StrictModel):
    policy_id: Literal["approved-natural-wording-v1"]
    seed: int


class ProfileConfig(StrictModel):
    schema_version: Literal[1]
    config_status: Literal["draft", "test"]
    methodology: Literal["global-dedup-profiling-v0"]
    inventory: InventoryPlan
    eligibility: EligibilityPlan
    sampling: SamplingPlan
    retrieval: RetrievalPlan
    challenge: ChallengePlan
    targets: dict[str, float]
    representative_policy: RepresentativePlan
    audit_pairs: int = Field(ge=0)
    min_free_disk_bytes: int = Field(ge=0)
    scenarios: list[Scenario] = []

    @model_validator(mode="after")
    def _consistent(self) -> "ProfileConfig":
        want = set(self.inventory.profiled)
        for name, keys in (("eligibility.sources", set(self.eligibility.sources)), ("sampling.strata", set(self.sampling.strata))):
            if keys != want:
                raise ValueError(f"{name} must cover exactly the profiled sources {sorted(want)}")
        for keys in self.sampling.strata.values():
            sampling.check_strata(keys)
        need_band = {s for s, k in self.sampling.strata.items() if "difficulty_band" in k}
        if need_band - set(self.sampling.difficulty_band_width) or any(w <= 0 for w in self.sampling.difficulty_band_width.values()):
            raise ValueError("a difficulty_band stratum needs a positive band width for its source")
        if set(self.targets) != {*TARGET_KEYS, *ZERO_TARGETS} or any(self.targets[k] != 0 for k in ZERO_TARGETS):
            raise ValueError("targets must name every metric once, and nothing silent is ever tolerated")
        if self.config_status != "test":
            stated = [s for s, r in self.eligibility.sources.items()
                      if "source_statement" in (r.origin.basis, r.reference.basis)]
            if stated or self.eligibility.tokenizer_id or self.eligibility.validated_formats:
                raise ValueError("a source statement, a tokenizer or a validated answer format needs an approval that the "
                                 f"draft does not have {stated}")
        return self


def load_profile_config(path: Path) -> tuple[ProfileConfig, str]:
    return parse_config(path, ProfileConfig), sha256_file(Path(path))


def check_inventory(cfg: ProfileConfig, registry: "Registry", pool) -> list[str]:
    """The plan against the registry and the master-pool inventory. It selects candidates and never changes admission."""
    problems = []
    listed = {s.dataset_id: s.admission for s in pool.sources}
    for d in cfg.inventory.profiled:
        if d not in registry.datasets:
            problems.append(f"{d}: not in the dataset registry")
        elif registry.datasets[d].protected:
            problems.append(f"{d}: protected evaluation data can never be a discovery source")
        elif d not in listed:
            problems.append(f"{d}: not in the master-pool inventory")
        elif listed[d] == "excluded":
            problems.append(f"{d}: excluded by the master-pool inventory")
    for f in ("expansion_candidates", "deferred", "outside_version_0", "separate_investigation"):
        problems += [f"{d} ({f}): protected" for d in getattr(cfg.inventory, f)
                     if d in registry.datasets and registry.datasets[d].protected]
    return problems


def prompt_budget(cfg: ProfileConfig, registry: "Registry") -> tuple[dict, list[str]]:
    """The approved prompt budget with the pinned identities it names, and what is wrong with it. Opens no tokenizer."""
    from ..generation.prompts import load_generation_config

    p, e = cfg.eligibility.prompt_policy, cfg.eligibility
    if p is None:
        return {"budget_tokens": e.max_prompt_tokens, "compliance": "unverified"}, []
    if p.model not in registry.models:
        return {}, [f"the prompt policy names the unknown model {p.model!r}"]
    m, (g, _) = registry.model(p.model), load_generation_config(registry.config_dir / "generation" / "default.yaml")
    problems = [x for x, bad in (
        ("the prompt policy has no budget", e.max_prompt_tokens is None),
        ("the tokenizer of the prompt policy is not pinned", not m.tokenizer_revision or not m.tokenizer_files_sha256),
        ("the prompt template is not that of the model", g.model_templates.get(p.model) != p.prompt_template)) if bad]
    return {"budget_tokens": e.max_prompt_tokens, **p.model_dump(mode="json"), "tokenizer": {
        "repository": m.hf_repo, "revision": m.tokenizer_revision, "files_sha256": dict(m.tokenizer_files_sha256 or {})},
        "special_tokens": m.special_tokens,
        "chat_template": m.chat_template and m.chat_template.model_dump(mode="json"),
        "compliance": "unverified: the real tokenizer is not present and measured nothing"}, problems


def source_status(cfg: ProfileConfig) -> dict:
    """What is open for each source (GD-I1.1, D1). Origin, reliability of the reference and protected overlap are three questions, and no answer
    about a dataset answers one of them for a question."""
    out = {}
    for s, r in cfg.eligibility.sources.items():
        undecided = [n for n, x in (("origin", r.origin), ("reference_reliability", r.reference)) if x.basis == "unresolved"]
        out[s] = {"profiling_and_contamination_analysis": "included", "origin": r.origin.basis, "reference_reliability": r.reference.basis,
                  "protected_overlap": "decided for each question by the deduplication", "unresolved": undecided,
                  "generation_and_pilot": f"pending: {' and '.join(undecided)} unresolved" if undecided else "decided for each record"}
    return out


def plan(cfg: ProfileConfig, registry: "Registry", pool) -> dict:
    """The planned empirical profile in numbers. Reads no dataset."""
    budget, wrong = prompt_budget(cfg, registry)
    problems = check_inventory(cfg, registry, pool) + wrong
    admission = {s.dataset_id: s.admission for s in pool.sources}
    n = len(cfg.inventory.profiled)
    rows = cfg.inventory.historical_rows
    return {
        "methodology": cfg.methodology, "config_status": cfg.config_status, "problems": problems,
        "inventory": {**cfg.inventory.model_dump(mode="json"), "historical_rows_total": sum(rows.values()),
                      "historical_rows_note": "recorded earlier; not current, unique or eligible counts",
                      "admission_states": {d: admission.get(d) for d in cfg.inventory.profiled},
                      "admission": "candidates only: nothing is admitted until " + ", ".join(cfg.inventory.admission_requirements)
                                   + " are verified for the source",
                      "protected": list(registry.protected_evaluation_datasets)},
        "sampling": {"characterization_records": n * cfg.sampling.characterization_per_source,
                     "queries_per_index": n * cfg.sampling.queries_per_source,
                     "nested_index_sizes": cfg.sampling.nested_index_sizes, "protected_index": "complete, unknown size",
                     "aggregation": "each source by itself, and across sources only weighted by their population; query samples of equal "
                                    "size are no representative sample of the pooled population"},
        "sources": source_status(cfg), "prompt": budget, "overlength_protected": OVERLENGTH_PROTECTED,
        "formal_qualification": QUALIFICATION,
        "retrieval": {"combinations": len(cfg.retrieval.top_k) * len(cfg.retrieval.similarity_thresholds),
                      "at_most_directed_neighbors_per_index": n * cfg.sampling.queries_per_source * cfg.retrieval.top_k[-1]},
        "challenge": cfg.challenge.model_dump(mode="json"),
        "targets": {k: {"target": v, "families_needed_if_all_succeed": trials_for_all_success(v) if 0 < v < 1 else None}
                    for k, v in cfg.targets.items()},
        "projections": [project(s) for s in cfg.scenarios] or "unknown: no scenario states a density, throughput or price",
        "execution": {"allowed_here": "synthetic fixtures with a test configuration",
                      "real_records": "refused (bounded_dedup_validation is not authorized)"},
        "note": "a plan is not evidence, and planned counts are not measurements"}


# -- backends -------------------------------------------------------------------------------------------------------------


@dataclass
class ProfileBackends:
    embedder: Any
    verifier: Any
    escalation: Any = None
    tokenizer: Any = None
    comparator: Any = None

    def check(self) -> None:
        for name in ("embedder", "verifier", "escalation"):
            b = getattr(self, name)
            if b is not None and getattr(b, "test_only", False) is not True:
                raise SafetyGateError(f"the {name} is not a test-only fixture: real models and judges are not authorized")
        if self.embedder is None or self.verifier is None:
            raise ConfigError("a profile needs an embedder and a relationship verifier")
        if self.tokenizer is not None and not self.tokenizer.synthetic:
            raise SafetyGateError("only a synthetic tokenizer can be used: no real tokenizer is approved")


def _identified(component: Any, method: str) -> bool:
    """By its class. A method that somebody put on the one object, as a counter of calls does, passes: nothing that a file describes does that."""
    inner = getattr(component, "inner", None)
    return describes_itself(component, method, on_object=False) and (inner is None or _identified(inner, method))


def component_identity(component: Any, method: str) -> dict:
    """Its own description. A component whose description is not about its own ``method`` gets one that nothing stored has (GD-I1.1)."""
    return {**component.spec(), **({} if _identified(component, method) else {"unidentified": uuid.uuid4().hex})}


def verifier_identity(verifier: Any) -> dict:
    """With the input limit that is applied to it here if the description does not have it."""
    limit = getattr(verifier, "max_chars", None)
    return {**component_identity(verifier, "verify"), **({} if limit is None else {"max_chars": limit})}


# -- verification shared by profile and challenge ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairTask:
    key: str
    text_a: str
    text_b: str
    blocked: Optional[str] = None                    # a reason why no text-based verifier may decide this pair

    @property
    def shas(self) -> tuple[str, str]:
        return tuple(hashlib.sha256(t.encode("utf-8")).hexdigest() for t in (self.text_a, self.text_b))  # type: ignore


class CheckedCache:
    """The cross-run verdict cache plus a checksum per stored verdict. A damaged database or row is asked again."""

    def __init__(self, path: Path):
        self.path, self.rebuilt, self.damaged = Path(path), False, 0
        try:
            self._open()
            if self.cache.conn.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise sqlite3.DatabaseError("quick_check")
        except sqlite3.DatabaseError:
            self.cache.close() if getattr(self, "cache", None) else None
            self.path.replace(self.path.with_suffix(".damaged"))
            self.rebuilt = True
            self._open()

    def _open(self) -> None:
        self.cache = None                                                    # type: ignore[assignment]
        conn_probe = sqlite3.connect(str(self.path))
        try:
            conn_probe.execute("CREATE TABLE IF NOT EXISTS verdict_sums (fp TEXT, a TEXT, b TEXT, sum TEXT, PRIMARY KEY (fp, a, b))")
            conn_probe.commit()
        finally:
            conn_probe.close()
        self.cache = VerificationCache(self.path)

    @staticmethod
    def _sum(fp: str, a: str, b: str, v: RelationshipVerdict) -> str:
        return content_digest({"fp": fp, "a": a, "b": b, "verdict": v.to_dict()})

    def get(self, fp: str, a: str, b: str) -> Optional[RelationshipVerdict]:
        a, b = sorted((a, b))
        try:
            v = self.cache.get(fp, a, b)
        except (ValueError, KeyError, TypeError):
            v = None
            self.damaged += 1
        if v is None:
            return None
        row = self.cache.conn.execute("SELECT sum FROM verdict_sums WHERE fp = ? AND a = ? AND b = ?", (fp, a, b)).fetchone()
        if row is None or row[0] != self._sum(fp, a, b, v):
            self.damaged += 1
            return None
        return v

    def put(self, fp: str, a: str, b: str, v: RelationshipVerdict) -> None:
        a, b = sorted((a, b))
        self.cache.put(fp, a, b, v)
        self.cache.conn.execute("INSERT OR REPLACE INTO verdict_sums VALUES (?, ?, ?, ?)", (fp, a, b, self._sum(fp, a, b, v)))

    def commit(self) -> None:
        self.cache.commit()

    def close(self) -> None:
        self.cache.close()


def _contradict(a: RelationshipVerdict, b: RelationshipVerdict) -> bool:
    """Two verdicts state opposite definite values in one dimension."""
    return {a.equivalence, b.equivalence} == {"equivalent", "not_equivalent"} or \
        {a.leakage_relevance, b.leakage_relevance} == {"leakage_relevant", "not_leakage_relevant"}


def resolve_pairs(tasks: Sequence[PairTask], backends: ProfileBackends, cache: CheckedCache, *, batch_size: int = 256,
                  progress: Callable[[dict], None] = lambda s: None) -> tuple[dict[str, dict], dict]:
    """One final verdict per task. The first verifier is asked, then the escalation verifier for what stays open. A pair
    that nobody decides keeps its unresolved verdict and says why; no input is cut to fit a verifier."""
    rows: dict[str, dict] = {}
    work: dict[str, Any] = {"asked": {}, "from_cache": {}}
    order = sorted(tasks, key=lambda t: t.key)
    if len({t.key for t in order}) != len(order):
        raise SchemaError("a pair is scheduled for verification twice")
    for t in order:
        rows[t.key] = {"key": t.key, "verdict": None, "decided_by": None, "attempts": [], "reason": t.blocked}
    for role, verifier in (("primary", backends.verifier), ("escalation", backends.escalation)):
        if verifier is None:
            continue
        # the limit is applied before the cache is asked, so it is no part of what the cache answers for
        fp, limit = verifier_fingerprint(component_identity(verifier, "verify")), getattr(verifier, "max_chars", None)
        todo = [t for t in order if t.blocked is None and rows[t.key]["decided_by"] is None]
        asked = hits = 0
        for s in range(0, len(todo), batch_size):
            batch, ask = todo[s:s + batch_size], []
            got: dict[str, RelationshipVerdict] = {}
            for t in batch:
                if limit is not None and max(len(t.text_a), len(t.text_b)) > limit:
                    rows[t.key]["attempts"].append({"role": role, "state": "input_too_long", "limit_chars": limit})
                    continue
                hit = cache.get(fp, *t.shas)
                if hit is None:
                    ask.append(t)
                else:
                    got[t.key] = hit
                    hits += 1
            # two records with the same texts are one question to the verifier
            unique: dict[tuple[str, ...], PairTask] = {}
            for t in ask:
                unique.setdefault(tuple(sorted(t.shas)), t)
            if unique:
                answers = verifier.verify([(t.text_a, t.text_b) for t in unique.values()])
                if len(answers) != len(unique):
                    raise SafetyGateError(f"the verifier returned {len(answers)} verdicts for {len(unique)} pairs")
                by_text = {}
                for k, v in zip(unique, answers):
                    v = sanitize(v)
                    by_text[k] = v
                    cache.put(fp, *k, v)
                asked += len(unique)
                hits += len(ask) - len(unique)
                got.update({t.key: by_text[tuple(sorted(t.shas))] for t in ask})
            cache.commit()
            for t in batch:
                v = got.get(t.key)
                if v is None:
                    continue
                row = rows[t.key]
                earlier = [RelationshipVerdict.from_dict(x["verdict"]) for x in row["attempts"] if "verdict" in x]
                row["attempts"].append({"role": role, "state": v.state, "fingerprint": fp, "verdict": v.to_dict()})
                conflict = v.state == "verified" and any(_contradict(e, v) for e in earlier)
                if conflict:                                       # neither verifier outranks the other: nobody decided
                    row["verdict"] = RelationshipVerdict("uncertain", "uncertain", (), "the verifiers contradict each other").to_dict()
                    row["reason"] = "verifier_disagreement: both verdicts are kept"
                    continue
                row["verdict"], row["reason"] = v.to_dict(), None
                if v.state == "verified":
                    row["decided_by"] = role
            progress({"role": role, "done": min(s + batch_size, len(todo)), "total": len(todo)})
        work["asked"][role], work["from_cache"][role] = asked, hits
    for row in rows.values():
        if row["decided_by"] is None and row["reason"] is None:
            last = row["attempts"][-1]["state"] if row["attempts"] else "not_asked"
            row["reason"] = f"unresolved after {len(row['attempts'])} attempt(s): {last}"
    return rows, work


# -- run --------------------------------------------------------------------------------------------------------------------


def _jsonl(path: Path, rows: Iterable[Mapping]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _stratum(rec: ProblemRecord, keys: Sequence[str], width: Optional[float]) -> str:
    out = []
    for k in keys:
        if k == "difficulty_band":
            v = "missing" if rec.difficulty is None else f"{int(rec.difficulty // width)}"   # type: ignore[operator]
        elif k == "topic":
            v = rec.topic[0] if rec.topic else "missing"
        elif k in ("config", "split"):
            v = str(getattr(rec, f"source_{k}") or "missing")
        else:
            raw = rec.source_metadata.get(k[5:])
            v = "missing" if raw is None else str(raw)
        out.append(f"{k}={v}")
    return "|".join(out) or "all"


@dataclass
class ProfileRun:
    registry: "Registry"
    data_root: Path
    out: Path
    cfg: ProfileConfig
    cfg_sha: str
    backends: ProfileBackends
    pool_cfg: Any = None
    dedup_cfg: Any = None
    dedup_sha: Optional[str] = None
    log: Callable[[str], None] = lambda m: None
    stop_after: Optional[str] = None
    batch_size: int = 256
    state: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        from .engine import load_dedup_config
        from .inventory import load_pool_config

        self.data_root, self.out = Path(self.data_root), Path(self.out)
        if self.pool_cfg is None:
            self.pool_cfg = load_pool_config(self.registry)
        if self.dedup_cfg is None:
            self.dedup_cfg, self.dedup_sha = load_dedup_config()

    # -- safety ----------------------------------------------------------------------------------------------------------

    def _guard(self) -> list:
        """Only synthetic fixtures pass. Everything else reaches the scientific gate, which refuses it."""
        from .engine import select_inputs, verify_prepared_inputs
        from .readiness import require_dedup_operation

        if self.cfg.config_status != "test":
            raise SafetyGateError("a draft profile configuration can be planned (--plan) and not run")
        problems = check_inventory(self.cfg, self.registry, self.pool_cfg)
        if problems:
            raise ConfigError("the profiled inventory is not usable:\n  - " + "\n  - ".join(problems))
        self.backends.check()
        inputs, _ = select_inputs(self.registry, self.data_root, self.pool_cfg,
                                  only_discovery=self.cfg.inventory.profiled)
        real = sorted(i.dataset_id for i in inputs if i.origin != "fixture" or i.namespace != "test")
        if real:
            require_dedup_operation("bounded_dedup_validation", config_sha256=self.cfg_sha, implementation_version=None,
                                    scope=None)
            raise SafetyGateError(f"only synthetic fixtures can be profiled, not {real}")   # pragma: no cover
        for i in inputs:
            bad = verify_prepared_inputs({"namespace": "test", "inputs": [{
                "dataset": i.dataset_id, "prepared": str(i.prepared_path), "manifest_sha256": i.manifest_sha256,
                "revision": i.revision, "records": i.records}]}, shards=True)
            if bad:
                raise SafetyGateError(f"prepared input {i.dataset_id} failed verification: {bad}")
        return inputs

    # -- control ---------------------------------------------------------------------------------------------------------

    def _parameters(self, inputs: Sequence) -> dict[str, Any]:
        c, d, b = self.cfg, self.dedup_cfg, self.backends
        tok = None if b.tokenizer is None else b.tokenizer.tokenizer_id
        if tok != c.eligibility.tokenizer_id:
            raise ConfigError(f"the configuration names the tokenizer {c.eligibility.tokenizer_id!r}, the backends supply {tok!r}")
        from .minhash import MinHashCfg, backend_spec
        from .task_context import TASK_CONTEXT_VERSION

        def bound(b: Any, *methods: str) -> Any:
            """What identifies a component; one that cannot be identified gets a key that no stored result has."""
            if b is None:
                return None
            found = comparator_identity(b) if methods == ("compare",) else b.spec() if describes_itself(b, *methods) else None
            return found or {"unidentified": uuid.uuid4().hex}

        return {
            "inputs": {"version": PROFILE_VERSION, "registry": self.registry.config_digest,
                       "inputs": sorted([i.dataset_id, i.protected, i.manifest_sha256] for i in inputs)},
            "population": {"rules": c.eligibility.model_dump(mode="json"), "version": ELIGIBILITY_VERSION,
                           "tokenizer": bound(b.tokenizer, "count_rendered"),
                           "context": TASK_CONTEXT_VERSION, "strata": c.sampling.strata,
                           "bands": c.sampling.difficulty_band_width, "normalization": d.normalization.model_dump()},
            "design": {"version": sampling.DESIGN_VERSION, "seed": c.sampling.seed,
                       "sizes": [c.sampling.characterization_per_source, c.sampling.nested_index_sizes,
                                 c.sampling.queries_per_source], "sources": c.inventory.profiled},
            "embeddings": {"embedder": component_identity(b.embedder, "encode"), "max_chars": d.semantic.max_chars},
            "retrieval": c.retrieval.model_dump(mode="json"),
            "candidates": {"minhash": d.minhash.model_dump(mode="json"), "datatrove": backend_spec(MinHashCfg())["version"]},
            "verification": {"verifier": verifier_fingerprint(verifier_identity(b.verifier)),
                             "escalation": b.escalation and verifier_fingerprint(verifier_identity(b.escalation))},
            "grouping": {"version": GROUPING_VERSION, "grouping": d.grouping.model_dump(mode="json"), "diagnostics": d.diagnostics.model_dump(),
                         "representative": c.representative_policy.model_dump(),
                         "comparator": bound(b.comparator, "compare"),
                         # both digests are written into the provenance of the pool
                         "config": self.cfg_sha, "dedup_config": self.dedup_sha},
            "report": {"config": self.cfg_sha, "content": content_digest(c.model_dump(mode="json"))}}

    def _keys(self, inputs: Sequence) -> dict[str, str]:
        params, prev, keys = self._parameters(inputs), "", {}
        for s in STAGES:
            prev = keys[s] = content_digest({"stage": s, "after": prev, "parameters": params[s]})
        return keys

    def _save(self) -> None:
        atomic_write_json(self.out / "state.json", self.state)

    def _stage_problem(self, stage: str, key: str) -> Optional[str]:
        rec = self.state["stages"].get(stage)
        if rec is None:
            return "not computed yet"
        if rec["key"] != key:
            return "its parameters or inputs changed"
        for rel, sha in rec["artifacts"].items():
            p = self.out / rel
            if not p.is_file():
                return f"{rel} is missing"
            if sha256_file(p) != sha:
                return f"{rel} does not match its checksum"
        return None

    def run(self, *, resume: bool = False) -> dict:
        from ..authorization.ledger import LedgerRefused, _os_lock

        if self.stop_after is not None and self.stop_after not in STAGES:
            raise ConfigError(f"stop_after must be one of {STAGES}")
        inputs = self._guard()
        self.out.mkdir(parents=True, exist_ok=True)
        try:
            with _os_lock(self.out / ".lock", wait_seconds=0, busy=f"another process is profiling into {self.out}"):
                return self._run(inputs, resume)
        except LedgerRefused as exc:
            raise SafetyGateError(str(exc)) from None

    def _run(self, inputs: list, resume: bool) -> dict:
        keys = self._keys(inputs)
        path = self.out / "state.json"
        if path.is_file():
            if not resume:
                raise ConfigError(f"{self.out} already holds a profile: pass --resume to continue or refresh it")
            try:
                self.state = _read(path)
                assert set(self.state) >= {"stages", "events", "status"} and self.state["schema"] == "gd_profile_state"
            except (ValueError, AssertionError, KeyError, TypeError):
                shutil.move(str(path), str(path.with_suffix(".damaged")))
                self.state = {}
        elif any(p.name != ".lock" for p in self.out.iterdir()):
            raise ConfigError(f"{self.out} is not empty and holds no profile")
        if not self.state:
            self.state = {"schema": "gd_profile_state", "status": "running", "stages": {}, "events": [], "measurements": {}}
        stale, known = False, set(self.state["stages"])
        self._inputs, meter = inputs, Meter()
        for stage in STAGES:
            why = "an earlier stage was computed again" if stale else self._stage_problem(stage, keys[stage])
            if why is None:
                self.log(f"[profile] {stage}: reused")
                continue
            if stage in known:
                self.state["events"].append({"stage": stage, "computed_again_because": why})
                self.log(f"[profile] {stage}: computed again, {why}")
            stale = True
            for later in STAGES[STAGES.index(stage):]:
                self.state["stages"].pop(later, None)
            self.state["status"] = "running"
            self.state.pop("result_sha256", None)
            self._save()
            self._disk()
            with meter.stage(stage) as row:
                files = getattr(self, f"_stage_{stage}")(row)
            self.state["measurements"][stage] = meter.stages[-1]
            self.state["stages"][stage] = {"key": keys[stage], "artifacts": {f: sha256_file(self.out / f) for f in files}}
            self._save()
            if self.stop_after == stage:
                self.log(f"[profile] stopped after {stage}")
                return self.state
        problems = self._final_problems(keys)
        if problems:
            self.state["status"] = "invalid"
            self._save()
            raise SchemaError("the profile is not complete:\n  - " + "\n  - ".join(problems))
        self.state.update(status="complete", result_sha256=content_digest(
            {s: r["artifacts"] for s, r in self.state["stages"].items()}))
        self.state["storage"] = quantity(sum(p.stat().st_size for p in self.out.rglob("*") if p.is_file()), "bytes",
                                         "measured", "size of the output directory")
        self._save()
        return self.state

    def _disk(self) -> None:
        from ..data.budget import DataBudget, check_free_disk

        used = sum(p.stat().st_size for p in self.out.rglob("*") if p.is_file())
        check_free_disk(self.out, max(16 * 2 ** 20, 2 * used), DataBudget(min_free_disk_bytes=self.cfg.min_free_disk_bytes))

    # -- stages ------------------------------------------------------------------------------------------------------------

    def _stage_inputs(self, row: dict) -> list[str]:
        manifests = [_read(i.prepared_path / "manifest.json") for i in self._inputs]
        atomic_write_json(self.out / "inputs.json", {
            "evidence": "synthetic_fixture", "created_at": max(m["created_at"] for m in manifests),
            "inputs": [{"dataset_id": i.dataset_id, "protected": i.protected, "origin": i.origin, "namespace": i.namespace,
                        "revision": i.revision, "records": i.records, "manifest_sha256": i.manifest_sha256}
                       for i in sorted(self._inputs, key=lambda i: i.dataset_id)]})
        return ["inputs.json"]

    def _stage_population(self, row: dict) -> list[str]:
        from ..contracts.checks import check_problem_against_registry
        from .engine import normalize, record_task_context, reference_reliability, source_membership

        rules = {k: v.model_dump(mode="json") for k, v in self.cfg.eligibility.sources.items()}
        e, s = self.cfg.eligibility, self.cfg.sampling
        rows, seen = [], set()
        for inp in self._inputs:
            for shard in _read(inp.prepared_path / "manifest.json")["shards"]:
                for rec in read_jsonl(inp.prepared_path / shard["relpath"], expected=ProblemRecord):
                    check_problem_against_registry(rec, self.registry)
                    if rec.source_dataset != inp.dataset_id or rec.provenance.namespace != "test" or not rec.provenance.synthetic:
                        raise SafetyGateError(f"{rec.problem_id}: not a synthetic record of {inp.dataset_id}")
                    if rec.problem_id in seen:
                        raise SchemaError(f"{rec.problem_id} occurs twice in the prepared inputs")
                    seen.add(rec.problem_id)
                    ctx = record_task_context(rec, self.registry)
                    a = assess_record(rec, ctx, source_rules=rules.get(rec.source_dataset, {}), tokenizer=self.backends.tokenizer,
                                      supported_formats=e.supported_formats, validated_formats=e.validated_formats,
                                      max_prompt_tokens=e.max_prompt_tokens)
                    rows.append({
                        "record_id": rec.problem_id, "dataset_id": rec.source_dataset, "protected": inp.protected,
                        "participates": a.participates, "assessment": a.to_dict(), "task_context": ctx.to_dict(),
                        "stratum": "protected" if inp.protected else _stratum(
                            rec, s.strata[rec.source_dataset], s.difficulty_band_width.get(rec.source_dataset)),
                        "membership": source_membership(rec, self.registry).model_dump(mode="json"),
                        "answer_status": rec.answer_check.status if rec.answer_check else None,
                        "reliability": reference_reliability(rec), "template_group": rec.template_group_id,
                        "normalized_sha256": hashlib.sha256(normalize(rec.question, self.dedup_cfg.normalization).encode()).hexdigest()})
        rows.sort(key=lambda r: r["record_id"])
        _jsonl(self.out / "population.jsonl", rows)
        atomic_write_json(self.out / "eligibility.json", eligibility_report([Assessment.from_dict(r["assessment"]) for r in rows]))
        row["items"] = len(rows)
        return ["population.jsonl", "eligibility.json"]

    def _population(self) -> dict[str, dict]:
        return {r["record_id"]: r for r in _rows(self.out / "population.jsonl")}

    def _design_parameters(self) -> dict:
        s = self.cfg.sampling
        return {"seed": s.seed, "sources": self.cfg.inventory.profiled, "nested_index_sizes": s.nested_index_sizes,
                "characterization_per_source": s.characterization_per_source, "queries_per_source": s.queries_per_source}

    def _stage_design(self, row: dict) -> list[str]:
        design = sampling.build_design(list(self._population().values()), **self._design_parameters())
        atomic_write_json(self.out / "design.json", design)
        _jsonl(self.out / "exposure.jsonl", sampling.exposure_records(design))
        return ["design.json", "exposure.jsonl"]

    def _stage_embeddings(self, row: dict) -> list[str]:
        import numpy as np

        limit = self.dedup_cfg.semantic.max_chars
        pop = [r for r in self._population().values() if r["participates"]]
        fits = [r for r in pop if len(r["membership"]["question_text"]) <= limit]
        long = sorted(r["record_id"] for r in pop if len(r["membership"]["question_text"]) > limit)
        vectors = np.asarray(self.backends.embedder.encode([r["membership"]["question_text"] for r in fits]), dtype=np.float32)
        if vectors.shape[0] != len(fits):
            raise SchemaError(f"the embedder returned {vectors.shape[0]} vectors for {len(fits)} texts")
        tmp = self.out / "embeddings.npy.partial"
        with open(tmp, "wb") as f:
            np.save(f, vectors)
        tmp.replace(self.out / "embeddings.npy")
        atomic_write_json(self.out / "embeddings.json", {
            "embedder": self.backends.embedder.spec(), "record_ids": [r["record_id"] for r in fits], "max_chars": limit,
            "not_embedded_too_long": long,
            "note": "a longer question is not cut and embedded; the semantic channel does not cover it and the report says so"})
        row["items"] = len(fits)
        return ["embeddings.npy", "embeddings.json"]

    def _vectors(self) -> dict:
        import numpy as np

        ids = _read(self.out / "embeddings.json")["record_ids"]
        return dict(zip(ids, np.load(self.out / "embeddings.npy")))

    def _stage_retrieval(self, row: dict) -> list[str]:
        from . import retrieval_profile as rp

        pop, vec, design = self._population(), self._vectors(), _read(self.out / "design.json")
        ks, ts = self.cfg.retrieval.top_k, self.cfg.retrieval.similarity_thresholds
        discovery = [i for i in vec if not pop[i]["protected"]]
        protected = [i for i in vec if pop[i]["protected"]]
        if len(vec) > self.cfg.retrieval.complete_population_limit:
            raise SafetyGateError(f"{len(vec)} records exceed the limit of the exhaustive miniature reference "
                                  f"({self.cfg.retrieval.complete_population_limit})")
        args = {"k_max": ks[-1], "thresholds": ts}
        queries = {s: [r["record_id"] for r in d["rows"] if r["record_id"] in vec] for s, d in design["queries"].items()}
        frames = {s: d["frame_size"] for s, d in design["queries"].items()}
        searches, comparisons = [], 0

        def table(name: str, direction: str, by_source: Mapping[str, Sequence[str]], refs: Sequence[str], *, weighted: bool,
                  not_covered: int = 0):
            nonlocal comparisons
            sources = {}
            for s, qs in by_source.items():
                found = rp.rank(vec, qs, refs, **args)
                comparisons += len(found) * len(set(refs))
                sources[s] = {"queries": len(found), "grid": rp.grid(found, ks, ts), "dense": rp.dense_neighborhoods(found, ts)}
            out = {"index": name, "direction": direction, "references": len(set(refs)), "sources": sources,
                   "members_not_covered_too_long": not_covered}
            if weighted:
                out["source_weighted_neighbors_per_query"] = [
                    {"top_k": c["top_k"], "threshold": c["threshold"], "value": sampling.source_weighted_mean(
                        {s: v["grid"][i]["neighbors_per_query"] for s, v in sources.items()}, frames)}
                    for i, c in enumerate(next(iter(sources.values()))["grid"])]
            searches.append(out)

        for ix in design["indexes"]:
            members = [m for m in ix["members"] if m in vec]
            lost = len(ix["members"]) - len(members)
            table(ix["name"], "discovery_to_discovery", queries, members, weighted=True, not_covered=lost)
            table(ix["name"], "protected_to_discovery", {"protected": protected}, members, weighted=False, not_covered=lost)
        table("protected", "discovery_to_protected", queries, protected, weighted=True,
              not_covered=len(design["protected_index"]["members"]) - len(protected))

        complete = {"discovery_to_discovery": rp.rank(vec, discovery, discovery, **args),
                    "discovery_to_protected": rp.rank(vec, discovery, protected, **args),
                    "protected_to_discovery": rp.rank(vec, protected, discovery, **args),
                    "protected_internal": rp.rank(vec, protected, protected, **args)}
        comparisons += len(vec) ** 2
        atomic_write_json(self.out / "ranks.json", complete)
        atomic_write_json(self.out / "retrieval.json", {
            "search": rp.SEARCH_ID, "grid": {"top_k": ks, "similarity_thresholds": ts, "combinations": len(ks) * len(ts)},
            "sampled": searches,
            "queries_not_covered_too_long": {s: [r["record_id"] for r in d["rows"] if r["record_id"] not in vec]
                                             for s, d in design["queries"].items()},
            "complete_population": {d: {"queries": len(r), "grid": rp.grid(r, ks, ts), "dense": rp.dense_neighborhoods(r, ts)}
                                    for d, r in complete.items()},
            "separate_protected_search": [rp.lost_in_joint_search(complete["discovery_to_discovery"],
                                                                  complete["discovery_to_protected"], ks, t) for t in ts],
            "note": "neighborhoods in a sampled index are not the neighborhoods of the population: a pair is visible only if "
                    "the reference was drawn, so densities are reported per index size and never extrapolated"})
        row["items"] = comparisons
        return ["ranks.json", "retrieval.json"]

    def _identity(self, pop: Mapping[str, dict]) -> dict[str, str]:
        """Record -> representative of its identity class (identical complete task-defining representation, D-177)."""
        first: dict[str, str] = {}
        out = {}
        for i in sorted(pop):
            r = pop[i]
            if r["participates"]:
                out[i] = first.setdefault(r["task_context"]["task_sha256"], i) if r["task_context"]["status"] == "complete" else i
        return out

    def _stage_candidates(self, row: dict) -> list[str]:
        from . import retrieval_profile as rp
        from .engine import normalize
        from .minhash import backend_spec, datatrove_candidates, native_pairs

        pop, ranks = self._population(), _read(self.out / "ranks.json")
        rep = self._identity(pop)
        ids = sorted(rep)
        text = {i: pop[i]["membership"]["question_text"] for i in ids}
        channels: dict[str, dict] = {"identical_text": {}, "exact_normalized": {}, "template_group": {}}
        by_norm: dict[str, list[str]] = {}
        by_template: dict[str, list[str]] = {}
        for i in ids:
            by_norm.setdefault(pop[i]["normalized_sha256"], []).append(i)
            if pop[i]["template_group"]:
                by_template.setdefault(pop[i]["template_group"], []).append(i)
        for members in by_norm.values():
            for x, a in enumerate(members):
                for b in members[x + 1:]:
                    channels["identical_text" if text[a] == text[b] else "exact_normalized"][(a, b)] = 1.0
        for members in by_template.values():
            channels["template_group"].update({(members[0], b): None for b in members[1:]})
        caps: dict[str, dict] = {"minhash_datatrove": {}, "minhash_native": {}}
        work = self.out / "minhash_work"                                      # rebuilt from scratch, never reused
        if work.exists():
            shutil.rmtree(work)
        mc = self.dedup_cfg.minhash
        channels["minhash_datatrove"] = {(ids[x], ids[y]): s for x, y, s in datatrove_candidates(
            (text[i] for i in ids), mc.datatrove, work, n_expected=len(ids), stats=caps["minhash_datatrove"])}
        shutil.rmtree(work)
        channels["minhash_native"] = {(ids[x], ids[y]): s for x, y, s in native_pairs(
            [normalize(text[i], self.dedup_cfg.normalization) for i in ids], mc.native, stats=caps["minhash_native"])}
        k, t = self.cfg.retrieval.top_k[-1], self.cfg.retrieval.similarity_thresholds[0]
        for d in (*rp.DIRECTIONS, "protected_internal"):
            channels[f"semantic_{d}"] = rp.pairs_at(ranks[d], k, t)
        for c in caps.values():
            c["members_of_capped_groups"] = [ids[x] for x in c.get("members_of_capped_groups", ())]
            if "members_without_signature" in c:
                c["members_without_signature"] = [ids[x] for x in c["members_without_signature"]]
        merged, report = rp.merge_channels(channels, rep)
        obligations = []
        for (a, b), evidence in merged.items():
            internal = pop[a]["protected"] and pop[b]["protected"]
            blocked = None
            if text[a] == text[b]:
                blocked = "missing_context: identical text with absent or different task context cannot be decided from the text"
            obligations.append({"a": a, "b": b, "required": not internal, "blocked": blocked, "evidence": evidence,
                                "protected_crossing": pop[a]["protected"] != pop[b]["protected"]})
        _jsonl(self.out / "obligations.jsonl", obligations)
        cut = {d: sorted(r["query"] for r in ranks[d] if r["above"][0] > k) for d in rp.DIRECTIONS}
        omitted = {d: sum(max(0, r["above"][0] - k) for r in ranks[d]) for d in rp.DIRECTIONS}
        # a pair that one direction dropped may have been kept by the other direction
        returned = {d: set(channels[f"semantic_{d}"]) for d in rp.DIRECTIONS}
        n_rep = len(set(rep.values()))
        edges = len(merged)
        atomic_write_json(self.out / "candidates.json", {
            **report, "identity_classes": n_rep, "participating_records": len(rep),
            "records_joined_by_identity": len(rep) - n_rep,
            "setting": {"top_k": k, "threshold": t, "note": "the most inclusive combination of the grid; not a selected setting"},
            "lexical": {"primary": backend_spec(mc), "comparison": {"backend": "native"}, "caps": caps,
                        # a channel whose pairs were merged above gives candidates, whatever it is called; a diagnostic one would stand apart
                        "contributing": sorted(set(caps) & set(channels)), "diagnostic_only": sorted(set(caps) - set(channels)),
                        "groups_searched_in_part": {n: c.get("capped_groups", 0) for n, c in caps.items()}},
            "semantic_capacity": {"queries_over_capacity": cut, "directed_neighbors_omitted": omitted,
                                  "pairs_returned": {d: len(p) for d, p in returned.items()}},
            "semantic_not_covered_too_long": _read(self.out / "embeddings.json")["not_embedded_too_long"],
            "obligations": {"required": sum(o["required"] for o in obligations),
                            "deferred_protected_internal": sum(not o["required"] for o in obligations),
                            "protected_crossing": sum(o["protected_crossing"] for o in obligations),
                            "blocked_by_missing_context": sum(bool(o["blocked"]) for o in obligations)},
            "graph": {"questions": n_rep, "pairs": edges, "average_degree": 2 * edges / n_rep if n_rep else None,
                      "pairs_from_degree": pairs_from_degree(n_rep, 2 * edges / n_rep) if n_rep else None,
                      "note": "average degree of the consolidated undirected graph of this fixture population; it is not "
                              "top-k and predicts no other population"}})
        row["items"] = edges
        return ["obligations.jsonl", "candidates.json"]

    def _stage_verification(self, row: dict) -> list[str]:
        pop = self._population()
        text = {i: r["membership"]["question_text"] for i, r in pop.items()}
        obligations = _rows(self.out / "obligations.jsonl")
        tasks = [PairTask(f"{o['a']}|{o['b']}", text[o["a"]], text[o["b"]], o["blocked"]) for o in obligations if o["required"]]
        import time

        start = time.perf_counter()

        def progress(s: dict) -> None:
            left = remaining_time(range(s["total"] - s["done"]), s["done"], time.perf_counter() - start)
            self.log(f"[profile] {s['role']}: {s['done']}/{s['total']} pairs, remaining {left['value'] or 0:.1f} s ({left['basis']})")

        cache = CheckedCache(self.out / "verdict_cache.sqlite")
        try:
            verdicts, work = resolve_pairs(tasks, self.backends, cache, batch_size=self.batch_size, progress=progress)
        finally:
            cache.close()
        row.update(items=len(tasks), verifier_work=work, cache={"rebuilt": cache.rebuilt, "damaged_entries": cache.damaged})
        _jsonl(self.out / "verdicts.jsonl", [verdicts[k] for k in sorted(verdicts)])
        return ["verdicts.jsonl"]

    def _provenance(self) -> dict:
        from .. import __version__

        created = _read(self.out / "inputs.json")["created_at"]          # of the inputs, so that a repeated run is identical
        stamp = datetime.fromisoformat(created).strftime("%Y%m%dT%H%M%SZ")
        return {"run_id": f"run_{stamp}_{self.cfg_sha[:8]}_{(self.dedup_sha or '0' * 6)[:6]}", "code_commit": None,
                "code_dirty": None, "package_version": __version__, "config_digest": self.registry.config_digest,
                "created_at": created, "namespace": "test", "synthetic": True}

    def _representative(self, pop: Mapping[str, dict]):
        seed = self.cfg.representative_policy.seed

        def choose(members):
            def rank(m):
                a = Assessment.from_dict(pop[m.record_id]["assessment"])
                draw = hashlib.sha256(f"representative|{seed}|{m.record_id}".encode()).hexdigest()
                return a.disposition != ELIGIBLE, suitable_wording(a), draw
            return min(members, key=rank)
        return choose

    def _stage_grouping(self, row: dict) -> list[str]:
        from .master_pool import PairEvidence, PoolPolicy, SourceItem, build_master_pool
        from .task_context import TASK_CONTEXT_VERSION

        pop = self._population()
        items = [SourceItem(SourceMembership.model_validate(r["membership"]), r["answer_status"], r["reliability"])
                 for r in pop.values() if r["participates"]]
        pairs = [PairEvidence(*sorted((i, r)), [RetrievalEvidence(  # type: ignore[misc]
            method="other", score=1.0, config_id=f"identical-complete-task-context:{TASK_CONTEXT_VERSION}")], identity=True)
            for i, r in self._identity(pop).items() if i != r]
        verdicts = {v["key"]: v for v in _rows(self.out / "verdicts.jsonl")}
        specs = {"primary": self.backends.verifier.spec(), "escalation": self.backends.escalation and self.backends.escalation.spec()}
        cid = f"profile:{(self.dedup_sha or '')[:16]}"
        for o in _rows(self.out / "obligations.jsonl"):
            row_v = verdicts.get(f"{o['a']}|{o['b']}")
            v = ver = None
            if row_v is not None and row_v["verdict"] is not None:
                v = RelationshipVerdict.from_dict(row_v["verdict"])
                last = [x for x in row_v["attempts"] if "fingerprint" in x][-1]
                spec = specs[last["role"]]
                ver = VerificationEvidence(method="equivalence_judge", verifier_id=str(spec["model"]),
                                           verifier_revision=spec.get("revision"), backend=spec.get("backend"),
                                           config_sha256=last["fingerprint"], raw_verdict_ref=f"verdicts.jsonl:{row_v['key']}",
                                           notes=v.explanation[:300])
            retrieval = [RetrievalEvidence(method=_method(e["channel"]), score=e["score"], config_id=f"{cid}:{e['channel']}")
                         for e in o["evidence"]]
            pairs.append(PairEvidence(o["a"], o["b"], retrieval, verdict=v, verification=ver, required=o["required"]))
        g, d = self.dedup_cfg.grouping, self.dedup_cfg.diagnostics
        pool = build_master_pool(items, pairs, provenance=self._provenance(), comparator=self.backends.comparator, policy=PoolPolicy(
            grouping_method_id=g.method_id, representative_policy_id=self.cfg.representative_policy.policy_id,
            representative=self._representative(pop), large_equivalence_cluster=d.large_equivalence_cluster,
            large_leakage_group=d.large_leakage_group, many_sources=d.many_sources, high_degree_record=d.high_degree_record))
        cand = _read(self.out / "candidates.json")
        gaps: dict[str, set[str]] = {}
        found = search_gaps(cand, pop)
        for g in found:
            for i in g["records"]:
                gaps.setdefault(i, set()).add(g["reason"])
        questions = question_table(pool, pop, gaps)
        _jsonl(self.out / "questions.jsonl", questions)
        _jsonl(self.out / "groups.jsonl", [x.model_dump(mode="json") for x in pool.groups])
        _jsonl(self.out / "relationships.jsonl", [x.model_dump(mode="json") for x in pool.relationships])
        atomic_write_json(self.out / "pool.json", {"diagnostics": pool.diagnostics, "bridges": bridge_diagnostics(pool),
                                                   "questions": question_summary(questions),
                                                   "incomplete_search": gap_summary(found, questions),
                                                   "reference_comparator": self._comparator()})
        row["items"] = len(questions)
        return ["questions.jsonl", "groups.jsonl", "relationships.jsonl", "pool.json"]

    def _comparator(self) -> dict:
        """Who compared the references of this grouping, for its evidence."""
        c = self.backends.comparator
        return {"method_id": getattr(c, "method_id", None), "identity": None if c is None else comparator_identity(c) or
                "unidentified: a grouping by this comparator is never used again"}

    # -- report ------------------------------------------------------------------------------------------------------------

    def _stage_report(self, row: dict) -> list[str]:
        pop, design = self._population(), _read(self.out / "design.json")
        verdicts, obligations = _rows(self.out / "verdicts.jsonl"), _rows(self.out / "obligations.jsonl")
        estimates = {}
        for s, sample in design["characterization"].items():
            ok = {i for i, r in pop.items() if r["assessment"]["disposition"] == ELIGIBLE}
            est = stratified_estimate([{"population": h["population"], "sampled": h["sampled"], "successes": sum(
                r["record_id"] in ok for r in sample["rows"] if r["stratum"] == h["stratum"])} for h in sample["strata"]])
            frame = [i for i, r in pop.items() if r["dataset_id"] == s]
            estimates[s] = {"eligible_fraction_estimated_from_sample": est,
                            "eligible_fraction_counted_in_fixture_population": sum(i in ok for i in frame) / len(frame) if frame else None}
        states = Counter("decided_by_" + v["decided_by"] if v["decided_by"] else (v["reason"] or "").split(":")[0] for v in verdicts)
        audit = audit_sample(obligations, verdicts, self.cfg.audit_pairs, self.cfg.sampling.seed)
        _jsonl(self.out / "audit_sample.jsonl", audit["rows"])
        report = {
            "profile_version": PROFILE_VERSION, "methodology": self.cfg.methodology, "evidence": "synthetic_fixture",
            "statement": NOTHING_ESTABLISHED,
            "inputs": _read(self.out / "inputs.json"), "eligibility": _read(self.out / "eligibility.json"),
            "sampling": {"design_sha256": design["design_sha256"], "characterization": {
                s: {k: d[k] for k in ("requested", "achieved", "frame_size", "shortfall", "state")}
                for s, d in design["characterization"].items()},
                "indexes": [{k: i[k] for k in ("name", "requested", "achieved", "frame_size", "shortfall", "state", "by_source")}
                            for i in design["indexes"]],
                "queries": {s: {k: d[k] for k in ("requested", "achieved", "frame_size", "shortfall", "state")}
                            for s, d in design["queries"].items()}, "estimates": estimates,
                "population_weighted_eligible_fraction": sampling.source_weighted_mean(
                    {s: e["eligible_fraction_estimated_from_sample"]["estimate"] for s, e in estimates.items()},
                    {s: sum(r["dataset_id"] == s for r in pop.values()) for s in estimates})},
            "sources": source_status(self.cfg),
            "overlength_protected": {**OVERLENGTH_PROTECTED, "affected": [
                {"record_id": i, "dataset_id": pop[i]["dataset_id"], "characters": len(pop[i]["membership"]["question_text"])}
                for i in _read(self.out / "candidates.json")["semantic_not_covered_too_long"] if pop[i]["protected"]]},
            "retrieval": _read(self.out / "retrieval.json"), "candidates": _read(self.out / "candidates.json"),
            "verification": {"pairs": len(verdicts), "outcomes": dict(sorted(states.items())),
                             "sent_to_escalation": sum(any(a["role"] == "escalation" for a in v["attempts"]) for v in verdicts),
                             "verdicts": dict(sorted(Counter(
                                 f"{v['verdict']['equivalence']} / {v['verdict']['leakage_relevance']}" if v["verdict"] else "none"
                                 for v in verdicts).items()))},
            "pool": _read(self.out / "pool.json"),
            "safety_targets": self._zero_targets(obligations, verdicts),
            "audit": {k: v for k, v in audit.items() if k != "rows"},
            "projections": [project(s) for s in self.cfg.scenarios],
            "separate_questions": {"authorization": "none exists for real records; synthetic fixtures need none",
                                   "execution": "this profile ran on synthetic fixtures", "outcome": "measurements of the fixture",
                                   "scientific_readiness": False, "release": None}}
        atomic_write_json(self.out / "report.json", report)
        return ["report.json", "audit_sample.jsonl"]

    def _zero_targets(self, obligations: Sequence[Mapping], verdicts: Sequence[Mapping]) -> dict:
        """Counted again from the stored lists, not taken from the numbers that the stages reported about themselves. An omission is silent if
        it was not reported, or if a question that it concerns looks usable in spite of it."""
        ranks, cand = _read(self.out / "ranks.json"), _read(self.out / "candidates.json")
        k, t = cand["setting"]["top_k"], cand["setting"]["threshold"]
        cap = cand["semantic_capacity"]
        unreported = 0
        for d, said in cap["directed_neighbors_omitted"].items():
            kept = sum(sum(s >= t for _, s in r["neighbors"][:k]) for r in ranks[d])
            unreported += abs(sum(r["above"][0] for r in ranks[d]) - kept - said)
        usable = {m for q in _rows(self.out / "questions.jsonl") if q["usable_in_version_0"] for m in q["members"]}
        for r in (r for d in cap["queries_over_capacity"] for r in ranks[d]):
            unreported += r["above"][0] > k and r["query"] in usable
        for c in cand["lexical"]["caps"].values():
            unreported += len(usable & {*c["members_of_capped_groups"], *c.get("members_without_signature", ())}) + bool(c.get("capped_groups") and not c["members_of_capped_groups"])
        open_records = {x for v in verdicts if v["decided_by"] is None for x in v["key"].split("|")}
        status = {m: q["pool_status"] for q in _rows(self.out / "questions.jsonl") for m in q["members"]}
        accepted = sorted(r for r in open_records if status[r] != "pending_review")
        known = {v["key"] for v in verdicts}
        missing = sum(o["required"] and f"{o['a']}|{o['b']}" not in known for o in obligations)
        return {"silent_candidate_truncation": unreported, "silent_acceptance_of_unresolved_pairs": len(accepted) + missing}

    def _final_problems(self, keys: Mapping[str, str]) -> list[str]:
        out = [f"{s}: {p}" for s in STAGES if (p := self._stage_problem(s, keys[s]))]
        if out:
            return out
        pop = self._population()
        out += sampling.design_problems(_read(self.out / "design.json"), list(pop.values()), **self._design_parameters())
        e = _read(self.out / "eligibility.json")["sources"]
        for s, v in e.items():
            if sum(v["dispositions"].values()) != v["records"] or sum(v["reason_combinations"].values()) != v["records"]:
                out.append(f"{s}: the eligibility counts do not add up")
        if sum(v["records"] for v in e.values()) != len(pop):
            out.append("records are missing from the eligibility report")
        members = [m for q in _rows(self.out / "questions.jsonl") for m in q["members"]]
        if sorted(members) != sorted(i for i, r in pop.items() if r["participates"]):
            out.append("the canonical questions do not hold every participating record exactly once")
        zero = _read(self.out / "report.json")["safety_targets"]
        out += [f"{k} is {v}, not 0" for k, v in zero.items() if v]
        return out

    # -- reading ------------------------------------------------------------------------------------------------------------

    def resources(self) -> dict:
        m = self.state.get("measurements", {})
        ver, emb = m.get("verification"), m.get("embeddings")
        asked = sum((ver or {}).get("verifier_work", {}).get("asked", {}).values())
        return {"stages": m, "storage": self.state.get("storage"),
                "embedding_throughput": throughput(emb["items"], emb["wall"]["value"], "questions/s") if emb else None,
                "verification_throughput": throughput(asked, ver["wall"]["value"], "pairs/s") if ver and asked else None,
                "expenditure": quantity(0, "currency units", "measured", "local CPU work on fixtures"),
                "projections": [project(s) for s in self.cfg.scenarios]}


def _method(channel: str) -> str:
    if channel.startswith("semantic"):
        return "semantic_embedding"
    if channel.startswith("minhash"):
        return "minhash"
    return channel if channel in ("exact_normalized", "template_group") else "other"


def question_table(pool, pop: Mapping[str, dict], gaps: Mapping[str, set]) -> list[dict]:
    """The canonical questions with the Version 0 view: usable only if nothing in the whole leakage group is open (D-184)."""
    rows: dict[str, dict] = {}
    for q in pool.questions:
        members = [m.source_record_id for m in q.members]
        disp = {m: pop[m]["assessment"]["disposition"] for m in members}
        origins = {pop[m]["assessment"]["origin"] for m in members if not pop[m]["protected"]}
        own = []
        if q.pool_status != "eligible":
            own.append(f"pool_status_{q.pool_status}")
        if ELIGIBLE not in disp.values():
            own.append("no_eligible_member")
        own += sorted({w for m in members for w in gaps.get(m, ())})
        wording = q.wording.source_record_id
        steering = INSTRUCTION_REASONS & {r["code"] for r in pop[wording]["assessment"]["reasons"]}
        if steering:
            own.append("no_natural_wording")
        rows[q.canonical_question_id] = {
            "canonical_question_id": q.canonical_question_id, "leakage_group_id": q.leakage_group_id, "members": members,
            "sources": sorted({m.dataset_id for m in q.members}), "protected_overlap": q.protected_overlap,
            "member_dispositions": disp, "mixed_origin": origins >= {"natural", "synthetic"}, "origins": sorted(origins),
            "wording_record_id": wording, "pool_status": q.pool_status, "status_reasons": list(q.status_reasons),
            "reference_agreement": q.references.agreement, "own_blockers": own}
    for g in pool.groups:
        for m in g.members:
            others = sorted({b for o in g.members if o != m for b in rows[o]["own_blockers"]})
            rows[m]["group_blockers"] = others
            rows[m]["group_size"] = len(g.members)
            rows[m]["usable_in_version_0"] = not rows[m]["own_blockers"] and not others
            rows[m]["pilot_sampling"] = "closed: no source is admitted and no prompt length is verified"
    return [rows[k] for k in sorted(rows)]


def search_gaps(cand: Mapping[str, Any], pop: Mapping[str, dict]) -> list[dict]:
    """Which records each contributing channel did not compare with everything it had to, and why. A channel that gives candidates is as
    responsible for what it left out as the primary one (GD-I1.1); records that were never searched for cannot look independent."""
    lexical, too_long = cand["lexical"], cand["semantic_not_covered_too_long"]
    rows = [(f"semantic_{d}", "retrieval_capacity_exceeded", ids) for d, ids in cand["semantic_capacity"]["queries_over_capacity"].items()]
    rows += [(n, "lexical_group_cap_exceeded", c["members_of_capped_groups"]) for n, c in lexical["caps"].items() if n not in lexical["diagnostic_only"]]
    rows += [(n, "lexical_search_not_possible_too_short", c["members_without_signature"]) for n, c in lexical["caps"].items()
             if n not in lexical["diagnostic_only"] and "members_without_signature" in c]
    rows.append(("semantic", "semantic_search_not_possible_too_long", too_long))
    # a protected question that could not be searched for may overlap with any discovery question
    rows.append(("semantic", "protected_screening_incomplete", [i for i, r in pop.items() if not r["protected"]] if any(
        pop[i]["protected"] for i in too_long) else []))
    return [{"channel": n, "reason": why, "records": sorted(set(ids))} for n, why, ids in rows]


def gap_summary(found: Sequence[Mapping], questions: Sequence[Mapping]) -> dict:
    """Reported omissions and what they close. A silent one is counted by the safety targets of the report, apart from these."""
    of = {m: q["canonical_question_id"] for q in questions for m in q["members"]}
    hit = {of[i] for g in found for i in g["records"] if i in of}
    groups = {q["leakage_group_id"] for q in questions if q["canonical_question_id"] in hit}
    return {"reported": [{**g, "questions": len({of[i] for i in g["records"] if i in of})} for g in found],
            "questions_with_an_incomplete_member": len(hit), "leakage_groups_closed": len(groups),
            "questions_closed_by_a_sibling": sum(q["leakage_group_id"] in groups and q["canonical_question_id"] not in hit for q in questions)}


def question_summary(rows: Sequence[Mapping]) -> dict:
    return {"canonical_questions": len(rows), "usable_in_version_0": sum(r["usable_in_version_0"] for r in rows),
            "blocked_only_by_their_group": sum(not r["own_blockers"] and bool(r["group_blockers"]) for r in rows),
            "own_blockers": dict(sorted(Counter(b for r in rows for b in r["own_blockers"]).items())),
            "mixed_origin": sum(r["mixed_origin"] for r in rows), "pilot_sampling": "closed",
            "note": "'usable' concerns this synthetic population; it admits and releases nothing"}


def bridge_diagnostics(pool) -> dict:
    """Questions whose removal would split their leakage group: the places where one wrong verdict joins two topics.
    Reported for review; no group is ever split (D-180)."""
    edges: dict[str, set[str]] = {}
    for r in pool.relationships:
        if r.subject_kind == "canonical_question" and r.leakage_relevance == "leakage_relevant":
            edges.setdefault(r.subject_a, set()).add(r.subject_b)
            edges.setdefault(r.subject_b, set()).add(r.subject_a)
    out = []
    for g in pool.groups:
        if len(g.members) < 3:
            continue
        for cut in g.members:
            rest = [m for m in g.members if m != cut]
            seen, stack = {rest[0]}, [rest[0]]
            while stack:
                for n in edges.get(stack.pop(), ()):
                    if n != cut and n not in seen:
                        seen.add(n)
                        stack.append(n)
            if len(seen) < len(rest):
                out.append({"leakage_group_id": g.leakage_group_id, "bridge_question": cut, "group_size": len(g.members)})
    return {"bridge_questions": out, "action": "review only"}


def audit_sample(obligations: Sequence[Mapping], verdicts: Sequence[Mapping], n: int, seed: int) -> dict:
    """A probability sample of the retrieved pairs for a later human audit. It can estimate the precision of verdicts on
    retrieved pairs. It says nothing about pairs that retrieval missed, so no recall follows from it."""
    by = {v["key"]: v for v in verdicts}
    frame = {}
    for o in obligations:
        if o["required"]:
            v = by[f"{o['a']}|{o['b']}"]
            said = "unresolved" if v["decided_by"] is None else f"{v['verdict']['equivalence']}/{v['verdict']['leakage_relevance']}"
            frame[f"{o['a']}|{o['b']}"] = f"{said}|crossing={o['protected_crossing']}"
    s = sampling.stratified_sample(frame, n, seed=seed, purpose="audit-pairs")
    return {"rows": [{**r, "human_label": None} for r in s["rows"]],
            **{k: s[k] for k in ("requested", "achieved", "frame_size", "state", "strata")},
            "labels": "none: no human annotation was performed, so no precision is reported",
            "supports": "verdict precision among retrieved pairs, weighted by 1 / inclusion probability",
            "does_not_support": "retrieval recall"}


# -- challenge evaluation -----------------------------------------------------------------------------------------------------


def evaluate_challenge(challenge: "ChallengeSet", partition: str, cfg: ProfileConfig, cfg_sha: str, backends: ProfileBackends,
                       out: Path, *, dedup_cfg: Any = None) -> dict:
    """Retrieval, verification and both together on one partition; writes ``evaluation-<partition>.json`` into ``out``."""
    from . import challenge as ch
    from . import retrieval_profile as rp
    from .engine import load_dedup_config, normalize
    from .minhash import datatrove_candidates, native_pairs
    from .task_context import assess

    if partition not in ch.PARTITIONS:
        raise ConfigError(f"partition must be one of {ch.PARTITIONS}")
    if cfg.config_status != "test" or challenge.label_status != "synthetic_fixture":
        raise SafetyGateError("only a synthetic challenge set under a test configuration can be evaluated here")
    backends.check()
    ch.check_partitions(challenge)
    if dedup_cfg is None:
        dedup_cfg, _ = load_dedup_config()
    dedup_digest = content_digest(dedup_cfg.model_dump(mode="json"))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if partition == "acceptance":
        ident = ch.acceptance_identity(challenge=challenge, config_sha256=cfg_sha, dedup_config_sha256=dedup_digest,
                                       verifier=verifier_identity(backends.verifier),
                                       escalation=backends.escalation and verifier_identity(backends.escalation),
                                       embedder=component_identity(backends.embedder, "encode"))
        path = out / "acceptance_identity.json"
        try:
            previous = _read(path) if path.is_file() else None
        except ValueError:
            raise SafetyGateError("the record of the frozen acceptance identity is damaged") from None
        ch.check_acceptance(previous, ident)
        if previous is None:
            atomic_write_json(path, ident)                                   # frozen before the first look
    pairs = [p for p in challenge.pairs if p.partition == partition]
    limit = dedup_cfg.semantic.max_chars

    # one record per side: a text used twice is one record, except inside a pair of identical texts
    text: dict[str, str] = {}
    prot: dict[str, bool] = {}
    side: dict[str, tuple[str, str]] = {}

    def record(t: str, protected: bool, copy: str = "") -> str:
        i = f"{'p' if protected else 'd'}:{hashlib.sha256(t.encode('utf-8')).hexdigest()}{copy}"
        text[i], prot[i] = t, protected
        return i

    for p in pairs:
        a = record(p.a, p.protected_a)
        b = record(p.b, p.protected_b, ":copy" if p.a == p.b and p.protected_a == p.protected_b else "")
        side[p.pair_id] = (a, b)
    for t in challenge.distractors:
        record(t, False)
    ids = sorted(text)
    fits = [i for i in ids if len(text[i]) <= limit]
    vec = dict(zip(fits, backends.embedder.encode([text[i] for i in fits])))
    ks, ts = cfg.retrieval.top_k, cfg.retrieval.similarity_thresholds
    d_ids, p_ids = [i for i in fits if not prot[i]], [i for i in fits if prot[i]]
    ranks = [rp.rank(vec, q, r, k_max=ks[-1], thresholds=ts) for q, r in ((d_ids, d_ids), (d_ids, p_ids), (p_ids, d_ids))]

    def hits(found: set[tuple[str, str]]) -> set[str]:
        return {k for k, (a, b) in side.items() if tuple(sorted((a, b))) in found}

    ctx = {i: assess(text[i], adapter="hf_qa") for i in ids}
    norm = {i: normalize(text[i], dedup_cfg.normalization) for i in ids}
    lexical: dict[str, set[str]] = {
        "identity": {k for k, (a, b) in side.items() if ctx[a].complete and ctx[b].complete and ctx[a].task_sha256 == ctx[b].task_sha256},
        "exact_normalized": {k for k, (a, b) in side.items() if norm[a] == norm[b]}}
    caps: dict[str, dict] = {"minhash_datatrove": {}, "minhash_native": {}}
    work = out / "challenge_minhash_work"
    if work.exists():
        shutil.rmtree(work)
    lexical["minhash_datatrove"] = hits({(ids[x], ids[y]) for x, y, _ in datatrove_candidates(
        (text[i] for i in ids), dedup_cfg.minhash.datatrove, work, n_expected=len(ids), stats=caps["minhash_datatrove"])})
    shutil.rmtree(work)
    lexical["minhash_native"] = hits({(ids[x], ids[y]) for x, y, _ in native_pairs(
        [norm[i] for i in ids], dedup_cfg.minhash.native, stats=caps["minhash_native"])})
    lexical_union = set().union(*lexical.values())
    table = []
    for k in ks:
        for t in ts:
            semantic = hits({x for r in ranks for x in rp.pairs_at(r, k, t)})
            table.append({"top_k": k, "threshold": t, "semantic": ch.retrieval_metrics(pairs, semantic),
                          "all_channels": ch.retrieval_metrics(pairs, semantic | lexical_union),
                          "semantic_only_finds": len(semantic - lexical_union)})
    found = hits({x for r in ranks for x in rp.pairs_at(r, ks[-1], ts[0])}) | lexical_union

    tasks = []
    for p in pairs:
        a, b = side[p.pair_id]
        same = p.a == p.b
        blocked = "missing_context: identical text without complete context" if same and p.pair_id not in lexical["identity"] else None
        if not (same and p.pair_id in lexical["identity"]):
            tasks.append(PairTask(p.pair_id, p.a, p.b, blocked))
    cache = CheckedCache(out / "challenge_verdicts.sqlite")
    try:
        rows, work_done = resolve_pairs(tasks, backends, cache)
    finally:
        cache.close()
    verdicts: dict[str, Optional[RelationshipVerdict]] = {
        k: RelationshipVerdict.from_dict(r["verdict"]) if r["verdict"] else None for k, r in rows.items()}
    for k in lexical["identity"]:
        verdicts.setdefault(k, RelationshipVerdict("equivalent", "leakage_relevant", ("mathematical_equivalence",),
                                                   "identical complete task (rule)", leakage_source="derived_from_equivalence"))
    judged = [p for p in pairs if p.pair_id in rows]                         # identity pairs are decided by rule, not by a verifier
    retrieval, verification = ch.retrieval_metrics(pairs, found), ch.verification_metrics(judged, verdicts)
    result = {
        "evaluation_version": ch.EVALUATION_VERSION, "evidence": "synthetic_fixture", "statement": NOTHING_ESTABLISHED,
        "challenge_id": challenge.challenge_id, "challenge_sha256": challenge.digest, "label_status": challenge.label_status,
        "partition": partition, "composition": ch.composition(challenge, cfg.challenge.composition),
        "search": {"records": len(ids), "distractors": len(set(challenge.distractors)), "caps": caps,
                   "semantic_not_covered_too_long": sorted(set(ids) - set(fits)),
                   "setting": {"top_k": ks[-1], "threshold": ts[0], "note": "the most inclusive combination; not a selection"}},
        "retrieval_by_channel": {n: ch.retrieval_metrics(pairs, s) for n, s in lexical.items()}, "grid": table,
        "retrieval": retrieval, "verification": verification, "verifier_work_pairs": len(tasks),
        "identity_pairs_decided_by_rule": len(pairs) - len(judged),
        "end_to_end": ch.end_to_end_metrics(pairs, found, verdicts), "subgroups": ch.subgroups(pairs, verdicts, found),
        "targets": ch.target_table(retrieval, verification, cfg.targets),
        "errors": [{"pair_id": p.pair_id, "category": p.category, "construction": p.construction, "gold": list(p.gold),
                    "predicted": list(ch.outcome(verdicts.get(p.pair_id))), "proposed": p.pair_id in found}
                   for p in pairs if ch.outcome(verdicts.get(p.pair_id)) != p.gold and p.category != "ambiguous"
                   or (p.category == "ambiguous" and ch.outcome(verdicts.get(p.pair_id))[0] != "unresolved")
                   or (p.pair_id not in found and "relevant" in p.gold[1] and p.gold[1] == "leakage_relevant")],
        "limits": ["precision on a constructed set is not production precision",
                   "the lower bounds treat families as independent draws from the same construction, which holds by "
                   "assumption only; they are individual bounds",
                   "controlled and natural pairs are reported separately and never pooled into a claim"]}
    atomic_write_json(out / f"evaluation-{partition}.json", result)
    uses = out / "challenge_exposure.jsonl"
    with open(uses, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"partition": partition, "challenge_sha256": challenge.digest, "config_sha256": cfg_sha,
                            "verifier": verifier_fingerprint(backends.verifier.spec()),
                            "result_sha256": content_digest(result), "asked": work_done["asked"]}, sort_keys=True) + "\n")
    return result
