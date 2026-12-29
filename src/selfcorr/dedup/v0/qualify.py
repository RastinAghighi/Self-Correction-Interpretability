"""Designs of the later empirical qualification and what their results would mean (SR15-SR24, VE17-VE30, BA15, GR32).

Everything here is a plan or a calculation over supplied numbers. No number of a plan is a measurement, no selection is made, and passing a frozen test is a finding
that a person still has to accept."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional, Sequence

from ...errors import ConfigError, SafetyGateError
from ...storage.ids import content_digest
from ..projection import derive, quantity
from ..retrieval_profile import DIRECTIONS
from ..sampling import allocate, draw_order, stream_stratified_sample
from ..statistics import CONFIDENCE, against_target, stratified_estimate
from .config import V0PipelineConfig
from .release import Release
from .scope import Inventory

PILOT_QUESTIONS = 2000
CHALLENGE = {"equivalent": 500, "leakage_relevant": 500, "hard_negative": 500, "ordinary_independent": 250, "ambiguous": 250}


def retrieval_design(inventory: Inventory, cfg: V0PipelineConfig) -> dict:
    """The seeded sampling design over the active inventory: 1,000 queries in proportion to the collections, nested indexes, complete protected index and the
    independent reverse search. The draw depends on record ids alone, so that it can be repeated exactly; it runs nothing."""
    q = cfg.qualification
    if q.nested_index_sizes != sorted(set(q.nested_index_sizes)) or not q.nested_index_sizes:
        raise ConfigError("nested index sizes must be strictly increasing")
    sample = stream_stratified_sample(lambda: ((r["id"], r["collection"]) for r in inventory.rows("active.jsonl")), q.queries, seed=q.seed, purpose="v0-query")
    order = draw_order((r["id"] for r in inventory.rows("active.jsonl")), seed=q.seed, purpose="v0-reference-index")
    n = len(order)
    indexes = [{"requested": s, "achieved": min(s, n), "shortfall": max(0, s - n), "complete_active_population": s >= n, "inclusion_probability": min(s, n) / n,
                "record_ids_sha256": content_digest(sorted(order[:s]))} for s in q.nested_index_sizes]
    d = {"document": "gd-v0-retrieval-design/1", "inventory_sha256": inventory.sha256, "seed": q.seed, "queries": sample, "indexes": indexes, "nested": True,
         "protected_index": {"records": inventory.header["protected"]["records"], "complete": True}, "directions": list(DIRECTIONS),
         "protected_to_discovery": "every protected record asks the complete active population; its capacity is not shared",
         "grid": {"top_k": cfg.retrieval.top_k, "thresholds": cfg.retrieval.thresholds, "combinations": len(cfg.retrieval.top_k) * len(cfg.retrieval.thresholds), "selected": None},
         "measures": ["neighbors above every threshold, complete", "saturation, omissions and ties", "recovery load", "input lengths and coverage", "throughput, memory and storage", "candidate growth with the index",
                      "verification volume"],
         "estimates": "query means are weighted by collection with 1 / inclusion probability; no binomial bound is given for a weighted sample",
         "does_not_show": "recall on real data: that needs the challenge set and the audit", "authorizes": []}
    return {**d, "design_sha256": content_digest(d)}


def index_members(inventory: Inventory, cfg: V0PipelineConfig, size: int) -> list[str]:
    return draw_order((r["id"] for r in inventory.rows("active.jsonl")), seed=cfg.qualification.seed, purpose="v0-reference-index")[:size]


def weighted_mean(design: Mapping, values: Mapping[str, float]) -> dict:
    """A query mean over the active population from the drawn sample. A missing answer leaves the estimate unestablished."""
    rows = design["queries"]["rows"]
    missing = [r["record_id"] for r in rows if r["record_id"] not in values]
    if missing or len(values) != len(rows):
        return {"estimate": None, "why": f"{len(missing)} drawn queries have no value, {len(values) - len(rows) + len(missing)} values belong to no drawn query"}
    total = sum(r["weight"] for r in rows)
    return {"estimate": sum(values[r["record_id"]] * r["weight"] for r in rows) / total, "weighted_population": total, "inference": "point estimate of a stratified sample"}


def workload(inventory: Inventory, cfg: V0PipelineConfig, assumptions: Mapping[str, Mapping[str, Any]]) -> dict:
    """Quantities of a full run. ``assumptions``: name -> {value, basis, source}; everything that was not given stays unknown."""

    def given(name: str, unit: str) -> dict:
        a = assumptions.get(name) or {}
        return quantity(a.get("value"), unit, a.get("basis", "unknown"), a.get("source", "not measured"))

    active = quantity(inventory.header["active"]["records"], "records", "measured", "inventory")
    protected = quantity(inventory.header["protected"]["records"], "records", "measured", "inventory")
    records = derive(lambda a, p: a + p, "records", "active + protected", active, protected)
    dim = cfg.embedding.dimension
    comparisons = derive(lambda a, p: a * a + 2 * a * p, "products", "three complete directions", active, protected)
    density = given("candidate_pairs_per_active_record", "pairs")
    pairs = derive(lambda a, x: a * x, "pairs", "measured or assumed density", active, density)
    escalated, tokens_in, tokens_out = given("escalated_share", "share"), given("input_tokens_per_pair", "tokens"), given("output_tokens_per_pair", "tokens")
    out = {"records": records, "vector_bytes_at_most": derive(lambda n: n * dim * 4, "bytes", "FP32, one vector per record without sharing", records), "vector_products": comparisons,
           "candidate_pairs": pairs, "escalated_pairs": derive(lambda p, e: p * e, "pairs", "share of the primary", pairs, escalated),
           "embedding_seconds": derive(lambda n, r: n / r, "s", "records / throughput", records, given("embeddings_per_second", "records/s")),
           "search_seconds": derive(lambda c, r: c / r, "s", "products / throughput", comparisons, given("vector_products_per_second", "products/s")), "recovery_queries": given("recovery_queries", "queries")}
    cost = {}
    for name in cfg.verification.chain:
        p = cfg.verification.verifiers[name].prices
        if p:
            price = lambda v, n=name: quantity(v, "USD/1M tokens", "hypothetical", f"planning price of {n}, not verified")  # noqa: E731
            base = out["candidate_pairs"] if name == cfg.verification.primary else out["escalated_pairs"]
            cost[name] = derive(lambda n, i, o, a, b: n * (i * a + o * b) / 1e6, "USD", "reasoning tokens are part of the output tokens", base, tokens_in, tokens_out, price(p.input), price(p.output))
    return {**out, "cost": cost, "note": "planning only: no budget is approved, and a person decides about spending"}


# -- acceptance ------------------------------------------------------------------------------------------------------------------------------------------


def freeze_acceptance(*, metrics: Mapping[str, float], challenge_sha256: str, pipeline_sha256: str, verifiers: Mapping[str, str], candidate_policy_sha256: str, sampling: str) -> dict:
    """The rule before the first look at the acceptance pairs: every named metric has to pass its own one-sided 95 % test (intersection-union). The level of the joint
    decision is then at most 5 % without a correction, and no single bound is a simultaneous confidence statement."""
    if sampling not in ("independent_families", "weighted", "clustered"):
        raise ConfigError("the sampling of the acceptance set is stated as independent_families, weighted or clustered")
    if not metrics or any(not 0 < t < 1 for t in metrics.values()):
        raise ConfigError("every jointly required metric needs a target between 0 and 1")
    d = {"rule": "all-must-pass-intersection-union-v1", "confidence": CONFIDENCE, "metrics": dict(sorted(metrics.items())), "challenge_sha256": challenge_sha256, "pipeline_sha256": pipeline_sha256,
         "verifiers": dict(sorted(verifiers.items())), "candidate_policy_sha256": candidate_policy_sha256, "sampling": sampling}
    return {**d, "sha256": content_digest(d)}


def judge_acceptance(frozen: Mapping, results: Mapping[str, Mapping], *, identity: Mapping[str, Any], looked_before: bool) -> dict:
    """``results``: metric -> output of :func:`~selfcorr.dedup.statistics.proportion`. Missing or insufficient evidence stays insufficient. A changed pipeline, or a second look with the
    same pairs after a change, needs fresh evidence."""
    if content_digest({k: v for k, v in frozen.items() if k != "sha256"}) != frozen.get("sha256"):
        raise SafetyGateError("the frozen acceptance rule was changed")
    changed = sorted(k for k in ("challenge_sha256", "pipeline_sha256", "verifiers", "candidate_policy_sha256") if identity.get(k) != frozen[k])
    if changed or looked_before:
        raise SafetyGateError(f"fresh acceptance evidence is needed: {'changed ' + ', '.join(changed) if changed else 'these pairs were already used for a decision'}")
    if extra := set(results) - set(frozen["metrics"]):
        raise ConfigError(f"metrics that the frozen rule does not name: {sorted(extra)}")
    rows = {m: against_target(results[m], t) if m in results else {"state": "no_evidence"} for m, t in frozen["metrics"].items()}
    # a formal test needs independent families; for weighted or clustered samples the single bounds do not hold
    states = {m: r["state"] for m, r in rows.items()}
    if frozen["sampling"] != "independent_families":
        outcome = "insufficient: the sampling does not justify the exact test"
    elif all(s == "estimate_and_individual_bound_meet_target" for s in states.values()):
        outcome = "all_tests_passed"
    elif any(s == "below_target" for s in states.values()):
        outcome = "not_passed"
    else:
        outcome = "insufficient"
    return {"outcome": outcome, "metrics": rows, "accepted": False, "note": "a passed rule is evidence for a decision of the project owner and accepts nothing by itself"}


def audit_design(frame: Iterable[tuple[str, str]], *, pairs: int = 200, seed: int = 20261225) -> dict:
    """The planned audit of retrieved pairs: a stratified probability sample. It can speak about verdicts on retrieved pairs and not about missed ones."""
    rows = list(frame)
    s = stream_stratified_sample(lambda: iter(rows), pairs, seed=seed, purpose="v0-audit-pairs")
    return {**s, "labels": None, "supports": "precision of verdicts among retrieved pairs, weighted", "does_not_support": "recall of the retrieval"}


def audit_estimate(design: Mapping, correct: Mapping[str, bool]) -> dict:
    drawn = {r["record_id"]: r["stratum"] for r in design["rows"]}
    if set(correct) != set(drawn):
        return {"estimate": None, "why": "the audit is incomplete or holds other pairs"}
    return stratified_estimate([{"population": s["population"], "sampled": s["sampled"], "successes": sum(correct[i] for i, k in drawn.items() if k == s["stratum"])} for s in design["strata"]])


# -- pilot -------------------------------------------------------------------------------------------------------------------------------------------------


def pilot_design(release: Release, *, questions: int = PILOT_QUESTIONS, seed: int = 20261225, draw: bool = False) -> dict:
    """About 2,000 retained questions in proportion to the collections of their wordings, one question per leakage group, one natural generation each. The allocation uses nothing but
    the release. ``draw`` works on synthetic releases only."""
    if draw and not release.manifest.provenance.synthetic:
        raise SafetyGateError("the pilot is not drawn: no scientific release is approved and no generation is authorized")
    forbidden = {r["canonical_question_id"] for r in release.rows("restrictions") if r["forbids"]}
    groups: dict[str, list[tuple[str, str]]] = {}
    for r in release.rows("retained"):
        if r["canonical_question_id"] not in forbidden:
            groups.setdefault(r["leakage_group_id"], []).append((r["canonical_question_id"], r["collection"] or r["source"]))
    frame = {}
    for g, members in groups.items():                                            # the question of a group that comes first in the seeded order stands for the group
        q = draw_order((m[0] for m in members), seed=seed, purpose=f"v0-pilot-group|{g}")[0]
        frame[q] = dict(members)[q]
    sizes: dict[str, int] = {}
    for c in frame.values():
        sizes[c] = sizes.get(c, 0) + 1
    out = {"document": "gd-v0-pilot-design/1", "release_id": release.manifest.release_id, "requested": questions, "frame_groups": len(frame), "allocation": allocate(sizes, questions), "seed": seed,
           "generations_per_question": 1, "max_generated_tokens": 4096, "added_instructions": None, "outcome_blind": True, "adaptive_replacement": False, "annotation": {"annotators": 7, "questions_each": 100},
           "authorizes": []}
    if draw:
        picked = []
        for c, k in out["allocation"].items():
            picked += draw_order((q for q, x in frame.items() if x == c), seed=seed, purpose=f"v0-pilot|{c}")[:k]
        out["questions"] = sorted(picked)
    return {**out, "design_sha256": content_digest(out)}


def missing_evidence(results: Optional[Sequence[str]] = None) -> list[str]:
    """Empirical statements that this implementation cannot make."""
    need = ["input lengths under the real embedding tokenizer", "equal decisions of the search on the real accelerator", "retrieval recall on verified pairs", "accuracy of every verifier and of their chain",
            "behaviour, limits and prices of the external Batch interface", "throughput, memory and candidate volume at full scale"]
    return [n for n in need if n not in set(results or ())]
