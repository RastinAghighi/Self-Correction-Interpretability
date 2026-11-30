"""Versioned judge-evaluation framework (``annotation-eval-v1``, D-127).

Every dimension is reported separately; aggregate accuracy is never the only number.

* **A. Validity:** committed-error detection (P/R/F1); per kind (original, propagated); a confusion matrix over
  kind/commitment (valid = ``none``, exploratory, uncertain kept distinct); false-alarm rate on directly correct
  (reference error-free) traces.
* **B. Behaviour:** per kind, multilabel: event-level P/R/F1 (one-to-one matching) and trace-level presence P/R/F1.
* **C. Outcomes:** per class event-level P/R/F1 and an outcome confusion matrix.
* **D. Localization** on matched events: exact span-set match, character IoU (noncontiguous span sets), token IoU
  when both sides have original token coordinates, onset error and confirmation-boundary error (characters).
* **E. Relations:** accuracy conditional on matched endpoints, and end-to-end P/R/F1, per relation family.
* **F. Populations and probe labels:** trace-population agreement for trace annotations; P1–P5 label-state
  agreement only where both sides have original token coordinates and an explicit label configuration (never for
  external records).
* **G. Coverage and reproducibility:** completion, abstention, failure, context overflow, malformed attempts,
  retries, evidence resolution, repeat-run consistency. Detection metrics are reported **twice**: on answered
  items only (selective) and on all items, with unanswered items counting as misses. Abstaining cannot inflate
  the all-items numbers.

Intervals come from the problem-group cluster bootstrap. Matching and bootstrap parameters live in
:class:`EvalConfig` and are recorded by digest; nothing here tunes them.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Callable, Literal, Optional, Sequence

from pydantic import Field, JsonValue

from ...contracts.base import ContractModel
from ...contracts.common import RecordProvenance
from ...contracts.trace_annotation import BEHAVIOR_KINDS, ERROR_KINDS, OUTCOME_KINDS, TraceAnnotation
from ...errors import LeakageError
from ...storage.ids import content_digest
from .agreement import structured_agreement
from .matching import MatchingConfig, match_events, onset, set_iou, spans, token_spans
from .stats import cluster_bootstrap, hajek_mean

EVAL_VERSION = "annotation-eval-v1"
ReportKind = Literal["natural_probability", "rare_event_challenge", "development", "independent_acceptance",
                     "external_diagnostic"]
ROLES_FOR_REPORT: dict[str, frozenset[str]] = {
    "natural_probability": frozenset({"independent_acceptance"}),
    "independent_acceptance": frozenset({"independent_acceptance"}),
    "rare_event_challenge": frozenset({"rare_event_challenge"}),
    "development": frozenset({"calibration", "prompt_development", "judge_development", "judge_selection",
                              "threshold_tuning"}),
    "external_diagnostic": frozenset({"protected_diagnostic"}),
}
RELATION_FAMILIES = {"depends_on": "dependency", "recognizes": "recognition", "suspects": "recognition",
                     "evidenced_by": "recognition", "attempts_repair": "repair", "realized_by": "repair",
                     "introduces": "repair", "outcome_of": "outcome", "reconsiders": "other", "verifies": "other"}


class EvalConfig(ContractModel):
    version: str = EVAL_VERSION
    matching: MatchingConfig = MatchingConfig(criterion="same_kind")
    confusion_matching: MatchingConfig = MatchingConfig(criterion="same_dimension")
    n_boot: int = Field(default=1000, ge=0)
    seed: int = 0
    confidence: float = Field(default=0.95, gt=0, lt=1)
    include_incomplete_traces: bool = False
    label_config: Optional[dict[str, JsonValue]] = None     # LabelDerivationConfig for P1-P5 (pilot parameters)

    def digest(self) -> str:
        return content_digest(self.model_dump(mode="json"))


@dataclass
class EvalItem:
    item_id: str
    group_id: str
    reference: Any                              # adjudicated annotation; None = no definitive label (excluded, counted)
    predicted: Any = None                       # None = not produced (counts as unanswered)
    role: str = "judge_development"           # lifecycle role (contracts/annotation_lifecycle.py)
    sample_purpose: Optional[str] = None
    inclusion_probability: Optional[float] = None
    repeats: list = field(default_factory=list)  # further predicted runs for reproducibility
    reference_meta: dict = field(default_factory=dict)  # e.g. unresolved disagreements from adjudication


def _committed(e) -> bool:
    return e.kind in ERROR_KINDS and e.commitment == "committed"


def _vkey(e) -> str:
    return f"{e.kind}/{e.commitment}"


def item_counts(it: EvalItem, cfg: EvalConfig) -> Counter:
    """All countable quantities for one item (summed across items; bootstrap re-sums them)."""
    c: Counter = Counter()
    ref, pred = it.reference, it.predicted
    answered = pred is not None and pred.status == "annotated"
    c["items"] += 1
    c["answered"] += answered
    status = "not_run" if pred is None else pred.status
    c[f"status:{status}"] += 1
    if pred is not None:
        c["attempts"] += len(pred.attempts)
        c["malformed_attempts"] += sum(a.status in ("malformed", "invalid") for a in pred.attempts)
        c["context_overflow"] += any(a.status == "context_overflow" for a in pred.attempts)
        sp = [s for e in pred.events for s in e.evidence]
        c["evidence_spans"] += len(sp)
        c["evidence_resolved"] += sum(s.resolved for s in sp)
    ref_committed = [e for e in ref.events if _committed(e)]
    c["ref_error_free"] += not ref_committed
    empty = type("Empty", (), {"events": [], "relations": []})()
    use = pred if answered else empty
    for scope in ("sel", "all"):
        if scope == "sel" and not answered:
            continue
        p = use
        cm = match_events(ref, p, cfg.confusion_matching)
        km = match_events(ref, p, cfg.matching)
        rmap = {e.event_id: e for e in ref.events}
        pmap = {e.event_id: e for e in p.events}
        # A. validity detection
        m_err = [(r, q) for r, q, _ in cm.pairs if _committed(rmap[r]) and _committed(pmap[q])]
        c[f"{scope}:err:tp"] += len(m_err)
        c[f"{scope}:err:fn"] += len(ref_committed) - len(m_err)
        c[f"{scope}:err:fp"] += sum(_committed(e) for e in p.events) - len(m_err)
        # per-kind (event level) for every kind via same-kind matching
        matched_k = Counter(rmap[r].kind for r, _, _ in km.pairs)
        for k in ERROR_KINDS | BEHAVIOR_KINDS | OUTCOME_KINDS | {"uncertain_validity"}:
            rk, pk = sum(e.kind == k for e in ref.events), sum(e.kind == k for e in p.events)
            c[f"{scope}:kind:{k}:tp"] += matched_k[k]
            c[f"{scope}:kind:{k}:fn"] += rk - matched_k[k]
            c[f"{scope}:kind:{k}:fp"] += pk - matched_k[k]
            # trace-level presence (multilabel)
            c[f"{scope}:presence:{k}:tp"] += bool(rk) and bool(pk)
            c[f"{scope}:presence:{k}:fn"] += bool(rk) and not pk
            c[f"{scope}:presence:{k}:fp"] += (not rk) and bool(pk)
        if not ref_committed:
            c[f"{scope}:error_free_false_alarm"] += any(_committed(e) for e in p.events)
        # confusion matrices (validity kind/commitment, outcome kind)
        for r, q, _ in cm.pairs:
            dim = rmap[r].dimension
            if dim == "validity":
                c[f"{scope}:vconf:{_vkey(rmap[r])}|{_vkey(pmap[q])}"] += 1
            elif dim == "outcome":
                c[f"{scope}:oconf:{rmap[r].kind}|{pmap[q].kind}"] += 1
        for r in cm.unmatched_reference:
            if rmap[r].dimension == "validity":
                c[f"{scope}:vconf:{_vkey(rmap[r])}|none"] += 1
            elif rmap[r].dimension == "outcome":
                c[f"{scope}:oconf:{rmap[r].kind}|none"] += 1
        for q in cm.unmatched_predicted:
            if pmap[q].dimension == "validity":
                c[f"{scope}:vconf:none|{_vkey(pmap[q])}"] += 1
            elif pmap[q].dimension == "outcome":
                c[f"{scope}:oconf:none|{pmap[q].kind}"] += 1
        # E. relations
        inv = {q: r for r, q, _ in km.pairs}
        rrels = {(x.source, x.target, x.kind) for x in ref.relations}
        prels = {(inv.get(x.source), inv.get(x.target), x.kind) for x in p.relations}
        for fam in set(RELATION_FAMILIES.values()):
            rf = {x for x in rrels if RELATION_FAMILIES[x[2]] == fam}
            pf = {x for x in prels if RELATION_FAMILIES[x[2]] == fam}
            cond = {x for x in rf if x[0] in km.ref_to_pred and x[1] in km.ref_to_pred}
            c[f"{scope}:rel:{fam}:cond_n"] += len(cond)
            c[f"{scope}:rel:{fam}:cond_hit"] += len(cond & pf)
            c[f"{scope}:rel:{fam}:tp"] += len(rf & pf)
            c[f"{scope}:rel:{fam}:fn"] += len(rf - pf)
            c[f"{scope}:rel:{fam}:fp"] += len(pf - rf)
    if answered:
        _localization(ref, pred, cfg, c)
    return c


def _localization(ref, pred, cfg: EvalConfig, c: Counter) -> None:
    km = match_events(ref, pred, cfg.matching)
    rmap = {e.event_id: e for e in ref.events}
    pmap = {e.event_id: e for e in pred.events}
    for r, q, iou in km.pairs:
        a, b = rmap[r], pmap[q]
        if iou is None:
            continue
        c["loc:n"] += 1
        c["loc:exact"] += spans(a) == spans(b)
        c["loc:iou_sum"] += iou
        c["loc:noncontiguous_n"] += len(spans(a)) > 1 or len(spans(b)) > 1
        if len(spans(a)) > 1 or len(spans(b)) > 1:
            c["loc:noncontiguous_iou_sum"] += iou
        ta, tb = token_spans(a), token_spans(b)
        if ta and tb:
            c["loc:token_n"] += 1
            c["loc:token_iou_sum"] += set_iou(ta, tb) or 0.0
        oa, ob = onset(a), onset(b)
        if oa is not None and ob is not None:
            c["loc:onset_n"] += 1
            c["loc:onset_abs_sum"] += abs(oa - ob)
        if a.timing and b.timing:
            c["loc:confirm_n"] += 1
            c["loc:confirm_abs_sum"] += abs(a.timing.observation_char - b.timing.observation_char)


def _prf(c: Counter, prefix: str) -> dict:
    tp, fp, fn = c[f"{prefix}:tp"], c[f"{prefix}:fp"], c[f"{prefix}:fn"]
    p = None if tp + fp == 0 else tp / (tp + fp)
    r = None if tp + fn == 0 else tp / (tp + fn)
    f = None if not p or not r else 2 * p * r / (p + r)
    if p is not None and r is not None and p + r == 0:
        f = 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f}


def _ratio(c: Counter, num: str, den: str) -> Optional[float]:
    return None if not c[den] else c[num] / c[den]


def _with_ci(per_item: list[Counter], groups: list[str], fn: Callable[[Counter], Optional[float]], cfg: EvalConfig) -> dict:
    if cfg.n_boot == 0:
        total = sum(per_item, Counter())
        return {"estimate": fn(total), "ci": None}
    out = cluster_bootstrap(per_item, groups, lambda xs: fn(sum(xs, Counter())) if xs else None,
                            n_boot=cfg.n_boot, seed=cfg.seed, confidence=cfg.confidence)
    return {"estimate": out["estimate"], "ci": out["ci"]}


def _f1_of(prefix: str) -> Callable[[Counter], Optional[float]]:
    return lambda c: _prf(c, prefix)["f1"]


def evaluate(items: Sequence[EvalItem], cfg: EvalConfig, *, report_kind: str, judge_id: str = "unspecified",
             provenance: Optional[RecordProvenance] = None) -> dict:
    """One report for one judge configuration on one homogeneous item set."""
    allowed = ROLES_FOR_REPORT[report_kind]
    bad = sorted({it.role for it in items} - allowed)
    if bad:
        raise LeakageError(f"{report_kind} reports may only contain roles {sorted(allowed)}; got {bad}")
    if report_kind == "natural_probability" and any(it.sample_purpose != "natural_distribution" or
                                                     it.inclusion_probability is None for it in items):
        raise LeakageError("natural-probability reports need natural-distribution items with inclusion probabilities")
    excluded = [it for it in items if it.reference is None]       # e.g. unresolved adjudication: no definitive label
    all_items, items = items, [it for it in items if it.reference is not None]
    per = [item_counts(it, cfg) for it in items]
    groups = [it.group_id for it in items]
    total = sum(per, Counter())
    rep: dict[str, Any] = {
        "eval_version": cfg.version, "config_digest": cfg.digest(), "report_kind": report_kind, "judge_id": judge_id,
        "matching": cfg.matching.model_dump(mode="json"), "n_items": len(items), "n_groups": len(set(groups)),
    }
    for scope, label in (("sel", "answered_only"), ("all", "all_items")):
        kinds = {}
        for k in sorted(ERROR_KINDS | BEHAVIOR_KINDS | OUTCOME_KINDS | {"uncertain_validity"}):
            d = _prf(total, f"{scope}:kind:{k}")
            d["f1_ci"] = _with_ci(per, groups, _f1_of(f"{scope}:kind:{k}"), cfg)["ci"]
            d["presence"] = _prf(total, f"{scope}:presence:{k}")
            kinds[k] = d
        conf_v = {k.split(":", 2)[2]: v for k, v in total.items() if k.startswith(f"{scope}:vconf:")}
        conf_o = {k.split(":", 2)[2]: v for k, v in total.items() if k.startswith(f"{scope}:oconf:")}
        rel = {}
        for fam in sorted(set(RELATION_FAMILIES.values())):
            d = _prf(total, f"{scope}:rel:{fam}")
            d["conditional_accuracy"] = _ratio(total, f"{scope}:rel:{fam}:cond_hit", f"{scope}:rel:{fam}:cond_n")
            rel[fam] = d
        err = _prf(total, f"{scope}:err")
        err["f1_ci"] = _with_ci(per, groups, _f1_of(f"{scope}:err"), cfg)["ci"]
        rep[label] = {
            "validity": {"committed_error_detection": err,
                         "per_kind": {k: kinds[k] for k in sorted(ERROR_KINDS | {"uncertain_validity"})},
                         "confusion": conf_v,
                         "error_free_traces": total["ref_error_free"],
                         "error_free_false_alarm_rate": _ratio(total, f"{scope}:error_free_false_alarm", "ref_error_free")},
            "behavior": {k: kinds[k] for k in sorted(BEHAVIOR_KINDS)},
            "outcomes": {"per_class": {k: kinds[k] for k in sorted(OUTCOME_KINDS)}, "confusion": conf_o},
            "relations": rel,
        }
    rep["localization"] = {
        "matched_events": total["loc:n"], "exact_rate": _ratio(total, "loc:exact", "loc:n"),
        "mean_char_iou": _ratio(total, "loc:iou_sum", "loc:n"),
        "noncontiguous_matched": total["loc:noncontiguous_n"],
        "noncontiguous_mean_iou": _ratio(total, "loc:noncontiguous_iou_sum", "loc:noncontiguous_n"),
        "token_matched": total["loc:token_n"], "mean_token_iou": _ratio(total, "loc:token_iou_sum", "loc:token_n"),
        "mean_onset_abs_chars": _ratio(total, "loc:onset_abs_sum", "loc:onset_n"),
        "mean_confirmation_abs_chars": _ratio(total, "loc:confirm_abs_sum", "loc:confirm_n"),
    }
    n = total["items"]
    rep["coverage"] = {
        "completion_rate": _ratio(total, "answered", "items"),
        "abstention_rate": None if not n else total["status:abstained"] / n,
        "failure_rate": None if not n else total["status:failed"] / n,
        "deferred_rate": None if not n else total["status:deferred"] / n,
        "not_run_rate": None if not n else total["status:not_run"] / n,
        "context_overflow_rate": None if not n else total["context_overflow"] / n,
        "malformed_attempt_rate": _ratio(total, "malformed_attempts", "attempts"),
        "mean_attempts": None if not n else total["attempts"] / n,
        "evidence_resolution_rate": _ratio(total, "evidence_resolved", "evidence_spans"),
    }
    rep["reproducibility"] = _repeat_consistency(items, cfg)
    rep["populations"] = _population_agreement(items, cfg)
    rep["probe_labels"] = _probe_label_agreement(items, cfg, provenance)
    if report_kind == "natural_probability":
        flags = [float(_presence_correct(it)) for it in items]
        rep["weighted"] = {"trace_error_presence_accuracy": hajek_mean(flags, [it.inclusion_probability for it in items])
                           if items else None,
                           "estimator": "hajek"}
    rep["excluded_without_reference"] = {"count": len(excluded), "item_ids": [it.item_id for it in excluded]}
    rep["warnings"] = []
    if excluded:
        rep["warnings"].append(f"{len(excluded)} of {len(all_items)} items have no definitive reference (e.g. unresolved "
                               "adjudication) and are excluded; metrics are conditional on resolution")
        if report_kind == "natural_probability":
            rep["warnings"].append("probability design compromised by exclusions: weighted estimates describe resolved "
                                   "items only")
    rep["reference_unresolved_items"] = sum(bool(it.reference_meta.get("unresolved")) for it in all_items)
    return rep


def _presence_correct(it: EvalItem) -> bool:
    ref = any(_committed(e) for e in it.reference.events)
    pred = it.predicted is not None and it.predicted.status == "annotated" and any(_committed(e) for e in it.predicted.events)
    return ref == pred


def _repeat_consistency(items: Sequence[EvalItem], cfg: EvalConfig) -> dict:
    vals, status_agree, n_pairs = [], 0, 0
    for it in items:
        runs = [r for r in [it.predicted, *it.repeats] if r is not None]
        for a, b in combinations(runs, 2):
            n_pairs += 1
            status_agree += a.status == b.status
            if a.status == b.status == "annotated":
                f = structured_agreement(a, b, cfg.matching)["event_f1"]
                if f is not None:
                    vals.append(f)
    return {"run_pairs": n_pairs, "status_agreement": None if not n_pairs else status_agree / n_pairs,
            "mean_event_f1_between_runs": None if not vals else sum(vals) / len(vals)}


def _population_agreement(items: Sequence[EvalItem], cfg: EvalConfig) -> dict:
    from ..labels import assign_population

    conf: Counter = Counter()
    skipped = 0
    for it in items:
        ref, pred = it.reference, it.predicted
        if not isinstance(ref, TraceAnnotation) or not isinstance(pred, TraceAnnotation):
            skipped += 1
            continue
        a = assign_population(ref, include_incomplete=cfg.include_incomplete_traces).quota_class
        b = assign_population(pred, include_incomplete=cfg.include_incomplete_traces).quota_class
        conf[f"{a}|{b}"] += 1
    n = sum(conf.values())
    agree = sum(v for k, v in conf.items() if k.split("|")[0] == k.split("|")[1])
    return {"evaluated": n, "skipped_without_trace_annotations": skipped, "agreement": None if not n else agree / n,
            "confusion": dict(conf)}


def _probe_label_agreement(items: Sequence[EvalItem], cfg: EvalConfig, provenance) -> dict:
    if cfg.label_config is None:
        return {"status": "not_configured", "reason": "P1-P5 parameters (anchors, horizons) are OPEN (D-021/D-023)"}
    from ..labels import derive_labels, load_label_config

    lcfg = load_label_config(dict(cfg.label_config))
    conf: Counter = Counter()
    skipped = Counter()
    for it in items:
        ref, pred = it.reference, it.predicted
        if not isinstance(ref, TraceAnnotation) or not isinstance(pred, TraceAnnotation):
            skipped["no_original_token_coordinates"] += 1
            continue
        if pred.status != "annotated":
            skipped["unanswered"] += 1
            continue
        la = derive_labels(ref, lcfg, provenance, group_id=it.group_id)
        lb = derive_labels(pred, lcfg, provenance, group_id=it.group_id)
        if la.derivation_status != "derived" or lb.derivation_status != "derived":
            skipped["not_derivable"] += 1
            continue
        sb = {(c.task, c.horizon_tokens, c.activation_token): c.state for c in lb.candidates}
        for ca in la.candidates:
            conf[f"{ca.task}:{ca.state}|{sb.get((ca.task, ca.horizon_tokens, ca.activation_token), 'missing')}"] += 1
    out: dict[str, Any] = {"status": "evaluated", "skipped": dict(skipped), "confusion": dict(conf)}
    for task in ("P1", "P2", "P3", "P4", "P5"):
        pairs = {k: v for k, v in conf.items() if k.startswith(task + ":")}
        n = sum(pairs.values())
        agree = sum(v for k, v in pairs.items() if k.split(":", 1)[1].split("|")[0] == k.split("|")[1])
        out[task] = {"anchors": n, "state_agreement": None if not n else agree / n}
    return out
