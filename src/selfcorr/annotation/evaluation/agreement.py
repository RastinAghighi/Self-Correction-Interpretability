"""Inter-annotator agreement (D-127): raw agreement, Cohen's kappa (two annotators, nominal), Krippendorff's alpha
(nominal, any number of annotators, missing values allowed), per-class specific agreement, and structured
agreement on events, evidence spans and relations via the deterministic event matching.

Agreement is computed on the *original* independent annotations; adjudicated records are never used here.
"""

from __future__ import annotations

from collections import Counter
from typing import Hashable, Optional, Sequence

from .matching import MatchingConfig, match_events, set_iou, spans


def raw_agreement(a: Sequence[Hashable], b: Sequence[Hashable]) -> Optional[float]:
    if len(a) != len(b):
        raise ValueError("paired label sequences differ in length")
    return None if not a else sum(x == y for x, y in zip(a, b)) / len(a)


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> Optional[float]:
    """None when undefined (no items, or expected agreement 1)."""
    po = raw_agreement(a, b)
    if po is None:
        return None
    n = len(a)
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def krippendorff_alpha_nominal(units: Sequence[Sequence[Optional[Hashable]]]) -> Optional[float]:
    """``units``: per unit, the values given by each coder (None = missing). Units with < 2 values are ignored."""
    pairable = [[v for v in u if v is not None] for u in units]
    pairable = [u for u in pairable if len(u) >= 2]
    if not pairable:
        return None
    coincidence: Counter = Counter()
    for u in pairable:
        m = len(u)
        for i, x in enumerate(u):
            for j, y in enumerate(u):
                if i != j:
                    coincidence[(x, y)] += 1 / (m - 1)
    n_c: Counter = Counter()
    for (x, _), w in coincidence.items():
        n_c[x] += w
    n = sum(n_c.values())
    d_o = sum(w for (x, y), w in coincidence.items() if x != y) / n
    d_e = sum(n_c[x] * n_c[y] for x in n_c for y in n_c if x != y) / (n * (n - 1))
    return None if d_e == 0 else 1 - d_o / d_e


def specific_agreement(a: Sequence[Hashable], b: Sequence[Hashable], positive: Hashable) -> Optional[float]:
    """Positive specific agreement for one class: 2·n11 / (2·n11 + n10 + n01)."""
    n11 = sum(x == positive and y == positive for x, y in zip(a, b))
    n10 = sum(x == positive and y != positive for x, y in zip(a, b))
    n01 = sum(x != positive and y == positive for x, y in zip(a, b))
    den = 2 * n11 + n10 + n01
    return None if den == 0 else 2 * n11 / den


def structured_agreement(a, b, config: MatchingConfig = MatchingConfig()) -> dict:
    """Event F1 (symmetric), mean evidence IoU over matched events, and relation F1 on matched endpoints."""
    m = match_events(a, b, config)
    na, nb, k = len(a.events), len(b.events), len(m.pairs)
    ious = [i for _, _, i in m.pairs if i is not None]
    exact = sum(spans(a.event(r)) == spans(b.event(p)) for r, p, i in m.pairs if i is not None)
    mp = m.ref_to_pred
    ra = {(mp.get(r.source), mp.get(r.target), r.kind) for r in a.relations}
    rb = {(r.source, r.target, r.kind) for r in b.relations}
    rel_common = len({x for x in ra if None not in x} & rb)
    return {
        "event_f1": None if na + nb == 0 else 2 * k / (na + nb),
        "matched_events": k, "events_a": na, "events_b": nb,
        "mean_evidence_iou": None if not ious else sum(ious) / len(ious),
        "exact_evidence_rate": None if not ious else exact / len(ious),
        "relation_f1": None if not ra and not rb else 2 * rel_common / (len(ra) + len(rb)),
        "matching_config_digest": m.config_digest,
    }


def evidence_iou(a_event, b_event) -> Optional[float]:
    return set_iou(spans(a_event), spans(b_event))
