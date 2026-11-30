"""Seeded sampling for human annotation with three distinct purposes (D-114).

1. ``natural_distribution``: probability sampling (simple or stratified random sampling without replacement)
   from an explicit frame. Every item gets its inclusion probability ``n/N`` or ``n_h/N_h``, computed relative to
   the frame *after* excluded groups are removed (the frame size and digest are recorded).
2. ``rare_event_enrichment``: quota selection from screening candidates for a challenge set. This is a
   non-probability sample: no inclusion probability is recorded (none is defined), only the selection reasons.
3. ``active_development``: ranking by judge disagreement (optionally diversified with an embedding model) for judge
   development. Non-probability; its problem groups must never enter acceptance data
   (:func:`check_sample_isolation`).

Randomness is a deterministic function of ``(seed, unit_id)`` (SHA-256 order), so samples are reproducible across
platforms. One sample never mixes natural, intervention and external sources.
"""

from __future__ import annotations

import hashlib
from typing import Callable, Iterable, Mapping, Optional, Sequence

from pydantic import Field

from ..contracts.base import ContractModel
from ..contracts.common import RecordProvenance
from ..contracts.human_validation import CandidateScreening, SampleSet
from ..contracts.reasoning_source import SourceKind
from ..errors import ConfigError, LeakageError
from ..storage.ids import artifact_id, content_digest
from .screening import disagreement_score


class SamplingUnit(ContractModel):
    unit_id: str = Field(min_length=1)
    problem_id: Optional[str] = None
    group_id: str = Field(min_length=1)
    source_kind: SourceKind
    stratum: Optional[str] = None


def seeded_order(seed: int, ids: Iterable[str]) -> list[str]:
    return sorted(ids, key=lambda i: (hashlib.sha256(f"{seed}:{i}".encode("utf-8")).hexdigest(), i))


def _excluded(exclude_groups: Iterable[str]) -> tuple[set[str], Optional[str]]:
    groups = set(exclude_groups)
    return groups, (content_digest(sorted(groups)) if groups else None)


def _finish(purpose: str, design: str, seed: int, frame: Sequence[str], items: list[dict], provenance: RecordProvenance,
            excluded: set[str], ex_digest: Optional[str], **extra) -> SampleSet:
    frame_digest = content_digest(sorted(frame))
    sid = artifact_id("sample_set", {"purpose": purpose, "design": design, "seed": seed, "frame": frame_digest,
                                     "excluded": ex_digest, "extra": {k: v for k, v in extra.items() if k != "diversity_embedder"},
                                     "embedder": extra.get("diversity_embedder")})
    return SampleSet.model_validate({
        "sample_id": sid, "purpose": purpose, "design": design, "seed": seed, "frame_size": len(frame),
        "frame_digest": frame_digest, "excluded_groups_digest": ex_digest, "excluded_group_count": len(excluded),
        "items": items, "provenance": provenance.model_dump(mode="json"), **extra})


def probability_sample(units: Sequence[SamplingUnit], *, seed: int, provenance: RecordProvenance,
                       n: Optional[int] = None, per_stratum: Optional[Mapping[str, int]] = None,
                       exclude_groups: Iterable[str] = ()) -> SampleSet:
    if (n is None) == (per_stratum is None):
        raise ConfigError("give exactly one of n (simple random) or per_stratum (stratified random)")
    excluded, ex_digest = _excluded(exclude_groups)
    frame = [u for u in units if u.group_id not in excluded]
    if len({u.unit_id for u in frame}) != len(frame):
        raise ConfigError("the sampling frame lists a unit twice")
    if len({u.source_kind for u in frame}) > 1:
        raise ConfigError("a natural-distribution frame must not mix source kinds")
    by_id = {u.unit_id: u for u in frame}
    items = []
    if n is not None:
        if n > len(frame):
            raise ConfigError(f"sample size {n} exceeds the frame size {len(frame)}")
        chosen = seeded_order(seed, by_id)[:n]
        p = n / len(frame) if frame else None
        for rank, uid in enumerate(chosen):
            u = by_id[uid]
            items.append({"unit_id": uid, "problem_id": u.problem_id, "group_id": u.group_id,
                          "source_kind": u.source_kind, "stratum": u.stratum, "inclusion_probability": p,
                          "selection_reasons": ["simple_random"], "rank": rank})
        return _finish("natural_distribution", "simple_random", seed, list(by_id), items, provenance, excluded, ex_digest)
    strata: dict[str, list[str]] = {}
    for u in frame:
        if u.stratum is None:
            raise ConfigError(f"unit {u.unit_id} has no stratum")
        strata.setdefault(u.stratum, []).append(u.unit_id)
    unknown = set(per_stratum) - set(strata)  # type: ignore[arg-type]
    if unknown:
        raise ConfigError(f"strata {sorted(unknown)} are empty in the frame")
    rank = 0
    sizes, frames = {}, {}
    for h in sorted(per_stratum):  # type: ignore[arg-type]
        n_h, ids = per_stratum[h], strata[h]  # type: ignore[index]
        if n_h > len(ids):
            raise ConfigError(f"stratum {h!r}: sample size {n_h} exceeds its frame size {len(ids)}")
        sizes[h], frames[h] = n_h, len(ids)
        for uid in seeded_order(seed, [f"{h}|{i}" for i in ids])[:n_h]:
            uid = uid.split("|", 1)[1]
            u = by_id[uid]
            items.append({"unit_id": uid, "problem_id": u.problem_id, "group_id": u.group_id,
                          "source_kind": u.source_kind, "stratum": h, "inclusion_probability": n_h / len(ids),
                          "selection_reasons": [f"stratified_random:{h}"], "rank": rank})
            rank += 1
    frames.update({h: len(ids) for h, ids in strata.items() if h not in frames})
    return _finish("natural_distribution", "stratified_random", seed, list(by_id), items, provenance, excluded,
                   ex_digest, stratum_frame_sizes=frames, stratum_sample_sizes=sizes)


def _check_screenings(screenings: Sequence[CandidateScreening]) -> None:
    if len({s.source_kind for s in screenings}) > 1:
        raise ConfigError("one sample never mixes natural and intervention traces")
    missing = [s.trace_id for s in screenings if not s.group_id]
    if missing:
        raise ConfigError(f"traces without problem-group identity cannot be sampled: {missing[:3]}")


def enrichment_sample(screenings: Sequence[CandidateScreening], *, per_category: Mapping[str, int], seed: int,
                      provenance: RecordProvenance, exclude_groups: Iterable[str] = ()) -> SampleSet:
    """Rare-event challenge set: up to ``per_category[c]`` traces flagged with candidate category ``c``. A trace is
    selected at most once (categories in the given order). Shortfalls are kept visible in the selection reasons of
    the sample (``stratum_sample_sizes`` holds what was actually found)."""
    _check_screenings(screenings)
    excluded, ex_digest = _excluded(exclude_groups)
    frame = [s for s in screenings if s.group_id not in excluded]
    by_trace = {s.trace_id: s for s in frame}
    taken: set[str] = set()
    items, sizes = [], {}
    for cat, quota in per_category.items():
        flagged = [t for t, s in by_trace.items() if any(c.category == cat for c in s.candidates)]
        got = 0
        for t in seeded_order(seed, flagged):
            if got >= quota:
                break
            if t in taken:
                continue
            s = by_trace[t]
            c = next(c for c in s.candidates if c.category == cat)
            items.append({"unit_id": t, "problem_id": s.problem_id, "group_id": s.group_id,
                          "source_kind": s.source_kind, "stratum": cat, "inclusion_probability": None,
                          "selection_reasons": [f"candidate:{cat}", f"screening:{s.screening_id}",
                                                *[f"signal:{x}" for x in c.signal_ids], *[f"via:{v}" for v in c.sources]],
                          "rank": len(items)})
            taken.add(t)
            got += 1
        sizes[cat] = got
    return _finish("rare_event_enrichment", "enrichment", seed, list(by_trace), items, provenance, excluded, ex_digest,
                   stratum_sample_sizes=sizes)


Embedder = Callable[[Sequence[str]], Sequence[Sequence[float]]]


def active_sample(screenings: Sequence[CandidateScreening], *, n: int, seed: int, provenance: RecordProvenance,
                  exclude_groups: Iterable[str] = (), score: Callable[[CandidateScreening], float] = disagreement_score,
                  texts: Optional[Mapping[str, str]] = None, embedder: Optional[object] = None,
                  pool_factor: int = 4) -> SampleSet:
    """Judge-development sample: highest ``score`` first (seeded tie-break). With ``embedder`` (anything with
    ``encode(texts)`` and ``spec()``, e.g. the dedup embedders) and ``texts`` (trace id -> text), the top
    ``pool_factor * n`` are diversified by greedy max-min cosine distance."""
    _check_screenings(screenings)
    excluded, ex_digest = _excluded(exclude_groups)
    frame = {s.trace_id: s for s in screenings if s.group_id not in excluded}
    order = {t: i for i, t in enumerate(seeded_order(seed, frame))}
    ranked = sorted(frame, key=lambda t: (-score(frame[t]), order[t]))
    design, extra = "active_ranked", {}
    if embedder is not None:
        if texts is None:
            raise ConfigError("diversity selection needs the trace texts")
        pool = ranked[: max(n, pool_factor * n)]
        vecs = [list(map(float, v)) for v in embedder.encode([texts[t] for t in pool])]  # type: ignore[attr-defined]
        chosen = [0] if pool else []
        best = [1.0 - sum(a * b for a, b in zip(vecs[i], vecs[0])) for i in range(len(pool))] if pool else []
        while len(chosen) < min(n, len(pool)):
            nxt = max((i for i in range(len(pool)) if i not in chosen), key=lambda i: (best[i], -i))
            chosen.append(nxt)
            best = [min(best[i], 1.0 - sum(a * b for a, b in zip(vecs[i], vecs[nxt]))) for i in range(len(pool))]
        ranked = [pool[i] for i in chosen]
        design, extra = "active_diverse", {"diversity_embedder": dict(embedder.spec())}  # type: ignore[attr-defined]
    items = []
    for rank, t in enumerate(ranked[:n]):
        s = frame[t]
        items.append({"unit_id": t, "problem_id": s.problem_id, "group_id": s.group_id, "source_kind": s.source_kind,
                      "stratum": None, "inclusion_probability": None,
                      "selection_reasons": [f"active:score={score(s):.6f}", f"screening:{s.screening_id}"]
                      + (["active:diversity"] if design == "active_diverse" else []), "rank": rank})
    return _finish("active_development", design, seed, list(frame), items, provenance, excluded, ex_digest, **extra)


def sample_groups(sets: Iterable[SampleSet]) -> set[str]:
    return {it.group_id for s in sets for it in s.items}


def check_sample_isolation(acceptance: Sequence[SampleSet], development: Sequence[SampleSet]) -> None:
    """Active-development (and any other development) samples share neither units nor problem groups with
    acceptance samples."""
    bad = [s.sample_id for s in acceptance if s.purpose == "active_development"]
    if bad:
        raise LeakageError(f"active-development samples cannot serve as acceptance data: {bad}")
    acc_units = {it.unit_id for s in acceptance for it in s.items}
    dev_units = {it.unit_id for s in development for it in s.items}
    shared_groups = sample_groups(acceptance) & sample_groups(development)
    if acc_units & dev_units or shared_groups:
        raise LeakageError(f"development and acceptance samples overlap: units {sorted(acc_units & dev_units)[:3]}, "
                           f"groups {sorted(shared_groups)[:3]}")
