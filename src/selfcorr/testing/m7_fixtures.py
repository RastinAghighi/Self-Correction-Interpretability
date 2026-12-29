"""M7 offline fixtures (test namespace only; never scientific evidence).

* :func:`real_world` - the REAL offline chain on a random-weight tiny CPU model: original capture during generation
  (M4), transactional storage (M5), streaming verification checkpoints, scripted-judge annotation with an authoritative
  fixture selection, prefix-only anchor sets, task eligibility, lifecycle exposure and frozen research populations
  (M6). Random-weight text has no semantic content: the scripted judge marks one printable substring of each trace as
  a committed (censored) error so that P2 has both classes. This exercises the evidence boundaries only; it says
  nothing about pretrained-model behaviour.
* :class:`VirtualRetriever` - a retriever-compatible source of DETERMINISTIC synthetic vectors computed on demand (for
  controlled statistics, constant / near-constant dimensions and scale checks without materializing a corpus).
* :func:`synthetic_observation_set` - a hand-built observation set over synthetic references (unit tests only).
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Mapping, Optional, Sequence

from . import generation_fixtures as gf
from . import m6_fixtures as mf

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
PROV = mf.PROV
LABEL_CFG = {"derivation_version": "probe-label-derivation-v2", "anchors": {"kind": "segment_end"},
             "tasks": [{"task": "P2"}], "include_incomplete_traces": True}
SCOPES = ("primary", "auxiliary_partial")


def judge_replies(subjects) -> dict:
    """One committed (censored) original error at the LAST printable run of each trace's text (scripted)."""
    from ..annotation.segmentation import segment_text
    from .annotation_fixtures import ev, judge_json, q, rel

    out = {}
    for s in subjects:
        t = s.generated_text
        runs = list(re.finditer(r"[A-Za-z0-9]+", t))
        if not runs:
            out[s.trace_id] = judge_json()
            continue
        m = runs[-1]
        sid = next(x.segment_id for x in segment_text(t) if x.char_start <= m.start() < x.char_end)
        out[s.trace_id] = judge_json([ev("e1", "original_error", q(sid, m.group(0))),
                                      ev("o1", "censored", q(sid, m.group(0)))], [rel("o1", "e1", "outcome_of")])
    return out


def real_world(root: Path, tok, *, max_new_tokens: int = 12, block_rows: int = 4, intervals: Optional[Mapping] = None,
               n: Optional[int] = None, required_layers: Optional[Sequence[int]] = None,
               subsets: Optional[Mapping] = None, pool=None, exposure=None, eos_token_id=None):
    """The real offline chain (see the module docstring). ``intervals`` maps assignment index -> fixed anchor interval
    (default: every processed token) to give traces different eligible-position counts. ``subsets`` maps assignment
    index -> {layer: generated positions or None (all processed)}: that trace's availability is established by a
    REAL source-linked retained subset (M5 ``subset_copy`` into a separate ``retention_subset`` store, verified
    against its source) instead of the full original, giving controlled per-layer availability differences.
    ``required_layers`` is the eligibility layer requirement (default: every captured layer). ``pool`` (M8): a validated
    pool already published under ``root/pool`` (default: the fixture pool), with its lifecycle ``exposure``.
    ``eos_token_id`` (CI-1): see :func:`~.m6_fixtures.captured_collection`."""
    from ..activations.store import LocalActivationStore
    from ..activations.store.reader import ActivationReader
    from ..activations.store.streaming_verify import verify_surviving_copy
    from ..activations.store.subset import subset_copy
    from ..contracts.positions import PositionSet
    from ..contracts.retention_obligations import LayerScope
    from ..annotation.causal_boundaries import every_token_anchor_set, fixed_interval_anchor_set
    from ..annotation.judges import ScriptedJudgeBackend
    from ..annotation.labels import load_label_config
    from ..annotation.pipeline import AnnotationContext
    from ..annotation.revised import (AnnotationHistoryStore, AnnotationItem, accepted_subject, annotate_accepted,
                                      select_authoritative, selected_binding)
    from ..research.eligibility import task_eligibility
    from ..research.populations import natural_population
    from .annotation_fixtures import MOCK_CORRECT, run_config

    root = Path(root)
    pool = pool or gf.fixture_pool(root / "pool")
    env, store, act, asg, rep = mf.captured_collection(root, pool, tok, max_new_tokens=max_new_tokens,
                                                       block_rows=block_rows, n=n, eos_token_id=eos_token_id)
    subs = [accepted_subject(store, a, pool, render=env.render) for a in asg]
    by_trace = {s.trace_id: s for s in subs}
    recs = {s.trace_id: mf.storage_record_for(store, act, a) for s, a in zip(subs, asg)}
    mans = {t: store.read_capture_manifest(r.capture_manifest_id)[0] for t, r in recs.items()}
    hist = AnnotationHistoryStore(root / "hist")
    annotate_accepted(hist, [AnnotationItem(s, AnnotationContext(s.problem_text, MOCK_CORRECT)) for s in subs],
                      config=run_config(), provenance=PROV, adapter=mf.adapter_for(tok),
                      backend=ScriptedJudgeBackend(judge_replies(subs)))
    sel = select_authoritative(hist, [s.trace_id for s in subs], acceptance=mf.FIXTURE_ACCEPTANCE, release_label="m7",
                               provenance=PROV)
    vers = {t: verify_surviving_copy(act, r.capture_manifest_id, verified_by="m7-fixture", at=T0)
            for t, r in recs.items()}
    stores = {t: act for t in recs}
    sub_store = None
    for i, layers in (subsets or {}).items():
        s = subs[i]
        r = recs[s.trace_id]
        if sub_store is None:
            sub_store = LocalActivationStore(root / "subset", create=True, role="retention_subset",
                                             failure_domain="local-test-disk-C")
        P = r.prompt_token_count
        scope = [LayerScope(layer=int(L), positions=PositionSet.span(P, P + r.processed_generated_tokens)
                            if g is None else PositionSet.of([P + q for q in g])) for L, g in sorted(layers.items())]
        subset_copy(act, sub_store, r.capture_manifest_id, scope, provenance=PROV, verified_by="m7-fixture")
        srec = ActivationReader(sub_store, strict=True).record(r.capture_manifest_id)
        vers[s.trace_id] = verify_surviving_copy(sub_store, r.capture_manifest_id, verified_by="m7-fixture",
                                                 expected=srec, source_store=act, at=T0)
        stores[s.trace_id] = sub_store
    anchors, eligs = {}, {}
    cfg = load_label_config(LABEL_CFG)
    for i, s in enumerate(subs):
        k = (intervals or {}).get(i)
        a = (every_token_anchor_set(s, trace_sha256=s.revised_subject.trace_sha256) if not k else
             fixed_interval_anchor_set(s, trace_sha256=s.revised_subject.trace_sha256, interval=k))
        anchors[s.trace_id] = a
        r = recs[s.trace_id]
        eligs[s.trace_id] = task_eligibility(subject=s, anchor_set=a, label_config=cfg, provenance=PROV,
                                             **selected_binding(hist, sel, s.trace_id), storage_record=r,
                                             verification=vers[s.trace_id],
                                             required_layers=list(required_layers) if required_layers
                                             else [x.layer for x in r.layers])
    hist.close()
    rm = mf.role_manifest(root / "pool")
    ex = exposure or mf.fixture_exposure(root / "pool")

    def pop(kind, role, task="P2"):
        es = [e for e in eligs.values() if e.research_role == role]
        return natural_population(kind, es, task=task, role_manifest_id=rm.manifest_id,
                                  dedup_release_id=rm.dedup_release_id, provenance=PROV, lifecycle_exposure=ex,
                                  scopes=SCOPES, frozen_at=T0)

    return SimpleNamespace(root=root, pool=pool, env=env, store=store, act=act, asg=asg, subs=subs, by_trace=by_trace,
                           recs=recs, mans=mans, sel=sel, vers=vers, anchors=anchors, eligs=eligs, role_manifest=rm,
                           exposure=ex, pop=pop, tok=tok, stores=stores, subset_store=sub_store)


def observations_for(world, population):
    from ..downstream.observations import build_observation_set

    return build_observation_set(population, world.eligs.values(), anchor_sets=world.anchors,
                                 subjects=world.by_trace, provenance=PROV)


def representation(world, layers, **kw):
    from ..downstream.representation import representation_from_capture

    t = next(iter(world.recs))
    return representation_from_capture(world.mans[t], world.recs[t], layers, **kw)


def bindings(world, traces=None, *, store=None, verifications=None, manifests=None, strict: bool = True):
    from ..downstream.retrieval import bind_source

    vs = verifications or world.vers
    ms = manifests or world.mans
    return {t: bind_source(store or world.stores[t], world.recs[t].capture_manifest_id, verification=vs[t],
                           manifest=ms[t], strict=strict) for t in (traces or world.recs)}


# ------------------------------------------------------------------------------------------------ virtual data


class VirtualRetriever:
    """Retriever-compatible synthetic source: ``value(trace_id, generated_position) -> [layers, hidden]`` tensor
    computed on demand (no corpus is materialized). Unavailable references raise like a strict retriever."""

    def __init__(self, rep, value: Callable, *, unavailable: Sequence = ()):
        from ..activations.store.encoding import ELEMENT_BYTES
        from ..downstream.retrieval import RetrievalCounters

        self.rep, self.value, self.unavailable = rep, value, set(unavailable)
        self.width = ELEMENT_BYTES[rep.source_dtype]
        self.counters = RetrievalCounters()
        self.peak_batch_bytes = 0

    def fetch(self, requests):
        import torch

        from ..downstream.retrieval import FetchResult, StrictRetrievalRefused

        bad = {(r.key, L): "unavailable" for r in requests if (r.trace_id, r.generated_position) in self.unavailable
               for L in self.rep.layers}
        if bad:
            raise StrictRetrievalRefused(f"{len(bad)} unavailable", bad)
        x = torch.stack([self.value(r.trace_id, r.generated_position) for r in requests]) if requests else None
        if x is not None and self.rep.computation_dtype not in ("native", self.rep.source_dtype):
            x = x.to(getattr(torch, self.rep.computation_dtype))      # M7.1: explicit conversion like the retriever
        nb = 0 if x is None else x.numel() * x.element_size()
        self.peak_batch_bytes = max(self.peak_batch_bytes, nb)
        self.counters.requests += len(requests)
        self.counters.requested_coordinates += len(requests) * len(self.rep.layers)
        self.counters.retrieved_coordinates += len(requests) * len(self.rep.layers)
        self.counters.requested_logical_bytes += nb
        self.counters.peak_live_payload_bytes = max(self.counters.peak_live_payload_bytes, nb)
        return FetchResult(keys=[r.key for r in requests], layers=tuple(self.rep.layers), x=x)


class PayloadProbe:
    """Independent, alias-aware tensor-payload measurement around a retriever's block reads (M7.3, D-321).

    Every tensor storage allocated while the probe is active is registered from OUTSIDE the retriever (a torch dispatch
    mode sees each operation's outputs; the wrapped ``read_block`` contributes each decoded block) and held only by a
    weak storage reference: views and aliases share one storage and count once, clones count separately, and a storage
    kept alive by a single row view still counts. ``peak`` is the largest sum of simultaneously live storage bytes; no
    production counter or formula is used. ``reads`` lists, per block read, which EARLIER decoded blocks were still
    alive when the read started, split into declared-cache-owned and other (unintended) owners. Byte buffers inside
    the M5 reader (encoded bytes, decode temporaries) are not observed. No garbage collection is forced."""

    def __init__(self, retriever):
        from torch.utils._python_dispatch import TorchDispatchMode

        self.ret, self.live, self.blocks = retriever, {}, []
        self.peak, self.reads, self._suspended = 0, [], False
        probe = self

        class Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                if not probe._suspended:
                    probe.see(out)
                return out

        self._mode = Mode()
        for b in {id(b.reader): b for b in retriever.bindings.values()}.values():
            b.reader.read_block = self._wrap(b.reader.read_block)

    def see(self, out) -> None:
        import torch
        from torch.multiprocessing.reductions import StorageWeakRef

        for t in out if isinstance(out, (list, tuple)) else (out,):
            if isinstance(t, torch.Tensor):
                ref = StorageWeakRef(t.untyped_storage())
                self.live.setdefault(ref.cdata, (ref, t.untyped_storage().nbytes()))
        self.peak = max(self.peak, self.live_bytes())

    def live_bytes(self) -> int:
        self.live = {k: v for k, v in self.live.items() if not v[0].expired()}
        return sum(n for _, n in self.live.values())

    def _wrap(self, inner):
        import weakref

        from torch.multiprocessing.reductions import StorageWeakRef

        def read_block(cap, block_id):
            cached = {StorageWeakRef(rows.untyped_storage()).cdata for rows, _n in self.ret._cache.values()}
            alive = [(name, ref.cdata in cached, obj() is not None) for name, ref, obj in self.blocks
                     if not ref.expired()]
            self.reads.append({"block": block_id, "live_before": self.live_bytes(),
                               "cache_owned": [n for n, c, _ in alive if c],
                               "unintended": [n for n, c, _ in alive if not c],
                               "unintended_only_through_a_view": [n for n, c, o in alive if not c and not o]})
            self._suspended = True
            try:
                rows = inner(cap, block_id)
            finally:
                self._suspended = False
            self.blocks.append((block_id, StorageWeakRef(rows.untyped_storage()), weakref.ref(rows)))
            self.see(rows)
            return rows
        return read_block

    def __enter__(self):
        self._mode.__enter__()
        return self

    def __exit__(self, *exc):
        return self._mode.__exit__(*exc)


def synthetic_representation(*, hidden: int = 3, layers=(0,), num_layers: int = 4, dtype: str = "float32"):
    from ..downstream.representation import RepresentationSpec

    return RepresentationSpec(model_id="synthetic", num_layers=num_layers, hidden_size=hidden, layers=tuple(layers),
                              combination="single_layer" if len(layers) == 1 else "ordered_stack",
                              source_dtype=dtype)


def _hex(s: str, n: int = 24) -> str:
    import hashlib

    return hashlib.sha256(s.encode()).hexdigest()[:n]


def synthetic_observation_set(traces: Mapping[str, Sequence], *, role: str = "training",
                              kind: str = "trace_balanced_training", task: str = "P2", prompt: int = 5,
                              processed: int = 1000, tag: str = "syn"):
    """Hand-built observation set: ``traces[name] = [(generated_position, label), ...]`` (unit tests only)."""
    from ..downstream.observations import (AuditMetadata, Covariate, ObservationSet, ScientificObservation,
                                           membership_digest, observation_id, observation_set_id_of,
                                           observations_digest)

    pop = "rpop_" + _hex(f"{tag}-pop")
    obs, meta = [], []
    for name, items in traces.items():
        tid = "rtrace_" + _hex(name)
        for p, y in items:
            d = dict(trace_id=tid, trace_sha256=_hex(name, 64), attempt_id="att_" + _hex(name),
                     canonical_question_id=f"cq_{_hex(name)}", leakage_group_id=f"lgrp_{_hex(name)}",
                     research_role=role, population_id=pop, eligibility_id="telig_" + _hex(name + tag),
                     annotation_selection_id="annsel_" + _hex(tag), annotation_version_id="annver_" + _hex(name),
                     annotation_sha256=_hex(name + "a", 64), task=task, horizon_tokens=None,
                     anchor_set_id="anchset_" + _hex(name), anchor_selector="every_token/every-processed-token/v1",
                     termination_convention="natural-termination-convention/v1-provisional", generated_position=p,
                     prompt_token_count=prompt, full_sequence_position=prompt + p,
                     processed_generated_tokens=processed, label=y, label_state="positive" if y else "negative",
                     capture_manifest_id="cap_" + _hex(name), storage_record_id="astor_" + _hex(name),
                     verification_id="cverif_" + _hex(name), logical_content_sha256=_hex(name + "l", 64),
                     availability_basis="synthetic_fixture")
            o = ScientificObservation(observation_id=observation_id(d), **d)
            obs.append(o)
            meta.append(AuditMetadata(observation_id=o.observation_id, covariates=[
                Covariate(name="prefix_position", value=p, availability="prefix", source="synthetic"),
                Covariate(name="trajectory_length", value=processed, availability="retrospective",
                          source="synthetic")]))
    order = sorted(range(len(obs)), key=lambda i: (obs[i].trace_id, obs[i].generated_position))
    obs, meta = [obs[i] for i in order], [meta[i] for i in order]
    data = dict(population_id=pop, population_kind=kind, population_membership_sha256=_hex(tag + "m", 64),
                role_manifest_id="rolemf_" + _hex(tag), annotation_selection_id="annsel_" + _hex(tag), task=task,
                horizon_tokens=None, termination_convention="natural-termination-convention/v1-provisional",
                observations=obs, membership_sha256=membership_digest([o.observation_id for o in obs]),
                observations_sha256=observations_digest(obs), metadata=meta,
                counts={"observations": len(obs), "positives": sum(o.label for o in obs)}, exclusions={})
    return ObservationSet(observation_set_id=observation_set_id_of(data), provenance=PROV, **data)


# ------------------------------------------------------------------------------------------------ M7.1 P1-P5 world
TASK_CFG = {"derivation_version": "probe-label-derivation-v2", "anchors": {"kind": "segment_end"},
            "tasks": [{"task": "P1", "horizons_tokens": [64]}, {"task": "P2"},
                      {"task": "P3", "horizons_tokens": [64], "include_suspicion": False},
                      {"task": "P4", "horizons_tokens": [64]}, {"task": "P5", "horizons_tokens": [64]}],
            "include_incomplete_traces": True}
TASKS = (("P1", 64), ("P2", None), ("P3", 64), ("P4", 64), ("P5", 64))


def scripted_task_world(root: Path, tok, *, layers: Sequence[int] = (0, 2)):
    """M7.1 (C7): the M6 SCRIPTED multi-task chain - scripted reasoning texts with an error, recognition and repair,
    scripted-judge annotation with an authoritative fixture selection, PREFIX-ONLY causal-boundary anchors and P1-P5
    task eligibility - for observation-set, population and diagnostic coverage of every task. The scripted
    generator captures no activations: availability is the synthetic M6 stand-in (``synthetic_fixture`` method,
    which never authorizes a read), so this world is used for statistics metadata and diagnostics, never retrieval."""
    from ..annotation.causal_boundaries import causal_boundary_anchor_set
    from ..annotation.judges import ScriptedJudgeBackend
    from ..annotation.labels import load_label_config
    from ..annotation.pipeline import AnnotationContext
    from ..annotation.revised import (AnnotationHistoryStore, AnnotationItem, accepted_subject, annotate_accepted,
                                      select_authoritative, selected_binding)
    from ..contracts.positions import PositionSet
    from ..generation.natural import run_collection
    from ..research.eligibility import task_eligibility
    from ..research.populations import natural_population
    from .annotation_fixtures import MOCK_CORRECT, judge_json, run_config

    root = Path(root)
    pool = gf.fixture_pool(root / "pool")
    auth, env, ex, store, asg = mf.scripted_collection(root / "auth", pool, tok, protocol_id="m71")
    if run_collection(store, env, asg).accepted != len(asg):
        raise RuntimeError("scripted collection did not accept every assignment")
    ad = mf.adapter_for(tok)
    subs = [accepted_subject(store, a, pool, render=env.render) for a in asg]
    by_trace = {s.trace_id: s for s in subs}
    hist = AnnotationHistoryStore(root / "ann")
    evs, rels = mf.correction_events()
    backend = ScriptedJudgeBackend({s.trace_id: judge_json(evs, rels) if mf.TEXT_CORRECTION in s.generated_text
                                    else judge_json() for s in subs})
    annotate_accepted(hist, [AnnotationItem(s, AnnotationContext(s.problem_text, MOCK_CORRECT)) for s in subs],
                      config=run_config(), backend=backend, provenance=PROV, adapter=ad)
    sel = select_authoritative(hist, [s.trace_id for s in subs], acceptance=mf.FIXTURE_ACCEPTANCE,
                               release_label="m71", provenance=PROV)
    cfg = load_label_config(TASK_CFG)
    anchors, eligs = {}, {}
    for i, s in enumerate(subs):
        anchors[s.trace_id] = causal_boundary_anchor_set(s, trace_sha256=s.revised_subject.trace_sha256, adapter=ad)
        P = len(s.prompt_token_ids)
        av = mf.Availability(s.trace_id, {L: PositionSet.span(P, P + s.processed_generated_tokens) for L in layers},
                             storage_record_id="astor_" + f"{i:024x}")
        eligs[s.trace_id] = task_eligibility(subject=s, anchor_set=anchors[s.trace_id], label_config=cfg,
                                             provenance=PROV, **selected_binding(hist, sel, s.trace_id),
                                             storage_record=av.storage_record(s), verification=av.verification(s),
                                             required_layers=list(layers))
    hist.close()
    rm = mf.role_manifest(root / "pool")
    ex_ = mf.fixture_exposure(root / "pool")

    def pop(kind, role, task, horizon=None):
        es = [e for e in eligs.values() if e.research_role == role]
        return natural_population(kind, es, task=task, horizon=horizon, role_manifest_id=rm.manifest_id,
                                  dedup_release_id=rm.dedup_release_id, provenance=PROV, lifecycle_exposure=ex_,
                                  scopes=SCOPES, frozen_at=T0)

    return SimpleNamespace(root=root, pool=pool, subs=subs, by_trace=by_trace, anchors=anchors, eligs=eligs, pop=pop,
                           sel=sel, asg=asg)
