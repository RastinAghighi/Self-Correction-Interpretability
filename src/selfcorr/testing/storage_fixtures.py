"""Offline M5 storage fixtures: storage-backed capture runs over the random-weight tiny model, bounded synthetic
tensors, and a crash child for real process-termination tests.

Crash child (``python -m selfcorr.testing.storage_fixtures <store_root> <fault_point> <hit> <writer>``; with writer
``copy`` and two more arguments ``<source_root> <capture_manifest_id>`` it copies/repacks one trace instead): runs one
deterministic storage-backed capture session, then publishes the trace-level records, and terminates the process
with ``os._exit(CRASH_EXIT)`` - no cleanup, no ``finally``, no flush - at the ``hit``-th time the named fault point is
reached. Capture manifests are written next to the store (``<store_root>.manifests/``) before any trace-level
publication, so the parent can exercise recovery and re-publication. The parent recomputes the reference vectors with
the in-memory reference sink (same model, same seeds) and compares bit for bit.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

from ..contracts.common import RecordProvenance
from .capture_fixtures import TEST_PROVENANCE, manifest_for, requests, run_capture, tiny

CRASH_EXIT = 77
CRASH_PROMPTS = ([5, 6, 7], [8, 9, 10, 11])
CRASH_CAP = 6


def storage_config(**over):
    from ..activations.store import CaptureStorageConfig

    data = dict(block_rows=3, shard_max_bytes=4096)
    data.update(over)
    return CaptureStorageConfig(**data)


def capture_config(scope: str = "prompt_and_generated_processed", **kw):
    from ..activations.capture import CaptureConfig
    from .generation_fixtures import capture_policy

    return CaptureConfig(policy=capture_policy(scope=scope, **kw.pop("policy_kw", {})), **kw)


def new_store(root: Path, *, role: str = "primary", faults=None, failure_domain: Optional[str] = None):
    from ..activations.store import LocalActivationStore

    return LocalActivationStore(Path(root), create=True, role=role, faults=faults, failure_domain=failure_domain)


def storage_sink(store, cfg, scfg=None, **kw):
    from ..activations.store import CaptureStorage

    return CaptureStorage(store, scfg or storage_config(), **kw).make_sink(max_vectors=cfg.max_vectors,
                                                                           max_bytes=cfg.max_bytes)


def provenance_model() -> RecordProvenance:
    return RecordProvenance(**TEST_PROVENANCE)


def manifest_sha256(m) -> str:
    from ..activations.store.reader import manifest_sha256 as f

    return f(m)


def stored_run(store, *, prompts: Sequence[Sequence[int]] = CRASH_PROMPTS, cap: int = CRASH_CAP, cfg=None,
               scfg=None, model=None, tok=None, finalize: bool = True, catch: bool = False, eos=None, **sink_kw):
    """One storage-backed capture session (+ trace-level records). Returns (run, sink, manifests, records)."""
    if model is None:
        model, tok = tiny()
    cfg = cfg or capture_config()
    sink = storage_sink(store, cfg, scfg, **sink_kw)
    run = run_capture(model, tok, requests(prompts, cap=cap), config=cfg, sink=sink, catch=catch, eos=eos)
    manifests, records = [], []
    if finalize:
        for o in run.outcomes:
            if o.termination == "error":
                continue
            m = manifest_for(o)
            manifests.append(m)
            records.append(sink.finalize_completed(m, manifest_sha256(m), provenance_model()))
    return run, sink, manifests, records


def reference_run(*, prompts: Sequence[Sequence[int]] = CRASH_PROMPTS, cap: int = CRASH_CAP, cfg=None, model=None,
                  tok=None, eos=None):
    if model is None:
        model, tok = tiny()
    return run_capture(model, tok, requests(prompts, cap=cap), config=cfg or capture_config(), eos=eos)


def reference_vectors(run) -> dict[tuple[str, int, int], object]:
    """(attempt, layer, position) -> in-memory reference vector."""
    out = {}
    for o in run.outcomes:
        c = o.capture
        for L in c.layers:
            for p in c.captured_positions(L).iter_positions():
                out[(o.sequence_id, L, p)] = c.vector(L, p)
    return out


def synthetic_rows(rows: int, hidden: int, dtype: str = "bfloat16", *, kind: str = "normal", seed: int = 0):
    """Bounded synthetic activation rows (never model outputs). Kinds: normal, random_bits, repeated, correlated,
    specials (NaN/Inf/-0.0/subnormals included)."""
    import torch

    g = torch.Generator().manual_seed(seed)
    tdt = getattr(torch, dtype)
    if kind == "random_bits":
        width = torch.empty((), dtype=tdt).element_size()
        ints = torch.randint(0, 256, (rows, hidden * width), generator=g, dtype=torch.uint8)
        return ints.view(tdt).reshape(rows, hidden).clone()
    if kind == "repeated":
        return torch.randn(1, hidden, generator=g).to(tdt).repeat(rows, 1)
    if kind == "correlated":
        base = torch.randn(1, hidden, generator=g)
        return (base + 0.01 * torch.randn(rows, hidden, generator=g)).to(tdt)
    x = torch.randn(rows, hidden, generator=g).to(tdt)
    if kind == "specials":
        flat = x.reshape(-1)
        vals = [float("nan"), float("inf"), float("-inf"), -0.0, 0.0]
        for i, v in enumerate(vals):
            flat[i] = v
        if tdt.is_floating_point:
            flat[len(vals)] = torch.finfo(tdt).tiny / 4             # subnormal
    return x


def reference_tensor_sha256(t) -> str:
    """The pre-O1 row digest exactly as M4/M5 computed it (``.tobytes()`` copy), kept as the test oracle for
    :func:`selfcorr.activations.capture.rows_sha256` / ``tensor_sha256``."""
    import hashlib

    import torch

    return hashlib.sha256(t.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def verified_jobs(n: int, *, rows: int = 8, sizes: Optional[Sequence[int]] = None, hidden: int = 64,
                  dtype: str = "bfloat16", kind: str = "normal", seed: int = 1, session: str = "s",
                  attempt: str = "att_" + "0" * 24, layer: int = 0, start: int = 0, pool=None):
    """``n`` block jobs of one (attempt, layer) over consecutive positions, each with a transferred and verified
    buffer (the state in which the sink submits a block). Returns (jobs, pool, source row tensors per job)."""
    from ..activations.capture import tensor_sha256
    from ..activations.store.transfer import BufferPool, SynchronousTransfer
    from ..activations.store.writer import BlockJob
    from ..contracts.positions import PositionSet
    from ..contracts.reasoning_trace import reasoning_trace_id

    sizes = list(sizes) if sizes is not None else [rows] * n
    pool = pool or BufferPool(max_bytes=256 << 20, max_buffers=max(4, 2 * len(sizes) + 2))
    data = synthetic_rows(sum(sizes), hidden, dtype, kind=kind, seed=seed)
    jobs, sources, pos, off = [], [], start, 0
    for i, r in enumerate(sizes):
        chunk = data[off:off + r].clone()
        shas = [tensor_sha256(x) for x in chunk]
        buf = pool.reserve(chunk.numel() * chunk.element_size())
        buf.own_sources([((session, attempt, "natural", layer, pos + j), chunk[j], shas[j]) for j in range(r)])
        buf.begin_transfer(SynchronousTransfer())
        buf.complete_transfer()
        buf.release_sources()
        jobs.append(BlockJob(job_id=f"{attempt[-4:]}L{layer}j{i}", session_id=session, attempt_id=attempt,
                             capture_manifest_id="cap_" + attempt[-24:], trace_id=reasoning_trace_id(attempt),
                             layer=layer, positions=PositionSet.span(pos, pos + r), source_forwards=[0], buffer=buf,
                             logical_dtype=dtype, hidden_size=hidden, logical_sha256="", row_sha256=shas,
                             transferred=True))
        sources.append(chunk)
        pos += r
        off += r
    return jobs, pool, sources


def _crash_child(argv: list[str]) -> int:
    from ..activations.store import FaultPoints

    root, point, hit, writer = Path(argv[0]), argv[1], int(argv[2]), argv[3]
    count = {"n": 0}

    def crash(**_ctx):
        count["n"] += 1
        if count["n"] == hit:
            os._exit(CRASH_EXIT)                     # no cleanup: a real process termination

    from ..activations.store import LocalActivationStore

    store = LocalActivationStore(root, faults=FaultPoints({point: crash}))
    if writer == "copy":                             # interrupt a verified copy/repack INTO ``root``
        from ..activations.store.copying import verified_copy

        src = LocalActivationStore(Path(argv[4]))
        verified_copy(src, store, argv[5], provenance=provenance_model(), block_rows=2)
        return 0
    model, tok = tiny()
    cfg = capture_config()
    mode, _, sync_mode = writer.partition(":")          # "sync", "async", or e.g. "sync:group_commit" (M5-P2)
    extra = dict(sync_mode=sync_mode, sync_group_blocks=4) if sync_mode else {}
    sink = storage_sink(store, cfg, storage_config(writer=mode, **extra))
    run = run_capture(model, tok, requests(CRASH_PROMPTS, cap=CRASH_CAP), config=cfg, sink=sink)
    mdir = Path(str(root) + ".manifests")
    mdir.mkdir(exist_ok=True)
    manifests = [manifest_for(o) for o in run.outcomes]
    for m in manifests:
        (mdir / f"{m.capture_manifest_id}.json").write_text(json.dumps(m.to_dict()), encoding="utf-8")
    for m in manifests:
        sink.finalize_completed(m, manifest_sha256(m), provenance_model())
    return 0


if __name__ == "__main__":                            # pragma: no cover - exercised through subprocess tests
    sys.exit(_crash_child(sys.argv[1:]))
