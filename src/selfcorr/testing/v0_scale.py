"""Time, peak memory and disk use of the V0 pipeline on synthetic questions of any number (GD-I2). One process, real databases, files and release.

    python -m selfcorr.testing.v0_scale FAMILIES PROTECTED OUT

The numbers describe this computer, the scripted embedder and invented questions. They say nothing about BGE-M3, a GPU, a provider or real mathematics."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

from ..activations.store.benchmark import peak_working_set_bytes
from ..dedup.v0 import processing as P
from ..dedup.v0 import release as R
from ..dedup.v0.pipeline import Run, outside_repository
from . import v0_world as W

NOW = "2026-12-28T00:00:00+00:00"


def measure(families: int, protected: int, out: Path) -> dict:
    out = outside_repository(out)
    out.mkdir(parents=True)
    steps: dict[str, dict] = {}

    def step(name: str, work: Callable[[], Any]) -> Any:
        start = time.perf_counter()
        result = work()
        steps[name] = {"seconds": round(time.perf_counter() - start, 2), "peak_memory_mb_so_far": round((peak_working_set_bytes() or 0) / 2**20)}
        print(f"[scale] {name}: {steps[name]}", file=sys.stderr, flush=True)
        return result

    items = W.population(families, protected)
    inventory = step("inventory", lambda: W.write_inventory(out / "i", items))
    cfg = W.config(embedding={"shard_rows": 4096, "batch_size": 256}, search={"query_block": 512, "reference_block": 4096},
                   verification={"batch": {"version": "fake-1", "basis": "synthetic", "max_requests": 20000, "max_file_bytes": 200_000_000, "characters_per_token": 3.0}})
    with Run(out / "r", inventory, cfg, create=True) as r, P.Evidence(out / "ev" / "e.sqlite") as ev:
        step("records", lambda: r.records(W.source(items)))
        step("embed", lambda: r.embed(W.FamilyEmbedder()))
        for name in ("search", "recover", "lexical", "pairs"):
            step(name, getattr(r, name))
        v, provider = r.verification(ev, W.permission(), campaign="scale-1"), W.FakeProvider(out / "p")

        def verify() -> dict:
            for name in ("small", "middle", "large"):
                for m in v.prepare(name)["manifests"]:
                    batch = v.submit(m, provider, authorization=P.SubmissionAuthorization(manifest=m, synthetic_test=True))["id"]
                    provider.finish()
                    v.inspect(provider)
                    v.import_results(batch, provider.results(batch))
            return v.resolve()["detail"]["outcomes"]

        outcomes = step("verification", verify)
        d = step("group", lambda: r.group(None, created_at=NOW))["detail"]["diagnostics"]
        release = step("release", lambda: r.release(out / "pub", created_at=NOW))
        step("validate again", lambda: R.load(release.directory, inventory=inventory))
        step("verify every stage", r.state.verify)
    size = lambda p: round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 2**20, 1)  # noqa: E731
    return {"synthetic": True, "records": len(items), "protected": protected, "relationships": outcomes, "leakage_groups": d["leakage_groups"], "canonical_questions": d["canonical_questions"], "steps": steps,
            "seconds": round(sum(s["seconds"] for s in steps.values()), 1), "disk_mb": {"run": size(out / "r"), "evidence": size(out / "ev"), "release": size(release.directory)},
            "release": {"release_id": release.manifest.release_id, "populations": {k: p.count for k, p in release.manifest.populations.items()}}}


if __name__ == "__main__":
    print(json.dumps(measure(int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])), indent=2, sort_keys=True))
