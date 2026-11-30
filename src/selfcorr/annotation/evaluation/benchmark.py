"""Reproducible judge benchmark runner and selection protocol (Stage 5C, D-123).

A :class:`BenchmarkGrid` spans the factors (judge, architecture, reference condition, strategy, prompt template,
rubric version, inference variant such as quantization/precision/context length) plus repeat runs. Every cell runs
on the **same** eligible items, and cells are compared pairwise on those items (problem-group bootstrap).

Phases are kept apart:

* ``exploratory``: development roles only (``judge_development`` or ``judge_selection`` use). Used to choose a
  configuration, which is then frozen in a :class:`FreezeManifest` (model, revision, prompt, rubric hash,
  strategy, reference condition, inference settings, evaluation config, thresholds, escalation policy).
* ``acceptance``: independent-acceptance items only, exactly one cell, and the live configuration must equal the
  frozen manifest. Any change is refused. Rare-event challenge sets use the same freeze requirement.

The runner produces no numbers on its own: with scripted fixtures it only exercises the plumbing, and no judge is
selected here.
"""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping, Optional, Sequence

from pydantic import Field, JsonValue

from ...contracts.annotation_lifecycle import EvaluationPartition, FreezeManifest
from ...contracts.base import ContractModel
from ...contracts.common import RecordProvenance
from ...errors import LeakageError
from ...storage.ids import content_digest
from ..lifecycle import require_use, verify_manifest
from .metrics import EvalConfig, EvalItem, _prf, evaluate, item_counts
from .stats import paired_difference


class BenchmarkGrid(ContractModel):
    judges: list[str] = Field(min_length=1)
    architectures: list[Literal["unified", "verifier_plus_behavior", "multi_stage"]] = ["unified"]
    reference_conditions: list[Literal["reference_free", "answer_guided", "solution_guided"]] = ["reference_free"]
    strategies: list[Literal["full_trace", "contextual_segmented", "hybrid"]] = ["full_trace"]
    prompt_templates: list[str] = ["selfcorr-annotation-dev-v1"]
    rubric_versions: list[str] = ["rubric-dev-v2"]
    inference_variants: list[dict[str, JsonValue]] = [{}]      # e.g. {"quantization": "awq", "context": 32768}
    repeats: int = Field(default=1, ge=1)

    def cells(self) -> list[dict]:
        out = []
        for j, a, r, s, p, rv, iv in itertools.product(self.judges, self.architectures, self.reference_conditions,
                                                       self.strategies, self.prompt_templates, self.rubric_versions,
                                                       self.inference_variants):
            cell = {"judge": j, "architecture": a, "reference_condition": r, "strategy": s, "prompt_template": p,
                    "rubric_version": rv, "inference": iv}
            cell["cell_id"] = "cell_" + content_digest(cell)[:16]
            out.append(cell)
        return out

    def digest(self) -> str:
        return content_digest(self.model_dump(mode="json"))


@dataclass
class BenchItem:
    item: Any                    # the subject passed to the system (ItemContext / ExternalItemContext / trace)
    eval_item: EvalItem          # reference + group + role; ``predicted`` is filled by the runner


SystemFactory = Callable[[dict, int], Callable[[Any], Any]]   # (cell, repeat) -> (item -> annotation)


def run_benchmark(grid: BenchmarkGrid, items: Sequence[BenchItem], system_factory: SystemFactory, *,
                  phase: Literal["exploratory", "acceptance"], partition: EvaluationPartition, eval_config: EvalConfig,
                  use: str = "judge_development", manifest: Optional[FreezeManifest] = None,
                  current_components: Optional[Mapping] = None, provenance: Optional[RecordProvenance] = None) -> dict:
    ids = [b.eval_item.item_id for b in items]
    cells = grid.cells()
    if phase == "exploratory":
        if use not in ("judge_development", "judge_selection", "prompt_development"):
            raise LeakageError(f"exploratory benchmarks use development data, not {use!r}")
        require_use(partition, ids, use)
        report_kind = "development"
    else:
        if manifest is None or current_components is None:
            raise LeakageError("acceptance needs the frozen manifest and the live configuration components")
        if len(cells) != 1:
            raise LeakageError("independent acceptance evaluates exactly one frozen configuration")
        verify_manifest(manifest, current=current_components)
        require_use(partition, ids, "independent_acceptance", manifest=manifest)
        report_kind = "independent_acceptance"
    results, per_cell_counts = [], {}
    for cell in cells:
        reports = []
        counts_runs = []
        for rep in range(grid.repeats):
            system = system_factory(cell, rep)
            preds = [system(b.item) for b in items]
            eval_items = [EvalItem(**{**b.eval_item.__dict__, "predicted": p}) for b, p in zip(items, preds)]
            reports.append(evaluate(eval_items, eval_config, report_kind=report_kind, judge_id=cell["cell_id"],
                                    provenance=provenance))
            counts_runs.append([item_counts(e, eval_config) for e in eval_items])
        per_cell_counts[cell["cell_id"]] = counts_runs[0]
        results.append({"cell": cell, "reports": reports})
    comparisons = []
    groups = [b.eval_item.group_id for b in items]
    idx = list(range(len(items)))

    def f1(counts):
        return lambda sel: _prf(sum((counts[i] for i in sel), Counter()), "all:err")["f1"]

    for a, b in itertools.combinations([c["cell_id"] for c in cells], 2):
        d = paired_difference(idx, groups, f1(per_cell_counts[a]), f1(per_cell_counts[b]),
                              n_boot=eval_config.n_boot, seed=eval_config.seed, confidence=eval_config.confidence)
        comparisons.append({"a": a, "b": b, "metric": "all_items committed-error F1", **d})
    return {"phase": phase, "grid_digest": grid.digest(), "eval_config_digest": eval_config.digest(),
            "manifest_id": manifest.manifest_id if manifest else None, "n_items": len(items), "cells": results,
            "comparisons": comparisons}
