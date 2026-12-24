"""Pipeline stage registry. Unimplemented stages fail explicitly instead of pretending to run."""

from __future__ import annotations

from dataclasses import dataclass

from ..errors import ConfigError, StageNotImplementedError

ROADMAP = {
    1: "Real dataset adapters and bounded sample validation",
    2: "Global deduplication and protected evaluation registry",
    3: "Lightweight transformer models and controlled fixtures",
    4: "Generation and annotation",
    5: "Activation extraction, replay and storage",
    6: "Linear probing and CAA",
    7: "Steering and causal controls",
    8: "Optuna optimization",
    9: "Evaluation, statistics and visualization",
    10: "End-to-end testing across every registered dataset",
    11: "Full dataset provisioning and real GPU smoke tests",
    12: "Research pilots",
    13: "DTM release",
}


@dataclass(frozen=True)
class StageSpec:
    name: str
    description: str
    roadmap_stage: int
    implemented: bool

    @property
    def roadmap_title(self) -> str:
        return "Stage 1 foundation" if self.roadmap_stage == 0 else ROADMAP[self.roadmap_stage]


PIPELINE: tuple[StageSpec, ...] = (
    StageSpec("validate_configuration", "Load and cross-validate configuration; evaluate safety gates", 0, True),
    # Datasets are prepared with `selfcorr dataset ...` (Stage 2). Research runs may only load problems that the
    # Stage 3 global deduplication gate has cleared, so this stage stays unimplemented until that gate exists.
    StageSpec("load_problems", "Load dedup-cleared problems prepared by `selfcorr dataset prepare`", 2, False),
    StageSpec("deduplicate", "Global deduplication with protected-evaluation precedence; assign groups", 2, False),
    # Implemented as the standalone `selfcorr generate` command group (Stage 4). It joins this integrated pipeline
    # once load_problems/annotation exist; until then `selfcorr run` stops explicitly before it.
    StageSpec("generate_traces", "Sample reasoning traces and store exact token ids (use `selfcorr generate`)", 4,
              False),
    StageSpec("annotate_traces", "Judge intermediate errors/corrections; verify final answers", 4, False),
    StageSpec("select_and_split", "Select labelled traces for outcome-blind research roles assigned per leakage group "
              "(M2 role manifest; the historical 80/10/10 split is retired, D-138)", 4, False),
    StageSpec("extract_activations", "Replay exact tokens and store per-layer activations", 5, False),
    StageSpec("train_probes", "Per-layer linear probes on train, selected on validation", 6, False),
    StageSpec("extract_directions", "Probe-weight and difference-of-means (CAA) directions", 6, False),
    StageSpec("evaluate_steering", "Steering vs. matched baseline and random/negative controls", 7, False),
    StageSpec("optimize_steering", "Optuna search on development data only", 8, False),
    StageSpec("report", "Metrics, statistics, figures and run report", 9, False),
)
_BY_NAME = {stage.name: stage for stage in PIPELINE}


def get_stage(name: str) -> StageSpec:
    try:
        return _BY_NAME[name]
    except KeyError:
        raise ConfigError(f"unknown pipeline stage {name!r}; known: {list(_BY_NAME)}") from None


def require_implemented(name: str) -> StageSpec:
    stage = get_stage(name)
    if not stage.implemented:
        raise StageNotImplementedError(
            f"pipeline stage {stage.name!r} ({stage.description}) is not implemented yet; it is planned for roadmap "
            f"stage {stage.roadmap_stage}: {stage.roadmap_title}. Stage 1 supports configuration inspection, "
            "validation and dry-run planning only (use --dry-run)."
        )
    return stage
