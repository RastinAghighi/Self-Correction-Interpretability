"""External annotation resources (Stage 5B, D-110 ... D-112): versioned adapters for PRM800K, ProcessBench and
ReasoningFlow, SPARE availability status, and role partitioning with leakage checks. Adapters read local copies of
the pinned files only."""

from . import prm800k, processbench, reasoningflow, spare
from .common import AdapterContext, ExternalFormatError, normalize_problem, problem_group_key

ADAPTERS = {"prm800k": prm800k, "processbench": processbench, "reasoningflow": reasoningflow, "spare": spare}

__all__ = ["ADAPTERS", "AdapterContext", "ExternalFormatError", "normalize_problem", "problem_group_key"]
