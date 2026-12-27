"""A child process that really ends in the middle of a technical operation (TV-I2.2).

``python -m selfcorr.testing.tv_crash <campaign root> <fault point> <case id>`` runs one case of a synthetic campaign
and terminates with ``os._exit(CRASH_EXIT)`` - no cleanup, no ``finally`` - when the runner reaches the fault point."""

from __future__ import annotations

import os
import sys
from pathlib import Path

CRASH_EXIT = 77


def main(root: str, point: str, case_id: str) -> int:
    from .tv_execution_world import SyntheticCampaign

    def fault(name: str) -> None:
        if name == point:
            os._exit(CRASH_EXIT)

    w = SyntheticCampaign(Path(root), dtype="float32")
    r = w.execution("crash", [case_id], fault=fault)
    r.run_case(case_id)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
