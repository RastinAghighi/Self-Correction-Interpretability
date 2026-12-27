"""``scripts/tv.py`` in a process of its own, on a synthetic campaign (TV-1-P3.1). OFFLINE / SYNTHETIC.

    python -m selfcorr.testing.tv_researcher_command NEW_OR_EXISTING_DIR MACHINE_JSON [arguments of scripts/tv.py]

The command, its writer and reader of the manifest, the workflow, the ledger and the runner are the production code. Only
``_inputs`` is replaced, which names files and sources: here the random-weight miniature and a simulated provider that answers as
MACHINE_JSON says. A later process finds what an earlier one left on disk and nothing else. Exit code: that of the command."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .tv_execution_world import SyntheticCampaign
from .tv_researcher_world import ResearcherWorld, unused

COMMAND = Path(__file__).resolve().parents[3] / "scripts" / "tv.py"


def answers(provider, machine: str, seconds: float = 0, bill: Optional[int] = None, notices: Any = (), **missing: Any) -> None:
    """The provider now answers for ``machine``; ``missing`` replaces figures of its readings, for instance by ``None``."""
    provider.machine, provider.seconds, provider.billed = machine, seconds, bill
    provider.notices = None if notices is None else list(notices)
    provider.read = lambda: type(provider).read(provider)._replace(**missing)


def command(inputs):
    """``main`` of the real command with these inputs."""
    spec = importlib.util.spec_from_file_location("tv_command", COMMAND)
    tv = importlib.util.module_from_spec(spec)                                                       # type: ignore[arg-type]
    spec.loader.exec_module(tv)                                                                      # type: ignore[union-attr]
    tv._inputs = lambda _: inputs
    return tv.main


def world(root: Path, machine: Mapping[str, Any] = {}, *, base: Optional[SyntheticCampaign] = None, rate: int = 800,
          primary: Optional[Mapping[str, int]] = None, supervised: bool = False, **kw: Any) -> ResearcherWorld:
    """A miniature with the rate, the session and, in ``primary``, the limits of the approved smoke: 300 s are 67 cents, and 27
    are kept for the shutdown. ``supervised``: with what TV-1-P5 keeps for a supervised shutdown and for shared infrastructure."""
    if supervised:
        kw = {"protected": 300, "shared": 1000, **kw}
        primary = {"money_minor_units": 700, "gpu_seconds": 2700} if primary is None else primary
    out = ResearcherWorld(base or SyntheticCampaign(unused(root, "base"), dtype="float32"), root, rate=rate,
                          **({} if primary is None else {"primary": dict(primary)}), **kw)
    if machine:
        answers(out.w.provider, **machine)
    return out


def main(argv: Sequence[str]) -> int:
    root, machine = Path(argv[0]), json.loads(argv[1])
    rented = machine.pop("rented", None)               # TV-1-P4: the reviewed adapter over the simulated answers of a provider
    w = world(root, machine, primary=machine.pop("primary", None), eager=machine.pop("eager", True), supervised=machine.pop("supervised", False))
    if rented is not None:
        from .tv_runpod_world import rent, supervise

        (supervise if rented.pop("supervised", False) else rent)(w, **rented)
    load = "a model is loaded"
    from ..validation.technical.runner import TechnicalRunner
    real = TechnicalRunner._load
    TechnicalRunner._load = lambda *a, **k: (print(load), real(*a, **k))[1]                          # type: ignore[method-assign]
    return command(w.inputs)(list(argv[2:]))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
