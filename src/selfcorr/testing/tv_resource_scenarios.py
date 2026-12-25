"""TV-1-P2: the limits of a phase shown on a miniature campaign (scenarios A-N). OFFLINE / SYNTHETIC.

Each scenario goes through the production runner, storage, ledger, recovery and settlement. The policy is a synthetic one
with figures of its own; the approved policy of the real TV-1 is only read. Each returns a record of what was limited,
proposed, observed, settled and refused, and what a new process reads from disk afterwards."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

from ..errors import SelfCorrError
from ..validation.technical.metadata import session_bytes
from ..validation.technical.monitor import HostMonitor, missing_safeguards
from ..validation.technical.resources import quote_problems
from ..validation.technical.results import ResultStore
from ..validation.technical.runner import finish_interrupted
from .tv_execution_world import QUOTE, Killed, SyntheticCampaign, mini_resources

CASE, OTHER, REFERENCE = "natural-tv1-ari-1", "natural-tv1-alg-1", "cache-free-tv1-ari-1"
SCOPE, ADMIN = [CASE, OTHER, REFERENCE, "complete-causal-tv1-ari-1"], 4 << 20
POLICY = "SYNTHETIC limits; the approved ones of the real TV-1 are not used and not changed"


def refused(ask: Callable[[], Any]) -> Optional[str]:
    try:
        ask()
    except SelfCorrError as exc:
        return f"{type(exc).__name__}: {str(exc)[:400]}"
    return None


class Stage:
    """One fresh campaign with its own limits."""

    def __init__(self, base: SyntheticCampaign, root: Path, **limits: Any):
        self.w = base.fresh(root)
        self.w.quote = QUOTE
        self.w.resources = mini_resources(self.w, administrative=ADMIN, **limits)
        self.runner: Any = None

    def open(self, name: str = "main", **kw: Any):
        self.runner = self.w.execution(name, SCOPE, **kw)
        return self.runner

    def pools(self, ledger=None) -> dict[str, Any]:
        r = (ledger or self.runner.ledger).resources()
        return {k: {"charged": v["charged"], "references": v["references"], "metadata": v["metadata"]} for k, v in r["pools"].items()}

    def replayed(self, take_over: Optional[str] = None, name: str = "main") -> dict[str, Any]:
        """What another process finds: the records are read from disk and settled by nobody."""
        _, authority = self.w.signed(name, SCOPE, accounting_only=True)
        with self.w.ledger(authority, take_over=take_over) as ledger:
            return self.pools(ledger)

    def need(self, case: str) -> dict[str, int]:
        """The reservation that the runner would ask for."""
        a = self.runner.assignments.natural(case, 0)
        seconds, _, _ = self.runner.generation_bound(a, "generated_processed", True)
        return {"gpu_seconds": seconds, "metadata_bytes": self.runner._generation_need(a, "generated_processed", True, True).total}

    def told(self, expected: str, observed: str, *, proposed=None, observation=None, refusal: Optional[str] = None, replay=None, reader: str = "main", **more) -> dict[str, Any]:
        p = self.w.resources
        assert p is not None
        now = self.replayed(name=reader) if self.runner is None else self.pools()      # what the process knew itself
        after = self.replayed(name=reader) if replay is None else replay
        return {"policy": POLICY, "policy_sha256": p.sha256, "profile": p.profile.version, "phase": p.phase.name,
                "limits": {"primary": p.phase.primary.model_dump(mode="json"), "retry": p.phase.retry_reserve.model_dump(mode="json")},
                "proposed": proposed, "observation": observation or "simulated provider without an event", "settled": now, "after_a_restart": after,
                "conserved_after_a_restart": now == after, "evidence": sorted(
                    p.relative_to(self.w.root).as_posix() for p in (self.w.root / "results").rglob("*.json")),
                "expected": expected, "observed": observed, "as_expected": expected == observed, "refusal": refusal, **more}


def a_bounded(s: Stage) -> dict:
    r = s.open()
    need = s.need(CASE)
    done = [*r.run_case(CASE), *r.run_case(REFERENCE)]
    ok = all(x["successful"] for d in done for x in d.content["sequences"])
    r.close()
    return s.told("completed", "completed" if ok else "failed", proposed=need, storage=[d.content["accounting"]["storage"] for d in done])


def b_phase(s: Stage) -> dict:
    r = s.open()
    r.run_case(CASE)
    s.w.provider.seconds += 1
    why = refused(lambda: r.run_case(OTHER))
    left = r.ledger.report()["primary"]["remaining"]["gpu_seconds"]
    need = s.need(OTHER)
    r.close()
    return s.told("refused by the phase", "refused by the phase" if why and "phase TV-1, primary: gpu_seconds" in why else "admitted", proposed=need,
                  refusal=why, campaign_seconds_left=left)


def c_session(s: Stage) -> dict:
    for _ in range(2):
        r = s.open()
        s.w.provider.seconds += 290                    # loading and waiting
        r.close()
    s.runner = None
    why = refused(lambda: s.w.execution("another-name", SCOPE))
    replay = s.replayed()
    return s.told("refused before loading", "refused before loading" if why and "gpu_seconds" in why else "loaded", refusal=why, proposed={
        "gpu_seconds": s.w.limits.session_seconds}, observation="two sessions of 290 s each, nothing executed", replay=replay)


def d_reference(s: Stage) -> dict:
    r = s.open()
    r.run_case(CASE)
    regular = r.cases[REFERENCE].reference_forwards
    e = r.establish(CASE, 0)
    needed = len(r.realized(e, REFERENCE).coordinates(None))
    why = refused(lambda: r.run_case(REFERENCE))
    r.close()
    return s.told("refused by the reference limit", "refused by the reference limit" if why and "reference_forwards" in why else "admitted",
                  refusal=why, proposed={"planned_forwards": regular, "realized_forwards": needed, "every_prefix": e.facts.processed_generated})


def _pool(name: str) -> Callable[[Stage], dict]:
    def run(s: Stage) -> dict:
        r = s.open()
        need, why = s.need(CASE), refused(lambda: r.run_case(CASE))
        r.close()
        only = bool(why) and name in str(why) and ("storage_bytes" if name == "metadata_bytes" else "metadata_bytes") not in str(why)
        return s.told(f"refused by {name} alone", f"refused by {name} alone" if only else "another outcome", proposed=need, refusal=why)
    return run


def _kill(s: Stage, point: str, notice: bool, take_over: Optional[str] = None) -> None:
    def end() -> None:
        s.w.provider.seconds += 1
        if notice:
            s.w.provider.report("process_interrupted")

    s.w.killed(CASE, point, SCOPE, before=end, take_over=take_over)
    s.runner = None


def g_interrupted(s: Stage) -> dict:
    _kill(s, "generated", False)
    after = s.replayed("reader")
    meta = after["primary"]["metadata"]
    return s.told("reservation kept", "reservation kept" if meta["of_that_outstanding"] > 0 else "lost", observation="the process ended while it generated",
                  replay=after)


def h_recovery(s: Stage) -> dict:
    _kill(s, "stored", False)
    before = s.replayed("reader")

    def fault(at: str) -> None:
        if at == "before_settle":
            raise Killed

    try:
        s.w.execution("main", SCOPE, take_over="first repair", ledger_fault=fault).recover()
        raise AssertionError("the repair was not interrupted")
    except Killed:
        pass
    r = s.open(take_over="second repair")
    first, again = r.recover(), r.recover()
    r.close()
    after = s.replayed()

    def fixed(p: dict) -> tuple:
        return p["primary"]["charged"]["generated_tokens"], p["primary"]["charged"]["generation_attempts"], p["retry"]

    meta = [p["primary"]["metadata"]["charged"] - n * session_bytes() for p, n in ((before, 1), (after, 3))]
    same = fixed(before) == fixed(after) and meta[0] == meta[1] and again == {}
    return s.told("conserved", "conserved" if same else "changed", observation="ended after storing, again while repairing, then repaired",
                  recovered=first, metadata_of_the_operation=meta)


def i_retry(s: Stage) -> dict:
    _kill(s, "generated", True)
    r = s.open(take_over="after the notice")
    before = r.recover()
    primary = s.pools()["primary"]
    done = r.run_case(CASE)[0]
    p = s.pools()
    r.close()
    used = p["retry"]["charged"]["generation_attempts"] == 1 and p["retry"]["metadata"]["charged"] > 0 and p["primary"]["charged"] == primary["charged"]
    return s.told("paid by the retry pool", "paid by the retry pool" if used and done.content["sequences"][0]["successful"] else "another outcome",
                  observation="notice of the simulated provider about this process", recovered=before)


def j_second_retry(s: Stage) -> dict:
    _kill(s, "generated", True)
    _kill(s, "generated", True, "after the first")
    r = s.open(take_over="after the second")
    r.recover()
    why = refused(lambda: r.run_case(CASE))
    r.close()
    return s.told("refused", "refused" if why else "admitted", refusal=why, observation="both attempts were interrupted with a notice")


def k_stopped(s: Stage) -> dict:
    r = s.open()

    def stop(name: str) -> None:
        if name == "admitted":
            (r.ledger.campaign_root / "owner-stop").touch()

    r._fault = stop
    why = refused(lambda: r.run_case(CASE))
    failure = [e for e in r.ledger.history() if e["kind"] == "settle" and "units" in e["detail"]]
    kept = r.results.read(failure[0]["key"]) if failure else None
    r.close()
    incidents = list((s.w.root / "results" / "incidents").glob("*.json"))
    ok = kept is not None and kept.content["failure"]["class"] == "owner_stop" and incidents
    return s.told("failure recorded with its incident", "failure recorded with its incident" if ok else "evidence missing", refusal=why,
                  observation="the owner stopped the campaign after the admission", incidents=len(incidents))


def l_protected(s: Stage) -> dict:
    _kill(s, "stored", False)
    document, authority = s.w.signed("main", SCOPE, accounting_only=True)
    with s.w.ledger(authority, take_over="only to finish") as ledger:
        done = finish_interrupted(ledger, s.w.store, ResultStore(s.w.root / "results" / "operations"), document)
    r = s.open()
    why = refused(lambda: r.run_case(OTHER))
    r.close()
    ok = len(done) == 1 and why is not None and "metadata_bytes" in why
    return s.told("repaired, and new work refused", "repaired, and new work refused" if ok else "another outcome", refusal=why, recovered=done,
                  observation="the metadata pool holds one operation; the process ended after storing")


def m_provider(s: Stage) -> dict:
    out = {"no shutdown": None, "unknown charge": None, "no quotation": None}
    s.w.provider.armed = None
    out["no shutdown"] = refused(lambda: s.w.execution("no-shutdown", SCOPE))
    s.w.provider.armed = True
    s.w.quote = QUOTE.model_copy(update={"storage_minor_units_per_hour": None})
    out["unknown charge"] = refused(lambda: s.w.execution("unknown-charge", SCOPE))
    s.w.quote = None
    out["no quotation"] = refused(lambda: s.w.execution("no-quotation", SCOPE))
    p = s.w.resources
    assert p is not None
    out["production: simulated quotation"] = "; ".join(quote_problems(QUOTE, p.profile.limits, p.phase, synthetic=False, currency="USD")) or None
    out["production: monitor of this computer"] = "; ".join(missing_safeguards(HostMonitor(s.w.root), synthetic=False)) or None
    s.w.quote = QUOTE
    return s.told("nothing admitted", "nothing admitted" if all(out.values()) else "admitted", refusal="; ".join(f"{k}: {v}" for k, v in out.items())[:3000],
                  observation="parts of the provider were taken away one after the other", replay=s.replayed("the refused session", "no-shutdown"), reader="no-shutdown")


def n_synthetic(s: Stage) -> dict:
    from ..generation.authority import TechnicalAuthority

    r = s.open()
    r.run_case(CASE)
    done = r.run_case(REFERENCE)[0].content
    a = r.authority
    why = refused(lambda: TechnicalAuthority(a.approval, a.context))
    r.close()
    ok = done["evidence"]["qualification"] == "none" and done["evidence"]["execution"]["purpose"] == "synthetic_test" and why
    return s.told("nothing is qualified", "nothing is qualified" if ok else "claimed", refusal=why)


# name -> (scenario, limits). Seconds: 300 for the session, 120 kept for the shutdown, 66 for the first operation.
SCENARIOS: dict[str, tuple[Callable[[Stage], dict], dict[str, Any]]] = {
    "A valid bounded execution": (a_bounded, {}),
    "B refused by the phase, not by the campaign": (b_phase, {"primary": {"gpu_seconds": 300 + 120 + 66}}),
    "C session refused after earlier sessions": (c_session, {"primary": {"gpu_seconds": 900}}),
    "D reference beyond its planned estimate": (d_reference, {"primary_reference_forwards": 13}),
    "E storage enough, metadata not": (_pool("metadata_bytes"), {"primary_metadata_bytes": ADMIN + 500_000}),
    "F metadata enough, storage not": (_pool("storage_bytes"), {"primary_metadata_bytes": ADMIN + 1_200_000, "primary": {"storage_bytes": ADMIN + 1_200_000}}),
    "G interrupted operation": (g_interrupted, {}),
    "H repair and repeated repair": (h_recovery, {}),
    "I eligible retry": (i_retry, {}),
    "J second retry": (j_second_retry, {}),
    "K stopped operation keeps its evidence": (k_stopped, {}),
    "L metadata used up, repair protected": (l_protected, {"primary_metadata_bytes": ADMIN + 1_200_000}),
    "M provider requirements missing": (m_provider, {}),
    "N synthetic success": (n_synthetic, {})}


def run(base: SyntheticCampaign, root: Path, name: str) -> dict:
    scenario, limits = SCENARIOS[name]
    return scenario(Stage(base, Path(root) / name.split()[0], **limits))
