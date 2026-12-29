"""One V0 run in a directory of its own, step by step (GA17-GA20, GR19-GR24, BA18).

    records -> vectors -> search -> recovery -> lexical -> pairs -> [verification] -> verdicts -> groups -> release

Every step can be stopped and continued by another process. A step whose inputs and settings are unchanged is not repeated; a changed setting takes back exactly the
steps that depend on it. Finished steps are compared with their seals before anything is built on them.

**Permissions.** Reconciling the inventory and planning are offline and allowed for genuine evidence. Every other operation on it is a separate permission of its own, and none
of them can be given with this version. Synthetic evidence runs completely, in the ``test`` namespace, with components that say that they are for tests only."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence

from ...data.store import atomic_write_json
from ...errors import SafetyGateError, SchemaError
from ..release import STAGING_SUFFIX
from . import candidates, grouping, processing, records, search, vectors
from .config import V0PipelineConfig, open_decisions
from .release import RELEASE, Release, build, global_blockers, publish
from .scope import OPERATIONS, Inventory, require_operation
from .state import State, network_file_system

PIPELINE = "gd-v0-pipeline-v1"
STAGES = {"records": records.TABLES, "vectors": vectors.TABLES, "search": search.SEARCH_TABLES, "recovery": search.RECOVERY_TABLES, "lexical": candidates.LEXICAL_TABLES,
          "pairs": candidates.PAIR_TABLES, "verdicts": processing.VERDICT_TABLES, "groups": grouping.TABLES}
SCHEMA = records.SCHEMA + vectors.SCHEMA + search.SCHEMA + candidates.SCHEMA + processing.VERDICT_SCHEMA + grouping.SCHEMA
FILES = ("__init__", "candidates", "config", "grouping", "lineage", "pipeline", "processing", "qualify", "records", "release", "scope", "search", "state", "vectors")

EMBEDDING = ("model", "revision", "representation", "dimension", "max_input_tokens")                    # what decides a vector; the sizes of shards and batches do not


WAITING = "{} answered judgments were also sent in a batch whose results are not completely imported; import it and resolve again"


def implementation_sha256() -> str:
    """The files that decide what a run contains. Line ends do not count."""
    here = Path(__file__).resolve().parent
    names = [here / f"{n}.py" for n in FILES] + [here.parent / f"{n}.py" for n in ("master_pool", "minhash", "references", "relationships", "task_context")]
    names += [here.parents[1] / "contracts" / f"{n}.py" for n in ("pool", "scoped_release")]
    h = hashlib.sha256()
    for p in names:
        h.update(p.name.encode() + b"\0" + hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).digest())
    return h.hexdigest()


def permissions(inventory: Inventory) -> dict:
    return {k: {"needs": v, "state": "synthetic test only" if inventory.synthetic else "not authorized"} for k, v in OPERATIONS.items()}


class Run:
    """``out``: a new directory (``create``) or the one of an earlier process."""

    def __init__(self, out: Path, inventory: Inventory, cfg: V0PipelineConfig, *, create: bool = False, writer: bool = True, log: Callable[[str], None] = lambda m: None):
        require_operation("full_retrieval", inventory)                           # the state of a real run is never even created
        if cfg.config_status != "test":
            raise SafetyGateError("a draft configuration can be planned and not run:\n  - " + "\n  - ".join(open_decisions(cfg)))
        self.out, self.inventory, self.cfg, self.log = Path(out), inventory, cfg, log
        self.identity = {"pipeline": PIPELINE, "inventory_sha256": inventory.sha256, "evidence": inventory.scope.evidence_status, "implementation_sha256": implementation_sha256()}
        self.state = State(self.out, self.identity, STAGES, SCHEMA, create=create, writer=writer)

    def close(self) -> None:
        self.state.close()

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- retrieval -------------------------------------------------------------------------------------------------------------------------------------------

    def records(self, source: Iterable[tuple[str, Iterable[dict]]]) -> dict:
        return records.store(self.state, self.inventory, source, self.log)

    def _fresh(self, stage: str, make: Callable[[], dict]) -> dict:
        """Run a step; if it was finished with other settings, take it and what follows back first."""
        from .state import StateError

        try:
            return make()
        except StateError as exc:
            if "finished with other inputs or settings" not in str(exc) and "stored units do not belong to this stage" not in str(exc):
                raise
        self.log(f"[v0] {stage}: settings or inputs changed; taken back: {', '.join(self.state.reopen(stage))}")
        return make()

    def settled(self, *stages: str) -> None:
        """These stages were made with the present settings. A later stage never continues, and a release never names, another configuration than the one that ran."""
        c = self.cfg
        now = {"vectors": lambda d: {k: d["identity"][k] for k in EMBEDDING} == {k: getattr(c.embedding, k) for k in EMBEDDING},
               "search": lambda d: d["grid"] == {"top_k": c.retrieval.top_k, "thresholds": c.retrieval.thresholds} and
               (d["numerics"]["device"], d["numerics"]["accelerator_equivalence_evidence"]) == (c.search.device, c.search.accelerator_equivalence_evidence),
               "recovery": lambda d: d["policy"] == search.candidate_policy(c.retrieval), "verdicts": lambda d: d["settings"] == processing.decision_settings(c), "groups": lambda d: d["seed"] == c.release.seed}
        for s in stages:
            if not now[s](self.state.require(s)["detail"]):
                raise SafetyGateError(f"the stage {s} was made with other settings than the present configuration; repeat it first")

    def embed(self, embedder: Any, *, reuse: Optional[Path] = None, stop_after: Optional[int] = None) -> dict:
        if getattr(embedder, "test_only", None) is not True:
            raise SafetyGateError("only a test-only embedder can run here; the real model needs the permissions acquire_embedding_model and full_retrieval")
        if reuse and Path(reuse).resolve() == (self.out / "vectors").resolve():
            raise SafetyGateError("a run cannot reuse its own vector files while it replaces them")
        old = vectors.ReusableVectors(reuse, vectors.embedding_identity(embedder, self.cfg.embedding)["sha256"]) if reuse else None
        return self._fresh("vectors", lambda: vectors.store(self.state, self.cfg.embedding, embedder, reuse=old, stop_after=stop_after, log=self.log))

    def search(self, *, stop_after: Optional[int] = None) -> dict:
        self.settled("vectors")
        return self._fresh("search", lambda: search.store(self.state, self.cfg.search, self.cfg.retrieval, stop_after=stop_after, log=self.log))

    def recover(self, *, stop_after: Optional[int] = None) -> dict:
        self.settled("vectors", "search")
        return self._fresh("recovery", lambda: search.recover(self.state, self.cfg.search, self.cfg.retrieval, stop_after=stop_after))

    def lexical(self, dedup_cfg: Any = None) -> dict:
        if dedup_cfg is None:
            from ..engine import load_dedup_config

            dedup_cfg = load_dedup_config()[0]
        return self._fresh("lexical", lambda: candidates.store_lexical(self.state, dedup_cfg, log=self.log))

    def pairs(self) -> dict:
        self.settled("vectors", "search", "recovery")
        return self._fresh("pairs", lambda: candidates.consolidate(self.state, self.cfg.retrieval))

    # -- verification -----------------------------------------------------------------------------------------------------------------------------------------

    def verification(self, evidence: processing.Evidence, permission: processing.ExternalProcessing, *, campaign: str, today: Optional[date] = None) -> processing.Verification:
        self.settled("vectors", "search", "recovery")
        self.state.require("pairs")
        return processing.Verification(self.state, evidence, self.cfg, permission, campaign=campaign, today=today or datetime.now(timezone.utc).date())

    # -- release ----------------------------------------------------------------------------------------------------------------------------------------------

    def provenance(self, created_at: str) -> dict:
        from ... import __version__

        stamp = datetime.fromisoformat(created_at).astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return {"run_id": f"run_{stamp}_{self.inventory.sha256[:8]}_{self.identity['implementation_sha256'][:6]}", "code_commit": None, "code_dirty": None, "package_version": __version__,
                "config_digest": self.cfg.key("embedding", "retrieval", "verification", "release"), "created_at": created_at, "namespace": "test", "synthetic": True}

    @contextmanager
    def current(self, *, hold: bool = False) -> Iterator[int]:
        """The finished verdicts still say what the evidence says; otherwise nothing that follows from them is made or named current. It is read from the database that ``resolve`` used,
        also in another process and after an interruption. With ``hold`` nobody can change it until the block ends; the long check runs before that, and is repeated only if somebody
        wrote in between. Yields how many answered judgments wait for the rest of their batch."""
        self.state.forget("verdicts")
        d = self.state.require("verdicts")["detail"]
        row = self.state.db.execute("SELECT v FROM meta WHERE k = 'evidence'").fetchone()
        if row is None:
            raise SafetyGateError("the state does not say where the verification evidence is; repeat resolve")
        with processing.Evidence(Path(row[0]), existing=True, writer=hold) as ev:
            def read() -> dict:
                return processing.evidence_state(self.state, ev, {n: i["sha256"] for n, i in d["verifiers"].items()}, self.cfg.verification.max_attempts)

            with ev.snapshot():
                now, version = read(), ev.version()
            with ev.held() if hold else ev.snapshot():
                if ev.version() != version:
                    now = read()
                if now["sha256"] != d["evidence_sha256"]:
                    raise SafetyGateError("the verification evidence changed after the verdicts were resolved; repeat resolve and group before anything is made from them")
                yield now["waiting"]

    @contextmanager
    def _publishing(self) -> Iterator[None]:
        self.state.forget("groups")
        self.state.require("groups")
        with self.current(hold=True) as waiting:
            if waiting:
                raise SafetyGateError(WAITING.format(waiting))
            yield

    def group(self, comparator: Any, *, created_at: str, resolutions: Optional[Mapping] = None, high_degree: Optional[int] = None) -> dict:
        self.state.forget()
        self.settled("vectors", "search", "recovery", "verdicts")               # another configuration is named as the reason before anything else
        self.state.require_all("verdicts")
        with self.current():
            pass
        return grouping.store(self.state, seed=self.cfg.release.seed, provenance=self.provenance(created_at), comparator=comparator, resolutions=resolutions, high_degree=high_degree, log=self.log)

    def blockers(self) -> list[str]:
        self.state.forget()
        self.settled("verdicts")
        self.state.require_all("verdicts")
        with self.current() as waiting:
            return [*global_blockers(self.state, self.inventory, self.cfg.verification.systematic_failure), *([WAITING.format(waiting)] if waiting else [])]

    def verify(self) -> None:
        """Every finished stage read again completely, and the verdicts against their evidence."""
        self.state.verify()
        if self.state.done("verdicts"):
            self.settled("verdicts")
            with self.current():
                pass

    def release(self, root: Path, *, created_at: str, previous: Sequence[tuple[Release, Any]] = (), _fail_before_commit: bool = False) -> Release:
        from .lineage import carry

        self.state.forget()                                              # a release rests on what is stored now, not on what was checked earlier in this process
        self.settled("vectors", "search", "recovery", "verdicts", "groups")
        self.state.require_all("groups")
        with self.current():                                                     # before the work; the same check decides again at the moment of the publication
            pass
        lineage, restrictions = carry(self.state, previous)
        provenance = self.provenance(created_at)                                 # one release has one provenance; no stage holds a time
        draft = self.out / "release_draft"
        if draft.exists():
            import shutil

            shutil.rmtree(draft)                                                 # an interrupted construction by this run
        manifest = build(self.state, self.inventory, self.cfg, draft, provenance=provenance, engine_id=f"{RELEASE}:{self.identity['implementation_sha256'][:16]}", lineage=lineage, restrictions=restrictions)
        named = {r.manifest.release_id for r, _ in previous}
        mine = manifest.release_id
        if others := sorted(p.name for p in Path(root).glob("drel_*") if p.is_dir() and not p.name.endswith(STAGING_SUFFIX) and p.name not in {*named, mine}):
            raise SafetyGateError(f"{root} holds the earlier releases {others}; a new release names each of them with the record of its exposure (D-183)")
        return publish(draft, root, inventory=self.inventory, guard=self._publishing, _fail_before_commit=_fail_before_commit)

    # -- inspection ----------------------------------------------------------------------------------------------------------------------------------------------

    def status(self) -> dict:
        s = self.state
        return {"identity": self.identity, "stages": {k: {"finished": s.done(k), "units": len(s.units(k)), **({"sha256": s.seal_of(k)["sha256"]} if s.done(k) else {})} for k in STAGES}}


def plan(inventory: Inventory, cfg: V0PipelineConfig, permission: processing.ExternalProcessing, today: date) -> dict:
    """Everything that can be said before anything is processed. Reads the inventory only."""
    from .qualify import missing_evidence, workload

    h = inventory.header
    revisions = {k: v["revision"] for k, v in h["historical"]["sources"].items()}
    v = cfg.verification
    providers = sorted({v.verifiers[n].provider for n in v.chain if v.verifiers[n].route == "external_batch"})
    return {"inventory_sha256": inventory.sha256, "active": h["active"], "protected": h["protected"], "synthetic": inventory.synthetic, "open_decisions": open_decisions(cfg),
            "external_processing": {s: {p: permission.problem(s, revisions[s], p, today) or "approved" for p in providers} for s in [inventory.scope.active_source, *inventory.scope.protected]},
            "permissions": permissions(inventory), "workload": workload(inventory, cfg, {}), "not_established": missing_evidence(), "authorizes": []}


def outside_repository(path: Path) -> Path:
    """Runs, inventories and evidence hold research provenance: they never lie inside the repository, and never on a network file system."""
    from ...config.loader import repo_root_from_package

    p, repo = Path(path).resolve(), repo_root_from_package().resolve()
    if p == repo or repo in p.parents:
        raise SafetyGateError(f"{p} is inside the repository")
    if kind := network_file_system(p):
        raise SafetyGateError(f"{p} is on a network file system ({kind})")
    return p


def write_report(path: Path, body: Mapping) -> None:
    if Path(path).exists():
        raise SchemaError(f"{path} exists; a report is never overwritten")
    atomic_write_json(Path(path), dict(body))
