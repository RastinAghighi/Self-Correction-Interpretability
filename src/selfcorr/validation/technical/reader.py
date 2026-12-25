"""One technical campaign read from its durable records, without a model (moved out of the runner in TV-I2.3).

The runner and the evaluation of evidence need the same answers: which results a planned run committed to, what one
sequence really was, which references the frozen rule asks for, and how a batch row compares with its solo twin.
:class:`CampaignReader` is the one place that derives them, from the ledger, the results, the references and the
activation store. It starts no operation, admits nothing and loads no weights."""

from __future__ import annotations

from typing import Any, Iterator, Mapping, NamedTuple, Optional, Sequence

from ...contracts.capture import CaptureManifest
from ...contracts.reasoning_trace import ReasoningTrace
from ...errors import SafetyGateError, SchemaError
from ...storage.ids import content_digest
from .assignments import TechnicalAssignments, controlled_rows, input_digest
from .bounded import row_digests
from .calibration import EquivalenceCalibration
from .campaign_ledger import CampaignLedger
from .compare import Distribution, sequence_outcomes
from .execution import PretrainedExecutionPlan
from .fixture import FixtureManifest
from .plan import PlannedCase, TechnicalPlan
from .reference import (CHECKPOINTS, STORAGE_EVENTS, CacheFreeState, HybridReferencePolicy, ReferenceIdentity,
                        SequenceFacts, compaction_events, select_checkpoints)
from .results import ReferenceStore, Result, ResultStore
from .supplement import LongDecodeSupplement
from .work import PlannedWork, RealizedSequence


class Established(NamedTuple):
    """One completed sequence as the durable records describe it."""

    key: str                                           # operation that produced it
    result_sha256: str
    case_id: str
    run_index: int
    index: int
    attempt_id: str
    facts: SequenceFacts
    boundaries: dict[str, tuple[int, ...]]
    events: dict[str, tuple[int, ...]]
    capture_id: str
    tensors: Optional[dict[str, Any]]                  # entry of the original evidence file
    digests: dict[int, list[str]]                      # generated index -> validator digest per layer
    kept: list[int]
    exact_bad: dict[int, str]
    exact_status: str
    execution_ok: bool
    sampling: Distribution


class CampaignReader:
    """The attributes are set by whoever derives from it."""

    plan: TechnicalPlan
    manifest: FixtureManifest
    work: PlannedWork
    ledger: CampaignLedger
    document: PretrainedExecutionPlan
    assignments: TechnicalAssignments
    supplement: Optional[LongDecodeSupplement]
    calibration: Optional[EquivalenceCalibration]
    results: ResultStore
    references: ReferenceStore
    cases: dict[str, PlannedCase]
    store: Any
    layers: int
    dtype: str
    transform: Distribution

    # -- dependencies
    def settled(self, case_id: str, run: int = 0) -> list[tuple[str, Any]]:
        """(operation key, settled detail) of every operation that settled a unit of this planned run."""
        out = []
        for e in self.ledger.history():
            d = e["detail"]
            if e["kind"] == "settle" and "units" in d and any(
                    (u["unit"]["slot"]["case_id"], u["unit"]["slot"]["run_index"]) == (case_id, run) for u in d["units"]):
                out.append((e["key"], d))
        return out

    def _evidence(self, case_id: str, run: int) -> Iterator[tuple[str, Result]]:
        """The results of a planned run that their execution committed to, with every file they name. A settlement
        without a commitment (TV-I2.2) keeps its charge and is no evidence here."""
        for key, d in self.settled(case_id, run):
            c = self.ledger.evidence_of(d.get("result_sha256"))
            if c is not None and c["key"] == key:
                self.results.check_payloads(key, c["payloads"])
                yield key, self.results.require(key, d["result_sha256"])

    def successful(self, case_id: str, run: int = 0) -> list[Result]:
        """The verified durable results of a planned run; empty unless ALL its sequences are there and successful."""
        c, found, seen, s, cal = self.cases.get(case_id), {}, set(), self.supplement, self.calibration
        need: set[tuple[str, int]] = set()             # an unknown name is never successful
        if c is not None:
            need = {(case_id, i) for i in range(c.sequences or c.reference_sequences or 1)}
        elif s is not None and case_id == s.supplement_id:                      # the feed and, for run 0, every regime of it
            need = {(case_id, 0)} | ({(f"{case_id}@{cap}", 0) for cap in s.assigned_caps} if run == 0 else set())
        elif cal is not None and case_id == cal.calibration_id:
            need = {(case_id, i) for i in range(len(cal.sequences))}
        for key, r in self._evidence(case_id, run):
            ok = {(x["case_id"], x["sequence_index"]) for x in r.content["sequences"] if x["successful"]} & need
            if ok:
                found[key] = r
                seen |= ok
        return list(found.values()) if need and seen >= need else []

    def dependency_problems(self, case_id: str) -> list[str]:
        """Planned prerequisites without a successful durable result, or without the owner's verified review."""
        return sorted({x for d in self.cases[case_id].depends_on for x in self._unmet(d)})

    def checkpoint_problems(self, name: str) -> list[str]:
        """Why an owner checkpoint is not passed. Who holds no verified decision never passes one."""
        return [f"{name}: needs the owner's review, a signed decision about exactly this evidence"]

    def _unmet(self, name: str) -> list[str]:
        out, todo, done = [], [name], set()
        while todo:
            d = todo.pop()
            if d in done:
                continue
            done.add(d)
            c = self.cases[d]
            if c.evidence == "owner_checkpoint":
                out += self.checkpoint_problems(d)
                todo += c.depends_on                   # what was reviewed has to be there as well
            elif c.evidence == "verification":         # inspected before this runner could exist; its own needs remain
                todo += c.depends_on
            elif not self.successful(d):
                out.append(f"{d}: no successful result")
        return sorted(out)

    # -- durable facts
    def _reader(self):
        from ...activations.store import LocalActivationStore
        from ...activations.store.reader import ActivationReader

        ns = self.assignments.provenance.namespace
        return ActivationReader(LocalActivationStore(self.store.root, namespace=None if ns == "test" else ns), strict=True)

    def _boundaries(self, capture_id: str, prompt: int) -> dict[str, tuple[int, ...]]:
        """Generated indices that open a block or a shard in ANY layer, from the published index."""
        found: dict[str, set[int]] = {k: set() for k in STORAGE_EVENTS}
        layers: dict[int, list] = {}
        index = self._reader().index(capture_id)
        for b in index.blocks if index else ():
            layers.setdefault(b.layer, []).append((b.positions.ranges[0][0] - prompt, b.shard_id))
        for blocks in layers.values():
            blocks.sort()
            for (_, before), (g, shard) in zip(blocks, blocks[1:]):
                found["block_transition"].add(g)
                if shard != before:
                    found["shard_transition"].add(g)
        return {k: tuple(sorted(i for i in v if i > 0)) for k, v in found.items()}

    def _events(self, case_id: str, index: int, f: SequenceFacts, own: Mapping[str, Sequence[int]]) -> dict[str, list[int]]:
        """Events of this sequence: the removals of its own batch, its standard boundary, and for the solo references of
        the removal family every removal that a batch of the same rows will see (planned, RP3)."""
        from .plan import removal_events

        ev: dict[str, set[int]] = {k: set(v) for k, v in own.items() if v}
        c = self.cases.get(case_id)
        if c is not None and c.case_id.startswith("solo-removal-"):
            for k, v in removal_events().get(index, {}).items():
                ev.setdefault(k, set()).update(v)
        if f.standard_boundary is not None and f.standard_boundary < f.cap:
            for k, v in CHECKPOINTS.planned_events(f.cap, standard_boundary=f.standard_boundary).items():
                ev.setdefault(k, set()).update(v)
        return {k: sorted(i for i in v if i >= 0) for k, v in ev.items()}

    def _facts(self, content: Mapping[str, Any], pos: int) -> dict[str, Any]:
        """What the execution commits to about one completed sequence: its identity, its exact ids by digest, how it
        ended, and every generated index at which the reference rule may ask for more. Read from the records and the
        published index, never from an argument."""
        row, facts = content["sequences"][pos], [SequenceFacts(
            x["sequence_id"], tuple(x["prompt"]), tuple(x["emitted"]), x["cap"], x["standard_boundary"]) for x in content["facts"]]
        f, trace = facts[pos], ReasoningTrace.model_validate(row["trace"])
        if (tuple(trace.prompt_token_ids), tuple(trace.generated_token_ids), trace.processed_generated_tokens) != (
                f.prompt_ids, f.emitted_ids, f.processed_generated) or not (
                trace.binding.attempt_id == f.sequence_id == row["attempt"]["attempt_id"]):                    # type: ignore[union-attr]
            raise SchemaError(f"{row['case_id']} sequence {row['sequence_index']}: the trace and the verified facts disagree")
        capture = CaptureManifest.from_dict(row["capture"]).capture_manifest_id if "capture" in row else None
        opened = self._boundaries(capture, len(f.prompt_ids)) if capture and content["verification"]["durable"] else {}
        events = self._events(row["case_id"], row["sequence_index"], f, compaction_events(facts)[f.sequence_id])
        return {"attempt_id": row["attempt_id"], "case_id": row["case_id"], "run_index": row["run_index"],
                "sequence_index": row["sequence_index"], "sequence_id": f.sequence_id, "prompt_tokens": len(f.prompt_ids),
                "prompt_sha256": input_digest(f.prompt_ids), "emitted_tokens": len(f.emitted_ids),
                "emitted_sha256": input_digest(f.emitted_ids), "processed": f.processed_generated,
                "logical_sha256": input_digest(f.logical_ids), "cap": f.cap, "standard_boundary": f.standard_boundary,
                "termination": row["attempt"]["termination"], "capture_id": capture,
                "boundaries": [[k, list(opened.get(k, ()))] for k in STORAGE_EVENTS],
                "events": [[k, list(v)] for k, v in sorted(events.items())]}

    def establish(self, case_id: str, index: int, run: int = 0) -> Established:
        """One completed sequence from the records that its execution committed to. Its facts are derived again and
        have to be the committed ones."""
        for key, r in self._evidence(case_id, run):
            c = self.ledger.evidence_of(r.sha256)
            for pos, row in enumerate(r.content["sequences"]):
                if (row["case_id"], row["sequence_index"]) != (case_id, index) or r.content["settlement"][pos]["failure"]:
                    continue
                if "capture" not in row or not r.content["verification"]["observed"]:
                    raise SafetyGateError(f"{case_id}: a run without capture or validator gives no reference obligations")
                made, x = self._facts(r.content, pos), r.content["facts"][pos]
                if c is None or made not in c["sequences"]:
                    raise SchemaError(f"{key}: the records of {case_id} sequence {index} are not what its execution committed to")
                f = SequenceFacts(x["sequence_id"], tuple(x["prompt"]), tuple(x["emitted"]), x["cap"], x["standard_boundary"])
                s, o, sp = row["exact"], row["original"], ReasoningTrace.model_validate(row["trace"]).sampling
                return Established(
                    key, r.sha256, case_id, run, index, row["attempt_id"], f, {k: tuple(v) for k, v in made["boundaries"]},
                    {k: tuple(v) for k, v in made["events"]}, str(made["capture_id"]),
                    {"file": o["file"], "slot": o["slot"]} if o["file"] else None,
                    {int(k): v for k, v in o["digests"].items()}, list(o["kept"]), {int(p): v for p, v in s["bad"]}, s["status"],
                    not r.content["verification"]["execution"],
                    Distribution(sp.temperature, sp.top_p) if sp.temperature > 0 else self.transform)
        raise SafetyGateError(f"{case_id} sequence {index}: no completed durable result")

    def original_states(self, e: Established, indices: Sequence[int]) -> tuple[dict[int, CacheFreeState], dict[str, dict[int, str]]]:
        """Cached states at generated indices: activations from the STORE, final states and logits from the validator.
        Every stored row is compared with the validator's digest again; what is absent stays absent."""
        reader, p0 = self._reader(), len(e.facts.prompt_ids)
        tensors = self.results.load_tensors(e.key, e.tensors["file"]) if e.tensors else {}
        slot = e.tensors["slot"] if e.tensors else None
        states, exact = {}, {"same_forward": {}, "storage": {}}                                       # type: ignore[var-annotated]
        rows: dict[int, Mapping[int, Any]] = {}
        failed: set[int] = set()
        from ...activations.store.backend import ActivationStoreError

        for L in range(self.layers):
            rows[L] = {}
            for i in indices:
                try:
                    got = reader.read(e.capture_id, L, [p0 + i]).rows.get(p0 + i)
                except ActivationStoreError:           # a damaged block: a finding of this position, never a gap to fill
                    failed.add(i)
                    continue
                if got is not None:
                    rows[L][i] = got                   # type: ignore[index]
        for i in indices:
            blocks = {L: rows[L][i] for L in rows if i in rows[L]}
            want = e.digests.get(i)
            if e.exact_status != "pass" or i in e.exact_bad:
                verdict = e.exact_bad.get(i, "failed")
            elif i in failed:
                verdict = "failed"
            elif len(blocks) != self.layers or want is None:
                verdict = "missing"
            else:
                same = all(row_digests(blocks[L].reshape(1, -1))[0].hex() == want[L] for L in blocks)
                verdict = "verified" if same else "failed"
            exact["storage"][i] = verdict
            exact["same_forward"][i] = verdict if e.execution_ok else "failed"
            if len(blocks) == self.layers and i in e.kept:
                k = e.kept.index(i)
                states[i] = CacheFreeState(blocks, tensors[f"{slot}.logits"][k], origin="original_generation", method="cached",
                                           norm_input=blocks[self.layers - 1], norm_output=tensors[f"{slot}.norm_output"][k])
        return states, exact

    def identity(self, ids: Sequence[int], method: str, binding: str) -> ReferenceIdentity:
        env = self.document.environment
        return ReferenceIdentity(
            input_binding=binding, input_ids_sha256=input_digest(ids), prefix_tokens=len(ids),
            coordinate=len(ids) - 1 if method == "isolated_prefix" else None, method=method,           # type: ignore[arg-type]
            model_files_sha256=env.model_files_sha256, tokenizer_files_sha256=env.tokenizer_files_sha256,
            configuration_sha256=self.assignments.reference_configuration(), dtype=self.dtype, attention=env.attention_backend)

    def reference_cases(self, source: str) -> dict[str, PlannedCase]:
        """Reference method -> the planned case that recomputes the sequences of ``source``."""
        return {str(c.settings.get("reference_method", "isolated_prefix")): c for c in self.plan.cases
                if c.group == "cache_free" and c.compare_with and c.compare_with[0] == source}

    def realized(self, e: Established, case_id: str, *, cap: Optional[int] = None) -> RealizedSequence:
        cap = cap or e.facts.cap
        n = min(cap - 1, e.facts.processed_generated)
        return RealizedSequence(
            case_id=case_id or e.case_id, sequence_index=e.index, sequence_id=self.work.ranked_as(e.case_id, e.index),
            seed=self.manifest.checkpoint_seed, cap=cap, processed=n,
            boundaries=tuple((k, tuple(b for b in e.boundaries.get(k, ()) if b < n)) for k in STORAGE_EVENTS),
            events=tuple((k, v) for k, v in sorted(e.events.items())))

    def _selection(self, real: RealizedSequence, policy: Optional[HybridReferencePolicy]) -> dict[str, Any]:
        if policy is not None:
            return policy.select(real.processed, cap=real.cap, seed=real.seed, sequence_id=real.sequence_id,
                                 boundaries=dict(real.boundaries), events=dict(real.events))
        return {"required": [{"index": i, "methods": ["same_forward", "storage", "isolated_prefix"]}
                             for i in sorted(real.coordinates(None))]}

    def twin(self, case_id: str, index: int) -> Optional[tuple[str, int]]:
        """The solo sequence with the same input whose references a batch row is compared with (P1-P14): the plan gives
        batches no reference work of their own."""
        c = self.cases[case_id]
        for other in (self.cases[x] for x in c.compare_with):
            if other.evidence == "natural_generation" and c.evidence == "natural_generation" and c.sequences > 1:
                if c.compare_with.index(other.case_id) == index:
                    return other.case_id, 0
            elif other.evidence == c.evidence == "controlled_feed":
                mine, rows = controlled_rows(c)[0][index], controlled_rows(other)[0]
                for i, r in enumerate(rows):
                    if (r.prefix, r.content) == (mine.prefix, mine.content) and r.steps >= mine.steps:
                        found = (other.case_id, i) if self.reference_cases(other.case_id) else self.twin(other.case_id, i)
                        if found is not None:
                            return found
        return None

    def twin_comparison(self, case_id: str, index: int, run: int = 0) -> dict[str, Any]:
        """One row of a batch, padding, removal, extension or intended-configuration case against the isolated references
        of its solo twin. Nothing is computed anew. Required are the twin's checkpoints that this row reached and every
        event of the row itself; an index without a stored original or reference is ``missing``."""
        found = self.twin(case_id, index)
        if found is None:
            raise SafetyGateError(f"{case_id} sequence {index}: the plan names no sequence to compare it with")
        e, t = self.establish(case_id, index, run), self.establish(*found)
        n, p = e.facts.processed_generated, len(e.facts.prompt_ids)
        if e.facts.prompt_ids != t.facts.prompt_ids or t.facts.logical_ids[:p + n] != e.facts.logical_ids:
            raise SchemaError(f"{case_id} sequence {index} did not process the ids of {found[0]}")
        theirs = {i for i in self.realized(t, "").coordinates(None) if i < n}
        own = select_checkpoints(n, cap=e.facts.cap, seed=self.manifest.checkpoint_seed, sequence_id=self._rank(case_id, index),
                                 events=e.events)["selected"]
        needed = sorted({c["index"] for c in own if c["reasons"] != ["random"]} | {
            i for i in theirs if i in e.digests})
        isolated: dict[int, CacheFreeState] = {}
        for i in needed:
            s = self.references.state(self.identity(e.facts.logical_ids[:p + i + 1], "isolated_prefix", found[0]), p + i)
            if s is not None:
                isolated[i] = s
        states, exact = self.original_states(e, needed)
        selection = {"required": [{"index": i, "methods": ["same_forward", "storage", "isolated_prefix"]} for i in needed]}
        got, _, tally = sequence_outcomes({"cached": states, "isolated_prefix": isolated}, selection, exact, self.transform)
        blockers = [f"{m} {i}: {o}" for m in ("same_forward", "storage", "isolated_prefix") for i, o in sorted(got[m].items())
                    if o != "verified"] or ([] if needed else ["nothing was processed, so nothing was verified"])
        return {"case_id": case_id, "run_index": run, "sequence_index": index, "twin": list(found),
                "sources": [e.result_sha256, t.result_sha256], "indices": needed,
                "twin_indices_of_other_batches": sorted(theirs - set(needed)), "blockers": blockers,
                "outcomes": [[i, m, o] for m in ("same_forward", "storage", "isolated_prefix") for i, o in sorted(got[m].items())],
                "comparisons": {"A-B": tally["A-B"].report()} if tally["A-B"].comparisons else {}}

    def compare_twin(self, case_id: str, index: int, run: int = 0) -> dict[str, Any]:
        """:meth:`twin_comparison`, kept beside the results as a summary. No later evaluation reads it."""
        out = self.twin_comparison(case_id, index, run)
        from ...generation.natural import _bytes, create_exclusive

        self.ledger.admit_administrative(len(_bytes(out)), "a comparison")
        create_exclusive(self.results.root.parent / "comparisons" / f"{content_digest(out)}.json", out)
        return out

    def _rank(self, case_id: str, index: int) -> str:
        """The name that ranks the seeded checkpoints: a batch row uses that of its twin, so both ask for the same ones."""
        found = self.twin(case_id, index) if case_id in self.cases else None
        return self.work.ranked_as(*(found or (case_id, index)))
