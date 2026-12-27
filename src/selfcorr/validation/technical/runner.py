"""The bounded technical runner: admission, execution, durable evidence, references, settlement (TV-I2.2).

One class runs a real pretrained model and an offline fixture. What differs is the authority: it decides which files
may load, which limits apply and which monitor is believed. No argument switches a check off.

Each operation follows the same order: permission and dependencies; the complete conservative bound; a durable
reservation; the work under a guard; verification from the stored activations; the guard once more; the exact bytes of
one result staged; the commitment to them in the ledger; publication; settlement. A process may end anywhere:
:meth:`TechnicalRunner.recover` completes what was committed or leaves the reservation charged. A result that lies in
the results directory without a commitment is never read as an outcome (TV-I2.2.1).

The generating run keeps, for the indices the frozen rule can ask for, the final states and logits that the validator
saw. The references run later from durable records alone (:meth:`TechnicalRunner.establish`): realized length, storage
boundaries and row removals are read back, never handed over."""

from __future__ import annotations

import math
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, NamedTuple, Optional, Sequence

from pydantic import Field, model_validator

from ...contracts.base import ContractModel
from ...contracts.capture import CaptureManifest, PositionPolicy
from ...contracts.common import NonNegStrictInt, Sha256Hex
from ...contracts.purpose import ExecutionIdentity
from ...errors import SafetyGateError, SchemaError
from ...storage.ids import content_digest
from . import numerics as N
from . import supplement as S
from .assignments import AssignedSequence, TechnicalAssignments, build_attempt, build_technical_trace
from .bounded import (BoundedStates, OriginalObserver, Replay, Spill, Watched, bounded_forward, cached_final_states,
                      execution_problems, hidden_state_digest_problems, replay_problems, selected_bytes,
                      verify_store)
from .budget import Amounts
from .calibration import EquivalenceCalibration, changed_suffix_input
from .campaign_ledger import LATEST, NONE, CampaignLedger, Operation, UnitRequest, results_of
from .compare import Distribution, LayerComparison, Tally, sequence_outcomes
from .execution import ObservedEnvironment, PretrainedExecutionPlan, require_executable
from .fixture import FixtureManifest
from .metadata import (LONGEST_TOKEN, RECOVERY_COPIES, MetadataMeter, Need, SequenceShape, control_need, ending_of, generation_need, header_bytes,
                       held, reference_need)
from .monitor import ExecutionStopped, OperationBound, OperationGuard, observe
from .outputs import Finding, findings, publish, timings, work_items
from .plan import PlannedCase, TechnicalPlan
from .reader import CampaignReader, Established
from .records import DirectComparison, SequenceEvidence
from .reference import (CHECKPOINTS, METHODS, STORAGE_EVENTS, CacheFreeState, ReferenceWork, SequenceFacts,
                        compaction_events, hybrid_coverage, select_checkpoints)
from .resources import METADATA_METHOD, OperationLimits, loading_problems
from .results import ReferenceStore, Result, ResultStore
from .work import PlannedWork, RealizedSequence


WIDE = 10**18 - 1                                      # no byte count of a disk has more digits


def dense_policy(scope: str = "generated_processed", *, status: str = "test") -> PositionPolicy:
    """Every layer and every processed position of the scope. ``status`` stays ``test`` until the owner approves one."""
    return PositionPolicy(policy_id=f"technical-dense-{scope.replace('_', '-')}", policy_version="1", purpose="physical_capture",
                          kind="every_processed_token", scope=scope, layers=None, status=status,       # type: ignore[arg-type]
                          scientific_scope="primary_layer_sweep")


class IsolatedEvidence(ContractModel):
    """A sequence judged by the isolated policy (short caps, controlled feeds): exact original, store, isolated prefix."""

    execution: ExecutionIdentity
    execution_sha256: Sha256Hex
    attempt_id: str = Field(pattern=r"^tatt_[0-9a-f]{24}$")
    numerical_policy_sha256: Sha256Hex
    checkpoint_policy_sha256: Sha256Hex = CHECKPOINTS.sha256
    realized: RealizedSequence
    outcomes: tuple[tuple[NonNegStrictInt, str, str], ...]                 # generated index, method, outcome
    qualification: str = Field(default="none", pattern="^none$")

    @model_validator(mode="after")
    def _once(self) -> "IsolatedEvidence":
        keys = [(i, m) for i, m, _ in self.outcomes]
        if len(set(keys)) != len(keys) or any(m not in METHODS for _, m in keys):
            raise ValueError("one outcome per index and method")
        return self

    def blockers(self, authoritative: RealizedSequence) -> list[str]:
        """From the receiver's own realized facts; the record's are not believed."""
        if self.realized != authoritative:
            return ["judged for other realized facts"]
        got = {(i, m): o for i, m, o in self.outcomes}
        want = {(i, m) for i in authoritative.coordinates(None) for m in ("same_forward", "storage", "isolated_prefix")}
        out = [f"{m} {i}: {got.get((i, m), 'missing')}" for i, m in sorted(want) if got.get((i, m)) != "verified"]
        out += [f"{m} {i}: {got[(i, m)]} (not required)" for i, m in sorted(set(got) - want) if got[(i, m)] != "verified"]
        return out or ([] if want else ["nothing was required, so nothing was verified"])

    def require_successful(self, authoritative: RealizedSequence) -> "IsolatedEvidence":
        problems = self.blockers(authoritative)
        if problems:
            raise SafetyGateError("no successful evidence: " + "; ".join(problems))
        return self


class Mode(NamedTuple):
    capture: bool
    durable: bool
    validator: bool
    timing_sample: bool                                # of its profile


class OperationFailed(SafetyGateError):
    """The operation ended without success. Its outcome is durable and settled."""

    def __init__(self, key: str, failure: str, message: str):
        super().__init__(f"{key}: {failure}: {message}")
        self.key, self.failure = key, failure


def _chain(exc: Optional[BaseException]) -> Iterator[BaseException]:
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def classify(exc: BaseException) -> str:
    """The failure class of an exception. ``runtime_exception`` means unknown, and unknown is never retried by itself."""
    from ...activations.store.backend import ActivationStoreError, CorruptActivationData
    from ...generation.engine import ObservationFailure, failure_reason

    links = list(_chain(exc))
    for e in links:
        if isinstance(e, ExecutionStopped):
            return e.failure
    for kind, name in ((CorruptActivationData, "checksum_failure"), (ActivationStoreError, "storage_write_failure"),
                       (ObservationFailure, "capture_failure"), (SchemaError, "integrity"), (SafetyGateError, "integrity")):
        if any(isinstance(e, kind) for e in links):
            return name
    return failure_reason(links[0]) if not isinstance(exc, KeyboardInterrupt) else "runtime_exception"


def _device_peak(model, *, reset: bool = False) -> Optional[int]:
    """Highest allocation of the accelerator since the last reset; ``None`` on a CPU, which has no memory of its own."""
    import torch

    device = next(model.parameters()).device
    if device.type != "cuda":
        return None
    if reset:
        torch.cuda.reset_peak_memory_stats(device)
    return int(torch.cuda.max_memory_allocated(device))


def _split(value: Optional[int], n: int) -> list[Optional[int]]:
    """Exact integer shares of a common amount."""
    if value is None:
        return [None] * n
    return [value // n + (1 if i < value % n else 0) for i in range(n)]


class TechnicalRunner(CampaignReader):
    """One session of one signed execution. It loads the model itself, after the machine time for that is reserved, and
    :meth:`close` accounts for everything the operations did not: loading, checks between them and idle time."""

    def __init__(self, *, authority, document: PretrainedExecutionPlan, observed: ObservedEnvironment,
                 manifest: FixtureManifest, plan: TechnicalPlan, work: PlannedWork, ledger: CampaignLedger, model_dir: Path,
                 architecture: Mapping[str, Any], parameters: Optional[int] = None, tokenizer,
                 assignments: TechnicalAssignments, limits: OperationLimits, storage_config, store, results: Path, monitor,
                 supplement: Optional[S.LongDecodeSupplement] = None, calibration: Optional[EquivalenceCalibration] = None,
                 fault: Optional[Callable[[str], None]] = None, decisions: Sequence[Any] = ()):
        require_executable(document, observed, authority)
        policy = ledger.policy
        want = {"resource allocation": (document.resource_allocation_sha256, limits.bind(ledger.configuration) if policy is None
                                        else policy.bind(limits)),
                "numerical policy": (document.numerical_policy_sha256, N.LIMITS.sha256),
                "capture configuration": (document.capture_config_sha256, content_digest(dense_policy().model_dump(mode="json"))),
                "reference policy": (document.reference_policy_sha256, plan.checkpoint_policy_sha256),
                "storage configuration": (assignments.storage, storage_config.digest()),
                "technical plan": (document.technical_plan_sha256, plan.plan_sha256)}
        wrong = [k for k, (a, b) in want.items() if a != b]
        if wrong or ledger.authority is not authority or assignments.document != document:
            raise SafetyGateError(f"the execution document names another {', '.join(wrong) or 'authority or assignment set'}")
        if policy is not None:
            problems = policy.scope_problems(document, fixture_sha256=manifest.manifest_sha256, plan=plan,
                                             storage_sha256=storage_config.digest(), phase=ledger.plan.policies["campaign_phase"])
            if limits != policy.profile.limits:
                problems.append("other operation limits than the approved profile")
            if problems:
                raise SafetyGateError("outside the approved resources: " + "; ".join(problems))
        row = int(architecture["hidden_size"]) * {"bf16": 2, "fp32": 4}[document.precision]
        if supplement is not None and supplement.block_rows != storage_config.rows_per_block(row):
            raise SafetyGateError(f"the supplement was planned for blocks of {supplement.block_rows} rows, the store writes "
                                  f"{storage_config.rows_per_block(row)}")
        self.authority, self.document, self.observed, self.manifest = authority, document, observed, manifest
        self.plan, self.work, self.ledger, self.tokenizer = plan, work, ledger, tokenizer
        self.assignments, self.limits, self.storage_config, self.store = assignments, limits, storage_config, store
        self.results = ResultStore(Path(results) / "operations")
        self.references = ReferenceStore(Path(results) / "references", complete=ledger.commit_reference,
                                         completed=ledger.reference)
        self.monitor, self.supplement, self.calibration, self._fault = monitor, supplement, calibration, fault
        self.cases = {c.case_id: c for c in plan.cases}
        self.decisions, self.policy = tuple(decisions), policy
        self._frozen = self._content()
        if assignments.plan is not plan or assignments.manifest is not manifest or type(plan).model_validate(
                plan.model_dump(mode="json")) != plan or manifest.manifest_sha256 != plan.fixture_sha256:
            raise SafetyGateError("the plan and its fixture are not the frozen ones, or the assignments use others")
        if policy is not None:
            ledger.administrative_roots = (store.root / "store.json", *(Path(results) / k for k in ("comparisons", "decisions")))
            longest = max(len(t.encode("utf-8")) for t in tokenizer.get_vocab())
            if longest > LONGEST_TOKEN:
                raise SafetyGateError(f"a token of {longest} bytes; the metadata bound assumes at most {LONGEST_TOKEN}")
            self._before_loading()                     # nothing is reserved for a session that cannot load
        self._spent, self._charged = 0, 0              # seconds and money of the operations of this session
        self._key = ledger.reserve_overhead("session", gpu_seconds=limits.session_seconds,
                                            money_minor_units=limits.money(limits.session_seconds))
        self._begun, self._billed = monitor.clock(), None if policy is not None else observe(monitor).known("billed_minor_units")
        self._initialization: Optional[float] = None
        try:
            if policy is not None:
                self._before_loading(reserved=True)    # the machine may have changed while the capacity was reserved
            self.model = model = self._load(model_dir, architecture, parameters)
            self._initialization = monitor.clock() - self._begun
        except BaseException:
            self._account()
            raise
        cfg = model.config
        self.layers, self.hidden, self.vocabulary = int(cfg.num_hidden_layers), int(cfg.hidden_size), int(cfg.vocab_size)
        self.element = next(model.parameters()).element_size()
        self.dtype = str(next(model.parameters()).dtype).removeprefix("torch.")
        self.eos = document.environment.special_tokens.eos_ids                                         # type: ignore[union-attr]
        self.transform = Distribution(manifest.sampling["temperature"], manifest.sampling["top_p"])
        self.block_rows = storage_config.rows_per_block(self.hidden * self.element)

    def _before_loading(self, *, reserved: bool = False) -> None:
        """The memory and the workspace before any weight is read (OL12, OL13, OL16). With the session ``reserved``, directly before
        the loading, also everything the reservation rested on: approval, sources, the same machine, an armed shutdown that is
        far enough away for what is left of the approved session, and the reported use (TV-1-P2.1, R2)."""
        assert self.policy is not None
        seen = observe(self.monitor)
        problems = loading_problems(self.policy.profile, seen.readings,
                                    device_memory_bytes=self.document.environment.device_memory_bytes)
        if not reserved:                              # what this look found is not left to a later one (TV-1-P4.1, R1)
            problems += self.ledger.unsafe(seen)
        if reserved:
            left = self.limits.session_seconds - math.ceil(self.monitor.clock() - self._begun)
            exceeded, why = self.ledger.consumption_problem(seen, max(left, 0)), self.ledger.stop_reason()
            until, margin = seen.known("seconds_until_shutdown"), self.policy.profile.shutdown_margin_seconds
            problems += [*seen.against(self.ledger.terms), *([exceeded] if exceeded else []), *([why[1]] if why else [])]
            if left <= 0:
                problems.append(f"the {self.limits.session_seconds} s of this session are used up")
            if until is not None and until < max(left, 0) + margin:
                problems.append(f"{until} s until the external shutdown, up to {max(left, 0)} s of loading and {margin} s to publish")
        self.ledger.remember_consumption(seen, refused=bool(problems))                # TV-1-P2.3, R4
        if problems:
            raise ExecutionStopped("resource_ceiling", "no model is loaded: " + "; ".join(problems))

    def before_weights(self) -> None:
        """Called by the loader between the verification of the files and the first weight: everything is looked at again, and the time that
        the verification and this look took is gone (TV-1-P5.1). It cannot interrupt the loading itself."""
        if self.policy is not None:
            self._before_loading(reserved=True)

    def _load(self, model_dir: Path, architecture: Mapping[str, Any], parameters: Optional[int]):
        from ...generation.authority import verify_weights
        from .preflight import load_verified_model

        model = load_verified_model(self.authority, self.document, self.observed, model_dir, architecture, parameters=parameters, supervisor=self)
        verify_weights(model)
        return model

    @property
    def session_overhead(self) -> int:
        """Seconds of this session outside its operations."""
        return max(math.ceil(self.monitor.clock() - self._begun) - self._spent, 0)

    def _account(self) -> None:
        """The provider's bill counts where it is higher than the calculated price. With a resource policy the ledger itself compares
        clock and bill, in one look. Without one, a bill that nobody can read keeps the money of the reservation."""
        seconds, billed = self.session_overhead, None
        money = self.limits.money(seconds)
        if self.policy is None:
            now = observe(self.monitor).known("billed_minor_units")
            if now is None or self._billed is None:
                money = max(money, self.limits.money(self.limits.session_seconds))
            else:
                billed = now - self._billed - self._charged
                money = max(money, billed)
        self.ledger.settle_overhead(self._key, gpu_seconds=seconds, money_minor_units=money,
                                    evidence=f"session clock {seconds} s beside {self._spent} s of operations; billed beyond "
                                             f"them: {billed}")

    def close(self) -> None:
        """Account for the session, publish its timing and every incident of this execution, and end it."""
        from ...generation.natural import create_exclusive

        root = self.results.root.parent
        elapsed = self.monitor.clock() - self._begun
        create_exclusive(root / "sessions" / f"{self._key}-{self.ledger.plan.execution_id}.json", {
            "execution_sha256": self.document.binding_sha256, "initialization_seconds": self._initialization,
            "operation_seconds": self._spent, "outside_operations_seconds": self.session_overhead, "end_to_end_seconds": elapsed,
            "idle_seconds": max(elapsed - self._spent - (self._initialization or 0), 0), "clock": "allocation clock of the monitor"})
        self._account()                                # first: nothing below may leave used machine time unsettled
        try:
            publish(root / "incidents", self.findings())
        finally:
            self.ledger.close()

    def findings(self) -> list[Finding]:
        """Every failure and open question of this execution as records for the evidence layer. They block; only an
        owner-signed decision that is verified elsewhere settles one (R7)."""
        return list(findings(self.ledger.history(), self.results.require, execution=self.document.execution,
                             document=self.document, provenance=self.assignments.provenance))

    def checkpoint_problems(self, name: str) -> list[str]:
        """The review that the signed plan of this execution names, verified against the evidence it was about."""
        from .qualification import review_problems

        return [f"{name}: {p}" for p in review_problems(self, self.decisions, self.ledger.trust, now=self.monitor.now())]

    def _content(self) -> str:
        return content_digest([None if x is None else x.model_dump(mode="json") for x in (
            self.plan, self.manifest, self.supplement, self.calibration)])

    def _unchanged(self) -> None:
        """The frozen records hold dictionaries that a caller could still change after their digests were checked."""
        if self._content() != self._frozen:
            raise SafetyGateError("the frozen plan, fixture, supplement or calibration was changed in this process")

    # -- common parts
    def _hit(self, name: str) -> None:
        if self._fault is not None:
            self._fault(name)

    def _state_bytes(self) -> int:
        """Final state and logits of one position."""
        return (self.hidden + self.vocabulary) * self.element

    def _amounts(self, *, seconds: int, storage: int, tokens: int, n: int) -> list[Amounts]:
        s, m = _split(seconds, n), _split(self.limits.money(seconds), n)
        b, t = _split(storage, n), _split(tokens, n)
        return [Amounts(generated_tokens=t[i], storage_bytes=b[i], gpu_seconds=s[i], external_calls=0, money_minor_units=m[i])
                for i in range(n)]

    def _guard(self, *, seconds: int, storage: int) -> OperationGuard:
        if self.session_overhead > self.limits.session_seconds:
            raise ExecutionStopped("resource_ceiling", f"the session used {self.session_overhead} s outside its operations, "
                                                       f"at most {self.limits.session_seconds} were reserved")
        _device_peak(self.model, reset=True)
        return OperationGuard(self.monitor, OperationBound(seconds, storage, self.limits.host_memory_bytes,
                                                           self.limits.device_memory_bytes), self.ledger.stop_reason,
                              **({} if self.policy is None else {"every_seconds": self.policy.profile.poll_seconds,
                                                                 "consumed": self.ledger.consumption_problem, "terms": self.ledger.terms,
                                                                 "margin_seconds": self.policy.profile.shutdown_margin_seconds}))

    @contextmanager
    def _watched(self, guard: OperationGuard) -> Iterator[None]:
        """The guard is asked before every forward, whoever starts it, with the longest time that this one may take."""
        def ask(_, args, kwargs) -> None:
            ids = kwargs.get("input_ids", args[0] if args else None)
            if ids is None:
                raise SafetyGateError("a forward without token ids has no bound")
            guard.during(self.limits.forward_seconds(*ids.shape))

        h = self.model.register_forward_pre_hook(ask, with_kwargs=True)
        try:
            yield
        finally:
            h.remove()

    def _usage(self, need: Optional[Need] = None) -> dict[str, Any]:
        """Bytes on disk by area, what the ledger recorded, and the processor time of this process."""
        return {"areas": {**self.store.disk_usage(), "results": self.results.bytes(),
                          "references": ResultStore(self.references.root).bytes()},
                "trusted": self.ledger.recorded_bytes, "cpu": time.process_time(), "need": need, "metadata": None if
                self.policy is None else held([self.store.root, self.results.root, self.references.root]).metadata}

    @contextmanager
    def _metered(self, need: Optional[Need]) -> Iterator[None]:
        """Records of the activation store and of finished references are refused before they are written if they do not fit
        beside the result and what the operation keeps for its own end."""
        if need is None:
            yield
            return
        room = {"store": sum(need.families[k] for k in need.families if k[:3] in ("M2 ", "M3 ", "M4 ", "M5 ")),
                "references": sum(need.families[k] for k in need.families if k.startswith("M7 "))}
        self.store.room, self.ledger.room = (MetadataMeter(room[k], f"the {k} of this operation") for k in ("store", "references"))
        try:
            yield
        except Exception as exc:
            refused = next((m.refused for m in (self.store.room, self.ledger.room) if m.refused), None)
            if refused is not None:                    # a writer reports its own class for whatever stopped it
                raise ExecutionStopped("resource_ceiling", refused) from exc
            raise
        finally:
            self.store.room = self.ledger.room = None

    def _accounting(self, content: Mapping[str, Any], before: Mapping[str, Any], guard: OperationGuard) -> dict[str, Any]:
        """Consumption by kind. The metadata is what THIS operation left behind; it bounds nothing."""
        now = self._usage()
        grown = {k: max(v - before["areas"][k], 0) for k, v in now["areas"].items()}
        items = work_items(content, state_bytes=self.hidden * self.element, layers=self.layers, retained=sum(grown.values()),
                           temporary=int(content.get("temporary_disk_bytes") or 0))
        return {"work": [w.model_dump(mode="json") for w in items], "growth_bytes": grown,
                "observed_metadata_bytes": sum(grown[k] for k in ("journal", "indexes", "records")),
                "metadata_bound": None if (need := before["need"]) is None else {
                    "bound_bytes": need.total, "kept_for_the_end_bytes": need.ending, "kept_for_recovery_bytes": need.recovery,
                    "families": {k.split()[0]: v for k, v in need.families.items() if v}, "method": METADATA_METHOD},
                "allocation_seconds": guard.seconds, "cpu_seconds": now["cpu"] - before["cpu"],
                "device_peak_bytes": _device_peak(self.model)}

    def _case(self, case_id: str) -> PlannedCase:
        c = self.cases.get(case_id)
        if c is None or case_id not in self.document.case_ids:
            raise SafetyGateError(f"{case_id} is not in the scope of this execution")
        if c.operation is not None and c.operation != self.document.operation:
            raise SafetyGateError(f"{case_id} needs an execution of {c.operation}")
        problems = self.dependency_problems(case_id)
        if problems:
            raise SafetyGateError(f"{case_id}: " + "; ".join(problems))
        return c

    # -- generation
    def run_case(self, case_id: str, run: int = 0) -> list[Result]:
        """One planned run of one case. Every batch or sequence is an operation of its own."""
        c = self._case(case_id)
        attention = c.settings.get("attention", self.document.environment.attention_backend)
        if attention != self.document.environment.attention_backend:
            raise SafetyGateError(f"{case_id} needs {attention} attention: another verified configuration and execution")
        if c.group == "cache_free":
            return self.run_references(c.compare_with[0])
        if c.group == "hidden_states":
            return [self._hidden_states(c)]
        if c.settings.get("path") == "model.generate":
            return [self._hf_generate(c, run)]
        if c.evidence == "controlled_feed":
            mode = self.mode(c, run)
            return [self._batch(b, "generated_processed" if mode.capture else None, natural=False, observe=mode.validator,
                                durable=mode.durable) for b in self.assignments.controlled(case_id, run)]
        if c.evidence == "natural_generation":
            seqs, size = self.assignments.natural(case_id, run), int(c.settings.get("batch", 1))       # type: ignore[arg-type]
            capture = {"off": None, "prompt_positions": "prompt_and_generated_processed"}.get(
                str(c.settings.get("capture")), "generated_processed")
            observe = c.settings.get("validator_hooks") != "off"
            return [self._batch(seqs[k:k + size], capture, natural=True, observe=observe) for k in range(0, len(seqs), size)]
        raise SafetyGateError(f"{case_id}: {c.evidence} is no model execution of this runner")

    @staticmethod
    def mode(c: PlannedCase, run: int) -> "Mode":
        """What runs beside the model (H13). Run 0 of a planned case is its EVIDENCE run: durable and with the validator,
        because the references read durable originals. It is a warm-up where the plan has one, so it is no timing sample.
        Later runs measure exactly their profile."""
        profile = str(c.settings.get("profile", "full_validation"))
        if profile == "inference_only":
            return Mode(False, False, False, run >= c.warmups)
        if run == 0:
            return Mode(True, True, True, profile == "full_validation" and not c.warmups)
        return {"synchronous_capture": Mode(True, False, False, True), "durable_storage": Mode(True, True, False, True),
                "full_validation": Mode(True, True, True, True)}[profile]

    def _watch_of(self, a: AssignedSequence) -> list[Watched]:
        blocks = tuple(range(self.block_rows, a.cap - 1, self.block_rows))
        s, slot = self.supplement, a.unit.slot
        if s is not None and slot.case_id == s.supplement_id:
            return [Watched(s.sequence_id, s.sequence_id, s.checkpoint_seed, cap, tuple(b for b in blocks if b < cap - 1))
                    for cap in s.assigned_caps]
        if slot.case_id.startswith("solo-removal-"):   # what a batch of the same rows will see (RP3)
            from .plan import removal_events

            planned = {i for v in removal_events().get(slot.sequence_index, {}).values() for i in v}
            blocks = tuple(sorted({*blocks, *(i for i in planned if 0 < i < a.cap - 1)}))
        return [Watched(a.assignment.assignment_id, self._rank(slot.case_id, slot.sequence_index),
                        self.manifest.checkpoint_seed, a.cap, blocks, a.standard_boundary)]

    def generation_bound(self, batch: Sequence[AssignedSequence], capture: Optional[str], observe: bool, durable: bool = True
                         ) -> tuple[int, list[int], int]:
        """(seconds, stored bytes per sequence, validator host bytes)."""
        steps, width = max(a.cap for a in batch), max(len(a.prompt) for a in batch)
        seconds = self.limits.seconds(steps=steps, tokens=len(batch) * width)
        stored, held = [], 0
        for a in batch:
            positions = 0 if capture is None or not durable else a.cap - 1 + (len(a.prompt) if capture.startswith("prompt") else 0)
            n = self.layers * self.storage_config.encoded_rows_bound(positions, self.hidden * self.element) if positions else 0
            if observe:
                fixed = set().union(*({i for b in w.boundaries for i in (b - 1, b)} | {
                    *CHECKPOINTS.early, *CHECKPOINTS.geometric(w.cap)} for w in self._watch_of(a)))
                # random, last, standard boundary and up to three indices for each other row that leaves
                count = min(a.cap - 1, len(fixed) + len(self._watch_of(a)) * (CHECKPOINTS.random + 4) + 3 * (len(batch) - 1))
                n += max(count, 0) * self._state_bytes()
                held += max(count + CHECKPOINTS.random + OriginalObserver.SPARE + 4, 1) * self._state_bytes()
            stored.append(n + self.limits.metadata_bytes_per_sequence)
        return seconds, stored, min(held * len(batch), self.limits.validator_host_bytes)

    def _batch(self, batch: Sequence[AssignedSequence], capture: Optional[str], *, natural: bool, observe: bool = True,
               durable: bool = True) -> Result:
        seconds, stored, host = self.generation_bound(batch, capture, observe, durable)
        self._workload(batch)
        need = self._generation_need(batch, capture, observe, durable)
        if capture is not None and not durable:        # everything stays in host memory until the operation ends
            held_rows = sum(a.cap - 1 + (len(a.prompt) if capture.startswith("prompt") else 0) for a in batch) * self.layers
            if held_rows * self.hidden * self.element > self.limits.host_memory_bytes:
                raise SafetyGateError(f"{held_rows * self.hidden * self.element} bytes of activations in host memory, at most "
                                      f"{self.limits.host_memory_bytes} are approved")
        shares = self._amounts(seconds=seconds, storage=0, tokens=0, n=len(batch))
        meta = _split(None if need is None else need.total, len(batch))
        if need is not None:                           # tensors with their headers, the copies of repairs, metadata
            extra = _split(header_bytes(2 * len(batch)) + (
                RECOVERY_COPIES * len(batch) * self.storage_config.shard_max_bytes if capture and durable else 0), len(batch))
            stored = [b - self.limits.metadata_bytes_per_sequence + (x or 0) + (m or 0) for b, x, m in zip(stored, extra, meta)]
        requests = [UnitRequest(a.unit, s.model_copy(update={"storage_bytes": b, "generated_tokens": a.cap}), metadata=m)
                    for a, s, b, m in zip(batch, shares, stored, meta)]
        self._unchanged()
        with self.ledger.working():
            guard, before = self._guard(seconds=seconds, storage=sum(stored)), self._usage(need)
            op = self.ledger.admit(requests, execution_plan_sha256=self.document.binding_sha256)
            self._hit("admitted")
            try:
                with self._metered(need):
                    content, states = self._generate(op, batch, capture, natural, observe, durable, host, guard)
                made = [self._facts(content, i) for i, f in enumerate(states) if f is None]
            except Exception as exc:  # noqa: BLE001 - every failure is recorded with its class
                self._failed(op, exc, guard, before)
            return self._finish(op, content, states, guard, before, made=made)

    def _finish(self, op: Operation, content: dict[str, Any], failures: Sequence[Optional[str]], guard: OperationGuard,
                before: Mapping[str, Any], tokens: Optional[Sequence[int]] = None, references: Sequence[ReferenceWork] = (),
                made: Sequence[Mapping[str, Any]] = ()) -> Result:
        """Commit to the outcome, publish it, settle it. Work that ended beyond its time or without a safeguard keeps its
        evidence and is no success; a result that does not fit into the reservation is not published."""
        stop = guard.complete()
        if stop is not None:
            failures, made = [f or stop.failure for f in failures], ()
            content = {**content, "sequences": [{**x, "successful": False} for x in content["sequences"]],
                       "stopped": {"class": stop.failure, "message": str(stop)[:2000]}}
        n = len(op.attempts)
        tokens = tokens if tokens is not None else [int(x.get("emitted", 0)) for x in content["sequences"]]
        accounting = self._accounting({**content, "settlement": [{"references": list(r)} for r in references or [NONE] * n]},
                                      before, guard)
        seconds = max(guard.seconds, 1)
        shares = self._amounts(seconds=seconds, storage=0, tokens=0, n=n)

        def build(basis: Mapping[str, int], stored: Sequence[int], metadata: Optional[Sequence[dict]] = None) -> dict[str, Any]:
            return {**content, "accounting": {**accounting, "storage": dict(basis)}, "settlement": [
                {"attempt_id": a.attempt_id, "state": "failed" if f else "completed", "failure": f, "consumed": s.model_copy(
                    update={"generated_tokens": t, "storage_bytes": b}).model_dump(mode="json"), "references": list(r), **m}
                for a, f, s, t, r, b, m in zip(op.attempts, failures, shares, tokens, references or [NONE] * n, stored, metadata or [{}] * n,
                                               strict=True)]}

        # only a success without a finding returns metadata: every other outcome has incidents that are still to be written
        clean = not any(failures) and all(x["successful"] for x in content["sequences"])
        need = before["need"]
        basis, final = self._sized(op, build, self._written(before), self._payloads(content), made, **({} if need is None else {
            "metadata": self._metadata_written(before), "clean": clean}))
        if basis["total_bytes"] > basis["reserved_bytes"] or need is not None and basis["metadata_bytes"] > need.work:
            self._failed(op, ExecutionStopped("resource_ceiling", f"the finished operation needs {basis['total_bytes']} bytes, "
                                                                  f"{basis['reserved_bytes']} were reserved: {basis}"), guard, before)
        self._spent, self._charged = self._spent + seconds, self._charged + self.limits.money(seconds)
        return self._conclude(op, final, basis, self._payloads(content), made)

    @staticmethod
    def _payloads(content: Mapping[str, Any]) -> list[dict[str, Any]]:
        files = [x["original"]["file"] for x in content["sequences"] if (x.get("original") or {}).get("file")]
        return [f for i, f in enumerate(files) if f not in files[:i]]

    def _written(self, before: Mapping[str, Any]) -> int:
        """Measured bytes that the operation left so far: every area and its own records in the ledger."""
        now = self._usage()
        return sum(max(v - before["areas"][k], 0) for k, v in now["areas"].items()) + now["trusted"] - before["trusted"]

    def _metadata_written(self, before: Mapping[str, Any]) -> int:
        now = self._usage()
        return max(now["metadata"] - before["metadata"], 0) + now["trusted"] - before["trusted"]

    def _sized(self, op: Operation, build: Callable[..., dict[str, Any]], measured: int, payloads, made, *,
               metadata: Optional[int] = None, clean: bool = False) -> tuple[dict[str, int], dict[str, Any]]:
        """(storage by kind, final content). The size of a result is part of the result. So everything that is still to
        be written is serialized once with :data:`WIDE` for each number that depends on a size. The real numbers have at
        most as many digits and nothing else differs, so the real bytes are at most these. Exact is what was measured,
        proven bounds are the three sizes that follow. The staged and the published result are one file. ``metadata``
        is what was measured of it; it is sized in the same way and returns to its pool only from a ``clean`` operation."""
        reserved = sum(a.reserved.storage_bytes or 0 for a in op.attempts)
        names, n = ("measured_bytes", "result_bytes_bound", "commitment_bytes_bound", "settlement_bytes_bound", "total_bytes",
                    "reserved_bytes", *(() if metadata is None else ("metadata_bytes", "metadata_reserved_bytes"))), len(op.attempts)
        said = lambda x: () if metadata is None else ([{"metadata": y} for y in x],)  # noqa: E731 - no argument without a policy
        whole = lambda c: {**c, "execution_sha256": self.document.binding_sha256}  # noqa: E731
        draft = whole(build(dict.fromkeys(names, WIDE), [WIDE] * n, *said([WIDE] * n)))
        size = len(self.results.serialize(op.key, draft))
        record = self.ledger.commitment(op, results_of(draft["settlement"], "0" * 64), result_sha256="0" * 64, result_bytes=WIDE,
                                        payloads=payloads, sequences=made, at=LATEST)
        commitment, settlement = self.ledger.closing_bytes(op, record)
        amount = measured + size + commitment + settlement
        meta = None if metadata is None else metadata + size + commitment + settlement
        basis = dict(zip(names, (measured, size, commitment, settlement, amount, reserved, meta, sum(op.metadata))))
        if max(basis.values()) > WIDE:
            raise SafetyGateError("an impossible size")
        stated = _split(meta if clean or meta is not None and meta > sum(op.metadata) else None, n)
        return basis, whole(build(basis, [x or 0 for x in _split(amount, n)], *said(stated)))

    def _conclude(self, op: Operation, content: Mapping[str, Any], basis: Mapping[str, int], payloads, made) -> Result:
        """Stage, commit, publish, settle. The outcome is in the commitment, so a process that ends after it loses
        nothing, and one that ends before it has proven nothing."""
        raw, mark = self.results.serialize(op.key, content), self.ledger.recorded_bytes
        if len(raw) > basis["result_bytes_bound"]:
            raise SafetyGateError(f"{op.key}: {len(raw)} bytes of result, at most {basis['result_bytes_bound']} were computed")
        sha = self.results.stage(op.key, raw)
        self._hit("staged")
        outcome = results_of(content["settlement"], sha)
        self.ledger.commit(op, self.ledger.commitment(op, outcome, result_sha256=sha, result_bytes=len(raw), payloads=payloads,
                                                      sequences=made))
        self._hit("committed")
        result = self.results.publish(op.key, sha, len(raw))
        self._hit("published")
        self.ledger.settle_operation(op, outcome, evidence=f"result {sha}", result_sha256=sha)
        if self.ledger.recorded_bytes - mark > basis["commitment_bytes_bound"] + basis["settlement_bytes_bound"]:
            raise SafetyGateError(f"{op.key}: the ledger wrote more than was computed")
        self._hit("settled")
        return result

    def _failed(self, op: Operation, exc: Exception, guard: OperationGuard, before: Mapping[str, Any]) -> None:
        """No result: the class of the failure decides. An unknown exception is offered to the ledger, which accepts
        it as an interruption only on a notice of the provider. What was used beyond the reservation is stated as it is;
        everything else keeps its reservation."""
        kind, n, seconds = classify(exc), len(op.attempts), guard.seconds
        if self.ledger.commitment_of(op) is not None:  # only what follows the commitment failed. Recovery completes it
            raise exc
        self._spent, self._charged = self._spent + seconds, self._charged + self.limits.money(seconds)
        kept = [sum(getattr(a.reserved, k) or 0 for a in op.attempts) for k in ("gpu_seconds", "money_minor_units", "storage_bytes")]
        over = {k: _split(x, n) for k, x, y in zip(("gpu_seconds", "money_minor_units"), (seconds, self.limits.money(seconds)), kept)
                if x > y}

        def used(stored: Sequence[Optional[int]]) -> list[Amounts]:
            return [Amounts(storage_bytes=b, **{k: v[i] for k, v in over.items()}) for i, b in enumerate(stored)]

        def build(basis: Mapping[str, int], stored: Sequence[int], metadata: Optional[Sequence[dict]] = None) -> dict[str, Any]:
            return {"kind": "failure", "sequences": [], "failure": {
                "class": kind, "message": f"{type(exc).__name__}: {exc}"[:2000], "started": guard.started is not None},
                "accounting": {"storage": dict(basis), "allocation_seconds": seconds}, "settlement": [
                    {"attempt_id": a.attempt_id, "state": "failed", "failure": kind, "consumed": u.model_dump(mode="json"),
                     "references": list(NONE), **m}
                    for a, u, m in zip(op.attempts, used(stored if basis["total_bytes"] > kept[2] else [None] * n), metadata or [{}] * n)]}

        written = self._written(before)
        if kind == "runtime_exception":
            done = self.ledger.interrupted(op, progressed_at=guard.checked_at, used=used(
                _split(written, n) if written > kept[2] else [None] * n))
            kind = str(done[0].failure)
        else:
            basis, content = self._sized(op, build, written, (), (), **({} if before["need"] is None else {
                "metadata": self._metadata_written(before)}))
            self._conclude(op, content, basis, (), ())
        raise OperationFailed(op.key, kind, str(exc)[:500]) from exc

    def _workload(self, batch: Sequence[AssignedSequence]) -> None:
        """The physical batch against the signed document: rows and the columns the cache really allocates."""
        w = self.document.workload
        width = max(len(a.prompt) for a in batch) + max(a.cap for a in batch)
        if len(batch) > w.batch_rows or width > (w.allocated_context or 0):
            raise SafetyGateError(f"{len(batch)} rows of {width} columns; the execution document names {w.batch_rows} of "
                                  f"{w.allocated_context}")

    def _generate(self, *args) -> tuple[dict[str, Any], list[Optional[str]]]:
        """The writer thread and the buffers of a sink live exactly as long as its operation, however that ends."""
        sinks: list[Any] = []
        try:
            return self._generated(sinks, *args)
        finally:
            for sink in sinks:
                sink.release()

    def _generated(self, sinks, op, batch, capture, natural, observe, durable, held, guard
                   ) -> tuple[dict[str, Any], list[Optional[str]]]:
        from ...activations.capture import CaptureConfig, OriginalActivationCapture, build_capture_manifest, validate_capture
        from ...activations.store import CaptureStorage
        from ...activations.store.reader import manifest_sha256
        from ...generation.engine import ENGINE, DecodingSession

        requests = [a.request(u.number) for a, u in zip(batch, op.attempts)]
        names = {r.sequence_id: a for r, a in zip(requests, batch)}
        sink = observer = None
        if capture is not None:
            positions = sum(a.cap - 1 + (len(a.prompt) if capture.startswith("prompt") else 0) for a in batch)
            cfg = CaptureConfig(dense_policy(capture), max_vectors=max(1, positions * self.layers),
                                max_bytes=max(1, positions * self.layers * self.hidden * self.element))
            if durable:
                sink = CaptureStorage(self.store, self.storage_config).make_sink(max_vectors=cfg.max_vectors,
                                                                                 max_bytes=cfg.max_bytes)
                sinks.append(sink)
            observer = OriginalActivationCapture(cfg, sink=sink)
        replay = None
        if natural and observe:
            sp = batch[0].sampling
            replay = Replay(tuple(r.sequence_id for r in requests), tuple(a.seed for a in batch), tuple(a.cap for a in batch),
                            sp.temperature, sp.top_p, frozenset(self.eos))
        guard.before()
        started = time.perf_counter()
        seen: Optional[OriginalObserver] = None
        with self._watched(guard):
            session = DecodingSession(self.model, requests, eos_token_ids=self.eos, pad_token_id=self.tokenizer.pad_token_id,
                                      observer=observer)
            error: Optional[Exception] = None
            try:
                if observe:
                    seen = OriginalObserver(self.model, [w for a in batch for w in self._watch_of(a)], max_held_bytes=held,
                                            prompt=bool(capture and capture.startswith("prompt")), replay=replay)
                    with seen:
                        session.run()
                else:
                    session.run()
            except Exception as exc:  # noqa: BLE001 - completed rows of the batch keep their outcome
                error = exc
                session.fail(exc)
            finally:
                session.close()
        elapsed = time.perf_counter() - started
        self._hit("generated")
        outcomes, kind = session.outcomes(), None if error is None else classify(error)
        if error is not None and all(o.termination == "error" for o in outcomes):
            raise error
        broken = [o.sequence_id for o in outcomes if o.termination == "error"]
        facts = [SequenceFacts(o.sequence_id, tuple(o.prompt_token_ids), tuple(
            o.partial_generated_token_ids if o.termination == "error" else o.generated_token_ids), a.cap, a.standard_boundary)
            for o, a in zip(outcomes, batch)]
        rows, failures = [], []                        # type: tuple[list[dict[str, Any]], list[Optional[str]]]
        captures: dict[str, CaptureManifest] = {}
        for o, a, u in zip(outcomes, batch, op.attempts):
            row: dict[str, Any] = {"case_id": a.unit.slot.case_id, "run_index": a.unit.slot.run_index,
                                   "sequence_index": a.unit.slot.sequence_index, "attempt_id": u.attempt_id,
                                   "binding": a.binding.model_dump(mode="json"),
                                   "assignment": a.assignment.model_dump(mode="json"), "successful": False}
            m = None
            if o.termination != "error" and observer is not None:
                pol = a.assignment.generation_policy
                m = build_capture_manifest(
                    o.capture, attempt_id=o.sequence_id, model_id=pol.model_id, model_revision=pol.model_revision,
                    tokenizer_revision=pol.tokenizer_revision, prompt_token_count=len(o.prompt_token_ids),
                    emitted=o.emitted_generated_tokens, processed=o.processed_generated_tokens, views=o.views,
                    provenance=a.assignment.provenance)
                validate_capture(o.capture, m, assignment_id=a.assignment.assignment_id)
                if sink is not None:
                    sink.finalize_completed(m, manifest_sha256(m), a.assignment.provenance)
                captures[o.sequence_id] = m
                row["capture"] = m.to_dict()
            previous = None if u.number == 1 else "process_interrupted"
            if u.number == 2:
                previous = self.ledger.first_failure(u.unit)
            attempt = build_attempt(a, u.number, o, document=self.document, engine=ENGINE, capture=m, previous_failure=previous,
                                    attention=self.model.config._attn_implementation)
            row["attempt"] = attempt.model_dump(mode="json")
            row["emitted"] = len(o.partial_generated_token_ids) if o.termination == "error" else o.emitted_generated_tokens
            if o.termination != "error":
                row["trace"] = build_technical_trace(
                    a, attempt, o, document=self.document, template_sha256=self.assignments.template, capture=m,
                    decode=lambda ids: self.tokenizer.decode(list(ids), skip_special_tokens=False)).model_dump(mode="json")
            rows.append(row)
            failures.append(kind if o.termination == "error" else None)
        self._hit("stored")
        problems: list[str] = []
        if seen is not None:
            problems = execution_problems(seen, facts, eos_ids=self.eos, interrupted=broken)
            if natural:
                problems += replay_problems(seen, [f for f in facts if f.sequence_id not in broken])
        exact = None
        if seen is not None and sink is not None:
            exact = self._read_back(seen, facts, captures, broken)
        if seen is not None:
            tensors, entries = self._original_evidence(seen, facts, names, captures, broken)
            entry = self.results.save_tensors(op.key, "original", tensors) if tensors else None
            for row, f in zip(rows, facts):
                row["original"] = {**entries.get(f.sequence_id, {}), "file": entry}
        for i, (row, f) in enumerate(zip(rows, facts)):
            if failures[i]:
                continue
            bad = {} if exact is None else {p: v for (s, p), v in exact.bad.items() if s == f.sequence_id}
            row["exact"] = None if exact is None else {
                "status": "fail" if bad or exact.status == "fail" else exact.status,
                "bad": sorted((p - len(f.prompt_ids), v) for p, v in bad.items())}
            broken_store = exact is not None and exact.status == "fail"
            if problems or broken_store:
                failures[i] = "integrity"
            row["successful"] = not failures[i]
        content = {"kind": "generation", "sequences": rows, "facts": [
            {"sequence_id": f.sequence_id, "prompt": list(f.prompt_ids), "emitted": list(f.emitted_ids), "cap": f.cap,
             "standard_boundary": f.standard_boundary, "failed": f.sequence_id in broken} for f in facts],
            "verification": {
                "observed": seen is not None, "durable": sink is not None, "execution": problems, "draws": seen.draws if seen else 0,
                "store": None if exact is None else {"expected": exact.expected, "verified": exact.verified,
                                                     "declared": exact.declared, "status": exact.status,
                                                     "problems": exact.problems, "problem_count": exact.problem_count},
                "validator_peak_host_bytes": seen.peak_held_bytes if seen else 0},
            "interruption": None if error is None else {"class": kind, "message": f"{type(error).__name__}: {error}"[:2000]},
            "timing_seconds": {
                "prefill": outcomes[0].prefill_seconds, "decode": max((o.decode_seconds or 0 for o in outcomes), default=0),
                **timings(observer.measurements() if observer is not None else {}),
                "end_to_end_generation": elapsed, "note": "host clocks of one physical batch; they overlap and are never added"}}
        self._controls(batch, facts, content)
        return content, failures

    def _controls(self, batch, facts, content) -> None:
        """A control repeats a question with one thing changed; without capture the ids must stay the same."""
        c = self.cases.get(batch[0].unit.slot.case_id)
        if c is None or c.group != "control" or not c.compare_with:
            return
        source = self.successful(c.compare_with[0])
        same = bool(source) and source[0].content["facts"][0]["emitted"] == list(facts[0].emitted_ids)
        binding = c.settings.get("capture") == "off"
        content["control"] = {"source": c.compare_with[0], "same_ids": same, "binding": binding}
        if binding:                                    # another attention backend may differ; that is a finding to read
            content["sequences"][0]["successful"] &= same

    def _read_back(self, seen, facts, captures, broken):
        """Through a new store handle: nothing of the writer is reused."""
        reader, stored = self._reader(), {}
        ids = {s: m.capture_manifest_id for s, m in captures.items()}
        for s, cid in ids.items():
            index = reader.index(cid)
            for b in index.blocks if index else ():
                stored.setdefault((s, b.layer), []).extend(b.positions.positions())
        return verify_store(seen, facts, lambda s, L, p: reader.read(ids[s], L, list(p)).rows, stored, interrupted=broken)

    def _original_evidence(self, seen, facts, names, captures, broken) -> tuple[dict[str, Any], dict[str, dict]]:
        """What later comparisons may ask about the original run, limited to the indices of the frozen rule."""
        import torch

        states, tensors, entries = cached_final_states(seen, facts), {}, {}
        events, forwards = compaction_events(facts), None
        from .reference import expected_forwards

        forwards = expected_forwards(facts)
        for n, f in enumerate(f for f in facts if f.sequence_id not in broken):
            a = names[f.sequence_id]
            wanted: set[int] = set()
            opened = self._boundaries(captures[f.sequence_id].capture_manifest_id, len(f.prompt_ids)) if \
                f.sequence_id in captures else {k: () for k in STORAGE_EVENTS}
            ev = self._events(a.unit.slot.case_id, a.unit.slot.sequence_index, f, events[f.sequence_id])
            for w in self._watch_of(a):
                processed = min(w.cap - 1, f.processed_generated)
                both = {k: [i for b in v if b < processed for i in (b - 1, b)] for k, v in opened.items()}
                got = select_checkpoints(processed, cap=w.cap, seed=w.seed, sequence_id=w.ranked_as, events={**ev, **both})
                wanted |= {c["index"] for c in got["selected"]}
            kept = [i for i in sorted(wanted) if (f.sequence_id, i) in states]
            if kept:
                for j, name in enumerate(("norm_output", "logits")):
                    tensors[f"{n}.{name}"] = torch.stack([states[(f.sequence_id, i)][j] for i in kept])
            digests = {}
            for i in sorted(wanted):
                row = next(r.row for r in forwards[i + 1].rows if r.sequence_id == f.sequence_id)
                digests[str(i)] = [d[0].hex() for d in seen.digests[i + 1][row]]
            entries[f.sequence_id] = {"slot": n, "kept": kept, "digests": digests, "wanted": len(wanted)}
        return tensors, entries

    # -- references
    def run_references(self, source: str) -> list[Result]:
        """Every reference that the plan asks for about the sequences of one executed case."""
        cases = self.reference_cases(source)
        if not cases:
            raise SafetyGateError(f"{source}: the plan contains no reference about it")
        for c in cases.values():
            self._case(c.case_id)
        n = next(iter(cases.values())).reference_sequences
        return [self._reference_sequence(self.establish(source, i), cases) for i in range(n)]

    def _forward(self, ids, positions, method, *, visit=None) -> BoundedStates:
        return bounded_forward(self.model, ids, positions, method=method, max_held_bytes=self.limits.reference_host_bytes,
                               visit=visit)

    def _isolated(self, e: Established, index: int, attempt: Optional[str]) -> tuple[CacheFreeState, ReferenceWork]:
        """The prefix that ends at ``index``: a finished one with the same complete identity, or one forward."""
        ids = e.facts.logical_ids[:len(e.facts.prompt_ids) + index + 1]
        name = self.identity(ids, "isolated_prefix", f"{e.case_id}#{e.index}")
        have = self.references.state(name, len(ids) - 1)
        if have is not None:
            return have, NONE
        if attempt is None:
            raise SafetyGateError("a new reference forward needs its admitted unit")
        s = self._forward(ids, (len(ids) - 1,), "isolated_prefix")
        self.references.save(name, s, attempt)
        return s.state(len(ids) - 1), ReferenceWork(1, len(ids))

    def _operation(self, requests: Sequence[UnitRequest], *, seconds: int, need: Optional[Need], realized=(), established_by=None,
                   work: Callable[[Operation], tuple[dict[str, Any], list[Optional[str]], list[ReferenceWork]]]) -> Result:
        self._unchanged()
        with self.ledger.working():
            storage = sum(r.bound.storage_bytes or 0 for r in requests) + self.limits.temporary_disk_bytes
            guard, before = self._guard(seconds=seconds, storage=storage), self._usage(need)
            op = self.ledger.admit(requests, execution_plan_sha256=self.document.binding_sha256, realized=realized,
                                   established_by=established_by)
            self._hit("admitted")
            try:
                guard.before()
                started = time.perf_counter()
                with self._watched(guard), self._metered(need):
                    content, failures, done = work(op)
                content = {**content, "timing_seconds": {"reference": time.perf_counter() - started, "note":
                           "forwards, comparison and reading of the originals"}}
            except Exception as exc:  # noqa: BLE001 - every failure is recorded with its class
                self._failed(op, exc, guard, before)
            return self._finish(op, content, failures, guard, before, tokens=[0] * len(requests), references=done)

    def _requests(self, units, sizes: Sequence[int], tensors: Sequence[int], positions: int
                  ) -> tuple[list[UnitRequest], int, Optional[Need]]:
        """``tensors``: payload that each unit may store; ``positions``: judged indices."""
        seconds = self.limits.seconds(tokens=sum(sizes))
        shares = self._amounts(seconds=seconds, storage=0, tokens=0, n=len(units))
        need = None if self.policy is None else reference_need(
            units, positions=positions, cases=1 + any(u.slot.method == "complete_causal" for u in units))
        meta = _split(None if need is None else need.total, len(units))
        stored = [b + (self.limits.metadata_bytes_per_sequence if m is None else m) for b, m in zip(tensors, meta)]
        return [UnitRequest(u, s.model_copy(update={"storage_bytes": b}), ReferenceWork(1, n), m)
                for u, s, b, n, m in zip(units, shares, stored, sizes, meta)], seconds, need

    def _generation_need(self, batch: Sequence[AssignedSequence], capture: Optional[str], observe: bool, durable: bool
                         ) -> Optional[Need]:
        if self.policy is None:
            return None
        return generation_need([a.unit for a in batch], [SequenceShape(
            len(a.prompt), a.cap, 0 if capture is None or not durable else a.cap - 1 + (len(a.prompt) if capture.startswith("prompt") else 0),
            a.cap - 1 if observe else 0, len((a.prompt_text or "").encode("utf-8")) + a.cap * LONGEST_TOKEN) for a in batch],
            layers=self.layers, hidden=self.hidden, dtype=self.dtype, element=self.element, config=self.storage_config)

    def _stored_reference(self) -> int:
        return selected_bytes(self.model, 1) + (0 if self.policy is None else header_bytes(self.layers + 3))

    def _reference_sequence(self, e: Established, cases: Mapping[str, PlannedCase]) -> Result:
        """B at every selected prefix and, for the hybrid candidate, C once over the processed sequence; then all pairs."""
        policy = self.plan.reference_policy if "complete_causal" in cases else None
        main = cases["isolated_prefix"]
        real = [self.realized(e, c.case_id) for c in cases.values()]
        mine = next(r for r in real if r.case_id == main.case_id)
        selection = self._selection(mine, policy)
        prompt, ids = len(e.facts.prompt_ids), e.facts.logical_ids
        coordinates = sorted(mine.coordinates(policy))
        todo = [(i, self.assignments.reference(
            case_id=main.case_id, method="isolated_prefix", ids=ids[:prompt + i + 1], planned_by=self.plan.plan_sha256,
            sequence_index=e.index, coordinate=i)) for i in coordinates]
        # a prefix that exists already is an obligation like the others: its unit is admitted and settles without a forward
        units, sizes = [u for _, u in todo], [prompt + i + 1 for i, _ in todo]
        stored = [self._stored_reference()] * len(units)
        if policy is not None and coordinates:
            units.append(self.assignments.reference(
                case_id=cases["complete_causal"].case_id, method="complete_causal", ids=ids, planned_by=self.plan.plan_sha256,
                sequence_index=e.index))
            sizes.append(len(ids))
            stored.append(0)
        rows = [{"case_id": c.case_id, "run_index": 0, "sequence_index": e.index, "successful": False} for c in cases.values()]
        if not units:
            raise SafetyGateError(f"{e.case_id} sequence {e.index}: no processed position, so there is no reference to "
                                  "compute and nothing is verified")
        requests, seconds, need = self._requests(units, sizes, stored, len(selection["required"]))

        def work(op: Operation):
            states: dict[str, dict[int, CacheFreeState]] = {"isolated_prefix": {}}
            attempts = {u.unit_id: a.attempt_id for u, a in zip(units, op.attempts)}
            done, reused = {}, 0                       # type: tuple[dict[str, ReferenceWork], int]
            for i, u in todo:
                states["isolated_prefix"][i], cost = self._isolated(e, i, attempts.get(u.unit_id))
                done[u.unit_id] = cost
                reused += not cost.forwards
                self._hit("reference")
            peak = 0
            if policy is not None:
                required = [r["index"] for r in selection["required"]]
                c = self._forward(ids, tuple(prompt + i for i in required), "complete_causal")
                states["complete_causal"], peak = {i: c.state(prompt + i) for i in required}, c.held_bytes
                done[units[-1].unit_id] = ReferenceWork(1, len(ids))
            judged = self._judge(e, mine, policy, selection, states, op.attempts[0].attempt_id)
            for r in rows:
                r["successful"] = not judged["blockers"]
            content = {"kind": "references", "source": {"operation": e.key, "result_sha256": e.result_sha256,
                                                        "attempt_id": e.attempt_id}, "sequences": rows,
                       "realized": mine.model_dump(mode="json"), "reused_forwards": reused, "peak_host_bytes": peak, **judged}
            return content, [None] * len(units), [done[u.unit_id] for u in units]

        return self._operation(requests, seconds=seconds, need=need, realized=real, established_by=e.result_sha256, work=work)

    def _judge(self, e: Established, real: RealizedSequence, policy, selection, references, attempt: str) -> dict[str, Any]:
        """Direct comparisons and the evidence record, judged by its own rules from the authoritative facts."""
        states, exact = self.original_states(e, [r["index"] for r in selection["required"]])
        got, pairs, tally = sequence_outcomes({"cached": states, **references}, selection, exact, e.sampling)
        common = dict(execution=self.assignments.execution("reference_computation"), attempt_id=attempt,
                      numerical_policy_sha256=N.LIMITS.sha256)
        if policy is None:
            evidence: Any = IsolatedEvidence(**common, execution_sha256=self.document.binding_sha256, realized=real, outcomes=[
                (i, m, o) for m in ("same_forward", "storage", "isolated_prefix") for i, o in sorted(got[m].items())])
            blockers = evidence.blockers(self.realized(e, real.case_id, cap=real.cap))
        else:
            basis = selection["basis"]
            evidence = SequenceEvidence(
                **common, execution_plan_sha256=self.document.binding_sha256, basis=basis,
                configuration_sha256=self.assignments.reference_configuration(),
                coverage=hybrid_coverage(selection, got, sequence_id=real.sequence_id, policy=policy), comparisons=[
                    DirectComparison(pair=p, index=i, outcome=o) for (p, i), o in sorted(pairs.items())])     # type: ignore[arg-type]
            again = self._selection(self.realized(e, real.case_id, cap=real.cap), policy)["basis"]
            blockers = evidence.blockers(again)
        return {"evidence": evidence.model_dump(mode="json"), "evidence_kind": type(evidence).__name__, "blockers": blockers,
                "comparisons": {k: t.report() for k, t in tally.items() if t.comparisons},
                "reference_method_status": "unqualified candidate" if policy else "isolated prefixes"}

    # -- supplement and calibration
    def _suffix(self, ids: Sequence[int], other: Sequence[int], shared: int, *, positions: Sequence[int]
                ) -> tuple[BoundedStates, Tally, int]:
        """Complete forward and equal-length forward with another suffix: ALL shared positions of every layer."""
        rows = shared + 1
        with Spill(rows, max_bytes=self.limits.temporary_disk_bytes) as disk:
            first = self._forward(ids, positions, "complete_causal", visit=disk.write)
            compare = LayerComparison(disk)
            self._forward(other, (shared,), "changed_suffix", visit=compare)
            if compare.layers != self.layers + 1:
                raise SchemaError(f"{compare.layers} of {self.layers + 1} layers were compared")
            return first, compare.tally, disk.bytes

    def run_supplement(self, ids: Sequence[int], other: Sequence[int], run: int = 0) -> list[Result]:
        """One uninterrupted cached feed. Run 0 is also judged at every regime."""
        s = self.supplement
        if s is None:
            raise SafetyGateError("no long-decode supplement is selected")
        if s.supplement_id not in self.document.case_ids:
            raise SafetyGateError(f"{s.supplement_id} is not in the scope of this execution")
        problems = [x for d in self.cases["smoke-complete"].depends_on for x in self._unmet(d)]
        if problems:
            raise SafetyGateError(f"{s.supplement_id} follows the smoke: " + "; ".join(problems))
        out = [self._batch([self.assignments.long_decode(ids, run)], "generated_processed", natural=False)]
        if run == 0:
            out += [self._regime(self.establish(s.supplement_id, 0, run), ids, other, cap) for cap in s.assigned_caps]
        return out

    def _regime(self, e: Established, ids: Sequence[int], other: Sequence[int], cap: int) -> Result:
        s, policy = self.supplement, self.work.supplement_policy
        assert s is not None
        p, n = s.starting_context_tokens, s.processed(cap)
        opened = {k: tuple(e.boundaries.get(k, ())) for k in STORAGE_EVENTS}
        selection = S.realized_selection(s, cap, opened, processed=e.facts.processed_generated, policy=policy)
        real = [RealizedSequence(
            case_id=s.supplement_id, sequence_index=0, sequence_id=s.sequence_id, seed=s.checkpoint_seed, cap=c,
            processed=s.processed(c), boundaries=tuple((k, tuple(b for b in opened[k] if b < s.processed(c))) for k in STORAGE_EVENTS))
            for c in s.assigned_caps]
        mine = next(r for r in real if r.cap == cap)
        special = self.assignments.special
        changed, shared = S.changed_suffix(s, ids, other, cap, bos_id=special.bos_id, special_ids=special.all_special_ids)
        whole = e.facts.logical_ids[:p + n]
        coordinates = sorted(mine.coordinates(policy))

        def unit(method: str, given: Sequence[int], coordinate: Optional[int] = None, regime: Optional[int] = None):
            return self.assignments.reference(case_id=s.supplement_id, method=method, ids=given, planned_by=s.supplement_sha256,
                                              coordinate=coordinate, regime=regime)

        todo = [(i, unit("isolated_prefix", whole[:p + i + 1], i)) for i in coordinates]
        fresh = [(i, u) for i, u in todo if self.references.record(self.identity(
            whole[:p + i + 1], "isolated_prefix", f"{e.case_id}#0")) is None]
        units = [u for _, u in fresh] + [unit("complete_causal", whole, regime=cap), unit("changed_suffix", changed.logical_ids, regime=cap)]
        sizes = [p + i + 1 for i, _ in fresh] + [len(whole), len(changed.logical_ids)]
        requests, seconds, need = self._requests(units, sizes, [self._stored_reference()] * len(fresh) + [0] * 2, len(selection["required"]))

        def work(op: Operation):
            attempts = {u.unit_id: a.attempt_id for u, a in zip(units, op.attempts)}
            required = [r["index"] for r in selection["required"]]
            isolated, reused = {}, 0
            for i, u in todo:
                isolated[i], cost = self._isolated(e, i, attempts.get(u.unit_id))
                reused += not cost.forwards
                self._hit("reference")
            c, tally, spilled = self._suffix(whole, changed.logical_ids, p + shared, positions=[p + i for i in required])
            judged = self._judge_regime(e, mine, policy, selection, {
                "isolated_prefix": isolated, "complete_causal": {i: c.state(p + i) for i in required}}, op.attempts[0].attempt_id)
            if tally.zone != "green":
                judged["blockers"].append(f"changed suffix: {tally.zone}")
            content = {"kind": "regime", "regime": cap, "source": {"operation": e.key, "result_sha256": e.result_sha256,
                                                                   "attempt_id": e.attempt_id},
                       "sequences": [{"case_id": f"{s.supplement_id}@{cap}", "run_index": 0, "sequence_index": 0,
                                      "successful": not judged["blockers"]}], "realized": mine.model_dump(mode="json"),
                       "reused_forwards": reused, "suffix": {**tally.report(), "shared_positions": p + shared + 1},
                       "peak_host_bytes": c.held_bytes, "temporary_disk_bytes": spilled, **judged}
            return content, [None] * len(units), [ReferenceWork(1, x) for x in sizes]

        return self._operation(requests, seconds=seconds, need=need, realized=real, established_by=e.result_sha256, work=work)

    def _judge_regime(self, e, mine, policy, selection, references, attempt) -> dict[str, Any]:
        states, exact = self.original_states(e, [r["index"] for r in selection["required"]])
        got, pairs, tally = sequence_outcomes({"cached": states, **references}, selection, exact, self.transform)
        evidence = SequenceEvidence(
            execution=self.assignments.execution("reference_computation"), execution_plan_sha256=self.document.binding_sha256,
            attempt_id=attempt, numerical_policy_sha256=N.LIMITS.sha256, basis=selection["basis"],
            configuration_sha256=self.assignments.reference_configuration(),
            coverage=hybrid_coverage(selection, got, sequence_id=mine.sequence_id, policy=policy), comparisons=[
                DirectComparison(pair=p, index=i, outcome=o) for (p, i), o in sorted(pairs.items())])         # type: ignore[arg-type]
        # the basis again, from the store and the frozen supplement
        s = self.supplement
        fresh = self._boundaries(e.capture_id, len(e.facts.prompt_ids))
        again = S.realized_selection(s, mine.cap, fresh, processed=e.facts.processed_generated, policy=policy)["basis"]  # type: ignore[arg-type]
        return {"evidence": evidence.model_dump(mode="json"), "evidence_kind": "SequenceEvidence",
                "blockers": evidence.blockers(again), "comparisons": {k: t.report() for k, t in tally.items() if t.comparisons},
                "reference_method_status": "unqualified candidate"}

    def run_calibration(self, index: int, donor: Sequence[int]) -> Result:
        """RP11 for one calibration sequence whose isolated references exist: C against A at
        every required coordinate and against B at every isolated one, and the suffix control over all shared positions. It adds no generation attempt."""
        cal = self.calibration
        if cal is None or not 0 <= index < len(cal.sequences):
            raise SafetyGateError("no such sequence of a selected equivalence calibration")
        if cal.calibration_id not in self.document.case_ids:
            raise SafetyGateError(f"{cal.calibration_id} is not in the scope of this execution")
        planned = cal.sequences[index]
        source = self.cases[planned.source_case_id]
        e = self.establish(source.case_id, 0)
        ids = e.facts.logical_ids
        if len(ids) > planned.tokens:
            raise SchemaError(f"{source.case_id}: {len(ids)} processed positions, at most {planned.tokens} were planned")
        main = self.reference_cases(source.case_id)["isolated_prefix"]
        real = self.realized(e, main.case_id)
        policy = self.plan.reference_policy if "complete_causal" in self.reference_cases(source.case_id) else None
        selection = self._selection(real, policy) if policy else {"required": [
            {"index": i, "methods": list(METHODS)} for i in sorted(real.coordinates(None))]}
        coordinates, p = [r["index"] for r in selection["required"]], len(e.facts.prompt_ids)
        prefixes = sorted(real.coordinates(policy))    # where the plan recomputes an isolated prefix
        if not coordinates:
            raise SafetyGateError(f"{source.case_id}: no processed position")
        control = changed_suffix_input(e.facts, donor, special_ids=self.assignments.special.all_special_ids)
        units = [self.assignments.reference(case_id=cal.calibration_id, method=m, ids=x, planned_by=cal.sha256, sequence_index=index)
                 for m, x in (("complete_causal", ids), ("changed_suffix", control.ids))]
        requests, seconds, need = self._requests(units, [len(ids)] * 2, [0] * 2, len(coordinates))

        def work(op: Operation):
            c, tally, spilled = self._suffix(ids, control.ids, control.last_equal_position, positions=[p + i for i in coordinates])
            isolated: dict[int, CacheFreeState] = {}
            for i in prefixes:
                s = self.references.state(self.identity(ids[:p + i + 1], "isolated_prefix", f"{e.case_id}#{e.index}"), p + i)
                if s is not None:
                    isolated[i] = s
            states, exact = self.original_states(e, coordinates)
            got, pairs, by = sequence_outcomes({"cached": states, "isolated_prefix": isolated, "complete_causal": {
                i: c.state(p + i) for i in coordinates}}, selection, exact, e.sampling)
            wanted = [("A-C", i) for i in coordinates] + [(k, i) for k in ("A-B", "B-C") for i in prefixes]
            blockers = [f"{k} {i}: {pairs.get((k, i), 'missing')}" for k, i in wanted if pairs.get((k, i)) != "verified"]
            blockers += [f"{m} {i}: {o}" for m in ("same_forward", "storage") for i, o in sorted(got[m].items()) if o != "verified"]
            if tally.zone != "green":
                blockers.append(f"changed suffix: {tally.zone}")
            return {"kind": "calibration", "sequences": [{"case_id": cal.calibration_id, "run_index": 0, "sequence_index": index,
                                                          "successful": not blockers}],
                    "source": {"operation": e.key, "result_sha256": e.result_sha256, "attempt_id": e.attempt_id}, "blockers": blockers,
                    "comparisons": {k: t.report() for k, t in by.items()}, "suffix": {
                        **tally.report(), "shared_positions": control.last_equal_position + 1}, "temporary_disk_bytes": spilled,
                    "reference_method_status": "unqualified candidate"}, [None, None], [ReferenceWork(1, len(ids))] * 2

        return self._operation(requests, seconds=seconds, need=need, work=work)

    # -- technical controls
    def _hidden_states(self, c: PlannedCase) -> Result:
        """Built-in ``hidden_states`` against the validator's hooks, on the processed ids of the source."""
        e = self.establish(c.compare_with[0], 0)
        unit = self.assignments.reference(case_id=c.case_id, method="hidden_states", ids=e.facts.logical_ids,
                                          planned_by=self.plan.plan_sha256)
        requests, seconds, need = self._requests([unit], [len(e.facts.logical_ids)], [0], 1)

        def work(op: Operation):
            problems = hidden_state_digest_problems(self.model, e.facts.logical_ids)
            return {"kind": "hidden_states", "blockers": problems, "sequences": [
                {"case_id": c.case_id, "run_index": 0, "sequence_index": 0, "successful": not problems}]}, [None], [
                ReferenceWork(1, len(e.facts.logical_ids))]

        return self._operation(requests, seconds=seconds, need=need, work=work)

    def _hf_generate(self, c: PlannedCase, run: int) -> Result:
        """``model.generate`` on the same prompt and seed. Its ids are the reference for the engine's trajectory."""
        import torch

        a = self.assignments.natural(c.case_id, run)[0]
        source = self.successful(c.compare_with[0])[0].content["facts"][0]
        need = None if self.policy is None else control_need(a.unit, tokens=a.cap)
        seconds, stored = self.limits.seconds(steps=a.cap, tokens=len(a.prompt)), (
            self.limits.metadata_bytes_per_sequence if need is None else need.total)
        share = self._amounts(seconds=seconds, storage=stored, tokens=a.cap, n=1)[0]

        def work(op: Operation):
            from ...generation.authority import authorize_model

            authorize_model(self.model)
            device = next(self.model.parameters()).device
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []), torch.inference_mode():
                torch.manual_seed(a.seed)
                ids = torch.tensor([a.prompt], dtype=torch.long, device=device)
                out = self.model.generate(
                    input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=a.sampling.temperature,
                    top_p=a.sampling.top_p, top_k=0, max_new_tokens=a.cap, eos_token_id=list(self.eos),
                    pad_token_id=self.tokenizer.pad_token_id, use_cache=True)
            got = out[0, len(a.prompt):].tolist()
            same = got == source["emitted"]
            return {"kind": "hf_generate", "ids": got, "control": {"source": c.compare_with[0], "same_ids": same}, "sequences": [
                {"case_id": c.case_id, "run_index": run, "sequence_index": 0, "successful": same, "emitted": len(got),
                 "binding": a.binding.model_dump(mode="json")}]}, [None], [NONE]

        self._unchanged()
        with self.ledger.working():
            guard, before = self._guard(seconds=seconds, storage=stored), self._usage(need)
            op = self.ledger.admit([UnitRequest(a.unit, share, metadata=None if need is None else need.total)], execution_plan_sha256=self.document.binding_sha256)
            try:
                guard.before()
                with self._watched(guard):
                    content, failures, _ = work(op)
            except Exception as exc:  # noqa: BLE001 - every failure is recorded with its class
                self._failed(op, exc, guard, before)
            return self._finish(op, content, failures, guard, before)

    # -- after an interruption
    def recover(self) -> dict[str, str]:
        """:func:`finish_interrupted` for this execution."""
        return finish_interrupted(self.ledger, self.store, self.results, self.document)


def finish_interrupted(ledger: CampaignLedger, store, results: ResultStore, document: PretrainedExecutionPlan) -> dict[str, str]:
    """Operations of an ended process: complete those whose execution committed to an outcome, hand the others to the
    ledger. Returns operation -> what happened. Nothing is executed and nothing is retried here. A committed result
    that is not there or not the committed one stops the recovery: its reservation stays charged.

    It needs no model and no new capacity, so it also works with an ``accounting_only`` ledger when every pool is used up:
    permission to finish is no permission to compute (MB11). What a repair of the store writes has to fit into metadata that
    was reserved and never written."""
    from ...activations.store.recovery import recover_store

    out = {}
    for op in ledger.open_operations():
        c = ledger.commitment_of(op)
        if c is None:
            if ledger.policy is not None:
                kept = ending_of([a.unit for a in op.attempts], max(a.reserved.generated_tokens or 0 for a in op.attempts))
                store.room = MetadataMeter(max(ledger.unused_metadata([results.root.parent, store.root]) - kept, 0), "this recovery")
            try:
                recover_store(store)                   # committed blocks stay evidence; unfinished ones are never data
            finally:
                store.room = None
            found = results.found(op.key)
            done = ledger.recover(op, uncommitted=found)
            out[op.key] = f"failed: {done[0].failure}" + (" (a result without a commitment was not used)" if found else "")
            continue
        results.check_payloads(op.key, c["payloads"])
        result = results.publish(op.key, c["result"]["sha256"], c["result"]["bytes"])
        if result.content["settlement"] != c["settlement"] or result.content["execution_sha256"] != document.binding_sha256:
            raise SchemaError(f"{op.key}: the durable result belongs to other work")
        ledger.recover(op, result.sha256)
        out[op.key] = "continued from its durable result"
    return out
