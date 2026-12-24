"""Bounded collection rounds inside ONE owner-authorized execution (M8; D-331, D-342; corrected M8.1, D-347, D-350,
D-351; M8.2, D-354).

:class:`~selfcorr.research.rounds.RoundController` admits, executes, recovers and records rounds;
:class:`~selfcorr.authorization.ledger.ExecutionLedger` holds what the owner authorized for the whole execution. This
module connects them: before a round, the most it may consume is reserved in every dimension; afterwards the
reservation is settled from the controller's and the collection's durable records. A round therefore admits only what
still fits the CUMULATIVE authorization, a resumed execution keeps its earlier charges, and work interrupted at any
point stays reserved until the durable records show what happened.

* **What the approval covers (D-351).** The plan names the operation, the environment, and - in its ``policies``, see
  :func:`collection_policies` - the candidate frame in its predetermined order, the controller's tasks, horizons,
  adequacy, stopping and backlog settings and the per-question bound. All of it is compared before anything is
  reserved, admitted or run. The number of questions per round, pauses and resumptions are scheduling and need no
  new approval.
* **Who may work (D-347).** Only the ledger's current session, and only while the approval is valid at that moment -
  also when it continues work reserved earlier. After expiry or revocation finished work is still accounted for,
  without a single model forward, and unfinished work stays reserved.
* **Storage (D-350).** Where activations are stored, the per-question bound is derived from the capture plan, token
  limit, retries and storage configuration that will run; a smaller one is refused. Use is the measured growth of
  the stores, not a caller's figure; a round that used more than its bound stops further admission.
* **Free space (D-354).** A reservation is accounting, not disk space: other programs may have used the disk since.
  Work reserved earlier therefore starts or continues only if the free space measured NOW covers what it may still
  write (:func:`remaining_storage`) plus the staging space. Otherwise the round pauses: finished work is accounted
  for, the reservation and the admission stay as they are, and the same approval continues when space is available.

Pressure on a budget changes only HOW MANY questions a round admits. Token limits, layers, positions, eligibility,
order and population targets are inputs of the frozen protocol and are never touched. Nothing is deleted and data
that could be released later is not counted as free. Offline synthetic execution only: the controller refuses
everything else.
"""

from __future__ import annotations

import shutil
from dataclasses import asdict, dataclass
from typing import Callable, Optional, Sequence

from ..authorization.ledger import ExecutionLedger, LedgerRefused
from ..authorization.verify import AuthorizationRefused
from ..contracts.operation_readiness import BINDING_FIELDS, EvidenceBinding
from ..errors import ConfigError
from ..generation.natural import StoreIntegrityError
from ..storage.ids import canonical_json, content_digest
from ..validation.preflight import ELEMENT_BYTES, QuestionStorage, question_storage
from .rounds import RoundController, _retry_open, admission_frame

#: the operations whose approval covers natural-collection rounds (an approval of anything else enables none)
COLLECTION_OPERATIONS = ("pilot_2k", "bulk_natural_generation")


@dataclass(frozen=True)
class PerQuestionBound:
    """The most one admitted question may consume (conservative, from the frozen protocol). ``storage_bytes`` covers
    every attempt, ``copies`` durable copies and the declared ``metadata_bytes`` of one copy."""

    generation_attempts: int
    generated_tokens: int
    storage_bytes: int
    metadata_bytes: Optional[int] = None
    copies: int = 1

    @classmethod
    def from_protocol(cls, protocol, *, storage_bytes: int, metadata_bytes: Optional[int] = None,
                      copies: int = 1) -> "PerQuestionBound":
        if protocol.technical_retry_limit is None:
            raise ConfigError("the technical retry limit is unset: the attempts of a question are unbounded")
        attempts = protocol.technical_retry_limit + 1
        return cls(generation_attempts=attempts,
                   generated_tokens=attempts * protocol.generation_policy.sampling.max_new_tokens,
                   storage_bytes=storage_bytes, metadata_bytes=metadata_bytes, copies=copies)

    @classmethod
    def from_environment(cls, env, candidates: Sequence, *, metadata_bytes: int, copies: int) -> "PerQuestionBound":
        """The bound of what ``env`` really captures and stores (see :func:`activation_storage`)."""
        need = activation_storage(env, candidates, metadata_bytes=metadata_bytes, copies=copies)
        if need is None:
            raise ConfigError("this environment stores no activations: its storage bound has to be declared")
        return cls.from_protocol(env.protocol, storage_bytes=need.total, metadata_bytes=metadata_bytes, copies=copies)

    def times(self, n: int) -> dict[str, int]:
        return {"questions": n, "generation_attempts": n * self.generation_attempts,
                "generated_tokens": n * self.generated_tokens, "storage_bytes": n * self.storage_bytes}


@dataclass(frozen=True)
class AuthorizedRound:
    #: "ran" | "budget_exhausted" | "awaiting_recovery" | "not_authorized" (finished work was accounted for; nothing
    #: was started because the approval is no longer valid or the session only accounts) | "insufficient_storage"
    #: (the same, because the disk cannot hold the rest of work reserved earlier; it resumes when there is space)
    status: str
    record: Optional[object]            # the CollectionRoundRecord of the call, when the controller ran
    reserved_questions: int
    detail: str = ""


def execution_binding(env) -> EvidenceBinding:
    """What a collection environment will really run. The configuration digest covers its complete execution identity:
    protocol (roles, sampling and token limits, seeds, retries), engine, precision, batching, prompt and capture."""
    i = env.identity()
    return EvidenceBinding(config_sha256=content_digest(i), model_id=i["model_id"], model_revision=i["model_revision"],
                           tokenizer_revision=i["tokenizer_revision"], release_id=i["dedup_release_id"])


def _binding_problems(plan, env) -> list[str]:
    """The approved plan must name exactly what this environment runs. A random-weight or scripted executor has no
    model or tokenizer revision; only a synthetic test plan may then name a placeholder."""
    real = execution_binding(env)
    problems = []
    for f in BINDING_FIELDS:
        approved, actual = getattr(plan.bound, f), getattr(real, f)
        if actual is None and (f in ("inventory_sha256", "verifier_config_sha256") or plan.purpose == "synthetic_test"):
            continue
        if approved != actual:
            problems.append(f"{f}: approved {approved!r}, about to run {actual!r}")
    return problems


def collection_policies(controller: RoundController, candidates: Sequence, bound: PerQuestionBound) -> dict[str, str]:
    """The part of a collection's identity the environment does not contain, for :attr:`ExecutionPlan.policies` of
    the PROPOSAL. Digests make it exact, the readable entries make it reviewable. The digest of the candidate frame
    covers every candidate and its predetermined position; the order in which a caller lists them does not matter."""
    ordered, frame = admission_frame(candidates)
    c = controller.configuration
    cells = ", ".join(t if h is None else f"{t} within {h} tokens" for t, h in c["tasks"]) or "none"
    return {
        "collection.candidates": f"{len(ordered)} questions in predetermined order, sha256 {frame}",
        "collection.controller": f"sha256 {content_digest(c)}",
        "collection.tasks": cells,
        "collection.adequacy": canonical_json(c["thresholds"]) if c["thresholds"] else
        "no threshold: adequacy never stops the collection",
        "collection.annotation_backlog_limit": str(c["annotation_backlog_limit"] or "none"),
        "collection.per_question_bound": canonical_json(asdict(bound)),
    }


def check_collection_approval(plan, env, controller: RoundController, candidates: Sequence,
                              bound: PerQuestionBound) -> None:
    """Everything the approval must cover, compared before any reservation, admission or forward."""
    problems = []
    if plan.operation not in COLLECTION_OPERATIONS:
        problems.append(f"operation: {plan.operation} does not include natural collection "
                        f"({' or '.join(COLLECTION_OPERATIONS)} does)")
    problems += _binding_problems(plan, env)
    real = collection_policies(controller, candidates, bound)
    for k in sorted(set(real) | {k for k in plan.policies if k.startswith("collection.")}):
        if plan.policies.get(k) != real.get(k):
            problems.append(f"{k.partition('.')[2].replace('_', ' ')}: approved {plan.policies.get(k) or 'nothing'!r}, "
                            f"about to run {real.get(k)!r}")
    if problems:
        raise LedgerRefused("the approved plan does not cover this collection:\n  - " + "\n  - ".join(problems))


def activation_storage(env, candidates: Sequence, *, metadata_bytes: Optional[int], copies: int
                       ) -> Optional[QuestionStorage]:
    """What one question of this frame may store at most, from the bound capture plan, token limit, retry limit and
    storage configuration. ``None`` when the environment writes no activations to a store."""
    ex, p = env.executor, env.protocol
    durable = getattr(ex, "capture_storage", None)
    if durable is None:
        return None
    if p.technical_retry_limit is None:
        raise ConfigError("the technical retry limit is unset: the attempts of a question are unbounded")
    sel, cfg = ex.capture.selection, ex.model.config
    tokens = p.generation_policy.sampling.max_new_tokens              # the last one is normally not processed
    if sel.scope == "prompt_and_generated_processed":
        tokens += max((len(env.render(env.pool.question(a.canonical_question_id).wording_text)[0])
                       for a in candidates), default=0)
    if sel.kind == "fixed_interval":
        tokens = -(-tokens // sel.interval_tokens)
    return question_storage(tokens=tokens, layers=len(ex.capture.layers(int(cfg.num_hidden_layers))),
                            row_bytes=int(cfg.hidden_size) * ELEMENT_BYTES[ex.dtype], copies=copies,
                            attempts=p.technical_retry_limit + 1, storage=durable.config,
                            metadata_bytes=metadata_bytes)


def _check_bound(controller: RoundController, env, candidates: Sequence, bound: PerQuestionBound) -> None:
    if controller.estimate > bound.storage_bytes:
        raise ConfigError("the storage bound per question is below the controller's admission estimate")
    real = PerQuestionBound.from_protocol(env.protocol, storage_bytes=bound.storage_bytes,
                                          metadata_bytes=bound.metadata_bytes, copies=bound.copies)
    if bound != real:
        raise ConfigError("the per-question bound is not the one of the protocol that runs")
    need = activation_storage(env, candidates, metadata_bytes=bound.metadata_bytes, copies=bound.copies)
    if need is not None and bound.storage_bytes < need.total:
        raise ConfigError(f"the storage bound per question is understated: {bound.storage_bytes} bytes stated, up to "
                          f"{need.total} possible with this capture plan and storage configuration "
                          f"({need.encoded_payload} encoded payload and {need.metadata} metadata, {need.copies} "
                          "copies). Nothing was admitted; no scientific setting is reduced to fit")


def _stored_bytes(store, durable) -> int:
    """Everything the activation store holds (staging, journals, shards, indexes, records, quarantine) and the
    collection's own records; its rebuildable search index is not counted."""
    return sum(durable.store.disk_usage().values()) + sum(
        p.stat().st_size for p in store.root.rglob("*.json") if p.is_file())


def durable_usage(controller: RoundController, store, candidates: Sequence, bound: PerQuestionBound,
                  measured_storage: Optional[int] = None) -> tuple[dict[str, int], int]:
    """Cumulative use according to durable records, and how many admitted questions are still in flight. A failed
    attempt that recorded no token count is charged at its full limit: unknown use is never zero.
    ``measured_storage`` (stores with activations) replaces the controller's figure where it is larger."""
    st = controller._load()
    per_attempt = bound.generated_tokens // bound.generation_attempts
    attempts = tokens = 0
    for a in candidates:
        if a.assignment_id not in st["admitted"]:
            continue
        for t in store.state(a).attempts:
            if t.status == "planned":
                continue
            attempts += 1
            tokens += per_attempt if t.emitted_generated_tokens is None else t.emitted_generated_tokens
    return ({"questions": len(st["admitted"]), "generation_attempts": attempts, "generated_tokens": tokens,
             "storage_bytes": max(st["committed_bytes"], measured_storage or 0)},
            len(set(st["admitted"]) - set(st["commits"])))


def remaining_storage(controller: RoundController, store, env, candidates: Sequence, bound: PerQuestionBound) -> int:
    """The most the admitted, unfinished work may still write (M8.2, D-354); 0 when no generation remains.

    An unfinished question needs its whole bound, less one encoded payload for every attempt already dispatched: an
    interrupted attempt is never continued, and what it wrote is no longer free. Nothing else is deducted - neither
    the metadata allowance nor copies not known to exist - and no measured size is taken as proof of unused space.
    A question of the open reservation that is finished still needs its further copies."""
    need = activation_storage(env, candidates, metadata_bytes=bound.metadata_bytes, copies=bound.copies)
    if need is None:
        return 0
    payload = need.encoded_payload // bound.generation_attempts                    # one attempt, one copy
    state = controller._load()
    admitted = state["admitted"]
    current = max(admitted.values(), default=None)                # one reservation covers exactly one admission
    unfinished = copies = 0
    for a in candidates:
        if a.assignment_id not in admitted:
            continue
        st = store.state(a)
        used = sum(1 for t in st.attempts if t.status != "planned")
        if a.assignment_id not in state["commits"] and used < bound.generation_attempts and not _final(store, a, st):
            unfinished += bound.storage_bytes - used * payload
        elif admitted[a.assignment_id] == current:
            copies += (bound.copies - 1) * (used * payload + need.metadata)
    return unfinished + copies if unfinished else 0


def _final(store, a, st) -> bool:
    """Durable records prove that recovery ends this question without another forward."""
    if st.accepted_attempt_id is not None:
        return True
    if st.last is None or st.last.status == "planned":
        return False
    if st.last.status == "failed_technical":
        return not _retry_open(store, a)
    try:
        return store.read_completion(st.last.attempt_id) is not None
    except StoreIntegrityError:                       # unreadable evidence proves nothing
        return False


def _settle(ledger: ExecutionLedger, key: str, usage: dict[str, int], evidence: str) -> None:
    before = {k: v["settled"] for k, v in ledger.usage().items()}
    # stored bytes are charged as the largest amount seen: space that disappears is never handed back
    usage = {**usage, "storage_bytes": max(usage["storage_bytes"], before["storage_bytes"])}
    delta = {k: usage[k] - before[k] for k in usage}
    if any(v < 0 for v in delta.values()):
        raise LedgerRefused(f"{key}: the durable collection records show less use than was already settled "
                            f"({delta}); owner review required")
    ledger.settle(key, delta, evidence=evidence)


def run_authorized_round(ledger: ExecutionLedger, controller: RoundController, store, env, candidates: Sequence, *,
                         batch: int, bound: PerQuestionBound, bytes_for: Callable, eligibility_for: Callable,
                         fault: Optional[Callable[[str], None]] = None,
                         free_bytes: Optional[Callable[[], int]] = None, **controller_kw) -> AuthorizedRound:
    """Settle or resume interrupted work, then run at most one round of up to ``batch`` new questions within the
    remaining authorization. ``fault`` also receives ``before_round`` and ``before_settlement``. ``free_bytes``
    replaces the measured free space of the activation store's volume (test seam)."""
    if not isinstance(batch, int) or isinstance(batch, bool) or batch < 1:
        raise ConfigError("the round batch size is an explicit positive integer")
    if ledger.production_purpose != "scientific":
        raise LedgerRefused("the accounting of a technical campaign never pays for a research round")
    _check_bound(controller, env, candidates, bound)
    check_collection_approval(ledger.plan, env, controller, candidates, bound)
    with ledger.working():
        return _round(ledger, controller, store, env, candidates, batch, bound, bytes_for, eligibility_for, fault,
                      free_bytes, controller_kw)


def _round(ledger, controller, store, env, candidates, batch, bound, bytes_for, eligibility_for, fault, free_bytes,
           controller_kw) -> AuthorizedRound:
    hit = fault or (lambda _s: None)
    durable = getattr(env.executor, "capture_storage", None)
    # measured free space already excludes everything written (test seam: ``free_bytes``)
    measure = free_bytes or (lambda: shutil.disk_usage(durable.store.root).free)
    if durable is not None and not ledger.accounting_only:
        ledger.baseline("stored-bytes", _stored_bytes(store, durable))

    def usage_now() -> tuple[dict[str, int], int]:
        measured = None if durable is None else bound.copies * max(
            0, _stored_bytes(store, durable) - ledger.baseline("stored-bytes", 0))
        return durable_usage(controller, store, candidates, bound, measured)

    outstanding = sorted(ledger.outstanding())
    if len(outstanding) > 1:
        raise LedgerRefused(f"several unsettled rounds {outstanding}; owner review required")
    continuing = bool(outstanding)
    usage, in_flight = usage_now()
    settled = ledger.usage()["questions"]["settled"]
    if not outstanding and usage["questions"] != settled:
        raise LedgerRefused(f"{usage['questions']} questions are admitted but {settled} are accounted for; work "
                            "outside the authorized accounting")
    if outstanding and not in_flight and usage["questions"] > settled and controller._load()["open_intent"] is None:
        _settle(ledger, outstanding[0], usage, "collection history after an interruption before settlement")
        outstanding = []
    admit_new, resumed = True, bool(outstanding)
    if outstanding:                                   # interrupted: the same reservation covers the same work
        key = outstanding[0]
        n = ledger.outstanding()[key]["questions"]
        admit_new = usage["questions"] == settled     # once admitted, the reservation covers no further question
    else:
        why = ledger.authorization_problems()
        if why and continuing:
            return AuthorizedRound("not_authorized", None, 0, "finished work was accounted for; no new work starts: "
                                   + "; ".join(why))
        if why:
            raise AuthorizationRefused(why)
        over = ledger.overruns()
        if over:
            raise LedgerRefused(f"earlier work used more than its approved per-question bound ({over}); the bound does "
                                "not hold, so nothing more is admitted under it (a corrected plan is needed)")
        left = {k: v["remaining"] for k, v in ledger.usage().items()}
        one = bound.times(1)
        room = {k: left[k] // one[k] for k in one if one[k]}
        if durable is not None:
            # staging space is needed once per round and is reusable, which it is only after this round's reservation
            # is settled
            room["free disk space"] = max(0, measure() - durable.config.temporary_bytes_bound) // one["storage_bytes"]
        n = min([batch, *room.values()])
        if n < 1:
            short = [k.replace("_", " ") for k, v in room.items() if v < 1]
            return AuthorizedRound("budget_exhausted", None, 0, "the remaining authorization or space does not cover "
                                   f"one more question ({', '.join(short)}); nothing was admitted")
        key = f"round-{len(ledger._load()[0]):06d}"
        ledger.reserve(key, bound.times(n))
    hit("before_round")
    # valid now? A reservation, an open ledger and an interrupted round are not permission to run a model
    why = ledger.authorization_problems()
    if why:
        reason = "no valid authorization: " + "; ".join(why)
        earlier = controller_kw.get("owner_pause")
        controller_kw = {**controller_kw, "owner_pause": f"{earlier}; {reason}" if earlier else reason}
    short = ""
    if resumed and durable is not None and not why and not controller_kw.get("owner_pause") \
            and not controller_kw.get("integrity_failure"):       # M8.2 (D-354): those start no forward anyway
        held = ledger.outstanding()[key]["storage_bytes"]
        remaining = held if admit_new else remaining_storage(controller, store, env, candidates, bound)
        if remaining:
            staging, free = durable.config.temporary_bytes_bound, measure()
            grown = usage["storage_bytes"] - ledger.usage()["storage_bytes"]["settled"]
            if not admit_new and grown > held:
                short = (f"the reserved work already stored {grown} bytes, more than the {held} reserved: its bound "
                         "does not hold, so the space it still needs is not established (owner review)")
            elif free < remaining + staging:
                short = (f"{free} bytes are free; the work reserved earlier may still write {remaining} bytes and "
                         f"needs {staging} bytes of staging space")
    if short and admit_new:                           # nothing admitted, so nothing to reconcile either
        return AuthorizedRound("insufficient_storage", None, n, "nothing was admitted; the reservation stays charged: "
                               f"{short}")
    if short:                                         # finished work is reconciled without a forward (D-285)
        controller_kw = {**controller_kw, "owner_pause": "not enough established disk space for the work reserved "
                                                         "earlier"}
    # the reservation just made is the budget of this call; the controller sees that work is still covered
    rec = controller.run_round(store, env, candidates, batch=n, bytes_for=bytes_for, eligibility_for=eligibility_for,
                               budget_remaining=n, fault=fault, admit_new=admit_new, **controller_kw)
    usage, in_flight = usage_now()
    if in_flight:
        reason = short or "; ".join(why)
        return AuthorizedRound("not_authorized" if why else "insufficient_storage" if short else "awaiting_recovery",
                               rec, n, f"{in_flight} admitted question(s) are unfinished; their reservation stays "
                               "charged" + (f": {reason}" if reason else ""))
    if why and usage["questions"] == settled:         # absent records prove no zero use to an ended approval
        return AuthorizedRound("not_authorized", rec, n, "nothing was admitted; the reservation stays charged: "
                               + "; ".join(why))
    hit("before_settlement")
    _settle(ledger, key, usage, f"collection round {rec.round_id}")
    if why:
        return AuthorizedRound("not_authorized", rec, 0, "finished work was accounted for; no new work starts: "
                               + "; ".join(why))
    if short:
        return AuthorizedRound("insufficient_storage", rec, 0, "the work reserved earlier needed no further generation "
                               "and was accounted for; no new work starts in this call")
    return AuthorizedRound("ran", rec, n)
