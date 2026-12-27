"""One complete execution chain of any purpose, for adversarial tests (TV-I2.1). Assignment, attempt, trace, capture
manifest and storage record are built by the production contracts around a real random-weight CPU run whose
activations are really stored. A chain labelled technical or scientific is a FABRICATED test object: no such execution
took place, and it exists to show that consumers refuse it."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Optional

from ..contracts.collection import CollectionAssignment, GenerationAttempt, collection_assignment_id
from ..contracts.collection import GenerationPolicyRef, generation_attempt_id
from ..contracts.common import RecordProvenance, SamplingParams
from ..contracts.purpose import ORIGIN_KINDS, ExecutionIdentity
from ..contracts.reasoning_trace import ReasoningTrace, reasoning_trace_id
from . import target_builders as tb
from .builders import provenance, scientific_provenance
from .capture_fixtures import run_capture, tiny
from .storage_fixtures import capture_config, manifest_sha256, storage_sink

QUESTION, GROUP = "cq_" + "1" * 24, "lgrp_" + "2" * 24
ROLES, RELEASE = "rolemf_" + "3" * 24, tb.RELEASE_ID
REVISION = "c" * 40


def provenance_for(namespace: str) -> RecordProvenance:
    data = provenance() if namespace == "test" else scientific_provenance(namespace=namespace)
    return RecordProvenance(**data)


def assignment_for(execution: Optional[ExecutionIdentity], *, position: int = 0, namespace: Optional[str] = None,
                   role: Optional[str] = None, **over) -> CollectionAssignment:
    ns = namespace or (execution.namespace if execution else "test")
    technical = execution is not None and execution.purpose == "technical_validation"
    role = role or ("excluded" if technical else "training")
    pinned = None if ns == "test" else REVISION
    policy = GenerationPolicyRef(**{**tb.GEN_POLICY, "model_revision": pinned, "tokenizer_revision": pinned})
    protocol, round_id = f"isolation-{position}", "round-0"
    data = tb.collection(QUESTION, GROUP, role, ROLES, RELEASE, protocol=protocol, position=position)
    data.update(generation_policy=policy.model_dump(mode="json"), provenance=provenance_for(ns).model_dump(mode="json"),
                assignment_id=collection_assignment_id(protocol, QUESTION, ROLES, round_id, research_role=role,
                                                       generation_policy=policy, execution=execution))
    if execution is not None:
        data["execution"] = execution.model_dump(mode="json")
    data.update(over)
    return CollectionAssignment.model_validate(data)


def chain(root: Path, purpose: Optional[str], origin: str = "natural_sampled", *, position: int = 0, cap: int = 6,
          finalize: bool = True) -> SimpleNamespace:
    """``purpose=None``: a synthetic chain as it was recorded before TV-I2.1."""
    from ..activations.capture import build_capture_manifest
    from ..activations.store import LocalActivationStore
    from ..generation.engine import SequenceRequest

    execution = None if purpose is None else ExecutionIdentity(purpose=purpose, input_origin=origin)
    a = assignment_for(execution, position=position)
    ns, prov, rev = a.provenance.namespace, a.provenance, a.generation_policy.model_revision
    att_id = generation_attempt_id(a.assignment_id, 1)
    model, tok = tiny()
    cfg = capture_config()
    store = LocalActivationStore(Path(root), create=True, namespace=None if ns == "test" else ns)
    sink = storage_sink(store, cfg)
    sp = SamplingParams(**{**tb.SAMPLING, "max_new_tokens": cap})
    run = run_capture(model, tok, [SequenceRequest(att_id, a.assignment_id, (1, 5, 6, 7), sp, cap, 11)], config=cfg,
                      sink=sink)
    o = run.outcomes[0]
    m = build_capture_manifest(o.capture, attempt_id=att_id, model_id="tiny_llama_4l", model_revision=rev,
                               tokenizer_revision=rev, prompt_token_count=4, emitted=o.emitted_generated_tokens,
                               processed=o.processed_generated_tokens, views=o.views, provenance=prov)
    kinds = ORIGIN_KINDS[origin] if execution else ("natural",)
    common = dict(emitted=o.emitted_generated_tokens, processed=o.processed_generated_tokens,
                  captures=[m.capture_manifest_id], model_revision=rev, tokenizer_revision=rev,
                  provenance=prov.model_dump(mode="json"), termination=o.termination)
    attempt = GenerationAttempt.model_validate(tb.attempt(a.assignment_id, QUESTION, accepted=True, plan=(
        m.policy.policy_id, m.capture_plan_sha256), **common))
    eos = o.termination == "eos"
    trace = ReasoningTrace.model_validate(tb.reasoning_trace(
        tb.binding(QUESTION, GROUP, a.assignment_id, att_id, a.research_role, ROLES, RELEASE), **common,
        generation_kind=(kinds or ("natural",))[0], generated_token_ids=list(o.generated_token_ids), eos_emitted=eos,
        truncated=not eos))
    assert trace.trace_id == reasoning_trace_id(att_id)
    record = sink.finalize_completed(m, manifest_sha256(m), prov) if finalize else None
    return SimpleNamespace(assignment=a, attempt=attempt, trace=trace, manifest=m, storage=record, store=store,
                           records=(a, attempt, trace, m, record), provenance=prov)


def purposeful_collection(root: Path, pool, tok, execution: Optional[ExecutionIdentity], *, protocol_id: str = "iso"):
    """The scripted offline collection of :mod:`.m6_fixtures` with a purpose on its protocol; collected and accepted.
    Returns ``(env, store, assignments, subjects)``."""
    from ..annotation.revised import accepted_subject
    from ..generation.assignments import CollectionProtocol, build_assignments
    from ..generation.engine import ScriptedExecutor
    from ..generation.indexed_store import IndexedCollectionStore
    from ..generation.natural import CollectionAuthority, run_collection
    from . import generation_fixtures as gf
    from .m6_fixtures import PROV, text_scripts

    auth = CollectionAuthority(root, create=True)
    proto = gf.test_protocol(pool, protocol_id=protocol_id, authority_id=auth.authority_id,
                             sampling={**tb.SAMPLING, "max_new_tokens": 256})
    if execution is not None:
        proto = CollectionProtocol.model_validate({**proto.model_dump(), "execution": execution})
    ex = ScriptedExecutor(text_scripts(pool, proto, tok, {}), eos_token_id=tok.eos_token_id, model_id="tiny_llama_4l")
    env = gf.tiny_environment(pool, proto, executor=ex, tokenizer=tok)
    store = IndexedCollectionStore(auth, protocol_id)
    asg = build_assignments(pool, proto, PROV)
    assert run_collection(store, env, asg).accepted == len(asg)
    return env, store, asg, [accepted_subject(store, a, pool, render=env.render) for a in asg]
