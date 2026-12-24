"""Real child-process terminations for the M8 recovery tests (test-only; the parent reopens the same directories).

``python -m selfcorr.testing.m8_crash <mode> <root> <stage> ...`` performs the scenario and terminates with
``os._exit(17)`` - no cleanup, no ``finally``, no database close - when it reaches ``stage``. Process termination
only: this says nothing about an operating-system crash or power loss.

* ``collect <root> <stage>`` - scripted capture-enabled collection of :data:`CRASH_STORIES`; stages
  ``after_assignment``, ``before_trace`` (blocks committed, trace not published), ``before_acceptance`` (trace and
  completion published), ``after_first`` (between two questions);
* ``rounds <root> <stage>`` - authorized collection rounds (:func:`rounds_world`); stages ``after_reserve``,
  ``before_round``, ``after_intent``, ``after_collection``, ``after_commit``, ``before_settlement``,
  ``before_settle``;
* ``stream <checkpoint file> <n>`` - deliver ``n`` batches of a virtual stream, persist the checkpoint
  and terminate.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

CRASH_STORIES = ("local_correction", "never_recognized", "dev_direct", "final_direct")
BATCH = 2


def kill_at(stage: str):
    def fault(s, *_a, **_k):
        if s == stage:
            os._exit(17)
    return fault


def crash_stories():
    from . import m8_fixtures as F

    return tuple(F.BY_NAME[n] for n in CRASH_STORIES)


def collect(root: Path, stage: str = "") -> object:
    from ..generation.models import tiny_tokenizer
    from . import m8_fixtures as F

    def prepare(store, _act):
        hit = kill_at(stage)
        count = {"n": 0}

        def before(name, tag, nth=1):
            inner = getattr(store, name)

            def wrapped(*a, **k):
                count[tag] = count.get(tag, 0) + 1
                if count[tag] == nth:
                    hit(tag)
                return inner(*a, **k)
            setattr(store, name, wrapped)

        before("publish_trace", "before_trace")
        before("publish_marker", "before_acceptance")
        inner_put = store.put_assignment

        def put(a):
            inner_put(a)
            hit("after_assignment")
        store.put_assignment = put
        inner_marker = store.publish_marker

        def marker(m):
            inner_marker(m)
            hit("after_first")
        store.publish_marker = marker

    return F.generation_world(Path(root), tiny_tokenizer(), stories=crash_stories(), prepare=prepare)


def rounds_world(root: Path, *, limits: dict, fault=None, take_over=None, signer=None, now=None,
                 accounting_only: bool = False, controller=None, propose=None):
    """An authorized bounded execution over the M6 controller world. The signing key exists only in the process that
    creates the root; a reopened world verifies the stored approval. The plan covers the complete collection identity
    (M8.1, D-351); ``controller`` changes the controller that RUNS, ``propose`` the plan that is signed."""
    from ..authorization.ledger import ExecutionLedger
    from ..authorization.trust import load_synthetic_trust
    from ..contracts.execution_plan import SignedApproval
    from ..generation.models import tiny_tokenizer
    from ..research.authorized_rounds import PerQuestionBound, collection_policies, execution_binding
    from ..research.rounds import RoundController
    from . import m6_fixtures as mf
    from . import m8_authorization as A
    from . import target_builders as tb

    root = Path(root)
    w = mf.controller_world(root, tiny_tokenizer(), retry_limit=2)
    real = {k: v for k, v in execution_binding(w.env).model_dump().items() if v is not None}
    ctx = tb.readiness_context("pilot_2k", bound={**tb.READINESS_BOUND, **real})
    config = dict(protocol_id="m62c", bound_bytes=100_000, per_trace_estimate_bytes=100, provenance=mf.PROV,
                  tasks=[("P3", 64)])
    bound = PerQuestionBound.from_protocol(w.env.protocol, storage_bytes=100)
    if signer is not None:
        signer.trust_directory(root / "trust")
        proposed = RoundController(root / "proposal", **config)       # describes the collection; runs nothing
        plan = A.plan_for(ctx, **{**dict(limits=limits, execution_id="exec-rounds", policies=collection_policies(
            proposed, w.train, bound)), **(propose or {})})
        (root / "approval.json").write_text(signer.approve(plan).model_dump_json(), encoding="utf-8")
    approval = SignedApproval.model_validate_json((root / "approval.json").read_text(encoding="utf-8"))
    ctl = RoundController(root / "rounds", **{**config, **(controller or {})})
    led = ExecutionLedger(root / "ledger", approval, load_synthetic_trust(root / "trust"), ctx,
                          clock=now or (lambda: A.T0 + timedelta(days=1)), fault=fault,
                          accounting_only=accounting_only).open(take_over=take_over)
    return SimpleNamespace(w=w, ctl=ctl, led=led, bound=bound, root=root)


def one_round(r, *, batch: int = BATCH, fault=None):
    from ..research.authorized_rounds import run_authorized_round
    from . import m8_authorization as A

    return run_authorized_round(r.led, r.ctl, r.w.store, r.w.env, r.w.train, batch=batch, bound=r.bound,
                                bytes_for=r.w.bytes_for, eligibility_for=r.w.eligibility_for, fault=fault,
                                decided_at=A.T0)


def virtual_stream():
    """A deterministic stream over virtual activations (value = position-coded), identical in every process."""
    import torch

    from ..downstream import ordering as Ord
    from ..downstream import streaming as S
    from ..downstream import weighting as W
    from ..downstream.observations import dataset_view
    from . import m7_fixtures as m7

    obs = m7.synthetic_observation_set({"A": [(i, i % 2) for i in range(9)], "B": [(i, 1) for i in range(4)],
                                        "C": [(i, 0) for i in range(6)]}, tag="m8-crash")
    rep = m7.synthetic_representation(hidden=2)
    view = dataset_view(obs, rep, weighting=W.TRACE_BALANCED, ordering=Ord.permutation(3), provenance=m7.PROV)
    ret = m7.VirtualRetriever(rep, lambda t, p: torch.tensor([[float(p), float(int(t[-4:], 16))]]))
    return S.stream_view(view, obs, ret, batch_size=4)


def main(argv: list[str]) -> int:
    mode, *rest = argv
    if mode == "collect":
        collect(Path(rest[0]), rest[1])
        return 0
    if mode == "rounds":
        hit = kill_at(rest[1])
        r = rounds_world(Path(rest[0]), limits={}, fault=hit)
        one_round(r, fault=hit)
        return 0
    if mode == "stream":
        st = virtual_stream()
        it = st.batches()
        keys = [k for _ in range(int(rest[1])) for k in next(it).keys]
        Path(rest[0]).write_text(json.dumps({"keys": keys, "checkpoint": st.checkpoint().model_dump(mode="json")}),
                                 encoding="utf-8")
        os._exit(17)
    raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
