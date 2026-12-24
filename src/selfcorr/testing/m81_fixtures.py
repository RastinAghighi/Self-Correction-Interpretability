"""M8.1 fixtures: authorized collection rounds that write REAL M5 payloads (test-only, offline, random weights).

:func:`rounds_world` of :mod:`.m8_crash` uses a scripted executor that stores nothing; here the tiny model runs with
the original M4 capture hooks and an M5 store, so storage bounds are compared with bytes on disk."""

from __future__ import annotations

import os
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

QUESTIONS, TOKENS = 4, 24
#: declared allowance for records, journals, indexes, manifests and traces of ONE question (all attempts, one copy)
METADATA = 200_000


def stored_rounds_world(root: Path, *, signer=None, codec=None, limits=None, metadata: int = METADATA, copies: int = 1,
                        take_over=None, fault=None, accounting_only: bool = False, now=None):
    """An authorized execution whose collection captures and stores original activations. Reopens an existing root."""
    from ..activations.capture import CaptureConfig
    from ..activations.store import CaptureStorage, CaptureStorageConfig, LocalActivationStore
    from ..activations.store.recovery import recover_store
    from ..authorization.ledger import ExecutionLedger
    from ..authorization.trust import load_synthetic_trust
    from ..contracts.execution_plan import SignedApproval
    from ..generation.assignments import build_assignments
    from ..generation.engine import ENGINE, TransformersExecutor
    from ..generation.models import tiny_tokenizer
    from ..research.authorized_rounds import PerQuestionBound, collection_policies, execution_binding
    from ..research.rounds import RoundController
    from . import generation_fixtures as gf
    from . import m6_fixtures as mf
    from . import m8_authorization as A
    from . import m8_fixtures as F
    from . import target_builders as tb

    root, tok = Path(root), tiny_tokenizer()
    pool = gf.fixture_pool(root / "pool", sizes={"training": QUESTIONS, "development_validation": 1,
                                                 "natural_final_evaluation": 1, "natural_training_reservoir": QUESTIONS},
                           questions=[f"What is {i} plus {i + 3}?" for i in range(QUESTIONS + 3)])
    cfg = CaptureConfig(policy=gf.capture_policy())
    proto = gf.test_protocol(pool, backend="hf_transformers", engine=ENGINE, protocol_id="m81", retry_limit=1,
                             capture_policy_id=cfg.policy.policy_id,
                             sampling={"temperature": 0.6, "top_p": 0.95, "top_k": 0, "max_new_tokens": TOKENS})
    assignments = build_assignments(pool, proto, mf.PROV)
    text = list(tok.encode("We need 3 + 4. Adding gives 3 + 4 = 7. So the answer is $7$. " * 4,
                           add_special_tokens=False))[:TOKENS]
    scripts = {k: text for k in mf.text_scripts(pool, proto, tok, {})}          # every answer uses the full limit
    model, _seen = F.scripted_model(tok, scripts)
    fresh = not (root / "act").exists()
    act = LocalActivationStore(root / "act", create=fresh, failure_domain="local-test-disk-A" if fresh else None)
    if not fresh:
        recover_store(act)
    ex = TransformersExecutor(model, tok, batch_size=1, precision="fp32", model_id="tiny_llama_4l", model_revision=None,
                              tokenizer_revision=None, capture=cfg, capture_storage=CaptureStorage(
                                  act, CaptureStorageConfig(block_rows=8, codec=codec)))
    env = gf.tiny_environment(pool, proto, tokenizer=tok, executor=ex)
    store = gf.store_for(root / "collection", env, indexed=True)
    train = [a for a in assignments if a.research_role == "training"]
    bound = PerQuestionBound.from_environment(env, train, metadata_bytes=metadata, copies=copies)
    config = dict(protocol_id="m81", bound_bytes=10 ** 9, per_trace_estimate_bytes=1000, provenance=mf.PROV)
    ctx = tb.readiness_context("pilot_2k", bound={**tb.READINESS_BOUND, **{
        k: v for k, v in execution_binding(env).model_dump().items() if v is not None}})
    if signer is not None:
        signer.trust_directory(root / "trust")
        plan = A.plan_for(ctx, execution_id="exec-stored", limits={**bound.times(QUESTIONS), **(limits or {})},
                          policies=collection_policies(RoundController(root / "proposal", **config), train, bound))
        (root / "approval.json").write_text(signer.approve(plan).model_dump_json(), encoding="utf-8")
    approval = SignedApproval.model_validate_json((root / "approval.json").read_text(encoding="utf-8"))
    led = ExecutionLedger(root / "ledger", approval, load_synthetic_trust(root / "trust"), ctx, fault=fault,
                          accounting_only=accounting_only, clock=now or (lambda: A.T0 + timedelta(days=1))
                          ).open(take_over=take_over)
    return SimpleNamespace(root=root, act=act, env=env, store=store, train=train, bound=bound, led=led,
                           ctl=RoundController(root / "rounds", **config))


def payload_bytes(r) -> int:
    """Encoded payload on disk: the published shard files themselves (their JSON manifests are metadata)."""
    return sum(r.act.shard_path(s).stat().st_size for s in r.act.published_shards())


def stored_round(r, *, batch: int = 1, fault=None, **kw):
    from ..research.authorized_rounds import run_authorized_round
    from . import m8_authorization as A

    return run_authorized_round(r.led, r.ctl, r.store, r.env, r.train, batch=batch, bound=r.bound, fault=fault,
                                bytes_for=lambda _a: 1, eligibility_for=lambda _c: [], decided_at=A.T0, **kw)


def before_question(r, n: int, action) -> None:
    """Call ``action`` when the ``n``-th generation of this process is about to start (M8.2)."""
    inner, seen = r.env.executor.execute, []

    def execute(requests):
        seen.append(1)
        if len(seen) == n:
            action()
        return inner(requests)
    r.env.executor.execute = execute


if __name__ == "__main__":     # <root> <stage> <codec> [<batch>]: one round, terminated at the stage ("question-2":
    def _kill(stage):          # the second question is dispatched, the first one is complete)
        if stage == sys.argv[2]:
            os._exit(17)
    world = stored_rounds_world(Path(sys.argv[1]), codec=sys.argv[3], fault=_kill)
    if sys.argv[2].startswith("question-"):
        before_question(world, int(sys.argv[2].partition("-")[2]), lambda: os._exit(17))
    stored_round(world, batch=int(sys.argv[4]) if len(sys.argv) > 4 else 1, fault=_kill)
