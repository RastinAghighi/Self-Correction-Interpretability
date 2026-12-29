"""M6 offline fixtures: scripted reasoning texts on the synthetic pool, annotation helpers (test namespace only)."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Sequence

from ..annotation.revised import JudgeAcceptance
from ..contracts.common import RecordProvenance
from . import generation_fixtures as gf

PROV = RecordProvenance(**gf.PROV)

# An EXPLICIT unvalidated judge-acceptance assertion for the offline scripted judge (never scientific evidence).
FIXTURE_ACCEPTANCE = JudgeAcceptance.unvalidated_fixture("offline scripted judge: no frozen judge acceptance exists")

# Reasoning texts with an error, recognition, reconsideration and repair (P1-P5 material) and controls.
TEXT_CORRECTION = ("We need 3 + 4. First, 3 + 4 = 8.\n\nWait, that is wrong: 3 + 4 = 7.\n\n"
                   "So the answer is $7$.")
TEXT_DIRECT = "We need 2 + 2. Adding gives 2 + 2 = 4.\n\nSo the answer is $4$."
TEXT_UNCORRECTED = "We need 5 + 5. Then 5 + 5 = 11.\n\nSo the answer is $11$."
TEXTS = (TEXT_CORRECTION, TEXT_DIRECT, TEXT_UNCORRECTED)


def text_scripts(pool, protocol, tokenizer, texts: Mapping[str, str], *, no_eos: Sequence[str] = (),
                 default: Optional[str] = None):
    """Scripted token ids per prompt: ``texts[cq]`` encoded with the tiny tokenizer, then EOS (unless ``no_eos``)."""
    from ..generation.assignments import build_assignments
    from ..generation.prompts import load_generation_config, render_prompt

    gen, _ = load_generation_config()
    template = gen.prompt_templates["tiny_test_v1"]
    out = {}
    for i, a in enumerate(build_assignments(pool, protocol, PROV)):
        q = pool.question(a.canonical_question_id)
        ids = render_prompt(tokenizer, template, q.wording_text).token_ids
        text = texts.get(a.canonical_question_id, default if default is not None else TEXTS[i % len(TEXTS)])
        body = list(tokenizer.encode(text, add_special_tokens=False))
        out[tuple(ids)] = body if a.canonical_question_id in no_eos else body + [tokenizer.eos_token_id]
    return out


def scripted_collection(root: Path, pool, tok, *, texts: Optional[Mapping[str, str]] = None, protocol_id="m6",
                        cap: int = 256, failures=None, retry_limit=None, indexed: bool = True, no_eos=()):
    """An indexed collection authority with scripted reasoning texts; returns (auth, env, executor, store, asg)."""
    from ..generation.assignments import build_assignments
    from ..generation.engine import ScriptedExecutor
    from ..generation.indexed_store import IndexedCollectionStore
    from ..generation.natural import CollectionAuthority

    auth = CollectionAuthority(root, create=True)
    proto = gf.test_protocol(pool, protocol_id=protocol_id, retry_limit=retry_limit, authority_id=auth.authority_id,
                             sampling={"temperature": 0.6, "top_p": 0.95, "top_k": 0, "max_new_tokens": cap})
    ex = ScriptedExecutor(text_scripts(pool, proto, tok, texts or {}, no_eos=no_eos), eos_token_id=tok.eos_token_id,
                          model_id="tiny_llama_4l", failures=failures)
    env = gf.tiny_environment(pool, proto, executor=ex, tokenizer=tok)
    store = IndexedCollectionStore(auth, protocol_id) if indexed else auth.protocol_store(protocol_id)
    return auth, env, ex, store, build_assignments(pool, proto, PROV)


def adapter_for(tok):
    from ..annotation.alignment import hf_byte_level_adapter

    return hf_byte_level_adapter(tok)


def correction_events(text: str = TEXT_CORRECTION):
    """Judge events for :data:`TEXT_CORRECTION` (segment numbers from the paragraph-sentence segmentation)."""
    from ..annotation.segmentation import segment_text
    from .annotation_fixtures import ev, q, rel

    segs = segment_text(text)

    def seg_of(quote: str) -> int:
        at = text.index(quote)
        return next(s.segment_id for s in segs if s.char_start <= at < s.char_end)

    err, recog, fix = "3 + 4 = 8", "Wait, that is wrong", "3 + 4 = 7"
    events = [ev("e1", "original_error", q(seg_of(err), err)),
              ev("r1", "explicit_recognition", q(seg_of(recog), recog)),
              ev("c1", "reconsideration", q(seg_of(recog), "Wait,")),
              ev("a1", "correction_attempt", q(seg_of(fix), fix)),
              ev("o1", "successful_direct_repair", q(seg_of(fix), fix))]
    relations = [rel("r1", "e1", "recognizes"), rel("c1", "e1", "reconsiders"), rel("a1", "e1", "attempts_repair"),
                 rel("o1", "e1", "outcome_of"), rel("o1", "a1", "realized_by")]
    return events, relations


def role_manifest(pool_root: Path):
    """The role-assignment manifest published by :func:`generation_fixtures.fixture_pool` under ``pool_root``."""
    from ..contracts.roles import RoleAssignmentManifest

    (path,) = [p for p in (Path(pool_root) / "roles").glob("rolemf_*.json") if not p.name.endswith(".report.json")]
    return RoleAssignmentManifest.model_validate_json(path.read_text(encoding="utf-8"))


def fixture_exposure(pool_root: Path, exposure: Optional[Mapping[str, set]] = None):
    """An explicitly UNVALIDATED lifecycle assertion over the fixture pool's role manifest (the fixture pool has no
    lifecycle partitions); populations built with it record ``unvalidated_fixture_assertion``."""
    from ..research.populations import LifecycleExposure

    return LifecycleExposure.unvalidated_fixture(role_manifest(pool_root), reason="offline fixture pool without "
                                                 "lifecycle partitions", exposure=exposure)


def frame_definition(pool_root: Path, protocol_id: str, layers, *, frame: str = "complete_trace_core"):
    from ..research.reservoir import NaturalFrameDefinition

    rm = role_manifest(pool_root)
    return NaturalFrameDefinition(role_manifest_id=rm.manifest_id, dedup_release_id=rm.dedup_release_id,
                                  protocol_id=protocol_id, layers=tuple(sorted(set(layers))), frame=frame)


class Availability:
    """A SYNTHETIC stand-in for fresh copy-verification evidence: stored full-sequence positions per layer.
    Used where the scripted generator (which captures no activations) needs storage availability; the real
    tiny-model capture path is exercised separately with :class:`CopyVerificationRecord` evidence."""

    def __init__(self, trace_id: str, stored: dict, *, storage_record_id: str = "astor_" + "0" * 24,
                 verification_id: str = "cverif_" + "0" * 24):
        self.trace_id, self.stored = trace_id, stored
        self.storage_record_id, self.verification_id = storage_record_id, verification_id

    capture_manifest_id = "cap_" + "0" * 24
    logical_content_sha256 = "0" * 64
    representation = "original_write"
    source_record_id = None

    def stored_positions(self, layer: int):
        from ..contracts.positions import PositionSet

        return self.stored.get(layer, PositionSet.empty())

    def verification(self, subject=None, *, verified_at=None, layers: Optional[dict] = None,
                     representation: Optional[str] = None, source_record_id: Optional[str] = None):
        """A real :class:`CopyVerificationRecord` checkpoint with the explicit SYNTHETIC method (M6.2, D-272):
        accepted by eligibility only for synthetic records, recorded as ``availability_basis="synthetic_fixture"``
        and never as a current verification of real data."""
        from datetime import datetime, timezone

        from ..contracts.retention_obligations import (CopyVerificationRecord, LayerVerification,
                                                        copy_verification_id)
        from ..research.eligibility import SYNTHETIC_FIXTURE_METHOD

        stored = layers if layers is not None else self.stored
        data = dict(method=SYNTHETIC_FIXTURE_METHOD, store_id="synthetic-fixture", store_role="synthetic_fixture",
                    failure_domain=None, capture_manifest_id=self.capture_manifest_id,
                    storage_record_id=self.storage_record_id, trace_id=self.trace_id,
                    logical_content_sha256=self.logical_content_sha256,
                    representation=representation or self.representation,
                    source_record_id=source_record_id if source_record_id is not None else self.source_record_id,
                    layers=[LayerVerification(layer=L, stored=v, blocks=0) for L, v in sorted(stored.items())],
                    blocks_verified=0, physical_bytes_read=0, peak_payload_bytes=0, shards=[],
                    same_physical_files_as_source=False, compared_with_source_record=True,
                    source_independence="not_checked", policy_state_sha256=None,
                    verified_at=verified_at or datetime(2026, 12, 1, tzinfo=timezone.utc),
                    verified_by="synthetic-fixture")
        return CopyVerificationRecord(verification_id=copy_verification_id(data), **data)

    def storage_record(self, subject, *, capture_status: str = "complete", captured: Optional[dict] = None):
        """A SYNTHETIC storage-record stand-in consistent with this availability (same ids and content): capture
        evidence with ``capture_status`` and per-layer ``captured`` coordinates (default: what is stored)."""
        from types import SimpleNamespace

        captured = captured if captured is not None else self.stored
        stored_all = all(self.stored.get(L) == captured.get(L) for L in captured)
        return SimpleNamespace(
            trace_id=self.trace_id, storage_record_id=self.storage_record_id,
            capture_manifest_id=self.capture_manifest_id, logical_content_sha256=self.logical_content_sha256,
            prompt_token_count=len(subject.prompt_token_ids),
            processed_generated_tokens=subject.processed_generated_tokens,
            storage_status="complete" if stored_all else "partial",
            capture_evidence=SimpleNamespace(capture_status=capture_status),
            layers=[SimpleNamespace(layer=L, captured=c, stored=self.stored.get(L, c)) for L, c in sorted(
                captured.items())])


def captured_collection(root: Path, pool, tok, *, protocol_id="m6cap", max_new_tokens: int = 6, block_rows: int = 4,
                        batch_size: int = 2, n: Optional[int] = None, eos_token_id=None):
    """Random-weight tiny-model collection with original-activation storage and the INDEXED history store.
    Returns (env, store, activation_store, assignments, report). ``eos_token_id`` (CI-1): the id or ids that end a
    generation of this fixture model, for tests that need a known kind of ending (default: the tokenizer's); it is
    part of the recorded execution identity."""
    from ..activations.capture import CaptureConfig
    from ..activations.store import CaptureStorage, CaptureStorageConfig, LocalActivationStore
    from ..config.registry import Registry
    from ..generation.assignments import build_assignments
    from ..generation.engine import ENGINE, TransformersExecutor
    from ..generation.models import build_tiny_model
    from ..generation.natural import run_collection

    config = CaptureConfig(policy=gf.capture_policy())
    proto = gf.test_protocol(pool, backend="hf_transformers", engine=ENGINE, protocol_id=protocol_id,
                             capture_policy_id=config.policy.policy_id,
                             sampling={"temperature": 0.6, "top_p": 0.95, "top_k": 0,
                                       "max_new_tokens": max_new_tokens})
    act = LocalActivationStore(root / "activations", create=True, failure_domain="local-test-disk-A")
    model = build_tiny_model(Registry.load().model("tiny_llama_4l"), tok)
    if eos_token_id is not None:
        model.generation_config.eos_token_id = eos_token_id
    ex = TransformersExecutor(model, tok, batch_size=batch_size, precision="fp32", model_id="tiny_llama_4l",
                              model_revision=None, tokenizer_revision=None, capture=config,
                              capture_storage=CaptureStorage(act, CaptureStorageConfig(block_rows=block_rows)))
    env = gf.tiny_environment(pool, proto, tokenizer=tok, executor=ex)
    store = gf.store_for(root / "collection", env, indexed=True)
    asg = build_assignments(pool, env.protocol, PROV)
    asg = asg[:n] if n else asg
    rep = run_collection(store, env, asg)
    return env, store, act, asg, rep


def storage_record_for(store, act, assignment):
    """The published storage record of the accepted generation of ``assignment``."""
    from ..activations.store.reader import ActivationReader

    marker = store.read_marker(assignment.protocol_id, assignment.canonical_question_id)
    comp, _ = store.read_completion(marker["attempt_id"])
    return ActivationReader(act, strict=True).record(comp["capture_manifest_id"])


# ---------------------------------------------------------------------------------------- M6.2 controller fixtures


def controller_world(root: Path, tok, *, protocol_id: str = "m62c", pending=None, failures=None, retry_limit=None):
    """A reopenable offline world for the round controller (M6.2): the fixture pool, a scripted indexed collection
    under ``root``, its training frame in admission order, stored-byte and eligibility callbacks over the REAL
    accepted traces (stub eligibility cells: one P3@64 positive per accepted trace, pending ones as
    ``pending_annotation``) and an executor whose ``calls`` count generations. Rebuilding it on the same root (e.g.
    in a crash child and again in the parent) yields the same frame and the same durable stores."""
    from types import SimpleNamespace

    from ..contracts.positions import PositionSet
    from ..contracts.research import TaskCell

    pool = gf.fixture_pool(Path(root) / "pool")
    auth, env, ex, store, asg = scripted_collection(Path(root) / "auth", pool, tok, protocol_id=protocol_id,
                                                    failures=failures, retry_limit=retry_limit)   # M6.3: retry fixture
    train = sorted([a for a in asg if a.research_role == "training"],
                   key=lambda a: (a.ordering.position, a.assignment_id))
    held = set(pending or ())
    calls: list = []

    def eligibility_for(cum):
        calls.append([a.assignment_id for a in cum])
        out = []
        for i, a in enumerate(cum):
            m = store.read_marker(a.protocol_id, a.canonical_question_id)
            if m is None:
                continue
            pend = a.assignment_id in held
            c = TaskCell(task="P3", horizon_tokens=64, positive=PositionSet.empty() if pend else PositionSet.of([i]),
                         negative=PositionSet.empty())
            out.append(SimpleNamespace(trace_id=m["trace_id"], research_role=a.research_role,
                                       scope="pending_annotation" if pend else "primary",
                                       leakage_group_id=a.leakage_group_id,
                                       canonical_question_id=a.canonical_question_id,
                                       eligibility_id=f"telig_{'p' if pend else 'a'}{m['trace_id'][7:30]}",
                                       quota_class=None, cells=[c],
                                       cell=lambda t, h=None, c=c: c if (t, h) == ("P3", 64) else None))
        return out

    def bytes_for(a):
        return 100 if store.read_marker(a.protocol_id, a.canonical_question_id) else 0

    return SimpleNamespace(pool=pool, auth=auth, env=env, ex=ex, store=store, asg=asg, train=train, held=held,
                           eligibility_for=eligibility_for, bytes_for=bytes_for, eligibility_calls=calls)
