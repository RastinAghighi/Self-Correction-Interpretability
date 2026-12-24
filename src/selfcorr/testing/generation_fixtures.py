"""Synthetic M3 natural-collection fixtures: an infrastructure-test master-pool release with a validated role
manifest, a test collection protocol, and scripted or tiny random-weight execution environments. Nothing here
loads pretrained weights, downloads files or touches a real dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from ..contracts.collection import GenerationPolicyRef
from ..contracts.common import RecordProvenance, SamplingParams
from ..contracts.pool import SourceInventoryEntry
from ..contracts.roles import AllocationPolicyRef
from .builders import SYNTHETIC_REVISION, provenance
from .pool_fixtures import item, partition

PROV = provenance()
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 0, "max_new_tokens": 24}
QUESTIONS = [f"What is {i} plus {i + 3}?" for i in range(10)]


def fixture_pool(root: Path, *, sizes: Optional[dict] = None, questions: Sequence[str] = QUESTIONS):
    """Publish a small infrastructure-test release and role manifest under ``root`` and open it as a
    ValidatedMasterPool. Default roles: training (+ natural_training_reservoir overlap), development_validation,
    natural_final_evaluation; one protected external question."""
    from ..dedup.master_pool import build_master_pool
    from ..dedup.release import assemble_release, publish_release
    from ..contracts.roles import partition_digest
    from ..roles.access import ValidatedMasterPool
    from ..roles.assignment import AllocationRequest, LifecycleEvidence, allocate_roles, publish_role_manifest

    items = [item("disc", f"g{i}", q, answer=str(i)) for i, q in enumerate(questions)]
    items.append(item("prot", "1", "Protected benchmark question?", answer="9", protected=True))
    pool = build_master_pool(items, [], provenance=PROV)
    inv = [SourceInventoryEntry(dataset_id=d, dataset_revision=SYNTHETIC_REVISION, dataset_role="fixture",
                                protected=p, included=True, prepared_manifest_sha256="d" * 64)
           for d, p in sorted({(i.membership.dataset_id, i.membership.protected) for i in items})]
    bundle = assemble_release(pool, inventory=inv, engine_id="test", dedup_config_sha256="e" * 64, provenance=PROV,
                              release_kind="infrastructure_test", blockers=["fixture"],
                              protected_screening_status="complete", protected_datasets=["prot"])
    parts = [partition("lc-none", [(bundle.questions[0].canonical_question_id, "excluded")])]
    lc = LifecycleEvidence(parts, {p.partition_id: partition_digest(p) for p in parts})
    sizes = sizes or {"training": 4, "natural_training_reservoir": 2, "development_validation": 2,
                      "natural_final_evaluation": 2}
    res = allocate_roles(bundle, AllocationRequest(policy=AllocationPolicyRef(policy_id="m3", policy_version="1",
                                                                              method="test_fixture", seed=5),
                                                   requested_sizes=sizes), lifecycle=lc, provenance=PROV)
    rel_dir = publish_release(bundle, Path(root) / "release")
    mpath = publish_role_manifest(res, Path(root) / "roles", release=bundle, lifecycle=lc)
    return ValidatedMasterPool.open(rel_dir, mpath, lc)


def test_protocol(pool, *, backend: str = "scripted_fixture", engine: Optional[str] = None,
                  sampling: Optional[dict] = None, standard: Optional[int] = None, extended: Optional[int] = None,
                  retry_limit: Optional[int] = 2, retry_mode: str = "attempt_derived",
                  roles: Sequence[str] = ("development_validation", "natural_final_evaluation", "training"),
                  protocol_id: str = "m3-test-protocol", template_sha256: Optional[str] = None,
                  authority_id: Optional[str] = None, capture_policy_id: Optional[str] = None,
                  model_id: str = "tiny_llama_4l"):
    from ..generation.assignments import CollectionProtocol
    from ..generation.sampling import SeedPolicy

    s = dict(sampling or SAMPLING)
    if extended is not None:
        s["max_new_tokens"] = extended
    elif standard is not None:
        s["max_new_tokens"] = standard
    policy = GenerationPolicyRef(policy_id="m3-test-generation", policy_version="1", model_id=model_id,
                                 model_revision=None, tokenizer_revision=None, prompt_template_id="tiny_test_v1",
                                 prompt_template_sha256=template_sha256, sampling=SamplingParams(**s),
                                 standard_boundary_tokens=standard, extended_boundary_tokens=extended,
                                 backend=backend, execution_engine=engine, capture_policy_id=capture_policy_id)
    return CollectionProtocol(
        protocol_id=protocol_id, protocol_version="1", status="test", dedup_release_id=pool.release_id,
        role_manifest_id=pool.manifest_id, release_kind=pool.release_kind, generation_policy=policy,
        seed_policy=SeedPolicy(policy_id="m3-test-seeds", policy_version="1", retry_mode=retry_mode, status="test"),
        roles=tuple(sorted(roles)), ordering_policy_id="m3-test-order", ordering_policy_version="1",
        ordering_seed=11, technical_retry_limit=retry_limit, storage_authority_id=authority_id)


def store_for(root: Path, env, *, create: bool = True, indexed: bool = False):
    """Open (or create) the collection authority at ``root``, bind ``env.protocol`` to it (M3.1 C1) and return the
    protocol's authoritative store (the M6 indexed store when ``indexed``). Test convenience: production protocols
    are bound when they are defined."""
    from ..generation.natural import CollectionAuthority

    auth = CollectionAuthority(Path(root), create=create)
    if env.protocol.storage_authority_id is None:
        env.protocol = env.protocol.model_copy(update={"storage_authority_id": auth.authority_id})
    if indexed:
        from ..generation.indexed_store import IndexedCollectionStore

        return IndexedCollectionStore(auth, env.protocol.protocol_id)
    return auth.protocol_store(env.protocol.protocol_id)


def tiny_environment(pool, protocol, *, model=None, tokenizer=None, executor=None, batch_size: int = 1,
                     observer_factory=None, provenance_: Optional[RecordProvenance] = None, capture=None,
                     model_id: str = "tiny_llama_4l"):
    """Environment over the 4-layer random-weight tiny Llama (or a supplied scripted executor). ``capture`` (an
    ``activations.capture.CaptureConfig``) enables M4 original activation capture."""
    from ..config.registry import Registry
    from ..generation.engine import TransformersExecutor
    from ..generation.models import build_tiny_model, tiny_tokenizer
    from ..generation.natural import CollectionEnvironment
    from ..generation.prompts import load_generation_config, render_prompt, template_sha256

    tok = tokenizer or tiny_tokenizer()
    gen, _ = load_generation_config()
    template = gen.prompt_templates["tiny_test_v1"]
    if executor is None:
        m = model or build_tiny_model(Registry.load().model(model_id), tok)
        executor = TransformersExecutor(m, tok, batch_size=batch_size, precision="fp32",
                                        observer_factory=observer_factory, model_id=model_id,
                                        model_revision=None, tokenizer_revision=None, capture=capture)

    def render(text):
        r = render_prompt(tok, template, text)
        return r.token_ids, r.text

    return CollectionEnvironment(
        protocol=protocol, pool=pool, executor=executor, render=render,
        decode=lambda ids: tok.decode(list(ids), skip_special_tokens=False),
        provenance=RecordProvenance(**(provenance_ or PROV)) if isinstance(provenance_ or PROV, dict)
        else provenance_, prompt_template_sha256=template_sha256("tiny_test_v1", template, tok.chat_template),
        library_versions={"fixture": "m3"})


def scripted_scripts(pool, protocol, tokenizer, *, lengths: Optional[dict] = None, eos: Optional[int] = None,
                     no_eos: Sequence[str] = ()):
    """Token scripts for every assigned question: ``lengths[cq]`` tokens ending in EOS (or no EOS for ``no_eos``)."""
    from ..generation.assignments import build_assignments
    from ..generation.prompts import load_generation_config, render_prompt

    gen, _ = load_generation_config()
    template = gen.prompt_templates["tiny_test_v1"]
    eos = tokenizer.eos_token_id if eos is None else eos
    out = {}
    for i, a in enumerate(build_assignments(pool, protocol, RecordProvenance(**PROV))):
        q = pool.question(a.canonical_question_id)
        ids = render_prompt(tokenizer, template, q.wording_text).token_ids
        n = (lengths or {}).get(a.canonical_question_id, 5 + i)
        body = [10 + ((i + k) % 20) for k in range(n)]
        out[tuple(ids)] = body if a.canonical_question_id in no_eos else body[:-1] + [eos]
    return out


def capture_policy(kind: str = "every_processed_token", *, layers=None, scope: str = "generated_processed",
                   scientific_scope: Optional[str] = None, **over):
    """A physical capture policy for offline fixtures (status ``test``; never an approved production policy)."""
    from ..contracts.capture import PositionPolicy

    data = {"policy_id": f"m4-test-capture-{kind}" + ("" if layers is None else "-layers"), "policy_version": "1",
            "purpose": "physical_capture", "kind": kind, "scope": scope, "layers": layers, "status": "test",
            "scientific_scope": scientific_scope or ("primary_layer_sweep" if layers is None else "specialized")}
    if kind == "fixed_interval":
        data.update(interval_tokens=3, interval_offset=0)
    data.update(over)
    return PositionPolicy(**data)
