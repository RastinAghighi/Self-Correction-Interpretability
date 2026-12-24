"""``selfcorr generate ...``: plan, smoke-test, fixtures, research generation, status, resume and inspection.

M3 (D-143, D-187): the revised pipeline is ``generate collect`` (collection assignments from a validated master pool,
per-question RNG, transactional ReasoningTrace writer; offline fixtures only in M3) and ``generate readiness``. The
per-dataset ``plan``/``run``/``fixtures`` actions are the historical legacy writer, kept for test-namespace regression
only: pilot/full through them is refused, and vLLM is retired as the subject-model backend.

Safety gates (unchanged from Stage 1-3 and enforced here):
* test mode never loads research weights, runs with Python sockets blocked and Hugging Face offline, and writes
  only to the ``test`` namespace;
* pilot/full need the profile's gates (authorization flag, assigned experiment, persistent storage outside the
  checkout, resource budget, context budget), an explicit per-invocation budget, a final cleaned release
  (generation-cleared records only), a real backend and a clean committed checkout. Nothing falls back to
  scripted fixtures.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

from .config.registry import Registry
from .errors import ConfigError, SafetyGateError

ACTIONS = ("plan", "smoke", "fixtures", "run", "status", "inspect", "validate-tokenizer", "collect", "readiness",
           "collection-inspect")


def register(sub, common: argparse.ArgumentParser) -> None:
    p = sub.add_parser("generate", help="reasoning generation: plan, smoke, fixtures, run, status, inspect")
    act = p.add_subparsers(dest="generate_command", required=True, metavar="ACTION")
    root = argparse.ArgumentParser(add_help=False)
    root.add_argument("--artifact-root", help="artifact directory (default: $SELFCORR_ARTIFACT_ROOT or ./artifacts)")

    gen = argparse.ArgumentParser(add_help=False)
    gen.add_argument("--mode", choices=("test", "pilot", "full"), default="test")
    gen.add_argument("--dataset", help="discovery dataset id (required with a cleaned source)")
    gen.add_argument("--source", default="fixtures",
                     help="'fixtures' (test mode) or 'cleaned:<dir>' (a cleaned dataset from `selfcorr dedup fetch`)")
    gen.add_argument("--backend", choices=("hf_transformers", "scripted_fixture", "vllm"),   # vllm: refused (D-143)
                     help="default: the profile's backend (test: hf_transformers with the tiny model)")
    gen.add_argument("--model", help="model id (default: the profile's subject model)")
    gen.add_argument("--samples-per-question", type=int, help="independent generations per question")
    gen.add_argument("--max-questions", type=int, help="question pool size (default: profile limit or the "
                                                         "50,000 initial pool; raise it later to expand the run)")
    gen.add_argument("--max-new-tokens", type=int, help="output cap (default: the profile's; never above it)")
    gen.add_argument("--max-model-len", type=int, help="serving context (default: max_prompt_tokens + max_new_tokens)")
    gen.add_argument("--batch-size", type=int)
    gen.add_argument("--shard-size", type=int)
    gen.add_argument("--max-traces", type=int, help="budget: new traces in this invocation")
    gen.add_argument("--max-generated-tokens", type=int, help="budget: cumulative generated tokens of the run")
    gen.add_argument("--max-hours", type=float, help="budget: wall clock of this invocation")
    gen.add_argument("--resume", action="store_true")
    gen.add_argument("--break-lock", action="store_true")
    gen.add_argument("--authorize-pilot", action="store_true")
    gen.add_argument("--authorize-full", metavar="SCOPE")
    gen.add_argument("--use-backup", action="store_true")
    gen.add_argument("--allow-infrastructure-test", action="store_true",
                     help="test mode only: accept infrastructure-test cleaned data")

    act.add_parser("plan", parents=[common, root, gen], help="dry run: gates, spec, run directory, counts")
    act.add_parser("run", parents=[common, root, gen], help="generate (test, or authorized pilot/full); resumable")
    sm = act.add_parser("smoke", parents=[common, root], help="tiny-model forward pass + bounded generation (CPU)")
    sm.add_argument("--model", default="tiny_llama_4l", choices=("tiny_llama_4l", "tiny_llama_32l"))
    sm.add_argument("--max-new-tokens", type=int, default=16)
    act.add_parser("fixtures", parents=[common, root], help="scripted synthetic reasoning fixtures -> traces")
    st = act.add_parser("status", parents=[common, root], help="generation runs and their progress")
    st.add_argument("--run", help="one run directory")
    ins = act.add_parser("inspect", parents=[common, root], help="show traces of a run")
    ins.add_argument("--run", required=True)
    ins.add_argument("--trace-id")
    ins.add_argument("--limit", type=int, default=3)
    ins.add_argument("--failures", action="store_true", help="include error traces")
    vt = act.add_parser("validate-tokenizer", parents=[common],
                        help="load the pinned tokenizer files only (production loader) and check parity against "
                             "tokenizer.json, the chat template and special tokens (network unless --local-dir)")
    vt.add_argument("--model", default="deepseek_r1_distill_llama_8b")
    co = act.add_parser("collect", parents=[common, root],
                        help="M3 offline natural collection over the synthetic fixture pool (scripted or tiny model)")
    co.add_argument("--source", default="fixtures", help="only 'fixtures' is permitted in M3")
    co.add_argument("--engine", choices=("scripted", "tiny"), default="scripted")
    co.add_argument("--run-dir")
    co.add_argument("--batch-size", type=int, default=1, help="technical CPU batch size (production value unset)")
    co.add_argument("--standard-boundary", type=int, help="test boundary (production cap unset, D-020)")
    co.add_argument("--extended-boundary", type=int, help="test extension assigned before generation")
    co.add_argument("--resume", action="store_true")
    co.add_argument("--break-lock", action="store_true")
    act.add_parser("readiness", parents=[common, root], help="readiness of every generation operation")
    ci = act.add_parser("collection-inspect", parents=[common, root],
                        help="verify an M3 collection run and show its attempts and traces")
    ci.add_argument("--run-dir", required=True, help="the collection authority directory (containing authority.json)")
    ci.add_argument("--limit", type=int, default=5)
    vt.add_argument("--local-dir", help="directory already holding tokenizer.json + tokenizer_config.json "
                                        "(no download)")


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str, ensure_ascii=False))


def _artifact_root(args) -> Path:
    from .storage.paths import resolve_artifact_root
    from .config.loader import repo_root_from_package

    return resolve_artifact_root(getattr(args, "artifact_root", None), default=repo_root_from_package() / "artifacts")[0]


# -- preparation ---------------------------------------------------------------------------------------------------


def _prepare(reg: Registry, args) -> dict:
    """Validate the request against the gates and build everything except the model/backend."""
    from .contracts.common import SamplingParams
    from .generation.collection import Budget, CollectionSpec, items_from_cleaned, items_from_fixtures
    from .generation.prompts import load_generation_config, template_sha256
    from .orchestration.gates import RunRequest, enforce, guard_model_load

    gcfg, _ = load_generation_config()
    profile = reg.profile(args.mode)
    scientific = profile.mode in ("pilot", "full")
    model = reg.model(args.model or profile.subject_model)
    guard_model_load(model, profile)  # test mode: never research weights; pilot/full: never test models
    backend = args.backend or ("hf_transformers" if profile.mode == "test" else profile.generation_backend)
    if scientific and backend == "scripted_fixture":
        raise SafetyGateError("pilot/full generation never uses scripted fixtures")
    if backend == "vllm":
        raise SafetyGateError("vLLM is retired as the subject-model backend (D-143): generation runs Hugging Face "
                              "Transformers without vLLM (use hf_transformers or scripted_fixture)")
    if scientific:
        raise SafetyGateError("legacy per-dataset pilot/full generation is retired (M3, D-187): scientific natural "
                              "generation uses collection assignments from a validated master pool and is not "
                              "authorized in M3 (see `selfcorr generate readiness`)")

    # source
    if args.source == "fixtures":
        if scientific:
            raise SafetyGateError("pilot/full generation needs a cleaned dataset (--source cleaned:<dir>)")
        from .testing.reasoning_fixtures import FIXTURE_VERSION, FIXTURES

        items = items_from_fixtures(FIXTURES)
        source, digest, dataset_id = f"fixtures:{FIXTURE_VERSION}", FIXTURE_VERSION, None
    elif args.source.startswith("cleaned:"):
        directory = Path(args.source.split(":", 1)[1])
        man = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if not args.dataset or reg.dataset(args.dataset).id != man["dataset_id"]:
            raise ConfigError(f"--dataset must name the cleaned dataset ({man['dataset_id']})")
        if args.allow_infrastructure_test and scientific:
            raise SafetyGateError("--allow-infrastructure-test is for test mode only")
        items = items_from_cleaned(directory, reg, allow_infrastructure_test=bool(args.allow_infrastructure_test))
        from .data.store import sha256_file

        source = f"cleaned:{man.get('release_id', man['run_id'])}/{man['dataset_id']}"
        digest, dataset_id = sha256_file(directory / "manifest.json"), man["dataset_id"]
    else:
        raise ConfigError("--source must be 'fixtures' or 'cleaned:<dir>'")

    # gates (pilot/full reuse the planner's full gate set)
    gates = []
    if scientific:
        if not dataset_id:  # pragma: no cover - guarded above
            raise ConfigError("--dataset is required")
        from .orchestration.planner import build_plan

        plan = build_plan(reg, RunRequest(dataset=dataset_id, mode=args.mode, resume=args.resume,
                                          authorize_pilot=args.authorize_pilot, authorize_full=args.authorize_full,
                                          use_backup=args.use_backup, artifact_root=args.artifact_root))
        gates = [g.to_dict() for g in plan.gates]
        enforce(plan.gates)
        if args.samples_per_question is None:
            raise ConfigError("pilot/full need an explicit --samples-per-question (D-091 is OPEN)")
        if all(v is None for v in (args.max_traces, args.max_generated_tokens, args.max_hours)):
            raise SafetyGateError("pilot/full need an explicit budget: --max-traces, --max-generated-tokens or "
                                  "--max-hours")
        experiment_key = plan.experiment_key
    else:
        # Legacy per-dataset run key: no experiment slot exists since M2 (D-133); M3 replaces it with collection
        # assignments bound to a role manifest.
        experiment_key = f"unassigned_{dataset_id or 'fixtures'}"

    limits = profile.resource_limits
    max_new = args.max_new_tokens or (model.generation_defaults.max_new_tokens if profile.mode == "test"
                                      else limits.max_new_tokens)
    if max_new > limits.max_new_tokens:
        raise SafetyGateError(f"--max-new-tokens {max_new} exceeds the profile cap {limits.max_new_tokens}")
    max_prompt = limits.max_prompt_tokens or 256
    arch_limit = model.architecture.max_position_embeddings if model.architecture else None
    context = args.max_model_len or (max_prompt + max_new)
    if arch_limit and context > arch_limit:
        raise SafetyGateError(f"serving context {context} exceeds {model.id} max_position_embeddings {arch_limit}")
    d = model.generation_defaults
    sampling = SamplingParams(temperature=d.temperature, top_p=d.top_p, top_k=d.top_k, max_new_tokens=max_new)
    template_id = gcfg.model_templates[model.id]
    template = gcfg.prompt_templates[template_id]
    tokenizer = _tokenizer(model, profile)
    spec = CollectionSpec(
        mode=profile.mode, namespace=profile.artifact_namespace, synthetic=not scientific,
        experiment_key=experiment_key, dataset_id=dataset_id, source=source, source_digest=digest,
        model_id=model.id, model_revision=model.revision, tokenizer_revision=model.tokenizer_revision,
        template_id=template_id, template_sha256=template_sha256(template_id, template, tokenizer.chat_template),
        sampling=sampling, samples_per_question=args.samples_per_question or gcfg.defaults.samples_per_question,
        base_seed=gcfg.defaults.base_seed, backend=backend, precision=model.precision, max_prompt_tokens=max_prompt,
        max_context_tokens=context)
    # No per-experiment 50,000-question pool any more (D-004 superseded by D-139): default to every supplied item.
    pool = args.max_questions or limits.max_questions_per_dataset or len(items)
    batch = args.batch_size or gcfg.defaults.hf_batch_size
    hours = args.max_hours if args.max_hours is not None else None
    budget = Budget(args.max_traces, args.max_generated_tokens, hours * 3600 if hours is not None else None)
    return {"profile": profile, "model": model, "spec": spec, "items": items, "template": template,
            "tokenizer": tokenizer, "gates": gates, "pool": pool, "batch": batch, "budget": budget,
            "shard": args.shard_size or gcfg.defaults.shard_size, "max_attempts": gcfg.defaults.max_attempts}


def _tokenizer(model, profile):
    from .generation.models import load_research_tokenizer, tiny_tokenizer

    if model.random_init:
        return tiny_tokenizer()
    return load_research_tokenizer(model)  # tokenizer files only (pinned revision)  # pragma: no cover


def _backend(ctx: dict, args):
    from .generation.backends import HFTransformersBackend, ScriptedBackend

    spec, model, tok = ctx["spec"], ctx["model"], ctx["tokenizer"]
    if spec.backend == "scripted_fixture":
        from .testing.reasoning_fixtures import BY_ID

        scripts = {f.problem_id: f.text for f in BY_ID.values()}
        return ScriptedBackend(tok, scripts, max_context_tokens=spec.max_context_tokens)
    if spec.backend != "hf_transformers":   # pragma: no cover - refused in _prepare
        raise SafetyGateError(f"unsupported subject-model backend {spec.backend!r}")
    if True:
        if model.random_init:
            from .generation.models import build_tiny_model

            m = build_tiny_model(model, tok)
        else:  # pragma: no cover - research weights
            from .generation.models import load_research_model

            # M3.1 closure: the loader's readiness gate refuses every pinned-model operation in M3
            m = load_research_model(model, ctx["profile"], device=ctx["profile"].device,
                                    operation="bounded_pretrained_generation_validation")
        return HFTransformersBackend(m, tok, precision=model.precision, batch_size=ctx["batch"],
                                     max_context_tokens=spec.max_context_tokens)


# -- actions -------------------------------------------------------------------------------------------------------


def _plan(reg: Registry, args) -> int:
    from .generation.collection import GenerationStore, run_dir_for, run_status

    ctx = _prepare(reg, args)
    spec = ctx["spec"]
    run_dir = run_dir_for(_artifact_root(args), spec)
    pool = min(ctx["pool"], len(ctx["items"]))
    _print({"dry_run": True, "run_dir": str(run_dir), "run_key": spec.run_key(), "spec": spec.to_dict(),
            "items_available": len(ctx["items"]), "question_pool": pool,
            "planned_traces": pool * spec.samples_per_question, "batch_size": ctx["batch"],
            "budget": ctx["budget"].__dict__, "gates": ctx["gates"],
            "existing_run": run_status(run_dir) if GenerationStore(run_dir).exists() else None})
    return 0


def _run(reg: Registry, args) -> int:
    from .generation.collection import collect
    from .orchestration.planner import execution_environment

    ctx = _prepare(reg, args)
    with execution_environment(ctx["profile"]):  # test profile: sockets blocked, HF offline
        backend = _backend(ctx, args)
        result = collect(registry=reg, spec=ctx["spec"], items=ctx["items"], backend=backend,
                         tokenizer=ctx["tokenizer"], template=ctx["template"], artifact_root=_artifact_root(args),
                         max_questions=ctx["pool"], batch_size=ctx["batch"], shard_size=ctx["shard"],
                         max_attempts=ctx["max_attempts"], budget=ctx["budget"], resume=args.resume,
                         break_lock=args.break_lock, log=lambda m: print(m, file=sys.stderr))
    _print(result.to_dict())
    return 0


def _smoke(reg: Registry, args) -> int:
    import torch

    from .generation.backends import GenerationRequest, HFTransformersBackend
    from .generation.models import build_tiny_model, decoder_layers, tiny_tokenizer
    from .generation.prompts import check_template, load_generation_config, render_prompt
    from .generation.models import GENERATION_SUFFIX
    from .contracts.common import SamplingParams
    from .orchestration.planner import execution_environment

    profile = reg.profile("test")
    model_cfg = reg.model(args.model)
    gcfg, _ = load_generation_config()
    template = gcfg.prompt_templates[gcfg.model_templates[model_cfg.id]]
    with execution_environment(profile):
        tok = tiny_tokenizer()
        model = build_tiny_model(model_cfg, tok)
        prompt = render_prompt(tok, template, "What is 2 + 3?")
        with torch.no_grad():
            out = model(torch.tensor([prompt.token_ids]), output_hidden_states=True)
        backend = HFTransformersBackend(model, tok, precision="fp32", batch_size=1)
        sampling = SamplingParams(temperature=0.6, top_p=0.95, top_k=0, max_new_tokens=args.max_new_tokens)
        res = backend.generate([GenerationRequest("smoke-0", prompt.token_ids, sampling, 7)])[0]
        again = backend.generate([GenerationRequest("smoke-1", prompt.token_ids, sampling, 7)])[0]
    _print({"model": model_cfg.id, "layers": len(decoder_layers(model)),
            "hidden_states": len(out.hidden_states), "parameters": sum(p.numel() for p in model.parameters()),
            "logits_shape": list(out.logits.shape), "template_check_ok": check_template(tok, template,
                                                                                      GENERATION_SUFFIX)["ok"],
            "prompt_tokens": len(prompt.token_ids), "generated_tokens": len(res.generated_token_ids),
            "termination": res.termination, "same_seed_reproduces": res.generated_token_ids == again.generated_token_ids,
            "note": "random weights: output is meaningless by design (infrastructure test only)"})
    return 0


def _fixtures(reg: Registry, args) -> int:
    from .generation.collection import collect
    from .orchestration.planner import execution_environment
    from .testing.reasoning_fixtures import FIXTURE_MAX_NEW_TOKENS, FIXTURES, fixture_metadata

    ns = argparse.Namespace(**{**vars(args), "mode": "test", "dataset": None, "source": "fixtures",
                               "backend": "scripted_fixture", "model": "tiny_llama_4l", "samples_per_question": 1,
                               "max_questions": None, "max_new_tokens": FIXTURE_MAX_NEW_TOKENS, "max_model_len": None, "batch_size": None,
                               "shard_size": None, "max_traces": None, "max_generated_tokens": None, "max_hours": None,
                               "resume": True, "break_lock": False, "authorize_pilot": False, "authorize_full": None,
                               "use_backup": False, "allow_infrastructure_test": False})
    ctx = _prepare(reg, ns)
    with execution_environment(ctx["profile"]):
        result = collect(registry=reg, spec=ctx["spec"], items=ctx["items"], backend=_backend(ctx, ns),
                         tokenizer=ctx["tokenizer"], template=ctx["template"], artifact_root=_artifact_root(args),
                         max_questions=None, batch_size=ctx["batch"], shard_size=ctx["shard"],
                         max_attempts=ctx["max_attempts"], budget=ctx["budget"], resume=True)
    meta = result.run_dir / "fixtures_metadata.jsonl"
    lines = [json.dumps(fixture_metadata(f, ctx["tokenizer"]), ensure_ascii=False) for f in FIXTURES]
    tmp = meta.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(meta)
    _print({**result.to_dict(), "fixtures": len(FIXTURES), "metadata": str(meta), "synthetic": True})
    return 0


def _status(reg: Registry, args) -> int:
    from .generation.collection import find_runs, run_status

    runs = [Path(args.run)] if args.run else find_runs(_artifact_root(args))
    _print({"runs": [run_status(r) for r in runs]})
    return 0


def _inspect(reg: Registry, args) -> int:
    from .generation.collection import iter_traces

    out = []
    for t in iter_traces(Path(args.run), include_failures=args.failures):
        if args.trace_id and t.trace_id != args.trace_id:
            continue
        out.append({"trace_id": t.trace_id, "problem_id": t.problem_id, "sample_index": t.sample_index,
                    "seed": t.seed, "termination": t.termination, "truncated": t.truncated,
                    "prompt_tokens": len(t.prompt_token_ids), "generated_tokens": t.generation_length,
                    "eos_emitted": t.eos_emitted, "error": t.error, "synthetic": t.provenance.synthetic,
                    "fixture": t.synthetic_fixture_id, "text_preview": t.generated_text[:300],
                    **({"prompt_token_ids": t.prompt_token_ids, "generated_token_ids": t.generated_token_ids}
                       if args.trace_id else {})})
        if len(out) >= args.limit and not args.trace_id:
            break
    _print({"traces": out})
    return 0


def _validate_tokenizer(reg: Registry, args) -> int:  # pragma: no cover - needs the pinned tokenizer files
    report = validate_research_tokenizer(reg, args.model, local_dir=args.local_dir)
    _print(report)
    return 0 if report["ok"] else 2


def validate_research_tokenizer(reg: Registry, model_id: str, *, local_dir: Optional[str] = None) -> dict:
    """Production loader vs ``tokenizers.Tokenizer.from_file`` on the same files, plus the chat-template checks."""
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast

    from .generation.models import (library_versions, load_research_tokenizer, tokenizer_file_hashes,
                                    tokenizer_snapshot)
    from .generation.prompts import check_template, load_generation_config
    from .generation.tokenizer_parity import compare_with_reference

    model = reg.model(model_id)
    if model.chat_template is None:
        raise ConfigError(f"{model.id} has no expected chat-template suffix")
    path = tokenizer_snapshot(model, local_dir=local_dir)
    tok = load_research_tokenizer(model, local_dir=str(path))
    reference = Tokenizer.from_file(str(path / "tokenizer.json"))
    gcfg, _ = load_generation_config()
    template = gcfg.prompt_templates[gcfg.model_templates[model.id]]
    specials = {k: v for k, v in (model.special_tokens or {}).items() if isinstance(v, int)}
    expected = {**specials, **{t: specials[k] for t, k in (("<think>", "think_open_token_id"),
                                                             ("</think>", "think_close_token_id")) if k in specials}}
    parity = compare_with_reference(
        tok, reference, special_token_ids=expected,
        chat_messages=template.messages("What is 1 + 1?"), expected_suffix=model.chat_template.generation_suffix,
        reload=lambda d: PreTrainedTokenizerFast.from_pretrained(d, local_files_only=True))
    tmpl = check_template(tok, template, model.chat_template.generation_suffix)
    special_ok = all(getattr(tok, f"{k}_token_id") == specials.get(f"{k}_token_id")
                     for k in ("bos", "eos") if f"{k}_token_id" in specials)
    return {"model": model.id, "hf_repo": model.hf_repo, "tokenizer_revision": model.tokenizer_revision,
            "tokenizer_files_sha256": tokenizer_file_hashes(path), "libraries": library_versions(),
            "loader": "PreTrainedTokenizerFast.from_pretrained (generic tokenizer.json backend)",
            "tokenizer_class": type(tok).__name__, "vocab_size": len(tok), "bos_token_id": tok.bos_token_id,
            "eos_token_id": tok.eos_token_id, "pad_token_id": tok.pad_token_id,
            "model_max_length": tok.model_max_length, "special_ids_match_config": special_ok,
            "template": tmpl, "parity": parity, "ok": bool(parity["ok"] and tmpl["ok"] and special_ok)}


def _collect(reg: Registry, args) -> int:
    """M3 offline natural collection over a synthetic infrastructure-test pool (scripted or tiny random-weight
    model). Real releases, pinned models, pilot and production collection are refused in M3."""
    import tempfile

    from .contracts.common import RecordProvenance
    from .generation.assignments import build_assignments
    from .generation.engine import ENGINE, ScriptedExecutor
    from .generation.natural import CollectionAuthority, run_collection, verify_store
    from .generation.readiness import require_generation_operation
    from .orchestration.planner import execution_environment
    from .testing import generation_fixtures as gf

    if args.source != "fixtures":
        raise SafetyGateError("M3 collects only from the synthetic fixture pool; collection from a real master-pool "
                              "release is a scientific operation and is not authorized in M3")
    profile = reg.profile("test")
    scripted = args.engine == "scripted"
    operation = "offline_scripted_generation" if scripted else "offline_tiny_model_generation"
    require_generation_operation(operation, namespace="test", synthetic=True, release_kind="infrastructure_test",
                                 backend="scripted_fixture" if scripted else "hf_transformers")
    run_dir = Path(args.run_dir) if args.run_dir else _artifact_root(args) / "test" / "m3_collection" / args.engine
    with execution_environment(profile):  # sockets blocked, HF offline
        if (run_dir / "collection").exists() and not args.resume:
            raise ConfigError(f"{run_dir} exists; pass --resume to continue it")
        with tempfile.TemporaryDirectory() as tmp:     # the synthetic pool is deterministic: same release identity
            pool = gf.fixture_pool(Path(tmp))
        from .generation.models import tiny_tokenizer

        tok = tiny_tokenizer()
        proto = gf.test_protocol(pool, backend="scripted_fixture" if scripted else "hf_transformers",
                                 engine=None if scripted else ENGINE, standard=args.standard_boundary,
                                 extended=args.extended_boundary)
        prov = RecordProvenance(**gf.PROV)
        assignments = build_assignments(pool, proto, prov)
        executor = (ScriptedExecutor(gf.scripted_scripts(pool, proto, tok), eos_token_id=tok.eos_token_id,
                                     model_id="tiny_llama_4l") if scripted else None)
        env = gf.tiny_environment(pool, proto, executor=executor, batch_size=args.batch_size)
        # M3.1 (C1): the fixture protocol is bound to the authority at <run_dir>/collection (created on first use);
        # every later invocation resumes that one protocol history
        authority = CollectionAuthority(run_dir / "collection", create=True)
        env.protocol = env.protocol.model_copy(update={"storage_authority_id": authority.authority_id})
        store = authority.protocol_store(env.protocol.protocol_id)
        report = run_collection(store, env, assignments, break_lock=args.break_lock)
        _print({"operation": operation, "run_dir": str(store.root), "report": report.to_dict(),
                "verification": verify_store(store, pool, render=env.render),
                "note": "offline engineering run: synthetic pool and scripted/random-weight model only; not "
                        "evidence about the pinned subject model"})
    return 0


def _readiness(reg: Registry, args) -> int:
    from .generation.readiness import readiness_overview

    model = reg.model("deepseek_r1_distill_llama_8b")
    ov = readiness_overview(implementation_version=None, model_id=model.id, model_revision=model.revision,
                            tokenizer_revision=model.tokenizer_revision)
    if args.json:
        _print(ov)
    else:
        for op, r in ov["operations"].items():
            print(f"{op:44s} scientific={r['scientific']!s:5s} authorized={r['authorized_for_execution']}")
    return 0


def _collection_inspect(reg: Registry, args) -> int:
    from .generation.natural import CollectionAuthority, NaturalCollectionStore, verify_store

    authority = CollectionAuthority(Path(args.run_dir))       # refuses a directory that is not an authority
    bindings = sorted((authority.root / "protocols").glob("proto_*/protocol.json"))
    if len(bindings) != 1:
        raise ConfigError(f"{authority.root}: expected one protocol history, found {len(bindings)}")
    import json as _json

    pid = _json.loads(bindings[0].read_text(encoding="utf-8"))["protocol_id"]
    store = NaturalCollectionStore(authority, pid)
    traces = store.traces()[: args.limit]
    _print({"identity": store.identity(), "verification": verify_store(store),
            "attempts": [{"attempt_id": a.attempt_id, "assignment_id": a.assignment_id, "status": a.status,
                          "acceptance": a.acceptance.status,
                          "failure": a.failure.reason_code if a.failure else None} for a in store.all_attempts()],
            "traces": [{"trace_id": t.trace_id, "canonical_question_id": t.binding.canonical_question_id,
                        "research_role": t.binding.research_role, "termination": t.termination,
                        "emitted": t.generation_length, "processed": t.processed_generated_tokens,
                        "views": [v.model_dump(mode="json") for v in t.views],
                        "activation_capture": t.activation_capture} for t in traces]})
    return 0


HANDLERS = {"plan": _plan, "run": _run, "smoke": _smoke, "fixtures": _fixtures, "status": _status,
            "inspect": _inspect, "validate-tokenizer": _validate_tokenizer, "collect": _collect,
            "readiness": _readiness, "collection-inspect": _collection_inspect}


def run(reg: Registry, args) -> int:
    return HANDLERS[args.generate_command](reg, args)
