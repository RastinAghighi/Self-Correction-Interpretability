"""TV-I1 offline end-to-end run: a tiny random-weight model on the CPU, the public engine, capture and storage
interfaces, and the independent technical-validation checks. Nothing here is evidence about the subject model.

The miniature prompts are separate from the frozen 32-prompt fixture. Termination is CONTROLLED: the end-of-sequence id
is chosen from a first run so that the middle row of three ends early. That is a fixture device; the planned natural
cases never choose or suppress an end-of-sequence token.
"""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from ..errors import SafetyGateError
from ..validation.technical import numerics as N
from ..validation.technical import reference as R
from ..validation.technical.evidence import Check, OfflineSummary
from ..validation.technical.fixture import FixtureManifest, load_manifest, manifest_digest
from .guards import OFFLINE_ENV, network_blocked

HIDE_GPU = {"CUDA_VISIBLE_DEVICES": "", "NVIDIA_VISIBLE_DEVICES": "none"}
MINI_CAP, MINI_STANDARD, MINI_BLOCK_ROWS = 14, 8, 4
MINI_QUESTIONS = (("mini-ari-1", "arithmetic", "calibration", "2 + 3 = ?"),
                  ("mini-alg-1", "algebra", "calibration", "Solve x + 4 = 9 for x."),
                  ("mini-num-1", "number_theory", "qualification", "Is 91 a prime number? Answer yes or no."))


def require_isolation() -> None:
    """Fail closed unless this process cannot reach the network, the Hub or a GPU."""
    problems = [f"{k} is not {v}" for k, v in OFFLINE_ENV.items() if os.environ.get(k) != v]
    if not network_blocked():
        problems.append("outbound network access is not blocked")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        problems.append("GPUs are visible")
    import torch

    if torch.cuda.is_available():                      # pragma: no cover - CPU-only environment
        problems.append("a GPU is available")
    if problems:
        raise SafetyGateError("the offline technical validation needs an isolated process: " + "; ".join(problems))


def mini_manifest(**changes: Any) -> FixtureManifest:
    """A three-prompt manifest with the same schema and partition rules as the frozen fixture."""
    real = load_manifest()
    data = {**real.model_dump(mode="json"), "fixture_id": "tv_mini_test_fixture", "subject_model": "tiny_llama_4l",
            "prompt_template": "tiny_test_v1", "max_prompt_tokens": 256, "max_total_context": 512,
            "prompts": [{"id": i, "category": c, "partition": p, "cap": MINI_CAP, "length": "short", "text": t}
                        for i, c, p, t in MINI_QUESTIONS], **changes}
    draft = _Draft(data)
    return FixtureManifest.model_validate({**data, "manifest_sha256": manifest_digest(draft)})


class _Draft:
    """Just enough of a manifest to compute the digest that its validation then requires."""

    def __init__(self, data: dict):
        from ..validation.technical.fixture import FixturePrompt

        self.data, self.prompts = data, [FixturePrompt.model_validate(p) for p in data["prompts"]]

    def model_dump(self, *, mode: str, exclude: set) -> dict:
        return {k: ([p.model_dump(mode=mode) for p in self.prompts] if k == "prompts" else v)
                for k, v in self.data.items() if k not in exclude}


@dataclass
class MiniRun:
    model: Any
    facts: list[R.SequenceFacts]
    seen: list[R.ObservedForward]
    seeds: dict[str, int]
    eos: int
    fetch: R.Fetch                                     # reads the reopened store
    stored: dict[tuple[str, int], list[int]]
    outcomes: list
    capture_ids: dict[str, str]
    store_root: Path
    num_layers: int
    prompt_ids: dict[str, str] = field(default_factory=dict)       # sequence id -> fixture prompt id
    transitions: dict[str, dict[str, list[int]]] = field(default_factory=dict)

    @property
    def middle(self) -> str:
        return self.facts[1].sequence_id


def _middle_row_ends_first(tokens: Sequence[Sequence[int]]) -> int:
    """A token whose first occurrence ends the middle row after 3-6 tokens and neither of its neighbours by then or
    before their caps; deterministic for a fixed model and fixed seeds."""
    a, b, c = tokens
    for k in range(2, 6):
        if b[k] not in b[:k] and b[k] not in a and b[k] not in c:
            return b[k]
    raise SafetyGateError("fixture assumption failed: no token ends only the middle row")


def mini_run(root: Path, manifest: Optional[FixtureManifest] = None, *, dtype: str = "float32") -> MiniRun:
    """Three unequal prompts in one batch; the middle row is removed first, the others continue past their standard
    boundary to the cap, whose token is emitted and never processed. Stored with the M5 store, read back through a new
    store handle."""
    from ..config.registry import Registry
    from ..generation.engine import SequenceRequest
    from ..generation.models import build_tiny_model, tiny_tokenizer
    from ..generation.prompts import load_generation_config, render_prompt
    from .capture_fixtures import run_session

    m = manifest or mini_manifest()
    tok = tiny_tokenizer()
    model = build_tiny_model(Registry.load().model("tiny_llama_4l"), tok, dtype=dtype)
    template = load_generation_config()[0].prompt_templates[m.prompt_template]
    reqs = [SequenceRequest(f"att_{i:024x}", f"coll_{i:024x}", render_prompt(tok, template, p.raw_text).token_ids,
                            m.sampling_params(p.cap), MINI_STANDARD, m.seed(p.id)) for i, p in enumerate(m.prompts)]
    unused = model.config.vocab_size - 1               # the first run ends only at the caps
    first = run_session(model, tok, reqs, eos=[unused])
    eos = _middle_row_ends_first([o.generated_token_ids for o in first.outcomes])
    return stored_run(root, model, tok, reqs, eos=eos, cap=MINI_CAP, standard=MINI_STANDARD,
                      names=[p.id for p in m.prompts])


def stored_run(root: Path, model, tok, reqs: Sequence, *, eos: int, cap: int, standard: int, names: Sequence[str],
               feed: Optional[Sequence[int]] = None) -> MiniRun:
    """One batch through the engine with real capture and storage, read back through a new store handle. ``feed``: the
    ids a single controlled sequence is given instead of its own samples; the validator still observes the raw logits,
    because only the engine's copy is replaced after the validator's hook."""
    import torch

    from ..activations.capture import OriginalActivationCapture
    from ..activations.store import LocalActivationStore
    from ..activations.store.reader import ActivationReader
    from .capture_fixtures import manifest_for, run_session
    from .storage_fixtures import (capture_config, manifest_sha256, new_store, provenance_model, storage_config,
                                   storage_sink)

    if feed is not None and (len(reqs) != 1 or len(feed) < cap or eos in feed[:cap]):
        raise SafetyGateError("a controlled feed is one sequence with an id for every position and no end of sequence")

    def forced(module, args, output):
        out = torch.full_like(output, -1e4)
        out[..., feed[len(rec.forwards) - 1]] = 0.0                                   # type: ignore[index]
        return out

    cfg = capture_config("generated_processed")
    store = new_store(Path(root))
    sink = storage_sink(store, cfg, storage_config(block_rows=MINI_BLOCK_ROWS, shard_max_bytes=20480))
    observer = OriginalActivationCapture(cfg, sink=sink)
    with R.ForwardRecorder(model) as rec:
        handle = model.lm_head.register_forward_hook(forced) if feed is not None else None
        try:
            run = run_session(model, tok, reqs, observer=observer, eos=[eos])
        finally:
            if handle is not None:
                handle.remove()
    records = {}
    for o in run.outcomes:
        cm = manifest_for(o)
        records[o.sequence_id] = (cm, sink.finalize_completed(cm, manifest_sha256(cm), provenance_model()))

    reader = ActivationReader(LocalActivationStore(Path(root)), strict=True)      # a new handle: nothing in memory
    ids = {s: cm.capture_manifest_id for s, (cm, _) in records.items()}
    layers = model.config.num_hidden_layers

    def fetch(sequence: str, layer: int, position: int):
        return reader.read(ids[sequence], layer, [position]).rows.get(position)

    stored: dict[tuple[str, int], list[int]] = {}      # block by block: a position stored twice appears twice
    for s, cid in ids.items():
        for b in reader.index(cid).blocks:
            stored.setdefault((s, b.layer), []).extend(b.positions.positions())
    facts = [R.SequenceFacts(o.sequence_id, tuple(o.prompt_token_ids), tuple(o.generated_token_ids), cap,
                             standard)
             for o in run.outcomes]
    transitions = {}
    for f in facts:
        P, shard, first_rows, first_shard = len(f.prompt_ids), None, [], []
        for b in sorted((b for b in reader.index(ids[f.sequence_id]).blocks if b.layer == 0),
                        key=lambda b: b.positions.ranges[0][0]):
            g = b.positions.ranges[0][0] - P
            if g:
                first_rows += [g - 1, g]
            if shard not in (None, b.shard_id):
                first_shard += [g - 1, g]
            shard = b.shard_id
        transitions[f.sequence_id] = {"block_transition": first_rows, "shard_transition": first_shard}
    return MiniRun(model=model, facts=facts, seen=rec.forwards, seeds={r.sequence_id: r.seed for r in reqs}, eos=eos,
                   fetch=fetch, stored=stored, outcomes=run.outcomes, capture_ids=ids, store_root=Path(root),
                   num_layers=layers, prompt_ids={r.sequence_id: name for r, name in zip(reqs, names)},
                   transitions=transitions)


# -- fault injection (validator sensitivity) --------------------------------------------------------------------------------


def _changed_byte(row):
    import torch

    raw = row.clone().contiguous().view(torch.uint8).clone()
    raw[0] ^= 1
    return raw.view(row.dtype)


def injected_faults(run: MiniRun) -> dict[str, R.Fetch]:
    """Readers that return ONE kind of wrong data for one coordinate; each must be reported by verify_coordinates."""
    s, other = run.facts[0], run.facts[2]
    p, last = len(s.prompt_ids) + 1, run.num_layers - 1
    good = run.fetch

    def at(target: tuple[str, int, int], wrong) -> R.Fetch:
        return lambda seq, L, q: wrong() if (seq, L, q) == target else good(seq, L, q)

    sid = s.sequence_id
    prefill = run.seen[0].blocks[0]
    return {
        "byte_corruption": at((sid, 0, p), lambda: _changed_byte(good(sid, 0, p))),
        "shifted_token": at((sid, 0, p), lambda: good(sid, 0, p + 1)),
        "swapped_layer": at((sid, 0, p), lambda: good(sid, 1, p)),
        "swapped_row": at((sid, 0, p), lambda: good(other.sequence_id, 0, len(other.prompt_ids) + 1)),
        "post_norm_substitution": at((sid, last, p), lambda: run.seen[2].norm_output[0, 0]),
        "padding_as_data": at((sid, 0, p), lambda: prefill[0, 0]),
        "missing_coordinate": at((sid, 0, p), lambda: None)}


def sensitivity(run: MiniRun) -> dict[str, bool]:
    out = {name: bool(R.verify_coordinates(run.seen, run.facts, f, run.stored, num_layers=run.num_layers).problems)
           for name, f in injected_faults(run).items()}
    s = run.facts[0]
    extra = {**run.stored, (s.sequence_id, 0): [*run.stored[(s.sequence_id, 0)], len(s.logical_ids)]}
    out["terminal_token_stored"] = bool(R.verify_coordinates(run.seen, run.facts, run.fetch, extra,
                                                             num_layers=run.num_layers).problems)
    key = (s.sequence_id, 0)
    twice = {**run.stored, key: [*run.stored[key], run.stored[key][0]]}
    out["duplicate_stored_coordinate"] = bool(R.verify_coordinates(run.seen, run.facts, run.fetch, twice,
                                                                   num_layers=run.num_layers).problems)
    out["missing_inventory"] = bool(R.verify_coordinates(run.seen, run.facts, run.fetch, {},
                                                         num_layers=run.num_layers).problems)
    end = len(s.logical_ids)
    out["terminal_token_returned"] = bool(R.verify_coordinates(
        run.seen, run.facts, lambda q, L, p: run.fetch(q, L, p - (p == end)), run.stored,
        num_layers=run.num_layers).problems)
    seeds = {**run.seeds, s.sequence_id: run.seeds[s.sequence_id] + 1}
    out["reseeded_generator"] = bool(replay(run, seeds).problems)
    return out


def replay(run: MiniRun, seeds: Optional[Mapping[str, int]] = None) -> R.SamplerReplay:
    return R.replay_sampler(run.seen, run.facts, seeds or run.seeds, temperature=0.6, top_p=0.95)


# -- comparisons and summary ---------------------------------------------------------------------------------------------------


def cache_free_rows(run: MiniRun, seed: int, limits: N.Limits = N.LIMITS) -> tuple[list[dict], dict]:
    """Stored cached activations and observed logits against unbatched, unpadded, cache-free forwards of the original
    ids at the predetermined checkpoints."""
    rows, marks = [], {}
    events = R.compaction_events(run.facts)
    forwards = R.expected_forwards(run.facts)
    for f in run.facts:
        P = len(f.prompt_ids)
        ev = {**events[f.sequence_id], **run.transitions[f.sequence_id]}
        if len(f.emitted_ids) > MINI_STANDARD:         # the boundary token and the first extended one
            ev.update(R.CHECKPOINTS.planned_events(f.cap, standard_boundary=MINI_STANDARD))
        marks[f.sequence_id] = R.select_checkpoints(f.processed_generated, cap=f.cap, seed=seed, events=ev,
                                                    sequence_id=run.prompt_ids[f.sequence_id])
        for c in marks[f.sequence_id]["selected"]:
            g = c["index"]
            ref = R.cache_free_state(run.model, f.logical_ids[:P + g + 1])
            where = next(r for r in forwards[g + 1].rows if r.sequence_id == f.sequence_id)
            base = {"sequence": run.prompt_ids[f.sequence_id], "position": g, "batch": len(forwards[g + 1].rows),
                    "reasons": c["reasons"]}
            dist = N.compare_distribution(ref.logits, run.seen[g + 1].logits[where.row, -1], kind="raw", limits=limits)
            for L in range(run.num_layers):
                a = N.compare_activation(ref.blocks[L], run.fetch(f.sequence_id, L, P + g), limits)
                rows.append({**base, "layer": L, "zone": N.worst([a.zone, dist.zone]), "raw_tv": dist.total_variation,
                             **{k: getattr(a, k) for k in (*N.ACTIVATION_METRICS, "rmse", "max_abs", "norm_drift")}})
    return rows, marks


def reference_work_problems(run: MiniRun, marks: Mapping[str, dict]) -> tuple[list[str], str]:
    """The realized reference work against the bound a plan would have declared: regular storage blocks and the standard
    boundary at known places, and up to three indices for each of the other rows' removals at unknown ones."""
    problems, actual, limit = [], R.ReferenceWork(0, 0), R.ReferenceWork(0, 0)
    for f in run.facts:
        P = len(f.prompt_ids)
        planned = R.CHECKPOINTS.planned_events(f.cap, block_rows=MINI_BLOCK_ROWS, standard_boundary=MINI_STANDARD)
        a = R.reference_work(P, marks[f.sequence_id]["selected"])
        b = R.CHECKPOINTS.bound(P, f.cap, planned, unplaced=3 * (len(run.facts) - 1))
        if a.forwards > b.forwards or a.tokens > b.tokens:
            problems.append(f"{run.prompt_ids[f.sequence_id]}: {a} exceeds {b}")
        actual, limit = actual + a, limit + b
    return problems, (f"{actual.forwards} of at most {limit.forwards} forwards, {actual.tokens} of at most "
                      f"{limit.tokens} tokens")


def offline_summary(root: Path, *, manifest: Optional[FixtureManifest] = None) -> OfflineSummary:
    """The complete offline demonstration. Raises nothing for a failed check: it is reported as failed."""
    import torch
    import transformers

    from ..config.registry import Registry
    from ..generation.readiness import readiness_overview
    from ..generation.sampling import build_warpers
    from ..validation.technical.plan import admission_blockers, build_plan

    require_isolation()
    real, mini = load_manifest(), manifest or mini_manifest()
    plan = build_plan(real)
    run = mini_run(root, mini)

    def check(name: str, area: str, problems: Sequence[str], good: str) -> Check:
        return Check(check=name, area=area, status="fail" if problems else "pass",
                     detail="; ".join(problems[:3]) if problems else good)

    execution = R.check_execution(run.seen, run.facts, eos_ids=[run.eos], num_layers=run.num_layers)
    coords = R.verify_coordinates(run.seen, run.facts, run.fetch, run.stored, num_layers=run.num_layers)
    drawn = replay(run)
    rows, marks = cache_free_rows(run, mini.checkpoint_seed)
    numbers = N.summarize(rows, strata=("layer", "sequence", "position", "batch"))
    hidden = R.hidden_state_problems(run.model, run.facts[0].logical_ids)
    transformed = []
    for f, o in enumerate(run.seen):
        for r in range(o.logits.shape[0]):
            s = o.logits[r, -1].to(torch.float32)
            theirs = s.reshape(1, -1)
            for w in build_warpers(mini.sampling_params(MINI_CAP)):
                theirs = w(None, theirs)
            d = N.compare_distribution(R.nucleus_scores(s, temperature=0.6, top_p=0.95), theirs[0], kind="transformed")
            transformed += [f"forward {f} row {r}: {x}" for x in d.reasons]
    exact = run.facts[1]
    middle_ok = len(exact.emitted_ids) < MINI_CAP and exact.emitted_ids[-1] == run.eos and \
        all(len(f.emitted_ids) == MINI_CAP for f in (run.facts[0], run.facts[2]))
    checks = [
        check("environment isolation", "A1", [], "no network, no Hub access, no GPU"),
        Check(check="pinned tokenizer and rendered prompts", area="A2", status="blocked", needs_real_run=True,
              detail="pinned files are not used offline; the miniature run uses the in-memory test tokenizer"),
        check("inputs, masks, positions, cache rows and termination", "A3", execution,
              f"{len(run.seen)} forwards match the independent reconstruction"),
        check("middle row removed while two rows continue", "A3", [] if middle_ok else ["fixture did not do this"],
              f"middle row ended after {len(exact.emitted_ids)} tokens; its last token has no activation"),
        check("independent sampler replay", "A3", drawn.problems, f"{drawn.draws} draws reproduce the emitted ids"),
        check("transformed distributions", "A5", transformed, "independent nucleus equals the installed warpers"),
        check("bitwise same-forward comparison after storage read-back", "A4", coords.problems,
              f"{coords.verified} coordinates, new store handle"),
        check("built-in hidden states and raw last block", "A4", hidden,
              "intermediate entries equal; the last entry is normalized and differs from the raw block"),
        check("cached against cache-free prefixes", "A5", [f"{len(numbers['violations'])} comparison(s) not green"]
              if numbers["zone"] != "green" else [], f"{len(rows)} layer comparisons, FP32 CPU fixture"),
        check("reference work within its declared bound", "A7", *reference_work_problems(run, marks)),
        check("coverage of expected coordinates", "A7", [] if coords.status == "pass" else
              [f"{coords.status}: {coords.verified} of {coords.expected}, {coords.declared} declared"],
              "complete for the miniature run"),
        Check(check="throughput, memory and cost", area="A8", status="not_run", needs_real_run=True,
              detail="needs the real environment")]
    model_cfg = Registry.load().model(real.subject_model)
    gates = readiness_overview(implementation_version=None, model_id=model_cfg.id, model_revision=model_cfg.revision,
                               tokenizer_revision=model_cfg.tokenizer_revision)["operations"]
    return OfflineSummary(
        fixture_sha256=real.manifest_sha256, limits_sha256=N.LIMITS.sha256, plan_sha256=plan.plan_sha256,
        environment={"device": "cpu", "dtype": "float32", "model": "tiny_llama_4l (random weights)",
                     "attention": getattr(run.model.config, "_attn_implementation", None), "torch": torch.__version__,
                     "transformers": transformers.__version__, "python": platform.python_version(),
                     "mini_fixture_sha256": mini.manifest_sha256,
                     "seeds": {run.prompt_ids[k]: str(v) for k, v in run.seeds.items()},
                     "checkpoint_seed": mini.checkpoint_seed},
        coverage={"expected": coords.expected, "declared": coords.declared, "verified": coords.verified,
                  "assigned_tokens": sum(f.cap for f in run.facts),
                  "emitted_tokens": sum(len(f.emitted_ids) for f in run.facts),
                  "processed_tokens": sum(f.processed_generated for f in run.facts),
                  "checkpoints": {run.prompt_ids[k]: v for k, v in marks.items()}},
        checks=checks, numerics=numbers, sensitivity=sensitivity(run),
        gates={k: {"ready": v["ready"], "authorized_for_execution": v["authorized_for_execution"],
                   "blockers": v["blockers"][:4]} for k, v in gates.items() if v["scientific"]},
        blockers=admission_blockers(real, plan))
