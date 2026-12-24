"""TV-I1.2 offline equivalence of three paths over the same token ids, on tiny random-weight CPU models:

A  the cached incremental execution as the validator observed it (generated activations are read back from the store
   where there is one), B  isolated cache-free prefixes, C  one complete cache-free causal forward.

A-B, A-C and B-C are compared directly and reported apart; none is inferred from the other two. Miniature results
test the checking code. They say nothing about the numerical equivalence of the subject model.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Callable, Mapping, NamedTuple, Optional, Sequence

from ..validation.technical import numerics as N
from ..validation.technical import reference as R
from ..validation.technical import supplement as S
from .tv_fixtures import MINI_BLOCK_ROWS, MINI_CAP, MINI_STANDARD, MiniRun, mini_manifest, mini_run, stored_run

MINI_HYBRID = R.HybridReferencePolicy(min_assigned_cap=8)          # the miniature threshold tests mechanics only
PAIRS = (("A-B", "isolated_prefix", "cached"), ("A-C", "complete_causal", "cached"),
         ("B-C", "complete_causal", "isolated_prefix"))            # name, reference, candidate
ZONE_OUTCOME = {"green": "verified", "investigate": "investigate", "undefined": "failed", "fail": "failed"}


class World(NamedTuple):
    name: str
    model: Any
    facts: list[R.SequenceFacts]
    seen: list[R.ObservedForward]
    mini: Optional[MiniRun] = None


def model_of(dtype: str):
    from ..config.registry import Registry
    from ..generation.models import build_tiny_model, tiny_tokenizer

    tok = tiny_tokenizer()
    return build_tiny_model(Registry.load().model("tiny_llama_4l"), tok, dtype=dtype), tok


def scripted_world(name: str, prompts: Sequence[Sequence[int]], cap: int, *, dtype: str) -> World:
    """A batch that ends at its cap; the end-of-sequence id is one no prompt uses and the cap is short."""
    from .capture_fixtures import requests, run_session

    model, tok = model_of(dtype)
    eos = model.config.vocab_size - 1
    with R.ForwardRecorder(model) as rec:
        run = run_session(model, tok, requests(prompts, cap=cap), eos=[eos])
    facts = [R.SequenceFacts(o.sequence_id, tuple(o.prompt_token_ids), tuple(o.generated_token_ids), cap)
             for o in run.outcomes]
    return World(name, model, facts, rec.forwards)


def worlds(root: Path, dtype: str) -> list[World]:
    run = mini_run(Path(root) / f"store-{dtype}", mini_manifest(), dtype=dtype)
    return [World("stored left-padded batch with row removal and extension", run.model, run.facts, run.seen, run),
            scripted_world("one unpadded sequence", [[11, 12, 13, 14, 15]], 70, dtype=dtype),
            scripted_world("unequal lengths with repeated tokens", [[5] * 40, [5, 6, 7], [9, 9]], 20, dtype=dtype),
            scripted_world("single emission: nothing generated was processed", [[21, 22, 23]], 1, dtype=dtype)]


def cached_state(w: World, f: R.SequenceFacts, position: int) -> R.CacheFreeState:
    """Path A at one logical position. A missing original stays missing: ``None`` is never filled from a reference. The
    engine asks for the logits of the last prompt position only, so earlier prompt positions have none."""
    P = len(f.prompt_ids)
    e = R.expected_forwards(w.facts)[max(position - P + 1, 0)]
    r = next(r for r in e.rows if r.sequence_id == f.sequence_id)
    o, col = w.seen[e.index], r.column_start + position - r.logical_start
    logits = o.logits[r.row, col - r.column_start - len(r.ids)] if col == r.column_start + len(r.ids) - 1 else None
    stored = w.mini is not None and position >= P
    return R.CacheFreeState({L: w.mini.fetch(f.sequence_id, L, position) if stored else t[r.row, col]   # type: ignore[union-attr]
                             for L, t in o.blocks.items()}, logits, origin="original_execution",
                            method="cached", norm_input=o.norm_input[r.row, col], norm_output=o.norm_output[r.row, col])


def compare_states(ref: R.CacheFreeState, got: R.CacheFreeState, limits: N.Limits = N.LIMITS, *, logits: bool = True
                   ) -> list[dict]:
    """Every layer, the raw final decoder output, the normalized final state and both distributions. ``logits=False``
    only where the original execution has none by construction; absent logits are otherwise a finding."""
    out: list[dict] = []
    if logits and (ref.logits is None or got.logits is None):
        out.append({"what": "distribution", "layer": "logits", "zone": "undefined", "missing": True})
    elif logits:
        out.append(_compare_logits(ref, got, limits))
    parts = [(L, ref.blocks.get(L), got.blocks.get(L)) for L in sorted({*ref.blocks, *got.blocks})]
    parts += [("raw final output", ref.norm_input, got.norm_input), ("normalized final", ref.norm_output, got.norm_output)]
    for layer, x, y in parts:
        if x is None or y is None:
            out.append({"what": "activation", "layer": layer, "zone": "undefined", "missing": True})
            continue
        a = N.compare_activation(x, y, limits)
        out.append({"what": "activation", "layer": layer, "zone": a.zone, "identical": N.same_bits(x, y),
                    **{k: getattr(a, k) for k in (*N.ACTIVATION_METRICS, "max_abs")}})
    return out


def _compare_logits(ref: R.CacheFreeState, got: R.CacheFreeState, limits: N.Limits) -> dict:
    raw = N.compare_distribution(ref.logits, got.logits, kind="raw", limits=limits)
    top = N.compare_distribution(*(R.nucleus_scores(s.logits, temperature=0.6, top_p=0.95) for s in (ref, got)),
                                 kind="transformed", limits=limits)
    return {"what": "distribution", "layer": "logits", "zone": N.worst([raw.zone, top.zone]), "raw_tv": raw.total_variation,
            "transformed_tv": top.total_variation, "logit_max_abs": raw.logit_max_abs}


def compare_paths(w: World, *, complete: Optional[Mapping[str, R.CompleteCausalReference]] = None) -> list[dict]:
    """A-C at every processed position, prompt included; A-B and B-C where an isolated prefix is recomputed: the first,
    a middle and the last prompt position, and every index the isolated policy selects."""
    rows = []
    for f in w.facts:
        P, n = len(f.prompt_ids), len(f.logical_ids)
        c = (complete or {}).get(f.sequence_id) or R.complete_causal_reference(w.model, f)
        bad = c.problems(f, len(w.model.model.layers))
        if bad:
            raise R.SchemaError("; ".join(bad))
        marks = R.select_checkpoints(f.processed_generated, cap=f.cap, seed=7, sequence_id=f.sequence_id)["selected"]
        isolated = {0, P // 2, P - 1, *(P + k["index"] for k in marks)}
        for q in range(n):
            state = {"cached": cached_state(w, f, q), "complete_causal": c.state(q)}
            if q in isolated:
                state["isolated_prefix"] = R.cache_free_state(w.model, f.logical_ids[:q + 1])
            for pair, ref, got in PAIRS:
                if ref in state and got in state:
                    rows += [{"pair": pair, "sequence": f.sequence_id, "position": q, "prompt": q < P, **x}
                             for x in compare_states(state[ref], state[got], logits="cached" not in (ref, got) or q >= P - 1)]
    return rows


def digest_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Worst value of each metric and the complete zone count per pair; averages are left out on purpose."""
    out: dict[str, Any] = {}
    for pair in dict.fromkeys(r["pair"] for r in rows):
        own = [r for r in rows if r["pair"] == pair]
        act = [r for r in own if r["what"] == "activation"]
        dist = [r for r in own if r["what"] == "distribution"]
        worst = lambda rs, k, f=max: f((r[k] for r in rs if r.get(k) is not None), default=None)          # noqa: E731
        out[pair] = {
            "activation_comparisons": len(act), "distribution_comparisons": len(dist),
            "bitwise_identical_activations": sum(bool(r.get("identical")) for r in act),
            "zones": {z: sum(r["zone"] == z for r in own) for z in N.SEVERITY},
            "sequences": len({r["sequence"] for r in own}), "positions": len({(r["sequence"], r["position"]) for r in own}),
            "layers": sorted({r["layer"] for r in act if isinstance(r["layer"], int)}),
            "worst": {"relative_l2": worst(act, "relative_l2"), "cosine": worst(act, "cosine", min),
                      "normalized_peak": worst(act, "normalized_peak"), "max_abs": worst(act, "max_abs"),
                      "raw_tv": worst(dist, "raw_tv"), "transformed_tv": worst(dist, "transformed_tv")}}
    return out


# -- hybrid coverage of the stored miniature run ----------------------------------------------------------------------------


def storage_boundaries(run: MiniRun) -> dict[str, dict[str, list[int]]]:
    """Per sequence and event, the generated indices that open a block or a shard in ANY layer, read from the store."""
    from ..activations.store import LocalActivationStore
    from ..activations.store.reader import ActivationReader

    reader = ActivationReader(LocalActivationStore(run.store_root), strict=True)
    out = {}
    for f in run.facts:
        found: dict[str, set[int]] = {k: set() for k in R.STORAGE_EVENTS}
        layers: dict[int, list] = {}
        for b in reader.index(run.capture_ids[f.sequence_id]).blocks:
            layers.setdefault(b.layer, []).append((b.positions.ranges[0][0] - len(f.prompt_ids), b.shard_id))
        for blocks in layers.values():
            blocks.sort()
            for (_, before), (g, shard) in zip(blocks, blocks[1:]):
                found["block_transition"].add(g)
                if shard != before:
                    found["shard_transition"].add(g)
        out[f.sequence_id] = {k: sorted(v) for k, v in found.items()}
    return out


def sequence_evidence(w: World, f: R.SequenceFacts, sel: Mapping[str, Any], exact: Mapping,
                      complete: Optional[R.CompleteCausalReference], isolated: Callable[[int], R.CacheFreeState]
                      ) -> dict[str, dict[int, str]]:
    """Method -> generated index -> outcome over all layers, for every required index of one sequence."""
    P, layers = len(f.prompt_ids), len(w.model.model.layers)
    got: dict[str, dict[int, str]] = {m: {} for m in R.METHODS}
    usable = complete is not None and not complete.problems(f, layers)
    alone = {c["index"] for c in sel["selected"]}
    for i in (r["index"] for r in sel["required"]):
        pairs = [exact[(f.sequence_id, L, P + i)] for L in range(layers)]
        for k, m in enumerate(("same_forward", "storage")):
            states = {p[k] for p in pairs}
            got[m][i] = next((x for x in ("failed", "missing") if x in states), "verified")
        own = cached_state(w, f, P + i)
        refs = [complete.state(P + i)] if usable else []                               # type: ignore[union-attr]
        if i in alone:
            refs.append(isolated(i))
        for ref in refs:
            rows = compare_states(ref, own)
            got[ref.method][i] = "missing" if any(r.get("missing") for r in rows) else \
                ZONE_OUTCOME[N.worst(r["zone"] for r in rows)]
    return got


def hybrid_run(run: MiniRun, *, policy: R.HybridReferencePolicy = MINI_HYBRID, seed: int = 7
               ) -> tuple[list[R.HybridCoverage], dict[str, dict], dict[str, dict[str, dict[int, str]]]]:
    """The hybrid candidate on the stored miniature run: coverage, selections and the evidence behind them."""
    w = World("mini", run.model, run.facts, run.seen, run)
    exact: dict = {}
    R.verify_coordinates(run.seen, run.facts, run.fetch, run.stored, num_layers=run.num_layers, outcomes=exact)
    removal, opened = R.compaction_events(run.facts), storage_boundaries(run)
    reports, chosen, evidence = [], {}, {}
    for f in run.facts:
        P, s = len(f.prompt_ids), f.sequence_id
        events = {**removal[s], **R.CHECKPOINTS.planned_events(f.cap, standard_boundary=MINI_STANDARD)}
        sel = chosen[s] = policy.select(f.processed_generated, cap=f.cap, seed=seed, sequence_id=run.prompt_ids[s],
                                        boundaries=opened[s], events=events)
        complete = R.complete_causal_reference(run.model, f) if sel["required"] else None
        got = sequence_evidence(w, f, sel, exact, complete,
                                lambda i, f=f, P=P: R.cache_free_state(run.model, f.logical_ids[:P + i + 1]))
        evidence[s] = got
        reports.append(R.hybrid_coverage(sel, got, sequence_id=run.prompt_ids[s], policy=policy))
    return reports, chosen, evidence


def hybrid_work_problems(run: MiniRun, chosen: Mapping[str, dict], policy: R.HybridReferencePolicy = MINI_HYBRID
                         ) -> tuple[list[str], dict[str, dict]]:
    """Realized work against the declared bound. Removals of other rows are events at unknown places."""
    problems, out = [], {}
    for f in run.facts:
        P, sel = len(f.prompt_ids), chosen[f.sequence_id]
        real = R.reference_work(P, sel["selected"])
        if sel["required"]:
            real += R.ReferenceWork(1, len(f.logical_ids))
        isolated, complete = policy.bound(P, f.cap, R.CHECKPOINTS.planned_events(f.cap, standard_boundary=MINI_STANDARD),
                                          unplaced=3 * (len(run.facts) - 1))
        limit = isolated + complete
        if real.forwards > limit.forwards or real.tokens > limit.tokens:
            problems.append(f"{run.prompt_ids[f.sequence_id]}: {real} exceeds {limit}")
        out[run.prompt_ids[f.sequence_id]] = {"realized": real._asdict(), "bound": limit._asdict()}
    return problems, out


# -- negative controls -----------------------------------------------------------------------------------------------------------


def reference_faults(w: World) -> dict[str, bool]:
    """One deliberate defect of the complete reference at a time -> was it reported?"""
    import torch

    f = w.facts[0]
    P, layers = len(f.prompt_ids), len(w.model.model.layers)
    good = R.complete_causal_reference(w.model, f)
    q = P + f.processed_generated // 2

    def caught(ref: R.CompleteCausalReference) -> bool:
        if ref.problems(f, layers):
            return True
        return N.worst(r["zone"] for r in compare_states(ref.state(q), cached_state(w, f, q))) == "fail"

    def with_block(L: int, t) -> R.CompleteCausalReference:
        blocks = {**good.blocks, L: t}
        return dataclasses.replace(good, blocks=blocks, norm_input=blocks[layers - 1])

    ids = list(f.logical_ids)
    ids[1] = (ids[1] + 1) % 200
    other = R.complete_causal_reference(w.model, dataclasses.replace(
        f, prompt_ids=tuple(ids[:P]), emitted_ids=(*ids[P:], f.emitted_ids[-1])))
    shifted = dataclasses.replace(good, blocks={L: torch.roll(t, 1, 0) for L, t in good.blocks.items()},
                                  logits=torch.roll(good.logits, 1, 0), norm_input=torch.roll(good.norm_input, 1, 0),
                                  norm_output=torch.roll(good.norm_output, 1, 0))
    wrong = good.blocks[1].clone()
    wrong[q] *= 1.05
    return {
        "control: the unchanged reference passes": not caught(good),
        "shifted positions": caught(shifted), "swapped layers": caught(with_block(0, good.blocks[1])),
        "changed input ids": caught(other), "changed input ids, declared as the original ids": caught(
            dataclasses.replace(other, ids=f.logical_ids)),
        "another sequence": caught(dataclasses.replace(good, sequence_id="other")),
        "missing layer": caught(dataclasses.replace(good, blocks={k: v for k, v in good.blocks.items() if k})),
        "missing last position": caught(dataclasses.replace(good, blocks={L: t[:-1] for L, t in good.blocks.items()})),
        "missing logits": caught(dataclasses.replace(good, logits=None)),
        "normalized state as raw output": caught(with_block(layers - 1, good.norm_output)),
        "five percent error in one layer": caught(with_block(1, wrong))}


# -- suffix invariance --------------------------------------------------------------------------------------------------------------


def suffix_rows(model, prefix: Sequence[int], a: Sequence[int], b: Sequence[int], *, leak: bool = False) -> list[dict]:
    """States of a shared prefix under two continuations, at EVERY prefix position. ``leak``: the second forward is
    given an attention mask that shows the future (negative control; the model code is unchanged)."""
    import torch

    def forward(ids: Sequence[int], future: bool) -> R.CompleteCausalReference:
        f = R.SequenceFacts("suffix", tuple(ids), (0,), 1)                # all ids are inputs
        if not future:
            return R.complete_causal_reference(model, f)
        mask = torch.zeros(1, 1, len(ids), len(ids), dtype=next(model.parameters()).dtype)
        with R.ForwardRecorder(model) as rec, torch.inference_mode():
            model(input_ids=torch.tensor([list(ids)]), attention_mask=mask, use_cache=False)
        o = rec.forwards[0]
        return R.CompleteCausalReference("suffix", tuple(ids), {L: t[0] for L, t in o.blocks.items()}, o.logits[0],
                                         o.norm_input[0], o.norm_output[0])

    x, y = forward([*prefix, *a], False), forward([*prefix, *b], leak)
    return [{"pair": "suffix", "sequence": "suffix", "position": q, "prefix": len(prefix), **r}
            for q in range(len(prefix)) for r in compare_states(x.state(q), y.state(q))]


SUFFIXES = {"other tokens": ([31, 32, 33, 34, 35, 36], [91, 17, 60, 44, 8, 120]),
            "repeated tokens": ([31, 32, 33, 34, 35, 36], [7] * 6), "one token": ([31], [90])}
PREFIXES = {"one token": [40], "short": [40, 41, 42], "repeated tokens": [40] * 12,
            "longer": [(37 * i + 11) % 200 for i in range(64)]}


def suffix_report(dtype: str) -> dict[str, Any]:
    """Equal-shape perturbations are the test. Different suffix lengths change the execution shape and are a separate
    diagnostic, so a difference there is not attributed to a later token."""
    model, _ = model_of(dtype)
    equal = [r for p in PREFIXES.values() for a, b in SUFFIXES.values() for r in suffix_rows(model, p, a, b)]
    shape = [r for p in PREFIXES.values() for n in (1, 5, 40) for r in suffix_rows(model, p, [31], [31] * (n + 1))]
    leak = suffix_rows(model, PREFIXES["longer"], *SUFFIXES["other tokens"], leak=True)
    return {"equal_shape": digest_rows(equal)["suffix"], "changed_shape_diagnostic": digest_rows(shape)["suffix"],
            "prefix_lengths": sorted(len(p) for p in PREFIXES.values()),
            "future_leak_control": {"detected": N.worst(r["zone"] for r in leak) == "fail",
                                    **digest_rows(leak)["suffix"]["zones"]}}


# -- the long-decode supplement in miniature -------------------------------------------------------------------------------------


def mini_supplement(dtype: str = "float32", **changes: Any) -> S.LongDecodeSupplement:
    """The proposal with small lengths and otherwise the same content and rules."""
    from ..validation.technical.fixture import load_manifest

    data = {**S.load_supplement(load_manifest()).model_dump(mode="json"), "supplement_id": "tv_long_decode_miniature",
            "starting_context_tokens": 16, "assigned_caps": [32, 64, 128], "block_rows": MINI_BLOCK_ROWS, "dtype": dtype,
            "hybrid_policy_sha256": MINI_HYBRID.sha256, **changes}
    return S.LongDecodeSupplement.model_validate({**data, "supplement_sha256": S.supplement_digest(data)})


def token_streams(s: S.LongDecodeSupplement, tok) -> tuple[list[int], list[int]]:
    """BOS and the ids of both texts, cut to what the longest regime needs."""
    need = s.starting_context_tokens + s.assigned_caps[-1]
    return tuple([tok.bos_token_id, *tok(x.expand()[:20 * need], add_special_tokens=False).input_ids][:need]   # type: ignore[return-value]
                 for x in (s.material, s.changed_suffix_material))


def nested_regimes(root: Path, dtype: str) -> dict[str, Any]:
    """The mechanics of the supplement: one controlled feed with real capture and storage, every regime judged from
    its beginning, each prefix recomputed once, one complete forward and one changed suffix per regime."""
    from ..generation.engine import SequenceRequest

    s, problems = mini_supplement(dtype), []
    model, tok = model_of(dtype)
    ids, other = token_streams(s, tok)
    special = dict(bos_id=tok.bos_token_id, special_ids=set(tok.all_special_ids))
    problems += [x for stream in (ids, other) for x in S.stream_problems(s, stream, **special)]
    P, top = s.starting_context_tokens, s.assigned_caps[-1]
    req = SequenceRequest(f"att_{0:024x}", f"coll_{0:024x}", tuple(ids[:P]), mini_manifest().sampling_params(top), top, 1)
    run = stored_run(root, model, tok, [req], eos=model.config.vocab_size - 1, cap=top, standard=top,
                     names=[s.sequence_id], feed=ids[P:])
    whole = run.facts[0]
    if whole.prompt_ids + whole.emitted_ids != tuple(ids):
        problems.append("the engine did not process the controlled ids")
    problems += R.check_execution(run.seen, run.facts, eos_ids=[run.eos], num_layers=run.num_layers)
    w, exact = World("controlled feed", model, run.facts, run.seen, run), {}               # type: ignore[var-annotated]
    problems += R.verify_coordinates(run.seen, run.facts, run.fetch, run.stored, num_layers=run.num_layers,
                                     outcomes=exact).problems
    opened, done, rows, shape, suffix = storage_boundaries(run)[whole.sequence_id], {}, [], [], []
    obligations, regimes, complete = [], {}, {}
    for cap in s.assigned_caps:
        f = dataclasses.replace(S.regime_facts(s, ids, cap), sequence_id=whole.sequence_id)
        sel = S.realized_selection(s, cap, opened, processed=whole.processed_generated, policy=MINI_HYBRID)
        obligations += S.regime_obligations(s, cap, sel)["isolated"]
        c = complete[cap] = R.complete_causal_reference(model, f)

        def isolated(i: int, f=f) -> R.CacheFreeState:                     # one forward per distinct prefix
            if i not in done:
                done[i] = R.cache_free_state(model, f.logical_ids[:P + i + 1])
            return done[i]

        got = sequence_evidence(w, f, sel, exact, c, isolated)
        cover = R.hybrid_coverage(sel, got, sequence_id=s.sequence_id, policy=MINI_HYBRID)
        for i in (r["index"] for r in sel["required"]):
            state = {"cached": cached_state(w, f, P + i), "complete_causal": c.state(P + i)}
            if i in {k["index"] for k in sel["selected"]}:
                state["isolated_prefix"] = isolated(i)
            rows += [{"pair": pair, "sequence": str(cap), "position": i, **x} for pair, ref, had in PAIRS
                     if ref in state and had in state for x in compare_states(state[ref], state[had])]
        changed, last = S.changed_suffix(s, ids, other, cap, **special)
        d = R.complete_causal_reference(model, changed)
        suffix += [{"pair": "suffix", "sequence": str(cap), "position": q, **x}
                   for q in range(P + last + 1) for x in compare_states(c.state(q), d.state(q))]
        if N.same_bits(c.blocks[0][P + last + 1:], d.blocks[0][P + last + 1:]):
            problems.append(f"regime {cap}: the suffix did not change")
        regimes[str(cap)] = {"processed_positions": f.processed_generated, "coverage": cover.model_dump(mode="json"),
                             "sentinels": sel["sentinels"]}
    first = complete[s.assigned_caps[0]]
    shape = [{"pair": "length", "sequence": str(cap), "position": q, **x} for cap in s.assigned_caps[1:]
             for q in range(len(first.ids)) for x in compare_states(first.state(q), complete[cap].state(q))]
    n = len(s.assigned_caps)
    merged = R.obligation_work(R.merge_obligations(obligations))
    real = R.ReferenceWork(len(done) + 2 * n, sum(P + i + 1 for i in done) + 2 * sum(len(c.ids) for c in complete.values()))
    planned = S.supplement_workload(s, MINI_HYBRID)
    if merged.forwards != len(done) or real._asdict() != planned["regular"]["total"]:
        problems.append(f"realized {real}, planned {planned['regular']['total']}")
    if any(real._asdict()[k] > planned["conservative"]["total"][k] for k in ("forwards", "tokens")):
        problems.append("the realized work exceeds its ceiling")
    pairs, equal = digest_rows(rows), digest_rows(suffix)["suffix"]
    bad = {z for x in (*pairs.values(), equal) for z, k in x["zones"].items() if k}
    if bad & {"fail", "undefined"} or dtype == "float32" and (
            bad != {"green"} or any(r["coverage"]["status"] != "complete" for r in regimes.values())):
        problems.append(f"zones {sorted(bad)}")
    return {"mechanics": "NOT PASSED" if problems else "pass", "problems": problems, "supplement_sha256": s.supplement_sha256,
            "regimes": regimes, "pairs": pairs, "changed_suffix_equal_length": equal,
            "changed_length_diagnostic": digest_rows(shape)["length"], "realized_reference_work": real._asdict(),
            "planned": {k: planned[k]["total"] for k in ("regular", "conservative")},
            "limits": "a miniature with random weights; no regime of the proposal was executed"}


# -- report ---------------------------------------------------------------------------------------------------------------------------


def equivalence_report(root: Path) -> dict[str, Any]:
    """Everything the entry script writes as ``reference_equivalence.json``. A comparison that is not green is reported
    and never adjusted; FP32 has to be green for the offline mechanics to pass, BF16 is reported as measured."""
    from .tv_fixtures import require_isolation

    require_isolation()
    out: dict[str, Any] = {"paths": {"A": "cached incremental execution", "B": "isolated cache-free prefixes",
                                     "C": "one complete cache-free causal forward"}, "precision": {}, "problems": []}
    for dtype in ("float32", "bfloat16"):
        ws = worlds(root, dtype)
        rows = {w.name: compare_paths(w) for w in ws}
        reports, chosen, _ = hybrid_run(ws[0].mini)                                    # type: ignore[arg-type]
        over, work = hybrid_work_problems(ws[0].mini, chosen)                          # type: ignore[arg-type]
        faults, suffix = reference_faults(ws[0]), suffix_report(dtype)
        everything = [r for v in rows.values() for r in v]
        out["precision"][dtype] = {
            "all_worlds": digest_rows([{**r, "sequence": f"{k}/{r['sequence']}"} for k, v in rows.items() for r in v]),
            "worlds": {k: digest_rows(v) for k, v in rows.items()},
            "processed_generated": {w.name: [f.processed_generated for f in w.facts] for w in ws},
            "hybrid_coverage": [r.model_dump(mode="json") for r in reports], "hybrid_work": work,
            "sentinels": {ws[0].mini.prompt_ids[k]: v["sentinels"] for k, v in chosen.items()},  # type: ignore[union-attr]
            "negative_controls": faults, "suffix_invariance": suffix}
        out["problems"] += [f"{dtype}: {p}" for p in over] + [f"{dtype}: not detected: {k}" for k, v in faults.items() if not v]
        if not suffix["future_leak_control"]["detected"]:
            out["problems"].append(f"{dtype}: a visible future was not detected")
        zones = {r["zone"] for r in everything} | {z for z, n in suffix["equal_shape"]["zones"].items() if n}
        if zones & {"fail", "undefined"} or (dtype == "float32" and zones != {"green"}):
            out["problems"].append(f"{dtype}: zones {sorted(zones)}")
        if dtype == "float32" and any(r.status != "complete" for r in reports):
            out["problems"].append(f"{dtype}: hybrid coverage {[r.status for r in reports]}")
    out["mechanics"] = "pass" if not out["problems"] else "NOT PASSED"
    out["miniature_policy"] = {"min_assigned_cap": MINI_HYBRID.min_assigned_cap, "sha256": MINI_HYBRID.sha256, "cap": MINI_CAP}
    out["limits"] = (f"random weights, four layers, at most {max(len(f.logical_ids) for w in ws for f in w.facts)} positions; "
                     "no evidence about the subject model")
    return out
