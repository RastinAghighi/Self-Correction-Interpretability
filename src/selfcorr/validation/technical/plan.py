"""Deterministic technical-validation plan, coverage and resource reconciliation (TV-0; TV-D1 to TV-D8).

The plan is a PROPOSAL. It is built from the frozen fixture and the approved tables below, enumerates every execution
with its dependencies, comparisons, repetitions and cost bounds, and never shortens itself to fit a budget:
:func:`reconcile` reports what exceeds a ceiling. Four kinds of evidence stay apart: natural technical generation,
controlled token feeds, independent references, and storage work on technical payloads. Offline synthetic tests are named
by the coverage report and are never planned cases.

Quantities nobody has measured (GPU time, money, metadata size, real prompt lengths) are ``None`` and block admission.
Reference work is priced by the checkpoint policy that also selects the checkpoints (:meth:`CheckpointPolicy.bound`).
A controlled prefix is a technical construction: its length never says anything about an admissible natural prompt.

Two reference methods can be planned: the isolated prefixes (default) and the unqualified hybrid candidate. Each gives
its own plan identity, and nothing switches from one to the other by itself.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Literal, Mapping, NamedTuple, Optional, Sequence

from pydantic import Field, model_validator

from ...activations.store.sink import CaptureStorageConfig
from ...contracts.base import ContractModel
from ...contracts.common import NonNegStrictInt, PosStrictInt, Sha256Hex
from ...contracts.execution_plan import LIMIT_DIMENSIONS
from ...errors import SchemaError
from ...storage.ids import content_digest
from ..preflight import Component, Estimate, ModelDims, Workload, memory_preflight
from .fixture import FixtureManifest, FixturePrompt
from .numerics import LIMITS, Limits
from .reference import (CHECKPOINTS, HYBRID, HybridReferencePolicy, ReferenceWork, SequenceFacts, compaction_events,
                        reference_work, select_checkpoints)

# architecture of the pinned subject (configs/models); BF16 is the primary candidate, to be verified on the checkpoint
DIMS = ModelDims(layers=32, hidden_size=4096, dtype="bfloat16", parameters=8_030_261_248, kv_heads=8, head_dim=128,
                 vocab_size=128_256)
ROW_BYTES = 8192                                       # one layer, one position
POSITION_BYTES = DIMS.activation_bytes_per_token       # 262,144: all 32 layers of one position
DECODE_STEPS = 128                                     # controlled decode steps of a batch cell
SHORT_STEPS = 64                                       # ... of a padding, removal or extension case
CONTROLLED_PROMPT = 128                                # prompt length of the removal and extension cases
BLOCK_ROWS = CaptureStorageConfig.provisional_offline().rows_per_block(ROW_BYTES)      # regular storage blocks
NATURAL_PROMPT_LIMIT, GENERATION_LIMIT, CONTEXT_LIMIT = 4096, 32768, 36864               # candidate limits
METADATA_PLANNING_ALLOWANCE = 10 * 2**30               # owner decision G6: capacity planning only, never a bound
CELL_CLAIM = "the tested incremental segment only; no long-decode stability; compared in memory, no durable storage"
CODECS = (None, "zlib:6", "lzma:6", "shuffle-zlib:6")

# context -> (required, target, optional) batch sizes
BATCH_MATRIX: dict[int, tuple[tuple[int, ...], ...]] = {
    512: ((1, 2, 4), (8,), (16, 32)), 2048: ((1, 2, 4), (8,), (16, 32)), 4096: ((1, 2, 4), (8,), (16,)),
    8192: ((1, 2), (4,), (8,)), 16384: ((1,), (2,), (4,)), 32768: ((), (1,), (2,)), 36864: ((), (1,), (2,))}
PADDING_CASES: dict[str, tuple[int, ...]] = {
    "equal": (128, 128), "one_token": (127, 128), "half": (64, 128), "short_medium": (32, 512),
    "short_long": (32, 4096), "four_lengths": (32, 128, 512, 2048), "identical_inputs": (128, 128),
    "reordered": (2048, 512, 128, 32)}
# decode steps per row; a row that ends early is removed while others continue
REMOVAL_CASES: dict[str, tuple[int, ...]] = {
    "first": (16, 64, 64, 64), "middle": (64, 16, 64, 64), "last": (64, 64, 64, 16), "first_and_last": (16, 64, 64, 16),
    "both_middle": (64, 16, 16, 64), "three": (16, 16, 64, 16), "all": (16, 16, 16, 16),
    "repeated_to_one": (8, 16, 24, 32, 40, 48, 56, 64), "immediate_eos": (64, 1, 64, 64),
    "cap_with_survivors": (32, 64, 64, 64), "mixed_extension": (32, 64, 32, 64), "storage_boundary": (32, 64, 64, 64)}
EDGE_CASES = ("single_emission", "immediate_eos", "exact_cap", "unequal_prompts", "identical_prompts",
              "middle_termination", "simultaneous_termination", "one_survivor", "extension", "unicode_latex",
              "repetitions", "near_maximum_context", "block_transition", "shard_transition", "shared_eos_pad",
              "final_pre_norm_layer")
RETRIEVAL = ("sequential_layer", "sparse_boundaries", "all_layer_position", "window", "seeded_shuffled_rows",
             "matched_cross_trace")
RECOVERY = ("during_payload", "before_commit", "after_commit", "during_group_commit", "shard_publication",
            "index_publication", "writer_exception", "queue_saturation", "low_disk", "corrupt_fixture",
            "absent_or_conflicting_record", "low_space_resume", "changed_identity_resume",
            "complete_generation_incomplete_capture")
WRITERS = (("a_sync", "per_block", "sync", None), ("a_async", "per_block", "async", None),
           ("c_sync", "group_commit", "sync", None), ("c_async", "group_commit", "async", None),
           ("a_async_codec", "per_block", "async", "selected"), ("c_async_codec", "group_commit", "async", "selected"))
CEILINGS = {"generated_tokens": 1_000_000, "gpu_seconds": 20 * 3600, "money_minor_units": 15_000,
            "external_calls": 0, "storage_bytes": 500 * 2**30}       # provisional planning ceilings; not permission
OCCUPANCY = {"target_below": 0.80, "restricted_above": 0.90}
PHASES = {"TV-0": "preparation (offline)", "TV-1": "smoke", "TV-2": "parity",
          "TV-3": "numerical calibration and profiling", "TV-R": "owner review of the calibration",
          "TV-4": "independent qualification", "TV-5": "storage and recovery", "TV-6": "integrated review"}
Group = Literal["verification", "natural", "control", "cache_free", "hidden_states", "batch", "solo", "padding",
                "removal", "extension", "edge", "intended_configuration", "profile", "storage", "retrieval", "recovery",
                "checkpoint", "hardware"]
Evidence = Literal["verification", "natural_generation", "controlled_feed", "independent_reference",
                   "storage_technical_payload", "owner_checkpoint"]


class PlannedCase(ContractModel):
    """One planned execution. Counts are upper bounds of ONE run; ``runs`` multiplies them."""

    case_id: str = Field(min_length=1)
    group: Group
    phase: Literal["TV-1", "TV-2", "TV-3", "TV-R", "TV-4", "TV-5"]
    evidence: Evidence
    partition: Literal["calibration", "qualification", "none"]
    requirement: Literal["required", "target", "optional", "scoped_separately"] = "required"
    operation: Optional[str] = None                    # existing readiness gate that must permit it
    depends_on: tuple[str, ...] = ()
    compare_with: tuple[str, ...] = ()
    checkpoints: Optional[str] = None                  # checkpoint rule
    fallback_from: tuple[str, ...] = ()                # controlled traces used when the natural source is too short
    storage_claims: tuple[Literal["block_transition", "shard_transition", "cross_trace", "cross_shard"], ...] = ()
    content_sha256: Optional[Sha256Hex] = None         # question texts of its own partition a controlled feed uses
    settings: dict[str, str | int | list[int]] = {}
    covers: tuple[str, ...] = ()
    warmups: NonNegStrictInt = 0
    repetitions: PosStrictInt = 1
    sequences: NonNegStrictInt = 0                     # generation attempts (sampled or fed)
    sampled_tokens: NonNegStrictInt = 0                # emissions at the caps
    fed_decode_tokens: NonNegStrictInt = 0             # controlled decode steps
    natural_prompt_tokens: NonNegStrictInt = 0         # rendered questions; each within NATURAL_PROMPT_LIMIT
    controlled_prefix_tokens: NonNegStrictInt = 0      # constructed technical context, not a prompt
    reference_sequences: NonNegStrictInt = 0           # distinct sequences the reference recomputes
    reference_tokens: NonNegStrictInt = 0              # bound: tokens processed by cache-free or reference forwards
    reference_forwards: NonNegStrictInt = 0            # bound
    stored_positions: NonNegStrictInt = 0              # positions written with all 32 layers
    codec: Optional[str] = None

    @model_validator(mode="after")
    def _accounting(self) -> "PlannedCase":
        if self.evidence == "controlled_feed" and (self.natural_prompt_tokens or self.content_sha256 is None):
            raise ValueError(f"{self.case_id}: a controlled feed has a technical prefix with identified content, and no "
                             "natural prompt")
        if self.evidence != "controlled_feed" and self.controlled_prefix_tokens:
            raise ValueError(f"{self.case_id}: only a controlled feed has a technical prefix")
        if self.natural_prompt_tokens > NATURAL_PROMPT_LIMIT * self.sequences:
            raise ValueError(f"{self.case_id}: natural prompts exceed {NATURAL_PROMPT_LIMIT} tokens")
        if self.sampled_tokens > GENERATION_LIMIT * self.sequences:
            raise ValueError(f"{self.case_id}: generation exceeds {GENERATION_LIMIT} tokens")
        if self.controlled_prefix_tokens + self.fed_decode_tokens > CONTEXT_LIMIT * self.sequences:
            raise ValueError(f"{self.case_id}: the combined context exceeds {CONTEXT_LIMIT} tokens")
        return self

    @property
    def runs(self) -> int:
        return self.warmups + self.repetitions

    @property
    def counted(self) -> bool:
        return self.requirement in ("required", "target")

    @property
    def encoded_bytes(self) -> int:
        """Largest physical payload of one run for its codec; no saving is assumed."""
        cfg = CaptureStorageConfig.provisional_offline(codec=self.codec)
        return DIMS.layers * cfg.encoded_rows_bound(self.stored_positions, ROW_BYTES)


class TechnicalPlan(ContractModel):
    schema_name: Literal["technical_validation_plan"] = "technical_validation_plan"
    schema_version: Literal[2] = 2
    label: Literal["OFFLINE / SYNTHETIC PLAN - NOT AUTHORIZED"] = "OFFLINE / SYNTHETIC PLAN - NOT AUTHORIZED"
    fixture_sha256: Sha256Hex
    limits_sha256: Sha256Hex
    checkpoint_policy_sha256: Sha256Hex = CHECKPOINTS.sha256           # of the policy that selects and prices references
    reference_policy: Optional[HybridReferencePolicy] = None           # None: isolated prefixes everywhere
    cases: list[PlannedCase]
    plan_sha256: Sha256Hex

    @model_validator(mode="after")
    def _check(self) -> "TechnicalPlan":
        seen: set[str] = set()
        for c in self.cases:
            missing = [d for d in (*c.depends_on, *c.compare_with, *c.fallback_from) if d not in seen]
            if missing:
                raise ValueError(f"{c.case_id}: {missing} must be planned before it")
            if c.case_id in seen:
                raise ValueError(f"{c.case_id} is planned twice")
            seen.add(c.case_id)
        if self.reference_policy is not None and self.checkpoint_policy_sha256 != self.reference_policy.sha256:
            raise ValueError("the reference policy does not match its digest")
        if self.reference_policy is None and any("reference_method" in c.settings for c in self.cases):
            raise ValueError("cases of the hybrid candidate without its policy")
        if self.plan_sha256 != _digest(self.fixture_sha256, self.limits_sha256, self.cases,
                                       self.checkpoint_policy_sha256):
            raise ValueError("plan content does not match its digest")
        return self

    def group(self, name: str) -> list[PlannedCase]:
        return [c for c in self.cases if c.group == name]


def _digest(fixture: str, limits: str, cases, policy: str = CHECKPOINTS.sha256) -> str:
    return content_digest({"fixture": fixture, "limits": limits, "checkpoint_policy": policy, "cases": [c.model_dump(mode="json") for c in cases]})


# -- building ------------------------------------------------------------------------------------------------------------------


def prompt_token_bound(p: FixturePrompt, m: FixtureManifest, user_template: str) -> int:
    """An upper bound, not a length: a byte-level BPE token covers at least one byte, plus the five template tokens
    (BOS, user, assistant, think, newline). Longer inputs than the approved maximum are refused, not truncated."""
    return min(m.max_prompt_tokens, len(user_template.replace("{question}", p.raw_text).encode("utf-8")) + 5)


def removal_events() -> dict[int, dict[str, list[int]]]:
    """Row -> every removal event that row survives, over all planned removal cases (the rows share their content)."""
    out: dict[int, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    for steps in REMOVAL_CASES.values():
        facts = [SequenceFacts(str(i), (0,), (0,) * n, n) for i, n in enumerate(steps)]
        for row, events in compaction_events(facts).items():
            for name, index in events.items():
                out[int(row)][name] |= set(index)
    return {row: {k: sorted(v) for k, v in e.items()} for row, e in out.items()}


def build_plan(m: FixtureManifest, limits: Limits = LIMITS, *, user_template: Optional[str] = None,
               reference_policy: Optional[HybridReferencePolicy] = None) -> TechnicalPlan:
    if user_template is None:
        from ...generation.prompts import load_generation_config

        user_template = load_generation_config()[0].prompt_templates[m.prompt_template].user_template
    limits = Limits.model_validate(limits.model_dump())                    # a copied policy is checked again
    cases: list[PlannedCase] = []
    content = {part: content_digest({"partition": part, "texts": [p.raw_sha256 for p in m.partition(part)]})
               for part in ("calibration", "qualification")}

    def add(case_id: str, group: str, phase: str, evidence: str, partition: str = "none", **kw) -> str:
        if evidence == "controlled_feed":
            kw["content_sha256"] = content[partition]
        cases.append(PlannedCase(case_id=case_id, group=group, phase=phase, evidence=evidence, partition=partition, **kw))
        return case_id

    gen, cap_op, cfg_op, sto_op = ("bounded_pretrained_generation_validation", "bounded_pretrained_validation",
                                   "execution_configuration_validation", "target_storage_validation")
    bound = {p.id: prompt_token_bound(p, m, user_template) for p in m.prompts}
    smoke = [p for p in m.partition("calibration") if p.cap == min(x.cap for x in m.prompts)]
    phase_of = lambda p: "TV-4" if p.partition == "qualification" else "TV-1" if p in smoke else "TV-3"  # noqa: E731
    op_of = {"calibration": cap_op, "qualification": cfg_op}

    env = add("verify-environment", "verification", "TV-1", "verification", operation=gen,
              covers=("environment",))
    tok = add("verify-model-and-tokenizer", "verification", "TV-1", "verification", operation=gen, depends_on=(env,),
              covers=("model_files", "tokenizer", "prompt_lengths"))
    smoke_done, review = "smoke-complete", "owner-review-after-calibration"

    def natural(p: FixturePrompt) -> None:
        kw = dict(operation=op_of[p.partition], partition=p.partition)
        after = (review,) if p.partition == "qualification" else (tok,) if p in smoke else (smoke_done,)
        extra = {"tokenizer_formatting": ("edge:unicode_latex", "edge:repetitions")}.get(p.category, ())
        nid = add(f"natural-{p.id}", "natural", phase_of(p), "natural_generation", depends_on=after, sequences=1,
                  settings={"cap": p.cap, "batch": 1, "seed": str(m.seed(p.id)), "capture": "dense_all_layers"},
                  checkpoints=CHECKPOINTS.version, sampled_tokens=p.cap, natural_prompt_tokens=bound[p.id],
                  stored_positions=p.cap - 1,
                  covers=("natural_suite", *extra), **kw)
        # the standard boundary is not configured yet: both of its sides are charged at an unknown place
        if reference_policy is not None and reference_policy.applies(p.cap, natural=True):
            isolated, complete = reference_policy.bound(bound[p.id], p.cap, unplaced=2)
            common = dict(checkpoints=reference_policy.version, reference_sequences=1, **kw)
            cid = add(f"cache-free-{p.id}", "cache_free", phase_of(p), "independent_reference", depends_on=(nid,),
                      compare_with=(nid,), reference_forwards=isolated.forwards, reference_tokens=isolated.tokens,
                      settings={"reference_method": "isolated_prefix", "storage_boundaries": "at most three sentinels"},
                      covers=("cache_free_prefix",), **common)
            add(f"complete-causal-{p.id}", "cache_free", phase_of(p), "independent_reference", depends_on=(nid,),
                compare_with=(nid, cid), reference_forwards=complete.forwards, reference_tokens=complete.tokens,
                settings={"reference_method": "complete_causal"}, covers=("complete_causal_reference",), **common)
            return
        work = CHECKPOINTS.bound(bound[p.id], p.cap, CHECKPOINTS.planned_events(p.cap, block_rows=BLOCK_ROWS), unplaced=2)
        add(f"cache-free-{p.id}", "cache_free", phase_of(p), "independent_reference", depends_on=(nid,),
            compare_with=(nid,), checkpoints=CHECKPOINTS.version, reference_forwards=work.forwards,
            reference_tokens=work.tokens, reference_sequences=1, covers=("cache_free_prefix",), **kw)

    def hidden(p: FixturePrompt, size: str) -> None:
        add(f"hidden-states-{p.id}", "hidden_states", phase_of(p), "independent_reference", partition=p.partition,
            operation=op_of[p.partition], depends_on=(f"natural-{p.id}",), compare_with=(f"natural-{p.id}",),
            reference_forwards=1, reference_tokens=bound[p.id] + p.cap - 1, reference_sequences=1, settings={"size": size},
            covers=("edge:final_pre_norm_layer", f"hidden_states_{size}"))

    def pick(cap: int, n: int) -> list[FixturePrompt]:       # calibration prompts first, then fixture order
        own = [p for p in m.prompts if p.cap == cap and p.length == "short"]
        return sorted(own, key=lambda p: p.partition)[:n]

    crosscheck = [(p, s) for cap, s, n in ((32, "smoke", 4), (128, "short", 4), (512, "medium", 2)) for p in pick(cap, n)]

    # TV-1 smoke, on calibration prompts only (qualification prompts stay untouched)
    for p in smoke:
        natural(p)
    for p in smoke:
        base = dict(partition="calibration", depends_on=(f"natural-{p.id}",), sequences=1, sampled_tokens=p.cap,
                    natural_prompt_tokens=bound[p.id])
        same = (f"natural-{p.id}",)
        add(f"no-capture-{p.id}", "control", "TV-1", "natural_generation", operation=gen, compare_with=same,
            settings={"capture": "off"}, covers=("non_interference",), **base)
        add(f"hf-generate-{p.id}", "control", "TV-1", "independent_reference", operation=gen, compare_with=same,
            settings={"path": "model.generate"}, covers=("hf_generate_reference",), **base)
        add(f"greedy-{p.id}", "control", "TV-1", "natural_generation", operation=gen,
            settings={"sampling": "greedy"}, covers=("greedy_control",), **base)
    for p in smoke[:2]:
        add(f"eager-{p.id}", "control", "TV-1", "natural_generation", "calibration", operation=gen, sequences=1,
            depends_on=(f"natural-{p.id}",), compare_with=(f"natural-{p.id}",), sampled_tokens=p.cap,
            requirement="target", natural_prompt_tokens=bound[p.id], settings={"attention": "eager"}, covers=("eager_diagnostic",))
    for p in smoke:                                          # selected prefill states: a technical check, not routine
        add(f"prefill-{p.id}", "control", "TV-1", "natural_generation", "calibration", operation=cap_op, sequences=1,
            depends_on=(f"natural-{p.id}",), sampled_tokens=1, natural_prompt_tokens=bound[p.id],
            stored_positions=bound[p.id], settings={"capture": "prompt_positions"},
            covers=("prefill_states", "edge:single_emission"))
    for p, size in crosscheck:
        if p in smoke:
            hidden(p, size)

    add(smoke_done, "checkpoint", "TV-1", "verification", covers=("smoke_complete",),
        depends_on=tuple(c.case_id for c in cases if c.requirement == "required"))

    # controlled feeds: token ids come from the rendered questions of the same partition once those are verified; how a
    # long prefix is composed from them is frozen before execution
    def controlled(part: str, first: str) -> None:
        cal = part == "calibration"
        ph2, ph3 = ("TV-2", "TV-3") if cal else ("TV-4", "TV-4")
        t = "cal" if cal else "qual"
        common = dict(partition=part, operation=op_of[part], depends_on=(first,))

        def free(cid: str, ref: str, phase: str, rows: Sequence[tuple[int, Mapping]], steps: int, **kw) -> None:
            """Every distinct sequence is recomputed; a repeated run reuses its reference (the same token ids)."""
            work = sum((CHECKPOINTS.bound(length, steps + 1, events) for length, events in rows), ReferenceWork(0, 0))
            add(cid, "cache_free", phase, "independent_reference", checkpoints=CHECKPOINTS.version,
                reference_forwards=work.forwards, reference_tokens=work.tokens, reference_sequences=len(rows),
                covers=("cache_free_prefix",), compare_with=(ref,), **{**common, "depends_on": (ref,), **kw})

        blocks = CHECKPOINTS.planned_events(SHORT_STEPS + 1, block_rows=BLOCK_ROWS)
        # padding and batch composition
        lengths = sorted({n for v in PADDING_CASES.values() for n in v})
        for n in lengths:
            twins = 2 if n == 128 else 1                     # two different 128-token sequences
            sid = add(f"solo-pad-{t}-{n}", "solo", ph2, "controlled_feed", sequences=twins, covers=("solo_reference",),
                      fed_decode_tokens=twins * SHORT_STEPS, controlled_prefix_tokens=twins * n, stored_positions=twins * SHORT_STEPS,
                      settings={"batch": 1, "prefix_length": n}, **common)
            free(f"cache-free-pad-{t}-{n}", sid, ph2, [(n, blocks)] * twins, SHORT_STEPS)
        for name, row in PADDING_CASES.items():
            refs = tuple(f"{kind}-pad-{t}-{n}" for n in dict.fromkeys(row) for kind in ("solo", "cache-free"))
            twin = {"identical_inputs": ("edge:identical_prompts",), "equal": ()}.get(name, ("edge:unequal_prompts",))
            if name == "reordered":
                refs += (f"padding-{t}-four_lengths",)
            add(f"padding-{t}-{name}", "padding", ph2, "controlled_feed", sequences=len(row), compare_with=refs,
                fed_decode_tokens=len(row) * SHORT_STEPS, controlled_prefix_tokens=sum(row), checkpoints=CHECKPOINTS.version,
                stored_positions=len(row) * SHORT_STEPS, settings={"batch": len(row), "prefix_lengths": list(row)},
                covers=(f"padding:{name}", "edge:shared_eos_pad", *twin), **common)
        # row removal
        solo = add(f"solo-removal-{t}", "solo", ph2, "controlled_feed", sequences=8, covers=("solo_reference",),
                   fed_decode_tokens=8 * SHORT_STEPS, controlled_prefix_tokens=8 * CONTROLLED_PROMPT,
                   stored_positions=8 * SHORT_STEPS, settings={"batch": 1, "prefix_length": CONTROLLED_PROMPT}, **common)
        events = removal_events()
        free(f"cache-free-removal-{t}", solo, ph2,
             [(CONTROLLED_PROMPT, {**blocks, **events.get(row, {})}) for row in range(8)], SHORT_STEPS)
        edges = {"immediate_eos": ("immediate_eos",), "middle": ("middle_termination",),
                 "first_and_last": ("simultaneous_termination",), "three": ("one_survivor",),
                 "cap_with_survivors": ("exact_cap",), "storage_boundary": ("block_transition",),
                 "mixed_extension": ("extension",)}
        for name, steps in REMOVAL_CASES.items():
            add(f"removal-{t}-{name}", "removal", ph2, "controlled_feed", sequences=len(steps),
                compare_with=(solo, f"cache-free-removal-{t}"),
                fed_decode_tokens=sum(steps), controlled_prefix_tokens=len(steps) * CONTROLLED_PROMPT, checkpoints=CHECKPOINTS.version,
                stored_positions=sum(s - 1 for s in steps), settings={"batch": len(steps), "row_steps": list(steps)},
                covers=(f"removal:{name}", *(f"edge:{e}" for e in edges.get(name, ()))), **common)
        whole = add(f"extension-{t}-uninterrupted", "extension", ph2, "controlled_feed", sequences=1,
                    fed_decode_tokens=SHORT_STEPS, controlled_prefix_tokens=CONTROLLED_PROMPT, stored_positions=SHORT_STEPS - 1,
                    settings={"standard_boundary": SHORT_STEPS}, covers=("extension_reference",), **common)
        free(f"cache-free-extension-{t}", whole, ph2, [(CONTROLLED_PROMPT, CHECKPOINTS.planned_events(
            SHORT_STEPS + 1, block_rows=BLOCK_ROWS, standard_boundary=SHORT_STEPS // 2))], SHORT_STEPS)
        add(f"extension-{t}-live", "extension", ph2, "controlled_feed", sequences=1,
            compare_with=(whole, f"cache-free-extension-{t}"),
            fed_decode_tokens=SHORT_STEPS, controlled_prefix_tokens=CONTROLLED_PROMPT, stored_positions=SHORT_STEPS - 1,
            settings={"standard_boundary": SHORT_STEPS // 2}, covers=("edge:extension",), **common)
        # batch x context cells; the B=1 cell is the solo reference of row 0
        steps = CHECKPOINTS.planned_events(DECODE_STEPS + 1, block_rows=BLOCK_ROWS)
        for context, tiers in BATCH_MATRIX.items():
            near = ("edge:near_maximum_context",) if context == m.max_total_context else ()
            rows_before = 1
            for tier, sizes in zip(("required", "target", "optional"), tiers):
                for b in sizes:
                    kw = dict(requirement=tier, sequences=b, controlled_prefix_tokens=b * (context - DECODE_STEPS),
                              fed_decode_tokens=b * DECODE_STEPS)
                    refs = ()
                    if b > 1:
                        refs = (f"batch-{t}-{context}-b1",)
                        if b > rows_before:
                            n = b - rows_before
                            sid = f"solo-batch-{t}-{context}-rows{rows_before + 1}to{b}"
                            add(sid, "solo", ph3, "controlled_feed", covers=("solo_reference",), **common,
                                stored_positions=n * DECODE_STEPS, settings={"batch": 1, "context": context},
                                **{**kw, "sequences": n, "controlled_prefix_tokens": n * (context - DECODE_STEPS),
                                   "fed_decode_tokens": n * DECODE_STEPS})
                            free(f"cache-free-batch-{t}-{context}-rows{rows_before + 1}to{b}", sid, ph3,
                                 [(context - DECODE_STEPS, steps)] * n, DECODE_STEPS, requirement=tier)
                            rows_before = b
                        refs += tuple(c.case_id for c in cases
                                      if c.case_id.startswith((f"solo-batch-{t}-{context}-",
                                                                 f"cache-free-batch-{t}-{context}")))
                    core = cal and tier == "required"
                    reps = dict(warmups=1, repetitions=3) if core else {}
                    if core:                                 # matched A/B: inference alone, then synchronous capture
                        a = add(f"batch-{t}-{context}-b{b}-inference", "batch", ph3, "controlled_feed", **common, **kw,
                                settings={"batch": b, "context": context, "profile": "inference_only"},
                                covers=("profile:inference",), **reps)
                        refs += (a,)
                    cid = add(f"batch-{t}-{context}-b{b}", "batch", ph3, "controlled_feed", compare_with=refs,
                              checkpoints=CHECKPOINTS.version, **common, **kw, **reps,
                              settings={"batch": b, "context": context, "profile": "synchronous_capture", "claim": CELL_CLAIM},
                              covers=(f"batch:{context}x{b}", "profile:capture", *near))
                    if b == 1:
                        free(f"cache-free-batch-{t}-{context}", cid, ph3, [(context - DECODE_STEPS, steps)], DECODE_STEPS,
                             requirement=tier)
        # the intended scientific configuration, separately from dense validator capture
        own = [p for p in m.partition(part) if p.cap <= 2048]                          # type: ignore[arg-type]
        add(f"intended-{t}", "intended_configuration", ph3, "natural_generation", sequences=len(own),
            sampled_tokens=sum(p.cap for p in own), natural_prompt_tokens=sum(bound[p.id] for p in own),
            stored_positions=sum(p.cap - 1 for p in own), compare_with=tuple(f"natural-{p.id}" for p in own),
            settings={"batch": 4, "storage": "group_commit", "validator_hooks": "off"}, covers=("intended_configuration",),
            **common)

    for p in (p for p in m.partition("calibration") if p not in smoke):
        natural(p)
    for p, size in crosscheck:
        if p.partition == "calibration" and p not in smoke:
            hidden(p, size)
    controlled("calibration", smoke_done)
    for context, b in ((512, 4), (4096, 4), (16384, 1)):
        for profile in ("durable_storage", "full_validation"):
            add(f"profile-{profile}-{context}-b{b}", "profile", "TV-3", "controlled_feed", "calibration",
                operation=cap_op, depends_on=(f"batch-cal-{context}-b{b}",), sequences=b, warmups=1, repetitions=3,
                compare_with=(f"batch-cal-{context}-b{b}",), fed_decode_tokens=b * DECODE_STEPS,
                controlled_prefix_tokens=b * (context - DECODE_STEPS), stored_positions=b * DECODE_STEPS,
                settings={"batch": b, "context": context, "profile": profile}, covers=(f"profile:{profile}",))
    add(review, "checkpoint", "TV-R", "owner_checkpoint",
        depends_on=tuple(c.case_id for c in cases if c.partition == "calibration" and c.counted),
        covers=("owner_review_after_calibration",))
    for p in m.partition("qualification"):
        natural(p)
    for p, size in crosscheck:
        if p.partition == "qualification":
            hidden(p, size)
    controlled("qualification", review)

    # TV-5 storage: stored bytes of one natural technical trace are reused; nothing is generated again
    source = next(p for p in m.partition("calibration") if p.cap == max(x.cap for x in m.partition("calibration")))
    n, src = source.cap - 1, f"natural-{source.id}"
    # an assigned cap is not an achieved length: a source too short for a claim is replaced by controlled traces whose
    # 64 positions cross a block and a shard boundary by construction (:func:`storage_source`); nothing is regenerated
    kw = dict(operation=sto_op, depends_on=(src,), fallback_from=("solo-pad-cal-128",))
    moves = ("block_transition", "shard_transition")
    for codec in CODECS:
        add(f"codec-{(codec or 'none').replace(':', '-')}", "storage", "TV-5", "storage_technical_payload", codec=codec,
            compare_with=(src,), stored_positions=n, covers=(f"codec:{codec or 'none'}",), warmups=1, repetitions=3, **kw)
    for name, mode, writer, codec in WRITERS:                # worst case of any selectable codec until one is selected
        add(f"writer-{name}", "storage", "TV-5", "storage_technical_payload", stored_positions=n,
            codec="zlib:6" if codec else None, compare_with=(src,), covers=(f"writer:{name}", "edge:shard_transition"),
            storage_claims=moves,
            settings={"sync_mode": mode, "writer": writer, "codec": codec or "none"}, warmups=1, repetitions=3, **kw)
    for name, settings in (("block-64k", {"block_bytes": 65536}), ("block-1m", {"block_bytes": 1048576}),
                           ("mode-b-diagnostic", {"sync_mode": "group_payload"})):
        add(f"writer-{name}", "storage", "TV-5", "storage_technical_payload", stored_positions=n, settings=settings,
            requirement="optional", compare_with=(src,), covers=(f"writer:{name}",), **kw)
    for name in ("fresh_process_reopen", "filesystem_capabilities"):
        add(f"storage-{name}", "storage", "TV-5", "storage_technical_payload", covers=(f"storage:{name}",), **kw)
    for name in ("repack", "independent_copy"):
        add(f"storage-{name}", "storage", "TV-5", "storage_technical_payload", stored_positions=n,
            covers=(f"storage:{name}",), compare_with=(src,), **kw)
    longest = sorted(m.partition("calibration"), key=lambda p: -p.cap)
    for name in RETRIEVAL:
        two = name == "matched_cross_trace"            # two traces, matched by layer and generated index
        other = f"natural-{longest[1].id}"
        add(f"read-{name}", "retrieval", "TV-5", "storage_technical_payload", covers=(f"retrieval:{name}",),
            warmups=1, repetitions=3, storage_claims=("cross_trace", "cross_shard") if two else moves,
            **({**kw, "depends_on": (src, other), "fallback_from": ("solo-pad-cal-128", "solo-pad-cal-512")}
               if two else kw))
    for name in RECOVERY:
        add(f"recovery-{name}", "recovery", "TV-5", "storage_technical_payload", covers=(f"recovery:{name}",),
            stored_positions=SHORT_STEPS, **kw)
    add("hardware-b300-comparison", "hardware", "TV-3", "controlled_feed", "calibration",
        requirement="scoped_separately", covers=("optional_hardware",),
        settings={"note": "own plan, budget and authorization; at most three planned hours"})
    f, lim = m.manifest_sha256, limits.sha256
    policy = CHECKPOINTS.sha256 if reference_policy is None else reference_policy.sha256
    return TechnicalPlan(fixture_sha256=f, limits_sha256=lim, cases=cases, checkpoint_policy_sha256=policy,
                         reference_policy=reference_policy, plan_sha256=_digest(f, lim, cases, policy))


def check_plan(plan: TechnicalPlan, m: FixtureManifest, limits: Limits = LIMITS) -> None:
    """Refuse a plan that is not exactly the plan of this fixture and these criteria (undercounted, shortened, stale).
    The reference method is one of the two approved ones, exactly as written."""
    if plan.reference_policy not in (None, HYBRID):
        raise SchemaError("the plan uses a reference policy that nobody approved")
    want = build_plan(m, limits, reference_policy=plan.reference_policy)
    if plan.fixture_sha256 != want.fixture_sha256:
        raise SchemaError("the plan was built for another fixture")
    if plan.limits_sha256 != want.limits_sha256:
        raise SchemaError("the plan was built for other numerical criteria")
    a, b = ({c.case_id: c for c in x.cases} for x in (plan, want))
    diff = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    if diff or plan.plan_sha256 != want.plan_sha256:
        raise SchemaError(f"the plan departs from the approved design in {len(diff)} case(s): {diff[:5]}")


# -- coverage ----------------------------------------------------------------------------------------------------------------------


def required_coverage() -> dict[str, list[str]]:
    """Everything the approved tables name -> the labels a planned case must carry."""
    cells = [(c, b, t) for c, tiers in BATCH_MATRIX.items() for t, sizes in zip(("required", "target", "optional"), tiers)
             for b in sizes]
    return {
        "edge cases": [f"edge:{e}" for e in EDGE_CASES], "padding cases": [f"padding:{p}" for p in PADDING_CASES],
        "removal cases": [f"removal:{r}" for r in REMOVAL_CASES],
        "batch cells (required)": [f"batch:{c}x{b}" for c, b, t in cells if t == "required"],
        "batch cells (target)": [f"batch:{c}x{b}" for c, b, t in cells if t == "target"],
        "batch cells (optional)": [f"batch:{c}x{b}" for c, b, t in cells if t == "optional"],
        "retrieval workloads": [f"retrieval:{r}" for r in RETRIEVAL],
        "recovery scenarios": [f"recovery:{r}" for r in RECOVERY],
        "codecs": [f"codec:{c or 'none'}" for c in CODECS], "writers": [f"writer:{w[0]}" for w in WRITERS],
        "controls": ["non_interference", "hf_generate_reference", "greedy_control", "eager_diagnostic", "prefill_states",
                     "cache_free_prefix", "solo_reference", "hidden_states_smoke", "hidden_states_short",
                     "hidden_states_medium", "intended_configuration", "owner_review_after_calibration"],
        "profiles": [f"profile:{p}" for p in ("inference", "capture", "durable_storage", "full_validation")]}


# Offline tests that already exercise an item on fixtures. They never count as real coverage.
OFFLINE_EVIDENCE = {
    "edge:single_emission": "tests/unit/test_tv_reference.py::test_oracle_boundaries",
    "edge:immediate_eos": "tests/unit/test_m4_capture_runtime.py::test_immediate_eos_is_a_legitimately_empty_scope_without_fabricated_dtype",
    "edge:exact_cap": "tests/unit/test_m4_capture_runtime.py::test_generation_cap_leaves_the_last_emitted_token_unprocessed",
    "edge:unequal_prompts": "tests/unit/test_tv_offline_run.py::test_the_mini_run_verifies_every_coordinate",
    "edge:identical_prompts": "tests/unit/test_tv_reference.py::test_identical_prompts_keep_their_own_identity",
    "edge:middle_termination": "tests/unit/test_tv_offline_run.py::test_the_mini_run_verifies_every_coordinate",
    "edge:extension": "tests/unit/test_m3_generation.py::test_extension_continues_the_same_execution",
    "edge:unicode_latex": "tests/unit/test_tokenizer_loading.py::test_production_loader_preserves_the_serialized_pipeline",
    "edge:block_transition": "tests/unit/test_tv_offline_run.py::test_the_mini_run_verifies_every_coordinate",
    "edge:shard_transition": "tests/unit/test_m5_storage_format.py::test_sparse_blocks_shard_rotation_and_multi_trace_shards",
    "edge:final_pre_norm_layer": "tests/unit/test_tv_reference.py::test_hidden_states_never_replace_the_raw_last_block",
    "removal:middle": "tests/unit/test_tv_offline_run.py::test_the_mini_run_verifies_every_coordinate",
    "recovery:during_payload": "tests/unit/test_m5_publication_recovery.py::test_process_crash_recovers_only_verified_originals",
    "recovery:before_commit": "tests/unit/test_m5_publication_recovery.py::test_process_crash_recovers_only_verified_originals",
    "recovery:after_commit": "tests/unit/test_m5p2_commitment_integrity.py::test_exception_after_commitment_keeps_every_committed_block",
    "recovery:during_group_commit": "tests/unit/test_m5p2_commitment_integrity.py::test_process_kill_with_group_commit_recovers_only_verified_originals",
    "recovery:shard_publication": "tests/unit/test_m5_publication_recovery.py::test_process_crash_recovers_only_verified_originals",
    "recovery:index_publication": "tests/unit/test_m5_publication_recovery.py::test_process_crash_recovers_only_verified_originals",
    "recovery:writer_exception": "tests/unit/test_m5_transfer_writer.py::test_unexpected_exception_is_unclassified_and_fails_closed",
    "recovery:queue_saturation": "tests/unit/test_m5_transfer_writer.py::test_async_queue_is_bounded_and_cancel_records_every_job",
    "recovery:low_disk": "tests/end_to_end/test_m81_storage_rounds.py",
    "recovery:corrupt_fixture": "tests/unit/test_m5_integrity_readers.py::test_corrupted_block_is_detected_per_block_and_never_returned",
    "recovery:absent_or_conflicting_record": "tests/unit/test_m5_publication_recovery.py::test_conflicting_committed_originals_are_never_overwritten",
    "recovery:low_space_resume": "tests/end_to_end/test_m82_storage_recovery.py",
    "recovery:changed_identity_resume": "tests/end_to_end/test_m5_storage_collection.py::test_changed_storage_configuration_refuses_silent_resume",
    "recovery:complete_generation_incomplete_capture": "tests/end_to_end/test_m4_capture_collection.py::test_isolated_capture_failure_generation_is_accepted_and_never_regenerated",
}


class CoverageItem(ContractModel):
    area: str
    item: str
    planned_cases: list[str]
    evidence_types: list[str]
    offline_evidence: Optional[str] = None             # an existing test on fixtures; not real coverage
    real_result: Literal["not_run"] = "not_run"
    status: Literal["planned", "missing"]


def coverage(plan: TechnicalPlan) -> list[CoverageItem]:
    by: dict[str, list[PlannedCase]] = defaultdict(list)
    for c in plan.cases:
        for label in c.covers:
            by[label].append(c)
    return [CoverageItem(area=area, item=label, planned_cases=[c.case_id for c in by[label]],
                         evidence_types=sorted({c.evidence for c in by[label]}),
                         offline_evidence=OFFLINE_EVIDENCE.get(label), status="planned" if by[label] else "missing")
            for area, labels in {**required_coverage(), **({} if plan.reference_policy is None else {
                "hybrid reference candidate": ["complete_causal_reference"]})}.items() for label in labels]


# -- resources ---------------------------------------------------------------------------------------------------------------------


class StorageTrace(NamedTuple):
    """What was OBSERVED of one stored trace: identities, processed positions, and per layer the shard of each block."""

    capture_id: str
    sequence_id: str
    positions: int
    layer_shards: tuple[tuple[str, ...], ...]


def storage_claim_problems(claims: Sequence[str], traces: Sequence[StorageTrace]) -> list[str]:
    """Why the observed traces do not support a storage claim. A planned length or an assigned cap supports none."""
    out, real = [], [t for t in traces if t.positions > 0 and t.layer_shards]
    if len({t.capture_id for t in traces}) != len(traces):
        out.append("the same capture is listed twice")
    if "block_transition" in claims and not any(min(map(len, t.layer_shards)) > 1 for t in real):
        out.append("block_transition: no trace has two blocks in every layer")
    if "shard_transition" in claims and not any(len(set(s)) > 1 for t in real for s in t.layer_shards):
        out.append("shard_transition: no layer continues in a second shard")
    if "cross_trace" in claims and min(len({t.capture_id for t in real}), len({t.sequence_id for t in real})) < 2:
        out.append("cross_trace: fewer than two distinct non-empty traces")
    if "cross_shard" in claims:
        shards = [{s for layer in t.layer_shards for s in layer} for t in real]
        if not any(a - b and b - a for i, a in enumerate(shards) for b in shards[i + 1:]):
            out.append("cross_shard: no two traces lie in different shards")
    return out


def storage_source(case: PlannedCase, traces: Mapping[str, Sequence[StorageTrace]]) -> tuple[str, ...]:
    """The planned source cases that support the claims of ``case``: the natural ones, else the controlled fallback."""
    why: list[str] = []
    for ids in (case.depends_on, case.fallback_from):
        problems = storage_claim_problems(case.storage_claims, [t for i in ids for t in traces.get(i, ())])
        if not problems and all(traces.get(i) for i in ids):
            return ids
        why += problems or [f"no trace of {[i for i in ids if not traces.get(i)]}"]
    raise SchemaError(f"{case.case_id}: neither source supports it: {'; '.join(why)}")


def _sum(cases, value) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for c in cases:
        out[c.group] += c.runs * value(c)
    return {k: v for k, v in out.items() if v}


def reconcile(plan: TechnicalPlan, *, ceilings: Optional[dict[str, Optional[int]]] = None) -> dict[str, Estimate]:
    """Cumulative bounds of all required and target cases in the seven authorization dimensions, against provisional
    planning ceilings. Every warm-up, repetition, control, reference and copy is counted; phases share one budget."""
    ceilings = CEILINGS if ceilings is None else ceilings
    use = [c for c in plan.cases if c.counted]

    def est(dim: str, unit: str, parts: dict[str, Optional[int]], notes: Optional[dict[str, str]] = None) -> Estimate:
        return Estimate(resource=dim, unit=unit, limit=ceilings.get(dim), components=[
            Component(name=k, value=v, unit=unit, basis="unknown" if v is None else "bound", note=(notes or {}).get(k, ""),
                      use="durable" if dim == "storage_bytes" else "other") for k, v in parts.items()])

    questions = len(plan.group("natural"))
    tokens = {f"{k} (sampled)": v for k, v in _sum(use, lambda c: c.sampled_tokens).items()}
    tokens.update({f"{k} (controlled decode)": v for k, v in _sum(use, lambda c: c.fed_decode_tokens).items()})
    storage: dict[str, Optional[int]] = dict(_sum(use, lambda c: c.encoded_bytes))
    storage["metadata, journals, indexes and manifests"] = None
    out = {
        "questions": est("questions", "questions", {"frozen technical prompts": questions}),
        "generation_attempts": est("generation_attempts", "attempts", {**_sum(use, lambda c: c.sequences),
                                                                       "automatic retries": 0},
                                   {"automatic retries": "none is permitted; an interrupted attempt stays charged"}),
        "generated_tokens": est("generated_tokens", "tokens", dict(tokens)),
        "storage_bytes": est("storage_bytes", "bytes", storage, {
            "metadata, journals, indexes and manifests": "needs a declared allowance or a measurement"}),
        "gpu_seconds": est("gpu_seconds", "gpu_seconds", {"all phases": None}, {
            "all phases": "no throughput has been observed"}),
        "external_calls": est("external_calls", "calls", {"inference or judge calls": 0}),
        "money_minor_units": est("money_minor_units", "USD cents", {"GPU, storage, egress and other charges": None}, {
            "GPU, storage, egress and other charges": "no GPU time and no quoted price"})}
    assert tuple(out) == LIMIT_DIMENSIONS
    return out


def _reference_kind(c: PlannedCase) -> str:
    if c.settings.get("reference_method"):
        return f"cache_free natural, hybrid {c.settings['reference_method']}"
    return "cache_free " + ("natural" if c.compare_with[0].startswith("natural-") else "controlled")


def reference_estimates(plan: TechnicalPlan) -> dict[str, Estimate]:
    """Reference work, apart from generation. Not an authorization dimension, but GPU time cannot be bounded without it."""
    use, out = [c for c in plan.cases if c.counted], {}
    for name, unit in (("reference_forwards", "forwards"), ("reference_tokens", "tokens")):
        parts: dict[str, int] = defaultdict(int)
        for c in use:
            if getattr(c, name):
                kind = c.group if c.group != "cache_free" else _reference_kind(c)
                parts[kind] += c.runs * getattr(c, name)
        out[name] = Estimate(resource=name, unit=unit, components=[
            *(Component(name=k, value=v, unit=unit, basis="bound") for k, v in parts.items()),
            Component(name="storage boundaries at unplanned positions", value=None, unit=unit, basis="unknown",
                      note="backpressure may close a block early; finite, see the ceiling (reference_envelope)")])
    return out


def reference_envelope(plan: TechnicalPlan, tiers: Sequence[str] = ("required", "target"), *, phase: Optional[str] = None
                       ) -> dict[str, ReferenceWork]:
    """A finite ceiling of the reference work wherever storage blocks close. A case under the isolated policy is
    charged every processed position of each of its distinct sequences once (:meth:`CheckpointPolicy.every_prefix`);
    the hybrid cases and single forwards already have a bound that does not depend on that. Repeated runs of a
    controlled feed share one reference because their token ids are the same. ``phase`` limits it to one phase."""
    by, out = {c.case_id: c for c in plan.cases}, defaultdict(lambda: ReferenceWork(0, 0))
    for c in plan.cases:
        if c.requirement not in tiers or not c.reference_forwards or phase not in (None, c.phase):
            continue
        kind, work = c.group, ReferenceWork(c.reference_forwards, c.reference_tokens)
        if c.group == "cache_free":
            kind = _reference_kind(c)
            if not c.settings.get("reference_method"):
                source, n = by[c.compare_with[0]], c.reference_sequences
                if source.sequences != n:
                    raise SchemaError(f"{c.case_id}: {n} references for {source.sequences} sequences")
                prefix = source.natural_prompt_tokens + source.controlled_prefix_tokens
                steps = source.fed_decode_tokens or source.sampled_tokens - n          # the last sample is not processed
                if prefix % n or steps % n:
                    raise SchemaError(f"{c.case_id}: its sequences differ in length")
                one = CHECKPOINTS.every_prefix(prefix // n, steps // n)
                work = ReferenceWork(n * one.forwards, n * one.tokens)
        out[kind] += ReferenceWork(c.runs * work.forwards, c.runs * work.tokens)
    return dict(out)


def complete_forward_memory(prompt_tokens: int, cap: int) -> Estimate:
    """Tensors of one complete forward if every position were kept at once, which is how the offline fixture works. The
    second figure is what a run needs that compares and releases one layer, and asks for logits, at a time."""
    n, native = prompt_tokens + cap - 1, 2
    parts = {"decoder outputs, all layers": n * POSITION_BYTES, "final normalized states": n * ROW_BYTES,
             "logits over the whole vocabulary": n * DIMS.vocab_size * native,         # type: ignore[operator]
             "attention workspace, temporaries and allocator": None}
    return Estimate(resource=f"complete forward over {n} positions", unit="bytes", components=[
        Component(name=k, value=v, unit="bytes", basis="unknown" if v is None else "bound") for k, v in parts.items()])


def equivalence_calibration(plan: TechnicalPlan) -> dict[str, object]:
    """A PROPOSAL for the smallest calibration the candidate needs (RP11); it is in no plan and no total. One complete
    forward per calibration sequence that already has isolated references (natural ones, and the batch-1 cell of every
    context), and a second one of equal shape whose later tokens differ. Repetitions for timing are not included."""
    by = {c.case_id: c for c in plan.cases}
    lengths = {}
    for c in plan.group("cache_free"):
        source = by[c.compare_with[0]]
        if c.partition == "calibration" and c.counted and (source.group == "natural" or source.settings.get("batch") == 1
                                                           and source.group == "batch"):
            lengths[source.case_id] = source.natural_prompt_tokens + source.controlled_prefix_tokens + (
                source.fed_decode_tokens or source.sampled_tokens - 1)
    one = ReferenceWork(len(lengths), sum(lengths.values()))
    return {"status": "proposal; not planned, not authorized", "sequences": lengths,
            "matched_complete_forwards": one._asdict(), "suffix_perturbed_forwards": one._asdict(),
            "total": (one + one)._asdict(),
            "limits": "no calibration question has a cap of 8,192 or more; long contexts are covered only by controlled "
                      "prefixes with 128 processed positions", "gpu_seconds": None, "peak_device_bytes": None}


def reference_comparison(m: FixtureManifest) -> dict[str, object]:
    """Both reference methods side by side, each from its own plan. Calculated workload, never a measured speed."""
    out: dict[str, object] = {}
    plans = {"isolated_prefix": build_plan(m), "hybrid_candidate": build_plan(m, reference_policy=HYBRID)}
    for name, plan in plans.items():
        est, env = reference_estimates(plan), reference_envelope(plan)
        parts = {c.name: ReferenceWork(c.value, t.value)._asdict() for c, t in zip(
            est["reference_forwards"].components, est["reference_tokens"].components) if c.value is not None}
        optional = [c for c in plan.cases if c.requirement == "optional"]
        out[name] = {
            "plan_sha256": plan.plan_sha256, "policy_sha256": plan.checkpoint_policy_sha256, "cases": len(plan.cases),
            "regular_boundaries": {"total": {"forwards": est["reference_forwards"].known_total,
                                             "tokens": est["reference_tokens"].known_total}, "parts": parts},
            "any_boundaries": {"total": sum(env.values(), ReferenceWork(0, 0))._asdict(),
                               "parts": {k: v._asdict() for k, v in env.items()}},
            "unknown_in_the_regular_figure": est["reference_tokens"].unknown,
            "optional_extra": ReferenceWork(sum(c.runs * c.reference_forwards for c in optional),
                                            sum(c.runs * c.reference_tokens for c in optional))._asdict()}
    by, rows = {c.case_id: c for c in plans["hybrid_candidate"].cases}, {}
    for p in (p for p in m.prompts if HYBRID.applies(p.cap, natural=True)):               # type: ignore[arg-type]
        prompt, n = by[f"natural-{p.id}"].natural_prompt_tokens, p.cap - 1                 # type: ignore[operator]
        isolated, complete = HYBRID.bound(prompt, p.cap, unplaced=2)                       # type: ignore[arg-type]
        without = CHECKPOINTS.bound(prompt, p.cap, unplaced=2)                             # type: ignore[arg-type]
        regular = range(BLOCK_ROWS, n, BLOCK_ROWS)
        kw = dict(cap=p.cap, seed=m.checkpoint_seed, sequence_id=p.id)
        old = select_checkpoints(n, events=CHECKPOINTS.planned_events(p.cap, block_rows=BLOCK_ROWS), **kw)  # type: ignore[arg-type]
        new = HYBRID.select(n, boundaries={"block_transition": regular}, **kw)             # type: ignore[arg-type]
        memory = complete_forward_memory(prompt, p.cap)                                    # type: ignore[arg-type]
        rows[p.id] = {"assigned_cap": p.cap, "partition": p.partition, "prompt_bound": prompt,
                      "isolated_bound": isolated._asdict(), "of_which_sentinels": {
                          "forwards": isolated.forwards - without.forwards, "tokens": isolated.tokens - without.tokens},
                      "complete_forward": complete._asdict(),
                      "selection_at_full_length_with_regular_blocks": {
                          "isolated_prefix_policy": reference_work(prompt, old["selected"])._asdict(),
                          "hybrid_isolated_part": reference_work(prompt, new["selected"])._asdict(),
                          "sentinel_boundaries": new["sentinels"], "boundaries": len(new["eligible_boundaries"])},
                      "memory_if_everything_is_kept": {"known_bytes": memory.known_total, "unknown": memory.unknown},
                      "memory_one_layer_at_a_time_bytes": (prompt + n) * ROW_BYTES}
    out["eligible_cases"] = rows

    def less(view: str, key: str) -> float:
        a, b = (out[k][view]["total"][key] for k in plans)                                 # type: ignore[index]
        return round(100 * (1 - b / a), 2)

    out["reduction_percent"] = {v: {k: less(v, k) for k in ("forwards", "tokens")}
                                for v in ("regular_boundaries", "any_boundaries")}
    out["future_calibration"] = equivalence_calibration(plans["hybrid_candidate"])
    out["note"] = "calculated token and forward counts; no runtime was measured and no speed is claimed"
    return out


def _device_memory(context: int, batch: int) -> Estimate:
    """Known tensor payload of one cell. Allocator, kernels and attention workspace are unknown until measured, so
    this can show that a cell does NOT fit a device and never that it does."""
    work = Workload(questions=batch, max_prompt_tokens=context - DECODE_STEPS, max_new_tokens=DECODE_STEPS,
                    max_attempts=1, batch_size=batch, capture_prompt=False)
    return memory_preflight(work, DIMS, limit_bytes=None, capture_buffer_bytes=batch * POSITION_BYTES,
                            writer_queue_bytes=0)


def occupancy_zone(peak_bytes: Optional[int], device_bytes: int, *, out_of_memory: bool = False) -> str:
    """TV-D7 H10. Host memory is judged separately and never offsets device memory."""
    if device_bytes <= 0 or (peak_bytes is not None and peak_bytes < 0):
        raise SchemaError("device capacity is positive and a measured peak is not negative")
    if out_of_memory:
        return "fail"
    if peak_bytes is None:
        return "not_measured"
    share = peak_bytes / device_bytes
    if share > OCCUPANCY["restricted_above"]:
        return "restricted"
    return "target" if share < OCCUPANCY["target_below"] else "investigate"


def resource_notes(plan: TechnicalPlan) -> dict[str, object]:
    """Quantities that are not authorization dimensions but must stay visible next to them."""
    use = [c for c in plan.cases if c.counted]
    optional = [c for c in plan.cases if c.requirement == "optional"]
    cfg = CaptureStorageConfig.provisional_offline()
    durable = sum(c.runs * c.encoded_bytes for c in use)
    return {
        "cases": {k: sum(c.requirement == k for c in plan.cases)
                  for k in ("required", "target", "optional", "scoped_separately")},
        "runs_counted": sum(c.runs for c in use), "natural_suite_capped_emissions": sum(
            c.sampled_tokens for c in plan.group("natural")),
        "natural_suite_processed_bound": sum(c.stored_positions for c in plan.group("natural")),
        "natural_suite_activation_bytes": sum(c.stored_positions for c in plan.group("natural")) * POSITION_BYTES,
        "natural_prompt_tokens_bound": sum(c.runs * c.natural_prompt_tokens for c in use),
        "controlled_prefix_tokens": sum(c.runs * c.controlled_prefix_tokens for c in use),
        "sampled_tokens_bound": sum(c.runs * c.sampled_tokens for c in use),
        "controlled_decode_tokens": sum(c.runs * c.fed_decode_tokens for c in use),
        "longest": {"natural_prompt_limit": NATURAL_PROMPT_LIMIT, "generation_limit": GENERATION_LIMIT,
                    "combined_context_limit": CONTEXT_LIMIT, "controlled_prefix": max(BATCH_MATRIX) - DECODE_STEPS,
                    "note": "the controlled prefix permits no natural prompt of that length"},
        "reference_known_bounds": {k: e.known_total for k, e in reference_estimates(plan).items()},
        "optional_extra": {"generated_tokens": sum(c.runs * (c.sampled_tokens + c.fed_decode_tokens) for c in optional),
                           "storage_bytes": sum(c.runs * c.encoded_bytes for c in optional),
                           "reference_forwards": sum(c.runs * c.reference_forwards for c in optional),
                           "reference_tokens": sum(c.runs * c.reference_tokens for c in optional)},
        "storage": {"cumulative_written_bytes": durable, "live_peak_bytes": durable + cfg.temporary_bytes_bound,
                    "temporary_peak_bytes": cfg.temporary_bytes_bound,
                    "metadata_planning_allowance_bytes": METADATA_PLANNING_ALLOWANCE,
                    "verified_metadata_bound_bytes": None,
                    "planned_occupancy_with_allowance_bytes": durable + cfg.temporary_bytes_bound
                    + METADATA_PLANNING_ALLOWANCE,
                    "allowance_note": "capacity planning only; it is no bound and satisfies no admission requirement",
                    "copies": "one copy of every technical trace, plus one independent copy of the storage payload",
                    "references": "reference states are compared in memory and never stored",
                    "note": "nothing is deleted, so live occupancy equals everything written, plus staging"},
        "device_memory_known_bytes": {f"{c}x{b}": _device_memory(c, b).known_total for c, tiers in BATCH_MATRIX.items()
                                      for sizes in tiers for b in sizes[-1:]},
        "unknown": ["metadata_bytes", "gpu_seconds", "money_minor_units", "real_prompt_lengths", "throughput",
                    "host_and_device_memory", "storage_duration", "transfer_overhead"]}


def async_transfer_decision(*, seconds_per_token_inference: Optional[float] = None,
                            seconds_per_token_with_capture: Optional[float] = None,
                            removable_fraction: Optional[float] = None, near_term_tokens: Optional[int] = None,
                            implementation_seconds: Optional[float] = None, testing_seconds: Optional[float] = None,
                            qualification_seconds: Optional[float] = None,
                            maintenance_and_delay_seconds: Optional[float] = None) -> dict[str, object]:
    """TV-D7 H13: is an asynchronous transfer worth INVESTIGATING? Only matched measurements of inference alone and of
    synchronous capture decide; a missing one leaves it undecided. Uncertain production volume is not an input."""
    given = dict(locals())
    for k, v in given.items():
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, int if k == "near_term_tokens" else (int, float)) or \
                not math.isfinite(v) or v < 0 or (k == "removable_fraction" and v > 1):
            raise SchemaError(f"{k}: {v!r} is not a finite, non-negative value of its kind")
    missing = sorted(k for k, v in given.items() if v is None)
    if missing:
        return {"decision": "undecided", "missing": missing}
    saved = max(0.0, seconds_per_token_with_capture - seconds_per_token_inference) * \
        removable_fraction * near_term_tokens                                           # type: ignore[operator]
    net = saved - sum(given[k] for k in ("implementation_seconds", "testing_seconds", "qualification_seconds",
                                         "maintenance_and_delay_seconds"))
    return {"decision": "investigate" if net > 0 else "not_worthwhile", "gross_seconds_saved": saved,
            "net_seconds_saved": net}


def admission_blockers(m: FixtureManifest, plan: TechnicalPlan) -> list[str]:
    """Why nothing of this plan may run. Never empty in TV-I1: the pinned files were not observed."""
    check_plan(plan, m)
    out = [f"{k}: {v}" for k, v in m.unverified.model_dump().items()]
    for dim, e in reconcile(plan).items():
        out += [f"{dim}: unknown {name}" for name in e.unknown]
        if e.fits is False:
            out.append(f"{dim}: the bound {e.known_total} exceeds the planning ceiling {e.limit}")
    # RC1: early block closure has a finite ceiling now; what it assumes is not enforced by anything yet
    out.append("reference work: its ceiling assumes one forward per distinct prefix and reuse only for equal, known "
               "identities; the runner enforces that (TV-I2.2), exercised offline only")
    out.append("reference retries: at most one per unit is approved and enforced (TV-I2.2, offline only); no figure here contains one")
    out += [f"coverage missing: {c.item}" for c in coverage(plan) if c.status == "missing"]
    longest = max(p.cap for p in m.prompts)
    from ...generation.engine import OFFLINE_WORKLOAD_LIMITS

    if longest > OFFLINE_WORKLOAD_LIMITS["max_new_tokens"]:
        out.append(f"the engine's workload limit of {OFFLINE_WORKLOAD_LIMITS['max_new_tokens']} new tokens is below the "
                   f"planned cap {longest}, and it executes offline fixtures only")
    out.append("the multi-metric component of execution_configuration_validation (G1) is integrated offline (TV-I2.3); no real "
               "verdict exists, and its criteria are not approved by an enrolled owner")
    if plan.reference_policy is not None:
        out.append(f"{plan.reference_policy.version} is an {plan.reference_policy.status}: pretrained calibration of its "
                   "equivalence (RP11) and the owner's review have not happened")
        out.append("complete-forward device memory: unknown attention workspace, temporaries and allocator")
    out.append("records with the technical-only purpose identity (G3) were produced by synthetic runs only")
    out.append("no owner authorization, no enrolled owner identity, no approved environment")
    return out
