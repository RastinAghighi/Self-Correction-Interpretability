"""The long-decode calibration supplement (LC1-LC8): a separate, content-addressed PROPOSAL.

One controlled calibration sequence is fed token by token through the longest approved cap. The shorter regimes are
its beginnings: a fed token does not depend on a cap, so the cached execution up to a regime's end is the same one. The
references are not nested: every regime has its own complete forward, because dependence on the length is under test.

It changes neither the frozen fixture nor a plan, holds no token id and no result, and permits no execution. The
hybrid policy still applies to natural cases only; the supplement exercises its selection on a controlled feed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Collection, Iterable, Literal, Mapping, Optional, Sequence

from pydantic import Field, StrictInt, model_validator

from ...config.loader import find_config_dir, parse_config
from ...contracts.base import ContractModel
from ...contracts.common import NonNegStrictInt, PosStrictInt, Sha256Hex
from ...errors import SchemaError
from ...storage.ids import content_digest
from .fixture import FixtureManifest, NumberedLines
from .numerics import LIMITS
from .plan import BLOCK_ROWS, CONTEXT_LIMIT, DIMS, POSITION_BYTES, ROW_BYTES, TechnicalPlan
from .reference import (CHECKPOINTS, HYBRID, HybridReferencePolicy, ReferenceIdentity, ReferenceObligation, ReferenceWork,
                        STORAGE_EVENTS, SequenceFacts, isolated_obligations, merge_obligations, obligation_work)

SUPPLEMENT_NAME = "tv_long_decode_supplement_v1.yaml"
REGIMES = (8192, 16384, 32768)
PAIRS = ("A-B", "A-C", "B-C")


class Unresolved(ContractModel):
    """What only the verified real environment can establish. No other value is accepted offline."""

    token_ids: Literal["unverified"]
    tokenizer_files: Literal["unverified"]
    model_files: Literal["unverified"]
    attention_implementation: Literal["unverified"]
    standard_boundary: Literal["not configured"]
    retry_allowance: Literal["not specified"]


class LongDecodeSupplement(ContractModel):
    schema_version: Literal[1]
    supplement_id: str = Field(min_length=1)
    supplement_version: str = Field(min_length=1)
    status: Literal["proposal for owner review"]
    purpose: Literal["technical_validation_only"]
    scientific_eligibility: Literal["never"]
    partition: Literal["calibration"]
    execution: Literal["controlled feed, never natural generation"]
    fixture_sha256: Sha256Hex
    numerical_policy_sha256: Sha256Hex
    checkpoint_policy_sha256: Sha256Hex
    hybrid_policy_sha256: Sha256Hex
    hybrid_scope: Literal["exercises the selection on a controlled feed; the policy population stays natural"]
    sequence_id: str = Field(min_length=1)
    checkpoint_seed: StrictInt
    material: NumberedLines
    changed_suffix_material: NumberedLines
    construction: Literal["BOS and the ids of the expanded text; first the starting context, then the fed ids"]
    starting_context_tokens: PosStrictInt
    assigned_caps: tuple[PosStrictInt, ...] = Field(min_length=1)
    dtype: str
    batch: Literal[1]
    block_rows: PosStrictInt
    capture: Literal["dense, every layer, synchronous, stored once"]
    comparisons: tuple[Literal["A-B", "A-C", "B-C"], ...]
    suffix_control: Literal["one complete forward of equal length per regime; ids after the middle processed index come from the other text"]
    warmups: NonNegStrictInt
    repetitions: PosStrictInt
    reference_repetitions: PosStrictInt
    unresolved: Unresolved
    outcomes: Literal["absent"]
    supplement_sha256: Sha256Hex

    @model_validator(mode="after")
    def _check(self) -> "LongDecodeSupplement":
        if list(self.assigned_caps) != sorted(set(self.assigned_caps)) or self.assigned_caps[0] < 2:
            raise ValueError("the regimes are distinct, ascending caps of at least 2 tokens")
        if self.comparisons != PAIRS:
            raise ValueError("A-B, A-C and B-C are all compared directly")
        if self.material.expand() == self.changed_suffix_material.expand():
            raise ValueError("the changed suffix needs other text")
        content = supplement_digest(self.model_dump(mode="json"))
        if content != self.supplement_sha256:
            raise ValueError(f"the content does not match its digest (content {content}); a changed "
                             "supplement needs a new version")
        return self

    @staticmethod
    def processed(cap: int) -> int:
        """Of ``cap`` assigned positions the last is never fed, so it has no state."""
        return cap - 1


def supplement_digest(data: Mapping[str, Any]) -> str:
    """Digest of the complete JSON content with both EXPANDED texts, so the construction code is covered too."""
    texts = [NumberedLines.model_validate(data[k]).expand() for k in ("material", "changed_suffix_material")]
    return content_digest({**{k: v for k, v in data.items() if k != "supplement_sha256"}, "expanded": texts})


def check_supplement(s: LongDecodeSupplement, m: FixtureManifest) -> None:
    """The proposal as designed, bound to the accepted fixture and policies."""
    problems = [f"{name}: bound to {got[:12]}, not {want[:12]}" for name, got, want in (
        ("fixture", s.fixture_sha256, m.manifest_sha256), ("numerical policy", s.numerical_policy_sha256, LIMITS.sha256),
        ("checkpoint policy", s.checkpoint_policy_sha256, CHECKPOINTS.sha256),
        ("hybrid policy", s.hybrid_policy_sha256, HYBRID.sha256)) if got != want]
    if s.assigned_caps != REGIMES or (s.block_rows, s.dtype) != (BLOCK_ROWS, DIMS.dtype):
        problems.append("other regimes, block size or precision than designed")
    if s.starting_context_tokens > m.max_prompt_tokens or \
            s.starting_context_tokens + s.assigned_caps[-1] > min(m.max_total_context, CONTEXT_LIMIT):
        problems.append("the longest regime exceeds the candidate context")
    texts = {p.raw_text for p in m.prompts}
    if texts & {s.material.expand(), s.changed_suffix_material.expand()}:
        problems.append("the material repeats a prompt of the frozen fixture")
    if problems:
        raise SchemaError("the supplement departs from its design: " + "; ".join(problems))


def load_supplement(m: FixtureManifest, path: Optional[Path] = None) -> LongDecodeSupplement:
    s = parse_config(Path(path) if path else find_config_dir() / "validation" / SUPPLEMENT_NAME, LongDecodeSupplement)
    check_supplement(s, m)
    return s


# -- construction (needs verified ids; exercised offline with the in-memory test tokenizer) ----------------------------------


def stream_problems(s: LongDecodeSupplement, ids: Sequence[int], *, bos_id: Optional[int],
                    special_ids: Collection[int], cap: Optional[int] = None) -> list[str]:
    """Why a token stream cannot be fed. ``bos_id`` and ``special_ids`` come from the verified tokenizer configuration;
    the first id must BE ``bos_id`` (another special id never stands in for it), and no later id is special, so no end
    of sequence is ever fed or ignored. If a tokenizer really uses one id for BOS and EOS, that id is allowed at the
    start only. ``cap``: judge the beginning that one regime needs; by default the longest one."""
    if cap is not None and cap not in s.assigned_caps:
        raise SchemaError(f"{cap!r} is no regime of this supplement")
    is_id = lambda i: type(i) is int and i >= 0                                              # noqa: E731
    if not is_id(bos_id):
        return ["the BOS id is not established"]
    special = set(special_ids)
    if not all(map(is_id, special)) or bos_id not in special:
        return ["the special ids are not non-negative integers that include BOS"]
    if isinstance(ids, (str, bytes)) or not all(map(is_id, ids)):
        return ["an id is not a non-negative integer"]
    need, out = s.starting_context_tokens + (cap or s.assigned_caps[-1]), []
    if len(ids) < need:
        out.append(f"{len(ids)} ids, {need} are needed; the text is never repeated or padded to fit")
    if not len(ids) or ids[0] != bos_id:
        out.append("the stream does not start with BOS")
    odd = [k for k, i in enumerate(ids[1:need], 1) if i in special]
    if odd:
        out.append(f"special ids inside the material at {odd[:5]}")
    return out


def regime_facts(s: LongDecodeSupplement, ids: Sequence[int], cap: int) -> SequenceFacts:
    """One regime of the fed sequence. The id at the last assigned position is named and never processed."""
    if cap not in s.assigned_caps:
        raise SchemaError(f"{cap} is no regime of this supplement")
    p = s.starting_context_tokens
    if len(ids) < p + cap:
        raise SchemaError(f"{len(ids)} ids do not reach {p + cap} positions")
    return SequenceFacts(s.sequence_id, tuple(ids[:p]), tuple(ids[p:p + cap]), cap)


def changed_suffix(s: LongDecodeSupplement, ids: Sequence[int], other: Sequence[int], cap: int, *,
                   bos_id: Optional[int], special_ids: Collection[int]) -> tuple[SequenceFacts, int]:
    """The same length with the ids of the other text after the middle processed index, which is returned: positions up
    to it are compared. Single ids may agree by chance; at least half of the processed suffix has to differ. Both
    streams must be feedable on their own (:func:`stream_problems`)."""
    f = regime_facts(s, ids, cap)
    problems = [f"{name} stream: {x}" for name, stream in (("original", ids), ("changed-suffix", other))
                for x in stream_problems(s, stream, bos_id=bos_id, special_ids=special_ids, cap=cap)]
    if problems:
        raise SchemaError("; ".join(problems))
    keep = s.starting_context_tokens + s.processed(cap) // 2 + 1
    end = s.starting_context_tokens + s.processed(cap)
    if 2 * sum(a != b for a, b in zip(ids[keep:end], other[keep:end])) < end - keep:
        raise SchemaError("the other stream leaves most of the suffix unchanged")
    emitted = (*ids[s.starting_context_tokens:keep], *other[keep:s.starting_context_tokens + cap])
    return SequenceFacts(f"{s.sequence_id}/changed-suffix-{cap}", f.prompt_ids, emitted, cap), \
        keep - s.starting_context_tokens - 1


# -- workload ------------------------------------------------------------------------------------------------------------------------


def regime_selection(s: LongDecodeSupplement, cap: int, policy: HybridReferencePolicy = HYBRID,
                     boundaries: Optional[Mapping[str, Iterable[int]]] = None) -> dict[str, Any]:
    """The hybrid selection of one regime. ``None`` is PLANNING: regular block boundaries are assumed (a dense 8 MiB
    shard ends at one). Anything else is taken as given, and an empty mapping or category stays empty. What an
    execution observed goes through :func:`realized_selection`, which refuses missing evidence."""
    n = s.processed(cap)
    if boundaries is None:
        boundaries = {"block_transition": range(s.block_rows, n, s.block_rows)}
    return policy.select(n, cap=cap, seed=s.checkpoint_seed, sequence_id=s.sequence_id, boundaries=boundaries)


def realized_selection(s: LongDecodeSupplement, cap: int, observed: Optional[Mapping[str, Iterable[int]]], *,
                       processed: int, policy: HybridReferencePolicy = HYBRID) -> dict[str, Any]:
    """The selection of one regime from what the storage of an execution over ``processed`` positions OBSERVED: per
    storage event the generated index that opens a new block or shard. Never a planning default. A category that was
    not reported is missing evidence and is refused; a reported empty one is accepted only if the storage
    configuration and the realized length allow it."""
    if type(processed) is not int or processed < s.processed(cap):
        raise SchemaError(f"{processed!r} processed positions do not cover regime {cap}")
    if observed is None or set(observed) != set(STORAGE_EVENTS):
        raise SchemaError(f"storage boundaries: {sorted(observed or {})} observed, {sorted(STORAGE_EVENTS)} are required "
                          "(an event that did not occur is reported empty)")
    given = {k: tuple(v) for k, v in observed.items()}
    problems = [f"{k}: {bad[:3]} are no processed positions that can open a block" for k, v in given.items()
                if (bad := [i for i in v if type(i) is not int or not 1 <= i < processed])]
    if not problems:
        if set(given["shard_transition"]) - set(given["block_transition"]):
            problems.append("shard_transition: a shard starts where no block does")
        ends = [0, *sorted(set(given["block_transition"])), processed]
        wide = [a for a, b in zip(ends, ends[1:]) if b - a > s.block_rows]
        if wide:
            problems.append(f"block_transition: more than {s.block_rows} rows without a boundary after {wide[:3]}")
    if problems:
        raise SchemaError("the observed storage boundaries are contradictory: " + "; ".join(problems))
    return regime_selection(s, cap, policy, given)


def regime_obligations(s: LongDecodeSupplement, cap: int, selection: Mapping[str, Any]) -> dict[str, list[ReferenceObligation]]:
    p, n = s.starting_context_tokens, s.processed(cap)

    def complete(binding: str, why: str) -> list[ReferenceObligation]:
        return [ReferenceObligation(identity=ReferenceIdentity(
            input_binding=binding, prefix_tokens=p + n, method="complete_causal", dtype=s.dtype), reasons=(why,))]

    return {"isolated": isolated_obligations(p, selection, binding=s.sequence_id, dtype=s.dtype, label=f"{cap}: "),
            "complete": complete(s.sequence_id, f"{cap}: complete reference"),
            "changed_suffix": complete(f"{s.sequence_id}/changed-suffix-{cap}", f"{cap}: equal-length suffix control")}


def supplement_workload(s: LongDecodeSupplement, policy: HybridReferencePolicy = HYBRID) -> dict[str, Any]:
    """Calculated work. ``regular``: regular blocks, and a prefix that several regimes need is computed once.
    ``conservative``: blocks may close anywhere, one execution event may fall anywhere, and no prefix is shared between
    regimes. Neither includes retries, whose number nobody has specified."""
    p, top = s.starting_context_tokens, s.assigned_caps[-1]
    regimes, isolated, whole, suffix = {}, [], [], []
    ceiling = ReferenceWork(0, 0)
    for cap in s.assigned_caps:
        sel = regime_selection(s, cap, policy)
        o = regime_obligations(s, cap, sel)
        isolated += o["isolated"]
        whole += o["complete"]
        suffix += o["changed_suffix"]
        bound, one = policy.bound(p, cap, unplaced=2)
        ceiling = ceiling + bound + one + one
        regimes[str(cap)] = {
            "assigned_positions": cap, "processed_positions": s.processed(cap), "largest_context": p + s.processed(cap),
            "isolated_prefixes": obligation_work(o["isolated"])._asdict(), "isolated_ceiling": bound._asdict(),
            "complete_forward": one._asdict(), "changed_suffix_forward": one._asdict(),
            "sentinel_boundaries": sel["sentinels"], "boundaries": len(sel["eligible_boundaries"]),
            "last_index_compared_under_the_changed_suffix": s.processed(cap) // 2,
            "supports": f"assigned caps up to {cap} that no shorter regime covers, contexts up to {p + s.processed(cap)}"}
    merged = merge_obligations(isolated)
    r, runs = s.reference_repetitions, s.warmups + s.repetitions
    parts = {"isolated_prefixes": obligation_work(merged), "complete_forwards": obligation_work(merge_obligations(whole)),
             "changed_suffix_forwards": obligation_work(merge_obligations(suffix))}
    regular = sum(parts.values(), ReferenceWork(0, 0))
    times = lambda w: ReferenceWork(r * w.forwards, r * w.tokens)._asdict()                  # noqa: E731
    n = s.processed(top)
    return {
        "supplement_sha256": s.supplement_sha256, "status": s.status, "outcomes": s.outcomes, "regimes": regimes,
        "executions": runs, "natural_prompt_tokens": 0, "sampled_tokens": 0, "controlled_prefix_tokens": runs * p,
        "controlled_incremental_tokens": runs * n, "processed_positions": runs * n,
        "generated_token_classification": "controlled decode; it counts toward the generated-token ceiling like the "
                                          "existing controlled feeds and is never a sampled token",
        "captured_bytes": runs * n * POSITION_BYTES, "stored_payload_bytes": runs * n * POSITION_BYTES,
        "regular": {"total": times(regular), "parts": {k: times(v) for k, v in parts.items()},
                    "isolated_before_sharing_between_regimes": obligation_work(isolated)._asdict()},
        "conservative": {"total": times(ceiling)},
        "memory_one_layer_at_a_time_bytes": (p + n) * ROW_BYTES,
        "unknown": ["retries", "gpu_seconds", "money_minor_units", "peak_device_bytes", "metadata_bytes", *(
            k for k, v in s.unresolved.model_dump().items() if k != "retry_allowance")]}


# -- what a completed regime may support ----------------------------------------------------------------------------------------


def unsupported_cases(s: LongDecodeSupplement, plan: TechnicalPlan, completed: Collection[int]) -> dict[str, str]:
    """Hybrid cases whose assigned cap or context no completed regime covers (LC8). A shorter regime never covers a
    longer case, and a longer one does not cover the length of a shorter one. An empty answer is not a qualification:
    natural outputs are qualified afterwards, independently."""
    if set(completed) - set(s.assigned_caps):
        raise SchemaError(f"{sorted(set(completed) - set(s.assigned_caps))} are no regimes of this supplement")
    by, out = {c.case_id: c for c in plan.cases}, {}
    for c in plan.cases:
        if c.settings.get("reference_method") != "complete_causal":
            continue
        natural = by[c.compare_with[0]]
        cap = natural.sampled_tokens
        regime = next((r for r in s.assigned_caps if r >= cap), None)
        context = natural.natural_prompt_tokens + cap - 1
        if regime is None or context > s.starting_context_tokens + s.processed(regime):
            out[natural.case_id] = f"cap {cap}, context {context}: beyond every regime"
        elif regime not in completed:
            out[natural.case_id] = f"cap {cap}: regime {regime} has no completed calibration"
    return out
