"""What the smoke and the campaign would reserve, computed from the frozen plan before anything exists (TV-1-P2).

Read-only arithmetic over :mod:`.metadata`, :mod:`.resources` and the plan. Nothing is measured, reserved or admitted. The
regular checkpoints and the conservative envelope (every storage block closed early) stay apart everywhere: the first is the
planned obligation, the second is what capacity is quoted from. A retry is a condition, never part of a planned total."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, NamedTuple, Optional, Sequence

from ...activations.store.sink import CaptureStorageConfig
from ...contracts.purpose import ExecutionIdentity
from ...errors import SchemaError
from .calibration import EquivalenceCalibration
from .inspection import smoke_cases, smoke_references
from .metadata import (FAMILIES, LONGEST_TOKEN, RECOVERY_COPIES, Need, SequenceShape, control_need, generation_need, header_bytes, reference_need,
                       session_bytes, store_sizes)
from .plan import DIMS, ROW_BYTES, PlannedCase, TechnicalPlan
from .reference import CHECKPOINTS, ReferenceWork
from .resources import METADATA_METHOD, OperationLimits, PriceQuote, ResourcePolicy, shared_allowance
from .supplement import LongDecodeSupplement
from .work import _ORIGIN, LogicalUnit, WorkSlot

STORAGE = CaptureStorageConfig.provisional_offline()
STATE_BYTES = (DIMS.hidden_size + DIMS.vocab_size) * 2     # final state and logits of one position
SELECTED_BYTES = ((DIMS.layers + 2) * DIMS.hidden_size + DIMS.vocab_size) * 2
SESSIONS = 3                                               # execution documents of the smoke: two operations, one with eager attention


class PlannedOperation(NamedTuple):
    case_id: str
    kind: str
    run: int
    seconds: int                                       # at the planned checkpoints
    seconds_conservative: int
    references: ReferenceWork
    references_conservative: ReferenceWork
    payload_bytes: int                                 # tensors, headers and the copies of repairs
    need: Need

    @property
    def storage_bytes(self) -> int:
        return self.payload_bytes + self.need.total


def _unit(case: str, method: str, *, sequence: int = 0, coordinate: Optional[int] = None, regime: Optional[int] = None) -> LogicalUnit:
    """A unit of the planned slot with every identity at its full length, only for its size."""
    natural = method == "generation"
    return LogicalUnit(
        slot=WorkSlot(campaign_id="tvc-" + "x" * 41, case_id=case, run_index=9, sequence_index=sequence, method=method,    # type: ignore[arg-type]
                      coordinate=coordinate, regime=regime),
        execution=ExecutionIdentity(purpose="technical_validation", input_origin=_ORIGIN[method]),                     # type: ignore[arg-type]
        planned_by_sha256="f" * 64, question_id="x" * 48 if natural else None, assignment_id="x" * 64, seed=2**63 - 1,
        input_sha256="f" * 64, configuration_sha256="f" * 64)


def _generation(c: PlannedCase, limits: OperationLimits, run: int, offset: int, rows: int, prompt: int, cap: int, captured: int,
                observe: bool, config) -> PlannedOperation:
    method = "controlled_feed" if c.evidence == "controlled_feed" else "generation"
    units = [_unit(c.case_id, method, sequence=offset + i) for i in range(rows)]
    shape = SequenceShape(prompt, cap, captured, max(cap - 1, 0) if observe else 0, (prompt + cap) * LONGEST_TOKEN)
    need = generation_need(units, [shape] * rows, layers=DIMS.layers, hidden=DIMS.hidden_size, dtype="bfloat16", element=2, config=config)
    payload = header_bytes(2 * rows) + (rows * (cap - 1) * STATE_BYTES if observe else 0)
    if captured:
        payload += rows * DIMS.layers * config.encoded_rows_bound(captured, ROW_BYTES) + rows * RECOVERY_COPIES * config.shard_max_bytes
    s = limits.seconds(steps=cap, tokens=rows * prompt)
    zero = ReferenceWork(0, 0)
    return PlannedOperation(c.case_id, c.group, run, s, s, zero, zero, payload, need)


def _reference(name: str, kind: str, limits: OperationLimits, regular: ReferenceWork, full: ReferenceWork, prompt: int, processed: int,
               *, isolated: bool, complete: Sequence[str] = (), sequence: int = 0) -> PlannedOperation:
    """One reference operation. ``processed`` indices are judged under early closure; ``complete`` are further forwards."""
    # every prefix at the size of the longest
    units = [_unit(name, "isolated_prefix", sequence=sequence, coordinate=processed - 1)] * processed if isolated else []
    units += [_unit(name, m, sequence=sequence, regime=1 if m != "hidden_states" else None) for m in complete]
    need = reference_need(units, positions=max(processed, 1), cases=1 + ("complete_causal" in complete))
    payload = processed * (SELECTED_BYTES + header_bytes(DIMS.layers + 3)) if isolated else 0
    return PlannedOperation(name, kind, 0, limits.seconds(tokens=regular.tokens), limits.seconds(tokens=full.tokens), regular, full,
                            payload, need)


def _operations(plan: TechnicalPlan, cases: Sequence[PlannedCase], limits: OperationLimits) -> list[PlannedOperation]:
    by, out = {c.case_id: c for c in plan.cases}, []
    zero = ReferenceWork(0, 0)
    for c in cases:
        if c.evidence in ("verification", "owner_checkpoint", "storage_technical_payload") or not c.counted:
            continue
        config = STORAGE if c.codec is None else CaptureStorageConfig.provisional_offline(codec=c.codec)
        if c.group == "hidden_states":
            w = ReferenceWork(c.reference_forwards, c.reference_tokens)
            out.append(_reference(c.case_id, c.group, limits, w, w, 0, 0, isolated=False, complete=("hidden_states",)))
            continue
        if c.group == "cache_free":
            s, n = by[c.compare_with[0]], c.reference_sequences
            prompt = -(-(s.natural_prompt_tokens + s.controlled_prefix_tokens) // n)
            steps = -(-(s.fed_decode_tokens or s.sampled_tokens - n) // n)
            regular = ReferenceWork(-(-c.reference_forwards // n), -(-c.reference_tokens // n))
            if c.settings.get("reference_method") == "complete_causal":
                continue                               # runs with the isolated ones of the same source
            twins = [x for x in cases if x.group == "cache_free" and x is not c and x.compare_with == c.compare_with]
            full = CHECKPOINTS.every_prefix(prompt, steps)
            if twins:
                extra = ReferenceWork(1, prompt + steps)
                regular, full = regular + extra, ReferenceWork(-(-c.reference_forwards // n), -(-c.reference_tokens // n)) + extra
            out += [_reference(c.case_id, c.group, limits, regular, full, prompt, steps, isolated=True, sequence=i,
                               complete=("complete_causal",) if twins else ()) for i in range(n)]
            continue
        prompt = -(-(c.natural_prompt_tokens + c.controlled_prefix_tokens) // c.sequences)
        cap = -(-(c.fed_decode_tokens or c.sampled_tokens) // c.sequences) + (1 if c.fed_decode_tokens else 0)
        for run in range(c.runs):
            if c.settings.get("path") == "model.generate":
                need = control_need(_unit(c.case_id, "generation"), tokens=cap)
                out.append(PlannedOperation(c.case_id, c.group, run, *[limits.seconds(steps=cap, tokens=prompt)] * 2, zero, zero, 0, need))
                continue
            profile = c.settings.get("profile", "full_validation")
            observe = c.settings.get("validator_hooks") != "off" and profile != "inference_only" and (
                run == 0 or profile == "full_validation")
            stored = c.settings.get("capture") != "off" and profile != "inference_only" and (
                run == 0 or profile in ("full_validation", "durable_storage"))
            captured = 0 if not stored else cap - 1 + (prompt if c.settings.get("capture") == "prompt_positions" else 0)
            b = int(c.settings.get("batch", 1))        # type: ignore[arg-type]
            out += [_generation(c, limits, run, k, min(b, c.sequences - k), prompt, cap, captured, observe, config)
                    for k in range(0, c.sequences, b)]
    return out


def smoke_operations(plan: TechnicalPlan, limits: OperationLimits) -> list[PlannedOperation]:
    out = _operations(plan, smoke_cases(plan), limits)
    refs = smoke_references(plan)
    for k, field in (("regular", "references"), ("conservative", "references_conservative")):
        if sum((getattr(o, field) for o in out), ReferenceWork(0, 0)) != refs[k]:
            raise SchemaError(f"the {k} reference work of the operations is not that of the plan")
    return out


def _supplement(s: LongDecodeSupplement, limits: OperationLimits) -> list[PlannedOperation]:
    """The long feed and its regimes, each regime at every prefix, as if nothing were reused."""
    p, cap = s.starting_context_tokens, max(s.assigned_caps)
    out = []
    for run in range(s.warmups + s.repetitions):
        shape = SequenceShape(p, cap, cap - 1, cap - 1, (p + cap) * LONGEST_TOKEN)
        need = generation_need([_unit(s.supplement_id, "controlled_feed")], [shape], layers=DIMS.layers, hidden=DIMS.hidden_size,
                               dtype="bfloat16", element=2, config=STORAGE)
        payload = DIMS.layers * STORAGE.encoded_rows_bound(cap - 1, ROW_BYTES) + RECOVERY_COPIES * STORAGE.shard_max_bytes + header_bytes(2) + (
            cap - 1) * STATE_BYTES
        sec = limits.seconds(steps=cap, tokens=p)
        out.append(PlannedOperation(s.supplement_id, "supplement", run, sec, sec, ReferenceWork(0, 0), ReferenceWork(0, 0), payload, need))
    for k in s.assigned_caps:
        w = ReferenceWork(2, 2 * (p + k - 1))
        out.append(_reference(s.supplement_id, "supplement regime", limits, w, CHECKPOINTS.every_prefix(p, k - 1) + w, p, k - 1, isolated=True,
                              complete=("complete_causal", "changed_suffix")))
    return out


def _calibration(c: EquivalenceCalibration, limits: OperationLimits) -> list[PlannedOperation]:
    return [_reference(c.calibration_id, "equivalence calibration", limits, w := ReferenceWork(2, 2 * x.tokens), w, 0, 0, isolated=False,
                       complete=("complete_causal", "changed_suffix"), sequence=i)._replace(need=reference_need(
                           [_unit(c.calibration_id, m, sequence=i) for m in ("complete_causal", "changed_suffix")], positions=x.tokens, cases=2))
            for i, x in enumerate(c.sequences)]


def _families(ops: Sequence[PlannedOperation]) -> dict[str, int]:
    return {k.split()[0]: sum(o.need.families[k] for o in ops) for k in FAMILIES}


# -- time and price -------------------------------------------------------------------------------------------------------------


def time_scenarios(ops: Sequence[PlannedOperation], policy: ResourcePolicy) -> dict[str, Any]:
    """Reservations at the approved rate floors. They are the condition of an admission and no forecast."""
    x, p = policy.profile.limits, policy.phase
    groups: dict[str, dict[str, int]] = defaultdict(lambda: {"operations": 0, "regular": 0, "conservative": 0})
    for o in ops:
        g = groups[o.kind]
        g["operations"] += 1
        g["regular"] += o.seconds
        g["conservative"] += o.seconds_conservative
    regular, full = (sum(getattr(o, k) for o in ops) for k in ("seconds", "seconds_conservative"))
    sessions = SESSIONS * x.session_seconds
    limit, again = p.primary.amounts.gpu_seconds or 0, p.retry_reserve.amounts.gpu_seconds or 0
    return {
        "groups": dict(groups), "operations": len(ops), "regular_seconds": regular, "conservative_seconds": full,
        "largest_reference_operation_seconds": max((o.seconds_conservative for o in ops if o.references.forwards), default=0),
        "sessions": SESSIONS, "session_seconds": sessions, "protected_seconds": p.protected_seconds,
        "combined_seconds": full + sessions, "primary_limit_seconds": limit, "left_seconds": limit - full - sessions,
        "left_after_protection_seconds": limit - full - sessions - p.protected_seconds,
        "publication_seconds": policy.profile.shutdown_margin_seconds,
        "planned_seconds": full + sessions + policy.profile.shutdown_margin_seconds + p.protected_seconds,
        "preparation_margin_seconds": limit - full - sessions - policy.profile.shutdown_margin_seconds - p.protected_seconds,
        "latest_stop_seconds": limit - p.protected_seconds, "shared_infrastructure_minor_units": shared_allowance(policy),
        "money_minor_units": {"regular": sum(x.money(o.seconds) for o in ops), "conservative": sum(x.money(o.seconds_conservative) for o in ops),
                              "sessions": SESSIONS * x.money(x.session_seconds), "protected": x.money(p.protected_seconds)},
        "retry": {"limit_seconds": again, "one_retry_of_every_operation_seconds": full,
                  "note": "a restart after an interruption opens another session of up to "
                          f"{x.session_seconds} s, and the primary allocation pays for it"},
        "basis": "rate floors are assumptions of admission, not measured throughput; no H200 was measured"}


def price_scenarios(ops: Sequence[PlannedOperation], policy: ResourcePolicy) -> list[dict[str, Any]]:
    """Invented tariffs against the approved money. They show how a bill is bounded; none describes a provider."""
    t, x = time_scenarios(ops, policy), policy.profile.limits
    m = t["money_minor_units"]
    limit, linear = policy.phase.primary.amounts.money_minor_units or 0, m["conservative"] + m["sessions"] + m["protected"]
    base = dict(simulated=True, provider="invented", currency="USD", hourly_minor_units=800, storage_minor_units_per_hour=0,
                billing_increment_seconds=1, minimum_seconds=0, startup_minor_units=0, transfer_minor_units=0, shutdown_minor_units=0,
                commitment_minor_units=0)
    rows = []
    for name, change, machines in (
            ("billed by the second", {}, 1), ("billed by the minute", {"billing_increment_seconds": 60}, 1),
            ("billed by the minute, a machine for each session", {"billing_increment_seconds": 60}, SESSIONS),
            ("ten minutes at least, start 50", {"minimum_seconds": 600, "startup_minor_units": 50}, 1),
            ("whole hours", {"billing_increment_seconds": 3600}, 1),
            ("storage beside the machine", {"hourly_minor_units": 760, "storage_minor_units_per_hour": 40}, 1),
            ("commitment of 500", {"commitment_minor_units": 500}, 1), ("above the approved ceiling", {"hourly_minor_units": 801}, 1),
            ("unknown storage charge", {"storage_minor_units_per_hour": None}, 1)):
        q = PriceQuote.model_validate({**base, **change})
        known = not q.unknown
        need = linear + machines * q.surcharge if known else None
        problems = [f"unknown: {k}" for k in q.unknown] + ([f"{q.rate} per hour, at most {x.money_minor_units_per_hour}"] if
                                                          q.rate > x.money_minor_units_per_hour else [])
        if need is not None and need > limit:
            problems.append(f"{need} needed, {limit} approved")
        rows.append({"scenario": name, "allocations": machines, "reserved_minor_units": need, "surcharge_each": q.surcharge if known else None,
                     "bill_for_the_combined_seconds": q.cost(t["combined_seconds"]) if known else None, "fits": not problems, "why_not": problems})
    return rows


# -- metadata report (MB18) ---------------------------------------------------------------------------------------------------------


def _split_report(ops: Sequence[PlannedOperation]) -> dict[str, Any]:
    payload, meta = sum(o.payload_bytes for o in ops), sum(o.need.total for o in ops)
    return {"operations": len(ops), "families": _families(ops), "metadata_bytes": meta, "of_that_for_the_end_bytes": sum(o.need.ending for o in ops),
            "of_that_for_recovery_bytes": sum(o.need.recovery for o in ops), "payload_bytes": payload, "storage_bytes": payload + meta}


def _retries(ops: Sequence[PlannedOperation], limit: int) -> dict[str, int]:
    """How many retries the reserve holds at once, largest first and one unsettled beside the other."""
    n, left = 0, limit
    for size in sorted((o.need.total for o in ops), reverse=True):
        if size > left:
            break
        n, left = n + 1, left - size
    return {"operations": len(ops), "of_the_largest_at_the_bound": n, "each_alone": sum(o.need.total <= limit for o in ops)}


def smoke_metadata(plan: TechnicalPlan, policy: ResourcePolicy) -> dict[str, Any]:
    x, p = policy.profile.limits, policy.phase
    ops = smoke_operations(plan, x)
    all_ = _split_report(ops)
    over = SESSIONS * session_bytes()
    first = all_["metadata_bytes"] + over + p.administrative_bytes
    rows = [{"case_id": o.case_id, "group": o.kind, "metadata_bytes": o.need.total, "work_bytes": o.need.work, "end_bytes": o.need.ending,
             "recovery_bytes": o.need.recovery, "payload_bytes": o.payload_bytes, "fits_512_KiB": o.need.total <= x.metadata_bytes_per_sequence,
             "largest_family": max(o.need.families, key=lambda k: o.need.families[k])} for o in ops]
    tight = [r for r in rows if not r["fits_512_KiB"]]
    return {
        **all_, "sessions_bytes": over, "administrative_bytes": p.administrative_bytes, "primary_needed_bytes": first,
        "primary_limit_bytes": p.primary.metadata_bytes, "retry_needed_bytes": all_["metadata_bytes"], "retry_limit_bytes": p.retry_reserve.metadata_bytes,
        "retries_that_fit": _retries(ops, p.retry_reserve.metadata_bytes), "primary_fits": first <= p.primary.metadata_bytes, "one_retry_of_everything_fits": all_["metadata_bytes"] <= p.retry_reserve.metadata_bytes,
        "storage": {"primary_needed_bytes": all_["storage_bytes"] + over + p.administrative_bytes, "primary_limit_bytes": p.primary.amounts.storage_bytes,
                    "retry_needed_bytes": all_["storage_bytes"], "retry_limit_bytes": p.retry_reserve.amounts.storage_bytes},
        "allowance_per_sequence": {"bytes": x.metadata_bytes_per_sequence, "operations_that_fit": len(rows) - len(tight),
                                   "operations_that_need_more": len(tight), "why": "a storage block may be closed after every row; each block then has "
                                   "its journal, manifest and index entry, and a repair may write those of the open shard again", "largest": max(
                                       tight or rows, key=lambda r: r["metadata_bytes"])["case_id"]},
        "rows": rows}


def campaign_metadata(plan: TechnicalPlan, supplement: LongDecodeSupplement, calibration: EquivalenceCalibration, policy: ResourcePolicy
                      ) -> dict[str, Any]:
    """The whole campaign at the bounds of the smoke method. The phases after TV-1 have no approved profile."""
    x = policy.profile.limits
    phases = {}
    for name in sorted({c.phase for c in plan.cases}):
        ops = _operations(plan, [c for c in plan.cases if c.phase == name], x)
        if ops:
            phases[name] = _split_report(ops)
    phases["long-decode supplement"] = _split_report(_supplement(supplement, x))
    phases["RP11"] = _split_report(_calibration(calibration, x))
    s = store_sizes(STORAGE, dtype="bfloat16", layers=DIMS.layers, hidden=DIMS.hidden_size)
    blocks = sum(c.stored_positions * c.runs for c in plan.cases if c.counted and c.phase == "TV-5") * DIMS.layers
    total = sum(v["metadata_bytes"] for v in phases.values())
    end = sum(v["of_that_for_recovery_bytes"] for v in phases.values())
    return {
        "phases": phases, "bound_without_TV-5_bytes": total, "of_that_for_recovery_bytes": end,
        "TV-5": {"bytes": blocks * (s.journal + s.manifest_entry + s.index_entry), "status": "estimate only: its runner is future work (TV-I3), so no "
                 "producer bounds it"},
        "primary_limit_bytes": policy.metadata_primary_bytes, "retry_limit_bytes": policy.metadata_retry_bytes,
        "everything_fits": total <= policy.metadata_primary_bytes,
        "meaning": "the limit is enforced at each admission, so the campaign stops before it is exceeded. That is no promise that all planned "
                   "work fits; only the bound of an operation that is admitted is reserved, and unused metadata returns when it succeeds"}


def metadata_report(plan: TechnicalPlan, supplement: LongDecodeSupplement, calibration: EquivalenceCalibration, policy: ResourcePolicy
                    ) -> dict[str, Any]:
    s = store_sizes(STORAGE, dtype="bfloat16", layers=DIMS.layers, hidden=DIMS.hidden_size)
    return {
        "document": "tv-metadata-report/1", "banner": "OFFLINE / SYNTHETIC", "method": METADATA_METHOD, "policy_sha256": policy.sha256,
        "predecessor_sha256": policy.predecessor_sha256, "terms": {
            "bound": "largest canonical record times largest possible count", "limit": "declared size of content that no plan fixes, enforced",
            "reservation": "bound and limit together, charged before the work", "measured": "files that exist; none of a real run",
            "unknown": "allocation by the file system, physical writes, real sequence metadata"},
        "inventory": {k: v._asdict() for k, v in FAMILIES.items()}, "record_sizes": s._asdict(),
        "configuration": {"layers": DIMS.layers, "hidden_size": DIMS.hidden_size, "rows_per_block_at_most": STORAGE.rows_per_block(ROW_BYTES),
                          "early_closure": "one row in every block"},
        "smoke": smoke_metadata(plan, policy), "campaign": campaign_metadata(plan, supplement, calibration, policy),
        "measured_real_bytes": None}


def metadata_text(r: Mapping[str, Any]) -> str:
    s, c = r["smoke"], r["campaign"]
    a = s["allowance_per_sequence"]
    out = ["# Technical metadata: bounds and limits", "", f"**{r['banner']}** · method `{r['method']}` · policy `{r['policy_sha256']}`", "",
           "No real run was measured. A bound follows from contracts and plan, a limit is declared and enforced.", "", "## Inventory", "",
           "| Family | Producer | Kind | Multiplicity | Sized by | Charged to | Published | Recovery |", "|---|---|---|---|---|---|---|---|",
           *(f"| {k} | " + " | ".join(v.values()) + " |" for k, v in r["inventory"].items()), "", "## TV-1, conservative", "",
           "| Family | Bytes over 30 operations |", "|---|---|", *(f"| {k} | {v:,} |" for k, v in s["families"].items()), "",
           "| Quantity | Needed | Limit |", "|---|---|---|",
           f"| metadata, primary with {SESSIONS} sessions and administration | {s['primary_needed_bytes']:,} | {s['primary_limit_bytes']:,} |",
           f"| metadata, one retry of everything | {s['retry_needed_bytes']:,} | {s['retry_limit_bytes']:,} |",
           f"| storage, primary | {s['storage']['primary_needed_bytes']:,} | {s['storage']['primary_limit_bytes']:,} |",
           f"| storage, one retry of everything | {s['storage']['retry_needed_bytes']:,} | {s['storage']['retry_limit_bytes']:,} |", "",
           f"Retries are conditional. Of the largest operations, {s['retries_that_fit']['of_the_largest_at_the_bound']} fit into the retry pool at once "
           f"at their bound; each of {s['retries_that_fit']['each_alone']} fits alone.", "",
           f"{a['operations_that_fit']} operations fit into {a['bytes']:,} bytes, {a['operations_that_need_more']} need a structured reservation: "
           f"{a['why']}. Largest: {a['largest']}.", "", "| Operation | Metadata | Work | End | Recovery | Payload |", "|---|---|---|---|---|---|",
           *(f"| {x['case_id']} | {x['metadata_bytes']:,} | {x['work_bytes']:,} | {x['end_bytes']:,} | {x['recovery_bytes']:,} | "
             f"{x['payload_bytes']:,} |" for x in s["rows"]), "", "## Whole campaign, apart from TV-1", "",
           "| Phase | Operations | Metadata bound | Of that for recovery |", "|---|---|---|---|",
           *(f"| {k} | {v['operations']} | {v['metadata_bytes']:,} | {v['of_that_for_recovery_bytes']:,} |" for k, v in c["phases"].items()), "",
           f"Bound without TV-5: {c['bound_without_TV-5_bytes']:,}; primary limit {c['primary_limit_bytes']:,}. TV-5: about "
           f"{c['TV-5']['bytes']:,}, {c['TV-5']['status']}. {c['meaning'][0].upper()}{c['meaning'][1:]}.", ""]
    return "\n".join(out)
