"""The TV-1 smoke as a proposal that an owner can review (TV-I2.3; IV16-IV19). It is a description and NOT ADMITTED.

Built from :func:`~.inspection.inspect_smoke` and the existing planning functions; it plans nothing again. It produces no
execution document that could be signed, takes no signature and has no function that starts anything. Open items stay open
until their evidence exists; the order in which they can be closed follows from what each one needs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, NamedTuple, Optional

from ...errors import SchemaError
from . import BANNER
from . import numerics as N
from .accounting import admission_items
from .campaign import approved_campaign
from .fixture import FixtureManifest
from .inspection import SMOKE, inspect_smoke, smoke_cases
from .plan import POSITION_BYTES, TechnicalPlan, async_transfer_decision, resource_notes
from .qualification import PROCEDURE_SHA256
from .supplement import LongDecodeSupplement

STATUS = "NOT ADMITTED"
PHASES = {"TV-1": "smoke", "TV-2": "parity", "TV-3": "calibration and profiling", "TV-R": "owner review", "TV-4": "qualification",
          "TV-5": "storage and recovery", "TV-6": "integrated technical review"}
Kind = Literal["verified fact", "enforceable bound", "planning estimate", "measured in the smoke", "measured in a later phase",
               "prevents admission"]


class Need(NamedTuple):
    item: str
    needs: tuple[str, ...]                             # items that come first
    where: Literal["offline", "owner decision", "separately authorized acquisition", "separately authorized provisioning"]
    evidence: str                                      # what would close it
    authority: str                                     # who has to permit or decide it


# Everything the first real operation waits for. No value of a provider, a machine or an owner is stated here.
NEEDS = (
    Need("independent closure review", (), "owner decision", "the reviewed package and its checksum", "an independent reviewer, then the owner"),
    Need("clean implementation commit", ("independent closure review",), "offline",
         "the owner's commit of the reviewed sources; `implementation_commit` accepts nothing else", "the owner writes Git state"),
    Need("owner identity and trust", ("independent closure review",), "owner decision",
         "production trust directory outside the checkout, not writable by the executing account, with one enrolled signer",
         "enrolment by the owner"),
    Need("metadata bound (G6)", ("independent closure review",), "owner decision",
         "a decision whether the 10 GiB planning allowance is accepted as an enforced stop or a computed bound is required", "the owner"),
    Need("operation limits", ("independent closure review",), "owner decision",
         "values for `OperationLimits`: rate floors, base and session seconds, host and device memory, temporary disk, metadata, "
         "hourly price ceiling. They are stops, not predictions", "the owner"),
    Need("standard storage boundary", ("independent closure review",), "owner decision",
         "a configured index, or the decision that none applies to the smoke", "the owner"),
    Need("approval of the criteria", ("clean implementation commit", "owner identity and trust"), "owner decision",
         "a signed `approve_criteria` decision over plan, policies, procedure and scope, dated before the first observation (D-349)", "the owner"),
    Need("acquisition of model and tokenizer files", ("owner identity and trust",), "separately authorized acquisition",
         "the pinned revisions as local safetensors and tokenizer files", "a separate approval; this proposal permits no download"),
    Need("file identities", ("acquisition of model and tokenizer files",), "offline",
         "inventory and SHA-256 of every file, special tokens, template digest, architecture check (`preflight`)", "none beyond the acquisition"),
    Need("real prompt lengths", ("file identities",), "offline", "`measure_prompts` within the planned upper bounds", "none beyond the acquisition"),
    Need("provider and price", ("operation limits",), "owner decision",
         "a chosen provider, a quoted price and a conservative cost inside USD 150", "the owner"),
    Need("safeguard sources", ("provider and price",), "separately authorized provisioning",
         "an implemented and tested source for billing, allocation time, armed external shutdown, its deadline, allocation identity and "
         "interruption notices", "a separate approval; account data are the owner's"),
    Need("machine and software environment", ("provider and price", "clean implementation commit"), "separately authorized provisioning",
         "observed device, memory, driver and software identity on the allocated machine", "a separate approval; no machine is provisioned"),
    Need("complete execution documents", ("file identities", "real prompt lengths", "machine and software environment", "operation limits",
                                          "metadata bound (G6)", "standard storage boundary", "approval of the criteria"), "offline",
         "one document per operation and attention backend without an unresolved field", "none; a document permits nothing"),
    Need("signed execution authorization", ("complete execution documents", "safeguard sources"), "owner decision",
         "a signature over exactly these documents and limits, for the smoke alone", "the owner"),
    Need("clear incident record", ("signed execution authorization",), "offline",
         "no open incident of an earlier attempt or campaign (`reconciliation.open_incidents`)", "the owner where one has to be settled"))

# Bounds, estimates and measurements are different things (brief of TV-I2.3, 10C)
QUANTITIES: tuple[tuple[str, Kind, str], ...] = (
    ("cases, prompts, seeds, caps, reference work", "verified fact", "frozen plan and fixture, checked by digest"),
    ("attempts, tokens, bytes, seconds, money", "enforceable bound", "reserved before every operation and checked during it; time is checked "
     "between forwards, never inside one"),
    ("time of one forward", "planning estimate", "a conservative estimate from the approved rate floors decides whether a forward may start: it "
     "has to fit into the time left, read again after each poll of the safeguards (R7). The guard cannot interrupt a running forward; an "
     "overrun is found when the forward has ended, and none follows. Only the independent external shutdown ends a forward that hangs"),
    ("activation bytes", "planning estimate", "raw size of the planned positions at their upper bounds"),
    ("device memory of model, cache and capture", "planning estimate", "known tensors only; workspace and allocator are not included"),
    ("throughput and duration", "measured in the smoke", "no value is required before; a floor bounds what an unknown one may cost"),
    ("peak device memory", "measured in the smoke", "before it, only the approved reserve and the free memory check protect the run"),
    ("metadata bytes of real sequences", "measured in the smoke", "observed per operation; the allowance stops, and is no bound"),
    ("overhead of synchronous capture", "measured in a later phase", "TV-3, against inference alone (H13)"),
    ("batch and context limits", "measured in a later phase", "TV-3 profiling"),
    ("equivalence of the hybrid reference (RP11)", "measured in a later phase", "calibration; the smoke uses isolated prefixes as the main method"),
    ("price, safeguards, file and machine identities, approvals", "prevents admission", "see the open items"))


# Planning items that name a measurement: what has to exist BEFORE the smoke instead of its own result (no circle)
INSTEAD = {
    "GPU time": "approved rate floors and the enforced limits of allocation; the duration itself is measured by the smoke",
    "financial cost": "the quoted price times the enforced seconds; the bill is observed during the smoke",
    "peak device memory": "an approved reserve above the known tensors and the free-memory check; the peak is measured by the smoke",
    "storage metadata bound": "the owner's decision G6; the smoke measures the metadata of real sequences",
    "real prompt lengths": "tokenization of the verified files, without a model",
    "resource figures for the final plan": "figures priced again with the measured prompt lengths and the quoted price"}


def resolution_order(needs=NEEDS) -> list[str]:
    """Each item after everything it needs. A circle would make admission impossible and is refused."""
    done: list[str] = []
    todo = list(needs)
    known = {n.item for n in todo}
    if any(set(n.needs) - known for n in todo) or len(known) != len(todo):
        raise SchemaError("an open item needs something that is not listed, or is listed twice")
    while todo:
        ready = [n for n in todo if set(n.needs) <= set(done)]
        if not ready:
            raise SchemaError(f"the open items need each other: {[n.item for n in todo]}")
        done += [n.item for n in ready]
        todo = [n for n in todo if n not in ready]
    return done


def tv1_proposal(m: FixtureManifest, plan: TechnicalPlan, supplement: LongDecodeSupplement, *, storage: Path = Path(".")) -> dict[str, Any]:
    """Machine-readable. ``status`` is a constant: no input and no state of this computer turns it into an admission."""
    view = inspect_smoke(m, plan, supplement, storage=storage)
    cases = smoke_cases(plan)
    counted = [c for c in cases if c.counted]
    configuration, _ = approved_campaign(m, plan, supplement)
    notes: Any = resource_notes(plan)
    seen = {a["case_id"]: a for a in view["assignments"]}
    rows = [{**seen[c.case_id], "runs": c.runs, "group": c.group, "attention": c.settings.get("attention", "sdpa"),
             "stored_positions": c.stored_positions, "raw_activation_bytes": c.stored_positions * c.runs * POSITION_BYTES,
             "retry": "at most one, only after an attributed interruption" if c.sequences or c.reference_sequences else "none",
             "retry_sampled_tokens_at_most": c.sampled_tokens * c.runs} for c in cases]
    positions = sum(c.stored_positions * c.runs for c in counted)
    order = resolution_order()
    by = {n.item: n for n in NEEDS}
    refs = {k: sum(getattr(c, k) * c.runs for c in counted) for k in ("reference_forwards", "reference_tokens")}
    unknown = [q for q, kind, _ in QUANTITIES if kind.startswith("measured")]
    return {
        "banner": BANNER, "document": "tv1-readiness-proposal/1", "status": STATUS, "admitted": False, "executable": False,
        "permits": [], "phase": SMOKE, "phases": PHASES,
        "identities": {"plan_sha256": plan.plan_sha256, "fixture_sha256": m.manifest_sha256, "numerical_policy_sha256": N.LIMITS.sha256,
                       "reference_policy_sha256": plan.checkpoint_policy_sha256, "procedure_sha256": PROCEDURE_SHA256,
                       "campaign_configuration_sha256": view["campaign_configuration_sha256"]},
        "scope": {"cases": view["cases"], "prompts": view["prompts"], "partition": view["partition"], "assignments": rows},
        "bounds": {
            **view["work"], "with_one_retry_each": {"sampled_tokens": 2 * view["work"]["sampled_tokens"], **{k: 2 * v for k, v in refs.items()}},
            "processed_tokens_at_most": sum((c.natural_prompt_tokens + c.sampled_tokens) * c.runs for c in counted) + refs["reference_tokens"],
            "raw_activation_bytes": positions * POSITION_BYTES, "bytes_per_position": POSITION_BYTES,
            "metadata_allowance_bytes": notes["storage"]["metadata_planning_allowance_bytes"], "metadata_bound_bytes": None,
            "temporary_bytes": notes["storage"]["temporary_peak_bytes"], "campaign_limits": configuration.allocation.model_dump(mode="json"),
            "campaign_units": view["campaign"]["units"], "smoke_limit": "none of its own is approved; the campaign limits apply"},
        "retention": {"original activations and evidence": "A, kept; nothing is deleted automatically", "diagnostics": "B",
                      "reference states": "C, releasable only after the obligations closed and the owner accepted the verdict",
                      "recovery": "transactional store and trusted ledger; one local copy, and every case is durable before its reference starts"},
        "blockers": view["blockers"], "documents": view["documents"],
        "planning_items": [{**i.model_dump(mode="json"), "before_the_smoke": INSTEAD.get(i.item)} for i in admission_items(plan, supplement) if i.status == "open"],
        "needs": [{**by[k]._asdict(), "needs": list(by[k].needs), "position": n + 1, "state": "open"} for n, k in enumerate(order)],
        "quantities": [{"quantity": a, "kind": b, "basis": c} for a, b, c in QUANTITIES], "unknown": unknown + ["price of the machine"],
        "hardware": {
            "primary": "one H200 SXM (candidate; not chosen, not provisioned)", "comparison": "B300, optional, for performance only, scoped apart",
            "later": "independent GPU replicas, a future investigation",
            "sequence": ["inference without capture", "existing synchronous capture",
                         "bounded asynchronous capture, only if the measured overhead justifies it"],
            "criterion": "total research time saved, less implementation, testing, qualification, maintenance and delay",
            "decision_now": async_transfer_decision(), "claims": "none: CPU tests of random models say nothing about throughput, memory or price",
            "ceiling": "USD 150, provisional, no spending is approved"},
        "owner_decisions": [n.item for n in (by[k] for k in order) if n.where != "offline"],
        "after": "each later phase needs its own documents and signature; TV-4 additionally the owner's review of the calibration (TV-R); "
                 "scientific execution is a separate decision and stays NO-GO"}


def proposal_text(p: dict[str, Any], *, title: Optional[str] = None) -> str:
    """The same content for a reader."""
    b, c = p["bounds"], p["scope"]["cases"]
    out = [f"# {title or 'TV-1 offline readiness proposal'}", "", f"**{p['status']}** · {p['banner']}", "",
           "This document permits nothing: no acquisition, provisioning, download, spending or execution.", "", "## Scope", "",
           f"{c['required']} required + {c['target']} target = {c['total']} cases of the frozen plan `{p['identities']['plan_sha256']}`, on "
           f"{', '.join(p['scope']['prompts'])} ({p['scope']['partition']}).", "",
           "| Case | Tier | Operation | Attention | Depends on | Runs | Sequences | Prompt ≤ | Sampled ≤ | Reference forwards / tokens ≤ | Stored positions | "
           "Raw activation bytes |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {a['case_id']} | {a['requirement']} | {a['operation'] or 'none'} | {a['attention']} | {', '.join(a['depends_on']) or '-'} | {a['runs']} | "
            f"{a['sequences']} | {a['prompt_tokens_at_most']} | {a['cap']} | {a['reference_forwards']} / {a['reference_tokens']} | "
            f"{a['stored_positions']} | {a['raw_activation_bytes']} |" for a in p["scope"]["assignments"]]
    out += ["", "## Bounds", "", "| Quantity | Value |", "|---|---|", *(f"| {k.replace('_', ' ')} | {b[k]} |" for k in (
        "sampled_tokens", "generation_sequences", "reference_forwards", "reference_tokens", "stored_positions", "processed_tokens_at_most",
        "raw_activation_bytes", "temporary_bytes", "metadata_allowance_bytes", "metadata_bound_bytes", "smoke_limit")),
        f"| with one retry of everything | {b['with_one_retry_each']} |", "", "| Campaign limit | Primary | Shared retry reserve |", "|---|---|---|",
        *(f"| {k.replace('_', ' ')} | {v} | {b['campaign_limits']['retry_reserve'][k]} |" for k, v in b["campaign_limits"]["primary"].items()
          if k != "schema_version")]
    out += ["", "## What is known, bounded, estimated and unknown", "", "| Quantity | Kind | Basis |", "|---|---|---|",
            *(f"| {q['quantity']} | {q['kind']} | {q['basis']} |" for q in p["quantities"])]
    out += ["", "## Open items in the order in which they can be closed", "", "| # | Item | After | Where | Evidence that closes it | Authority |",
            "|---|---|---|---|---|---|", *(f"| {n['position']} | {n['item']} | {'; '.join(n['needs']) or '-'} | {n['where']} | {n['evidence']} | "
                                           f"{n['authority']} |" for n in p["needs"])]
    out += ["", "## What the execution path answers today", ""]
    for k, v in p["blockers"].items():
        for d, xs in (v.items() if isinstance(v, dict) else [("", v)]):
            out.append(f"- **{k}{' · ' + d if d else ''}**: {'; '.join(xs) or 'nothing'}")
    out += ["", "## No item waits for its own result", "", "| Planning item | What is needed before the smoke |", "|---|---|",
            *(f"| {i['item']} | {i['before_the_smoke']} |" for i in p["planning_items"] if i["before_the_smoke"])]
    h = p["hardware"]
    out += ["", "## Hardware", "", f"- Primary: {h['primary']}.", f"- Comparison: {h['comparison']}.", f"- Later: {h['later']}.",
            f"- H13: {'; then '.join(h['sequence'])}. Criterion: {h['criterion']}. Now: {h['decision_now']['decision']}.",
            f"- Performance claims: {h['claims']}.", f"- Ceiling: {h['ceiling']}.", "", "## Retention", "",
            *(f"- {k}: {v}." for k, v in p["retention"].items()), "", "## Decisions only the owner can take", "",
            *(f"{n}. {x}" for n, x in enumerate(p["owner_decisions"], 1)), "", "## Afterwards", "",
            f"{'; '.join(f'{k} {v}' for k, v in p['phases'].items())}. {p['after'][0].upper()}{p['after'][1:]}.", ""]
    return "\n".join(out)
