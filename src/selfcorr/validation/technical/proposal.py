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
from .inspection import SMOKE, inspect_smoke, smoke_cases, smoke_references
from .plan import POSITION_BYTES, TechnicalPlan, async_transfer_decision, resource_notes
from .qualification import PROCEDURE_SHA256
from .resources import OBSERVED_LATER, approved_resources, shared_allowance
from .sizing import price_scenarios, smoke_metadata, smoke_operations, time_scenarios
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
    Need("metadata bound (G6)", ("independent closure review",), "offline",
         "the review of the enforced pools and computed bounds; the signed plan then names the digest of the resource policy", "the owner approved "
         "the limits (TV-1-P2 D1, option C)"),
    Need("operation limits", ("independent closure review",), "offline",
         "the review of the operation profile and the limits of TV-1. They are stops, not predictions; the smoke calibrates them", "the owner "
         "approved the values (TV-1-P2 D2, option C)"),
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
         "a chosen provider and a quotation in which every charge is known (`PriceQuote`): at most USD 8.00 per hour in total, with fixed and minimum "
         "charges that leave the smoke inside USD 7.00, and USD 3.00 for retries", "the owner"),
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

# What the owner has decided. It is implemented and still waits for the review, so it is not closed.
DECIDED = {"metadata bound (G6)": "limits approved and enforced offline; awaits the review",
           "operation limits": "limits approved and enforced offline; awaits the review"}

Status = Literal["satisfied offline", "still required", "replaced by the researcher-controlled workflow", "managed execution only",
                 "awaits real evidence", "awaits a separate owner authorization"]
STEPS = {"A": "completed offline", "B": "needs the separately authorized acquisition of the model files",
         "C": "needs separately authorized provisioning or information of a provider", "D": "needs the explicitly authorized experiment"}


class Route(NamedTuple):
    """The same item for researcher-controlled execution (TV-1-P3). NEEDS stays as it is and describes managed execution."""

    status: Status
    step: str                                          # key of STEPS
    needs: tuple[str, ...]
    how: str


ACCOUNTING = "cumulative accounting history"
PUBLISHED = "published digests of the small model files"
BINDING = "reviewed provider binding"
RESEARCHER_ROUTES: dict[str, Route] = {
    "independent closure review": Route("still required", "A", (), "the review of this increment; the one of TV-1-P2 ended with commit 28503ee"),
    "owner identity and trust": Route("managed execution only", "A", (), "no enrolment and no key; the launch is an explicit, recorded act"),
    ACCOUNTING: Route("still required", "A", ("independent closure review",), "`tv.py init-accounting` once; the owner writes its id into "
                      "configs/validation/tv_campaign_accounting.yaml. This comes before the commit, because the commit covers that file"),
    "clean implementation commit": Route("still required", "A", ("independent closure review", ACCOUNTING, PUBLISHED, BINDING), "the owner's commit; the working tree must "
                                         "hold no other file, also no untracked one"),
    "metadata bound (G6)": Route("satisfied offline", "A", (), "approved, enforced and reviewed; the manifest names the digest of the resource policy"),
    "operation limits": Route("satisfied offline", "A", (), "approved, enforced and reviewed; a launch that names other limits is refused"),
    "standard storage boundary": Route("satisfied offline", "A", (), "decided by the researcher for TV-1 only (TV-1-P6, FR12): no additional one applies. It is stated with every "
                                       "command as `--no-standard-storage-boundary`; the checks at every storage boundary of the plan stay, and TV-5 keeps its own obligation"),
    "approval of the criteria": Route("replaced by the researcher-controlled workflow", "A", (ACCOUNTING, "clean implementation commit"), "still a decision "
                                      "before the first observation: `tv.py approve-criteria` records it with the time of that moment, without a signature"),
    PUBLISHED: Route("satisfied offline", "A", (), "all seven files have a published identity in configs/validation/tv_model_artifacts_v1.yaml: three git blob ids from the "
                     "researcher's review TV-1-P6-D1 and four SHA-256. This is the expectation; no local file was ever compared with it"),
    BINDING: Route("awaits a separate owner authorization", "A", (), "one read-only look at a Pod that exists anyway, such as the CPU Pod that receives the model: "
                   "`tv.py inspect-provider --pod ID`. A person reviews the answer and writes the binding into configs/validation/tv_provider_binding.yaml. "
                   "It needs no manifest, no GPU and no earlier run, and it comes before the commit"),
    "acquisition of model and tokenizer files": Route("awaits a separate owner authorization", "B", (), "the pinned revision as seven local files on the "
                                                      "persistent volume, before the GPU is rented: docs/TV_1_DEPLOYMENT_GUIDE.md; no command of this repository downloads weights"),
    "file identities": Route("awaits real evidence", "B", ("acquisition of model and tokenizer files",), "`tv.py verify-model`, then `tv.py prepare --model-dir "
                             "--tokenizer-dir`; both need no authorization and no GPU"),
    "real prompt lengths": Route("awaits real evidence", "B", ("file identities",), "the same `prepare`; no model is loaded"),
    "provider and price": Route("awaits a separate owner authorization", "C", (), "a quotation in which every charge is known, within the approved ceilings: "
                                "form `tv-price-quote/3` for the supervised shutdown, with who uses the volume"),
    "safeguard sources": Route("awaits a separate owner authorization", "C", ("provider and price", BINDING), "the scheduled stop, the start and the state of the Pod "
                               "through the reviewed binding, and the provisioning evidence of this allocation. A bill is optional; a source of notices does not "
                               "exist, so nothing is repeated automatically"),
    "machine and software environment": Route("awaits a separate owner authorization", "C", ("provider and price", "clean implementation commit"),
                                              "`tv.py check-environment --inspect-machine`, `tv.py check-storage` on the volume and `tv.py prepare "
                                              "--inspect-machine` on the provisioned machine. What they find stands in the manifest, not in the sources"),
    "complete execution documents": Route("awaits real evidence", "C", (
        "file identities", "real prompt lengths", "machine and software environment", "safeguard sources", "operation limits", "metadata bound (G6)",
        "standard storage boundary", "approval of the criteria"), "`prepare` writes them into one manifest; it is complete when nothing is unresolved"),
    "clear incident record": Route("satisfied offline", "A", (), "nothing was executed, so nothing is open; every later run derives it again before it starts"),
    "signed execution authorization": Route("replaced by the researcher-controlled workflow", "D", ("complete execution documents", "clear incident record"),
                                            "the owner authorizes the experiment and its cost; then `tv.py run --manifest FILE --execute`")}

# Circles that the managed order contained or suggested, and what ends each of them
CIRCLES = {
    "an observation of the environment needed an authorization whose text is that observation": "`prepare` inspects without an authority and grants none; the "
    "execution observes everything again",
    "the incident record waited for the authorization that it is a condition of": "before the first launch it is empty; afterwards every run derives it first",
    "what a rented machine shows had to be committed, and the commit had to exist before the machine": "observations stand in the manifest and in the "
    "evidence of the allocation (TV-1-P5); only the mapping of the provider is committed, and any Pod can establish it",
    "the accounting id is part of the sources that the commit identifies": "the history is created first, then named, then committed; it contains no commit",
    "figures that only the smoke can measure": "limits and bounds stand in for them; no result of the smoke is a condition of the smoke"}

# Bounds, estimates and measurements are different things (brief of TV-I2.3, 10C)
QUANTITIES: tuple[tuple[str, Kind, str], ...] = (
    ("cases, prompts, seeds, caps, planned reference work", "verified fact", "frozen plan and fixture, checked by digest"),
    ("reference work if storage closes blocks early", "enforceable bound", "every processed position as an isolated prefix; reserved and quoted, never "
     "mixed with the planned checkpoints"),
    ("metadata", "enforceable bound", "largest canonical records times largest counts, with one row in every block; the limits of the pools are checked "
     "before each write"),
    ("attempts, tokens, bytes, seconds, money", "enforceable bound", "reserved before every operation and checked during it; time is checked "
     "between forwards, never inside one"),
    ("time of one forward", "planning estimate", "a conservative estimate from the approved rate floors decides whether a forward may start: it "
     "has to fit into the time left, read again after each poll of the safeguards (R7). The guard cannot interrupt a running forward; an "
     "overrun is found when the forward has ended, and none follows. Only the independent external shutdown ends a forward that hangs"),
    ("activation bytes", "planning estimate", "raw size of the planned positions at their upper bounds"),
    ("device memory of model, cache and capture", "planning estimate", "known tensors only; workspace and allocator are not included"),
    ("throughput and duration", "measured in the smoke", "no value is required before; a floor bounds what an unknown one may cost"),
    ("peak device memory", "measured in the smoke", "before it, only the approved free memory protects the run: 64 GiB before loading, 32 GiB before "
     "each operation"),
    ("metadata bytes of real sequences", "measured in the smoke", "observed per operation beside its bound; no size of a real record is known"),
    ("overhead of synchronous capture", "measured in a later phase", "TV-3, against inference alone (H13)"),
    ("batch and context limits", "measured in a later phase", "TV-3 profiling"),
    ("equivalence of the hybrid reference (RP11)", "measured in a later phase", "calibration; the smoke uses isolated prefixes as the main method"),
    ("price, safeguards, file and machine identities, approvals", "prevents admission", "see the open items"))


# Planning items that name a measurement: what has to exist BEFORE the smoke instead of its own result (no circle)
INSTEAD = {
    "GPU time": "approved rate floors and the enforced limits of the phase; the duration itself is measured by the smoke",
    "financial cost": "the quoted price times the enforced seconds; the bill is observed during the smoke",
    "peak device memory": "the approved free memory before loading and before each operation; the peak is measured by the smoke",
    "storage metadata bound": "the computed bound of each operation and the enforced pools; the smoke measures the metadata of real sequences",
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


def researcher_checklist() -> list[dict[str, Any]]:
    """Every item for researcher-controlled execution, by step and then in an order in which it can be closed."""
    if set(RESEARCHER_ROUTES) != {n.item for n in NEEDS} | {ACCOUNTING, PUBLISHED, BINDING}:
        raise SchemaError("an open item has no classification for researcher-controlled execution")
    order = resolution_order(tuple(Need(k, r.needs, "offline", r.how, "") for k, r in RESEARCHER_ROUTES.items()))
    rows = [{"item": k, **RESEARCHER_ROUTES[k]._asdict(), "needs": list(RESEARCHER_ROUTES[k].needs)} for k in order]
    if any(RESEARCHER_ROUTES[n].step > r["step"] for r in rows for n in r["needs"]):
        raise SchemaError("an item needs something of a later step")
    return sorted(rows, key=lambda r: r["step"])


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
    refs, tokens = smoke_references(plan), sum((c.natural_prompt_tokens + c.sampled_tokens) * c.runs for c in counted)
    policy = approved_resources(m, plan, configuration)
    ops = smoke_operations(plan, policy.profile.limits)
    metadata, time = smoke_metadata(plan, policy), time_scenarios(ops, policy)
    unknown = [q for q, kind, _ in QUANTITIES if kind.startswith("measured")]
    return {
        "banner": BANNER, "document": "tv1-readiness-proposal/4", "status": STATUS, "admitted": False, "executable": False,
        "permits": [], "phase": SMOKE, "phases": PHASES,
        "identities": {"plan_sha256": plan.plan_sha256, "fixture_sha256": m.manifest_sha256, "numerical_policy_sha256": N.LIMITS.sha256,
                       "reference_policy_sha256": plan.checkpoint_policy_sha256, "procedure_sha256": PROCEDURE_SHA256,
                       "campaign_configuration_sha256": view["campaign_configuration_sha256"], "resource_policy_sha256": policy.sha256},
        "scope": {"cases": view["cases"], "prompts": view["prompts"], "partition": view["partition"], "assignments": rows},
        "bounds": {
            **view["work"], "reference_workload": {
                "at the planned checkpoints": refs["regular"]._asdict(), "conservative, blocks closed early": refs["conservative"]._asdict(),
                "conservative with one conditional retry of each": refs["conservative_with_one_retry"]._asdict()},
            "with_one_retry_each": {"sampled_tokens": 2 * view["work"]["sampled_tokens"],
                                    "reference_forwards": refs["conservative_with_one_retry"].forwards,
                                    "reference_tokens": refs["conservative_with_one_retry"].tokens, "basis": "conservative"},
            "processed_tokens_at_planned_checkpoints": tokens + refs["regular"].tokens,
            "processed_tokens_at_most": tokens + refs["conservative"].tokens,
            "raw_activation_bytes": positions * POSITION_BYTES, "bytes_per_position": POSITION_BYTES,
            "metadata_allowance_bytes": notes["storage"]["metadata_planning_allowance_bytes"], "metadata_bound_bytes": metadata["metadata_bytes"],
            "temporary_bytes": notes["storage"]["temporary_peak_bytes"], "campaign_limits": configuration.allocation.model_dump(mode="json"),
            "campaign_units": view["campaign"]["units"], "smoke_limit": policy.phase.model_dump(mode="json", exclude={"case_ids"}),
            "metadata": {k: v for k, v in metadata.items() if k != "rows"}},
        "resources": {
            "policy": policy.model_dump(mode="json"), "status": "approved limits (TV-1-P2 D1-C, D2-C; TV-1-P5 SD9, SD12, FO3); they admit nothing", "observed_later": list(OBSERVED_LATER),
            "time": time, "price": price_scenarios(ops, policy), "price_ceiling": "USD 8.00 per hour is a ceiling, no observed price; USD 10.00 for the "
            "phase is no permission to spend", "largest_operations": sorted(({"case_id": o.case_id, "seconds": o.seconds_conservative,
                "metadata_bytes": o.need.total, "storage_bytes": o.storage_bytes} for o in ops), key=lambda x: -x["metadata_bytes"])[:4],
            "sessions": "each session reserves its own seconds before it loads; time that the allocation cost before it is charged with it. All of it comes "
                        "from the primary limits of the campaign and of TV-1; a restart renews nothing",
            "protected": "time to shut down, the administrative share, and inside each reservation the bytes that record its own end and its repair",
            "partition_minor_units": {"execution": (configuration.allocation.primary.money_minor_units or 0) - shared_allowance(policy),
                                      "shared infrastructure": shared_allowance(policy), "retries": configuration.allocation.retry_reserve.money_minor_units},
            "storage_kinds": {
                "dense activation capture": f"{positions * POSITION_BYTES} bytes at most in TV-1, raw size of the planned positions",
                "temporary processing": f"{notes['storage']['temporary_peak_bytes']} bytes at the peak, beside the free space that is asked for",
                "provisioned storage": "the volume of the quotation, paid by the hour from its creation to its release, full or empty",
                "retained scientific activations": "undecided; nothing of TV-1 enters a scientific population, and no cost is derived from the capture volume",
                "metadata and evidence": f"{metadata['metadata_bytes']} bytes at most in TV-1, beside the activations"},
            "termination": "the guard cannot interrupt a running kernel; an external shutdown that does not depend on this process is required"},
        "retention": {"original activations and evidence": "A, kept; nothing is deleted automatically", "diagnostics": "B",
                      "reference states": "C, releasable only after the obligations closed and the owner accepted the verdict",
                      "recovery": "transactional store and trusted ledger; one local copy, and every case is durable before its reference starts"},
        "blockers": view["blockers"], "documents": view["documents"],
        "planning_items": [{**i.model_dump(mode="json"), "before_the_smoke": INSTEAD.get(i.item)} for i in admission_items(plan, supplement) if i.status == "open"],
        "needs": [{**by[k]._asdict(), "needs": list(by[k].needs), "position": n + 1, "state": DECIDED.get(k, "open")} for n, k in enumerate(order)],
        "researcher_controlled": {"checklist": researcher_checklist(), "steps": STEPS, "circles": CIRCLES},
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


def _resources_text(p: dict[str, Any]) -> list[str]:
    r, b = p["resources"], p["bounds"]
    t, x, a, meta = r["time"], r["policy"]["profile"], b["smoke_limit"], b["metadata"]
    g, amounts = 1 << 30, [k for k in a["primary"]["amounts"] if k != "schema_version"]
    money = t["money_minor_units"]
    return [
        "### Limits of TV-1", "", f"Resource policy `{p['identities']['resource_policy_sha256']}`, {r['status']}. Predecessor: campaign configuration "
        f"`{r['policy']['predecessor_sha256']}`, unchanged. Observed only later: {', '.join(r['observed_later'])}.", "",
        "| Limit | Primary | Retry reserve |", "|---|---|---|",
        *(f"| {k.replace('_', ' ')} | {a['primary']['amounts'][k]} | {a['retry_reserve']['amounts'][k]} |" for k in amounts),
        *(f"| {k.replace('_', ' ')} | {a['primary'][k]} | {a['retry_reserve'][k]} |" for k in ("reference_forwards", "reference_tokens", "metadata_bytes")),
        "", f"Sessions: {r['sessions']}.", "", f"Kept: {r['protected']}. {a['protected_seconds']} s and {a['administrative_bytes']} bytes.", "",
        "### Time and money at the rate floors", "", "| Group | Operations | Seconds, planned checkpoints | Seconds, conservative |", "|---|---|---|---|",
        *(f"| {k} | {v['operations']} | {v['regular']} | {v['conservative']} |" for k, v in t["groups"].items()),
        f"| all | {t['operations']} | {t['regular_seconds']} | {t['conservative_seconds']} |", "",
        f"With {t['sessions']} sessions of {x['limits']['session_seconds']} s: {t['combined_seconds']} of {t['primary_limit_seconds']} s, {t['left_seconds']} s "
        f"left, {t['left_after_protection_seconds']} s of them after the time to shut down. Largest reference operation: "
        f"{t['largest_reference_operation_seconds']} s. At the ceiling price: {money['conservative']} + {money['sessions']} + {money['protected']} cents, "
        f"before any charge of a provider beside the hours. Basis: {t['basis']}. {r['price_ceiling']}.", "",
        f"Supervised shutdown: {t['combined_seconds']} s of conservative work + {t['publication_seconds']} s to publish + {t['protected_seconds']} s planned for the "
        f"shutdown = {t['planned_seconds']} of {t['primary_limit_seconds']} s; {t['preparation_margin_seconds']} s remain for the preparation on the machine. The "
        f"scheduled stop of an unused allocation is at most {t['latest_stop_seconds']} s after its start. This is a calculation, neither a measurement nor a "
        "guarantee: nobody guarantees how long a stop takes.", "",
        f"Money of the campaign in cents: {', '.join(f'{k} {v}' for k, v in r['partition_minor_units'].items())}.", "",
        "| Storage | What is known |", "|---|---|", *(f"| {k} | {v} |" for k, v in r["storage_kinds"].items()), "",
        "| Invented tariff | Reserved, cents | Fits | Why not |", "|---|---|---|---|",
        *(f"| {q['scenario']} | {q['reserved_minor_units']} | {q['fits']} | {'; '.join(q['why_not']) or '-'} |" for q in r["price"]), "",
        "### Metadata and storage", "", "| Quantity | Needed at the bound | Limit |", "|---|---|---|",
        f"| metadata, primary | {meta['primary_needed_bytes']} | {meta['primary_limit_bytes']} |",
        f"| metadata, one retry of everything | {meta['retry_needed_bytes']} | {meta['retry_limit_bytes']} |",
        f"| storage, primary | {meta['storage']['primary_needed_bytes']} | {meta['storage']['primary_limit_bytes']} |",
        f"| storage, one retry of everything | {meta['storage']['retry_needed_bytes']} | {meta['storage']['retry_limit_bytes']} |", "",
        f"Every operation can be retried alone; the retry pool holds {meta['retries_that_fit']['of_the_largest_at_the_bound']} of the largest at once. "
        f"{meta['allowance_per_sequence']['operations_that_need_more']} of {meta['operations']} operations need more than the starting value of "
        f"{meta['allowance_per_sequence']['bytes']} bytes, because {meta['allowance_per_sequence']['why']}.", "",
        "### Machine", "", "| Condition | Before loading | Before an operation |", "|---|---|---|",
        f"| free device memory | {x['device_free_before_loading_bytes'] // g} GiB | {x['limits']['device_memory_bytes'] // g} GiB |",
        f"| free host memory | {x['host_free_before_loading_bytes'] // g} GiB | {x['limits']['host_memory_bytes'] // g} GiB |",
        f"| free workspace | {x['workspace_free_before_execution_bytes'] // g} GiB | its reservation and {x['limits']['temporary_disk_bytes'] // g} GiB |", "",
        f"Preferred, no condition: {x['preferred_host_memory_bytes'] // g} GiB of host memory. {r['termination'][0].upper()}{r['termination'][1:]}."]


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
        "sampled_tokens", "generation_sequences", "stored_positions", "processed_tokens_at_planned_checkpoints", "processed_tokens_at_most",
        "raw_activation_bytes", "temporary_bytes", "metadata_bound_bytes")),
        f"| sampled tokens with one retry of everything | {b['with_one_retry_each']['sampled_tokens']} |", "", "| Reference work | Forwards | Tokens |",
        "|---|---|---|", *(f"| {k} | {v['forwards']} | {v['tokens']} |" for k, v in b["reference_workload"].items()), "", *_resources_text(p), "",
        "| Campaign limit | Primary | Shared retry reserve |", "|---|---|---|",
        *(f"| {k.replace('_', ' ')} | {v} | {b['campaign_limits']['retry_reserve'][k]} |" for k, v in b["campaign_limits"]["primary"].items()
          if k != "schema_version")]
    out += ["", "## What is known, bounded, estimated and unknown", "", "| Quantity | Kind | Basis |", "|---|---|---|",
            *(f"| {q['quantity']} | {q['kind']} | {q['basis']} |" for q in p["quantities"])]
    rc = p["researcher_controlled"]
    out += ["", "## Checklist for researcher-controlled execution (the intended way)", "", "No enrolment, key or signature is needed. Nothing here is "
            "authorized by being listed.", ""]
    for step, what in rc["steps"].items():
        out += [f"### {step}. {what[0].upper()}{what[1:]}", "", "| Item | Status | After | How |", "|---|---|---|---|",
                *(f"| {r['item']} | {r['status']} | {'; '.join(r['needs']) or '-'} | {r['how']} |" for r in rc["checklist"] if r["step"] == step), ""]
    out += ["### Circles that no longer exist", "", *(f"- {k[0].upper()}{k[1:]}: {v}." for k, v in rc["circles"].items())]
    out += ["", "## Managed execution: open items in the order in which they can be closed", "", "| # | Item | State | After | Where | Evidence that closes it | Authority |",
            "|---|---|---|---|---|---|---|", *(f"| {n['position']} | {n['item']} | {n['state']} | {'; '.join(n['needs']) or '-'} | {n['where']} | {n['evidence']} | "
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
