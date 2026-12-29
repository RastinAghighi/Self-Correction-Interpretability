"""The V0 workflow on synthetic files, every step a process of its own (test-only). Nothing is downloaded, sent or approved.

The files have the layouts of the real sources, the screening evidence has the form of GD-P3, the vectors are scripted and the provider is a directory."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Any, Optional

import yaml

from ..data.store import atomic_write_json, sha256_file
from ..dedup.v0.scope import evidence_rows_sha256, ids_digest, write_jsonl
from ..errors import SchemaError
from . import v0_world as W
from .acquisition_world import CSV, _n, in_gib, world_rows, write_world

CODES = ("E1_reference_with_gaps", "E2_reference_is_an_option_letter", "C6_missing_attachment")
CROWD, UNSURE, CONTRADICTED, REFUSED, GARBLED = 90, "5.0|5.1", "10.0|10.1", "10.0|10.2", "15.0|15.1"
STAMP = ("--created-at", "2026-12-28T00:00:00+00:00")


def content() -> dict[str, dict[str, list[dict]]]:
    out = world_rows(60)
    cols = ("cn_k12", "olympiads", "aops_forum", "cn_contest")
    rows = []
    for f in range(40):
        for m in range(3 if f % 5 == 0 else 1):
            rows.append(_n(W.question(f, m), str(f + m), source=cols[f % 4]))
            if (f + m) % 7 == 0:
                rows.append(_n(W.question(f, m, 1), str(f + m), source=cols[(f + 1) % 4]))
    rows += [_n(W.question(CROWD, m), str(m), source="olympiads") for m in range(14)]                # more neighbors than the capacity
    out["numinamath_1_5"] = {f"data/train-0000{k}-of-00003.parquet": rows[k::3] for k in range(3)}
    out["deepmath_103k"]["data/train-00000-of-00002.parquet"] += [{**out["deepmath_103k"]["data/train-00000-of-00002.parquet"][0], "question": W.question(f, 0), "final_answer": str(f)} for f in (1, 2, 3)]
    out["deepscaler_difficulty"][CSV].pop()                                      # its row number is taken: an id that occurs twice stops the reconciliation
    out["gsm8k"]["main/train-00000-of-00001.parquet"] += [{"question": W.question(f, m, w), "answer": f"#### {f + m}"} for f, m, w in ((7, 0, 2), (20, 9, 0), (300, 0, 0), (301, 0, 0))]
    out["math500"]["test.jsonl"] += [{"problem": W.question(f, m), "solution": "...", "answer": str(f + m), "subject": "Algebra", "level": 1, "unique_id": f"test/algebra/v0-{f}.json"} for f, m in ((302, 0), (303, 0))]
    return out


def screening(characterization: Path, out: Path) -> dict:
    """Synthetic manifests in the form of GD-P3 for a synthetic characterization, and the scope that names them. Returns the scope as data."""
    out.mkdir(parents=True)
    report = json.loads((characterization / "report.json").read_text(encoding="utf-8"))
    with closing(sqlite3.connect(characterization / "work.sqlite")) as db:
        frame = {i: (loc, q) for i, loc, q in db.execute("SELECT id, loc, q FROM rec WHERE ds = ? AND d = 'eligible' AND tok IS NOT NULL AND n IS NOT NULL "
                                                        "AND n NOT IN (SELECT n FROM rec WHERE prot = 1 AND n IS NOT NULL) ORDER BY id", (W.ACTIVE,))}
    texts = {hashlib.sha256(r["problem"].encode()).hexdigest(): r for part in content()[W.ACTIVE].values() for r in part}
    lone = [i for i, (_, q) in frame.items() if (m := W.TAG.search(texts[q]["problem"].lower())) and int(m.group(1)) % 5 and int(m.group(1)) != CROWD]
    ids = ids_digest(frame)
    same = {"source": W.ACTIVE, "candidate_frame_size": len(frame), "candidate_frame_record_ids_sha256": ids, "characterization_result_sha256": report["result_sha256"],
            "audit_worksheet_sha256": hashlib.sha256(b"synthetic worksheet").hexdigest(), "characterization_implementation_sha256": report["identity"]["implementation_sha256"]}
    revision = report["sources"][W.ACTIVE]["revision"]
    entry = lambda i: {**same, "revision": revision, "record_id": i, "locator": frame[i][0], "question_sha256": frame[i][1], "collection": texts[frame[i][1]]["source"]}  # noqa: E731
    excluded = {lone[0]: "screen", lone[1]: "screen", lone[2]: "researcher_quarantine"}
    codes = {lone[2]: [CODES[0]], lone[3]: [CODES[0]], lone[4]: [CODES[1], CODES[2]], lone[5]: ["C1_other_doubt"]}
    n, sha = write_jsonl(out / "v0_generation_exclusions.jsonl", ({**entry(i), "reasons": [{"code": "synthetic", "origin": o}]} for i, o in sorted(excluded.items())))
    _, diagnostics = write_jsonl(out / "v0_diagnostic_only.jsonl", ({**entry(i), "suspicions": [{"code": c} for c in cs], "also_proposed_for_exclusion": i in excluded} for i, cs in sorted(codes.items())))
    left = set(frame) - set(excluded)
    atomic_write_json(out / "v0_generation_exclusions.json", {**same, "revision": revision, "entries": n, "entries_sha256": sha, "excluded_record_ids_sha256": ids_digest(excluded),
                                                               "remaining": len(left), "remaining_record_ids_sha256": ids_digest(left)})
    active = len(left) - 2
    return {"schema_version": 1, "scope_id": "v0-discovery-universe-1-test", "evidence_status": "synthetic_fixture", "active_source": W.ACTIVE, "collections": sorted({r["source"] for r in texts.values()}),
            "deferred": {"deepmath_103k": "synthetic"}, "retired": {"deepscaler_difficulty": "synthetic"}, "protected": sorted(k for k, s in report["sources"].items() if s["kind"] == "protected"),
            "historical_rows": {k: s["rows"] for k, s in report["sources"].items()}, "excluded_diagnostic_codes": list(CODES), "evidence": {
                **{k: v for k, v in same.items() if k.startswith(("characterization", "audit"))}, "characterization_rows_sha256": evidence_rows_sha256(characterization / "work.sqlite"), "frame_records": len(frame), "frame_record_ids_sha256": ids,
                "exclusions_header_sha256": sha256_file(out / "v0_generation_exclusions.json"), "exclusions_sha256": sha, "exclusions": n, "remaining_record_ids_sha256": ids_digest(left),
                "diagnostics_sha256": diagnostics}, "expected_active": {"minimum": active, "maximum": active}}


def settings(out: Path) -> None:
    write = lambda name, d: (out / name).write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8", newline="\n")  # noqa: E731
    verification = {**W.config().model_dump(mode="json")["verification"], "max_attempts": 2}
    cfg = W.config(verification=verification, embedding={"max_input_tokens": 400}, search={"query_block": 16, "reference_block": 20})
    write("pipeline.yaml", cfg.model_dump(mode="json"))
    write("wider.yaml", {**cfg.model_dump(mode="json"), "retrieval": {**cfg.model_dump(mode="json")["retrieval"], "selected": {"top_k": 25, "threshold": 0.75}}})
    from ..config.registry import Registry

    datasets = Registry.load().datasets
    approved = {"status": "approved", "basis": "synthetic decision", "providers": ["fake"], "expires": "2099-01-01"}
    everything = {s: {**approved, "revision": datasets[s].source.revision} for s in (W.ACTIVE, "gsm8k", "humanevalplus", "lemma", "math500", "matharena_final_answer", "omni_math")}
    write("permissions.yaml", {"schema_version": 1, "policy_id": "test", "config_status": "test", "sources": everything})
    write("no_permissions.yaml", {"schema_version": 1, "policy_id": "test-none", "config_status": "test", "sources": {s: {"status": "unresolved"} for s in everything}})


def script(provider: Path, **more: Any) -> None:
    """The scripted answers: one pair stays open for everybody, one is contradicted by the escalation, one is refused twice and one garbled twice by the primary."""
    W.FakeProvider(provider).set(script={
        "fake-small": {UNSURE: W.UNSURE, CONTRADICTED: W.answer("not_equivalent", "uncertain", [], "insufficient_information"), REFUSED: {"refusal": "synthetic"}, GARBLED: "{\"equivalence\": \"equi"},
        "fake-middle": {UNSURE: W.UNSURE, CONTRADICTED: W.SAME}, "fake-large": {UNSURE: W.UNSURE}}, **more)


class Steps:
    def __init__(self, out: Path):
        self.out, self.done = out, []                                            # type: ignore[var-annotated]
        self.env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                    "PYTHONPATH": os.pathsep.join([str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH", "")])}
        (out / "steps").mkdir()
        (out / "empty").mkdir()

    def __call__(self, name: str, *argv: Any, want: int = 0, log: str = "", v0: bool = True) -> dict:
        print(f"[demonstrate] {name}", file=sys.stderr, flush=True)
        start = time.perf_counter()
        p = subprocess.run([sys.executable, "-m", "selfcorr", "dedup", *(["v0"] if v0 else []), *map(str, argv), "--json"], cwd=self.out / "empty", env=self.env, capture_output=True, text=True,
                           encoding="utf-8", stdin=subprocess.DEVNULL)
        stem = self.out / "steps" / f"{len(self.done):02d}-{name.replace(' ', '_')}"
        stem.with_suffix(".out.json").write_text(p.stdout, encoding="utf-8", newline="\n")
        stem.with_suffix(".log.txt").write_text(p.stderr, encoding="utf-8", newline="\n")
        self.done.append({"step": name, "exit_code": p.returncode, "seconds": round(time.perf_counter() - start, 2)})
        if p.returncode != want or log not in p.stderr:
            raise SchemaError(f"step {name!r}: exit code {p.returncode}, expected {want} {log!r}:\n{p.stderr[-2500:]}")
        return json.loads(p.stdout) if p.stdout.strip().startswith("{") else {}


def evidence(out: Path) -> dict:
    """Acquire and characterize the synthetic files with the accepted commands, then reconcile the inventory."""
    step = Steps(out)
    world = write_world(out / "w", content=content())
    data, char = out / "d", out / "c"
    synthetic = ("--inventory", world / "inventory.yaml", "--data-root", data)
    step("acquire", "acquire", *synthetic, "--fixtures", world / "hub", "--authorize-download", "--max-total-download-gb", in_gib(1 << 30), v0=False)
    p = step("characterize", "characterize", *synthetic, "--out", char, v0=False)
    scope = screening(char, out / "s")
    (out / "scope.yaml").write_text(yaml.safe_dump(scope, sort_keys=False), encoding="utf-8", newline="\n")
    settings(out)
    files = ("--characterization", char, "--data-root", data, "--acquisition-inventory", world / "inventory.yaml")
    inventory = step("inventory", "inventory", "--scope", out / "scope.yaml", *files, "--screening", out / "s", "--out", out / "i")
    return {"step": step, "files": files, "inventory": inventory, "characterization": p}


def _verification(step: Steps, tag: str, base: tuple, ev: tuple, provider: Path) -> None:
    """The plain course: every verifier until nothing is open for it."""
    fixture = ("--fixture-provider", provider)
    for verifier in ("small", "small", "middle", "large"):
        for m in step(f"{tag} prepare {verifier}", "prepare", *base, *ev, "--verifier", verifier)["manifests"]:
            batch = step(f"{tag} submit", "submit", *base, *ev, *fixture, "--manifest", m, "--authorize-synthetic-test")["id"]
            W.FakeProvider(provider).finish()
            step(f"{tag} inspect", "inspect", *base, *ev, *fixture)
            step(f"{tag} import", "import", *base, *ev, *fixture, "--batch", batch)


def demonstrate(out: Path) -> dict:
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise SchemaError(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    e = evidence(out)
    step, inv = e["step"], out / "i"
    again = step("inventory again, approved identity", "inventory", "--scope", out / "scope.yaml", *e["files"], "--screening", out / "s", "--out", out / "i2", "--expect", e["inventory"]["inventory_sha256"])
    planned = step("plan with the draft settings", "plan", "--inventory", inv)
    step("draft settings do not run", "records", "--run", out / "no", "--inventory", inv, *e["files"], want=3, log="draft configuration")

    a = ("--run", out / "a", "--inventory", inv, "--config", out / "pipeline.yaml")
    records = step("records", "records", *a, *e["files"])
    step("real embedding refused", "embed", *a, want=3, log="not authorized")
    step("embed, stopped", "embed", *a, "--fixture-embedder", "--stop-after", 1, want=6)
    step("embed, continued", "embed", *a, "--fixture-embedder")
    step("search, stopped", "search", *a, "--stop-after", 2, want=6)
    search = step("search, continued", "search", *a)
    recovery = step("recovery of crowded neighborhoods", "recover", *a)
    lexical = step("lexical", "lexical", *a)
    pairs = step("pairs", "pairs", *a)

    ev = ("--evidence", out / "ev", "--campaign", "demo-1", "--permissions", out / "permissions.yaml")
    prov = out / "provider"
    fixture = ("--fixture-provider", prov)
    script(prov, order=1)
    nothing = step("external processing not permitted", "prepare", *a, "--evidence", out / "ev0", "--campaign", "demo-0", "--permissions", out / "no_permissions.yaml", "--verifier", "small")
    first = step("prepare", "prepare", *a, *ev, "--verifier", "small")["manifests"]
    step("real submission refused", "submit", *a, *ev, "--manifest", first[0], want=3, log="no provider can be contacted")
    step("submission without permission", "submit", *a, *ev, *fixture, "--manifest", first[0], want=3, log="not authorized")
    provider = W.FakeProvider(prov)
    provider.set(lose_acknowledgement=1)
    step("submission without acknowledgement", "submit", *a, *ev, *fixture, "--manifest", first[0], "--authorize-synthetic-test", want=3, log="unknown whether the batch exists")
    step("no second submission", "submit", *a, *ev, *fixture, "--manifest", first[0], "--authorize-synthetic-test", want=3, log="reconcile it")
    found = step("reconcile", "reconcile", *a, *ev, *fixture, "--manifest", first[0])
    batches = [found["found"][0]] + [step("submit", "submit", *a, *ev, *fixture, "--manifest", m, "--authorize-synthetic-test")["id"] for m in first[1:]]
    provider.set(answer_share=0.6)                                               # the window ends before everything was answered
    provider.finish()
    step("inspect", "inspect", *a, *ev, *fixture)
    step("import, stopped", "import", *a, *ev, *fixture, "--batch", batches[0], "--stop-after", 3, want=6)
    partial: Counter = Counter()
    for b in batches:
        partial.update(step("import, continued", "import", *a, *ev, *fixture, "--batch", b)["counts"])
    provider.set(answer_share=1.0)
    unfinished = step("unfinished work", "resolve", *a, *ev)
    step("groups of unfinished work", "group", *a, *STAMP)
    blocked = step("blockers of unfinished work", "blockers", *a)["blockers"]
    step("unfinished work gives no release", "release", *a, "--to", out / "r", *STAMP, want=3, log="not processed to the end")
    _verification(step, "retry", a, ev, prov)
    outcomes = step("resolve", "resolve", *a, *ev)
    groups = step("group", "group", *a, *STAMP)
    ra = step("release", "release", *a, "--to", out / "ra", *STAMP)
    step("verify", "verify", *a)
    checked = step("validate", "validate", ra["path"], "--inventory", inv)
    step("scientific use refused", "validate", ra["path"], "--require-scientific", want=3, log="scientific use is refused")

    b = ("--run", out / "b", "--inventory", inv, "--config", out / "pipeline.yaml")
    evb = ("--evidence", out / "evb", *ev[2:])
    script(out / "provider_b", order=2)
    step("second run records", "records", *b, *e["files"])
    reused = step("second run embed, reused", "embed", *b, "--fixture-embedder", "--reuse", out / "a" / "vectors")
    for name in ("search", "recover", "lexical", "pairs"):
        step(f"second run {name}", name, *b)
    _verification(step, "second run", b, evb, out / "provider_b")
    step("second run resolve", "resolve", *b, *evb)
    step("second run group", "group", *b, "--created-at", "2027-01-01T00:00:00+00:00")
    rb = step("second run release", "release", *b, "--to", out / "rb", "--created-at", "2027-01-01T00:00:00+00:00")

    c = ("--run", out / "b", "--inventory", inv, "--config", out / "wider.yaml")                       # the same run directory with other retrieval settings
    step("wider search", "search", *c)
    for name in ("recover", "lexical", "pairs"):
        step(f"wider {name}", name, *c)
    kept = step("answers are used again", "requests", *c, *evb)["pairs"]
    other = step("another campaign asks again", "requests", *c, *evb[:3], "demo-2", *evb[4:])["pairs"]
    _verification(step, "wider", c, evb, out / "provider_b")
    step("wider resolve", "resolve", *c, *evb)
    step("wider group", "group", *c, *STAMP)
    question = json.loads((Path(ra["path"]) / "retained.jsonl").read_text(encoding="utf-8").splitlines()[0])["canonical_question_id"]
    atomic_write_json(out / "exposure.json", {"schema_version": 1, "release_id": ra["release_id"], "complete": True, "uses": [{"canonical_question_id": question, "use": "generated", "reference": "synthetic"}]})
    rc = step("wider release", "release", *c, "--to", out / "rc", *STAMP, "--previous", f"{ra['path']}={out / 'exposure.json'}")
    versions = step("compare", "compare", ra["path"], rc["path"])
    pilot = step("pilot design", "pilot", rc["path"], "--inventory", inv, "--questions", 10, "--draw")
    (out / "empty").rmdir()

    names = ("canonical_questions.jsonl", "relationships.jsonl", "leakage_groups.jsonl", "retained.jsonl", "exclusions.jsonl")
    d = groups["status"]
    rows = [json.loads(x) for x in (Path(ra["path"]) / "exclusions.jsonl").read_text(encoding="utf-8").splitlines()]
    checks = {
        "the reconciliation can be repeated": again["inventory_sha256"] == e["inventory"]["inventory_sha256"], "every record of the inventory was stored": records["records"] == e["inventory"]["active"]["records"] + e["inventory"]["protected"]["records"],
        "draft settings leave decisions open": bool(planned["open_decisions"]) and all(v["state"] == "synthetic test only" for v in planned["permissions"].values()),
        "crowded neighborhoods were completed": recovery["neighbors_recovered"] > 0, "nothing is prepared without permission": not nothing["manifests"] and nothing["counts"].get("external_processing_not_permitted", 0) > 0,
        "the lost acknowledgement gave one batch": len(found["found"]) == 1 and found["duplicate_submissions"] == 0, "the expired batches left requests open": partial["without_result"] > 0,
        "unfinished work was refused": bool(blocked) and unfinished["outcomes"].get("unverified", 0) > 0, "unresolved and contradicted pairs stay open": outcomes["outcomes"].get("uncertain", 0) == 2,
        "open questions and their groups are excluded": d.get("pending_review", 0) > 0 and any("conservative_exclusion" in t for r in rows for t in r["reasons"]),
        "protected questions exclude their groups": any("protected_leakage_group" in t for r in rows for t in r["reasons"]), "vectors were used again": reused["reused"] == reused["inputs"],
        "the published release was checked against its inventory": checked["compared_with_inventory"], "interrupted, resumed and reordered runs give the same release": ra["release_id"] == rb["release_id"]
        and all(sha_without_provenance(Path(ra["path"]) / n) == sha_without_provenance(Path(rb["path"]) / n) for n in names),
        "stored answers were used again": kept.get("decided", 0) > 0, "another campaign uses none of them": "decided" not in other, "earlier use survives in the new version": rc["lineage"]["questions_with_restrictions"] > 0,
        "the pilot leaves used questions out": question not in pilot["questions"], "nothing is approved": not ra["scientifically_approved"] and not ra["scientifically_qualified"]}
    if not all(checks.values()):
        raise SchemaError(f"the demonstration does not show what it claims: {[k for k, v in checks.items() if not v]}")
    result = {"document": "gd-i2-demonstration/1", "evidence": "synthetic_fixture", "steps": step.done, "checks": checks, "inventory": e["inventory"], "search": search, "recovery": recovery, "lexical": lexical, "pairs": pairs,
              "verdicts": outcomes["outcomes"], "spending": outcomes["spending"], "groups": groups, "release": {k: v for k, v in ra.items() if k != "path"}, "versions": versions,
              "note": "invented questions, scripted vectors and scripted answers: no number describes real data, a real model or a real provider"}
    result["inventory"] = {k: v for k, v in result["inventory"].items() if k != "path"}
    atomic_write_json(out / "demonstration.json", result)
    return result


def sha_without_provenance(path: Path, skip: Optional[str] = "provenance") -> str:
    h = hashlib.sha256()
    for line in path.read_text(encoding="utf-8").splitlines():
        h.update(json.dumps({k: v for k, v in json.loads(line).items() if k != skip}, sort_keys=True).encode() + b"\n")
    return h.hexdigest()
