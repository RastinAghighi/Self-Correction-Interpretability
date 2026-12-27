"""Draw a few preliminary NuminaMath candidates of a finished characterization for reading (GD-D5). Offline, CPU, read-only on every input.

    python scripts/gd_candidate_audit.py --characterization DIR --data-root DIR --existing-audit DIR/audit --out NEW_DIR

The frame is every preliminary candidate of the source, one entry per record id. The draw is a simple random sample without replacement in the
order of ``dedup.sampling`` (seed of the characterization), and the same wording is never drawn twice. The worksheet holds questions: it is
private, and a directory inside a Git working tree is refused. A row is "unreviewed" unless an existing worksheet already holds a review of the
same record; that review is carried over with its origin. An existing worksheet is never overwritten. Thirty records are for reading: no error rate
follows from them. Exit codes: 0 drawn, 3 refused, 6 fewer candidates than asked for (all of them are drawn).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Iterator, Optional, Sequence

SOURCE, WANTED = "numinamath_1_5", 30
DESIGN = "candidate-audit-v1"
UNREVIEWED = {"status": "unreviewed", "reviewer": None, "reference_correct": None, "notes": None}


def _parts(out: Path, name: str) -> Iterator[tuple[str, dict]]:
    """(name of the block, row) of every block of a source. A block that is not what was written is refused; one that an earlier run with other
    blocks left behind the last block of a file is no part of the characterization."""
    from selfcorr.data.store import sha256_file
    from selfcorr.errors import SchemaError

    ended = None
    for part in sorted((out / "parts" / name).glob("*.jsonl")):
        index = part.name.split("-")[0]
        if index == ended:
            continue
        seal = json.loads(part.with_suffix(".json").read_text(encoding="utf-8"))
        if sha256_file(part) != seal["sha256"]:
            raise SchemaError(f"{part} is not what the characterization wrote")
        ended = index if seal["last"] else None
        with open(part, encoding="utf-8") as fh:
            for line in fh:
                yield part.name, json.loads(line)


def _existing(paths: Sequence[Path]) -> dict[str, dict]:
    """Rows of earlier worksheets by record id. They are only read. A review wins over an unreviewed row; two different reviews are for a person."""
    from selfcorr.errors import SafetyGateError

    out: dict[str, dict] = {}
    for d in paths:
        found = [p for p in (d / f"{SOURCE}.jsonl", d / f"{SOURCE}_candidates.jsonl") if p.is_file()]
        if not found:
            raise FileNotFoundError(f"no worksheet of {SOURCE} in {d}")
        for path in found:
            with open(path, encoding="utf-8", newline="\n") as fh:
                for r in map(json.loads, fh):
                    old, new = out.get(r["record_id"]), {"worksheet": str(path), "audit_id": r["audit_id"], "review": r["review"]}
                    if old is None or old["review"] == UNREVIEWED:
                        out[r["record_id"]] = new
                    elif new["review"] not in (UNREVIEWED, old["review"]):
                        raise SafetyGateError(f"{r['record_id']} has different reviews in {old['worksheet']} and {path}")
    return out


def draw(characterization: Path, data_root: Path, out: Path, *, existing: Sequence[Path] = (), wanted: int = WANTED, inventory: Optional[Path] = None) -> dict:
    from selfcorr.config.registry import Registry
    from selfcorr.contracts.problem import question_digest
    from selfcorr.data.acquisition import load_plan, location
    from selfcorr.data.adapters import SourceUnit, get_adapter
    from selfcorr.data.readers import iter_parquet, parquet_layout
    from selfcorr.data.store import atomic_write_json, sha256_file
    from selfcorr.dedup import sampling
    from selfcorr.dedup.characterize import implementation_sha256
    from selfcorr.dedup.question_eligibility import ELIGIBLE
    from selfcorr.errors import SafetyGateError, SchemaError
    from selfcorr.storage.ids import content_digest

    characterization, out = Path(characterization).resolve(), Path(out).resolve()
    if any((p / ".git").exists() for p in (out, *out.parents)):
        raise SafetyGateError(f"{out} is inside a Git working tree; the worksheet holds questions and stays outside")
    if out == characterization or characterization / "parts" in (out, *out.parents):
        raise SafetyGateError(f"{out} belongs to the characterization, which is only read; name a directory of its own")
    report = json.loads((characterization / "report.json").read_text(encoding="utf-8"))
    if content_digest({k: v for k, v in report.items() if k != "result_sha256"}) != report["result_sha256"]:
        raise SchemaError("the report of the characterization was changed after it was written")
    if report["identity"]["implementation_sha256"] != implementation_sha256():
        raise SafetyGateError("the characterization was made by another implementation; its candidates are not those of the present rules")
    if not report["completeness"]["protected_inventory"]["complete"]:
        raise SafetyGateError("the protected inventory is incomplete; nothing can be called a preliminary candidate")
    registry = Registry.load()
    plan = load_plan(registry, inventory)
    item, ds, about = plan.item(SOURCE), registry.datasets[SOURCE], report["sources"][SOURCE]
    if report["identity"]["inventory_sha256"] != plan.sha256:
        raise SafetyGateError("the characterization describes another inventory")
    protected = {r["n"] for k, s in report["sources"].items() if s["kind"] == "protected" for _, r in _parts(characterization, k) if r.get("n")}
    frame: dict[str, dict] = {}
    count = 0
    for block, r in _parts(characterization, SOURCE):
        if "bad" not in r and r["d"] == ELIGIBLE and r["tok"] is not None and r["n"] not in protected:
            count += 1
            frame.setdefault(r["id"], {**r, "block": block})
    if count != about["outcomes_exclusive"]["preliminary_candidate"]:
        raise SchemaError(f"{count} candidates in the blocks, {about['outcomes_exclusive']['preliminary_candidate']} in the report")
    seed, purpose = report["samples"]["seed"], f"{DESIGN}|{SOURCE}"
    chosen, seen, twice = [], set(), 0
    for i in sampling.draw_order(frame, seed=seed, purpose=purpose):
        if len(chosen) == wanted:
            break
        if frame[i]["n"] in seen:
            twice += 1
            continue
        seen.add(frame[i]["n"])
        chosen.append(i)
    # the text of the drawn rows, from the verified files
    base, raw = location(data_root, item, registry), {}
    for f in item.files:
        rows = {int(frame[i]["l"].rsplit("#", 1)[1]) for i in chosen if frame[i]["l"].rsplit("#", 1)[0] == f.path}
        if not rows:
            continue
        if sha256_file(base / f.path) != next(x["sha256"] for x in about["files"] if x["path"] == f.path):
            raise SchemaError(f"{f.path} is not the file that was characterized")
        with open(base / f.path, "rb") as fh:
            pf, layout = parquet_layout(fh)
            groups = [g.index for g in layout.row_groups if any(g.first_row <= n < g.first_row + g.num_rows for n in rows)]
            for loc, row in iter_parquet(pf, layout, f.path, row_groups=groups, columns=[c for c in layout.columns if c in about["fields_read"]], start_row=min(rows), batch_rows=1024):
                if int(loc.rsplit("#", 1)[1]) in rows:
                    raw[loc] = get_adapter(ds.adapter).convert(row, SourceUnit(f.config, f.split, f.path, f.format), loc, ds)[0], row
    known, sheet = _existing(existing), []
    for k, i in enumerate(chosen, 1):
        r = frame[i]
        draft, row = raw[r["l"]]
        if question_digest(draft.question) != r["q"]:
            raise SchemaError(f"{r['l']}: the question is not the one that was characterized")
        old = known.get(i)
        sheet.append({"audit_id": f"{SOURCE}-candidate-{k:02d}", "evidence": report["evidence"], "source": SOURCE, "revision": item.revision, "record_id": i, "locator": r["l"],
                      "collection": row.get("source"), "question": draft.question, "reference": draft.answer, "question_sha256": r["q"], "prompt_tokens": r["tok"],
                      "parser": {"status": r["ans"], "format": r["f"], "basis": r["b"], "says": "that the reference can be read, never that it is correct"},
                      "drawn_from": {"frame": len(frame), "inclusion": "simple random order without replacement"},
                      "earlier_audit": {k2: old[k2] for k2 in ("worksheet", "audit_id")} if old else None, "review": old["review"] if old else dict(UNREVIEWED)})
    content = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in sheet).encode("utf-8")
    summary = {
        "document": "gd-candidate-audit/1", "design": f"{sampling.DESIGN_VERSION}/{DESIGN}", "source": SOURCE, "seed": seed, "purpose": purpose,
        "characterization": {"result_sha256": report["result_sha256"], "implementation_sha256": report["identity"]["implementation_sha256"], "evidence": report["evidence"]},
        "frame": {"preliminary_candidates": count, "distinct_record_ids": len(frame), "record_ids_sha256": hashlib.sha256("\n".join(sorted(frame)).encode()).hexdigest()},
        "planned": wanted, "drawn": len(sheet), "shortfall": wanted - len(sheet), "skipped_as_the_same_wording": twice,
        "collections": dict(sorted(Counter(str(r["collection"]) for r in sheet).items())), "overlap_with_earlier_worksheets": sum(r["earlier_audit"] is not None for r in sheet),
        "review_status": dict(Counter(r["review"]["status"] for r in sheet)), "worksheet_sha256": hashlib.sha256(content).hexdigest(),
        "says": "for reading; no error rate and no correctness follows from it"}
    target, about_it = out / f"{SOURCE}_candidates.jsonl", out / "summary.json"
    if target.exists() or about_it.exists():
        if target.is_file() and target.read_bytes() == content and (not about_it.exists() or json.loads(about_it.read_text(encoding="utf-8")) == summary):
            atomic_write_json(about_it, summary)                                       # absent only after an interruption between the two files
            return summary
        raise SafetyGateError(f"{out} holds another or an edited worksheet. Nothing is overwritten: name a new directory")
    out.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    atomic_write_json(about_it, summary)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    from selfcorr.errors import SelfCorrError

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--characterization", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--existing-audit", type=Path, action="append", default=[], help="audit directory of an earlier characterization, only read; may be repeated")
    p.add_argument("--inventory", type=Path, help="another inventory (synthetic demonstrations)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    try:
        s = draw(a.characterization, a.data_root, a.out, existing=a.existing_audit, inventory=a.inventory)
    except (SelfCorrError, OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        print(f"refused: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3
    print(json.dumps(s, indent=1, sort_keys=True))
    return 6 if s["shortfall"] else 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    sys.exit(main())
