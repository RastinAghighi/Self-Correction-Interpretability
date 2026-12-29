"""Continuity between versions (IA14-IA16, GR31; D-183).

A new release has new canonical and group identities. What already happened to a question does not disappear with its old identity: every use is brought
down to the source records of the old question and from there to the new questions and their complete leakage groups. A use of a record that the new scope does not
contain is kept as unmatched and never dropped. Expanding the scope needs this reconciliation first; it is not decided here how conflicting roles are resolved."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Any, Iterator, Literal, Mapping, Optional, Sequence

from pydantic import Field

from ...config.schema import StrictModel
from ...errors import SafetyGateError, SchemaError
from ...storage.ids import content_digest
from .release import Release, consequences
from .scope import Inventory
from .state import State, batches



class QuestionUse(StrictModel):
    canonical_question_id: str = Field(pattern=r"^cq_[0-9a-f]{24}$")
    use: Literal["generated", "activations_collected", "training", "development", "calibration", "natural_evaluation", "balanced_evaluation", "confirmation", "judge_development",
                 "judge_acceptance", "human_annotation", "allocated"]
    reference: str = Field(min_length=1)                                         # the record that proves the use


class ExposureRecord(StrictModel):
    """What was done with the questions of one release. ``complete`` is a statement of the person who exports it from the collection history."""

    schema_version: Literal[1]
    release_id: str
    complete: bool
    uses: list[QuestionUse]


def record_uses(previous: Sequence[tuple[Release, ExposureRecord]]) -> Iterator[tuple[str, str, str, str]]:
    """(source record, use, release, reference): the uses of each release and the restrictions that it had already inherited."""
    for release, exposure in previous:
        rid = release.manifest.release_id
        if exposure.release_id != rid:
            raise SchemaError("the exposure record belongs to another release")
        if not exposure.complete:
            raise SafetyGateError(f"the exposure of {rid} is not declared complete; a new release would forget something")
        by: dict[str, list[tuple[str, str, str]]] = {}
        for u in exposure.uses:
            by.setdefault(u.canonical_question_id, []).append((u.use, rid, u.reference))
        for r in release.rows("restrictions"):
            for x in r["direct"]:
                by.setdefault(r["canonical_question_id"], []).append((x["use"], x["release_id"], x["reference"]))
            for i in r["unmatched_records"]:
                yield i["record_id"], i["use"], i["release_id"], i["reference"]
        found = set()
        for q in release.rows("canonical_questions"):
            if q["canonical_question_id"] in by:
                found.add(q["canonical_question_id"])
                for m in q["members"]:
                    for use, origin, ref in by[q["canonical_question_id"]]:
                        yield m["source_record_id"], use, origin, ref
        if unknown := set(by) - found:
            raise SchemaError(f"the exposure record names questions that {rid} does not contain, for example {sorted(unknown)[0]}")


def carry(state: State, previous: Sequence[tuple[Release, ExposureRecord]]) -> tuple[dict, list[dict]]:
    """(lineage of the manifest, one restriction per affected question). Every question of a group is restricted by a use of any of them."""
    if not previous:
        return {"previous_release_ids": [], "exposure_sha256": None, "questions_with_restrictions": 0}, []
    names = [r.manifest.release_id for r, _ in previous]
    if len(set(names)) != len(names):
        raise SchemaError("a previous release is named twice")
    known = {p for r, _ in previous for p in r.manifest.lineage.previous_release_ids}
    if missing := known - set(names):
        raise SafetyGateError(f"the predecessors {sorted(missing)} of a previous release are missing; the history has to be complete")
    state.require("groups")
    db = state.db
    db.execute("CREATE TEMP TABLE used (record TEXT, use TEXT, origin TEXT, ref TEXT, PRIMARY KEY (record, use, origin, ref)) WITHOUT ROWID")
    try:
        for part in batches(record_uses(previous)):
            db.executemany("INSERT OR IGNORE INTO used VALUES (?,?,?,?)", part)
        lost = [dict(zip(("record_id", "use", "release_id", "reference"), r)) for r in db.execute("SELECT * FROM used WHERE record NOT IN (SELECT id FROM node_of) ORDER BY 1, 2, 3, 4")]
        rows: dict[str, dict] = {}
        join = "FROM used u JOIN node_of o ON o.id = u.record JOIN component c USING (num) JOIN question q ON q.root = c.root"
        for q, g, use, origin, ref in db.execute(f"SELECT DISTINCT q.id, q.grp, u.use, u.origin, u.ref {join} ORDER BY 1, 3, 4, 5"):
            row = rows.setdefault(q, {"canonical_question_id": q, "leakage_group_id": g, "direct": [], "group_uses": [], "unmatched_records": []})
            row["direct"].append({"use": use, "release_id": origin, "reference": ref})
        for g, uses in db.execute(f"SELECT grp, json_group_array(use) FROM (SELECT DISTINCT q.grp AS grp, u.use AS use {join} ORDER BY 1, 2) GROUP BY grp").fetchall():
            for (q,) in db.execute("SELECT id FROM question WHERE grp = ? ORDER BY id", (g,)):
                row = rows.setdefault(q, {"canonical_question_id": q, "leakage_group_id": g, "direct": [], "group_uses": [], "unmatched_records": []})
                row["group_uses"] = json.loads(uses)
        for row in rows.values():
            row["forbids"], row["conflict"] = consequences({x["use"] for x in row["direct"]}, set(row["group_uses"]))
        out = [rows[k] for k in sorted(rows)]
        if lost and not out:
            raise SafetyGateError(f"{len(lost)} uses of earlier records have no record in the new scope and no place in this release; reconcile the versions first")
        if lost:
            out[0]["unmatched_records"] = lost                                   # carried with the first row, so that later versions still see them
    finally:
        db.execute("DROP TABLE temp.used")
    digest = content_digest([[r.manifest.release_id, e.model_dump(mode="json")] for r, e in sorted(previous, key=lambda x: x[0].manifest.release_id)])
    return {"previous_release_ids": sorted(names), "exposure_sha256": digest, "questions_with_restrictions": len(out)}, out


def compare(old: Release, new: Release, scratch: Optional[Path] = None) -> dict:
    """What became of the questions of the old release: unchanged, changed, merged, split or outside the new scope. Decides nothing."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="gdlin-", dir=scratch) as tmp, closing(sqlite3.connect(str(Path(tmp) / "l.sqlite"), isolation_level=None)) as db:
        db.executescript("PRAGMA journal_mode=OFF; CREATE TABLE a (record TEXT PRIMARY KEY, q TEXT) WITHOUT ROWID; CREATE TABLE b (record TEXT PRIMARY KEY, q TEXT) WITHOUT ROWID; BEGIN;")
        for t, r in (("a", old), ("b", new)):
            for part in batches((m["source_record_id"], q["canonical_question_id"]) for q in r.rows("canonical_questions") for m in q["members"]):
                db.executemany(f"INSERT INTO {t} VALUES (?,?)", part)
        db.execute("COMMIT")
        one = lambda sql: db.execute(sql).fetchone()[0]                          # noqa: E731
        return {"old": old.manifest.release_id, "new": new.manifest.release_id, "unchanged": one("SELECT COUNT(*) FROM (SELECT DISTINCT q FROM a INTERSECT SELECT DISTINCT q FROM b)"),
                "split": one("SELECT COUNT(*) FROM (SELECT a.q FROM a JOIN b USING (record) GROUP BY a.q HAVING COUNT(DISTINCT b.q) > 1)"),
                "merged_into": one("SELECT COUNT(*) FROM (SELECT b.q FROM a JOIN b USING (record) GROUP BY b.q HAVING COUNT(DISTINCT a.q) > 1)"),
                "records_only_in_old": one("SELECT COUNT(*) FROM a WHERE record NOT IN (SELECT record FROM b)"), "records_only_in_new": one("SELECT COUNT(*) FROM b WHERE record NOT IN (SELECT record FROM a)")}


def expansion_plan(old: Inventory, new: Inventory) -> dict:
    """What an expansion of the scope can reuse and what it has to reconcile (IA14). Reuse itself is decided by content keys, never by this list."""
    a = {r["id"]: r["q"] for name in ("active.jsonl", "protected.jsonl") for r in old.rows(name)}
    c: Counter[str] = Counter()
    for name in ("active.jsonl", "protected.jsonl"):
        for r in new.rows(name):
            c["records_added" if r["id"] not in a else "records_kept" if a[r["id"]] == r["q"] else "records_changed"] += 1
    c["records_removed"] = len(a) - c["records_kept"] - c["records_changed"]
    kinds: Mapping[str, Any] = old.header["archived_overlap"]["by_kind"]
    return {"old": old.sha256, "new": new.sha256, "counts": dict(sorted(c.items())), "known_overlaps_with_archived_records": dict(kinds),
            "required_before_release": ["the exposure record of every earlier release", "a new search of all added records against all others, both directions with protected records",
                                        "verification of every new pair; stored answers apply only under identical keys"], "authorizes": []}
