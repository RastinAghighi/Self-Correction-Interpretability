"""Records of the active population and the protected sources: memberships, complete task renderings and identity classes.

Every record keeps its membership. Only the *work* on identical tasks is shared: records whose complete task-defining representation is
byte-identical and complete (D-177) form one **node**, named after its lowest record id. A record with incomplete context is a node of its own even
if its text occurs elsewhere. Equality after normalization never joins anything."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Mapping, Optional

from ...errors import SchemaError
from ..task_context import CONTEXT_FIELDS
from .scope import Inventory, jsonl, require_operation
from .state import State, StateError, batches, rows_digest

if TYPE_CHECKING:  # pragma: no cover
    from ...config.registry import Registry
    from ...data.acquisition import AcquisitionPlan

RENDERING = "task-rendering-v1"
TEXT_CONTEXT = {"hf_lemma_instruction": ("input",)}                              # context that is text of the task; digests and names of tests are not
TEXT_CONTEXT_SOURCES = ("lemma",)                                                # the sources with one of these adapters: equal task texts can have different question texts

SCHEMA = """
CREATE TABLE IF NOT EXISTS content (sha TEXT PRIMARY KEY, text TEXT NOT NULL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS record (id TEXT PRIMARY KEY, source TEXT, protected INT, collection TEXT, q TEXT, n TEXT, t TEXT, context TEXT, rendering TEXT, template TEXT,
  membership TEXT, answer_status TEXT, reliability TEXT, wording_rank INT, unit TEXT) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS node (num INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, discovery INT, protected INT, n TEXT, rendering TEXT, complete INT, members INT);
CREATE TABLE IF NOT EXISTS node_of (id TEXT PRIMARY KEY, num INT) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS node_of_num ON node_of (num);
CREATE INDEX IF NOT EXISTS node_rendering ON node (rendering);
CREATE INDEX IF NOT EXISTS record_unit ON record (unit);
CREATE INDEX IF NOT EXISTS record_rendering ON record (rendering);
"""
TABLES = {"content": "sha", "record": "id", "node": "num", "node_of": "id"}


def render_task(question: str, adapter: Optional[str], metadata: Mapping[str, Any]) -> str:
    """The complete text of the task: the wording and every context field that is text. The same string is embedded, compared lexically and verified."""
    extra = [str(metadata[k]) for k in TEXT_CONTEXT.get(adapter or "", ()) if metadata.get(k)]
    return "\n\n".join([question, *extra])


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def wording_rank(row: Mapping[str, Any], context_status: str) -> int:
    """The accepted order of the representative policy: eligible members first, then the rank of the wording. The draw follows in :mod:`.grouping`."""
    from ..question_eligibility import ELIGIBLE, Assessment, Reason, suitable_wording

    a = Assessment(row["id"], "", False, row.get("q"), row.get("q") is not None, "", row["d"], tuple(Reason(c, d) for c, d in row["r"]), row["o"], row["b"], row["f"],
                   context_status, {}, 0, None, None)
    return (10 if a.disposition != ELIGIBLE else 0) + suitable_wording(a)


def acquired_records(inventory: Inventory, registry: "Registry", plan: "AcquisitionPlan", data_root: Path, characterization: Path) -> Iterator[tuple[str, Iterator[dict]]]:
    """(unit, rows) for every file: the text comes from the acquired files, everything that was assessed before comes from the sealed parts of the
    characterization. Both are joined by place and have to describe the same record."""
    from datetime import datetime, timezone

    from ...contracts.problem import AnswerCheck, question_digest
    from ...data.acquisition import location
    from ...data.adapters import SourceUnit, get_adapter
    from ...data.eligibility import decide
    from ...data.pipeline import build_provenance
    from ...data.standardize import to_problem_record
    from ...data.store import sha256_file
    from ..characterize import Characterization
    from ..engine import load_dedup_config, normalize, record_task_context, reference_reliability, source_membership

    scope, base = inventory.scope, Path(characterization)
    default = registry.config_dir / "dedup" / "profile_v0.yaml"
    reader = Characterization(registry, plan, Path(data_root), base, default, default)                    # used for reading only; it writes in run() alone
    report = json.loads((base / "report.json").read_text(encoding="utf-8"))
    if report["result_sha256"] != scope.evidence.characterization_result_sha256:
        raise SchemaError("the characterization is not the one of the inventory")
    provenance = build_provenance(registry, plan.origin if plan.synthetic else "upstream_snapshot", "full", datetime(2026, 1, 1, tzinfo=timezone.utc))
    normalization = load_dedup_config()[0].normalization

    def parts(name: str, index: int) -> Iterator[dict]:
        n = start = 0
        while True:
            part = base / "parts" / name / f"{index:03d}-{n:05d}.jsonl"
            seal = json.loads(part.with_suffix(".json").read_text(encoding="utf-8")) if part.with_suffix(".json").is_file() else None
            if seal is None or not part.is_file() or sha256_file(part) != seal["sha256"] or seal["start"] != start:
                raise SchemaError(f"{name}: a part of the characterization is missing or was changed")
            yield from jsonl(part)
            if seal["last"]:
                return
            start, n = start + seal["rows"], n + 1

    def rows(name: str, index: int, file: Any, wanted: Optional[dict[str, str]]) -> Iterator[dict]:
        ds, item = registry.datasets[name], plan.item(name)
        path = location(Path(data_root), item, registry) / file.path
        known = {f["path"]: f["sha256"] for f in report["sources"][name]["files"]}
        if not path.is_file() or sha256_file(path) != known.get(file.path):
            raise SchemaError(f"{name}: {file.path} is missing or is not the characterized file")
        only = None if wanted is None else {int(x.rpartition("#")[2]) for x in wanted}
        assessed = parts(name, index)
        for loc, raw in reader._rows_of(ds, item, file, only=only):
            if wanted is not None and loc not in wanted:
                continue
            p = next((r for r in assessed if r["l"] == loc), None)
            if p is None or "bad" in p:
                raise SchemaError(f"{name}: the characterization has no readable entry for a row in scope")
            d = get_adapter(ds.adapter).convert(raw, SourceUnit(file.config, file.split, file.path, file.format), loc, ds)[0]
            check = AnswerCheck(status=p["ans"], method="choice_letter" if d.answer_kind == "choice" else "none", raw=d.answer)
            rec = to_problem_record(d, ds, registry, check=check, eligibility=decide(d, check, ds), provenance=provenance, origin="fixture" if plan.synthetic else "upstream_snapshot",
                                    repo_id=ds.source.repo_id)
            context = record_task_context(rec, registry)
            has = rec.question_sha256 is not None
            n = question_digest(normalize(rec.question, normalization)) if has else None
            t = context.task_sha256 if has and context.complete else None
            if (rec.problem_id, rec.question_sha256, n, t) != (p["id"], p["q"], p["n"], p["t"]):
                raise SchemaError(f"{name}: a row in scope is not the record that was characterized")
            yield make_row(source_membership(rec, registry).model_dump(mode="json"), n=n, t=t, context=context.status, text=rec.question if has else None,
                           rendering=render_task(rec.question, ds.adapter, rec.source_metadata) if has else None, answer_status=p["ans"], reliability=reference_reliability(rec),
                           rank=wording_rank(p, context.status), collection=(wanted or {}).get(loc), template=rec.template_group_id)

    collections = {r["locator"]: r["collection"] for r in inventory.rows("active.jsonl")}
    for name in (scope.active_source, *sorted(scope.protected)):
        for index, file in enumerate(sorted(plan.item(name).files, key=lambda f: f.path)):
            wanted = {k: v for k, v in collections.items() if k.rpartition("#")[0] == file.path} if name == scope.active_source else None
            yield f"{name}/{file.path}", rows(name, index, file, wanted) if wanted is None or wanted else iter(())


def make_row(membership: dict, *, n: Optional[str], t: Optional[str], context: str, text: Optional[str], rendering: Optional[str], answer_status: Optional[str], reliability: str, rank: int,
             collection: Optional[str], template: Optional[str] = None) -> dict:
    """One input row. The question text is stored once per digest and not inside the membership."""
    return {"membership": {**membership, "question_text": None}, "n": n, "t": t, "context": context, "text": text, "rendering": rendering, "answer_status": answer_status,
            "reliability": reliability, "rank": rank, "collection": collection, "template": template}


def store(state: State, inventory: Inventory, source: Iterable[tuple[str, Iterable[dict]]], log: Any = lambda m: None) -> dict:
    """Stage ``records``: one transaction per source file, then the identity classes, then the comparison with the inventory."""
    require_operation("full_retrieval", inventory)                               # every other stage needs this one
    if (state.identity.get("inventory_sha256"), state.identity.get("evidence")) != (inventory.sha256, inventory.scope.evidence_status):
        raise StateError("the state was made for another inventory")
    key = inventory.sha256
    have = set(state.units("records"))
    for unit, rows in source:
        if unit in have:
            have.discard(unit)
            continue
        with state.transaction() as db:
            for part in batches(rows):
                texts, out = {}, []
                for r in part:
                    m = r["membership"]
                    shas = []
                    for x in (r["text"], r["rendering"]):
                        if x is not None:
                            texts[text_sha(x)] = x
                            shas.append(text_sha(x))
                    if r["text"] is not None and shas[0] != m["question_sha256"]:
                        raise SchemaError(f"{unit}: a text does not have the digest of its membership")
                    out.append((m["source_record_id"], m["dataset_id"], int(m["protected"]), r["collection"], shas[0] if shas else None, r["n"], r["t"], r["context"],
                                shas[1] if shas else None, r["template"], json.dumps(m, sort_keys=True, ensure_ascii=False), r["answer_status"], r["reliability"], r["rank"], unit))
                db.executemany("INSERT OR IGNORE INTO content VALUES (?, ?)", sorted(texts.items()))
                try:
                    db.executemany("INSERT INTO record VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", out)
                except Exception as exc:
                    raise StateError(f"{unit}: a record occurs twice in the input ({exc})") from exc
            count, digest = rows_digest(_stored(state, unit))
            state.put_unit(db, "records", unit, key, count, digest)
        log(f"[v0] {unit}: {count} records")
    if have:
        raise StateError(f"records: {sorted(have)[0]} was stored before but is no part of the input")
    if not state.done("records"):
        with state.transaction() as db:
            db.execute("DELETE FROM node")
            db.execute("DELETE FROM node_of")
            db.execute("CREATE TEMP TABLE cls AS SELECT CASE WHEN context = 'complete' AND t IS NOT NULL THEN t ELSE id END AS c, id FROM record WHERE q IS NOT NULL")
            db.execute("CREATE INDEX temp.cls_c ON cls (c, id)")
            db.execute("CREATE TEMP TABLE firsts AS SELECT c, MIN(id) AS id FROM cls GROUP BY c")
            db.execute("CREATE INDEX temp.firsts_c ON firsts (c)")
            db.execute("""INSERT INTO node SELECT ROW_NUMBER() OVER (ORDER BY f.id), f.id, g.d, g.p, r.n, r.rendering, r.context = 'complete', g.members FROM firsts f JOIN record r ON r.id = f.id
                          JOIN (SELECT cls.c, MAX(1 - record.protected) AS d, MAX(record.protected) AS p, COUNT(*) AS members FROM cls JOIN record ON record.id = cls.id GROUP BY cls.c) g ON g.c = f.c""")
            db.execute("INSERT INTO node_of SELECT cls.id, node.num FROM cls JOIN firsts ON firsts.c = cls.c JOIN node ON node.id = firsts.id")
            for x in ("cls", "firsts"):
                db.execute(f"DROP TABLE temp.{x}")
        state.check_units("records", lambda u: _stored(state, u))
        audit(state, inventory)
        c = dict(zip(("nodes", "discovery_nodes", "protected_nodes", "renderings"), state.db.execute(
            "SELECT COUNT(*), SUM(discovery), SUM(protected), COUNT(DISTINCT rendering) FROM node").fetchone()))
        state.seal("records", key, {"rendering": RENDERING, **c, "records": state.db.execute("SELECT COUNT(*) FROM record").fetchone()[0],
                                    "without_text": state.db.execute("SELECT COUNT(*) FROM record WHERE q IS NULL").fetchone()[0]})
    return state.require("records", key)


def _stored(state: State, unit: str) -> Iterator[tuple]:
    return state.db.execute("SELECT * FROM record WHERE unit = ? ORDER BY id", (unit,))


def audit(state: State, inventory: Inventory) -> None:
    """The stored records are exactly those of the inventory, with the same places, digests, collections and protection."""
    inventory.check()
    db = state.db
    db.execute("CREATE TEMP TABLE want (id TEXT PRIMARY KEY, source TEXT, protected INT, collection TEXT, q TEXT, n TEXT, t TEXT) WITHOUT ROWID")
    try:
        for name, prot in (("active.jsonl", 0), ("protected.jsonl", 1)):
            for part in batches(inventory.rows(name)):
                db.executemany("INSERT INTO want VALUES (?,?,?,?,?,?,?)", ((r["id"], r["source"], prot, r.get("collection"), r["q"], r["n"], r["t"]) for r in part))
        cols = "id, source, protected, collection, q, n, t"
        for text, a, b in (("missing or different", "want", "record"), ("not in the inventory or different", "record", "want")):
            row = db.execute(f"SELECT COUNT(*), MIN(id) FROM (SELECT {cols} FROM {a} EXCEPT SELECT {cols} FROM {b})").fetchone()
            if row[0]:
                raise StateError(f"records: {row[0]} records are {text}, for example {row[1]}")
    finally:
        db.execute("DROP TABLE temp.want")
    bad = db.execute("SELECT COUNT(*) FROM record r LEFT JOIN content a ON a.sha = r.q LEFT JOIN content b ON b.sha = r.rendering LEFT JOIN node_of o ON o.id = r.id LEFT JOIN node n ON n.num = o.num "
                     "WHERE r.q IS NOT NULL AND (a.sha IS NULL OR b.sha IS NULL OR n.num IS NULL)").fetchone()[0]
    if bad or db.execute("SELECT COALESCE(SUM(members), 0) FROM node").fetchone()[0] != db.execute("SELECT COUNT(*) FROM node_of").fetchone()[0]:
        raise StateError("records: identity classes and records do not agree")
    if any(text_sha(t) != sha for sha, t in state.stream("SELECT sha, text FROM content")):
        raise StateError("records: a stored text does not have its digest")


def text_of(state: State, sha: str) -> str:
    row = state.db.execute("SELECT text FROM content WHERE sha = ?", (sha,)).fetchone()
    if row is None or text_sha(row[0]) != sha:
        raise StateError("a stored text is missing or was changed")
    return row[0]


assert set(TEXT_CONTEXT) <= set(CONTEXT_FIELDS)
