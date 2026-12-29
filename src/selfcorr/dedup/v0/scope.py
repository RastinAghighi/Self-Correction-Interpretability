"""The active Version 0 inventory (IA1-IA9, GR1-GR6): which records are processed semantically, derived from approved evidence and nothing else.

The *historical* inventory is everything the accepted characterization counted. It keeps its revisions, ids, digests and exact or normalized
overlaps, and none of it is changed here. The *active* inventory is the part of one source that

* the characterization called a preliminary candidate (the accepted frame, checked against its recorded digest),
* the approved screening did not exclude from generation (quarantined questions are among these exclusions), and
* carries none of the diagnostic codes that the revised reference-quality policy excludes,

together with every record of every protected source. Records are joined by id and nothing is recomputed. Whatever is missing, changed or
inconsistent is refused; no number is repaired and no record is replaced by another one. The result is a directory of plain files with one identity
that every later artifact is bound to. It contains research provenance and stays outside the repository."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Literal, Mapping, Optional

from pydantic import Field, model_validator

from ...config.schema import StrictModel
from ...data.store import atomic_write_json, sha256_file
from ...errors import SafetyGateError, SchemaError
from ...storage.ids import content_digest

if TYPE_CHECKING:  # pragma: no cover
    from ...config.registry import Registry
    from ...data.acquisition import AcquisitionPlan

DOCUMENT = "gd-v0-inventory/1"
FILES = ("active.jsonl", "protected.jsonl", "archived_overlap.jsonl")
SHA = r"^[0-9a-f]{64}$"
Digest = Field(pattern=SHA)


class EvidenceAnchors(StrictModel):
    """The accepted evidence by content. Another file under the same name is refused."""

    characterization_result_sha256: str = Digest
    characterization_implementation_sha256: str = Digest
    characterization_rows_sha256: str = Digest                                   # every row of work.sqlite as far as this module reads it
    audit_worksheet_sha256: str = Digest
    frame_records: int = Field(ge=1)
    frame_record_ids_sha256: str = Digest
    exclusions_header_sha256: str = Digest
    exclusions_sha256: str = Digest
    exclusions: int = Field(ge=0)
    remaining_record_ids_sha256: str = Digest
    diagnostics_sha256: str = Digest


class ActiveExpectation(StrictModel):
    minimum: int = Field(ge=1)
    maximum: int = Field(ge=1)


class V0Scope(StrictModel):
    """``configs/dedup/v0_scope.yaml``. Changing the universe or an exclusion rule after outcomes exist is a new version of the scope."""

    schema_version: Literal[1]
    scope_id: str = Field(pattern=r"^v0-discovery-universe-[0-9]+(-test)?$")
    evidence_status: Literal["genuine_upstream_files", "synthetic_fixture"]
    active_source: str
    collection_field: str = "source"
    collections: list[str] = Field(min_length=1)
    deferred: dict[str, str]
    retired: dict[str, str]
    protected: list[str] = Field(min_length=1)
    historical_rows: dict[str, int]
    excluded_diagnostic_codes: list[str]
    evidence: EvidenceAnchors
    expected_active: ActiveExpectation

    @model_validator(mode="after")
    def _disjoint(self) -> "V0Scope":
        names = [self.active_source, *self.deferred, *self.retired, *self.protected]
        if len(names) != len(set(names)):
            raise ValueError("a source has one place in the scope")
        if set(names) != set(self.historical_rows):
            raise ValueError("historical_rows names every source of the scope and no other")
        if len(set(self.collections)) != len(self.collections) or len(set(self.excluded_diagnostic_codes)) != len(self.excluded_diagnostic_codes):
            raise ValueError("a collection or code is listed twice")
        if self.expected_active.minimum > self.expected_active.maximum:
            raise ValueError("the expected range is empty")
        return self

    @property
    def synthetic(self) -> bool:
        return self.evidence_status == "synthetic_fixture"

    @property
    def archived(self) -> list[str]:
        return [*self.deferred, *self.retired]


def load_scope(path: Path) -> tuple[V0Scope, str]:
    from ...config.loader import parse_config

    s = parse_config(Path(path), V0Scope)
    return s, content_digest(s.model_dump(mode="json"))


def ids_digest(ids: Iterable[str]) -> str:
    """The convention of the accepted manifests: SHA-256 over the sorted ids, one per line."""
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def _need(ok: bool, what: str) -> None:
    if not ok:
        raise SchemaError(f"V0 inventory: {what}")


def _json(path: Path) -> dict:
    _need(path.is_file(), f"the evidence {path.name} is missing")
    try:
        out = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        out = None
    _need(isinstance(out, dict), f"the evidence {path.name} cannot be read")
    return out                                                                   # type: ignore[return-value]


def jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise SchemaError(f"{path.name}: line {n} cannot be read") from exc


def write_jsonl(path: Path, rows: Iterable[Mapping]) -> tuple[int, str]:
    h, n = hashlib.sha256(), 0
    with open(path, "wb") as fh:
        for r in rows:
            line = (json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
            fh.write(line)
            h.update(line)
            n += 1
    return n, h.hexdigest()


def _screening(scope: V0Scope, directory: Path) -> tuple[dict[str, dict], dict[str, dict], dict]:
    a = scope.evidence
    head_file, rows_file, diag_file = (directory / f for f in ("v0_generation_exclusions.json", "v0_generation_exclusions.jsonl", "v0_diagnostic_only.jsonl"))
    for f, sha in ((head_file, a.exclusions_header_sha256), (rows_file, a.exclusions_sha256), (diag_file, a.diagnostics_sha256)):
        _need(f.is_file(), f"the screening evidence {f.name} is missing")
        _need(sha256_file(f) == sha, f"{f.name} is not the approved file")
    head = _json(head_file)
    same = {"source": scope.active_source, "candidate_frame_size": a.frame_records, "candidate_frame_record_ids_sha256": a.frame_record_ids_sha256,
            "characterization_result_sha256": a.characterization_result_sha256, "audit_worksheet_sha256": a.audit_worksheet_sha256,
            "characterization_implementation_sha256": a.characterization_implementation_sha256}
    for k, v in same.items():
        _need(head.get(k) == v, f"the exclusion manifest states another {k}")
    _need(head.get("entries_sha256") == a.exclusions_sha256 and head.get("entries") == a.exclusions, "the exclusion manifest does not describe its entries")
    _need(head.get("remaining_record_ids_sha256") == a.remaining_record_ids_sha256, "the exclusion manifest states another remaining population")

    def read(f: Path) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for r in jsonl(f):
            _need(r["record_id"] not in out, f"{f.name} lists a record twice")
            _need(all(r.get(k) == v for k, v in same.items()) and r.get("revision") == head["revision"], f"{f.name}: an entry belongs to other evidence")
            out[r["record_id"]] = r
        return out

    exclusions, diagnostics = read(rows_file), read(diag_file)
    _need(len(exclusions) == a.exclusions and ids_digest(exclusions) == head["excluded_record_ids_sha256"], "the excluded records are not those of the manifest")
    for i, r in diagnostics.items():
        _need(r["also_proposed_for_exclusion"] == (i in exclusions), "exclusions and diagnostics contradict each other")
    known = {s["code"] for r in diagnostics.values() for s in r["suspicions"]}
    _need(set(scope.excluded_diagnostic_codes) <= known, f"the diagnostic evidence has no entry for {sorted(set(scope.excluded_diagnostic_codes) - known)}")
    return exclusions, diagnostics, head


def _immutable_uri(work: Path) -> str:
    """The SQLite URI of a finished evidence database that nobody writes any more. A ``#`` or ``%`` in the name of a directory is a part of the name."""
    return Path(work).resolve().as_uri() + "?mode=ro&immutable=1"


def reconcile(scope: V0Scope, characterization: Path, screening: Path, collections: Callable[[Mapping[str, set[int]]], Iterable[tuple[str, Any]]],
              out: Path, *, expect: Optional[str] = None) -> dict:
    """Write the active inventory into the new directory ``out`` and return its header. ``collections`` yields (locator, collection) for the wanted
    row numbers of each file of the active source. ``expect``: the identity that an approved earlier reconciliation had."""
    characterization, screening, out = Path(characterization), Path(screening), Path(out)
    if out.exists() and any(out.iterdir()):
        raise SafetyGateError(f"{out} is not empty; an inventory is never overwritten")
    a = scope.evidence
    report = _json(characterization / "report.json")
    _need(content_digest({k: v for k, v in report.items() if k != "result_sha256"}) == report.get("result_sha256"), "the characterization report was changed after it was written")
    _need(report["result_sha256"] == a.characterization_result_sha256, "this is another characterization")
    _need(report["identity"]["implementation_sha256"] == a.characterization_implementation_sha256, "the characterization was made by another implementation")
    _need(report["evidence"] == scope.evidence_status, f"the evidence is {report['evidence']}, the scope is for {scope.evidence_status}")
    _need(report["reconciled"] is True, "the characterization does not reconcile")
    _need(report["completeness"]["protected_inventory"]["complete"] is True, "the protected inventory is incomplete")
    _need({k for k, s in report["sources"].items() if s["kind"] == "protected"} == set(scope.protected), "the protected sources are not those of the scope")
    exclusions, diagnostics, head = _screening(scope, screening)

    work = characterization / "work.sqlite"
    _need(work.is_file(), "the evidence work.sqlite is missing")
    with closing(sqlite3.connect(_immutable_uri(work), uri=True)) as db:
        db.executescript("PRAGMA temp_store=FILE; PRAGMA cache_size=-131072;")
        try:
            seen: dict[str, list] = {}
            for ds, rid, q, bad in db.execute("SELECT ds, id, q, bad FROM rec ORDER BY rowid"):          # one sequential pass, in the order of the published rows
                c = seen.setdefault(ds, [0, 0, hashlib.sha256()])
                c[0] += 1
                c[1] += bad is not None or rid is None
                c[2].update(f"{rid} {q}\n".encode())
            _need(_rows_sha256(db) == a.characterization_rows_sha256, "the rows of work.sqlite are not the accepted ones")
            _need(db.execute("SELECT id FROM rec GROUP BY id HAVING COUNT(*) > 1 LIMIT 1").fetchone() is None, "a record id occurs twice in the historical inventory")
            _need(set(seen) == set(scope.historical_rows) == set(report["sources"]), "the historical inventory has other sources than the scope")
            history = {}
            for ds, (rows, bad, digest) in seen.items():
                _need(not bad, f"{ds}: {bad} rows could not be read")
                history[ds] = {"rows": rows, "revision": report["sources"][ds]["revision"], "ids_and_questions_sha256": digest.hexdigest(), "kind": report["sources"][ds]["kind"],
                               "state": "active_source" if ds == scope.active_source else "protected" if ds in scope.protected else
                               "deferred" if ds in scope.deferred else "retired_from_active_v0"}
            _need({k: v["rows"] for k, v in history.items()} == scope.historical_rows, "the historical inventory has other sources or row counts than the scope")
            frame = {i: (loc, file, q, n, t) for i, loc, file, q, n, t in db.execute(
                "SELECT id, loc, file, q, n, t FROM rec WHERE ds = ? AND d = 'eligible' AND tok IS NOT NULL AND n IS NOT NULL "
                "AND n NOT IN (SELECT n FROM rec WHERE prot = 1 AND n IS NOT NULL)", (scope.active_source,))}
            _need(len(frame) == a.frame_records and ids_digest(frame) == a.frame_record_ids_sha256, "the candidate frame is not the accepted one")
            for what, rows in (("exclusion", exclusions), ("diagnostic", diagnostics)):
                for i, r in rows.items():
                    _need(i in frame, f"a record of the {what} list is not in the candidate frame")
                    _need((r["locator"], r["question_sha256"]) == (frame[i][0], frame[i][2]), f"a record of the {what} list has another place or question than the inventory")
            remaining = set(frame) - set(exclusions)
            _need(ids_digest(remaining) == a.remaining_record_ids_sha256 and len(remaining) == head["remaining"], "the population after the exclusions is not the approved one")
            codes = {i: sorted({s["code"] for s in r["suspicions"]} & set(scope.excluded_diagnostic_codes)) for i, r in diagnostics.items()}
            flagged = {i: c for i, c in codes.items() if c}
            union = set(flagged) & remaining
            active = remaining - union
            _need(scope.expected_active.minimum <= len(active) <= scope.expected_active.maximum,
                  f"{len(active)} active records are outside the expected range {scope.expected_active.minimum}-{scope.expected_active.maximum}")
            by_file: dict[str, set[int]] = {}
            for i in active:
                name, _, row = frame[i][0].rpartition("#")
                _need(name == frame[i][1] and row.isdigit(), "a locator has an unknown form")
                by_file.setdefault(name, set()).add(int(row))
            wanted = {frame[i][0]: i for i in active}
            _need(len(wanted) == len(active), "two records have the same place")
            collection: dict[str, str] = {}
            for loc, name in collections(by_file):
                if loc in wanted:
                    collection[wanted[loc]] = name
            _need(set(collection) == active, f"the collection of {len(active) - len(collection)} active records could not be read")
            strange = sorted({str(c) for c in collection.values()} - set(scope.collections))
            _need(not strange, f"active records of collections outside the scope: {strange}")
            for r in (*exclusions.values(), *diagnostics.values()):
                if r["record_id"] in collection:
                    _need(collection[r["record_id"]] == r["collection"], "the screening evidence and the source file name different collections")

            out.mkdir(parents=True, exist_ok=True)
            files = {}
            files["active.jsonl"] = write_jsonl(out / "active.jsonl", ({"id": i, "source": scope.active_source, "collection": collection[i], "locator": frame[i][0], "q": frame[i][2],
                                                                        "n": frame[i][3], "t": frame[i][4]} for i in sorted(active)))
            files["protected.jsonl"] = write_jsonl(out / "protected.jsonl", ({"id": i, "source": ds, "split": split, "locator": loc, "q": q, "n": n, "t": t} for i, ds, split, loc, q, n, t in db.execute(
                "SELECT id, ds, split, loc, q, n, t FROM rec WHERE prot = 1 ORDER BY id")))
            overlap: Counter = Counter()
            files["archived_overlap.jsonl"] = write_jsonl(out / "archived_overlap.jsonl", _archived(db, active, overlap))
            seal = hashlib.sha256()
            for c in sorted(exclusions):
                seal.update(f"{c} {','.join(sorted(r['code'] for r in exclusions[c]['reasons']))}\n".encode())
        except sqlite3.DatabaseError as exc:
            raise SchemaError(f"V0 inventory: work.sqlite cannot be read ({exc})") from exc
    per_code = {c: {"listed": sum(c in x for x in codes.values()), "retained_before": sum(c in codes[i] for i in union)} for c in scope.excluded_diagnostic_codes}
    combos = Counter("+".join(flagged[i]) for i in union)
    header = {
        "document": DOCUMENT, "scope": scope.model_dump(mode="json"), "scope_sha256": content_digest(scope.model_dump(mode="json")), "evidence": scope.evidence_status,
        "historical": {"sources": history, "rows": sum(h["rows"] for h in history.values())},
        "derivation": {"candidate_frame": len(frame), "excluded_by_screening": len(exclusions), "remaining": len(remaining), "quarantined_by_researcher": sum(
            any(x["origin"] == "researcher_quarantine" or "quarantine" in x["origin"] for x in r["reasons"]) for r in exclusions.values()),
            "codes": per_code, "code_combinations": dict(sorted(combos.items())), "records_with_several_codes": sum(len(flagged[i]) > 1 for i in union),
            "union_of_codes": len(union), "active": len(active)},
        "active": {"records": len(active), "ids_sha256": ids_digest(active), "revision": history[scope.active_source]["revision"],
                   "by_collection": dict(sorted(Counter(collection.values()).items())), "by_file": {k: len(v) for k, v in sorted(by_file.items())}},
        "protected": {"records": files["protected.jsonl"][0], "sources": {k: history[k]["rows"] for k in sorted(scope.protected)}},
        "exclusions": {"screening_entries_and_reasons_sha256": seal.hexdigest(), "policy_ids_sha256": ids_digest(union)},
        "archived_overlap": {"links": files["archived_overlap.jsonl"][0], "by_kind": dict(sorted(overlap.items()))},
        "files": {k: {"rows": n, "sha256": s} for k, (n, s) in files.items()},
        "limits": ["every claim about duplicates and leakage is limited to the active and the protected records",
                   "archived discovery records were compared by exact and normalized text only; other relationships to them, also ones that would join two active questions "
                   "through an archived one, stay unknown until a later version reconciles them"]}
    header["inventory_sha256"] = content_digest(header)
    if expect is not None:
        _need(header["inventory_sha256"] == expect, "the reconciliation gives another inventory than the approved one")
    atomic_write_json(out / "inventory.json", header)
    return header


def _rows_sha256(db: sqlite3.Connection) -> str:
    h = hashlib.sha256()
    for r in db.execute("SELECT ds, prot, split, file, loc, bad, id, q, n, t, d, tok FROM rec ORDER BY rowid"):
        h.update(json.dumps(r, ensure_ascii=False).encode("utf-8") + b"\n")
    return h.hexdigest()


def evidence_rows_sha256(work: Path) -> str:
    """The value of ``characterization_rows_sha256`` for a database of a characterization, read only."""
    with closing(sqlite3.connect(_immutable_uri(work), uri=True)) as db:
        return _rows_sha256(db)


def _archived(db: sqlite3.Connection, active: set[str], count: Counter) -> Iterator[dict]:
    """Deterministic overlaps between records in scope and archived discovery records, one row per (record in scope, archived record)."""
    db.execute("CREATE TEMP TABLE scope_id (id TEXT PRIMARY KEY) WITHOUT ROWID")
    db.executemany("INSERT INTO scope_id VALUES (?)", ((i,) for i in sorted(active)))
    db.execute("CREATE TEMP TABLE scope_row AS SELECT id, q, n, t, prot FROM rec WHERE prot = 1 OR id IN (SELECT id FROM scope_id)")
    db.execute("CREATE TEMP TABLE archived AS SELECT id, ds, q, n, t FROM rec WHERE prot = 0 AND id NOT IN (SELECT id FROM scope_id)")
    # one row per archived record: with the lowest record in scope of the same key, so that thousands of repetitions stay linear
    for kind, column in (("identical_question", "q"), ("normalized_text", "n"), ("identical_complete_task", "t")):
        for key, first, members, rid, ds in db.execute(
                f"WITH k AS MATERIALIZED (SELECT {column} AS key, MIN(id) AS first, COUNT(*) AS members FROM scope_row WHERE {column} IS NOT NULL GROUP BY 1) "
                f"SELECT k.key, k.first, k.members, a.id, a.ds FROM archived a JOIN k ON k.key = a.{column} ORDER BY k.key, a.id"):
            count[kind] += 1
            yield {"kind": kind, "key": key, "in_scope_first": first, "in_scope_records": members, "archived": rid, "source": ds}


class Inventory:
    """A written inventory after all its files were compared with the header."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.header = h = _json(self.directory / "inventory.json")
        _need(h.get("document") == DOCUMENT and content_digest({k: v for k, v in h.items() if k != "inventory_sha256"}) == h.get("inventory_sha256"), "the inventory header was changed")
        self.scope = V0Scope.model_validate(h["scope"])
        self.sha256: str = h["inventory_sha256"]
        self.check()

    def check(self) -> None:
        for name in FILES:
            f = self.directory / name
            _need(f.is_file() and sha256_file(f) == self.header["files"][name]["sha256"], f"{name} is missing or was changed")

    @property
    def synthetic(self) -> bool:
        return self.scope.synthetic

    def rows(self, name: str) -> Iterator[dict]:
        return jsonl(self.directory / name)


# operation -> what it needs. Each is a permission of its own; holding one says nothing about another (BA18).
OPERATIONS: dict[str, str] = {
    "acquire_embedding_model": "download and verification of the pinned BGE-M3 files",
    "retrieval_qualification": "bounded measurements of the retrieval on real questions",
    "external_processing": "approved processing of the question texts of every involved source by the named provider",
    "verifier_qualification": "bounded verification experiments with a budget",
    "full_retrieval": "semantic and lexical search over the complete active and protected inventory",
    "full_verification": "verification of all candidate relationships",
    "provisioning": "rented hardware",
    "scientific_release": "a scientific master-pool release",
    "pilot_generation": "generation with the subject model",
}


def require_operation(name: str, inventory: Inventory) -> None:
    """Scientific operations are refused here, whatever is presented: no trusted owner identity is enrolled."""
    if name not in OPERATIONS:
        raise SafetyGateError(f"unknown operation {name!r}")
    if not inventory.synthetic:
        raise SafetyGateError(f"{name} is not authorized: {OPERATIONS[name]} needs a permission of its own by the project owner. An inventory, a plan, a finished test run or the permission of "
                              "another operation does not contain it, and this version cannot verify such a permission")


def screening_dossier(directory: Path) -> dict[str, dict]:
    """Excluded record -> its entry, for the provenance of a report. Not part of any published file."""
    return {r["record_id"]: r for r in jsonl(Path(directory) / "v0_generation_exclusions.jsonl")}


def collections_from_files(registry: "Registry", plan: "AcquisitionPlan", data_root: Path, scope: V0Scope, report: Mapping) -> Callable:
    """Reads one column of the acquired files whose digests the characterization recorded."""
    from ...data.acquisition import location

    item = plan.item(scope.active_source)
    known = {f["path"]: f["sha256"] for f in report["sources"][scope.active_source]["files"]}

    def read(wanted: Mapping[str, set[int]]) -> Iterator[tuple[str, Any]]:
        import pyarrow.parquet as pq

        for name in sorted(wanted):
            path = location(Path(data_root), item, registry) / name
            _need(path.is_file() and sha256_file(path) == known.get(name), f"the source file {name} is missing or is not the characterized one")
            row = 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=20000, columns=[scope.collection_field]):
                for v in batch.column(0).to_pylist():
                    if row in wanted[name]:
                        yield f"{name}#{row}", v
                    row += 1
    return read
