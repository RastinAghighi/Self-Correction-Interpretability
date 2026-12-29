"""Construction, publication and validated loading of releases with accounted unresolved relationships (GR14-GR32).

Every file is written and read as a stream of lines in the order of their ids. The validator trusts nothing of the run: it loads the published files into a
temporary database of its own and derives coverage, connectivity, the closure and all counts again. It runs on the staged files, once more after
publication, and on every later read. The strict loader of the earlier contract (:func:`selfcorr.dedup.release.load_release`) is unchanged, and neither accepts
the other's releases.

**What the files can show.** Each row of a gap or of an unresolved relationship is judged by its content: the scope follows from channel, reason and protection, the outcome and
the reason follow from the attempts, and the attempts have to reach the end of the chain of verifiers. A label that says something else is refused. **What they cannot show:** an
omission that was made everywhere (a gap, a pair or a use that no file mentions), an attempt that was invented together with its verdict, further attempts that a verifier
without a usable answer still had, or a permission that was in fact given. That needs the sealed run and its evidence, whose digests the manifest names. Digests that fit each other show that files belong together, not who made them."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing, nullcontext
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import Any, Callable, ContextManager, Iterable, Iterator, Mapping, Optional, Sequence

from ...contracts.pool import CanonicalQuestion, LeakageGroup, QuestionRelationship, SourceInventoryEntry
from ...contracts.scoped_release import POPULATIONS, PROCESSING_STAGES, ScopedReleaseManifest, scoped_release_id
from ...data.store import atomic_write_json, sha256_file
from ...errors import SafetyGateError, SchemaError
from ..master_pool import DEFAULT_GROUPING_METHOD, IDENTITY_RULE, PLACEHOLDER_RELEASE
from ..release import INDEX_FILE, MANIFEST_FILE, STAGING_SUFFIX, ReleaseConflictError, ReleaseValidationError
from ..relationships import CONTRADICTORY, RelationshipVerdict
from .candidates import GAP_SCOPE
from .config import SystematicFailure, V0PipelineConfig, open_decisions
from .grouping import EXCLUSION, GROUPING, IntUnion, _content, identity_relationship
from .processing import BLOCKED, DEFERRED, DISAGREEMENT, FORBIDDEN, NOT_PROCESSED, RETRYABLE, _contradict, strict_json
from .records import TEXT_CONTEXT_SOURCES
from .scope import Inventory
from .state import State, StateError, batches

RELEASE = "gd-v0-release-v1"
INDEX_SCHEMA = "scoped_dedup_release_files"
FILE = {p: f"{p}.jsonl" for p in POPULATIONS}
DIAGNOSTICS = "diagnostics.json"
OPEN = ("pending_review", "quarantined")
SETTLED = ("no_reference", "single_claim", "verified_agreement", "independently_resolved")


# -- earlier uses of a question (D-183) -----------------------------------------------------------------------------------------------------------------

USES = frozenset({"generated", "activations_collected", "training", "development", "calibration", "natural_evaluation", "balanced_evaluation", "confirmation", "judge_development",
                  "judge_acceptance", "human_annotation", "allocated"})
EVALUATION = {"natural_evaluation", "balanced_evaluation", "confirmation", "judge_acceptance"}
FITTED = {"training", "development", "calibration", "judge_development"}


def consequences(mine: set[str], group: set[str]) -> tuple[list[str], bool]:
    """(what is forbidden, conflict) from the uses of a question and of its whole group. A conflict of earlier roles in one new group is for a person to decide."""
    return (sorted({*(["new_generation"] if "generated" in mine else []), *(["fitting"] if group & EVALUATION else []), *(["independent_evaluation"] if group & FITTED else [])}),
            bool(group & EVALUATION and group & FITTED))


def _uses(d: dict, earlier: set[str]) -> dict:
    """The form of the uses in one row of restrictions, and what follows from them alone."""
    for name, more in (("direct", ()), ("unmatched_records", ("record_id",))):
        if any(not isinstance(x, dict) or set(x) != {"use", "release_id", "reference", *more} or not all(isinstance(v, str) and v for v in x.values()) or x["use"] not in USES or x["release_id"] not in earlier
               for x in d[name]):
            raise SchemaError("restrictions: an earlier use has another form than the contract or names a release that is no predecessor")
    if not d["group_uses"] and not d["unmatched_records"] or not all(isinstance(x, str) for x in d["group_uses"]) or \
            (d["forbids"], d["conflict"]) != consequences({x["use"] for x in d["direct"]}, set(d["group_uses"])):
        raise SchemaError("restrictions: a row does not say what follows from its uses")
    return d


# -- what refuses the whole release -------------------------------------------------------------------------------------------------------------------


def global_blockers(state: State, inventory: Inventory, failure: Optional[SystematicFailure]) -> list[str]:
    """Problems that no exclusion of single questions can contain (GR17)."""
    db, out = state.db, []
    state.require("groups")
    inventory.check()
    n = db.execute("SELECT COUNT(*) FROM record WHERE protected AND q IS NULL").fetchone()[0]
    if n:
        out.append(f"{n} protected records have no question text and could not be compared")
    have = dict(db.execute("SELECT source, COUNT(*) FROM record WHERE protected GROUP BY source").fetchall())
    if have != inventory.header["protected"]["sources"]:
        out.append("the protected sources are incomplete")
    for ch, why, k in db.execute("SELECT channel, reason, COUNT(*) FROM gap WHERE scope = 'global' GROUP BY channel, reason ORDER BY 1, 2"):
        out.append(f"{k} protected questions: {ch} {why}; every discovery question could overlap with them")
    n = db.execute("SELECT COUNT(*) FROM verdict WHERE reason LIKE ? || ':%'", (NOT_PROCESSED,)).fetchone()[0]
    if n:
        out.append(f"{n} required relationships were not processed to the end; unfinished work is no localized uncertainty")
    required, unresolved = db.execute("SELECT COUNT(*), COALESCE(SUM(v.outcome != 'verified'), 0) FROM verdict v JOIN pair p USING (a, b) WHERE p.required AND p.blocked IS NULL").fetchone()
    if failure is None:
        out.append("no limit separates local unresolved relationships from a failure of the verifier: the extent of the uncertainty is undefined")
    elif required >= failure.min_pairs and unresolved / required > failure.max_unresolved_fraction:
        out.append(f"systematic verifier failure: {unresolved} of {required} required relationships are unresolved, more than the share {failure.max_unresolved_fraction}")
    return out


# -- construction ------------------------------------------------------------------------------------------------------------------------------------------


def _canonical(d: Mapping) -> str:
    """The text of :func:`selfcorr.storage.ids.canonical_json` for content that came out of a JSON parser or a validated record."""
    return json.dumps(d, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _strip(d: Mapping) -> dict:
    return {k: v for k, v in d.items() if k not in ("provenance", "dedup_release_id")}


class _Writer:
    """Lines with a placeholder for the release id, the content digest without it, then the final file."""

    def __init__(self, folder: Path):
        self.folder, self.populations = folder, {}

    def write(self, name: str, rows: Iterable[Mapping]) -> None:
        h, n = hashlib.sha256(), 0
        with open(self.folder / (FILE[name] + ".draft"), "w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                h.update(_canonical(_strip(r)).encode("utf-8") + b"\n")
                fh.write(_canonical(r) + "\n")
                n += 1
        self.populations[name] = {"count": n, "content_sha256": h.hexdigest()}

    def finish(self, release_id: str) -> None:
        old = f'"dedup_release_id":"{PLACEHOLDER_RELEASE}"'
        for name in POPULATIONS:
            draft = self.folder / (FILE[name] + ".draft")
            with open(draft, encoding="utf-8", newline="") as src, open(self.folder / FILE[name], "w", encoding="utf-8", newline="\n") as fh:
                for line in src:
                    fh.write(line.replace(old, f'"dedup_release_id":"{release_id}"') if name in ("canonical_questions", "leakage_groups") else line)
            draft.unlink()


def _questions(state: State, provenance: dict, policy: str) -> Iterator[dict]:
    db = state.db
    for root, cid, grp, prot, wording, refs, status, reasons in state.stream("SELECT root, id, grp, protected, wording, refs, status, reasons FROM question ORDER BY id"):
        members = [json.loads(m) for (m,) in db.execute("SELECT r.membership FROM component c JOIN node_of o ON o.num = c.num JOIN record r ON r.id = o.id WHERE c.root = ? ORDER BY r.id", (root,))]
        eq = [r[0] for r in db.execute("SELECT r.id FROM component k CROSS JOIN relation r ON r.a = k.num CROSS JOIN component l ON l.num = r.b WHERE k.root = ? AND l.root = ? AND r.outcome = 'verified' "
                                       "AND r.equivalence = 'equivalent' UNION SELECT i.id FROM identity i JOIN component c ON c.num = i.num WHERE c.root = ? ORDER BY 1", (root, root, root))]
        sha = next(m["question_sha256"] for m in members if m["source_record_id"] == wording)
        yield CanonicalQuestion.model_validate({
            "canonical_question_id": cid, "dedup_release_id": PLACEHOLDER_RELEASE, "members": members, "wording": {"source_record_id": wording, "question_sha256": sha, "selection_rule_id": policy},
            "equivalence_relationship_ids": eq, "leakage_group_id": grp, "protected_overlap": bool(prot), "references": json.loads(refs), "pool_status": status, "status_reasons": json.loads(reasons),
            "provenance": provenance}).to_dict()


def _groups(state: State, provenance: dict) -> Iterator[dict]:
    db = state.db
    for grp, rows in groupby(state.stream("SELECT grp, id, protected FROM question ORDER BY grp, id"), itemgetter(0)):
        rows = list(rows)
        why = [r[0] for r in db.execute("SELECT l.id FROM question q JOIN lifted l ON l.a = q.id WHERE q.grp = ? ORDER BY l.id", (grp,))] if len(rows) > 1 else []
        sources = [r[0] for r in db.execute("SELECT DISTINCT r.source FROM question q JOIN component c ON c.root = q.root JOIN node_of o ON o.num = c.num JOIN record r ON r.id = o.id "
                                            "WHERE q.grp = ? AND r.protected ORDER BY 1", (grp,))] if any(r[2] for r in rows) else []
        yield LeakageGroup.model_validate({"leakage_group_id": grp, "dedup_release_id": PLACEHOLDER_RELEASE, "members": [r[1] for r in rows], "justification_relationship_ids": why,
                                           "protected": bool(sources), "protected_sources": sources, "grouping_method_id": DEFAULT_GROUPING_METHOD, "provenance": provenance}).to_dict()


def _unresolved(state: State) -> Iterator[dict]:
    """Every relationship without a definite verdict, with its reason and attempts. The verdict objects of the attempts hold no question text."""
    for rid, a, b, required, outcome, reason, attempts, qa, qb, ga, gb in state.stream(
            "SELECT r.id, x.id, y.id, p.required, r.outcome, v.reason, v.attempts, qa.id, qb.id, qa.grp, qb.grp FROM relation r JOIN pair p USING (a, b) JOIN verdict v USING (a, b) JOIN node x ON x.num = r.a "
            "JOIN node y ON y.num = r.b JOIN component k ON k.num = r.a JOIN component l ON l.num = r.b JOIN question qa ON qa.root = k.root JOIN question qb ON qb.root = l.root "
            "WHERE r.outcome != 'verified' ORDER BY r.id"):
        yield {"relationship_id": rid, "records": [a, b], "required": bool(required), "outcome": outcome, "reason": reason, "attempts": json.loads(attempts), "questions": [qa, qb], "groups": [ga, gb]}


def build(state: State, inventory: Inventory, cfg: V0PipelineConfig, folder: Path, *, provenance: dict, engine_id: str, lineage: Optional[Mapping] = None,
          restrictions: Iterable[Mapping] = ()) -> ScopedReleaseManifest:
    """Write a complete draft release into the new directory ``folder``. Refused while a global blocker exists."""
    if blockers := global_blockers(state, inventory, cfg.verification.systematic_failure):
        raise ReleaseValidationError("the release is refused:\n  - " + "\n  - ".join(blockers))
    folder.mkdir(parents=True)
    seals = {s: state.require(s)["sha256"] for s in state.tables}
    db, w = state.db, _Writer(folder)
    db.execute("CREATE TEMP TABLE identity (id TEXT PRIMARY KEY, num INT, body TEXT) WITHOUT ROWID")
    try:
        for part in batches(state.stream("SELECT n.num, n.id, o.id FROM node_of o JOIN node n USING (num) WHERE n.id != o.id")):
            rows = [(num, identity_relationship(a, b, provenance)) for num, a, b in part]
            db.executemany("INSERT INTO identity VALUES (?,?,?)", ((r.relationship_id, num, _content(r)) for num, r in rows))
        db.execute("CREATE INDEX temp.identity_num ON identity (num)")
        w.write("canonical_questions", _questions(state, provenance, cfg.release.representative_policy))
        w.write("leakage_groups", _groups(state, provenance))
        w.write("relationships", ({**json.loads(b), "provenance": provenance} for _, b in state.stream("SELECT id, body FROM relation UNION ALL SELECT id, body FROM lifted UNION ALL SELECT id, body FROM identity ORDER BY 1")))
    finally:
        db.execute("DROP TABLE temp.identity")
    w.write("retained", ({"canonical_question_id": q, "leakage_group_id": g, "wording_record_id": r, "source": s, "collection": c} for q, g, r, s, c in state.stream(
        "SELECT q.id, q.grp, q.wording, r.source, r.collection FROM question q JOIN record r ON r.id = q.wording WHERE q.status = 'eligible' ORDER BY q.id")))
    w.write("exclusions", ({"canonical_question_id": q, "leakage_group_id": g, "status": s, "own_status": o, "reasons": json.loads(r)} for q, g, s, o, r in state.stream(
        "SELECT id, grp, status, own_status, reasons FROM question WHERE status != 'eligible' ORDER BY id")))
    w.write("unresolved", _unresolved(state))
    w.write("gaps", ({"record_id": i, "channel": c, "reason": r, "scope": s} for i, c, r, s in state.stream(
        "SELECT o.id, g.channel, g.reason, g.scope FROM gap g JOIN node_of o USING (num) ORDER BY o.id, g.channel, g.reason")))
    w.write("restrictions", restrictions)
    one = lambda sql: db.execute(sql).fetchone()[0]                              # noqa: E731
    scope, head = inventory.scope, inventory.header
    sources = [SourceInventoryEntry(dataset_id=d, dataset_revision=head["historical"]["sources"][d]["revision"], dataset_role="protected_evaluation" if d in scope.protected else "discovery",
                                    protected=d in scope.protected, included=d == scope.active_source or d in scope.protected, records=head["historical"]["sources"][d]["rows"] if d != scope.active_source
                                    else head["active"]["records"], prepared_manifest_sha256=head["files"]["active.jsonl" if d == scope.active_source else "protected.jsonl"]["sha256"]
                                    if d not in scope.archived else None, exclusion_reason={**scope.deferred, **scope.retired}.get(d)) for d in sorted(scope.historical_rows)]
    synthetic = provenance["synthetic"]
    data = {"release_kind": "infrastructure_test" if synthetic or provenance["namespace"] != "scientific" else "scientific", "contract": "conservative-exclusion-v1", "engine_id": engine_id,
            "config_sha256": cfg.deciding_sha256(), "relationship_definition_version": "leakage-relevance-v1", "grouping_policy": GROUPING, "exclusion_policy": EXCLUSION,
            "representative_policy": cfg.release.representative_policy, "representative_seed": cfg.release.seed,
            "processing": {"inventory_sha256": inventory.sha256, "scope_id": scope.scope_id, "scope_sha256": head["scope_sha256"], "stages": seals, "required_relationships": one("SELECT COUNT(*) FROM pair WHERE required"),
                           "unresolved_required_relationships": one("SELECT COUNT(*) FROM verdict JOIN pair USING (a, b) WHERE required AND outcome != 'verified'"),
                           "deferred_protected_relationships": one("SELECT COUNT(*) FROM verdict JOIN pair USING (a, b) WHERE NOT required AND outcome != 'verified'"),
                           "verifier_chain": cfg.verification.chain, "verifier_fallback": cfg.verification.fallback, "systematic_failure_min_pairs": cfg.verification.systematic_failure.min_pairs,
                           "systematic_failure_max_fraction": cfg.verification.systematic_failure.max_unresolved_fraction},
            "source_inventory": [s.model_dump(mode="json") for s in sources], "populations": w.populations,
            "status_counts": dict(db.execute("SELECT status, COUNT(*) FROM question GROUP BY status ORDER BY 1").fetchall()),
            "protected_screening": {"status": "complete", "protected_datasets": sorted(scope.protected), "overlapping_canonical_questions": one("SELECT COALESCE(SUM(protected), 0) FROM question")},
            "reference_status_counts": dict(db.execute("SELECT agreement, COUNT(*) FROM question GROUP BY agreement ORDER BY 1").fetchall()),
            "lineage": dict(lineage or {"previous_release_ids": [], "exposure_sha256": None, "questions_with_restrictions": 0}),
            "retained_population": "complete_after_conservative_exclusion", "scientifically_qualified": False, "scientifically_approved": False,
            "open_requirements": open_decisions(cfg), "limits": list(head["limits"]) + _limits(state), "provenance": provenance}
    data["release_id"] = scoped_release_id(data)
    manifest = ScopedReleaseManifest.model_validate(data)
    w.finish(manifest.release_id)
    atomic_write_json(folder / DIAGNOSTICS, state.require("groups")["detail"]["diagnostics"])
    atomic_write_json(folder / MANIFEST_FILE, manifest.to_dict())
    files = {n: sha256_file(folder / n) for n in (*FILE.values(), DIAGNOSTICS, MANIFEST_FILE)}
    atomic_write_json(folder / INDEX_FILE, {"schema": INDEX_SCHEMA, "schema_version": 1, "release_id": manifest.release_id, "files": files})
    return manifest


def _limits(state: State) -> list[str]:
    out = ["protected questions were not verified against each other; deferred relationships do not say that they are independent (D-182)",
           "membership in a group is an allocation restriction and does not say that every two members were compared by a verifier"]
    n = state.db.execute("SELECT COUNT(DISTINCT num) FROM gap WHERE scope = 'restriction'").fetchone()[0]
    if n:
        out.append(f"{n} protected tasks are too short for the DataTrove signature channel; the exhaustive semantic search and the native signatures cover them")
    return out


# -- validation ---------------------------------------------------------------------------------------------------------------------------------------------


TEMP = """
PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-65536;
CREATE TABLE q (n INTEGER PRIMARY KEY, id TEXT UNIQUE, grp TEXT, status TEXT, prot INT, wording TEXT, agreement TEXT, members INT, reasons TEXT);
CREATE TABLE m (n INTEGER PRIMARY KEY, record TEXT UNIQUE, q INT, source TEXT, revision TEXT, prot INT, sha TEXT);
CREATE TABLE eq (q INT, rel TEXT);
CREATE TABLE g (id TEXT PRIMARY KEY, prot INT, sources TEXT, members INT) WITHOUT ROWID;
CREATE TABLE gm (q TEXT PRIMARY KEY, grp TEXT) WITHOUT ROWID;
CREATE TABLE gj (grp TEXT, rel TEXT);
CREATE TABLE r (id TEXT PRIMARY KEY, kind TEXT, a TEXT, b TEXT, status TEXT, e TEXT, l TEXT, rule TEXT, ref TEXT) WITHOUT ROWID;
CREATE TABLE u (id TEXT PRIMARY KEY, required INT, a TEXT, b TEXT, qa TEXT, qb TEXT, ga TEXT, gb TEXT, outcome TEXT, blocked INT, status TEXT, e TEXT, l TEXT) WITHOUT ROWID;
CREATE TABLE x (q TEXT PRIMARY KEY, grp TEXT, status TEXT, own TEXT, reasons TEXT) WITHOUT ROWID;
CREATE TABLE k (q TEXT PRIMARY KEY, grp TEXT, wording TEXT, source TEXT, collection TEXT) WITHOUT ROWID;
CREATE TABLE gap (record TEXT, channel TEXT, reason TEXT, scope TEXT);
CREATE TABLE rule (channel TEXT, reason TEXT, prot INT, scope TEXT, PRIMARY KEY (channel, reason, prot)) WITHOUT ROWID;
CREATE TABLE cls (record TEXT PRIMARY KEY, node TEXT) WITHOUT ROWID;
CREATE TABLE rs (q TEXT PRIMARY KEY, grp TEXT, uses TEXT) WITHOUT ROWID;
CREATE TABLE lost (rows TEXT);
CREATE TABLE rsu (q TEXT, use TEXT, PRIMARY KEY (q, use)) WITHOUT ROWID;
"""


def _lines(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        for n, line in enumerate(fh, 1):
            if not line.endswith("\n"):
                raise SchemaError(f"{path.name}: the last line is incomplete")
            try:
                d = json.loads(line)
                one_form = _canonical(d) + "\n" == line
            except (ValueError, RecursionError) as exc:
                raise SchemaError(f"{path.name}: line {n} cannot be read") from exc
            if not one_form:                                                     # a field that occurs twice would mean something else for another reader
                raise SchemaError(f"{path.name}: line {n} is not in the canonical form")
            yield d


class Release:
    """A validated release. Records are read as streams; nothing keeps the whole graph in memory."""

    def __init__(self, directory: Path, manifest: ScopedReleaseManifest, index: dict):
        self.directory, self.manifest, self.index = directory, manifest, index

    def rows(self, population: str) -> Iterator[dict]:
        """The rows of a file after a new comparison with its digest: a file that changed since the validation is refused."""
        if population not in POPULATIONS:
            raise SchemaError(f"unknown population {population!r}")
        path = self.directory / FILE[population]
        if sha256_file(path) != self.index["files"][FILE[population]]:
            raise ReleaseValidationError(f"{path.name} was changed after the release was validated")
        yield from _lines(path)


def _index(directory: Path) -> dict:
    try:
        index = strict_json((directory / INDEX_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReleaseValidationError(f"{directory}: no readable release index") from exc
    if not isinstance(index, dict) or index.get("schema") != INDEX_SCHEMA or index.get("schema_version") != 1 or not isinstance(index.get("files"), dict):
        raise ReleaseValidationError(f"{directory}: not a release of the contract with accounted unresolved relationships")
    want = {*FILE.values(), DIAGNOSTICS, MANIFEST_FILE}
    if set(index["files"]) != want:
        raise ReleaseValidationError(f"{directory}: the index lists other files than the contract")
    present = {p.name for p in directory.iterdir()}
    if present != want | {INDEX_FILE}:
        raise ReleaseValidationError(f"{directory}: files missing or not listed: {sorted(present ^ (want | {INDEX_FILE}))}")
    for name, sha in index["files"].items():
        if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}", sha) or sha256_file(directory / name) != sha:
            raise ReleaseValidationError(f"{directory}: {name} does not match its digest")
    return index


def validate(directory: Path, *, inventory: Optional[Inventory] = None, scratch: Optional[Path] = None) -> Release:
    """The complete validation. With ``inventory``, the member records are also compared with the inventory that the manifest names."""
    directory = Path(directory)
    index = _index(directory)
    with tempfile.TemporaryDirectory(prefix="gdrel-", dir=scratch) as tmp, closing(sqlite3.connect(str(Path(tmp) / "check.sqlite"), isolation_level=None)) as db:
        db.executescript(TEMP)
        try:
            text = (directory / MANIFEST_FILE).read_text(encoding="utf-8")
            strict_json(text)
            manifest = ScopedReleaseManifest.from_json(text)
            if manifest.release_id != index.get("release_id"):
                raise SchemaError("the index belongs to another release")
            db.execute("BEGIN")
            _load(db, directory, manifest)
            db.execute("COMMIT")
            _check(db, manifest)
            if inventory is not None:
                _against_inventory(db, manifest, inventory)
        except (SchemaError, ValueError, KeyError, TypeError, AttributeError, RecursionError, sqlite3.DatabaseError) as exc:
            raise ReleaseValidationError(f"{directory}: the release failed validation: {exc}") from exc
    return Release(directory, manifest, index)


def _load(db: sqlite3.Connection, directory: Path, manifest: ScopedReleaseManifest) -> None:
    ns = (manifest.provenance.namespace, manifest.provenance.synthetic)
    counters = Counter()

    def rows(name: str, key: Callable[[dict], Any]) -> Iterator[dict]:
        h, n, last = hashlib.sha256(), 0, None
        for d in _lines(directory / FILE[name]):
            k = key(d)
            if last is not None and not last < k:
                raise SchemaError(f"{name}: rows are repeated or not in order")
            if name in ROWS:
                _shape(name, d)
            last, n = k, n + 1
            h.update(_canonical(_strip(d)).encode("utf-8") + b"\n")
            yield d
        p = manifest.populations[name]
        if (n, h.hexdigest()) != (p.count, p.content_sha256):
            raise SchemaError(f"{name}: {n} rows, not the content that the manifest binds")

    def record(model: Any, d: dict) -> Any:
        r = model.from_dict(d)
        if (r.provenance.namespace, r.provenance.synthetic) != ns:
            raise SchemaError("a record belongs to another namespace than the release")
        if getattr(r, "dedup_release_id", manifest.release_id) != manifest.release_id:
            raise SchemaError("a record belongs to another release")
        return r

    def put(sql: str, values: Iterable[Sequence]) -> None:
        for part in batches(values):
            db.executemany(sql, part)

    def questions() -> Iterator[tuple]:
        for d in rows("canonical_questions", lambda d: d["canonical_question_id"]):
            q = record(CanonicalQuestion, d)
            counters["q"] += 1
            n = counters["q"]
            db.executemany("INSERT INTO m (record, q, source, revision, prot, sha) VALUES (?,?,?,?,?,?)", ((m.source_record_id, n, m.dataset_id, m.dataset_revision, m.protected, m.question_sha256) for m in q.members))
            db.executemany("INSERT INTO eq VALUES (?,?)", ((n, r) for r in q.equivalence_relationship_ids))
            yield n, q.canonical_question_id, q.leakage_group_id, q.pool_status, q.protected_overlap, q.wording.source_record_id, q.references.agreement, len(q.members), json.dumps(q.status_reasons, ensure_ascii=False)

    def groups() -> Iterator[tuple]:
        for d in rows("leakage_groups", lambda d: d["leakage_group_id"]):
            g = record(LeakageGroup, d)
            db.executemany("INSERT INTO gm VALUES (?,?)", ((m, g.leakage_group_id) for m in g.members))
            db.executemany("INSERT INTO gj VALUES (?,?)", ((g.leakage_group_id, r) for r in g.justification_relationship_ids))
            yield g.leakage_group_id, g.protected, ",".join(sorted(g.protected_sources)), len(g.members)

    def relations() -> Iterator[tuple]:
        for d in rows("relationships", lambda d: d["relationship_id"]):
            r = record(QuestionRelationship, d)
            v = r.verification
            yield r.relationship_id, r.subject_kind, r.subject_a, r.subject_b, r.status, r.equivalence, r.leakage_relevance, v.verifier_id if v and v.method == "rule" else None, v.raw_verdict_ref if v else None

    put("INSERT INTO q VALUES (?,?,?,?,?,?,?,?,?)", questions())
    put("INSERT INTO g VALUES (?,?,?,?)", groups())
    put("INSERT INTO r VALUES (?,?,?,?,?,?,?,?,?)", relations())
    who = manifest.processing.verifier_chain, manifest.processing.verifier_fallback
    datasets = {s.dataset_id for s in manifest.source_inventory if s.included}
    put("INSERT INTO u VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", ((d["relationship_id"], d["required"], *d["records"], *d["questions"], *d["groups"], d["outcome"], *_why_open(d, *who, datasets)) for d in rows("unresolved", lambda d: d["relationship_id"])
                                                    if d["reason"] or _fail("an unresolved relationship has no reason")))
    put("INSERT INTO x VALUES (?,?,?,?,?)", ((d["canonical_question_id"], d["leakage_group_id"], d["status"], d["own_status"], json.dumps(d["reasons"], ensure_ascii=False)) for d in rows("exclusions", lambda d: d["canonical_question_id"])))
    put("INSERT INTO k VALUES (?,?,?,?,?)", ((d["canonical_question_id"], d["leakage_group_id"], d["wording_record_id"], d["source"], d["collection"]) for d in rows("retained", lambda d: d["canonical_question_id"])))
    put("INSERT INTO gap VALUES (?,?,?,?)", ((d["record_id"], d["channel"], d["reason"], d["scope"]) for d in rows("gaps", lambda d: (d["record_id"], d["channel"], d["reason"]))))
    earlier = set(manifest.lineage.previous_release_ids)

    def restrictions() -> Iterator[tuple]:
        for d in rows("restrictions", lambda d: d["canonical_question_id"]):
            _uses(d, earlier)
            if d["unmatched_records"]:
                db.execute("INSERT INTO lost VALUES (?)", (json.dumps(d["unmatched_records"]),))
            db.executemany("INSERT OR IGNORE INTO rsu VALUES (?,?)", ((d["canonical_question_id"], x["use"]) for x in d["direct"]))
            yield d["canonical_question_id"], d["leakage_group_id"], json.dumps(d["group_uses"])

    put("INSERT INTO rs VALUES (?,?,?)", restrictions())


ROWS: dict[str, dict[str, Any]] = {
    "retained": {"canonical_question_id": str, "leakage_group_id": str, "wording_record_id": str, "source": str, "collection": (str, type(None))},
    "exclusions": {"canonical_question_id": str, "leakage_group_id": str, "status": str, "own_status": str, "reasons": list},
    "unresolved": {"relationship_id": str, "records": list, "required": bool, "outcome": str, "reason": str, "attempts": list, "questions": list, "groups": list},
    "gaps": {"record_id": str, "channel": str, "reason": str, "scope": str},
    "restrictions": {"canonical_question_id": str, "leakage_group_id": str, "direct": list, "group_uses": list, "unmatched_records": list, "forbids": list, "conflict": bool}}


def _shape(name: str, d: dict) -> dict:
    """The rows without a contract of their own: exactly these fields with these types. An empty value would switch comparisons in SQL off."""
    want = ROWS[name]
    if set(d) != set(want) or any(not isinstance(d[k], t) for k, t in want.items()) or any(d[k] == "" for k in want) or \
            any(len(d[k]) != 2 or not all(isinstance(x, str) for x in d[k]) for k in ("records", "questions", "groups") if k in want) or \
            not all(isinstance(x, str) for x in d.get("reasons", ())):
        raise SchemaError(f"{name}: a row has another form than the contract")
    return d


def _fail(text: str) -> bool:
    raise SchemaError(text)


NO_PERMISSION = ("no entry", "unresolved", "refused", "approved without a basis", "approved for another revision", "not approved for this provider", "without a date of expiry", "expired")


def _why_open(d: dict, chain: Sequence[str], fallback: Sequence[str], datasets: set[str]) -> tuple[bool, str, str, str]:
    """(blocked by its context, status, equivalence, leakage of the relationship record) that follow from the attempts of one unresolved relationship. Everything that the row says
    itself has to be the same: a pair is open because its context is missing, because its texts may not be sent, or because every verifier was asked."""

    def no(what: str) -> Any:
        return _fail(f"the unresolved relationship {d['relationship_id']} {what}")

    said, reason, tries = d["outcome"], d["reason"], d["attempts"]
    if said not in (("uncertain", "unverified") if d["required"] else ("uncertain", "deferred")):
        no(f"has the impossible outcome {said!r}")
    if reason.startswith(NOT_PROCESSED):
        no("was not processed to the end; unfinished work is no localized uncertainty")
    if reason == BLOCKED:
        if tries or said == "uncertain":
            no("has verdicts although nobody could be asked")
        return True, "candidate", "not_assessed", "not_assessed"
    names = list(fallback) if tries and isinstance(tries[0], dict) and tries[0].get("verifier") in fallback else list(chain)
    at, verdict, why, end = 0, None, None, False                                 # the position in the chain, the last verdict, the reason, no later verifier may be asked
    earlier: list[RelationshipVerdict] = []
    last = None                                                                  # a verifier without a usable answer: the next entry names the next one, or says that the pair is too long for it
    for t in tries:
        if not isinstance(t, dict) or not {"verifier", "state"} <= set(t) <= {"verifier", "state", "verdict"} or not isinstance(t["state"], str) or end:
            no("has an attempt of another form, or after its end")
        if last is not None and t["verifier"] != last:
            at, last = at + 1, None
        if at >= len(names) or t["verifier"] != names[at] or (last is not None and t["state"] != "input_too_long"):
            no("does not follow the chain of verifiers")
        name, state = t["verifier"], t["state"]
        if state in RETRYABLE or state == "input_too_long":
            if "verdict" in t:
                no("has a verdict without an answer")
            why = f"no usable answer of {name}: {state}" if state in RETRYABLE else f"input_too_long: the pair does not fit into a request to {name} and is never cut"
            last, at = (name, at) if state in RETRYABLE else (None, at + 1)
            continue
        last = None
        if state == "conflicting_answers" and t.get("verdict", 0) is None:
            verdict, why, end = None, f"conflicting_answers: {name} gave different answers to the same request", True
            continue
        v = RelationshipVerdict.from_dict(t["verdict"]) if isinstance(t.get("verdict"), dict) and set(t["verdict"]) == set(DISAGREEMENT.to_dict()) else no("has an attempt without its verdict")
        if v.problems() or t["verdict"] != v.to_dict() or not v.accepted:
            no("has an invalid verdict")
        if state == "contradictory" and v.state == "uncertain" and v.explanation.startswith(CONTRADICTORY):
            verdict, why, end = v, f"contradictory_answer: {name} contradicts itself; no later verdict chooses between its statements", True
        elif state != v.state or state not in ("verified", "uncertain"):
            no(f"has an attempt with the impossible state {state!r}")
        elif state == "verified":
            if not any(_contradict(e, v) for e in earlier):
                no("was decided by a verifier")
            verdict, why, end = DISAGREEMENT, "verifier_disagreement: both verdicts are kept", True
        else:
            earlier.append(v)
            verdict, why, at = v, None, at + 1
    asked = end or at + (last is not None) == len(names)
    if why is None:
        why = f"unresolved after {len(tries)} verifier(s): {tries[-1]['state'] if tries else 'not asked'}"
    if said != ("uncertain" if verdict else "unverified" if d["required"] else "deferred"):
        no(f"has the outcome {said!r}, its attempts say something else")
    if d["required"] and reason.startswith(FORBIDDEN):
        parts = reason[len(FORBIDDEN) + 2:-1].split("; ")
        if end or at >= len(names) or reason != f"{FORBIDDEN} ({'; '.join(sorted(set(parts)))})" or any(p.partition(": ")[0] not in datasets or p.partition(": ")[2] not in NO_PERMISSION for p in parts):
            no("names no valid reason why its texts may not be sent")
    elif d["required"] and not asked:
        no("was not processed to the end: not every verifier was asked")
    elif reason != (why if d["required"] or verdict else DEFERRED):
        no("has another reason than its attempts")
    return False, *(("uncertain", verdict.equivalence, verdict.leakage_relevance) if verdict else ("candidate", "not_assessed", "not_assessed"))


def _check(db: sqlite3.Connection, manifest: ScopedReleaseManifest) -> None:
    db.executescript("CREATE INDEX q_grp ON q (grp); CREATE INDEX m_q ON m (q); CREATE INDEX r_a ON r (a); CREATE INDEX gj_grp ON gj (grp);")

    def none(sql: str, what: str, *args: Any) -> None:
        row = db.execute(f"SELECT COUNT(*), MIN(c) FROM (SELECT {sql})", args).fetchone()
        if row[0]:
            raise SchemaError(f"{what} ({row[0]}, for example {row[1]})")

    # coverage of questions, groups and endpoints
    none("q.id AS c FROM q LEFT JOIN gm ON gm.q = q.id WHERE gm.grp IS NOT q.grp", "a question is not listed in its leakage group")
    none("gm.q AS c FROM gm LEFT JOIN q ON q.id = gm.q WHERE q.id IS NULL", "a group names a question that is not in the release")
    none("q.id AS c FROM q LEFT JOIN g ON g.id = q.grp WHERE g.id IS NULL", "a question names an unknown group")
    none("r.id AS c FROM r LEFT JOIN m x ON x.record = r.a LEFT JOIN m y ON y.record = r.b WHERE r.kind = 'source_record' AND (x.n IS NULL OR y.n IS NULL)", "a relationship relates a record outside the release")
    none("r.id AS c FROM r LEFT JOIN q x ON x.id = r.a LEFT JOIN q y ON y.id = r.b WHERE r.kind != 'source_record' AND (x.n IS NULL OR y.n IS NULL)", "a relationship relates a question outside the release")
    # evidence of questions and groups: cited relationships are verified, lie inside and connect all members
    none("eq.rel AS c FROM eq LEFT JOIN r ON r.id = eq.rel LEFT JOIN m x ON x.record = r.a LEFT JOIN m y ON y.record = r.b WHERE r.id IS NULL OR r.kind != 'source_record' OR r.status != 'verified' "
         "OR r.e != 'equivalent' OR x.q IS NOT eq.q OR y.q IS NOT eq.q", "a question cites evidence that does not join its members")
    none("gj.rel AS c FROM gj LEFT JOIN r ON r.id = gj.rel LEFT JOIN gm x ON x.q = r.a LEFT JOIN gm y ON y.q = r.b WHERE r.id IS NULL OR r.kind != 'canonical_question' OR r.status != 'verified' "
         "OR r.l != 'leakage_relevant' OR x.grp IS NOT gj.grp OR y.grp IS NOT gj.grp", "a group cites evidence that does not join its members")
    members = IntUnion(db.execute("SELECT COALESCE(MAX(n), 0) FROM m").fetchone()[0])
    for a, b in db.execute("SELECT x.n, y.n FROM eq JOIN r ON r.id = eq.rel JOIN m x ON x.record = r.a JOIN m y ON y.record = r.b"):
        members.union(a, b)
    _connected(db.execute("SELECT q, n FROM m ORDER BY q"), members, "the members of a question are not connected by verified equivalence")
    questions = IntUnion(db.execute("SELECT COALESCE(MAX(n), 0) FROM q").fetchone()[0])
    for a, b in db.execute("SELECT x.n, y.n FROM gj JOIN r ON r.id = gj.rel JOIN q x ON x.id = r.a JOIN q y ON y.id = r.b"):
        questions.union(a, b)
    _connected(db.execute("SELECT grp, n FROM q ORDER BY grp"), questions, "the questions of a group are not connected by verified leakage relevance")
    # what the verified relationships require
    ends = "r JOIN m x ON x.record = r.a JOIN m y ON y.record = r.b JOIN q p ON p.n = x.q JOIN q s ON s.n = y.q WHERE r.kind = 'source_record'"
    lifted = "r JOIN q p ON p.id = r.a JOIN q s ON s.id = r.b WHERE r.kind = 'canonical_question'"
    none(f"r.id AS c FROM {ends} AND r.status = 'verified' AND r.e = 'equivalent' AND p.n != s.n", "verified equivalent records sit in different questions")
    none(f"r.id AS c FROM {ends} AND r.status = 'verified' AND r.l = 'leakage_relevant' AND p.grp != s.grp", "verified leakage-relevant records sit in different groups")
    none(f"r.id AS c FROM {lifted} AND (r.status != 'verified' OR r.e != 'not_equivalent' OR (r.l = 'leakage_relevant' AND p.grp != s.grp))", "a relationship between questions contradicts the grouping")
    none(f"r.id AS c FROM {ends} AND r.status = 'verified' AND r.e = 'not_equivalent' AND p.n = s.n AND NOT (p.status = 'pending_review' AND instr(p.reasons, 'inconsistent_equivalence_evidence: ' || r.id))",
         "contradicting equivalence evidence inside a question is not recorded")
    none("r.id AS c FROM r LEFT JOIN r o ON o.id = r.ref LEFT JOIN m x ON x.record = o.a LEFT JOIN m y ON y.record = o.b LEFT JOIN q p ON p.n = x.q LEFT JOIN q s ON s.n = y.q WHERE r.kind = 'canonical_question' "
         "AND (r.rule IS NULL OR r.rule NOT LIKE 'lift-source-relationship%' OR o.id IS NULL OR o.kind != 'source_record' OR o.status != 'verified' OR o.l != 'leakage_relevant' OR o.e != r.e "
         "OR MIN(p.id, s.id) IS NOT r.a OR MAX(p.id, s.id) IS NOT r.b)", "a relationship between questions has no matching verified source relationship")
    # accounting: every unresolved relationship is listed, every question is retained or excluded
    none("COALESCE(r.id, u.id) AS c FROM (SELECT * FROM r WHERE status != 'verified') r FULL OUTER JOIN u ON u.id = r.id WHERE r.id IS NULL OR u.id IS NULL OR r.a IS NOT u.a OR r.b IS NOT u.b",
         "the list of unresolved relationships differs from the relationships")
    none("u.id AS c FROM u LEFT JOIN m x ON x.record = u.a LEFT JOIN m y ON y.record = u.b LEFT JOIN q p ON p.n = x.q LEFT JOIN q s ON s.n = y.q "
         "WHERE p.id IS NOT u.qa OR s.id IS NOT u.qb OR p.grp IS NOT u.ga OR s.grp IS NOT u.gb", "an unresolved relationship names other questions or groups than its records")
    none("u.id AS c FROM u JOIN q p ON p.id = u.qa JOIN q s ON s.id = u.qb WHERE NOT u.required AND NOT (p.prot AND s.prot)", "a deferred relationship touches an unprotected question")
    none("COALESCE(q.id, k.q) AS c FROM (SELECT * FROM q WHERE status = 'eligible') q FULL OUTER JOIN k ON k.q = q.id LEFT JOIN m ON m.record = k.wording WHERE q.id IS NULL OR k.q IS NULL OR k.grp IS NOT q.grp "
         "OR k.wording IS NOT q.wording OR m.source IS NOT k.source", "the retained list differs from the eligible questions")
    none("COALESCE(q.id, x.q) AS c FROM (SELECT * FROM q WHERE status != 'eligible') q FULL OUTER JOIN x ON x.q = q.id WHERE q.id IS NULL OR x.q IS NULL OR x.grp IS NOT q.grp OR x.status IS NOT q.status OR x.reasons IS NOT q.reasons",
         "the list of exclusions differs from the questions")
    none("q AS c FROM x WHERE own != status AND NOT (own = 'eligible' AND status = 'excluded')", "a status before the closure is impossible")
    # the closure, derived again from the relationships, gaps, references and memberships alone
    db.executescript("""CREATE TABLE closed (grp TEXT PRIMARY KEY) WITHOUT ROWID;
        INSERT OR IGNORE INTO closed SELECT ga FROM u; INSERT OR IGNORE INTO closed SELECT gb FROM u;
        INSERT OR IGNORE INTO closed SELECT q.grp FROM m JOIN q ON q.n = m.q WHERE m.prot;
        INSERT OR IGNORE INTO closed SELECT q.grp FROM gap JOIN m ON m.record = gap.record JOIN q ON q.n = m.q WHERE gap.scope != 'restriction';
        INSERT OR IGNORE INTO closed SELECT grp FROM q WHERE status IN ('pending_review', 'quarantined');""")
    db.execute(f"INSERT OR IGNORE INTO closed SELECT grp FROM q WHERE agreement NOT IN ({','.join('?' * len(SETTLED))})", SETTLED)
    db.execute(f"INSERT OR IGNORE INTO closed SELECT p.grp FROM {ends} AND r.e = 'not_equivalent' AND p.n = s.n")
    none("q.id AS c FROM q JOIN closed USING (grp) WHERE q.status = 'eligible'", "a retained question belongs to a group that must be excluded")
    none("q.id AS c FROM q JOIN u ON q.id IN (u.qa, u.qb) WHERE u.required AND q.status != 'pending_review'", "a question with an unresolved required relationship is not marked as open")
    none("record AS c FROM gap WHERE scope NOT IN ('local', 'restriction') OR record NOT IN (SELECT record FROM m)", "a search gap concerns the whole release or an unknown record")
    none("gap.record AS c FROM gap JOIN m ON m.record = gap.record WHERE gap.scope = 'restriction' AND NOT m.prot AND NOT EXISTS (SELECT 1 FROM m o WHERE o.q = m.q AND o.prot)",
         "a restriction of one channel is claimed for a discovery record")
    # the scope of a gap follows from its channel, its reason and the protection of the class of identical tasks, which shares every gap
    for (channel, reason), scopes in GAP_SCOPE.items():
        db.executemany("INSERT INTO rule VALUES (?,?,?,?)", ((channel, reason, i, s) for i, s in enumerate(scopes) if s))
    db.execute("INSERT INTO cls SELECT b, a FROM r WHERE rule = ?", (IDENTITY_RULE,))
    none("a.record AS c FROM cls a JOIN cls b ON b.record = a.node", "the evidence of identical tasks does not name one first record")
    db.execute("INSERT INTO cls SELECT record, record FROM m WHERE record NOT IN (SELECT record FROM cls)")
    db.executescript("""CREATE TABLE node (id TEXT PRIMARY KEY, n INT, prot INT, disc INT) WITHOUT ROWID;
        INSERT INTO node SELECT cls.node, COUNT(*), MAX(m.prot), MAX(NOT m.prot) FROM cls JOIN m USING (record) GROUP BY cls.node;""")
    gaps = "gap JOIN cls USING (record) JOIN node ON node.id = cls.node"
    none(f"gap.record AS c FROM {gaps} LEFT JOIN rule USING (channel, reason, prot) WHERE rule.scope IS NULL OR (gap.channel LIKE 'semantic_discovery%' AND NOT node.disc)", "a search gap has an unknown or impossible classification")
    none(f"gap.record AS c FROM {gaps} JOIN rule USING (channel, reason, prot) WHERE rule.scope = 'global'", "a search gap that concerns the whole release is listed under another scope")
    none(f"gap.record AS c FROM {gaps} JOIN rule USING (channel, reason, prot) WHERE rule.scope != gap.scope", "a search gap has another scope than its channel, reason and protection give")
    none(f"cls.node AS c FROM {gaps} GROUP BY cls.node, gap.channel, gap.reason HAVING COUNT(*) != node.n", "a search gap is not listed for every record of an identical task")
    none("rs.q AS c FROM rs LEFT JOIN q ON q.id = rs.q WHERE q.id IS NULL OR q.grp IS NOT rs.grp", "a restriction names an unknown question or another group")
    db.executescript("""CREATE TABLE gu (grp TEXT PRIMARY KEY, uses TEXT) WITHOUT ROWID;
        INSERT INTO gu SELECT grp, json_group_array(use) FROM (SELECT DISTINCT q.grp AS grp, rsu.use AS use FROM rsu JOIN q ON q.id = rsu.q ORDER BY 1, 2) GROUP BY grp;""")
    none("q.id AS c FROM gu JOIN q USING (grp) LEFT JOIN rs ON rs.q = q.id WHERE rs.q IS NULL", "a question of a group with an earlier use has no restriction")
    none("rs.q AS c FROM rs LEFT JOIN gu USING (grp) WHERE json(rs.uses) IS NOT json(COALESCE(gu.uses, '[]'))", "a restriction does not name the earlier uses of its group")
    none("json_extract(j.value, '$.record_id') AS c FROM lost, json_each(lost.rows) j JOIN m ON m.record = json_extract(j.value, '$.record_id')", "an earlier use of a record of this release is listed as unmatched")
    # unresolved relationships: the record, the outcome and the attempts say the same, and each question names exactly its own open points
    none("u.id AS c FROM u JOIN r USING (id) WHERE r.status IS NOT u.status OR r.e IS NOT u.e OR r.l IS NOT u.l", "an unresolved relationship and its record state different verdicts")
    free = ",".join("?" * len(TEXT_CONTEXT_SOURCES))
    none(f"u.id AS c FROM u JOIN m x ON x.record = u.a JOIN m y ON y.record = u.b WHERE x.source NOT IN ({free}) AND y.source NOT IN ({free}) AND u.blocked != (x.sha = y.sha)",
         "missing context is claimed for different texts, or not named for identical ones", *TEXT_CONTEXT_SOURCES, *TEXT_CONTEXT_SOURCES)
    named = "SELECT q.id AS q, j.value AS t FROM q, json_each(q.reasons) j WHERE j.value LIKE 'unresolved_relationship: %' OR j.value LIKE 'search_incomplete: %'"
    derived = """SELECT qa AS q, 'unresolved_relationship: ' || id || ' (' || outcome || ')' AS t FROM u WHERE required UNION SELECT qb, 'unresolved_relationship: ' || id || ' (' || outcome || ')' FROM u WHERE required
        UNION SELECT q.id, 'search_incomplete: ' || gap.channel || ' ' || gap.reason FROM gap JOIN m USING (record) JOIN q ON q.n = m.q WHERE gap.scope != 'restriction'"""
    none(f"q AS c FROM ({named} EXCEPT SELECT * FROM ({derived}))", "a question names an open point that the release does not have")
    none(f"q AS c FROM (SELECT * FROM ({derived}) EXCEPT {named})", "a question does not name one of its open points")
    none("q.id AS c FROM gap JOIN m USING (record) JOIN q ON q.n = m.q WHERE gap.scope != 'restriction' AND q.status != 'pending_review'", "a question that a search left out is not marked as open")
    # protection, sources and counts
    none("m.record AS c FROM m JOIN q ON q.n = m.q WHERE m.prot AND NOT q.prot", "a protected record is not reflected in its question")
    none("g.id AS c FROM g LEFT JOIN (SELECT q.grp AS grp, group_concat(DISTINCT m.source ORDER BY m.source) AS s FROM m JOIN q ON q.n = m.q WHERE m.prot GROUP BY q.grp) p ON p.grp = g.id WHERE COALESCE(p.s, '') != g.sources "
         "OR g.prot != (p.s IS NOT NULL)", "the protection of a group differs from its members")
    sources = {s.dataset_id: s for s in manifest.source_inventory}
    for ds, rev, prot, n in db.execute("SELECT source, revision, prot, COUNT(*) FROM m GROUP BY 1, 2, 3"):
        s = sources.get(ds)
        if s is None or not s.included or s.dataset_revision != rev or s.protected != bool(prot) or s.records != n:
            raise SchemaError(f"the members of {ds} differ from the source inventory")
    if missing := {d for d, s in sources.items() if s.included} - {r[0] for r in db.execute("SELECT DISTINCT source FROM m")}:
        raise SchemaError(f"no records of the included sources {sorted(missing)}")
    for name, sql, want in (("status counts", "SELECT status, COUNT(*) FROM q GROUP BY 1", manifest.status_counts),
                            ("reference counts", "SELECT agreement, COUNT(*) FROM q GROUP BY 1", manifest.reference_status_counts)):
        if dict(db.execute(sql).fetchall()) != dict(want):
            raise SchemaError(f"the {name} differ from the records")
    p = manifest.processing
    if set(p.stages) != set(PROCESSING_STAGES):
        raise SchemaError("the processing evidence does not name the seal of every stage")
    if db.execute("SELECT COALESCE(SUM(required), 0), COALESCE(SUM(NOT required), 0) FROM u").fetchone() != (p.unresolved_required_relationships, p.deferred_protected_relationships):
        raise SchemaError("the counts of unresolved relationships differ from the list")
    # deferred are only pairs between two classes of identical tasks that both contain a protected record (D-177, D-182); every other compared pair is required
    db.execute("CREATE TABLE shut (record TEXT PRIMARY KEY) WITHOUT ROWID")
    db.execute("INSERT INTO shut SELECT record FROM m WHERE prot")
    for one, other in (("a", "b"), ("b", "a")):
        db.execute(f"INSERT OR IGNORE INTO shut SELECT r.{one} FROM r JOIN m ON m.record = r.{other} WHERE r.rule = ? AND m.prot", (IDENTITY_RULE,))
    needed = "NOT (r.a IN (SELECT record FROM shut) AND r.b IN (SELECT record FROM shut))"
    if db.execute(f"SELECT COUNT(*) FROM r WHERE kind = 'source_record' AND rule IS NOT ? AND {needed}", (IDENTITY_RULE,)).fetchone()[0] != p.required_relationships:
        raise SchemaError("the number of required relationships differs from the relationships")
    none(f"u.id AS c FROM u JOIN r ON r.id = u.id WHERE u.required IS NOT {needed}", "an unresolved relationship is wrongly marked as required or deferred")
    blocked = db.execute("SELECT COUNT(*) FROM u WHERE required AND blocked").fetchone()[0]
    asked, still_open = p.required_relationships - blocked, p.unresolved_required_relationships - blocked
    if asked >= p.systematic_failure_min_pairs and still_open / asked > p.systematic_failure_max_fraction:
        raise SchemaError(f"{still_open} of {asked} required relationships are unresolved: a failure of the verifier and no localized uncertainty")
    if db.execute("SELECT COALESCE(SUM(prot), 0) FROM q").fetchone()[0] != manifest.protected_screening.overlapping_canonical_questions:
        raise SchemaError("the protected screening counts other questions")


def _connected(rows: Iterable[tuple[Any, int]], uf: IntUnion, what: str) -> None:
    for key, part in groupby(rows, itemgetter(0)):
        if len({uf.find(n) for _, n in part}) != 1:
            raise SchemaError(f"{what} ({key})")


def _against_inventory(db: sqlite3.Connection, manifest: ScopedReleaseManifest, inventory: Inventory) -> None:
    if inventory.sha256 != manifest.processing.inventory_sha256:
        raise SchemaError("the release was made from another inventory")
    inventory.check()
    db.execute("CREATE TABLE want (record TEXT PRIMARY KEY, source TEXT, prot INT, sha TEXT, collection TEXT) WITHOUT ROWID")
    for name, prot in (("active.jsonl", 0), ("protected.jsonl", 1)):
        for part in batches(inventory.rows(name)):
            db.executemany("INSERT INTO want VALUES (?,?,?,?,?)", ((r["id"], r["source"], prot, r["q"], r.get("collection")) for r in part))
    for a, b, what in (("want", "m", "records of the inventory are missing or different"), ("m", "want", "records are not in the inventory")):
        n = db.execute(f"SELECT COUNT(*) FROM (SELECT record, source, prot, sha FROM {a} EXCEPT SELECT record, source, prot, sha FROM {b})").fetchone()[0]
        if n:
            raise SchemaError(f"{n} {what}")
    if db.execute("SELECT COUNT(*) FROM k LEFT JOIN want w ON w.record = k.wording WHERE w.collection IS NOT k.collection").fetchone()[0]:
        raise SchemaError("the retained list names other collections than the inventory")


# -- publication --------------------------------------------------------------------------------------------------------------------------------------------


def publish(draft: Path, root: Path, *, inventory: Inventory, guard: Callable[[], ContextManager[None]] = nullcontext, _fail_before_commit: bool = False) -> Release:
    """Copy the draft beside its place, validate it there completely, rename it, and read it again from its place. An existing release is never replaced.

    ``guard`` is entered for the moment in which a release becomes visible, or in which an existing one is given back as the present one. It refuses if the evidence
    changed since the draft was made, and holds the evidence until the moment is over."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    try:
        release_id = ScopedReleaseManifest.from_json((Path(draft) / MANIFEST_FILE).read_text(encoding="utf-8")).release_id
    except (OSError, ValueError, SchemaError) as exc:
        raise ReleaseValidationError(f"{draft}: the draft has no valid manifest: {exc}") from exc
    final, partial = root / release_id, root / (release_id + STAGING_SUFFIX)
    if partial.exists():
        shutil.rmtree(partial)                                                   # an interrupted publication of the same content; never a release
    shutil.copytree(draft, partial)
    try:
        release = validate(partial, inventory=inventory)
        if final.exists():
            try:
                old = load(final, inventory=inventory)
            except ReleaseValidationError as exc:
                raise ReleaseConflictError(f"{final}: what is published there is damaged; it is kept as it is ({exc})") from exc
            if {k: v for k, v in old.manifest.to_dict().items() if k != "provenance"} != {k: v for k, v in release.manifest.to_dict().items() if k != "provenance"}:
                raise ReleaseConflictError(f"{final}: another release has this place; it is kept as it is")
            with guard():
                shutil.rmtree(partial)
                return old
        if _fail_before_commit:
            raise RuntimeError("simulated interruption before the release becomes visible")
        with guard():
            partial.rename(final)
    except (ReleaseValidationError, SafetyGateError, StateError):
        if partial.exists():
            shutil.rmtree(partial)
        raise
    return load(final, inventory=inventory)


def load(directory: Path, *, inventory: Optional[Inventory] = None) -> Release:
    """The public loader of published releases. Staged directories are refused whatever they contain."""
    directory = Path(directory)
    if directory.name.endswith(STAGING_SUFFIX) or not directory.is_dir():
        raise ReleaseValidationError(f"{directory}: not a published release")
    release = validate(directory, inventory=inventory)
    if directory.name != release.manifest.release_id:
        raise ReleaseValidationError(f"{directory}: the directory does not have the name of its release")
    return release


def require_scientific(release: Release) -> None:
    """No release of this version is approved for scientific use, whatever its structure says."""
    raise SafetyGateError("scientific use is refused:\n  - " + "\n  - ".join([
        *release.manifest.open_requirements, "structural validity is no approval; a scientific release needs a separate approval by a trusted owner identity, and none is enrolled"]))


def status(release: Release) -> dict:
    """Four separate statements (GR29)."""
    m = release.manifest
    return {"release_id": m.release_id, "structurally_valid": True, "retained_population": m.retained_population, "retained_questions": m.populations["retained"].count,
            "scientifically_qualified": m.scientifically_qualified, "scientifically_approved": m.scientifically_approved, "synthetic": m.provenance.synthetic, "open_requirements": m.open_requirements}
