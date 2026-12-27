"""Characterization of the acquired files, one record at a time (GD-P1; EC9-EC24, LC9-LC22).

It counts what is there. It reads local files whose digests were just computed, asks nobody, loads no weights, embeds and compares nothing, and
decides about no record: exact matches are candidates, a preliminary count is no eligible question, and nothing is admitted, grouped or selected.
The rules are those of :mod:`.question_eligibility`, the draws those of :mod:`.sampling`; this module only streams.

Files of an output directory: ``parts/`` one compact row per record without any question text, in blocks with a key and a checksum, which a later
run reuses if both still hold; ``work.sqlite`` is rebuilt from them; ``samples/`` and ``audit/`` are the draws and the worksheets for a person;
``report.json`` holds every result and nothing that depends on time or machine, but for references whose
check did not end in time, which are counted; ``resources.json`` holds the measurements of each run."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Mapping, Optional

from ..contracts.problem import question_digest
from ..data.acquisition import TOKENIZER, AcquisitionPlan, Item, describe, local_state, location, survey
from ..data.adapters import SourceUnit, get_adapter
from ..data.answers import AnswerVerifier, check_reference_answer
from ..data.eligibility import decide
from ..data.readers import iter_csv, iter_jsonl, iter_parquet, parquet_layout
from ..data.standardize import to_problem_record
from ..data.store import atomic_write_json, sha256_file
from ..errors import ConfigError, DependencyUnavailableError, SafetyGateError, SchemaError
from ..storage.ids import content_digest
from . import sampling
from .profile import ProfileConfig, _stratum, load_profile_config
from .projection import Meter, quantity
from .question_eligibility import DISPOSITIONS, ELIGIBLE, EXCLUDED, MEASURED, RenderedPromptCounter, assess_record

if TYPE_CHECKING:  # pragma: no cover
    from ..config.registry import Registry

VERSION = "gd-characterization-v1"
AUDIT_PER_SOURCE = 30
BLOCK_ROWS, BATCH_ROWS = 10_000, 512
QUANTILES = (("median", 0.5), ("p75", 0.75), ("p90", 0.9), ("p95", 0.95), ("p99", 0.99))
CONVENTION = "nearest rank: the smallest measured value with at least the stated share of all measured values at or below it"
BAD = "@malformed"
SYNTHETIC, GENUINE = "synthetic_fixture", "genuine_upstream_files"
STATEMENT = {SYNTHETIC: "synthetic fixtures: nothing here describes a real dataset",
             GENUINE: "counts of the published files at the pinned revisions; no uniqueness, correctness, eligibility or admission follows from them"}
STOPS_BEFORE = ("embeddings", "semantic retrieval", "verification of pairs", "global groups", "the canonical corpus", "selection of a pilot", "any generation")
# Whatever decides the content of a part. A change of one of these files makes every stored part stale.
IMPLEMENTATION = ("data/adapters.py", "data/answers.py", "data/eligibility.py", "data/readers.py", "data/standardize.py", "dedup/characterize.py", "dedup/engine.py",
                  "dedup/profile.py", "dedup/question_eligibility.py", "dedup/sampling.py", "dedup/task_context.py", "generation/models.py", "generation/prompts.py",
                  "contracts/base.py", "contracts/checks.py", "contracts/common.py", "contracts/problem.py", "config/schema.py", "storage/ids.py")


def implementation_sha256() -> str:
    base = Path(__file__).resolve().parents[1]
    return content_digest({f: hashlib.sha256((base / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in IMPLEMENTATION})


def nearest_rank(histogram: Mapping[int, int], share: float) -> Optional[int]:
    """:data:`CONVENTION`. ``histogram``: value -> how often."""
    n, seen = sum(histogram.values()), 0
    rank = math.ceil(share * n - 1e-9)
    for v in sorted(histogram):
        seen += histogram[v]
        if seen >= max(rank, 1):
            return v
    return None


def _jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def _write_rows(path: Path, rows: Iterable[Mapping]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
    tmp.replace(path)
    return sha256_file(path)


@dataclass
class Characterization:
    registry: "Registry"
    plan: AcquisitionPlan
    data_root: Path
    out: Path
    profile_path: Path
    default_profile: Path
    log: Callable[[str], None] = lambda m: None
    stop_after_blocks: Optional[int] = None            # an orderly interruption, for tests and demonstrations
    block_rows: int = BLOCK_ROWS
    meter: Meter = field(default_factory=Meter)

    def __post_init__(self) -> None:
        from .engine import load_dedup_config

        self.data_root, self.out = Path(self.data_root), Path(self.out)
        self.cfg, self.cfg_sha = load_profile_config(self.profile_path)
        if not self.plan.synthetic and Path(self.profile_path).resolve() != Path(self.default_profile).resolve():
            raise SafetyGateError("real files are characterized only with the approved profile configuration of the repository")
        if set(self.cfg.inventory.profiled) != {i.id for i in self.plan.items if i.kind == "discovery"}:
            raise ConfigError("the profile configuration describes other discovery sources than the inventory")
        self.normalization = load_dedup_config()[0].normalization
        self.evidence = SYNTHETIC if self.plan.synthetic else GENUINE
        self.blocks = {"computed": 0, "reused": 0, "stale": 0}
        self.done_rows: Counter = Counter()

    # -- what is there ------------------------------------------------------------------------------------------------------------------------------

    def _inputs(self) -> None:
        """Every present file is hashed again. Something absent is reported; something that changed is refused."""
        local = survey(self.plan, self.registry, self.data_root)
        bad = {k: v for k, v in local.items() if v.state in ("damaged", "unverified")}
        if bad:
            raise SchemaError("files that are not what was acquired are never characterized:\n  - " + "\n  - ".join(x for v in bad.values() for x in v.problems[:3]))
        self.local = local
        self.present = [i for i in self.plan.items if i.kind != TOKENIZER and local[i.id].state == "verified"]
        self.missing = [i.id for i in self.plan.items if local[i.id].state == "missing"]
        self.protected_missing = [i.id for i in self.plan.items if i.kind == "protected" and i.id in self.missing]

    def _tokenizer(self) -> tuple[Optional[RenderedPromptCounter], Optional[str]]:
        """The registered tokenizer from its two local files, through the loader of the generation. Without it nothing is estimated."""
        if TOKENIZER in self.missing:
            return None, "the two tokenizer files were not acquired"
        from ..generation.models import load_research_tokenizer
        from ..generation.prompts import load_generation_config

        item, policy = self.plan.item(TOKENIZER), self.cfg.eligibility.prompt_policy
        if policy is None or policy.model not in self.registry.models:
            raise ConfigError("the profile configuration names no prompt policy")
        model = self.registry.models[policy.model]
        if self.plan.synthetic:
            model = model.model_copy(update={"tokenizer_files_sha256": {f.path: f.sha256 for f in item.files}, "special_tokens": None})
        try:
            tokenizer = load_research_tokenizer(model, local_files_only=True, local_dir=str(location(self.data_root, item, self.registry)))
        except (ConfigError, DependencyUnavailableError) as exc:
            if self._no_libraries():
                return None, "transformers and tokenizers are not installed here"
            raise exc
        generation, _ = load_generation_config(self.registry.config_dir / "generation" / "default.yaml")
        name = ("synthetic:" if self.plan.synthetic else "") + f"{item.repo_id}@{item.revision}"
        return RenderedPromptCounter(tokenizer, policy.prompt_template, generation.prompt_templates[policy.prompt_template], tokenizer_id=name,
                                     synthetic=self.plan.synthetic, expected_suffix=model.chat_template.generation_suffix), None

    @staticmethod
    def _no_libraries() -> bool:
        from importlib.util import find_spec

        return any(find_spec(x) is None for x in ("transformers", "tokenizers", "torch"))

    # -- records ------------------------------------------------------------------------------------------------------------------------------------

    def _columns(self, ds) -> tuple[set[str], set[str]]:
        """(fields that are read, fields that are left in the file): no generated reasoning, no test programs, no solution that supplies no answer."""
        fm, adapter = ds.field_map, get_adapter(ds.adapter)
        left = set(adapter.heavy_columns(ds))
        if fm.answer and fm.solution and fm.solution != fm.answer:
            left.add(fm.solution)
        read = {fm.question, fm.answer, fm.solution, fm.topic, fm.difficulty, fm.source, fm.row_id, *(fm.row_id_fields or ()), *fm.retained_metadata,
                *(r.field for r in fm.answer_kind_rules), *(r.field for r in ds.exclusions)} - {None}
        return read - left, left

    def _rows_of(self, ds, item: Item, f, start: int = 0, only: Optional[set[int]] = None) -> Iterator[tuple[str, dict]]:
        path = location(self.data_root, item, self.registry) / f.path
        read, left = self._columns(ds)
        with open(path, "rb") as fh:
            if f.format == "parquet":
                pf, layout = parquet_layout(fh)
                absent = sorted(read - set(layout.columns))
                if absent:
                    raise SchemaError(f"{item.id}/{f.path}: the registered fields {absent} are not in the file")
                groups = [g.index for g in layout.row_groups if only is None or any(g.first_row <= r < g.first_row + g.num_rows for r in only)]
                yield from iter_parquet(pf, layout, f.path, row_groups=groups, columns=[c for c in layout.columns if c in read], start_row=start, batch_rows=BATCH_ROWS)
            elif f.format == "jsonl":
                for loc, row in iter_jsonl(fh, f.path, start_row=start, malformed=lambda why: {BAD: why}):
                    yield loc, row if BAD in row else {k: v for k, v in row.items() if k not in left}
            else:
                try:
                    for loc, row in iter_csv(fh, f.path, start_row=start):
                        if start == 0 and loc.endswith("#0") and read - set(row):
                            raise SchemaError(f"{item.id}/{f.path}: the registered fields {sorted(read - set(row))} are not in the file")
                        yield loc, {BAD: "a row with too many or too few cells"} if None in row or None in row.values() else row
                except (csv.Error, UnicodeDecodeError) as exc:
                    raise SchemaError(f"{item.id}/{f.path}: the table cannot be read further: {type(exc).__name__}") from exc

    def _record(self, ds, f, loc: str, row: dict):
        """(record, assessment, task context) of one row, only in memory."""
        from .engine import record_task_context

        drafts = get_adapter(ds.adapter).convert(row, SourceUnit(f.config, f.split, f.path, f.format), loc, ds)
        if len(drafts) != 1:
            raise SchemaError(f"{loc}: {len(drafts)} records from one row")
        d = drafts[0]
        check = self._check(d.answer, d.answer_kind)
        rec = to_problem_record(d, ds, self.registry, check=check, eligibility=decide(d, check, ds), provenance=self.provenance,
                                origin="fixture" if self.plan.synthetic else "upstream_snapshot", repo_id=ds.source.repo_id)
        context, e = record_task_context(rec, self.registry), self.cfg.eligibility
        rules = e.sources[ds.id].model_dump(mode="json", exclude_none=True) if ds.id in e.sources else {}
        return rec, assess_record(rec, context, source_rules=rules, supported_formats=e.supported_formats, validated_formats=e.validated_formats,
                                  max_prompt_tokens=e.max_prompt_tokens, tokenizer=self.tokenizer), context

    def _part_row(self, ds, f, loc: str, row: dict) -> dict:
        from .engine import normalize

        out: dict[str, Any] = {"l": loc}
        if BAD in row:
            return {**out, "bad": row[BAD]}
        if absent := sorted(self._columns(ds)[0] - set(row)):                     # possible only where every line has its own fields
            out["absent"] = absent
        try:
            rec, a, context = self._record(ds, f, loc, row)
        except (ValueError, TypeError) as exc:                                   # a value that no record can hold; it is counted, never repaired
            return {**out, "bad": f"no valid record: {type(exc).__name__}"}
        # A field that this run leaves in the file is not missing upstream: it is said as what it is, and only a gap of the source stays a gap.
        left = self._columns(ds)[1]
        unread = {x for x in context.reasons if any(f"'{k}" in x for k in left)}
        codes = [["context_not_read" if r.code == "missing_context" and unread and unread == set(context.reasons) else r.code, r.disposition] for r in a.reasons]
        reasons = [f"not read here: {x}" if x in unread else x for x in context.reasons]
        s = self.cfg.sampling
        text = rec.question if a.participates else None
        published = {k: f"{type(v).__name__}:{str(v)[:60]}" for k in ("synthetic", "problem_is_valid", "solution_is_valid", "question_type")
                     if k in ds.field_map.retained_metadata for v in (rec.source_metadata.get(k),)}
        return {**out, "id": rec.problem_id, "q": rec.question_sha256, "n": None if text is None else question_digest(normalize(text, self.normalization)),
                "t": context.task_sha256 if text is not None and context.complete else None, "ctx": reasons if text is not None else [],
                "d": a.disposition, "r": codes, "o": a.origin, "b": a.reference_basis, "f": a.answer_format,
                "ans": rec.answer_check.status, "ref": rec.reference_answer is not None, "tok": a.prompt["tokens"], "pub": published,
                "st": _stratum(rec, s.strata[ds.id], s.difficulty_band_width.get(ds.id)) if ds.id in s.strata else None}

    # -- parts --------------------------------------------------------------------------------------------------------------------------------------

    def _key(self, item: Item, f) -> str:
        ds = self.registry.datasets[item.id]
        e = self.cfg.eligibility
        return content_digest({
            "version": VERSION, "evidence": self.evidence, "implementation": self.implementation, "repo": item.repo_id, "revision": item.revision, "file": f.path,
            "sha256": self.local[item.id].digests[f.path], "dataset": ds.model_dump(mode="json"), "rules": e.model_dump(mode="json"),
            "strata": [self.cfg.sampling.strata.get(ds.id), self.cfg.sampling.difficulty_band_width.get(ds.id)], "normalization": self.normalization.model_dump(mode="json"),
            "tokenizer": self.tokenizer and self.tokenizer.spec(), "answers": self.verifier.spec(), "block_rows": self.block_rows})

    def _file_parts(self, item: Item, index: int, f) -> list[Path]:
        ds, base = self.registry.datasets[item.id], self.out / "parts" / item.id
        key, paths, start, n = self._key(item, f), [], 0, 0
        while True:                                                               # the longest beginning that is still valid
            part, about = base / f"{index:03d}-{n:05d}.jsonl", base / f"{index:03d}-{n:05d}.json"
            if not about.is_file():
                break
            try:
                c = json.loads(about.read_text(encoding="utf-8"))
                ok = c["key"] == key and c["start"] == start and part.is_file() and sha256_file(part) == c["sha256"]
            except (ValueError, KeyError, TypeError):
                ok = False
            if not ok:
                self.blocks["stale"] += 1
                break
            paths.append(part)
            self.blocks["reused"] += 1
            start, n = c["start"] + c["rows"], n + 1
            if c["last"]:
                return paths
        rows = self._rows_of(ds, item, f, start)
        ahead = next(rows, None)
        while True:
            if self.stop_after_blocks is not None and self.blocks["computed"] >= self.stop_after_blocks:
                raise Interrupted(f"stopped after {self.blocks['computed']} new blocks, as requested")
            block = []
            while ahead is not None and len(block) < self.block_rows:
                block.append(self._part_row(ds, f, *ahead))
                ahead = next(rows, None)
            part = base / f"{index:03d}-{n:05d}.jsonl"
            sha = _write_rows(part, block)
            atomic_write_json(part.with_suffix(".json"), {"key": key, "start": start, "rows": len(block), "last": ahead is None, "sha256": sha})
            self.blocks["computed"] += 1
            self.done_rows[item.id] += len(block)
            paths.append(part)
            start, n = start + len(block), n + 1
            self.log(f"{item.id}/{f.path}: {start} rows")
            if ahead is None:
                return paths

    # -- index ------------------------------------------------------------------------------------------------------------------------------------------

    def _index(self, parts: Mapping[str, list[tuple[str, Path]]]) -> sqlite3.Connection:
        path = self.out / "work.sqlite"
        for p in (path, path.with_name(path.name + "-journal")):
            p.unlink(missing_ok=True)                                             # a derived index of this directory, rebuilt from the parts
        db = sqlite3.connect(str(path))
        db.executescript("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA temp_store=FILE; PRAGMA cache_size=-65536;"
                         "CREATE TABLE rec (ds TEXT, prot INT, split TEXT, file TEXT, loc TEXT, bad TEXT, id TEXT, q TEXT, n TEXT, t TEXT, d TEXT, excl INT, ref INT, tok INT,"
                         " st TEXT, hit INT DEFAULT 0)")
        for item in self.present:
            splits = {f.path: f.split for f in item.files}
            for name, part in parts[item.id]:
                db.executemany("INSERT INTO rec (ds, prot, split, file, loc, bad, id, q, n, t, d, excl, ref, tok, st) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                    (item.id, item.kind == "protected", splits[name], name, r["l"], r.get("bad"), r.get("id"), r.get("q"), r.get("n"), r.get("t"), r.get("d"),
                     any(x[1] == EXCLUDED for x in r.get("r", ())), r.get("ref"), r.get("tok"), r.get("st")) for r in _jsonl(part)))
        for c in ("q", "n", "t", "id"):
            db.execute(f"CREATE INDEX by_{c} ON rec ({c}, ds)")
        db.execute("UPDATE rec SET hit = 1 WHERE prot = 0 AND n IS NOT NULL AND n IN (SELECT n FROM rec WHERE prot = 1 AND n IS NOT NULL)")
        db.commit()
        return db

    def _gaps(self, db: sqlite3.Connection) -> dict[str, list[str]]:
        """Why a discovery record cannot be called compared with every protected question: a source is absent, has another number of rows than
        registered, or has rows whose question nobody could read."""
        out = {k: ["not acquired"] for k in self.protected_missing}
        for i in self.present:
            if i.kind != "protected":
                continue
            found = dict(db.execute("SELECT split, COUNT(*) FROM rec WHERE ds = ? GROUP BY split", (i.id,)))
            unread = db.execute("SELECT COUNT(*) FROM rec WHERE ds = ? AND n IS NULL", (i.id,)).fetchone()[0]
            why = [f"{found} rows, {i.rows} expected"] if found != (i.rows or {}) else []
            why += [f"{unread} rows without a question that could be compared"] if unread else []
            if why:
                out[i.id] = why
        return out

    def _matches(self, db: sqlite3.Connection, column: str) -> dict:
        """Records with the same key, inside a source, between sources and between discovery and protected data. Pairs are counted, never listed."""
        kind = {i.id: i.kind for i in self.present}
        within: dict[str, Counter] = {i.id: Counter() for i in self.present}
        across: dict[str, Counter] = {}
        whole, guarded, hits = Counter(), Counter(), {i.id: Counter() for i in self.present if i.kind == "discovery"}

        def close(c: dict[str, int]) -> None:
            total = sum(c.values())
            whole.update(records=total, distinct=1, pairs=total * (total - 1) // 2, groups=int(total > 1), records_in_groups=total if total > 1 else 0)
            for ds, k in c.items():
                within[ds].update(records=k, distinct=1, groups=int(k > 1), records_in_groups=k if k > 1 else 0, repeated=k - 1, pairs=k * (k - 1) // 2)
            names = sorted(c)
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    across.setdefault(f"{a} | {b}", Counter()).update({"groups": 1, f"records_of_{a}": c[a], f"records_of_{b}": c[b], "pairs": c[a] * c[b]})
            p = sum(k for ds, k in c.items() if kind[ds] == "protected")
            if p and total > p:
                guarded.update(groups=1, discovery_records=total - p, protected_records=p, pairs=p * (total - p))
                for ds, k in c.items():
                    if kind[ds] == "discovery":
                        hits[ds].update(groups=1, records=k)

        now, c = None, {}
        for key, ds, k in db.execute(f"SELECT {column}, ds, COUNT(*) FROM rec WHERE {column} IS NOT NULL GROUP BY {column}, ds ORDER BY {column}, ds"):
            if key != now and c:
                close(c)
                c = {}
            now, c[ds] = key, k
        if c:
            close(c)
        w = {k: {x: v[x] for x in ("records", "distinct", "groups", "records_in_groups", "repeated", "pairs")} for k, v in within.items()}
        x = {k: dict(sorted(v.items())) for k, v in sorted(across.items())}
        out = {"all": {k: whole[k] for k in ("records", "distinct", "groups", "records_in_groups", "pairs")}, "within_sources": w, "between_sources": x,
               "discovery_and_protected": {**{k: guarded[k] for k in ("groups", "discovery_records", "protected_records", "pairs")},
                                           "records_by_source": {k: {"groups": v["groups"], "records": v["records"]} for k, v in hits.items()}}}
        out["reconciled"] = (whole["pairs"] == sum(v["pairs"] for v in w.values()) + sum(v["pairs"] for v in x.values())
                             and whole["records"] == sum(v["records"] for v in w.values()) and all(v["records"] == v["distinct"] + v["repeated"] for v in w.values()))
        return out

    # -- one source -----------------------------------------------------------------------------------------------------------------------------------

    def _source(self, db: sqlite3.Connection, item: Item, parts: list[tuple[str, Path]]) -> dict:
        c = {k: Counter() for k in ("reasons", "bad", "origin", "basis", "format", "answers", "context", "dispositions", "outcomes", "combinations")}
        pub: dict[str, Counter] = {}
        absent: Counter = Counter()
        rows = text = incomplete = 0
        screened = not self.protected_gaps
        for name, part in parts:
            hit = {r[0] for r in db.execute("SELECT loc FROM rec WHERE ds = ? AND file = ? AND hit = 1", (item.id, name))} if item.kind == "discovery" else set()
            for r in _jsonl(part):
                rows += 1
                absent.update(r.get("absent", ()))
                if "bad" in r:
                    c["bad"][r["bad"]] += 1
                    c["outcomes"]["malformed"] += 1
                    continue
                text += r["q"] is not None
                codes = sorted({x[0] for x in r["r"]})
                c["reasons"].update(codes)
                c["combinations"]["+".join(codes) or "none"] += 1
                c["origin"][r["o"]] += 1
                c["basis"][r["b"]] += 1
                c["format"][r["f"] or "none"] += 1
                c["answers"][r["ans"]] += 1
                c["context"].update(r["ctx"])
                incomplete += bool(r["ctx"])
                c["dispositions"][r["d"]] += 1
                for k, v in r["pub"].items():
                    pub.setdefault(k, Counter())[v] += 1
                # exactly one outcome per record; a match with protected data outranks every open question about the record
                outcome = "protected_source" if item.kind == "protected" else "excluded" if r["d"] == EXCLUDED else "protected_match" if r["l"] in hit else \
                    r["d"] if r["d"] != ELIGIBLE else "prompt_length_unmeasured" if r["tok"] is None else "protected_screening_incomplete" if not screened else "preliminary_candidate"
                c["outcomes"][outcome] += 1
        expected = item.rows or {}
        found = dict(db.execute("SELECT split, COUNT(*) FROM rec WHERE ds = ? GROUP BY split", (item.id,)))
        ids = db.execute("SELECT COUNT(*), COALESCE(SUM(k), 0), COALESCE(SUM(k - 1), 0) FROM (SELECT COUNT(*) AS k FROM rec WHERE ds = ? AND id IS NOT NULL GROUP BY id HAVING k > 1)", (
            item.id,)).fetchone()
        records = rows - sum(c["bad"].values())
        lengths = dict(db.execute("SELECT tok, COUNT(*) FROM rec WHERE ds = ? AND tok IS NOT NULL GROUP BY tok", (item.id,)))
        ds = self.registry.datasets[item.id]
        if rows and absent[ds.field_map.question] == records:
            raise SchemaError(f"{item.id}: the registered field {ds.field_map.question!r} is in none of its rows")
        plain = {k: dict(sorted(v.items(), key=lambda kv: (-kv[1], kv[0]))) for k, v in c.items()}
        outcomes = {**dict.fromkeys(("malformed", "protected_source") if item.kind == "protected" else (
            "malformed", "excluded", "protected_match", "quarantined", "pending", "prompt_length_unmeasured", "protected_screening_incomplete", "preliminary_candidate"), 0), **plain["outcomes"]}
        return {
            "kind": item.kind, "repo_id": item.repo_id, "revision": item.revision, "origin_of_the_files": self.evidence, "terms": item.terms,
            "files": [{"path": f.path, "bytes": f.size, "sha256": self.local[item.id].digests[f.path], "split": f.split, "rows": k} for f in item.files
                      for k in (db.execute("SELECT COUNT(*) FROM rec WHERE ds = ? AND file = ?", (item.id, f.path)).fetchone()[0],)],
            "bytes": item.bytes, "rows": rows, "rows_by_split": found, "expected_rows": expected, "rows_as_expected": found == expected,
            "fields_read": sorted(self._columns(ds)[0]), "fields_left_in_the_files": sorted(self._columns(ds)[1]), "schema": {"columns": self._types(item), "rows_without_a_registered_field": dict(sorted(absent.items()))},
            "malformed": {"rows": sum(c["bad"].values()), "reasons": plain["bad"]}, "records": records, "records_with_a_question": text,
            "repeated_identifiers": {"identifiers": ids[0], "records": ids[1], "beyond_the_first": ids[2]},
            "origin": plain["origin"], "publisher_statements": {k: dict(sorted(v.items(), key=lambda kv: (-kv[1], kv[0]))) for k, v in sorted(pub.items())},
            "references": {"basis": plain["basis"], "check": plain["answers"], "format": plain["format"], "missing": plain["basis"].get("missing", 0),
                           "undecided_in_time": sum(c["answers"][k] for k in ("timeout", "error"))},
            "context": {"without_complete_context": incomplete, "reasons": plain["context"]},
            "dispositions": {d: c["dispositions"][d] for d in DISPOSITIONS}, "reasons_overlapping": plain["reasons"], "reason_combinations_exclusive": plain["combinations"],
            "outcomes_exclusive": outcomes, "prompt": self._lengths(lengths, text),
            "reconciled": rows == records + sum(c["bad"].values()) == sum(outcomes.values()) and records == sum(c["dispositions"].values()) == sum(c["combinations"].values())}

    def _types(self, item: Item) -> dict:
        """Stored types of the fields that are read; a text format has none."""
        read, out = self._columns(self.registry.datasets[item.id])[0], {}
        for f in item.files:
            if f.format == "parquet":
                with open(location(self.data_root, item, self.registry) / f.path, "rb") as fh:
                    for k, v in parquet_layout(fh)[1].schema.items():
                        if k in read:
                            out.setdefault(k, set()).add(v)
        return {k: sorted(v) for k, v in sorted(out.items())}

    def _lengths(self, histogram: Mapping[int, int], text: int) -> dict:
        n, limit = sum(histogram.values()), self.cfg.eligibility.max_prompt_tokens
        over = sum(v for k, v in histogram.items() if limit is not None and k > limit)
        return {"measured": n, "unmeasurable": text - n, "why_unmeasured": self.no_tokenizer if text - n else None, "of": MEASURED, "limit_tokens": limit,
                "min": min(histogram, default=None), **{k: nearest_rank(histogram, p) for k, p in QUANTILES}, "max": max(histogram, default=None),
                "over_the_limit": over if n else None, "fraction_over_the_limit": over / n if n else None, "quantiles": CONVENTION,
                "overlength": "never cut; it stays in the deduplication and is excluded from generation"}

    # -- draws ------------------------------------------------------------------------------------------------------------------------------------------

    def _sample(self, db: sqlite3.Connection, name: str) -> dict:
        s = self.cfg.sampling
        got = sampling.stream_stratified_sample(
            lambda: db.execute("SELECT id, st FROM (SELECT id, st, MIN(rowid) FROM rec WHERE ds = ? AND id IS NOT NULL GROUP BY id)", (name,)),
            s.characterization_per_source, seed=s.seed, purpose=f"characterization|{name}")
        atomic_write_json(self.out / "samples" / f"{name}.json", got)
        return got

    def _audit(self, db: sqlite3.Connection, item: Item, sample: dict) -> dict:
        """Up to 30 records of the sample that have a question and a reference and no reason that excludes them, in one drawn order, no wording twice."""
        by = {r["record_id"]: r for r in sample["rows"]}
        first = lambda i: db.execute("SELECT file, loc, n, excl, ref FROM rec WHERE id = ? AND ds = ? ORDER BY rowid LIMIT 1", (i, item.id)).fetchone()  # noqa: E731
        about = {i: first(i) for i in by}
        relevant = [i for i, (_, _, n, excl, ref) in about.items() if n is not None and ref and not excl]
        chosen, seen, twice = [], set(), 0
        for i in sampling.draw_order(relevant, seed=self.cfg.sampling.seed, purpose=f"reference-audit|{item.id}"):
            if len(chosen) == AUDIT_PER_SOURCE:
                break
            if about[i][2] in seen:
                twice += 1
                continue
            seen.add(about[i][2])
            chosen.append(i)
        texts = self._texts(item, {(about[i][0], about[i][1]) for i in chosen})
        rows = [{"audit_id": f"{item.id}-{k:02d}", "evidence": self.evidence, "source": item.id, "revision": item.revision, "record_id": i, "locator": about[i][1],
                 **texts[about[i][1]], "drawn_from": {"stratum": by[i]["stratum"], "inclusion_probability_in_the_sample": by[i]["inclusion_probability"]},
                 "review": {"status": "unreviewed", "reviewer": None, "reference_correct": None, "notes": None}} for k, i in enumerate(chosen, 1)]
        target, seal = self.out / "audit" / f"{item.id}.jsonl", self.out / "audit" / f"{item.id}.json"
        content = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
        sha = hashlib.sha256(content).hexdigest()
        if target.exists():
            known = json.loads(seal.read_text(encoding="utf-8"))["sha256"] if seal.is_file() else None
            if sha256_file(target) != known and sha256_file(target) != sha:                # somebody worked in it
                if known != sha:
                    raise SafetyGateError(f"{target} was edited, and the draw is another one now. Nothing is overwritten: continue in a new directory")
            elif sha256_file(target) != sha:
                target.write_bytes(content)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        atomic_write_json(seal, {"sha256": sha})
        return {"planned": AUDIT_PER_SOURCE, "drawn": len(rows), "shortfall": AUDIT_PER_SOURCE - len(rows), "from_sample_records": len(by), "relevant_in_the_sample": len(relevant),
                "skipped_as_the_same_wording": twice, "worksheet_sha256": sha, "status": "unreviewed"}

    def _texts(self, item: Item, wanted: set[tuple[str, str]]) -> dict[str, dict]:
        ds, out = self.registry.datasets[item.id], {}
        for f in item.files:
            rows = {int(loc.rsplit("#", 1)[1]) for name, loc in wanted if name == f.path}
            for loc, row in self._rows_of(ds, item, f, min(rows), rows) if rows else ():
                if int(loc.rsplit("#", 1)[1]) in rows:
                    rec, a, _ = self._record(ds, f, loc, row)
                    out[loc] = {"question": rec.question, "reference": rec.reference_answer, "topic": rec.topic, "difficulty": rec.difficulty, "source_metadata": rec.source_metadata,
                                "parser": {**rec.answer_check.model_dump(mode="json"), "format": a.answer_format, "says": "that the reference can be read, never that it is correct"},
                                "open_reasons": sorted(a.codes)}
                    if len(out) == len(wanted):
                        break
        if {loc for _, loc in wanted} - set(out):
            raise SchemaError(f"{item.id}: a drawn record is not where it was read")
        return out

    # -- run --------------------------------------------------------------------------------------------------------------------------------------------

    def run(self, resume: bool = False) -> dict:
        from ..data.pipeline import build_provenance

        if self.out.exists() and any(self.out.iterdir()) and not resume:
            raise ConfigError(f"{self.out} is not empty; continue it with --resume or name a new directory")
        self.out.mkdir(parents=True, exist_ok=True)
        with self.meter.stage("hash every input"):
            self._inputs()
        if not self.present:
            raise ConfigError(f"nothing to characterize below {self.data_root}: no dataset of the inventory was acquired")
        self._claim()
        with self.meter.stage("tokenizer"):
            self.tokenizer, self.no_tokenizer = self._tokenizer()
        self.implementation = implementation_sha256()
        self.provenance = build_provenance(self.registry, "fixture" if self.plan.synthetic else "upstream_snapshot", "full", datetime.now(timezone.utc))
        self.verifier = AnswerVerifier()
        self._check = lru_cache(maxsize=65536)(lambda raw, kind: check_reference_answer(raw, kind, self.verifier))
        try:
            parts = {}
            for item in self.present:
                with self.meter.stage(f"records of {item.id}"):
                    parts[item.id] = [(f.path, p) for n, f in enumerate(sorted(item.files, key=lambda f: f.path)) for p in self._file_parts(item, n, f)]
            report = self._report(parts)
        finally:
            self.verifier.close()
            self._resources()
        return report

    def _claim(self) -> None:
        """An output directory holds one kind of evidence for ever. Everything else is in the key of each part."""
        path, mine = self.out / "identity.json", {"version": VERSION, "evidence": self.evidence}
        if path.is_file():
            if json.loads(path.read_text(encoding="utf-8")) != mine:
                raise SafetyGateError(f"{self.out} belongs to another version or another kind of evidence")
        elif any(self.out.iterdir()):
            raise ConfigError(f"{self.out} is no output directory of a characterization")
        else:
            atomic_write_json(path, mine)

    def _report(self, parts: Mapping[str, list[tuple[str, Path]]]) -> dict:
        with self.meter.stage("index and exact matches"):
            db = self._index(parts)
        try:
            self.protected_gaps = self._gaps(db)
            with self.meter.stage("counts"):
                sources = {i.id: self._source(db, i, parts[i.id]) for i in self.present}
                matches = {"byte_identical_question": self._matches(db, "q"), "identical_complete_task": self._matches(db, "t"), "normalized_text": self._matches(db, "n")}
            with self.meter.stage("samples and audit worksheets"):
                samples, audits = {}, {}
                for i in self.present:
                    if i.kind == "discovery":
                        got = self._sample(db, i.id)
                        samples[i.id] = {k: got[k] for k in ("requested", "achieved", "frame_size", "shortfall", "state", "strata")}
                        audits[i.id] = self._audit(db, i, got)
            total = {k: sum(s["prompt"][k] or 0 for s in sources.values()) for k in ("measured", "unmeasurable")}
            all_lengths = dict(db.execute("SELECT tok, COUNT(*) FROM rec WHERE prot = 0 AND tok IS NOT NULL GROUP BY tok"))
        finally:
            db.close()
        unusual = [f"{k}: {s['rows_by_split']} rows, {s['expected_rows']} expected" for k, s in sources.items() if not s["rows_as_expected"]]
        ok = all(s["reconciled"] for s in sources.values()) and all(m["reconciled"] for m in matches.values())
        if not ok:
            raise SchemaError("the counts do not add up; no report is written")
        discovery = {k: s for k, s in sources.items() if s["kind"] == "discovery"}
        body = {
            "document": "gd-characterization/1", "evidence": self.evidence, "statement": STATEMENT[self.evidence], "inventory": describe(self.plan)["totals"],
            "identity": {"inventory_sha256": self.plan.sha256, "implementation_sha256": self.implementation, "profile_config_sha256": self.cfg_sha,
                         "tokenizer": self.tokenizer and self.tokenizer.spec(), "answers": self.verifier.spec(), "normalization": self.normalization.model_dump(mode="json")},
            "completeness": {"status": "partial" if self.missing or self.protected_gaps or total["unmeasurable"] else "complete", "missing": self.missing, "prompt_lengths_unmeasured_because": self.no_tokenizer,
                             "protected_inventory": {"complete": not self.protected_gaps, "missing": self.protected_missing, "why_not": self.protected_gaps},
                             "protected_screening": "exact and normalized text against the complete protected inventory; other wordings were not looked for" if not self.protected_gaps
                             else "INCOMPLETE: no record can be called free of protected matches", "unexpected_rows": unusual},
            "sources": sources, "discovery_total": {
                "rows": sum(s["rows"] for s in discovery.values()), "records": sum(s["records"] for s in discovery.values()),
                "outcomes_exclusive": dict(sum((Counter(s["outcomes_exclusive"]) for s in discovery.values()), Counter())),
                "prompt": self._lengths(all_lengths, sum(s["records_with_a_question"] for s in discovery.values()))},
            "exact_matches": {**matches, "meaning": "matches of text are candidates: neither the same task nor, without a match, a unique one is established"},
            "samples": {"seed": self.cfg.sampling.seed, "design": sampling.DESIGN_VERSION, "sources": samples},
            "reference_audit": {"sources": audits, "says": "30 records per source are for reading. They cannot certify an error rate below one percent, no rate is claimed, "
                                                           "and no threshold is set"},
            "reconciled": ok, "stops_before": list(STOPS_BEFORE), "permits": []}
        body["result_sha256"] = content_digest(body)
        atomic_write_json(self.out / "report.json", body)
        return body

    def _resources(self) -> None:
        """Measured in this run; one entry per run, also of one that ended early."""
        path = self.out / "resources.json"
        runs = json.loads(path.read_text(encoding="utf-8"))["runs"] if path.is_file() else []
        seconds = {r["stage"]: r["wall"]["value"] for r in self.meter.stages}
        runs.append({
            "at": datetime.now(timezone.utc).isoformat(), "blocks": dict(self.blocks), "stages": self.meter.stages, "answer_checks": {"timeouts": self.verifier.timeouts, "restarts": self.verifier.restarts},
            "rows_computed": dict(self.done_rows), "rows_per_second": {k: quantity(n / seconds[f"records of {k}"] if seconds.get(f"records of {k}") else None, "rows/s", "estimated",
                                                                              "computed rows / measured wall time on this machine") for k, n in self.done_rows.items() if n},
            "output_bytes": quantity(sum(p.stat().st_size for p in self.out.rglob("*") if p.is_file()), "bytes", "measured", "files of this directory"),
            "limits": "peak memory is that of this process since its start; the process that checks the answers is not in it"})
        atomic_write_json(path, {"evidence": self.evidence, "runs": runs})


class Interrupted(SchemaError):
    """An orderly stop that was asked for."""
