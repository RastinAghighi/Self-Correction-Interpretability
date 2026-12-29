"""Synthetic material for the V0 deduplication (test-only): questions, a scripted embedder, a scripted Batch provider and small inventories.

The questions are invented. Their relationships follow from a tag: in ``case 17.3`` the family is 17 and the member 3. The same tag means the same task, the same
family a shared specific derivation, everything else no relationship. Nothing here says anything about a real model, a real provider or real questions."""

from __future__ import annotations

import hashlib
import json
import re
import zlib
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence

import numpy as np

from ..contracts.problem import question_digest
from ..data.store import atomic_write_json
from ..dedup.engine import load_dedup_config, normalize
from ..dedup.v0.config import V0PipelineConfig
from ..dedup.v0.processing import ExternalProcessing
from ..dedup.v0.records import make_row
from ..dedup.v0.scope import DOCUMENT, Inventory, V0Scope, ids_digest, write_jsonl
from ..storage.ids import content_digest, problem_id

ACTIVE, PROTECTED = "numinamath_1_5", ("gsm8k", "math500")
TAG = re.compile(r"case (\d+)\.(\d+)")


# -- questions -----------------------------------------------------------------------------------------------------------------------------------------------


def item(text: Optional[str], *, source: str = ACTIVE, answer: Optional[str] = "1", collection: str = "olympiads", rank: int = 0, context: str = "complete", row: Optional[int] = None,
         answer_status: str = "parsed") -> dict:
    return {"text": text, "source": source, "answer": answer, "collection": collection, "rank": rank, "context": context, "row": row, "answer_status": answer_status}


def rows_of(items: Iterable[Mapping]) -> Iterator[dict]:
    """The input rows of the pipeline for these items. Ids depend on source and row number only."""
    normalization = load_dedup_config()[0].normalization
    for i, x in enumerate(items):
        prot, row = x["source"] != ACTIVE, str(i if x["row"] is None else x["row"])
        rid = problem_id(x["source"], "0" * 40, "default", "test" if prot else "train", row)
        has = x["text"] is not None
        m = {"source_record_id": rid, "dataset_id": x["source"], "dataset_revision": "0" * 40, "source_config": "default", "source_split": "test" if prot else "train", "original_row_id": row,
             "question_sha256": question_digest(x["text"]) if has else "0" * 64, "question_text": None, "reference_answer": x["answer"], "reference_solution_available": None, "difficulty": None,
             "difficulty_scale": None, "domain": [], "license": None, "redistribution": "unknown", "answer_verification": x["answer_status"], "protected": prot}
        yield make_row(m, n=question_digest(normalize(x["text"], normalization)) if has else None, t=content_digest(["task", x["text"]]) if has and x["context"] == "complete" else None,
                       context=x["context"], text=x["text"], rendering=x["text"], answer_status=x["answer_status"], reliability="source_reported", rank=x["rank"], collection=None if prot else x["collection"])


def scope(items: Sequence[Mapping], **change: Any) -> V0Scope:
    n = sum(x["source"] == ACTIVE for x in items)
    prot = sorted({x["source"] for x in items} - {ACTIVE})
    zero = "0" * 64
    return V0Scope.model_validate({
        "schema_version": 1, "scope_id": "v0-discovery-universe-1-test", "evidence_status": "synthetic_fixture", "active_source": ACTIVE, "collections": sorted({x["collection"] for x in items}),
        "deferred": {"deepmath_103k": "synthetic"}, "retired": {}, "protected": prot, "historical_rows": {ACTIVE: n, "deepmath_103k": 1, **{p: sum(x["source"] == p for x in items) for p in prot}},
        "excluded_diagnostic_codes": [], "evidence": {k: zero for k in ("characterization_result_sha256", "characterization_implementation_sha256", "characterization_rows_sha256", "audit_worksheet_sha256", "frame_record_ids_sha256",
                                                                       "exclusions_header_sha256", "exclusions_sha256", "remaining_record_ids_sha256", "diagnostics_sha256")} | {"frame_records": n, "exclusions": 0},
        "expected_active": {"minimum": n, "maximum": n}, **change})


def write_inventory(directory: Path, items: Sequence[Mapping]) -> Inventory:
    """An inventory in the written form, without the evidence of a characterization: for tests that start behind the reconciliation."""
    directory = Path(directory)
    directory.mkdir(parents=True)
    s = scope(items)
    rows = sorted(rows_of(items), key=lambda r: r["membership"]["source_record_id"])
    line = lambda r: {"id": r["membership"]["source_record_id"], "source": r["membership"]["dataset_id"], "locator": f"f#{r['membership']['original_row_id']}",  # noqa: E731
                      "q": r["membership"]["question_sha256"] if r["text"] is not None else None, "n": r["n"], "t": r["t"], **({} if r["membership"]["protected"] else {"collection": r["collection"]})}
    mine = [r for r in rows if not r["membership"]["protected"]]
    files = {"active.jsonl": write_jsonl(directory / "active.jsonl", map(line, mine)),
             "protected.jsonl": write_jsonl(directory / "protected.jsonl", (line(r) for r in rows if r["membership"]["protected"])), "archived_overlap.jsonl": write_jsonl(directory / "archived_overlap.jsonl", [])}
    h = {"document": DOCUMENT, "scope": s.model_dump(mode="json"), "scope_sha256": content_digest(s.model_dump(mode="json")), "evidence": s.evidence_status,
         "historical": {"sources": {k: {"rows": v, "revision": "0" * 40} for k, v in s.historical_rows.items()}, "rows": sum(s.historical_rows.values())}, "derivation": {},
         "active": {"records": len(mine), "ids_sha256": ids_digest(r["membership"]["source_record_id"] for r in mine), "revision": "0" * 40},
         "protected": {"records": files["protected.jsonl"][0], "sources": {p: s.historical_rows[p] for p in s.protected}}, "archived_overlap": {"links": 0, "by_kind": {}},
         "files": {k: {"rows": n, "sha256": d} for k, (n, d) in files.items()}, "limits": ["synthetic"]}
    atomic_write_json(directory / "inventory.json", {**h, "inventory_sha256": content_digest(h)})
    return Inventory(directory)


def source(items: Sequence[Mapping], units: int = 3) -> Iterator[tuple[str, Iterator[dict]]]:
    rows = list(rows_of(items))
    for u in range(units):
        yield f"part-{u}", iter(rows[u::units])


NOUNS = ("crates", "lamps", "tiles", "boats", "coins", "ropes", "books", "wheels", "stamps", "pears", "cups", "flags", "nails", "seeds", "drums", "masks", "forks", "kites", "bells", "gloves")
VERBS = ("sorts", "paints", "counts", "stacks", "sells", "moves", "wraps", "weighs", "lends", "marks")


SYLLABLES = ("ba", "ko", "ri", "tem", "lu", "sha", "no", "vi", "dar", "pel", "mi", "gor", "fa", "zun", "te", "hol")


def question(family: int, member: int, wording: int = 0) -> str:
    """A question whose words depend on the family, whose numbers depend on the member and whose phrasing depends on the wording. The invented names keep
    different families lexically apart."""
    seed = hashlib.sha512(f"family|{family}".encode()).digest()
    h = lambda k, n: seed[k] % n                                                 # noqa: E731
    names = ["".join(SYLLABLES[seed[8 + 3 * i + j] % 16] for j in range(3)) for i in range(16)]
    a, b, v = NOUNS[h(1, 20)], NOUNS[h(2, 20)], VERBS[h(3, 10)]
    story = f"{' '.join(names[:8])} {v} {member + 7} {a} and {h(4, 90) + 5} {b}; {' '.join(names[8:])}"
    head = (f"Case {family}.{member}: {story}", f"Look at case {family}.{member}. Every day {story}", f"{story} (case {family}.{member})")[wording % 3]
    return f"{head}. How many {a if h(5, 2) else b} after {h(6, 40) + 3} days?" + (f" Version {wording}." if wording > 2 else "")


def population(families: int, protected: int, *, seed: int = 0) -> list[dict]:
    """Families of one to four questions; every seventh question has a second wording, some protected questions share a family or a task with the active ones."""
    out = []
    cols = ("cn_k12", "olympiads", "aops_forum", "cn_contest")
    for f in range(families):
        for m in range(1 + (f * 7 + seed) % 4 if f % 5 == 0 else 1):
            out.append(item(question(f, m), collection=cols[f % 4], answer=str(f + m)))
            if (f + m) % 7 == 0:
                out.append(item(question(f, m, 1), collection=cols[(f + 1) % 4], answer=str(f + m)))
    for p in range(protected):
        f, m, w = (p, 0, 2) if p % 20 == 0 else (p, 9, 0) if p % 20 == 1 else (families + p, 0, 0)
        out.append(item(question(f, m, w), source=PROTECTED[p % 2], answer=str(f + m)))
    return out


# -- components -----------------------------------------------------------------------------------------------------------------------------------------------


class FamilyEmbedder:
    """Questions of one family point into nearly the same direction (cosine about 0.95); ``far`` lists families without this property (missed by design)."""

    test_only = True

    def __init__(self, dim: int = 64, *, share: float = 0.97, tokens_per_word: int = 1, version: str = "1"):
        self.dim, self.share, self.tokens_per_word, self.version, self.encoded = dim, share, tokens_per_word, version, 0

    def spec(self) -> dict:
        return {"backend": "family-fixture", "dim": self.dim, "share": self.share, "tokens_per_word": self.tokens_per_word, "version": self.version, "test_only": True}

    def _direction(self, key: str) -> np.ndarray:
        v = np.random.default_rng(int.from_bytes(hashlib.sha256(f"{self.version}|{key}".encode()).digest()[:8], "big")).standard_normal(self.dim)
        return v / np.linalg.norm(v)

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        return [2 + self.tokens_per_word * max(1, len(t.split())) for t in texts]

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        self.encoded += len(texts)
        out = np.empty((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            m = TAG.search(t.lower())
            own = self._direction("text|" + t)
            out[i] = own if m is None else self.share * self._direction("family|" + m.group(1)) + (1 - self.share ** 2) ** 0.5 * own
        return out


class LexicalEmbedder(FamilyEmbedder):
    """Character trigrams: for questions without tags."""

    def spec(self) -> dict:
        return {**super().spec(), "backend": "trigram-fixture"}

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        self.encoded += len(texts)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            t = " ".join(t.lower().split())
            for j in range(max(1, len(t) - 2)):
                out[i, zlib.crc32(t[j:j + 3].encode()) % self.dim] += 1
        return out


def answer(equivalence: str, leakage: str, basis: Sequence[str] = (), reason: str = "other") -> dict:
    return {"equivalence": equivalence, "leakage_relevance": leakage, "leakage_basis": list(basis), "reason": reason}


SAME = answer("equivalent", "leakage_relevant", ["mathematical_equivalence"], "same_task")
LEAK = answer("not_equivalent", "leakage_relevant", ["shared_problem_specific_derivation"], "shared_specific_derivation")
DIFFERENT = answer("not_equivalent", "not_leakage_relevant", [], "only_shared_concepts_or_procedure")
UNSURE = answer("uncertain", "uncertain", [], "insufficient_information")


def truth(a: str, b: str) -> dict:
    x, y = TAG.search(a.lower()), TAG.search(b.lower())
    if a == b:
        return SAME
    if not x or not y or x.group(1) != y.group(1):
        return DIFFERENT
    return SAME if x.group(2) == y.group(2) else LEAK


class FakeProvider:
    """A Batch provider in a directory: other processes see the same batches. ``behaviour.json`` changes how it acts:

    ``lose_acknowledgement`` (n submissions create the batch and then fail), ``refuse_connection`` (n submissions fail before anything exists), ``answer_share`` (part of the requests that a
    batch answers before it expires), ``script`` (model -> {"tag|tag": answer, raw text, or {"status": code}}), ``returned_model``, ``order`` (seed of the order of the results)."""

    test_only = True

    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    @property
    def behaviour(self) -> dict:
        p = self.dir / "behaviour.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}

    def set(self, **values: Any) -> None:
        atomic_write_json(self.dir / "behaviour.json", {**self.behaviour, **values})

    def _batches(self) -> list[dict]:
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.dir.glob("batch_*.json"))]

    def create(self, data: bytes, *, endpoint: str, window: str, metadata: Mapping[str, str]) -> dict:
        b = self.behaviour
        if b.get("refuse_connection"):
            self.set(refuse_connection=b["refuse_connection"] - 1)
            raise ConnectionError("nobody answered")
        n = len(self._batches())
        batch = {"id": f"batch_{n:04d}", "status": "in_progress", "metadata": dict(metadata), "endpoint": endpoint, "completion_window": window}
        (self.dir / f"input_{n:04d}.jsonl").write_bytes(data)
        atomic_write_json(self.dir / f"batch_{n:04d}.json", batch)
        if b.get("lose_acknowledgement"):
            self.set(lose_acknowledgement=b["lose_acknowledgement"] - 1)
            raise TimeoutError("the answer was lost")
        return {"id": batch["id"], "status": batch["status"]}

    def find(self, manifest: str) -> list[dict]:
        return [b for b in self._batches() if b["metadata"].get("manifest") == manifest]

    def finish(self, batch: Optional[str] = None) -> None:
        """Time passes: running batches end."""
        share = self.behaviour.get("answer_share", 1.0)
        for b in self._batches():
            if b["status"] == "in_progress" and batch in (None, b["id"]):
                atomic_write_json(self.dir / f"{b['id']}.json", {**b, "status": "completed" if share >= 1 else "expired"})

    def retrieve(self, batch: str) -> dict:
        return json.loads((self.dir / f"{batch}.json").read_text(encoding="utf-8"))

    def results(self, batch: str) -> Iterator[bytes]:
        b = self.behaviour
        lines = (self.dir / f"input_{batch.split('_')[1]}.jsonl").read_bytes().splitlines()
        share = b.get("answer_share", 1.0)
        kept = [x for x in lines if share >= 1 or int(hashlib.sha256(x).hexdigest(), 16) % 1000 < share * 1000]
        kept.sort(key=lambda x: hashlib.sha256(f"{b.get('order', 0)}|".encode() + x).hexdigest())
        for x in kept:
            yield self._result(json.loads(x), b, batch)

    def _result(self, request: dict, b: Mapping, batch: str) -> bytes:
        body = request["body"]
        d = json.loads(body["messages"][1]["content"])
        tags = sorted((m.group(0)[5:] if (m := TAG.search(d[k].lower())) else d[k]) for k in ("task_1", "task_2"))
        script = b.get("script", {}).get(body["model"], {})
        said = script.get("|".join(tags), script.get("*"))
        said = truth(d["task_1"], d["task_2"]) if said is None else said
        head = {"id": f"line-{request['custom_id'][2:10]}", "custom_id": request["custom_id"]}
        if isinstance(said, dict) and "status" in said:
            return (json.dumps({**head, "response": {"status_code": said["status"], "request_id": "x", "body": {"error": {"message": "synthetic"}}}, "error": None}) + "\n").encode()
        message = {"role": "assistant", "content": None, "refusal": said["refusal"]} if isinstance(said, dict) and "refusal" in said else {
            "role": "assistant", "content": said if isinstance(said, str) else json.dumps(said), "refusal": None}
        n = len(body["messages"][0]["content"]) // 4 + len(body["messages"][1]["content"]) // 4
        return (json.dumps({**head, "response": {"status_code": 200, "request_id": f"req-{batch}-{request['custom_id'][2:8]}", "body": {
            "id": "x", "object": "chat.completion", "created": 1790000000, "model": b.get("returned_model", body["model"]),
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}], "usage": {"prompt_tokens": n, "completion_tokens": 40, "completion_tokens_details": {"reasoning_tokens": 12}}}}, "error": None},
            ensure_ascii=False) + "\n").encode("utf-8")


# -- settings --------------------------------------------------------------------------------------------------------------------------------------------------


def config(**change: Any) -> V0PipelineConfig:
    """A complete test configuration. ``change``: ``section=dict`` is merged into the section."""
    synthetic = {"structured_outputs": True, "reasoning_effort": None, "temperature": None, "basis": "synthetic"}
    price = {"input": 1.0, "output": 2.0, "basis": "synthetic"}
    d: dict[str, Any] = {
        "schema_version": 1, "config_status": "test",
        "embedding": {"model": "family-fixture", "revision": "0" * 40, "dimension": 64, "max_input_tokens": 200, "max_input_tokens_basis": "synthetic", "shard_rows": 64, "batch_size": 16},
        "search": {"query_block": 32, "reference_block": 50}, "retrieval": {"top_k": [10, 25, 50, 100], "thresholds": [0.7, 0.75, 0.8, 0.85, 0.9, 0.95], "selected": {"top_k": 10, "threshold": 0.8}},
        "verification": {"primary": "small", "escalation": ["middle", "large"], "fallback": ["local"], "max_attempts": 3, "systematic_failure": {"min_pairs": 20, "max_unresolved_fraction": 0.5}, "verifiers": {
            **{n: {"provider": "fake", "model": f"fake-{n}", "route": "external_batch", "max_output_tokens": 256, "max_input_tokens": 4000, "capabilities": synthetic, "prices": price} for n in ("small", "middle", "large")},
            "local": {"provider": "self_hosted", "model": "fake-local", "route": "self_hosted", "max_output_tokens": 256, "max_input_tokens": 4000, "capabilities": synthetic}},
            "batch": {"version": "fake-1", "basis": "synthetic", "max_requests": 40, "max_file_bytes": 400000, "characters_per_token": 3.0}},
        "qualification": {"queries": 20, "nested_index_sizes": [10, 30, 100000]}}
    for section, values in change.items():
        d[section] = {**d[section], **values} if isinstance(d[section], dict) else values
    return V0PipelineConfig.model_validate(d)


def permission(*sources: str, **change: Any) -> ExternalProcessing:
    ok = {"status": "approved", "basis": "synthetic decision", "revision": "0" * 40, "providers": ["fake"], "expires": "2099-01-01", **change}
    return ExternalProcessing.model_validate({"schema_version": 1, "policy_id": "test", "config_status": "test", "sources": {s: ok for s in sources or (ACTIVE, *PROTECTED)}})


# -- a complete run in one process ---------------------------------------------------------------------------------------------------------------------------


def retrieve(run: Any, items: Sequence[Mapping], embedder: Any = None) -> None:
    run.records(source(items))
    run.embed(embedder or FamilyEmbedder(run.cfg.embedding.dimension))
    run.search()
    run.recover()
    run.lexical()
    run.pairs()


def verify(run: Any, evidence: Any, provider: FakeProvider, *, allowed: Optional[ExternalProcessing] = None, campaign: str = "test-1") -> Any:
    """Ask the chain until nothing is open for any verifier."""
    from ..dedup.v0.processing import SubmissionAuthorization

    v = run.verification(evidence, allowed or permission(), campaign=campaign)
    for name in run.cfg.verification.chain:
        for _ in range(run.cfg.verification.max_attempts):
            made = v.prepare(name)["manifests"]
            for m in made:
                batch = v.submit(m, provider, authorization=SubmissionAuthorization(manifest=m, synthetic_test=True))["id"]
                provider.finish()
                v.inspect(provider)
                v.import_results(batch, provider.results(batch))
            if not made:
                break
    v.resolve()
    return v
