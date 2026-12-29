"""A synthetic publisher with invented files in the real layouts, and the demonstration of GD-P1 on it (test-only).

``write_world(DIR, rows)`` writes ``hub/`` (one directory per part of the inventory, ``hub.json`` with what is "published"), and ``inventory.yaml``, an
inventory that calls itself synthetic. :class:`SimulatedPublisher` answers from these files and writes every question that it is asked into
``asked.log``. No row is copied from a real dataset, the tokenizer was trained on a few invented lines, and no count says anything about real data."""

from __future__ import annotations

import csv
import io
import json
import os
import shutil
import subprocess
import sys
from decimal import Decimal, localcontext
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Optional

import yaml

from ..data.access import SourceAccess, SourceFile
from ..data.acquisition import TOKENIZER, TOKENIZER_FILES, copy_file, git_blob_sha1
from ..data.store import sha256_file
from ..errors import SchemaError, SourceRevisionError
from .dataset_fixtures import _deepmath, _numina, fixture_rows

PROTECTED = ("omni_math", "gsm8k", "math500", "matharena_final_answer", "lemma", "humanevalplus")
CSV = "Qwen2.5-Math-7B--deepscaler--difficulty.csv"
LEAKED = "Mia stacks 9 crates of 14 jars and removes 6 jars. How many jars remain?"          # a protected question that two discovery sources contain
LIMIT = 4096


def _pens(i: int) -> tuple[str, str]:
    a, b = 11 + i % 97, 23 + i % 89
    return f"A shop sells {a} red pens and {b} blue pens. How many pens does it sell in total?", str(a + b)


def _n(q: Optional[str], a: str, **over: Any) -> dict:
    return {**_numina(q, a), **over}                                                                  # type: ignore[arg-type]


def world_rows(rows: int, exact: tuple[str, ...] = ()) -> dict[str, dict[str, list[dict]]]:
    """``rows``: of the largest source, mostly repetitions of few wordings. ``exact``: questions of a chosen length."""
    big = [_n(*_pens(i % 700)) for i in range(max(rows - 40, 0))]
    special = [
        _n(LEAKED, "120"), _n("  MIA stacks 9 crates of 14 jars and   removes 6 jars. How many jars remain?", "120"),
        _n("Find the 6th triangular number.", "21", synthetic=True), _n("Find the 7th triangular number.", "28", synthetic=None),
        _n("Find the 8th triangular number.", "36", problem_is_valid="Incomplete"), _n("Find the 9th triangular number.", "45", solution_is_valid="No"),
        _n("Find the 10th triangular number.", "55", problem_is_valid="yes"), _n("Find the 11th triangular number.", "66", solution_is_valid="yes"),
        _n("Find the 12th triangular number.", "78", problem_is_valid=None), _n("Prove that 97 is prime.", "proof", question_type="proof"),
        _n("Which is prime? (A) 9 (B) 11 (C) 15", "B", question_type="MCQ"), _n("Give the center of (x - 2)^2 + (y + 1)^2 = 9 as a pair.", "(2, -1)"),
        _n("Find the length x marked here: ![side](side.png)", "5"), _n("What is the area of the figure below?", "12"), _n("Find x if it was lost.", "notfound"),
        _n(None, "1"), *[_n(q, "7") for q in exact]]
    texts = [{**r, "synthetic": None if r["synthetic"] is None else str(r["synthetic"])} for r in (
        _n("Compute 41 plus 13.", "54"), _n("Compute 42 plus 13.", "55"), _n("Compute 43 plus 13.", "56"))]       # a file that states the flag as a text
    third = len(big) // 2
    deepmath = [_deepmath(*_pens(3 * i % 700)) for i in range(max(rows // 3, 5))] + [_deepmath(LEAKED, "120"), _deepmath("Name the ring.", "\\mathbb{Z}[i]"), _deepmath("Compute 5 + 7.", "12")]
    for i, r in enumerate(deepmath):
        r["difficulty"] = float(i % 9)
    half = len(deepmath) // 2
    out = {"numinamath_1_5": {f"data/train-0000{k}-of-00003.parquet": v for k, v in enumerate((big[:third] + special, big[third:], texts))},
           "deepmath_103k": {f"data/train-0000{k}-of-00002.parquet": v for k, v in enumerate((deepmath[:half], deepmath[half:]))},
           "deepscaler_difficulty": {CSV: [{"": str(i), "problem": q, "ground_truth": a, "solved_percentage": str(i * 5.0)} for i, (q, a) in enumerate((
               ("Find the number of divisors of 360.", "24"), ("A line\nbreak, and a comma: compute 6 * 7.", "42"), _pens(5), ("How many?", "2, 3, or 4"), ("Find the number of divisors of 361.", "3")))]
               + [{"": "4", "problem": "Compute 100 - 1.", "ground_truth": "99", "solved_percentage": ""}]}}
    for name in PROTECTED:
        out[name] = {k: list(v) for k, v in fixture_rows(name).items()}
    out["gsm8k"]["main/train-00000-of-00001.parquet"].append({"question": LEAKED, "answer": "9*14-6 = <<9*14-6=120>>120\n#### 120"})
    return out


def _write(path: Path, rows: list[dict], broken: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=1000)
    elif path.suffix == ".jsonl":
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows) + broken, encoding="utf-8", newline="\n")
    else:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        path.write_text(buf.getvalue(), encoding="utf-8", newline="\n")


def _tokenizer(directory: Path) -> bool:
    """The synthetic tokenizer, or two files that no library reads where the libraries are missing. Whether a rendered input can be measured here."""
    try:
        from .tokenizer_fixtures import write_llama3_style_tokenizer

        write_llama3_style_tokenizer(directory)
        return all(find_spec(x) is not None for x in ("transformers", "torch"))      # both files are real then, and nothing here can render with them
    except ImportError:
        directory.mkdir(parents=True, exist_ok=True)
        for f in TOKENIZER_FILES:
            (directory / f).write_text(json.dumps({"synthetic": f}) + "\n", encoding="utf-8", newline="\n")
        return False


def counter(directory: Path):
    """The rendered length with the synthetic tokenizer, through the code that the characterization uses."""
    from ..config.registry import Registry
    from ..dedup.question_eligibility import RenderedPromptCounter
    from ..generation.models import load_serialized_tokenizer
    from ..generation.prompts import load_generation_config

    model = Registry.load().models["deepseek_r1_distill_llama_8b"].model_copy(update={"tokenizer_files_sha256": None, "special_tokens": None})
    template = load_generation_config()[0].prompt_templates["deepseek_r1_math_v1"]
    return RenderedPromptCounter(load_serialized_tokenizer(model, directory), "deepseek_r1_math_v1", template, tokenizer_id="synthetic", synthetic=True,
                                 expected_suffix=model.chat_template.generation_suffix)


def question_of(c: Any, tokens: int) -> str:
    """A question whose complete rendered input has exactly ``tokens`` tokens."""
    head, unit = f"Compute the sum of these ones, version {tokens}:", " 1"
    low, high = 0, tokens
    while low < high:
        mid = (low + high + 1) // 2
        low, high = (mid, high) if c.count_rendered(head + unit * mid) <= tokens else (low, mid - 1)
    for extra in ("", " +", " 1 +", " =", " + +", " x"):
        if c.count_rendered(q := head + unit * low + extra) == tokens:
            return q
    raise SchemaError(f"no question of {tokens} tokens was found")


def write_world(root: Path, rows: int = 300, *, broken_lines: bool = False, content: Optional[dict[str, dict[str, list[dict]]]] = None) -> Path:
    root = Path(root)
    hub = root / "hub"
    exact: tuple[str, ...] = ()
    if _tokenizer(hub / TOKENIZER):
        c = counter(hub / TOKENIZER)
        exact = tuple(question_of(c, n) for n in (LIMIT - 1, LIMIT, LIMIT + 1))
    from ..config.registry import Registry

    registry, sizes, expected, hub_doc = Registry.load(), {}, {}, {}
    for name, files in (world_rows(rows, exact) if content is None else content).items():
        source, count = registry.datasets[name].source, {}
        for path, content in files.items():
            bad = '{"problem": "cut off\n[1, 2]\n' if broken_lines and name == "omni_math" else ""
            _write(hub / name / path, content, bad)
            split = next(d.split for d in source.data_files if d.pattern.split("-")[0] == path.split("-")[0] or d.pattern == path)
            count[split] = count.get(split, 0) + len(content) + (2 if bad else 0)
        sizes[name], expected[name] = {p: (hub / name / p).stat().st_size for p in files}, count
        (hub / name / "README.md").write_text("# not in the inventory\n", encoding="utf-8")
        hub_doc[name] = publish(hub / name, source.repo_id, source.revision)
    model = registry.models["deepseek_r1_distill_llama_8b"]
    (hub / TOKENIZER / "model-00001-of-000002.safetensors").write_bytes(b"not weights, only a name that nobody may fetch")
    hub_doc[TOKENIZER] = publish(hub / TOKENIZER, model.hf_repo, model.tokenizer_revision)
    (hub / "hub.json").write_text(json.dumps(hub_doc, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    protected = set(PROTECTED)
    (root / "inventory.yaml").write_text(yaml.safe_dump({
        "schema_version": 1, "inventory_id": "gd-p1-synthetic", "status": "synthetic", "payload_allowance_bytes": 1 << 30,
        "discovery": {k: v for k, v in sizes.items() if k not in protected}, "protected": {k: v for k, v in sizes.items() if k in protected}, "rows": expected,
        "tokenizer": {"model": model.id, "files": {f: (hub / TOKENIZER / f).stat().st_size for f in TOKENIZER_FILES},
                      "files_sha256": {f: sha256_file(hub / TOKENIZER / f) for f in TOKENIZER_FILES}}}, sort_keys=False), encoding="utf-8", newline="\n")
    return root


def publish(directory: Path, repo_id: str, revision: str) -> dict:
    """What a hub states: SHA-256 for files in LFS, a git blob id for the small text files."""
    files = {}
    for p in sorted(x for x in directory.rglob("*") if x.is_file()):
        large = p.suffix in (".parquet", ".csv", ".safetensors") or p.name == "tokenizer.json"
        files[p.relative_to(directory).as_posix()] = {"size": p.stat().st_size, "sha256": sha256_file(p) if large else None, "git_blob_sha1": None if large else git_blob_sha1(p)}
    return {"repo_id": repo_id, "revision": revision, "files": files}


class SimulatedPublisher(SourceAccess):
    """``hub.json`` may name a file in ``die_in``: the process then ends in the middle of its transfer, as if it had been killed."""

    origin = "fixture"

    def __init__(self, hub: Path, name: str):
        self.hub, self.name = Path(hub), name
        doc = json.loads((self.hub / "hub.json").read_text(encoding="utf-8"))
        self.doc, self.die_in = doc[name], doc.get("die_in")
        self.repo_id, self.revision = self.doc["repo_id"], self.doc["revision"]

    def _asked(self, what: str) -> None:
        with open(self.hub / "asked.log", "a", encoding="utf-8", newline="\n") as fh:
            fh.write(f"{self.name} {what}\n")

    def verify_revision(self) -> dict:
        self._asked("revision")
        if self.doc.get("resolves_to", self.revision) != self.revision:
            raise SourceRevisionError(f"{self.repo_id}: requested {self.revision}, resolved {self.doc['resolves_to']}")
        return {"sha": self.revision}

    def list_files(self) -> list[SourceFile]:
        self._asked("listing")
        return [SourceFile(k, v["size"], v["sha256"], v["git_blob_sha1"]) for k, v in sorted(self.doc["files"].items())]

    def fetch(self, path: str, directory: Path) -> None:
        self._asked(f"file {path}")
        source, target = self.hub / self.name / path, Path(directory) / path
        if self.die_in == f"{self.name}/{path}":
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes()[:-1])
            os._exit(9)
        copy_file(source, target)


def in_gib(n: int) -> str:
    """Exactly ``n`` bytes as the number that the command takes."""
    with localcontext() as c:
        c.prec = 80
        return f"{Decimal(n) / (1 << 30):f}"


# -- demonstration -----------------------------------------------------------------------------------------------------------------------------------------


def demonstrate(out: Path, rows: int = 6000) -> dict:
    """Every step is a process of its own and shares nothing but files. A step with an unexpected exit code ends the demonstration."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise SchemaError(f"{out} is not empty")
    world, data = write_world(out / "w", rows), out / "d"
    hub, log = world / "hub", world / "hub" / "asked.log"
    (out / "steps").mkdir()
    (out / "empty").mkdir()
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "PYTHONPATH": os.pathsep.join([str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH", "")])}
    synthetic = ["--inventory", str(world / "inventory.yaml")]
    done: list[dict] = []

    def step(name: str, want: tuple[int, ...], *argv: str) -> dict:
        print(f"[demonstrate] {name}", file=sys.stderr, flush=True)
        p = subprocess.run([sys.executable, "-m", "selfcorr", "dedup", *argv, "--json"], cwd=out / "empty", env=env, capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL)
        stem = out / "steps" / f"{len(done):02d}-{name.replace(' ', '_')}"
        stem.with_suffix(".out.json").write_text(p.stdout, encoding="utf-8", newline="\n")
        stem.with_suffix(".log.txt").write_text(p.stderr, encoding="utf-8", newline="\n")
        done.append({"step": name, "exit_code": p.returncode, "questions_to_the_publisher_so_far": len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0})
        if p.returncode not in want:
            raise SchemaError(f"step {name!r}: exit code {p.returncode}, expected {want}:\n{p.stderr[-1500:]}")
        return json.loads(p.stdout) if p.stdout.strip().startswith("{") else {}

    acquire = ["acquire", *synthetic, "--fixtures", str(hub), "--data-root", str(data)]
    real = step("plan of the approved inventory", (0,), "acquire", "--plan")
    mine = step("plan of the synthetic one", (0,), *acquire, "--plan")
    total = mine["totals"]["all"]["bytes"]
    step("no permission", (3,), *acquire)
    step("one byte short", (3,), *acquire, "--authorize-download", "--max-total-download-gb", in_gib(total - 1))
    unasked = not log.exists()
    doc = json.loads((hub / "hub.json").read_text(encoding="utf-8"))
    (hub / "hub.json").write_text(json.dumps({**doc, "die_in": "deepmath_103k/data/train-00001-of-00002.parquet"}), encoding="utf-8")
    step("killed in a transfer", (9,), *acquire, "--authorize-download", "--max-total-download-gb", in_gib(total))
    (hub / "hub.json").write_text(json.dumps(doc), encoding="utf-8")
    rest = step("what is there now", (0,), *acquire, "--plan")["local"]
    again = step("continued", (0,), *acquire, "--authorize-download", "--max-total-download-gb", in_gib(rest["remaining_payload_bytes"]))
    step("the approved inventory on synthetic files", (3,), "characterize", "--data-root", str(data), "--out", str(out / "no"))
    characterize = ["characterize", *synthetic, "--data-root", str(data), "--block-rows", "1000"]
    step("characterize, stopped", (2,), *characterize, "--out", str(out / "c"), "--stop-after-blocks", "3")
    first = step("characterize, continued", (0, 6), *characterize, "--out", str(out / "c"), "--resume")
    clean = step("characterize in one piece", (0, 6), *characterize, "--out", str(out / "c2"))
    victim = next((data / "snapshots" / "math500").rglob("test.jsonl"))
    victim.write_bytes(victim.read_bytes().replace(b"1", b"2", 1))
    step("a verified file changed", (2,), *characterize, "--out", str(out / "c"), "--resume")
    repaired = step("acquired again", (0,), *acquire, "--authorize-download", "--max-total-download-gb", "1", "--only", "math500")
    after = step("characterize after the repair", (0, 6), *characterize, "--out", str(out / "c"), "--resume")
    shutil.rmtree(out / "empty")
    report = json.loads((out / "c" / "report.json").read_text(encoding="utf-8"))
    runs = json.loads((out / "c2" / "resources.json").read_text(encoding="utf-8"))["runs"][-1]
    checks = {
        "the approved plan names 23 files and 2788427950 bytes": (real["totals"]["all"]["files"], real["totals"]["all"]["bytes"]) == (23, 2_788_427_950),
        "nobody was asked before permission and limit": unasked, "files that were complete before the interruption were kept": bool(again["results"]["deepmath_103k"]["reused_files"]),
        "a continued characterization equals one in one piece": first["result_sha256"] == clean["result_sha256"] == after["result_sha256"],
        "finished parts were used again": first["blocks"]["reused"] == 3 and after["blocks"]["computed"] == 0,
        "only the damaged part was transferred again": repaired["transferred_payload_bytes"] == victim.stat().st_size,
        "every count adds up": report["reconciled"], "the evidence is synthetic": report["evidence"] == "synthetic_fixture", "nothing is permitted": report["permits"] == []}
    if not all(checks.values()):
        raise SchemaError(f"the demonstration does not show what it claims: {[k for k, v in checks.items() if not v]}")
    result = {"document": "gd-p1-demonstration/1", "evidence": "synthetic_fixture", "rows": report["discovery_total"]["rows"], "steps": done, "checks": checks, "result_sha256": clean["result_sha256"],
              "completeness": report["completeness"], "discovery": report["discovery_total"], "reference_audit": report["reference_audit"]["sources"],
              "exact_matches": report["exact_matches"]["normalized_text"]["all"],
              "measured_in_one_piece": {"stages": runs["stages"], "rows_per_second": runs["rows_per_second"], "output_bytes": runs["output_bytes"], "limits": runs["limits"]},
              "note": "invented rows, many of them repetitions, on one laptop: neither the time nor the memory of the real files follows from it"}
    (out / "demonstration.json").write_text(json.dumps(result, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    return result
