"""GD-P1: counts over acquired files. OFFLINE / SYNTHETIC. The expected numbers are computed here from the invented rows with plain Python, not with the
code under test."""

from __future__ import annotations

import collections
import hashlib
import json
import math
import random
import shutil
import unicodedata
from importlib.util import find_spec
from pathlib import Path

import pytest

from selfcorr import cli
from selfcorr.config.registry import Registry
from selfcorr.data import acquisition as A
from selfcorr.dedup import sampling
from selfcorr.dedup.question_eligibility import _row_field
from selfcorr.errors import SafetyGateError, SchemaError
from selfcorr.testing.guards import network_blocked

HAVE = all(find_spec(x) is not None for x in ("transformers", "tokenizers", "torch"))
DONE = 0 if HAVE else 6                                                            # without the libraries no length is measured, and the result says so
ROWS = 260


@pytest.fixture(autouse=True)
def no_network():
    """The guard of tests/conftest.py refuses every connection here. It is not patched again: a second patch could outlive it and reach later tests."""
    assert network_blocked()


# -- parts that need no data ----------------------------------------------------------------------------------------------------------------------------


def test_streamed_draws_equal_the_ones_in_memory():
    for seed in range(40):
        r = random.Random(seed)
        frame = {f"r{i}": f"s{int(r.random() ** 2 * 6)}" for i in range(r.randrange(0, 200))}
        n = r.randrange(1, 120)
        kw = dict(seed=seed, purpose="characterization|x")
        assert sampling.stream_stratified_sample(lambda: iter(frame.items()), n, **kw) == sampling.stratified_sample(frame, n, **kw)
    with pytest.raises(SchemaError, match="twice"):
        sampling.stream_stratified_sample(lambda: iter([("a", "s"), ("a", "s"), ("b", "s")]), 3, seed=1, purpose="p")


def test_quantiles_are_the_nearest_rank():
    pytest.importorskip("pyarrow")
    from selfcorr.dedup.characterize import QUANTILES, nearest_rank

    for seed in range(60):
        values = sorted(random.Random(seed).randrange(30) for _ in range(random.Random(seed).randrange(1, 60)))
        for _, p in QUANTILES:
            want = next(v for v in values if sum(x <= v for x in values) * 100 >= round(p * 100) * len(values))
            assert nearest_rank(collections.Counter(values), p) == want
    assert nearest_rank({}, 0.5) is None and [nearest_rank(collections.Counter(range(1, 101)), p) for _, p in QUANTILES] == [50, 75, 90, 95, 99]


@pytest.mark.parametrize("value, got", [
    (False, "accepted"), (True, "rejected"), ("False", "other"), ("True", "other"), ("false", "other"), (0, "other"), (0.0, "other"), ([], "other"), (None, "missing"),
    ("", "missing"), (float("nan"), "missing")])
def test_only_a_published_boolean_says_that_a_question_is_natural(value, got):
    rule = {"field": "synthetic", "accepted": ["False"], "rejected": ["True"]}
    assert _row_field(type("R", (), {"source_metadata": {"synthetic": value}}), rule)[0] == got


@pytest.mark.parametrize("value, got", [("Yes", "accepted"), ("yes", "other"), ("Yes ", "other"), (True, "other"), (1, "other"), ("Incomplete", "other"), (None, "missing")])
def test_only_the_exact_yes_is_a_yes(value, got):
    assert _row_field(type("R", (), {"source_metadata": {"v": value}}), {"field": "v", "accepted": ["Yes"]})[0] == got


# -- a world ------------------------------------------------------------------------------------------------------------------------------------------------


class Desk:
    def __init__(self, root: Path, capsys=None):
        self.root, self.world, self.data, self.capsys = root, root / "w", root / "d", capsys
        self.inventory = self.world / "inventory.yaml"

    def acquire(self, *more):
        return cli.main(["dedup", "acquire", "--inventory", str(self.inventory), "--fixtures", str(self.world / "hub"), "--data-root", str(self.data), "--authorize-download",
                         "--max-total-download-gb", "1", "--json", *more])

    def __call__(self, out="c", *more, synthetic=True):
        if self.capsys:
            self.capsys.readouterr()                                                 # what earlier commands printed
        code = cli.main(["dedup", "characterize", *(["--inventory", str(self.inventory)] if synthetic else []), "--data-root", str(self.data), "--out", str(self.root / out),
                         "--block-rows", "50", "--json", *more])
        if self.capsys:
            got = self.capsys.readouterr()
            self.err, self.said = got.err, json.loads(got.out) if got.out.strip() else None
        return code

    def report(self, out="c"):
        return json.loads((self.root / out / "report.json").read_text(encoding="utf-8"))

    def place(self, name):
        r = Registry.load()
        return A.location(self.data, A.load_plan(r, self.inventory).item(name), r)

    def parts(self, name, out="c"):
        return [json.loads(x) for p in sorted((self.root / out / "parts" / name).glob("*.jsonl")) for x in p.read_text(encoding="utf-8").splitlines()]

    def republish(self, name, path, rows):
        """The publisher and the inventory now have another file."""
        import yaml

        from selfcorr.testing.acquisition_world import _write, publish

        hub = self.world / "hub"
        _write(hub / name / path, rows)
        doc = json.loads((hub / "hub.json").read_text(encoding="utf-8"))
        doc[name] = publish(hub / name, doc[name]["repo_id"], doc[name]["revision"])
        (hub / "hub.json").write_text(json.dumps(doc), encoding="utf-8")
        inv = yaml.safe_load(self.inventory.read_text(encoding="utf-8"))
        part = next(k for k in ("discovery", "protected") if name in inv[k])
        inv[part][name][path] = (hub / name / path).stat().st_size
        inv["rows"][name] = {next(iter(inv["rows"][name])): len(rows)}
        self.inventory.write_text(yaml.safe_dump(inv), encoding="utf-8")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """One world, acquired and characterized once in one piece; tests work on copies."""
    pytest.importorskip("pyarrow"), pytest.importorskip("math_verify")
    from selfcorr.testing.acquisition_world import write_world

    root = tmp_path_factory.mktemp("g")
    write_world(root / "w", ROWS)
    d = Desk(root)
    assert d.acquire() == 0 and d("c") == DONE
    return d


@pytest.fixture
def desk(built, tmp_path, capsys):
    shutil.copytree(built.root, tmp_path / "x")
    return Desk(tmp_path / "x", capsys)


@pytest.fixture(scope="module")
def rows(built):
    """Every published row, read again without the readers of the project: dataset -> [(file, question, row)]."""
    import csv

    import pyarrow.parquet as pq

    names = {"numinamath_1_5": "problem", "deepmath_103k": "question", "deepscaler_difficulty": "problem", "omni_math": "problem", "gsm8k": "question", "math500": "problem",
             "matharena_final_answer": "problem", "lemma": "instruction", "humanevalplus": "prompt"}
    out = {}
    for name, q in names.items():
        got = []
        for p in sorted(x for x in (built.world / "hub" / name).rglob("*") if x.is_file() and x.name != "README.md"):
            if p.suffix == ".parquet":
                data = pq.read_table(p).to_pylist()
            elif p.suffix == ".csv":
                with p.open(encoding="utf-8", newline="") as fh:
                    data = list(csv.DictReader(fh))
            else:
                data = []
                for line in p.read_text(encoding="utf-8").split("\n"):
                    try:
                        data += [x] if isinstance(x := json.loads(line), dict) else []
                    except ValueError:
                        pass
            got += [(p.name, r[q], r) for r in data]
        out[name] = got
    out["lemma"] = [(f, q.replace("### Instruction:", "").split("### Response:")[0].strip(), r) for f, q, r in out["lemma"]]
    return out


def plain(text):
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


DISCOVERY = ("numinamath_1_5", "deepmath_103k", "deepscaler_difficulty")


# -- counts against an independent calculation (B9, B17) ------------------------------------------------------------------------------------------------------


def test_rows_and_exact_matches_equal_an_independent_count(built, rows):
    r = built.report()
    for name, got in rows.items():
        s = r["sources"][name]
        assert (s["records"], s["records_with_a_question"]) == (len(got), sum(q is not None for _, q, _ in got)) and s["reconciled"]
        assert s["rows"] == len(got) == sum(s["outcomes_exclusive"].values()) and s["rows_as_expected"]
    for column, key in (("byte_identical_question", lambda q: q), ("normalized_text", plain)):
        m, where = r["exact_matches"][column], collections.defaultdict(collections.Counter)
        for name, got in rows.items():
            for _, q, _ in got:
                if q is not None:
                    where[key(q)][name] += 1
        everything = [n for c in where.values() for n in c.elements()]
        pairs = sum(sum(c.values()) * (sum(c.values()) - 1) // 2 for c in where.values())
        assert (m["all"]["records"], m["all"]["distinct"], m["all"]["pairs"], m["all"]["groups"]) == (len(everything), len(where), pairs, sum(sum(c.values()) > 1 for c in where.values()))
        for name in rows:
            c = [x[name] for x in where.values() if x[name]]
            assert m["within_sources"][name] == {"records": sum(c), "distinct": len(c), "groups": sum(x > 1 for x in c), "records_in_groups": sum(x for x in c if x > 1),
                                                 "repeated": sum(x - 1 for x in c), "pairs": sum(math.comb(x, 2) for x in c)}
        a, b = "deepmath_103k", "numinamath_1_5"
        both = [c for c in where.values() if c[a] and c[b]]
        assert m["between_sources"][f"{a} | {b}"] == {"groups": len(both), "pairs": sum(c[a] * c[b] for c in both), f"records_of_{a}": sum(c[a] for c in both), f"records_of_{b}": sum(c[b] for c in both)}
        assert m["reconciled"]


def test_protected_questions_are_found_in_every_split_and_source(built, rows):
    """The leaked question stands in the TRAINING split of GSM8K. Two spellings of it in NuminaMath, one in DeepMath."""
    m = built.report()["exact_matches"]
    assert m["normalized_text"]["discovery_and_protected"]["records_by_source"] == {
        "numinamath_1_5": {"groups": 1, "records": 2}, "deepmath_103k": {"groups": 1, "records": 1}, "deepscaler_difficulty": {"groups": 0, "records": 0}}
    assert m["byte_identical_question"]["discovery_and_protected"]["records_by_source"]["numinamath_1_5"]["records"] == 1
    r = built.report()["sources"]
    assert r["numinamath_1_5"]["outcomes_exclusive"]["protected_match"] == 2 and r["deepmath_103k"]["outcomes_exclusive"]["protected_match"] == 1
    assert r["gsm8k"]["rows_by_split"]["train"] == 3 and all(set(r[x]["outcomes_exclusive"]) == {"malformed", "protected_source"} for x in r if r[x]["kind"] == "protected")


def test_the_publisher_statements_and_what_follows_from_them(built, rows):
    """Exactly False, Yes and Yes. The file that states the flag as a text supplies three records whose origin stays open."""
    s = built.report()["sources"]["numinamath_1_5"]
    got = [r for _, _, r in rows["numinamath_1_5"]]
    count = lambda k: dict(collections.Counter(f"{type(r[k]).__name__}:{r[k]}" for r in got))  # noqa: E731
    assert all(s["publisher_statements"][k] == count(k) for k in ("synthetic", "problem_is_valid", "solution_is_valid", "question_type"))
    assert s["origin"] == {"natural": sum(r["synthetic"] is False for r in got), "synthetic": 1, "unresolved": 1 + 3}
    clean = sum(r["synthetic"] is False and r["problem_is_valid"] == r["solution_is_valid"] == "Yes" for r in got)
    # nine that something else keeps out: proof, choice, pair, image, figure, lost reference, no question and two leaked; and one that is too long
    assert s["outcomes_exclusive"]["preliminary_candidate" if HAVE else "prompt_length_unmeasured"] == clean - 9 - (1 if HAVE else 0)
    d = built.report()["sources"]
    assert d["deepmath_103k"]["outcomes_exclusive"]["preliminary_candidate"] == d["deepscaler_difficulty"]["outcomes_exclusive"]["preliminary_candidate"] == 0      # both sources stay pending


@pytest.mark.skipif(not HAVE, reason="the tokenizer libraries are not installed")
def test_the_length_is_that_of_the_whole_input_and_4096_is_allowed(built, rows):
    from selfcorr.testing.acquisition_world import counter

    c = counter(built.world / "hub" / "tokenizer")
    lengths, by = [c.count_rendered(q) for n in DISCOVERY for _, q, _ in rows[n] if q is not None], {}
    for p in built.parts("numinamath_1_5"):
        by[p.get("q")] = p
    exact = {n: q for _, q, _ in rows["numinamath_1_5"] if q and "of these ones" in q for n in (c.count_rendered(q),)}
    assert sorted(exact) == [4095, 4096, 4097]
    for n, q in exact.items():
        p = by[hashlib.sha256(q.encode()).hexdigest()]
        assert p["tok"] == n and (["prompt_budget_exceeded", "excluded"] in p["r"]) == (n == 4097) and p["n"] is not None      # it stays in the comparison
        assert len(c._tokenizer.encode(q, add_special_tokens=False)) < 4095                                                    # the question alone would pass
    p = built.report()["discovery_total"]["prompt"]
    rank = lambda s: sorted(lengths)[math.ceil(s * len(lengths) - 1e-9) - 1]  # noqa: E731
    assert (p["measured"], p["min"], p["max"], p["over_the_limit"]) == (len(lengths), min(lengths), 4097, 1) and p["fraction_over_the_limit"] == 1 / len(lengths)
    assert [p[k] for k in ("median", "p75", "p90", "p95", "p99")] == [rank(x) for x in (0.5, 0.75, 0.9, 0.95, 0.99)]


# -- draws and worksheets (B12) -----------------------------------------------------------------------------------------------------------------------------


def test_the_audit_is_small_deterministic_and_unreviewed(built, rows):
    r = built.report()
    assert built.report()["samples"]["seed"] == 20261225 and all(s["requested"] == 2000 for s in r["samples"]["sources"].values())
    for name, a in r["reference_audit"]["sources"].items():
        sheet = [json.loads(x) for x in (built.root / "c" / "audit" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(sheet) == a["drawn"] <= 30 and a["shortfall"] == 30 - a["drawn"] and len({plain(x["question"]) for x in sheet}) == len(sheet)
        assert all(x["review"] == {"status": "unreviewed", "reviewer": None, "reference_correct": None, "notes": None} and x["reference"] and x["source"] == name for x in sheet)
        published = {(q, str(x.get("answer", x.get("final_answer", x.get("ground_truth"))))) for _, q, x in rows[name]}
        assert {(x["question"], x["reference"]) for x in sheet} <= published
        population = r["samples"]["sources"][name]
        assert population["achieved"] == population["frame_size"] and population["state"] == "insufficient_population"
    assert r["reference_audit"]["sources"]["deepscaler_difficulty"]["shortfall"] == 25            # six rows, one of them with a repeated identifier; nothing is filled from elsewhere
    assert r["sources"]["deepscaler_difficulty"]["repeated_identifiers"] == {"identifiers": 1, "records": 2, "beyond_the_first": 1}


def test_a_worksheet_that_somebody_edited_is_never_overwritten(desk):
    sheet = desk.root / "c" / "audit" / "deepmath_103k.jsonl"
    sheet.write_text(sheet.read_text(encoding="utf-8").replace("unreviewed", "reviewed", 1), encoding="utf-8", newline="\n")
    mine = sheet.read_bytes()
    assert desk("c", "--resume") == DONE and sheet.read_bytes() == mine
    desk.republish("deepmath_103k", "data/train-00001-of-00002.parquet", [{"question": f"Compute {i} + 1.", "final_answer": str(i + 1), "difficulty": 1.0, "topic": "a", "r1_solution_1": "x",
                                                                                       "r1_solution_2": "x", "r1_solution_3": "x"} for i in range(90)])
    shutil.rmtree(desk.place("deepmath_103k"))
    assert desk.acquire() == 0
    assert desk("c", "--resume") == 3 and "edited" in desk.err and sheet.read_bytes() == mine


# -- restart and staleness (B13, B14) ---------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("damage", [None, "checksum", "missing"])
def test_a_continued_run_equals_one_in_one_piece(desk, damage):
    want = desk.report()
    assert desk("n", "--stop-after-blocks", "4") == 2 and not (desk.root / "n" / "report.json").exists()
    assert desk("n") == 2 and "--resume" in desk.err                                  # never by accident
    if damage:
        part = sorted((desk.root / "n" / "parts" / "numinamath_1_5").glob("*.jsonl"))[1]
        part.unlink() if damage == "missing" else part.write_text(part.read_text(encoding="utf-8").replace("natural", "NATURAL", 1), encoding="utf-8")
    assert desk("n", "--resume") == DONE and desk.said["blocks"]["reused"] >= (1 if damage else 4) and desk.said["blocks"]["stale"] == (1 if damage else 0)
    assert desk.report("n") == want and (desk.root / "n" / "audit" / "numinamath_1_5.jsonl").read_bytes() == (desk.root / "c" / "audit" / "numinamath_1_5.jsonl").read_bytes()
    runs = json.loads((desk.root / "n" / "resources.json").read_text(encoding="utf-8"))["runs"]
    assert len(runs) == 2 and all(r["stages"] for r in runs)                           # the interrupted one is in it


def _blocks(desk):
    return {p.parent.name: 0 for p in (desk.root / "c" / "parts").rglob("*.jsonl")}, sum(1 for _ in (desk.root / "c" / "parts").rglob("*.jsonl"))


def test_only_the_parts_of_a_changed_file_are_computed_again(desk):
    _, blocks = _blocks(desk)
    assert desk("c", "--resume") == DONE and desk.said["blocks"] == {"computed": 0, "reused": blocks, "stale": 0}
    desk.republish("math500", "test.jsonl", [{"problem": "Compute 41 plus 13.", "solution": "", "answer": "54", "subject": "a", "level": 1, "unique_id": "x"}])
    shutil.rmtree(desk.place("math500"))
    assert desk.acquire() == 0 and desk("c", "--resume") == DONE
    assert desk.said["blocks"] == {"computed": 1, "reused": blocks - 1, "stale": 1}
    assert desk.report()["exact_matches"]["normalized_text"]["discovery_and_protected"]["records_by_source"]["numinamath_1_5"]["records"] == 3      # the new match is seen


@pytest.mark.parametrize("change", ["config", "implementation", "tokenizer", "template", "answers"])
def test_whatever_decides_a_record_makes_every_part_stale(desk, change, monkeypatch, tmp_path):
    import yaml

    from selfcorr.config.loader import find_config_dir
    from selfcorr.dedup import characterize as K

    more = ()
    if change in ("tokenizer", "template") and not HAVE:
        pytest.skip("the tokenizer libraries are not installed")
    if change == "config":
        doc = yaml.safe_load((find_config_dir() / "dedup" / "profile_v0.yaml").read_text(encoding="utf-8"))
        doc["eligibility"]["max_prompt_tokens"] = 4095
        (tmp_path / "p.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
        more = ("--profile-config", str(tmp_path / "p.yaml"))
    elif change == "implementation":
        monkeypatch.setattr(K, "implementation_sha256", lambda: "0" * 64)
    elif change == "answers":
        monkeypatch.setattr(K.AnswerVerifier, "spec", lambda self: {"backend": "another"})
    else:
        real = K.RenderedPromptCounter.spec
        monkeypatch.setattr(K.RenderedPromptCounter, "spec", lambda self: {**real(self), "tokenizer_sha256" if change == "tokenizer" else "template_sha256": "0" * 64})
    datasets, blocks = _blocks(desk)
    assert desk("c", "--resume", *more) == DONE
    b = desk.said["blocks"]
    assert (b["reused"], b["computed"]) == (0, blocks) and b["stale"] == sum(len(f.files) for f in A.load_plan(Registry.load(), desk.inventory).items if f.id in datasets)
    if change == "config" and HAVE:
        assert desk.report()["discovery_total"]["prompt"]["over_the_limit"] == 2


def test_every_named_file_changes_the_identity(monkeypatch, tmp_path):
    pytest.importorskip("pyarrow")
    from selfcorr.dedup import characterize as K

    base = Path(K.__file__).resolve().parents[1]
    assert all((base / f).is_file() for f in K.IMPLEMENTATION)
    copy = tmp_path / "selfcorr"
    for f in K.IMPLEMENTATION:
        (copy / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base / f, copy / f)
    monkeypatch.setattr(K, "__file__", str(copy / "dedup" / "characterize.py"))
    seen = {K.implementation_sha256()}
    for f in K.IMPLEMENTATION:
        (copy / f).write_bytes((copy / f).read_bytes() + b"#")
        seen.add(K.implementation_sha256())
    assert len(seen) == len(K.IMPLEMENTATION) + 1


# -- what is missing, changed or of another kind (B6, B8, B11, B15) -----------------------------------------------------------------------------------------------


def test_a_missing_protected_source_leaves_nobody_screened(desk):
    shutil.rmtree(desk.place("lemma"))
    assert desk("n") == 6
    r = desk.report("n")
    c = r["completeness"]
    assert c["status"] == "partial" and c["missing"] == ["lemma"] and c["protected_inventory"] == {"complete": False, "missing": ["lemma"], "why_not": {"lemma": ["not acquired"]}} and "INCOMPLETE" in c["protected_screening"]
    for name in DISCOVERY:
        assert r["sources"][name]["outcomes_exclusive"]["preliminary_candidate"] == 0
    assert r["sources"]["numinamath_1_5"]["outcomes_exclusive"]["protected_match"] == 2                    # what was found stays found


def test_protected_rows_that_nobody_could_read_leave_nobody_screened(tmp_path, capsys):
    """Two broken lines in a protected file: every digest is right, and still their questions were compared with nothing."""
    pytest.importorskip("pyarrow"), pytest.importorskip("math_verify")
    from selfcorr.testing.acquisition_world import write_world

    write_world(tmp_path / "w", 60, broken_lines=True)
    desk = Desk(tmp_path, capsys)
    assert desk.acquire() == 0 and desk("n") == 6
    r = desk.report("n")
    c, s = r["completeness"], r["sources"]["omni_math"]
    assert (s["rows"], s["records"], s["malformed"]["rows"], s["outcomes_exclusive"]["malformed"], s["rows_as_expected"]) == (5, 3, 2, 2, True)
    assert c["status"] == "partial" and c["protected_inventory"] == {"complete": False, "missing": [], "why_not": {"omni_math": ["2 rows without a question that could be compared"]}}
    assert "INCOMPLETE" in c["protected_screening"] and all(r["sources"][n]["outcomes_exclusive"]["preliminary_candidate"] == 0 for n in DISCOVERY)


def test_a_field_that_this_run_leaves_unread_is_not_called_missing(built):
    s = built.report()["sources"]["humanevalplus"]
    assert s["fields_left_in_the_files"] == ["test"] and list(s["context"]["reasons"]) == ["not read here: task-defining field 'test_sha256' absent"]
    assert "missing_context" not in s["reasons_overlapping"] and s["reasons_overlapping"]["context_not_read"] == 1


def test_without_the_tokenizer_nothing_is_estimated(desk):
    shutil.rmtree(desk.place("tokenizer"))
    assert desk("n") == 6
    r = desk.report("n")
    p = r["discovery_total"]["prompt"]
    assert p["measured"] == 0 and p["unmeasurable"] > 0 and p["median"] is p["max"] is p["fraction_over_the_limit"] is None and "not acquired" in p["why_unmeasured"]
    s = r["sources"]["numinamath_1_5"]["outcomes_exclusive"]
    assert s["preliminary_candidate"] == 0 < s["prompt_length_unmeasured"]


@pytest.mark.parametrize("name, file", [("numinamath_1_5", "data/train-00002-of-00003.parquet"), ("tokenizer", "tokenizer_config.json")])
def test_a_file_that_changed_after_its_acquisition_is_not_read(desk, name, file):
    p = desk.place(name) / file
    raw = bytearray(p.read_bytes())
    raw[len(raw) // 2] ^= 1
    p.write_bytes(bytes(raw))
    before = (desk.root / "c" / "report.json").read_bytes()
    assert desk("c", "--resume") == 2 and "not the file that was acquired" in desk.err and (desk.root / "c" / "report.json").read_bytes() == before


def test_an_empty_place_is_reported_and_nothing_is_fetched(desk):
    shutil.rmtree(desk.data)
    assert desk("n") == 2 and "nothing to characterize" in desk.err


def test_synthetic_files_never_become_genuine_evidence(desk):
    assert desk("n", synthetic=False) == 3 and "never mixed" in desk.err
    assert desk.report()["evidence"] == "synthetic_fixture" and desk.report()["permits"] == [] and "nothing here describes a real dataset" in desk.report()["statement"]
    identity = desk.root / "c" / "identity.json"
    identity.write_text(identity.read_text(encoding="utf-8").replace("synthetic_fixture", "genuine_upstream_files"), encoding="utf-8")
    assert desk("c", "--resume") == 3 and "another kind of evidence" in desk.err


def test_real_files_are_read_only_with_the_approved_rules(built, tmp_path):
    from selfcorr.config.loader import find_config_dir
    from selfcorr.dedup.characterize import Characterization

    r, default = Registry.load(), find_config_dir() / "dedup" / "profile_v0.yaml"
    other = tmp_path / "p.yaml"
    other.write_bytes(default.read_bytes())
    with pytest.raises(SafetyGateError, match="approved profile"):
        Characterization(r, A.load_plan(r), tmp_path, tmp_path / "o", other, default)
    assert Characterization(r, A.load_plan(r), tmp_path, tmp_path / "o", default, default).evidence == "genuine_upstream_files"


def test_a_field_that_is_gone_stops_the_count(desk):
    desk.republish("math500", "test.jsonl", [{"question": "Renamed.", "answer": "54", "subject": "a", "level": 1, "unique_id": "x"}])
    shutil.rmtree(desk.place("math500"))
    assert desk.acquire() == 0 and desk("n") == 2 and "'problem' is in none of its rows" in desk.err


def test_unexpected_numbers_of_rows_are_said(desk):
    import yaml

    inv = yaml.safe_load(desk.inventory.read_text(encoding="utf-8"))
    inv["rows"]["math500"]["test"] += 1
    desk.inventory.write_text(yaml.safe_dump(inv), encoding="utf-8")
    shutil.rmtree(desk.data)
    assert desk.acquire() == 0 and desk("n") == 6                                    # a protected source with too few rows: nobody is screened
    c = desk.report("n")["completeness"]
    assert [x for x in c["unexpected_rows"] if x.startswith("math500")] and list(c["protected_inventory"]["why_not"]) == ["math500"]
    assert desk.report("n")["sources"]["numinamath_1_5"]["outcomes_exclusive"]["preliminary_candidate"] == 0


# -- the border (B18) ----------------------------------------------------------------------------------------------------------------------------------------------


def test_nothing_beyond_counting_is_there(built):
    r = built.report()
    assert "embeddings" in r["stops_before"] and "selection of a pilot" in r["stops_before"]
    text = (Path(cli.__file__).parent / "dedup" / "characterize.py").read_text(encoding="utf-8")
    for word in ("make_embedder", "backends", "relationships", "HubSource", "snapshot_download", "from_pretrained", "assign_roles"):
        assert word not in text
    for p in (built.root / "c" / "parts").rglob("*.jsonl"):
        assert "pens" not in p.read_text(encoding="utf-8")                           # no wording leaves the data root except in the worksheets
