"""GD-P2.1: labelled parts (GD-R1), marks for right or wrong (GD-D3), stale blocks (GD-R2) and the audit of candidates (GD-D5). OFFLINE / SYNTHETIC."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import time
from pathlib import Path

import pytest

from selfcorr.config.loader import load_yaml
from selfcorr.dedup import characterize as K
from selfcorr.dedup import question_eligibility as qe
from selfcorr.dedup.task_context import assess
from selfcorr.errors import SafetyGateError
from selfcorr.testing.builders import make_problem

CODE = "several_questions_in_one_task"
ROOT = Path(__file__).resolve().parents[2]


def flagged(text: str) -> bool:
    return any(r.code == CODE for r in qe.text_reasons(text, None))


OLD = ["(1) Find x. (2) Find y.", "(i) Find x. (ii) Find y.", "(I) Find x. (II) Find y.", "(a) Find x. (b) Find y.", "1. Find 31 + 44. 2. Find 58 - 16.",
       "Find n if: (1) n > 3; (2) n < 5."]
NEW = ["$(1)$ Find x. $(2)$ Find y.", "Calculate: $(1) 2+3$; $(2) 4-1$.", "（1） Find x. （2） Find y.", "（Ⅰ） Find x. （Ⅱ） Find y.", "Let $x=3$.\n\n$(1)$ Find $x^2$;\n\n$(2)$ Find $x^3$.",
       "Given $x=2$.$(1)$Find $x^2$;$(2)$Find $x^3$.", r"$\text{(i)}$ Find x. $\text{(ii)}$ Find y.", "**(1)** Find x;\t \n**(2)** Find y.", "$ (a)$ Show that x > 0. $ (b)$ Find x.",
       "Example 3 (1) Find x;\n(2) Is y prime?", r"Calculate: $\left(1\right)x\cdot x=$______；$(2)3x-x=\_\_\_\_$.", "① If x = 2, find y. ② If x = 3, find y.", "⑴ Find x. ⑵ Find y.",
       "$(1)|-3|+2$；$(2)12-7$.", "Find the zero of the following functions:\n\\[(1) y = x-1\\]\n\\[(2) y = x-2\\]", "[b]p1.[/b] Find 2+3.\n\n[b]p2.[/b] Find 2+4.",
       "Find: \n(1) the period of $f(x)$; $(2)$ the maximum of $f(x)$.",
       "【Try】$(1)$ Considering $a$ as a whole, $a+a=$______；$(2)$ If $a=4$, find $2a$.", "$(①)$ Find $a$;\n$(②)$ Find $b$;", "$(1)$ Find $a$.\n$(2)$ Conjecture a formula.",
       "\\((1)\\) Find x. \\((2)\\) Find y.", "Let x=1. \\\\((1)\\\\) Find y. \\\\((2)\\\\) Find z.", "Given $a=1$.\n$(\\text{I})$ Find $b$;\n$(\\mathrm{II})$ Find $c$.",
       "$(1)$ Find $a$. $(2)$ If the value in $(1)$ is even, find $b$."]
SINGLE = ["Given $f(1)=2$ and $f(2)=5$, find $f(3)$.", "Compute $a(2)+3(2)$ for $a=1$.", "Compute $3(1)+4(2)$.", "Find $\\sin(1)+\\sin(2)$.", "$(1)$ Find x.", "(2) Find x.",
          "From $x+y=3$ (1) and $x-y=1$ (2), find $x$. Is (1) or (2) steeper?", "Substitute $x=(1)$ and $y=(2)$. What is $x+y$?", "How many integers (1) have 5 digits, (2) end in 6, and (3) are divisible by 3?",
          "Let $a>b>c$ satisfy: $(1)$ $2b=a+c$; $(2)$ $b$ is an integer; $(3)$ $a^2+b^2+c^2=84$. Find $b$.",
          "$$\\begin{array}{l}\\text { (1) } a_{1}<a_{2}, \\\\ \\text { (2) } a_{1}+a_{2}=9.\\end{array}$$ Find the maximum of $a_{1}$.",
          "Which numbers are read the same (i) from left to right, and (ii) upside down?", "Find the equation (1) of a line through $f(1)$ and $f(2)$.", "Points (1) and (2) are 3 cm apart. How far is (1) from (3)?",
          "&(1)& x \\text{ is even;}\\qquad \\qquad \\\\ &(2)& y=x+1\\text{; and}\\qquad \\\\ &(3)& z=y. How many values of $z$ are possible?",
          "To cook: ① Wash the pot and fill it, 2 minutes; ② Boil the water, 10 minutes. The least time is ____ minutes.",
          "Compute \\(f(1)\\) and \\(f(2)\\).", "\\\\((1)\\\\) Find x."]


@pytest.mark.parametrize("text", OLD + NEW)
def test_ordered_parts_are_quarantined_and_nothing_else_changes(text):
    before = str(text)
    reasons = qe.text_reasons(text, None)
    assert [(r.code, r.disposition) for r in reasons if r.code == CODE] == [(CODE, "quarantined")] and text == before


@pytest.mark.parametrize("text", SINGLE)
def test_arguments_isolated_labels_and_conditions_are_no_parts(text):
    assert not flagged(text)


def test_without_the_correction_the_forms_of_gd_p2_are_missed(monkeypatch):
    monkeypatch.setattr(qe, "_labelled_parts", lambda q: False)
    assert all(map(flagged, OLD)) and not any(map(flagged, NEW))


def test_order_and_company_of_the_labels_matter():
    assert not flagged("$(2)$ Find x. $(1)$ Find y.") and not flagged("$(1)$ Find x. $(3)$ Find y.") and not flagged("$(1)$ Find x. $(b)$ Find y.")
    assert flagged("$(1)$ holds. $(2)$ holds.\n$(1)$ Find x. $(2)$ Find y.")                 # conditions first, then the questions


def _record(question, answer="13", kind="math-word-problem", synthetic=False):
    raw = make_problem(source_dataset="numinamath_1_5", question=question, reference_answer=answer, question_sha256=qe.question_digest(question),
                       source_metadata={"question_type": kind, "problem_is_valid": "Yes", "solution_is_valid": "Yes", "synthetic": synthetic},
                       answer_check={"status": "parsed", "method": "math_verify"}, eligibility={"status": "accepted", "reasons": [], "flags": []})
    e = load_yaml(ROOT / "configs" / "dedup" / "profile_v0.yaml")["eligibility"]
    a = qe.assess_record(raw, assess(question, adapter="hf_qa"), source_rules=e["sources"]["numinamath_1_5"], supported_formats=e["supported_formats"],
                         validated_formats=e["validated_formats"])
    return raw, a


def test_the_reason_quarantines_and_harder_reasons_keep_their_precedence():
    q = "$(1)$ Find x. $(2)$ Find y."
    raw, a = _record(q)
    assert (a.disposition, a.codes, a.participates) == ("quarantined", {CODE}, True) and raw.question == q and raw.reference_answer == "13" and a.question_sha256 == qe.question_digest(q)
    assert _record(q, synthetic=True)[1].disposition == "excluded" and _record(q, kind="proof")[1].disposition == "excluded"
    choice = _record("$(1)$ Find x. $(2)$ Find y. (A) 1 (B) 2 (C) 3 (D) 4")[1]
    assert choice.disposition == "excluded" and "multiple_choice" in choice.codes and CODE not in choice.codes
    assert {CODE, "missing_context"} <= _record(q + " <image>")[1].codes


@pytest.mark.parametrize("answer", ["Yes", "no", "True", "FALSE", "$\\text{No}$", "\\mathrm{Yes}", "\\boxed{\\text{True}}", "√", "×", "\\text{√}", "\\checkmark", "\\text{√, √, ○, √}", "Yes.",
                                    "(√)", "√.", "√、×", "✔\ufe0f", "\\text{真}", "\\text{不是}", "不够", "\\text{有解}", "\\text{不存在}"])
def test_an_answer_of_right_or_wrong_is_no_candidate_but_stays_in_the_screening(answer):
    assert qe.answer_format(answer)[0] is None
    a = _record("Is 7 a prime number?", answer)[1]
    assert a.disposition == "quarantined" and "answer_format_unsupported" in a.codes and a.participates


def test_ordinary_answers_keep_their_format():
    assert [qe.answer_format(x)[0] for x in ("18√3", "2×3", "n", "T", "\\sqrt{2}", "-4", "3/4")] == ["expression"] * 5 + ["integer", "fraction"]


@pytest.mark.parametrize("unit", ["(1)", "\n(1) a \n(2) b ", "$", "a (2) ", "\\text{(1)", "(1)" + " " * 250, "[b]p", "(i", "find ", "\n$(1)$ find (a) if (i) "])
def test_long_questions_take_time_in_proportion(unit):
    text = unit * (200_000 // len(unit))
    began = time.perf_counter()
    qe._labelled_parts(text)
    assert time.perf_counter() - began < 15                                                # a quadratic search takes minutes


# -- the characterization -------------------------------------------------------------------------------------------------------------------------------------

from test_gd_p1_characterization import DONE, HAVE, Desk, built, desk  # noqa: E402,F401  (its synthetic world and command)


def _script():
    spec = importlib.util.spec_from_file_location("gd_candidate_audit", ROOT / "scripts" / "gd_candidate_audit.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_rule_is_part_of_the_identity_and_old_blocks_are_never_served_as_new(desk, monkeypatch, tmp_path):
    assert "dedup/question_eligibility.py" in K.IMPLEMENTATION
    import selfcorr

    copy = tmp_path / "src"
    for name in K.IMPLEMENTATION:
        (copy / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(selfcorr.__file__).parent / name, copy / name)
    path = copy / "dedup" / "question_eligibility.py"
    monkeypatch.setattr(K, "__file__", str(copy / "dedup" / "characterize.py"))
    same = K.implementation_sha256()
    text = path.read_text(encoding="utf-8")
    assert text.count(" or _labelled_parts(question)") == 1
    path.write_text(text.replace(" or _labelled_parts(question)", ""), encoding="utf-8", newline="\n")
    other = K.implementation_sha256()
    assert other != same and desk.report()["identity"]["implementation_sha256"] == same
    assert desk("c", "--resume") == DONE and desk.said["blocks"]["reused"] == 0 and desk.said["blocks"]["computed"] > 0
    assert desk.report()["identity"]["implementation_sha256"] == other


@pytest.fixture
def parts_world(desk):
    """The synthetic NuminaMath file with a dozen of its candidates turned into questions of several parts."""
    import pyarrow.parquet as pq

    path = sorted((desk.world / "hub" / "numinamath_1_5").rglob("*.parquet"))[0]
    rows, open_ = pq.read_table(path).to_pylist(), {r["l"] for r in desk.parts("numinamath_1_5") if r.get("d") == "eligible"}
    rel = path.relative_to(desk.world / "hub" / "numinamath_1_5").as_posix()
    mine = [n for n in range(len(rows)) if f"{rel}#{n}" in open_][:12]
    assert len(mine) == 12
    for k, n in enumerate(mine):
        rows[n]["problem"] = NEW[k] + f" Here $k={k}$."
    twin = next(n for n in range(len(rows)) if f"{rel}#{n}" in open_ and n not in mine)
    rows[mine[0]]["problem"] = NEW[0]
    rows.append({**rows[twin], "problem": rows[twin]["problem"] + "  ", "answer": "7"})                  # the same wording in another record
    desk.republish("numinamath_1_5", rel, rows)
    shutil.rmtree(desk.place("numinamath_1_5"))
    assert desk.acquire() == 0
    return desk, {f"{rel}#{n}" for n in mine}


def test_an_interrupted_run_with_the_corrected_rule_equals_a_clean_one(parts_world):
    desk, mine = parts_world
    assert desk("clean") == DONE and desk("cut", "--stop-after-blocks", "3") == 2 and desk("cut", "--resume") == DONE
    assert desk.report("cut") == desk.report("clean")
    got = {r["l"]: r for r in desk.parts("numinamath_1_5", "clean")}
    assert mine and all([CODE, "quarantined"] in got[x]["r"] and got[x]["d"] == "quarantined" for x in mine)
    if HAVE:
        s = _script()
        sheets = [s.draw(desk.root / o, desk.data, desk.root / f"{o}-audit", inventory=desk.inventory) for o in ("cut", "clean")]
        assert sheets[0] == sheets[1] and sheets[0]["drawn"] > 0


@pytest.mark.skipif(not HAVE, reason="without a tokenizer no record is a preliminary candidate")
def test_the_audit_draws_only_candidates_and_the_same_ones_every_time(parts_world):
    desk, mine = parts_world
    assert desk("n") == DONE
    s, before = _script(), {p: p.read_bytes() for p in (desk.root / "n").rglob("*") if p.is_file()}
    first = s.draw(desk.root / "n", desk.data, desk.root / "a1", inventory=desk.inventory)
    again = s.draw(desk.root / "n", desk.data, desk.root / "a2", inventory=desk.inventory)
    sheet = [json.loads(x) for x in (desk.root / "a1" / "numinamath_1_5_candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    assert first == again and (desk.root / "a1" / "numinamath_1_5_candidates.jsonl").read_bytes() == (desk.root / "a2" / "numinamath_1_5_candidates.jsonl").read_bytes()
    parts = {r["l"]: r for r in desk.parts("numinamath_1_5", "n")}
    protected = {r["n"] for k in ("gsm8k", "math500", "omni_math", "lemma", "humanevalplus", "matharena_final_answer") for r in desk.parts(k, "n") if r.get("n")}
    assert all(parts[x["locator"]]["d"] == "eligible" and parts[x["locator"]]["n"] not in protected and x["locator"] not in mine for x in sheet)
    assert len({parts[x["locator"]]["n"] for x in sheet}) == len(sheet) == first["drawn"] <= 30 and first["shortfall"] == 30 - len(sheet)
    assert all(x["review"]["status"] == "unreviewed" and x["question"] and x["reference"] and qe.question_digest(x["question"]) == x["question_sha256"] for x in sheet)
    assert first["frame"]["preliminary_candidates"] == desk.report("n")["sources"]["numinamath_1_5"]["outcomes_exclusive"]["preliminary_candidate"]
    few = s.draw(desk.root / "n", desk.data, desk.root / "a3", inventory=desk.inventory, wanted=5)
    ids = [x["record_id"] for x in sheet]
    assert few["drawn"] == 5 and [json.loads(x)["record_id"] for x in (desk.root / "a3" / "numinamath_1_5_candidates.jsonl").read_text(encoding="utf-8").splitlines()] == ids[:5]
    many = s.draw(desk.root / "n", desk.data, desk.root / "a4", inventory=desk.inventory, wanted=10_000)
    assert many["skipped_as_the_same_wording"] >= 1
    assert many["shortfall"] == 10_000 - many["drawn"] > 0 and many["drawn"] + many["skipped_as_the_same_wording"] == many["frame"]["distinct_record_ids"]
    assert {p: p.read_bytes() for p in (desk.root / "n").rglob("*") if p.is_file()} == before


@pytest.mark.skipif(not HAVE, reason="without a tokenizer no record is a preliminary candidate")
def test_blocks_left_over_from_a_run_with_smaller_blocks_are_not_counted(desk):
    s = _script()
    want = s.draw(desk.root / "c", desk.data, desk.root / "a", inventory=desk.inventory)["frame"]
    small = len(list((desk.root / "c" / "parts" / "numinamath_1_5").glob("*.jsonl")))
    assert desk("c", "--resume", "--block-rows", "200") == DONE
    assert len(list((desk.root / "c" / "parts" / "numinamath_1_5").glob("*.jsonl"))) == small
    assert s.draw(desk.root / "c", desk.data, desk.root / "b", inventory=desk.inventory)["frame"] == want


@pytest.mark.skipif(not HAVE, reason="without a tokenizer no record is a preliminary candidate")
def test_the_audit_keeps_earlier_reviews_and_refuses_what_it_should(desk, capsys):
    s, c = _script(), desk.root / "c"
    s.draw(c, desk.data, desk.root / "a", inventory=desk.inventory)
    rows = [json.loads(x) for x in (desk.root / "a" / "numinamath_1_5_candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    review = {"status": "reviewed", "reviewer": "r1", "reference_correct": True, "notes": "x"}
    old = desk.root / "old"
    old.mkdir()
    (old / "numinamath_1_5.jsonl").write_text(json.dumps({**rows[2], "audit_id": "numinamath_1_5-07", "review": review}) + "\n", encoding="utf-8", newline="\n")
    earlier = hashlib.sha256((old / "numinamath_1_5.jsonl").read_bytes()).hexdigest()
    got = s.draw(c, desk.data, desk.root / "b", inventory=desk.inventory, existing=[old])
    new = [json.loads(x) for x in (desk.root / "b" / "numinamath_1_5_candidates.jsonl").read_text(encoding="utf-8").splitlines()]
    assert got["overlap_with_earlier_worksheets"] == 1 and new[2]["review"] == review and new[2]["earlier_audit"]["audit_id"] == "numinamath_1_5-07"
    assert [x["record_id"] for x in new] == [x["record_id"] for x in rows] and hashlib.sha256((old / "numinamath_1_5.jsonl").read_bytes()).hexdigest() == earlier

    blank = desk.root / "blank"
    shutil.copytree(desk.root / "a", blank)                                                # the candidate worksheet of another draw, unreviewed
    for order in ([old, blank], [blank, old]):
        s.draw(c, desk.data, desk.root / f"o{order[0].name}", inventory=desk.inventory, existing=order)
        kept = [json.loads(x) for x in (desk.root / f"o{order[0].name}" / "numinamath_1_5_candidates.jsonl").read_text(encoding="utf-8").splitlines()]
        assert kept[2]["review"] == review                                                 # whatever the order, a review is not lost
    (blank / "numinamath_1_5_candidates.jsonl").write_text(json.dumps({**rows[2], "review": {**review, "reference_correct": False}}) + "\n", encoding="utf-8")
    with pytest.raises(SafetyGateError, match="different reviews"):
        s.draw(c, desk.data, desk.root / "conflict", inventory=desk.inventory, existing=[old, blank])
    (desk.root / "b" / "summary.json").unlink()                                            # interrupted between the two files
    assert s.draw(c, desk.data, desk.root / "b", inventory=desk.inventory, existing=[old]) == got and (desk.root / "b" / "summary.json").is_file()

    def run(char, out):
        return s.main(["--characterization", str(char), "--data-root", str(desk.data), "--inventory", str(desk.inventory), "--out", str(out)])

    sheet = desk.root / "a" / "numinamath_1_5_candidates.jsonl"
    done = 6 if got["shortfall"] else 0
    assert run(c, desk.root / "a") == done                                                 # the same draw again changes nothing
    sheet.write_text(sheet.read_text(encoding="utf-8").replace("unreviewed", "reviewed", 1), encoding="utf-8", newline="\n")
    mine = sheet.read_bytes()
    assert run(c, desk.root / "a") == 3 and sheet.read_bytes() == mine                     # somebody's work
    assert run(c, ROOT / "never-written") == 3 and not (ROOT / "never-written").exists()   # questions stay out of the repository
    assert run(c, c) == 3 and run(c, c / "parts" / "x") == 3
    part = sorted((c / "parts" / "numinamath_1_5").glob("*.jsonl"))[0]
    text = part.read_bytes()
    part.write_bytes(text.replace(b"natural", b"NATURAL", 1))
    assert run(c, desk.root / "z1") == 3
    part.write_bytes(text)
    report = json.loads((c / "report.json").read_text(encoding="utf-8"))
    from selfcorr.storage.ids import content_digest

    report["identity"]["implementation_sha256"] = "0" * 64                                 # a result of the rules before the correction
    report["result_sha256"] = content_digest({k: v for k, v in report.items() if k != "result_sha256"})
    (c / "report.json").write_text(json.dumps(report), encoding="utf-8")
    capsys.readouterr()
    assert run(c, desk.root / "z2") == 3 and "another implementation" in capsys.readouterr().err and not (desk.root / "z2").exists()
