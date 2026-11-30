"""Reference-answer validation through the official Math-Verify library (worker process, bounded timeouts)."""

from __future__ import annotations

import pytest

from selfcorr.data.answers import AnswerVerifier, check_reference_answer, conflicting, normalize_choice


@pytest.mark.parametrize(
    "gold, pred, expected",
    [
        ("12", "12", True),                                   # integers
        ("12", "13", False),
        ("\\frac{1}{2}", "0.5", True),                        # fraction vs decimal
        ("\\frac{1}{2}", "1/2", True),
        ("0.333", "\\frac{1}{3}", False),                     # rounding is not equivalence at 6 digits
        ("x^2+2x+1", "(x+1)^2", True),                        # algebraic / symbolic
        ("\\frac{\\sqrt{2}}{2}", "\\frac{1}{\\sqrt{2}}", True),
        ("42", "\\boxed{42}", True),                          # boxed answers
        ("1200", "1{,}200", True),                            # LaTeX thousands separator
        ("\\left( 3, \\frac{\\pi}{2} \\right)", "(3, \\frac{\\pi}{2})", True),
    ],
)
def test_mathematical_equivalence(answer_verifier, gold, pred, expected):
    assert answer_verifier.equivalent(gold, pred) is expected


@pytest.mark.parametrize("raw", ["12", "\\frac{14}{3}", "-2,1+i\\sqrt{3},1-i\\sqrt{3}", "\\lceil \\log_2 n \\rceil",
                                 "\\boxed{7}", "$\\$1,200$",
                                 "\\begin{pmatrix}5/13&12/13\\\\12/13&-5/13\\end{pmatrix}"])  # matrices parse
def test_parseable_reference_answers(answer_verifier, raw):
    check = check_reference_answer(raw, "math", answer_verifier)
    assert check.status == "parsed" and check.method == "math_verify" and check.parsed
    assert check.verifier.startswith("math-verify==")


@pytest.mark.parametrize("raw, status", [
    ("\\sqrt{", "unparseable"),                               # malformed (default fallback would return the raw string)
    ("\\mathbb{C}(t)", "unparseable"),                        # observed in DeepMath
    ("\\left( \\frac{b^3}{4}, b \\right)", "unparseable"),     # observed in OpenMathReasoning (symbolic tuple)
    ("f(x) = 0 \\text{ or } f(x) = x", "multiple_candidates"),  # observed in Omni-MATH
    ("2, 3, or 4", "multiple_candidates"),                    # observed in DeepScaleR
    (None, "missing"),
    ("   ", "missing"),
])
def test_unsupported_and_ambiguous_answers_are_labelled_not_dropped(answer_verifier, raw, status):
    assert check_reference_answer(raw, "math", answer_verifier).status == status


def test_other_verification_methods_are_routed_not_parsed():
    assert check_reference_answer("x", "unit_tests", None).status == "requires_unit_tests"
    assert check_reference_answer("7", "task_scorer", None).status == "requires_task_scorer"
    assert check_reference_answer("proof", "proof", None).status == "proof"
    assert check_reference_answer("(B)", "choice", None).parsed == "B"
    assert check_reference_answer("A and C", "choice", None).status == "multiple_candidates"
    assert check_reference_answer("4", "choice", None).status == "unparseable"
    assert normalize_choice("\\text{(D)}") == "D" and normalize_choice("DE") is None


def test_parse_success_does_not_imply_correctness(answer_verifier):
    # A wrong reference answer parses just as well as a right one: parseability is all this establishes.
    assert check_reference_answer("13", "math", answer_verifier).status == "parsed"
    assert answer_verifier.equivalent("13", "5 + 7") is False


def test_conflicting_reference_answers(answer_verifier):
    assert conflicting(["3", "4"], answer_verifier) is True
    assert conflicting(["\\frac{1}{2}", "0.5"], answer_verifier) is False  # equivalent forms do not conflict
    assert conflicting(["6", "6", None], answer_verifier) is False


def test_timeout_kills_and_restarts_the_worker():
    pytest.importorskip("math_verify")
    with AnswerVerifier(timeout_s=0.5) as v:
        assert v._ask("sleep", 5)[0] == "timeout" and v.timeouts == 1 and v.restarts == 1
        assert v.parse_math("$2$")[0] == "ok"  # a fresh worker serves the next request
