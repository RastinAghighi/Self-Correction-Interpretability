"""Reference-answer validation with the official Math-Verify library.

What this does and does not establish:

* ``parsed`` means Math-Verify could turn the reference answer into a mathematical object. It does **not** mean the
  reference answer is correct, and Math-Verify cannot check reasoning steps or proofs.
* Answers that need another method are labelled, not discarded: ``choice`` (multiple-choice letters),
  ``requires_task_scorer`` (Reasoning Gym), ``requires_unit_tests`` (HumanEval+), ``proof``.

Math-Verify runs in one long-lived worker process with a hard per-item timeout. Its built-in timeout uses
``signal.alarm`` on POSIX (main thread only) and a per-call multiprocessing path on Windows that its authors call a
"huge performance penalty"; a persistent worker gives the same bound on both platforms. Parsing uses
``fallback_mode="no_fallback"`` because the default fallback returns the raw string for malformed input, which
would otherwise look like a successful parse.
"""

from __future__ import annotations

import multiprocessing as mp
import time
import re
from importlib import metadata
from typing import Any, Optional

from ..contracts.problem import AnswerCheck
from ..errors import DependencyUnavailableError

DISJUNCTION_RE = re.compile(r"(\\text\{\s*or\s*\}|\\(?:quad|qquad)?\s*\\text\{\s*or\s*\}|\bor\b)", re.IGNORECASE)
CHOICE_RE = re.compile(r"^\s*(?:\\text\{)?\s*\(?\s*([A-Ea-e])\s*\)?\s*\}?\s*[.:]?\s*$")
STARTUP_TIMEOUT_S = 120.0


def math_verify_version() -> Optional[str]:
    try:
        return f"math-verify=={metadata.version('math-verify')}"
    except metadata.PackageNotFoundError:
        return None


def _worker_main(conn) -> None:  # pragma: no cover - runs in the child process
    import logging
    import warnings

    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    try:
        from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
    except Exception as exc:  # noqa: BLE001
        conn.send(("import_error", repr(exc)))
        return
    cfg = [LatexExtractionConfig(), ExprExtractionConfig()]

    def _parse(text: str):
        return parse(text, extraction_config=cfg, fallback_mode="no_fallback", parsing_timeout=None)

    conn.send(("ready", None))
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        op = msg[0]
        try:
            if op == "parse":
                out = _parse(msg[1])
                conn.send(("ok", [str(x) for x in out if not isinstance(x, str)]))
            elif op == "verify":
                gold, pred = _parse(msg[1]), _parse(msg[2])
                conn.send(("ok", bool(gold) and bool(pred) and verify(gold, pred, timeout_seconds=None)))
            elif op == "sleep":  # exercises the timeout path in tests; does nothing else
                import time as _time

                _time.sleep(float(msg[1]))
                conn.send(("ok", []))
            elif op == "stop":
                return
        except Exception as exc:  # noqa: BLE001
            conn.send(("error", f"{type(exc).__name__}: {exc}"[:300]))


class AnswerVerifier:
    """Context manager around a Math-Verify worker. ``timeout_s`` bounds every single parse/verify call."""

    def __init__(self, timeout_s: float = 5.0):
        if math_verify_version() is None:
            raise DependencyUnavailableError("answer validation needs the 'verify' extra: pip install -e \".[verify]\"")
        self.timeout_s = timeout_s
        self.version = math_verify_version()
        self._proc = None
        self._conn = None
        self.timeouts = 0
        self.restarts = 0

    def spec(self) -> dict:
        """Everything that decides an answer of :meth:`equivalent`, for whoever stores results (GD-I1.1). A timeout is an outcome too."""
        def version(name: str) -> Optional[str]:
            try:
                return metadata.version(name)
            except metadata.PackageNotFoundError:
                return None

        return {"backend": self.version, "sympy": version("sympy"), "latex2sympy2_extended": version("latex2sympy2_extended"),
                "timeout_s": float(self.timeout_s), "extraction": ["LatexExtractionConfig()", "ExprExtractionConfig()"],
                "fallback_mode": "no_fallback", "input": "wrapped in $ unless it is delimited already"}

    def __enter__(self) -> "AnswerVerifier":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _start(self) -> None:
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=_worker_main, args=(child,), daemon=True)
        proc.start()
        child.close()
        deadline = time.monotonic() + STARTUP_TIMEOUT_S
        while not parent.poll(0.25):
            if not proc.is_alive():  # fail fast instead of waiting out the timeout
                raise DependencyUnavailableError(
                    f"Math-Verify worker exited during startup (exit code {proc.exitcode}). If you call selfcorr from "
                    "your own script, guard it with `if __name__ == \"__main__\":` (spawn re-imports the main module)."
                )
            if time.monotonic() > deadline:
                proc.kill()
                raise DependencyUnavailableError("Math-Verify worker did not start within the startup timeout")
        status, detail = parent.recv()
        if status != "ready":
            proc.kill()
            raise DependencyUnavailableError(f"Math-Verify worker failed to import: {detail}")
        self._proc, self._conn = proc, parent

    def _kill(self) -> None:
        if self._proc is not None:
            self._proc.kill()
            self._proc.join(5)
        self._proc = self._conn = None

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.send(("stop",))
            except (OSError, ValueError):
                pass
        if self._proc is not None:
            self._proc.join(5)
            if self._proc.is_alive():
                self._proc.kill()
        self._proc = self._conn = None

    def _ask(self, *msg) -> tuple[str, Any]:
        if self._proc is None:
            self._start()
        assert self._conn is not None
        self._conn.send(msg)
        if not self._conn.poll(self.timeout_s):
            self.timeouts += 1
            self.restarts += 1
            self._kill()  # a hung sympy call cannot be interrupted any other way
            return "timeout", None
        try:
            return self._conn.recv()
        except EOFError:
            self.restarts += 1
            self._kill()
            return "error", "worker exited unexpectedly"

    def parse_math(self, text: str) -> tuple[str, Optional[list[str]], str]:
        """Return (status, parsed reprs, detail) with status in {'ok', 'empty', 'timeout', 'error'}."""
        status, payload = self._ask("parse", text)
        if status != "ok":
            return status, None, str(payload or "")
        return ("ok" if payload else "empty"), payload, ""

    def equivalent(self, gold: str, pred: str) -> Optional[bool]:
        """Mathematical equivalence of two answers (gold first; Math-Verify is asymmetric). None on timeout/error."""
        status, payload = self._ask("verify", _as_latex(gold), _as_latex(pred))
        return bool(payload) if status == "ok" else None


def _as_latex(raw: str) -> str:
    s = raw.strip()
    if "$" in s or "\\boxed" in s or s.startswith("\\(") or s.startswith("\\["):
        return s
    return f"${s}$"


def normalize_choice(raw: str) -> Optional[str]:
    m = CHOICE_RE.match(raw.replace("$", ""))
    return m.group(1).upper() if m else None


def check_reference_answer(raw: Optional[str], kind: str, verifier: Optional[AnswerVerifier]) -> AnswerCheck:
    """Classify one reference answer. Never raises for bad data: every outcome is a labelled status."""
    version = verifier.version if verifier else math_verify_version()
    if kind == "unit_tests":
        return AnswerCheck(status="requires_unit_tests", method="unit_tests", raw=raw, detail="graded by sandboxed tests")
    if kind == "task_scorer":
        return AnswerCheck(status="requires_task_scorer", method="task_scorer", raw=raw,
                           detail="graded by the task's official scorer")
    if kind == "proof":
        return AnswerCheck(status="proof", method="none", raw=raw, detail="proof-only problem; no final answer")
    if raw is None or not str(raw).strip():
        return AnswerCheck(status="missing", method="none", raw=raw)
    raw = str(raw)
    if kind == "choice":
        letter = normalize_choice(raw)
        if letter:
            return AnswerCheck(status="choice", method="choice_letter", raw=raw, parsed=letter, verifier=version)
        if len(re.findall(r"\b[A-E]\b", raw)) > 1:
            return AnswerCheck(status="multiple_candidates", method="choice_letter", raw=raw,
                               detail="several option letters")
        return AnswerCheck(status="unparseable", method="choice_letter", raw=raw, detail="not a single option letter")
    if DISJUNCTION_RE.search(raw):
        return AnswerCheck(status="multiple_candidates", method="math_verify", raw=raw,
                           detail="disjunctive reference ('or'); acceptance policy needed", verifier=version)
    if verifier is None:
        raise DependencyUnavailableError("math answers need an AnswerVerifier (Math-Verify)")
    status, parsed, detail = verifier.parse_math(_as_latex(raw))
    if status == "empty" and _as_latex(raw) != raw:
        status, parsed, detail = verifier.parse_math(raw)
    if status == "ok":
        return AnswerCheck(status="parsed", method="math_verify", raw=raw, parsed=parsed[0][:500], verifier=version)
    if status == "empty":
        return AnswerCheck(status="unparseable", method="math_verify", raw=raw,
                           detail="Math-Verify returned no mathematical object", verifier=version)
    if status == "timeout":
        return AnswerCheck(status="timeout", method="math_verify", raw=raw,
                           detail=f"exceeded {verifier.timeout_s}s", verifier=version)
    return AnswerCheck(status="error", method="math_verify", raw=raw, detail=detail[:300], verifier=version)


def conflicting(answers: list[Optional[str]], verifier: Optional[AnswerVerifier]) -> bool:
    """True if two or more distinct reference answers are not all mutually equivalent."""
    distinct = sorted({a.strip() for a in answers if a and a.strip()})
    if len(distinct) < 2:
        return False
    if verifier is None:
        return True
    first = distinct[0]
    return any(verifier.equivalent(first, other) is not True for other in distinct[1:])
