"""Two-dimensional relationship verification: mathematical equivalence and leakage relevance (M2.2; D-135).

Candidate retrieval (exact normalization, MinHash, semantic kNN, template groups) proposes pairs; it never decides
them. A *relationship verifier* returns two separate verdicts per pair:

* ``equivalence``       - ``equivalent`` | ``not_equivalent`` | ``uncertain`` | ``not_assessed``
* ``leakage_relevance`` - ``leakage_relevant`` | ``not_leakage_relevant`` | ``uncertain`` | ``not_assessed``

judged against the owner-approved Q4 definition (``leakage-relevance-v1``, recorded verbatim in D-135 and in
``contracts.pool.LEAKAGE_RELEVANCE_DEFINITION``). A not-equivalent verdict never implies "not leakage-relevant";
equivalence implies leakage relevance by definition. Uncertainty and abstention are preserved, never resolved to a
default.

Backends (Q1: judges are backend-independent; no vLLM requirement, no production judge selected here):

* :class:`ScriptedRelationshipVerifier` - deterministic scripted verdicts for offline fixtures (test-only).
* :class:`EquivalenceOnlyAdapter` - wraps the historical single-dimension equivalence judge (``YES``/``NO``). Its
  ``YES`` supports *equivalent* (and therefore, by definition, leakage-relevant); its ``NO`` supports only
  *not equivalent* and leaves leakage relevance ``not_assessed`` - the pair stays unresolved (fail closed).
* :class:`OpenAIRelationshipVerifier` - an OpenAI-compatible chat judge asking both questions with a **draft,
  unapproved** rubric. Its spec says so, and a release produced with it carries a scientific blocker.

Verdicts are cached by :class:`VerificationCache` under a key that binds both question contents, the verification
task, the definition version and the complete verifier identity, so a changed definition, rubric, judge, revision,
decoding or parser can never reuse an older verdict, and a historical single-dimension verdict is never read as a
two-dimensional one.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, Sequence

from ..contracts.pool import LEAKAGE_RELEVANCE_DEFINITION, LEAKAGE_RELEVANCE_DEFINITION_VERSION
from ..errors import ConfigError

EQUIVALENCE = ("equivalent", "not_equivalent", "uncertain", "not_assessed")
LEAKAGE = ("leakage_relevant", "not_leakage_relevant", "uncertain", "not_assessed")
BASES = ("mathematical_equivalence", "shared_problem_specific_derivation", "shared_distinctive_information_or_structure")
VERIFICATION_TASK = "equivalence_and_leakage_relevance"


@dataclass(frozen=True)
class RelationshipVerdict:
    equivalence: str
    leakage_relevance: str
    leakage_basis: tuple[str, ...] = ()
    explanation: str = ""
    raw: str = ""
    # M2.1 (D2 / D-178): "derived_from_equivalence" when the leakage verdict follows from an equivalence verdict
    # (never a separate empirical assessment); ``accepted`` is False for verdicts from a verifier whose definition,
    # rubric, configuration and acceptance for the revised task are not established (e.g. the historical YES/NO
    # judge without an acceptance record): such verdicts are kept as evidence but never resolve a pair.
    leakage_source: str = "assessed"
    accepted: bool = True

    def problems(self) -> list[str]:
        out = []
        if self.equivalence not in EQUIVALENCE:
            out.append(f"unknown equivalence verdict {self.equivalence!r}")
        if self.leakage_relevance not in LEAKAGE:
            out.append(f"unknown leakage verdict {self.leakage_relevance!r}")
        if set(self.leakage_basis) - set(BASES) or len(set(self.leakage_basis)) != len(self.leakage_basis):
            out.append(f"invalid leakage basis {list(self.leakage_basis)}")
        if self.equivalence == "equivalent" and self.leakage_relevance != "leakage_relevant":
            out.append("equivalent questions are leakage-relevant by definition (D-135)")
        if (self.leakage_relevance == "leakage_relevant") != bool(self.leakage_basis):
            out.append("a leakage-relevant verdict states its basis (and only it does)")
        if ("mathematical_equivalence" in self.leakage_basis) != (self.equivalence == "equivalent"):
            out.append("the basis 'mathematical_equivalence' applies exactly to equivalent questions")
        if self.leakage_source not in ("assessed", "derived_from_equivalence"):
            out.append(f"unknown leakage source {self.leakage_source!r}")
        if self.leakage_source == "derived_from_equivalence" and self.equivalence != "equivalent":
            out.append("leakage relevance can be derived only from an equivalence verdict")
        return out

    @property
    def state(self) -> str:
        """``verified`` (both definite), ``uncertain`` (a verdict is uncertain), ``incomplete`` (a dimension was not
        assessed). Only ``verified`` resolves a pair."""
        if "not_assessed" in (self.equivalence, self.leakage_relevance) or not self.accepted:
            return "incomplete"
        if "uncertain" in (self.equivalence, self.leakage_relevance):
            return "uncertain"
        return "verified"

    def to_dict(self) -> dict:
        return {"equivalence": self.equivalence, "leakage_relevance": self.leakage_relevance,
                "leakage_basis": list(self.leakage_basis), "explanation": self.explanation, "raw": self.raw,
                "leakage_source": self.leakage_source, "accepted": self.accepted}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RelationshipVerdict":
        return cls(d["equivalence"], d["leakage_relevance"], tuple(d.get("leakage_basis") or ()),
                   d.get("explanation", ""), d.get("raw", ""), d.get("leakage_source", "assessed"),
                   bool(d.get("accepted", True)))


MALFORMED = "malformed verifier output"


CONTRADICTORY = "contradictory verifier output"


def sanitize(v: RelationshipVerdict) -> RelationshipVerdict:
    """A malformed verdict is never coerced into a decision: it becomes uncertain in both dimensions with the original
    values and raw output kept. Equivalence together with leakage irrelevance contradicts Q4 (D-178) and is recorded
    as such (explicit quarantine), never resolved by keeping one of the two verdicts."""
    if not v.problems():
        return v
    kind = CONTRADICTORY if (v.equivalence == "equivalent" and v.leakage_relevance == "not_leakage_relevant") \
        else MALFORMED
    original = f"original verdict: equivalence={v.equivalence}, leakage_relevance={v.leakage_relevance}, " \
               f"basis={list(v.leakage_basis)}"
    return RelationshipVerdict("uncertain", "uncertain", (), f"{kind}: {'; '.join(v.problems())}; {original}", v.raw,
                               accepted=v.accepted)


class RelationshipVerifier(Protocol):
    test_only: bool

    def spec(self) -> dict: ...

    def verify(self, pairs: Sequence[tuple[str, str]]) -> list[RelationshipVerdict]: ...


def verifier_fingerprint(spec: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(dict(spec), sort_keys=True).encode()).hexdigest()


# -- backends ---------------------------------------------------------------------------------------------------


class ScriptedRelationshipVerifier:
    """Deterministic, test-only verifier: verdicts are looked up by the unordered pair of question texts. Pairs
    without a script entry get ``default`` (abstention by default). Never contacts anything."""

    test_only = True

    def __init__(self, script: Mapping[frozenset, RelationshipVerdict], *, default: Optional[RelationshipVerdict] = None,
                 name: str = "scripted-fixture", version: str = "1"):
        self.script = {frozenset(k): v for k, v in script.items()}
        self.default = default or RelationshipVerdict("uncertain", "uncertain", (), "no scripted verdict (abstain)")
        self.name, self.version = name, version
        self.calls: list[tuple[str, str]] = []

    def spec(self) -> dict:
        digest = hashlib.sha256(json.dumps(sorted(
            [sorted(k), v.to_dict()] for k, v in self.script.items()), sort_keys=True).encode()).hexdigest()
        return {"backend": "scripted", "model": self.name, "revision": self.version, "test_only": True,
                "task": VERIFICATION_TASK, "definition_version": LEAKAGE_RELEVANCE_DEFINITION_VERSION,
                "rubric_id": "scripted-fixture", "rubric_approved": False, "script_sha256": digest,
                "default": self.default.to_dict()}

    def verify(self, pairs: Sequence[tuple[str, str]]) -> list[RelationshipVerdict]:
        self.calls.extend(pairs)
        return [self.script.get(frozenset(p), self.default) for p in pairs]


EQUIVALENCE_DEFINITION_VERSION = "mathematical-equivalence-v1"   # D-135 equivalence notion (same mathematical task)


@dataclass(frozen=True)
class EquivalenceAcceptance:
    """Record that an equivalence-only verifier is accepted for the revised equivalence task (D-178). It must name
    the current equivalence definition, the rubric, the exact verifier fingerprint and the evidence of acceptance.
    No such record exists for any real verifier in M2/M2.1 (production verifier selection is OPEN, D-160)."""

    definition_version: str
    rubric_id: str
    verifier_fingerprint: str
    accepted_by: str
    evidence_ref: str
    status: str = "accepted"

    def applies_to(self, inner_spec: Mapping[str, Any]) -> bool:
        return (self.status == "accepted" and self.definition_version == EQUIVALENCE_DEFINITION_VERSION
                and self.verifier_fingerprint == verifier_fingerprint(inner_spec) and bool(self.rubric_id)
                and bool(self.evidence_ref))

    def to_dict(self) -> dict:
        return {"definition_version": self.definition_version, "rubric_id": self.rubric_id,
                "verifier_fingerprint": self.verifier_fingerprint, "accepted_by": self.accepted_by,
                "evidence_ref": self.evidence_ref, "status": self.status}


class EquivalenceOnlyAdapter:
    """Reads an equivalence-only judge (the historical single-dimension YES/NO judge: ``duplicate``/``distinct``/
    ``uncertain``) without over-interpreting it (D-178):

    * ``duplicate`` -> equivalent, with leakage relevance *derived* from the equivalence (``leakage_source =
      derived_from_equivalence``). It resolves the pair only when an :class:`EquivalenceAcceptance` for this exact
      verifier is supplied; otherwise the verdict is kept as historical evidence and the pair stays unresolved;
    * ``distinct`` -> not equivalent, leakage relevance **not assessed** (non-equivalence never implies irrelevance);
    * ``uncertain`` -> equivalence uncertain, leakage not assessed."""

    test_only = False

    def __init__(self, inner: Any, acceptance: Optional[EquivalenceAcceptance] = None):
        self.inner = inner
        self.acceptance = acceptance

    @property
    def accepted(self) -> bool:
        return self.acceptance is not None and self.acceptance.applies_to(self.inner.spec())

    def spec(self) -> dict:
        return {"adapter": "equivalence-only-v2", "task": "equivalence_only",
                "equivalence_definition": EQUIVALENCE_DEFINITION_VERSION,
                "definition_version": LEAKAGE_RELEVANCE_DEFINITION_VERSION, "rubric_approved": False,
                "acceptance": None if self.acceptance is None else self.acceptance.to_dict(),
                "accepted": self.accepted, "inner": self.inner.spec()}

    def verify(self, pairs: Sequence[tuple[str, str]]) -> list[RelationshipVerdict]:
        out = []
        accepted = self.accepted
        for verdict, raw in self.inner.verify(pairs):
            if verdict == "duplicate":
                out.append(RelationshipVerdict(
                    "equivalent", "leakage_relevant", ("mathematical_equivalence",),
                    "equivalence-only judge: same problem; leakage relevance derived from equivalence (Q4)"
                    + ("" if accepted else "; verifier not accepted for the revised task: historical evidence only"),
                    raw, leakage_source="derived_from_equivalence", accepted=accepted))
            elif verdict == "distinct":
                out.append(RelationshipVerdict("not_equivalent", "not_assessed", (),
                                               "equivalence-only judge: different problems; leakage relevance was "
                                               "not assessed", raw, accepted=accepted))
            else:
                out.append(RelationshipVerdict("uncertain", "not_assessed", (), "equivalence-only judge abstained",
                                               raw, accepted=accepted))
        return out


RELATIONSHIP_PROMPT_DRAFT = (
    "You compare two math problems for a research dataset. Answer two separate questions.\n\n"
    "1. EQUIVALENT: is solving Problem A the same mathematical task as solving Problem B (identical up to rephrasing, "
    "notation, variable names or formatting, with the same premises, restrictions, numbers and requested quantity)? "
    "Different numbers, premises, restrictions or requested quantities usually make them NOT equivalent; identical "
    "final answers do not make them equivalent.\n"
    "2. LEAKAGE: use exactly this definition. " + LEAKAGE_RELEVANCE_DEFINITION + "\n\n"
    "Problem A:\n{a}\n\nProblem B:\n{b}\n\n"
    "Reply with one JSON object only: {{\"equivalent\": \"yes\"|\"no\"|\"uncertain\", \"leakage_relevant\": "
    "\"yes\"|\"no\"|\"uncertain\", \"basis\": [zero or more of \"shared_problem_specific_derivation\", "
    "\"shared_distinctive_information_or_structure\"], \"explanation\": \"one sentence\"}}"
)
RELATIONSHIP_PARSER_VERSION = "relationship-json-v1"
_JSON = re.compile(r"\{.*\}", re.DOTALL)


def parse_relationship_response(text: str) -> RelationshipVerdict:
    """Strict parser: anything it cannot read is uncertain in both dimensions (never a decision)."""
    clean = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    m = _JSON.search(clean)
    try:
        obj = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        obj = None
    if not isinstance(obj, dict):
        return RelationshipVerdict("uncertain", "uncertain", (), f"{MALFORMED}: no JSON object", clean[:300])
    eq = {"yes": "equivalent", "no": "not_equivalent", "uncertain": "uncertain"}.get(str(obj.get("equivalent")).lower())
    lk = {"yes": "leakage_relevant", "no": "not_leakage_relevant", "uncertain": "uncertain"}.get(
        str(obj.get("leakage_relevant")).lower())
    if eq is None or lk is None:
        return RelationshipVerdict("uncertain", "uncertain", (), f"{MALFORMED}: unknown verdict values", clean[:300])
    basis = [b for b in (obj.get("basis") or []) if isinstance(b, str)]
    if eq == "equivalent":
        basis = ["mathematical_equivalence", *[b for b in basis if b != "mathematical_equivalence"]]
    if lk != "leakage_relevant":
        basis = []
    return sanitize(RelationshipVerdict(eq, lk, tuple(dict.fromkeys(basis)), str(obj.get("explanation", ""))[:500],
                                        clean[:300]))


class OpenAIRelationshipVerifier:
    """Two-dimensional judge over an OpenAI-compatible chat API (any serving backend). The rubric is a **draft**: it
    is not approved (D-160: production verifier and policy unset), and its spec records ``rubric_approved: false``."""

    test_only = False

    def __init__(self, base_url: str, model: str, *, revision: Optional[str] = None, max_workers: int = 16,
                 timeout: float = 300.0, max_tokens: int = 256, max_chars: int = 4000,
                 extra_body: Optional[dict] = None, api_key_env: str = "SELFCORR_VERIFIER_API_KEY"):
        from .backends import _endpoint

        import os

        self.base_url, self.model, self.revision = base_url, model, revision
        self.url = _endpoint(base_url, "/chat/completions")
        self.max_workers, self.timeout, self.max_tokens, self.max_chars = max_workers, timeout, max_tokens, max_chars
        self.extra_body = extra_body or {}
        self.api_key = os.environ.get(api_key_env)

    def spec(self) -> dict:
        return {"backend": "openai-chat", "model": self.model, "revision": self.revision,
                "revision_declared_not_verified": True, "task": VERIFICATION_TASK,
                "definition_version": LEAKAGE_RELEVANCE_DEFINITION_VERSION,
                "rubric_id": "relationship-rubric-draft-v1", "rubric_approved": False,
                "prompt_sha256": hashlib.sha256(RELATIONSHIP_PROMPT_DRAFT.encode("utf-8")).hexdigest(),
                "decoding": {"temperature": 0, "max_tokens": self.max_tokens, "max_chars": self.max_chars,
                             "overlength": "refused, never cut", "extra_body": self.extra_body},
                "parser": RELATIONSHIP_PARSER_VERSION}

    def server_info(self) -> dict:
        """What the server reports about itself (supplementary provenance)."""
        from .backends import _endpoint, _get_json

        try:
            data = _get_json(_endpoint(self.base_url, "/models"), api_key=self.api_key)
            return {"models": [{k: m.get(k) for k in ("id", "root", "owned_by", "max_model_len")}
                               for m in data.get("data", [])]}
        except Exception as exc:  # noqa: BLE001 - provenance is recorded, not required
            return {"error": f"{type(exc).__name__}: {exc}"[:300]}

    def _one(self, pair: tuple[str, str]) -> RelationshipVerdict:
        from .backends import _post_json

        a, b = pair
        if max(len(a), len(b)) > self.max_chars:
            return RelationshipVerdict("uncertain", "uncertain", (), f"input_too_long: more than {self.max_chars} characters; not asked, not cut")
        payload = {"model": self.model, "temperature": 0, "max_tokens": self.max_tokens,
                   "messages": [{"role": "user", "content": RELATIONSHIP_PROMPT_DRAFT.format(a=a, b=b)}],
                   **self.extra_body}
        resp = _post_json(self.url, payload, timeout=self.timeout, api_key=self.api_key)
        return parse_relationship_response(resp["choices"][0]["message"].get("content") or "")

    def verify(self, pairs: Sequence[tuple[str, str]]) -> list[RelationshipVerdict]:
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(self._one, pairs))


def make_relationship_verifier(kind: Optional[str], *, model: Optional[str], url: Optional[str], workers: int,
                               extra_body: Optional[str], revision: Optional[str]) -> Optional[RelationshipVerifier]:
    if kind in (None, "none"):
        return None
    if kind == "openai":
        if not (model and url):
            raise ConfigError("--verifier-model and --verifier-url are required for the openai verifier")
        return OpenAIRelationshipVerifier(url, model, revision=revision, max_workers=workers,
                                          extra_body=json.loads(extra_body) if extra_body else None)
    if kind == "openai-equivalence-only":
        from .backends import make_verifier

        return EquivalenceOnlyAdapter(make_verifier("openai", model=model, url=url, workers=workers,
                                                    extra_body=extra_body, revision=revision))
    raise ConfigError(f"unknown verifier backend {kind!r}")


# -- verification cache -----------------------------------------------------------------------------------------


def cache_key(fingerprint: str, question_a_sha256: str, question_b_sha256: str, *,
              task: str = VERIFICATION_TASK, definition_version: str = LEAKAGE_RELEVANCE_DEFINITION_VERSION) -> str:
    """Binds both question contents (unordered), the task, the definition version and the verifier identity."""
    a, b = sorted((question_a_sha256, question_b_sha256))
    return hashlib.sha256(json.dumps({"v": "relationship-cache-v1", "task": task, "definition": definition_version,
                                      "verifier": fingerprint, "a": a, "b": b}, sort_keys=True).encode()).hexdigest()


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    written: int = 0
    incompatible_entries_ignored: int = 0
    extra: dict = field(default_factory=dict)


class VerificationCache:
    """Persistent, cross-run cache of two-dimensional verdicts (SQLite, one row per compatible key).

    Entries carry their full key components; a lookup recomputes the key from the current verifier fingerprint,
    task and definition version, so incompatible entries are simply never found. ``check_entry`` re-verifies a
    stored row's components (tamper/corruption guard)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.execute("""CREATE TABLE IF NOT EXISTS verdicts (key TEXT PRIMARY KEY, fingerprint TEXT, task TEXT,
                             definition TEXT, a TEXT, b TEXT, verdict TEXT)""")
        self.stats = CacheStats()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "VerificationCache":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def get(self, fingerprint: str, a_sha: str, b_sha: str, *, task: str = VERIFICATION_TASK,
            definition_version: str = LEAKAGE_RELEVANCE_DEFINITION_VERSION) -> Optional[RelationshipVerdict]:
        key = cache_key(fingerprint, a_sha, b_sha, task=task, definition_version=definition_version)
        row = self.conn.execute("SELECT fingerprint, task, definition, a, b, verdict FROM verdicts WHERE key = ?",
                                (key,)).fetchone()
        if row is None:
            self.stats.misses += 1
            return None
        fp, t, d, a, b, verdict = row
        if (fp, t, d, tuple(sorted((a_sha, b_sha)))) != (fingerprint, task, definition_version, (a, b)):
            self.stats.incompatible_entries_ignored += 1   # corrupted or tampered row: never reused
            self.stats.misses += 1
            return None
        self.stats.hits += 1
        return RelationshipVerdict.from_dict(json.loads(verdict))

    def put(self, fingerprint: str, a_sha: str, b_sha: str, verdict: RelationshipVerdict, *,
            task: str = VERIFICATION_TASK, definition_version: str = LEAKAGE_RELEVANCE_DEFINITION_VERSION) -> None:
        a, b = sorted((a_sha, b_sha))
        key = cache_key(fingerprint, a, b, task=task, definition_version=definition_version)
        self.conn.execute("INSERT OR REPLACE INTO verdicts VALUES (?, ?, ?, ?, ?, ?, ?)",
                          (key, fingerprint, task, definition_version, a, b, json.dumps(verdict.to_dict(),
                                                                                       sort_keys=True)))
        self.stats.written += 1

    def commit(self) -> None:
        self.conn.commit()
