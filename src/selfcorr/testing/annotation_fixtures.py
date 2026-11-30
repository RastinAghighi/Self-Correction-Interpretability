"""SYNTHETIC helpers for Stage 5A annotation tests (hand-written; not model output).

* :func:`toy_vocab` builds a torch-free byte-level vocabulary (256 byte tokens, optional multi-byte "merge" tokens
  and literal added tokens) with a greedy encoder, so tests can build canonical *and* noncanonical id sequences.
* :func:`synthetic_trace` wraps text + ids into a valid ``GenerationTrace`` (test namespace, synthetic).
* :func:`judge_json` renders a scripted judge response; :func:`ev` / :func:`q` build its events and quotes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from ..annotation.alignment import ByteLevelAdapter, _gpt2_byte_decoder
from ..annotation.judges import AnnotationRunConfig, JudgeConfig
from ..contracts.trace_annotation import FinalAnswerVerification
from . import builders as b

EOS = "<｜end▁of▁sentence｜>"
RUBRIC = "rubric-dev-v1"
_ENC = {v: k for k, v in _gpt2_byte_decoder().items()}


@dataclass
class ToyVocab:
    adapter: ByteLevelAdapter
    merges: dict[bytes, int]
    added: dict[str, int]

    def encode(self, text: str, *, canonical: bool = True) -> list[int]:
        """Greedy longest match (added tokens first). ``canonical=False`` ignores merges (plain byte tokens)."""
        ids, i = [], 0
        while i < len(text):
            hit = next((t for t in sorted(self.added, key=len, reverse=True) if text.startswith(t, i)), None)
            if hit:
                ids.append(self.added[hit])
                i += len(hit)
                continue
            j = i
            while j < len(text) and not any(text.startswith(t, j) for t in self.added):
                j += 1
            data = text[i:j].encode("utf-8")
            k = 0
            while k < len(data):
                best = None
                if canonical:
                    best = max((m for m in self.merges if data.startswith(m, k)), key=len, default=None)
                if best:
                    ids.append(self.merges[best])
                    k += len(best)
                else:
                    ids.append(data[k])
                    k += 1
            i = j
        return ids


def toy_vocab(merges: Sequence[bytes] = (), added: Sequence[str] = ("<think>", "</think>", EOS)) -> ToyVocab:
    strings = {i: _ENC[i] for i in range(256)}
    merge_ids = {}
    for n, m in enumerate(merges):
        merge_ids[m] = 256 + n
        strings[256 + n] = "".join(_ENC[x] for x in m)
    added_ids = {t: 256 + len(merges) + n for n, t in enumerate(added)}
    adapter = ByteLevelAdapter("toy-byte-level", strings, {v: k for k, v in added_ids.items()})
    return ToyVocab(adapter, merge_ids, added_ids)


def synthetic_trace(text: str, ids: Sequence[int], *, termination: str = "eos", group: Optional[str] = "grp_a",
                    split: Optional[str] = "train", sample_index: int = 0, prompt_ids: Sequence[int] = (1, 5, 6, 7),
                    prompt_text: Optional[str] = None, problem_row: str = "0", max_new_tokens: int = 4096):
    sampling = {"temperature": 0.6, "top_p": 0.95, "top_k": 0, "max_new_tokens": max_new_tokens}
    over: dict[str, Any] = dict(generated_text=text, generated_token_ids=list(ids), generation_length=len(ids),
                                sampling=sampling, termination=termination, truncated=termination in
                                ("max_new_tokens", "context_limit"), duplicate_group_id=group, dataset_split=split,
                                sample_index=sample_index, prompt_token_ids=list(prompt_ids), prompt_text=prompt_text,
                                problem_id=b.problem_dict(original_row_id=problem_row)["problem_id"])
    if termination == "error":
        over["error"] = "synthetic error"
    return b.make_trace(**over)


def q(segment: int, quote: str, occurrence: Optional[int] = None) -> dict:
    return {"segment": segment, "quote": quote, "occurrence": occurrence}


def ev(eid: str, kind: str, *evidence: dict, commitment: Optional[str] = None, **extra: Any) -> dict:
    if commitment is None and kind in ("original_error", "propagated_error", "uncertain_validity"):
        commitment = "committed"
    return {"id": eid, "kind": kind, "commitment": commitment, "evidence": list(evidence), **extra}


def rel(source: str, target: str, kind: str) -> dict:
    return {"source": source, "target": target, "kind": kind}


def judge_json(events: Sequence[dict] = (), relations: Sequence[dict] = (), *, abstain: Optional[str] = None,
               rubric: str = RUBRIC) -> str:
    return json.dumps({"rubric_version": rubric, "abstain": {"reason": abstain} if abstain else None,
                       "events": list(events), "relations": list(relations)}, ensure_ascii=False)


def run_config(**over: Any) -> AnnotationRunConfig:
    judge = {"backend_kind": "scripted", "context_window_tokens": 200_000, "max_output_tokens": 4096,
             "token_counting": "utf8_bytes_upper_bound", **over.pop("judge", {})}
    data = {"rubric_version": RUBRIC, "prompt_template_id": "selfcorr-annotation-dev-v1",
            "reference_condition": "reference_free", "strategy": "full_trace", "max_attempts": 3,
            "judge": JudgeConfig(**judge), **over}
    return AnnotationRunConfig(**data)


MOCK_CORRECT = FinalAnswerVerification(status="correct", method="mock")
MOCK_INCORRECT = FinalAnswerVerification(status="incorrect", method="mock")


def provenance_record():
    from ..contracts.common import RecordProvenance

    return RecordProvenance.model_validate(b.provenance())


def annotate_text(text: str, events: Sequence[dict] = (), relations: Sequence[dict] = (), *, vocab: Optional[ToyVocab] = None,
                  ids: Optional[Sequence[int]] = None, final=None, config: Optional[AnnotationRunConfig] = None,
                  response: Optional[Any] = None, raw_root=None, reference=None, **trace_kw):
    """Scripted end-to-end annotation of ``text``; returns (AnnotateResult, trace)."""
    import tempfile
    from pathlib import Path

    from ..annotation.judges import ScriptedJudgeBackend
    from ..annotation.pipeline import AnnotationContext, RawResponseStore, annotate_trace

    vocab = vocab or toy_vocab()
    trace = synthetic_trace(text, vocab.encode(text) if ids is None else ids, **trace_kw)
    backend = ScriptedJudgeBackend({trace.trace_id: response if response is not None else judge_json(events, relations)})
    res = annotate_trace(trace, AnnotationContext("What is 3 + 4?", final or MOCK_CORRECT, reference),
                         config=config or run_config(), backend=backend,
                         raw_store=RawResponseStore(Path(raw_root or tempfile.mkdtemp())),
                         provenance=provenance_record(), adapter=vocab.adapter)
    return res, trace
