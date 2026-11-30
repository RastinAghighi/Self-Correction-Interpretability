"""Prompt templates, rendering through the tokenizer's own chat template, and template integrity checks.

Prompts are tokenized once, with ``apply_chat_template(..., add_generation_prompt=True, tokenize=True)``, and those
ids are what every backend receives and what the trace stores. Text is never re-tokenized to recover ids.

Checks reimplemented from RastinAghighi/Self-Correction-Steering @ 4e7238c ``envcheck.check_think_tokens``
(design reference only; D-030): the generation prompt ends exactly with the expected suffix both as text and at the
token level, the suffix occurs once, ``<think>``/``</think>`` are single tokens that survive
``skip_special_tokens=True``, and BOS appears exactly once (no duplicated special tokens).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import Field

from ..config.loader import find_config_dir, parse_config
from ..config.schema import Identifier, StrictModel
from ..errors import ConfigError


class PromptTemplate(StrictModel):
    status: Literal["provisional", "locked", "test"]
    system: Optional[str] = None
    user_template: str = Field(min_length=1)

    def messages(self, question: str) -> list[dict]:
        if "{question}" not in self.user_template:  # pragma: no cover - validated at load
            raise ConfigError("user_template needs a {question} placeholder")
        msgs = [{"role": "system", "content": self.system}] if self.system else []
        return msgs + [{"role": "user", "content": self.user_template.replace("{question}", question)}]


class GenerationDefaults(StrictModel):
    base_seed: int = Field(0, ge=0)
    samples_per_question: int = Field(1, ge=1)
    hf_batch_size: int = Field(1, ge=1)
    vllm_batch_size: int = Field(256, ge=1)
    shard_size: int = Field(256, ge=1)
    max_attempts: int = Field(3, ge=1)


class GenerationRunConfig(StrictModel):
    schema_version: Literal[1]
    prompt_templates: dict[Identifier, PromptTemplate]
    model_templates: dict[Identifier, Identifier]
    defaults: GenerationDefaults = GenerationDefaults()


def load_generation_config(path: Optional[Path] = None) -> tuple[GenerationRunConfig, str]:
    from ..data.store import sha256_file

    path = Path(path) if path else find_config_dir() / "generation" / "default.yaml"
    cfg = parse_config(path, GenerationRunConfig)
    for tid, t in cfg.prompt_templates.items():
        if "{question}" not in t.user_template:
            raise ConfigError(f"prompt template {tid}: user_template needs a {{question}} placeholder")
    for model, tid in cfg.model_templates.items():
        if tid not in cfg.prompt_templates:
            raise ConfigError(f"model_templates.{model}: unknown template {tid}")
    return cfg, sha256_file(path)


def template_sha256(template_id: str, template: PromptTemplate, chat_template: Optional[str]) -> str:
    """Identity of everything that shapes the prompt: our template and the tokenizer's chat template."""
    blob = json.dumps({"id": template_id, "template": template.model_dump(), "chat_template": chat_template},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RenderedPrompt:
    token_ids: tuple[int, ...]
    text: str


def render_prompt(tokenizer: Any, template: PromptTemplate, question: str) -> RenderedPrompt:
    out = tokenizer.apply_chat_template(template.messages(question), add_generation_prompt=True, tokenize=True,
                                        return_dict=True)
    ids = out["input_ids"]
    ids = list(ids[0] if ids and isinstance(ids[0], (list, tuple)) else ids)
    if not ids or any(not isinstance(t, int) or isinstance(t, bool) or t < 0 for t in ids):
        raise ConfigError("chat template produced invalid token ids")
    text = tokenizer.apply_chat_template(template.messages(question), add_generation_prompt=True, tokenize=False)
    return RenderedPrompt(tuple(ids), text)


def check_template(tokenizer: Any, template: PromptTemplate, expected_suffix: str) -> dict:
    """Template integrity report; ``ok`` is false if any check fails."""
    report: dict[str, Any] = {}
    for t in ("<think>", "</think>"):
        ids = tokenizer.encode(t, add_special_tokens=False)
        report[t] = {"ids": ids, "single_token": len(ids) == 1,
                     "survives_skip_special": t in tokenizer.decode(ids, skip_special_tokens=True)}
    rendered = render_prompt(tokenizer, template, "What is 1 + 1?")
    decoded = tokenizer.decode(list(rendered.token_ids), skip_special_tokens=False)
    suffix_ids = tokenizer.encode(expected_suffix, add_special_tokens=False)
    bos = tokenizer.bos_token_id
    report.update(
        expected_suffix=expected_suffix,
        prompt_tail_ids=list(rendered.token_ids[-8:]),
        suffix_text_ok=decoded.endswith(expected_suffix) and decoded.count(expected_suffix) == 1,
        suffix_tokens_ok=bool(suffix_ids) and list(rendered.token_ids[-len(suffix_ids):]) == suffix_ids,
        rendered_text_matches_ids=decoded == rendered.text,
        bos_count=list(rendered.token_ids).count(bos) if bos is not None else None,
        starts_with_bos=bos is not None and rendered.token_ids[0] == bos,
        no_reconsideration_text=not any(w in template.user_template.lower() for w in ("wait", "double-check",
                                                                                       "reconsider", "re-check")),
    )
    report["ok"] = bool(
        all(report[t]["single_token"] and report[t]["survives_skip_special"] for t in ("<think>", "</think>"))
        and report["suffix_text_ok"] and report["suffix_tokens_ok"] and report["bos_count"] == 1
        and report["starts_with_bos"] and report["no_reconsideration_text"]
    )
    return report
