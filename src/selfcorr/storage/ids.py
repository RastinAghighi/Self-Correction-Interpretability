"""Stable, content-derived artifact identifiers.

An identifier is ``<prefix>_<first 24 hex chars of SHA-256>`` over the canonical JSON of
``{"kind": kind, "payload": payload}``. Canonical JSON = sorted keys, no whitespace, UTF-8, no NaN/Infinity, string
keys only. The same logical payload therefore always yields the same id on every platform and Python version,
and payload key order never matters.

Run identifiers are the exception: a run is an execution event, so its id combines a UTC timestamp, the
configuration digest and random bits (:func:`new_run_id`).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from ..errors import SchemaError

ID_HEX_LENGTH = 24
ID_PREFIXES: dict[str, str] = {
    "problem": "prob",
    "trace": "trace",
    "annotation": "ann",
    "event": "evt",
    "activation": "act",
    "probe": "probe",
    "direction": "dir",
    "evaluation": "eval",
    "split_manifest": "split",
    "extraction_config": "xcfg",
    "label_set": "plset",
    "external_annotation": "xann",
    "screening": "scr",
    "sample_set": "smp",
    "assignment_plan": "aplan",
    "assignment": "asg",
    "human_task": "htask",
    "submission": "hsub",
    "adjudication": "adj",
    # M1 shared-pool, collection, capture and governance contracts (docs/RESEARCH_DECISIONS.md D-132 onward)
    "canonical_question": "cq",
    "question_relationship": "qrel",
    "leakage_group": "lgrp",
    "dedup_release": "drel",
    "role_manifest": "rolemf",
    "collection_assignment": "coll",
    "generation_attempt": "att",
    "reasoning_trace": "rtrace",
    "capture_manifest": "cap",
    "activation_index": "aidx",
    "activation_block": "ablk",
    "activation_coordinate": "acoord",
    "eligibility_assessment": "elig",
    "retention_record": "ret",
    "intervention_context": "ictx",
    "compute_measurement": "cmeas",
    "gate_evidence": "gev",
    "execution_authorization": "xauth",
    # M8 owner-signed plans and evidence decisions
    "execution_plan": "xplan",
    "evidence_decision": "xrec",
    # M1.1 corrective additions
    "derived_population": "dpop",
    "historical_claim": "hclaim",
    # M5 transactional activation storage
    "activation_storage_record": "astor",
    "activation_block_commit": "abcmt",
    "activation_group_commit": "agrpc",
    "activation_logical_content": "alog",
    # M6 annotation, population, collection-control and retention records
    "annotation_version": "annver",
    "annotation_request": "annreq",
    "annotation_selection": "annsel",
    "anchor_set": "anchset",
    "task_eligibility": "telig",
    "research_population": "rpop",
    "sae_reservoir": "saeres",
    "collection_round": "cround",
    "unresolved_review": "urev",
    "annotation_attempt": "annatt",
    "retention_obligation": "robl",
    "retention_plan": "rplan",
    "copy_verification": "cverif",
    "activation_subset": "asub",
    "missingness_report": "mrep",
    "human_workflow_plan": "hwplan",
    # TV-I2.1 durable technical incidents
    "technical_incident": "tinc",
    # M6.2 corrective additions
    "complete_trace_core": "ctcore",
    "controller_identity": "cctlid",
    # M7 downstream compatibility (D-287..D-298)
    "scientific_observation": "obsv",
    "observation_set": "dobs",
    "activation_representation": "drep",
    "comparison_view": "dcmp",
    "dataset_view": "dview",
    "normalization_artifact": "dnorm",
    "contrastive_population": "dcpop",
    "contrastive_direction": "dcdir",
    "balance_diagnostics": "dbal",
    "linear_score": "dscore",
    "intervention_displacement": "ddisp",
    "coverage_report": "dcov",
    "evaluation_spec": "devspec",
    "sae_dataset_view": "dsae",
}
_ID_RE = re.compile(r"^(?P<prefix>[a-z]+)_(?P<digest>[0-9a-f]{%d})$" % ID_HEX_LENGTH)
RUN_ID_RE = re.compile(r"^run_[0-9]{8}T[0-9]{6}Z_[0-9a-f]{8}_[0-9a-f]{6}$")


def _check_jsonable(obj: Any, path: str = "$") -> None:
    if obj is None or isinstance(obj, (bool, int, str)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise SchemaError(f"{path}: non-finite float {obj!r} cannot be canonicalized")
        return
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if not isinstance(key, str):
                raise SchemaError(f"{path}: mapping keys must be strings, got {type(key).__name__} {key!r}")
            _check_jsonable(value, f"{path}.{key}")
        return
    if isinstance(obj, (list, tuple)):
        for index, value in enumerate(obj):
            _check_jsonable(value, f"{path}[{index}]")
        return
    raise SchemaError(f"{path}: {type(obj).__name__} is not JSON-serializable for hashing")


def canonical_json(obj: Any) -> str:
    _check_jsonable(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def content_digest(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def artifact_id(kind: str, payload: Mapping[str, Any]) -> str:
    try:
        prefix = ID_PREFIXES[kind]
    except KeyError:
        raise SchemaError(f"unknown artifact kind {kind!r}; known: {sorted(ID_PREFIXES)}") from None
    digest = content_digest({"kind": kind, "payload": dict(payload)})
    return f"{prefix}_{digest[:ID_HEX_LENGTH]}"


def parse_artifact_id(value: str) -> tuple[str, str]:
    """Return (kind, digest) or raise SchemaError."""
    match = _ID_RE.match(value)
    if not match:
        raise SchemaError(f"malformed artifact id {value!r}")
    prefix = match.group("prefix")
    for kind, known in ID_PREFIXES.items():
        if known == prefix:
            return kind, match.group("digest")
    raise SchemaError(f"artifact id {value!r} has unknown prefix {prefix!r}")


def id_pattern(kind: str) -> str:
    return r"^%s_[0-9a-f]{%d}$" % (ID_PREFIXES[kind], ID_HEX_LENGTH)


# -- typed constructors (the payload fields are part of the contract; changing them changes every id) ---------


def problem_id(dataset_id: str, source_revision: str, source_config: Optional[str], source_split: Optional[str],
               original_row_id: str) -> str:
    return artifact_id(
        "problem",
        {
            "dataset_id": dataset_id,
            "source_revision": source_revision,
            "source_config": source_config,
            "source_split": source_split,
            "original_row_id": str(original_row_id),
        },
    )


def trace_id(problem: str, model_revision: Optional[str], prompt_template_id: str, sampling: Mapping[str, Any], seed: int,
             sample_index: int) -> str:
    return artifact_id(
        "trace",
        {
            "problem_id": problem,
            "model_revision": model_revision,
            "prompt_template_id": prompt_template_id,
            "sampling": dict(sampling),
            "seed": int(seed),
            "sample_index": int(sample_index),
        },
    )


def new_run_id(config_digest: str, now: Optional[datetime] = None) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", config_digest):
        raise SchemaError("config_digest must be a SHA-256 hex digest")
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise SchemaError("run timestamps must be timezone-aware")
    stamp = now.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"run_{stamp}_{config_digest[:8]}_{secrets.token_hex(3)}"
