"""Builders for valid synthetic M1 target-architecture records (test namespace only).

Every builder derives identifiers the same way the contracts do, so tests can construct one invalid variant at a
time. Nothing here runs an algorithm: relationships, groups and capture coverage are written out explicitly.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Sequence

from ..contracts.capture import (ActivationBlock, ActivationIndex, CaptureManifest, ExecutionExclusion, LayerCoverage,
                                 PositionPolicy, ShardRef, StoredEncoding, capture_manifest_id, capture_plan_digest,
                                 select_positions)
from ..contracts.collection import (CollectionAssignment, GenerationAttempt, collection_assignment_id,
                                    generation_attempt_id)
from ..contracts.pool import (CanonicalQuestion, DedupReleaseManifest, LeakageGroup, PopulationDigest,
                              QuestionRelationship, SourceInventoryEntry, VerificationEvidence,
                              canonical_question_id, dedup_release_id, leakage_group_id, population_digest,
                              relationship_id)
from ..contracts.positions import PositionSet
from ..contracts.reasoning_trace import ReasoningTrace, reasoning_trace_id
from ..contracts.retention import RetentionRecord, retention_record_id
from ..contracts.roles import (AllocationPolicyRef, LifecycleEvidenceRef, RoleAssignment,
                               RoleAssignmentManifest, frozen_assignment_digest, role_manifest_id)
from ..storage.ids import artifact_id, problem_id
from .builders import SYNTHETIC_REVISION, provenance, scientific_provenance  # noqa: F401

T0 = datetime(2026, 12, 5, 9, 0, tzinfo=timezone.utc)
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 0, "max_new_tokens": 64}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_id(dataset: str, row: str) -> str:
    return problem_id(dataset, SYNTHETIC_REVISION, "default", "train", row)


def membership(dataset: str, row: str, question: str, *, answer: Optional[str] = None, protected: bool = False,
               **over: Any) -> dict:
    data = {"source_record_id": source_id(dataset, row), "dataset_id": dataset, "dataset_revision": SYNTHETIC_REVISION,
            "source_config": "default", "source_split": "train", "original_row_id": row,
            "question_sha256": sha(question), "question_text": question, "reference_answer": answer,
            "protected": protected}
    data.update(over)
    return data


VERIFIER = {"method": "equivalence_judge", "verifier_id": "test-judge", "verifier_revision": "a" * 40,
            "config_sha256": "c" * 64}


def relationship(kind: str, a: str, b: str, *, status: str = "verified", equivalence: str = "equivalent",
                 leakage: str = "leakage_relevant", basis: Optional[Sequence[str]] = None,
                 verification: Optional[dict] = VERIFIER, candidates: Sequence[dict] = (), **over: Any) -> dict:
    first, second = sorted((a, b))
    if basis is None:
        basis = ["mathematical_equivalence"] if equivalence == "equivalent" else (
            ["shared_problem_specific_derivation"] if leakage == "leakage_relevant" else [])
    ver = VerificationEvidence(**verification) if verification else None
    from ..contracts.pool import RetrievalEvidence

    rid = relationship_id(kind, first, second, ver, status=status, equivalence=equivalence,
                          leakage_relevance=leakage, leakage_basis=list(basis),
                          candidate_evidence=[RetrievalEvidence(**c) for c in candidates])
    data = {"relationship_id": rid, "subject_kind": kind,
            "subject_a": first, "subject_b": second, "status": status, "equivalence": equivalence,
            "leakage_relevance": leakage, "leakage_basis": list(basis), "candidate_evidence": list(candidates),
            "verification": verification, "provenance": provenance()}
    data.update(over)
    return data


def make_relationship(*args: Any, **kw: Any) -> QuestionRelationship:
    return QuestionRelationship.model_validate(relationship(*args, **kw))


RELEASE_ID = "drel_" + "0" * 24   # placeholder for records built before their release; see build_release()


def canonical(members: Sequence[dict], *, group: str, release: str = RELEASE_ID, equivalence_ids: Sequence[str] = (),
              references: Optional[dict] = None, status: str = "eligible", **over: Any) -> dict:
    ids = [m["source_record_id"] for m in members]
    protected = any(m["protected"] for m in members)
    data = {"canonical_question_id": canonical_question_id(ids), "dedup_release_id": release,
            "members": list(members),
            "wording": {"source_record_id": members[0]["source_record_id"],
                        "question_sha256": members[0]["question_sha256"], "selection_rule_id": "test-first-member"},
            "equivalence_relationship_ids": list(equivalence_ids), "leakage_group_id": group,
            "protected_overlap": protected,
            "references": references or {"claims": [], "agreement": "no_reference"},
            "pool_status": "excluded" if protected else status,
            "status_reasons": ["protected overlap"] if protected else ([] if status == "eligible" else ["test"]),
            "provenance": provenance()}
    data.update(over)
    return data


def group(members: Sequence[str], *, release: str = RELEASE_ID, justification: Sequence[str] = (),
          protected_sources: Sequence[str] = (), **over: Any) -> dict:
    ms = sorted(members)
    data = {"leakage_group_id": leakage_group_id(ms), "dedup_release_id": release, "members": ms,
            "justification_relationship_ids": list(justification), "protected": bool(protected_sources),
            "protected_sources": list(protected_sources), "grouping_method_id": "test-explicit",
            "provenance": provenance()}
    data.update(over)
    return data


def release(questions: Sequence[str], groups: Sequence[str], relationships: Sequence[str], **over: Any) -> dict:
    inventory = [SourceInventoryEntry(dataset_id="deepmath_103k", dataset_revision=SYNTHETIC_REVISION,
                                      dataset_role="discovery", protected=False, included=True, records=3,
                                      prepared_manifest_sha256="d" * 64),
                 SourceInventoryEntry(dataset_id="numinamath_1_5", dataset_revision=SYNTHETIC_REVISION,
                                      dataset_role="discovery", protected=False, included=True, records=1,
                                      prepared_manifest_sha256="c" * 64),
                 SourceInventoryEntry(dataset_id="math500", dataset_revision=SYNTHETIC_REVISION,
                                      dataset_role="steering_eval", protected=True, included=True, records=1,
                                      prepared_manifest_sha256="e" * 64)]
    q = PopulationDigest(count=len(set(questions)), ids_sha256=population_digest(questions))
    g = PopulationDigest(count=len(set(groups)), ids_sha256=population_digest(groups))
    r = PopulationDigest(count=len(set(relationships)), ids_sha256=population_digest(relationships))
    data = {"release_kind": "infrastructure_test", "completeness": "complete", "validation_state": "validated",
            "engine_id": "test-engine", "dedup_config_sha256": "f" * 64,
            "source_inventory": [i.model_dump(mode="json") for i in inventory], "canonical_questions": q.model_dump(),
            "leakage_groups": g.model_dump(), "relationships": r.model_dump(),
            "protected_screening": {"status": "complete", "protected_datasets": ["math500"],
                                    "overlapping_canonical_questions": None},
            "unresolved_records": {"count": 0, "ids_sha256": population_digest([])}, "provenance": provenance()}
    data.update(over)
    data["release_id"] = over.get("release_id") or dedup_release_id(
        data["engine_id"], data["dedup_config_sha256"],
        [SourceInventoryEntry(**i) for i in data["source_inventory"]],
        PopulationDigest(**data["canonical_questions"]), PopulationDigest(**data["leakage_groups"]),
        PopulationDigest(**data["relationships"]))
    return data


def role_manifest(release_id: str, assignments: Sequence[dict], *, version: int = 1,
                  previous: Optional[str] = None, **over: Any) -> dict:
    policy = {"policy_id": "test-allocation", "policy_version": "1", "method": "test_fixture"}
    objs = [RoleAssignment(**a) for a in assignments]
    data = {"dedup_release_id": release_id, "version": version, "previous_manifest_id": previous, "policy": policy,
            "assignments": list(assignments), "frozen_assignments_sha256": frozen_assignment_digest(objs),
            "validation_state": "draft", "provenance": provenance()}
    data.update(over)
    data["manifest_id"] = over.get("manifest_id") or role_manifest_id(
        release_id, data["version"], AllocationPolicyRef(**data["policy"]), objs,
        previous_manifest_id=data["previous_manifest_id"],
        lifecycle_evidence=[LifecycleEvidenceRef(**e) for e in data.get("lifecycle_evidence", [])],
        validation_state=data["validation_state"])
    return data


def assignment(group_id: str, questions: Sequence[str], roles: Sequence[str], *, protected: bool = False,
               version: int = 1, lifecycle: Sequence[str] = ()) -> dict:
    return {"leakage_group_id": group_id, "canonical_question_ids": list(questions), "roles": list(roles),
            "lifecycle_roles": list(lifecycle), "protected": protected, "selection_basis": "outcome_blind",
            "assigned_in_version": version}


# -- collection, attempts and traces ------------------------------------------------------------------------------

GEN_POLICY = {"policy_id": "natural-generation", "policy_version": "draft", "model_id": "tiny_llama_4l",
              "model_revision": None, "tokenizer_revision": None, "prompt_template_id": "tiny_test_v1",
              "sampling": SAMPLING, "backend": "hf_transformers"}


def collection(question: str, group_id: str, role: str, manifest_id: str, release_id: str, *,
               round_kind: str = "initial", round_index: int = 0, protocol: str = "natural-collection-v1",
               position: int = 0, **over: Any) -> dict:
    round_id = f"round-{round_index}"
    from ..contracts.collection import GenerationPolicyRef

    policy = over.get("generation_policy", dict(GEN_POLICY))
    try:
        cid = collection_assignment_id(protocol, question, manifest_id, round_id, research_role=role,
                                       generation_policy=GenerationPolicyRef(**policy))
    except ValueError:                     # an invalid policy is left for the contract itself to reject
        cid = "coll_" + "0" * 24
    data = {"assignment_id": cid,
            "protocol_id": protocol, "canonical_question_id": question, "leakage_group_id": group_id,
            "research_role": role, "dedup_release_id": release_id, "role_manifest_id": manifest_id,
            "round": {"round_id": round_id, "kind": round_kind, "index": round_index},
            "ordering": {"policy_id": "test-order", "policy_version": "1", "seed": 7, "position": position},
            "generation_policy": dict(GEN_POLICY), "provenance": provenance()}
    data.update(over)
    return data


def attempt(assignment_id: str, question: str, number: int = 1, *, status: str = "completed",
            failure: Optional[str] = None, retry_reason: Optional[str] = None, accepted: bool = False,
            plan: Optional[tuple[str, str]] = None, captures: Sequence[str] = (), emitted: int = 20,
            processed: int = 19, **over: Any) -> dict:
    att_id = generation_attempt_id(assignment_id, number)
    data = {"attempt_id": att_id, "assignment_id": assignment_id, "canonical_question_id": question,
            "attempt_number": number, "model_revision": None, "tokenizer_revision": None,
            "execution": {"backend": "hf_transformers", "seed": 11, "rng_scope": "request"},
            "status": status, "provenance": provenance()}
    if number > 1:
        data["retry"] = {"previous_attempt_id": generation_attempt_id(assignment_id, number - 1),
                         "reason": {"reason_code": retry_reason or "out_of_memory"}, "retry_policy_id": "retry-v1"}
    if status == "failed_technical":
        data["failure"] = {"reason_code": failure or "out_of_memory"}
    if status == "completed":
        data.update(trace_id=reasoning_trace_id(att_id), termination="eos", emitted_generated_tokens=emitted,
                    processed_generated_tokens=processed)
    if plan is not None:
        data.update(capture_policy_id=plan[0], capture_plan_sha256=plan[1])
    data["capture_manifest_ids"] = list(captures)
    if accepted:
        data["acceptance"] = {"status": "accepted", "policy_id": "acceptance-v1"}
    data.update(over)
    return data


def binding(question: str, group_id: str, assignment_id: str, attempt_id: str, role: str, manifest_id: str,
            release_id: str) -> dict:
    return {"canonical_question_id": question, "leakage_group_id": group_id, "collection_assignment_id": assignment_id,
            "attempt_id": attempt_id, "research_role": role, "role_manifest_id": manifest_id,
            "dedup_release_id": release_id}


def reasoning_trace(bind: dict, *, emitted: int = 20, processed: int = 19, captures: Sequence[str] = (),
                    **over: Any) -> dict:
    gen = list(range(10, 10 + emitted))
    data = {"trace_id": reasoning_trace_id(bind["attempt_id"]), "trace_origin": "revised_pipeline",
            "binding": bind, "problem_id": source_id("deepmath_103k", "0"), "generation_kind": "natural",
            "model_id": "tiny_llama_4l", "model_revision": None, "tokenizer_revision": None,
            "prompt_template_id": "tiny_test_v1", "prompt_token_ids": [1, 5, 6, 7], "generated_token_ids": gen,
            "generated_text": "x" * emitted, "sampling": SAMPLING, "seed": 11, "backend": "hf_transformers",
            "precision": "fp32", "generation_length": emitted, "termination": "eos", "eos_emitted": True,
            "truncated": False, "processed_generated_tokens": processed,
            "terminal_token": "emitted_not_processed" if processed == emitted - 1 else "processed_in_active_trajectory",
            "views": [{"view_id": "standard", "kind": "standard_boundary", "generated_token_end": emitted,
                       "processed_generated_tokens": processed}],
            "activation_capture": "captured" if captures else "not_captured",
            "capture_manifest_ids": list(captures), "provenance": provenance()}
    data.update(over)
    return data


# -- capture ------------------------------------------------------------------------------------------------------


def policy(kind: str = "every_processed_token", *, purpose: str = "physical_capture", **over: Any) -> PositionPolicy:
    data = {"policy_id": f"{purpose}-{kind}", "policy_version": "1", "purpose": purpose, "kind": kind,
            "status": "test"}
    if kind == "fixed_interval":
        data.update(interval_tokens=20, interval_offset=19)
    if kind == "causal_step_boundary":
        data["boundary_detector_id"] = "test-prefix-detector"
    data.update(over)
    return PositionPolicy(**data)


def manifest(*, trace_id: str, attempt_id: Optional[str], pol: Optional[PositionPolicy] = None, prompt: int = 4,
             emitted: int = 100, processed: int = 99, num_layers: int = 4, hidden: int = 64,
             expected: Optional[PositionSet] = None, captured: Optional[dict[int, PositionSet]] = None,
             failures: Optional[dict[int, list[tuple]]] = None,     # (positions, reason[, failure index])
             exclusions: Optional[list[dict]] = None, origin: str = "original_generation",
             point: str = "natural", **over: Any) -> dict:
    pol = pol or policy()
    layers = pol.layers if pol.layers is not None else list(range(num_layers))
    plan = capture_plan_digest(pol, layers, num_layers, hidden)
    if expected is None:
        expected = select_positions(pol, prompt, processed)
    captured = captured if captured is not None else {L: expected for L in layers}
    failures = failures or {}
    if exclusions is None:
        exclusions = ([{"reason": "emitted_not_processed",
                        "logical_positions": PositionSet.span(prompt + processed, prompt + emitted).model_dump()}]
                      if emitted > processed else [])
    cov = [LayerCoverage(layer=L, captured=captured[L],
                         failures=[{"positions": f[0], "reason": f[1],
                                    "observation_failure": f[2] if len(f) > 2 else None}
                                   for f in failures.get(L, [])]) for L in layers]
    context = over.get("intervention_context_id")
    index = over.get("capture_application_index")
    data = {"capture_manifest_id": capture_manifest_id(trace_id, attempt_id, origin, point, context, index, plan),
            "trace_id": trace_id, "attempt_id": attempt_id, "model_id": "tiny_llama_4l", "model_revision": None,
            "num_layers": num_layers, "hidden_size": hidden, "activation_origin": origin, "capture_point": point,
            "policy": pol.model_dump(mode="json"), "capture_plan_sha256": plan, "expected_layers": layers,
            "prompt_token_count": prompt, "emitted_generated_tokens": emitted, "processed_generated_tokens": processed,
            "expected_positions": expected.model_dump(),
            "selection_record_ref": None if pol.deterministic else "test-selection-record",
            "selection_record_status": None if pol.deterministic else "unverified",
            "layers": [c.model_dump(mode="json") for c in cov], "exclusions": exclusions,
            "captured_dtype": "bfloat16", "dtype_source": "observed_tensor", "capture_status": "complete",
            "provenance": provenance()}
    data.update(over)
    if "capture_status" not in over:
        total = len(layers) * expected.count
        got = sum(c.captured.count for c in cov)
        data["capture_status"] = ("not_applicable" if total == 0 else "complete" if got == total
                                  else "failed" if got == 0 else "incomplete")
    return data


def index(m: CaptureManifest, *, integrity: str = "verified", publication: str = "committed",
          encoding: Optional[dict] = None, blocks: Optional[list[dict]] = None, **over: Any) -> dict:
    enc = encoding or {"logical_dtype": m.captured_dtype, "container_dtype": m.captured_dtype, "conversion": "none"}
    if blocks is None:
        blocks = [ActivationBlock(block_id=f"b{c.layer}", layer=c.layer, positions=c.captured,
                                  shape=[c.captured.count, m.hidden_size], shard_id="s0", sha256="1" * 64,
                                  integrity="verified" if integrity == "verified" else "not_verified"
                                  ).model_dump(mode="json")
                  for c in m.layers if not c.captured.is_empty]
    data = {"capture_manifest_id": m.capture_manifest_id, "trace_id": m.trace_id, "attempt_id": m.attempt_id,
            "activation_origin": m.activation_origin, "hidden_size": m.hidden_size, "encoding": enc,
            "shards": [ShardRef(shard_id="s0", provider_ref="local:test/s0", format_tag="test",
                                sha256="2" * 64).model_dump()],
            "blocks": blocks, "integrity": integrity, "publication": publication, "provenance": provenance()}
    data.update(over)
    from ..contracts.capture import activation_index_id

    data["index_id"] = over.get("index_id") or activation_index_id(
        m.capture_manifest_id, StoredEncoding(**data["encoding"]), [ShardRef(**x) for x in data["shards"]],
        [ActivationBlock(**x) for x in data["blocks"]])
    return data


def retention(artifact: str, *, version: int = 1, previous: Optional[str] = None, requirements: Sequence[dict] = (),
              decisions: Sequence[dict] = (), deletion: Optional[dict] = None, backup_required: bool = True,
              artifact_sha256: str = "9" * 64, origin: Optional[str] = "original_generation", **over: Any) -> dict:
    data = {"retention_record_id": retention_record_id(artifact, version), "artifact_kind": "activation_index",
            "artifact_id": artifact, "artifact_sha256": artifact_sha256, "activation_origin": origin,
            "record_version": version, "previous_record_id": previous,
            "backup_required_for_release": backup_required, "requirements": list(requirements),
            "decisions": list(decisions), "deletion": deletion, "provenance": provenance()}
    data.update(over)
    return data


def requirement(rid: str, purpose: str, *, status: str = "active", closed_after: Optional[int] = None) -> dict:
    data = {"requirement_id": rid, "purpose": purpose, "status": status, "opened_at": T0.isoformat(),
            "policy_version": "retention-v1"}
    if status != "active":
        data.update(closed_at=(T0 + timedelta(days=closed_after or 1)).isoformat(),
                    closure_evidence=f"run-{rid}-complete")
    return data



# -- readiness (M1.1) -------------------------------------------------------------------------------------------------

READINESS_IMPL = "a" * 40
READINESS_BOUND = {"config_sha256": "c" * 64, "model_id": "deepseek_r1_distill_llama_8b",
                   "model_revision": "6a6f4aa4197940add57724a7707d069478df56b1",
                   "tokenizer_revision": "6a6f4aa4197940add57724a7707d069478df56b1", "release_id": "drel_" + "5" * 24}
# M8.1: component identities stated by default by both the evidence and the context of the fixtures
READINESS_COMPONENTS = {k: f"fixture-{k}" for k in (
    "prompt_template", "capture_implementation", "precision", "backend", "storage_backend", "judge_config",
    "annotation_policy", "label_derivation", "population", "training_membership", "numerical_policy", "reference_policy",
    "measurement_procedure", "execution_environment", "qualified_scope")}


def readiness_report(ev_or_data) -> str:
    """The synthetic supporting report of a fixture evidence record (its own subject line and nothing else)."""
    from ..contracts.evidence_support import subject_line

    d = ev_or_data if isinstance(ev_or_data, dict) else ev_or_data.model_dump(mode="json")
    line = subject_line(dependencies=(d.get("details") or {}).get("dependencies"), **{k: d.get(k) for k in (
        "operation", "requirement_id", "infrastructure_track", "status", "implementation_version", "bound",
        "thresholds_applied", "measurements")})
    return f"Synthetic fixture report (no real run).\n\n{line}\n"


def write_reports(root, evidence):
    """Write the supporting report of every passing fixture record below ``root`` and return ``root``."""
    from pathlib import Path

    for e in evidence:
        if e.status == "passed" and "report_sha256" in e.details:
            p = Path(root) / e.report_ref
            if not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(readiness_report(e).encode("utf-8"))
    return Path(root)


def with_intact_reports(fn):
    """``fn`` (an evaluation taking the evidence sequence as its first or second argument) called with an artifact
    location that holds an intact report for every supplied record, unless the call names a location itself. Lets
    tests about OTHER rules supply evidence whose support is in order (M8.1, D-348)."""
    import functools

    @functools.wraps(fn)
    def call(*args, **kw):
        if "artifact_root" in kw:
            return fn(*args, **kw)
        ev = kw.get("evidence") or next((a for a in args if isinstance(a, (list, tuple))), ())
        return fn(*args, artifact_root=write_reports(_report_directory(), [e for e in ev if hasattr(
            e, "report_ref")]), **kw)
    return call


def _report_directory():
    """One temporary directory per process; report names contain their digest, so records never share a file."""
    import tempfile

    global _REPORTS
    if _REPORTS is None:
        _REPORTS = tempfile.TemporaryDirectory(prefix="selfcorr-reports-")
    return _REPORTS.name


_REPORTS = None


def readiness_evidence(op: str, req: str, kind: str, *, sci: bool = True, track: str = "target_shared_pool",
                       status: str = "passed", bound: Optional[dict] = None, **kw: Any):
    from datetime import date

    from ..contracts.operation_readiness import REQUIREMENT_DEPENDENCIES, GateEvidence, content_identifier

    data = {"operation": op, "requirement_id": req, "kind": kind, "infrastructure_track": track, "status": status,
            "implementation_version": READINESS_IMPL, "bound": dict(bound or READINESS_BOUND),
            "procedure": f"{req}-procedure", "evidence_date": date(2026, 12, 5),
            "provenance": scientific_provenance() if sci else provenance()}
    if sci and req == "multi_metric_numerics":         # TV-I2.3: technical validation produces it, never as science
        data["provenance"] = {**data["provenance"], "namespace": "technical"}
    data.update(kw)
    # M8.1 (D-348): the record states its components and names a real, digest-bound report (see write_reports)
    need = REQUIREMENT_DEPENDENCIES.get(req, ())
    details = dict(data.get("details") or {})
    if need:
        details.setdefault("dependencies", {f: READINESS_COMPONENTS[f] for f in need})
    data["details"] = details
    if data["bound"] is not None and not isinstance(data["bound"], dict):
        data["bound"] = data["bound"].model_dump()
    digest = sha(readiness_report(data))
    details.setdefault("report_sha256", digest)
    data.setdefault("report_ref", f"reports/{op}-{req}-{digest[:12]}.md")
    return GateEvidence.model_validate({**data, "evidence_id": content_identifier(GateEvidence, data)})


def readiness_authorization(op: str, *, sci: bool = True, track: str = "target_shared_pool",
                            bound: Optional[dict] = None, scope: str = "bounded", **kw: Any):
    from ..contracts.operation_readiness import ExecutionAuthorization, content_identifier

    data = {"operation": op, "infrastructure_track": track, "authorized_by": "project owner", "authorized_at": T0,
            "scope": scope, "implementation_version": READINESS_IMPL, "bound": dict(bound or READINESS_BOUND),
            "provenance": scientific_provenance() if sci else provenance()}
    data.update(kw)
    return ExecutionAuthorization.model_validate({**data, "authorization_id": content_identifier(
        ExecutionAuthorization, data)})


def readiness_context(op: str, track: str = "target_shared_pool", *, bound: Optional[dict] = None,
                      implementation_version: Optional[str] = READINESS_IMPL, scope: Optional[str] = "bounded",
                      **thresholds: Optional[float]):
    from ..contracts.operation_readiness import EvidenceBinding, OperationContext

    return OperationContext(operation=op, infrastructure_track=track, implementation_version=implementation_version,
                            execution_scope=scope, bound=EvidenceBinding(**(bound or READINESS_BOUND)),
                            thresholds=thresholds, dependencies=dict(READINESS_COMPONENTS))
