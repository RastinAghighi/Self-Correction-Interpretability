"""Evidence freshness, conflicts and their consequences, in words (M8; D-328, D-335).

:func:`~selfcorr.contracts.operation_readiness.evaluate_operation` enforces; this module explains. For every recorded
result it compares what the evidence was obtained with against what is current, using only the dependencies that
result really has (:data:`~selfcorr.contracts.operation_readiness.REQUIREMENT_DEPENDENCIES`): a changed precision makes
the batching validation stale and leaves the source inventory untouched. The implementation identity covers source,
configuration and dependency files only (:func:`implementation_identity`), so a documentation change invalidates
nothing.

An unstated dependency is reported ``UNKNOWN``, never assumed equal. Superseded and failed records are listed, never
dropped.

M8.1 (D-348): applicability and the integrity of the supporting reports are decided by the same two functions the
readiness evaluation uses (:func:`~selfcorr.contracts.operation_readiness.evidence_problems`,
:func:`~selfcorr.contracts.evidence_support.support_problems`), so ``CURRENT`` here and "passed" there are the same
statement.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal, Mapping, Optional, Sequence

from ..contracts.base import ContractModel
from ..contracts.evidence_support import NOT_CHECKED
from ..contracts.operation_readiness import (DEPENDENCY_FIELDS, OPERATION_GATES, GateEvidence, OperationContext,
                                             evaluate_operation, evidence_problems, numerical_component,
                                             prerequisite_closure, record_problems)
from ..errors import ConfigError

Status = Literal["CURRENT", "STALE", "UNKNOWN", "FAILED", "CONFLICT", "NOT PERFORMED"]

LABELS = {"batching_numerics": "Batching validation", "multi_metric_criteria": "Multi-metric criteria approval",
          "multi_metric_numerics": "Multi-metric qualification", "pretrained_capture_parity": "Pretrained capture validation",
          "storage_round_trip": "Target storage validation", "pilot_review": "Pilot review",
          "calibration_round": "Human annotation calibration", "development_benchmark": "Judge development benchmark",
          "acceptance_labels": "Independent acceptance labels", "acceptance_run": "Judge acceptance run",
          "corpus_audit": "Corpus integrity audit", "classifier_results": "Classifier results review",
          "source_admission": "Source inventory validation", "offline_suite": "Offline test suite",
          "complete_verified_run": "Complete deduplication run",
          "pinned_model_files_verified": "Pinned model file verification"}
OPERATION_LABELS = {"pilot_2k": "pilot generation", "bulk_natural_generation": "bulk collection",
                    "original_activation_capture": "original activation capture",
                    "execution_configuration_validation": "execution-configuration validation",
                    "supervised_corpus_release": "supervised corpus release",
                    "independent_judge_acceptance": "independent judge acceptance",
                    "bounded_pretrained_validation": "bounded pretrained validation"}
FIELD_LABELS = {"config_sha256": "execution configuration", "model_id": "model", "model_revision": "model revision",
                "tokenizer_revision": "tokenizer revision", "release_id": "deduplication release",
                "inventory_sha256": "source inventory", "verifier_config_sha256": "relationship-verifier configuration",
                "implementation": "implementation", "prompt_template": "prompt template",
                "capture_implementation": "activation-capture implementation", "precision": "execution precision",
                "backend": "execution backend", "storage_backend": "storage backend", "judge_config":
                "judge configuration", "annotation_policy": "annotation policy", "label_derivation": "label derivation",
                "population": "evaluation or training population", "training_membership": "training membership",
                "numerical_policy": "numerical policy", "reference_policy": "reference policy",
                "measurement_procedure": "measurement procedure", "execution_environment": "execution environment",
                "qualified_scope": "qualified batch and context scope",
                "infrastructure_track": "infrastructure track", "provenance": "kind of evidence"}
WHY = {"numerical_policy": "the result was judged by other limits", "reference_policy": "the references were chosen "
       "by another rule", "measurement_procedure": "the comparison was made another way", "execution_environment":
       "nothing is carried over to other hardware or software", "qualified_scope": "other cells were not tested",
       "precision": "numerical results at one precision say nothing about another",
       "backend": "another backend may batch and round differently",
       "capture_implementation": "the recorded comparison was made with other capture code",
       "prompt_template": "other prompts produce other generations and positions",
       "storage_backend": "the round trip was shown for other storage",
       "judge_config": "agreement was measured for another judge", "annotation_policy":
       "labels were produced under other instructions", "label_derivation": "the same annotations now give other labels",
       "population": "the result describes other examples", "training_membership": "the result was fitted on other "
       "examples", "implementation": "equivalence of the two implementations has not been established",
       "threshold": "the result was judged against another limit"}


def label(name: str) -> str:
    return LABELS.get(name) or OPERATION_LABELS.get(name) or name.replace("_", " ")


def _opaque(v) -> bool:
    s = str(v).split("_")[-1]
    return len(s) >= 24 and all(c in "0123456789abcdef" for c in s)


class Change(ContractModel):
    field: str
    previous: Optional[str]
    current: Optional[str]

    def sentence(self) -> str:
        what = FIELD_LABELS.get(self.field, self.field.replace("_", " "))
        what = what[0].upper() + what[1:]
        if self.previous is None and self.current is None:
            return f"Neither the evidence nor the current context states the {what.lower()}"
        if self.previous is None:
            return f"The evidence does not state the {what.lower()} it was obtained with"
        if self.current is None:
            return f"The current {what.lower()} is not stated"
        if _opaque(self.previous) or _opaque(self.current):
            return f"{what} is no longer the one the evidence was obtained with"
        return f"{what} changed from {self.previous} to {self.current}"


class FreshnessFinding(ContractModel):
    operation: str
    requirement_id: str
    title: str
    status: Status
    reasons: list[str]
    why_it_matters: list[str]
    changes: list[Change]
    affected: list[str]                             # operations that cannot rely on this result now
    required: str
    evidence_ids: list[str]


class FreshnessReport(ContractModel):
    findings: list[FreshnessFinding]

    def finding(self, requirement_id: str, operation: Optional[str] = None) -> FreshnessFinding:
        return next(f for f in self.findings if f.requirement_id == requirement_id
                    and operation in (None, f.operation))

    @property
    def unaffected(self) -> list[str]:
        return [f.title for f in self.findings if f.status == "CURRENT"]

    def text(self) -> str:
        """The owner's view: problems first, identifiers only in the last line of an entry."""
        out = []
        keep = ", ".join(sorted(set(self.unaffected))) or "nothing recorded"
        for f in sorted(self.findings, key=lambda f: (f.status == "CURRENT", f.title, f.operation)):
            if f.status == "CURRENT":
                continue
            out += [f.title, f"  Status:     {f.status}", f"  Reason:     {'; '.join(f.reasons)}"]
            if f.why_it_matters:
                out.append(f"  Why:        {'; '.join(f.why_it_matters)}")
            out += [f"  Affected:   {', '.join(label(x) for x in f.affected) or 'no later operation'}",
                    f"  Required:   {f.required}", f"  Unaffected: {keep}",
                    f"  Reference:  {', '.join(f.evidence_ids) or 'no record'}", ""]
        if not out:
            return f"All recorded evidence is current: {keep}\n"
        return "\n".join(out)


def _dependents(operation: str, is_result: bool) -> list[str]:
    after = [op for op in OPERATION_GATES if operation in prerequisite_closure(op)]
    return after if is_result else [operation, *after]


def _changes(op: str, req, ev: GateEvidence, ctx: OperationContext) -> list[Change]:
    found = evidence_problems(req, OPERATION_GATES[op], ctx, ev)
    # a stated component change explains the configuration digest that contains it: the digest adds nothing readable
    if any(p.category == "differs" and p.field in DEPENDENCY_FIELDS for p in found):
        found = [p for p in found if p.field != "config_sha256"]
    return [Change(field=p.field, previous=p.previous, current=p.current) for p in found]


def assess_freshness(evidence: Sequence[GateEvidence], contexts: Mapping[str, OperationContext], *,
                     artifact_root: Optional[Path] = None, reconciliations: Sequence = (), trust=None,
                     now=None, qualifications: Sequence = ()) -> FreshnessReport:
    """One finding per requirement or result that has evidence or belongs to a supplied context. The report of every
    passing record must be intact below ``artifact_root``; without that location nothing is ``CURRENT``."""
    findings = []
    for op, ctx in contexts.items():
        if ctx.operation != op:
            raise ConfigError(f"the context of {op} is for {ctx.operation}")
        spec = OPERATION_GATES[op]
        rep = evaluate_operation(ctx, evidence, (), contexts, reconciliations=reconciliations, trust=trust, now=now,
                                 artifact_root=artifact_root, qualifications=qualifications)
        version = numerical_component(ctx)
        conflicts = {c["requirement_id"]: c for c in rep.conflicts}
        settled = {f"{r['failed']}": r for r in rep.reconciled}
        for req in (*spec.requirements, *spec.results):
            if req.kind == "authorization" or req.component not in (None, version):
                continue
            is_result = req in spec.results
            mine = sorted((e for e in evidence if (e.operation, e.requirement_id) == (op, req.requirement_id)),
                          key=lambda e: (str(e.evidence_date), e.evidence_id))
            name = label(req.requirement_id)
            base = dict(operation=op, requirement_id=req.requirement_id, title=name,
                        affected=_dependents(op, is_result), evidence_ids=[e.evidence_id for e in mine])
            ch = {e.evidence_id: _changes(op, req, e, ctx) for e in mine}
            missing = {e.evidence_id: record_problems(e, artifact_root, qualifications=qualifications,
                                                      decisions=reconciliations, trust=trust, now=now)
                       for e in mine if e.status == "passed"}
            good = [e for e in mine if e.status == "passed" and not ch[e.evidence_id] and not missing[e.evidence_id]]
            # as in the readiness evaluation: only a known difference makes a failure someone else's
            failed = [e for e in mine if e.status == "failed" and e.evidence_id not in settled
                      and not any(c.previous is not None and c.current is not None for c in ch[e.evidence_id])]
            repeat = f"Repeat: {req.description}"
            if req.requirement_id in conflicts or (good and failed):
                findings.append(FreshnessFinding(
                    **base, status="CONFLICT", changes=[], why_it_matters=["a later pass does not explain an earlier "
                                                                         "failure of the same configuration"],
                    reasons=[f"{len(failed)} failed and {len(good)} passing result(s) exist for the current "
                             "configuration"],
                    required="Find the cause of the failure and record a signed owner decision naming both results"))
            elif good:
                findings.append(FreshnessFinding(**{**base, "affected": []}, status="CURRENT", changes=[],
                                                 why_it_matters=[], reasons=["matches the current configuration"],
                                                 required="Nothing"))
            elif failed:
                findings.append(FreshnessFinding(**base, status="FAILED", changes=[], why_it_matters=[],
                                                 reasons=["the check failed for the current configuration"],
                                                 required="Correct the cause, then repeat the check"))
            else:
                passes = [e for e in mine if e.status == "passed"]
                if not passes:
                    findings.append(FreshnessFinding(**base, status="NOT PERFORMED", changes=[], why_it_matters=[],
                                                     reasons=["no result is recorded"],
                                                     required=f"Perform: {req.description}"))
                    continue
                last = passes[-1]                    # the most recent pass; every record stays listed
                changes = ch[last.evidence_id]
                bad = missing[last.evidence_id]
                known = [c for c in changes if c.previous is not None and c.current is not None]
                reasons = [c.sentence() for c in (known or changes)] + [x[0].upper() + x[1:] for x in bad]
                if bad and not changes:
                    repeat = ("Name the location of the supporting reports" if bad == [NOT_CHECKED] else
                              f"Restore the recorded report {last.report_ref}, or repeat: {req.description}")
                why = [WHY.get(c.field.split()[0], "") for c in (known or changes)]
                findings.append(FreshnessFinding(
                    **base, status="STALE" if known else "UNKNOWN", changes=changes,
                    reasons=reasons, why_it_matters=[w for w in dict.fromkeys(why) if w], required=repeat))
    return FreshnessReport(findings=findings)


# What can change the behaviour of an execution. Documentation, tests and reports cannot.
IMPLEMENTATION_PATHS = ("src", "configs", "constraints", "pyproject.toml")


def implementation_identity(root: Path) -> str:
    """Identity of the executable content under ``root``: relative paths and line-ending-normalized bytes of source,
    configuration and dependency files. Independent of documentation, of Git state and of the checkout's line-ending
    convention. Usable as ``implementation_version``; the reviewed release inventory records it."""
    root = Path(root)
    h = hashlib.sha256()
    n = 0
    for top in IMPLEMENTATION_PATHS:
        p = root / top
        for f in ([p] if p.is_file() else sorted(p.rglob("*"), key=lambda x: x.relative_to(root).as_posix())):
            if not f.is_file() or "__pycache__" in f.parts or f.suffix == ".pyc" or any(
                    x.endswith(".egg-info") for x in f.parts):
                continue
            data = f.read_bytes().replace(b"\r\n", b"\n")
            h.update(f"{f.relative_to(root).as_posix()}\0{hashlib.sha256(data).hexdigest()}\n".encode("utf-8"))
            n += 1
    if not n:
        raise ConfigError(f"no implementation files under {root}")
    return "impl-" + h.hexdigest()
