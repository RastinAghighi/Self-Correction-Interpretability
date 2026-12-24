"""Execution purpose, input origin and the lineage that carries them (TV-I2.1; TV-I2-D1 P1-P14).

Three independent concepts:

* the PURPOSE an execution was planned for (:data:`Purpose`). It is fixed on the collection assignment before anything
  runs and is part of the assignment id. Attempt, trace, capture manifest, activation blocks and storage record derive
  their ids from it one after the other, so every one of them is bound to the purpose without a copy of it;
* the ORIGIN of the tokens a forward read (:data:`InputOrigin`). A technical execution may sample naturally and is
  still technical;
* scientific ELIGIBILITY, which nobody states: :mod:`selfcorr.authorization.eligibility` derives it.

How something was observed (same forward, isolated prefix, complete causal, storage) is a third axis that stays with
the reference contracts.

:func:`lineage_problems` is the one check of the chain. It re-validates every record from its content, so an object
changed through a non-validating copy does not pass, and it reports missing links as problems. A content id is no
signature: a completely fabricated, self-consistent chain is recognized only by the owner authorization that
scientific eligibility needs in addition.

Records from before TV-I2.1 state no purpose. They stay readable and keep their ids and bytes; the synthetic ones stay
usable for offline engineering, which is all they were ever for, and none of them is scientifically eligible."""

from __future__ import annotations

from typing import Any, Iterable, Literal, Optional

from pydantic import model_validator

from ..errors import SafetyGateError, SchemaError
from .base import ContractModel

Purpose = Literal["technical_validation", "scientific_collection", "synthetic_test"]
InputOrigin = Literal["natural_sampled", "controlled_incremental_feed", "controlled_prefilled_context",
                      "reference_computation", "synthetic_fixture", "negative_control", "injected_defect"]
PURPOSE_NAMESPACE = {"technical_validation": "technical", "scientific_collection": "scientific",
                     "synthetic_test": "test"}
# what a generation trace with this input may call itself; a reference computation produces no generation trace
ORIGIN_KINDS: dict[str, tuple[str, ...]] = {
    "natural_sampled": ("natural",), "synthetic_fixture": ("natural",), "controlled_incremental_feed": ("controlled",),
    "controlled_prefilled_context": ("controlled",), "reference_computation": (),
    "negative_control": ("natural", "controlled"), "injected_defect": ("natural", "controlled")}
# origins that may stand for a natural generation inside the offline synthetic engineering scope
POPULATION_ORIGINS = ("natural_sampled", "synthetic_fixture")


class ExecutionIdentity(ContractModel):
    """Both fields are required: no purpose and no origin is ever assumed."""

    purpose: Purpose
    input_origin: InputOrigin

    @model_validator(mode="after")
    def _check(self) -> "ExecutionIdentity":
        if self.purpose == "scientific_collection" and self.input_origin != "natural_sampled":
            raise ValueError(f"a scientific collection samples naturally; {self.input_origin} is technical input")
        if self.purpose == "technical_validation" and self.input_origin == "synthetic_fixture":
            raise ValueError("synthetic fixtures belong to synthetic tests")
        return self

    @property
    def namespace(self) -> str:
        return PURPOSE_NAMESPACE[self.purpose]


def omit_unset_execution(self, handler) -> dict[str, Any]:
    """Serializer of records that gained ``execution`` in TV-I2.1: unset, it does not appear, so records and digests
    from before keep their exact content."""
    data = handler(self)
    if data.get("execution", 0) is None:
        del data["execution"]
    return data


UNSTATED = "the assignment states no purpose (recorded before TV-I2.1)"


def scope_of(record) -> tuple[str, bool]:
    return record.provenance.namespace, record.provenance.synthetic


def check_execution_scope(execution: Optional[ExecutionIdentity], provenance) -> None:
    """For the validators of records that carry an identity (raises ValueError)."""
    if execution is None:
        if provenance.namespace == "technical":
            raise ValueError("a technical record states its purpose and input origin")
    elif provenance.namespace != execution.namespace:
        raise ValueError(f"purpose {execution.purpose} belongs to the {execution.namespace!r} namespace, not to "
                         f"{provenance.namespace!r}")


def require_same_scope(source, provenance, what: str) -> None:
    """Rebuilding, copying or republishing keeps the namespace of what it is made from (P5, P11)."""
    if scope_of(source) != (provenance.namespace, provenance.synthetic):
        raise SafetyGateError(f"{what}: the source belongs to {scope_of(source)}, the new record claims "
                              f"{(provenance.namespace, provenance.synthetic)}; a purpose never changes")


def lineage_problems(assignment, attempt=None, trace=None, manifest=None, storage=None) -> list[str]:
    """Why these records are not ONE execution of the purpose their assignment states (empty: they are). Records that
    are not given are not judged; who needs them requires them."""
    from .capture import check_manifest_against_attempt, check_manifest_against_trace

    out: list[str] = []
    given = [(n, r) for n, r in (("assignment", assignment), ("attempt", attempt), ("trace", trace),
                                 ("capture manifest", manifest), ("storage record", storage)) if r is not None]
    if assignment is None:
        return ["no assignment: the purpose cannot be established"]
    for name, r in given:
        try:
            if type(r).model_validate(r.model_dump(mode="json")) != r:
                out.append(f"{name}: its content does not reproduce it")
        except (ValueError, SchemaError, AttributeError) as exc:
            out.append(f"{name}: not a valid record ({' '.join(str(exc).split())[:200]})")
    if out:
        return out
    execution = assignment.execution
    if execution is None:
        out.append(UNSTATED)
    out += [f"{name}: {scope_of(r)} is not the {scope_of(assignment)} of the assignment" for name, r in given[1:]
            if scope_of(r) != scope_of(assignment)]

    def same(what: str, a, b) -> None:
        if a != b:
            out.append(f"{what}: {a} is not {b}")

    attempt_id = None
    if attempt is not None:
        attempt_id = attempt.attempt_id
        same("the attempt's assignment", attempt.assignment_id, assignment.assignment_id)
    if trace is not None:
        b = trace.binding
        if b is None:
            out.append("trace: no binding to an assignment")
        else:
            same("the trace's assignment", b.collection_assignment_id, assignment.assignment_id)
            for f in ("canonical_question_id", "leakage_group_id", "research_role", "role_manifest_id",
                      "dedup_release_id"):
                same(f"the trace's {f}", getattr(b, f), getattr(assignment, f))
            if attempt_id is not None:
                same("the trace's attempt", b.attempt_id, attempt_id)
            attempt_id = attempt_id or b.attempt_id
        if attempt is not None:
            same("the attempt's trace", attempt.trace_id, trace.trace_id)
        kinds = ORIGIN_KINDS[execution.input_origin] if execution else ("natural", "intervention", "unknown")
        if trace.generation_kind not in kinds:
            out.append(f"trace: a {trace.generation_kind} generation from {execution.input_origin} input")
    if manifest is not None:
        for check, other in ((check_manifest_against_attempt, attempt), (check_manifest_against_trace, trace)):
            if other is not None:
                try:
                    check(manifest, other)
                except (ValueError, SchemaError) as exc:
                    out.append(f"capture manifest: {exc}")
        if attempt_id is not None:
            same("the capture's attempt", manifest.attempt_id, attempt_id)
    if storage is not None:
        if attempt_id is not None:
            same("the stored attempt", storage.attempt_id, attempt_id)
        if trace is not None:
            same("the stored trace", storage.trace_id, trace.trace_id)
        if manifest is not None:
            same("the stored capture", storage.capture_manifest_id, manifest.capture_manifest_id)
    return out


def population_problems(records: Iterable[Any], provenance, *, what: str = "record") -> list[str]:
    """Why ``records`` (assignments, eligibility records, frame items; anything with ``execution``) must not be
    consumed as research material by an output of ``provenance``.

    The offline engineering scope takes synthetic test material only: technical records never enter, whatever they
    contain, and neither do controlled feeds, references, controls or injected defects. Every other output needs the
    derived scientific eligibility of each member, which this function never grants."""
    if (provenance.namespace, provenance.synthetic) != ("test", True):
        return [f"{what}s of a {provenance.namespace} output need derived scientific eligibility "
                "(authorization.eligibility), which no population consumer accepts yet"]
    out, seen = [], set()
    for r in records:
        execution = getattr(r, "execution", None)
        name = next((getattr(r, k) for k in ("eligibility_id", "assignment_id", "trace_id") if getattr(r, k, None)), "?")
        prov = getattr(r, "provenance", None)
        if prov is not None and (prov.namespace, prov.synthetic) != ("test", True):
            out.append(f"{what} {name}: {prov.namespace} material in a synthetic test population")
        if execution is not None:
            if execution.purpose != "synthetic_test":
                out.append(f"{what} {name}: purpose {execution.purpose} is excluded from research populations")
            elif execution.input_origin not in POPULATION_ORIGINS:
                out.append(f"{what} {name}: {execution.input_origin} is no natural generation")
        seen.add(execution)
    if len(seen) > 1:
        out.append(f"{what}s of different or partly unstated purposes are mixed")
    return out


def require_population_scope(records: Iterable[Any], provenance, *, what: str = "record") -> None:
    problems = population_problems(records, provenance, what=what)
    if problems:
        raise SafetyGateError("refused as research material: " + "; ".join(problems[:5]))
