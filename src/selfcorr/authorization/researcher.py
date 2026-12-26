"""The workspace of a researcher who supervises an execution personally (TV-1-P3).

Managed execution proves consent with an owner's signature against a protected machine-wide identity. Researcher-controlled
execution needs neither. What it keeps is everything else: a frozen plan, an explicit launch, its period of validity,
withdrawal, one cumulative accounting history. A workspace is an ordinary directory outside the checkout:

* ``workspace.json``          - purpose, the researcher's stated name and the id of its accounting;
* ``accounting/``             - the one cumulative history, written by the ledger; ``identity.json`` fixes its id and place;
* ``launches/``, ``decisions/``, ``withdrawals/`` - what the researcher did, each file created once and never rewritten;
* ``consumption/NNNNNN.json`` - what a machine had cost when an execution was requested, written before anything is decided and
  counted by the ledger of the campaign (TV-1-P3.1);
* ``history/``                - that a campaign or a consumption was recorded here, so that its disappearance is noticed.

**One history.** Creating a workspace is a separate step (:func:`initialize_workspace`) that no execution performs. A real
workspace counts only if the reviewed file :func:`accounting_anchor_path` of the sources names its accounting id. Another
directory, a copy at another place, a new workspace or the other governance therefore gives no fresh capacity.

A :class:`ResearcherWorkspace` is no :class:`~.trust.TrustConfiguration`: whatever asks for the managed identity refuses it.
Its records say what was done. They do not prove who did it, and an account that can write here can also change them."""

from __future__ import annotations

import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal, Optional, Sequence

from ..contracts.execution_plan import (RESEARCHER, RESEARCHER_NAME, ExecutionPlan, ResearcherDecision, ResearcherLaunch,
                                        build_decision)
from ..errors import SchemaError
from ..storage.ids import content_digest
from . import trust as T
from .liabilities import Liabilities
from .trust import TrustRefused

WORKSPACE_FORMAT, ACCOUNTING_FORMAT, ANCHOR_FORMAT = ("selfcorr-researcher-workspace/1", "selfcorr-researcher-accounting/1",
                                                      "tv-campaign-accounting/1")
RECORDS = ("launches", "decisions", "withdrawals", "history", "consumption")
CONSUMPTION_FORMAT, MACHINE_FORMAT = "tv-consumption/1", "tv-consumption/2"   # the second also says when a machine began or what a volume costs
FIGURES = ("allocated_seconds", "billed_minor_units", "fixed_minor_units")
NAME = re.compile(RESEARCHER_NAME)
Purpose = Literal["researcher_controlled", "synthetic_test"]


def accounting_anchor_path() -> Path:
    """Part of the reviewed sources, so it is covered by the implementation commit; no argument or variable moves it."""
    return T._source_checkout() / "configs" / "validation" / "tv_campaign_accounting.yaml"


def accounting_anchor() -> Optional[str]:
    """The accounting id of the one researcher-controlled history of this campaign; ``None``: none was established."""
    import yaml

    try:
        data = yaml.safe_load(accounting_anchor_path().read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError):
        raise TrustRefused("the accounting anchor of the campaign is missing or unreadable") from None
    if not isinstance(data, dict) or set(data) != {"format", "accounting_id"} or data["format"] != ANCHOR_FORMAT:
        raise TrustRefused("the accounting anchor of the campaign is malformed")
    x = data["accounting_id"]
    if x is not None and (not isinstance(x, str) or len(x) != 32 or set(x) - set("0123456789abcdef")):
        raise TrustRefused("the accounting anchor of the campaign is malformed")
    return x


@dataclass(frozen=True)
class ResearcherWorkspace:
    purpose: Purpose
    identity: str                                      # the researcher as stated; nothing verifies it
    directory: Path
    accounting_id: str

    @property
    def fingerprint(self) -> str:
        return content_digest({"format": WORKSPACE_FORMAT, "purpose": self.purpose, "identity": self.identity,
                               "accounting_id": self.accounting_id})

    @property
    def accounting_root(self) -> Path:
        """The cumulative history. A real one has to be the one that the reviewed sources name."""
        if self.purpose != "synthetic_test":
            named = accounting_anchor()
            if named is None:
                raise TrustRefused("no cumulative accounting history is established for this campaign: the reviewed sources name "
                                   "none, and none is created silently")
            if named != self.accounting_id:
                raise TrustRefused("the reviewed sources name another accounting history; this workspace gives no new capacity")
        return self.directory / "accounting"

    def revocations(self) -> dict[str, frozenset]:
        """Read at every check, as the managed list is. A superseded decision counts as withdrawn."""
        out: dict[str, set] = {"plans": set(), "executions": set(), "decisions": set()}
        for p in sorted((self.directory / "withdrawals").glob("*.json")):
            d = T._json(p)
            if d.get("kind") not in out or not isinstance(d.get("id"), str) or p.name != f"{d['id']}.json":
                raise TrustRefused("a withdrawal record is malformed; nothing is in force until it is reviewed")
            out[d["kind"]].add(d["id"])
        for p in sorted((self.directory / "decisions").glob("*.json")):
            names = T._json(p).get("supersedes")
            if not isinstance(names, list):
                raise TrustRefused("a decision record is malformed; nothing is in force until it is reviewed")
            out["decisions"] |= set(names)
        return {k: frozenset(v) for k, v in out.items()}

    def record_problem(self, item: ResearcherLaunch | ResearcherDecision) -> Optional[str]:
        """Why ``item`` is no record of this workspace. An object in memory is not one."""
        kind, name = ("launches", item.plan.plan_id) if isinstance(item, ResearcherLaunch) else (
            "decisions", item.decision.reconciliation_id)
        if (item.accounting_id, item.researcher) != (self.accounting_id, self.identity):
            return "it belongs to another researcher workspace"
        p = self.directory / kind / f"{name}.json"
        if not p.is_file():
            return "it was never recorded in this workspace"
        return None if T._json(p) == item.model_dump(mode="json") else "the recorded one has another content"

    def launches(self) -> list[ResearcherLaunch]:
        """Every recorded launch, oldest first."""
        out = [ResearcherLaunch.model_validate(T._json(p)) for p in (self.directory / "launches").glob("xplan_*.json")]
        return sorted(out, key=lambda x: (x.launched_at, x.plan.execution_id))

    def decisions(self) -> list[ResearcherDecision]:
        out = [ResearcherDecision.model_validate(T._json(p)) for p in (self.directory / "decisions").glob("*.json")]
        return sorted(out, key=lambda x: (x.decision.decided_at, x.decision.reconciliation_id))

    def administrative_paths(self) -> list[Path]:
        """What this governance writes beside the ledger. It is counted as administrative metadata of the campaign."""
        return [self.directory / "workspace.json", self.directory / "accounting" / "identity.json",
                *(self.directory / k for k in RECORDS)]

    def consumption(self, plan_sha256: str) -> list[dict[str, Any]]:
        """What machines were known to have cost under this technical plan when an execution was requested."""
        return [d for d in _consumption(self.directory) if d["technical_plan_sha256"] == plan_sha256]

    def lost_campaign(self, campaign_id: str) -> bool:
        """Whether this campaign was accounted for here before."""
        return (self.directory / "history" / f"{campaign_id}.json").exists()

    def remember_campaign(self, campaign_id: str) -> None:
        _write(self.directory / "history" / f"{campaign_id}.json", {"campaign_id": campaign_id, "accounting_id": self.accounting_id})


def _write(path: Path, data: dict[str, Any]) -> None:
    from ..generation.natural import create_exclusive

    path.parent.mkdir(parents=True, exist_ok=True)
    create_exclusive(path, data)


def _consumption(directory: Path) -> list[dict[str, Any]]:
    """Every record in order. A missing, changed or malformed one leaves the use unknown, and unknown use is not zero."""
    # the marks first: each follows its record, so one that is written meanwhile is never taken for a missing one
    out, marks = [], {int(p.name[-6:]) for p in (directory / "history").glob("consumption-*")}
    for n, p in enumerate(sorted((directory / "consumption").glob("*.json"))):
        d = T._json(p)
        if p.name != f"{n:06d}.json" or d.get("number") != n or d.get("format") not in (CONSUMPTION_FORMAT, MACHINE_FORMAT) or not d.get("allocation_id") or \
                not isinstance(d.get("technical_plan_sha256"), str) or not {*FIGURES} <= set(d) or \
                any(v is not None and (type(v) is not int or v < 0) for v in map(d.get, FIGURES)):
            raise TrustRefused(f"the recorded consumption is incomplete or malformed at {p.name}; cumulative use cannot be established")
        out.append(d)
    if marks - set(range(len(out))):
        raise TrustRefused("a record of consumption is missing; cumulative use cannot be established")
    try:
        Liabilities(out)
    except SchemaError as exc:
        raise TrustRefused(f"the recorded consumption is incomplete or malformed; cumulative use cannot be established: {exc}") from None
    return out


def _still_final(known: Sequence[dict[str, Any]], plan_sha256: str, allocation_id: str) -> bool:
    """An account that was opened again by later evidence can be called final again, also with the same words."""
    x = Liabilities([d for d in known if d["technical_plan_sha256"] == plan_sha256])
    return x.scope(allocation_id) in x.final


def record_consumption(directory: Path, *, plan_sha256: str, allocation_id: str, figures: dict[str, Optional[int]], at: datetime,
                       machine: Optional[dict[str, Any]] = None, volume: Optional[dict[str, Any]] = None, final_reference: Optional[str] = None,
                       price: Optional[dict[str, Any]] = None,
                       **about: Any) -> bool:
    """Write down what a provider reported about one machine, before a session, a launch or an approval exists. It starts and
    authorizes nothing. ``None`` in ``figures`` is unknown and stays so. It needs only the directory: a history that cannot be
    used at the moment still has to know it afterwards. ``False``: earlier records say as much already. ``machine`` and ``volume``
    (TV-1-P4) and ``price`` (TV-1-P5.1) are what :mod:`.liabilities` derives later costs from; a change of them is written down too."""
    from .ledger import _os_lock

    (directory / "consumption").mkdir(parents=True, exist_ok=True)
    with _os_lock(directory / "consumption" / "consumption.lock", wait_seconds=30.0, busy="the consumption is being recorded by another process"):
        known = _consumption(directory)
        same = [d for d in known if (d["technical_plan_sha256"], d["allocation_id"]) == (plan_sha256, allocation_id)]
        more = {k: v for k, v in (("machine", machine), ("volume", volume), ("final_reference", final_reference), ("price", price)) if v is not None}
        if same and all(v is None or any(d[k] is not None and d[k] >= v for d in same) for k, v in figures.items()) and all(
                next((d[k] for d in reversed(same) if d.get(k) is not None), None) == v for k, v in more.items()) and (
                    final_reference is None or _still_final(known, plan_sha256, allocation_id)):
            return False
        n = len(known)
        record = {"format": MACHINE_FORMAT if more else CONSUMPTION_FORMAT, "number": n, "technical_plan_sha256": plan_sha256, "allocation_id": allocation_id,
                  **{k: figures[k] for k in FIGURES}, "unresolved": [k for k in FIGURES if figures[k] is None], "at": at.isoformat(), **about, **more}
        Liabilities([*known, record])                  # what later sessions could not read is not written
        _write(directory / "consumption" / f"{n:06d}.json", record)
        (directory / "history").mkdir(exist_ok=True)
        for i in range(n + 1):                         # also repairs the mark of a process that ended right here
            (directory / "history" / f"consumption-{i:06d}").touch()
        return True


def _place(directory: Path) -> str:
    return os.path.normcase(str(directory.resolve()))


def initialize_workspace(directory: Path, researcher: str, *, purpose: Purpose = RESEARCHER,                           # type: ignore[assignment]
                         place: Optional[str] = None) -> ResearcherWorkspace:
    """Create an EMPTY history, on purpose and once. No other function creates one. A real workspace admits nothing until
    the owner has put its accounting id into the reviewed anchor and committed it. ``place`` states where the directory will
    be used, if that is another machine: it counts there and nowhere else, also not where it was made."""
    directory = Path(directory)
    if not directory.is_absolute() or directory.resolve().is_relative_to(T._source_checkout()):
        raise TrustRefused("a researcher workspace is named by an absolute path outside the source checkout")
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise TrustRefused("a researcher workspace starts in a new or empty directory; an existing history is never replaced")
    if purpose != "synthetic_test" and accounting_anchor() is not None:
        raise TrustRefused("the reviewed sources already name the accounting history of this campaign; a second one would "
                           "restore capacity that was used")
    if not isinstance(researcher, str) or not NAME.fullmatch(researcher):
        raise TrustRefused("the researcher is named in one line of at most 80 characters")
    if place is not None and (".." in PurePosixPath(place).parts or not (PurePosixPath(place).is_absolute() or PureWindowsPath(place).is_absolute())):
        raise TrustRefused("the place of use is an absolute path")
    account = uuid.uuid4().hex
    for k in ("accounting", *RECORDS):
        (directory / k).mkdir(parents=True, exist_ok=True)
    _write(directory / "accounting" / "identity.json", {"format": ACCOUNTING_FORMAT, "accounting_id": account, "directory": place or _place(directory)})
    _write(directory / "workspace.json", {"format": WORKSPACE_FORMAT, "purpose": purpose, "researcher": researcher,
                                          "accounting_id": account})
    return load_workspace(directory) if place is None else ResearcherWorkspace(purpose, researcher, directory, account)


def load_workspace(directory: Path) -> ResearcherWorkspace:
    """The workspace as it is now. Missing, malformed, moved or copied: refused, never repaired."""
    directory = Path(directory)
    if not directory.is_dir():
        raise TrustRefused("there is no researcher workspace here; it is created on purpose and never by an execution")
    directory = directory.resolve()
    if directory.is_relative_to(T._source_checkout()):
        raise TrustRefused("a researcher workspace lies outside the source checkout")
    d, a = T._json(directory / "workspace.json"), T._json(directory / "accounting" / "identity.json")
    if set(d) != {"format", "purpose", "researcher", "accounting_id"} or d["format"] != WORKSPACE_FORMAT or \
            d["purpose"] not in (RESEARCHER, "synthetic_test") or not isinstance(d["researcher"], str) or \
            not NAME.fullmatch(d["researcher"]):
        raise TrustRefused("workspace.json is malformed or of an unknown format")
    if set(a) != {"format", "accounting_id", "directory"} or a["format"] != ACCOUNTING_FORMAT:
        raise TrustRefused("the identity of the accounting history is malformed")
    if a["accounting_id"] != d["accounting_id"]:
        raise TrustRefused("the accounting history belongs to another workspace")
    if a["directory"] != _place(directory):
        raise TrustRefused("the accounting history was created at another place: a copy or a moved history counts nothing, because "
                           "the original could go on beside it")
    return ResearcherWorkspace(d["purpose"], d["researcher"], directory, d["accounting_id"])


def _time(workspace: ResearcherWorkspace, now: Optional[datetime]) -> datetime:
    """The time of a record is taken here. Only a synthetic workspace accepts the clock of a test."""
    return now if now is not None and workspace.purpose == "synthetic_test" else datetime.now(timezone.utc)


def record_launch(workspace: ResearcherWorkspace, plan: ExecutionPlan, manifest_sha256: str) -> ResearcherLaunch:
    """Write down that the researcher starts exactly this plan. Its time is that of the plan and is checked at once."""
    launch = ResearcherLaunch(plan=plan, researcher=workspace.identity, accounting_id=workspace.accounting_id,
                              manifest_sha256=manifest_sha256, launched_at=plan.valid_from)
    if workspace.purpose != "synthetic_test" and abs((datetime.now(timezone.utc) - launch.launched_at).total_seconds()) > 60:
        raise TrustRefused("a launch is recorded when it happens, neither before nor afterwards")
    _write(workspace.directory / "launches" / f"{plan.plan_id}.json", launch.model_dump(mode="json"))
    return launch


def record_decision(workspace: ResearcherWorkspace, *, supersedes: Sequence[str] = (), now: Optional[datetime] = None,
                    **decision: Any) -> ResearcherDecision:
    """Write down a decision with the time of now: nobody states another one, so criteria cannot be approved afterwards for
    observations that exist. Recording it settles nothing; whether the evidence supports it is derived where it is used."""
    if {"decided_at", "purpose", "execution_mode"} & set(decision):
        raise TrustRefused("the time, the purpose and the mode of a decision follow from the workspace")
    known = {d.decision.reconciliation_id for d in workspace.decisions()}
    if set(supersedes) - known:
        raise TrustRefused("only a decision of this workspace can be superseded here")
    made = build_decision(**decision, decided_at=_time(workspace, now), execution_mode=RESEARCHER, purpose="synthetic_test" if
                          workspace.purpose == "synthetic_test" else "technical_validation")
    item = ResearcherDecision(decision=made, researcher=workspace.identity, accounting_id=workspace.accounting_id,
                              supersedes=tuple(sorted(set(supersedes))))
    _write(workspace.directory / "decisions" / f"{made.reconciliation_id}.json", item.model_dump(mode="json"))
    return item


def withdraw(workspace: ResearcherWorkspace, kind: Literal["plans", "executions", "decisions"], identifier: str, reason: str, *,
             now: Optional[datetime] = None) -> None:
    """End a launch or a decision. It stays readable, and there is no way back except a new one."""
    if kind not in ("plans", "executions", "decisions") or not re.fullmatch(r"[a-z]+[_-][a-z0-9-]{3,63}", identifier) or \
            not reason.strip():
        raise TrustRefused("a withdrawal names its kind, one identifier and a reason")
    _write(workspace.directory / "withdrawals" / f"{identifier}.json", {
        "kind": kind, "id": identifier, "reason": reason, "researcher": workspace.identity, "at": _time(workspace, now).isoformat()})


def other_history_problems(trust: Any, plan_sha256: str) -> list[str]:
    """The same technical plan accounted for under the OTHER governance: a change of mode restores no capacity. Whatever
    cannot be read counts as a history."""
    if trust.purpose == "synthetic_test":
        return []
    if not isinstance(trust, ResearcherWorkspace):
        return [] if accounting_anchor() is None else [
            "the reviewed sources name a researcher-controlled accounting history for this campaign; managed execution would "
            "count from zero beside it"]
    root = T.production_accounting_directory()
    if not root.exists():
        return []
    for p in sorted(root.glob("campaign-*")):
        try:
            other = T._json(p / "campaign.json").get("configuration", {}).get("plan_sha256")
        except TrustRefused:
            other = plan_sha256
        if other == plan_sha256:
            return ["managed execution already accounts for this technical plan; researcher-controlled execution would count from "
                    "zero beside it"]
    return []
