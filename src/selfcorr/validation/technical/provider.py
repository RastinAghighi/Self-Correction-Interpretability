"""The one provider of TV-1: reading the state and the bill of a Runpod Pod that somebody rented by hand (TV-1-P4; PI1-PI10).

It only looks. Nothing here rents, starts, stops, extends or changes anything, and no method exists that could.

* :class:`RunpodBinding` names the addresses and the fields of the answers. The reviewed file ``tv_provider_binding.yaml`` holds the
  real one; it is ``null`` until a person has compared it with real answers, and every real execution is refused until then.
* :class:`DocumentedMapping`, in the same file, is what the approved requirements state about the API. It is a description and no binding:
  :func:`inspect_pod` uses it for one look that a person asks for, and its report permits nothing (TV-1-P5, PB21-PB23).
* :class:`ProvisioningEvidence` is what a person saw about ONE allocation and the API does not say (PB11, PB13).
* :func:`network_volumes` reads the documented list ``mounts.network``; identifier and mount path count only on the same entry (TV-1-P7.2).
* :class:`HttpsTransport` asks with GET, a time limit, no redirect and a credential from one environment variable.
* :class:`RunpodMonitor` turns the answers into the readings that the guard, the ledger and the workflow already use.

An answer that is missing, malformed, about another Pod or older than :data:`STALE_SECONDS` is never repaired. What stands in the way
is a condition of its own, so one bad answer takes no good figure with it. Text of the provider is never repeated in a message: it
could hold anything, also a credential."""

from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, NamedTuple, Optional

from pydantic import AwareDatetime, Field, field_validator

from ...authorization.liabilities import whole_seconds
from ...contracts.base import ContractModel
from ...errors import SafetyGateError
from .monitor import HostMonitor, InfrastructureEvent, Lifecycle, Observation, Readings

POD = re.compile(r"[A-Za-z0-9_-]{1,64}")
STALE_SECONDS = 30                                     # also the most that the clocks of host and provider may differ
BILL_SECONDS = 60                                      # a bill is an hourly sum; asking at every poll would tell nothing more
TIMEOUT_SECONDS = 3.0                                  # a poll holds the next forward back
MAX_ANSWER = 1 << 20
POLL_SECONDS = 5                                       # how often a run asks for the Pod (OL16)
LONGEST_WAIT = 3600                                    # where it asks for a pause and does not say how long
STATEMENTS = ("running", "never_restarts", "unlocked", "on_demand", "secure_cloud")
BINDING_FILE = Path(__file__).resolve().parents[4] / "configs" / "validation" / "tv_provider_binding.yaml"


class ProviderUnavailable(SafetyGateError):
    """The provider gave no usable answer. The message never holds an address, a header or a part of the answer."""


class WrongAnswer(ProviderUnavailable):
    """It answered, and the answer cannot be true or cannot be read. That is never treated like silence."""


class RateLimited(ProviderUnavailable):
    """It refuses further requests for a while (status 429). Nothing is asked again before ``wait`` seconds have passed."""

    def __init__(self, message: str, wait: int = LONGEST_WAIT):
        super().__init__(message)
        self.wait = wait


class Statement(ContractModel):
    """A requirement as the provider words it. It is met by exactly these values; anything unknown does not meet it."""

    path: str = Field(min_length=1)
    any_of: tuple[Any, ...] = Field(min_length=1)

    def met(self, answer: Any) -> bool:
        value = _at(answer, self.path)
        return any(type(value) is type(x) and value == x for x in self.any_of)


class RunpodBinding(ContractModel):
    """Where the facts stand in the answers. Paths are names joined by dots."""

    version: Literal["tv-runpod-binding/2"] = "tv-runpod-binding/2"      # 2 (TV-1-P5): optional billing, on-demand evidence, machine evidence
    simulated: bool
    evidence: str = Field(min_length=1)                # which real answers a person compared it with
    verified_by: str = Field(min_length=1)
    verified_at: AwareDatetime
    pod_url: str                                       # with {pod}
    billing_url: Optional[str] = None                  # with {pod}; has to give the COMPLETE history of the Pod. ``None``: never asked (PB14)
    credential_variable: str = Field(pattern=r"^[A-Z][A-Z0-9_]{2,60}$")
    authorization: str = Field(min_length=1)           # the header, with {credential}
    own_pod_variable: str = Field(pattern=r"^[A-Z][A-Z0-9_]{2,60}$")     # where a Pod finds its own id
    pod_id: str
    started_at: str
    shutdown_at: str
    hourly_cost: str
    gpu: str
    gpu_count: str
    statements: dict[Literal["running", "never_restarts", "unlocked", "on_demand", "secure_cloud"], Statement]      # "on_demand" only where the API says it
    interruptible: Optional[Statement] = None          # what an interruptible Pod shows. It refuses; that it is missing proves nothing (PB11)
    ended: Statement
    data_center: Optional[str] = None                  # where the answer names them, they have to be those of the provisioning evidence (PB13)
    image: Optional[str] = None
    volume_id: Optional[str] = None                    # one name in the answer; no documented answer of the API v2 has it
    network_volumes: Optional[Literal["mounts.network"]] = None      # the documented list (NV1). A real binding has to state it (NV9)
    billing_rows: str = ""                             # "" where the answer itself is the list
    billing_pod: str = ""
    billing_period: str = ""                           # the beginning of the period of one row
    billing_amount: str = ""
    currency: Literal["USD"]                           # that of the approved limits; nothing is converted

    @field_validator("pod_url", "billing_url")
    @classmethod
    def _address(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        if not v.startswith("https://") or v.count("{pod}") != 1 or "@" in v or re.sub(r"\{pod\}", "", v).count("{"):
            raise ValueError("an https address with {pod} once and without a credential")
        return v

    @field_validator("statements")
    @classmethod
    def _all(cls, v: dict) -> dict:
        if set(v) | {"on_demand"} != set(STATEMENTS):
            raise ValueError(f"every one of {STATEMENTS} is stated; only on_demand may be missing, and then a person states it for each allocation")
        return v


class DocumentedField(ContractModel):
    """One requirement and where the documentation puts it. ``path`` is ``None`` where the approved requirements name no field; then
    ``look_for`` lists names worth looking for. They are questions, not claims."""

    path: Optional[str] = Field(default=None, min_length=1)
    any_of: tuple[Any, ...] = ()
    look_for: tuple[str, ...] = ()


class DocumentedMapping(ContractModel):
    """What is known about the API without a real answer. It is never used for an execution."""

    basis: str = Field(min_length=1)
    pod_url: Literal["https://api.runpod.io/v2/pods/{pod}"]
    credential_variable: str = Field(pattern=r"^[A-Z][A-Z0-9_]{2,60}$")
    authorization: Literal["Bearer {credential}"]
    own_pod_variable: Literal["RUNPOD_POD_ID"]
    network_volumes: Literal["mounts.network"]         # a list of {volumeId, path}, which :func:`network_volumes` reads
    fields: dict[Literal["pod_id", "started_at", "shutdown_at", "hourly_cost", "gpu", "gpu_count", "running", "never_restarts", "unlocked",
                         "interruptible", "secure_cloud", "data_center", "image", "volume_id"], DocumentedField]

    @field_validator("fields")
    @classmethod
    def _complete(cls, v: dict) -> dict:
        if len(v) != 14:
            raise ValueError("every requirement is listed, also one whose field is not known")
        return v


def _binding_file() -> dict[str, Any]:
    import yaml

    try:
        data = yaml.safe_load(BINDING_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or (data.get("format"), set(data)) not in (
                ("tv-provider-binding/1", {"format", "binding"}), ("tv-provider-binding/2", {"format", "documented", "binding"})):
            raise ValueError
        return {"binding": None if data["binding"] is None else RunpodBinding.model_validate(data["binding"]),
                "documented": DocumentedMapping.model_validate(data["documented"]) if "documented" in data else None}
    except (OSError, ValueError, yaml.YAMLError):
        raise SafetyGateError("the provider binding is missing, unreadable or malformed") from None


def load_documented() -> DocumentedMapping:
    out = _binding_file()["documented"]
    if out is None:
        raise SafetyGateError("the sources describe no documented mapping of the provider")
    return out


def load_binding() -> Optional[RunpodBinding]:
    """The reviewed binding of the sources; ``None``: none was established. No argument and no variable names another file."""
    out = _binding_file()["binding"]
    if out is not None and out.simulated:
        raise SafetyGateError("a simulated binding describes no provider")
    if out is not None and out.network_volumes is None:
        raise SafetyGateError("the binding does not say that network volumes are read from mounts.network, so nothing could confirm the volume of a run")
    return out


def _at(answer: Any, path: str) -> Any:
    for name in path.split(".") if path else ():
        if not isinstance(answer, Mapping) or name not in answer:
            return None
        answer = answer[name]
    return answer


def _moment(value: Any) -> Optional[datetime]:
    """An ISO time with its zone; anything else is no time."""
    if not isinstance(value, str) or len(value) > 40:
        return None
    try:
        t = datetime.fromisoformat(value)
        t = t.astimezone(timezone.utc) if t.tzinfo is not None else None
    except (ValueError, OverflowError):
        return None
    return t if t is not None and 2020 <= t.year < 2100 else None        # far from any calendar limit, so sums of it are safe


def _amount(value: Any) -> Optional[Decimal]:
    """A finite amount of money that is not negative."""
    if isinstance(value, bool) or not isinstance(value, (int, Decimal)):
        return None
    d = Decimal(value)
    return d if d.is_finite() and 0 <= d < 10 ** 9 else None


# -- asking ----------------------------------------------------------------------------------------------------------------------


class RateLimit(NamedTuple):
    """What the provider says about its limit on requests; ``None`` where it does not say it."""

    remaining: Optional[int] = None
    reset_seconds: Optional[int] = None
    quota: Optional[int] = None
    window_seconds: Optional[int] = None


class Answer(NamedTuple):
    content: Any
    at: Optional[datetime]                             # when the provider gave it, by the provider's clock
    limit: Optional[RateLimit] = None


def rate_limit(limit: Optional[str], policy: Optional[str]) -> Optional[RateLimit]:
    """From the headers ``RateLimit`` and ``RateLimit-Policy``, in the form with ``r``, ``t``, ``q`` and ``w`` or in the older one with
    names. Of several limits the tightest counts. Anything else is not understood and says nothing."""
    def items(text: Optional[str]) -> list[dict[str, int]]:
        text = (text or "")[:1000]
        if "remaining=" in text or "limit=" in text:
            found = {k: int(v) for k, v in re.findall(r"\b(remaining|reset)=(\d{1,9})\b", text)}
            return [{"r": found["remaining"], **({"t": found["reset"]} if "reset" in found else {})}] if "remaining" in found else []
        return [{**({"q": int(m[1])} if (m := re.match(r"\s*(\d{1,9})\s*;", x)) else {}),           # "10;w=60" is the older form of a policy
                 **{k: int(v) for k, v in re.findall(r";\s*([rtqw])=(\d{1,9})(?![0-9])", x)}} for x in text.split(",")]

    now = min((x for x in items(limit) if "r" in x), key=lambda x: (x["r"], -x.get("t", 0)), default=None)
    rule = min((x for x in items(policy) if x.get("w") and "q" in x), key=lambda x: x["q"] / x["w"], default=None)
    if now is None and rule is None:
        return None
    return RateLimit(now and now["r"], now and now.get("t"), rule and rule["q"], rule and rule["w"])


def parse(raw: bytes) -> Any:
    """JSON with exact decimals; no NaN and no name twice."""
    def once(pairs):
        if len({k for k, _ in pairs}) != len(pairs):
            raise ValueError
        return dict(pairs)

    def refuse(_):
        raise ValueError

    try:
        return json.loads(raw, parse_float=Decimal, parse_constant=refuse, object_pairs_hook=once)
    except (ValueError, RecursionError):
        raise WrongAnswer("the answer of the provider is malformed") from None


class HttpsTransport:
    """GET, and nothing else. The credential is read at each request, sent in one header and kept nowhere."""

    def __init__(self, binding: "RunpodBinding | DocumentedMapping"):
        self._variable, self._authorization = binding.credential_variable, binding.authorization

    def get(self, url: str) -> Answer:
        """The time limit is that of the whole request: a sender of single bytes must not hold a poll."""
        import threading

        got: list[Any] = []

        def ask() -> None:
            try:
                got.append(self._get(url))
            except ProviderUnavailable as exc:
                got.append(exc)

        t = threading.Thread(target=ask, daemon=True)
        t.start()
        t.join(TIMEOUT_SECONDS)
        if not got:
            raise ProviderUnavailable("the provider could not be asked: it did not answer in time")
        if isinstance(got[0], RateLimited):
            raise RateLimited(str(got[0]), got[0].wait)
        if isinstance(got[0], ProviderUnavailable):
            raise type(got[0])(str(got[0]))
        return got[0]

    def _get(self, url: str) -> Answer:
        import urllib.error
        import urllib.request

        class Stay(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *a, **k):       # another address must not receive the credential
                return None

        credential = os.environ.get(self._variable, "")
        if not credential or not credential.isprintable():
            raise ProviderUnavailable(f"the variable {self._variable} holds no usable credential")
        why = wait = None
        try:
            request = urllib.request.Request(url, method="GET", headers={
                "Authorization": self._authorization.replace("{credential}", credential), "Accept": "application/json"})
            with urllib.request.build_opener(Stay).open(request, timeout=TIMEOUT_SECONDS) as r:
                raw, date, told = r.read(MAX_ANSWER + 1), r.headers.get("Date"), rate_limit(r.headers.get("RateLimit"), r.headers.get("RateLimit-Policy"))
        except urllib.error.HTTPError as exc:
            why = f"it answered with status {int(exc.code)}"
            if exc.code == 429:
                after, limit = str(exc.headers.get("Retry-After") or ""), rate_limit(exc.headers.get("RateLimit"), None)
                said = int(after) if after.isascii() and after.isdigit() and len(after) < 10 else limit.reset_seconds if limit is not None else None
                wait = LONGEST_WAIT if said is None else max(said, 1)
            exc.close()
        except Exception as exc:  # noqa: BLE001 - its text can hold the address or the header
            why = type(exc).__name__
        if wait is not None:
            raise RateLimited(f"the provider could not be asked: {why}", wait)
        if why is not None:                            # outside the handler: no context carries the original
            raise ProviderUnavailable(f"the provider could not be asked: {why}")
        if len(raw) > MAX_ANSWER:
            raise WrongAnswer("the answer of the provider is too long")
        try:
            at = parsedate_to_datetime(date) if date else None
        except (TypeError, ValueError):
            at = None
        return Answer(parse(raw), at if at is None or at.tzinfo else at.replace(tzinfo=timezone.utc), told)


# -- the network volumes of a Pod (TV-1-P7.2) ------------------------------------------------------------------------------------------


MOST_VOLUMES = 4                                       # ``maxItems`` of the documented list
CONTAINER_PATH = re.compile(r"(?:/[!-.0-\[\]-~]+)+")      # printable ASCII without space and backslash; no empty component, no "/" at the end
VOLUME_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")         # as in the evidence and the quotation
OLDER_NAMES = ("networkVolumeId", "networkVolume.id")  # not in the documented answer. They confirm nothing and may not contradict the list


class Attachment(NamedTuple):
    volume_id: str
    path: str


class NetworkVolumes(NamedTuple):
    """What an answer says about network volumes. ``attachments`` is empty unless all of it is sound: nothing is picked out of a list
    with a wrong entry. ``problems`` and ``form`` hold no value of the provider; ``form`` has only kinds, counts and whether a value is usable."""

    state: Literal["none", "valid", "invalid"]
    attachments: tuple[Attachment, ...]                # sorted, because the order of the list means nothing
    problems: tuple[str, ...]
    form: Mapping[str, Any]


def container_path(value: Any) -> bool:
    """Whether this is an absolute path of a Linux container in its one spelling, judged as text on every host. Nothing is normalized: ``..``,
    ``.``, ``//`` or a "/" at the end could name a place that another entry names too, so they are refused."""
    return isinstance(value, str) and CONTAINER_PATH.fullmatch(value) is not None and not {".", ".."} & set(value.split("/"))


def network_volumes(answer: Any) -> NetworkVolumes:
    """The documented ``mounts.network``: a list of at most four {volumeId, path}, each volume once and no mount inside another. It never
    raises, so a damaged list takes nothing else of the answer with it.

    A persistent volume disk (``mounts.persistent``) and network volumes exclude each other. Beside an entry of the list the field has to be
    absent: whatever stands there, also ``null`` or something malformed, is not shown to be "no disk". Without entries it is only reported."""
    kind = lambda x, k: _KINDS.get(type(x[k]), "other") if k in x else "missing"  # noqa: E731
    problems: list[str] = []
    top = answer if isinstance(answer, Mapping) else {}
    form: dict[str, Any] = {"mounts": kind(top, "mounts"), "persistent": "missing", "network": "missing", "count": None, "entries": []}
    mounts, listed = top.get("mounts"), []             # type: Any, list[Any]
    if "mounts" in top and not isinstance(mounts, Mapping):
        problems.append("mounts is no object")
    elif mounts is not None:
        form |= {k: kind(mounts, k) for k in ("persistent", "network")}
    if form["network"] != "missing":
        if isinstance(mounts["network"], list):
            listed = mounts["network"]
            form["count"] = len(listed)
        else:
            problems.append("mounts.network is no list")
    if listed and form["persistent"] != "missing":
        problems.append("mounts.persistent is present beside network volumes, and the two exclude each other")
    if len(listed) > MOST_VOLUMES:
        problems.append(f"mounts.network has more than {MOST_VOLUMES} entries")
    found: list[Attachment] = []
    for x in listed[:MOST_VOLUMES]:
        entry = x if isinstance(x, Mapping) else {}
        v, path, more = entry.get("volumeId"), entry.get("path"), len(set(entry) - {"volumeId", "path"})
        good = isinstance(v, str) and VOLUME_ID.fullmatch(v) is not None, container_path(path)
        form["entries"].append({"kind": _KINDS.get(type(x), "other"), "volumeId": kind(entry, "volumeId"), "path": kind(entry, "path"),
                                "volumeId_usable": good[0], "path_usable": good[1], "undocumented_properties": more})
        problems += [p for wrong, p in (
            (not isinstance(x, Mapping), "an entry of mounts.network is no object"), (not good[0], "an entry of mounts.network has no usable volumeId"),
            (not good[1], "an entry of mounts.network has no usable absolute path"), (more > 0, "an entry of mounts.network has undocumented properties")) if wrong]
        if all(good) and not more:
            found.append(Attachment(v, path))          # type: ignore[arg-type]
    paths = [a.path for a in found]
    if len({a.volume_id for a in found}) != len(found):
        problems.append("mounts.network names one volume more than once")
    if len(set(paths)) != len(paths):
        problems.append("mounts.network names one path more than once")
    if any(b.startswith(a + "/") for a in paths for b in paths):
        problems.append("mounts.network has a mount inside another one")
    older = [v for n in OLDER_NAMES if (v := _at(answer, n)) is not None]
    if any(v not in [a.volume_id for a in found] for v in older):
        problems.append("another field of the answer names a network volume that mounts.network does not have")
    if problems:
        return NetworkVolumes("invalid", (), tuple(sorted(set(problems))), form)
    return NetworkVolumes("valid" if found else "none", tuple(sorted(found)), (), form)


def attachment_problems(v: Optional[NetworkVolumes], volume_id: str, mount: str) -> list[str]:
    """Why the answer does not confirm that ``volume_id`` is mounted at ``mount``: exactly one entry has to say both (NV3)."""
    if v is None or v.state == "none":
        return ["the provider names no network volume of this Pod"]
    if v.problems:
        return [f"the provider's list of network volumes is not usable: {p}" for p in v.problems]
    if v.attachments.count(Attachment(volume_id, mount)) == 1:
        return []
    out = []
    if any(a.volume_id == volume_id for a in v.attachments):
        out.append("the provider mounts the network volume of the provisioning evidence at another path, or the evidence spells the path in another way")
    if any(a.path == mount for a in v.attachments):
        out.append("the provider mounts another network volume at the path of the provisioning evidence")
    return out or ["the provider names neither the network volume nor the path of the provisioning evidence"]


# -- understanding ---------------------------------------------------------------------------------------------------------------


class PodState(NamedTuple):
    pod: str
    started_at: Optional[datetime]
    shutdown_at: Optional[datetime]
    hourly_minor_units: Optional[int]
    statements: dict[str, bool]
    ended: bool
    problems: tuple[str, ...]
    stale: bool = False
    places: Mapping[str, Any] = {}                     # data center, image and volume as they were named; compared and never repeated
    network: Optional[NetworkVolumes] = None           # the same for the documented list; judged only against provisioning evidence

    @property
    def allocation(self) -> Optional[str]:
        """One life of one Pod. A Pod that began again is another allocation, whose clock starts at zero."""
        return None if self.started_at is None else f"{self.pod}@{self.started_at:%Y%m%dT%H%M%S.%fZ}"


WRONG = {"running": "the Pod is not running", "never_restarts": "the Pod may be started again automatically",
         "unlocked": "the Pod is locked, so its scheduled shutdown may not happen", "on_demand": "the Pod is not known to be on demand",
         "secure_cloud": "the Pod is not known to be in the secure cloud"}
PLACES = {"data_center": "data center", "image": "image", "volume_id": "network volume"}
NOT_ON_DEMAND = "the provider does not say that the Pod is on demand, and no provisioning evidence for this allocation does"
NO_VOLUME_STATED = "no provisioning evidence says which network volume this Pod has to have"
NOT_READ = "the binding does not say where the provider names the network volumes"


class ProvisioningEvidence(ContractModel):
    """What the person who rented the Pod saw about exactly this start of it. Another start, another Pod or another volume needs its own.
    It lies outside the repository, so new evidence needs no commit (PB27); it permits nothing."""

    version: Literal["tv-provisioning-evidence/1"] = "tv-provisioning-evidence/1"
    simulated: bool
    allocation_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}@\S{1,64}$")
    on_demand: Literal[True]                           # seen where the Pod was rented; an interruptible one was not approved
    image: str = Field(pattern=r"^[a-z0-9][a-z0-9./:_-]*@sha256:[0-9a-f]{64}$")      # the environment, by its digest (MA21)
    data_center: str = Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")
    volume_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    mount: str = Field(min_length=1, max_length=200)   # where the volume lies on this machine
    seen_in: str = Field(min_length=1, max_length=400)     # which page, receipt or command showed it; no credential
    stated_by: str = Field(min_length=1, max_length=200)
    stated_at: AwareDatetime


def evidence_problems(e: ProvisioningEvidence, s: "PodState", b: RunpodBinding, now: datetime) -> list[str]:
    """Whether the evidence is about the Pod as it is now. What the provider names itself has to agree."""
    out = [] if e.simulated == b.simulated else ["simulated provisioning evidence shows nothing about a real Pod" if e.simulated else
                                                 "real provisioning evidence is not used with a simulated provider"]
    if s.allocation != e.allocation_id:
        out.append("the provisioning evidence is about another allocation")
    if (s.started_at is not None and e.stated_at < s.started_at) or e.stated_at > now + timedelta(seconds=STALE_SECONDS):
        out.append("the provisioning evidence was stated before this Pod began, or in the future")
    out += [f"the provider names another {PLACES[k]} than the provisioning evidence, or none" for k in PLACES if getattr(b, k) is not None and
            not _same_place(k, s.places.get(k), getattr(e, k))]
    if b.network_volumes is not None:
        out += attachment_problems(s.network, e.volume_id, e.mount)
    elif not b.simulated:                              # such a binding is not loaded either (:func:`load_binding`)
        out.append(NOT_READ)
    return out


def _same_place(k: str, said: Any, stated: str) -> bool:
    """An image that the provider names by its tag cannot confirm a digest, and does not contradict it; its name has to agree."""
    if k != "image" or not isinstance(said, str) or "@sha256:" in said:
        return said == stated
    name = lambda x: re.sub(r":[^:/]*$", "", x.split("@")[0])  # noqa: E731
    return name(said) == name(stated)


def understand(b: RunpodBinding, pod: str, answer: Answer, now: datetime) -> PodState:
    """One answer about ``pod``. One about another Pod is refused as a whole; nothing of it belongs here."""
    x = answer.content
    if _at(x, b.pod_id) != pod:
        raise WrongAnswer("the answer is not about the Pod that was asked for")
    start, stop, cost = _moment(_at(x, b.started_at)), _moment(_at(x, b.shutdown_at)), _amount(_at(x, b.hourly_cost))
    said, problems = {k: s.met(x) for k, s in b.statements.items()}, []
    problems += [WRONG[k] for k in STATEMENTS if k in said and not said[k]]
    if b.interruptible is not None and b.interruptible.met(x):
        problems.append("the provider says that the Pod is interruptible, which is not on demand")
    stale = answer.at is None or abs((now - answer.at).total_seconds()) > STALE_SECONDS
    if stale:
        problems.append("the answer of the provider is stale, or its clock and that of this machine disagree")
    if start is None:
        problems.append("the provider states no beginning of the allocation")
    if stop is None:
        problems.append("no shutdown is scheduled")
    elif stop <= now:
        problems.append("the scheduled shutdown has passed")
    if start is not None and stop is not None and stop <= start:
        problems.append("the scheduled shutdown lies before the beginning of the allocation, so it is not that of this one")
    if cost is None:
        problems.append("the provider states no valid hourly price")
    gpu, count = _at(x, b.gpu), _at(x, b.gpu_count)
    if not isinstance(gpu, str) or not re.search(r"(?<![A-Z0-9])H200(?![0-9])", gpu) or type(count) is not int or count != 1:
        problems.append("the Pod is not known to have exactly one H200")
    return PodState(pod, start, stop, None if cost is None else math.ceil(cost * 100), said, b.ended.met(x), tuple(problems), stale,
                    {k: _at(x, str(getattr(b, k))) for k in PLACES if getattr(b, k) is not None},
                    None if b.network_volumes is None else network_volumes(x))


def billed(b: RunpodBinding, pod: str, answer: Answer, now: datetime) -> int:
    """The sum of all rows of ``pod`` in minor units, rounded up once. The period that still runs counts with what it shows: the sum is
    a lower bound of the final bill. One wrong row makes all of it unusable."""
    rows = _at(answer.content, b.billing_rows)
    if not isinstance(rows, (list, tuple)):
        raise WrongAnswer("the billing history is malformed")
    total, seen = Decimal(0), set()
    for r in rows:
        period, amount = _moment(_at(r, b.billing_period)), _amount(_at(r, b.billing_amount))
        if _at(r, b.billing_pod) != pod:
            raise WrongAnswer("the billing history is about another Pod")
        if period is None or amount is None or period > now + timedelta(seconds=STALE_SECONDS) or period in seen:
            raise WrongAnswer("the billing history holds an invalid, future or repeated period")
        seen.add(period)
        total += amount
    return math.ceil(total * 100)


def unplaced_price(s: PodState, now: datetime) -> Optional[tuple[str, int]]:
    """The price of a Pod whose beginning the same answer does not say, or puts into the future: it is known what an hour costs, and not of which life."""
    return (s.pod, s.hourly_minor_units) if s.hourly_minor_units is not None and (s.started_at is None or s.started_at > now) else None


def _used(s: PodState, now: datetime) -> Optional[int]:
    return None if s.started_at is None else whole_seconds(s.started_at, now) if s.started_at <= now else -1          # invalid, not zero


def _armed(s: PodState, now: datetime) -> bool:
    """An old answer may name a shutdown that was removed since; it bounds nothing."""
    return not s.stale and s.shutdown_at is not None and s.shutdown_at > now and s.statements["unlocked"] and s.statements["never_restarts"]


def _left(s: PodState, now: datetime) -> Optional[int]:
    return None if s.shutdown_at is None else max(math.floor((s.shutdown_at - now).total_seconds()), 0)


def _device_free() -> Optional[int]:
    """Free memory of the one accelerator, if PyTorch sees one."""
    try:
        import torch

        return int(torch.cuda.mem_get_info(0)[0]) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001 - unknown, which blocks
        return None


class RunpodMonitor:
    """The readings of the Pod on which this process runs. ``host`` gives what the operating system knows. A notice feed of
    interruptions is not documented, so there is none (:meth:`events`), and automatic retries stay disabled.

    A look (:meth:`look`, through :func:`~.monitor.observe`) asks for the Pod once and at most once a minute for its bill. The one answer
    gives the identity, the figures and everything against work, so none of them is about another moment (TV-1-P5, PB15)."""

    simulated = False

    def __init__(self, storage: Path, binding: RunpodBinding, pod: str, transport=None, *, host=None,
                 device_free: Callable[[], Optional[int]] = _device_free, own_pod: Optional[Callable[[], Optional[str]]] = None,
                 provisioned: Optional[ProvisioningEvidence] = None):
        if not POD.fullmatch(pod):
            raise SafetyGateError("a Pod is named by its id")
        self.binding, self.pod, self.provisioned = binding, pod, provisioned
        self.transport = transport or HttpsTransport(binding)
        self.host, self._device_free = host or HostMonitor(storage), device_free
        self._own_pod = own_pod
        self._hold: Optional[float] = None             # the provider is not asked before this time of the clock
        self._tight = False                            # its limit on requests does not allow the supervision of a run
        self._bill: tuple[Optional[float], Optional[int]] = None, None

    def clock(self) -> float:
        return self.host.clock()

    def now(self) -> datetime:
        return self.host.now()

    def _get(self, url: str) -> Answer:
        """One request, unless the provider asked for a pause. A refused request is never repeated here (PB18)."""
        if self._hold is not None and self.clock() < self._hold:
            raise ProviderUnavailable("the provider limits its requests and is not asked again yet")
        self._hold = None
        try:
            answer = self.transport.get(url)
        except RateLimited as exc:
            self._hold = self.clock() + exc.wait
            raise
        x = answer.limit
        if x is not None:
            if x.remaining == 0:
                self._hold = self.clock() + (x.reset_seconds if x.reset_seconds is not None else LONGEST_WAIT)
            self._tight |= bool(x.quota is not None and x.window_seconds and x.quota * POLL_SECONDS < x.window_seconds)
        return answer

    def state(self, pod: Optional[str] = None) -> PodState:
        """A new answer about one Pod, also one that this process does not run on (for the reconciliation)."""
        pod = pod or self.pod
        answer = self._get(self.binding.pod_url.replace("{pod}", pod))
        return understand(self.binding, pod, answer, self.now())

    def bill(self, pod: Optional[str] = None) -> Optional[int]:
        """``None``: this binding has no source of bills, and nothing is asked."""
        pod = pod or self.pod
        if self.binding.billing_url is None:
            return None
        answer = self._get(self.binding.billing_url.replace("{pod}", pod))
        now = self.now()
        if answer.at is None or abs((now - answer.at).total_seconds()) > STALE_SECONDS:
            raise WrongAnswer("the billing history is stale")
        return billed(self.binding, pod, answer, now)

    def look(self) -> Observation:
        problems: list[str] = []
        self._tight = False                            # any answer of this look can say it, and none takes it back
        try:
            h, device = self.host.read(), self._device_free()
        except Exception as exc:  # noqa: BLE001 - what the operating system cannot say must not lose what the provider says (FO13)
            h, device = Readings(*[None] * len(Readings._fields)), None
            problems.append(f"the resources of this machine cannot be read ({type(exc).__name__})")
        try:
            s: Optional[PodState] = self.state()
        except ProviderUnavailable as exc:
            s = None
            problems.append(str(exc))
        bill = None if s is None else self._billed(problems)
        now = self.now()                               # after every answer: the time that they took has passed as well
        if s is not None:
            problems = [*s.problems, *problems]
            if s.shutdown_at is not None and s.shutdown_at <= now and "the scheduled shutdown has passed" not in problems:
                problems.append("the scheduled shutdown has passed")
            if self.provisioned is not None:
                problems += evidence_problems(self.provisioned, s, self.binding, now)
            else:
                problems += [NOT_ON_DEMAND] if "on_demand" not in self.binding.statements else []
                problems += [NO_VOLUME_STATED] if self.binding.network_volumes is not None or not self.binding.simulated else []
        if self._tight:
            problems.append("the provider allows fewer requests than the supervision of a run needs")
        own = os.environ.get(self.binding.own_pod_variable) if self._own_pod is None else self._own_pod()
        if own != self.pod:
            problems.append("this process does not run on the Pod that is monitored" if own else "nothing states on which Pod this process runs")
        r = Readings(None, bill, h.storage_free_bytes, h.host_memory_free_bytes, device, None, None)
        if s is None:
            return Observation(r, None, tuple(problems))
        r = r._replace(allocated_seconds=_used(s, now), external_shutdown_armed=_armed(s, now), seconds_until_shutdown=_left(s, now))
        return Observation(r, s.allocation, tuple(problems), None if s.started_at is None else Lifecycle(
            s.pod, s.started_at, s.shutdown_at, s.hourly_minor_units), unplaced_price(s, now))

    def _billed(self, problems: list[str]) -> Optional[int]:
        """``None`` where there is no answer. A wrong answer is a problem, never a missing one."""
        if self.binding.billing_url is None:
            return None
        asked, known = self._bill
        if asked is not None and self.clock() - asked < BILL_SECONDS:
            return known
        try:
            value = self.bill()
        except WrongAnswer as exc:
            problems.append(str(exc))
            return None
        except RateLimited as exc:
            problems.append(str(exc))
            return None
        except ProviderUnavailable:
            value = None                               # silence is remembered too, or every poll would wait for the time limit
        self._bill = self.clock(), value
        return value

    def events(self) -> Optional[list[InfrastructureEvent]]:
        return None                                    # unavailable; that is not "nothing happened"


# -- one look for a person ---------------------------------------------------------------------------------------------------------


_KINDS = {str: "text", bool: "truth value", int: "number", Decimal: "number", dict: "object", list: "list", type(None): "null"}


def _identity(field: DocumentedField, pod: str, x: Mapping) -> dict[str, Any]:
    """Whether the answer names the Pod that was asked for, under the documented name or under one of the names to look for. An answer that
    names another one is refused as a whole; no name, or something that is no name, verifies nothing (TV-1-P5.1, PB5)."""
    names = (field.path,) if field.path is not None else field.look_for
    found = {n: v for n in names if (v := _at(x, n)) is not None}
    if any(isinstance(v, str) and v != pod for v in found.values()):
        raise WrongAnswer("the answer is not about the Pod that was asked for")
    good = bool(found) and all(v == pod for v in found.values())
    return {"state": "matches" if good else "unverified", "found_under": sorted(found), "documented_name": field.path,
            "note": "the name of this field is compared here and stays undocumented until a person reviews it" if good and field.path is None else
                    None if good else "the answer names no Pod in a recognizable way; nothing in it is attributed to the one that was asked for"}


def inspect_pod(mapping: DocumentedMapping, pod: str, transport, now: Callable[[], datetime]) -> dict[str, Any]:
    """One GET about one Pod, to compare the documented mapping with a real answer (PB21, PB22). It needs no manifest and no earlier run,
    and its report permits nothing. Only the listed fields are reported, with their kind and whether they say what is required; of the
    values only the two times and the price are repeated, because they were understood as such. Nothing else of the answer is kept.
    Of the network volumes it reports form and contradictions, never an identifier or a path; a Pod may have none (NV8)."""
    if not POD.fullmatch(pod):
        raise SafetyGateError("a Pod is named by its id")
    answer = transport.get(mapping.pod_url.replace("{pod}", pod))
    x, fields, seen = answer.content, {}, {}
    if not isinstance(x, Mapping):
        raise WrongAnswer("the answer of the provider is no object")
    identity = _identity(mapping.fields["pod_id"], pod, x)
    for k, f in mapping.fields.items():
        if f.path is None:
            fields[k] = {"path": None, "state": "not documented here", "present_among_the_names_to_look_for": {
                n: _KINDS.get(type(_at(x, n)), "other") for n in f.look_for if _at(x, n) is not None}}
            continue
        value = _at(x, f.path)
        fields[k] = {"path": f.path, "state": "missing or null" if value is None else "present", "kind": _KINDS.get(type(value), "other"),
                     "as_required": Statement(path=f.path, any_of=f.any_of).met(x) if f.any_of else None}
        if k == "pod_id":
            fields[k]["as_required"] = value == pod
        elif k in ("started_at", "shutdown_at"):
            t = _moment(value)
            fields[k]["as_required"], seen[k] = t is not None, t and t.isoformat()
        elif k == "hourly_cost":
            d = _amount(value)
            fields[k]["as_required"], seen["hourly_minor_units"] = d is not None, None if d is None else math.ceil(d * 100)
    v = network_volumes(x)
    volumes = {"path": mapping.network_volumes, "state": v.state, "problems": list(v.problems), **v.form}
    if identity["state"] != "matches":                 # whose facts these are is unknown, so only the form of the answer is reported
        volumes |= {"state": None, "problems": None, "entries": [{**e, "volumeId_usable": None, "path_usable": None} for e in v.form["entries"]]}
        seen, fields = {}, {k: {**v, "as_required": None} if "as_required" in v else v for k, v in fields.items()}
    at = now()
    return {"document": "tv-provider-inspection/3", "asked_for": pod, "pod": pod if identity["state"] == "matches" else None, "identity": identity, "at": at.isoformat(), "understood": seen, "fields": fields, "network_volumes": volumes,
            "clock_agrees": answer.at is not None and abs((at - answer.at).total_seconds()) <= STALE_SECONDS,
            "rate_limit": None if answer.limit is None else answer.limit._asdict(),
            "status": "one answer that a person has to review; no verified binding and no admission", "permits": []}


def reviewed(monitor: Any) -> bool:
    """Whether ``monitor`` is the production adapter with the binding of the reviewed sources and nothing replaced in it."""
    if type(monitor) is not RunpodMonitor or type(monitor.transport) is not HttpsTransport or type(monitor.host) is not HostMonitor:
        return False
    if any(set(vars(x)) & set(dir(type(x))) for x in (monitor, monitor.transport, monitor.host)) or monitor._device_free is not _device_free or monitor._own_pod is not None:
        return False                                   # something was put over the class
    if monitor.provisioned is not None and (type(monitor.provisioned) is not ProvisioningEvidence or monitor.provisioned.simulated):
        return False
    try:
        b = load_binding()
    except SafetyGateError:
        return False
    return b is not None and b == monitor.binding
