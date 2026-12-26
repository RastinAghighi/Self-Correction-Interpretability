"""A Runpod Pod for tests (TV-1-P4). OFFLINE / SYNTHETIC.

The adapter, its binding check, the accounting and the workflow are the production code. SIMULATED are the answers. Their field names are
INVENTED, apart from the three public facts ``startedAt``, ``stopAt`` and ``NEVER``: they say nothing about the real API, and the reviewed
binding of the repository stays empty."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any, Mapping, Optional

from ..validation.technical import provider as P
from ..validation.technical.resources import GUARANTEED, AllocationQuote, PersistentVolume, SupervisedQuote
from .m8_authorization import T0
from .tv_execution_world import SimulatedProvider

DAY = T0 + timedelta(days=1)                           # the zero of :class:`SimulatedProvider`
LATEST_STOP = 1680                                     # 1,800 s of the approved smoke less the guaranteed delay of 120 s (TV-1-P4.1, D4)
CREDENTIAL = "sim-credential-4f1c9a77e2"
BINDING = P.RunpodBinding.model_validate({
    "simulated": True, "evidence": "invented answers of the offline test support", "verified_by": "nobody", "verified_at": T0.isoformat(),
    "pod_url": "https://provider.invalid/sim/pods/{pod}", "billing_url": "https://provider.invalid/sim/bills/{pod}",
    "credential_variable": "SIMULATED_PROVIDER_KEY", "authorization": "Simulated {credential}", "own_pod_variable": "SIMULATED_POD_ID",
    "pod_id": "simId", "started_at": "startedAt", "shutdown_at": "stopAt", "hourly_cost": "simHourly", "gpu": "simGpu.name", "gpu_count": "simGpu.count",
    "statements": {"running": {"path": "simState", "any_of": ["up"]}, "never_restarts": {"path": "simRestart", "any_of": ["NEVER"]},
                   "unlocked": {"path": "simLocked", "any_of": [False]}, "on_demand": {"path": "simSpot", "any_of": [False]},
                   "secure_cloud": {"path": "simCloud", "any_of": ["secure"]}},
    "ended": {"path": "simState", "any_of": ["down"]}, "billing_rows": "simRows", "billing_pod": "simPod", "billing_period": "simHour",
    "billing_amount": "simAmount", "currency": "USD"})


# TV-1-P5: a source without bills, which says nothing about on-demand but shows an interruptible Pod, and names where the Pod runs
SUPERVISED_STOP = 2400                                 # 2,700 s of the phase less the 300 s planned for the shutdown
SUPERVISED = P.RunpodBinding.model_validate({
    **{k: v for k, v in BINDING.model_dump(mode="json").items() if not k.startswith("billing_")},
    "statements": {k: v.model_dump(mode="json") for k, v in BINDING.statements.items() if k != "on_demand"},
    "interruptible": {"path": "simSpot", "any_of": [True]}, "data_center": "simPlace", "image": "simImage", "volume_id": "simVolume"})
IMAGE = "registry.invalid/sim@sha256:" + "a" * 64
PLACE = {"simPlace": "SIM-DC-1", "simImage": IMAGE, "simVolume": "vol1"}


def iso(seconds: Optional[float]) -> Optional[str]:
    return None if seconds is None else (DAY + timedelta(seconds=seconds)).isoformat()


class SimulatedRunpod:
    """Answers about any number of Pods. ``down``: what does not answer ("pod", "bill"); ``raw``: exact bytes instead of an answer."""

    def __init__(self, now):
        self.now, self.pods, self.rows = now, {}, {}   # type: Any, dict[str, dict[str, Any]], dict[str, Optional[list[dict[str, Any]]]]
        self.down: set[str] = set()
        self.raw: dict[str, bytes] = {}
        self.lag, self.asked, self.on_get = 0.0, [], None                                             # type: float, list[str], Any

    def pod(self, name: str, start: Optional[float] = 0, stop: Optional[float] = 86_400, *, bill: Any = None, **over: Any) -> dict[str, Any]:
        """``bill``: cents, or ``None`` for no usable billing answer."""
        self.pods[name] = {"simId": name, "simState": "up", "startedAt": iso(start), "stopAt": iso(stop), "simLocked": False, "simRestart": "NEVER",
                           "simHourly": 8.0, "simGpu": {"name": "SIM H200 SXM", "count": 1}, "simSpot": False, "simCloud": "secure", **over}
        self.bill(name, bill)
        return self.pods[name]

    def bill(self, name: str, cents: Optional[int], start: float = 0) -> None:
        self.rows[name] = None if cents is None else [{"simPod": name, "simHour": iso(start), "simAmount": cents / 100}]

    def get(self, url: str) -> P.Answer:
        kind, name = url.split("/")[-2:]
        kind = {"pods": "pod", "bills": "bill"}[kind]
        self.asked.append(kind)
        if self.on_get is not None:
            self.on_get(kind)
        if kind in self.down or (kind not in self.raw and (self.pods if kind == "pod" else self.rows).get(name) is None):
            raise P.ProviderUnavailable("the provider could not be asked: it answered with status 503")
        body = self.raw[kind] if kind in self.raw else json.dumps(self.pods[name] if kind == "pod" else {"simRows": self.rows[name]}).encode()
        return P.Answer(P.parse(body), self.now() - timedelta(seconds=self.lag))


def quote(pod: str = "podA", start: float = 0, *, volume: Optional[Mapping[str, Any]] = None, **over: Any) -> AllocationQuote:
    at: datetime = DAY + timedelta(seconds=start)
    return AllocationQuote.model_validate({**dict(
        simulated=True, provider="simulated Runpod", currency="USD", hourly_minor_units=800, storage_minor_units_per_hour=0,
        billing_increment_seconds=1, minimum_seconds=0, startup_minor_units=0, transfer_minor_units=0, shutdown_minor_units=0,
        commitment_minor_units=0, instance="one on-demand H200, secure cloud", evidence="invented for an offline test",
        allocation_id=f"{pod}@{at:%Y%m%dT%H%M%S.%fZ}", quoted_at=(DAY - timedelta(days=1)).isoformat(), valid_until=iso(30 * 86_400),
        stopped_minor_units_per_hour=0, other_minor_units=0, shutdown_latency_seconds=120, shutdown_latency_basis=GUARANTEED,
        volume=PersistentVolume(**{**dict(volume_id="vol1", size_gb=100, minor_units_per_month=0, billed_since=DAY), **(volume or {})}).model_dump(
            mode="json")), **over})


def supervised_quote(pod: str = "podA", start: float = 0, *, volume: Optional[Mapping[str, Any]] = None, **over: Any) -> SupervisedQuote:
    """The same for a shutdown that the researcher supervises; the volume is used by several phases unless ``volume`` says otherwise."""
    old = quote(pod, start).model_dump(mode="json", exclude={"version", "shutdown_latency_seconds", "shutdown_latency_basis", "volume"})
    v = quote(pod, start, volume={k: x for k, x in (volume or {}).items() if k != "used_by"}).volume
    return SupervisedQuote.model_validate({**old, "shutdown_arrangement": "scheduled by the provider, supervised by the researcher; no guaranteed delay",
                                           "shutdown_planning_seconds": 300, "volume": {**v.model_dump(mode="json"), "used_by": (volume or {}).get(  # type: ignore[union-attr]
                                               "used_by", "shared")}, **over})


def evidence(mount: Any, pod: str = "podA", start: float = 0, **over: Any) -> P.ProvisioningEvidence:
    return P.ProvisioningEvidence.model_validate({**dict(
        simulated=True, allocation_id=quote(pod, start).allocation_id, on_demand=True, image=IMAGE, data_center="SIM-DC-1", volume_id="vol1",
        mount=str(mount), seen_in="invented for an offline test", stated_by="nobody", stated_at=iso(start)), **over})


def supervise(w, pod: str = "podA", start: float = 0, stop: Optional[float] = None, *, at: Optional[float] = None, state: Optional[Mapping[str, Any]] = None,
              quoted: Optional[Mapping[str, Any]] = None, stated: Any = (), down: Any = (), own: Optional[str] = None) -> SimulatedRunpod:
    """:func:`rent` under the arrangement of TV-1-P5. ``stated``: changes of the provisioning evidence, or ``None`` for no evidence."""
    host = w.w.provider
    host.seconds = float(start if at is None else at)
    cloud = SimulatedRunpod(lambda: host.now())
    cloud.pod(pod, start, start + SUPERVISED_STOP if stop is None else stop, **{**PLACE, **(state or {})})
    cloud.down = set(down)
    e = None if stated is None else evidence(**{"mount": w.output.parent, "pod": pod, "start": start, **dict(stated)})
    w.inputs.monitor = P.RunpodMonitor(w.output, SUPERVISED, pod, cloud, host=host, device_free=lambda: host.device, own_pod=lambda: own or pod, provisioned=e)
    w.inputs.quote, w.inputs.provisioned, w.inputs.clock, w.cloud = supervised_quote(pod, start, **(quoted or {})), e, lambda: host.now(), cloud
    return cloud


def monitor(host: SimulatedProvider, cloud: SimulatedRunpod, pod: str, tmp, *, own: Optional[str] = None) -> P.RunpodMonitor:
    return P.RunpodMonitor(tmp, BINDING, pod, cloud, host=host, device_free=lambda: host.device, own_pod=lambda: own or pod)


def rent(w, pod: str = "podA", start: float = 0, stop: Optional[float] = None, *, at: Optional[float] = None, bill: Optional[int] = None,
         state: Optional[Mapping[str, Any]] = None, quoted: Optional[Mapping[str, Any]] = None, down: Any = (), own: Optional[str] = None) -> SimulatedRunpod:
    """Put the researcher of ``w`` (:class:`~.tv_researcher_world.ResearcherWorld`) on a Pod that began at ``start``; now is ``at``. Its shutdown
    is :data:`LATEST_STOP` after its beginning, or at ``stop``."""
    host = w.w.provider
    host.seconds = float(start if at is None else at)
    cloud = SimulatedRunpod(lambda: host.now())
    cloud.pod(pod, start, start + LATEST_STOP if stop is None else stop, bill=bill, **(state or {}))
    cloud.down = set(down)
    w.inputs.monitor, w.inputs.quote = monitor(host, cloud, pod, w.output, own=own), quote(pod, start, **(quoted or {}))
    w.inputs.clock = lambda: host.now()
    w.cloud = cloud
    return cloud
