"""TV-1-P7.2: the network volumes of a Pod as the published specification of the API v2 describes them. OFFLINE / SYNTHETIC: every answer is
invented and has the documented form; no provider was asked. The parser, the adapter, the workflow and the command are the production code.

The letters in the ids (A1, B5 ...) are those of the approved test list."""

from __future__ import annotations

import itertools
import json
from datetime import datetime, timedelta, timezone

import pytest

import test_tv_p4_workflow as T
import test_tv_p5_supervised as S
from selfcorr.errors import SafetyGateError
from selfcorr.testing import tv_execution_world as W
from selfcorr.testing import tv_researcher_command as C
from selfcorr.testing import tv_runpod_world as V
from selfcorr.validation.technical import monitor as M
from selfcorr.validation.technical import provider as P
from selfcorr.validation.technical import workflow as WF

base, gate, refused = T.base, T.gate, T.refused
TERMS = M.Terms(True, True)                            # those of a supervised quotation: no bill and no notices
CANARY = "canary-7f3e91"

DOCUMENTED = P.RunpodBinding.model_validate({
    "simulated": True, "evidence": "invented answers in the documented form", "verified_by": "nobody", "verified_at": V.DAY.isoformat(),
    "pod_url": "https://provider.invalid/v2/pods/{pod}", "credential_variable": "SIMULATED_PROVIDER_KEY", "authorization": "Simulated {credential}",
    "own_pod_variable": "SIMULATED_POD_ID", "pod_id": "id", "started_at": "startedAt", "shutdown_at": "stopAt", "hourly_cost": "cost", "gpu": "gpu.id",
    "gpu_count": "gpu.count", "statements": {
        "running": {"path": "status", "any_of": ["RUNNING"]}, "never_restarts": {"path": "restarts.policy", "any_of": ["NEVER"]},
        "unlocked": {"path": "locked", "any_of": [False]}, "secure_cloud": {"path": "cloud", "any_of": ["SECURE"]}},
    "ended": {"path": "status", "any_of": ["TERMINATED"]}, "data_center": "dataCenterId", "image": "image", "network_volumes": "mounts.network", "currency": "USD"})


def at(volume_id, path):
    return {"volumeId": volume_id, "path": path}


GOOD, OTHER = at("vol1", "/workspace"), at("vol-other", "/backup")
LEFT_OUT = object()


def answer(network=LEFT_OUT, pod="podA", start=0, stop=V.SUPERVISED_STOP, **over):
    """A Pod in the documented form; ``mounts`` replaces the whole object, ``network`` only its list."""
    x = {"id": pod, "status": "RUNNING", "cloud": "SECURE", "dataCenterId": "SIM-DC-1", "image": "registry.invalid/sim:test", "cost": 8.0, "locked": False,
         "startedAt": V.iso(start), "stopAt": V.iso(stop), "gpu": {"id": "NVIDIA H200", "count": 1}, "mounts": {} if network is LEFT_OUT else {"network": network},
         "restarts": {"policy": "NEVER", "max": None, "terminateOnExit": False, "count": 0, "lastExitCode": None}, **over}
    return {k: v for k, v in x.items() if v is not LEFT_OUT}


def judged(x, volume_id="vol1", mount="/workspace"):
    """What stands against this answer for that volume and path, from its bytes through the adapter."""
    s = P.understand(DOCUMENTED, "podA", P.Answer(P.parse(json.dumps(x).encode()), V.DAY), V.DAY)
    assert s.problems == ()                            # nothing else is wrong with it
    return P.evidence_problems(V.evidence(mount, volume_id=volume_id), s, DOCUMENTED, V.DAY)


# -- A: valid attachments ----------------------------------------------------------------------------------------------------------------------


FOUR = [GOOD, OTHER, at("v3", "/data"), at("v4", "/workspace2")]


@pytest.mark.parametrize("network", [[GOOD], [GOOD, OTHER], [OTHER, GOOD], FOUR, [at("v2", "/workspace2"), GOOD], [GOOD, at("V1", "/Workspace")]],
                         ids=["A1 one", "A2 first", "A3 last", "A4 four", "A6 similar prefix", "D8 another case"])
def test_the_volume_at_its_path_is_confirmed(network):
    assert judged(answer(network)) == []


def test_the_order_of_the_list_means_nothing():
    """A5: all 24 orders of a good list, and of one in which identifier and path are on different entries."""
    split = [at("vol1", "/backup"), at("vol-other", "/workspace"), *FOUR[2:]]
    orders = [list(x) for x in itertools.permutations(FOUR)]
    assert len(orders) == 24 and all(judged(answer(x)) == [] for x in orders)
    assert len({P.network_volumes(answer(x)).attachments for x in orders}) == 1
    said = {tuple(judged(answer(list(x)))) for x in itertools.permutations(split)}
    assert len(said) == 1 and said != {()}


def test_another_path_than_the_usual_one():
    """A7: the path is that of the evidence and never assumed."""
    assert judged(answer([at("vol1", "/mnt/research-1")]), mount="/mnt/research-1") == [] != judged(answer([GOOD]), mount="/mnt/research-1")


def test_other_fields_of_the_answer_do_not_matter():
    """A8: the entries are closed by their schema, the rest of the answer is not."""
    x = answer(mounts={"network": [GOOD], "somethingElse": {"path": "/root"}}, env={"A": "b"}, ports=["22/tcp"], name="any")
    assert judged(x) == []


# -- B, C and D: everything else refuses -----------------------------------------------------------------------------------------------------------


NONE, UNUSABLE = "names no network volume", "is not usable"
WRONG = {
    "B1 no mounts": (answer(mounts=LEFT_OUT), NONE), "B2 null mounts": (answer(mounts=None), "mounts is no object"),
    "B3 mounts is a list": (answer(mounts=[GOOD]), "mounts is no object"), "B3 mounts is text": (answer(mounts="network"), "mounts is no object"),
    "B4 no network": (answer(), NONE), "B5 null network": (answer(None), "mounts.network is no list"), "B6 empty": (answer([]), NONE),
    "B7 one object": (answer(GOOD), "mounts.network is no list"), "B7 object by index": (answer({"0": GOOD}), "mounts.network is no list"),
    "B8 text": (answer("vol1:/workspace"), "mounts.network is no list"), "B9 null entry": (answer([GOOD, None]), "an entry of mounts.network is no object"),
    "B9 text entry": (answer(["vol1"]), "an entry of mounts.network is no object"), "B9 list entry": (answer([["vol1", "/workspace"]]), "an entry of mounts.network is no object"),
    "B10 no volumeId": (answer([{"path": "/workspace"}]), "no usable volumeId"), "B11 no path": (answer([{"volumeId": "vol1"}]), "no usable absolute path"),
    **{f"B12-B14 volumeId {v!r}": (answer([at(v, "/workspace")]), "no usable volumeId") for v in (None, True, 7, 1.5, ["vol1"], {}, "", " ", "vol1 ", "vol/1", "vol1\n", "v" * 65)},
    **{f"B12-B14 path {v!r}": (answer([at("vol1", v)]), "no usable absolute path") for v in (None, True, 7, ["/workspace"], {}, "", " ")},
    "B15 five": (answer([*FOUR, at("v5", "/five")]), "more than 4 entries"), "B15 the fifth is the right one": (answer([*FOUR[1:], at("v5", "/five"), GOOD]), "more than 4 entries"),
    "B16 more properties": (answer([{**GOOD, "readOnly": False}]), "undocumented properties"),
    "B16 the older name beside it": (answer([{**GOOD, "networkVolumeId": "vol1"}]), "undocumented properties"),
    "C1 at another path": (answer([at("vol1", "/backup")]), "at another path"), "C2 another volume": (answer([at("vol-other", "/workspace")]), "another network volume at the path"),
    "C2 another case of the identifier": (answer([at("VOL1", "/workspace")]), "another network volume at the path"), "C4 absent": (answer([OTHER]), "neither the network volume nor the path"),
    "C5 the same twice": (answer([GOOD, GOOD]), "one volume more than once"), "C6 one volume, two paths": (answer([GOOD, at("vol1", "/backup")]), "one volume more than once"),
    "C6 of another volume": (answer([GOOD, OTHER, at("vol-other", "/b2")]), "one volume more than once"),
    "C7 one path, two volumes": (answer([GOOD, at("vol-other", "/workspace")]), "one path more than once"),
    "C7 of other volumes": (answer([GOOD, OTHER, at("v3", "/backup")]), "one path more than once"),
    "C8 a wrong entry beside it": (answer([GOOD, {"volumeId": "vol-other"}]), "no usable absolute path"), "C8 before it": (answer([7, GOOD]), "is no object"),
    "C10 another name says otherwise": (answer([GOOD], networkVolumeId="vol-other"), "names a network volume that mounts.network does not have"),
    "C10 an object says otherwise": (answer([GOOD], networkVolume={"id": "vol-other"}), "names a network volume that mounts.network does not have"),
    "C10 something unreadable": (answer([GOOD], networkVolumeId=["vol1"]), "names a network volume that mounts.network does not have"),
    **{f"C11 {n} beside a single name": (answer(**over, networkVolumeId="vol1", networkVolume={"id": "vol1"}), said) for n, over, said in (
        ("no mounts", dict(mounts=LEFT_OUT), "does not have"), ("no list", {}, "does not have"), ("null", dict(network=None), "is no list"), ("an empty list", dict(network=[]), "does not have"),
        ("another path", dict(network=[at("vol1", "/backup")]), "at another path"), ("a wrong entry", dict(network=[GOOD, {}]), "no usable volumeId"))},
    **{f"D1-D7 path {v!r}": (answer([at("vol1", v)]), "no usable absolute path") for v in (
        "workspace", "./workspace", "~/workspace", "/workspace/..", "/x/../workspace", "/./workspace", "/workspace/.", "/workspace/", "//workspace", "/x//workspace", "/",
        "C:\\workspace", "C:/workspace", "\\workspace", "/work\\space", "/workspace\x00", "/workspace\n", "/work space", " /workspace", "/workspace\x7f", "/work\u200bspace", "/w\u00f6rk")},
    "D2 traversal of another entry": (answer([GOOD, at("vol-other", "/x/../workspace")]), "no usable absolute path"),
    "D4 a mount inside": (answer([GOOD, at("vol-other", "/workspace/cache")]), "inside another one"), "D4 a mount around": (answer([at("vol-other", "/a"), at("v3", "/a/b/c"), GOOD]), "inside another one"),
    "D8 another case": (answer([at("vol1", "/Workspace")]), "at another path"),
}


@pytest.mark.parametrize("name", list(WRONG))
def test_everything_else_confirms_nothing(name):
    x, said = WRONG[name]
    got = judged(x)
    assert got and any(said in p for p in got), got
    if isinstance((x.get("mounts") or {}), dict) and isinstance((x.get("mounts") or {}).get("network"), list):          # and in every order
        turned = json.loads(json.dumps(x))
        turned["mounts"]["network"].reverse()
        assert ("more than 4" in said) or judged(turned) == got
    text = "; ".join(got)
    assert not any(v in text for v in ("vol1", "vol-other", "/workspace", "/backup")), text


def test_identifier_and_path_on_different_entries_confirm_nothing():
    """C3: the example of the approved requirement. Both facts are wrong, and both are said."""
    got = judged(answer([at("vol1", "/backup"), at("vol-other", "/workspace")]))
    assert len(got) == 2 and "at another path" in got[0] and "another network volume" in got[1]


def test_no_answer_makes_the_reader_fail():
    """Whatever stands there, the rest of the answer stays usable for accounting and shutdown."""
    for x in (None, [], "x", 7, {"mounts": {"network": [[[]], {"volumeId": {"a": []}, "path": [{}]}]}}, {"mounts": {"network": [{}] * 1000}}):
        v = P.network_volumes(x)
        assert v.attachments == () and v.state in ("none", "invalid") and len(v.form["entries"]) <= P.MOST_VOLUMES


# -- the binding: NV9 -------------------------------------------------------------------------------------------------------------------------------


def real(**change):
    """A binding that claims to be real. It exists in this test only."""
    return {**DOCUMENTED.model_dump(mode="json"), "simulated": False, **change}


@pytest.mark.parametrize("change, good", [({}, True), ({"network_volumes": None}, False), ({"network_volumes": None, "volume_id": "networkVolumeId"}, False), ({"network_volumes": LEFT_OUT}, False)],
                         ids=["stated", "switched off", "a single name instead", "left out"])
def test_a_real_binding_without_the_list_is_never_loaded(monkeypatch, tmp_path, change, good):
    """C13 and E9."""
    import yaml

    file = tmp_path / "b.yaml"
    file.write_text(yaml.safe_dump({"format": "tv-provider-binding/1", "binding": {k: v for k, v in real(**change).items() if v is not LEFT_OUT}}), encoding="utf-8")
    assert P.load_binding() is None and P.load_documented().network_volumes == "mounts.network"                     # the reviewed file
    monkeypatch.setattr(P, "BINDING_FILE", file)
    binding = P.RunpodBinding.model_validate({k: v for k, v in real(**change).items() if v is not LEFT_OUT})
    m = P.RunpodMonitor(tmp_path, binding, "podA")
    if good:
        assert P.load_binding() == binding and P.reviewed(m)
        return
    for call in (P.load_binding, lambda: WF.tv1_inputs(pod="podA")):
        with pytest.raises(SafetyGateError, match="network volumes are read from mounts.network"):
            call()
    assert not P.reviewed(m)
    s = P.understand(binding, "podA", P.Answer(answer([GOOD], networkVolumeId="vol1"), V.DAY), V.DAY)                   # and by itself, if it came here in another way
    assert P.NOT_READ in P.evidence_problems(V.evidence("/workspace", simulated=False), s, binding, V.DAY)


@pytest.mark.parametrize("value", ["mounts.network.0", "mounts", "networkVolumeId", "", True, ["mounts.network"]])
def test_no_other_place_can_be_named(value):
    with pytest.raises(ValueError):
        P.RunpodBinding.model_validate({**DOCUMENTED.model_dump(mode="json"), "network_volumes": value})


def test_without_the_reviewed_binding_nothing_is_asked(monkeypatch):
    monkeypatch.setattr(P.HttpsTransport, "get", lambda *a: pytest.fail("the provider was asked"))
    with pytest.raises(SafetyGateError, match="no reviewed binding"):
        WF.tv1_inputs(pod="podA")


def watch(tmp_path, x, binding=DOCUMENTED, **over):
    host = W.SimulatedProvider()
    cloud = V.SimulatedRunpod(host.now)
    cloud.pods["podA"] = x
    return P.RunpodMonitor(tmp_path, binding, "podA", cloud, host=host, device_free=lambda: 1 << 40, own_pod=lambda: "podA", **{"provisioned": V.evidence("/workspace"), **over}), cloud, host


def test_without_evidence_no_volume_is_confirmed(tmp_path):
    """Also where the provider itself says that the Pod is on demand."""
    said = P.RunpodBinding.model_validate({**DOCUMENTED.model_dump(mode="json"), "statements": {**DOCUMENTED.model_dump(mode="json")["statements"], "on_demand": {"path": "locked", "any_of": [False]}}})
    m, _, _ = watch(tmp_path, answer([GOOD]), said, provisioned=None)
    assert M.observe(m).against(TERMS) == [P.NO_VOLUME_STATED]
    assert M.observe(watch(tmp_path, answer([GOOD]), provisioned=None)[0]).against(TERMS) == [P.NOT_ON_DEMAND, P.NO_VOLUME_STATED]


def test_a_single_name_can_only_refuse_beside_the_list(tmp_path):
    """C10 and C11 with a binding that names both: each has to agree, and none replaces the other."""
    both = P.RunpodBinding.model_validate({**DOCUMENTED.model_dump(mode="json"), "volume_id": "networkVolumeId"})
    look = lambda x: M.observe(watch(tmp_path, x, both)[0]).against(TERMS)  # noqa: E731
    assert look(answer([GOOD], networkVolumeId="vol1")) == []
    assert "another network volume than" in "; ".join(look(answer([GOOD], networkVolumeId="vol-other")))
    assert "at another path" in "; ".join(look(answer([at("vol1", "/backup")], networkVolumeId="vol1")))
    assert look(answer([GOOD])) == ["the provider names another network volume than the provisioning evidence, or none"]


def test_every_look_judges_the_volumes_again(tmp_path):
    """NV4 and NV7 at the monitor: nothing is remembered in either direction."""
    m, cloud, host = watch(tmp_path, answer([GOOD, OTHER]))
    for network, sound in (([GOOD, OTHER], True), ([OTHER, GOOD], True), ([OTHER], False), ([GOOD], True), ([], False), ([GOOD, OTHER], True)):
        cloud.pods["podA"]["mounts"]["network"] = network
        host.seconds += 5
        seen = M.observe(m)
        assert (seen.against(TERMS) == []) is sound and seen.known("allocated_seconds") == host.seconds and seen.lifecycle.shutdown_at is not None


# -- E: the supervised way -----------------------------------------------------------------------------------------------------------------------------


class Desk(S.Desk):
    """The desk of TV-1-P5 with a provider that answers in the documented form. The evidence names the directory of the world as a path of a
    container has to be written, so the same places pass the local checks on Windows and on Linux."""

    def on(self, pod="podA", start=0, stop=None, network=None, answers=None, stated=None, **kw):
        self.w = C.world(self.root, base=self.base, supervised=True, primary=None, shared=1000)
        there = self.w.output.parent.resolve()
        self.path = "/" + there.relative_to(there.anchor).as_posix()
        self.cloud, self.host = V.supervise(self.w, pod, start, stop, stated={"mount": self.path, **(stated or {})}, **kw), self.w.w.provider
        self.w.inputs.monitor.binding = DOCUMENTED
        self.network = [OTHER, at("vol1", self.path)] if network is None else network(self.path)
        self.cloud.pods[pod] = answer(self.network, pod, start, start + V.SUPERVISED_STOP if stop is None else stop, **(answers or {}))
        return self


@pytest.fixture
def desk(base, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)                        # a path without a drive is one of the current drive
    return Desk(base, tmp_path, capsys)


def test_the_right_volume_reaches_the_loading(desk, gate):
    """E1."""
    assert desk.on().run()[0] == "loading" and set(desk.cloud.asked) == {"pod"}


BLOCKED = {
    "missing": (lambda p: [], NONE), "wrong path": (lambda p: [at("vol1", "/backup")], "at another path"), "wrong volume": (lambda p: [at("vol-other", p)], "another network volume at the path"),
    "different entries": (lambda p: [at("vol1", "/backup"), at("vol-other", p)], "at another path"), "twice": (lambda p: [at("vol1", p), at("vol1", "/backup")], "one volume more than once"),
    "inside": (lambda p: [at("vol1", p), at("vol-other", p + "/x")], "inside another one"), "null": (lambda p: None, "is no list"), "wrong entry": (lambda p: [at("vol1", p), {}], "no usable volumeId")}


@pytest.mark.parametrize("name", list(BLOCKED))
def test_a_wrong_attachment_is_refused_and_still_charged(desk, gate, name):
    """E2 and E10: refused before anything is loaded, and the time of the machine is written down all the same."""
    network, said = BLOCKED[name]
    file = desk.on().prepare()
    text = refused(desk.on(at=60, network=network), said, manifest=file)
    assert "vol-other" not in text and "/backup" not in text
    assert desk.liabilities.seconds(S.ACCOUNT, V.DAY + timedelta(seconds=60)) == 60


def test_quotation_and_evidence_name_one_volume(desk, gate):
    """C12: the provider agrees with the evidence, the quotation does not."""
    refused(desk.on(stated={"volume_id": "vol2"}, network=lambda p: [at("vol2", p)]), "evidence and quotation name different volumes")


def test_the_local_place_is_still_judged(desk, gate):
    """NV3: an attachment that the provider confirms does not say where the outputs lie on this machine."""
    text = refused(desk.on(stated={"mount": "/elsewhere-p72"}, network=lambda p: [at("vol1", "/elsewhere-p72")]), "does not lie on the volume of the evidence")
    assert "provider mounts" not in text and "provider names" not in text


CHANGES = {"moved": lambda d: [at("vol1", "/backup")], "replaced": lambda d: [at("vol-other", d.path)], "removed": lambda d: [], "damaged": lambda d: None}


@pytest.mark.parametrize("change", list(CHANGES))
@pytest.mark.parametrize("n", [1, 2, 3, 4], ids=["admission", "session", "reservation", "loading"])
def test_a_volume_that_changes_before_the_loading_refuses(desk, gate, n, change):
    """E3 and E4: the n-th look of the request is the first one that shows it."""
    count, file = [0], desk.on().prepare()
    desk.on(at=10)

    def on(kind):
        count[0] += 1
        if count[0] == n:
            desk.cloud.pods["podA"]["mounts"]["network"] = CHANGES[change](desk)

    desk.cloud.on_get = on
    code, text = desk.run(file)
    assert code == 2 and "network volume" in text and count[0] >= n, text


@pytest.mark.parametrize("change", ["moved", "removed"])
def test_a_volume_that_changes_while_work_runs_ends_it(needs_models, desk, monkeypatch, change):
    """E3, E4 and E10: the guard stops, the operation stays charged, and the account of the machine can be completed with the damaged answer."""
    file = desk.on().prepare()
    desk.on(at=0)
    real_during, seen = M.OperationGuard.during, [0]

    def during(self, *a, **k):
        if seen[0] == 3:
            desk.host.seconds += 5
            desk.cloud.pods["podA"]["mounts"]["network"] = CHANGES[change](desk)
        seen[0] += 1
        return real_during(self, *a, **k)

    monkeypatch.setattr(M.OperationGuard, "during", during)
    code, text = desk.run(file)
    assert code == 1 and "network volume" in text and seen[0] == 4 and "failed: resource_ceiling" in text, text[-1500:]
    desk.cloud.pods["podA"] |= {"status": "TERMINATED"}
    desk.host.seconds = 500
    code, text = desk("reconcile", "--account", S.ACCOUNT, "--report", "x", "--ended-at", V.iso(400), "--released-at", V.iso(400), "--billed-minor-units", "95", "--final")
    assert code == 0 and "podA" not in S.told(text)["outstanding"], text


@pytest.mark.parametrize("network", [None, [], [7], {"a": 1}])
def test_a_damaged_list_hides_no_running_machine(desk, gate, network):
    """E10: price, time and shutdown of a machine are known whatever its list of volumes says."""
    desk.on(at=60, network=lambda p: network)
    refused(desk, "network volume")
    desk.on(at=500, network=lambda p: network)("reconcile", "--account", S.ACCOUNT, "--report", "x")
    assert desk.liabilities.machines[S.ACCOUNT].observed_seconds == 500
    seen = M.observe(desk.w.inputs.monitor)
    assert seen.readings.external_shutdown_armed is True and seen.known("seconds_until_shutdown") == 1900 and seen.lifecycle.hourly_minor_units == 800


def test_another_order_at_every_look_changes_nothing(needs_models, desk):
    """E5: a complete run while the provider turns its list round before each answer."""
    file, looks = desk.on().prepare(), [0]
    desk.on(at=10)

    def on(kind):
        looks[0] += 1
        desk.cloud.pods["podA"]["mounts"]["network"].reverse()

    desk.cloud.on_get = on
    code, text = desk.run(file)
    assert code == 0 and '"stopped": null' in text and looks[0] > 10, text[-1500:]


@pytest.mark.parametrize("answers, said", [
    ({"id": "podB"}, "not about the Pod"), ({"restarts": {"policy": "ALWAYS"}}, "started again automatically"), ({"restarts": {"policy": "ON_FAILURE"}}, "started again automatically"),
    ({"restarts": {"max": None}}, "started again automatically"), ({"stopAt": None}, "no shutdown is scheduled"), ({"locked": True}, "is locked"), ({"cloud": "COMMUNITY"}, "secure cloud"),
    ({"gpu": {"id": "NVIDIA H200", "count": 2}}, "exactly one H200"), ({"gpu": {"id": "NVIDIA H100", "count": 1}}, "exactly one H200"), ({"dataCenterId": "SIM-DC-2"}, "another data center"),
    ({"image": "registry.invalid/other:test"}, "another image"), ({"stopAt": V.iso(2401)}, "gpu_seconds: 2701")])
def test_a_right_volume_excuses_nothing_else(desk, gate, answers, said):
    """E6 and E8."""
    file = desk.on(at=30).prepare()
    refused(desk.on(at=30, answers=answers), said, manifest=file)


def test_an_old_answer_confirms_nothing(desk, gate):
    """E7."""
    file = desk.on(at=100).prepare()
    desk.on(at=100).cloud.lag = P.STALE_SECONDS + 1
    refused(desk, "is stale", manifest=file)


# -- F: the look for a person ---------------------------------------------------------------------------------------------------------------------------


def inspect(monkeypatch, tmp_path, capsys, x, pod="podA"):
    """(exit code, everything printed, the written report or ``None``) of the real command with this answer."""
    tv, now = C.command(None).__globals__, datetime.now(timezone.utc)

    class Once:
        def get(self, url):
            return P.Answer(P.parse(json.dumps(x).encode()), now)

    monkeypatch.setitem(tv, "_transport", lambda mapping: Once())
    capsys.readouterr()
    code = tv["main"](["inspect-provider", "--pod", pod, "--out", str(tmp_path / "o")])
    got, file = capsys.readouterr(), tmp_path / "o" / "provider.json"
    return code, got.out + got.err, json.loads(file.read_text(encoding="utf-8")) if file.is_file() else None


@pytest.mark.parametrize("x, state, count, problem", [
    (answer([GOOD]), "valid", 1, None), (answer(FOUR), "valid", 4, None), (answer([GOOD], gpu=LEFT_OUT), "valid", 1, None),
    (answer([]), "none", 0, None), (answer(), "none", None, None), (answer(mounts=LEFT_OUT), "none", None, None),
    (answer(None), "invalid", None, "is no list"), (answer([GOOD, {"volumeId": 7}]), "invalid", 2, "no usable volumeId"), (answer([GOOD, GOOD]), "invalid", 2, "more than once"),
    (answer([GOOD] * 9), "invalid", 9, "more than 4"), (answer([GOOD], networkVolumeId="vol-other"), "invalid", 1, "another field")],
    ids=["F1", "F5", "F2 CPU Pod", "F3 empty", "F3 no list", "F3 no mounts", "F4 null", "F4 entry", "F4 twice", "F4 nine", "F4 contradiction"])
def test_an_inspection_reports_the_form_and_no_value(monkeypatch, tmp_path, capsys, x, state, count, problem):
    code, text, r = inspect(monkeypatch, tmp_path, capsys, x)
    v = r["network_volumes"]
    assert code == 0 and (v["path"], v["state"], v["count"]) == ("mounts.network", state, count) and r["permits"] == [] and P.load_binding() is None
    assert v["problems"] == [] if problem is None else any(problem in p for p in v["problems"])
    assert len(v["entries"]) == min(count or 0, 4)
    if state == "valid":
        assert all(e == {"kind": "object", "volumeId": "text", "path": "text", "volumeId_usable": True, "path_usable": True, "undocumented_properties": 0} for e in v["entries"])
    assert not any(s in text + json.dumps(r) for s in ("vol1", "vol-other", "/workspace", "/backup"))


def test_the_kinds_of_a_damaged_list_are_told(monkeypatch, tmp_path, capsys):
    _, _, r = inspect(monkeypatch, tmp_path, capsys, answer([{"path": None, CANARY: 1}, "x"]))
    assert r["network_volumes"]["mounts"] == "object" and r["network_volumes"]["network"] == "list" and r["network_volumes"]["entries"] == [
        {"kind": "object", "volumeId": "missing", "path": "null", "volumeId_usable": False, "path_usable": False, "undocumented_properties": 1},
        {"kind": "text", "volumeId": "missing", "path": "missing", "volumeId_usable": False, "path_usable": False, "undocumented_properties": 0}]


def test_an_inspection_of_another_pod_says_nothing(monkeypatch, tmp_path, capsys):
    """F6: another Pod is refused as a whole; without a name only the form is told."""
    code, text, r = inspect(monkeypatch, tmp_path, capsys, answer([GOOD], pod="podB"))
    assert code == 2 and r is None and "not about the Pod" in text and "podB" not in text and "network" not in text
    code, text, r = inspect(monkeypatch, tmp_path, capsys, answer([GOOD, at(7, "/a/")], id=LEFT_OUT))
    assert [(e["volumeId"], e["volumeId_usable"], e["path_usable"]) for e in r["network_volumes"]["entries"]] == [("text", None, None), ("number", None, None)]
    assert code == 1 and r["network_volumes"]["state"] is None and r["network_volumes"]["problems"] is None and r["network_volumes"]["count"] == 2


@pytest.mark.parametrize("network", [[at(CANARY, "/" + CANARY)], [at(CANARY, CANARY)], [{**GOOD, CANARY: CANARY}], CANARY, {CANARY: CANARY}, [CANARY], [at(CANARY, "/a"), at(CANARY, "/b")]],
                         ids=["valid", "bad path", "property", "text", "object", "text entry", "twice"])
def test_nothing_sensitive_is_ever_repeated(monkeypatch, tmp_path, capsys, network):
    """F7 and F8: invented canaries in unrelated fields and in the list itself; report, output, exceptions and refusals."""
    x = answer(network, env={"HF_TOKEN": CANARY, CANARY: "x"}, name=CANARY, sshKey=CANARY, registryAuth={"password": CANARY}, networkVolume={"id": CANARY}, headers={"Authorization": f"Bearer {CANARY}"})
    code, text, r = inspect(monkeypatch, tmp_path, capsys, x)
    assert code == 0 and CANARY not in text + json.dumps(r)
    assert not any(CANARY.encode() in p.read_bytes() for p in (tmp_path / "o").rglob("*") if p.is_file())
    m, cloud, _ = watch(tmp_path, x)
    seen = M.observe(m)
    assert seen.against(TERMS) and CANARY not in repr(seen)
    cloud.pods["podA"]["id"] = CANARY
    assert "not about the Pod" in repr(M.observe(m)) and CANARY not in repr(M.observe(m))


# -- a persistent volume disk beside network volumes: T2 of the first review -----------------------------------------------------------------------------------


DISK, CONFLICT = {"size": 20, "path": "/local"}, "mounts.persistent is present beside network volumes"
BESIDE = {"a disk": DISK, "a disk at the same path": {"size": 20, "path": "/workspace"}, "an empty object": {}, "null": None, "false": False, "true": True, "zero": 0, "a number": 20,
          "empty text": "", "text": "20GB", "an empty list": [], "a list": [DISK], "an object without its fields": {"size": None}}


def with_disk(network, persistent, **over):
    return answer(mounts={"network": network, "persistent": persistent}, **over)


@pytest.mark.parametrize("network", [[GOOD], [OTHER, GOOD], FOUR], ids=["one", "two", "four"])
@pytest.mark.parametrize("what", list(BESIDE))
def test_a_persistent_field_beside_a_right_volume_refuses(what, network):
    """Absent is the only form that says "no disk"; ``null`` is present and shows nothing."""
    assert judged(answer(network)) == []
    got = judged(with_disk(network, BESIDE[what]))
    assert len(got) == 1 and CONFLICT in got[0]


@pytest.mark.parametrize("more", [{"other": {"path": "/x"}}, {"shared": [DISK]}, {"persistentNote": DISK}, {"other": None}])
def test_other_kinds_of_mounts_are_no_conflict(more):
    """Only the documented field is judged, and nothing outside ``mounts`` that has its name."""
    assert judged(answer(mounts={"network": [GOOD], **more}, persistent=DISK, volumeInGb=20)) == []


@pytest.mark.parametrize("mounts, state, kind", [
    ({"persistent": DISK}, "none", "object"), ({"persistent": DISK, "network": []}, "none", "object"), ({"persistent": None}, "none", "null"), ({"persistent": 7}, "none", "number"),
    ({"persistent": DISK, "network": [GOOD]}, "invalid", "object"), ({"persistent": None, "network": [GOOD]}, "invalid", "null"), ({"persistent": False, "network": [GOOD]}, "invalid", "truth value"),
    ({"network": [GOOD]}, "valid", "missing")])
def test_an_inspection_tells_a_disk_and_opens_nothing(monkeypatch, tmp_path, capsys, mounts, state, kind):
    code, text, r = inspect(monkeypatch, tmp_path, capsys, answer(mounts=mounts))
    v = r["network_volumes"]
    assert code == 0 and (v["state"], v["persistent"], r["permits"]) == (state, kind, []) and any(CONFLICT in x for x in v["problems"]) is (state == "invalid")
    assert not any(s in text for s in ("/local", "/workspace", "vol1"))
    assert (judged(answer(mounts=mounts)) == []) is (state == "valid")                # a Pod with a disk only is described and never confirmed


def test_a_conflict_repeats_nothing_of_the_disk(monkeypatch, tmp_path, capsys):
    x = with_disk([GOOD], {"size": CANARY, "path": "/" + CANARY, CANARY: {"key": CANARY}})
    code, text, r = inspect(monkeypatch, tmp_path, capsys, x)
    assert code == 0 and r["network_volumes"]["state"] == "invalid" and CANARY not in text + json.dumps(r)
    seen = M.observe(watch(tmp_path, x)[0])
    assert any(CONFLICT in p for p in seen.against(TERMS)) and CANARY not in repr(seen)


def test_a_disk_that_appears_is_seen_at_the_next_look(tmp_path):
    m, cloud, host = watch(tmp_path, answer([GOOD]))
    assert M.observe(m).against(TERMS) == []
    for value in (DISK, None, {}):
        cloud.pods["podA"]["mounts"]["persistent"] = value
        host.seconds += 5
        seen = M.observe(m)
        assert len(seen.against(TERMS)) == 1 and CONFLICT in seen.against(TERMS)[0]
        assert seen.known("allocated_seconds") == host.seconds and seen.readings.external_shutdown_armed is True and seen.lifecycle.hourly_minor_units == 800
    del cloud.pods["podA"]["mounts"]["persistent"]
    assert M.observe(m).against(TERMS) == []


@pytest.mark.parametrize("n", [1, 2, 3, 4], ids=["admission", "session", "reservation", "loading"])
def test_a_disk_that_appears_before_the_loading_refuses_and_is_charged(desk, gate, n):
    count, file = [0], desk.on().prepare()
    desk.on(at=60)

    def on(kind):
        count[0] += 1
        if count[0] == n:
            desk.cloud.pods["podA"]["mounts"]["persistent"] = DISK

    desk.cloud.on_get = on
    code, text = desk.run(file)
    assert code == 2 and CONFLICT in text and "/local" not in text, text
    assert desk.liabilities.seconds(S.ACCOUNT, V.DAY + timedelta(seconds=60)) == 60


def test_a_disk_that_appears_while_work_runs_ends_it(needs_models, desk, monkeypatch):
    """The operation stays charged, and the account is completed from the contradictory answer."""
    file = desk.on().prepare()
    desk.on(at=0)
    real_during, seen = M.OperationGuard.during, [0]

    def during(self, *a, **k):
        if seen[0] == 3:
            desk.host.seconds += 5
            desk.cloud.pods["podA"]["mounts"]["persistent"] = DISK
        seen[0] += 1
        return real_during(self, *a, **k)

    monkeypatch.setattr(M.OperationGuard, "during", during)
    code, text = desk.run(file)
    assert code == 1 and CONFLICT in text and seen[0] == 4 and "failed: resource_ceiling" in text, text[-1500:]
    desk.cloud.pods["podA"] |= {"status": "TERMINATED"}
    desk.host.seconds = 500
    code, text = desk("reconcile", "--account", S.ACCOUNT, "--report", "x", "--ended-at", V.iso(400), "--released-at", V.iso(400), "--billed-minor-units", "95", "--final")
    assert code == 0 and "podA" not in S.told(text)["outstanding"], text
