"""TV-1-P7: build, verification, publication and SSH start of the TV-1 image. OFFLINE / SIMULATED: no Docker, no registry, no runner, no SSH daemon. The helper
programs are the real ones; what they ask is answered by ``Runner``, a small model of Docker, a registry and an SSH server. That GitHub, Docker, OpenSSH
and GHCR behave like this model is shown only by a real dispatch."""

from __future__ import annotations

import ast
import base64
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "containers" / "tv1-h200"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"tv1_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


B, SSH, V = _load("build_image"), _load("start_ssh"), _load("verify_image")
COMMIT, TOKEN = "3f" * 20, "ghs_" + "S1mulated" * 4
BASE = "sha256:" + hashlib.sha256(b"simulated base").hexdigest()
KEY = "ssh-ed25519 " + base64.b64encode(b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20" + bytes(range(32))).decode()
SPEC = yaml.safe_load((ROOT / "configs/validation/tv_environment_v2.yaml").read_text(encoding="utf-8"))
sha = lambda b: "sha256:" + hashlib.sha256(b).hexdigest()  # noqa: E731


def dispatch(operation="build-and-verify", **change):
    e = {"GITHUB_EVENT_NAME": "workflow_dispatch", "GITHUB_REPOSITORY": "RastinAghighi/Self-Correction-Interpretability", "GITHUB_SERVER_URL": "https://github.com",
         "GITHUB_REF": "refs/heads/activations", "GITHUB_SHA": COMMIT, "GITHUB_RUN_ID": "77", "GITHUB_RUN_ATTEMPT": "1", "GITHUB_ACTOR": "someone",
         "TV1_OPERATION": operation, "TV1_SOURCE_COMMIT": COMMIT,
         "TV1_CONFIRMATION": f"PUBLISH ghcr.io/rastinaghighi/self-correction-tv1-h200 FROM {COMMIT}" if "publish" in operation else ""}
    return {**e, **change}


def software(**change):
    """A complete result of verify_image.py. The versions are written out, not taken from the program."""
    packages = {"torch": "2.14.0+cu130", "transformers": "5.20.2", "tokenizers": "0.23.3", "safetensors": "0.8.0", "numpy": "2.5.5"}
    return {"document": "tv-image-software/1", "passed": True, "problems": [], "specification_sha256": "5e" * 32,
            "software": {"os": "ubuntu 24.04", "machine": "x86_64", "python": "3.12.3", "cuda_runtime": "13.0"}, "installed": packages,
            "resolved_dependencies": sorted([*(f"{k}=={v}" for k, v in packages.items()), "cuda_bindings==13.1.0", "pip==24.0", "pydantic==2.14.3", "pyyaml==6.0.3"]),
            "not_in_the_lock": ["cuda-bindings==13.1.0", "pip==24.0"], "system_packages": ["git=1:2.43", "openssh-server=1:9.6p1", "python3.12=3.12.3"],
            "not_judged_here": ["driver", "driver_cuda", "accelerator", "compute_capability", "bf16", "device memory"], **change}


SAID = "".join(f"{k}={v}\n" for k, v in B.LOGIN_EXPECTED.items())


class Runner:
    """Docker, registry and SSH in one object. ``set`` changes one answer; ``log`` has every command and its input."""

    def __init__(self, work, **set):
        self.work, self.set, self.log, self.pushed, self.running = work, set, [], None, False
        config = sha(json.dumps({"simulated": "configuration"}).encode())
        self.manifest = json.dumps({"schemaVersion": 2, "config": {"digest": config}}).encode()
        self.image = sha(self.manifest) if set.get("store") == "containerd" else config             # what Docker calls the id of an image

    def free(self, path):
        return self.set.get("free", 40 * 2**30)

    def sleep(self, _):
        pass

    def did(self, *start):
        return [a for a, _ in self.log if a[:len(start)] == start]

    def raw(self, *argv):
        self.log.append((argv, None))
        assert argv[:5] == ("docker", "buildx", "imagetools", "inspect", "--raw") and self.pushed
        return self.set.get("inner", self.manifest) if "@" in argv[5] else self.set.get("registry", self.manifest)

    def run(self, *argv, input=None, show=False):
        self.log.append((argv, input))
        out = self.answer(argv, input)
        code, stdout, stderr = out if isinstance(out, tuple) else (0, out or "", "")
        return subprocess.CompletedProcess(argv, code, stdout, stderr)

    def answer(self, a, input):
        s = self.set
        if a[0] == "git":
            return s.get("head", COMMIT) if a[3] == "rev-parse" else s.get("status", "")
        if a[0] == "ssh-keygen":
            f = Path(a[a.index("-f") + 1])
            f.write_text("simulated"), f.with_name(f.name + ".pub").write_text(f"{KEY} {f.name}\n")
            return ""
        if a[0] == "ssh":
            return self.login(a, input)
        assert a[0] == "docker", a
        what = a[1] if a[1] != "image" else "image " + a[2]
        if what in s.get("fails", {}):
            return s["fails"][what]
        if what == "image inspect":
            base, named = "@" in a[3], a[3] == f"tv1-local:{COMMIT}-77" and self.did("docker", "build")
            assert base or named or a[3] == self.image                 # by the name of this run, or by its id
            labels = {"org.opencontainers.image.revision": s.get("label", COMMIT)}
            return json.dumps([{"Id": "sha256:" + "b1" * 32 if base else self.image, "Os": "linux", "Architecture": s.get("arch", "amd64"), "Size": 9,
                                "RepoDigests": [f"ubuntu@{s.get('base', BASE)}"] if base else [f"{B.IMAGE}@{s.get('stated', sha(s.get('registry', self.manifest)))}"] if self.pushed else [],
                                "Config": {"Labels": labels, "Entrypoint": None, "Cmd": s.get("cmd", ["/usr/bin/python3.12", "-I", "/opt/tv1/start_ssh.py"])}}])
        if what == "run" and "--detach" not in a:
            if "/repository/containers/tv1-h200/verify_image.py" in a:
                got = software(**s.get("software", {}))
                return (0 if got["passed"] else 1, "a warning\n" + json.dumps(got) + "\n", "")
            return s.get("malformed" if "-e" in a else "keyless", (64, "", "REFUSED: ... No SSH daemon was started."))
        if what == "push":
            self.pushed = a[2]
        return {"info": "/var/lib/docker\n28.0\noverlay2\n", "port": "127.0.0.1:49153\n", "top": s.get("top", "PID COMMAND\n1 sshd: /usr/sbin/sshd -D [listener]\n"),
                "exec": s.get("effective", "\n".join(f"{k} {v}" for k, v in {**B.EFFECTIVE, "permitrootlogin": "without-password"}.items())),
                "inspect": s.get("exit", "0\n")}.get(what, "")

    def login(self, a, input):
        s, denied = self.set, (255, "", "root@127.0.0.1: Permission denied (publickey).")
        if "PubkeyAuthentication=no" in a:
            return s.get("password", denied)
        if a[a.index("-i") + 1].endswith("stranger"):
            return s.get("stranger", denied)
        if input:
            assert input == B.LOGIN and a[-1] == "root@127.0.0.1"          # the reviewed text, to a shell and not to a command
            if "shell_says" in s:
                return 0, s["shell_says"], ""
            return s.get("shell_exit", 0), "\n".join(f"{k}={v}" for k, v in {**B.LOGIN_EXPECTED, **s.get("session", {})}.items() if v is not None), ""
        if a[-1].startswith("command"):
            return s.get("command_exit", 0), "/opt/venv/bin/python\n", ""
        return s.get("registered", "")


@pytest.fixture
def desk(tmp_path):
    """A checkout with a reviewed base image, and one operation on it."""
    root = tmp_path / "r"
    for name, folder in B.CONTEXT.items():
        (root / folder).mkdir(parents=True, exist_ok=True)
        (root / folder / name).write_bytes((ROOT / folder / name).read_bytes().replace(b"\r\n", b"\n"))
    record = {"format": "tv-base-image/1", "image": "docker.io/library/ubuntu:24.04", "digest": BASE, "reviewed": {"by": "x", "at": "y", "seen_in": "z"}}
    (root / "containers/tv1-h200/base_image.json").write_text(json.dumps(record))

    class Desk:
        def __init__(self):
            self.root, self.work = root, tmp_path / "w"

        def operation(self, environ, host=None, **set):
            self.host = host or Runner(self.work, **set)
            return B.Operation(self.work, environ, self.host, root)

        def evidence(self):
            return json.loads((self.work / "evidence.json").read_text())

        def refused(self, said, environ=None, **set):
            with pytest.raises(B.Refused, match=said):
                self.operation(environ or dispatch(), **set).build()
            e = self.evidence()
            assert e["status"] == "refused" and e["refusal"] and e["publication"] == {"status": "none"}
            assert not self.host.did("docker", "login") and not self.host.did("docker", "push")
            return e

        def published(self, change=None, **set):
            """Build and publication in two processes, as the two steps of the job."""
            self.operation(dispatch(B.PUBLISH), **set).build()
            host = self.host
            if change:
                change(self)
            self.operation({**dispatch(B.PUBLISH), "GITHUB_TOKEN": TOKEN}, host).publish()
            return self.evidence()
    return Desk()


# -- authorization ---------------------------------------------------------------------------------------------------------------------------------


def test_the_two_operations_are_authorized_by_their_own_inputs():
    a, b = B.authorize(dispatch()), B.authorize(dispatch(B.PUBLISH, GITHUB_REF="refs/heads/main"))
    assert (a["operation"], b["operation"]) == ("build-and-verify", "build-verify-and-publish") and a["source"]["commit"] == COMMIT


BAD = [dict(GITHUB_EVENT_NAME="push"), dict(GITHUB_EVENT_NAME="pull_request"), dict(GITHUB_REPOSITORY="other/Self-Correction-Interpretability"), dict(GITHUB_SERVER_URL="https://x.invalid"),
       dict(GITHUB_REF="refs/heads/other"), dict(GITHUB_REF="refs/tags/activations"), dict(GITHUB_REF="refs/pull/1/merge"), dict(GITHUB_SHA="a" * 40),
       dict(TV1_SOURCE_COMMIT=""), dict(TV1_SOURCE_COMMIT=COMMIT[:12]), dict(TV1_SOURCE_COMMIT=COMMIT[:12], GITHUB_SHA=COMMIT[:12]), dict(TV1_SOURCE_COMMIT="activations"), dict(TV1_SOURCE_COMMIT=COMMIT + "\n"), dict(TV1_SOURCE_COMMIT=COMMIT.upper(), GITHUB_SHA=COMMIT.upper()),
       dict(TV1_SOURCE_COMMIT="$(id)"), dict(TV1_OPERATION=""), dict(TV1_OPERATION="publish; id"), dict(GITHUB_RUN_ID=""), dict(GITHUB_RUN_ID="7;id")]


@pytest.mark.parametrize("operation", [B.BUILD, B.PUBLISH])
@pytest.mark.parametrize("change", BAD, ids=str)
def test_another_source_event_or_input_is_refused(operation, change):
    with pytest.raises(B.Refused):
        B.authorize(dispatch(operation, **change))


@pytest.mark.parametrize("change", [dict(TV1_CONFIRMATION=x) for x in ("", "yes", "true", "PUBLISH", f"publish {B.IMAGE} from {COMMIT}", f"PUBLISH {B.IMAGE} FROM {'a' * 40}", f"PUBLISH {B.IMAGE} FROM {COMMIT} ")]
                         + [dict(GITHUB_RUN_ATTEMPT="2"), dict(GITHUB_RUN_ATTEMPT="")], ids=str)
def test_a_publication_needs_the_exact_sentence_and_a_first_run(change):
    with pytest.raises(B.Refused, match="confirmation|repeated"):
        B.authorize(dispatch(B.PUBLISH, **change))


def test_a_confirmation_beside_a_build_is_inconsistent():
    with pytest.raises(B.Refused, match="publishes nothing"):
        B.authorize(dispatch(TV1_CONFIRMATION=B.confirmation_for(COMMIT)))
    assert B.authorize(dispatch(GITHUB_RUN_ATTEMPT="2"))                                        # a build may be repeated


def test_the_command_refuses_with_a_code_and_does_not_repeat_the_input(capsys, tmp_path):
    assert B.main(["authorize"], dispatch()) == 0
    assert B.main(["authorize"], dispatch(TV1_SOURCE_COMMIT="::set-env name=X::evil")) == 2
    assert B.main(["publish", "--work", str(tmp_path)], dispatch(), Runner(tmp_path)) == 2
    out = capsys.readouterr().out
    assert "evil" not in out and out.count("::error::REFUSED") == 2


# -- base image and build context ---------------------------------------------------------------------------------------------------------------------


GOOD = {"format": "tv-base-image/1", "image": "docker.io/library/ubuntu:24.04", "digest": BASE, "reviewed": {"by": "x", "at": "y", "seen_in": "z"}}


@pytest.mark.parametrize("change", [dict(digest=None), dict(digest=""), dict(digest=BASE[:-1]), dict(digest=BASE + "0"), dict(digest=BASE.upper()), dict(digest="latest"), dict(digest="sha256:" + "0" * 64), dict(digest=BASE + "\n"),
                                    dict(digest=7), dict(image="ubuntu:latest"), dict(image="docker.io/library/ubuntu:22.04"), dict(image="docker.io/other/ubuntu:24.04"), dict(reviewed=None),
                                    dict(reviewed={"by": "", "at": "y", "seen_in": "z"}), dict(format="x"), dict(more=1)], ids=str)
def test_a_base_image_without_a_reviewed_digest_is_refused(change):
    assert B.base_image(json.dumps(GOOD))[0] == f"docker.io/library/ubuntu:24.04@{BASE}"
    with pytest.raises(B.Refused):
        B.base_image(json.dumps({**GOOD, **change}))
    with pytest.raises(B.Refused):
        B.base_image("not json")


def test_the_record_of_this_commit_is_open_or_complete():
    """Today nobody has reviewed a digest, so a dispatch stops before it downloads anything. A later reviewed entry has to be complete."""
    text = (HERE / "base_image.json").read_text(encoding="utf-8")
    if json.loads(text)["digest"] is None:
        with pytest.raises(B.Refused, match="nobody has reviewed"):
            B.base_image(text)
    else:
        assert B.base_image(text)


def instructions():
    text = re.sub(r"\\\n", " ", (HERE / "Dockerfile").read_text(encoding="utf-8"))
    return [x.split(None, 1) for x in text.splitlines() if x.strip() and not x.startswith("#")]


def test_the_recipe_itself_refuses_another_base():
    after = instructions()[instructions().index(["FROM", "${BASE}"]) + 1:][:2]
    assert after[0] == ["ARG", "BASE"]
    rule = re.fullmatch(r"""printf '%s' "\$BASE" \| grep -Eqx '(.+)'""", after[1][1])[1]
    fits = lambda x: re.fullmatch(rule, x) is not None  # noqa: E731
    assert fits(f"docker.io/library/ubuntu:24.04@{BASE}")
    assert not any(map(fits, ("ubuntu:24.04", "docker.io/library/ubuntu:24.04", f"docker.io/library/ubuntu:latest@{BASE}", f"evil/ubuntu:24.04@{BASE}", f"docker.io/library/ubuntu:24.04@{BASE[:-1]}")))


def test_only_five_reviewed_files_reach_the_build(desk):
    for name in ("credentials.json", "model.safetensors", ".env", "id_ed25519"):
        (desk.root / "constraints" / name).write_text("x"), (desk.root / "containers/tv1-h200" / name).write_text("x")
    got = B.stage_context(desk.root, desk.work / "c")
    assert {p.name for p in (desk.work / "c").iterdir()} == {"Dockerfile", "start_ssh.py", "sshd_config", "tv1-h200.txt", "models-test.lock.txt"} and len(got) == 5
    assert all(hashlib.sha256((desk.root / k).read_bytes()).hexdigest() == v for k, v in got.items())
    with pytest.raises(FileExistsError):
        B.stage_context(desk.root, desk.work / "c")
    f = desk.root / "containers/tv1-h200/sshd_config"
    f.write_bytes(f.read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(B.Refused, match="line endings"):
        B.stage_context(desk.root, desk.work / "d")
    f.unlink()
    with pytest.raises(B.Refused, match="no ordinary file"):
        B.stage_context(desk.root, desk.work / "e")


def test_the_recipe_takes_these_files_and_nothing_else():
    taken = set()
    for k, v in instructions():
        assert k in ("ARG", "FROM", "RUN", "COPY", "ENV", "WORKDIR", "EXPOSE", "CMD"), k
        if k == "COPY":
            assert not v.startswith("--")
            taken |= set(v.split()[:-1])
        for m in re.findall(r"--mount=(\S+)", v) if k == "RUN" else ():
            assert m == "type=bind,target=/context"
            taken |= set(re.findall(r"/context/(\S+)", v))
            assert re.fullmatch(r"--mount=\S+ install -m 0644 (/context/[\w.]+ )+/opt/tv1/", v), v                      # two named files and no pattern
    assert taken == set(B.CONTEXT) - {"Dockerfile"} == set(V.COPIED) and {**V.COPIED, "Dockerfile": "containers/tv1-h200"} == B.CONTEXT


def test_the_recipe_keeps_the_approved_software_and_no_host_key():
    runs = [v for k, v in instructions() if k == "RUN"]
    daemon = [v for v in runs if "openssh-server" in v]
    assert len(daemon) == 1 and re.search(r"&& rm -rf [^&|;]*/etc/ssh/ssh_host_\*$", daemon[0])                          # deleted in the layer that made them
    torch = f"'{SPEC['packages']['torch']}+{SPEC['torch_build']}', '{SPEC['cuda_runtime']}'"
    assert sum(torch in v and "--only-binary :all: -r /opt/tv1/tv1-h200.txt" in v and "--no-cache-dir" in v for v in runs) == 1
    env = dict(x.split("=", 1) for k, v in instructions() if k == "ENV" for x in v.split())
    assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1" and env["PATH"].startswith("/opt/venv/bin:") and not re.search(r"(?i)key|secret|token", " ".join(env))
    assert json.loads(dict(instructions())["CMD"]) == ["/usr/bin/python3.12", "-I", "/opt/tv1/start_ssh.py"]


# -- build and verification -----------------------------------------------------------------------------------------------------------------------------


def test_a_build_verifies_the_one_image_and_publishes_nothing(desk):
    desk.operation(dispatch()).build()
    e, h = desk.evidence(), desk.host
    assert e["status"] == "verified" and e["operation"] == B.BUILD and e["publication"] == {"status": "none"} and e["image"]["local_image_id"] == h.image
    assert e["source"]["commit"] == COMMIT and e["base"]["reviewed_digest"] == BASE != e["base"]["local_image_id"] and e["platform"] == "linux/amd64"
    assert len(e["build_inputs_sha256"]) == 5 and set(e["disk_free_bytes"]) == {"before", "after the build", "after the verification"}
    assert e["software"]["passed"] and len(e["ssh"]) == 10 and all(e["ssh"].values()) and "qualification" in e["scope"]
    build = h.did("docker", "build")
    assert len(build) == 1 and f"BASE=docker.io/library/ubuntu:24.04@{BASE}" in build[0] and build[0][-1] == str(desk.work / "context")
    assert not h.did("docker", "login") and not h.did("docker", "push") and not h.did("docker", "tag")
    assert all(h.image in a for a in h.did("docker", "run")) and not (desk.work / "ssh").exists()                      # the keys of the check are gone
    i = h.image
    assert [a[2:] for a in h.did("docker", "run") if "--detach" not in a] == [
        ("--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp", "-e", "HOME=/tmp", "-v", f"{desk.root}:/repository:ro", i, "/opt/venv/bin/python", "/repository/containers/tv1-h200/verify_image.py"),
        ("--rm", "--network", "none", i), ("--rm", "--network", "none", "-e", "PUBLIC_KEY=ssh-ed25519 AAAA", i)]
    assert h.did("docker", "stop") == [("docker", "stop", "-t", "20", "tv1-check-77")] and not (desk.work / "reserve").exists()
    assert not any(re.search(r"prune|rmi|system", " ".join(a)) for a, _ in h.log if a[0] == "docker")
    with pytest.raises(B.Refused, match="holds the evidence"):
        desk.operation(dispatch()).build()


@pytest.mark.parametrize("said, set", [
    ("not exactly the reviewed commit", dict(head="a" * 40)), ("not exactly the reviewed commit", dict(status="?? x")), ("bytes free", dict(free=B.NEEDED_BYTES - 1)),
    ("not the reviewed one", dict(base="sha256:" + "ab" * 32)), ("not the reviewed one", dict(arch="arm64")), ("does not name the reviewed commit", dict(label="a" * 40)),
    ("starts something else", dict(cmd=["sleep", "infinity"])), ("disk of the runner is full", dict(fails={"build": (1, "write /x: no space left on device", "")})),
    ("the build ended with 1", dict(fails={"build": (1, "resolution impossible", "")})), ("software is not the approved", dict(software=dict(passed=False, problems=["torch 2.14.0+cpu"]))),
    ("software is not the approved", dict(software=dict(problems=["x"]))), ("software is not complete", dict(software=dict(system_packages=[]))),
    ("software is not complete", dict(software=dict(installed={}))), ("gave no result", dict(software=dict(document="x")))], ids=str)
def test_a_failed_step_ends_the_operation(desk, said, set):
    desk.refused(said, **set)


@pytest.mark.parametrize("said, set", [
    ("without a key", dict(keyless=(0, "", ""))), ("without a key", dict(keyless=(64, "", "other"))), ("with a malformed key", dict(malformed=(0, "", ""))), ("registered key logs in", dict(registered=(255, "", "refused"))),
    ("nothing but the daemon", dict(top="PID COMMAND\n1 sshd: /usr/sbin/sshd -D [listener]\n9 python scripts/tv.py run --execute\n")),
    ("nothing but the daemon", dict(top="PID COMMAND\n1 python x.py /opt/tv1/sshd_config\n")), ("approved environment", dict(session=dict(python="/usr/bin/python3"))),
    ("approved environment", dict(session=dict(injected="simulated"))), ("approved environment", dict(session=dict(shell="bash"))),
    ("approved environment", dict(session=dict(complete=None))), ("approved environment", dict(session=dict(workspace=None, complete=None))), ("approved environment", dict(session=dict(torch="2.14.0"))),
    ("approved environment", dict(shell_says=SAID + "injected=absent\n")), ("approved environment", dict(shell_says="injected=simulated\n" + SAID)),
    ("approved environment", dict(shell_says="\n".join(reversed(SAID.splitlines())))), ("approved environment", dict(shell_says="")),
    ("approved environment", dict(session=dict(offline="1"))), ("approved environment", dict(session=dict(pod=""))),
    *(("approved environment", dict(shell_exit=n)) for n in (1, 2, 124, 127, 255)), *(("approved Python", dict(command_exit=n)) for n in (1, 124, 255)), ("another key", dict(stranger="")),
    ("nothing but a public key", dict(password=(255, "", "Permission denied (publickey,password)."))),
    ("effective configuration", dict(effective="passwordauthentication yes")), ("a stop ends", dict(exit="137\n"))], ids=str)
def test_an_unsafe_access_ends_the_operation_and_removes_the_container(desk, said, set):
    e = desk.refused(said, **set)
    assert False in e["ssh"].values() and not (desk.work / "ssh").exists()
    assert not desk.host.did("docker", "run", "--detach") or desk.host.did("docker", "rm", "--force", "tv1-check-77")


def commands(desk, monkeypatch):
    monkeypatch.setattr(B.Operation.__init__, "__defaults__", (desk.root,))
    return ["--work", str(desk.work)]


def test_a_full_disk_hides_neither_the_reason_nor_the_evidence(desk, monkeypatch, capsys):
    """The build fills the disk, and then not even the evidence can be written."""
    work, save = commands(desk, monkeypatch), B.Operation.save

    def full(self):
        if self.host.did("docker", "build"):
            raise OSError(28, "No space left on device")
        save(self)

    monkeypatch.setattr(B.Operation, "save", full)
    assert B.main(["build", *work], dispatch(), Runner(desk.work, fails={"build": (1, "no space left on device", "")})) == 2
    out = capsys.readouterr().out
    assert "::error::REFUSED: the build: the disk of the runner is full" in out and '"status": "refused"' in out
    assert desk.evidence()["status"] == "started, not finished" and B.main(["report", *work], dispatch()) == 0                    # what was saved before the build is there and true


def test_the_reserve_is_free_before_the_last_evidence_is_written(desk, monkeypatch):
    seen, save = [], B.Operation.save
    monkeypatch.setattr(B.Operation, "save", lambda self: (seen.append((self.evidence["status"], (self.work / "reserve").exists())), save(self)))
    with pytest.raises(B.Refused):
        desk.operation(dispatch(), fails={"build": (1, "x", "")}).build()
    assert seen == [("started, not finished", False), ("started, not finished", True), ("refused", False)]


def test_an_unexpected_answer_fails_and_is_no_verified_image(desk, monkeypatch, capsys):
    work = commands(desk, monkeypatch)
    assert B.main(["build", *work], dispatch(), Runner(desk.work, fails={"image inspect": (0, "no json", "")})) == 3
    assert desk.evidence()["status"] == "failed" and "::error::FAILED: unexpected JSONDecodeError" in capsys.readouterr().out


# -- publication ------------------------------------------------------------------------------------------------------------------------------------------


def test_the_verified_image_is_published_once_and_named_by_its_registry_digest(desk):
    e, h = desk.published(), desk.host
    p, tag = e["publication"], f"ghcr.io/rastinaghighi/self-correction-tv1-h200:{COMMIT}-77"
    assert e["status"] == p["status"] == "published" and p["tag"] == tag and "latest" not in tag
    assert p["registry_manifest_digest"] == p["platform_manifest_digest"] == sha(h.manifest) != p["config_digest"] == h.image == e["image"]["local_image_id"] != BASE
    assert len(h.did("docker", "build")) == 1 and h.did("docker", "tag") == [("docker", "tag", h.image, tag)] and h.did("docker", "push") == [("docker", "push", tag)]
    order = [a[1] for a, _ in h.log if a[0] == "docker"]
    assert order.index("stop") < order.index("login") < order.index("push") < order.index("logout")
    assert [i for a, i in h.log if i and TOKEN in i] == [TOKEN] and not any(TOKEN in " ".join(a) for a, _ in h.log)          # standard input of the login only
    assert TOKEN not in (desk.work / "evidence.json").read_text()

    from selfcorr.validation.technical.provider import ProvisioningEvidence
    pattern = next(m.pattern for m in ProvisioningEvidence.model_fields["image"].metadata if getattr(m, "pattern", None))
    assert re.fullmatch(pattern, p["image_for_provisioned_json"]) and p["image_for_provisioned_json"].endswith(sha(h.manifest))


def test_the_store_of_containerd_names_the_image_by_its_manifest(desk):
    p = desk.published(store="containerd")["publication"]
    assert p["registry_manifest_digest"] == desk.host.image != p["config_digest"]


def test_an_unexpected_error_after_the_push_is_no_success(desk, monkeypatch):
    monkeypatch.setattr(B.Operation, "published", lambda *a: {}["x"])
    with pytest.raises(KeyError):
        desk.published()
    e = desk.evidence()
    assert e["status"] == "publication not confirmed" and e["publication"]["status"] == "started, not confirmed" and "unexpected KeyError" in e["refusal"]


def index(inner, *more):
    return json.dumps({"schemaVersion": 2, "manifests": [{"digest": sha(inner), "platform": {"os": "linux", "architecture": "amd64"}}, *more]}).encode()


def test_an_index_at_the_registry_names_its_platform_manifest(desk):
    inner = Runner(None).manifest
    p = desk.published(registry=index(inner, {"digest": "sha256:" + "c" * 64, "platform": {"os": "unknown", "architecture": "unknown"}}))["publication"]
    assert p["platform_manifest_digest"] == sha(inner) != p["registry_manifest_digest"]


OTHER = json.dumps({"schemaVersion": 2, "config": {"digest": "sha256:" + "d" * 64}}).encode()


@pytest.mark.parametrize("said, set", [
    ("another image", dict(registry=OTHER)), ("differ", dict(stated="sha256:" + "e" * 64)), ("exactly one manifest", dict(registry=json.dumps({"manifests": []}).encode())),
    ("another manifest", dict(registry=index(Runner(None).manifest), inner=OTHER)), ("no manifest", dict(registry=b"<html>")), ("no manifest", dict(registry=b"{}")),
    ("login", dict(fails={"login": (1, "", f"denied {TOKEN}")})), ("push", dict(fails={"push": (1, "denied", "")}))], ids=str)
def test_a_publication_that_cannot_be_confirmed_says_so(desk, said, set):
    with pytest.raises(B.Refused, match=said):
        desk.published(**set)
    e = desk.evidence()
    assert e["status"] == "publication not confirmed" and e["publication"]["status"] == "started, not confirmed" and "image_for_provisioned_json" not in json.dumps(e)
    assert desk.host.did("docker", "logout") and TOKEN not in json.dumps(e)


def altered(**change):
    def f(d):
        e = {**d.evidence(), **change}
        d.work.joinpath("evidence.json").write_text(json.dumps(e))
    return f


@pytest.mark.parametrize("change", [altered(status="refused"), altered(ssh={}), altered(ssh={"x": False}), altered(software={"passed": False}), altered(operation=B.BUILD),
                                    altered(run={"id": "76", "attempt": "1", "requested_by": "someone"}), altered(publication={"status": "published"}),
                                    lambda d: (d.work / "evidence.json").unlink()])
def test_nothing_is_published_without_the_verification_of_this_run(desk, change):
    with pytest.raises(B.Refused):
        desk.published(change)
    assert not desk.host.did("docker", "login") and not desk.host.did("docker", "push")


# -- complete evidence (TV-1-P7.1, R1) ---------------------------------------------------------------------------------------------------------------------

CHECKS = ["without a key it refuses to start", "with a malformed key it refuses to start", "the registered key logs in", "nothing but the daemon runs", "a login shell has the approved environment",
          "a single command has the approved Python", "another key is refused", "nothing but a public key is offered", "the effective configuration is the reviewed one", "a stop ends it with 0"]
GONE = object()


def at(*path, to=GONE):
    """Change one place of the evidence, or take it out."""
    def f(d):
        x = e = d.evidence()
        for k in path[:-1]:
            x = x[k]
        assert path[-1] in x or to is not GONE
        if to is GONE:
            del x[path[-1]]
        else:
            x[path[-1]] = to
        (d.work / "evidence.json").write_text(json.dumps(e))
    return f


def content(text):
    return lambda d: (d.work / "evidence.json").write_bytes(text)


def refuses_before_the_registry(desk, change, said=None):
    with pytest.raises(B.Refused, match=said):
        desk.published(change)
    for what in ("tag", "login", "push", "logout"):
        assert not desk.host.did("docker", what), what


def test_the_required_checks_are_the_reviewed_ones(desk):
    desk.operation(dispatch()).build()
    e = desk.evidence()
    assert sorted(CHECKS) == sorted(B.SSH_CHECKS) == sorted(e["ssh"]) and len(set(CHECKS)) == 10
    assert set(e) == B.EVIDENCE and set(e["software"]) == B.SOFTWARE and B.NOT_JUDGED == V.NOT_JUDGED


@pytest.mark.parametrize("name", CHECKS)
def test_each_ssh_check_is_required_and_exactly_true(desk, name):
    desk.published()                                                   # the unchanged evidence is publishable
    now = {k: desk.evidence()[k] for k in ("operation", "source", "run")}
    good = {**{k: v for k, v in desk.evidence().items()}, "status": "verified", "publication": {"status": "none"}}
    assert B.evidence_gaps(good, now, desk.root) == []
    for v in (False, "true", "false", 1, 1.0, None, "", [], [True], {"x": True}):
        assert B.evidence_gaps({**good, "ssh": {**good["ssh"], name: v}}, now, desk.root), v
    assert B.evidence_gaps({**good, "ssh": {k: v for k, v in good["ssh"].items() if k != name}}, now, desk.root)


@pytest.mark.parametrize("change", [
    *(at("ssh", k) for k in CHECKS), at("ssh", to={}), at("ssh", to=None), at("ssh", to=[True] * 10), at("ssh", to=CHECKS), at("ssh", to={"x": "false"}), at("ssh", to={"x": True}), at("ssh", "more", to=True),
    at("ssh", CHECKS[6], to="true"), at("ssh", CHECKS[6], to=1)])
def test_incomplete_ssh_evidence_is_not_published(desk, change):
    refuses_before_the_registry(desk, change, "the SSH checks are not exactly the required ones")


BAD_SOFTWARE = {
    "contradiction": at("software", to={"passed": True, "problems": ["wrong version"]}), "problem beside success": at("software", "problems", to=["wrong version"]), "problems as text": at("software", "problems", to=""),
    "no problems named": at("software", "problems", to=None), "passed as text": at("software", "passed", to="true"), "passed as number": at("software", "passed", to=1), "other document": at("software", "document", to="tv-image-software/2"),
    "more": at("software", "more", to=1), "list": at("software", to=[]), "nothing": at("software", to=None), "CPU wheel": at("software", "installed", "torch", to="2.14.0+cpu"), "one package less": at("software", "installed", "numpy"),
    "other Python": at("software", "software", "python", to="3.11.9"), "other CUDA": at("software", "software", "cuda_runtime", to="12.6"), "other system": at("software", "software", "os", to="ubuntu 22.04"),
    "python missing": at("software", "software", "python"), "python as number": at("software", "software", "python", to=3.12), "nothing resolved": at("software", "resolved_dependencies", to=[]),
    "other resolved": at("software", "resolved_dependencies", to=["a==1", "b==1", "c==1", "d==1", "e==1"]), "resolved without versions": at("software", "resolved_dependencies", to=[1, 2, 3, 4, 5, 6]),
    "one resolved package less": at("software", "resolved_dependencies", to=[d for d in software()["resolved_dependencies"] if not d.startswith("numpy")]),
    **{f"resolved: {name}": at("software", "resolved_dependencies", to=sorted(resolved)) for name, resolved in {
        "CPU torch": [d.replace("+cu130", "+cpu") for d in software()["resolved_dependencies"]], "two of torch": [*software()["resolved_dependencies"], "torch==2.0.0"],
        "torch with and without its build": [*software()["resolved_dependencies"], "torch==2.14.0"],
        "other local version": [d.replace("numpy==2.5.5", "numpy==2.5.5+x") for d in software()["resolved_dependencies"]],
        "not the locked pydantic": [d if "pydantic" not in d else "pydantic==0.1" for d in software()["resolved_dependencies"]],
        "not the locked dependency": [*software()["resolved_dependencies"], "filelock==0.1"],
        **{f"without {k}": [d for d in software()["resolved_dependencies"] if not d.startswith(k)] for k in ("pydantic", "pyyaml", "torch")}}.items()},
    "unlocked not stated": at("software", "not_in_the_lock", to=[]), "locked stated as unlocked": at("software", "not_in_the_lock", to=["cuda-bindings==13.1.0", "pip==24.0", "torch==2.14.0+cu130"]),
    "unlocked but not resolved": at("software", "not_in_the_lock", to=["x==1"]), "no system packages": at("software", "system_packages", to=[]), "system package without a version": at("software", "system_packages", to=["git=", "openssh-server=1", "python3.12=1"]),
    "claims the hardware": at("software", "not_judged_here", to=[]), "no specification": at("software", "specification_sha256", to="x"), **{f"without {k}": at("software", k) for k in software()}}


@pytest.mark.parametrize("name", list(BAD_SOFTWARE))
def test_incomplete_or_contradictory_software_is_not_published(desk, name):
    refuses_before_the_registry(desk, BAD_SOFTWARE[name], "software: ")


FIELDS = ["document", "status", "scope", "publication", "operation", "source", "run", "platform", "base", "build_inputs_sha256", "docker", "disk_free_bytes", "disk_estimated_need_bytes", "build_seconds", "image", "software", "ssh"]
OTHER_ID = "sha256:" + "9c" * 32
BAD_EVIDENCE = {
    **{f"without {k}": at(k) for k in FIELDS}, **{f"{k} is null": at(k, to=None) for k in FIELDS}, "other document": at("document", to="tv-image-evidence/2"), "more": at("refusal", to="x"),
    "other commit": at("source", "commit", to="a" * 40), "other branch": at("source", "ref", to="refs/heads/main"), "other repository": at("source", "repository", to="a/b"), "other attempt": at("run", "attempt", to="2"),
    "other actor": at("run", "requested_by", to="else"), "run id as number": at("run", "id", to=77), "other platform": at("platform", to="linux/arm64"), "other base": at("base", "reviewed_digest", to=OTHER_ID),
    "other review": at("base", "reviewed", "by", to="else"), "base without its id": at("base", "local_image_id"), "other build input": at("build_inputs_sha256", "constraints/tv1-h200.txt", to="0" * 64),
    "one input less": at("build_inputs_sha256", "containers/tv1-h200/sshd_config"), "other image": at("image", "local_image_id", to=OTHER_ID), "image without a digest": at("image", "local_image_id", to="latest"),
    "image as a list": at("image", "local_image_id", to=[OTHER_ID]), "no size": at("image", "size_bytes", to=True), "no final disk record": at("disk_free_bytes", "after the verification"), "too little disk": at("disk_free_bytes", "before", to=1), "other need": at("disk_estimated_need_bytes", to=1),
    "the base itself": at("image", "local_image_id", to="sha256:" + "b1" * 32),
    "seconds as Boolean": at("build_seconds", to=True), "docker without a version": at("docker", "version", to=""), "publication begun": at("publication", to={"status": "none", "tag": "x"}),
    "empty": content(b""), "list": content(b"[]"), "null": content(b"null"), "text": content(b'"verified"'), "cut": content(b'{"document": "tv-image-evidence/1",'), "no UTF-8": content(b"\xff\xfe{}"), "deep": content(b"[" * 100_000)}


NOT_NAMED, OTHER_RUN = "the local image is not named", "it belongs to another operation, commit or run"
REASON = {"the base itself": NOT_NAMED, "image without a digest": NOT_NAMED, "image as a list": NOT_NAMED, "no size": NOT_NAMED, "other image": "names another image than the one that this run built",
          **dict.fromkeys(["other commit", "other branch", "other repository", "other attempt", "other actor", "run id as number"], OTHER_RUN),
          **dict.fromkeys(["other base", "other review", "base without its id", "other platform"], "the base image is not the reviewed one"),
          **dict.fromkeys(["other build input", "one input less"], "the build inputs are not those of the checkout"),
          **dict.fromkeys(["too little disk", "other need", "no final disk record", "seconds as Boolean"], "the record of the runner is not complete")}


@pytest.mark.parametrize("name", list(BAD_EVIDENCE))
def test_other_or_malformed_evidence_is_not_published(desk, name):
    refuses_before_the_registry(desk, BAD_EVIDENCE[name], REASON.get(name))


def test_a_name_that_stands_twice_is_refused(desk):
    def twice(d):
        f = d.work / "evidence.json"
        text = f.read_text()
        assert text.count('"another key is refused": true') == 1
        f.write_text(text.replace('"another key is refused": true', '"another key is refused": false, "another key is refused": true'))
    refuses_before_the_registry(desk, twice)


def test_the_checkout_of_the_publication_is_that_of_the_build(desk):
    refuses_before_the_registry(desk, lambda d: (d.root / "constraints/tv1-h200.txt").write_bytes(b"torch==2.14.0+cu130\n"), "build inputs are not those of the checkout")


@pytest.mark.parametrize("name", ["containers/tv1-h200/base_image.json", "constraints/tv1-h200.txt", "constraints/models-test.lock.txt"])
@pytest.mark.parametrize("damage", [lambda f: f.unlink(), lambda f: f.write_bytes(b"\xff\xfe"), lambda f: f.write_bytes(b"[" * 100_000)], ids=["gone", "no text", "deep"])
def test_a_damaged_checkout_is_refused_and_no_crash(desk, name, damage):
    refuses_before_the_registry(desk, lambda d: damage(d.root / name))


def test_the_judgment_of_the_lock_is_that_of_the_image_check(desk):
    """verify_image.py inside the image and build_image.py outside it use one rule: same packages, same list outside the lock."""
    lock = V.lock_versions((ROOT / "constraints/models-test.lock.txt").read_text(encoding="utf-8"))
    everything = [f"{k}=={v}" for k, v in lock.items() if k != "torch"] + ["torch==2.14.0+cu130", "nvidia_cublas==13.1", "Some.Library==1", "pip==24.0"]
    different, unlocked = V.against_the_lock(lock, everything)
    assert not different and unlocked == ["nvidia-cublas==13.1", "pip==24.0", "some-library==1"]
    assert B.software_gaps(software(resolved_dependencies=everything, not_in_the_lock=unlocked), desk.root) == []
    plain = [d.replace("+cu130", "") for d in everything]              # metadata without the build tag; the imported torch is judged in the image
    assert B.software_gaps(software(resolved_dependencies=plain, not_in_the_lock=unlocked), desk.root) == []


def test_the_image_is_looked_up_by_name_once_in_each_step(desk):
    desk.published()
    seen = [a[3] for a in desk.host.did("docker", "image", "inspect")]
    name, host = f"tv1-local:{COMMIT}-77", desk.host
    first = seen.index(name)
    assert seen.count(name) == 2 and seen[first:] == [name, host.image, name, host.image, host.image]


def test_a_build_input_that_cannot_be_read_is_refused(desk, monkeypatch):
    real = Path.read_bytes

    def read(self):
        if self == desk.root / "containers/tv1-h200/sshd_config" and self.exists():
            raise PermissionError("simulated")
        return real(self)
    refuses_before_the_registry(desk, lambda d: monkeypatch.setattr(Path, "read_bytes", read), "sshd_config is not readable")


def test_a_build_that_lacks_one_check_is_not_verified(desk, monkeypatch):
    """Should a check disappear from the program, the build itself says so."""
    whole = B.Operation.ssh
    monkeypatch.setattr(B.Operation, "ssh", lambda self, image: {k: v for k, v in whole(self, image).items() if k != CHECKS[6]})
    desk.refused("evidence of this build is not complete")


@pytest.mark.parametrize("data, headline", [(b"[]", "unreadable evidence"), (b"\xff{", "unreadable evidence"), (b'{"status": "\\ud800"}', "?"), (b"[" * 100_000, "unreadable evidence"), (b"{", "unreadable evidence"), (b'{"status": "refused"}', "refused")])
def test_the_report_shows_malformed_evidence_as_such(tmp_path, data, headline):
    (tmp_path / "evidence.json").write_bytes(data)
    e = {"GITHUB_STEP_SUMMARY": str(tmp_path / "s.md")}
    assert B.main(["report", "--work", str(tmp_path)], e) == 0 and f"### TV-1 image: {headline}\n" in (tmp_path / "s.md").read_text()


def test_a_failed_verification_publishes_nothing_through_the_commands(desk, monkeypatch, capsys):
    host, work = Runner(desk.work, software=dict(passed=False, problems=["numpy 1.0"])), commands(desk, monkeypatch)
    e = {**dispatch(B.PUBLISH), "GITHUB_STEP_SUMMARY": str(desk.work / "summary.md")}
    assert B.main(["build", *work], e, host) == 2 and B.main(["publish", *work], {**e, "GITHUB_TOKEN": TOKEN}, host) == 2
    assert not host.did("docker", "login") and not host.did("docker", "push")
    assert B.main(["report", *work], e, host) == 0
    block = (desk.work / "summary.md").read_text().split("```json\n")[1].split("```")[0]
    assert json.loads(block)["status"] == "refused" and hashlib.sha256(block.encode()).hexdigest() in capsys.readouterr().out


def test_a_command_without_an_end_is_a_failure(monkeypatch):
    monkeypatch.setattr(B, "LONGEST_SECONDS", 1)
    r = B.Host(os.environ).run(sys.executable, "-c", "import time; time.sleep(30)")
    assert r.returncode == 124 and "no end" in r.stderr
    with pytest.raises(B.Refused, match="no end"):
        B.Host(os.environ).raw(sys.executable, "-c", "import time; time.sleep(30)")


def test_credentials_do_not_reach_evidence_or_commands():
    text = f"a {TOKEN} b ghp_{'x' * 36} c rpa_{'Y' * 40} d hf_{'z' * 34} Authorization: Basic {'Q' * 24} own-token"
    got = B.redacted(text, {"GITHUB_TOKEN": "own-token"})
    assert got == "a [redacted] b [redacted] c [redacted] d [redacted] Authorization: Basic [redacted] [redacted]" and B.redacted(COMMIT + BASE, {}) == COMMIT + BASE
    host = B.Host({**os.environ, "GITHUB_TOKEN": TOKEN, "RUNPOD_API_KEY": "simulated", "FETCH_TOKEN": TOKEN})
    assert not {"GITHUB_TOKEN", "RUNPOD_API_KEY", "FETCH_TOKEN"} & set(host.environ)


# -- software of the image --------------------------------------------------------------------------------------------------------------------------------


def judged(software=(), **installed):
    from selfcorr.validation.technical.environment import load_environment

    good = {**SPEC["packages"], "torch": "2.14.0+cu130"}
    return V.software_problems(load_environment(), {"python": "3.12.3", "os": "ubuntu 24.04", "machine": "x86_64", "cuda_runtime": "13.0", **dict(software)}, {**good, **installed})


@pytest.mark.parametrize("problem", [dict(torch="2.14.0+cpu"), dict(torch="2.14.0"), dict(torch="2.14.0+cu126"), dict(torch="2.14.1+cu130"), dict(torch=None), dict(transformers="5.20.1"),
                                     dict(tokenizers="0.23.2"), dict(safetensors="0.7.0"), dict(numpy="2.5.4"), dict(software={"cuda_runtime": "12.6"}), dict(software={"cuda_runtime": "None"}),
                                     dict(software={"os": "ubuntu 22.04"}), dict(software={"os": "debian 13"}), dict(software={"python": "3.11.9"}), dict(software={"machine": "aarch64"})], ids=str)
def test_other_software_is_found_without_a_gpu(problem):
    assert judged() == [] and judged(**problem)


def test_the_lock_is_compared_and_what_it_does_not_name_is_listed():
    lock = V.lock_versions((ROOT / "constraints/models-test.lock.txt").read_text(encoding="utf-8"))
    assert lock["torch"] == "2.14.0" and lock["markupsafe"] == "3.0.4" and lock["pydantic-core"]
    got = V.against_the_lock(lock, ["torch==2.14.0+cu130", "pydantic_core==0.1", "triton==3.8.0", "MarkupSafe==3.0.4"])
    assert got == ([f"pydantic-core 0.1, {lock['pydantic-core']} is locked"], ["triton==3.8.0"])


def test_what_must_not_be_in_the_image_is_found(tmp_path):
    image = tmp_path / "i"
    for d in ("etc/ssh", "workspace", "opt/tv1", "root"):
        (image / d).mkdir(parents=True)
    for n, d in V.COPIED.items():
        shutil.copyfile(ROOT / d / n, image / "opt/tv1" / n)
    look = lambda **e: V.carried_problems(image, ROOT, {"PATH": "x", **e})  # noqa: E731
    assert look() == [] and look(RUNPOD_API_KEY="x") and look(PUBLIC_KEY="x")
    for name in ("etc/ssh/ssh_host_ed25519_key", "etc/ssh/tv1_authorized_keys", "workspace/model", "opt/tv1/more"):
        (image / name).write_text("x")
        assert look(), name
        (image / name).unlink()
    (image / "opt/tv1/sshd_config").write_text("PasswordAuthentication yes")
    assert look() == ["/opt/tv1/sshd_config is not the reviewed file"]


# -- start of the container ----------------------------------------------------------------------------------------------------------------------------------


def start(root, environ, fails=None, keygen=None):
    """The real start on a directory instead of /; the two programs are simulated, or the real ssh-keygen is used."""
    (root / "etc/ssh").mkdir(parents=True, exist_ok=True)
    log = []

    def run(argv, env, **k):
        log.append((argv, env))
        if fails and fails in " ".join(argv):
            return subprocess.CompletedProcess(argv, 1, "", "simulated failure")
        if keygen and "ssh-keygen" in argv[0]:
            return subprocess.run([keygen, *argv[1:]], **k)
        if "-t" in argv and "ssh-keygen" in argv[0]:
            Path(argv[-1]).write_text("simulated host key")
        return subprocess.CompletedProcess(argv, 0, "256 SHA256:simulated", "")

    done = []
    code = SSH.main(environ, run=run, execute=lambda *a: done.append(a), root=root)
    return code, log, done


def test_a_registered_key_starts_the_daemon_and_nothing_else(tmp_path, capsys):
    e = {"PUBLIC_KEY": f"{KEY} researcher@somewhere\n", "RUNPOD_POD_ID": "pod1", "RUNPOD_API_KEY": "simulated-injected", "TOKEN": "simulated", "PATH": "/evil"}
    _, log, done = start(tmp_path, e)
    program, argv, env = done[0]
    assert program == argv[0] == "/usr/sbin/sshd" and argv[1:3] == ["-D", "-e"] and env == {"PATH": SSH.SESSION["PATH"]}                # process 1, without anything of the provider
    assert argv[-1] == ("SetEnv PATH=/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
                        "PYTHONDONTWRITEBYTECODE=1 RUNPOD_POD_ID=pod1")
    assert {a[0] for a, _ in log} == {"/usr/bin/ssh-keygen", "/usr/sbin/sshd"} and all("simulated" not in str(x) for x in log)
    f = tmp_path / "etc/ssh/tv1_authorized_keys"
    assert f.read_bytes() == KEY.encode() + b"\n" and (os.name == "nt" or f.stat().st_mode & 0o777 == 0o600)
    out = capsys.readouterr()
    assert "SHA256:simulated" in out.out and "simulated-injected" not in out.out + out.err and "researcher@" not in out.out


def test_a_second_start_keeps_the_host_key_and_replaces_the_authorized_keys(tmp_path):
    start(tmp_path, {"PUBLIC_KEY": KEY})
    other = "ssh-ed25519 " + base64.b64encode(SSH.HEAD + bytes(32)).decode()
    _, log, _ = start(tmp_path, {"PUBLIC_KEY": f"{other}\r\n\r\n{other} again\r\n"})
    assert not any("-t" in a and "ssh-keygen" in a[0] for a, _ in log) and (tmp_path / "etc/ssh/tv1_authorized_keys").read_text() == other + "\n"


WRONG = {"absent": None, "empty": "", "blank": " \n ", "text": "not a key", "rsa": "ssh-rsa AAAAB3NzaC1yc2E=", "options": f'command="id" {KEY}', "short": KEY[:-4], "other type inside": KEY.replace("AAAAC3", "AAAAB3"),
         "one good and one bad": f"{KEY}\nssh-rsa AAAA", "private": "-----BEGIN OPENSSH " + "PRIVATE KEY-----", "quoted": f'"{KEY}"', "control character": f"{KEY} a\x07b", "carriage return": f"{KEY}\rssh-rsa x",
         "too many": "\n".join("ssh-ed25519 " + base64.b64encode(SSH.HEAD + bytes([i]) * 32).decode() for i in range(9)), "too long": f"{KEY} {'x' * 9000}", "two in one line": f"{KEY}{KEY}"}


@pytest.mark.parametrize("name", list(WRONG))
def test_without_plain_keys_no_daemon_starts(tmp_path, capsys, name):
    code, log, done = start(tmp_path, {} if WRONG[name] is None else {"PUBLIC_KEY": WRONG[name]})
    err = capsys.readouterr().err
    assert code == 64 and log == [] == done and not (tmp_path / "etc/ssh/tv1_authorized_keys").exists()
    assert "No SSH daemon was started" in err and KEY[12:40] not in err


@pytest.mark.parametrize("step", ["ssh-keygen -q", "sshd -t"])
def test_a_failed_preparation_starts_no_daemon(tmp_path, capsys, step):
    code, _, done = start(tmp_path, {"PUBLIC_KEY": KEY}, fails=step)
    assert code == 64 and done == [] and "No SSH daemon was started" in capsys.readouterr().err


@pytest.mark.parametrize("pod", ["", "a b", "x\nPermitRootLogin yes", "a" * 65, "$(id)"])
def test_a_strange_pod_id_reaches_no_configuration(pod):
    assert "RUNPOD_POD_ID" not in SSH.session_environment({"RUNPOD_POD_ID": pod})


@pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="needs ssh-keygen")
def test_the_real_ssh_keygen_makes_and_reads_the_keys(tmp_path, capsys):
    tool = shutil.which("ssh-keygen")
    subprocess.run([tool, "-q", "-t", "ed25519", "-N", "", "-f", str(tmp_path / "k")], check=True, stdin=subprocess.DEVNULL)
    code, _, done = start(tmp_path / "i", {"PUBLIC_KEY": (tmp_path / "k.pub").read_text()}, keygen=tool)
    assert done and re.search(r"host key of this container: 256 SHA256:\S{43} tv1-container", capsys.readouterr().out)
    said = subprocess.run([tool, "-l", "-f", str(tmp_path / "i/etc/ssh/tv1_authorized_keys")], capture_output=True, text=True)
    assert said.returncode == 0 and "ED25519" in said.stdout


def test_the_daemon_accepts_a_public_key_and_nothing_else():
    lines = [x.split(None, 1) for x in (HERE / "sshd_config").read_text(encoding="utf-8").splitlines() if x and not x.startswith("#")]
    c = {k.lower(): v for k, v in lines}
    assert len(c) == len(lines) and not {"include", "match", "setenv", "acceptenv", "forcecommand"} & set(c)                              # the first of two entries would win
    assert {k: c[k] for k in B.EFFECTIVE} == B.EFFECTIVE and c["permitrootlogin"] == "prohibit-password" and c["pubkeyacceptedalgorithms"] == "ssh-ed25519"
    assert (c["authorizedkeyscommand"], c["trustedusercakeys"], c["strictmodes"], c["port"]) == ("none", "none", "yes", "22")
    assert "/" + SSH.HOST_KEY == c["hostkey"] and "/" + SSH.KEYS == c["authorizedkeysfile"] and SSH.CONFIG == "opt/tv1/sshd_config"


def test_the_start_can_do_nothing_of_the_campaign():
    tree = ast.parse((HERE / "start_ssh.py").read_text(encoding="utf-8"))
    used = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert used == {"__future__", "base64", "binascii", "os", "re", "subprocess", "sys", "pathlib"}
    programs = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and re.fullmatch(r"/\S*bin/[\w.-]+", n.value)}
    assert programs == {"/usr/sbin/sshd", "/usr/bin/ssh-keygen"}


# -- the workflow --------------------------------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def workflow():
    class Text(yaml.SafeLoader):
        """`on` is a word for GitHub and a boolean for YAML 1.1."""

    Text.yaml_implicit_resolvers = {k: [x for x in v if x[0] != "tag:yaml.org,2002:bool"] for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()}
    return yaml.load((ROOT / ".github/workflows/tv1-image.yml").read_text(encoding="utf-8"), Loader=Text)


def test_the_workflow_is_started_by_hand_only(workflow):
    assert set(workflow["on"]) == {"workflow_dispatch"} and workflow["permissions"] == {"contents": "read"}
    i = workflow["on"]["workflow_dispatch"]["inputs"]
    assert set(i) == {"operation", "source_commit", "confirmation"} and i["operation"]["default"] == B.BUILD and i["operation"]["options"] == [B.BUILD, B.PUBLISH]
    assert i["confirmation"]["default"] == "" and "default" not in i["source_commit"] and i["source_commit"]["required"] == "true"
    others = [p.name for p in (ROOT / ".github/workflows").glob("*") if p.name != "tv1-image.yml" and re.search(r"packages:|docker|ghcr", p.read_text(encoding="utf-8"))]
    assert others == []


def test_only_the_publication_can_write_packages(workflow):
    jobs = workflow["jobs"]
    assert {k: v["permissions"] for k, v in jobs.items()} == {"authorize": {"contents": "read"}, "build": {"contents": "read"}, "publish": {"contents": "read", "packages": "write"}}
    assert {k: v.get("if") for k, v in jobs.items()} == {"authorize": None, "build": f"inputs.operation == '{B.BUILD}'", "publish": f"inputs.operation == '{B.PUBLISH}'"}
    assert jobs["build"]["needs"] == jobs["publish"]["needs"] == "authorize" and {v["runs-on"] for v in jobs.values()} == {"ubuntu-24.04"}
    commands = {k: [m for s in v["steps"] for m in re.findall(r"build_image\.py\" (\w+)", s["run"])] for k, v in jobs.items()}
    assert commands == {"authorize": ["authorize"], "build": ["build", "report"], "publish": ["build", "publish", "report"]}
    for job in jobs.values():
        assert "continue-on-error" not in job and "strategy" not in job and "environment" not in job
        for s in job["steps"]:
            assert "uses" not in s and "continue-on-error" not in s and ("if" in s) == (s["name"] == "Evidence")                            # a failed step ends the job


def test_the_token_reaches_the_fetch_and_the_publication_only(workflow):
    with_token = {(k, s["name"]): list(s["env"]) for k, v in workflow["jobs"].items() for s in v["steps"] if "env" in s}
    fetch = "Fetch the dispatched commit"
    assert with_token == {**{(k, fetch): ["FETCH_TOKEN"] for k in workflow["jobs"]}, ("publish", "Publish exactly the verified image"): ["GITHUB_TOKEN"]}
    text = (ROOT / ".github/workflows/tv1-image.yml").read_text(encoding="utf-8")
    assert "secrets." not in text and set(re.findall(r"\$\{\{ (.*?) \}\}", text)) == {"inputs.operation", "inputs.source_commit", "inputs.confirmation", "github.token"}
    assert not any("${{" in s["run"] for v in workflow["jobs"].values() for s in v["steps"])                                               # no input becomes a part of a script
    assert workflow["env"] == {f"TV1_{k.upper()}": f"${{{{ inputs.{k} }}}}" for k in ("operation", "source_commit", "confirmation")}


def _bash():
    """Not the launcher of WSL in System32."""
    found = shutil.which("bash")
    if os.name == "nt":
        git = shutil.which("git")
        found = next((str(p) for d in (Path(git).resolve().parents if git else ()) for p in (d / "bin/bash.exe", d / "usr/bin/bash.exe") if p.is_file()), None)
    return found


@pytest.mark.skipif(_bash() is None, reason="needs bash")
def test_the_fetch_takes_the_dispatched_commit_and_stores_no_credential(workflow, tmp_path):
    """The script of the workflow in a real bash, with a program in place of git."""
    scripts = {s["run"] for v in workflow["jobs"].values() for s in v["steps"] if s["name"].startswith("Fetch")}
    assert len(scripts) == 1 and workflow["defaults"]["run"]["shell"] == "bash"
    tools = tmp_path / "t"
    tools.mkdir()
    (tools / "git").write_text('#!/bin/bash\nif [ "$1" = init ]; then mkdir -p "$3"; fi\nif [ "$1" = rev-parse ]; then echo "$HEAD_IS"; fi\n'
                               'printf "%s | %s\\n" "$*" "$GIT_CONFIG_VALUE_0" >> "$LOG"\n', newline="\n")
    (tools / "git").chmod(0o755)
    (tmp_path / "s.sh").write_text('export PATH="$TOOLS:$PATH"\nTOOLS_POSIX="$(cd "$TOOLS" && pwd)"; export PATH="$TOOLS_POSIX:$PATH"\n' + scripts.pop(), newline="\n")
    for head, code in ((COMMIT, 0), ("a" * 40, 1)):
        log = tmp_path / f"log{code}"
        r = subprocess.run([_bash(), "--noprofile", "--norc", "-eo", "pipefail", str(tmp_path / "s.sh")], capture_output=True, text=True, timeout=60, env={
            **os.environ, "TOOLS": tools.as_posix(), "LOG": log.as_posix(), "HEAD_IS": head, "GITHUB_WORKSPACE": (tmp_path / f"w{code}").as_posix(), "GITHUB_SHA": COMMIT,
            "GITHUB_REPOSITORY": "o/r", "FETCH_TOKEN": TOKEN})
        assert r.returncode == code, r.stderr
        calls = [x.split(" | ") for x in log.read_text().splitlines()]
        secret = base64.b64encode(f"x-access-token:{TOKEN}".encode()).decode()
        assert [c[0] for c in calls][1:] == [f"fetch -q --depth 1 --no-tags https://github.com/o/r.git {COMMIT}", "checkout -q --detach FETCH_HEAD", "rev-parse HEAD"]
        assert calls[1][1] == f"AUTHORIZATION: basic {secret}" and r.stdout.strip() == f"::add-mask::{secret}" and TOKEN not in r.stdout + r.stderr


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    """The text that the build gives to the login shell, in a real bash with stand-ins for python and /workspace. ``broken`` breaks one step."""
    if _bash() is None:
        pytest.skip("needs bash")
    root = tmp_path_factory.mktemp("probe")

    def go(name, broken=None, text=B.LOGIN, **environment):
        tools, place = root / f"{name}-t", root / f"{name}-w"
        tools.mkdir(), place.mkdir()
        for tool in ("python", "touch", "rm"):
            body = {"python": "echo 2.14.0+cu130"}.get(tool, "exit 0")
            (tools / tool).write_text(f"#!/bin/bash\n{body}\n" + ("exit 1\n" if broken == tool else ""), newline="\n")
            if broken == tool and tool != "python":
                (tools / tool).write_text("#!/bin/bash\nexit 1\n", newline="\n")
            (tools / tool).chmod(0o755)
        if broken == "no python":
            (tools / "python").unlink()
        if broken == "no workspace":
            place.rmdir()
        lead = f'PATH="$(cd "{tools.as_posix()}" && pwd)"\n'
        e = {k: v for k, v in os.environ.items() if not k.startswith(("RUNPOD", "HF_", "TRANSFORMERS"))}
        e = {**e, "RUNPOD_POD_ID": "imagecheck", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", **environment}
        r = subprocess.run([_bash(), "--noprofile", "--norc"], input=(lead + text.replace("/workspace", f'"{place.as_posix()}"')).encode(), capture_output=True, timeout=60,
                           env={k: v for k, v in e.items() if v is not None})
        return r.returncode, dict(x.split("=", 1) for x in r.stdout.decode().splitlines() if "=" in x), r.stdout.decode()
    return go


def test_the_login_probe_says_everything_when_all_steps_succeed(probe):
    code, said, _ = probe("good")
    assert code == 0 and list(said) == list(B.LOGIN_EXPECTED) and said["python"].endswith("/python") and {k: v for k, v in said.items() if k not in ("shell", "python", "workspace")} == {
        "torch": "2.14.0+cu130", "pod": "imagecheck", "injected": "absent", "offline": "11", "complete": "yes"}


@pytest.mark.parametrize("name, broken, environment", [
    ("a", "python", {}), ("b", "no python", {}), ("c", "touch", {}), ("d", "rm", {}), ("e", "no workspace", {}), ("f", None, {"RUNPOD_POD_ID": None}), ("g", None, {"HF_HUB_OFFLINE": None})])
def test_a_failed_step_of_the_login_probe_is_not_hidden_by_the_next(probe, name, broken, environment):
    """python prints the right version and ends with 1: a later step that succeeds must not cover it."""
    code, said, text = probe(name, broken, **environment)
    assert code != 0 and "complete" not in said, text


def test_a_text_that_was_cut_is_not_complete(probe):
    code, said, _ = probe("cut", text=B.LOGIN[:B.LOGIN.index("cd ")])
    assert code == 0 and "complete" not in said and "workspace" not in said


def test_an_injected_key_is_seen_by_the_probe(probe):
    assert probe("key", RUNPOD_API_KEY="simulated")[1]["injected"] == "simulated"
