"""Build, verify and, only if separately authorized, publish the TV-1 image (TV-1-P7). Run by .github/workflows/tv1-image.yml on a GitHub-hosted runner;
standard library only. NEVER RUN against a real Docker or a real registry before that workflow is dispatched with permission.

    python3 -I build_image.py authorize            the inputs of the dispatch against the repository, the commit and the run; nothing else
    python3 -I build_image.py build --work DIR     authorize, build once, verify the software and the SSH access of exactly that image
    python3 -I build_image.py publish --work DIR   authorize, push exactly the verified image, compare with what the registry has
    python3 -I build_image.py report --work DIR    the evidence, into the log and the summary of the run

`DIR/evidence.json` exists from the beginning of the build and is written again after each phase, also after a refusal or a defect. A verified image is a software statement; it qualifies no machine."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPOSITORY = "RastinAghighi/Self-Correction-Interpretability"
BRANCHES = ("refs/heads/activations", "refs/heads/main")
IMAGE = "ghcr.io/rastinaghighi/self-correction-tv1-h200"
BUILD, PUBLISH = "build-and-verify", "build-verify-and-publish"
BASE_IMAGE = "docker.io/library/ubuntu:24.04"
PLATFORM = "linux/amd64"
CONTEXT = {"Dockerfile": "containers/tv1-h200", "start_ssh.py": "containers/tv1-h200", "sshd_config": "containers/tv1-h200",
           "tv1-h200.txt": "constraints", "models-test.lock.txt": "constraints"}
# An ESTIMATE for the downloaded wheels and their unpacked layer. No real build was measured; the evidence of the first one replaces it.
NEEDED_BYTES = 14 * 2**30
RESERVE_BYTES = 2**20                                                 # kept for the evidence, if the build fills the disk
LONGEST_SECONDS = 900                                                 # one command that is not the build or the push
FULL_DISK = re.compile(r"no space left on device|ENOSPC|disk quota exceeded", re.I)
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
PASSED_ON = ("PATH", "HOME", "LANG", "TMPDIR", "DOCKER_HOST", "DOCKER_CONFIG", "XDG_RUNTIME_DIR")          # never a token
EFFECTIVE = {"passwordauthentication": "no", "kbdinteractiveauthentication": "no", "pubkeyauthentication": "yes", "authenticationmethods": "publickey",
             "permitemptypasswords": "no", "hostbasedauthentication": "no", "usepam": "no",
             "permituserenvironment": "no", "allowtcpforwarding": "no", "authorizedkeysfile": "/etc/ssh/tv1_authorized_keys", "allowusers": "root"}
# Read by a login shell from its standard input. Each step stands alone, so that `set -e` ends the shell with the first failure: it would not see one
# inside the argument of another command or before the end of an `&&` list. The last line shows that the whole text was executed.
LOGIN = r"""set -eu
echo "shell=$0"
python="$(command -v python)"
echo "python=$python"
torch="$(python -c 'import torch; print(torch.__version__)')"
echo "torch=$torch"
echo "pod=$RUNPOD_POD_ID"
echo "injected=${RUNPOD_API_KEY-absent}"
echo "offline=$HF_HUB_OFFLINE$TRANSFORMERS_OFFLINE"
cd /workspace
touch .check
rm .check
echo "workspace=$PWD"
echo "complete=yes"
"""
LOGIN_EXPECTED = {"shell": "-bash", "python": "/opt/venv/bin/python", "torch": "2.14.0+cu130", "pod": "imagecheck", "injected": "absent", "offline": "11",
                  "workspace": "/workspace", "complete": "yes"}
# Every one of them, and no other, has to be exactly true before an image counts as verified, and again before it is published.
SSH_CHECKS = ("without a key it refuses to start", "with a malformed key it refuses to start", "the registered key logs in", "nothing but the daemon runs",
              "a login shell has the approved environment", "a single command has the approved Python", "another key is refused",
              "nothing but a public key is offered", "the effective configuration is the reviewed one", "a stop ends it with 0")
SCOPE = "software and SSH access of one image; no GPU, driver, numerical or scientific qualification"
EVIDENCE = {"document", "status", "scope", "publication", "operation", "source", "run", "platform", "base", "build_inputs_sha256", "docker", "disk_free_bytes",
            "disk_estimated_need_bytes", "build_seconds", "image", "software", "ssh"}
SOFTWARE = {"document", "passed", "problems", "specification_sha256", "software", "installed", "resolved_dependencies", "not_in_the_lock", "system_packages",
            "not_judged_here"}
NOT_JUDGED = ["driver", "driver_cuda", "accelerator", "compute_capability", "bf16", "device memory"]          # verify_image.py says the same
PACKAGES = ("torch", "transformers", "tokenizers", "safetensors", "numpy")


class Refused(Exception):
    """A decision against the operation, or a check that did not hold."""


class Host:
    """The commands of the runner. They get a small environment without the token; tests replace this class."""

    def __init__(self, environ=os.environ):
        self.environ = {k: environ[k] for k in PASSED_ON if k in environ}

    def run(self, *argv: str, input: Optional[str] = None, show: bool = False) -> subprocess.CompletedProcess:
        if not show:
            try:
                r = subprocess.run(argv, input=(input or "").encode(), capture_output=True, env=self.environ, timeout=LONGEST_SECONDS)
            except subprocess.TimeoutExpired:
                return subprocess.CompletedProcess(argv, 124, "", f"no end after {LONGEST_SECONDS} s")
            return subprocess.CompletedProcess(argv, r.returncode, r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace"))
        kept: list[str] = []
        with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=self.environ, encoding="utf-8",
                              errors="replace") as p:
            for line in p.stdout:                                     # type: ignore[union-attr]
                print(line, end="", flush=True)
                kept = [*kept[-399:], line]
        return subprocess.CompletedProcess(argv, p.returncode, "".join(kept), "")

    def raw(self, *argv: str) -> bytes:
        """Unchanged bytes of the output, for a digest."""
        try:
            r = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, env=self.environ, timeout=LONGEST_SECONDS)
        except subprocess.TimeoutExpired:
            raise Refused(f"{' '.join(argv[:4])} had no end after {LONGEST_SECONDS} s") from None
        if r.returncode:
            raise Refused(f"{' '.join(argv[:4])} ended with {r.returncode}: {r.stderr.decode('utf-8', 'replace').strip()[-300:]}")
        return r.stdout

    def free(self, path: str) -> int:
        return shutil.disk_usage(path if os.path.isdir(path) else "/").free

    sleep = staticmethod(time.sleep)


def local_name(x: dict) -> str:
    """The name of the image of this one run, on this runner only."""
    return f"tv1-local:{x['source']['commit']}-{x['run']['id']}"


def confirmation_for(commit: str) -> str:
    return f"PUBLISH {IMAGE} FROM {commit}"


def authorize(e) -> dict:
    """The one decision about what this run may do, from the inputs of THIS dispatch. No input is repeated in a message."""
    get = lambda k: e.get(k, "")  # noqa: E731
    operation, commit, said = get("TV1_OPERATION"), get("TV1_SOURCE_COMMIT"), get("TV1_CONFIRMATION")
    wrong = [text for bad, text in (
        (get("GITHUB_EVENT_NAME") != "workflow_dispatch", "the run was not started by hand"),
        (get("GITHUB_REPOSITORY") != REPOSITORY or get("GITHUB_SERVER_URL") != "https://github.com", "this is another repository"),
        (get("GITHUB_REF") not in BRANCHES, "the workflow was dispatched on another branch"),
        (not re.fullmatch(r"[0-9a-f]{40}", commit), "source_commit is no complete lower-case commit id"),
        (commit != get("GITHUB_SHA"), "source_commit is not the commit on which the workflow was dispatched"),
        (operation not in (BUILD, PUBLISH), "the operation is unknown"),
        (not re.fullmatch(r"[1-9][0-9]{0,19}", get("GITHUB_RUN_ID")), "the run has no id")) if bad]
    if operation == PUBLISH:
        if said != confirmation_for(commit):
            wrong.append("the confirmation of the publication is missing or is not the exact sentence for this commit")
        if get("GITHUB_RUN_ATTEMPT") != "1":
            wrong.append("a repeated run would use the authorization of an earlier one; dispatch a new run")
    elif said:
        wrong.append("a confirmation was given for an operation that publishes nothing")
    if wrong:
        raise Refused("; ".join(wrong))
    return {"operation": operation, "source": {"repository": REPOSITORY, "commit": commit, "ref": get("GITHUB_REF")},
            "run": {"id": get("GITHUB_RUN_ID"), "attempt": get("GITHUB_RUN_ATTEMPT"), "requested_by": get("GITHUB_ACTOR")}}


def base_image(text: str) -> tuple[str, dict]:
    """The reference of the reviewed base image, from base_image.json of the reviewed commit."""
    try:
        r = json.loads(text)
    except (ValueError, RecursionError):
        r = None
    if not isinstance(r, dict) or set(r) != {"format", "image", "digest", "reviewed"} or r["format"] != "tv-base-image/1":
        raise Refused("base_image.json is malformed")
    if r["image"] != BASE_IMAGE:
        raise Refused(f"the base image has to be {BASE_IMAGE}")
    if r["digest"] is None:
        raise Refused("nobody has reviewed a digest of the base image (containers/tv1-h200/base_image.json)")
    if not isinstance(r["digest"], str) or not DIGEST.fullmatch(r["digest"]) or len(set(r["digest"][7:])) == 1:
        raise Refused("the digest of the base image is malformed")
    v = r["reviewed"]
    if not isinstance(v, dict) or set(v) != {"by", "at", "seen_in"} or not all(isinstance(x, str) and x.strip() for x in v.values()):
        raise Refused("the digest of the base image needs a review: by, at, seen_in")
    return f"{BASE_IMAGE}@{r['digest']}", r


def stage_context(root: Path, target: Optional[Path]) -> dict[str, str]:
    """Exactly five files in a new directory, and their digests. Nothing else of the checkout can reach the build. Without ``target`` only the digests."""
    if target is not None:
        target.mkdir(parents=True)
    out = {}
    for name, folder in CONTEXT.items():
        source = root / folder / name
        if source.is_symlink() or not source.is_file():
            raise Refused(f"{folder}/{name} is no ordinary file")
        try:
            data = source.read_bytes()
        except OSError:
            raise Refused(f"{folder}/{name} is not readable") from None
        if b"\r" in data:
            raise Refused(f"{folder}/{name} has line endings of Windows")
        if target is not None:
            (target / name).write_bytes(data)
        out[f"{folder}/{name}"] = hashlib.sha256(data).hexdigest()
    return out


def _texts(value, least: int = 0) -> bool:
    return type(value) is list and len(value) >= least and all(type(x) is str and x for x in value)


def _whole(value, least: int = 0) -> bool:
    return type(value) is int and value >= least                      # a Boolean is no number here


def _fields(value, names) -> bool:
    return type(value) is dict and set(value) == set(names)


def _reviewed(root: Path, name: str) -> str:
    try:
        return (root / name).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        raise Refused(f"{name} of the checkout is not readable") from None


def software_gaps(got, root: Path) -> list[str]:
    """Why the result of verify_image.py is incomplete, contradicts itself or is about other versions than the two reviewed lists of the checkout."""
    pins, lock = (_reviewed(root, f"constraints/{n}") for n in ("tv1-h200.txt", "models-test.lock.txt"))
    if not _fields(got, SOFTWARE) or got["document"] != "tv-image-software/1":
        return ["it is no complete tv-image-software/1"]
    out = []
    if got["passed"] is not True or got["problems"] != []:
        out.append("it does not state success without a problem")
    want = dict(re.findall(r"^([\w-]+)==(\S+)$", pins, re.M))
    if set(want) != set(PACKAGES) or got["installed"] != want:
        out.append("the installed packages are not the approved ones")
    build = re.fullmatch(r"\S+\+cu(\d\d)(\d)", want.get("torch", ""))
    x = got["software"]
    if not _fields(x, ("os", "machine", "python", "cuda_runtime")) or not _texts(list(x.values())) or build is None or not re.fullmatch(r"3\.12\.\d+", x["python"]) or (
            x["os"], x["machine"], x["cuda_runtime"]) != ("ubuntu 24.04", "x86_64", f"{build[1]}.{build[2]}"):
        out.append("operating system, architecture, Python or CUDA runtime are not the approved ones")
    if not _texts(got["resolved_dependencies"]) or not all(re.fullmatch(r"[^\s=]+==[^\s=]+", d) for d in got["resolved_dependencies"]):
        out.append("the resolved packages are not named")
    else:
        pairs = [_package(d) for d in got["resolved_dependencies"]]
        have, locked = dict(pairs), dict(_package(d) for d in re.findall(r"^[\w.-]+==\S+", lock, re.M))
        for name in re.findall(r"^([A-Za-z][\w-]*)(?:==\S+)?$", pins, re.M):          # what was asked for: once, and in the version of the pin
            version, name = want.get(name), _package(name)[0]
            found = [v for k, v in pairs if k == name]
            if len(found) != 1 or version and found[0] not in (version, version.partition("+")[0]):
                out.append(f"{name} is not resolved once in the approved version")
        out += [f"{k} {v} is resolved and {locked[k]} is locked" for k, v in sorted(have.items()) if k in locked and v.partition("+")[0] != locked[k]]
        if got["not_in_the_lock"] != [f"{k}=={v}" for k, v in sorted(have.items()) if k not in locked]:
            out.append("the packages outside the lock are not the stated ones")
    if not _texts(got["system_packages"]) or sorted(d.partition("=")[0] for d in got["system_packages"] if d.partition("=")[2]) != ["git", "openssh-server", "python3.12"]:
        out.append("the packages of the system are not named")
    if got["not_judged_here"] != NOT_JUDGED or type(got["specification_sha256"]) is not str or not re.fullmatch(r"[0-9a-f]{64}", got["specification_sha256"]):
        out.append("the specification or what was not judged is not named")
    return out


def _package(text: str) -> tuple[str, str]:
    name, _, version = text.partition("==")
    return re.sub(r"[-_.]+", "-", name).lower(), version


def evidence_gaps(x, now: dict, root: Path) -> list[str]:
    """Why this is not the complete evidence of a verified and unpublished image of the authorized run ``now`` and the checkout ``root``. The build asks
    before it says `verified`, the publication before it touches the registry. The stated status alone means nothing."""
    if type(x) is not dict or x.get("document") != "tv-image-evidence/1":
        return ["it is no tv-image-evidence/1"]
    if set(x) != EVIDENCE:
        return [f"fields are missing or unexpected: {', '.join(sorted(EVIDENCE - set(x)) or ['more than the known ones'])}"]
    out = []
    if x["status"] != "verified" or x["publication"] != {"status": "none"} or x["scope"] != SCOPE:
        out.append("it is not the evidence of a verified and unpublished image")
    if {k: x[k] for k in now} != now:
        out.append("it belongs to another operation, commit or run")
    record = base_image(_reviewed(root, "containers/tv1-h200/base_image.json"))[1]
    b = x["base"]
    if x["platform"] != PLATFORM or not _fields(b, ("image", "reviewed_digest", "reviewed", "local_image_id")) or (b["image"], b["reviewed_digest"], b["reviewed"]) != (
            record["image"], record["digest"], record["reviewed"]) or type(b["local_image_id"]) is not str or not DIGEST.fullmatch(b["local_image_id"]):
        out.append("the base image is not the reviewed one")
    if x["build_inputs_sha256"] != stage_context(root, None):
        out.append("the build inputs are not those of the checkout")
    i = x["image"]
    if not _fields(i, ("local_image_id", "size_bytes")) or type(i["local_image_id"]) is not str or not DIGEST.fullmatch(i["local_image_id"]) or not _whole(i["size_bytes"], 1) or (
            type(b) is dict and i["local_image_id"] == b.get("local_image_id")):
        out.append("the local image is not named")
    d, free = x["docker"], x["disk_free_bytes"]
    if not _fields(d, ("root", "version", "storage")) or not _texts(list(d.values())) or not _fields(free, ("before", "after the build", "after the verification")) or not all(
            map(_whole, free.values())) or x["disk_estimated_need_bytes"] != NEEDED_BYTES or free["before"] < NEEDED_BYTES or not _whole(x["build_seconds"]):
        out.append("the record of the runner is not complete")
    out += [f"software: {p}" for p in software_gaps(x["software"], root)]
    if not _fields(x["ssh"], SSH_CHECKS) or not all(v is True for v in x["ssh"].values()):
        out.append("the SSH checks are not exactly the required ones, each exactly true")
    return out


def _once(pairs: list) -> dict:
    """No name twice in one object: the last one would win without a word."""
    if len({k for k, _ in pairs}) != len(pairs):
        raise ValueError("a name stands twice")
    return dict(pairs)


class Operation:
    def __init__(self, work: Path, environ, host, root: Path = ROOT):
        self.work, self.environ, self.host, self.root = work, environ, host, root
        self.file = work / "evidence.json"
        self.evidence: dict = {}

    # -- evidence ----------------------------------------------------------------------------------------------------------------------------

    def save(self) -> None:
        self.work.mkdir(parents=True, exist_ok=True)
        new = self.file.with_suffix(".new")
        new.write_text(redacted(json.dumps(self.evidence, indent=1), self.environ) + "\n", encoding="utf-8")
        os.replace(new, self.file)

    def end(self, status: str, why: Optional[BaseException] = None) -> None:
        """The last state. A full disk must neither hide the reason nor lose the evidence: the reserve is given back first, and the log has it too."""
        self.evidence["status"] = status
        if why is not None:
            self.evidence["refusal"] = str(why) if isinstance(why, Refused) else f"unexpected {type(why).__name__}, a defect of this program or of an answer"
        try:
            (self.work / "reserve").unlink(missing_ok=True)
            self.save()
        except OSError as e:
            print(f"the evidence could not be saved ({type(e).__name__}); it is:\n{redacted(json.dumps(self.evidence), self.environ)}", flush=True)

    def ok(self, *argv: str, what: str, **k) -> str:
        r = self.host.run(*argv, **k)
        if r.returncode:
            text = f"{r.stdout}\n{r.stderr}"
            if FULL_DISK.search(text):
                raise Refused(f"{what}: the disk of the runner is full. The image does not fit on this runner; no other runner is chosen automatically")
            raise Refused(f"{what} ended with {r.returncode}: {text.strip()[-400:]}")
        return r.stdout

    def disk(self, when: str) -> int:
        free = self.host.free(self.evidence["docker"]["root"])
        self.evidence["disk_free_bytes"][when] = free
        return free

    def inspect(self, name: str) -> dict:
        found = json.loads(self.ok("docker", "image", "inspect", name, what="the inspection of the image"))
        if len(found) != 1:
            raise Refused("the image is not one image")
        return found[0]

    # -- build and verification --------------------------------------------------------------------------------------------------------------

    def build(self) -> None:
        if self.file.exists():
            raise Refused("this directory holds the evidence of an operation already")
        self.evidence = {"document": "tv-image-evidence/1", "status": "started, not finished", "scope": SCOPE,
                         "publication": {"status": "none"}}
        try:
            self.save()
            (self.work / "reserve").write_bytes(b"\1" * RESERVE_BYTES)
            self._build()
        except BaseException as e:
            self.end("refused" if isinstance(e, Refused) else "failed", e)
            raise
        self.end("verified")

    def _build(self) -> None:
        x = self.evidence
        x.update(authorize(self.environ))
        commit = x["source"]["commit"]
        git = lambda *a: self.ok("git", "-C", str(self.root), *a, what="git").strip()  # noqa: E731
        if git("rev-parse", "HEAD") != commit or git("status", "--porcelain", "--untracked-files=all", "--ignored"):
            raise Refused("the checkout is not exactly the reviewed commit")
        base, record = base_image(_reviewed(self.root, "containers/tv1-h200/base_image.json"))
        x["platform"] = PLATFORM
        x["base"] = {"image": BASE_IMAGE, "reviewed_digest": record["digest"], "reviewed": record["reviewed"]}
        x["build_inputs_sha256"] = stage_context(self.root, self.work / "context")
        root, version, driver = (self.ok("docker", "info", "--format", "{{.DockerRootDir}}\n{{.ServerVersion}}\n{{.Driver}}", what="docker info").split("\n") + ["", ""])[:3]
        x["docker"], x["disk_free_bytes"] = {"root": root, "version": version, "storage": driver}, {}
        x["disk_estimated_need_bytes"] = NEEDED_BYTES
        if (free := self.disk("before")) < NEEDED_BYTES:
            raise Refused(f"the runner has {free} bytes free and about {NEEDED_BYTES} are needed (an estimate). Nothing was built, and no other runner is chosen")
        self.ok("docker", "pull", "--quiet", "--platform", PLATFORM, base, what="the download of the base image")
        b = self.inspect(base)
        if (b["Os"], b["Architecture"]) != ("linux", "amd64") or not any(d.endswith("@" + record["digest"]) for d in b.get("RepoDigests") or []):
            raise Refused("the base image is not the reviewed one")
        x["base"]["local_image_id"] = b["Id"]
        name = local_name(x)
        self.save()
        began = time.monotonic()
        try:
            self.ok("docker", "build", "--platform", PLATFORM, "--build-arg", f"BASE={base}", "--provenance=false", "--sbom=false", "--progress=plain",
                    "--label", f"org.opencontainers.image.source=https://github.com/{REPOSITORY}", "--label", f"org.opencontainers.image.revision={commit}",
                    "--tag", name, str(self.work / "context"), what="the build", show=True)
        finally:
            x["build_seconds"] = round(time.monotonic() - began)
            self.disk("after the build")
        image = self.inspect(name)["Id"]                              # from here on only by this id, whichever store Docker uses
        if not DIGEST.fullmatch(image):
            raise Refused("the build named no image")
        x["image"] = self.identity(image, commit)
        self.save()
        x["software"] = self.software(image)
        self.save()
        x["ssh"] = self.ssh(image)
        self.disk("after the verification")
        now = {k: x[k] for k in ("operation", "source", "run")}
        if gaps := evidence_gaps({**x, "status": "verified"}, now, self.root):
            raise Refused(f"the evidence of this build is not complete: {'; '.join(gaps)}")

    def identity(self, image: str, commit: str) -> dict:
        i = self.inspect(image)
        c = i["Config"]
        if i["Id"] != image or (i["Os"], i["Architecture"]) != ("linux", "amd64"):
            raise Refused("the local image is not the built one or has another platform")
        if (c.get("Labels") or {}).get("org.opencontainers.image.revision") != commit:
            raise Refused("the image does not name the reviewed commit")
        if c.get("Entrypoint") or c.get("Cmd") != ["/usr/bin/python3.12", "-I", "/opt/tv1/start_ssh.py"]:
            raise Refused("the image starts something else")
        return {"local_image_id": image, "size_bytes": i.get("Size")}

    def software(self, image: str) -> dict:
        r = self.host.run("docker", "run", "--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp", "-e", "HOME=/tmp", "-v", f"{self.root}:/repository:ro", image,
                          "/opt/venv/bin/python", "/repository/containers/tv1-h200/verify_image.py")
        try:
            got = json.loads(r.stdout.strip().split("\n")[-1])
        except ValueError:
            got = None
        if not isinstance(got, dict) or got.get("document") != "tv-image-software/1":
            raise Refused(f"the check of the software gave no result: exit {r.returncode}, {r.stderr.strip()[-400:]}")
        self.evidence["software"] = got
        if r.returncode or got.get("passed") is not True or got.get("problems") != []:
            raise Refused(f"the software is not the approved one: {'; '.join(map(str, got.get('problems') or ['unknown']))}")
        if gaps := software_gaps(got, self.root):
            raise Refused(f"the result about the software is not complete: {'; '.join(gaps)}")
        return got

    def ssh(self, image: str) -> dict:
        """A real login over the loopback interface of the runner, with keys that are made here and thrown away."""
        folder, name, out = self.work / "ssh", f"tv1-check-{self.environ['GITHUB_RUN_ID']}", {}
        self.evidence["ssh"] = out

        def check(what: str, good: bool, detail: str = "") -> None:
            if what not in SSH_CHECKS or what in out:
                raise Refused(f"SSH: {what} is no check that is required once")
            out[what] = bool(good)
            if not good:
                raise Refused(f"SSH: {what} does not hold: {detail.strip()[-300:]}")

        for what, more in (("without a key it refuses to start", ()), ("with a malformed key it refuses to start", ("-e", "PUBLIC_KEY=ssh-ed25519 AAAA"))):
            r = self.host.run("docker", "run", "--rm", "--network", "none", *more, image)
            check(what, r.returncode == 64 and "No SSH daemon was started" in r.stderr, f"exit {r.returncode} {r.stderr}")
        folder.mkdir(mode=0o700)
        try:
            for k in ("registered", "stranger"):
                self.ok("ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", k, "-f", str(folder / k), what="ssh-keygen")
            public = (folder / "registered.pub").read_text(encoding="utf-8").strip()
            self.ok("docker", "run", "--detach", "--name", name, "--publish", "127.0.0.1::22", "-e", f"PUBLIC_KEY={public}", "-e", "RUNPOD_POD_ID=imagecheck",
                    "-e", "RUNPOD_API_KEY=simulated", image, what="the start of the container")
            port = self.ok("docker", "port", name, "22/tcp", what="docker port").strip().rpartition(":")[2]

            def login(key: str, *command: str, more: tuple = (), input: str = ""):
                return self.host.run("ssh", "-T", "-F", "/dev/null", "-p", port, "-i", str(folder / key), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes", "-o",
                                     "ConnectTimeout=5", "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={folder / 'known_hosts'}", *more,
                                     "root@127.0.0.1", *command, input=input)

            for _ in range(30):
                r = login("registered", "true")
                if r.returncode == 0:
                    break
                self.host.sleep(1)
            check("the registered key logs in", r.returncode == 0, r.stderr)
            processes = self.ok("docker", "top", name, "-eo", "pid,args", what="docker top").strip().split("\n")[1:]
            check("nothing but the daemon runs", bool(processes) and all(re.match(r"\s*\d+\s+(sshd: |/usr/sbin/sshd |\[sshd\])", p) for p in processes), " | ".join(processes))
            r = login("registered", input=LOGIN)                      # right words of a command that failed are no success
            said = [x for x in r.stdout.split("\n") if x.partition("=")[0] in LOGIN_EXPECTED]
            check("a login shell has the approved environment", r.returncode == 0 and said == [f"{k}={v}" for k, v in LOGIN_EXPECTED.items()],
                  f"exit {r.returncode} {said} {r.stderr}")
            r = login("registered", "command -v python")
            check("a single command has the approved Python", r.returncode == 0 and r.stdout.strip() == LOGIN_EXPECTED["python"], f"exit {r.returncode} {r.stdout} {r.stderr}")
            denied = lambda r: r.returncode == 255 and "Permission denied (publickey)." in r.stderr  # noqa: E731
            r = login("stranger", "true")
            check("another key is refused", denied(r), r.stderr)
            r = login("registered", "true", more=("-o", "PubkeyAuthentication=no", "-o", "PreferredAuthentications=none,password,keyboard-interactive"))
            check("nothing but a public key is offered", denied(r), r.stderr)
            have = dict(x.partition(" ")[::2] for x in self.ok("docker", "exec", name, "/usr/sbin/sshd", "-T", "-f", "/opt/tv1/sshd_config", what="sshd -T").split("\n"))
            check("the effective configuration is the reviewed one", all(have.get(k) == v for k, v in EFFECTIVE.items()) and have.get("permitrootlogin") in (
                "prohibit-password", "without-password"), repr({k: have.get(k) for k in (*EFFECTIVE, "permitrootlogin")}))
            self.ok("docker", "stop", "-t", "20", name, what="docker stop")
            code = self.ok("docker", "inspect", "--format", "{{.State.ExitCode}}", name, what="docker inspect").strip()
            check("a stop ends it with 0", code == "0", code)
        finally:
            self.host.run("docker", "rm", "--force", name)
            shutil.rmtree(folder, ignore_errors=True)                 # made above: keys without any use
        return out

    # -- publication -----------------------------------------------------------------------------------------------------------------------

    def publish(self) -> None:
        now = authorize(self.environ)                                 # this step decides for itself
        if now["operation"] != PUBLISH:
            raise Refused("this run is not authorized to publish")
        try:
            x = json.loads(self.file.read_text(encoding="utf-8"), object_pairs_hook=_once)
        except (OSError, ValueError, RecursionError):
            raise Refused("there is no readable evidence of a verified image") from None
        if gaps := evidence_gaps(x, now, self.root):
            raise Refused(f"the evidence is not that of a verified image of this run: {'; '.join(gaps)}")
        self.evidence = x
        image, commit = x["image"]["local_image_id"], now["source"]["commit"]
        if self.inspect(local_name(now))["Id"] != image:
            raise Refused("the evidence names another image than the one that this run built")
        self.identity(image, commit)
        token, user = self.environ.get("GITHUB_TOKEN", ""), now["run"]["requested_by"]
        if not token or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9\[\]-]{0,60}", user):
            raise Refused("the run has no token or no user for the registry")
        tag = f"{IMAGE}:{commit}-{now['run']['id']}"                  # no other run writes this tag
        x["publication"] = {"status": "started, not confirmed", "tag": tag}
        self.save()
        try:
            self.ok("docker", "tag", image, tag, what="docker tag")
            self.ok("docker", "login", "ghcr.io", "--username", user, "--password-stdin", what="the login at the registry", input=token)
            self.ok("docker", "push", tag, what="the push", show=True)
            x["publication"] = {"status": "published", "tag": tag, **self.published(tag, image)}
        except BaseException as e:
            self.end("publication not confirmed", e)
            raise
        finally:
            self.host.run("docker", "logout", "ghcr.io")
        self.end("published")

    def published(self, tag: str, image: str) -> dict:
        """What the registry really has, compared with the verified local image."""
        local = [d.partition("@")[2] for d in self.inspect(image).get("RepoDigests") or [] if d.partition("@")[0] == IMAGE]
        fetch = lambda ref: self.host.raw("docker", "buildx", "imagetools", "inspect", "--raw", ref)  # noqa: E731
        name = lambda data: "sha256:" + hashlib.sha256(data).hexdigest()  # noqa: E731
        try:
            top = fetch(tag)
            digest, manifest, platform = name(top), json.loads(top), None
            if "manifests" in manifest:                               # an index: the one manifest of the approved platform counts
                fit = [m["digest"] for m in manifest["manifests"] if (m.get("platform") or {}).get("os") == "linux" and m["platform"].get("architecture") == "amd64"]
                if len(fit) != 1:
                    raise Refused("the registry does not have exactly one manifest for linux/amd64")
                platform, inner = fit[0], fetch(f"{IMAGE}@{fit[0]}")
                if name(inner) != platform:
                    raise Refused("the registry returned another manifest than the one that was asked for")
                manifest = json.loads(inner)
            config = manifest["config"]["digest"]
        except (ValueError, KeyError, TypeError):
            raise Refused("the answer of the registry is no manifest") from None
        if local != [digest]:
            raise Refused("the digest of the push and the digest at the registry differ")
        if image not in (config, digest, platform):                   # the id is the configuration, or a manifest with the containerd store
            raise Refused("the registry has another image than the verified one")
        return {"registry_manifest_digest": digest, "platform_manifest_digest": platform or digest, "config_digest": config,
                "image_for_provisioned_json": f"{IMAGE}@{digest}", "visibility": "not changed and not looked at"}


def redacted(text: str, environ) -> str:
    """Nothing that looks like a credential, and never the token of the run, in evidence or a message."""
    token = environ.get("GITHUB_TOKEN", "")
    if token:
        text = text.replace(token, "[redacted]")
    return re.sub(r"\bgh[a-z]_[A-Za-z0-9_]{20,}|\bgithub_pat_\w{20,}|\brpa_\w{20,}|\bhf_\w{20,}|(?i:(?<=bearer )|(?<=basic ))[\w+/=.-]{16,}", "[redacted]", text)


def report(work: Path, environ) -> int:
    file = work / "evidence.json"
    if not file.is_file():
        print("there is no evidence file: the operation refused before it began, or it could not write one. The log of the step before says which")
        return 0
    text = redacted(file.read_text(encoding="utf-8", errors="replace"), environ)
    digest = hashlib.sha256(text.encode()).hexdigest()
    print(f"evidence.json, sha256 {digest}\n{text}")
    if environ.get("GITHUB_STEP_SUMMARY"):
        with open(environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8", errors="replace", newline="\n") as f:
            try:
                status = str(json.loads(text)["status"])
            except (ValueError, KeyError, TypeError, RecursionError):
                status = "unreadable evidence"
            f.write(f"### TV-1 image: {status}\n\n`evidence.json`, SHA-256 `{digest}`\n\n```json\n{text}```\n")
    return 0


def main(argv=None, environ=os.environ, host=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("command", choices=["authorize", "build", "publish", "report"])
    p.add_argument("--work", type=Path)
    a = p.parse_args(argv)
    if a.command != "authorize" and a.work is None:
        p.error("--work is needed")
    try:
        if a.command == "report":
            return report(a.work, environ)
        if a.command == "authorize":
            print(f"authorized: {authorize(environ)['operation']}")
            return 0
        operation = Operation(a.work, environ, host or Host(environ))
        getattr(operation, a.command)()
        print(f"{operation.evidence['status']}: {operation.evidence['image']['local_image_id']}")
        return 0
    except Refused as e:
        said = redacted(str(e), environ).replace("%", "%25").replace("\r", " ").replace("\n", "%0A")
        print(f"::error::REFUSED: {said}")
        return 2
    except Exception as e:  # noqa: BLE001 - reported as what it is; the exit code fails the job
        print(f"::error::FAILED: unexpected {type(e).__name__}")
        traceback.print_exc()
        return 3


if __name__ == "__main__":
    sys.exit(main())
