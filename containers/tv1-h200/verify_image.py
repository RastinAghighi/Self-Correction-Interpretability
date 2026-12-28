"""What the built TV-1 image contains, judged by the reviewed sources (TV-1-P7). build_image.py runs this file INSIDE the image, from a read-only
mount of the checkout, without a network, a GPU, a model file or a credential:

    docker run --rm --network none --read-only --tmpfs /tmp -v CHECKOUT:/repository:ro IMAGE /opt/venv/bin/python /repository/containers/tv1-h200/verify_image.py

It prints one JSON object and ends with 0 only if every check holds. It is about SOFTWARE. Driver, GPU, native BF16 and memory are judged on the real
machine by `tv.py check-environment --inspect-machine`; a passed image check says nothing about them and qualifies nothing."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
IMPORTS = ("torch", "transformers", "tokenizers", "safetensors", "numpy", "pydantic", "yaml")
COPIED = {"tv1-h200.txt": "constraints", "models-test.lock.txt": "constraints", "start_ssh.py": "containers/tv1-h200", "sshd_config": "containers/tv1-h200"}
NOT_JUDGED = ["driver", "driver_cuda", "accelerator", "compute_capability", "bf16", "device memory"]


def software_problems(spec, software: dict, installed: dict) -> list[str]:
    """The approved comparison of environment.py. What only a real machine shows is filled in from the specification, so it cannot be judged here;
    NOT_JUDGED names it in the evidence."""
    from selfcorr.validation.technical.environment import environment_problems

    machine = {"driver": "not judged", "driver_cuda": spec.driver_cuda_at_least, "compute_capability": spec.compute_capability, "bf16": "native"}
    return environment_problems(spec, {**software, **machine}, {"device": spec.accelerator}, installed)


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def lock_versions(text: str) -> dict[str, str]:
    return {canonical(m[1]): m[2] for m in re.finditer(r"^([\w.-]+)==(\S+)", text, re.M)}


def against_the_lock(lock: dict[str, str], resolved: list[str]) -> tuple[list[str], list[str]]:
    """What differs from the lock, and what the lock does not name: libraries that the CUDA wheel of torch asks for itself, and pip."""
    have = {canonical(x.split("==")[0]): x.split("==")[1] for x in resolved}
    return ([f"{k} {v}, {lock[k]} is locked" for k, v in sorted(have.items()) if k in lock and v.partition("+")[0] != lock[k]],
            [f"{k}=={v}" for k, v in sorted(have.items()) if k not in lock])


def carried_problems(root: Path, repository: Path, environ) -> list[str]:
    """What must not be in the image, and whether the four copied files are those of the reviewed checkout."""
    out = [f"{p.name} is in the image" for p in sorted((root / "etc/ssh").glob("ssh_host_*"))]
    out += [f"{p} is in the image" for p in ("etc/ssh/tv1_authorized_keys", "root/.ssh/authorized_keys") if (root / p).exists()]
    out += [f"/workspace holds {p.name}" for p in sorted((root / "workspace").glob("*"))]
    out += [f"the variable {k} is set in the image" for k in sorted(environ) if re.search(r"(?i)key|token|secret|password|credential", k)]
    here = {p.name for p in (root / "opt/tv1").glob("*")}
    out += [f"/opt/tv1 holds {n}" for n in sorted(here - set(COPIED))]
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    return out + [f"/opt/tv1/{n} is not the reviewed file" for n, d in COPIED.items() if n not in here or digest(root / "opt/tv1" / n) != digest(repository / d / n)]


def main() -> int:
    sys.path.insert(0, str(REPOSITORY / "src"))
    from selfcorr.validation.technical.environment import installed_packages, load_environment, resolved_dependencies
    from selfcorr.validation.technical.preflight import software_identity

    problems: list[str] = []
    modules = {}
    for name in IMPORTS:
        try:
            modules[name] = importlib.import_module(name)
        except Exception as e:  # noqa: BLE001 - any failure means that the package is unusable
            problems.append(f"import of {name} failed: {type(e).__name__}")
    spec, torch = load_environment(), modules.get("torch")
    software = {**software_identity(), "cuda_runtime": str(torch.version.cuda) if torch else "unavailable"}
    installed, resolved = installed_packages(spec), resolved_dependencies()
    problems += software_problems(spec, software, installed)
    if torch and torch.__version__ != f"{spec.packages['torch']}+{spec.torch_build}":
        problems.append(f"the imported torch says {torch.__version__}")
    different, unlocked = against_the_lock(lock_versions((REPOSITORY / "constraints/models-test.lock.txt").read_text(encoding="utf-8")), resolved)
    problems += different + carried_problems(Path("/"), REPOSITORY, os.environ)
    if sys.prefix != "/opt/venv":
        problems.append(f"the environment is {sys.prefix}")

    def runs(what: str, *argv: str) -> None:
        r = subprocess.run([sys.executable, *argv], capture_output=True, text=True, timeout=600)
        if r.returncode:
            problems.append(f"{what} ended with {r.returncode}: {(r.stdout + r.stderr).strip()[-400:]}")

    runs("pip check", "-m", "pip", "check")
    with tempfile.TemporaryDirectory() as d:                          # the offline preparation: it loads nothing and starts nothing
        runs("tv.py prepare", str(REPOSITORY / "scripts/tv.py"), "prepare", "--phase", "TV-1", "--no-standard-storage-boundary", "--out", f"{d}/prepared")
    system = subprocess.run(["dpkg-query", "-W", "-f", "${Package}=${Version}\n", "openssh-server", "python3.12", "git"], capture_output=True, text=True).stdout.split()
    print(json.dumps({"document": "tv-image-software/1", "passed": not problems, "problems": problems, "specification_sha256": spec.sha256,
                      "software": {k: software[k] for k in ("os", "machine", "python", "cuda_runtime")}, "installed": installed,
                      "resolved_dependencies": resolved, "not_in_the_lock": unlocked, "system_packages": system, "not_judged_here": NOT_JUDGED}))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
