"""Start of the TV-1 container (TV-1-P7): check the public keys, make a host key, become the SSH daemon. Standard library only.

PUBLIC_KEY holds one or more lines ``ssh-ed25519 KEY [comment]``. If it is absent, or one line is anything else, the container ends with exit
code 64 and no daemon starts; there is no other way in. Nothing of TV-1 is started, downloaded or installed here.

The daemon replaces this process, so it is process 1: it gets the SIGTERM of a stop, ends with code 0, and the container ends with it. Work in a
session is then killed without a warning. The daemon gets a new environment: of everything that the provider put into the container, only the id of
the Pod reaches a session. A key that the provider injects as RUNPOD_API_KEY does not: it is not the separately approved read-only key."""

from __future__ import annotations

import base64
import binascii
import os
import re
import subprocess
import sys
from pathlib import Path

REFUSED = 64
ROOT = Path("/")
HOST_KEY, KEYS, CONFIG = "etc/ssh/ssh_host_ed25519_key", "etc/ssh/tv1_authorized_keys", "opt/tv1/sshd_config"
SESSION = {"PATH": "/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "PYTHONDONTWRITEBYTECODE": "1"}
HEAD = b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20"        # the type and the length of the key, as they stand before its 32 bytes
MAX_BYTES, MAX_KEYS = 8192, 8


class Refused(Exception):
    """Why no daemon starts. It never repeats the value."""


def authorized_keys(value: str | None) -> str:
    """The content of the file of keys: type and key of each line. Options and comments are not carried over."""
    if value is None or not value.strip():
        raise Refused("PUBLIC_KEY is missing or empty")
    if len(value) > MAX_BYTES:
        raise Refused("PUBLIC_KEY is too long")
    out: list[str] = []
    lines = [x for x in value.replace("\r\n", "\n").split("\n") if x.strip()]
    for n, line in enumerate(lines, 1):
        found = re.fullmatch(r"ssh-ed25519 ([A-Za-z0-9+/]{68})(?: [ -~]*)?", line.strip(" "))
        try:
            raw = base64.b64decode(found[1], validate=True) if found else b""
        except binascii.Error:
            raw = b""
        if len(raw) != len(HEAD) + 32 or not raw.startswith(HEAD):
            raise Refused(f"line {n} of PUBLIC_KEY is no plain Ed25519 public key")
        out.append(f"ssh-ed25519 {found[1]}\n")
    if len(out) > MAX_KEYS:
        raise Refused(f"PUBLIC_KEY has more than {MAX_KEYS} keys")
    return "".join(dict.fromkeys(out))


def session_environment(environ) -> dict[str, str]:
    pod = environ.get("RUNPOD_POD_ID", "")
    return {**SESSION, **({"RUNPOD_POD_ID": pod} if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", pod) else {})}


def write_private(path: Path, text: str) -> None:
    """A new file that only its owner reads, moved over an older one."""
    new = path.with_name(path.name + ".new")
    new.unlink(missing_ok=True)
    with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="ascii", newline="\n") as f:
        f.write(text)
    os.replace(new, path)


def daemon(environ, root: Path = ROOT) -> list[str]:
    """The command of the daemon. sshd reads only the first SetEnv, so all variables stand in one."""
    pairs = " ".join(f"{k}={v}" for k, v in session_environment(environ).items())
    return ["/usr/sbin/sshd", "-D", "-e", "-f", str(root / CONFIG), "-o", f"SetEnv {pairs}"]


def prepare(environ, run=subprocess.run, root: Path = ROOT) -> list[str]:
    keys = authorized_keys(environ.get("PUBLIC_KEY"))                 # before anything is written
    clean = {"PATH": SESSION["PATH"]}

    def step(what: str, *argv: str) -> str:
        r = run(argv, env=clean, stdin=subprocess.DEVNULL, capture_output=True, text=True)
        if r.returncode:
            raise Refused(f"{what} failed: {(r.stderr or '').strip()[-400:]}")
        return r.stdout

    (root / "run/sshd").mkdir(mode=0o755, parents=True, exist_ok=True)
    write_private(root / KEYS, keys)
    host = root / HOST_KEY
    if not host.exists():                                             # a container that is started again keeps its own
        step("ssh-keygen", "/usr/bin/ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "tv1-container", "-f", str(host))
    command = daemon(environ, root)
    step("the check of the SSH configuration", command[0], "-t", *command[3:])
    print(f"host key of this container: {step('ssh-keygen', '/usr/bin/ssh-keygen', '-l', '-f', str(host) + '.pub').strip()}")
    print(f"{keys.count(chr(10))} authorized key(s); the SSH daemon starts on port 22, and nothing else is started", flush=True)
    return command


def main(environ=os.environ, *, run=subprocess.run, execute=os.execve, root: Path = ROOT) -> int:
    os.umask(0o022)
    try:
        command = prepare(environ, run, root)
        execute(command[0], command, {"PATH": SESSION["PATH"]})
    except (Refused, OSError) as e:
        print(f"REFUSED: {e if isinstance(e, Refused) else type(e).__name__ + ' while the SSH daemon was prepared'}. No SSH daemon was started. "
              "Set PUBLIC_KEY to the registered Ed25519 public key and make a new container.", file=sys.stderr, flush=True)
        return REFUSED
    return REFUSED                                                    # only a replaced ``execute`` returns


if __name__ == "__main__":
    sys.exit(main())
