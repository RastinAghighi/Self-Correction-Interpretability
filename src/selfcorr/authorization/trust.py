"""The trusted owner identity (M8; D-338).

A trust directory holds three files, none of them secret:

* ``trust.json``      - ``{"format": "selfcorr-trust/1", "purpose": "production" | "synthetic_test",
  "identity": "<name in allowed_signers>"}``;
* ``allowed_signers`` - exactly one OpenSSH ``allowed_signers`` line: that identity and its PUBLIC key;
* ``revocations.json``- ``{"plans": [...], "executions": [...], "decisions": [...]}`` identifiers no longer valid.

The production directory is a fixed absolute path, not an argument, environment variable or repository setting, so a
proposal, configuration file or caller cannot point verification at another identity. It must not be writable by the
account that runs the execution and must lie outside the source checkout. A synthetic test directory may be anywhere
and can never authorize a scientific plan.

Assumptions (outside what this code can establish): the owner's private key is not available to the executing account
or to any agent acting in it; an administrator installs and protects the production directory; the interpreter, this
package and the system OpenSSH binary are the reviewed ones. Code running as the same account can always bypass
checks in its own process - the signature makes consent verifiable, it does not sandbox the process.

M8.1 (D-346): the same configuration fixes WHERE executions are accounted for
(:attr:`TrustConfiguration.accounting_root`): one fixed directory per machine in production, prepared by the administrator next to the trust directory and, unlike
it, writable by the executing account. No caller, proposal or environment variable can choose another one, so an
approval has exactly one cumulative ledger.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..errors import SafetyGateError

TRUST_FORMAT = "selfcorr-trust/1"
_KEY_TYPES = ("ssh-ed25519", "sk-ssh-ed25519@openssh.com", "ecdsa-sha2-nistp256", "sk-ecdsa-sha2-nistp256@openssh.com")


class TrustRefused(SafetyGateError):
    """The trust configuration is missing, malformed, or could have been replaced by the execution itself."""


def production_trust_directory() -> Path:
    """Fixed per platform; deliberately not configurable."""
    return Path("C:/ProgramData/selfcorr/trust") if os.name == "nt" else Path("/etc/selfcorr/trust")


def production_accounting_directory() -> Path:
    """Fixed per platform; deliberately not configurable (M8.1, D-346)."""
    return Path("C:/ProgramData/selfcorr/accounting") if os.name == "nt" else Path("/var/lib/selfcorr/accounting")


@dataclass(frozen=True)
class TrustConfiguration:
    purpose: Literal["production", "synthetic_test"]
    identity: str
    directory: Path
    allowed_signers: str
    fingerprint: str                               # digest of identity + allowed_signers (reported, not trusted)

    def revocations(self) -> dict[str, frozenset]:
        """Read at every check: a revocation takes effect for an execution that is already running."""
        return _revocations(self.directory)

    @property
    def accounting_root(self) -> Path:
        """Where every execution approved under this identity is registered (M8.1, D-346)."""
        if self.purpose != "production":
            return self.directory / "accounting"
        root = production_accounting_directory()
        if not root.is_dir():
            raise TrustRefused("the production accounting directory does not exist: an administrator prepares it with "
                               "the trust configuration; without it cumulative use cannot be established")
        root = root.resolve()
        if root.is_relative_to(_source_checkout()):
            raise TrustRefused("the production accounting directory must lie outside the source checkout")
        return root


def _revocations(directory: Path) -> dict[str, frozenset]:
    data = _json(directory / "revocations.json")
    if set(data) != {"plans", "executions", "decisions"} or not all(
            isinstance(v, list) and all(isinstance(x, str) for x in v) for v in data.values()):
        raise TrustRefused("revocations.json is malformed; without a readable revocation list nothing is authorized")
    return {k: frozenset(v) for k, v in data.items()}


def _json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TrustRefused(f"trust configuration file {path.name} is missing or unreadable "
                           f"({type(exc).__name__})") from None
    if not isinstance(data, dict):
        raise TrustRefused(f"trust configuration file {path.name} is malformed")
    return data


def _writable(directory: Path) -> bool:
    """Whether THIS process could replace the trust configuration (a real attempt: permission bits and
    ``os.access`` are not reliable on every platform)."""
    for name in ("trust.json", "allowed_signers", "revocations.json"):
        try:
            with open(directory / name, "r+b"):
                return True
        except OSError:
            pass
    probe = directory / f".probe-{uuid.uuid4().hex}"
    try:
        with open(probe, "xb"):
            pass
    except OSError:
        return False
    probe.unlink(missing_ok=True)
    return True


def _source_checkout() -> Path:
    return Path(__file__).resolve().parents[3]


def _load(directory: Path, purpose: str) -> TrustConfiguration:
    if not directory.is_dir():
        raise TrustRefused(f"missing trust configuration: no {purpose} owner identity is enrolled")
    directory = directory.resolve()
    data = _json(directory / "trust.json")
    if set(data) != {"format", "purpose", "identity"} or data["format"] != TRUST_FORMAT:
        raise TrustRefused("trust.json is malformed or of an unknown format")
    if data["purpose"] != purpose:
        raise TrustRefused(f"this trust configuration is for {data['purpose']!r}, not {purpose!r}")
    identity = data["identity"]
    if not isinstance(identity, str) or not identity or any(c in identity for c in " \t\r\n,*?!\"") or \
            identity.startswith("-"):
        raise TrustRefused("the trusted identity is one plain name (no patterns or lists)")
    try:
        raw = (directory / "allowed_signers").read_text(encoding="utf-8")
    except (OSError, ValueError):
        raise TrustRefused("trust configuration file allowed_signers is missing or unreadable") from None
    lines = [x for x in raw.splitlines() if x.strip() and not x.lstrip().startswith("#")]
    if len(lines) != 1:
        raise TrustRefused(f"exactly one owner identity is trusted; allowed_signers has {len(lines)}")
    parts = lines[0].split()
    if len(parts) < 3 or parts[0] != identity or parts[1] not in _KEY_TYPES:
        raise TrustRefused("allowed_signers must name the trusted identity and one supported public key, without "
                           "options")
    _revocations(directory)
    return TrustConfiguration(purpose=purpose, identity=identity, directory=directory,  # type: ignore[arg-type]
                              allowed_signers=lines[0],
                              fingerprint=hashlib.sha256(" ".join(parts[:3]).encode("utf-8")).hexdigest())


def load_production_trust() -> TrustConfiguration:
    d = production_trust_directory()
    if d.is_dir():
        if d.resolve().is_relative_to(_source_checkout()):
            raise TrustRefused("the production trust configuration must lie outside the source checkout")
        if _writable(d):
            raise TrustRefused("the production trust configuration is writable by the executing account, so the "
                               "execution could replace the identity that approves it")
    return _load(d, "production")


def load_synthetic_trust(directory: Path) -> TrustConfiguration:
    """Disposable identities for offline tests. Verifies ``synthetic_test`` documents only."""
    return _load(Path(directory), "synthetic_test")


def production_trust_available() -> bool:
    try:
        load_production_trust()
    except TrustRefused:
        return False
    return True
