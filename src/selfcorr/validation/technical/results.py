"""Durable results of technical operations (TV-I2.2; IR1-IR22 foundation, RCX9, RE16; corrected in TV-I2.2.1, R2, R3).

One operation gives one directory with a ``result.json`` that is published last, exclusively and never rewritten. Nothing
here is evidence by being here: a result counts only with the digest that its execution committed to in the campaign
ledger. So the exact bytes are first staged under their digest, then committed there, then linked to their final name.
Tensors that later comparisons need are beside it in safetensors files whose SHA-256 it names:

* ``original``  - final states and logits of the ORIGINAL execution at the indices the reference rule asks for, as the
  validator saw them, with its row digests of the activations;
* ``reference`` - recomputed states (:class:`ReferenceStore`). They never stand in for an original.

A reader checks every digest again. Nothing is deleted."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Mapping, NamedTuple, Optional, Sequence

from ...errors import SafetyGateError, SchemaError
from ...storage.ids import content_digest
from .assignments import input_digest
from .bounded import BoundedStates
from .reference import REFERENCE_ORIGIN, CacheFreeState, ReferenceIdentity, reuse_problems

_OP = re.compile(r"^op-[0-9a-f]{24}$")
FORMAT = "tv-result/1"


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _save_payload(path: Path, payload: bytes) -> tuple[str, int]:
    """Written completely under another name, synchronized and then linked: a partial file never has the final name."""
    from ...generation.natural import create_exclusive_bytes

    path.parent.mkdir(parents=True, exist_ok=True)
    create_exclusive_bytes(path, payload)
    return hashlib.sha256(payload).hexdigest(), len(payload)


def _payload(tensors: Mapping[str, Any]) -> bytes:
    from safetensors.torch import save

    return save({k: v.contiguous() for k, v in tensors.items()})


def _save_tensors(path: Path, tensors: Mapping[str, Any]) -> tuple[str, int]:
    return _save_payload(path, _payload(tensors))


def _load_tensors(path: Path, sha256: str) -> dict[str, Any]:
    from safetensors.torch import load

    try:
        payload = path.read_bytes()
    except OSError:
        raise SchemaError(f"{path.name}: the tensor file is missing") from None
    if hashlib.sha256(payload).hexdigest() != sha256:
        raise SchemaError(f"{path.name}: the tensor file is not the recorded one")
    return load(payload)


class Result(NamedTuple):
    content: dict[str, Any]
    sha256: str


class ResultStore:
    def __init__(self, root: Path):
        self.root, self._hashed = Path(root), {}       # type: tuple[Path, dict[tuple, str]]

    def directory(self, key: str) -> Path:
        if not _OP.fullmatch(key):
            raise SchemaError(f"{key!r} is no operation")
        return self.root / key

    def save_tensors(self, key: str, name: str, tensors: Mapping[str, Any]) -> dict[str, Any]:
        sha, size = _save_tensors(self.directory(key) / f"{name}.safetensors", tensors)
        return {"file": f"{name}.safetensors", "sha256": sha, "bytes": size}

    def load_tensors(self, key: str, entry: Mapping[str, Any]) -> dict[str, Any]:
        name = str(entry["file"])
        if Path(name).name != name:
            raise SchemaError("a tensor file lies beside its result")
        return _load_tensors(self.directory(key) / name, str(entry["sha256"]))

    @staticmethod
    def serialize(key: str, content: Mapping[str, Any]) -> bytes:
        """The exact bytes of the result file."""
        from ...generation.natural import _bytes

        return _bytes({**content, "format": FORMAT, "operation": key})

    def _staged(self, key: str, sha256: str) -> Path:
        return self.directory(key) / f"staged-{sha256}.json"

    def stage(self, key: str, payload: bytes) -> str:
        """Complete and synchronized, under a name that nobody takes for a result."""
        sha = hashlib.sha256(payload).hexdigest()
        _save_payload(self._staged(key, sha), payload)
        return sha

    def publish(self, key: str, sha256: str, size: int) -> Result:
        """Give the committed bytes their final name; also after an interruption, any number of times. Both names are
        one file, so the bytes exist once. Another file in that place is neither used nor replaced."""
        p, staged = self.directory(key) / "result.json", self._staged(key, sha256)
        if not p.exists():
            if not staged.exists():
                raise SchemaError(f"{key}: its execution committed to a result that is not there; nothing is computed again")
            if file_digest(staged) != sha256:
                raise SchemaError(f"{key}: the staged result is not the committed one")
            try:
                os.link(staged, p)
            except FileExistsError:
                pass
        got = self.require(key, sha256)
        if p.stat().st_size != size:
            raise SchemaError(f"{key}: {p.stat().st_size} bytes, {size} were committed")
        staged.unlink(missing_ok=True)
        return got

    def found(self, key: str) -> bool:
        """Whether anything that calls itself a result is there."""
        d = self.directory(key)
        return (d / "result.json").exists() or any(d.glob("staged-*.json"))

    def check_payloads(self, key: str, payloads: Sequence[Mapping[str, Any]]) -> None:
        """Every committed tensor file is there with its bytes. An unchanged file is hashed once per process."""
        for e in payloads:
            p = self.directory(key) / str(e["file"])
            try:
                s = p.stat()
            except OSError:
                raise SchemaError(f"{key}: the tensor file {p.name} is missing") from None
            state = (str(p), s.st_mtime_ns, s.st_size)
            if state not in self._hashed:
                self._hashed[state] = file_digest(p)
            if p.parent != self.directory(key) or s.st_size != e["bytes"] or self._hashed[state] != e["sha256"]:
                raise SchemaError(f"{key}: the tensor file {p.name} is not the committed one")

    def read(self, key: str) -> Optional[Result]:
        p = self.directory(key) / "result.json"
        if not p.exists():
            return None
        raw = p.read_bytes()
        try:
            data = json.loads(raw)
        except ValueError:
            raise SchemaError(f"{key}: unreadable result") from None
        if not isinstance(data, dict) or data.get("format") != FORMAT or data.get("operation") != key:
            raise SchemaError(f"{key}: this is not the result of the operation")
        return Result(data, hashlib.sha256(raw).hexdigest())

    def require(self, key: str, sha256: str) -> Result:
        """The result the ledger settled with; anything else, a changed file included, is refused."""
        got = self.read(key)
        if got is None or got.sha256 != sha256:
            raise SchemaError(f"{key}: the durable result is missing or not the one that was settled")
        return got

    def bytes(self) -> int:
        return sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file()) if self.root.is_dir() else 0


class ReferenceStore:
    """Finished reference forwards by their COMPLETE identity. A failed computation is never stored, and a stored one
    serves another obligation only if every part of both identities is known and equal (RC4). The tensors lie here; which
    of them are finished references, and what they are, says only the ledger. ``complete`` records a forward there and
    ``completed`` returns the record after checking it against the unit that was charged."""

    def __init__(self, root: Path, *, complete: Callable[[str, str, Mapping[str, Any]], None],
                 completed: Callable[[str], Optional[Mapping[str, Any]]]):
        self.root, self._complete, self._completed = Path(root), complete, completed

    @staticmethod
    def key(identity: ReferenceIdentity) -> str:
        """``input_binding`` is the name of a planned sequence; what counts is the digest of the exact ids."""
        if [k for k in identity.unknown if k != "input_binding"]:
            raise SafetyGateError(f"a reference with unknown {identity.unknown} is neither stored nor reused")
        return content_digest(identity.model_dump(mode="json", exclude={"input_binding"}))

    def save(self, identity: ReferenceIdentity, states: BoundedStates, attempt: str) -> int:
        """Stored bytes. Exactly the selected positions, full vocabulary, native dtype."""
        k = self.key(identity)
        if input_digest(states.ids) != identity.input_ids_sha256 or states.method != identity.method:
            raise SchemaError("these states are not the reference that they are named as")
        tensors = {f"block.{L}": t for L, t in states.blocks.items()}
        tensors |= {"norm_input": states.norm_input, "norm_output": states.norm_output, "logits": states.logits}
        # named by content: tensors that a killed process left without a completion never stand in the way of new ones
        payload = _payload(tensors)
        sha, size = _save_payload(self.root / f"{hashlib.sha256(payload).hexdigest()}.safetensors", payload)
        self._complete(attempt, k, {
            "origin": REFERENCE_ORIGIN, "identity": identity.model_dump(mode="json"), "positions": list(states.positions),
            "sha256": sha, "bytes": size, "method": states.method})
        return size

    def record(self, identity: ReferenceIdentity) -> Optional[Mapping[str, Any]]:
        """The completion of a finished forward with this identity, if there is one."""
        data = self._completed(self.key(identity))
        if data is None:
            return None
        done = ReferenceIdentity.model_validate(data["identity"])
        same = done.model_copy(update={"input_binding": identity.input_binding or "exact ids"})
        needed = identity.model_copy(update={"input_binding": identity.input_binding or "exact ids"})
        problems = reuse_problems(same, needed)
        if problems or data.get("origin") != REFERENCE_ORIGIN:
            raise SchemaError(f"a stored reference does not match its name: {problems}")
        return data

    def state(self, identity: ReferenceIdentity, position: int) -> Optional[CacheFreeState]:
        data = self.record(identity)
        if data is None:
            return None
        if position not in data["positions"]:
            raise SchemaError(f"the stored reference does not hold position {position}")
        t = _load_tensors(self.root / f"{data['sha256']}.safetensors", data["sha256"])
        i = data["positions"].index(position)
        blocks = {int(k.removeprefix("block.")): v[i] for k, v in t.items() if k.startswith("block.")}
        return CacheFreeState(dict(sorted(blocks.items())), t["logits"][i], method=data["method"],
                              norm_input=t["norm_input"][i], norm_output=t["norm_output"][i])
