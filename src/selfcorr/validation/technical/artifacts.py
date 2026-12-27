"""The exact files of the subject model: what is expected, what is there, and whether both agree (TV-1-P5; MA1-MA11, MA22).

``tv_model_artifacts_v1.yaml`` lists seven files with what their publisher states. Three things stay apart for each of them: the
*expected* digest, the *observed* one of a local file, and *verified*, which means that both are known and equal. A file whose expected
digest nobody established is reported as unresolved, however plausible it looks; its first observation never becomes the expectation.

Nothing here downloads, loads a tensor or asks a network. The structure of the weights (index, headers, names, shapes, BF16, parameter
count) is judged by :func:`~.preflight.inspect_model_files`, as before every execution."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import Field, model_validator

from ...contracts.base import ContractModel
from ...contracts.common import PosStrictInt, Sha256Hex
from ...errors import SafetyGateError, SchemaError, SelfCorrError
from ...storage.ids import content_digest
from .execution import FileInventory

ARTIFACTS_FILE = Path(__file__).resolve().parents[4] / "configs" / "validation" / "tv_model_artifacts_v1.yaml"
INDEX = "model.safetensors.index.json"
NAMES = {"config": "config.json", "generation_config": "generation_config.json", "index": INDEX, "shard_1": None, "shard_2": None,
         "tokenizer": "tokenizer.json", "tokenizer_config": "tokenizer_config.json"}
SHARD = re.compile(r"model-(\d{5})-of-(\d{5,6})\.safetensors")


class Artifact(ContractModel):
    role: Literal["config", "generation_config", "index", "shard_1", "shard_2", "tokenizer", "tokenizer_config"]
    name: Optional[str]                                # ``None`` for a shard: the index names it
    place: Literal["model", "tokenizer"]
    sha256: Optional[Sha256Hex]
    git_blob_sha1: Optional[str] = Field(pattern=r"^[0-9a-f]{40}$")
    size_bytes: Optional[PosStrictInt] = None          # published as well (TV-1-P6); it identifies nothing by itself
    source: Optional[str]

    @property
    def expected(self) -> bool:
        return self.sha256 is not None or self.git_blob_sha1 is not None


class ArtifactManifest(ContractModel):
    format: Literal["tv-model-artifacts/1"]
    repository: str = Field(min_length=1)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    parameters: PosStrictInt
    dtype: Literal["BF16"]
    files: tuple[Artifact, ...]

    @model_validator(mode="after")
    def _seven(self) -> "ArtifactManifest":
        if {f.role: f.name for f in self.files} != NAMES or len(self.files) != len(NAMES):
            raise ValueError("exactly the seven files are listed, the shards without a name")
        for f in self.files:
            if (f.place == "tokenizer") != f.role.startswith("tokenizer"):
                raise ValueError(f"{f.role}: it lies in the other directory")
            if f.expected and not f.source:
                raise ValueError(f"{f.role}: an expected digest names where it was published")
        return self

    @property
    def sha256(self) -> str:
        return content_digest(self.model_dump(mode="json"))


def load_artifacts() -> ArtifactManifest:
    import yaml

    try:
        return ArtifactManifest.model_validate(yaml.safe_load(ARTIFACTS_FILE.read_text(encoding="utf-8")))
    except (OSError, ValueError, yaml.YAMLError):
        raise SafetyGateError("the manifest of the model files is missing, unreadable or malformed") from None


def model_problems(m: ArtifactManifest, model_cfg: Any) -> list[str]:
    """The manifest against the registered model, so that neither can change alone."""
    want = {f.name: f.sha256 for f in m.files if f.place == "tokenizer"}
    return [f"the model files are listed for another {k}" for k, a, b in (
        ("repository", m.repository, model_cfg.hf_repo), ("revision", m.revision, model_cfg.revision),
        ("tokenizer revision", m.revision, model_cfg.tokenizer_revision), ("number of parameters", m.parameters, model_cfg.parameters),
        ("tokenizer", want, dict(model_cfg.tokenizer_files_sha256 or {}))) if a != b]


def shard_names(root: Path) -> tuple[str, str]:
    """The two names that the index gives, in their order. Another number of shards or another numbering is no layout of this model."""
    from .preflight import _json_file

    names = _json_file(root / INDEX).get("weight_map")
    found = sorted(set(names.values())) if isinstance(names, dict) and all(isinstance(x, str) for x in names.values()) else []
    parts = [SHARD.fullmatch(x) for x in found]
    if len(found) != 2 or any(p is None or int(p[2]) != 2 for p in parts) or [int(p[1]) for p in parts if p] != [1, 2]:
        raise SchemaError("the index does not name exactly the two numbered shards of this model")
    return found[0], found[1]


def _blob(path: Path) -> str:
    """The id that git gives the content of a file."""
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def _unseen(f: Artifact, state: str) -> dict[str, Any]:
    return {"role": f.role, "name": f.name, "expected_sha256": f.sha256, "expected_git_blob_sha1": f.git_blob_sha1, "observed_sha256": None,
            "observed_bytes": None, "state": state}


def compare(m: ArtifactManifest, place: str, root: Path, inventory: FileInventory) -> tuple[list[dict[str, Any]], list[str]]:
    """(one row for each file, why this directory is not the published one). ``inventory`` is a complete new reading of ``root``."""
    there, problems, rows = {f.path: f for f in inventory.files}, [], []
    names = dict(NAMES)
    if place == "model":
        try:
            names["shard_1"], names["shard_2"] = shard_names(root)
        except SchemaError as exc:
            problems.append(str(exc))
    mine = [f for f in m.files if f.place == place]
    for f in mine:
        name = names[f.role]
        got = None if name is None else there.get(name)
        row = {"role": f.role, "name": name, "expected_sha256": f.sha256, "expected_git_blob_sha1": f.git_blob_sha1,
               "observed_sha256": got and got.sha256, "observed_bytes": got and got.size_bytes, "state": "missing"}
        rows.append(row)
        if got is None:
            problems.append(f"{f.role}: the file is missing")
        elif not f.expected:
            row["state"] = "unresolved"
            problems.append(f"{f.role}: no published digest of {name} is recorded; what lies here proves nothing by itself")
        elif (f.size_bytes is not None and got.size_bytes != f.size_bytes) or (f.sha256 is not None and got.sha256 != f.sha256) or (f.git_blob_sha1 is not None and _blob(root / str(name)) != f.git_blob_sha1):
            row["state"] = "different"
            problems.append(f"{f.role}: {name} is not the published file")
        else:
            row["state"] = "verified"
    more = sorted(set(there) - {names[f.role] for f in mine})
    if more:
        problems.append(f"{len(more)} files that do not belong to the model, for instance {more[:3]}")
    return rows, problems


def reading(meter: Any) -> dict[str, Any]:
    """How fast the model directory was read and hashed, from the one pass that verifies it anyway (TV-1-P5.1). It decides nothing."""
    known = meter.files > 0 and meter.seconds > 0
    return {"files": meter.files, "bytes": meter.bytes, "seconds": round(meter.seconds, 6) if meter.files else None,
            "megabytes_per_second": round(meter.bytes / meter.seconds / 1e6, 3) if known else None, "unit": "1 MB = 1,000,000 bytes",
            "covers": "opening, reading and hashing (SHA-256) every file of the model directory once, on this machine, one after another",
            "does_not_show": "the bandwidth of the network or the storage: files that the operating system still held in memory were not read from "
                             "there, and hashing takes time too. Also not the time of a complete loading, which reads the files again, moves the "
                             "weights to the device and fingerprints them in memory"}


def local_state(rows: list[dict[str, Any]], problems: list[str], refused: bool) -> str:
    """What is known about the LOCAL files (MD8), whatever the specification says: ``missing``, ``present_unverified`` (a part was not looked
    at or cannot be judged), ``invalid`` or ``verified``. A complete specification changes none of these."""
    states = {r["state"] for r in rows}
    if not problems:
        return "verified"
    if refused or "different" in states:
        return "invalid"
    if states <= {"missing", "not observed"}:
        return "missing"
    return "present_unverified" if states & {"unresolved", "not observed"} else "invalid"


def verify_files(m: ArtifactManifest, model_cfg: Any, model_dir: Optional[Path], tokenizer_dir: Optional[Path], template_id: str) -> dict[str, Any]:
    """The complete local verification of both directories: published digests, exact file set, structure, tokenizer. It grants nothing."""
    from .preflight import ReadMeter, inspect_model_files, inspect_tokenizer, is_link, take_inventory

    problems, rows, meter, refused = model_problems(m, model_cfg), [], ReadMeter(), False
    for place, root in (("model", model_dir), ("tokenizer", tokenizer_dir)):
        if root is None:
            problems.append(f"no local {place} directory was named")
            rows += [_unseen(f, "not observed") for f in m.files if f.place == place]
            continue
        try:
            if place == "model":
                files = inspect_model_files(root, model_cfg.architecture.model_dump(mode="json"), parameters=m.parameters, meter=meter)
                inventory, wrong = files.inventory, files.problems
            else:
                inventory, wrong = take_inventory(root), []
            found, more = compare(m, place, root, inventory)
            rows, problems = rows + found, problems + more + wrong
            if place == "tokenizer":
                problems += inspect_tokenizer(root, model_cfg, template_id, expected=inventory).problems
        except (SelfCorrError, ValueError, OSError) as exc:
            problems.append(f"{place} files: {exc}")
            absent = not is_link(root) and (not root.exists() or (root.is_dir() and not any(root.iterdir())))      # an empty directory holds nothing to judge
            refused = refused or not absent
            rows += [_unseen(f, "missing" if absent else "not judged") for f in m.files if f.place == place]
    return {"document": "tv-model-verification/2", "reading": reading(meter), "manifest_sha256": m.sha256, "repository": m.repository, "revision": m.revision, "files": rows,
            "specification": "established" if all(f.expected for f in m.files) else "incomplete", "local": local_state(rows, problems, refused),
            "verified": not problems, "problems": list(dict.fromkeys(problems)), "permits": []}
