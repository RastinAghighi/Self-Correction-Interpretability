"""The specified environment of a real phase against the one that is there (TV-1-P4; ES1-ES6, ES17; TV-1-P5, MA15-MA21).

``tv_environment_v2.yaml`` states the target. Everything about a machine is observed on it and compared; nothing that a machine shows is
kept in the sources, so another machine needs no commit. An observation that is not available refuses like a difference. That a machine
agrees shows which software and accelerator it has; whether they compute correctly is what TV-1 itself is about."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal, Mapping, Optional

from pydantic import Field

from ...contracts.base import ContractModel
from ...contracts.common import PosStrictInt
from ...errors import SafetyGateError
from ...storage.ids import content_digest

UNAVAILABLE = "unavailable"
SPEC_FILE = Path(__file__).resolve().parents[4] / "configs" / "validation" / "tv_environment_v2.yaml"


class PlannedVolume(ContractModel):
    size_gb: PosStrictInt
    kind: str
    mount: str
    layout: dict[str, str]


class EnvironmentSpec(ContractModel):
    format: Literal["tv-environment/2"]
    os: str = Field(min_length=1)
    machine: Literal["x86_64"]
    python: str = Field(pattern=r"^3\.\d+$")
    packages: dict[str, str] = Field(min_length=1)
    torch_build: str = Field(pattern=r"^cu\d{3}$")
    cuda_runtime: str = Field(pattern=r"^\d+\.\d+$")
    driver_cuda_at_least: str = Field(pattern=r"^\d+\.\d+$")
    conditional_alternative: str
    accelerator: Literal["H200"]
    compute_capability: str = Field(pattern=r"^\d+\.\d+$")
    native_bf16: Literal[True]
    volume: PlannedVolume

    @property
    def sha256(self) -> str:
        return content_digest(self.model_dump(mode="json"))


def load_environment() -> EnvironmentSpec:
    import yaml

    try:
        return EnvironmentSpec.model_validate(yaml.safe_load(SPEC_FILE.read_text(encoding="utf-8")))
    except (OSError, ValueError, yaml.YAMLError):
        raise SafetyGateError("the environment specification is missing, unreadable or malformed") from None


def installed_packages(spec: EnvironmentSpec) -> dict[str, Optional[str]]:
    """Versions from the installed metadata; nothing is imported."""
    from importlib import metadata

    out: dict[str, Optional[str]] = {}
    for k in spec.packages:
        try:
            out[k] = _torch_version() or metadata.version(k) if k == "torch" else metadata.version(k)
        except metadata.PackageNotFoundError:
            out[k] = None
    return out


def resolved_dependencies() -> list[str]:
    """Every installed distribution with its version, as evidence of the complete environment (MA17)."""
    from importlib import metadata

    return sorted({f"{str(d.metadata['Name']).lower()}=={d.version}" for d in metadata.distributions() if d.metadata["Name"]})


def _level(text: Any) -> Optional[tuple[int, int]]:
    found = re.fullmatch(r"(\d{1,3})\.(\d{1,3})", str(text))
    return None if found is None else (int(found[1]), int(found[2]))


def _torch_version() -> Optional[str]:
    """``torch.__version__`` with its build tag, which the metadata of a wheel can lack; read from the file, not imported."""
    from importlib.util import find_spec

    spec = find_spec("torch")
    try:
        text = (Path(spec.origin).parent / "version.py").read_text(encoding="utf-8")                 # type: ignore[union-attr,arg-type]
    except (AttributeError, TypeError, OSError):
        return None
    found = re.search(r"^__version__\s*=\s*['\"]([^'\"]+)['\"]", text, re.M)
    return found.group(1) if found else None


def environment_problems(spec: EnvironmentSpec, software: Optional[Mapping[str, str]], facts: Mapping[str, Any],
                         installed: Optional[Mapping[str, Optional[str]]] = None) -> list[str]:
    """Why this is not the specified environment. ``software`` and ``facts``: what the inspection of the machine found."""
    if software is None:
        return ["the machine was not inspected"]
    out: list[str] = []
    if not re.match(re.escape(spec.python) + r"\.\d", str(software.get("python"))):
        out.append(f"Python {software.get('python')}, {spec.python} is specified")
    for k, what in (("os", "operating system"), ("machine", "processor architecture")):
        if software.get(k) != getattr(spec, k):
            out.append(f"{what} {software.get(k)}, {getattr(spec, k)} is specified")
    for k, have in (installed_packages(spec) if installed is None else installed).items():
        version, _, build = (have or "").partition("+")
        if version != spec.packages[k]:
            out.append(f"{k} {have or 'is not installed'}, {spec.packages[k]} is specified")
        if k == "torch" and build != spec.torch_build:
            out.append(f"torch build {build or 'without a tag'}, {spec.torch_build} is specified")
    if software.get("cuda_runtime") != spec.cuda_runtime:
        out.append(f"CUDA runtime of PyTorch {software.get('cuda_runtime')}, {spec.cuda_runtime} is specified")
    if software.get("driver") in (None, "", "none", UNAVAILABLE):
        out.append("the build of the host driver is unavailable")
    have, least = _level(software.get("driver_cuda")), _level(spec.driver_cuda_at_least)
    if have is None or least is None:
        out.append("the CUDA level that the driver supports is unavailable")
    elif have < least:
        out.append(f"the driver supports CUDA {software.get('driver_cuda')}, at least {spec.driver_cuda_at_least} is needed")
    if software.get("compute_capability") != spec.compute_capability:
        out.append(f"compute capability {software.get('compute_capability')}, {spec.compute_capability} is specified")
    if software.get("bf16") != "native":
        out.append(f"BF16 support {software.get('bf16')}, native support is needed")
    if not re.search(rf"(?<![A-Z0-9]){spec.accelerator}(?![0-9])", str(facts.get("device"))):
        out.append(f"accelerator {facts.get('device')}, {spec.accelerator} is specified")
    return out
