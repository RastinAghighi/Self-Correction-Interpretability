"""Local inspection before a technical execution, and the only loader behind it (TV-I2.2; E1-E8).

Everything is read from given local directories. Nothing is resolved by name, downloaded, unpickled or imported from a
model directory; no precision, attention implementation, device or file is replaced by another one. Five states stay
apart (:func:`configuration_status`): *planned* (somebody wrote it down), *observed* (this process found it), *verified*
(both agree), *authorized* (an owner-signed plan names it now) and *empirically qualified*, which nothing here can give.

:func:`load_verified_model` is the production path. No production identity is enrolled, so it refuses before it opens a
weight file. Under a synthetic identity the same function loads only a directory that :func:`export_offline_fixture`
wrote in this process from a registered random-weight model."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import struct
import time
from pathlib import Path
from typing import Any, Callable, Mapping, NamedTuple, Optional, Sequence

from ...errors import ConfigError, SafetyGateError, SchemaError
from ...storage.ids import content_digest
from .execution import (FileEntry, FileInventory, ObservedEnvironment, PretrainedExecutionPlan, SpecialTokens,
                        execution_problems, inventory_problems, require_executable)
from .fixture import FixtureManifest

ARCHITECTURE_FIELDS = ("model_type", "num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads",
                       "num_key_value_heads", "vocab_size", "max_position_embeddings")
# never read, listed or accepted beside the weights: each could carry code or silently change what is loaded
_FORBIDDEN = (".py", ".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle", ".h5", ".msgpack", ".so", ".dll", ".exe")
_ST_DTYPES = {"bfloat16": "BF16", "float32": "F32"}
PRECISIONS = {"bf16": "bfloat16", "fp32": "float32"}
_MAX_HEADER = 100 << 20


def _plain_directory(root: Path) -> Path:
    root = Path(root)
    if not root.is_absolute() or not root.is_dir():
        raise SafetyGateError("an existing local directory is named by its absolute path; names are never resolved")
    if is_link(root) or ".." in root.parts:
        raise SafetyGateError("the named directory is a link, or its path leads back over another one; the directory itself is named")
    return root


def is_link(path: Path) -> bool:
    """A symbolic link or a junction of Windows. The place where a volume is mounted is none, although Windows marks it in the same way (TV-1-P5.1, MA5)."""
    return os.path.islink(path) or (getattr(os.path, "isjunction", lambda _p: False)(path) and not os.path.ismount(path))


class ReadMeter:
    """What reading and hashing files really processed: bytes and seconds of the monotonic clock (TV-1-P5.1)."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        self.clock, self.bytes, self.seconds, self.files = clock, 0, 0.0, 0


def take_inventory(root: Path, meter: Optional[ReadMeter] = None) -> FileInventory:
    """Every file below ``root`` with size and SHA-256. A link could point elsewhere later, so none is accepted."""
    root, files = _plain_directory(root), []
    for p in sorted(root.rglob("*")):
        junction = getattr(os.path, "isjunction", lambda _p: False)
        if p.is_symlink() or junction(p):
            raise SafetyGateError(f"{p.relative_to(root).as_posix()}: a link is no verified local file")
        if p.is_file():
            h, size, begun = hashlib.sha256(), 0, None if meter is None else meter.clock()
            with open(p, "rb") as fh:
                while chunk := fh.read(1 << 20):
                    h.update(chunk)
                    size += len(chunk)
            if meter is not None and begun is not None:
                meter.bytes, meter.seconds, meter.files = meter.bytes + size, meter.seconds + (meter.clock() - begun), meter.files + 1
            files.append(FileEntry(path=p.relative_to(root).as_posix(), size_bytes=size, sha256=h.hexdigest()))
    if not files:
        raise SafetyGateError("the directory holds no file")
    return FileInventory(files=tuple(sorted(files, key=lambda f: f.path)))


# -- model files ---------------------------------------------------------------------------------------------------------


def _json_file(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SchemaError(f"{path.name}: missing or unreadable ({type(exc).__name__})") from None
    if not isinstance(data, dict):
        raise SchemaError(f"{path.name}: not an object")
    return data


def _header(path: Path) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Names, dtypes and shapes of one safetensors file. Its tensors are not read."""
    size = path.stat().st_size
    with open(path, "rb") as fh:
        raw = fh.read(8)
        n = struct.unpack("<Q", raw)[0] if len(raw) == 8 else 0
        if not 2 <= n <= min(_MAX_HEADER, size - 8):
            raise SchemaError(f"{path.name}: no readable safetensors header")
        try:
            data = json.loads(fh.read(n))
        except ValueError:
            raise SchemaError(f"{path.name}: no readable safetensors header") from None
    out, end = {}, 0
    for name, t in data.items():
        if name == "__metadata__":
            continue
        try:
            out[name] = (str(t["dtype"]), tuple(int(x) for x in t["shape"]))
            end = max(end, int(t["data_offsets"][1]))
        except (KeyError, TypeError, ValueError, IndexError):
            raise SchemaError(f"{path.name}: malformed entry {name!r}") from None
    if 8 + n + end != size:
        raise SchemaError(f"{path.name}: {size} bytes, the header describes {8 + n + end} (truncated or extended)")
    return out


def expected_tensors(a: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    """The complete parameter set of a Llama decoder with an untied output head, from its configuration."""
    d, f, v = a["hidden_size"], a["intermediate_size"], a["vocab_size"]
    heads, kv = a["num_attention_heads"], a["num_key_value_heads"]
    h = a.get("head_dim") or d // heads
    out = {"model.embed_tokens.weight": (v, d), "model.norm.weight": (d,), "lm_head.weight": (v, d)}
    for i in range(a["num_hidden_layers"]):
        p = f"model.layers.{i}."
        out |= {p + "input_layernorm.weight": (d,), p + "post_attention_layernorm.weight": (d,),
                p + "self_attn.q_proj.weight": (heads * h, d), p + "self_attn.k_proj.weight": (kv * h, d),
                p + "self_attn.v_proj.weight": (kv * h, d), p + "self_attn.o_proj.weight": (d, heads * h),
                p + "mlp.gate_proj.weight": (f, d), p + "mlp.up_proj.weight": (f, d), p + "mlp.down_proj.weight": (d, f)}
    return out


class ModelFiles(NamedTuple):
    inventory: FileInventory
    config: dict
    parameters: int
    bytes: int
    problems: list[str]


def architecture_digest(architecture: Mapping[str, Any]) -> str:
    return content_digest({k: architecture.get(k) for k in ARCHITECTURE_FIELDS})


def inspect_model_files(root: Path, architecture: Mapping[str, Any], *, dtype: str = "bfloat16",
                        parameters: Optional[int] = None, meter: Optional[ReadMeter] = None) -> ModelFiles:
    """The files against the planned architecture: configuration, shard index and the header of every shard. Weight
    values are hashed by the inventory and otherwise not looked at."""
    root = _plain_directory(root)
    inv, problems = take_inventory(root, meter), []
    names = [f.path for f in inv.files]
    problems += [f"{n}: executable or pickled content is not accepted" for n in names if n.lower().endswith(_FORBIDDEN)]
    cfg = _json_file(root / "config.json")
    if cfg.get("architectures") != ["LlamaForCausalLM"]:
        problems.append(f"architectures {cfg.get('architectures')}, expected ['LlamaForCausalLM']")
    problems += [f"config.json: {k} {cfg.get(k)!r}, planned {architecture.get(k)!r}" for k in ARCHITECTURE_FIELDS
                 if cfg.get(k) != architecture.get(k)]
    problems += [f"config.json: {k} is not supported" for k in ("auto_map", "quantization_config", "compression_config")
                 if cfg.get(k)]
    if cfg.get("tie_word_embeddings", False):
        problems.append("config.json: tied embeddings")
    declared = cfg.get("dtype", cfg.get("torch_dtype"))
    if declared != dtype:
        problems.append(f"config.json: dtype {declared!r}, planned {dtype!r}; precision is never converted")
    shards = [n for n in names if n.endswith(".safetensors")]
    found: dict[str, tuple[str, tuple[int, ...]]] = {}
    where: dict[str, str] = {}
    if not shards:
        problems.append("no safetensors file")
    for s in shards:
        try:
            for k, v in _header(root / s).items():
                if k in found:
                    problems.append(f"{k}: in {where[k]} and in {s}")
                found[k], where[k] = v, s
        except SchemaError as exc:
            problems.append(str(exc))
    index = root / "model.safetensors.index.json"
    if index.exists():
        if _json_file(index).get("weight_map") != where:
            problems.append("the shard index does not describe these shards")
    elif len(shards) > 1:
        problems.append(f"{len(shards)} shards without an index")
    try:
        want = expected_tensors(cfg)
    except (KeyError, TypeError, ZeroDivisionError):
        want = {}
        problems.append("the configuration does not determine the weights")
    missing, more = sorted(set(want) - set(found)), sorted(set(found) - set(want))
    if missing or more:
        problems.append(f"{len(missing)} tensors missing {missing[:3]}, {len(more)} unexpected {more[:3]}")
    kinds = sorted({t for t, _ in found.values()})
    if found and kinds != [_ST_DTYPES[dtype]]:
        problems.append(f"stored dtypes {kinds}, planned {_ST_DTYPES[dtype]}")
    problems += [f"{k}: shape {found[k][1]}, expected {v}" for k, v in want.items() if k in found and found[k][1] != v][:5]
    count = 0
    for _, shape in found.values():
        n = 1
        for x in shape:
            n *= x
        count += n
    if parameters is not None and count != parameters:
        problems.append(f"{count} parameters, planned {parameters}")
    return ModelFiles(inv, cfg, count, sum(f.size_bytes for f in inv.files), problems)


# -- tokenizer and prompts ---------------------------------------------------------------------------------------------------


class VerifiedTokenizer(NamedTuple):
    tokenizer: Any
    inventory: FileInventory
    special: SpecialTokens
    template_sha256: str
    problems: list[str]


def inspect_tokenizer(root: Path, model_cfg, template_id: str, *, expected: Optional[FileInventory] = None
                      ) -> VerifiedTokenizer:
    """The serialized tokenizer, exactly as :func:`~selfcorr.generation.models.load_research_tokenizer` loads it, with
    the special ids and the prompt format of the verified files. The hashes pinned in the model configuration apply."""
    from ...generation.models import load_serialized_tokenizer
    from ...generation.prompts import check_template, load_generation_config, template_sha256

    root = _plain_directory(root)
    inv = take_inventory(root)
    problems = [] if expected is None else inventory_problems(expected, root)
    problems += [f"{f.path}: executable or pickled content is not accepted" for f in inv.files
                 if f.path.lower().endswith(_FORBIDDEN)]
    if problems:
        raise SafetyGateError("tokenizer files refused: " + "; ".join(problems))
    if not model_cfg.random_init and not model_cfg.tokenizer_files_sha256:
        raise SafetyGateError(f"{model_cfg.id}: no tokenizer file is pinned")
    tok = load_serialized_tokenizer(model_cfg, root)
    tok.padding_side = "left"
    if tok.bos_token_id is None or tok.eos_token_id is None:
        raise ConfigError("the tokenizer names no BOS or no end of sequence")
    special = SpecialTokens(bos_id=tok.bos_token_id, eos_ids=(tok.eos_token_id,),
                            all_special_ids=tuple(sorted(set(tok.all_special_ids))))
    template = load_generation_config()[0].prompt_templates[template_id]
    suffix = (model_cfg.chat_template or {}).get("generation_suffix") if model_cfg.chat_template else None
    if suffix is not None:
        report = check_template(tok, template, suffix)
        if not report["ok"]:
            problems.append("the rendered prompt does not have the planned form")
    if tok.pad_token_id is None:
        problems.append("the tokenizer names no padding id")
    return VerifiedTokenizer(tok, inv, special, template_sha256(template_id, template, tok.chat_template), problems)


class MeasuredPrompt(NamedTuple):
    prompt_id: str
    token_ids: tuple[int, ...]
    cap: int


def measure_prompts(m: FixtureManifest, tokenizer: Any, *, planned: Optional[Mapping[str, int]] = None,
                    prompt_ids: Optional[Sequence[str]] = None) -> tuple[dict[str, MeasuredPrompt], list[str]]:
    """Rendered ids and their real lengths. A prompt beyond its planned bound or the limits is a finding; nothing is
    truncated."""
    from ...generation.prompts import load_generation_config, render_prompt

    template = load_generation_config()[0].prompt_templates[m.prompt_template]
    out, problems = {}, []
    for p in m.prompts:
        if prompt_ids is not None and p.id not in prompt_ids:
            continue
        ids = render_prompt(tokenizer, template, p.raw_text).token_ids
        out[p.id] = MeasuredPrompt(p.id, ids, p.cap)
        if len(ids) > m.max_prompt_tokens or len(ids) + p.cap > m.max_total_context:
            problems.append(f"{p.id}: {len(ids)} prompt tokens and a cap of {p.cap} exceed the limits")
        if planned and len(ids) > planned.get(p.id, len(ids)):
            problems.append(f"{p.id}: {len(ids)} prompt tokens, at most {planned[p.id]} were planned")
        if tokenizer.bos_token_id not in ids[:1]:
            problems.append(f"{p.id}: the rendered prompt does not start with BOS")
    return out, problems


# -- process, software, device --------------------------------------------------------------------------------------------------


class DeviceFacts(NamedTuple):
    device: str                                        # e.g. "cpu" or the reported product name
    memory_bytes: int
    driver: str                                        # the build of the host driver, or why it is not known
    details: Mapping[str, str] = {}                    # the other levels, each by itself (MA18); see :func:`accelerator_facts`


UNAVAILABLE = "unavailable"


def software_identity(driver: str = "", details: Mapping[str, str] = {}) -> dict[str, str]:
    from ...generation.models import library_versions

    return {**library_versions(), "python": platform.python_version(), "platform": platform.platform(), "os": _system(),
            "machine": platform.machine(), "driver": driver, **details}


def _system() -> str:
    """Name and version of the distribution, as its own release file states them."""
    try:
        x = platform.freedesktop_os_release()
        return f"{x['ID']} {x['VERSION_ID']}"
    except (OSError, KeyError, AttributeError):
        return UNAVAILABLE


def driver_build() -> str:
    """The version of the kernel driver, from the kernel module itself or from the tool of the driver. Not a CUDA version."""
    import re
    import subprocess

    try:
        found = re.search(r"Kernel Module(?: for \S+)?\s+(\d+(?:\.\d+){1,3})\b", Path("/proc/driver/nvidia/version").read_text(encoding="utf-8"))
        if found:
            return found[1]
    except OSError:
        pass
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        lines = set(r.stdout.split()) if r.returncode == 0 else set()
        if len(lines) == 1 and re.fullmatch(r"\d+(\.\d+){1,3}", text := lines.pop()):
            return text
    except (OSError, subprocess.SubprocessError):
        pass
    return UNAVAILABLE


def driver_cuda_level() -> str:
    """The newest CUDA level that the driver supports, from ``cuDriverGetVersion``: a public function of the driver library that needs no
    context and no part of PyTorch (MA19)."""
    import ctypes

    try:
        lib, value = ctypes.CDLL("libcuda.so.1"), ctypes.c_int(0)
        if lib.cuDriverGetVersion(ctypes.byref(value)) == 0 and value.value >= 1000:
            return f"{value.value // 1000}.{value.value % 1000 // 10}"
    except (OSError, AttributeError):
        pass
    return UNAVAILABLE


def host_memory_bytes() -> int:
    """Physical memory of this machine, from the operating system."""
    if os.name == "nt":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), *[
                (n, ctypes.c_ulonglong) for n in ("total", "avail", "ptotal", "pavail", "vtotal", "vavail", "ext")]]

        s = Status(length=ctypes.sizeof(Status))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return int(s.total)
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def cpu_facts() -> DeviceFacts:
    return DeviceFacts("cpu", host_memory_bytes(), "none")


def accelerator_facts(torch_like, *, build: Callable[[], str] = driver_build, level: Callable[[], str] = driver_cuda_level) -> DeviceFacts:
    """The one accelerator of a production run, from the installed ``torch`` and the driver. Tests pass a stand-in; offline nothing
    ever passes the real module here (:func:`observe` asks for authority first). Driver build, CUDA level of the driver, CUDA runtime of
    PyTorch and compute capability are separate observations; one that cannot be made says so and is never derived from another."""
    cuda = torch_like.cuda
    if not cuda.is_available() or cuda.device_count() != 1:
        raise SafetyGateError("exactly one visible accelerator is needed")
    p = cuda.get_device_properties(0)
    if not cuda.is_bf16_supported(including_emulation=False):
        raise SafetyGateError(f"{p.name}: no native BF16 support; there is no fallback precision")
    major, minor = getattr(p, "major", None), getattr(p, "minor", None)
    return DeviceFacts(str(p.name), int(p.total_memory), build(), {
        "driver_cuda": level(), "cuda_runtime": str(torch_like.version.cuda or UNAVAILABLE), "bf16": "native",
        "compute_capability": UNAVAILABLE if major is None or minor is None else f"{major}.{minor}"})


def implementation_commit() -> str:
    """The commit of the running sources, from the repository itself. Modified sources have none."""
    from ...orchestration.provenance import git_state

    state = git_state(Path(__file__).resolve().parents[4])
    if not state.get("commit") or state.get("dirty") is not False:
        raise SafetyGateError("the running sources are not an unmodified commit")
    return str(state["commit"])


def observe(authority, model_dir: Path, tokenizer: VerifiedTokenizer, *, attention: str,
            synthetic_commit: Optional[str] = None) -> ObservedEnvironment:
    """What this process finds. The accelerator is queried only under a production authority that holds now. A
    ``synthetic_commit`` stands in for the revision in offline tests and is refused otherwise."""
    from ...generation.authority import TechnicalAuthority

    if type(authority) is not TechnicalAuthority:
        raise SafetyGateError("an observation for an execution needs its technical authority")
    authority.check()
    if synthetic_commit is not None and not authority.synthetic:
        raise SafetyGateError("the implementation commit is observed, never stated")
    commit = synthetic_commit if authority.synthetic else implementation_commit()
    if authority.synthetic:
        facts = cpu_facts()
    else:                                              # pragma: no cover - no production identity is enrolled
        import torch

        facts = accelerator_facts(torch)
    return ObservedEnvironment(
        model_files_sha256=take_inventory(model_dir).sha256, tokenizer_files_sha256=tokenizer.inventory.sha256,
        special_tokens=tokenizer.special, prompt_template_sha256=tokenizer.template_sha256, implementation_commit=commit,
        software_sha256=content_digest(software_identity(facts.driver, facts.details)), device=facts.device,
        device_memory_bytes=facts.memory_bytes, attention_backend=attention,
        observed_by="selfcorr.validation.technical.preflight")


class Inspection(NamedTuple):
    """Facts found BEFORE a manifest exists (TV-1-P3). They authorize nothing and no execution believes them: it observes
    everything again under its own authority (:func:`observe`)."""

    facts: dict[str, Any]                              # fields of an EnvironmentIdentity; absent where nothing was found
    model: Optional[FileInventory]
    tokenizer: Optional[VerifiedTokenizer]
    prompts: dict[str, MeasuredPrompt]
    software: Optional[dict[str, str]]
    missing: dict[str, str]                            # what could not be established, and why


def inspect_environment(m: FixtureManifest, model_cfg, *, architecture: Mapping[str, Any], precision: str, prompt_ids: Sequence[str],
                        planned: Optional[Mapping[str, int]] = None,
                        model_dir: Optional[Path] = None, tokenizer_dir: Optional[Path] = None, artifacts: Any = None, commit: Callable[[], str] = implementation_commit,
                        device: Optional[Callable[[], DeviceFacts]] = None) -> Inspection:
    """What this computer already has. It breaks the circle in which an observation needed an authorization whose content is that
    observation. It hashes local files, reads headers, configuration and tokenizer, and renders the planned prompts. It loads no
    weights, runs no forward, downloads and provisions nothing. A machine is asked only through ``device``, which a caller
    passes on purpose; without it the machine is reported as not inspected. ``artifacts``: the published files, which the local ones have
    to be (:mod:`.artifacts`)."""
    from .artifacts import compare, model_problems

    listed = [] if artifacts is None else model_problems(artifacts, model_cfg)
    facts: dict[str, Any] = {}
    missing: dict[str, str] = {}
    model = tok = software = None
    prompts: dict[str, MeasuredPrompt] = {}
    try:
        facts["implementation_commit"] = commit()
    except SafetyGateError as exc:
        missing["implementation commit"] = str(exc)
    if model_dir is None:
        missing["model files"] = "no local directory with the pinned revision was named"
    else:
        try:
            files = inspect_model_files(model_dir, architecture, dtype=PRECISIONS[precision], parameters=model_cfg.parameters)
            wrong = listed + ([] if artifacts is None else compare(artifacts, "model", model_dir, files.inventory)[1]) + files.problems
            if wrong:
                missing["model files"] = "; ".join(wrong)
            else:
                model = files.inventory
                facts["model_files_sha256"] = model.sha256
        except (SafetyGateError, SchemaError) as exc:
            missing["model files"] = str(exc)
    if tokenizer_dir is None:
        missing["tokenizer files"] = "no local directory with the pinned revision was named"
        missing["prompt lengths"] = "they are measured with the tokenizer files"
    else:
        try:
            tok = inspect_tokenizer(tokenizer_dir, model_cfg, m.prompt_template)
            prompts, problems = measure_prompts(m, tok.tokenizer, planned=planned, prompt_ids=prompt_ids)
            wrong = listed + ([] if artifacts is None else compare(artifacts, "tokenizer", tokenizer_dir, tok.inventory)[1]) + tok.problems
            if wrong:
                missing["tokenizer files"] = "; ".join(wrong)
            else:
                facts |= {"tokenizer_files_sha256": tok.inventory.sha256, "special_tokens": tok.special, "prompt_template_sha256": tok.template_sha256}
            if problems:
                missing["prompt lengths"] = "; ".join(problems)
        except (SafetyGateError, SchemaError, ConfigError) as exc:
            tok, prompts = None, {}
            missing["tokenizer files"] = str(exc)
            missing["prompt lengths"] = "they are measured with the tokenizer files"
    if device is None:
        missing["machine"] = "not inspected: that needs an already provisioned machine and an explicit request"
    else:
        try:
            found = device()
            software = software_identity(found.driver, found.details)
            facts |= {"device": found.device, "device_memory_bytes": found.memory_bytes, "software_sha256": content_digest(software)}
        except SafetyGateError as exc:
            missing["machine"] = str(exc)
    return Inspection(facts, model, tok, prompts, software, missing)


STATES = ("planned", "observed", "verified", "authorized", "empirically_qualified")


def configuration_status(plan: PretrainedExecutionPlan, observed: Optional[ObservedEnvironment] = None,
                         authority=None) -> dict[str, dict[str, Any]]:
    """The state of every binding, derived here and stated nowhere: no caller passes a flag or a finished state."""
    from .execution import authority_problems

    findings = execution_problems(plan, observed)
    authorized = not findings and not authority_problems(plan, authority)
    out = {}
    for k, want in plan.environment:
        got = None if observed is None else getattr(observed, k)
        out[k] = {"planned": want is not None, "observed": got is not None, "verified": want is not None and got == want,
                  "authorized": authorized and got == want, "empirically_qualified": False}
    return out


# -- loading -----------------------------------------------------------------------------------------------------------------------

_EXPORTED: dict[str, tuple[str, str, int]] = {}        # inventory digest -> weights, fixture id, seed; this process only


def export_offline_fixture(model, tokenizer, model_dir: Path, tokenizer_dir: Path) -> None:
    """Write a registered random-weight fixture as local files, so that the loader can be exercised without a
    pretrained one."""
    from ...generation.models import _weights_fingerprint, authorize_offline_model

    record = authorize_offline_model(model)
    for d in (model_dir, tokenizer_dir):
        if Path(d).exists() and any(Path(d).iterdir()):
            raise SafetyGateError("a fixture is exported into an empty directory")
    model.save_pretrained(str(model_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(tokenizer_dir))
    _EXPORTED[take_inventory(Path(model_dir)).sha256] = (_weights_fingerprint(model), record.model_config_id, record.seed)


def load_verified_model(authority, plan: PretrainedExecutionPlan, observed: ObservedEnvironment, model_dir: Path,
                        architecture: Mapping[str, Any], *, parameters: Optional[int] = None, supervisor=None):
    """The planned model from verified local files, on the planned device, in the planned precision and with the planned
    attention implementation. Permission and files are checked again immediately before they are used.

    Reading and hashing the files can take minutes. ``supervisor``, the runner whose session pays for them, therefore looks at the machine
    again after that and directly before the weights (TV-1-P5.1, SD15, SD16, PB16). Without one, or with one of another execution, no real
    model is loaded; a synthetic identity loads only a random fixture that this process exported."""
    from ...generation.authority import _register_verified

    require_executable(plan, observed, authority)
    _supervised(authority, supervisor)
    dtype = PRECISIONS[plan.precision]
    if architecture_digest(architecture) != plan.architecture_sha256:
        raise SafetyGateError("the architecture is not the planned one")
    files = inspect_model_files(model_dir, architecture, dtype=dtype, parameters=parameters)
    if files.problems:
        raise SafetyGateError("model files refused: " + "; ".join(files.problems))
    digest = files.inventory.sha256
    if digest != plan.environment.model_files_sha256:
        raise SafetyGateError("the model files are not the planned ones")
    if authority.synthetic and digest not in _EXPORTED:
        raise SafetyGateError("a synthetic identity loads only a fixture that this process exported")
    import torch
    from transformers import LlamaForCausalLM

    if supervisor is not None:
        supervisor.before_weights()
    authority.check()                                  # after the look: it can take time as well
    model, info = LlamaForCausalLM.from_pretrained(
        str(model_dir), local_files_only=True, use_safetensors=True, trust_remote_code=False,
        dtype=getattr(torch, dtype), attn_implementation=plan.environment.attention_backend, output_loading_info=True)
    left = {k: sorted(map(str, v)) for k, v in info.items() if v}
    if left:
        raise SafetyGateError(f"the weights were not loaded completely: {left}")
    if inventory_problems(files.inventory, Path(model_dir)):
        raise SafetyGateError("the model files changed while they were loaded")
    if not authority.synthetic:                        # pragma: no cover - no production identity is enrolled
        model = model.to("cuda:0")
    model.eval()
    kinds = {str(p.dtype).removeprefix("torch.") for p in model.parameters()}
    if kinds != {dtype} or model.config._attn_implementation != plan.environment.attention_backend:
        raise SafetyGateError(f"loaded as {sorted(kinds)} with {model.config._attn_implementation}")
    if authority.synthetic:
        _adopt_fixture(model, digest)
    _register_verified(model, authority, model_files_sha256=digest)
    return model


def _supervised(authority, supervisor) -> None:
    from .runner import TechnicalRunner

    if supervisor is None:
        if not authority.synthetic:
            raise SafetyGateError("a real model is loaded only by the runner that supervises its session")
    elif not isinstance(supervisor, TechnicalRunner) or supervisor.authority is not authority or (
            not authority.synthetic and (type(supervisor) is not TechnicalRunner or any(callable(getattr(TechnicalRunner, k, None)) for k in vars(supervisor)) or supervisor.policy is None)):
        raise SafetyGateError("the model would be loaded without the supervision of this execution")


def _adopt_fixture(model, digest: str) -> None:
    """A reloaded fixture is the exported one, weight for weight, before it counts as one."""
    from ...generation.models import _register_offline_fixture, _weights_fingerprint

    weights, name, seed = _EXPORTED[digest]
    if _weights_fingerprint(model) != weights:
        raise SafetyGateError("the reloaded weights are not those of the exported fixture")
    model.config._name_or_path = ""
    _register_offline_fixture(model, name, seed)
