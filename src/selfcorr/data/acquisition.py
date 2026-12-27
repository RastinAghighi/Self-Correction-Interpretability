"""Acquisition of the approved files of GD-P1: 21 dataset files and the two files of the research tokenizer (EC1-EC8, PA1-PA18).

A thin coordinator. Revisions, patterns, rows and licences come from the registry, the transport from :mod:`.access`, limits from
:mod:`.budget`, and a finished dataset lies where :mod:`.provision` puts it. The inventory adds the exact file names and sizes and is compared
with the registry, so neither can drift alone.

Order of an acquisition: plan and local files (offline) -> permission -> payload limit -> disk -> only then the publisher is asked for the
revision and the listing -> transfer into ``staging`` -> size and published digest of every file -> the complete directory is put in place in
one step, with a marker that holds the digests computed here. A marker alone proves nothing: every use computes the digests again.
Nothing is deleted. A file that is not what was published is moved to ``staging/set-aside`` and reported."""

from __future__ import annotations

import hashlib
import os
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fnmatch import fnmatchcase
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Optional

from pydantic import Field, field_validator, model_validator

from ..config.loader import find_config_dir, parse_config
from ..config.schema import StrictModel
from ..errors import BudgetExceededError, ConfigError, SafetyGateError, SchemaError, SelfCorrError, SourceRevisionError
from ..storage.ids import content_digest
from .access import SourceAccess, SourceFile
from .budget import DataBudget, check_free_disk
from .provision import MARKER, load_marker, snapshot_dir
from .store import atomic_write_json, sha256_file

if TYPE_CHECKING:  # pragma: no cover
    from ..config.registry import Registry

APPROVED_SHA256 = "ff9e1a2c5ccb3007dafde2eaf697234e5ce7c66f22ca6bcbffd24815174dbd33"
TOKENIZER = "tokenizer"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")
BEFORE = ("the access conditions and the terms of every repository are read and accepted by the researcher", "the download itself is authorized with its limit",
          "the data root lies outside the repository; about 30 GB of free space are recommended, which is advice and no limit")
OVERHEAD = "retries, repeated ranges, listings and protocol are not measured and not contained in the payload"


# -- the inventory ----------------------------------------------------------------------------------------------------------------------------------


class TokenizerFiles(StrictModel):
    model: str
    files: dict[str, int]
    files_sha256: Optional[dict[str, str]] = None      # synthetic only; the approved ones stand in the registered model


class AcquisitionConfig(StrictModel):
    schema_version: Literal[1]
    inventory_id: str = Field(min_length=1)
    status: Literal["approved", "synthetic"]
    payload_allowance_bytes: int = Field(gt=0)
    discovery: dict[str, dict[str, int]]
    protected: dict[str, dict[str, int]]
    tokenizer: TokenizerFiles
    provenance_notes: dict[str, str] = {}
    rows: Optional[dict[str, dict[str, int]]] = None   # synthetic only; the expected rows of real files stand in the registry

    @field_validator("discovery", "protected")
    @classmethod
    def _files(cls, v: dict) -> dict:
        for name, files in v.items():
            if not files:
                raise ValueError(f"{name}: no file is named")
            _check_paths(name, files)
        return v

    @model_validator(mode="after")
    def _whole(self) -> "AcquisitionConfig":
        _check_paths(TOKENIZER, self.tokenizer.files)
        if set(self.tokenizer.files) != set(TOKENIZER_FILES):
            raise ValueError(f"the tokenizer is exactly {TOKENIZER_FILES}; no weight and no configuration of the model belongs to it")
        if set(self.discovery) & set(self.protected):
            raise ValueError("a source is either for discovery or protected")
        if self.status == "approved" and (self.rows is not None or self.tokenizer.files_sha256 is not None):
            raise ValueError("expected rows and digests of real files stand in the registry, not here")
        return self


def _check_paths(name: str, files: Mapping[str, int]) -> None:
    for p, size in files.items():
        parts = p.split("/")
        if set(p) & set("*?[]\\:") or any(x in ("", ".", "..") for x in parts) or parts[-1].startswith(".") or type(size) is not int or size < 1:
            raise ValueError(f"{name}: {p!r} is not one exact file with a positive size")
    if len({p.casefold() for p in files}) != len(files):
        raise ValueError(f"{name}: a file is named twice")


@dataclass(frozen=True)
class PlannedFile:
    path: str
    size: int
    split: Optional[str] = None
    config: Optional[str] = None
    format: Optional[str] = None
    sha256: Optional[str] = None                       # known before any listing: only for the tokenizer


@dataclass(frozen=True)
class Item:
    """One repository at one revision and the files of it that may be acquired."""

    id: str
    kind: str                                          # discovery | protected | tokenizer
    repo_id: str
    revision: str
    files: tuple[PlannedFile, ...]
    patterns: tuple[str, ...]
    rows: Optional[dict[str, int]]
    terms: dict[str, Any]
    note: str = ""

    @property
    def bytes(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def identity(self) -> dict:
        return {"id": self.id, "kind": self.kind, "repo_id": self.repo_id, "revision": self.revision, "rows": self.rows, "files": [
            [f.path, f.size, f.config, f.split, f.format, f.sha256] for f in self.files]}

    @property
    def sha256(self) -> str:
        return content_digest(self.identity)


@dataclass(frozen=True)
class AcquisitionPlan:
    inventory_id: str
    synthetic: bool
    allowance: int
    items: tuple[Item, ...]

    @property
    def sha256(self) -> str:
        return content_digest({"allowance": self.allowance, "synthetic": self.synthetic, "items": [i.identity for i in self.items]})

    @property
    def origin(self) -> str:
        return "fixture" if self.synthetic else "upstream"

    def item(self, name: str) -> Item:
        found = [i for i in self.items if i.id == name]
        if not found:
            raise ConfigError(f"{name!r} is no part of the inventory: {', '.join(i.id for i in self.items)}")
        return found[0]


def load_plan(registry: "Registry", path: Optional[Path] = None) -> AcquisitionPlan:
    """The inventory, resolved against the registry. Offline; every contradiction is refused."""
    from ..config.loader import load_yaml
    from ..dedup.profile import ProfileConfig

    cfg = parse_config(Path(path) if path else find_config_dir() / "dedup" / "acquisition_v1.yaml", AcquisitionConfig)
    profiled = ProfileConfig.model_validate(load_yaml(find_config_dir() / "dedup" / "profile_v0.yaml")).inventory.profiled
    problems, items = [], []
    if set(cfg.discovery) != set(profiled):
        problems.append(f"the discovery sources are not the profiled ones {sorted(profiled)}")
    if set(cfg.protected) != set(registry.protected_evaluation_datasets):
        problems.append(f"the protected sources are not the registered ones {sorted(registry.protected_evaluation_datasets)}")
    for kind, group in (("discovery", cfg.discovery), ("protected", cfg.protected)):
        for name, files in group.items():
            ds = registry.datasets.get(name)
            if ds is None or ds.source.kind != "huggingface" or ds.protected != (kind == "protected"):
                problems.append(f"{name}: not registered as a {kind} dataset of the Hub")
                continue
            planned, used = [], set()
            for p, size in files.items():
                hits = [d for d in ds.source.data_files if fnmatchcase(p, d.pattern)]
                if len(hits) != 1:
                    problems.append(f"{name}: {p} belongs to {len(hits)} registered splits")
                    continue
                used.add((hits[0].config, hits[0].split, hits[0].pattern))
                planned.append(PlannedFile(p, size, hits[0].split, hits[0].config, hits[0].format))
            if len(used) != len(ds.source.data_files):
                problems.append(f"{name}: a registered split has no file")
            rows = dict(ds.size.published_rows) if cfg.rows is None else cfg.rows.get(name)
            if rows is None or set(rows) != {d.split for d in ds.source.data_files}:
                problems.append(f"{name}: expected rows are not stated for every split")
            lic = ds.license
            items.append(Item(name, kind, ds.source.repo_id, ds.source.revision, tuple(planned), tuple(d.pattern for d in ds.source.data_files), rows, {
                "gated": ds.source.gated, "licence_declared": lic.spdx, "declared_in": lic.claim_source, "declaration_seen": lic.verified,
                "noncommercial": lic.noncommercial, "share_alike": lic.share_alike, "notes": lic.notes,
                "status": "declared by the publisher" if lic.spdx else "UNRESOLVED: no licence is declared"}, cfg.provenance_notes.get(name, "")))
    problems += [f"provenance note about the unknown source {n}" for n in set(cfg.provenance_notes) - {i.id for i in items}]
    m = registry.models.get(cfg.tokenizer.model)
    if m is None or not m.hf_repo or not m.tokenizer_revision or set(m.tokenizer_files_sha256 or {}) != set(TOKENIZER_FILES):
        problems.append("the tokenizer of the inventory is not that of a registered model with pinned files")
    else:
        pins = cfg.tokenizer.files_sha256 or m.tokenizer_files_sha256
        items.append(Item(TOKENIZER, TOKENIZER, m.hf_repo, m.tokenizer_revision, tuple(PlannedFile(p, s, sha256=pins.get(p)) for p, s in cfg.tokenizer.files.items()),
                          TOKENIZER_FILES, None, {"gated": False, "licence_declared": m.license, "notes": m.license_notes, "status": "declared by the publisher"}))
    if problems:
        raise ConfigError("the acquisition inventory does not fit the registry:\n  - " + "\n  - ".join(problems))
    plan = AcquisitionPlan(cfg.inventory_id, cfg.status == "synthetic", cfg.payload_allowance_bytes, tuple(items))
    if not plan.synthetic and plan.sha256 != APPROVED_SHA256:
        raise SafetyGateError(f"this inventory calls itself approved and is not the approved one ({plan.sha256})")
    return plan


def totals(items) -> dict:
    items = list(items)
    rows = [sum(i.rows.values()) for i in items if i.rows is not None]
    return {"files": sum(len(i.files) for i in items), "bytes": sum(i.bytes for i in items), "expected_rows": sum(rows) if rows else None}


def describe(plan: AcquisitionPlan) -> dict:
    kinds = {k: [i for i in plan.items if i.kind == k] for k in ("discovery", "protected", TOKENIZER)}
    return {"inventory_id": plan.inventory_id, "inventory_sha256": plan.sha256, "evidence": "synthetic_fixture" if plan.synthetic else "approved_inventory",
            "totals": {**{k: totals(v) for k, v in kinds.items()}, "datasets": totals(kinds["discovery"] + kinds["protected"]), "all": totals(plan.items)},
            "items": [{"id": i.id, "kind": i.kind, "repo_id": i.repo_id, "revision": i.revision, "bytes": i.bytes, "expected_rows": i.rows, "terms": i.terms,
                       **({"provenance_note": i.note} if i.note else {}), "files": [{k: v for k, v in vars(f).items() if v is not None} for f in i.files]}
                      for i in plan.items],
            "payload_allowance_bytes": plan.allowance, "not_in_the_payload": OVERHEAD, "before_an_acquisition": list(BEFORE),
            "note": "expected rows and sizes were published or recorded earlier; nothing here was counted in a file, and a plan authorizes nothing"}


# -- local files ------------------------------------------------------------------------------------------------------------------------------------


def location(data_root: Path, item: Item, registry: "Registry") -> Path:
    if item.kind == TOKENIZER:
        model = next(m.id for m in registry.models.values() if m.hf_repo == item.repo_id and m.tokenizer_revision == item.revision)
        return Path(data_root) / "tokenizers" / model / item.revision
    return snapshot_dir(Path(data_root), registry.datasets[item.id])


def git_blob_sha1(path: Path) -> str:
    """How git names a file: SHA-1 of its length and content. It is not the SHA-1 of the content."""
    h = hashlib.sha1(b"blob %d\0" % path.stat().st_size)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _linked(p: Path) -> bool:
    return p.is_symlink() or p.is_junction()


def _tree(directory: Path) -> tuple[dict[str, Path], list[str]]:
    """Every ordinary file below ``directory`` and what is no ordinary file. Links are not followed."""
    files, odd = {}, []
    for here, dirs, names in os.walk(directory):
        for n in [*dirs, *names]:
            p = Path(here) / n
            rel = p.relative_to(directory).as_posix()
            if _linked(p) or (n in names and not p.is_file()):
                odd.append(rel)
            elif n in names:
                files[rel] = p
        dirs[:] = [d for d in dirs if not _linked(Path(here) / d)]
    return files, odd


def _published(path: Path, want: SourceFile) -> Optional[str]:
    """What is wrong with a file against its published size and digest; ``None`` if nothing is."""
    if want.sha256 is None and want.git_blob_sha1 is None:
        return "nothing published identifies it"
    if path.stat().st_size != want.size:
        return f"{path.stat().st_size} bytes instead of {want.size}"
    if want.sha256 is not None and sha256_file(path) != want.sha256:
        return "its SHA-256 is not the published one"
    if want.git_blob_sha1 is not None and git_blob_sha1(path) != want.git_blob_sha1:
        return "its git blob id is not the published one"
    return None


@dataclass
class LocalState:
    state: str                                         # missing | verified | unverified | damaged
    problems: list[str] = field(default_factory=list)
    good: set[str] = field(default_factory=set)        # files whose digest was computed and agrees
    digests: dict[str, str] = field(default_factory=dict)


def local_state(item: Item, plan: AcquisitionPlan, directory: Path) -> LocalState:
    """The files at their final place, computed again from their bytes. The marker says what they were when they arrived."""
    if _linked(directory):
        return LocalState("damaged", [f"{item.id}: its directory is a link"])
    if not directory.is_dir():
        return LocalState("damaged" if directory.exists() else "missing", [f"{item.id}: nothing at {directory}"])
    files, odd = _tree(directory)
    files.pop(MARKER, None)
    problems = [f"{item.id}: {x} is a link or no ordinary file" for x in odd] + [f"{item.id}: {x} does not belong here" for x in sorted(set(files) - {f.path for f in item.files})]
    try:
        marker = load_marker(directory) or {}
        about = marker.get("acquisition")
        known = {f["path"]: f for f in marker.get("files", [])}
    except (ValueError, KeyError, TypeError, AttributeError):
        about, known, marker = None, {}, {}
        problems.append(f"{item.id}: its marker cannot be read")
    if not isinstance(about, dict):
        return LocalState("damaged" if problems else "unverified", problems or [f"{item.id}: no record of this acquisition; the files are compared once the publisher's listing is available"])
    if about.get("origin") != plan.origin:
        raise SafetyGateError(f"{item.id}: {directory} holds {about.get('origin')} files, and this inventory is {plan.origin}; synthetic and real files are never mixed")
    if about.get("item_sha256") != item.sha256 or (marker.get("repo_id"), marker.get("revision")) != (item.repo_id, item.revision):
        problems.append(f"{item.id}: the files belong to another inventory")
    out = LocalState("verified", problems)
    for f in item.files:
        path, was = files.get(f.path), known.get(f.path, {})
        if path is None:
            out.problems.append(f"{item.id}: {f.path} is missing")
            continue
        got = sha256_file(path)
        if path.stat().st_size != f.size or got != was.get("local_sha256") or (f.sha256 or got) != got or (was.get("sha256") or got) != got:
            out.problems.append(f"{item.id}: {f.path} is not the file that was acquired")
        else:
            out.good.add(f.path)
            out.digests[f.path] = got
    if out.problems:
        out.state = "damaged"
    return out


def survey(plan: AcquisitionPlan, registry: "Registry", data_root: Path) -> dict[str, LocalState]:
    return {i.id: local_state(i, plan, location(data_root, i, registry)) for i in plan.items}


def needs(plan: AcquisitionPlan, local: Mapping[str, LocalState], only: Optional[set[str]] = None) -> dict:
    """The payload in its parts. What cannot be proven locally counts as something that has to be transferred."""
    wanted = [i for i in plan.items if only is None or i.id in only]
    have = sum(f.size for i in wanted for f in i.files if local[i.id].state == "verified")
    return {"selected": [i.id for i in wanted], "expected_payload_bytes": sum(i.bytes for i in wanted), "verified_existing_bytes": have,
            "remaining_payload_bytes": sum(i.bytes for i in wanted) - have,
            "planned_downloads": [f"{i.id}/{f.path}" for i in wanted if local[i.id].state != "verified" for f in i.files]}


# -- acquisition ------------------------------------------------------------------------------------------------------------------------------------


def check_publisher(item: Item, source: SourceAccess) -> dict[str, SourceFile]:
    """The revision and the listing of the publisher against the inventory, before one byte of a file is transferred."""
    source.verify_revision()
    if (source.repo_id, source.revision) != (item.repo_id, item.revision):
        raise SourceRevisionError(f"{item.id}: the source is not {item.repo_id}@{item.revision}")
    listed = {f.path: f for f in source.list_files()}
    matching = {f.path for p in item.patterns for f in source.match(p)}
    want, problems = {f.path: f for f in item.files}, []
    problems += [f"{p} is published and not in the inventory" for p in sorted(matching - set(want))]
    problems += [f"{p} is not published" for p in sorted(set(want) - set(listed))]
    for p in sorted(set(want) & set(listed)):
        got = listed[p]
        if got.size != want[p].size:
            problems.append(f"{p} has {got.size} bytes instead of {want[p].size}")
        if got.sha256 is None and got.git_blob_sha1 is None:
            problems.append(f"{p}: nothing published identifies its content")
        if want[p].sha256 is not None and got.sha256 not in (None, want[p].sha256):
            problems.append(f"{p} is published with another digest than the registered one")
    if problems:
        raise SourceRevisionError(f"{item.id}: what is published is not the approved inventory: " + "; ".join(problems))
    return {p: SourceFile(p, want[p].size, listed[p].sha256 or want[p].sha256, listed[p].git_blob_sha1) for p in want}


def _set_aside(staging: Path, path: Path, name: str) -> str:
    """Move a file or directory out of the way. Nothing is overwritten or deleted."""
    n = 0
    while (target := staging / "set-aside" / f"{name}.{n}").exists():
        n += 1
    target.parent.mkdir(parents=True, exist_ok=True)
    path.rename(target)
    return str(target)


def _acquire_item(item: Item, plan: AcquisitionPlan, source: SourceAccess, data_root: Path, target: Path, log: Callable[[str], None]) -> dict:
    published = check_publisher(item, source)
    staging = Path(data_root) / "staging"
    work, aside, reused, moved = staging / item.id / item.revision[:12], [], [], []
    if _linked(work) or (work.exists() and not work.is_dir()):
        raise SafetyGateError(f"{item.id}: {work} is no ordinary directory")
    if target.exists() or _linked(target):             # incomplete, damaged or unverified: it is taken apart in the staging area, file by file
        aside.append(_set_aside(staging, target, f"{item.id}-{item.revision[:12]}"))
    incoming = target.with_name(target.name[:12] + ".incoming")
    if incoming.exists() or _linked(incoming):         # an earlier publication did not end
        aside.append(_set_aside(staging, incoming, f"{item.id}-incoming"))
    # what earlier runs moved away is no evidence either, but a file in it that is exactly the published one need not be transferred again
    older = [str(p) for name in (item.revision[:12], "incoming") for p in sorted((staging / "set-aside").glob(f"{item.id}-{name}.*"))]
    places = [Path(a) for a in dict.fromkeys([*aside, *older]) if not _linked(Path(a)) and Path(a).is_dir()]
    work.mkdir(parents=True, exist_ok=True)
    for f in item.files:
        here, want = work / f.path, published[f.path]
        for old in [here, *(p / f.path for p in places)]:
            if not old.is_file() or _linked(old):
                continue
            if _published(old, want) is None:
                if old != here:
                    here.parent.mkdir(parents=True, exist_ok=True)
                    old.replace(here)
                reused.append(f.path)
                break
            if old == here:
                _set_aside(staging, here, f"{item.id}-{Path(f.path).name}")
        else:
            log(f"{item.id}: {f.path} ({f.size} bytes)")
            source.fetch(f.path, work)
            wrong = _published(here, want) if here.is_file() and not _linked(here) else "it is no ordinary file"
            if wrong:
                if here.exists():
                    _set_aside(staging, here, f"{item.id}-{Path(f.path).name}")
                raise SafetyGateError(f"{item.id}: {f.path} is refused: {wrong}")
            moved.append(f.path)
    files = []
    for f in item.files:
        end = incoming / f.path
        end.parent.mkdir(parents=True, exist_ok=True)
        (work / f.path).replace(end)
        files.append({"path": f.path, "size": f.size, "split": f.split, "sha256": published[f.path].sha256, "git_blob_sha1": published[f.path].git_blob_sha1,
                      "local_sha256": sha256_file(end)})
    atomic_write_json(incoming / MARKER, {"repo_id": item.repo_id, "revision": item.revision, "files": files, "verified_at": datetime.now(timezone.utc).isoformat(),
                                          "terms": item.terms, "acquisition": {"inventory_id": plan.inventory_id, "inventory_sha256": plan.sha256,
                                                                               "item_sha256": item.sha256, "origin": plan.origin}})
    incoming.rename(target)
    state = local_state(item, plan, target)
    if state.state != "verified":
        raise SchemaError(f"{item.id}: after its transfer: {state.problems[:3]}")
    return {"status": "acquired", "transferred_files": moved, "transferred_payload_bytes": sum(f.size for f in item.files if f.path in moved), "reused_files": reused,
            "set_aside": aside}


def acquire(plan: AcquisitionPlan, registry: "Registry", data_root: Path, open_source: Callable[[Item], SourceAccess], *, authorize: bool,
            max_payload_bytes: Optional[int], only: Optional[set[str]] = None, budget: DataBudget = DataBudget(), log: Callable[[str], None] = lambda m: None) -> dict:
    """``open_source`` is called after permission, payload limit and disk were checked, so nobody is asked anything before. Each repository
    is finished or refused by itself; one that fails takes nothing from the others."""
    for name in only or ():
        plan.item(name)
    local = survey(plan, registry, data_root)
    need = needs(plan, local, only)
    todo = [i for i in plan.items if i.id in need["selected"] and local[i.id].state != "verified"]
    results: dict[str, dict] = {i.id: {"status": "already_verified"} for i in plan.items if i.id in need["selected"] and i not in todo}
    if todo:
        if not authorize:
            raise SafetyGateError(f"{need['remaining_payload_bytes']} bytes are missing or unproven; an acquisition needs --authorize-download and --max-total-download-gb. "
                                  "Nobody was asked anything")
        limit = min(max_payload_bytes or 0, plan.allowance)
        if need["remaining_payload_bytes"] > limit:
            raise BudgetExceededError(f"{need['remaining_payload_bytes']} bytes of payload are needed and at most {limit} are authorized")
        check_free_disk(Path(data_root), need["remaining_payload_bytes"], budget)
    for i in todo:
        try:
            results[i.id] = _acquire_item(i, plan, open_source(i), Path(data_root), location(data_root, i, registry), log)
        except SelfCorrError as exc:
            results[i.id] = {"status": "failed", "error": str(exc)[:800], "exit_code": exc.exit_code}
        except OSError as exc:                         # a program that holds a file open, a full disk: the same command continues later
            results[i.id] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:800], "exit_code": 2}
    after = survey(plan, registry, data_root) if todo else local
    return {"evidence": describe(plan)["evidence"], "inventory_sha256": plan.sha256, "data_root": str(data_root), **need, "results": results,
            "transferred_payload_bytes": sum(r.get("transferred_payload_bytes", 0) for r in results.values()), "measured_traffic_bytes": None, "not_measured": OVERHEAD,
            "state": {k: v.state for k, v in after.items()}, "complete": all(after[k].state == "verified" for k in need["selected"]),
            "note": "verified files are what was published at the pinned revisions; nothing was characterized, admitted or deduplicated"}


def copy_file(source: Path, target: Path) -> None:
    """Used by a simulated publisher."""
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
