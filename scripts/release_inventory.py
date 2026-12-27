"""Reviewed-release inventory: record a tree, and compare a checkout or a commit with it later (M8; read-only).

    python scripts/release_inventory.py --write PATH                 # inventory of the working tree
    python scripts/release_inventory.py --verify PATH                # working tree against the inventory
    python scripts/release_inventory.py --verify PATH --commit REV   # a published commit against the inventory

Files are those Git tracks plus untracked, non-ignored ones (``--exclude`` leaves out unrelated local files). Digests
are over line-ending-normalized bytes, so a checkout and a commit of the same content agree. The inventory is
written outside the tree it describes: a file cannot contain its own digest, and the future commit id is not known when
the review ends - it is supplied at verification. Git is only read. Exit code 1 means a difference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "selfcorr-release-inventory/1"
# an unrelated local file of the owner (TV-I2.3): dropped by name, before anything looks at it
UNRELATED = frozenset({"tatus --short"})
PACKAGES = ("numpy", "pydantic", "pytest", "pyyaml", "tokenizers", "torch", "transformers")


def _git(*args: str, text: bool = True):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=text, check=True,
                          encoding="utf-8" if text else None).stdout


def digest(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def working_tree(exclude=()) -> dict[str, str]:
    names = _git("ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0")
    return {n: digest((ROOT / n).read_bytes()) for n in sorted(set(names) - UNRELATED) if n and n not in exclude
            and (ROOT / n).is_file()}


def commit_tree(rev: str) -> dict[str, str]:
    names = [n for n in _git("ls-tree", "-r", "-z", "--name-only", rev).split("\0") if n]
    p = subprocess.run(["git", "-C", str(ROOT), "cat-file", "--batch"], capture_output=True, check=True,
                       input="".join(f"{rev}:{n}\n" for n in names).encode("utf-8")).stdout
    out, at = {}, 0
    for n in names:
        end = p.index(b"\n", at)
        size = int(p[at:end].split()[2])
        out[n] = digest(p[end + 1:end + 1 + size])
        at = end + 1 + size + 1
    return out


def implementation(files: dict[str, str]) -> str:
    """The implementation identity from an inventory (same value as selfcorr.validation.freshness)."""
    tops = ("src", "configs", "constraints", "pyproject.toml")
    h = hashlib.sha256()
    for top in tops:
        for n in sorted(x for x in files if x == top or x.startswith(top + "/")):
            h.update(f"{n}\0{files[n]}\n".encode("utf-8"))
    return "impl-" + h.hexdigest()


def describe(files: dict[str, str]) -> dict:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    return {"format": FORMAT, "base_commit": _git("rev-parse", "HEAD").strip(),
            "base_branch": _git("rev-parse", "--abbrev-ref", "HEAD").strip(),
            "published_commit": None, "note": "published_commit is unknown at review time and supplied when verifying",
            "implementation_identity": implementation(files), "python": platform.python_version(),
            "platform": platform.system(), "packages": versions, "files": files}


def compare(expected: dict[str, str], found: dict[str, str]) -> dict[str, list[str]]:
    return {"missing": sorted(set(expected) - set(found)), "unexpected": sorted(set(found) - set(expected)),
            "changed": sorted(n for n in set(expected) & set(found) if expected[n] != found[n])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", type=Path)
    g.add_argument("--verify", type=Path)
    ap.add_argument("--commit")
    ap.add_argument("--exclude", action="append", default=[])
    a = ap.parse_args(argv)
    if a.write:
        if a.commit:
            ap.error("--commit belongs to --verify")
        out = a.write.resolve()
        if out.is_relative_to(ROOT):
            ap.error("write the inventory outside the repository it describes")
        out.write_text(json.dumps(describe(working_tree(a.exclude)), indent=1) + "\n", encoding="utf-8")
        print(f"{out.name}: written")
        return 0
    inv = json.loads(a.verify.read_text(encoding="utf-8"))
    if inv.get("format") != FORMAT:
        ap.error("not a release inventory")
    diff = compare(inv["files"], commit_tree(a.commit) if a.commit else working_tree(a.exclude))
    for kind, names in diff.items():
        for n in names:
            print(f"{kind}: {n}")
    same = not any(diff.values())
    print("identical to the reviewed release" if same else "DIFFERS from the reviewed release")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
