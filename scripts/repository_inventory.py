"""Repository inventory and migration scans (Stage 5C verification; no files are moved or changed).

Scans the files Git would carry: tracked files plus untracked, non-ignored files. It looks for:
- credentials and secrets;
- personal absolute paths;
- agent-specific configuration;
- automatic AI attribution and promotional text;
- temporary artifacts;
- downloaded model or dataset files;
- large or binary files;
- personal names and e-mail addresses (reported for the owner's decision, never removed).

Usage:
    python scripts/repository_inventory.py --json            # findings as JSON (exit 1 if a blocking finding)
    python scripts/repository_inventory.py --write-markdown docs/REPOSITORY_INVENTORY.md
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECRET = [re.compile(p) for p in (r"\bhf_[A-Za-z0-9]{30,}\b", r"\bsk-[A-Za-z0-9_-]{20,}", r"\bgh[pousr]_[A-Za-z0-9]{36,}\b",
                                  r"\bAKIA[0-9A-Z]{16}\b", "-----BEGIN " + r"[A-Z ]*PRIVATE KEY-----",
                                  r"(?i)\b(api[_-]?key|secret|password|token)\s*[:=]\s*['\"][A-Za-z0-9/+_\-]{16,}['\"]")]
PERSONAL_PATH = re.compile(r"(?i)([A-Z]:\\\\?Users\\\\?[A-Za-z0-9._-]+|/Users/[a-z][a-z0-9._-]+/|/home/[a-z][a-z0-9._-]+/)")
AGENT_PATHS = re.compile(r"(?i)(^|/)(\.claude|claude\.md|agents\.md|\.cursor|\.cursorrules|\.aider[^/]*|\.codex|"
                         r"\.windsurfrules|copilot-instructions\.md|\.continue)(/|$)")
ATTRIBUTION = re.compile("(?i)(co-authored-by:|generated with \\[|noreply@anthropic|\U0001F916)")
TEMP = re.compile(r"(?i)(\.tmp|\.log|\.bak|\.swp|\.orig|~|\.pyc)$|(^|/)(\.DS_Store|Thumbs\.db|__pycache__|\.pytest_cache)(/|$)")
MODEL_DATA = re.compile(r"(?i)\.(safetensors|bin|pt|pth|ckpt|gguf|onnx|npy|npz|h5|hdf5|parquet|arrow|pkl|pickle|zip|"
                        r"tar|gz|tgz|7z)$")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}")
EMAIL_OK = re.compile(r"(?i)@(example\.(com|org|invalid)|users\.noreply\.github\.com)$")
LARGE = 1_000_000
# an unrelated local file of the owner (TV-I2.3): dropped by name, before anything looks at it
UNRELATED = frozenset({"tatus --short"})

CATEGORIES = [
    ("Source code", lambda p: p.startswith("src/") and not p.startswith("src/selfcorr/annotation/human/webtool_assets/")),
    ("Browser tool assets", lambda p: p.startswith("src/selfcorr/annotation/human/webtool_assets/")),
    ("Tests", lambda p: p.startswith("tests/")),
    ("Configurations", lambda p: p.startswith("configs/")),
    ("Dependency constraints", lambda p: p.startswith("constraints/") or p == "pyproject.toml"),
    ("CI workflows", lambda p: p.startswith(".github/")),
    ("Research decisions", lambda p: p == "docs/RESEARCH_DECISIONS.md"),
    ("Stage reports", lambda p: re.match(r"docs/STAGE_\d", p) is not None),
    ("Rubrics", lambda p: p.startswith("docs/rubrics/")),
    ("Audits and licence records", lambda p: re.search(r"AUDIT|REGISTRY|LICEN", p) is not None and p.startswith("docs/")),
    ("Scripts", lambda p: p.startswith("scripts/")),
    ("Third-party placeholders", lambda p: p.startswith("third_party/")),
    ("Other documentation", lambda p: p.startswith("docs/")),
    ("Repository metadata", lambda p: True),
]


def files() -> list[str]:
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard"],
                         capture_output=True, text=True, check=True).stdout.splitlines()
    return sorted(p for p in out if p not in UNRELATED and (ROOT / p).is_file())


def scan(paths: list[str]) -> dict[str, list[str]]:
    f: dict[str, list[str]] = defaultdict(list)
    for p in paths:
        full = ROOT / p
        size = full.stat().st_size
        if AGENT_PATHS.search(p):
            f["agent_config"].append(p)
        if TEMP.search(p):
            f["temporary_artifact"].append(p)
        if MODEL_DATA.search(p):
            f["model_or_dataset_file"].append(p)
        if size > LARGE:
            f["large_file"].append(f"{p} ({size} bytes)")
        try:
            text = full.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            f["binary_file"].append(p)
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if any(rx.search(line) for rx in SECRET):
                f["secret"].append(f"{p}:{n}")
            if PERSONAL_PATH.search(line):
                f["personal_absolute_path"].append(f"{p}:{n}")
            if ATTRIBUTION.search(line) and p != "scripts/repository_inventory.py":
                f["ai_attribution_or_promotion"].append(f"{p}:{n}: {line.strip()[:100]}")
            for m in EMAIL.findall(line):
                if not EMAIL_OK.search(m):
                    f["email_address"].append(f"{p}:{n}: {m}")
            if re.search(r"(?i)\bclaude code\b", line):
                f["agent_product_mention"].append(f"{p}:{n}: {line.strip()[:100]}")
    return dict(f)


BLOCKING = ("secret", "personal_absolute_path", "agent_config", "ai_attribution_or_promotion", "temporary_artifact",
            "model_or_dataset_file", "large_file", "binary_file")


def categorize(paths: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {name: [] for name, _ in CATEGORIES}
    for p in paths:
        for name, pred in CATEGORIES:
            if pred(p):
                out[name].append(p)
                break
    return out


def markdown(paths: list[str], findings: dict) -> str:
    cats = categorize(paths)
    lines = ["# Repository Inventory (generated)", "",
             "Generated by `python scripts/repository_inventory.py --write-markdown docs/REPOSITORY_INVENTORY.md` from the "
             "files Git would carry (tracked plus untracked, non-ignored). Regenerate after the migration and compare. "
             "Licence and attribution obligations: `docs/REPOSITORY_MIGRATION_CHECKLIST.md` §5.", "",
             "| Category | Files |", "|---|---|"]
    lines += [f"| {k} | {len(v)} |" for k, v in cats.items()]
    lines += ["", f"Total: {len(paths)} files.", "", "## Scan findings", ""]
    for k in BLOCKING + ("email_address", "agent_product_mention"):
        v = findings.get(k, [])
        lines.append(f"- **{k}**: {len(v)}" + ("" if not v else " — " + "; ".join(v[:20])))
    lines += ["", "## Files by category", ""]
    for k, v in cats.items():
        if v:
            lines += [f"### {k} ({len(v)})", "", *[f"- `{p}`" for p in v], ""]
    return "\n".join(lines).rstrip() + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--write-markdown")
    args = ap.parse_args(argv)
    paths = files()
    findings = scan(paths)
    if args.write_markdown:
        (ROOT / args.write_markdown).write_text(markdown(paths, findings), encoding="utf-8")
    report = {"files": len(paths), "categories": {k: len(v) for k, v in categorize(paths).items()}, "findings": findings,
              "blocking": {k: findings[k] for k in BLOCKING if findings.get(k)}}
    if args.json or not args.write_markdown:
        print(json.dumps(report, indent=2))
    return 1 if report["blocking"] else 0


if __name__ == "__main__":
    sys.exit(main())
