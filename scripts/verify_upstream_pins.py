"""Re-verify pinned Hugging Face revisions against the Hub (metadata only; downloads nothing).

For every dataset and model with a Hub source it checks that the pinned commit still resolves
(GET /api/{datasets|models}/<repo>/revision/<sha>) and reports whether the default branch has moved since.

    python scripts/verify_upstream_pins.py            # human-readable report
    python scripts/verify_upstream_pins.py --json

Needs network access. It is NOT part of the default test suite. It sends a generic User-Agent and only sends
HF_TOKEN if that variable is set (needed for gated repositories). Exit code 1 if any pin fails to resolve.

Status: written in Stage 1 but not executed (no Python interpreter was available; see docs/STAGE_01_REPORT.md).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from selfcorr.config.registry import Registry  # noqa: E402
from selfcorr.config.schema import HuggingFaceSource  # noqa: E402

API = "https://huggingface.co/api"


def _get(url: str) -> tuple[int, dict]:
    headers = {"User-Agent": "selfcorr-pin-check/0.1"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 - fixed https host
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, {}
    except (urllib.error.URLError, TimeoutError) as exc:
        return 0, {"error": str(exc)}


def check(kind: str, repo: str, revision: str) -> dict:
    status, pinned = _get(f"{API}/{kind}/{repo}/revision/{revision}")
    head_status, head = _get(f"{API}/{kind}/{repo}")
    return {
        "kind": kind,
        "repo": repo,
        "pinned": revision,
        "pinned_resolves": status == 200 and pinned.get("sha") == revision,
        "http_status": status,
        "current_main": head.get("sha") if head_status == 200 else None,
        "moved_since_pin": head_status == 200 and head.get("sha") != revision,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    registry = Registry.load()
    results = []
    for ds in registry.datasets.values():
        if isinstance(ds.source, HuggingFaceSource):
            results.append({"id": ds.id, **check("datasets", ds.source.repo_id, ds.source.revision)})
    for model in registry.models.values():
        if model.hf_repo and model.revision:
            results.append({"id": model.id, **check("models", model.hf_repo, model.revision)})
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for r in results:
            state = "OK " if r["pinned_resolves"] else "BAD"
            moved = " (main has moved)" if r["moved_since_pin"] else ""
            print(f"[{state}] {r['id']:26} {r['repo']} @ {r['pinned'][:12]}{moved}")
    return 0 if all(r["pinned_resolves"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
