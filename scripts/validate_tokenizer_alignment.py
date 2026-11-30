"""Tokenizer-only alignment validation for the pinned subject tokenizer (D-108). Network; no model weights.

Usage:
    python scripts/validate_tokenizer_alignment.py --plan                 # Hub metadata only: files + sizes
    python scripts/validate_tokenizer_alignment.py --download-dir DIR     # fetch ONLY tokenizer.json and
                                                                          # tokenizer_config.json, then validate
    python scripts/validate_tokenizer_alignment.py --local-dir DIR        # files already on disk; no network

The tokenizer is loaded with the Stage 4 production loader (``generation.models.load_research_tokenizer``: generic
``tokenizer.json`` backend, pinned hashes, pipeline check), never ``AutoTokenizer`` (transformers#45488), and every
case is also compared with ``tokenizers.Tokenizer.from_file`` on the same file.

Downloads are bounded to the two tokenizer files at the pinned ``tokenizer_revision`` from
``configs/models/<model>.yaml``. vLLM detokenization and pretrained replay parity are separate GPU checks.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

FILES = ("tokenizer.json", "tokenizer_config.json")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="deepseek_r1_distill_llama_8b")
    ap.add_argument("--plan", action="store_true", help="print the files and sizes to be downloaded; download nothing")
    ap.add_argument("--download-dir", type=Path)
    ap.add_argument("--local-dir", type=Path, help="existing tokenizer.json + tokenizer_config.json (no download)")
    args = ap.parse_args(argv)

    from selfcorr.config.registry import Registry

    model = Registry.load().model(args.model)
    repo, rev = model.hf_repo, model.tokenizer_revision
    if not repo or not rev:
        print(f"{args.model} has no pinned tokenizer", file=sys.stderr)
        return 2
    if args.local_dir is not None:
        local = str(args.local_dir)
        plan = {"repo": repo, "revision": rev, "local_dir": local}
    else:
        from huggingface_hub import HfApi, snapshot_download

        info = HfApi().get_paths_info(repo, list(FILES), revision=rev)
        plan = {"repo": repo, "revision": rev, "files": {i.path: getattr(i, "size", None) for i in info}}
        if args.plan or args.download_dir is None:
            print(json.dumps(plan, indent=2))
            return 0
        local = snapshot_download(repo, revision=rev, allow_patterns=list(FILES), local_dir=str(args.download_dir))
    from tokenizers import Tokenizer

    from selfcorr.annotation.tokenizer_validation import validate_alignment
    from selfcorr.generation.models import library_versions, load_research_tokenizer, tokenizer_file_hashes

    tok = load_research_tokenizer(model, local_dir=local)  # refuses wrong hashes or a replaced pipeline
    reference = Tokenizer.from_file(str(Path(local) / "tokenizer.json"))
    specials = {k: v for k, v in (model.special_tokens or {}).items() if isinstance(v, int)}
    specials.update({t: specials[k] for t, k in (("<think>", "think_open_token_id"),
                                                 ("</think>", "think_close_token_id")) if k in specials})
    report = {**plan, "tokenizer_files_sha256": tokenizer_file_hashes(local), "libraries": library_versions(),
              "tokenizer_class": type(tok).__name__,
              **validate_alignment(tok, special_token_ids=specials, reference=reference)}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ok"] and not report["ordinary_tokens_outside_byte_table"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
