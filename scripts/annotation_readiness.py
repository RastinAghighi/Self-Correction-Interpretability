"""Print the machine-readable annotation readiness report (Stage 5C, D-130).

Usage: python scripts/annotation_readiness.py [--passed N --failed M]   (offline suite result as evidence)
Exit code 0 only when production annotation is allowed (it is not, until every gate passes).
"""

from __future__ import annotations

import argparse
import json
import sys

from selfcorr.annotation.readiness import readiness_report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--passed", type=int)
    ap.add_argument("--failed", type=int)
    args = ap.parse_args()
    suite = None if args.passed is None else {"passed": args.passed, "failed": args.failed or 0}
    rep = readiness_report(offline_suite=suite)
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if rep["production_annotation_allowed"] else 3


if __name__ == "__main__":
    sys.exit(main())
