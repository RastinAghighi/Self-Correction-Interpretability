"""Human annotation operator commands (Stage 5C): render | import | adjudicate.

See docs/HUMAN_ANNOTATION_GUIDE.md. Example:
    python scripts/annotation_tool.py render --plan plan.json --traces traces.jsonl --problems problems.jsonl \
        --participant P01 --out P01.html
"""

import sys

from selfcorr.annotation.human.operator import main

if __name__ == "__main__":
    sys.exit(main())
