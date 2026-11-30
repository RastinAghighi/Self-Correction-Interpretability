"""``python -m selfcorr.run --dataset deepmath --mode test`` is shorthand for ``selfcorr run ...``."""

from __future__ import annotations

import sys
from typing import Optional, Sequence

from .cli import main as cli_main


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    return cli_main(["run", *args])


if __name__ == "__main__":
    sys.exit(main())
