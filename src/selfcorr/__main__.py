"""``python -m selfcorr`` runs the CLI.

The ``__name__`` guard is required: answer validation starts a ``spawn`` worker process, which re-imports the main
module; without the guard the child would re-run the CLI command.
"""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
