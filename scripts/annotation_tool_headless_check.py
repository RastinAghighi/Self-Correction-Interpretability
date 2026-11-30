"""Scripted headless-browser check of the offline annotation and adjudication pages (local Chrome/Edge only).

This automates interactions in a real browser engine; it is not human usability testing.
See docs/HUMAN_ANNOTATION_GUIDE.md section 3.
"""

import sys

from selfcorr.annotation.human.headless_check import main

if __name__ == "__main__":
    sys.exit(main())
