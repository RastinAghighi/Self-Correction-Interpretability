"""Write the synthetic annotation-tool demonstration (default: artifacts/demo/annotation_tool, git-ignored).

All content is synthetic and hand-written. See docs/HUMAN_ANNOTATION_GUIDE.md section 3.
"""

import sys

from selfcorr.annotation.human.demo import main

if __name__ == "__main__":
    sys.exit(main())
