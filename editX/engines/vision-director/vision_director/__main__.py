"""Allow `python3 -m vision_director ...` execution."""

import sys
from .cli import main

if __name__ == "__main__":
    sys.exit(main())
