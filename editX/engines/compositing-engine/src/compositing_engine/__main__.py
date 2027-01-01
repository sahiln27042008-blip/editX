"""Entry point for `python3 -m compositing_engine ...`."""

from __future__ import annotations

import sys

from compositing_engine.cli import main

if __name__ == "__main__":
    sys.exit(main())
