"""Allow running via `python -m sfx_engine`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
