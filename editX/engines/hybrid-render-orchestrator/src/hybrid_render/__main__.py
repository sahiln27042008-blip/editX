"""Allow invoking the orchestrator via `python -m hybrid_render`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
