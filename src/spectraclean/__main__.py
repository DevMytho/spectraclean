"""Allow ``python -m spectraclean`` to run the CLI."""

from __future__ import annotations

from spectraclean.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
