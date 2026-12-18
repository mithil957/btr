"""Allow running `python -m btr.memory` (used by `~/.btr/bin/mem`)."""
from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
