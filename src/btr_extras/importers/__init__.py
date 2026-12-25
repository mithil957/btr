"""External transcript backfill importers (Antigravity CLI/App, GitHub Copilot CLI)."""
from __future__ import annotations

from .agy import default_agy_sources, import_agy
from .base import ImportSummary
from .copilot import default_copilot_sources, import_copilot

__all__ = [
    "ImportSummary",
    "default_agy_sources",
    "default_copilot_sources",
    "import_agy",
    "import_copilot",
]
