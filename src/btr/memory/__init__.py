"""Unified SQLite + FTS5 event log and strictly read-only `mem` CLI."""
from __future__ import annotations

from .cli import build_parser, main
from .reader import MemoryReader
from .store import (
    SCHEMA_VERSION,
    ImportCheckpoint,
    MemoryStore,
    normalize_utc_iso,
    utc_iso_from_timestamp,
    utc_now_iso,
)

__all__ = [
    "SCHEMA_VERSION",
    "ImportCheckpoint",
    "MemoryReader",
    "MemoryStore",
    "build_parser",
    "main",
    "normalize_utc_iso",
    "utc_iso_from_timestamp",
    "utc_now_iso",
]
