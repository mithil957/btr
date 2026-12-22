"""Unified SQLite + FTS5 event log and strictly read-only `mem` CLI."""
from __future__ import annotations

from .cli import build_parser, main
from .reader import DEFAULT_QUERY_TIMEOUT_S, MemoryQueryTimeoutError, MemoryReader
from .store import (
    SCHEMA_VERSION,
    ImportCheckpoint,
    MemoryStore,
    normalize_utc_iso,
    utc_iso_from_timestamp,
    utc_now_iso,
)

__all__ = [
    "DEFAULT_QUERY_TIMEOUT_S",
    "SCHEMA_VERSION",
    "ImportCheckpoint",
    "MemoryQueryTimeoutError",
    "MemoryReader",
    "MemoryStore",
    "build_parser",
    "main",
    "normalize_utc_iso",
    "utc_iso_from_timestamp",
    "utc_now_iso",
]
