"""Unified SQLite + FTS5 event log, dreamed memory layer, and strictly read-only `mem` CLI."""
from __future__ import annotations

from .cli import build_parser, main
from .lineage import build_session_tree, format_session_tree
from .reader import DEFAULT_QUERY_TIMEOUT_S, MemoryQueryTimeoutError, MemoryReader
from .store import (
    DREAM_MEMORY_SOURCE,
    DREAM_STATUSES,
    SCHEMA_VERSION,
    ImportCheckpoint,
    MemoryStore,
    normalize_dream_scope,
    normalize_utc_iso,
    scope_matches_workdir,
    utc_iso_from_timestamp,
    utc_now_iso,
    validate_dream_id,
    validate_dream_status,
)

__all__ = [
    "DEFAULT_QUERY_TIMEOUT_S",
    "DREAM_MEMORY_SOURCE",
    "DREAM_STATUSES",
    "SCHEMA_VERSION",
    "ImportCheckpoint",
    "MemoryQueryTimeoutError",
    "MemoryReader",
    "MemoryStore",
    "build_parser",
    "build_session_tree",
    "format_session_tree",
    "main",
    "normalize_dream_scope",
    "normalize_utc_iso",
    "scope_matches_workdir",
    "utc_iso_from_timestamp",
    "utc_now_iso",
    "validate_dream_id",
    "validate_dream_status",
]
