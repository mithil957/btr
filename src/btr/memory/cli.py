"""Read-only `mem` CLI entry point (`mem describe | search | query`)."""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from ..config import memory_db_path
from .format import dumps_json, format_describe, format_search, format_table
from .reader import DEFAULT_QUERY_TIMEOUT_S, MemoryReader


def _positive_float(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {raw!r}") from exc
    if val <= 0 or val != val or val == float("inf"):
        raise argparse.ArgumentTypeError(f"must be a finite number > 0, got {raw!r}")
    return val


def _non_negative_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid int value: {raw!r}") from exc
    if val < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {val}")
    return val


def _positive_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid int value: {raw!r}") from exc
    if val < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {val}")
    return val


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mem",
        description="Read-only query interface over btr's unified SQLite + FTS5 memory DB.",
    )
    p.add_argument("--db", default=None, help="Path to memory.db (default: $BTR_MEMORY_DB or ~/.btr/memory.db)")
    p.add_argument("--home", default=None, help="Override $BTR_HOME (ignored when --db is set)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_desc = sub.add_parser("describe", help="Show tables, event counts by source/type, and payload_json keys")
    p_desc.add_argument("--source", default=None, help="Filter counts to one source (e.g. btr, agy-cli, agy-app)")
    p_desc.add_argument("--json", action="store_true", help="Emit JSON output")
    p_desc.add_argument("--db", default=argparse.SUPPRESS, help="Path to memory.db")
    p_desc.add_argument("--home", default=argparse.SUPPRESS, help="Override $BTR_HOME")

    p_search = sub.add_parser("search", help="Run FTS5 full-text search across events")
    p_search.add_argument("query", help="FTS5 search query")
    p_search.add_argument("--source", default=None, help="Filter by source")
    p_search.add_argument("--session", default=None, help="Filter by session_id")
    p_search.add_argument("--type", dest="event_type", default=None, help="Filter by event_type")
    p_search.add_argument("--limit", type=_positive_int, default=20, help="Maximum hits to return (>= 1, default: 20)")
    p_search.add_argument("--json", action="store_true", help="Emit JSON output")
    p_search.add_argument("--db", default=argparse.SUPPRESS, help="Path to memory.db")
    p_search.add_argument("--home", default=argparse.SUPPRESS, help="Override $BTR_HOME")

    p_query = sub.add_parser("query", help="Execute a read-only SQL query against memory.db")
    p_query.add_argument("sql", help="SQL SELECT statement (pass '-' to read from stdin)")
    p_query.add_argument(
        "--limit",
        type=_non_negative_int,
        default=200,
        help="Max rows to return (0 = unlimited, default: 200)",
    )
    p_query.add_argument("--format", choices=("table", "json"), default="json", help="Output format (default: json)")
    p_query.add_argument(
        "--timeout",
        type=_positive_float,
        default=DEFAULT_QUERY_TIMEOUT_S,
        help=f"Query wall-clock timeout in seconds (default: {DEFAULT_QUERY_TIMEOUT_S:g})",
    )
    p_query.add_argument("--db", default=argparse.SUPPRESS, help="Path to memory.db")
    p_query.add_argument("--home", default=argparse.SUPPRESS, help="Override $BTR_HOME")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    db_target: str | Path | None = args.db
    if db_target is None and args.home is not None:
        db_target = memory_db_path(Path(args.home))
    try:
        with MemoryReader(db_target) as reader:
            match args.cmd:
                case "describe":
                    info = reader.describe(source=args.source)
                    print(dumps_json(info) if args.json else format_describe(info))
                case "search":
                    res = reader.search(
                        args.query,
                        source=args.source,
                        session_id=args.session,
                        event_type=args.event_type,
                        limit=args.limit,
                    )
                    print(dumps_json(res) if args.json else format_search(res))
                case "query":
                    sql = sys.stdin.read() if args.sql == "-" else args.sql
                    res = reader.query(sql, limit=args.limit, timeout_s=args.timeout)
                    if args.format == "table":
                        print(format_table(res))
                    else:
                        print(dumps_json(res))
        return 0
    except FileNotFoundError as exc:
        print(f"mem: {exc}", file=sys.stderr)
        return 1
    except (sqlite3.Error, ValueError) as exc:
        print(f"mem: SQLite error: {exc}", file=sys.stderr)
        return 1
