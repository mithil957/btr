"""Read-only `mem` CLI entry point (`mem describe | search | dream | session | tree | query`)."""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path

from ..config import memory_db_path
from .format import (
    dumps_json,
    format_describe,
    format_dream_detail,
    format_dream_list,
    format_jsonl,
    format_search,
    format_session,
    format_table,
    format_tsv,
)
from .lineage import format_session_tree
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
    p_desc.add_argument("--json", action="store_true", help="Emit compact JSON output")
    p_desc.add_argument("--pretty", action="store_true", help="Pretty-print JSON output (implies --json)")
    p_desc.add_argument("--db", default=argparse.SUPPRESS, help="Path to memory.db")
    p_desc.add_argument("--home", default=argparse.SUPPRESS, help="Override $BTR_HOME")

    p_search = sub.add_parser("search", help="Run FTS5 full-text search across dreamed memory and raw events")
    p_search.add_argument("query", help="FTS5 search query")
    p_search.add_argument(
        "--in",
        dest="layer",
        choices=("all", "raw", "dream"),
        default="all",
        help="Search layer: all (default, balanced dreams+raw), raw (events only), or dream (dreams only)",
    )
    p_search.add_argument("--source", default=None, help="Filter raw events by source (auto-narrows --in all to raw)")
    p_search.add_argument("--session", default=None, help="Filter raw events by session_id (auto-narrows --in all to raw)")
    p_search.add_argument("--type", dest="event_type", default=None, help="Filter by event_type (raw) or kind (dream)")
    p_search.add_argument("--scope", default=None, help="Filter dreams by scope (auto-narrows --in all to dream)")
    p_search.add_argument(
        "--status",
        choices=("active", "superseded", "archived", "all"),
        default="active",
        help="Dream status filter (default: active)",
    )
    p_search.add_argument("--limit", type=_positive_int, default=20, help="Maximum hits to return (>= 1, default: 20)")
    p_search.add_argument("--json", action="store_true", help="Emit compact JSON output")
    p_search.add_argument("--pretty", action="store_true", help="Pretty-print JSON output (implies --json)")
    p_search.add_argument("--db", default=argparse.SUPPRESS, help="Path to memory.db")
    p_search.add_argument("--home", default=argparse.SUPPRESS, help="Override $BTR_HOME")

    p_dream = sub.add_parser("dream", help="List dreamed memories or inspect a single dream with links & evidence")
    p_dream.add_argument("dream_id", nargs="?", default=None, help="Optional exact dream ID or unambiguous prefix")
    p_dream.add_argument("--scope", default=None, help="Filter by scope (pass '.' for current working directory)")
    p_dream.add_argument("--cwd", action="store_true", help="Show active dreams for current working directory + global")
    p_dream.add_argument("--kind", default=None, help="Filter by kind (note, lesson, fact, procedure, artifact, run...)")
    p_dream.add_argument(
        "--status",
        choices=("active", "superseded", "archived", "all"),
        default="active",
        help="Filter by status (default: active)",
    )
    p_dream.add_argument("--include-runs", action="store_true", help="Include kind='run' dream watermark rows")
    p_dream.add_argument(
        "--limit",
        type=_non_negative_int,
        default=50,
        help="Max dreams to list (0 = unlimited, default: 50)",
    )
    p_dream.add_argument("--json", action="store_true", help="Emit compact JSON output")
    p_dream.add_argument("--pretty", action="store_true", help="Pretty-print JSON output (implies --json)")
    p_dream.add_argument("--db", default=argparse.SUPPRESS, help="Path to memory.db")
    p_dream.add_argument("--home", default=argparse.SUPPRESS, help="Override $BTR_HOME")

    p_query = sub.add_parser("query", help="Execute a read-only SQL query against memory.db")
    p_query.add_argument("sql", help="SQL SELECT statement (pass '-' to read from stdin)")
    p_query.add_argument(
        "--limit",
        type=_non_negative_int,
        default=200,
        help="Max rows to return (0 = unlimited, default: 200)",
    )
    p_query.add_argument(
        "--format",
        choices=("json", "jsonl", "tsv", "table", "pretty"),
        default="json",
        help="Output format: compact json (default), jsonl, tsv, table, or pretty JSON",
    )
    p_query.add_argument(
        "--timeout",
        type=_positive_float,
        default=DEFAULT_QUERY_TIMEOUT_S,
        help=f"Query wall-clock timeout in seconds (default: {DEFAULT_QUERY_TIMEOUT_S:g})",
    )
    p_query.add_argument("--db", default=argparse.SUPPRESS, help="Path to memory.db")
    p_query.add_argument("--home", default=argparse.SUPPRESS, help="Override $BTR_HOME")

    p_sess = sub.add_parser("session", help="Read a session's event timeline read-only")
    p_sess.add_argument("session_id", help="Exact session_id or unambiguous prefix")
    p_sess.add_argument("--source", default=None, help="Disambiguate by source (e.g. btr, agy-cli, copilot-cli)")
    p_sess.add_argument("--tail", type=_positive_int, default=None, help="Show only the last N matching events")
    p_sess.add_argument("--user-only", action="store_true", help="Show only user prompt events")
    p_sess.add_argument(
        "--limit",
        type=_non_negative_int,
        default=200,
        help="Max events to return (0 = unlimited, default: 200)",
    )
    p_sess.add_argument(
        "--max-chars",
        type=_non_negative_int,
        default=0,
        help="Truncate each event's content to N chars (0 = unlimited)",
    )
    p_sess.add_argument("--json", action="store_true", help="Emit compact JSON output")
    p_sess.add_argument("--pretty", action="store_true", help="Pretty-print JSON output (implies --json)")
    p_sess.add_argument("--db", default=argparse.SUPPRESS, help="Path to memory.db")
    p_sess.add_argument("--home", default=argparse.SUPPRESS, help="Override $BTR_HOME")

    p_tree = sub.add_parser("tree", help="Show fork/merge session lineage DAG read-only")
    p_tree.add_argument(
        "session_id",
        nargs="?",
        default=None,
        help="Optional session ID, prefix, or suffix (default: $BTR_SESSION_ID if set, else recent forest)",
    )
    p_tree.add_argument("--all", action="store_true", help="Show full recent session forest instead of focusing $BTR_SESSION_ID")
    p_tree.add_argument("--source", default="btr", help="Session source filter (default: btr)")
    p_tree.add_argument("--limit", type=_positive_int, default=200, help="Maximum sessions to include (default: 200)")
    p_tree.add_argument("--json", action="store_true", help="Emit compact JSON output")
    p_tree.add_argument("--pretty", action="store_true", help="Pretty-print JSON output (implies --json)")
    p_tree.add_argument("--db", default=argparse.SUPPRESS, help="Path to memory.db")
    p_tree.add_argument("--home", default=argparse.SUPPRESS, help="Override $BTR_HOME")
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
                    if args.json or args.pretty:
                        print(dumps_json(info, pretty=args.pretty))
                    else:
                        print(format_describe(info))
                case "search":
                    scope_val = str(Path.cwd().resolve()) if args.scope == "." else args.scope
                    res = reader.search(
                        args.query,
                        source=args.source,
                        session_id=args.session,
                        event_type=args.event_type,
                        layer=args.layer,
                        scope=scope_val,
                        status=args.status,
                        limit=args.limit,
                    )
                    if args.json or args.pretty:
                        print(dumps_json(res, pretty=args.pretty))
                    else:
                        print(format_search(res))
                case "dream":
                    if args.dream_id:
                        detail = reader.dream_get(args.dream_id)
                        if args.json or args.pretty:
                            print(dumps_json(detail, pretty=args.pretty))
                        else:
                            print(format_dream_detail(detail))
                    else:
                        scope_val: str | None
                        include_global = False
                        if args.cwd:
                            scope_val = str(Path.cwd().resolve())
                            include_global = True
                        elif args.scope == ".":
                            scope_val = str(Path.cwd().resolve())
                        else:
                            scope_val = args.scope
                        res = reader.dream_list(
                            scope=scope_val,
                            kind=args.kind,
                            status=args.status,
                            include_runs=args.include_runs,
                            include_global=include_global,
                            limit=args.limit,
                        )
                        if args.json or args.pretty:
                            print(dumps_json(res, pretty=args.pretty))
                        else:
                            print(format_dream_list(res))
                case "query":
                    sql = sys.stdin.read() if args.sql == "-" else args.sql
                    res = reader.query(sql, limit=args.limit, timeout_s=args.timeout)
                    match args.format:
                        case "table":
                            print(format_table(res))
                        case "jsonl":
                            out = format_jsonl(res)
                            if out:
                                print(out)
                        case "tsv":
                            out = format_tsv(res)
                            if out:
                                print(out)
                        case "pretty":
                            print(dumps_json(res, pretty=True))
                        case _:
                            print(dumps_json(res, pretty=False))
                case "session":
                    res = reader.session_events(
                        args.session_id,
                        source=args.source,
                        tail=args.tail,
                        user_only=args.user_only,
                        limit=args.limit,
                        max_chars=args.max_chars,
                    )
                    if args.json or args.pretty:
                        print(dumps_json(res, pretty=args.pretty))
                    else:
                        print(format_session(res))
                case "tree":
                    raw_focus: str | None = None
                    if not args.all:
                        raw_focus = args.session_id or (os.environ.get("BTR_SESSION_ID") or "").strip() or None
                    focus_id: str | None = None
                    if raw_focus:
                        if args.session_id:
                            focus_id = reader.resolve_session_id(raw_focus, source=args.source)
                        else:
                            try:
                                focus_id = reader.resolve_session_id(raw_focus, source=args.source)
                            except ValueError:
                                focus_id = None
                    tree = reader.session_tree(focus_id, source=args.source, limit=args.limit)
                    if args.json or args.pretty:
                        print(dumps_json(tree, pretty=args.pretty))
                    else:
                        current_sid = focus_id or (os.environ.get("BTR_SESSION_ID") or "").strip() or None
                        print(format_session_tree(tree, current_session_id=current_sid, sanitize=True))
        return 0
    except FileNotFoundError as exc:
        print(f"mem: {exc}", file=sys.stderr)
        return 1
    except (sqlite3.Error, ValueError) as exc:
        print(f"mem: SQLite error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
