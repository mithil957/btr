"""Read-only `mem` CLI entry point powered by `cyclopts` (`mem describe | search | dream | session | tree | query`)."""
from __future__ import annotations

import math
import os
import sqlite3
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, Literal

import cyclopts
from cyclopts import Parameter, validators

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


def _resolve_db(db: str | None, home: str | None) -> str | Path | None:
    return db if db is not None else (memory_db_path(Path(home)) if home is not None else None)


def _emit(data: Any, fmt_fn: Callable[[Any], str], *, as_json: bool, pretty: bool) -> int:
    print(dumps_json(data, pretty=pretty) if (as_json or pretty) else fmt_fn(data))
    return 0


def _build_app() -> cyclopts.App:
    app = cyclopts.App(name="mem", help="Read-only query interface over btr's unified SQLite + FTS5 memory DB.", help_format="plaintext")

    @app.command
    def describe(
        *,
        source: str | None = None,
        as_json: Annotated[bool, Parameter(name="--json", negative="")] = False,
        pretty: Annotated[bool, Parameter(negative="")] = False,
        db: str | None = None,
        home: str | None = None,
    ) -> int:
        with MemoryReader(_resolve_db(db, home)) as reader:
            return _emit(reader.describe(source=source), format_describe, as_json=as_json, pretty=pretty)

    @app.command
    def search(
        query: str,
        *,
        layer: Annotated[Literal["all", "raw", "dream"], Parameter(name="--in")] = "all",
        source: str | None = None,
        session: str | None = None,
        event_type: Annotated[str | None, Parameter(name="--type")] = None,
        scope: str | None = None,
        status: Literal["active", "superseded", "archived", "all"] = "active",
        limit: Annotated[int, Parameter(validator=validators.Number(gte=1))] = 20,
        as_json: Annotated[bool, Parameter(name="--json", negative="")] = False,
        pretty: Annotated[bool, Parameter(negative="")] = False,
        db: str | None = None,
        home: str | None = None,
    ) -> int:
        scope_val = str(Path.cwd().resolve()) if scope == "." else scope
        with MemoryReader(_resolve_db(db, home)) as reader:
            res = reader.search(query, source=source, session_id=session, event_type=event_type, layer=layer, scope=scope_val, status=status, limit=limit)
            return _emit(res, format_search, as_json=as_json, pretty=pretty)

    @app.command
    def dream(
        dream_id: str | None = None,
        *,
        scope: str | None = None,
        cwd: Annotated[bool, Parameter(negative="")] = False,
        kind: str | None = None,
        status: Literal["active", "superseded", "archived", "all"] = "active",
        include_runs: Annotated[bool, Parameter(name="--include-runs", negative="")] = False,
        limit: Annotated[int, Parameter(validator=validators.Number(gte=0))] = 50,
        as_json: Annotated[bool, Parameter(name="--json", negative="")] = False,
        pretty: Annotated[bool, Parameter(negative="")] = False,
        db: str | None = None,
        home: str | None = None,
    ) -> int:
        with MemoryReader(_resolve_db(db, home)) as reader:
            if dream_id:
                return _emit(reader.dream_get(dream_id), format_dream_detail, as_json=as_json, pretty=pretty)
            scope_val = str(Path.cwd().resolve()) if (cwd or scope == ".") else scope
            res = reader.dream_list(scope=scope_val, kind=kind, status=status, include_runs=include_runs, include_global=cwd, limit=limit)
            return _emit(res, format_dream_list, as_json=as_json, pretty=pretty)

    @app.command
    def query(
        sql: str,
        *,
        limit: Annotated[int, Parameter(validator=validators.Number(gte=0))] = 200,
        fmt: Annotated[Literal["json", "jsonl", "tsv", "table", "pretty"], Parameter(name="--format")] = "json",
        timeout: Annotated[float, Parameter(validator=validators.Number(gt=0))] = DEFAULT_QUERY_TIMEOUT_S,
        db: str | None = None,
        home: str | None = None,
    ) -> int:
        if not math.isfinite(timeout):
            raise SystemExit(2)
        with MemoryReader(_resolve_db(db, home)) as reader:
            res = reader.query(sys.stdin.read() if sql == "-" else sql, limit=limit, timeout_s=timeout)
        match fmt:
            case "table":
                print(format_table(res))
            case "jsonl":
                if out := format_jsonl(res):
                    print(out)
            case "tsv":
                if out := format_tsv(res):
                    print(out)
            case "pretty":
                print(dumps_json(res, pretty=True))
            case _:
                print(dumps_json(res, pretty=False))
        return 0

    @app.command
    def session(
        session_id: str,
        *,
        source: str | None = None,
        tail: int | None = None,
        user_only: Annotated[bool, Parameter(name="--user-only", negative="")] = False,
        limit: int = 200,
        max_chars: Annotated[int, Parameter(name="--max-chars")] = 0,
        as_json: Annotated[bool, Parameter(name="--json", negative="")] = False,
        pretty: Annotated[bool, Parameter(negative="")] = False,
        db: str | None = None,
        home: str | None = None,
    ) -> int:
        with MemoryReader(_resolve_db(db, home)) as reader:
            res = reader.session_events(session_id, source=source, tail=tail, user_only=user_only, limit=limit, max_chars=max_chars)
            return _emit(res, format_session, as_json=as_json, pretty=pretty)

    @app.command
    def tree(
        session_id: str | None = None,
        *,
        show_all: Annotated[bool, Parameter(name="--all", negative="")] = False,
        source: str = "btr",
        limit: Annotated[int, Parameter(validator=validators.Number(gte=1))] = 200,
        as_json: Annotated[bool, Parameter(name="--json", negative="")] = False,
        pretty: Annotated[bool, Parameter(negative="")] = False,
        db: str | None = None,
        home: str | None = None,
    ) -> int:
        with MemoryReader(_resolve_db(db, home)) as reader:
            raw_focus = None if show_all else (session_id or (os.environ.get("BTR_SESSION_ID") or "").strip() or None)
            focus_id: str | None = None
            if raw_focus:
                if session_id:
                    focus_id = reader.resolve_session_id(raw_focus, source=source)
                else:
                    try:
                        focus_id = reader.resolve_session_id(raw_focus, source=source)
                    except ValueError:
                        focus_id = None
            tr = reader.session_tree(focus_id, source=source, limit=limit)
        if as_json or pretty:
            print(dumps_json(tr, pretty=pretty))
        else:
            print(format_session_tree(tr, current_session_id=focus_id or (os.environ.get("BTR_SESSION_ID") or "").strip() or None, sanitize=True))
        return 0

    return app


def build_parser() -> cyclopts.App:
    return _build_app()


def _hoist_global_opts(tokens: list[str]) -> list[str]:
    """Allow `--db`/`--home` before the subcommand (`mem --db X search ...`) by moving them after it."""
    pre: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("--db", "--home") and i + 1 < len(tokens):
            pre.extend((tok, tokens[i + 1]))
            i += 2
        elif tok.startswith(("--db=", "--home=")):
            pre.append(tok)
            i += 1
        else:
            break
    if not pre or i >= len(tokens):
        return tokens
    return [tokens[i], *pre, *tokens[i + 1 :]]


def main(argv: list[str] | None = None) -> int:
    tokens = _hoist_global_opts(list(sys.argv[1:] if argv is None else argv))
    app = _build_app()
    try:
        res = app(tokens, exit_on_error=False, result_action="return_value")
        return int(res) if isinstance(res, int) else 0
    except cyclopts.CycloptsError as exc:
        print(f"mem: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    except SystemExit:
        raise
    except FileNotFoundError as exc:
        print(f"mem: {exc}", file=sys.stderr)
        return 1
    except (sqlite3.Error, ValueError) as exc:
        print(f"mem: SQLite error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
