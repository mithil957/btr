"""Strictly read-only SQLite interface guarded by `conn.set_authorizer()` for `mem`."""
from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from ..config import memory_db_path

DEFAULT_QUERY_TIMEOUT_S = 10.0
_PROGRESS_HANDLER_STEP = 2_000
MAX_VALUE_BYTES = 16 * 1024 * 1024  # 16 MiB cap blocking zeroblob / exponential string-doubling OOM
_DENIED_SQL_FUNCTIONS: frozenset[str] = frozenset({"zeroblob", "randomblob"})


class MemoryQueryTimeoutError(sqlite3.OperationalError):
    """Raised when a read-only SQLite query exceeds its wall-clock timeout."""


_READ_ONLY_ACTIONS: frozenset[int] = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }
)


def _ro_uri(path: Path) -> str:
    return f"{path.resolve().as_uri()}?mode=ro"


def _safe_fts_query(raw: str) -> str:
    """Quote tokens safely for FTS5 when a raw MATCH query has syntax errors (e.g. hyphens or slashes)."""
    tokens = [t.strip() for t in re.split(r"\s+", raw.strip()) if t.strip()]
    if not tokens:
        return ""
    return " ".join('"' + t.replace('"', '""') + '"' for t in tokens)


class MemoryReader:
    """Strictly read-only SQLite interface for `mem describe | search | query`."""

    def __init__(self, db_path: Path | str | None = None, *, default_timeout_s: float = DEFAULT_QUERY_TIMEOUT_S) -> None:
        self.db_path = Path(db_path).expanduser().resolve() if db_path else memory_db_path()
        if default_timeout_s <= 0:
            raise ValueError(f"default_timeout_s must be > 0, got {default_timeout_s}")
        self.default_timeout_s = float(default_timeout_s)
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Memory database not found at {self.db_path}. "
                "Start a `btr` session or run `btr import agy` / `btr import copilot` to populate it."
            )
        self.conn = sqlite3.connect(_ro_uri(self.db_path), uri=True, timeout=5.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA query_only = ON")
        self.conn.execute("PRAGMA busy_timeout = 5000")
        setlimit = getattr(self.conn, "setlimit", None)
        length_limit = getattr(sqlite3, "SQLITE_LIMIT_LENGTH", None)
        if callable(setlimit) and isinstance(length_limit, int):
            setlimit(length_limit, MAX_VALUE_BYTES)
        self._in_select_statement = False
        self.conn.set_authorizer(self._authorize)

    def _authorize(
        self,
        action: int,
        arg1: str | None,
        arg2: str | None,
        _dbname: str | None,
        _source: str | None,
    ) -> int:
        if action == sqlite3.SQLITE_SELECT:
            self._in_select_statement = True
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION:
            if (arg2 or "").lower() in _DENIED_SQL_FUNCTIONS:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        if action in _READ_ONLY_ACTIONS:
            return sqlite3.SQLITE_OK
        # FTS5 internally checks `PRAGMA data_version` while executing an already-authorized SELECT.
        # Standalone user `PRAGMA ...` statements are denied because `_in_select_statement` is False.
        if action == sqlite3.SQLITE_PRAGMA and self._in_select_statement and arg1 == "data_version" and arg2 is None:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    def _run_with_timeout(
        self,
        sql: str,
        params: list[Any] | tuple[Any, ...] = (),
        *,
        timeout_s: float | None = None,
        limit: int | None = None,
    ) -> tuple[list[str], list[sqlite3.Row], bool]:
        effective = self.default_timeout_s if timeout_s is None else float(timeout_s)
        if effective <= 0:
            raise ValueError(f"timeout_s must be > 0, got {effective}")
        deadline = time.monotonic() + effective
        timed_out = False

        def _progress() -> int:
            nonlocal timed_out
            if time.monotonic() >= deadline:
                timed_out = True
                return 1
            return 0

        self._in_select_statement = False
        self.conn.set_progress_handler(_progress, _PROGRESS_HANDLER_STEP)
        try:
            cur = self.conn.execute(sql, params)
            columns = [d[0] for d in (cur.description or [])]
            if limit is not None and limit > 0:
                fetched = cur.fetchmany(limit + 1)
                truncated = len(fetched) > limit
                rows = fetched[:limit]
            else:
                rows = cur.fetchall()
                truncated = False
            return columns, rows, truncated
        except sqlite3.OperationalError as exc:
            if timed_out or "interrupted" in str(exc).lower():
                raise MemoryQueryTimeoutError(f"query timed out after {effective:g}s") from None
            raise
        finally:
            self.conn.set_progress_handler(None, 0)

    def _execute(
        self,
        sql: str,
        params: list[Any] | tuple[Any, ...] = (),
        *,
        timeout_s: float | None = None,
    ) -> list[sqlite3.Row]:
        _, rows, _ = self._run_with_timeout(sql, params, timeout_s=timeout_s)
        return rows

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> MemoryReader:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def describe(self, *, source: str | None = None) -> dict[str, Any]:
        tables = [
            {"name": r["name"], "type": r["type"], "sql": r["sql"]}
            for r in self._execute(
                "SELECT name, type, sql FROM sqlite_master "
                "WHERE type IN ('table', 'view') "
                "AND name NOT LIKE 'sqlite_%' "
                "AND name NOT LIKE 'events_fts_%' "
                "ORDER BY name"
            )
        ]
        params: list[Any] = []
        where = ""
        if source:
            where = " WHERE source = ?"
            params.append(source)

        sess_count = self._execute(f"SELECT COUNT(*) FROM sessions{where}", params)[0][0]
        ev_stats = self._execute(
            f"SELECT COUNT(*) AS n, MIN(NULLIF(ts, '')) AS min_ts, MAX(NULLIF(ts, '')) AS max_ts "
            f"FROM events{where}",
            params,
        )[0]

        groups_raw = self._execute(
            f"""
            SELECT source, event_type, COUNT(*) AS event_count, COUNT(DISTINCT session_id) AS session_count
            FROM events{where}
            GROUP BY source, event_type
            ORDER BY source, event_count DESC
            """,
            params,
        )

        groups: list[dict[str, Any]] = []
        for g in groups_raw:
            sample_rows = self._execute(
                "SELECT payload_json FROM events WHERE source = ? AND event_type = ? "
                "ORDER BY id DESC LIMIT 25",
                (g["source"], g["event_type"]),
            )
            keys: set[str] = set()
            for sr in sample_rows:
                try:
                    obj = json.loads(sr["payload_json"] or "{}")
                    if isinstance(obj, dict):
                        keys.update(str(k) for k in obj)
                except ValueError:
                    pass
            groups.append({
                "source": g["source"],
                "event_type": g["event_type"],
                "event_count": g["event_count"],
                "session_count": g["session_count"],
                "payload_keys": sorted(keys),
            })

        return {
            "db_path": str(self.db_path),
            "sessions_count": sess_count,
            "events_count": ev_stats["n"],
            "earliest_ts": ev_stats["min_ts"],
            "latest_ts": ev_stats["max_ts"],
            "tables": tables,
            "event_types": groups,
            "examples": [
                'mem search "migration error" --limit 10',
                'mem query "SELECT session_id, source, title, updated_at FROM sessions ORDER BY updated_at DESC LIMIT 10"',
                'mem query "SELECT seq, event_type, role, content FROM events WHERE session_id = \'<ID>\' AND seq BETWEEN 0 AND 40 ORDER BY seq"',
                'mem query "SELECT session_id, seq, json_extract(payload_json, \'$.command\') AS cmd FROM events WHERE event_type = \'tool_call\' LIMIT 20"',
            ],
        }

    def search(
        self,
        query: str,
        *,
        source: str | None = None,
        session_id: str | None = None,
        event_type: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        if limit < 1:
            raise ValueError(f"search limit must be >= 1, got {limit}")

        def _run(q: str) -> list[sqlite3.Row]:
            clauses = ["events_fts MATCH ?"]
            params: list[Any] = [q]
            if source:
                clauses.append("e.source = ?")
                params.append(source)
            if session_id:
                clauses.append("e.session_id = ?")
                params.append(session_id)
            if event_type:
                clauses.append("e.event_type = ?")
                params.append(event_type)
            params.append(int(limit))
            sql = f"""
                SELECT
                    e.session_id,
                    e.source,
                    e.seq,
                    e.ts,
                    e.event_type,
                    e.role,
                    COALESCE(s.title, '') AS title,
                    COALESCE(s.cwd, '') AS cwd,
                    bm25(events_fts) AS rank,
                    snippet(events_fts, 0, '[', ']', '...', 24) AS snippet
                FROM events_fts
                JOIN events e ON e.id = events_fts.rowid
                LEFT JOIN sessions s ON s.source = e.source AND s.session_id = e.session_id
                WHERE {' AND '.join(clauses)}
                ORDER BY rank
                LIMIT ?
            """
            return self._execute(sql, params)

        used_query = query.replace("\x00", "").strip()
        if not used_query:
            return {"query": query, "used_query": "", "hits": []}
        try:
            rows = _run(used_query)
        except sqlite3.OperationalError:
            fallback = _safe_fts_query(used_query)
            if not fallback:
                raise
            used_query = fallback
            rows = _run(used_query)

        hits = [
            {
                "session_id": r["session_id"],
                "source": r["source"],
                "seq": r["seq"],
                "ts": r["ts"],
                "event_type": r["event_type"],
                "role": r["role"],
                "title": r["title"],
                "cwd": r["cwd"],
                "rank": round(float(r["rank"]), 4),
                "snippet": r["snippet"],
            }
            for r in rows
        ]
        return {"query": query, "used_query": used_query, "hits": hits}

    def query(self, sql: str, *, limit: int = 200, timeout_s: float | None = None) -> dict[str, Any]:
        if limit < 0:
            raise ValueError(f"query limit must be >= 0, got {limit}")
        columns, rows, truncated = self._run_with_timeout(sql, timeout_s=timeout_s, limit=limit)
        return {
            "columns": columns,
            "rows": [list(r) for r in rows],
            "row_count": len(rows),
            "truncated": truncated,
        }

    def session_events(
        self,
        session_id: str,
        *,
        source: str | None = None,
        tail: int | None = None,
        user_only: bool = False,
        limit: int = 200,
        max_chars: int = 0,
    ) -> dict[str, Any]:
        """Read a session's chronological event stream read-only (exact ID or unambiguous prefix)."""
        if limit < 0:
            raise ValueError(f"limit must be >= 0, got {limit}")
        if tail is not None and tail < 1:
            raise ValueError(f"tail must be >= 1, got {tail}")
        if max_chars < 0:
            raise ValueError(f"max_chars must be >= 0, got {max_chars}")

        query_id = session_id.strip()
        if not query_id:
            raise ValueError("session_id cannot be empty")

        params: list[Any] = [query_id]
        src_clause = ""
        if source:
            src_clause = " AND source = ?"
            params.append(source)

        sess_rows = self._execute(
            "SELECT source, session_id, cwd, title, model, parent_id, started_at, updated_at "
            f"FROM sessions WHERE session_id = ?{src_clause} ORDER BY updated_at DESC",
            params,
        )
        if not sess_rows:
            escaped_prefix = query_id.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            like_params: list[Any] = [f"{escaped_prefix}%"]
            if source:
                like_params.append(source)
            sess_rows = self._execute(
                "SELECT source, session_id, cwd, title, model, parent_id, started_at, updated_at "
                f"FROM sessions WHERE session_id LIKE ? ESCAPE '\\'{src_clause} ORDER BY updated_at DESC LIMIT 10",
                like_params,
            )
        if not sess_rows:
            src_note = f" in source {source!r}" if source else ""
            raise ValueError(f"session {session_id!r} not found{src_note}")
        if len(sess_rows) > 1:
            choices = ", ".join(f"{r['session_id']}[{r['source']}]" for r in sess_rows[:5])
            raise ValueError(f"ambiguous session {session_id!r} (pass --source or full ID): {choices}")

        sess = dict(sess_rows[0])
        ev_clauses = ["source = ?", "session_id = ?"]
        ev_params: list[Any] = [sess["source"], sess["session_id"]]
        if user_only:
            ev_clauses.append("event_type = 'user'")
        where_sql = " AND ".join(ev_clauses)

        truncated = False
        if tail is not None:
            effective_lim = min(tail, limit) if limit > 0 else tail
            raw_rows = self._execute(
                f"SELECT seq, ts, event_type, role, content FROM events WHERE {where_sql} ORDER BY seq DESC LIMIT ?",
                [*ev_params, effective_lim + 1],
            )
            truncated = len(raw_rows) > effective_lim
            rows = list(reversed(raw_rows[:effective_lim]))
        elif limit > 0:
            raw_rows = self._execute(
                f"SELECT seq, ts, event_type, role, content FROM events WHERE {where_sql} ORDER BY seq ASC LIMIT ?",
                [*ev_params, limit + 1],
            )
            truncated = len(raw_rows) > limit
            rows = raw_rows[:limit]
        else:
            rows = self._execute(
                f"SELECT seq, ts, event_type, role, content FROM events WHERE {where_sql} ORDER BY seq ASC",
                ev_params,
            )

        events: list[dict[str, Any]] = []
        for r in rows:
            content = str(r["content"] or "")
            if max_chars > 0 and len(content) > max_chars:
                omitted = len(content) - max_chars
                content = content[:max_chars] + f"…[{omitted} chars truncated]"
            events.append(
                {
                    "seq": int(r["seq"]),
                    "ts": str(r["ts"] or ""),
                    "event_type": str(r["event_type"] or ""),
                    "role": str(r["role"] or ""),
                    "content": content,
                }
            )

        return {
            "session": sess,
            "events": events,
            "event_count": len(events),
            "truncated": truncated,
        }

    def list_sessions(self, *, source: str | None = "btr", limit: int = 20) -> list[dict[str, Any]]:
        lim = max(1, int(limit))
        if source is None:
            rows = self._execute(
                "SELECT source, session_id, cwd, title, model, parent_id, started_at, updated_at "
                "FROM sessions ORDER BY updated_at DESC LIMIT ?",
                (lim,),
            )
        else:
            rows = self._execute(
                "SELECT source, session_id, cwd, title, model, parent_id, started_at, updated_at "
                "FROM sessions WHERE source = ? ORDER BY updated_at DESC LIMIT ?",
                (source, lim),
            )
        return [dict(r) for r in rows]

    def find_latest_session_for_cwd(self, cwd: str, *, source: str = "btr") -> str | None:
        rows = self._execute(
            "SELECT session_id FROM sessions WHERE source = ? AND cwd = ? ORDER BY updated_at DESC LIMIT 1",
            (source, cwd),
        )
        return str(rows[0]["session_id"]) if rows else None

    def list_related_sessions(
        self,
        session_id: str,
        *,
        parent_id: str = "",
        source: str = "btr",
        limit: int = 20,
    ) -> dict[str, list[dict[str, Any]]]:
        """Return child forks and sibling branches linked via `parent_id` read-only."""
        lim = max(1, int(limit))
        child_rows = self._execute(
            "SELECT session_id, title, updated_at FROM sessions "
            "WHERE source = ? AND parent_id = ? ORDER BY updated_at DESC LIMIT ?",
            (source, session_id, lim),
        )
        sibling_rows: list[sqlite3.Row] = []
        if parent_id:
            sibling_rows = self._execute(
                "SELECT session_id, title, updated_at FROM sessions "
                "WHERE source = ? AND parent_id = ? AND session_id != ? ORDER BY updated_at DESC LIMIT ?",
                (source, parent_id, session_id, lim),
            )
        return {
            "children": [dict(r) for r in child_rows],
            "siblings": [dict(r) for r in sibling_rows],
        }

    def stats(self) -> tuple[int, int]:
        s_count = int(self._execute("SELECT COUNT(*) FROM sessions")[0][0])
        e_count = int(self._execute("SELECT COUNT(*) FROM events")[0][0])
        return s_count, e_count
