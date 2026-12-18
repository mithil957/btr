"""Strictly read-only SQLite interface guarded by `conn.set_authorizer()` for `mem`."""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from ..config import memory_db_path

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

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path).expanduser().resolve() if db_path else memory_db_path()
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Memory database not found at {self.db_path}. "
                "Start a `btr` session or run `btr import agy` / `btr import copilot` to populate it."
            )
        self.conn = sqlite3.connect(_ro_uri(self.db_path), uri=True, timeout=5.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA query_only = ON")
        self.conn.execute("PRAGMA busy_timeout = 5000")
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
        if action in _READ_ONLY_ACTIONS:
            return sqlite3.SQLITE_OK
        # FTS5 internally checks `PRAGMA data_version` while executing an already-authorized SELECT.
        # Standalone user `PRAGMA ...` statements are denied because `_in_select_statement` is False.
        if action == sqlite3.SQLITE_PRAGMA and self._in_select_statement and arg1 == "data_version" and arg2 is None:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    def _execute(self, sql: str, params: list[Any] | tuple[Any, ...] = ()) -> sqlite3.Cursor:
        self._in_select_statement = False
        return self.conn.execute(sql, params)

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
            ).fetchall()
        ]
        params: list[Any] = []
        where = ""
        if source:
            where = " WHERE source = ?"
            params.append(source)

        sess_count = self._execute(f"SELECT COUNT(*) FROM sessions{where}", params).fetchone()[0]
        ev_stats = self._execute(
            f"SELECT COUNT(*) AS n, MIN(NULLIF(ts, '')) AS min_ts, MAX(NULLIF(ts, '')) AS max_ts "
            f"FROM events{where}",
            params,
        ).fetchone()

        groups_raw = self._execute(
            f"""
            SELECT source, event_type, COUNT(*) AS event_count, COUNT(DISTINCT session_id) AS session_count
            FROM events{where}
            GROUP BY source, event_type
            ORDER BY source, event_count DESC
            """,
            params,
        ).fetchall()

        groups: list[dict[str, Any]] = []
        for g in groups_raw:
            sample_rows = self._execute(
                "SELECT payload_json FROM events WHERE source = ? AND event_type = ? "
                "ORDER BY id DESC LIMIT 25",
                (g["source"], g["event_type"]),
            ).fetchall()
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
            return self._execute(sql, params).fetchall()

        used_query = query.strip()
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

    def query(self, sql: str, *, limit: int = 200) -> dict[str, Any]:
        if limit < 0:
            raise ValueError(f"query limit must be >= 0, got {limit}")
        cur = self._execute(sql)
        columns = [d[0] for d in (cur.description or [])]
        if limit > 0:
            fetched = cur.fetchmany(limit + 1)
            truncated = len(fetched) > limit
            rows = fetched[:limit]
        else:
            rows = cur.fetchall()
            truncated = False
        return {
            "columns": columns,
            "rows": [list(r) for r in rows],
            "row_count": len(rows),
            "truncated": truncated,
        }
