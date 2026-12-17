"""Unified SQLite + FTS5 event log and read-only `mem` CLI (describe / search / query)."""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .config import memory_db_path

SCHEMA_VERSION = "1"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id  TEXT PRIMARY KEY,
    source      TEXT NOT NULL,
    cwd         TEXT NOT NULL DEFAULT '',
    title       TEXT NOT NULL DEFAULT '',
    model       TEXT NOT NULL DEFAULT '',
    parent_id   TEXT NOT NULL DEFAULT '',
    started_at  TEXT NOT NULL DEFAULT '',
    updated_at  TEXT NOT NULL DEFAULT '',
    meta_json   TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_sessions_source_updated ON sessions(source, updated_at);
CREATE INDEX IF NOT EXISTS idx_sessions_cwd ON sessions(cwd);

CREATE TABLE IF NOT EXISTS events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   TEXT NOT NULL REFERENCES sessions(session_id),
    seq          INTEGER NOT NULL,
    ts           TEXT NOT NULL DEFAULT '',
    source       TEXT NOT NULL,
    event_type   TEXT NOT NULL,
    role         TEXT NOT NULL DEFAULT '',
    content      TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE(source, session_id, seq)
);

CREATE INDEX IF NOT EXISTS idx_events_session_seq ON events(session_id, seq);
CREATE INDEX IF NOT EXISTS idx_events_source_type ON events(source, event_type);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);

CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
    content,
    event_type,
    source UNINDEXED,
    session_id UNINDEXED,
    seq UNINDEXED,
    ts UNINDEXED,
    content='events',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS events_ai AFTER INSERT ON events BEGIN
    INSERT INTO events_fts(rowid, content, event_type, source, session_id, seq, ts)
    VALUES (new.id, new.content, new.event_type, new.source, new.session_id, new.seq, new.ts);
END;

CREATE TRIGGER IF NOT EXISTS events_ad AFTER DELETE ON events BEGIN
    INSERT INTO events_fts(events_fts, rowid, content, event_type, source, session_id, seq, ts)
    VALUES ('delete', old.id, old.content, old.event_type, old.source, old.session_id, old.seq, old.ts);
END;

CREATE TRIGGER IF NOT EXISTS events_au AFTER UPDATE ON events BEGIN
    INSERT INTO events_fts(events_fts, rowid, content, event_type, source, session_id, seq, ts)
    VALUES ('delete', old.id, old.content, old.event_type, old.source, old.session_id, old.seq, old.ts);
    INSERT INTO events_fts(rowid, content, event_type, source, session_id, seq, ts)
    VALUES (new.id, new.content, new.event_type, new.source, new.session_id, new.seq, new.ts);
END;

CREATE TABLE IF NOT EXISTS import_checkpoints (
    source_path TEXT PRIMARY KEY,
    source      TEXT NOT NULL,
    session_id  TEXT NOT NULL,
    mtime_ns    INTEGER NOT NULL,
    file_size   INTEGER NOT NULL,
    max_seq     INTEGER NOT NULL DEFAULT -1,
    updated_at  TEXT NOT NULL DEFAULT ''
);
"""


def utc_now_iso() -> str:
    """Return current UTC time in ISO-8601 format with Z suffix."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ro_uri(path: Path) -> str:
    return f"{path.resolve().as_uri()}?mode=ro"


def _safe_fts_query(raw: str) -> str:
    """Quote tokens safely for FTS5 when a raw MATCH query has syntax errors (e.g. hyphens or slashes)."""
    tokens = [t.strip() for t in re.split(r"\s+", raw.strip()) if t.strip()]
    if not tokens:
        return ""
    return " ".join('"' + t.replace('"', '""') + '"' for t in tokens)


class MemoryStore:
    """Read-write SQLite store backing ~/.btr/memory.db."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path).expanduser().resolve() if db_path else memory_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.conn.executescript(SCHEMA_SQL)
        self.conn.execute(
            "INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('schema_version', ?)",
            (SCHEMA_VERSION,),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def upsert_session(
        self,
        session_id: str,
        *,
        source: str,
        cwd: str = "",
        title: str = "",
        model: str = "",
        parent_id: str = "",
        started_at: str = "",
        updated_at: str = "",
        meta: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now_iso()
        started = started_at or now
        updated = updated_at or now
        meta_json = json.dumps(meta or {}, ensure_ascii=False)
        self.conn.execute(
            """
            INSERT INTO sessions(session_id, source, cwd, title, model, parent_id, started_at, updated_at, meta_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                cwd        = CASE WHEN excluded.cwd != '' THEN excluded.cwd ELSE sessions.cwd END,
                title      = CASE WHEN excluded.title != '' THEN excluded.title ELSE sessions.title END,
                model      = CASE WHEN excluded.model != '' THEN excluded.model ELSE sessions.model END,
                parent_id  = CASE WHEN excluded.parent_id != '' THEN excluded.parent_id ELSE sessions.parent_id END,
                started_at = CASE WHEN sessions.started_at = '' THEN excluded.started_at ELSE sessions.started_at END,
                updated_at = CASE WHEN excluded.updated_at >= sessions.updated_at THEN excluded.updated_at ELSE sessions.updated_at END,
                meta_json  = CASE WHEN excluded.meta_json != '{}' THEN excluded.meta_json ELSE sessions.meta_json END
            """,
            (session_id, source, cwd, title, model, parent_id, started, updated, meta_json),
        )
        self.conn.commit()

    def next_seq(self, session_id: str, source: str = "btr") -> int:
        row = self.conn.execute(
            "SELECT MAX(seq) AS m FROM events WHERE source = ? AND session_id = ?",
            (source, session_id),
        ).fetchone()
        return 0 if row is None or row["m"] is None else int(row["m"]) + 1

    def append_event(
        self,
        session_id: str,
        seq: int,
        *,
        source: str,
        event_type: str,
        role: str = "",
        content: str = "",
        payload: dict[str, Any] | None = None,
        ts: str = "",
    ) -> int | None:
        ts_val = ts or utc_now_iso()
        payload_json = json.dumps(payload or {}, ensure_ascii=False)
        cur = self.conn.execute(
            """
            INSERT OR IGNORE INTO events(session_id, seq, ts, source, event_type, role, content, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (session_id, seq, ts_val, source, event_type, role, content, payload_json),
        )
        self.conn.execute(
            "UPDATE sessions SET updated_at = ? WHERE session_id = ? AND updated_at < ?",
            (ts_val, session_id, ts_val),
        )
        self.conn.commit()
        return cur.lastrowid if cur.rowcount > 0 else None

    def append_events_batch(self, rows: list[tuple[str, int, str, str, str, str, str, str]]) -> int:
        """Bulk insert `(session_id, seq, ts, source, event_type, role, content, payload_json)` tuples."""
        if not rows:
            return 0
        with self.conn:
            before = int(self.conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])
            self.conn.executemany(
                """
                INSERT OR IGNORE INTO events(session_id, seq, ts, source, event_type, role, content, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            after = int(self.conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])
        return after - before

    def get_checkpoint(self, source_path: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT source_path, source, session_id, mtime_ns, file_size, max_seq, updated_at "
            "FROM import_checkpoints WHERE source_path = ?",
            (source_path,),
        ).fetchone()
        return dict(row) if row is not None else None

    def set_checkpoint(
        self,
        source_path: str,
        *,
        source: str,
        session_id: str,
        mtime_ns: int,
        file_size: int,
        max_seq: int,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO import_checkpoints(source_path, source, session_id, mtime_ns, file_size, max_seq, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_path) DO UPDATE SET
                source = excluded.source,
                session_id = excluded.session_id,
                mtime_ns = excluded.mtime_ns,
                file_size = excluded.file_size,
                max_seq = excluded.max_seq,
                updated_at = excluded.updated_at
            """,
            (source_path, source, session_id, mtime_ns, file_size, max_seq, utc_now_iso()),
        )
        self.conn.commit()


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

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> MemoryReader:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def describe(self, *, source: str | None = None) -> dict[str, Any]:
        tables = [
            {"name": r["name"], "type": r["type"], "sql": r["sql"]}
            for r in self.conn.execute(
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

        sess_count = self.conn.execute(f"SELECT COUNT(*) FROM sessions{where}", params).fetchone()[0]
        ev_stats = self.conn.execute(
            f"SELECT COUNT(*) AS n, MIN(NULLIF(ts, '')) AS min_ts, MAX(NULLIF(ts, '')) AS max_ts "
            f"FROM events{where}",
            params,
        ).fetchone()

        groups_raw = self.conn.execute(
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
            sample_rows = self.conn.execute(
                "SELECT payload_json FROM events WHERE source = ? AND event_type = ? "
                "ORDER BY id DESC LIMIT 25",
                (g["source"], g["event_type"]),
            ).fetchall()
            keys: set[str] = set()
            for sr in sample_rows:
                try:
                    obj = json.loads(sr["payload_json"] or "{}")
                    if isinstance(obj, dict):
                        keys.update(str(k) for k in obj.keys())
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
                "mem search \"migration error\" --limit 10",
                "mem query \"SELECT session_id, source, title, updated_at FROM sessions ORDER BY updated_at DESC LIMIT 10\"",
                "mem query \"SELECT seq, event_type, role, content FROM events WHERE session_id = '<ID>' AND seq BETWEEN 0 AND 40 ORDER BY seq\"",
                "mem query \"SELECT session_id, seq, json_extract(payload_json, '$.command') AS cmd FROM events WHERE event_type = 'tool_call' LIMIT 20\"",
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
            params.append(max(1, int(limit)))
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
                LEFT JOIN sessions s ON s.session_id = e.session_id
                WHERE {' AND '.join(clauses)}
                ORDER BY rank
                LIMIT ?
            """
            return self.conn.execute(sql, params).fetchall()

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
        cur = self.conn.execute(sql)
        columns = [d[0] for d in (cur.description or [])]
        if limit and limit > 0:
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


def _format_describe(info: dict[str, Any]) -> str:
    lines = [
        f"Database: {info['db_path']}",
        f"Sessions: {info['sessions_count']} | Events: {info['events_count']}"
        + (f" | Range: {info['earliest_ts']} .. {info['latest_ts']}" if info["earliest_ts"] else ""),
        "",
        "Tables:",
    ]
    for t in info["tables"]:
        ddl = re.sub(r"\s+", " ", (t["sql"] or "").strip())
        lines.append(f"  - {t['name']} ({t['type']}): {ddl}")
    lines.append("")
    lines.append("Event types by source:")
    if not info["event_types"]:
        lines.append("  (none yet)")
    else:
        for g in info["event_types"]:
            keys = ", ".join(g["payload_keys"]) if g["payload_keys"] else "(empty)"
            lines.append(
                f"  - {g['source']} / {g['event_type']}: {g['event_count']} events "
                f"({g['session_count']} sessions) | payload_json keys: {keys}"
            )
    lines.append("")
    lines.append("Example commands:")
    for ex in info["examples"]:
        lines.append(f"  {ex}")
    return "\n".join(lines)


def _format_search(res: dict[str, Any]) -> str:
    hits = res["hits"]
    header = f"Matches: {len(hits)} (query: {res['used_query']})"
    if not hits:
        return header
    lines = [header]
    for h in hits:
        title = f" | {h['title']}" if h["title"] else ""
        snippet = re.sub(r"\s+", " ", (h["snippet"] or "")).strip()
        lines.append(
            f"- [{h['source']}] {h['session_id']} seq={h['seq']} ({h['event_type']}, {h['ts']}{title})"
        )
        lines.append(f"    {snippet}")
    return "\n".join(lines)


def _format_table(res: dict[str, Any]) -> str:
    cols = res["columns"]
    rows = res["rows"]
    if not cols:
        return "(no columns returned)"
    str_rows = [["" if v is None else str(v) for v in r] for r in rows]
    widths = [len(c) for c in cols]
    for r in str_rows:
        for i, v in enumerate(r):
            one_line = v.replace("\n", "\\n")
            widths[i] = min(80, max(widths[i], len(one_line)))

    def fmt_row(vals: list[str]) -> str:
        cells = []
        for i, v in enumerate(vals):
            s = v.replace("\n", "\\n")
            if len(s) > 80:
                s = s[:77] + "..."
            cells.append(s.ljust(widths[i]))
        return " | ".join(cells)

    lines = [fmt_row(cols), "-+-".join("-" * w for w in widths)]
    lines.extend(fmt_row(r) for r in str_rows)
    footer = f"({res['row_count']} row(s)" + (", truncated; pass --limit 0 for all)" if res["truncated"] else ")")
    lines.append(footer)
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mem",
        description="Read-only query interface over btr's unified SQLite + FTS5 memory DB.",
    )
    p.add_argument("--db", default=None, help="Path to memory.db (default: $BTR_MEMORY_DB or ~/.btr/memory.db)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_desc = sub.add_parser("describe", help="Show tables, event counts by source/type, and payload_json keys")
    p_desc.add_argument("--source", default=None, help="Filter counts to one source (e.g. btr, agy-cli, agy-app)")
    p_desc.add_argument("--json", action="store_true", help="Emit JSON output")

    p_search = sub.add_parser("search", help="Run FTS5 full-text search across events")
    p_search.add_argument("query", help="FTS5 search query")
    p_search.add_argument("--source", default=None, help="Filter by source")
    p_search.add_argument("--session", default=None, help="Filter by session_id")
    p_search.add_argument("--type", dest="event_type", default=None, help="Filter by event_type")
    p_search.add_argument("--limit", type=int, default=20, help="Maximum hits to return (default: 20)")
    p_search.add_argument("--json", action="store_true", help="Emit JSON output")

    p_query = sub.add_parser("query", help="Execute a read-only SQL query against memory.db")
    p_query.add_argument("sql", help="SQL SELECT statement (pass '-' to read from stdin)")
    p_query.add_argument("--limit", type=int, default=200, help="Max rows to return (0 = unlimited, default: 200)")
    p_query.add_argument("--format", choices=("table", "json"), default="json", help="Output format (default: json)")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        with MemoryReader(args.db) as reader:
            if args.cmd == "describe":
                info = reader.describe(source=args.source)
                print(json.dumps(info, indent=2, ensure_ascii=False) if args.json else _format_describe(info))
            elif args.cmd == "search":
                res = reader.search(
                    args.query,
                    source=args.source,
                    session_id=args.session,
                    event_type=args.event_type,
                    limit=args.limit,
                )
                print(json.dumps(res, indent=2, ensure_ascii=False) if args.json else _format_search(res))
            elif args.cmd == "query":
                sql = sys.stdin.read() if args.sql == "-" else args.sql
                res = reader.query(sql, limit=args.limit)
                if args.format == "table":
                    print(_format_table(res))
                else:
                    print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    except FileNotFoundError as exc:
        print(f"mem: {exc}", file=sys.stderr)
        return 1
    except sqlite3.Error as exc:
        print(f"mem: SQLite error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
