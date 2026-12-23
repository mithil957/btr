"""Read-write SQLite + FTS5 storage layer for `~/.btr/memory.db` (schema v2)."""
from __future__ import annotations

import contextlib
import datetime as _dt
import json
import re
import sqlite3
from collections.abc import Generator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import memory_db_path
from ..types import EventRecord

SCHEMA_VERSION = "2"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    source      TEXT NOT NULL,
    session_id  TEXT NOT NULL,
    cwd         TEXT NOT NULL DEFAULT '',
    title       TEXT NOT NULL DEFAULT '',
    model       TEXT NOT NULL DEFAULT '',
    parent_id   TEXT NOT NULL DEFAULT '',
    started_at  TEXT NOT NULL DEFAULT '',
    updated_at  TEXT NOT NULL DEFAULT '',
    meta_json   TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (source, session_id)
);

CREATE INDEX IF NOT EXISTS idx_sessions_source_updated ON sessions(source, updated_at);
CREATE INDEX IF NOT EXISTS idx_sessions_cwd ON sessions(cwd);

CREATE TABLE IF NOT EXISTS events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   TEXT NOT NULL,
    seq          INTEGER NOT NULL,
    ts           TEXT NOT NULL DEFAULT '',
    source       TEXT NOT NULL,
    event_type   TEXT NOT NULL,
    role         TEXT NOT NULL DEFAULT '',
    content      TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE(source, session_id, seq),
    FOREIGN KEY (source, session_id) REFERENCES sessions(source, session_id)
);

CREATE INDEX IF NOT EXISTS idx_events_source_session_seq ON events(source, session_id, seq);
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
    byte_offset INTEGER NOT NULL DEFAULT 0,
    line_count  INTEGER NOT NULL DEFAULT 0,
    header_sha  TEXT NOT NULL DEFAULT '',
    next_seq    INTEGER NOT NULL DEFAULT 0,
    skipped     INTEGER NOT NULL DEFAULT 0,
    updated_at  TEXT NOT NULL DEFAULT ''
);
"""

_FRAC_OVERFLOW_RE = re.compile(r"(\.\d{6})\d+")


def utc_now_iso() -> str:
    """Return current UTC time in canonical RFC-3339 millisecond format (`YYYY-MM-DDTHH:MM:SS.mmmZ`)."""
    now = _dt.datetime.now(_dt.UTC)
    return now.strftime("%Y-%m-%dT%H:%M:%S") + f".{now.microsecond // 1000:03d}Z"


def utc_iso_from_timestamp(ts: float) -> str:
    """Format a POSIX timestamp in canonical UTC millisecond format (`YYYY-MM-DDTHH:MM:SS.mmmZ`)."""
    dt = _dt.datetime.fromtimestamp(ts, _dt.UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%S") + f".{dt.microsecond // 1000:03d}Z"


def normalize_utc_iso(raw: str) -> str:
    """Normalize an ISO-8601 timestamp string to canonical UTC milliseconds (`YYYY-MM-DDTHH:MM:SS.mmmZ`)."""
    s = raw.strip()
    if not s:
        return ""
    # Truncate sub-microsecond fractions (e.g. Go/Rust nanosecond timestamps) for fromisoformat().
    candidate = _FRAC_OVERFLOW_RE.sub(r"\1", s)
    try:
        dt = _dt.datetime.fromisoformat(candidate)
    except ValueError:
        return s
    dt = dt.replace(tzinfo=_dt.UTC) if dt.tzinfo is None else dt.astimezone(_dt.UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%S") + f".{dt.microsecond // 1000:03d}Z"


@dataclass(slots=True, frozen=True, kw_only=True)
class ImportCheckpoint:
    """Persisted byte-offset incremental checkpoint for an imported external transcript file."""

    source_path: str
    source: str
    session_id: str
    mtime_ns: int
    file_size: int
    byte_offset: int = 0
    line_count: int = 0
    header_sha: str = ""
    next_seq: int = 0
    skipped: bool = False
    updated_at: str = ""


class MemoryStore:
    """Read-write SQLite store backing `~/.btr/memory.db` (schema v2)."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path).expanduser().resolve() if db_path else memory_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.conn.executescript(SCHEMA_SQL)
        with self._write_tx():
            self.conn.execute(
                "INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('schema_version', ?)",
                (SCHEMA_VERSION,),
            )

    @contextlib.contextmanager
    def _write_tx(self) -> Generator[None]:
        """Execute a SQLite write transaction using `BEGIN IMMEDIATE` to prevent WAL lock-upgrade BUSY errors."""
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            if self.conn.in_transaction:
                with contextlib.suppress(sqlite3.Error):
                    self.conn.execute("ROLLBACK")
            raise
        else:
            if self.conn.in_transaction:
                self.conn.execute("COMMIT")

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
        started = normalize_utc_iso(started_at) if started_at else now
        updated = normalize_utc_iso(updated_at) if updated_at else now
        with self._write_tx():
            merged_meta: dict[str, Any] = dict(meta) if meta else {}
            if merged_meta:
                existing_row = self.conn.execute(
                    "SELECT meta_json FROM sessions WHERE source = ? AND session_id = ?",
                    (source, session_id),
                ).fetchone()
                if existing_row is not None and existing_row["meta_json"]:
                    try:
                        existing_meta = json.loads(str(existing_row["meta_json"]))
                    except ValueError:
                        existing_meta = {}
                    if isinstance(existing_meta, dict):
                        merged_meta = {**existing_meta, **merged_meta}
            meta_json = json.dumps(merged_meta, ensure_ascii=False)
            self.conn.execute(
                """
                INSERT INTO sessions(source, session_id, cwd, title, model, parent_id, started_at, updated_at, meta_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source, session_id) DO UPDATE SET
                    cwd        = CASE WHEN excluded.cwd != '' THEN excluded.cwd ELSE sessions.cwd END,
                    title      = CASE WHEN excluded.title != '' THEN excluded.title ELSE sessions.title END,
                    model      = CASE WHEN excluded.model != '' THEN excluded.model ELSE sessions.model END,
                    parent_id  = CASE WHEN excluded.parent_id != '' THEN excluded.parent_id ELSE sessions.parent_id END,
                    started_at = CASE WHEN sessions.started_at = '' THEN excluded.started_at ELSE sessions.started_at END,
                    updated_at = CASE WHEN excluded.updated_at >= sessions.updated_at THEN excluded.updated_at ELSE sessions.updated_at END,
                    meta_json  = CASE WHEN excluded.meta_json != '{}' THEN excluded.meta_json ELSE sessions.meta_json END
                """,
                (source, session_id, cwd, title, model, parent_id, started, updated, meta_json),
            )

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
        """Insert a single event idempotently (`INSERT OR IGNORE`) with canonical UTC timestamp."""
        ts_val = normalize_utc_iso(ts) if ts else utc_now_iso()
        payload_json = json.dumps(payload or {}, ensure_ascii=False)
        with self._write_tx():
            cur = self.conn.execute(
                """
                INSERT OR IGNORE INTO events(session_id, seq, ts, source, event_type, role, content, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, seq, ts_val, source, event_type, role, content, payload_json),
            )
            self.conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE source = ? AND session_id = ? AND updated_at < ?",
                (ts_val, source, session_id, ts_val),
            )
            return cur.lastrowid if cur.rowcount > 0 else None

    def append_live_event(
        self,
        session_id: str,
        *,
        source: str = "btr",
        event_type: str,
        role: str = "",
        content: str = "",
        payload: dict[str, Any] | None = None,
        ts: str = "",
    ) -> tuple[int, int]:
        """Atomically allocate `seq` inside `BEGIN IMMEDIATE` and insert a live session event (never drops)."""
        ts_val = normalize_utc_iso(ts) if ts else utc_now_iso()
        payload_json = json.dumps(payload or {}, ensure_ascii=False)
        with self._write_tx():
            row = self.conn.execute(
                "SELECT COALESCE(MAX(seq), -1) + 1 FROM events WHERE source = ? AND session_id = ?",
                (source, session_id),
            ).fetchone()
            seq = int(row[0])
            cur = self.conn.execute(
                """
                INSERT INTO events(session_id, seq, ts, source, event_type, role, content, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, seq, ts_val, source, event_type, role, content, payload_json),
            )
            self.conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE source = ? AND session_id = ? AND updated_at < ?",
                (ts_val, source, session_id, ts_val),
            )
            return seq, int(cur.lastrowid or 0)

    def append_events_batch(
        self,
        records: Sequence[EventRecord | tuple[str, int, str, str, str, str, str, str]],
    ) -> int:
        """Bulk-insert `EventRecord`s (or 8-tuples) via `BEGIN IMMEDIATE` and `cur.rowcount`."""
        if not records:
            return 0
        rows: list[tuple[str, int, str, str, str, str, str, str]] = []
        for rec in records:
            if isinstance(rec, EventRecord):
                r = rec.to_row()
                ts_norm = normalize_utc_iso(r[2]) if r[2] else ""
                rows.append((r[0], r[1], ts_norm, r[3], r[4], r[5], r[6], r[7]))
            else:
                ts_norm = normalize_utc_iso(rec[2]) if rec[2] else ""
                rows.append((rec[0], rec[1], ts_norm, rec[3], rec[4], rec[5], rec[6], rec[7]))
        with self._write_tx():
            cur = self.conn.executemany(
                """
                INSERT OR IGNORE INTO events(session_id, seq, ts, source, event_type, role, content, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            return max(0, int(cur.rowcount))

    def replace_session_events(
        self,
        source: str,
        session_id: str,
        records: Sequence[EventRecord | tuple[str, int, str, str, str, str, str, str]],
    ) -> int:
        """Atomically replace all events for `(source, session_id)` (used when an imported file was rewritten)."""
        rows: list[tuple[str, int, str, str, str, str, str, str]] = []
        for rec in records:
            if isinstance(rec, EventRecord):
                r = rec.to_row()
                ts_norm = normalize_utc_iso(r[2]) if r[2] else ""
                rows.append((r[0], r[1], ts_norm, r[3], r[4], r[5], r[6], r[7]))
            else:
                ts_norm = normalize_utc_iso(rec[2]) if rec[2] else ""
                rows.append((rec[0], rec[1], ts_norm, rec[3], rec[4], rec[5], rec[6], rec[7]))
        with self._write_tx():
            self.conn.execute(
                "DELETE FROM events WHERE source = ? AND session_id = ?",
                (source, session_id),
            )
            if not rows:
                return 0
            cur = self.conn.executemany(
                """
                INSERT OR IGNORE INTO events(session_id, seq, ts, source, event_type, role, content, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            return max(0, int(cur.rowcount))

    def get_checkpoint(self, source_path: str) -> ImportCheckpoint | None:
        row = self.conn.execute(
            """
            SELECT source_path, source, session_id, mtime_ns, file_size,
                   byte_offset, line_count, header_sha, next_seq, skipped, updated_at
            FROM import_checkpoints
            WHERE source_path = ?
            """,
            (source_path,),
        ).fetchone()
        if row is None:
            return None
        return ImportCheckpoint(
            source_path=str(row["source_path"]),
            source=str(row["source"]),
            session_id=str(row["session_id"]),
            mtime_ns=int(row["mtime_ns"]),
            file_size=int(row["file_size"]),
            byte_offset=int(row["byte_offset"]),
            line_count=int(row["line_count"]),
            header_sha=str(row["header_sha"]),
            next_seq=int(row["next_seq"]),
            skipped=bool(row["skipped"]),
            updated_at=str(row["updated_at"]),
        )

    def set_checkpoint(
        self,
        source_path: str,
        *,
        source: str,
        session_id: str,
        mtime_ns: int,
        file_size: int,
        byte_offset: int = 0,
        line_count: int = 0,
        header_sha: str = "",
        next_seq: int = 0,
        skipped: bool = False,
    ) -> None:
        with self._write_tx():
            self.conn.execute(
                """
                INSERT INTO import_checkpoints(
                    source_path, source, session_id, mtime_ns, file_size,
                    byte_offset, line_count, header_sha, next_seq, skipped, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_path) DO UPDATE SET
                    source      = excluded.source,
                    session_id  = excluded.session_id,
                    mtime_ns    = excluded.mtime_ns,
                    file_size   = excluded.file_size,
                    byte_offset = excluded.byte_offset,
                    line_count  = excluded.line_count,
                    header_sha  = excluded.header_sha,
                    next_seq    = excluded.next_seq,
                    skipped     = excluded.skipped,
                    updated_at  = excluded.updated_at
                """,
                (
                    source_path,
                    source,
                    session_id,
                    mtime_ns,
                    file_size,
                    byte_offset,
                    line_count,
                    header_sha,
                    next_seq,
                    1 if skipped else 0,
                    utc_now_iso(),
                ),
            )

    def known_provider_session_ids(self) -> set[str]:
        """Collect provider session/conversation IDs spawned by `btr` so importers skip wrappers."""
        ids: set[str] = set()
        rows = self.conn.execute("SELECT meta_json FROM sessions WHERE source = 'btr'").fetchall()
        for r in rows:
            try:
                data = json.loads(r["meta_json"] or "{}")
            except ValueError:
                continue
            if not isinstance(data, dict):
                continue
            raw_ids = data.get("provider_session_ids") or []
            if isinstance(raw_ids, list):
                for cid in raw_ids:
                    if cid:
                        ids.add(str(cid))
        return ids

    def get_session(self, session_id: str, *, source: str = "btr") -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT source, session_id, cwd, title, model, parent_id, started_at, updated_at, meta_json "
            "FROM sessions WHERE source = ? AND session_id = ?",
            (source, session_id),
        ).fetchone()
        return dict(row) if row is not None else None

    def list_sessions(self, *, source: str | None = "btr", limit: int = 20) -> list[dict[str, Any]]:
        lim = max(1, int(limit))
        if source is None:
            rows = self.conn.execute(
                "SELECT source, session_id, cwd, title, model, parent_id, started_at, updated_at "
                "FROM sessions ORDER BY updated_at DESC LIMIT ?",
                (lim,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT source, session_id, cwd, title, model, parent_id, started_at, updated_at "
                "FROM sessions WHERE source = ? ORDER BY updated_at DESC LIMIT ?",
                (source, lim),
            ).fetchall()
        return [dict(r) for r in rows]

    def find_latest_session_for_cwd(self, cwd: str, *, source: str = "btr") -> str | None:
        row = self.conn.execute(
            "SELECT session_id FROM sessions WHERE source = ? AND cwd = ? ORDER BY updated_at DESC LIMIT 1",
            (source, cwd),
        ).fetchone()
        return str(row["session_id"]) if row is not None else None

    def list_related_sessions(
        self,
        session_id: str,
        *,
        parent_id: str = "",
        source: str = "btr",
        limit: int = 20,
    ) -> dict[str, list[dict[str, Any]]]:
        """Return child forks and sibling branches linked via `parent_id`."""
        lim = max(1, int(limit))
        child_rows = self.conn.execute(
            "SELECT session_id, title, updated_at FROM sessions "
            "WHERE source = ? AND parent_id = ? ORDER BY updated_at DESC LIMIT ?",
            (source, session_id, lim),
        ).fetchall()
        sibling_rows: list[sqlite3.Row] = []
        if parent_id:
            sibling_rows = self.conn.execute(
                "SELECT session_id, title, updated_at FROM sessions "
                "WHERE source = ? AND parent_id = ? AND session_id != ? ORDER BY updated_at DESC LIMIT ?",
                (source, parent_id, session_id, lim),
            ).fetchall()
        return {
            "children": [dict(r) for r in child_rows],
            "siblings": [dict(r) for r in sibling_rows],
        }

    def stats(self) -> tuple[int, int]:
        """Return `(sessions_count, events_count)` stored in memory.db."""
        s_count = int(self.conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0])
        e_count = int(self.conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])
        return s_count, e_count
