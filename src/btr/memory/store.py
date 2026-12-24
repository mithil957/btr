"""Read-write SQLite + FTS5 storage layer for `~/.btr/memory.db` (schema v3)."""
from __future__ import annotations

import contextlib
import datetime as _dt
import json
import re
import sqlite3
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import memory_db_path
from ..types import EventRecord
from .lineage import build_session_tree

SCHEMA_VERSION = "3"
DREAM_MEMORY_SOURCE = "btr-dream"
DREAM_STATUSES: frozenset[str] = frozenset({"active", "superseded", "archived"})
_DREAM_ID_MAX_LEN = 200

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

CREATE TABLE IF NOT EXISTS dreams (
    id           TEXT PRIMARY KEY,
    kind         TEXT NOT NULL DEFAULT 'note',
    scope        TEXT NOT NULL DEFAULT '',
    title        TEXT NOT NULL DEFAULT '',
    content      TEXT NOT NULL DEFAULT '',
    status       TEXT NOT NULL DEFAULT 'active',
    dream_id     TEXT NOT NULL DEFAULT '',
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_dreams_status_scope_kind ON dreams(status, scope, kind);
CREATE INDEX IF NOT EXISTS idx_dreams_updated ON dreams(updated_at);

CREATE VIRTUAL TABLE IF NOT EXISTS dreams_fts USING fts5(
    title,
    content,
    kind,
    scope,
    payload_json,
    content='dreams',
    content_rowid='rowid',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS dreams_ai AFTER INSERT ON dreams BEGIN
    INSERT INTO dreams_fts(rowid, title, content, kind, scope, payload_json)
    VALUES (new.rowid, new.title, new.content, new.kind, new.scope, new.payload_json);
END;

CREATE TRIGGER IF NOT EXISTS dreams_ad AFTER DELETE ON dreams BEGIN
    INSERT INTO dreams_fts(dreams_fts, rowid, title, content, kind, scope, payload_json)
    VALUES ('delete', old.rowid, old.title, old.content, old.kind, old.scope, old.payload_json);
END;

CREATE TRIGGER IF NOT EXISTS dreams_au AFTER UPDATE ON dreams BEGIN
    INSERT INTO dreams_fts(dreams_fts, rowid, title, content, kind, scope, payload_json)
    VALUES ('delete', old.rowid, old.title, old.content, old.kind, old.scope, old.payload_json);
    INSERT INTO dreams_fts(rowid, title, content, kind, scope, payload_json)
    VALUES (new.rowid, new.title, new.content, new.kind, new.scope, new.payload_json);
END;
"""

_FRAC_OVERFLOW_RE = re.compile(r"(\.\d{6})\d+")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


def validate_dream_id(dream_row_id: str) -> str:
    """Validate a dream row identifier (non-empty, single-line, bounded length)."""
    if not isinstance(dream_row_id, str):
        raise ValueError(f"dream id must be a string, got {type(dream_row_id).__name__}")
    clean = dream_row_id.strip()
    if not clean:
        raise ValueError("dream id cannot be empty")
    if len(clean) > _DREAM_ID_MAX_LEN:
        raise ValueError(f"dream id exceeds {_DREAM_ID_MAX_LEN} chars")
    if _CONTROL_CHARS_RE.search(clean) or any(ch.isspace() for ch in clean):
        raise ValueError(f"dream id cannot contain whitespace or control characters: {dream_row_id!r}")
    return clean


def validate_dream_status(status: str) -> str:
    """Validate a dream status (`active` | `superseded` | `archived`)."""
    if not isinstance(status, str):
        raise ValueError(f"dream status must be a string, got {type(status).__name__}")
    norm = status.strip().lower()
    if norm not in DREAM_STATUSES:
        allowed = ", ".join(sorted(DREAM_STATUSES))
        raise ValueError(f"invalid dream status {status!r} (expected: {allowed})")
    return norm


def normalize_dream_scope(scope: str) -> str:
    """Normalize a dream scope string (strips trailing slashes on non-root paths)."""
    s = scope.strip()
    if not s:
        return ""
    if s != "/" and s.endswith("/"):
        return s.rstrip("/")
    return s


def scope_matches_workdir(scope: str, workdir: str) -> bool:
    """Return True if a non-empty *scope* matches *workdir* (exact or ancestor/descendant path)."""
    norm_scope = normalize_dream_scope(scope)
    norm_wd = normalize_dream_scope(workdir)
    if not norm_scope or not norm_wd:
        return False
    if norm_scope == norm_wd:
        return True
    return norm_wd.startswith(norm_scope + "/") or norm_scope.startswith(norm_wd + "/")


def _dedupe_dict_list(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, Mapping):
            continue
        clean = dict(item)
        key = json.dumps(clean, sort_keys=True, ensure_ascii=False)
        if key not in seen:
            seen.add(key)
            out.append(clean)
    return out


def _build_dream_payload(
    existing_json: str | None,
    *,
    payload: Mapping[str, Any] | None,
    merge_payload: bool,
    links: Sequence[Mapping[str, Any]] | None,
    evidence: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    existing: dict[str, Any] = {}
    if existing_json:
        try:
            loaded = json.loads(existing_json)
            if isinstance(loaded, dict):
                existing = loaded
        except ValueError:
            existing = {}

    if payload is None:
        merged = dict(existing)
    elif merge_payload:
        merged = {**existing, **dict(payload)}
    else:
        merged = dict(payload)

    if links:
        cur_links = merged.get("links")
        base_links: list[Mapping[str, Any]] = list(cur_links) if isinstance(cur_links, list) else []
        merged["links"] = _dedupe_dict_list([*base_links, *links])

    if evidence:
        cur_ev = merged.get("evidence")
        base_ev: list[Mapping[str, Any]] = list(cur_ev) if isinstance(cur_ev, list) else []
        merged["evidence"] = _dedupe_dict_list([*base_ev, *evidence])

    return merged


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
    """Read-write SQLite store backing `~/.btr/memory.db` (schema v3)."""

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

    def session_tree(
        self,
        session_id: str | None = None,
        *,
        source: str = "btr",
        limit: int = 200,
    ) -> dict[str, Any]:
        """Return the fork/merge lineage tree around *session_id* (or a forest of recent sessions)."""
        return build_session_tree(
            lambda sql, params: self.conn.execute(sql, tuple(params)).fetchall(),
            session_id=session_id,
            source=source,
            limit=limit,
        )

    def stats(self) -> tuple[int, int]:
        """Return `(sessions_count, events_count)` stored in memory.db."""
        s_count = int(self.conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0])
        e_count = int(self.conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])
        return s_count, e_count

    # ------------------------------------------------------------------
    # Dreams table API (strictly scoped to `dreams`; never mutates raw tables)
    # ------------------------------------------------------------------

    def _upsert_dream_in_tx(
        self,
        dream_row_id: str,
        *,
        kind: str | None = None,
        scope: str | None = None,
        title: str | None = None,
        content: str | None = None,
        status: str | None = None,
        dream_id: str = "",
        payload: Mapping[str, Any] | None = None,
        merge_payload: bool = False,
        links: Sequence[Mapping[str, Any]] | None = None,
        evidence: Sequence[Mapping[str, Any]] | None = None,
        ts: str = "",
    ) -> dict[str, Any]:
        row_id = validate_dream_id(dream_row_id)
        now = normalize_utc_iso(ts) if ts else utc_now_iso()

        existing = self.conn.execute(
            "SELECT id, kind, scope, title, content, status, dream_id, created_at, updated_at, payload_json "
            "FROM dreams WHERE id = ?",
            (row_id,),
        ).fetchone()

        if kind is not None:
            final_kind = kind.strip() or "note"
        elif existing is not None:
            final_kind = str(existing["kind"])
        else:
            final_kind = "note"

        if scope is not None:
            final_scope = normalize_dream_scope(scope)
        elif existing is not None:
            final_scope = str(existing["scope"])
        else:
            final_scope = ""

        if title is not None:
            final_title = title
        elif existing is not None:
            final_title = str(existing["title"])
        else:
            final_title = ""

        if content is not None:
            final_content = content
        elif existing is not None:
            final_content = str(existing["content"])
        else:
            final_content = ""

        if status is not None:
            final_status = validate_dream_status(status)
        elif existing is not None:
            final_status = str(existing["status"])
        else:
            final_status = "active"

        final_dream_id = dream_id.strip() if dream_id.strip() else (str(existing["dream_id"]) if existing else "")
        created_at = str(existing["created_at"]) if existing is not None else now

        merged_payload = _build_dream_payload(
            str(existing["payload_json"]) if existing is not None else None,
            payload=payload,
            merge_payload=merge_payload,
            links=links,
            evidence=evidence,
        )
        payload_json = json.dumps(merged_payload, ensure_ascii=False)

        # IMPORTANT: Always use ON CONFLICT(id) DO UPDATE (never INSERT OR REPLACE) so the
        # implicit integer rowid is preserved and dreams_fts triggers stay consistent.
        self.conn.execute(
            """
            INSERT INTO dreams(id, kind, scope, title, content, status, dream_id, created_at, updated_at, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                kind         = excluded.kind,
                scope        = excluded.scope,
                title        = excluded.title,
                content      = excluded.content,
                status       = excluded.status,
                dream_id     = excluded.dream_id,
                updated_at   = excluded.updated_at,
                payload_json = excluded.payload_json
            """,
            (
                row_id,
                final_kind,
                final_scope,
                final_title,
                final_content,
                final_status,
                final_dream_id,
                created_at,
                now,
                payload_json,
            ),
        )
        return {
            "id": row_id,
            "kind": final_kind,
            "scope": final_scope,
            "title": final_title,
            "content": final_content,
            "status": final_status,
            "dream_id": final_dream_id,
            "created_at": created_at,
            "updated_at": now,
            "payload": merged_payload,
        }

    def _archive_dream_in_tx(
        self,
        dream_row_id: str,
        *,
        dream_id: str = "",
        status: str = "archived",
        reason: str = "",
        ts: str = "",
    ) -> bool:
        row_id = validate_dream_id(dream_row_id)
        final_status = validate_dream_status(status)
        now = normalize_utc_iso(ts) if ts else utc_now_iso()
        existing = self.conn.execute(
            "SELECT dream_id, payload_json FROM dreams WHERE id = ?",
            (row_id,),
        ).fetchone()
        if existing is None:
            return False
        final_dream_id = dream_id.strip() if dream_id.strip() else str(existing["dream_id"])
        payload_json = str(existing["payload_json"] or "{}")
        if reason.strip():
            try:
                data = json.loads(payload_json)
                if not isinstance(data, dict):
                    data = {}
            except ValueError:
                data = {}
            data["archive_reason"] = reason.strip()
            payload_json = json.dumps(data, ensure_ascii=False)
        self.conn.execute(
            "UPDATE dreams SET status = ?, dream_id = ?, updated_at = ?, payload_json = ? WHERE id = ?",
            (final_status, final_dream_id, now, payload_json, row_id),
        )
        return True

    def upsert_dream(
        self,
        dream_row_id: str,
        *,
        kind: str | None = None,
        scope: str | None = None,
        title: str | None = None,
        content: str | None = None,
        status: str | None = None,
        dream_id: str = "",
        payload: Mapping[str, Any] | None = None,
        merge_payload: bool = False,
        links: Sequence[Mapping[str, Any]] | None = None,
        evidence: Sequence[Mapping[str, Any]] | None = None,
        ts: str = "",
    ) -> dict[str, Any]:
        """Atomically insert or update a single row in `dreams` preserving rowid for FTS5."""
        with self._write_tx():
            return self._upsert_dream_in_tx(
                dream_row_id,
                kind=kind,
                scope=scope,
                title=title,
                content=content,
                status=status,
                dream_id=dream_id,
                payload=payload,
                merge_payload=merge_payload,
                links=links,
                evidence=evidence,
                ts=ts,
            )

    def archive_dream(
        self,
        dream_row_id: str,
        *,
        dream_id: str = "",
        status: str = "archived",
        reason: str = "",
        ts: str = "",
    ) -> bool:
        """Soft-archive (or mark superseded) a dream row by ID without deleting it."""
        with self._write_tx():
            return self._archive_dream_in_tx(
                dream_row_id,
                dream_id=dream_id,
                status=status,
                reason=reason,
                ts=ts,
            )

    def apply_dream_ops(
        self,
        ops: Sequence[Mapping[str, Any]],
        *,
        default_dream_id: str = "",
    ) -> dict[str, Any]:
        """Commit a validated batch of `put` / `artifact` / `archive` ops into `dreams` in one transaction.

        Never touches `sessions`, `events`, or `import_checkpoints`.
        """
        validated: list[tuple[str, dict[str, Any]]] = []
        for idx, raw in enumerate(ops):
            if not isinstance(raw, Mapping):
                raise ValueError(f"op[{idx}] must be a JSON object")
            op_name = str(raw.get("op") or "").strip().lower()
            if op_name not in ("put", "artifact", "archive"):
                raise ValueError(f"op[{idx}] has unsupported op {op_name!r} (expected: put, artifact, archive)")
            row_id = validate_dream_id(str(raw.get("id") or ""))
            op_dream_id = str(raw.get("dream_id") or default_dream_id or "").strip()

            if op_name == "archive":
                raw_status = raw.get("status")
                status_val = validate_dream_status(str(raw_status)) if raw_status is not None else "archived"
                reason_val = str(raw.get("reason") or "")
                validated.append(
                    (
                        "archive",
                        {
                            "id": row_id,
                            "dream_id": op_dream_id,
                            "status": status_val,
                            "reason": reason_val,
                        },
                    )
                )
                continue

            raw_status = raw.get("status")
            status_opt = validate_dream_status(str(raw_status)) if raw_status is not None else None
            raw_kind = raw.get("kind")
            if raw_kind is not None:
                kind_opt: str | None = str(raw_kind)
            elif op_name == "artifact":
                kind_opt = "artifact"
            else:
                kind_opt = None
            scope_opt = str(raw["scope"]) if "scope" in raw and raw["scope"] is not None else None
            title_opt = str(raw["title"]) if "title" in raw and raw["title"] is not None else None
            content_opt = str(raw["content"]) if "content" in raw and raw["content"] is not None else None

            raw_payload = raw.get("payload")
            if raw_payload is not None and not isinstance(raw_payload, Mapping):
                raise ValueError(f"op[{idx}] payload must be a JSON object")
            merge_flag = bool(raw.get("merge_payload", False))

            raw_links = raw.get("links")
            if raw_links is not None and not isinstance(raw_links, list):
                raise ValueError(f"op[{idx}] links must be a JSON array")
            raw_evidence = raw.get("evidence")
            if raw_evidence is not None and not isinstance(raw_evidence, list):
                raise ValueError(f"op[{idx}] evidence must be a JSON array")

            validated.append(
                (
                    "put",
                    {
                        "id": row_id,
                        "kind": kind_opt,
                        "scope": scope_opt,
                        "title": title_opt,
                        "content": content_opt,
                        "status": status_opt,
                        "dream_id": op_dream_id,
                        "payload": dict(raw_payload) if raw_payload is not None else None,
                        "merge_payload": merge_flag,
                        "links": list(raw_links) if raw_links is not None else None,
                        "evidence": list(raw_evidence) if raw_evidence is not None else None,
                    },
                )
            )

        upserted = 0
        archived = 0
        missing_archive_ids: list[str] = []
        touched_ids: list[str] = []
        with self._write_tx():
            for op_kind, spec in validated:
                if op_kind == "archive":
                    ok = self._archive_dream_in_tx(
                        spec["id"],
                        dream_id=spec["dream_id"],
                        status=spec["status"],
                        reason=spec["reason"],
                    )
                    if ok:
                        archived += 1
                        touched_ids.append(spec["id"])
                    else:
                        missing_archive_ids.append(spec["id"])
                else:
                    self._upsert_dream_in_tx(
                        spec["id"],
                        kind=spec["kind"],
                        scope=spec["scope"],
                        title=spec["title"],
                        content=spec["content"],
                        status=spec["status"],
                        dream_id=spec["dream_id"],
                        payload=spec["payload"],
                        merge_payload=spec["merge_payload"],
                        links=spec["links"],
                        evidence=spec["evidence"],
                    )
                    upserted += 1
                    touched_ids.append(spec["id"])

        return {
            "committed": upserted + archived,
            "upserted": upserted,
            "archived": archived,
            "ids": touched_ids,
            "missing_archive_ids": missing_archive_ids,
        }

    def reset_dreams(self) -> int:
        """Delete all rows from `dreams` (and synced `dreams_fts`), leaving `sessions`/`events` untouched."""
        with self._write_tx():
            count = int(self.conn.execute("SELECT COUNT(*) FROM dreams").fetchone()[0])
            self.conn.execute("DELETE FROM dreams")
            return count

    def active_dream_counts(self, *, workdir: str | None = None) -> tuple[int, int]:
        """Return `(total_active, scoped_active)` across active non-run `dreams` rows."""
        rows = self.conn.execute(
            "SELECT scope, COUNT(*) AS n FROM dreams WHERE status = 'active' AND kind != 'run' GROUP BY scope"
        ).fetchall()
        total = 0
        scoped = 0
        norm_wd = normalize_dream_scope(workdir) if workdir else ""
        for r in rows:
            n = int(r["n"])
            total += n
            if norm_wd and scope_matches_workdir(str(r["scope"] or ""), norm_wd):
                scoped += n
        return total, scoped

    def latest_dream_run(self, *, scope: str | None = None, completed_only: bool = True) -> dict[str, Any] | None:
        """Return the most recent `kind = 'run'` dream row (optionally matching *scope*)."""
        clauses = ["kind = 'run'"]
        params: list[Any] = []
        if scope is not None:
            clauses.append("scope = ?")
            params.append(normalize_dream_scope(scope))
        if completed_only:
            clauses.append("json_valid(payload_json) AND json_extract(payload_json, '$.status') = 'completed'")
        where = " AND ".join(clauses)
        row = self.conn.execute(
            f"SELECT id, kind, scope, title, content, status, dream_id, created_at, updated_at, payload_json "
            f"FROM dreams WHERE {where} ORDER BY updated_at DESC LIMIT 1",
            params,
        ).fetchone()
        if row is None:
            return None
        out = dict(row)
        try:
            parsed = json.loads(str(out.get("payload_json") or "{}"))
            out["payload"] = parsed if isinstance(parsed, dict) else {}
        except ValueError:
            out["payload"] = {}
        return out

    def latest_raw_event_ts(self, *, exclude_sources: Sequence[str] = (DREAM_MEMORY_SOURCE,)) -> str:
        """Return the latest non-empty raw event timestamp excluding dream sessions."""
        if exclude_sources:
            placeholders = ",".join("?" for _ in exclude_sources)
            row = self.conn.execute(
                f"SELECT MAX(NULLIF(ts, '')) AS max_ts FROM events WHERE source NOT IN ({placeholders})",
                list(exclude_sources),
            ).fetchone()
        else:
            row = self.conn.execute("SELECT MAX(NULLIF(ts, '')) AS max_ts FROM events").fetchone()
        return str(row["max_ts"] or "") if row is not None else ""

    def dream_status_summary(self) -> dict[str, Any]:
        """Return counts of dreams, last dream run watermark, and pending raw sessions/events."""
        groups: list[dict[str, Any]] = [
            {"status": str(r["status"]), "kind": str(r["kind"]), "count": int(r["n"])}
            for r in self.conn.execute(
                "SELECT status, kind, COUNT(*) AS n FROM dreams GROUP BY status, kind ORDER BY status, n DESC"
            ).fetchall()
        ]
        total_dreams = sum(int(g["count"]) for g in groups)
        active_non_run = sum(int(g["count"]) for g in groups if g["status"] == "active" and g["kind"] != "run")
        last_run = self.latest_dream_run(completed_only=False)
        last_completed = self.latest_dream_run(completed_only=True)
        watermark = ""
        if last_completed is not None:
            watermark = str(last_completed.get("payload", {}).get("watermark_after") or "")

        latest_raw_ts = self.latest_raw_event_ts()
        if watermark:
            pending_ev = int(
                self.conn.execute(
                    "SELECT COUNT(*) FROM events WHERE source != ? AND ts > ?",
                    (DREAM_MEMORY_SOURCE, watermark),
                ).fetchone()[0]
            )
            pending_sess = int(
                self.conn.execute(
                    "SELECT COUNT(DISTINCT source || ':' || session_id) FROM events WHERE source != ? AND ts > ?",
                    (DREAM_MEMORY_SOURCE, watermark),
                ).fetchone()[0]
            )
        else:
            pending_ev = int(
                self.conn.execute(
                    "SELECT COUNT(*) FROM events WHERE source != ?",
                    (DREAM_MEMORY_SOURCE,),
                ).fetchone()[0]
            )
            pending_sess = int(
                self.conn.execute(
                    "SELECT COUNT(*) FROM sessions WHERE source != ?",
                    (DREAM_MEMORY_SOURCE,),
                ).fetchone()[0]
            )

        return {
            "db_path": str(self.db_path),
            "total_dreams": total_dreams,
            "active_dreams": active_non_run,
            "groups": groups,
            "watermark": watermark,
            "latest_raw_ts": latest_raw_ts,
            "pending_raw_sessions": pending_sess,
            "pending_raw_events": pending_ev,
            "last_run": last_run,
        }
