"""Read-write SQLite + FTS5 storage layer for `~/.btr/memory.db` (schema v3), sharing read SQL via `MemoryReadMixin`."""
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
from .reader import (
    DREAM_MEMORY_SOURCE,
    DREAM_STATUSES,
    MemoryReadMixin,
    normalize_dream_scope,
    scope_matches_workdir,
)

SCHEMA_VERSION = "3"
_DREAM_ID_MAX_LEN = 200
_FRAC_OVERFLOW_RE = re.compile(r"(\.\d{6})\d+")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")

__all__ = [
    "DREAM_MEMORY_SOURCE",
    "DREAM_STATUSES",
    "SCHEMA_SQL",
    "SCHEMA_VERSION",
    "ImportCheckpoint",
    "MemoryStore",
    "normalize_dream_scope",
    "normalize_utc_iso",
    "scope_matches_workdir",
    "utc_iso_from_timestamp",
    "utc_now_iso",
    "validate_dream_id",
    "validate_dream_status",
]

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
    source TEXT NOT NULL, session_id TEXT NOT NULL, cwd TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '', model TEXT NOT NULL DEFAULT '', parent_id TEXT NOT NULL DEFAULT '',
    started_at TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL DEFAULT '', meta_json TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (source, session_id)
);
CREATE INDEX IF NOT EXISTS idx_sessions_source_updated ON sessions(source, updated_at);
CREATE INDEX IF NOT EXISTS idx_sessions_cwd ON sessions(cwd);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, seq INTEGER NOT NULL,
    ts TEXT NOT NULL DEFAULT '', source TEXT NOT NULL, event_type TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT '', content TEXT NOT NULL DEFAULT '', payload_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE(source, session_id, seq), FOREIGN KEY (source, session_id) REFERENCES sessions(source, session_id)
);
CREATE INDEX IF NOT EXISTS idx_events_source_session_seq ON events(source, session_id, seq);
CREATE INDEX IF NOT EXISTS idx_events_source_type ON events(source, event_type);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
    content, event_type, source UNINDEXED, session_id UNINDEXED, seq UNINDEXED, ts UNINDEXED,
    content='events', content_rowid='id', tokenize='unicode61 remove_diacritics 2'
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
    source_path TEXT PRIMARY KEY, source TEXT NOT NULL, session_id TEXT NOT NULL,
    mtime_ns INTEGER NOT NULL, file_size INTEGER NOT NULL, byte_offset INTEGER NOT NULL DEFAULT 0,
    line_count INTEGER NOT NULL DEFAULT 0, header_sha TEXT NOT NULL DEFAULT '',
    next_seq INTEGER NOT NULL DEFAULT 0, skipped INTEGER NOT NULL DEFAULT 0, updated_at TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS dreams (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL DEFAULT 'note', scope TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '', content TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'active',
    dream_id TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_dreams_status_scope_kind ON dreams(status, scope, kind);
CREATE INDEX IF NOT EXISTS idx_dreams_updated ON dreams(updated_at);
CREATE VIRTUAL TABLE IF NOT EXISTS dreams_fts USING fts5(
    title, content, kind, scope, payload_json,
    content='dreams', content_rowid='rowid', tokenize='unicode61 remove_diacritics 2'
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


def validate_dream_id(dream_row_id: str) -> str:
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
    if not isinstance(status, str):
        raise ValueError(f"dream status must be a string, got {type(status).__name__}")
    norm = status.strip().lower()
    if norm not in DREAM_STATUSES:
        raise ValueError(f"invalid dream status {status!r} (expected: {', '.join(sorted(DREAM_STATUSES))})")
    return norm


def _dedupe_dict_list(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out, seen = [], set()
    for item in items:
        if isinstance(item, Mapping):
            clean = dict(item)
            key = json.dumps(clean, sort_keys=True, ensure_ascii=False)
            if key not in seen:
                seen.add(key)
                out.append(clean)
    return out


def _build_dream_payload(
    existing_json: str | None, *, payload: Mapping[str, Any] | None, merge_payload: bool,
    links: Sequence[Mapping[str, Any]] | None, evidence: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    existing: dict[str, Any] = {}
    if existing_json:
        with contextlib.suppress(ValueError):
            if isinstance(loaded := json.loads(existing_json), dict):
                existing = loaded
    merged = dict(existing) if payload is None else ({**existing, **dict(payload)} if merge_payload else dict(payload))
    if links:
        merged["links"] = _dedupe_dict_list([*(merged["links"] if isinstance(merged.get("links"), list) else ()), *links])
    if evidence:
        merged["evidence"] = _dedupe_dict_list([*(merged["evidence"] if isinstance(merged.get("evidence"), list) else ()), *evidence])
    return merged


def utc_now_iso() -> str:
    now = _dt.datetime.now(_dt.UTC)
    return now.strftime("%Y-%m-%dT%H:%M:%S") + f".{now.microsecond // 1000:03d}Z"


def utc_iso_from_timestamp(ts: float) -> str:
    dt = _dt.datetime.fromtimestamp(ts, _dt.UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%S") + f".{dt.microsecond // 1000:03d}Z"


def normalize_utc_iso(raw: str) -> str:
    if not (s := raw.strip()):
        return ""
    try:
        dt = _dt.datetime.fromisoformat(_FRAC_OVERFLOW_RE.sub(r"\1", s))
    except ValueError:
        return s
    dt = dt.replace(tzinfo=_dt.UTC) if dt.tzinfo is None else dt.astimezone(_dt.UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%S") + f".{dt.microsecond // 1000:03d}Z"


@dataclass(slots=True, frozen=True, kw_only=True)
class ImportCheckpoint:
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


class MemoryStore(MemoryReadMixin):
    """Read-write SQLite store backing `~/.btr/memory.db` (schema v3)."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path).expanduser().resolve() if db_path else memory_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        for pragma in ("journal_mode=WAL", "synchronous=NORMAL", "foreign_keys=ON", "busy_timeout=5000"):
            self.conn.execute(f"PRAGMA {pragma}")
        self.conn.executescript(SCHEMA_SQL)
        with self._write_tx():
            self.conn.execute("INSERT OR REPLACE INTO schema_meta(key, value) VALUES ('schema_version', ?)", (SCHEMA_VERSION,))

    def _execute(self, sql: str, params: Sequence[Any] = (), *, timeout_s: float | None = None) -> list[sqlite3.Row]:
        _ = timeout_s
        return self.conn.execute(sql, params).fetchall()

    @contextlib.contextmanager
    def _write_tx(self) -> Generator[None]:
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
        self, session_id: str, *, source: str, cwd: str = "", title: str = "", model: str = "",
        parent_id: str = "", started_at: str = "", updated_at: str = "", meta: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now_iso()
        started, updated = normalize_utc_iso(started_at) if started_at else now, normalize_utc_iso(updated_at) if updated_at else now
        with self._write_tx():
            merged_meta = dict(meta) if meta else {}
            if merged_meta and (row := self.conn.execute("SELECT meta_json FROM sessions WHERE source = ? AND session_id = ?", (source, session_id)).fetchone()):
                with contextlib.suppress(ValueError):
                    if isinstance(prev := json.loads(str(row["meta_json"] or "{}")), dict):
                        merged_meta = {**prev, **merged_meta}
            self.conn.execute(
                """INSERT INTO sessions(source, session_id, cwd, title, model, parent_id, started_at, updated_at, meta_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(source, session_id) DO UPDATE SET
                     cwd = CASE WHEN excluded.cwd != '' THEN excluded.cwd ELSE sessions.cwd END,
                     title = CASE WHEN excluded.title != '' THEN excluded.title ELSE sessions.title END,
                     model = CASE WHEN excluded.model != '' THEN excluded.model ELSE sessions.model END,
                     parent_id = CASE WHEN excluded.parent_id != '' THEN excluded.parent_id ELSE sessions.parent_id END,
                     started_at = CASE WHEN sessions.started_at = '' THEN excluded.started_at ELSE sessions.started_at END,
                     updated_at = CASE WHEN excluded.updated_at >= sessions.updated_at THEN excluded.updated_at ELSE sessions.updated_at END,
                     meta_json = CASE WHEN excluded.meta_json != '{}' THEN excluded.meta_json ELSE sessions.meta_json END""",
                (source, session_id, cwd, title, model, parent_id, started, updated, json.dumps(merged_meta, ensure_ascii=False)),
            )

    def next_seq(self, session_id: str, source: str = "btr") -> int:
        row = self.conn.execute("SELECT MAX(seq) AS m FROM events WHERE source = ? AND session_id = ?", (source, session_id)).fetchone()
        return 0 if row is None or row["m"] is None else int(row["m"]) + 1

    def append_event(
        self, session_id: str, seq: int, *, source: str, event_type: str,
        role: str = "", content: str = "", payload: dict[str, Any] | None = None, ts: str = "",
    ) -> int | None:
        ts_val = normalize_utc_iso(ts) if ts else utc_now_iso()
        with self._write_tx():
            cur = self.conn.execute(
                "INSERT OR IGNORE INTO events(session_id, seq, ts, source, event_type, role, content, payload_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (session_id, seq, ts_val, source, event_type, role, content, json.dumps(payload or {}, ensure_ascii=False)),
            )
            self.conn.execute("UPDATE sessions SET updated_at = ? WHERE source = ? AND session_id = ? AND updated_at < ?", (ts_val, source, session_id, ts_val))
            return cur.lastrowid if cur.rowcount > 0 else None

    def append_live_event(
        self, session_id: str, *, source: str = "btr", event_type: str,
        role: str = "", content: str = "", payload: dict[str, Any] | None = None, ts: str = "",
    ) -> tuple[int, int]:
        ts_val = normalize_utc_iso(ts) if ts else utc_now_iso()
        with self._write_tx():
            seq = int(self.conn.execute("SELECT COALESCE(MAX(seq), -1) + 1 FROM events WHERE source = ? AND session_id = ?", (source, session_id)).fetchone()[0])
            cur = self.conn.execute(
                "INSERT INTO events(session_id, seq, ts, source, event_type, role, content, payload_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (session_id, seq, ts_val, source, event_type, role, content, json.dumps(payload or {}, ensure_ascii=False)),
            )
            self.conn.execute("UPDATE sessions SET updated_at = ? WHERE source = ? AND session_id = ? AND updated_at < ?", (ts_val, source, session_id, ts_val))
            return seq, int(cur.lastrowid or 0)

    def append_events_batch(self, records: Sequence[EventRecord | tuple[str, int, str, str, str, str, str, str]]) -> int:
        if not records:
            return 0
        rows = [
            (r[0], r[1], normalize_utc_iso(r[2]) if r[2] else "", r[3], r[4], r[5], r[6], r[7])
            for rec in records
            for r in (rec.to_row() if isinstance(rec, EventRecord) else rec,)
        ]
        with self._write_tx():
            cur = self.conn.executemany(
                "INSERT OR IGNORE INTO events(session_id, seq, ts, source, event_type, role, content, payload_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            return max(0, cur.rowcount)

    def replace_session_events(self, source: str, session_id: str, records: Sequence[EventRecord | tuple[str, int, str, str, str, str, str, str]]) -> int:
        rows = [
            (r[0], r[1], normalize_utc_iso(r[2]) if r[2] else "", r[3], r[4], r[5], r[6], r[7])
            for rec in records
            for r in (rec.to_row() if isinstance(rec, EventRecord) else rec,)
        ]
        with self._write_tx():
            self.conn.execute("DELETE FROM events WHERE source = ? AND session_id = ?", (source, session_id))
            if not rows:
                return 0
            cur = self.conn.executemany(
                "INSERT OR IGNORE INTO events(session_id, seq, ts, source, event_type, role, content, payload_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            return max(0, cur.rowcount)

    def get_checkpoint(self, source_path: str) -> ImportCheckpoint | None:
        row = self.conn.execute(
            "SELECT source_path, source, session_id, mtime_ns, file_size, byte_offset, line_count, header_sha, next_seq, skipped, updated_at "
            "FROM import_checkpoints WHERE source_path = ?",
            (source_path,),
        ).fetchone()
        if row is None:
            return None
        return ImportCheckpoint(
            source_path=str(row["source_path"]), source=str(row["source"]), session_id=str(row["session_id"]),
            mtime_ns=int(row["mtime_ns"]), file_size=int(row["file_size"]), byte_offset=int(row["byte_offset"]),
            line_count=int(row["line_count"]), header_sha=str(row["header_sha"]), next_seq=int(row["next_seq"]),
            skipped=bool(row["skipped"]), updated_at=str(row["updated_at"]),
        )

    def set_checkpoint(
        self, source_path: str, *, source: str, session_id: str, mtime_ns: int, file_size: int,
        byte_offset: int, line_count: int, header_sha: str, next_seq: int, skipped: bool = False,
    ) -> None:
        with self._write_tx():
            self.conn.execute(
                """INSERT INTO import_checkpoints(source_path, source, session_id, mtime_ns, file_size, byte_offset, line_count, header_sha, next_seq, skipped, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(source_path) DO UPDATE SET
                     source=excluded.source, session_id=excluded.session_id, mtime_ns=excluded.mtime_ns,
                     file_size=excluded.file_size, byte_offset=excluded.byte_offset, line_count=excluded.line_count,
                     header_sha=excluded.header_sha, next_seq=excluded.next_seq, skipped=excluded.skipped, updated_at=excluded.updated_at""",
                (source_path, source, session_id, mtime_ns, file_size, byte_offset, line_count, header_sha, next_seq, int(skipped), utc_now_iso()),
            )

    def known_provider_session_ids(self) -> set[str]:
        ids: set[str] = set()
        for r in self.conn.execute("SELECT meta_json FROM sessions WHERE source = 'btr'").fetchall():
            with contextlib.suppress(ValueError):
                if isinstance(data := json.loads(r["meta_json"] or "{}"), dict) and isinstance(raw_ids := data.get("provider_session_ids"), list):
                    ids.update(str(cid) for cid in raw_ids if cid)
        return ids

    def get_session(self, session_id: str, *, source: str = "btr") -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT source, session_id, cwd, title, model, parent_id, started_at, updated_at, meta_json "
            "FROM sessions WHERE source = ? AND session_id = ?",
            (source, session_id),
        ).fetchone()
        return dict(row) if row is not None else None

    def _upsert_dream_in_tx(
        self, dream_row_id: str, *, kind: str | None = None, scope: str | None = None,
        title: str | None = None, content: str | None = None, status: str | None = None,
        dream_id: str = "", payload: Mapping[str, Any] | None = None, merge_payload: bool = False,
        links: Sequence[Mapping[str, Any]] | None = None, evidence: Sequence[Mapping[str, Any]] | None = None, ts: str = "",
    ) -> dict[str, Any]:
        row_id = validate_dream_id(dream_row_id)
        now = normalize_utc_iso(ts) if ts else utc_now_iso()
        ex = self.conn.execute("SELECT kind, scope, title, content, status, dream_id, created_at, payload_json FROM dreams WHERE id = ?", (row_id,)).fetchone()
        final_kind = (kind.strip() or "note") if kind is not None else (str(ex["kind"]) if ex else "note")
        final_scope = normalize_dream_scope(scope) if scope is not None else (str(ex["scope"]) if ex else "")
        final_title = title if title is not None else (str(ex["title"]) if ex else "")
        final_content = content if content is not None else (str(ex["content"]) if ex else "")
        final_status = validate_dream_status(status) if status is not None else (str(ex["status"]) if ex else "active")
        final_dream_id = dream_id.strip() or (str(ex["dream_id"]) if ex else "")
        created_at = str(ex["created_at"]) if ex else now
        merged_payload = _build_dream_payload(str(ex["payload_json"]) if ex else None, payload=payload, merge_payload=merge_payload, links=links, evidence=evidence)
        self.conn.execute(
            """INSERT INTO dreams(id, kind, scope, title, content, status, dream_id, created_at, updated_at, payload_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET
                 kind=excluded.kind, scope=excluded.scope, title=excluded.title, content=excluded.content,
                 status=excluded.status, dream_id=excluded.dream_id, updated_at=excluded.updated_at, payload_json=excluded.payload_json""",
            (row_id, final_kind, final_scope, final_title, final_content, final_status, final_dream_id, created_at, now, json.dumps(merged_payload, ensure_ascii=False)),
        )
        return {"id": row_id, "kind": final_kind, "scope": final_scope, "title": final_title, "content": final_content, "status": final_status, "dream_id": final_dream_id, "created_at": created_at, "updated_at": now, "payload": merged_payload}

    def _archive_dream_in_tx(self, dream_row_id: str, *, dream_id: str = "", status: str = "archived", reason: str = "", ts: str = "") -> bool:
        row_id, final_status, now = validate_dream_id(dream_row_id), validate_dream_status(status), normalize_utc_iso(ts) if ts else utc_now_iso()
        ex = self.conn.execute("SELECT dream_id, payload_json FROM dreams WHERE id = ?", (row_id,)).fetchone()
        if ex is None:
            return False
        payload_json = str(ex["payload_json"] or "{}")
        if reason.strip():
            data: dict[str, Any] = {}
            with contextlib.suppress(ValueError):
                if isinstance(loaded := json.loads(payload_json), dict):
                    data = loaded
            data["archive_reason"] = reason.strip()
            payload_json = json.dumps(data, ensure_ascii=False)
        self.conn.execute("UPDATE dreams SET status = ?, dream_id = ?, updated_at = ?, payload_json = ? WHERE id = ?", (final_status, dream_id.strip() or str(ex["dream_id"]), now, payload_json, row_id))
        return True

    def upsert_dream(self, dream_row_id: str, **kwargs: Any) -> dict[str, Any]:
        with self._write_tx():
            return self._upsert_dream_in_tx(dream_row_id, **kwargs)

    def archive_dream(self, dream_row_id: str, **kwargs: Any) -> bool:
        with self._write_tx():
            return self._archive_dream_in_tx(dream_row_id, **kwargs)

    def apply_dream_ops(self, ops: Sequence[Mapping[str, Any]], *, default_dream_id: str = "", skip_invalid: bool = False) -> dict[str, Any]:
        validated: list[tuple[int, str, dict[str, Any]]] = []
        op_errors: list[str] = []

        def _fail(msg: str) -> None:
            if skip_invalid:
                op_errors.append(msg)
            else:
                raise ValueError(msg)

        for idx, raw in enumerate(ops):
            if not isinstance(raw, Mapping):
                _fail(f"op[{idx}] must be a JSON object")
                continue
            op_name = str(raw.get("op") or "").strip().lower()
            if op_name not in ("put", "artifact", "archive"):
                _fail(f"op[{idx}] has unsupported op {op_name!r} (expected: put, artifact, archive)")
                continue
            try:
                row_id = validate_dream_id(str(raw.get("id") or ""))
                raw_st = raw.get("status")
                status_val = validate_dream_status(str(raw_st)) if raw_st is not None else ("archived" if op_name == "archive" else None)
            except ValueError as exc:
                _fail(f"op[{idx}]: {exc}")
                continue
            op_did = str(raw.get("dream_id") or default_dream_id or "").strip()
            if op_name == "archive":
                validated.append((idx, "archive", {"id": row_id, "dream_id": op_did, "status": status_val or "archived", "reason": str(raw.get("reason") or "")}))
                continue
            raw_p, raw_l, raw_e = raw.get("payload"), raw.get("links"), raw.get("evidence")
            if raw_p is not None and not isinstance(raw_p, Mapping):
                _fail(f"op[{idx}] payload must be a JSON object")
                continue
            if raw_l is not None and not isinstance(raw_l, list):
                _fail(f"op[{idx}] links must be a JSON array")
                continue
            if raw_e is not None and not isinstance(raw_e, list):
                _fail(f"op[{idx}] evidence must be a JSON array")
                continue
            raw_kind = raw.get("kind")
            validated.append((
                idx, "put", {
                    "id": row_id, "kind": str(raw_kind) if raw_kind is not None else ("artifact" if op_name == "artifact" else None),
                    "scope": str(raw["scope"]) if raw.get("scope") is not None else None,
                    "title": str(raw["title"]) if raw.get("title") is not None else None,
                    "content": str(raw["content"]) if raw.get("content") is not None else None,
                    "status": status_val, "dream_id": op_did, "payload": dict(raw_p) if raw_p is not None else None,
                    "merge_payload": bool(raw.get("merge_payload", False)),
                    "links": list(raw_l) if raw_l is not None else None, "evidence": list(raw_e) if raw_e is not None else None,
                },
            ))

        upserted = archived = 0
        missing_archive_ids: list[str] = []
        touched_ids: list[str] = []
        if validated:
            with self._write_tx():
                for idx, op_kind, spec in validated:
                    try:
                        if op_kind == "archive":
                            if self._archive_dream_in_tx(spec["id"], dream_id=spec["dream_id"], status=spec["status"], reason=spec["reason"]):
                                archived += 1
                                touched_ids.append(spec["id"])
                            else:
                                missing_archive_ids.append(spec["id"])
                        else:
                            self._upsert_dream_in_tx(spec["id"], **{k: v for k, v in spec.items() if k != "id"})
                            upserted += 1
                            touched_ids.append(spec["id"])
                    except ValueError as exc:
                        if not skip_invalid:
                            raise
                        op_errors.append(f"op[{idx}] ({spec['id']}): {exc}")
        return {"committed": upserted + archived, "upserted": upserted, "archived": archived, "ids": touched_ids, "missing_archive_ids": missing_archive_ids, "errors": op_errors}

    def reset_dreams(self) -> int:
        with self._write_tx():
            count = int(self.conn.execute("SELECT COUNT(*) FROM dreams").fetchone()[0])
            self.conn.execute("DELETE FROM dreams")
            return count

    def latest_dream_run(self, *, scope: str | None = None, completed_only: bool = True) -> dict[str, Any] | None:
        clauses, params = ["kind = 'run'"], []
        if scope is not None:
            clauses.append("scope = ?")
            params.append(normalize_dream_scope(scope))
        if completed_only:
            clauses.append("json_valid(payload_json) AND json_extract(payload_json, '$.status') = 'completed'")
        row = self.conn.execute(
            f"SELECT id, kind, scope, title, content, status, dream_id, created_at, updated_at, payload_json FROM dreams WHERE {' AND '.join(clauses)} ORDER BY updated_at DESC LIMIT 1",
            params,
        ).fetchone()
        if row is None:
            return None
        out = dict(row)
        out["payload"] = {}
        with contextlib.suppress(ValueError):
            if isinstance(parsed := json.loads(str(out.get("payload_json") or "{}")), dict):
                out["payload"] = parsed
        return out

    def latest_raw_event_ts(self, *, exclude_sources: Sequence[str] = (DREAM_MEMORY_SOURCE,)) -> str:
        if exclude_sources:
            row = self.conn.execute(f"SELECT MAX(NULLIF(ts, '')) AS max_ts FROM events WHERE source NOT IN ({','.join('?' for _ in exclude_sources)})", list(exclude_sources)).fetchone()
        else:
            row = self.conn.execute("SELECT MAX(NULLIF(ts, '')) AS max_ts FROM events").fetchone()
        return str(row["max_ts"] or "") if row is not None else ""

    def dream_status_summary(self) -> dict[str, Any]:
        groups = [
            {"status": str(r["status"]), "kind": str(r["kind"]), "count": int(r["n"])}
            for r in self.conn.execute("SELECT status, kind, COUNT(*) AS n FROM dreams GROUP BY status, kind ORDER BY status, n DESC").fetchall()
        ]
        last_run = self.latest_dream_run(completed_only=False)
        last_done = self.latest_dream_run(completed_only=True)
        wm = str(last_done.get("payload", {}).get("watermark_after") or "") if last_done else ""
        if wm:
            pending_ev = int(self.conn.execute("SELECT COUNT(*) FROM events WHERE source != ? AND ts > ?", (DREAM_MEMORY_SOURCE, wm)).fetchone()[0])
            pending_sess = int(self.conn.execute("SELECT COUNT(DISTINCT source || ':' || session_id) FROM events WHERE source != ? AND ts > ?", (DREAM_MEMORY_SOURCE, wm)).fetchone()[0])
        else:
            pending_ev = int(self.conn.execute("SELECT COUNT(*) FROM events WHERE source != ?", (DREAM_MEMORY_SOURCE,)).fetchone()[0])
            pending_sess = int(self.conn.execute("SELECT COUNT(*) FROM sessions WHERE source != ?", (DREAM_MEMORY_SOURCE,)).fetchone()[0])
        return {
            "db_path": str(self.db_path),
            "total_dreams": sum(int(g["count"]) for g in groups),
            "active_dreams": sum(int(g["count"]) for g in groups if g["status"] == "active" and g["kind"] != "run"),
            "groups": groups, "watermark": wm, "latest_raw_ts": self.latest_raw_event_ts(),
            "pending_raw_sessions": pending_sess, "pending_raw_events": pending_ev, "last_run": last_run,
        }
