"""Shared read-only SQLite query layer (`MemoryReadMixin`) and strictly authorizer-guarded `MemoryReader`."""
from __future__ import annotations

import json
import re
import sqlite3
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..config import memory_db_path
from .lineage import build_session_tree

DEFAULT_QUERY_TIMEOUT_S = 10.0
DREAM_MEMORY_SOURCE = "btr-dream"
DREAM_STATUSES: frozenset[str] = frozenset({"active", "superseded", "archived"})
_PROGRESS_HANDLER_STEP = 2_000
MAX_VALUE_BYTES = 16 * 1024 * 1024
_DENIED_SQL_FUNCTIONS: frozenset[str] = frozenset({"zeroblob", "randomblob"})
_RRF_K = 60.0
_READ_ONLY_ACTIONS: frozenset[int] = frozenset(
    {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
)


class MemoryQueryTimeoutError(sqlite3.OperationalError):
    """Raised when a read-only SQLite query exceeds its wall-clock timeout."""


def normalize_dream_scope(scope: str) -> str:
    s = scope.strip()
    return s.rstrip("/") if (s and s != "/" and s.endswith("/")) else s


def scope_matches_workdir(scope: str, workdir: str) -> bool:
    ns, nw = normalize_dream_scope(scope), normalize_dream_scope(workdir)
    return bool(ns and nw and (ns == nw or nw.startswith(ns + "/") or ns.startswith(nw + "/")))


def _safe_fts_query(raw: str) -> str:
    tokens = [t.strip() for t in re.split(r"\s+", raw.strip()) if t.strip()]
    return " ".join('"' + t.replace('"', '""') + '"' for t in tokens)


def _escape_like(s: str) -> str:
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    try:
        parsed = json.loads(str(raw or "{}"))
        return parsed if isinstance(parsed, dict) else {}
    except ValueError:
        return {}


class MemoryReadMixin:
    """Shared read-only queries inherited by both `MemoryReader` and `MemoryStore` (zero duplicated SQL)."""

    db_path: Path

    def _execute(self, sql: str, params: Sequence[Any] = (), *, timeout_s: float | None = None) -> list[sqlite3.Row]:
        raise NotImplementedError

    def _has_dreams_table(self) -> bool:
        return bool(self._execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'dreams' LIMIT 1"))

    def _has_dreams_fts(self) -> bool:
        return bool(self._execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'dreams_fts' LIMIT 1"))

    def describe(self, *, source: str | None = None) -> dict[str, Any]:
        tables = [
            {"name": r["name"], "type": r["type"], "sql": r["sql"]}
            for r in self._execute(
                "SELECT name, type, sql FROM sqlite_master WHERE type IN ('table', 'view') "
                "AND name NOT LIKE 'sqlite_%' AND name NOT LIKE 'events_fts_%' AND name NOT LIKE 'dreams_fts_%' ORDER BY name"
            )
        ]
        params: list[Any] = [source] if source else []
        where = " WHERE source = ?" if source else ""
        sess_count = self._execute(f"SELECT COUNT(*) FROM sessions{where}", params)[0][0]
        ev_stats = self._execute(f"SELECT COUNT(*) AS n, MIN(NULLIF(ts, '')) AS min_ts, MAX(NULLIF(ts, '')) AS max_ts FROM events{where}", params)[0]
        groups: list[dict[str, Any]] = []
        for g in self._execute(
            f"SELECT source, event_type, COUNT(*) AS event_count, COUNT(DISTINCT session_id) AS session_count "
            f"FROM events{where} GROUP BY source, event_type ORDER BY source, event_count DESC",
            params,
        ):
            keys: set[str] = set()
            for sr in self._execute(
                "SELECT payload_json FROM events WHERE source = ? AND event_type = ? AND payload_json != '{}' LIMIT 20",
                (g["source"], g["event_type"]),
            ):
                keys.update(_parse_json_dict(sr["payload_json"]).keys())
            groups.append({"source": g["source"], "event_type": g["event_type"], "event_count": g["event_count"], "session_count": g["session_count"], "payload_keys": sorted(keys)})

        dreams_count = dreams_active_count = 0
        dream_groups: list[dict[str, Any]] = []
        if self._has_dreams_table():
            dreams_count = int(self._execute("SELECT COUNT(*) FROM dreams")[0][0])
            dreams_active_count = int(self._execute("SELECT COUNT(*) FROM dreams WHERE status = 'active' AND kind != 'run'")[0][0])
            for dg in self._execute("SELECT status, kind, COUNT(*) AS dream_count FROM dreams GROUP BY status, kind ORDER BY status, dream_count DESC"):
                d_keys: set[str] = set()
                for sr in self._execute("SELECT payload_json FROM dreams WHERE status = ? AND kind = ? AND payload_json != '{}' LIMIT 20", (dg["status"], dg["kind"])):
                    d_keys.update(_parse_json_dict(sr["payload_json"]).keys())
                dream_groups.append({"status": dg["status"], "kind": dg["kind"], "dream_count": dg["dream_count"], "payload_keys": sorted(d_keys)})

        return {
            "db_path": str(self.db_path),
            "sessions_count": sess_count,
            "events_count": ev_stats["n"],
            "dreams_count": dreams_count,
            "dreams_active_count": dreams_active_count,
            "earliest_ts": ev_stats["min_ts"],
            "latest_ts": ev_stats["max_ts"],
            "tables": tables,
            "event_types": groups,
            "dream_types": dream_groups,
            "examples": [
                'mem search "migration error" --limit 10',
                'mem search "architecture decision" --in dream --limit 10',
                "mem dream",
                'mem query "SELECT session_id, source, title, updated_at FROM sessions ORDER BY updated_at DESC LIMIT 10"',
                'mem query "SELECT seq, event_type, role, content FROM events WHERE session_id = \'<ID>\' AND seq BETWEEN 0 AND 40 ORDER BY seq"',
                'mem query "SELECT id, kind, title, json_extract(j.value, \'$.rel\') AS rel, json_extract(j.value, \'$.to\') AS target FROM dreams, json_each(dreams.payload_json, \'$.links\') AS j WHERE status = \'active\'"',
            ],
        }

    def _search_raw(self, fts_query: str, *, source: str | None, session_id: str | None, event_type: str | None, limit: int) -> list[dict[str, Any]]:
        clauses: list[str] = ["events_fts MATCH ?"]
        params: list[Any] = [fts_query]
        if source:
            clauses.append("e.source = ?")
            params.append(source)
        elif session_id is None:
            clauses.append("e.source != ?")
            params.append(DREAM_MEMORY_SOURCE)
        if session_id:
            clauses.append("e.session_id = ?")
            params.append(session_id)
        if event_type:
            clauses.append("e.event_type = ?")
            params.append(event_type)
        params.append(int(limit))
        rows = self._execute(
            "SELECT e.session_id, e.source, e.seq, e.ts, e.event_type, e.role, "
            "COALESCE(s.title, '') AS title, COALESCE(s.cwd, '') AS cwd, "
            "bm25(events_fts) AS rank, snippet(events_fts, 0, '[', ']', '...', 24) AS snippet "
            "FROM events_fts JOIN events e ON e.id = events_fts.rowid "
            "LEFT JOIN sessions s ON s.source = e.source AND s.session_id = e.session_id "
            f"WHERE {' AND '.join(clauses)} ORDER BY rank LIMIT ?",
            params,
        )
        return [{**dict(r), "layer": "raw", "rank": round(float(r["rank"]), 4)} for r in rows]

    def _search_dreams(self, fts_query: str, *, kind: str | None, scope: str | None, status: str, limit: int) -> list[dict[str, Any]]:
        if not self._has_dreams_table() or not self._has_dreams_fts():
            return []
        clauses: list[str] = ["dreams_fts MATCH ?"]
        params: list[Any] = [fts_query]
        if status != "all":
            clauses.append("d.status = ?")
            params.append(status)
        if kind:
            clauses.append("d.kind = ?")
            params.append(kind)
        else:
            clauses.append("d.kind != 'run'")
        if scope is not None:
            clauses.append("d.scope = ?")
            params.append(normalize_dream_scope(scope))
        params.append(int(limit))
        rows = self._execute(
            "SELECT d.id, d.kind, d.scope, d.title, d.status, d.dream_id, d.created_at, d.updated_at, "
            "bm25(dreams_fts) AS rank, snippet(dreams_fts, 1, '[', ']', '...', 24) AS c_s, "
            "snippet(dreams_fts, 0, '[', ']', '...', 16) AS t_s, snippet(dreams_fts, 4, '[', ']', '...', 18) AS p_s "
            f"FROM dreams_fts JOIN dreams d ON d.rowid = dreams_fts.rowid WHERE {' AND '.join(clauses)} ORDER BY rank LIMIT ?",
            params,
        )
        hits: list[dict[str, Any]] = []
        for r in rows:
            cs, ts, ps = str(r["c_s"] or "").strip(), str(r["t_s"] or "").strip(), str(r["p_s"] or "").strip()
            snippet = cs if "[" in cs else (ts if "[" in ts else (cs or (ps if "[" in ps else str(r["title"] or ""))))
            hits.append(
                {
                    "layer": "dream", "id": r["id"], "kind": r["kind"], "scope": r["scope"], "status": r["status"],
                    "dream_id": r["dream_id"], "title": r["title"], "created_at": r["created_at"],
                    "updated_at": r["updated_at"], "rank": round(float(r["rank"]), 4), "snippet": snippet,
                }
            )
        return hits

    def search(
        self, query: str, *, source: str | None = None, session_id: str | None = None,
        event_type: str | None = None, layer: str = "all", scope: str | None = None,
        status: str = "active", limit: int = 20,
    ) -> dict[str, Any]:
        if limit < 1:
            raise ValueError(f"search limit must be >= 1, got {limit}")
        eff_layer = layer.strip().lower()
        if eff_layer not in ("all", "raw", "dream"):
            raise ValueError(f"invalid search layer {layer!r} (expected: all, raw, dream)")
        norm_status = status.strip().lower()
        if norm_status != "all" and norm_status not in DREAM_STATUSES:
            raise ValueError(f"invalid dream status filter {status!r}")
        if eff_layer == "all" and (source is not None or session_id is not None):
            eff_layer = "raw"
        if eff_layer == "all" and scope is not None:
            eff_layer = "dream"
        used_query = query.replace("\x00", "").strip()
        if not used_query:
            return {"query": query, "used_query": "", "layer": eff_layer, "hits": []}

        def _exec_layer(q: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            d_hits = self._search_dreams(q, kind=event_type, scope=scope, status=norm_status, limit=limit) if eff_layer in ("all", "dream") else []
            r_hits = self._search_raw(q, source=source, session_id=session_id, event_type=event_type, limit=limit) if eff_layer in ("all", "raw") else []
            return d_hits, r_hits

        try:
            dream_hits, raw_hits = _exec_layer(used_query)
        except sqlite3.OperationalError:
            if not (fallback := _safe_fts_query(used_query)):
                raise
            used_query = fallback
            dream_hits, raw_hits = _exec_layer(used_query)

        if eff_layer == "raw":
            hits = raw_hits[:limit]
        elif eff_layer == "dream":
            hits = dream_hits[:limit]
        else:
            fused = [(-1.0 / (_RRF_K + i + 1), 0, {**item, "rrf_score": round(1.0 / (_RRF_K + i + 1), 6)}) for i, item in enumerate(dream_hits)]
            fused += [(-1.0 / (_RRF_K + i + 1), 1, {**item, "rrf_score": round(1.0 / (_RRF_K + i + 1), 6)}) for i, item in enumerate(raw_hits)]
            fused.sort(key=lambda tup: (tup[0], tup[1]))
            hits = [item for _, _, item in fused[:limit]]
        return {"query": query, "used_query": used_query, "layer": eff_layer, "hits": hits}

    def dream_list(
        self, *, scope: str | None = None, kind: str | None = None, status: str = "active",
        include_runs: bool = False, include_global: bool = False, limit: int = 50,
    ) -> dict[str, Any]:
        if limit < 0:
            raise ValueError(f"limit must be >= 0, got {limit}")
        norm_status = status.strip().lower()
        if norm_status != "all" and norm_status not in DREAM_STATUSES:
            raise ValueError(f"invalid dream status {status!r}")
        if not self._has_dreams_table():
            return {"dreams": [], "count": 0, "truncated": False}
        clauses: list[str] = []
        params: list[Any] = []
        if norm_status != "all":
            clauses.append("status = ?")
            params.append(norm_status)
        if kind:
            clauses.append("kind = ?")
            params.append(kind.strip())
        elif not include_runs:
            clauses.append("kind != 'run'")
        if scope is not None:
            ns = normalize_dream_scope(scope)
            clauses.append("(scope = ? OR scope = '')" if (include_global and ns) else "scope = ?")
            params.append(ns)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT id, kind, scope, title, content, status, dream_id, created_at, updated_at, payload_json FROM dreams{where} ORDER BY updated_at DESC"
        if limit > 0:
            raw_rows = self._execute(sql + " LIMIT ?", [*params, limit + 1])
            truncated, rows = len(raw_rows) > limit, raw_rows[:limit]
        else:
            truncated, rows = False, self._execute(sql, params)
        items: list[dict[str, Any]] = []
        for r in rows:
            p = _parse_json_dict(r["payload_json"])
            preview = re.sub(r"\s+", " ", str(r["content"] or "")).strip()
            items.append(
                {
                    "id": str(r["id"]), "kind": str(r["kind"]), "scope": str(r["scope"]), "title": str(r["title"]),
                    "status": str(r["status"]), "dream_id": str(r["dream_id"]), "created_at": str(r["created_at"]),
                    "updated_at": str(r["updated_at"]),
                    "content_preview": preview if len(preview) <= 160 else preview[:157] + "...",
                    "tags": [str(t) for t in raw_tags] if isinstance(raw_tags := p.get("tags"), list) else [],
                    "links_count": len(p["links"]) if isinstance(p.get("links"), list) else 0,
                    "evidence_count": len(p["evidence"]) if isinstance(p.get("evidence"), list) else 0,
                    "artifact_path": str(p.get("path") or ""),
                }
            )
        return {"dreams": items, "count": len(items), "truncated": truncated}

    def dream_get(self, dream_row_id: str) -> dict[str, Any]:
        qid = dream_row_id.strip()
        if not qid:
            raise ValueError("dream id cannot be empty")
        if not self._has_dreams_table():
            raise ValueError(f"dream {dream_row_id!r} not found")
        cols = "id, kind, scope, title, content, status, dream_id, created_at, updated_at, payload_json"
        rows = self._execute(f"SELECT {cols} FROM dreams WHERE id = ?", (qid,))
        if not rows:
            rows = self._execute(f"SELECT {cols} FROM dreams WHERE id LIKE ? ESCAPE '\\' ORDER BY updated_at DESC LIMIT 10", (f"{_escape_like(qid)}%",))
        if not rows:
            raise ValueError(f"dream {dream_row_id!r} not found")
        if len(rows) > 1:
            raise ValueError(f"ambiguous dream id {dream_row_id!r} (pass full ID): {', '.join(str(r['id']) for r in rows[:5])}")
        r = rows[0]
        p = _parse_json_dict(r["payload_json"])
        artifact = {k: p[k] for k in ("path", "sha256", "size_bytes", "media_type", "source_name") if k in p}
        reserved = {"links", "evidence", "tags", *artifact}
        inbound_rows = self._execute(
            "SELECT d.id, d.kind, d.title, d.status, json_extract(j.value, '$.rel') AS rel, json_extract(j.value, '$.note') AS note "
            "FROM dreams AS d, json_each(d.payload_json, '$.links') AS j "
            "WHERE json_valid(d.payload_json) AND json_type(d.payload_json, '$.links') = 'array' AND json_extract(j.value, '$.to') = ? "
            "ORDER BY d.updated_at DESC LIMIT 50",
            (str(r["id"]),),
        )
        return {
            "id": str(r["id"]), "kind": str(r["kind"]), "scope": str(r["scope"]), "title": str(r["title"]),
            "content": str(r["content"]), "status": str(r["status"]), "dream_id": str(r["dream_id"]),
            "created_at": str(r["created_at"]), "updated_at": str(r["updated_at"]),
            "tags": p["tags"] if isinstance(p.get("tags"), list) else [],
            "links": p["links"] if isinstance(p.get("links"), list) else [],
            "inbound_links": [{"from": str(ir["id"]), "kind": str(ir["kind"]), "title": str(ir["title"]), "status": str(ir["status"]), "rel": str(ir["rel"] or ""), "note": str(ir["note"] or "")} for ir in inbound_rows],
            "evidence": p["evidence"] if isinstance(p.get("evidence"), list) else [],
            "artifact": artifact or None,
            "extra_payload": {k: v for k, v in p.items() if k not in reserved},
            "payload": p,
        }

    def active_dream_counts(self, *, workdir: str | None = None) -> tuple[int, int]:
        if not self._has_dreams_table():
            return (0, 0)
        rows = self._execute("SELECT scope, COUNT(*) AS n FROM dreams WHERE status = 'active' AND kind != 'run' GROUP BY scope")
        total = scoped = 0
        norm_wd = normalize_dream_scope(workdir) if workdir else ""
        for r in rows:
            n = int(r["n"])
            total += n
            if norm_wd and scope_matches_workdir(str(r["scope"] or ""), norm_wd):
                scoped += n
        return total, scoped

    def session_events(
        self, session_id: str, *, source: str | None = None, tail: int | None = None,
        user_only: bool = False, limit: int = 200, max_chars: int = 0,
    ) -> dict[str, Any]:
        if limit < 0 or max_chars < 0 or (tail is not None and tail < 1):
            raise ValueError("invalid limit/tail/max_chars argument")
        qid = session_id.strip()
        if not qid:
            raise ValueError("session_id cannot be empty")
        src_clause = " AND source = ?" if source else ""
        cols = "source, session_id, cwd, title, model, parent_id, started_at, updated_at"
        sess_rows = self._execute(f"SELECT {cols} FROM sessions WHERE session_id = ?{src_clause} ORDER BY updated_at DESC", [qid, *([source] if source else [])])
        if not sess_rows:
            sess_rows = self._execute(f"SELECT {cols} FROM sessions WHERE session_id LIKE ? ESCAPE '\\'{src_clause} ORDER BY updated_at DESC LIMIT 10", [f"{_escape_like(qid)}%", *([source] if source else [])])
        if not sess_rows:
            raise ValueError(f"session {session_id!r} not found" + (f" in source {source!r}" if source else ""))
        if len(sess_rows) > 1:
            raise ValueError(f"ambiguous session {session_id!r} (pass --source or full ID): {', '.join(f'{r['session_id']}[{r['source']}]' for r in sess_rows[:5])}")
        sess = dict(sess_rows[0])
        where_sql = "source = ? AND session_id = ?" + (" AND event_type = 'user'" if user_only else "")
        ev_params: list[Any] = [sess["source"], sess["session_id"]]
        if tail is not None:
            eff = min(tail, limit) if limit > 0 else tail
            raw_rows = self._execute(f"SELECT seq, ts, event_type, role, content FROM events WHERE {where_sql} ORDER BY seq DESC LIMIT ?", [*ev_params, eff + 1])
            truncated, rows = len(raw_rows) > eff, list(reversed(raw_rows[:eff]))
        elif limit > 0:
            raw_rows = self._execute(f"SELECT seq, ts, event_type, role, content FROM events WHERE {where_sql} ORDER BY seq ASC LIMIT ?", [*ev_params, limit + 1])
            truncated, rows = len(raw_rows) > limit, raw_rows[:limit]
        else:
            truncated, rows = False, self._execute(f"SELECT seq, ts, event_type, role, content FROM events WHERE {where_sql} ORDER BY seq ASC", ev_params)
        events = []
        for r in rows:
            content = str(r["content"] or "")
            if max_chars > 0 and len(content) > max_chars:
                content = content[:max_chars] + f"…[{len(content) - max_chars} chars truncated]"
            events.append({"seq": int(r["seq"]), "ts": str(r["ts"] or ""), "event_type": str(r["event_type"] or ""), "role": str(r["role"] or ""), "content": content})
        return {"session": sess, "events": events, "event_count": len(events), "truncated": truncated}

    def list_sessions(self, *, source: str | None = "btr", limit: int = 20) -> list[dict[str, Any]]:
        lim = max(1, int(limit))
        cols = "source, session_id, cwd, title, model, parent_id, started_at, updated_at"
        rows = (
            self._execute(f"SELECT {cols} FROM sessions ORDER BY updated_at DESC LIMIT ?", (lim,))
            if source is None
            else self._execute(f"SELECT {cols} FROM sessions WHERE source = ? ORDER BY updated_at DESC LIMIT ?", (source, lim))
        )
        return [dict(r) for r in rows]

    def find_latest_session_for_cwd(self, cwd: str, *, source: str = "btr") -> str | None:
        rows = self._execute("SELECT session_id FROM sessions WHERE source = ? AND cwd = ? ORDER BY updated_at DESC LIMIT 1", (source, cwd))
        return str(rows[0]["session_id"]) if rows else None

    def list_related_sessions(self, session_id: str, *, parent_id: str = "", source: str = "btr", limit: int = 20) -> dict[str, list[dict[str, Any]]]:
        lim = max(1, int(limit))
        kids = self._execute("SELECT session_id, title, updated_at FROM sessions WHERE source = ? AND parent_id = ? ORDER BY updated_at DESC LIMIT ?", (source, session_id, lim))
        sibs = (
            self._execute("SELECT session_id, title, updated_at FROM sessions WHERE source = ? AND parent_id = ? AND session_id != ? ORDER BY updated_at DESC LIMIT ?", (source, parent_id, session_id, lim))
            if parent_id
            else []
        )
        return {"children": [dict(r) for r in kids], "siblings": [dict(r) for r in sibs]}

    def resolve_session_id(self, query: str, *, source: str | None = "btr") -> str:
        clean = query.strip()
        if not clean:
            raise ValueError("session_id cannot be empty")
        src_clause = " AND source = ?" if source else ""
        src_tail = [source] if source else []
        rows = self._execute(f"SELECT session_id FROM sessions WHERE session_id = ?{src_clause} ORDER BY updated_at DESC", [clean, *src_tail])
        if not rows:
            esc = _escape_like(clean)
            for pat in (f"{esc}%", f"%{esc}"):
                rows = self._execute(f"SELECT session_id FROM sessions WHERE session_id LIKE ? ESCAPE '\\'{src_clause} ORDER BY updated_at DESC LIMIT 10", [pat, *src_tail])
                if rows:
                    break
        if not rows:
            raise ValueError(f"session {query!r} not found" + (f" in source {source!r}" if source else ""))
        uniq = list(dict.fromkeys(str(r["session_id"]) for r in rows))
        if len(uniq) > 1:
            raise ValueError(f"ambiguous session {query!r}; matches: {', '.join(uniq[:5])}")
        return uniq[0]

    def session_tree(self, session_id: str | None = None, *, source: str = "btr", limit: int = 200) -> dict[str, Any]:
        return build_session_tree(lambda sql, params: self._execute(sql, tuple(params)), session_id=session_id, source=source, limit=limit)

    def latest_merge_applied_tree(self, target_session_id: str, branch_session_id: str, *, source: str = "btr") -> str:
        rows = self._execute(
            "SELECT payload_json FROM events WHERE source = ? AND session_id = ? AND event_type = 'session_merge' ORDER BY id DESC LIMIT 32",
            (source, target_session_id),
        )
        for row in rows:
            p = _parse_json_dict(row["payload_json"])
            if str(p.get("branch_session_id") or "") == branch_session_id and (tree := str(p.get("applied_tree") or "").strip()):
                return tree
        return ""

    def stats(self) -> tuple[int, int]:
        return int(self._execute("SELECT COUNT(*) FROM sessions")[0][0]), int(self._execute("SELECT COUNT(*) FROM events")[0][0])


class MemoryReader(MemoryReadMixin):
    """Strictly read-only SQLite interface guarded by `conn.set_authorizer()` for `mem`."""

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
        self.conn = sqlite3.connect(f"{self.db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA query_only = ON")
        self.conn.execute("PRAGMA busy_timeout = 5000")
        if callable(setlimit := getattr(self.conn, "setlimit", None)) and isinstance(length_lim := getattr(sqlite3, "SQLITE_LIMIT_LENGTH", None), int):
            setlimit(length_lim, MAX_VALUE_BYTES)
        self._in_select_statement = False
        self.conn.set_authorizer(self._authorize)

    def _authorize(self, action: int, arg1: str | None, arg2: str | None, _db: str | None, _src: str | None) -> int:
        if action == sqlite3.SQLITE_SELECT:
            self._in_select_statement = True
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION:
            return sqlite3.SQLITE_DENY if (arg2 or "").lower() in _DENIED_SQL_FUNCTIONS else sqlite3.SQLITE_OK
        if action in _READ_ONLY_ACTIONS:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_PRAGMA and self._in_select_statement and arg1 == "data_version" and arg2 is None:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    def _run_with_timeout(
        self, sql: str, params: Sequence[Any] = (), *, timeout_s: float | None = None, limit: int | None = None
    ) -> tuple[list[str], list[sqlite3.Row], bool]:
        effective = self.default_timeout_s if timeout_s is None else float(timeout_s)
        if effective <= 0:
            raise ValueError(f"timeout_s must be > 0, got {effective}")
        deadline, timed_out = time.monotonic() + effective, False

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
                return columns, fetched[:limit], len(fetched) > limit
            return columns, cur.fetchall(), False
        except sqlite3.OperationalError as exc:
            if timed_out or "interrupted" in str(exc).lower():
                raise MemoryQueryTimeoutError(f"query timed out after {effective:g}s") from None
            raise
        finally:
            self.conn.set_progress_handler(None, 0)

    def _execute(self, sql: str, params: Sequence[Any] = (), *, timeout_s: float | None = None) -> list[sqlite3.Row]:
        _, rows, _ = self._run_with_timeout(sql, params, timeout_s=timeout_s)
        return rows

    def query(self, sql: str, *, limit: int = 200, timeout_s: float | None = None) -> dict[str, Any]:
        if limit < 0:
            raise ValueError(f"query limit must be >= 0, got {limit}")
        columns, rows, truncated = self._run_with_timeout(sql, timeout_s=timeout_s, limit=limit)
        return {"columns": columns, "rows": [list(r) for r in rows], "row_count": len(rows), "truncated": truncated}

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> MemoryReader:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
