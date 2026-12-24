"""Strictly read-only SQLite interface guarded by `conn.set_authorizer()` for `mem`."""
from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from ..config import memory_db_path
from .lineage import build_session_tree
from .store import DREAM_MEMORY_SOURCE, DREAM_STATUSES, normalize_dream_scope, scope_matches_workdir

DEFAULT_QUERY_TIMEOUT_S = 10.0
_PROGRESS_HANDLER_STEP = 2_000
MAX_VALUE_BYTES = 16 * 1024 * 1024  # 16 MiB cap blocking zeroblob / exponential string-doubling OOM
_DENIED_SQL_FUNCTIONS: frozenset[str] = frozenset({"zeroblob", "randomblob"})
_RRF_K = 60.0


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

    def _has_dreams_table(self) -> bool:
        rows = self._execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'dreams' LIMIT 1")
        return bool(rows)

    def _has_dreams_fts(self) -> bool:
        rows = self._execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'dreams_fts' LIMIT 1")
        return bool(rows)

    def describe(self, *, source: str | None = None) -> dict[str, Any]:
        tables = [
            {"name": r["name"], "type": r["type"], "sql": r["sql"]}
            for r in self._execute(
                "SELECT name, type, sql FROM sqlite_master "
                "WHERE type IN ('table', 'view') "
                "AND name NOT LIKE 'sqlite_%' "
                "AND name NOT LIKE 'events_fts_%' "
                "AND name NOT LIKE 'dreams_fts_%' "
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

        dreams_count = 0
        dreams_active_count = 0
        dream_groups: list[dict[str, Any]] = []
        if self._has_dreams_table():
            dreams_count = int(self._execute("SELECT COUNT(*) FROM dreams")[0][0])
            dreams_active_count = int(
                self._execute("SELECT COUNT(*) FROM dreams WHERE status = 'active' AND kind != 'run'")[0][0]
            )
            d_raw = self._execute(
                """
                SELECT status, kind, COUNT(*) AS dream_count
                FROM dreams
                GROUP BY status, kind
                ORDER BY status, dream_count DESC
                """
            )
            for dg in d_raw:
                d_samples = self._execute(
                    "SELECT payload_json FROM dreams WHERE status = ? AND kind = ? "
                    "ORDER BY updated_at DESC LIMIT 25",
                    (dg["status"], dg["kind"]),
                )
                d_keys: set[str] = set()
                for sr in d_samples:
                    try:
                        obj = json.loads(sr["payload_json"] or "{}")
                        if isinstance(obj, dict):
                            d_keys.update(str(k) for k in obj)
                    except ValueError:
                        pass
                dream_groups.append({
                    "status": dg["status"],
                    "kind": dg["kind"],
                    "dream_count": dg["dream_count"],
                    "payload_keys": sorted(d_keys),
                })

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

    def _search_raw(
        self,
        fts_query: str,
        *,
        source: str | None,
        session_id: str | None,
        event_type: str | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        clauses = ["events_fts MATCH ?"]
        params: list[Any] = [fts_query]
        if source:
            clauses.append("e.source = ?")
            params.append(source)
        elif session_id is None:
            # Exclude internal dream session transcripts from default raw search so dream SQL dumps
            # don't duplicate raw hits; explicit --source btr-dream or --session <id> still queries them.
            clauses.append("e.source != ?")
            params.append(DREAM_MEMORY_SOURCE)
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
        rows = self._execute(sql, params)
        return [
            {
                "layer": "raw",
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

    def _search_dreams(
        self,
        fts_query: str,
        *,
        kind: str | None,
        scope: str | None,
        status: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        if not self._has_dreams_table() or not self._has_dreams_fts():
            return []
        clauses = ["dreams_fts MATCH ?"]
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
        sql = f"""
            SELECT
                d.id,
                d.kind,
                d.scope,
                d.title,
                d.status,
                d.dream_id,
                d.created_at,
                d.updated_at,
                bm25(dreams_fts) AS rank,
                snippet(dreams_fts, 1, '[', ']', '...', 24) AS content_snippet,
                snippet(dreams_fts, 0, '[', ']', '...', 16) AS title_snippet,
                snippet(dreams_fts, 4, '[', ']', '...', 18) AS payload_snippet
            FROM dreams_fts
            JOIN dreams d ON d.rowid = dreams_fts.rowid
            WHERE {' AND '.join(clauses)}
            ORDER BY rank
            LIMIT ?
        """
        rows = self._execute(sql, params)
        hits: list[dict[str, Any]] = []
        for r in rows:
            c_snip = str(r["content_snippet"] or "").strip()
            t_snip = str(r["title_snippet"] or "").strip()
            p_snip = str(r["payload_snippet"] or "").strip()
            if "[" in c_snip:
                snippet = c_snip
            elif "[" in t_snip:
                snippet = t_snip
            elif c_snip:
                snippet = c_snip
            elif "[" in p_snip:
                snippet = p_snip
            else:
                snippet = str(r["title"] or "")
            hits.append(
                {
                    "layer": "dream",
                    "id": r["id"],
                    "kind": r["kind"],
                    "scope": r["scope"],
                    "status": r["status"],
                    "dream_id": r["dream_id"],
                    "title": r["title"],
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                    "rank": round(float(r["rank"]), 4),
                    "snippet": snippet,
                }
            )
        return hits

    def search(
        self,
        query: str,
        *,
        source: str | None = None,
        session_id: str | None = None,
        event_type: str | None = None,
        layer: str = "all",
        scope: str | None = None,
        status: str = "active",
        limit: int = 20,
    ) -> dict[str, Any]:
        if limit < 1:
            raise ValueError(f"search limit must be >= 1, got {limit}")
        norm_layer = layer.strip().lower()
        if norm_layer not in ("all", "raw", "dream"):
            raise ValueError(f"invalid search layer {layer!r} (expected: all, raw, dream)")
        norm_status = status.strip().lower()
        if norm_status != "all" and norm_status not in DREAM_STATUSES:
            allowed = ", ".join((*sorted(DREAM_STATUSES), "all"))
            raise ValueError(f"invalid dream status filter {status!r} (expected: {allowed})")

        # When raw-only filters (--source or --session) accompany default --in all, narrow to raw
        # so unrelated dream hits aren't mixed in.
        effective_layer = norm_layer
        if effective_layer == "all" and (source is not None or session_id is not None):
            effective_layer = "raw"
        if effective_layer == "all" and scope is not None:
            effective_layer = "dream"

        used_query = query.replace("\x00", "").strip()
        if not used_query:
            return {"query": query, "used_query": "", "layer": effective_layer, "hits": []}

        def _exec_layer(q: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            d_hits: list[dict[str, Any]] = []
            r_hits: list[dict[str, Any]] = []
            if effective_layer in ("all", "dream"):
                d_hits = self._search_dreams(
                    q,
                    kind=event_type,
                    scope=scope,
                    status=norm_status,
                    limit=limit,
                )
            if effective_layer in ("all", "raw"):
                r_hits = self._search_raw(
                    q,
                    source=source,
                    session_id=session_id,
                    event_type=event_type,
                    limit=limit,
                )
            return d_hits, r_hits

        try:
            dream_hits, raw_hits = _exec_layer(used_query)
        except sqlite3.OperationalError:
            fallback = _safe_fts_query(used_query)
            if not fallback:
                raise
            used_query = fallback
            dream_hits, raw_hits = _exec_layer(used_query)

        if effective_layer == "raw":
            hits = raw_hits[:limit]
        elif effective_layer == "dream":
            hits = dream_hits[:limit]
        else:
            # Reciprocal Rank Fusion (RRF) balances per-layer ranking without comparing incompatible
            # cross-table bm25() scales (5-column dreams_fts vs 2-column events_fts).
            fused: list[tuple[float, int, dict[str, Any]]] = []
            for rank_idx, item in enumerate(dream_hits):
                score = 1.0 / (_RRF_K + rank_idx + 1)
                fused.append((-score, 0, {**item, "rrf_score": round(score, 6)}))
            for rank_idx, item in enumerate(raw_hits):
                score = 1.0 / (_RRF_K + rank_idx + 1)
                fused.append((-score, 1, {**item, "rrf_score": round(score, 6)}))
            fused.sort(key=lambda tup: (tup[0], tup[1]))
            hits = [item for _, _, item in fused[:limit]]

        return {"query": query, "used_query": used_query, "layer": effective_layer, "hits": hits}

    def dream_list(
        self,
        *,
        scope: str | None = None,
        kind: str | None = None,
        status: str = "active",
        include_runs: bool = False,
        include_global: bool = False,
        limit: int = 50,
    ) -> dict[str, Any]:
        """List dreamed memory rows read-only with optional status/kind/scope filters."""
        if limit < 0:
            raise ValueError(f"limit must be >= 0, got {limit}")
        norm_status = status.strip().lower()
        if norm_status != "all" and norm_status not in DREAM_STATUSES:
            allowed = ", ".join((*sorted(DREAM_STATUSES), "all"))
            raise ValueError(f"invalid dream status {status!r} (expected: {allowed})")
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
            norm_scope = normalize_dream_scope(scope)
            if include_global and norm_scope:
                clauses.append("(scope = ? OR scope = '')")
                params.append(norm_scope)
            else:
                clauses.append("scope = ?")
                params.append(norm_scope)

        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        if limit > 0:
            raw_rows = self._execute(
                f"SELECT id, kind, scope, title, content, status, dream_id, created_at, updated_at, payload_json "
                f"FROM dreams{where} ORDER BY updated_at DESC LIMIT ?",
                [*params, limit + 1],
            )
            truncated = len(raw_rows) > limit
            rows = raw_rows[:limit]
        else:
            rows = self._execute(
                f"SELECT id, kind, scope, title, content, status, dream_id, created_at, updated_at, payload_json "
                f"FROM dreams{where} ORDER BY updated_at DESC",
                params,
            )
            truncated = False

        items: list[dict[str, Any]] = []
        for r in rows:
            try:
                payload = json.loads(str(r["payload_json"] or "{}"))
                if not isinstance(payload, dict):
                    payload = {}
            except ValueError:
                payload = {}
            raw_links = payload.get("links")
            links: list[Any] = raw_links if isinstance(raw_links, list) else []
            raw_ev = payload.get("evidence")
            evidence: list[Any] = raw_ev if isinstance(raw_ev, list) else []
            raw_tags = payload.get("tags")
            tags: list[Any] = raw_tags if isinstance(raw_tags, list) else []
            content = str(r["content"] or "")
            preview = re.sub(r"\s+", " ", content).strip()
            if len(preview) > 160:
                preview = preview[:157] + "..."
            items.append(
                {
                    "id": str(r["id"]),
                    "kind": str(r["kind"]),
                    "scope": str(r["scope"]),
                    "title": str(r["title"]),
                    "status": str(r["status"]),
                    "dream_id": str(r["dream_id"]),
                    "created_at": str(r["created_at"]),
                    "updated_at": str(r["updated_at"]),
                    "content_preview": preview,
                    "tags": [str(t) for t in tags],
                    "links_count": len(links),
                    "evidence_count": len(evidence),
                    "artifact_path": str(payload.get("path") or ""),
                }
            )
        return {"dreams": items, "count": len(items), "truncated": truncated}

    def dream_get(self, dream_row_id: str) -> dict[str, Any]:
        """Inspect one dream row by exact ID or unambiguous prefix, including parsed links, evidence, and backlinks."""
        query_id = dream_row_id.strip()
        if not query_id:
            raise ValueError("dream id cannot be empty")
        if not self._has_dreams_table():
            raise ValueError(f"dream {dream_row_id!r} not found")

        rows = self._execute(
            "SELECT id, kind, scope, title, content, status, dream_id, created_at, updated_at, payload_json "
            "FROM dreams WHERE id = ?",
            (query_id,),
        )
        if not rows:
            escaped_prefix = query_id.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            rows = self._execute(
                "SELECT id, kind, scope, title, content, status, dream_id, created_at, updated_at, payload_json "
                "FROM dreams WHERE id LIKE ? ESCAPE '\\' ORDER BY updated_at DESC LIMIT 10",
                (f"{escaped_prefix}%",),
            )
        if not rows:
            raise ValueError(f"dream {dream_row_id!r} not found")
        if len(rows) > 1:
            choices = ", ".join(str(r["id"]) for r in rows[:5])
            raise ValueError(f"ambiguous dream id {dream_row_id!r} (pass full ID): {choices}")

        r = rows[0]
        try:
            payload = json.loads(str(r["payload_json"] or "{}"))
            if not isinstance(payload, dict):
                payload = {}
        except ValueError:
            payload = {}

        links = payload.get("links") if isinstance(payload.get("links"), list) else []
        evidence = payload.get("evidence") if isinstance(payload.get("evidence"), list) else []
        tags = payload.get("tags") if isinstance(payload.get("tags"), list) else []
        artifact = {
            k: payload[k]
            for k in ("path", "sha256", "size_bytes", "media_type", "source_name")
            if k in payload
        }
        reserved = {"links", "evidence", "tags", *artifact.keys()}
        extra_payload = {k: v for k, v in payload.items() if k not in reserved}

        inbound_rows = self._execute(
            """
            SELECT
                d.id,
                d.kind,
                d.title,
                d.status,
                json_extract(j.value, '$.rel') AS rel,
                json_extract(j.value, '$.note') AS note
            FROM dreams AS d, json_each(d.payload_json, '$.links') AS j
            WHERE json_valid(d.payload_json)
              AND json_type(d.payload_json, '$.links') = 'array'
              AND json_extract(j.value, '$.to') = ?
            ORDER BY d.updated_at DESC
            LIMIT 50
            """,
            (str(r["id"]),),
        )
        inbound_links = [
            {
                "from": str(ir["id"]),
                "kind": str(ir["kind"]),
                "title": str(ir["title"]),
                "status": str(ir["status"]),
                "rel": str(ir["rel"] or ""),
                "note": str(ir["note"] or ""),
            }
            for ir in inbound_rows
        ]

        return {
            "id": str(r["id"]),
            "kind": str(r["kind"]),
            "scope": str(r["scope"]),
            "title": str(r["title"]),
            "content": str(r["content"]),
            "status": str(r["status"]),
            "dream_id": str(r["dream_id"]),
            "created_at": str(r["created_at"]),
            "updated_at": str(r["updated_at"]),
            "tags": tags,
            "links": links,
            "inbound_links": inbound_links,
            "evidence": evidence,
            "artifact": artifact or None,
            "extra_payload": extra_payload,
            "payload": payload,
        }

    def active_dream_counts(self, *, workdir: str | None = None) -> tuple[int, int]:
        """Return `(total_active, scoped_active)` across active non-run dreams read-only."""
        if not self._has_dreams_table():
            return (0, 0)
        rows = self._execute(
            "SELECT scope, COUNT(*) AS n FROM dreams WHERE status = 'active' AND kind != 'run' GROUP BY scope"
        )
        total = 0
        scoped = 0
        norm_wd = normalize_dream_scope(workdir) if workdir else ""
        for r in rows:
            n = int(r["n"])
            total += n
            if norm_wd and scope_matches_workdir(str(r["scope"] or ""), norm_wd):
                scoped += n
        return total, scoped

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

    def resolve_session_id(self, query: str, *, source: str | None = "btr") -> str:
        """Resolve an exact session ID, unambiguous prefix, or unambiguous suffix read-only."""
        clean = query.strip()
        if not clean:
            raise ValueError("session_id cannot be empty")
        params: list[Any] = [clean]
        src_clause = ""
        if source:
            src_clause = " AND source = ?"
            params.append(source)

        rows = self._execute(
            f"SELECT session_id, source FROM sessions WHERE session_id = ?{src_clause} ORDER BY updated_at DESC",
            params,
        )
        if not rows:
            esc = clean.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            for pattern in (f"{esc}%", f"%{esc}"):
                like_params: list[Any] = [pattern]
                if source:
                    like_params.append(source)
                rows = self._execute(
                    f"SELECT session_id, source FROM sessions WHERE session_id LIKE ? ESCAPE '\\'{src_clause} "
                    "ORDER BY updated_at DESC LIMIT 10",
                    like_params,
                )
                if rows:
                    break
        if not rows:
            src_note = f" in source {source!r}" if source else ""
            raise ValueError(f"session {query!r} not found{src_note}")
        unique_ids = list(dict.fromkeys(str(r["session_id"]) for r in rows))
        if len(unique_ids) > 1:
            raise ValueError(f"ambiguous session {query!r}; matches: {', '.join(unique_ids[:5])}")
        return unique_ids[0]

    def session_tree(
        self,
        session_id: str | None = None,
        *,
        source: str = "btr",
        limit: int = 200,
    ) -> dict[str, Any]:
        """Return the fork/merge lineage tree around *session_id* (or forest) read-only."""
        return build_session_tree(
            lambda sql, params: self._execute(sql, tuple(params)),
            session_id=session_id,
            source=source,
            limit=limit,
        )

    def stats(self) -> tuple[int, int]:
        s_count = int(self._execute("SELECT COUNT(*) FROM sessions")[0][0])
        e_count = int(self._execute("SELECT COUNT(*) FROM events")[0][0])
        return s_count, e_count
