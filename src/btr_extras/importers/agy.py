"""Incremental backfill importer from native Antigravity CLI and App transcripts into memory.db."""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from btr.memory import MemoryStore, normalize_utc_iso
from btr.types import EventRecord, EventType

from .base import ImportSummary, SessionCandidate, SessionRecordMeta, import_jsonl_sessions

# Greedy match up to the LAST `</USER_REQUEST>` so user prompts mentioning the tag aren't truncated.
_USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*(.*)\s*</USER_REQUEST>", re.DOTALL)
_WIN_DRIVE_PATH_RE = re.compile(r"^[A-Za-z]:[\\/]")
_BTR_BARE_AGENT_NAMES = frozenset({"btr-bare"})


def _looks_like_btr_session_header(text: str) -> bool:
    """Match btr's `[SESSION CONTEXT]` header without blacklisting normal user chats that quote a snippet."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2 or lines[0] != "[SESSION CONTEXT]" or not lines[1].startswith("session_id: "):
        return False
    if len(lines) == 2:
        return True
    return (
        len(lines) >= 6
        and lines[2].startswith("workdir: ")
        and lines[3].startswith("shell: ")
        and lines[4].startswith("transcript_path: ")
        and lines[5].startswith("memory_db: ")
    )


def default_agy_sources() -> list[tuple[str, Path]]:
    home = Path.home()
    return [
        ("agy-cli", home / ".gemini" / "antigravity-cli"),
        ("agy-app", home / ".gemini" / "antigravity"),
    ]


def _extract_user_text(raw: str) -> str:
    m = _USER_REQUEST_RE.search(raw)
    return m.group(1).strip() if m else raw.strip()


def _parse_workspace_cwd(raw_uris: str) -> str:
    if not raw_uris:
        return ""
    candidates: list[str] = []
    text = raw_uris.strip()
    if text.startswith("["):
        try:
            arr = json.loads(text)
            if isinstance(arr, list):
                candidates = [str(x) for x in arr if x]
        except ValueError:
            pass
    if not candidates:
        candidates = [p.strip() for p in re.split(r"[\n,]+", text) if p.strip()]
    for uri in candidates:
        if uri.startswith("file://"):
            parsed = urlparse(uri)
            path = unquote(parsed.path or "")
            if parsed.netloc and parsed.netloc.lower() != "localhost":
                if len(parsed.netloc) == 2 and parsed.netloc[0].isalpha() and parsed.netloc[1] == ":":
                    return f"{parsed.netloc}{path}"
                return f"//{parsed.netloc}{path}"
            if len(path) >= 3 and path[0] == "/" and path[1].isalpha() and path[2] == ":":
                return path[1:]
            if path:
                return path
        elif uri.startswith("/") or _WIN_DRIVE_PATH_RE.match(uri):
            return uri
    return candidates[0] if candidates else ""


def _load_summary_metadata(app_data_dir: Path) -> dict[str, dict[str, Any]]:
    db_path = app_data_dir / "conversation_summaries.db"
    if not db_path.is_file():
        return {}
    meta: dict[str, dict[str, Any]] = {}
    try:
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                """
                SELECT conversation_id, title, preview, step_count, last_modified_time,
                       workspace_uris, project_id, agent_name, parent_conversation_id, last_user_input_time
                FROM conversation_summaries
                """
            ).fetchall()
            for r in rows:
                meta[str(r["conversation_id"])] = dict(r)
        finally:
            conn.close()
    except sqlite3.Error:
        return {}
    return meta


def _step_to_records(
    step: dict[str, Any],
    *,
    session_id: str,
    source: str,
    start_seq: int,
) -> list[EventRecord]:
    """Convert one AGY JSONL transcript step into one or more sequential `EventRecord`s."""
    idx = int(step.get("step_index", start_seq))
    ts = normalize_utc_iso(str(step.get("created_at") or ""))
    step_source = str(step.get("source") or "")
    step_type = str(step.get("type") or "")
    raw_json = json.dumps(step, ensure_ascii=False)
    out: list[EventRecord] = []
    seq = start_seq

    match step_type:
        case "USER_INPUT":
            text = _extract_user_text(str(step.get("content") or ""))
            out.append(
                EventRecord(
                    session_id=session_id,
                    seq=seq,
                    ts=ts,
                    source=source,
                    event_type=EventType.USER,
                    role="user",
                    content=text,
                    payload_json=raw_json,
                )
            )
            return out

        case "PLANNER_RESPONSE":
            thinking = str(step.get("thinking") or "").strip()
            content = str(step.get("content") or "").strip()
            tool_calls = step.get("tool_calls") or []
            model = str(step.get("model") or "")

            if thinking:
                payload = json.dumps({"step_index": idx, "model": model, "thinking": thinking}, ensure_ascii=False)
                out.append(
                    EventRecord(
                        session_id=session_id,
                        seq=seq,
                        ts=ts,
                        source=source,
                        event_type=EventType.THINKING,
                        role="assistant",
                        content=thinking,
                        payload_json=payload,
                    )
                )
                seq += 1

            if content or (not thinking and not tool_calls):
                out.append(
                    EventRecord(
                        session_id=session_id,
                        seq=seq,
                        ts=ts,
                        source=source,
                        event_type=EventType.ASSISTANT,
                        role="assistant",
                        content=content,
                        payload_json=raw_json,
                    )
                )
                seq += 1

            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    name = str(tc.get("name") or "")
                    args = tc.get("args")
                    args_str = json.dumps(args, ensure_ascii=False) if not isinstance(args, str) else args
                    tc_content = f"{name}({args_str})" if name else args_str
                    tc_payload = json.dumps(
                        {"step_index": idx, "model": model, "tool_name": name, "args": args},
                        ensure_ascii=False,
                    )
                    out.append(
                        EventRecord(
                            session_id=session_id,
                            seq=seq,
                            ts=ts,
                            source=source,
                            event_type=EventType.TOOL_CALL,
                            role="assistant",
                            content=tc_content,
                            payload_json=tc_payload,
                        )
                    )
                    seq += 1
            return out

        case "GENERIC":
            content = str(step.get("content") or "")
            err = str(step.get("error") or "")
            text = content if content else err
            out.append(
                EventRecord(
                    session_id=session_id,
                    seq=seq,
                    ts=ts,
                    source=source,
                    event_type=EventType.TOOL_RESULT,
                    role="tool",
                    content=text,
                    payload_json=raw_json,
                )
            )
            return out

        case "SYSTEM_MESSAGE":
            out.append(
                EventRecord(
                    session_id=session_id,
                    seq=seq,
                    ts=ts,
                    source=source,
                    event_type=EventType.SYSTEM,
                    role="system",
                    content=str(step.get("content") or ""),
                    payload_json=raw_json,
                )
            )
            return out

        case "CHECKPOINT":
            out.append(
                EventRecord(
                    session_id=session_id,
                    seq=seq,
                    ts=ts,
                    source=source,
                    event_type=EventType.CHECKPOINT,
                    role="system",
                    content=str(step.get("content") or ""),
                    payload_json=raw_json,
                )
            )
            return out

        case "ERROR_MESSAGE":
            text = str(step.get("error") or step.get("content") or "")
            out.append(
                EventRecord(
                    session_id=session_id,
                    seq=seq,
                    ts=ts,
                    source=source,
                    event_type=EventType.ERROR,
                    role="system",
                    content=text,
                    payload_json=raw_json,
                )
            )
            return out

        case _:
            fallback_type = step_type.lower() or "unknown"
            fallback_role = step_source.lower()
            fallback_text = str(step.get("content") or step.get("error") or "")
            out.append(
                EventRecord(
                    session_id=session_id,
                    seq=seq,
                    ts=ts,
                    source=source,
                    event_type=fallback_type,
                    role=fallback_role,
                    content=fallback_text,
                    payload_json=raw_json,
                )
            )
            return out


class _AgySessionParser:
    """Stateful parser for a single AGY `transcript(_full).jsonl` file."""

    def __init__(
        self,
        *,
        candidate: SessionCandidate,
        meta: dict[str, Any],
        resuming: bool,
    ) -> None:
        self.candidate = candidate
        self.meta = meta
        self.resuming = resuming
        self.is_wrapper = False
        self._checked_first_user = resuming
        self._started_at = ""
        self._updated_at = normalize_utc_iso(str(meta.get("last_modified_time") or ""))
        self._detected_model = ""
        self._first_user_preview = ""

    def feed(self, obj: dict[str, Any], next_seq: int) -> list[EventRecord]:
        ts = normalize_utc_iso(str(obj.get("created_at") or ""))
        if ts and not self._started_at:
            self._started_at = ts
        if ts and ts > self._updated_at:
            self._updated_at = ts
        if not self._detected_model and obj.get("model"):
            self._detected_model = str(obj["model"])

        records = _step_to_records(
            obj,
            session_id=self.candidate.session_id,
            source=self.candidate.source,
            start_seq=next_seq,
        )
        for rec in records:
            if rec.event_type == EventType.USER:
                if not self._checked_first_user:
                    self._checked_first_user = True
                    if _looks_like_btr_session_header(rec.content):
                        self.is_wrapper = True
                        return []
                if not self.resuming and not self._first_user_preview and rec.content:
                    self._first_user_preview = rec.content.splitlines()[0][:120]
        return records

    def build_session_meta(self) -> SessionRecordMeta:
        title = str(self.meta.get("title") or self.meta.get("preview") or self._first_user_preview or "").strip()
        cwd = _parse_workspace_cwd(str(self.meta.get("workspace_uris") or ""))
        parent_id = str(self.meta.get("parent_conversation_id") or "")
        return SessionRecordMeta(
            cwd=cwd,
            title=title,
            model=self._detected_model,
            parent_id=parent_id,
            started_at=self._started_at,
            updated_at=self._updated_at,
            meta={
                "project_id": str(self.meta.get("project_id") or ""),
                "agent_name": str(self.meta.get("agent_name") or ""),
                "transcript_path": str(self.candidate.path),
            },
        )


def _choose_transcript_file(conv_brain_dir: Path) -> Path | None:
    logs_dir = conv_brain_dir / ".system_generated" / "logs"
    full = logs_dir / "transcript_full.jsonl"
    if full.is_file():
        return full
    compact = logs_dir / "transcript.jsonl"
    if compact.is_file():
        return compact
    return None


def import_agy(
    store: MemoryStore,
    *,
    sources: list[tuple[str, Path]] | None = None,
    dry_run: bool = False,
    force: bool = False,
    extra_skip_ids: set[str] | None = None,
) -> ImportSummary:
    """Incrementally backfill Antigravity CLI/App transcripts into *store*."""
    summary = ImportSummary()
    scan_sources = sources if sources is not None else default_agy_sources()
    skip_ids = store.known_provider_session_ids()
    if extra_skip_ids:
        skip_ids.update(extra_skip_ids)

    candidates: list[SessionCandidate] = []
    meta_by_key: dict[tuple[str, str], dict[str, Any]] = {}

    for source_name, app_dir in scan_sources:
        app_dir = Path(app_dir).expanduser().resolve()
        brain_dir = app_dir / "brain"
        if not brain_dir.is_dir():
            continue
        summary.sources_scanned.append(f"{source_name} ({app_dir})")
        meta_map = _load_summary_metadata(app_dir)

        for conv_dir in sorted(brain_dir.iterdir()):
            if not conv_dir.is_dir():
                continue
            conv_id = conv_dir.name
            transcript_path = _choose_transcript_file(conv_dir)
            if transcript_path is None:
                continue
            meta = meta_map.get(conv_id, {})
            agent_name = str(meta.get("agent_name") or "")
            meta_by_key[(source_name, conv_id)] = meta
            candidates.append(
                SessionCandidate(
                    source=source_name,
                    session_id=conv_id,
                    path=transcript_path,
                    skip_as_wrapper=(agent_name in _BTR_BARE_AGENT_NAMES or conv_id in skip_ids),
                )
            )

    def _make_parser(cand: SessionCandidate, *, resuming: bool) -> _AgySessionParser:
        return _AgySessionParser(
            candidate=cand,
            meta=meta_by_key.get((cand.source, cand.session_id), {}),
            resuming=resuming,
        )

    return import_jsonl_sessions(
        store,
        candidates=candidates,
        parser_factory=_make_parser,
        summary=summary,
        dry_run=dry_run,
        force=force,
    )
