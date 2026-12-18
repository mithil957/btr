"""Incremental backfill importer from native Antigravity CLI and App transcripts into memory.db."""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from ..memory import MemoryStore

_USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
_BTR_BARE_AGENT_NAMES = {"btr-bare"}


@dataclass
class ImportSummary:
    sources_scanned: list[str] = field(default_factory=list)
    sessions_seen: int = 0
    sessions_imported: int = 0
    sessions_skipped_unchanged: int = 0
    sessions_skipped_btr_wrapper: int = 0
    events_inserted: int = 0
    errors: list[str] = field(default_factory=list)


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
            if parsed.path:
                return unquote(parsed.path)
        elif uri.startswith("/"):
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


def _known_btr_wrapper_ids(store: MemoryStore) -> set[str]:
    """Collect underlying AGY conversation IDs spawned by btr itself so backfill skips them."""
    ids: set[str] = set()
    rows = store.conn.execute("SELECT meta_json FROM sessions WHERE source = 'btr'").fetchall()
    for r in rows:
        try:
            data = json.loads(r["meta_json"] or "{}")
            for key in ("agy_conversation_ids", "provider_session_ids"):
                for cid in data.get(key) or []:
                    if cid:
                        ids.add(str(cid))
        except ValueError:
            pass
    return ids


def _step_to_event_rows(
    step: dict[str, Any],
    *,
    session_id: str,
    source: str,
    line_idx: int,
) -> list[tuple[str, int, str, str, str, str, str, str]]:
    """Convert one AGY JSONL transcript step into one or more unified `events` tuples.

    Uses append-only `seq = line_idx * 100 + offset` so `/rewind` branches that reuse a `step_index`
    are preserved losslessly while remaining strictly idempotent across incremental re-imports.
    """
    idx = int(step.get("step_index", line_idx))
    base_seq = line_idx * 100
    ts = str(step.get("created_at") or "")
    step_source = str(step.get("source") or "")
    step_type = str(step.get("type") or "")
    raw_json = json.dumps(step, ensure_ascii=False)
    out: list[tuple[str, int, str, str, str, str, str, str]] = []

    if step_type == "USER_INPUT":
        text = _extract_user_text(str(step.get("content") or ""))
        out.append((session_id, base_seq, ts, source, "user", "user", text, raw_json))
        return out

    if step_type == "PLANNER_RESPONSE":
        thinking = str(step.get("thinking") or "").strip()
        content = str(step.get("content") or "").strip()
        tool_calls = step.get("tool_calls") or []
        model = str(step.get("model") or "")

        if thinking:
            payload = json.dumps({"step_index": idx, "model": model, "thinking": thinking}, ensure_ascii=False)
            out.append((session_id, base_seq, ts, source, "thinking", "assistant", thinking, payload))

        if content or (not thinking and not tool_calls):
            out.append((session_id, base_seq + 1, ts, source, "assistant", "assistant", content, raw_json))

        for k, tc in enumerate(tool_calls):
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
            out.append((session_id, base_seq + 2 + k, ts, source, "tool_call", "assistant", tc_content, tc_payload))
        return out

    if step_type == "GENERIC":
        content = str(step.get("content") or "")
        err = str(step.get("error") or "")
        text = content if content else err
        out.append((session_id, base_seq, ts, source, "tool_result", "tool", text, raw_json))
        return out

    if step_type == "SYSTEM_MESSAGE":
        out.append((session_id, base_seq, ts, source, "system", "system", str(step.get("content") or ""), raw_json))
        return out

    if step_type == "CHECKPOINT":
        out.append((session_id, base_seq, ts, source, "checkpoint", "system", str(step.get("content") or ""), raw_json))
        return out

    if step_type == "ERROR_MESSAGE":
        text = str(step.get("error") or step.get("content") or "")
        out.append((session_id, base_seq, ts, source, "error", "system", text, raw_json))
        return out

    fallback_type = step_type.lower() or "unknown"
    fallback_role = step_source.lower()
    fallback_text = str(step.get("content") or step.get("error") or "")
    out.append((session_id, base_seq, ts, source, fallback_type, fallback_role, fallback_text, raw_json))
    return out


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
    skip_ids = _known_btr_wrapper_ids(store)
    if extra_skip_ids:
        skip_ids.update(extra_skip_ids)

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

            summary.sessions_seen += 1
            meta = meta_map.get(conv_id, {})
            agent_name = str(meta.get("agent_name") or "")
            if agent_name in _BTR_BARE_AGENT_NAMES or conv_id in skip_ids:
                summary.sessions_skipped_btr_wrapper += 1
                continue

            try:
                st = transcript_path.stat()
            except OSError as exc:
                summary.errors.append(f"{transcript_path}: {exc}")
                continue

            cp = None if force else store.get_checkpoint(str(transcript_path))
            if cp and cp["mtime_ns"] == st.st_mtime_ns and cp["file_size"] == st.st_size:
                summary.sessions_skipped_unchanged += 1
                continue

            rows: list[tuple[str, int, str, str, str, str, str, str]] = []
            started_at = ""
            updated_at = str(meta.get("last_modified_time") or "")
            detected_model = ""
            first_user_preview = ""
            max_seq = -1

            try:
                with transcript_path.open("r", encoding="utf-8", errors="replace") as f:
                    for line_idx, line in enumerate(f):
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            step = json.loads(line)
                        except ValueError:
                            continue
                        if not isinstance(step, dict):
                            continue
                        ts = str(step.get("created_at") or "")
                        if ts and not started_at:
                            started_at = ts
                        if ts and ts > updated_at:
                            updated_at = ts
                        if not detected_model and step.get("model"):
                            detected_model = str(step["model"])
                        step_rows = _step_to_event_rows(
                            step, session_id=conv_id, source=source_name, line_idx=line_idx
                        )
                        if (
                            line_idx == 0
                            and step_rows
                            and step_rows[0][4] == "user"
                            and step_rows[0][6].startswith("[SESSION CONTEXT]\nsession_id:")
                        ):
                            rows = []
                            summary.sessions_skipped_btr_wrapper += 1
                            break
                        for r in step_rows:
                            if not first_user_preview and r[4] == "user" and r[6]:
                                first_user_preview = r[6].splitlines()[0][:120]
                            if r[1] > max_seq:
                                max_seq = r[1]
                        rows.extend(step_rows)
            except OSError as exc:
                summary.errors.append(f"{transcript_path}: {exc}")
                continue

            if not rows:
                continue

            if dry_run:
                summary.sessions_imported += 1
                summary.events_inserted += len(rows)
                continue

            title = str(meta.get("title") or meta.get("preview") or first_user_preview or "").strip()
            cwd = _parse_workspace_cwd(str(meta.get("workspace_uris") or ""))
            parent_id = str(meta.get("parent_conversation_id") or "")
            session_meta = {
                "project_id": str(meta.get("project_id") or ""),
                "agent_name": agent_name,
                "transcript_path": str(transcript_path),
            }
            store.upsert_session(
                conv_id,
                source=source_name,
                cwd=cwd,
                title=title,
                model=detected_model,
                parent_id=parent_id,
                started_at=started_at,
                updated_at=updated_at,
                meta=session_meta,
            )
            inserted = store.append_events_batch(rows)
            store.set_checkpoint(
                str(transcript_path),
                source=source_name,
                session_id=conv_id,
                mtime_ns=st.st_mtime_ns,
                file_size=st.st_size,
                max_seq=max_seq,
            )
            summary.sessions_imported += 1
            summary.events_inserted += inserted

    return summary
