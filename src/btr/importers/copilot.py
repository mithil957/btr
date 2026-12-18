"""Incremental backfill importer from native GitHub Copilot CLI transcripts into memory.db."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ..memory import MemoryStore
from .agy import ImportSummary

_BTR_BARE_AGENT_NAMES = {"btr-bare"}

_SKIP_EVENT_TYPES = {
    "session.start",
    "session.resume",
    "session.info",
    "session.model_change",
    "session.auto_mode_resolved",
    "session.managed_settings_resolved",
    "session.skills_loaded",
    "session.mcp_servers_loaded",
    "session.tools_updated",
    "session.tool_baseline",
    "session.usage_record",
    "session.usage_checkpoint",
    "subagent.selected",
    "commands.changed",
    "instruction.update",
    "system.message",
    "assistant.turn_start",
    "assistant.turn_end",
    "assistant.idle",
    "model.call_start",
    "model.call_finished",
    "model.call_final_result",
    "tool.execution_start",
}


def default_copilot_sources(copilot_home: Path | str | None = None) -> list[tuple[str, Path]]:
    if copilot_home is not None:
        return [("copilot-cli", Path(copilot_home).expanduser().resolve())]
    env = os.environ.get("COPILOT_HOME")
    if env:
        return [("copilot-cli", Path(env).expanduser().resolve())]
    return [("copilot-cli", (Path.home() / ".copilot").resolve())]


def _parse_workspace_yaml(path: Path) -> dict[str, str]:
    """Parse Copilot CLI's flat `workspace.yaml` without external YAML deps."""
    if not path.is_file():
        return {}
    meta: dict[str, str] = {}
    try:
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            k, v = line.split(":", 1)
            k = k.strip()
            v = v.strip().strip("\"'")
            if k:
                meta[k] = v
    except OSError:
        return {}
    return meta


def _known_btr_copilot_wrapper_ids(store: MemoryStore) -> set[str]:
    """Collect underlying Copilot session IDs spawned by btr so backfill skips them."""
    ids: set[str] = set()
    rows = store.conn.execute("SELECT meta_json FROM sessions WHERE source = 'btr'").fetchall()
    for r in rows:
        try:
            data = json.loads(r["meta_json"] or "{}")
            for key in ("provider_session_ids", "copilot_session_ids", "agy_conversation_ids"):
                for cid in data.get(key) or []:
                    if cid:
                        ids.add(str(cid))
        except ValueError:
            pass
    return ids


def _extract_tool_result_text(data: dict[str, Any]) -> str:
    res = data.get("result")
    if isinstance(res, dict):
        for k in ("detailedContent", "content", "output", "text"):
            v = res.get(k)
            if isinstance(v, str) and v.strip():
                return v
    elif isinstance(res, str) and res.strip():
        return res
    err = data.get("error")
    if isinstance(err, dict):
        msg = err.get("message") or err.get("error")
        if msg:
            return str(msg)
    elif isinstance(err, str) and err.strip():
        return err
    for k in ("output", "content", "message"):
        v = data.get(k)
        if isinstance(v, str) and v.strip():
            return v
    return ""


def _event_to_rows(
    ev: dict[str, Any],
    *,
    session_id: str,
    source: str,
    line_idx: int,
) -> list[tuple[str, int, str, str, str, str, str, str]]:
    """Convert one Copilot CLI `events.jsonl` record into unified `events` tuples."""
    ev_type = str(ev.get("type") or "")
    if not ev_type or ev_type in _SKIP_EVENT_TYPES:
        return []

    raw_data = ev.get("data")
    data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else {}
    ts = str(ev.get("timestamp") or "")
    base_seq = line_idx * 100
    raw_json = json.dumps(ev, ensure_ascii=False)
    out: list[tuple[str, int, str, str, str, str, str, str]] = []

    if ev_type == "user.message":
        text = str(data.get("content") or "").strip()
        if text:
            out.append((session_id, base_seq, ts, source, "user", "user", text, raw_json))
        return out

    if ev_type == "assistant.reasoning":
        text = str(data.get("content") or "").strip()
        if text:
            payload = json.dumps(
                {"model": str(data.get("model") or ""), "reasoning": text},
                ensure_ascii=False,
            )
            out.append((session_id, base_seq, ts, source, "thinking", "assistant", text, payload))
        return out

    if ev_type == "assistant.message":
        model = str(data.get("model") or "")
        reasoning = str(data.get("reasoningText") or "").strip()
        content = str(data.get("content") or "").strip()
        tool_reqs = data.get("toolRequests") or []

        if reasoning:
            payload = json.dumps({"model": model, "reasoningText": reasoning}, ensure_ascii=False)
            out.append((session_id, base_seq, ts, source, "thinking", "assistant", reasoning, payload))

        if content or (not reasoning and not tool_reqs):
            # Strip opaque encrypted reasoning blobs from stored payload to keep DB compact.
            compact_data = {k: v for k, v in data.items() if k not in ("reasoningOpaque", "reasoningBlocks")}
            payload = json.dumps({"type": ev_type, "timestamp": ts, "data": compact_data}, ensure_ascii=False)
            out.append((session_id, base_seq + 1, ts, source, "assistant", "assistant", content, payload))

        if isinstance(tool_reqs, list):
            for k, tc in enumerate(tool_reqs):
                if not isinstance(tc, dict):
                    continue
                name = str(tc.get("name") or tc.get("toolName") or "")
                args = tc.get("arguments") if "arguments" in tc else tc.get("args")
                args_str = json.dumps(args, ensure_ascii=False) if not isinstance(args, str) else args
                tc_content = f"{name}({args_str})" if name else args_str
                tc_payload = json.dumps(
                    {
                        "model": model,
                        "tool_call_id": str(tc.get("toolCallId") or tc.get("id") or ""),
                        "tool_name": name,
                        "args": args,
                    },
                    ensure_ascii=False,
                )
                out.append((session_id, base_seq + 2 + k, ts, source, "tool_call", "assistant", tc_content, tc_payload))
        return out

    if ev_type in ("tool.execution_complete", "tool.result"):
        text = _extract_tool_result_text(data)
        payload = json.dumps(
            {
                "tool_call_id": str(data.get("toolCallId") or ""),
                "tool_name": str(data.get("toolName") or ""),
                "success": data.get("success"),
            },
            ensure_ascii=False,
        )
        out.append((session_id, base_seq, ts, source, "tool_result", "tool", text, payload))
        return out

    if ev_type in ("session.error", "error"):
        text = str(data.get("message") or data.get("error") or ev.get("error") or "").strip()
        if text:
            out.append((session_id, base_seq, ts, source, "error", "system", text, raw_json))
        return out

    if ev_type in ("session.compaction_complete", "session.checkpoint"):
        text = str(data.get("summary") or data.get("content") or "").strip()
        if text:
            out.append((session_id, base_seq, ts, source, "checkpoint", "system", text, raw_json))
        return out

    return out


def import_copilot(
    store: MemoryStore,
    *,
    sources: list[tuple[str, Path]] | None = None,
    dry_run: bool = False,
    force: bool = False,
    extra_skip_ids: set[str] | None = None,
) -> ImportSummary:
    """Incrementally backfill GitHub Copilot CLI sessions from `session-state/*/events.jsonl`."""
    summary = ImportSummary()
    scan_sources = sources if sources is not None else default_copilot_sources()
    skip_ids = _known_btr_copilot_wrapper_ids(store)
    if extra_skip_ids:
        skip_ids.update(extra_skip_ids)

    for source_name, copilot_dir in scan_sources:
        copilot_dir = Path(copilot_dir).expanduser().resolve()
        state_dir = copilot_dir / "session-state"
        if not state_dir.is_dir():
            continue
        summary.sources_scanned.append(f"{source_name} ({copilot_dir})")

        for sess_dir in sorted(state_dir.iterdir()):
            if not sess_dir.is_dir() or sess_dir.name.startswith("."):
                continue
            events_path = sess_dir / "events.jsonl"
            if not events_path.is_file():
                continue

            sess_id = sess_dir.name
            summary.sessions_seen += 1
            if sess_id in skip_ids:
                summary.sessions_skipped_btr_wrapper += 1
                continue

            try:
                st = events_path.stat()
            except OSError as exc:
                summary.errors.append(f"{events_path}: {exc}")
                continue

            cp = None if force else store.get_checkpoint(str(events_path))
            if cp and cp["mtime_ns"] == st.st_mtime_ns and cp["file_size"] == st.st_size:
                summary.sessions_skipped_unchanged += 1
                continue

            ws_meta = _parse_workspace_yaml(sess_dir / "workspace.yaml")
            rows: list[tuple[str, int, str, str, str, str, str, str]] = []
            started_at = ws_meta.get("created_at", "")
            updated_at = ws_meta.get("updated_at", "")
            cwd = ws_meta.get("cwd", "")
            detected_model = ""
            agent_name = ""
            first_user_preview = ""
            max_seq = -1
            is_btr_wrapper = False

            try:
                with events_path.open("r", encoding="utf-8", errors="replace") as f:
                    for line_idx, line in enumerate(f):
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            ev = json.loads(line)
                        except ValueError:
                            continue
                        if not isinstance(ev, dict):
                            continue

                        ev_type = str(ev.get("type") or "")
                        raw_data = ev.get("data")
                        data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else {}
                        ts = str(ev.get("timestamp") or "")
                        if ts and not started_at:
                            started_at = ts
                        if ts and ts > updated_at:
                            updated_at = ts

                        if ev_type == "session.start":
                            raw_ctx = data.get("context")
                            ctx: dict[str, Any] = raw_ctx if isinstance(raw_ctx, dict) else {}
                            if not cwd and ctx.get("cwd"):
                                cwd = str(ctx["cwd"])
                        elif ev_type == "subagent.selected":
                            an = str(data.get("agentName") or "")
                            if an:
                                agent_name = an
                            if an in _BTR_BARE_AGENT_NAMES:
                                is_btr_wrapper = True
                                break
                        elif ev_type == "session.tool_baseline":
                            surface = str(data.get("surface") or "")
                            if any(f"agent={n}" in surface for n in _BTR_BARE_AGENT_NAMES):
                                is_btr_wrapper = True
                                break
                            if not detected_model and data.get("model"):
                                detected_model = str(data["model"])
                        elif ev_type == "session.auto_mode_resolved" and data.get("chosenModel"):
                            if not detected_model:
                                detected_model = str(data["chosenModel"])
                        elif ev_type == "session.model_change":
                            nm = str(data.get("newModel") or "")
                            if nm and nm != "auto" and not detected_model:
                                detected_model = nm
                        elif ev_type == "assistant.message" and data.get("model"):
                            detected_model = str(data["model"])
                        elif ev_type == "user.message":
                            content = str(data.get("content") or "")
                            if not first_user_preview and content.startswith("[SESSION CONTEXT]\nsession_id:"):
                                is_btr_wrapper = True
                                break

                        ev_rows = _event_to_rows(ev, session_id=sess_id, source=source_name, line_idx=line_idx)
                        for r in ev_rows:
                            if not first_user_preview and r[4] == "user" and r[6]:
                                first_user_preview = r[6].splitlines()[0][:120]
                            if r[1] > max_seq:
                                max_seq = r[1]
                        rows.extend(ev_rows)
            except OSError as exc:
                summary.errors.append(f"{events_path}: {exc}")
                continue

            if is_btr_wrapper:
                summary.sessions_skipped_btr_wrapper += 1
                continue
            if not rows:
                continue

            if dry_run:
                summary.sessions_imported += 1
                summary.events_inserted += len(rows)
                continue

            title = str(ws_meta.get("name") or first_user_preview or "").strip()
            session_meta = {
                "repository": ws_meta.get("repository", ""),
                "branch": ws_meta.get("branch", ""),
                "agent_name": agent_name,
                "transcript_path": str(events_path),
            }
            store.upsert_session(
                sess_id,
                source=source_name,
                cwd=cwd,
                title=title,
                model=detected_model,
                started_at=started_at,
                updated_at=updated_at,
                meta=session_meta,
            )
            inserted = store.append_events_batch(rows)
            store.set_checkpoint(
                str(events_path),
                source=source_name,
                session_id=sess_id,
                mtime_ns=st.st_mtime_ns,
                file_size=st.st_size,
                max_seq=max_seq,
            )
            summary.sessions_imported += 1
            summary.events_inserted += inserted

    return summary
