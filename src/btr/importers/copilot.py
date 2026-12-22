"""Incremental backfill importer from native GitHub Copilot CLI transcripts into memory.db."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ..memory import MemoryStore, normalize_utc_iso
from ..types import EventRecord, EventType
from .base import ImportSummary, SessionCandidate, SessionRecordMeta, import_jsonl_sessions

_BTR_BARE_AGENT_NAMES = frozenset({"btr-bare"})

_SKIP_EVENT_TYPES = frozenset(
    {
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
)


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
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                v = v[1:-1]
            if k:
                meta[k] = v
    except OSError:
        return {}
    return meta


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


def _event_to_records(
    ev: dict[str, Any],
    *,
    session_id: str,
    source: str,
    start_seq: int,
) -> list[EventRecord]:
    """Convert one Copilot CLI `events.jsonl` record into sequential `EventRecord`s."""
    ev_type = str(ev.get("type") or "")
    if not ev_type or ev_type in _SKIP_EVENT_TYPES:
        return []

    raw_data = ev.get("data")
    data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else {}
    ts = normalize_utc_iso(str(ev.get("timestamp") or ""))
    raw_json = json.dumps(ev, ensure_ascii=False)
    out: list[EventRecord] = []
    seq = start_seq

    match ev_type:
        case "user.message":
            text = str(data.get("content") or "").strip()
            if text:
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

        case "assistant.reasoning":
            text = str(data.get("content") or "").strip()
            if text:
                payload = json.dumps(
                    {"model": str(data.get("model") or ""), "reasoning": text},
                    ensure_ascii=False,
                )
                out.append(
                    EventRecord(
                        session_id=session_id,
                        seq=seq,
                        ts=ts,
                        source=source,
                        event_type=EventType.THINKING,
                        role="assistant",
                        content=text,
                        payload_json=payload,
                    )
                )
            return out

        case "assistant.message":
            model = str(data.get("model") or "")
            reasoning = str(data.get("reasoningText") or "").strip()
            content = str(data.get("content") or "").strip()
            tool_reqs = data.get("toolRequests") or []

            if reasoning:
                payload = json.dumps({"model": model, "reasoningText": reasoning}, ensure_ascii=False)
                out.append(
                    EventRecord(
                        session_id=session_id,
                        seq=seq,
                        ts=ts,
                        source=source,
                        event_type=EventType.THINKING,
                        role="assistant",
                        content=reasoning,
                        payload_json=payload,
                    )
                )
                seq += 1

            if content or (not reasoning and not tool_reqs):
                compact_data = {k: v for k, v in data.items() if k not in ("reasoningOpaque", "reasoningBlocks")}
                payload = json.dumps({"type": ev_type, "timestamp": ts, "data": compact_data}, ensure_ascii=False)
                out.append(
                    EventRecord(
                        session_id=session_id,
                        seq=seq,
                        ts=ts,
                        source=source,
                        event_type=EventType.ASSISTANT,
                        role="assistant",
                        content=content,
                        payload_json=payload,
                    )
                )
                seq += 1

            if isinstance(tool_reqs, list):
                for tc in tool_reqs:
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

        case "tool.execution_complete" | "tool.result":
            text = _extract_tool_result_text(data)
            payload = json.dumps(
                {
                    "tool_call_id": str(data.get("toolCallId") or ""),
                    "tool_name": str(data.get("toolName") or ""),
                    "success": data.get("success"),
                },
                ensure_ascii=False,
            )
            out.append(
                EventRecord(
                    session_id=session_id,
                    seq=seq,
                    ts=ts,
                    source=source,
                    event_type=EventType.TOOL_RESULT,
                    role="tool",
                    content=text,
                    payload_json=payload,
                )
            )
            return out

        case "session.error" | "error":
            text = str(data.get("message") or data.get("error") or ev.get("error") or "").strip()
            if text:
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

        case "session.compaction_complete" | "session.checkpoint":
            text = str(data.get("summary") or data.get("content") or "").strip()
            if text:
                out.append(
                    EventRecord(
                        session_id=session_id,
                        seq=seq,
                        ts=ts,
                        source=source,
                        event_type=EventType.CHECKPOINT,
                        role="system",
                        content=text,
                        payload_json=raw_json,
                    )
                )
            return out

        case _:
            return out


class _CopilotSessionParser:
    """Stateful parser for a single Copilot CLI `events.jsonl` file."""

    def __init__(self, *, candidate: SessionCandidate, resuming: bool) -> None:
        self.candidate = candidate
        self.resuming = resuming
        self.is_wrapper = False
        self._checked_first_user = resuming
        self._ws_meta = _parse_workspace_yaml(candidate.path.parent / "workspace.yaml")
        self._started_at = normalize_utc_iso(self._ws_meta.get("created_at", ""))
        self._updated_at = normalize_utc_iso(self._ws_meta.get("updated_at", ""))
        self._cwd = self._ws_meta.get("cwd", "")
        self._detected_model = ""
        self._agent_name = ""
        self._first_user_preview = ""

    def feed(self, obj: dict[str, Any], next_seq: int) -> list[EventRecord]:
        ev_type = str(obj.get("type") or "")
        raw_data = obj.get("data")
        data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else {}
        ts = normalize_utc_iso(str(obj.get("timestamp") or ""))
        if ts and not self._started_at:
            self._started_at = ts
        if ts and ts > self._updated_at:
            self._updated_at = ts

        match ev_type:
            case "session.start":
                raw_ctx = data.get("context")
                ctx: dict[str, Any] = raw_ctx if isinstance(raw_ctx, dict) else {}
                if not self._cwd and ctx.get("cwd"):
                    self._cwd = str(ctx["cwd"])
            case "subagent.selected":
                an = str(data.get("agentName") or "")
                if an:
                    self._agent_name = an
                if an in _BTR_BARE_AGENT_NAMES:
                    self.is_wrapper = True
                    return []
            case "session.tool_baseline":
                surface = str(data.get("surface") or "")
                if any(f"agent={n}" in surface for n in _BTR_BARE_AGENT_NAMES):
                    self.is_wrapper = True
                    return []
                if not self._detected_model and data.get("model"):
                    self._detected_model = str(data["model"])
            case "session.auto_mode_resolved":
                if data.get("chosenModel") and not self._detected_model:
                    self._detected_model = str(data["chosenModel"])
            case "session.model_change":
                nm = str(data.get("newModel") or "")
                if nm and nm != "auto" and not self._detected_model:
                    self._detected_model = nm
            case "assistant.message":
                if data.get("model"):
                    self._detected_model = str(data["model"])
            case "user.message":
                content = str(data.get("content") or "")
                if not self._checked_first_user:
                    self._checked_first_user = True
                    if content.startswith("[SESSION CONTEXT]\nsession_id:"):
                        self.is_wrapper = True
                        return []

        records = _event_to_records(
            obj,
            session_id=self.candidate.session_id,
            source=self.candidate.source,
            start_seq=next_seq,
        )
        for rec in records:
            if not self.resuming and not self._first_user_preview and rec.event_type == EventType.USER and rec.content:
                self._first_user_preview = rec.content.splitlines()[0][:120]
        return records

    def build_session_meta(self) -> SessionRecordMeta:
        title = str(self._ws_meta.get("name") or self._first_user_preview or "").strip()
        meta: dict[str, Any] = {"transcript_path": str(self.candidate.path)}
        repo = self._ws_meta.get("repository", "")
        branch = self._ws_meta.get("branch", "")
        if not self.resuming or repo:
            meta["repository"] = repo
        if not self.resuming or branch:
            meta["branch"] = branch
        if not self.resuming or self._agent_name:
            meta["agent_name"] = self._agent_name
        return SessionRecordMeta(
            cwd=self._cwd,
            title=title,
            model=self._detected_model,
            started_at=self._started_at,
            updated_at=self._updated_at,
            meta=meta,
        )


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
    skip_ids = store.known_provider_session_ids()
    if extra_skip_ids:
        skip_ids.update(extra_skip_ids)

    candidates: list[SessionCandidate] = []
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
            candidates.append(
                SessionCandidate(
                    source=source_name,
                    session_id=sess_id,
                    path=events_path,
                    skip_as_wrapper=(sess_id in skip_ids),
                )
            )

    def _make_parser(cand: SessionCandidate, *, resuming: bool) -> _CopilotSessionParser:
        return _CopilotSessionParser(candidate=cand, resuming=resuming)

    return import_jsonl_sessions(
        store,
        candidates=candidates,
        parser_factory=_make_parser,
        summary=summary,
        dry_run=dry_run,
        force=force,
    )
