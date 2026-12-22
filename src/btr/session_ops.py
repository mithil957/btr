"""Ring 3 pure composable session workflows built strictly on Ring 2 (`SessionStore` + `Session`)."""
from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import assert_never

from .session import Session, SessionStore
from .types import AssistantItem, CustomItem, EventType, HarnessNote, ToolResultItem, UserItem

__all__ = [
    "RewindResult",
    "export_markdown",
    "fork",
    "rename",
    "resolve_export_path",
    "rewind",
    "set_model",
]


@dataclass(slots=True, frozen=True, kw_only=True)
class RewindResult:
    """Outcome summary returned by `rewind()`."""

    turn_number: int
    item_index: int
    removed_items: int
    remaining_items: int
    rewound_prompt: str


def rename(session: Session, title: str) -> str:
    """Set a non-empty human-readable title on *session* and persist to `meta.json` and `memory.db`."""
    clean = title.strip()
    if not clean:
        raise ValueError("session title cannot be empty")
    session.update_meta(title=clean)
    session.sync_memory_session()
    session.record_event(
        EventType.HARNESS_NOTE,
        role="harness",
        content=f"Renamed session to: {clean}",
        payload={"title": clean},
    )
    return clean


def set_model(session: Session, model: str | None) -> str | None:
    """Update *session*'s configured model slug (Ring 1 `TurnEngine` auto-resets on its next turn)."""
    clean: str | None
    if model is None:
        clean = None
    else:
        stripped = model.strip()
        clean = None if (not stripped or stripped.lower() in ("default", "none")) else stripped
    session.update_config(model=clean)
    session.update_meta(model=clean or "")
    session.sync_memory_session()
    return clean


def rewind(session: Session, turn_number_1based: int) -> RewindResult:
    """Conversation-only rewind before 1-based user prompt *turn_number_1based* (lossless in `memory.db`)."""
    turns = session.transcript.user_turn_indices()
    if not turns:
        raise ValueError("no user turns in transcript to rewind")
    if turn_number_1based < 1 or turn_number_1based > len(turns):
        raise ValueError(f"turn number must be between 1 and {len(turns)}")

    item_idx, _ = turns[turn_number_1based - 1]
    target = session.transcript.items[item_idx]
    rewound_prompt = target.content if isinstance(target, (UserItem, AssistantItem, HarnessNote)) else ""
    before_len = len(session.transcript.items)
    remaining = list(session.transcript.items[:item_idx])
    removed_count = before_len - len(remaining)

    session.replace_transcript(
        remaining,
        reason=f"Rewound conversation before prompt #{turn_number_1based}: {rewound_prompt[:200]}",
        event_type=EventType.REWIND,
        payload={
            "turn_number": turn_number_1based,
            "item_index": item_idx,
            "removed_items": removed_count,
            "remaining_items": len(remaining),
            "rewound_prompt": rewound_prompt,
        },
    )
    return RewindResult(
        turn_number=turn_number_1based,
        item_index=item_idx,
        removed_items=removed_count,
        remaining_items=len(remaining),
        rewound_prompt=rewound_prompt,
    )


def fork(store: SessionStore, session: Session, title: str | None = None) -> Session:
    """Clone *session*'s current transcript and config into a new independent locked `Session`."""
    base_title = session.meta.title or session.session_id
    fork_title = (title or "").strip() or f"{base_title} (fork)"

    forked = store.create(
        session.config,
        initial_items=session.transcript.items,
        parent_id=session.session_id,
        title=fork_title,
        provider=session.meta.provider,
        shell=session.meta.shell,
    )
    forked.update_meta(
        model=session.meta.model,
        turn=session.meta.turn,
        model_calls=session.meta.model_calls,
        tool_calls=session.meta.tool_calls,
        transcript_edits=session.meta.transcript_edits,
        last_context_tokens=session.meta.last_context_tokens,
        input_tokens=session.meta.input_tokens,
        cached_tokens=session.meta.cached_tokens,
        output_tokens=session.meta.output_tokens,
        thinking_tokens=session.meta.thinking_tokens,
    )
    forked.sync_memory_session()
    forked.record_event(
        EventType.SESSION_FORK,
        role="harness",
        content=f"Forked from session {session.session_id} ({len(forked.transcript.items)} items)",
        payload={
            "parent_session_id": session.session_id,
            "parent_turn": session.meta.turn,
            "items_copied": len(forked.transcript.items),
        },
    )
    return forked


def _yaml_scalar(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def resolve_export_path(session: Session, explicit_path: str | None = None) -> Path:
    """Resolve the destination `.md` file path for `/export [path.md]`."""
    if explicit_path and explicit_path.strip():
        raw = Path(explicit_path.strip()).expanduser()
        return raw.resolve() if raw.is_absolute() else (session.workdir / raw).resolve()
    if session.config.export_dir:
        return (Path(session.config.export_dir).expanduser().resolve() / f"{session.session_id}.md")
    return (session.workdir / f"{session.session_id}.md").resolve()


def export_markdown(session: Session, *, include_tools: bool = False) -> str:
    """Export *session* to clean Obsidian-ready Markdown with YAML frontmatter.

    By default exports user/assistant prose only (skipping noisy tool outputs and `[btr]` meter notes);
    pass `include_tools=True` (`--full`) to include shell commands, tool results, and harness notes.
    """
    m = session.meta
    date_str = (
        _dt.datetime.fromtimestamp(m.t0, _dt.UTC).strftime("%Y-%m-%d")
        if m.t0 > 0
        else _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%d")
    )
    title = m.title or session.session_id
    model = m.model or session.config.model or ""
    lines: list[str] = [
        "---",
        f"session_id: {_yaml_scalar(session.session_id)}",
        f"title: {_yaml_scalar(title)}",
        f"model: {_yaml_scalar(model)}",
        f"date: {date_str}",
        f"workdir: {_yaml_scalar(str(session.workdir))}",
    ]
    if m.parent_id:
        lines.append(f"parent_id: {_yaml_scalar(m.parent_id)}")
    lines.extend(["---", "", f"# {title}", ""])

    blocks: list[str] = []
    for item in session.transcript.items:
        match item:
            case UserItem(content=content):
                text = content.strip()
                if text:
                    blocks.append(f"## User\n\n{text}")
            case AssistantItem(content=content, tool_calls=calls):
                parts: list[str] = []
                text = content.strip()
                if text:
                    parts.append(text)
                if include_tools and calls:
                    call_lines = [
                        f"- `{tc.description}`: `{tc.command}`" if tc.description else f"- `{tc.command}`"
                        for tc in calls
                    ]
                    parts.append("**Tool Calls**\n" + "\n".join(call_lines))
                if parts:
                    blocks.append("## Assistant\n\n" + "\n\n".join(parts))
            case ToolResultItem(call_id=cid, command=cmd, exit_code=rc, output=out):
                if not include_tools:
                    continue
                head = f"### Tool Result (`{cid}`, exit `{rc}`)" + (f" — `{cmd}`" if cmd else "")
                body = out.rstrip("\n")
                blocks.append(f"{head}\n\n```text\n{body}\n```")
            case HarnessNote(content=content):
                if not include_tools:
                    continue
                text = content.strip()
                if text:
                    blocks.append(f"> {text}")
            case CustomItem(role=role, data=data):
                content_val = data.get("content")
                body = content_val.strip() if isinstance(content_val, str) else json.dumps(dict(data), ensure_ascii=False)
                if body:
                    blocks.append(f"## {role.title()}\n\n{body}")
            case _ as unreachable:
                assert_never(unreachable)

    if blocks:
        lines.append("\n\n".join(blocks))
    else:
        lines.append("*(No conversation turns yet.)*")
    return "\n".join(lines).rstrip() + "\n"
