"""Ring 3 pure composable session workflows built strictly on Ring 2 (`SessionStore` + `Session`)."""
from __future__ import annotations

import datetime as _dt
import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, assert_never

from .session import Session, SessionStore
from .types import AssistantItem, CustomItem, EventType, HarnessNote, ToolResultItem, TranscriptItem, UserItem

__all__ = [
    "MergeResult",
    "RewindResult",
    "export_markdown",
    "fork",
    "merge",
    "rename",
    "resolve_export_path",
    "rewind",
    "set_model",
]


@dataclass(slots=True, frozen=True, kw_only=True)
class MergeResult:
    """Outcome summary returned by `merge()`."""

    branch_session_id: str
    mode: Literal["squash", "replay"]
    fork_item_index: int
    merged_items: int
    summary: str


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

    if session.meta.fork_item_index is not None and item_idx < session.meta.fork_item_index:
        session.update_meta(fork_item_index=item_idx)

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
    fork_item_index = len(session.transcript.items)
    forked.update_meta(
        model=session.meta.model,
        fork_item_index=fork_item_index,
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
            "fork_item_index": fork_item_index,
            "items_copied": len(forked.transcript.items),
        },
    )
    return forked


def _item_identity_key(item: TranscriptItem) -> tuple[str, str]:
    match item:
        case UserItem(id=iid):
            return ("user", iid)
        case AssistantItem(id=iid):
            return ("assistant", iid)
        case ToolResultItem(id=iid):
            return ("tool", iid)
        case HarnessNote(id=iid):
            return ("harness", iid)
        case CustomItem(role=role, data=data):
            return (f"custom:{role}", json.dumps(dict(data), sort_keys=True, ensure_ascii=False))
        case _ as unreachable:
            assert_never(unreachable)


def _common_prefix_len(left: Sequence[TranscriptItem], right: Sequence[TranscriptItem]) -> int:
    n = min(len(left), len(right))
    i = 0
    while i < n and _item_identity_key(left[i]) == _item_identity_key(right[i]):
        i += 1
    return i


def _resolve_fork_point(target: Session, branch: Session) -> int:
    lcp = _common_prefix_len(target.transcript.items, branch.transcript.items)
    recorded = branch.meta.fork_item_index
    if branch.meta.parent_id == target.session_id and recorded is not None:
        clamped = min(recorded, len(branch.transcript.items))
        if lcp == 0 or lcp >= clamped:
            return clamped
    return lcp


def _default_branch_summary(branch: Session, divergence: Sequence[TranscriptItem]) -> str:
    for item in reversed(divergence):
        if isinstance(item, AssistantItem) and item.content.strip():
            text = item.content.strip()
            return text if len(text) <= 1500 else text[:1497] + "..."
    user_previews = [
        it.content.strip().splitlines()[0][:120]
        for it in divergence
        if isinstance(it, UserItem) and it.content.strip()
    ]
    if user_previews:
        return "Explored: " + "; ".join(user_previews[:3])
    return f"Merged {len(divergence)} item(s) from {branch.session_id}"


def _validate_replay_pairing(target_items: Sequence[TranscriptItem], divergence: Sequence[TranscriptItem]) -> None:
    known_call_ids: set[str] = set()
    for it in target_items:
        if isinstance(it, AssistantItem):
            for tc in it.tool_calls:
                if tc.id:
                    known_call_ids.add(tc.id)

    div_call_ids: set[str] = set()
    div_answered: set[str] = set()
    for idx, it in enumerate(divergence):
        if isinstance(it, AssistantItem):
            for tc in it.tool_calls:
                if tc.id:
                    div_call_ids.add(tc.id)
                    known_call_ids.add(tc.id)
        elif isinstance(it, ToolResultItem) and it.call_id:
            if it.call_id not in known_call_ids:
                raise ValueError(
                    f"replay merge failed: divergence item[{idx}] has tool result for unknown call_id {it.call_id!r}"
                )
            div_answered.add(it.call_id)

    unanswered = sorted(div_call_ids - div_answered)
    if unanswered:
        raise ValueError(
            f"replay merge failed: branch has unanswered tool_call(s) {unanswered} in divergence slice"
        )


def merge(
    target: Session,
    branch: Session,
    *,
    mode: Literal["squash", "replay"] = "squash",
    summary: str | None = None,
) -> MergeResult:
    """Fold *branch*'s post-fork divergence into *target* (`squash` summary or verbatim `replay`)."""
    if mode not in ("squash", "replay"):
        raise ValueError(f"merge mode must be 'squash' or 'replay', got {mode!r}")
    if target.session_id == branch.session_id:
        raise ValueError("cannot merge a session into itself")

    fork_idx = _resolve_fork_point(target, branch)
    divergence = list(branch.transcript.items[fork_idx:])
    if not divergence:
        raise ValueError(f"branch {branch.session_id!r} has no new turns after fork point to merge")

    branch_label = f"{branch.session_id} ({branch.meta.title})" if branch.meta.title else branch.session_id

    if mode == "squash":
        summary_text = (summary or "").strip() or _default_branch_summary(branch, divergence)
        note_content = (
            f"[merged branch {branch_label} — {len(divergence)} item(s) squashed]:\n"
            f"{summary_text}\n"
            f"(Full raw branch trace archived in memory.db; inspect via `mem session {branch.session_id}`.)"
        )
        new_items = [
            *target.transcript.items,
            HarnessNote(id=f"h_{uuid.uuid4().hex[:8]}", content=note_content),
        ]
        merged_count = len(divergence)
    else:
        _validate_replay_pairing(target.transcript.items, divergence)
        summary_text = (summary or "").strip() or f"Replayed {len(divergence)} item(s) from {branch_label}"
        header_note = HarnessNote(
            id=f"h_{uuid.uuid4().hex[:8]}",
            content=f"[merged branch {branch_label} via replay — {len(divergence)} item(s)]",
        )
        new_items = [*target.transcript.items, header_note, *divergence]
        merged_count = len(divergence)

    target.replace_transcript(
        new_items,
        reason=f"Merged branch {branch.session_id} ({mode}, {merged_count} item(s)): {summary_text[:200]}",
        event_type=EventType.SESSION_MERGE,
        payload={
            "target_session_id": target.session_id,
            "branch_session_id": branch.session_id,
            "mode": mode,
            "fork_item_index": fork_idx,
            "merged_items": merged_count,
            "summary": summary_text,
        },
    )
    return MergeResult(
        branch_session_id=branch.session_id,
        mode=mode,
        fork_item_index=fork_idx,
        merged_items=merged_count,
        summary=summary_text,
    )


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
