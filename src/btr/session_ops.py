"""Ring 3 pure composable session workflows built strictly on Ring 2 (`SessionStore` + `Session`)."""
from __future__ import annotations

from dataclasses import dataclass

from .session import Session, SessionStore
from .types import AssistantItem, EventType, HarnessNote, UserItem

__all__ = [
    "RewindResult",
    "fork",
    "rename",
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
