"""Shared slash-command parsers and dispatcher consumed by both REPL (`cli.py`) and ACP (`acp.py`)."""
from __future__ import annotations

import shlex
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import session_ops
from .config import write_bytes_atomic
from .render import sanitize_terminal_text
from .runtime import SessionRuntime
from .session import InvalidSessionIdError, Session, SessionBusy
from .shell import ShellNotFoundError
from .transcript import TranscriptValidationError

__all__ = [
    "SHARED_SLASH_COMMANDS",
    "ExportArgs",
    "MergeArgs",
    "SlashCommandResult",
    "dispatch_slash_command",
    "format_context_summary",
    "format_merge_message",
    "format_merge_meta",
    "parse_export_args",
    "parse_merge_args",
    "run_export_command",
    "run_merge_command",
]

SHARED_SLASH_COMMANDS = frozenset({"/context", "/rename", "/model", "/export", "/merge", "/rewind", "/fork"})

_MERGE_USAGE = 'Usage: /merge <branch_id> [--replay] [--summary "..."]'
_EXPORT_USAGE = "Usage: /export [path.md] [--full]"


@dataclass(slots=True, frozen=True, kw_only=True)
class ExportArgs:
    explicit_path: str | None = None
    include_tools: bool = False


@dataclass(slots=True, frozen=True, kw_only=True)
class MergeArgs:
    branch_query: str
    replay: bool = False
    summary: str | None = None


@dataclass(slots=True, frozen=True, kw_only=True)
class SlashCommandResult:
    """Result of executing one shared slash command against a `SessionRuntime`."""

    handled: bool = True
    message: str = ""
    is_error: bool = False
    meta: dict[str, Any] | None = None
    update_meta: dict[str, Any] | None = None
    new_runtime: SessionRuntime | None = None
    old_session_id: str = ""
    rewound_prompt: str = ""


def parse_export_args(rest: str) -> ExportArgs:
    """Parse `/export [path.md] [--full]` consistently across REPL and ACP."""
    tokens = shlex.split(rest) if rest else []
    include_tools = False
    explicit_path: str | None = None
    for tok in tokens:
        if tok == "--full":
            include_tools = True
        elif tok.startswith("-"):
            raise ValueError(f"{_EXPORT_USAGE} (unknown flag {tok!r})")
        elif explicit_path is None:
            explicit_path = tok
        else:
            raise ValueError(_EXPORT_USAGE)
    return ExportArgs(explicit_path=explicit_path, include_tools=include_tools)


def parse_merge_args(rest: str) -> MergeArgs:
    """Parse `/merge <branch_id> [--replay] [--summary "..."]` consistently across REPL and ACP."""
    tokens = shlex.split(rest) if rest else []
    branch_query: str | None = None
    replay = False
    summary: str | None = None
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--replay":
            replay = True
            i += 1
        elif tok == "--summary":
            if i + 1 >= len(tokens):
                raise ValueError(_MERGE_USAGE)
            summary = tokens[i + 1]
            i += 2
        elif tok.startswith("--summary="):
            summary = tok.split("=", 1)[1]
            i += 1
        elif tok.startswith("-"):
            raise ValueError(f"{_MERGE_USAGE} (unknown flag {tok!r})")
        elif branch_query is None:
            branch_query = tok
            i += 1
        else:
            raise ValueError(_MERGE_USAGE)
    if not branch_query:
        raise ValueError(_MERGE_USAGE)
    return MergeArgs(branch_query=branch_query, replay=replay, summary=summary)


def format_context_summary(
    runtime: SessionRuntime,
    *,
    show_thinking: bool | None = None,
    sanitize: bool = True,
) -> str:
    """Format the `/context` metadata block shared by REPL and ACP."""
    clean = sanitize_terminal_text if sanitize else (lambda s: s)
    parent = clean(runtime.parent_id)
    related = runtime.related_sessions(limit=8)
    children_ids = [clean(str(r["session_id"])) for r in related["children"]]
    sibling_ids = [clean(str(r["session_id"])) for r in related["siblings"]]

    lines = [
        f"session:    {runtime.session_id}",
        f"title:      {clean(runtime.title) or '(untitled)'}",
    ]
    if parent:
        lines.append(f"parent:     {parent}")
    if children_ids:
        lines.append(f"children:   {', '.join(children_ids)}  (inspect via `mem session <id>`)")
    if sibling_ids:
        lines.append(f"siblings:   {', '.join(sibling_ids)}  (inspect via `mem session <id>`)")
    lines.append(f"backend:    {runtime.provider.name} ({runtime.shell.shell_name})")
    lines.append(f"model:      {clean(runtime.model) or f'({runtime.provider.name} default)'}")
    if show_thinking is not None:
        lines.append(f"thinking:   {'on' if show_thinking else 'off'}")
    items_count = len(runtime.session.transcript.items) if runtime.session is not None else 0
    meter = (
        clean(runtime.session.status_line())
        if runtime.session is not None
        else "[btr] (not started yet)"
    )
    lines.extend(
        [
            f"transcript: {clean(str(runtime.transcript_path))}",
            f"memory_db:  {clean(str(runtime.db_path))}",
            f"items:      {items_count}",
            f"meter:      {meter}",
        ]
    )
    return "\n".join(lines)


def run_export_command(runtime: SessionRuntime, rest: str) -> tuple[Path, str]:
    """Execute `/export [path.md] [--full]`, returning `(dest_path, mode_label)`."""
    if runtime.session is None:
        raise ValueError("(nothing to export yet — submit a prompt first)")
    parsed = parse_export_args(rest)
    dest = session_ops.resolve_export_path(runtime.session, parsed.explicit_path)
    md_text = session_ops.export_markdown(runtime.session, include_tools=parsed.include_tools)
    write_bytes_atomic(dest, md_text.encode("utf-8"))
    return dest, ("full" if parsed.include_tools else "prose")


def run_merge_command(
    runtime: SessionRuntime,
    rest: str,
    *,
    resolve_open_branch: Callable[[str], Session | None] | None = None,
) -> session_ops.MergeResult:
    """Execute `/merge <branch_id> [--replay] [--summary "..."]` cleanly across REPL and ACP."""
    if runtime.session is None:
        raise ValueError("(submit a prompt first before merging a branch)")
    parsed = parse_merge_args(rest)
    branch_id = runtime.store.resolve(parsed.branch_query)
    if branch_id == runtime.session_id:
        raise ValueError("cannot merge a session into itself.")
    mode = "replay" if parsed.replay else "squash"
    if resolve_open_branch is not None:
        open_sess = resolve_open_branch(branch_id)
        if open_sess is not None:
            return session_ops.merge(runtime.session, open_sess, mode=mode, summary=parsed.summary)
    with runtime.store.open(branch_id) as branch_sess:
        return session_ops.merge(runtime.session, branch_sess, mode=mode, summary=parsed.summary)


def format_merge_message(merged: session_ops.MergeResult) -> str:
    return (
        f"Merged {merged.branch_session_id} ({merged.mode}, {merged.merged_items} item(s) "
        f"from fork index {merged.fork_item_index})."
    )


def format_merge_meta(merged: session_ops.MergeResult) -> dict[str, Any]:
    return {"mergedBranchId": merged.branch_session_id, "mode": merged.mode}


def dispatch_slash_command(
    cmd: str,
    rest: str,
    runtime: SessionRuntime,
    *,
    show_thinking: bool | None = None,
    sanitize: bool = True,
    resolve_open_branch: Callable[[str], Session | None] | None = None,
    choose_rewind_turn: Callable[[list[tuple[int, str]]], int | None] | None = None,
) -> SlashCommandResult:
    """Dispatch any of the 7 shared slash commands (`/context`, `/rename`, `/model`, `/export`, `/merge`, `/rewind`, `/fork`)."""
    match cmd:
        case "/context":
            return SlashCommandResult(
                message=format_context_summary(runtime, show_thinking=show_thinking, sanitize=sanitize),
            )

        case "/rename":
            if not rest:
                return SlashCommandResult(message="Usage: /rename <new title>")
            try:
                new_title = runtime.rename(rest)
            except ValueError as exc:
                return SlashCommandResult(message=str(exc), is_error=True)
            return SlashCommandResult(message=f"Renamed session {runtime.session_id} -> {new_title!r}")

        case "/model":
            default_lbl = f"({runtime.provider.name} default)"
            if not rest:
                return SlashCommandResult(message=f"model: {runtime.model or default_lbl}")
            new_m = runtime.set_model(rest)
            return SlashCommandResult(message=f"Switched model to: {new_m or default_lbl}")

        case "/export":
            if runtime.session is None:
                return SlashCommandResult(message="(nothing to export yet — submit a prompt first)")
            try:
                dest, mode_lbl = run_export_command(runtime, rest)
            except ValueError as exc:
                msg = str(exc)
                return SlashCommandResult(message=msg, is_error=not msg.startswith("Usage:"))
            except OSError as exc:
                return SlashCommandResult(message=f"failed to export session: {exc}", is_error=True)
            return SlashCommandResult(
                message=f"Exported ({mode_lbl}) to {dest}",
                meta={"exportPath": str(dest)},
            )

        case "/merge":
            if runtime.session is None:
                return SlashCommandResult(message="(submit a prompt first before merging a branch)")
            try:
                merged = run_merge_command(runtime, rest, resolve_open_branch=resolve_open_branch)
            except (
                FileNotFoundError,
                InvalidSessionIdError,
                SessionBusy,
                TranscriptValidationError,
                ValueError,
                OSError,
            ) as exc:
                msg = str(exc)
                return SlashCommandResult(message=msg, is_error=not msg.startswith("Usage:"))
            return SlashCommandResult(
                message=format_merge_message(merged),
                meta=format_merge_meta(merged),
            )

        case "/rewind":
            if runtime.session is None:
                return SlashCommandResult(message="(no user turns in transcript to rewind)")
            turns = runtime.session.list_user_turns()
            if not turns:
                return SlashCommandResult(message="(no user turns in transcript to rewind)")
            choice_num: int | None = None
            if rest:
                try:
                    choice_num = int(rest)
                except ValueError:
                    return SlashCommandResult(message="Usage: /rewind [turn_number]")
            elif choose_rewind_turn is not None:
                choice_num = choose_rewind_turn(turns)
                if choice_num is None:
                    return SlashCommandResult(message="")
            else:
                listing = "\n".join(f"{n}. {prev[:80]}" for n, prev in turns)
                return SlashCommandResult(message=f"Usage: /rewind <turn_number>\n\n{listing}")
            try:
                rw = session_ops.rewind(runtime.session, choice_num)
            except ValueError as exc:
                return SlashCommandResult(message=str(exc), is_error=True)
            return SlashCommandResult(
                message=(
                    f"Rewound before prompt #{rw.turn_number} "
                    f"(removed {rw.removed_items} items, {rw.remaining_items} remaining; "
                    "history preserved in memory.db)."
                ),
                rewound_prompt=rw.rewound_prompt,
            )

        case "/fork":
            old_id = runtime.session_id
            try:
                forked = runtime.spawn_fork(title=rest or None)
            except (ValueError, OSError, ShellNotFoundError) as exc:
                return SlashCommandResult(message=str(exc), is_error=True)
            return SlashCommandResult(
                message=f"Forked {old_id} -> {forked.session_id} (title: {forked.title!r}).",
                new_runtime=forked,
                old_session_id=old_id,
                meta={"forkedSessionId": forked.session_id},
                update_meta={"btr_forked_session_id": forked.session_id, "btr_parent_session_id": old_id},
            )

        case _:
            return SlashCommandResult(handled=False)
