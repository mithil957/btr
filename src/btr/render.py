"""Compact Rich-backed terminal styling, startup banner, Markdown renderer, and event observer."""
from __future__ import annotations

import io
import os
import re
import shutil
import sys
from collections.abc import Callable
from typing import Any, ClassVar, TextIO, assert_never

from rich.console import Console, ConsoleOptions, RenderResult
from rich.markdown import Heading, Markdown
from rich.text import Text
from rich.theme import Theme

from . import __version__
from .events import (
    HarnessEvent,
    ModelCallEvent,
    ProgressEvent,
    RunFinishedEvent,
    StreamResetEvent,
    TextDeltaEvent,
    ThoughtDeltaEvent,
    ThoughtEvent,
    ToolEndEvent,
    ToolStartEvent,
    TranscriptEditErrorEvent,
    TranscriptEditEvent,
    TranscriptRollbackEvent,
    TurnDoneEvent,
)

RESET = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"
ITALIC = "\x1b[3m"
RED = "\x1b[31m"
GREEN = "\x1b[32m"
YELLOW = "\x1b[33m"
BLUE = "\x1b[34m"
MAGENTA = "\x1b[35m"
CYAN = "\x1b[36m"

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_CSI_RE = re.compile(r"(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]")
_OSC_RE = re.compile(r"(?:\x1b\]|\x9d)[^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c)")
_ESC_OTHER_RE = re.compile(r"\x1b[@-Z\\-_]")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_CTRL_KEEP_WS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

_COMPACT_THEME = Theme(
    {
        "markdown.h1": "bold cyan",
        "markdown.h2": "bold cyan",
        "markdown.h3": "bold",
        "markdown.h4": "bold",
        "markdown.code": "cyan",
        "markdown.code_block": "cyan",
        "markdown.block_quote": "italic",
        "markdown.item.bullet": "cyan",
        "markdown.item.number": "cyan",
        "markdown.link": "bold",
        "markdown.link_url": "dim",
        "markdown.hr": "dim",
    }
)


class _CompactHeading(Heading):
    """Compact left-aligned Markdown heading without Rich's heavy centered H1 panel box."""

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        text = self.text.copy()
        text.justify = "left"
        style = "bold cyan" if self.tag in ("h1", "h2") else "bold"
        text.stylize(style, 0, len(text))
        yield text


class _CompactMarkdown(Markdown):
    elements: ClassVar[dict[str, type[Any]]] = {**Markdown.elements, "heading_open": _CompactHeading}


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", _OSC_RE.sub("", text))


def sanitize_terminal_text(text: str) -> str:
    """Strip ANSI CSI/OSC escape sequences and ASCII/C1 control bytes from untrusted single-line labels."""
    s = _OSC_RE.sub("", text)
    s = _CSI_RE.sub("", s)
    s = _ESC_OTHER_RE.sub("", s)
    return _CTRL_RE.sub(" ", s)


def sanitize_markdown_text(text: str) -> str:
    """Strip untrusted OSC/CSI/ESC sequences and C0/C1 control bytes while preserving newlines and tabs."""
    s = _OSC_RE.sub("", text)
    s = _CSI_RE.sub("", s)
    s = _ESC_OTHER_RE.sub("", s)
    s = s.replace("\r\n", "\n").replace("\r", "")
    return _CTRL_KEEP_WS_RE.sub("", s)


def supports_color(stream: TextIO | None = None) -> bool:
    """Return True when ANSI styling is appropriate for *stream*."""
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM", "").lower() == "dumb":
        return False
    target = stream if stream is not None else sys.stdout
    isatty = getattr(target, "isatty", None)
    if not (isatty and isatty()):
        return False
    console = Console(file=target, force_terminal=None)
    return console.is_terminal


def _term_width(explicit: int | None = None) -> int:
    if explicit is not None and explicit > 0:
        return explicit
    try:
        return max(40, shutil.get_terminal_size((88, 24)).columns)
    except OSError:
        return 88


def _style(text: str, *codes: str, color: bool) -> str:
    if not color or not codes or not text:
        return text
    return "".join(codes) + text + RESET


def render_banner(
    *,
    session_id: str,
    title: str = "",
    provider: str = "",
    shell: str = "",
    model: str = "",
    workdir: str = "",
    memory_sessions: int = 0,
    memory_events: int = 0,
    resumed: bool = False,
    parent_id: str = "",
    show_thinking: bool = True,
    color: bool = True,
    width: int | None = None,
) -> str:
    """Render a crisp, low-noise startup banner for interactive `btr` sessions."""
    w = min(max(_term_width(width), 56), 100)
    header_label = f" btr {__version__} "
    rule_len = max(6, w - len(header_label) - 5)

    default_model_label = f"{provider} default" if provider else "default"
    model_label = sanitize_terminal_text(model) or default_model_label
    think_label = "on" if show_thinking else "off"
    state_tag = "resumed" if resumed else "new"
    safe_title = sanitize_terminal_text(title)
    safe_workdir = sanitize_terminal_text(workdir)
    title_part = f"  ({safe_title})" if safe_title else ""
    mem_part = f"{memory_sessions:,} sessions / {memory_events:,} events"

    top = _style(" ╭─", DIM, color=color) + _style(header_label, BOLD, CYAN, color=color) + _style("─" * rule_len, DIM, color=color)
    rail = _style(" │  ", DIM, color=color)

    lines = [
        top,
        rail
        + _style("session : ", DIM, color=color)
        + _style(session_id, BOLD, color=color)
        + _style(f" [{state_tag}]", DIM, color=color)
        + _style(title_part, CYAN, color=color),
    ]
    if parent_id:
        lines.append(rail + _style("forked  : ", DIM, color=color) + _style(f"from {parent_id}", MAGENTA, color=color))
    if provider or shell:
        backend_bits = [b for b in (provider, shell) if b]
        lines.append(
            rail
            + _style("backend : ", DIM, color=color)
            + _style(" · ".join(backend_bits), CYAN, color=color)
            + _style("  ·  model: ", DIM, color=color)
            + _style(model_label, color=color)
        )
        lines.append(
            rail
            + _style("thinking: ", DIM, color=color)
            + _style(think_label, GREEN if show_thinking else DIM, color=color)
            + _style("  ·  memory: ", DIM, color=color)
            + _style(mem_part, color=color)
        )
    else:
        lines.append(
            rail
            + _style("model   : ", DIM, color=color)
            + _style(model_label, color=color)
            + _style("  ·  thinking: ", DIM, color=color)
            + _style(think_label, GREEN if show_thinking else DIM, color=color)
            + _style("  ·  memory: ", DIM, color=color)
            + _style(mem_part, color=color)
        )
    lines.append(rail + _style("workdir : ", DIM, color=color) + safe_workdir)
    cmds = "/edit  /export  /resume  /rewind  /fork  /merge  /rename  /thinking  /context  /model  /new  /quit"
    lines.append(_style(" ╰─ ", DIM, color=color) + _style(cmds, DIM, color=color))
    return "\n".join(lines)


def render_markdown(text: str, *, color: bool = True, width: int | None = None) -> str:
    """Pretty-print Markdown with compact Rich styling after stripping untrusted terminal escape sequences."""
    if not text:
        return text
    clean = sanitize_markdown_text(text)
    if not color or not clean:
        return clean

    w = min(max(_term_width(width), 40), 100)
    buf = io.StringIO()
    console = Console(
        file=buf,
        force_terminal=True,
        color_system="standard",
        width=w,
        theme=_COMPACT_THEME,
        highlight=False,
        legacy_windows=False,
    )
    console.print(
        _CompactMarkdown(
            clean,
            code_theme="ansi_dark",
            inline_code_theme="ansi_dark",
            hyperlinks=False,
        )
    )
    return "\n".join(line.rstrip() for line in buf.getvalue().splitlines()).rstrip("\n")


def make_event_renderer(
    *,
    stream: TextIO | None = None,
    text_stream: TextIO | None = None,
    color: bool | None = None,
    get_show_thinking: Callable[[], bool] | None = None,
) -> Callable[[HarnessEvent], None]:
    """Build a styled stderr renderer consuming typed `HarnessEvent`s (including live streaming deltas)."""
    target = stream if stream is not None else sys.stderr
    use_color = supports_color(target) if color is None else color
    stream_state = {
        "in_thought": False,
        "thought_bol": True,
        "streamed_thought": False,
        "streamed_text": False,
        "text_needs_nl": False,
    }

    def _emit(line: str) -> None:
        print(line, file=target, flush=True)

    def _close_thought_stream() -> None:
        if stream_state["in_thought"]:
            if not stream_state["thought_bol"]:
                target.write("\n")
            _emit(_style("  ╰─", DIM, color=use_color))
            stream_state["in_thought"] = False
            stream_state["thought_bol"] = True

    def _close_text_stream() -> None:
        if stream_state["text_needs_nl"] and text_stream is not None:
            text_stream.write("\n")
            text_stream.flush()
            stream_state["text_needs_nl"] = False

    def _render(event: HarnessEvent) -> None:
        match event:
            case ModelCallEvent(turn=turn, reset=reset):
                _close_thought_stream()
                _close_text_stream()
                stream_state["streamed_thought"] = False
                stream_state["streamed_text"] = False
                tag = _style(" (reset)", YELLOW, color=use_color) if reset else ""
                _emit(_style(f"◆ turn {turn} · thinking…", DIM, color=use_color) + tag)
            case ThoughtDeltaEvent(text=raw_chunk):
                if get_show_thinking is not None and not get_show_thinking():
                    return
                chunk = sanitize_markdown_text(raw_chunk)
                if not chunk:
                    return
                if not stream_state["in_thought"]:
                    _emit(_style("  ╭─ thought", DIM, color=use_color))
                    stream_state["in_thought"] = True
                    stream_state["thought_bol"] = True
                stream_state["streamed_thought"] = True
                parts = chunk.split("\n")
                for idx, piece in enumerate(parts):
                    if idx > 0:
                        target.write("\n")
                        stream_state["thought_bol"] = True
                    if piece:
                        if stream_state["thought_bol"]:
                            target.write(_style("  │ ", DIM, color=use_color))
                            stream_state["thought_bol"] = False
                        target.write(_style(piece, DIM, ITALIC, color=use_color))
                target.flush()
            case ThoughtEvent(text=raw_thought):
                _close_thought_stream()
                if stream_state["streamed_thought"]:
                    stream_state["streamed_thought"] = False
                    return
                if get_show_thinking is not None and not get_show_thinking():
                    return
                thought = sanitize_markdown_text(raw_thought).strip()
                if not thought:
                    return
                _emit(_style("  ╭─ thought", DIM, color=use_color))
                for tl in thought.splitlines():
                    _emit(_style("  │ ", DIM, color=use_color) + _style(tl, DIM, ITALIC, color=use_color))
                _emit(_style("  ╰─", DIM, color=use_color))
            case TextDeltaEvent(text=raw_chunk):
                _close_thought_stream()
                chunk = sanitize_markdown_text(raw_chunk)
                if not chunk or text_stream is None:
                    return
                if not stream_state["streamed_text"]:
                    text_stream.write("\n")
                stream_state["streamed_text"] = True
                stream_state["text_needs_nl"] = not chunk.endswith("\n")
                text_stream.write(chunk)
                text_stream.flush()
            case StreamResetEvent(reason=raw_reason):
                _close_thought_stream()
                _close_text_stream()
                stream_state["streamed_thought"] = False
                stream_state["streamed_text"] = False
                safe_reason = sanitize_terminal_text(raw_reason)
                _emit("  " + _style(f"↻ stream interrupted ({safe_reason}); retrying…", YELLOW, color=use_color))
            case ProgressEvent(text=raw_text):
                _close_thought_stream()
                _close_text_stream()
                if stream_state["streamed_text"]:
                    return
                text = sanitize_markdown_text(raw_text).strip()
                if text:
                    for idx, pl in enumerate(text.splitlines()):
                        prefix = "  ▸ " if idx == 0 else "    "
                        _emit(_style(prefix, DIM, color=use_color) + _style(pl, DIM, color=use_color))
            case ToolStartEvent(call=call):
                _close_thought_stream()
                _close_text_stream()
                label = sanitize_terminal_text(call.description or call.command or "shell")
                _emit("  " + _style("$ ", CYAN, BOLD, color=use_color) + _style(label, CYAN, color=use_color))
            case ToolEndEvent(exit_code=rc, duration_s=dur, killed=killed):
                if killed:
                    _emit("    " + _style(f"✗ timeout ({dur:.1f}s)", RED, color=use_color))
                elif rc == 0:
                    _emit("    " + _style(f"✓ exit 0 ({dur:.1f}s)", GREEN, color=use_color))
                else:
                    _emit("    " + _style(f"✗ exit {rc} ({dur:.1f}s)", RED, color=use_color))
            case TranscriptEditEvent(
                items_before=items_before,
                items_after=items_after,
                bytes_before=b0,
                bytes_after=b1,
            ):
                pct = f", {round((b1 - b0) / b0 * 100):+d}%" if b0 > 0 else ""
                _emit(
                    "  "
                    + _style(
                        f"◆ transcript.json edited ({items_before} -> {items_after} items, "
                        f"{b0:,} -> {b1:,} bytes{pct})",
                        MAGENTA,
                        BOLD,
                        color=use_color,
                    )
                )
            case TranscriptEditErrorEvent(error=err):
                safe_err = sanitize_terminal_text(err)
                _emit("  " + _style(f"! transcript.json edit error: {safe_err}", YELLOW, color=use_color))
            case TranscriptRollbackEvent(error=err):
                _close_thought_stream()
                _close_text_stream()
                safe_err = sanitize_terminal_text(err)
                _emit("  " + _style(f"! rolled back transcript.json: {safe_err}", RED, color=use_color))
            case TurnDoneEvent(meter=raw_meter):
                _close_thought_stream()
                _close_text_stream()
                meter = sanitize_terminal_text(raw_meter).strip()
                if meter:
                    _emit(_style(f"  {meter}", DIM, color=use_color))
            case RunFinishedEvent():
                _close_thought_stream()
                _close_text_stream()
            case _:
                assert_never(event)

    return _render


def render_session_picker(
    sessions: list[dict[str, Any]],
    *,
    current_id: str = "",
    color: bool = True,
) -> str:
    """Format a numbered list of recent `btr` sessions for `/resume`."""
    if not sessions:
        return "(no saved btr sessions)"
    lines = [_style("Recent btr sessions:", BOLD, color=color)]
    for i, s in enumerate(sessions, 1):
        sid = str(s.get("session_id") or "")
        mark = _style("*", GREEN, BOLD, color=color) if sid == current_id else " "
        updated = str(s.get("updated_at") or "")[:19].replace("T", " ")
        title = sanitize_terminal_text(str(s.get("title") or "(untitled)"))
        if len(title) > 52:
            title = title[:49] + "..."
        cwd = sanitize_terminal_text(str(s.get("cwd") or ""))
        if len(cwd) > 32:
            cwd = "…" + cwd[-31:]
        lines.append(
            f" {mark} "
            + _style(f"{i:>2}.", CYAN, BOLD, color=color)
            + f" {sid}  "
            + _style(updated, DIM, color=color)
            + f"  {title}"
            + (_style(f"  [{cwd}]", DIM, color=color) if cwd else "")
        )
    return "\n".join(lines)


def render_rewind_picker(turns: list[tuple[int, str]], *, color: bool = True) -> str:
    """Format numbered user prompts in the active transcript for `/rewind`."""
    if not turns:
        return "(no user turns in transcript to rewind)"
    lines = [_style("Rewind conversation to BEFORE which prompt? (workspace files stay untouched)", BOLD, color=color)]
    for idx, preview in turns:
        short = sanitize_terminal_text(preview)
        if len(short) > 76:
            short = short[:73] + "..."
        lines.append("  " + _style(f"{idx:>2}.", CYAN, BOLD, color=color) + f" {short}")
    return "\n".join(lines)


def render_refresher(exchanges: list[tuple[str, str]], *, color: bool = True) -> str:
    """Render a compact recap of the last couple of exchanges when resuming a session."""
    if not exchanges:
        return ""
    lines = [_style("Recent context:", DIM, color=color)]
    for role, preview in exchanges:
        short = sanitize_terminal_text(preview)
        if len(short) > 96:
            short = short[:93] + "..."
        tag = _style("you: ", CYAN, BOLD, color=color) if role == "user" else _style("btr: ", GREEN, BOLD, color=color)
        lines.append("  " + tag + _style(short, DIM, color=color))
    return "\n".join(lines)


# Keep Text re-exported for callers needing safe Rich markup-free rendering.
__all__ = [
    "BLUE",
    "BOLD",
    "CYAN",
    "DIM",
    "GREEN",
    "ITALIC",
    "MAGENTA",
    "RED",
    "RESET",
    "YELLOW",
    "Text",
    "make_event_renderer",
    "render_banner",
    "render_markdown",
    "render_refresher",
    "render_rewind_picker",
    "render_session_picker",
    "sanitize_markdown_text",
    "sanitize_terminal_text",
    "strip_ansi",
    "supports_color",
]
