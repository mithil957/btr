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

RESET, BOLD, DIM, ITALIC = "\x1b[0m", "\x1b[1m", "\x1b[2m", "\x1b[3m"
RED, GREEN, YELLOW, BLUE, MAGENTA, CYAN = "\x1b[31m", "\x1b[32m", "\x1b[33m", "\x1b[34m", "\x1b[35m", "\x1b[36m"

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_CSI_RE = re.compile(r"(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]")
_OSC_RE = re.compile(r"(?:\x1b\]|\x9d)[^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c)")
_ESC_OTHER_RE = re.compile(r"\x1b[@-Z\\-_]")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_CTRL_KEEP_WS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

_COMPACT_THEME = Theme({
    "markdown.h1": "bold cyan", "markdown.h2": "bold cyan", "markdown.h3": "bold", "markdown.h4": "bold",
    "markdown.code": "cyan", "markdown.code_block": "cyan", "markdown.block_quote": "italic",
    "markdown.item.bullet": "cyan", "markdown.item.number": "cyan", "markdown.link": "bold",
    "markdown.link_url": "dim", "markdown.hr": "dim",
})


class _CompactHeading(Heading):
    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        text = self.text.copy()
        text.justify = "left"
        text.stylize("bold cyan" if self.tag in ("h1", "h2") else "bold", 0, len(text))
        yield text


class _CompactMarkdown(Markdown):
    elements: ClassVar[dict[str, type[Any]]] = {**Markdown.elements, "heading_open": _CompactHeading}


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", _OSC_RE.sub("", text))


def sanitize_terminal_text(text: str) -> str:
    return _CTRL_RE.sub(" ", _ESC_OTHER_RE.sub("", _CSI_RE.sub("", _OSC_RE.sub("", text))))


def sanitize_markdown_text(text: str) -> str:
    s = _ESC_OTHER_RE.sub("", _CSI_RE.sub("", _OSC_RE.sub("", text))).replace("\r\n", "\n").replace("\r", "")
    return _CTRL_KEEP_WS_RE.sub("", s)


def supports_color(stream: TextIO | None = None) -> bool:
    if os.environ.get("NO_COLOR") or os.environ.get("TERM", "").lower() == "dumb":
        return False
    target = stream if stream is not None else sys.stdout
    isatty = getattr(target, "isatty", None)
    return bool(isatty and isatty() and Console(file=target, force_terminal=None).is_terminal)


def _term_width(explicit: int | None = None) -> int:
    if explicit is not None and explicit > 0:
        return explicit
    try:
        return max(40, shutil.get_terminal_size((88, 24)).columns)
    except OSError:
        return 88


def _style(text: str, *codes: str, color: bool) -> str:
    return ("".join(codes) + text + RESET) if (color and codes and text) else text


def render_banner(
    *, session_id: str, title: str = "", provider: str = "", shell: str = "", model: str = "",
    workdir: str = "", memory_sessions: int = 0, memory_events: int = 0, resumed: bool = False,
    parent_id: str = "", show_thinking: bool = True, color: bool = True, width: int | None = None,
) -> str:
    w = min(max(_term_width(width), 56), 100)
    hdr = f" btr {__version__} "
    rail = _style(" │  ", DIM, color=color)
    model_lbl = sanitize_terminal_text(model) or (f"{provider} default" if provider else "default")
    think_lbl, mem_part = ("on" if show_thinking else "off"), f"{memory_sessions:,} sessions / {memory_events:,} events"
    title_part = f"  ({t})" if (t := sanitize_terminal_text(title)) else ""
    lines = [
        _style(" ╭─", DIM, color=color) + _style(hdr, BOLD, CYAN, color=color) + _style("─" * max(6, w - len(hdr) - 5), DIM, color=color),
        rail + _style("session : ", DIM, color=color) + _style(session_id, BOLD, color=color) + _style(f" [{'resumed' if resumed else 'new'}]", DIM, color=color) + _style(title_part, CYAN, color=color),
        *([rail + _style("forked  : ", DIM, color=color) + _style(f"from {parent_id}", MAGENTA, color=color)] if parent_id else []),
    ]
    if provider or shell:
        lines += [
            rail + _style("backend : ", DIM, color=color) + _style(" · ".join(b for b in (provider, shell) if b), CYAN, color=color) + _style("  ·  model: ", DIM, color=color) + _style(model_lbl, color=color),
            rail + _style("thinking: ", DIM, color=color) + _style(think_lbl, GREEN if show_thinking else DIM, color=color) + _style("  ·  memory: ", DIM, color=color) + _style(mem_part, color=color),
        ]
    else:
        lines.append(rail + _style("model   : ", DIM, color=color) + _style(model_lbl, color=color) + _style("  ·  thinking: ", DIM, color=color) + _style(think_lbl, GREEN if show_thinking else DIM, color=color) + _style("  ·  memory: ", DIM, color=color) + _style(mem_part, color=color))
    lines += [
        rail + _style("workdir : ", DIM, color=color) + sanitize_terminal_text(workdir),
        _style(" ╰─ ", DIM, color=color) + _style("/edit  /export  /resume  /rewind  /fork  /merge  /rename  /thinking  /context  /model  /new  /quit", DIM, color=color),
    ]
    return "\n".join(lines)


def render_markdown(text: str, *, color: bool = True, width: int | None = None) -> str:
    if not text:
        return text
    clean = sanitize_markdown_text(text)
    if not color or not clean:
        return clean
    buf = io.StringIO()
    Console(file=buf, force_terminal=True, color_system="standard", width=min(max(_term_width(width), 40), 100), theme=_COMPACT_THEME, highlight=False, legacy_windows=False).print(
        _CompactMarkdown(clean, code_theme="ansi_dark", inline_code_theme="ansi_dark", hyperlinks=False)
    )
    return "\n".join(line.rstrip() for line in buf.getvalue().splitlines()).rstrip("\n")


def make_event_renderer(
    *, stream: TextIO | None = None, text_stream: TextIO | None = None,
    color: bool | None = None, get_show_thinking: Callable[[], bool] | None = None,
) -> Callable[[HarnessEvent], None]:
    target = stream if stream is not None else sys.stderr
    use_color = supports_color(target) if color is None else color
    st = {"in_thought": False, "thought_bol": True, "streamed_thought": False, "streamed_text": False, "text_needs_nl": False}
    emit = lambda line: print(line, file=target, flush=True)  # noqa: E731

    def _close_thought() -> None:
        if st["in_thought"]:
            if not st["thought_bol"]:
                target.write("\n")
            emit(_style("  ╰─", DIM, color=use_color))
            st["in_thought"], st["thought_bol"] = False, True

    def _close_text() -> None:
        if st["text_needs_nl"] and text_stream is not None:
            text_stream.write("\n")
            text_stream.flush()
            st["text_needs_nl"] = False

    def _close_all() -> None:
        _close_thought()
        _close_text()

    def _render(event: HarnessEvent) -> None:
        match event:
            case ModelCallEvent(turn=turn, reset=reset):
                _close_all()
                st["streamed_thought"] = st["streamed_text"] = False
                emit(_style(f"◆ turn {turn} · thinking…", DIM, color=use_color) + (_style(" (reset)", YELLOW, color=use_color) if reset else ""))
            case ThoughtDeltaEvent(text=raw):
                if (get_show_thinking is not None and not get_show_thinking()) or not (chunk := sanitize_markdown_text(raw)):
                    return
                if not st["in_thought"]:
                    emit(_style("  ╭─ thought", DIM, color=use_color))
                    st["in_thought"] = st["thought_bol"] = True
                st["streamed_thought"] = True
                for idx, piece in enumerate(chunk.split("\n")):
                    if idx > 0:
                        target.write("\n")
                        st["thought_bol"] = True
                    if piece:
                        if st["thought_bol"]:
                            target.write(_style("  │ ", DIM, color=use_color))
                            st["thought_bol"] = False
                        target.write(_style(piece, DIM, ITALIC, color=use_color))
                target.flush()
            case ThoughtEvent(text=raw):
                _close_thought()
                if st["streamed_thought"]:
                    st["streamed_thought"] = False
                    return
                if (get_show_thinking is not None and not get_show_thinking()) or not (thought := sanitize_markdown_text(raw).strip()):
                    return
                emit(_style("  ╭─ thought", DIM, color=use_color))
                for tl in thought.splitlines():
                    emit(_style("  │ ", DIM, color=use_color) + _style(tl, DIM, ITALIC, color=use_color))
                emit(_style("  ╰─", DIM, color=use_color))
            case TextDeltaEvent(text=raw):
                _close_thought()
                if text_stream is None or not (chunk := sanitize_markdown_text(raw)):
                    return
                if not st["streamed_text"]:
                    text_stream.write("\n")
                st["streamed_text"], st["text_needs_nl"] = True, not chunk.endswith("\n")
                text_stream.write(chunk)
                text_stream.flush()
            case StreamResetEvent(reason=raw):
                _close_all()
                st["streamed_thought"] = st["streamed_text"] = False
                emit("  " + _style(f"↻ stream interrupted ({sanitize_terminal_text(raw)}); retrying…", YELLOW, color=use_color))
            case ProgressEvent(text=raw):
                _close_all()
                if not st["streamed_text"] and (text := sanitize_markdown_text(raw).strip()):
                    for idx, pl in enumerate(text.splitlines()):
                        emit(_style("  ▸ " if idx == 0 else "    ", DIM, color=use_color) + _style(pl, DIM, color=use_color))
            case ToolStartEvent(call=call):
                _close_all()
                emit("  " + _style("$ ", CYAN, BOLD, color=use_color) + _style(sanitize_terminal_text(call.description or call.command or "shell"), CYAN, color=use_color))
            case ToolEndEvent(exit_code=rc, duration_s=dur, killed=killed):
                lbl, col = (f"✗ timeout ({dur:.1f}s)", RED) if killed else ((f"✓ exit 0 ({dur:.1f}s)", GREEN) if rc == 0 else (f"✗ exit {rc} ({dur:.1f}s)", RED))
                emit("    " + _style(lbl, col, color=use_color))
            case TranscriptEditEvent(items_before=ib, items_after=ia, bytes_before=b0, bytes_after=b1):
                pct = f", {round((b1 - b0) / b0 * 100):+d}%" if b0 > 0 else ""
                emit("  " + _style(f"◆ transcript.json edited ({ib} -> {ia} items, {b0:,} -> {b1:,} bytes{pct})", MAGENTA, BOLD, color=use_color))
            case TranscriptEditErrorEvent(error=err):
                emit("  " + _style(f"! transcript.json edit error: {sanitize_terminal_text(err)}", YELLOW, color=use_color))
            case TranscriptRollbackEvent(error=err):
                _close_all()
                emit("  " + _style(f"! rolled back transcript.json: {sanitize_terminal_text(err)}", RED, color=use_color))
            case TurnDoneEvent(meter=raw):
                _close_all()
                if meter := sanitize_terminal_text(raw).strip():
                    emit(_style(f"  {meter}", DIM, color=use_color))
            case RunFinishedEvent():
                _close_all()
            case _:
                assert_never(event)

    return _render


def render_session_picker(sessions: list[dict[str, Any]], *, current_id: str = "", color: bool = True) -> str:
    if not sessions:
        return "(no saved btr sessions)"
    lines = [_style("Recent btr sessions:", BOLD, color=color)]
    for i, s in enumerate(sessions, 1):
        sid = str(s.get("session_id") or "")
        mark = _style("*", GREEN, BOLD, color=color) if sid == current_id else " "
        upd = str(s.get("updated_at") or "")[:19].replace("T", " ")
        title = sanitize_terminal_text(str(s.get("title") or "(untitled)"))
        title = title if len(title) <= 52 else title[:49] + "..."
        cwd = sanitize_terminal_text(str(s.get("cwd") or ""))
        cwd = cwd if len(cwd) <= 32 else "…" + cwd[-31:]
        lines.append(f" {mark} {_style(f'{i:>2}.', CYAN, BOLD, color=color)} {sid}  {_style(upd, DIM, color=color)}  {title}" + (_style(f"  [{cwd}]", DIM, color=color) if cwd else ""))
    return "\n".join(lines)


def render_rewind_picker(turns: list[tuple[int, str]], *, color: bool = True) -> str:
    if not turns:
        return "(no user turns in transcript to rewind)"
    return "\n".join([
        _style("Rewind conversation to BEFORE which prompt? (workspace files stay untouched)", BOLD, color=color),
        *(f"  {_style(f'{idx:>2}.', CYAN, BOLD, color=color)} {s if len(s := sanitize_terminal_text(prev)) <= 76 else s[:73] + '...'}" for idx, prev in turns),
    ])


def render_refresher(exchanges: list[tuple[str, str]], *, color: bool = True) -> str:
    if not exchanges:
        return ""
    return "\n".join([
        _style("Recent context:", DIM, color=color),
        *(f"  {_style('you: ', CYAN, BOLD, color=color) if role == 'user' else _style('btr: ', GREEN, BOLD, color=color)}{_style(s if len(s := sanitize_terminal_text(prev)) <= 96 else s[:93] + '...', DIM, color=color)}" for role, prev in exchanges),
    ])


__all__ = [
    "BLUE", "BOLD", "CYAN", "DIM", "GREEN", "ITALIC", "MAGENTA", "RED", "RESET", "YELLOW", "Text",
    "make_event_renderer", "render_banner", "render_markdown", "render_refresher",
    "render_rewind_picker", "render_session_picker", "sanitize_markdown_text",
    "sanitize_terminal_text", "strip_ansi", "supports_color",
]
