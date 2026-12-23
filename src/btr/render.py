"""Zero-dependency ANSI terminal styling, startup banner, and Markdown pretty-printer."""
from __future__ import annotations

import os
import re
import shutil
import sys
from collections.abc import Callable
from typing import Any, TextIO, assert_never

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
_FENCE_RE = re.compile(r"^(\s*)(`{3,}|~{3,})\s*([^\s`~]*)\s*$")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_HR_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$")
_UL_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_OL_RE = re.compile(r"^(\s*)(\d+)\.\s+(.*)$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")

_INLINE_CODE_SPLIT_RE = re.compile(r"(`[^`\n]+`)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_BOLD_RE = re.compile(r"\*\*(?!\s)(.+?)(?<!\s)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\s)([^*\n]+?)(?<!\s)\*(?!\*)")


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def sanitize_terminal_text(text: str) -> str:
    """Strip ANSI CSI/OSC escape sequences and ASCII control bytes from untrusted single-line terminal labels."""
    s = _OSC_RE.sub("", text)
    s = _CSI_RE.sub("", s)
    s = _ESC_OTHER_RE.sub("", s)
    return _CTRL_RE.sub(" ", s)


def sanitize_markdown_text(text: str) -> str:
    """Strip untrusted OSC/CSI/ESC sequences and C0 control bytes while preserving newlines and tabs."""
    s = _OSC_RE.sub("", text)
    s = _CSI_RE.sub("", s)
    s = _ESC_OTHER_RE.sub("", s)
    s = s.replace("\r\n", "\n").replace("\r", "")
    return _CTRL_KEEP_WS_RE.sub("", s)


def _enable_windows_vt(stream: TextIO) -> bool:
    """Enable ANSI Virtual Terminal Processing on Windows consoles via stdlib ctypes."""
    if os.name != "nt":
        return True
    try:
        import ctypes

        handle_id = -12 if stream is sys.stderr else -11  # STD_ERROR_HANDLE / STD_OUTPUT_HANDLE
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return False
        kernel32 = windll.kernel32
        handle = kernel32.GetStdHandle(handle_id)
        if handle in (0, -1):
            return False
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        vt_flag = 0x0004  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
        if mode.value & vt_flag:
            return True
        return bool(kernel32.SetConsoleMode(handle, mode.value | vt_flag))
    except Exception:
        return False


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
    if os.name == "nt":
        if os.environ.get("WT_SESSION") or os.environ.get("ANSICON") or os.environ.get("TERM_PROGRAM"):
            _enable_windows_vt(target)
            return True
        return _enable_windows_vt(target)
    return True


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


def _render_inline(text: str, *, color: bool, base_style: str = "") -> str:
    if not color:
        return text
    parts = _INLINE_CODE_SPLIT_RE.split(text)
    out: list[str] = []
    restore = f"{RESET}{base_style}"
    for part in parts:
        if not part:
            continue
        if len(part) >= 2 and part.startswith("`") and part.endswith("`"):
            prefix = f"{RESET}{CYAN}" if base_style else CYAN
            out.append(f"{prefix}{part[1:-1]}{restore}")
            continue
        seg = _LINK_RE.sub(lambda m: f"{BOLD}{m.group(1)}{RESET}{DIM} ({m.group(2)}){restore}", part)
        seg = _BOLD_RE.sub(lambda m: f"{BOLD}{m.group(1)}{restore}", seg)
        seg = _ITALIC_RE.sub(lambda m: f"{ITALIC}{m.group(1)}{restore}", seg)
        out.append(seg)
    return "".join(out)


def _split_table_row(line: str) -> list[str]:
    """Split a Markdown table row on `|` outside inline-code backticks and escaped `\\|`."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]

    cells: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(s)
    in_code_ticks = 0
    while i < n:
        ch = s[i]
        if ch == "`":
            j = i
            while j < n and s[j] == "`":
                j += 1
            run = j - i
            buf.append(s[i:j])
            if in_code_ticks == 0:
                in_code_ticks = run
            elif in_code_ticks == run:
                in_code_ticks = 0
            i = j
            continue
        if in_code_ticks == 0 and ch == "\\" and i + 1 < n and s[i + 1] == "|":
            buf.append("|")
            i += 2
            continue
        if in_code_ticks == 0 and ch == "|":
            cells.append("".join(buf).strip())
            buf.clear()
            i += 1
            continue
        buf.append(ch)
        i += 1
    cells.append("".join(buf).strip())
    return cells


def _render_table(rows: list[list[str]], *, color: bool) -> list[str]:
    if not rows:
        return []
    ncols = max(len(r) for r in rows)
    norm = [r + [""] * (ncols - len(r)) for r in rows]
    rendered = [
        [_render_inline(c, color=color, base_style=BOLD) for c in norm[0]],
        *[[_render_inline(c, color=color) for c in r] for r in norm[1:]],
    ]
    widths = [0] * ncols
    for r in rendered:
        for j, cell in enumerate(r):
            widths[j] = max(widths[j], len(strip_ansi(cell)))

    def pad(cell: str, w: int) -> str:
        vis = len(strip_ansi(cell))
        return cell + (" " * max(0, w - vis))

    sep_pipe = _style(" │ ", DIM, color=color)
    out: list[str] = []
    header_cells = [
        _style(pad(rendered[0][j], widths[j]), BOLD, color=color) if color else pad(rendered[0][j], widths[j])
        for j in range(ncols)
    ]
    out.append("  " + sep_pipe.join(header_cells))
    rule = "─┼─".join("─" * max(1, w) for w in widths)
    out.append("  " + _style(rule, DIM, color=color))
    for r in rendered[1:]:
        out.append("  " + sep_pipe.join(pad(r[j], widths[j]) for j in range(ncols)))
    return out


def render_markdown(text: str, *, color: bool = True, width: int | None = None) -> str:
    """Pretty-print Markdown with pure ANSI styling after stripping untrusted terminal escape sequences."""
    if not text:
        return text
    clean = sanitize_markdown_text(text)
    if not color or not clean:
        return clean

    w = min(max(_term_width(width), 40), 100)
    raw_lines = clean.splitlines()
    out: list[str] = []
    i = 0
    n = len(raw_lines)

    while i < n:
        line = raw_lines[i]

        # Fenced code block
        fm = _FENCE_RE.match(line)
        if fm:
            indent, fence_chars, lang = fm.group(1), fm.group(2), fm.group(3)
            fence_char = fence_chars[0]
            fence_len = len(fence_chars)
            label = f" {lang} " if lang else " code "
            out.append(f"{indent}{DIM}╭─{RESET}{DIM}{CYAN}{label}{RESET}{DIM}{'─' * max(4, min(32, w - len(label) - 4))}{RESET}")
            i += 1
            while i < n:
                cl = raw_lines[i]
                stripped = cl.strip()
                if stripped and all(ch == fence_char for ch in stripped) and len(stripped) >= fence_len:
                    i += 1
                    break
                out.append(f"{indent}{DIM}│ {RESET}{CYAN}{cl}{RESET}")
                i += 1
            out.append(f"{indent}{DIM}╰{'─' * 24}{RESET}")
            continue

        # Markdown table (header + separator + 0..N rows)
        if "|" in line and i + 1 < n and _TABLE_SEP_RE.match(raw_lines[i + 1]):
            table_rows = [_split_table_row(line)]
            i += 2
            while i < n and "|" in raw_lines[i] and raw_lines[i].strip():
                table_rows.append(_split_table_row(raw_lines[i]))
                i += 1
            out.extend(_render_table(table_rows, color=color))
            continue

        # Horizontal rule
        if _HR_RE.match(line):
            out.append(_style("─" * min(48, w), DIM, color=color))
            i += 1
            continue

        # Headings
        hm = _HEADING_RE.match(line)
        if hm:
            level = len(hm.group(1))
            heading_style = f"{BOLD}{CYAN}" if level <= 2 else BOLD
            body = _render_inline(hm.group(2).strip(), color=color, base_style=heading_style)
            out.append(f"{heading_style}{body}{RESET}")
            i += 1
            continue

        # Blockquote
        if line.lstrip().startswith(">"):
            quote_body = re.sub(r"^\s*>\s?", "", line)
            body = _render_inline(quote_body, color=color, base_style=ITALIC)
            out.append(f"{DIM}│ {RESET}{ITALIC}{body}{RESET}")
            i += 1
            continue

        # Unordered list
        ulm = _UL_RE.match(line)
        if ulm:
            indent, item_body = ulm.group(1), ulm.group(2)
            out.append(f"{indent}{CYAN}•{RESET} {_render_inline(item_body, color=color)}")
            i += 1
            continue

        # Ordered list
        olm = _OL_RE.match(line)
        if olm:
            indent, num, item_body = olm.group(1), olm.group(2), olm.group(3)
            out.append(f"{indent}{CYAN}{num}.{RESET} {_render_inline(item_body, color=color)}")
            i += 1
            continue

        # Normal paragraph line
        out.append(_render_inline(line, color=color))
        i += 1

    return "\n".join(out)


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
