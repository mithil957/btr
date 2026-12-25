"""Robust interactive REPL input with bracketed paste, multiline editing, and slash-command completion."""
from __future__ import annotations

import atexit
import builtins
import contextlib
import os
import re
import sys
import time
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .render import sanitize_terminal_text

__all__ = [
    "SLASH_COMMANDS", "SLASH_COMMAND_SPECS", "PasteStore", "ReplInputSession", "SlashCommandSpec",
    "format_repl_help", "normalize_submitted_prompt", "parse_history_file", "sanitize_pasted_text", "should_use_rich_input",
]

_ORIG_BUILTIN_INPUT = builtins.input
_OSC_RE = re.compile(r"(?:\x1b\]|\x9d)[^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c)")
_CSI_RE = re.compile(r"(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]")
_ESC_OTHER_RE = re.compile(r"\x1b[@-Z\\-_]")
_CTRL_KEEP_WS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_LIBEDIT_OCTAL_RE = re.compile(r"\\([0-7]{3})")
_MODIFIED_ENTER_SEQS = frozenset({
    "\x1b[27;2;13~", "\x1b[27;3;13~", "\x1b[27;5;13~", "\x1b[27;6;13~",
    "\x1b[13;2u", "\x1b[13;3u", "\x1b[13;5u", "\x1b[13;6u",
    "\x1b[13;2:1u", "\x1b[13;3:1u", "\x1b[13;5:1u", "\x1b[13;6:1u",
})
_ANSI_PATCHED = False
_ACTIVE_MOK_OUTPUTS: set[Any] = set()
_ATEXIT_REGISTERED = False


@dataclass(slots=True, frozen=True)
class SlashCommandSpec:
    name: str
    usage: str
    description: str
    short_desc: str
    takes_args: bool = False


SLASH_COMMAND_SPECS: tuple[SlashCommandSpec, ...] = (
    SlashCommandSpec("/edit", "/edit [text]", "Draft a prompt in $VISUAL/$EDITOR (empty cancels)", "Draft prompt in $VISUAL/$EDITOR", True),
    SlashCommandSpec("/export", "/export [path] [--full]", "Export session to Obsidian Markdown (clean prose by default)", "Export session to Markdown", True),
    SlashCommandSpec("/resume", "/resume [id]", "Pick and resume a saved btr session (or pass ID/prefix)", "Pick or resume a saved session", True),
    SlashCommandSpec("/rewind", "/rewind [n]", "Rewind conversation before user prompt #n (files untouched)", "Rewind conversation before prompt #n", True),
    SlashCommandSpec("/fork", "/fork [title] [--worktree [-b BR] [--copy-dirty]] [--no-cache]", "Branch conversation (shares KV cache)", "Branch conversation (shared KV cache)", True),
    SlashCommandSpec("/diff", "/diff <id> [--force]", "Inspect branch conversation + git worktree divergence and token budgets", "Inspect branch diff & token budgets", True),
    SlashCommandSpec("/merge", "/merge <id...> [--pruned|--replay] [--items SPEC] [--git-apply|--git-merge] [--cleanup-worktree]", "Fold branch(es)", "Fold branch(es) into current session", True),
    SlashCommandSpec("/tree", "/tree [--all]", "Show session fork/merge lineage tree", "Show fork/merge lineage tree", True),
    SlashCommandSpec("/rename", "/rename <title>", "Set a custom title for the current session", "Rename current session", True),
    SlashCommandSpec("/thinking", "/thinking [on|off]", "Toggle dimmed reasoning summaries in terminal output", "Toggle reasoning summaries", True),
    SlashCommandSpec("/context", "/context", "Show session ID, transcript path, item count, and meter", "Show session metadata & meter", False),
    SlashCommandSpec("/model", "/model [slug]", "Show current model or switch model (resets warm backend session)", "Show or switch active model", True),
    SlashCommandSpec("/new", "/new", "Start a brand-new session in the same workdir", "Start a new session", False),
    SlashCommandSpec("/help", "/help", "Show available commands and input shortcuts", "Show commands & shortcuts", False),
    SlashCommandSpec("/quit", "/quit", "Exit btr", "Exit btr", False),
    SlashCommandSpec("/exit", "/exit", "Exit btr", "Exit btr", False),
)
SLASH_COMMANDS: tuple[str, ...] = tuple(s.name for s in SLASH_COMMAND_SPECS)
_SLASH_COMMAND_SET = frozenset(SLASH_COMMANDS)
_SESSION_ID_COMMANDS = frozenset({"/resume", "/diff", "/merge"})
_CMD_ARG_COMPLETIONS: dict[str, tuple[tuple[str, str], ...]] = {
    "/thinking": (("on", "Show dimmed reasoning summaries"), ("off", "Hide reasoning summaries")),
    "/export": (("--full", "Include tool calls and outputs"),),
    "/tree": (("--all", "Include all saved sessions"), ("--limit", "Maximum sessions to display")),
    "/fork": (("--worktree", "Isolate branch in a git worktree"), ("--no-cache", "Start branch with fresh KV cache"), ("--copy-dirty", "Copy uncommitted changes into worktree"), ("--branch", "Explicit git branch name")),
    "/diff": (("--force", "Inspect full divergence even if merged"),),
    "/merge": (("--pruned", "Replay turns with large tool outputs pruned"), ("--replay", "Append verbatim post-fork turns"), ("--squash", "Fold into a single summary turn"), ("--git-apply", "Apply worktree diff to parent repo"), ("--git-merge", "Git-merge worktree branch into parent"), ("--cleanup-worktree", "Remove worktree after merge"), ("--dry-run", "Preview merge without mutating session"), ("--force", "Re-merge previously merged branch")),
}


def format_repl_help() -> str:
    return "\n".join([
        *(f"{s.usage}{' ' * (max(1, 20 - len(s.usage)) if len(s.usage) < 20 else 1)}{s.description}" for s in SLASH_COMMAND_SPECS if s.name != "/exit"),
        "", "Input shortcuts:",
        "  Enter               Submit prompt (or accept highlighted completion)",
        "  Shift+Enter / Alt+Enter / Ctrl+J / trailing \\",
        "                      Insert a newline without submitting",
        "  Multiline paste     Captured as one prompt (large pastes collapse into a chip)",
        "  Ctrl+G / Ctrl+X E   Open current draft in $VISUAL/$EDITOR",
        "  Ctrl+R              Reverse search persistent multiline history",
        "  Ctrl+C              Clear current input (press twice on empty prompt to exit)",
        "  Ctrl+D              Exit on empty prompt",
    ])


def sanitize_pasted_text(raw: str) -> str:
    if not raw:
        return ""
    s = _ESC_OTHER_RE.sub("", _CSI_RE.sub("", _OSC_RE.sub("", raw))).replace("\r\n", "\n").replace("\r", "\n")
    return _CTRL_KEEP_WS_RE.sub("", s)


def normalize_submitted_prompt(text: str) -> str:
    if not text or not text.strip():
        return ""
    if "\n" not in text:
        return text.strip()
    lines = text.split("\n")
    start, end = 0, len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    trimmed = lines[start:end]
    if not trimmed:
        return ""
    if len(trimmed) == 1:
        return trimmed[0].strip()
    trimmed[-1] = trimmed[-1].rstrip()
    return "\n".join(trimmed)


class PasteStore:
    def __init__(self, *, collapse_min_lines: int = 6, collapse_min_chars: int = 500) -> None:
        self.collapse_min_lines, self.collapse_min_chars = max(2, collapse_min_lines), max(50, collapse_min_chars)
        self._entries: dict[str, str] = {}
        self._counter = 0

    def clear(self) -> None:
        self._entries.clear()
        self._counter = 0

    @property
    def has_entries(self) -> bool:
        return bool(self._entries)

    def register_paste(self, raw: str) -> str:
        clean = sanitize_pasted_text(raw)
        if clean.endswith("\n") and clean.count("\n") == 1:
            clean = clean[:-1]
        if not clean:
            return ""
        n_lines, n_chars = clean.count("\n") + 1, len(clean)
        if n_lines < self.collapse_min_lines and n_chars < self.collapse_min_chars:
            return clean
        self._counter += 1
        token = f"[Pasted #{self._counter} · {n_lines} lines]" if n_lines > 1 else f"[Pasted #{self._counter} · {n_chars:,} chars]"
        self._entries[token] = clean
        return token

    def chip_regex(self) -> re.Pattern[str] | None:
        return re.compile("|".join(re.escape(t) for t in sorted(self._entries, key=len, reverse=True))) if self._entries else None

    def expand(self, text: str) -> str:
        pat = self.chip_regex()
        return pat.sub(lambda m: self._entries[m.group(0)], text) if (pat and text) else text

    def token_ending_at(self, text_before_cursor: str) -> str | None:
        return next((t for t in self._entries if text_before_cursor.endswith(t)), None)

    def token_starting_at(self, text_after_cursor: str) -> str | None:
        return next((t for t in self._entries if text_after_cursor.startswith(t)), None)

    def active_tokens(self, buffer_text: str) -> list[str]:
        return [t for t in self._entries if t in buffer_text] if (self._entries and buffer_text) else []


def parse_history_file(path: Path) -> list[str]:
    if not path.is_file():
        return []
    try:
        raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    except OSError:
        return []
    is_libedit = bool(raw_lines and raw_lines[0].strip() == "_HiStOrY_V2_")
    entries: list[str] = []
    pt_block: list[str] = []

    def _flush() -> None:
        if not pt_block:
            return
        joined = "".join(pt_block).removesuffix("\n")
        if joined.strip():
            entries.append(joined)
        pt_block.clear()

    for idx, line in enumerate(raw_lines):
        if idx == 0 and line.strip() == "_HiStOrY_V2_":
            continue
        if line.startswith("+"):
            pt_block.append(line[1:])
            continue
        _flush()
        s = line.rstrip("\r\n")
        if not s or s.startswith("#"):
            continue
        if is_libedit:
            s = _LIBEDIT_OCTAL_RE.sub(lambda m: chr(int(m.group(1), 8)), s)
        if s.strip():
            entries.append(s)
    _flush()
    deduped: list[str] = []
    for e in entries:
        if not deduped or deduped[-1] != e:
            deduped.append(e)
    return deduped


def should_use_rich_input() -> bool:
    if builtins.input is not _ORIG_BUILTIN_INPUT or os.environ.get("TERM", "").lower() == "dumb":
        return False
    if os.environ.get("BTR_PLAIN_INPUT", "").strip().lower() in ("1", "true", "yes"):
        return False
    in_tty, out_tty = getattr(sys.stdin, "isatty", None), getattr(sys.stdout, "isatty", None)
    if not (callable(in_tty) and in_tty() and callable(out_tty) and out_tty()):
        return False
    try:
        import prompt_toolkit  # noqa: F401
        return True
    except ImportError:
        return False


def _patch_ansi_sequences() -> None:
    global _ANSI_PATCHED
    if _ANSI_PATCHED:
        return
    from prompt_toolkit.input import vt100_parser
    from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
    from prompt_toolkit.keys import Keys

    nl: tuple[Keys, Keys] = (Keys.Escape, Keys.ControlM)
    extra: dict[str, Any] = {
        **dict.fromkeys(_MODIFIED_ENTER_SEQS, nl),
        "\x1b[27;2;32~": " ", "\x1b[27;2;127~": Keys.Backspace, "\x1b[27;2;8~": Keys.Backspace,
        "\x1b[27;2;9~": Keys.BackTab, "\x1b[27;5;9~": Keys.Tab, "\x1b[27;2;27~": Keys.Escape,
    }
    ANSI_SEQUENCES.update(extra)
    vt100_parser._IS_PREFIX_OF_LONGER_MATCH_CACHE.clear()
    _ANSI_PATCHED = True


def _cleanup_mok_atexit() -> None:
    for out in list(_ACTIVE_MOK_OUTPUTS):
        with contextlib.suppress(Exception):
            out.write_raw("\x1b[>4;0m")
            out.flush()
    _ACTIVE_MOK_OUTPUTS.clear()


@contextlib.contextmanager
def _modify_other_keys_scope(output: Any, enabled: bool) -> Generator[None]:
    global _ATEXIT_REGISTERED
    if not enabled:
        yield
        return
    if not _ATEXIT_REGISTERED:
        atexit.register(_cleanup_mok_atexit)
        _ATEXIT_REGISTERED = True
    try:
        output.write_raw("\x1b[>4;1m")
        output.flush()
        _ACTIVE_MOK_OUTPUTS.add(output)
    except Exception:
        yield
        return
    try:
        yield
    finally:
        _ACTIVE_MOK_OUTPUTS.discard(output)
        with contextlib.suppress(Exception):
            output.write_raw("\x1b[>4;0m")
            output.flush()


class ReplInputSession:
    """Interactive multiline-safe prompt session backed by `prompt_toolkit`."""

    def __init__(
        self, *, history_path: Path | None = None, color: bool = True,
        get_recent_sessions: Callable[[], list[dict[str, Any]]] | None = None,
        open_in_editor: Callable[[str], str | None] | None = None,
        input: Any = None, output: Any = None, enable_modify_other_keys: bool | None = None,
        collapse_min_lines: int = 6, collapse_min_chars: int = 500,
    ) -> None:
        _patch_ansi_sequences()
        from prompt_toolkit import PromptSession
        from prompt_toolkit.application import run_in_terminal
        from prompt_toolkit.buffer import CompletionState
        from prompt_toolkit.completion import CompleteEvent, Completer, Completion
        from prompt_toolkit.document import Document
        from prompt_toolkit.enums import DEFAULT_BUFFER
        from prompt_toolkit.filters import has_focus
        from prompt_toolkit.formatted_text import StyleAndTextTuples
        from prompt_toolkit.history import FileHistory, InMemoryHistory
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.keys import Keys
        from prompt_toolkit.lexers import Lexer
        from prompt_toolkit.output.color_depth import ColorDepth
        from prompt_toolkit.output.vt100 import Vt100_Output
        from prompt_toolkit.shortcuts import CompleteStyle
        from prompt_toolkit.styles import Style

        self._open_in_editor = open_in_editor
        self._paste_store = PasteStore(collapse_min_lines=collapse_min_lines, collapse_min_chars=collapse_min_chars)
        self._burst_paste_until = self._ctrl_c_arm_until = 0.0
        self._status_flash: tuple[str, float] | None = None
        self._status_right = ""
        self._recent_cache: tuple[float, list[dict[str, Any]]] = (0.0, [])
        ps, me = self._paste_store, self

        class _BtrFileHistory(FileHistory):
            def __init__(self, path: Path) -> None:
                self._path = path
                super().__init__(str(path))

            def load_history_strings(self) -> list[str]:
                return list(reversed(parse_history_file(self._path)))

            def append_string(self, string: str) -> None:
                exp = normalize_submitted_prompt(ps.expand(string))
                if not exp or (self._loaded_strings and self._loaded_strings[0] == exp):
                    return
                self._loaded_strings.insert(0, exp)
                with contextlib.suppress(OSError):
                    self._path.parent.mkdir(parents=True, exist_ok=True)
                    self.store_string(exp)

        class _BtrMemHistory(InMemoryHistory):
            def append_string(self, string: str) -> None:
                exp = normalize_submitted_prompt(ps.expand(string))
                if exp and not (self._loaded_strings and self._loaded_strings[0] == exp):
                    super().append_string(exp)

        class _BtrLexer(Lexer):
            def lex_document(self, document: Document) -> Callable[[int], StyleAndTextTuples]:
                chip_re, lines = ps.chip_regex(), document.lines

                def _get(lineno: int) -> StyleAndTextTuples:
                    if not (0 <= lineno < len(lines)) or not (line := lines[lineno]):
                        return []
                    segs: StyleAndTextTuples = []
                    pos = 0
                    if lineno == 0 and (sl := line.lstrip()).startswith("/") and (tok := sl.split(maxsplit=1)[0]) in _SLASH_COMMAND_SET:
                        if lead := len(line) - len(sl):
                            segs.append(("", line[:lead]))
                        segs.append(("class:slash-cmd", tok))
                        pos = lead + len(tok)
                    rest = line[pos:]
                    if not rest:
                        return segs
                    if chip_re is None:
                        return [*segs, ("", rest)]
                    last = 0
                    for m in chip_re.finditer(rest):
                        if m.start() > last:
                            segs.append(("", rest[last : m.start()]))
                        segs.append(("class:paste-chip", m.group(0)))
                        last = m.end()
                    if last < len(rest):
                        segs.append(("", rest[last:]))
                    return segs

                return _get

        def _recent() -> list[dict[str, Any]]:
            if get_recent_sessions is None:
                return []
            now = time.monotonic()
            if now - me._recent_cache[0] < 2.0:
                return me._recent_cache[1]
            try:
                rows = list(get_recent_sessions())
            except Exception:
                rows = []
            me._recent_cache = (now, rows)
            return rows

        class _SlashCompleter(Completer):
            def get_completions(self, document: Document, complete_event: Any) -> Iterator[Completion]:
                before = document.text_before_cursor
                if "\n" in before or not (lt := before.lstrip()).startswith("/"):
                    return
                if not any(ch.isspace() for ch in lt):
                    pfx = lt.lower()
                    starts = [s for s in SLASH_COMMAND_SPECS if s.name.startswith(pfx)]
                    for spec in (*starts, *(s for s in SLASH_COMMAND_SPECS if pfx in s.name and s not in starts)):
                        yield Completion(spec.name + (" " if spec.takes_args else ""), start_position=-len(lt), display=spec.name, display_meta=spec.short_desc)
                    return
                parts = lt.split()
                if (cmd := parts[0]) not in _SLASH_COMMAND_SET:
                    return
                end_sp = before[-1].isspace()
                word = "" if end_sp else parts[-1]
                existing, low = set(parts[1:] if end_sp else parts[1:-1]), word.lower()
                if cmd in _SESSION_ID_COMMANDS and not word.startswith("-"):
                    for r in _recent():
                        sid = str(r.get("session_id") or "")
                        if sid and sid not in existing:
                            title = sanitize_terminal_text(str(r.get("title") or "(untitled)"))[:40]
                            if not low or low in sid.lower() or low in title.lower():
                                yield Completion(sid, start_position=-len(word), display=sid, display_meta=title)
                for arg, desc in _CMD_ARG_COMPLETIONS.get(cmd, ()):
                    if arg not in existing and (not low or arg.startswith(low)):
                        yield Completion(arg, start_position=-len(word), display=arg, display_meta=desc)

        kb, in_main = KeyBindings(), has_focus(DEFAULT_BUFFER)

        @kb.add(Keys.BracketedPaste, filter=in_main)
        def _paste(ev: Any) -> None:
            me._ctrl_c_arm_until, me._status_flash = 0.0, None
            if ins := ps.register_paste(ev.data):
                ev.current_buffer.cancel_completion()
                ev.current_buffer.insert_text(ins)

        @kb.add("enter", filter=in_main)
        def _enter(ev: Any) -> None:
            now = time.monotonic()
            me._ctrl_c_arm_until, me._status_flash = 0.0, None
            buf = ev.current_buffer
            if ev.data in _MODIFIED_ENTER_SEQS:
                buf.cancel_completion()
                buf.insert_text("\n")
                return
            if buf.complete_state and buf.complete_state.current_completion is not None:
                buf.apply_completion(buf.complete_state.current_completion)
                return
            if any(kp.key not in (Keys.CPRResponse, Keys.Ignore) for kp in ev.key_processor.input_queue):
                me._burst_paste_until = now + 0.06
                buf.cancel_completion()
                buf.insert_text("\n")
                return
            if now < me._burst_paste_until:
                buf.cancel_completion()
                buf.insert_text("\n")
                return
            if (b := buf.document.text_before_cursor).endswith("\\") and not b.endswith("\\\\"):
                buf.cancel_completion()
                buf.delete_before_cursor(1)
                buf.insert_text("\n")
                return
            buf.cancel_completion()
            buf.validate_and_handle()

        @kb.add("escape", "enter", filter=in_main)
        @kb.add("c-j", filter=in_main)
        def _nl(ev: Any) -> None:
            me._ctrl_c_arm_until, me._status_flash = 0.0, None
            ev.current_buffer.cancel_completion()
            ev.current_buffer.insert_text("\n")

        @kb.add(" ", filter=in_main)
        def _sp(ev: Any) -> None:
            me._ctrl_c_arm_until = 0.0
            ev.current_buffer.insert_text(" ")

        @kb.add("tab", filter=in_main)
        def _tab(ev: Any) -> None:
            me._ctrl_c_arm_until = 0.0
            buf = ev.current_buffer
            if buf.complete_state:
                cs = buf.complete_state.completions
                buf.apply_completion(cs[0]) if len(cs) == 1 else buf.complete_next()
                return
            before = buf.document.text_before_cursor
            if "\n" not in before and before.lstrip().startswith("/"):
                if buf.completer is not None and (ms := list(buf.completer.get_completions(buf.document, CompleteEvent(completion_requested=True)))):
                    if len(ms) == 1:
                        buf.apply_completion(ms[0])
                    else:
                        buf.complete_state = CompletionState(original_document=buf.document, completions=ms, complete_index=0)
                        buf.go_to_completion(0)
                return
            if "\n" in buf.text:
                buf.insert_text("    ")

        @kb.add("s-tab", filter=in_main)
        def _stab(ev: Any) -> None:
            if ev.current_buffer.complete_state:
                ev.current_buffer.complete_previous()

        @kb.add("escape", filter=in_main)
        def _esc(ev: Any) -> None:
            if ev.current_buffer.complete_state:
                ev.current_buffer.cancel_completion()

        @kb.add("backspace", filter=in_main)
        def _bs(ev: Any) -> None:
            me._ctrl_c_arm_until = 0.0
            buf = ev.current_buffer
            tok = ps.token_ending_at(buf.document.text_before_cursor)
            buf.delete_before_cursor(len(tok) if tok else 1)

        @kb.add("delete", filter=in_main)
        def _del(ev: Any) -> None:
            me._ctrl_c_arm_until = 0.0
            buf = ev.current_buffer
            tok = ps.token_starting_at(buf.document.text_after_cursor)
            buf.delete(len(tok) if tok else 1)

        @kb.add("c-d", filter=in_main)
        def _cd(ev: Any) -> None:
            buf = ev.current_buffer
            if not buf.text:
                ev.app.exit(exception=EOFError(), style="class:aborting")
            else:
                tok = ps.token_starting_at(buf.document.text_after_cursor)
                buf.delete(len(tok) if tok else 1)

        @kb.add("c-c", filter=in_main)
        def _cc(ev: Any) -> None:
            now, buf = time.monotonic(), ev.current_buffer
            if buf.text or buf.complete_state:
                buf.cancel_completion()
                buf.reset()
                ps.clear()
                me._ctrl_c_arm_until, me._status_flash = 0.0, ("Cleared input", now + 2.0)
            elif now < me._ctrl_c_arm_until:
                ev.app.exit(exception=EOFError(), style="class:aborting")
            else:
                me._ctrl_c_arm_until, me._status_flash = now + 2.5, None

        @kb.add("c-g", filter=in_main)
        @kb.add("c-x", "c-e", filter=in_main)
        def _ed(ev: Any) -> None:
            if me._open_in_editor is None:
                return
            buf, expanded, ed_fn = ev.current_buffer, ps.expand(ev.current_buffer.text), me._open_in_editor

            async def _task() -> None:
                def _run() -> tuple[str | None, str | None]:
                    out = ev.app.output
                    mok = me._should_use_modify_other_keys(out)
                    if mok:
                        with contextlib.suppress(Exception):
                            out.write_raw("\x1b[>4;0m")
                            out.flush()
                    try:
                        return ed_fn(expanded), None
                    except OSError as exc:
                        return None, f"Editor failed: {exc}"
                    finally:
                        if mok:
                            with contextlib.suppress(Exception):
                                out.write_raw("\x1b[>4;1m")
                                out.flush()

                edited, err_msg = await run_in_terminal(_run, in_executor=True)
                if err_msg:
                    me._status_flash = (err_msg, time.monotonic() + 3.0)
                elif edited is not None:
                    ps.clear()
                    buf.document = Document(text=edited, cursor_position=len(edited))
                    me._status_flash = ("Loaded draft from editor (Enter to send)", time.monotonic() + 2.5)

            ev.app.create_background_task(_task())

        style = Style.from_dict({
            "prompt": "bold ansicyan", "prompt.title": "ansicyan", "continuation": "ansibrightblack",
            "slash-cmd": "bold ansicyan", "paste-chip": "bg:ansicyan fg:ansiblack bold",
            "bottom-toolbar": "noreverse bg:default fg:ansibrightblack", "bottom-toolbar.text": "noreverse bg:default fg:ansibrightblack",
            "bottom-toolbar.key": "noreverse bg:default fg:default bold", "bottom-toolbar.accent": "noreverse bg:default fg:ansicyan",
            "bottom-toolbar.warn": "noreverse bg:default fg:ansiyellow", "completion-menu": "bg:default fg:default",
            "completion-menu.completion": "bg:default fg:ansicyan", "completion-menu.completion.current": "bg:ansicyan fg:ansiblack bold",
            "completion-menu.meta.completion": "bg:default fg:ansibrightblack", "completion-menu.meta.completion.current": "bg:ansicyan fg:ansiblack",
            "scrollbar.background": "bg:default", "scrollbar.button": "bg:ansibrightblack",
            "search-toolbar": "noreverse bold fg:ansicyan", "search-toolbar.text": "noreverse nobold fg:default",
        }) if color else Style.from_dict({"bottom-toolbar": "noreverse"})

        cdepth = None if color else ColorDepth.DEPTH_1_BIT
        self._vt100_output_type, self._enable_modify_other_keys = Vt100_Output, enable_modify_other_keys
        self._history: Any = _BtrFileHistory(history_path) if history_path is not None else _BtrMemHistory()
        self._session: Any = PromptSession(
            history=self._history, completer=_SlashCompleter(), complete_while_typing=True, complete_in_thread=False,
            complete_style=CompleteStyle.COLUMN, multiline=True, wrap_lines=True, lexer=_BtrLexer(), key_bindings=kb,
            style=style, color_depth=cdepth, reserve_space_for_menu=5, enable_history_search=False,
            enable_open_in_editor=False, bottom_toolbar=self._render_bottom_toolbar, input=input, output=output,
        )
        self._session.app.ttimeoutlen, self._session.app.timeoutlen = 0.05, 0.5
        self._session.default_buffer.on_text_changed += lambda _b: setattr(me, "_ctrl_c_arm_until", 0.0) or setattr(me, "_status_flash", None) if me._session.default_buffer.text else None

        ckb = KeyBindings()
        ckb.add(Keys.BracketedPaste)(lambda ev: (first := next((ln.strip() for ln in sanitize_pasted_text(ev.data).splitlines() if ln.strip()), "")) and ev.current_buffer.insert_text(first))
        ckb.add("escape")(lambda ev: ev.app.exit(result=None))
        ckb.add("c-c")(lambda ev: ev.app.exit(result=None))
        ckb.add("c-d")(lambda ev: ev.app.exit(result=None) if not ev.current_buffer.text else ev.current_buffer.delete(1))
        self._choice_session: Any = PromptSession(history=InMemoryHistory(), multiline=False, key_bindings=ckb, style=style, color_depth=cdepth, input=input, output=output)
        self._choice_session.app.ttimeoutlen = 0.05

    def _should_use_modify_other_keys(self, output: Any) -> bool:
        return self._enable_modify_other_keys if self._enable_modify_other_keys is not None else isinstance(output, self._vt100_output_type)

    def _render_bottom_toolbar(self) -> Any:
        now = time.monotonic()
        try:
            cols = max(40, int(self._session.app.output.get_size().columns))
        except Exception:
            cols = 80
        txt = self._session.default_buffer.text
        if now < self._ctrl_c_arm_until and not txt:
            return [("class:bottom-toolbar.warn", " Press Ctrl+C again, /quit, or Ctrl+D to exit")]
        if self._status_flash is not None:
            if now < self._status_flash[1]:
                return [("class:bottom-toolbar.accent", f" {self._status_flash[0]}")]
            self._status_flash = None
        n_lines, chips = (txt.count("\n") + 1 if txt else 0), self._paste_store.active_tokens(txt)
        left: list[tuple[str, str]] = []
        if n_lines > 1 or chips:
            stats = [*([f"{n_lines} lines"] if n_lines > 1 else []), *([f"{len(chips)} paste" + ("s" if len(chips) != 1 else "")] if chips else [])]
            left.append(("class:bottom-toolbar.accent", " " + " · ".join(stats)))
            hint = "  │  Enter send · Shift/Alt+Enter newline · Ctrl+G editor · Ctrl+C clear" if cols >= 88 else ("  │  Enter send · Ctrl+G editor · Ctrl+C clear" if cols >= 62 else " · Enter send · Ctrl+C clear")
            left.append(("class:bottom-toolbar.text", hint))
        else:
            hint = " Enter send · Shift/Alt+Enter newline · Ctrl+G editor · Ctrl+R history · /help" if cols >= 115 else (" Enter send · Shift/Alt+Enter newline · Ctrl+G editor · /help" if cols >= 64 else " Enter send · Alt+Enter newline · /help")
            left.append(("class:bottom-toolbar.text", hint))
        if not self._status_right:
            return left
        right = f"{self._status_right} "
        gap = cols - sum(len(t) for _, t in left) - len(right)
        return [*left, ("class:bottom-toolbar.text", " " * gap), ("class:bottom-toolbar.text", right)] if gap >= 3 else left

    @staticmethod
    def _format_prompt_tokens(title: str) -> list[tuple[str, str]]:
        return [("class:prompt", "btr"), ("class:prompt.title", f"({t[:20]})"), ("class:prompt", "> ")] if (t := sanitize_terminal_text(title).strip()) else [("class:prompt", "btr> ")]

    @staticmethod
    def _prompt_continuation(width: int, _line_number: int, is_soft_wrap: bool) -> list[tuple[str, str]]:
        if is_soft_wrap:
            return [("", " " * width)]
        return [("class:continuation", " " * (width - 2) + "│ " if width >= 2 else " " * width)]

    async def prompt_async(self, *, title: str = "", status_right: str = "", default: str = "") -> str:
        self._paste_store.clear()
        self._burst_paste_until = self._ctrl_c_arm_until = 0.0
        self._status_flash = None
        self._status_right = sanitize_terminal_text(status_right).strip()
        with _modify_other_keys_scope(self._session.app.output, self._should_use_modify_other_keys(self._session.app.output)):
            raw: str = await self._session.prompt_async(self._format_prompt_tokens(title), prompt_continuation=self._prompt_continuation, default=default)
        expanded = self._paste_store.expand(raw)
        self._paste_store.clear()
        return normalize_submitted_prompt(expanded)

    async def prompt_choice_async(self, message: str) -> str | None:
        res = await self._choice_session.prompt_async([("class:prompt", message)])
        return (s if (s := str(res).strip()) else None) if res is not None else None
