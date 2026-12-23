"""Command-line interface and interactive REPL for `btr`."""
from __future__ import annotations

import argparse
import asyncio
import atexit
import contextlib
import json
import os
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import __version__, session_ops
from .acp import main as acp_main
from .config import ensure_home, load_config, memory_db_path, write_bytes_atomic
from .ctx import main as ctx_main
from .events import HarnessEvent, ModelCallEvent, RunFinishedEvent, StreamResetEvent, TextDeltaEvent
from .importers import ImportSummary, default_agy_sources, default_copilot_sources, import_agy, import_copilot
from .memory import MemoryReader, MemoryStore
from .memory import main as mem_main
from .registry import ProviderFactory, create_provider, create_shell, registered_providers, registered_shells
from .render import (
    BOLD,
    CYAN,
    RED,
    RESET,
    YELLOW,
    make_event_renderer,
    render_banner,
    render_markdown,
    render_refresher,
    render_rewind_picker,
    render_session_picker,
    sanitize_terminal_text,
    supports_color,
)
from .runtime import SessionRuntime
from .session import InvalidSessionIdError, SessionBusy, SessionStore
from .shell import ShellNotFoundError
from .toolbox import main as toolbox_main
from .transcript import TranscriptValidationError
from .types import ProviderKind, ShellKind
from .view import main as view_main

SLASH_COMMANDS = (
    "/edit",
    "/export",
    "/resume",
    "/rewind",
    "/fork",
    "/merge",
    "/rename",
    "/thinking",
    "/context",
    "/model",
    "/new",
    "/help",
    "/quit",
    "/exit",
)


_HAS_READLINE = False


def _ensure_utf8_stdio() -> None:
    """Reconfigure Windows console streams to UTF-8 so Unicode symbols never raise UnicodeEncodeError."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                enc = (getattr(stream, "encoding", "") or "").lower()
                if enc and "utf" not in enc:
                    reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _setup_readline(home: Path) -> None:
    """Configure persistent REPL history and slash-command tab completion via stdlib readline."""
    global _HAS_READLINE
    try:
        import readline
    except ImportError:  # pragma: no cover (non-POSIX)
        _HAS_READLINE = False
        return
    _HAS_READLINE = True
    history_path = home / "history"
    try:
        if history_path.is_file():
            readline.read_history_file(str(history_path))
        readline.set_history_length(2000)
    except OSError:
        pass

    def _save_history() -> None:
        try:
            history_path.parent.mkdir(parents=True, exist_ok=True)
            readline.write_history_file(str(history_path))
        except OSError:
            pass

    atexit.register(_save_history)

    def _completer(text: str, state: int) -> str | None:
        buf = readline.get_line_buffer()
        if not buf.lstrip().startswith("/"):
            return None
        matches = [c + " " for c in SLASH_COMMANDS if c.startswith(text)]
        return matches[state] if state < len(matches) else None

    readline.set_completer(_completer)
    readline.set_completer_delims(" \t\n")
    doc = getattr(readline, "__doc__", "") or ""
    try:
        if "libedit" in doc:
            readline.parse_and_bind("bind ^I rl_complete")
        else:
            readline.parse_and_bind("tab: complete")
    except Exception:
        pass


def _read_prompt_line(prompt_label: str) -> str:
    """Read a line from stdin, supporting trailing `\\` for quick multiline prompts."""
    first = input(prompt_label)
    if not first.endswith("\\"):
        return first.strip()
    lines = [first[:-1]]
    while True:
        nxt = input("... ")
        if nxt.endswith("\\"):
            lines.append(nxt[:-1])
        else:
            lines.append(nxt)
            break
    return "\n".join(lines).strip()


def _print_import_summary(label: str, db_path: Path, summary: ImportSummary, *, dry_run: bool) -> None:
    mode = "Dry run" if dry_run else "Imported"
    print(f"{mode} {label} transcripts into {db_path}")
    print(f"  Sources scanned:      {', '.join(summary.sources_scanned) or '(none found)'}")
    print(f"  Sessions seen:        {summary.sessions_seen}")
    print(f"  Imported/updated:     {summary.sessions_imported}")
    print(f"  Skipped unchanged:    {summary.sessions_skipped_unchanged}")
    print(f"  Skipped btr wrappers: {summary.sessions_skipped_btr_wrapper}")
    print(f"  Events inserted:      {summary.events_inserted}")
    if summary.errors:
        print(f"  Errors ({len(summary.errors)}):", file=sys.stderr)
        for err in summary.errors[:10]:
            print(f"    - {err}", file=sys.stderr)


def _cmd_import(argv: list[str], *, default_home: str | None = None) -> int:
    p = argparse.ArgumentParser(prog="btr import", description="Backfill external transcripts into memory.db.")
    p.add_argument("--home", default=default_home, help="Override $BTR_HOME")
    sub = p.add_subparsers(dest="target", required=True)

    p_agy = sub.add_parser("agy", help="Import Antigravity CLI and App transcripts")
    p_agy.add_argument("--dry-run", action="store_true", help="Preview counts without writing to memory.db")
    p_agy.add_argument("--force", action="store_true", help="Re-read all files ignoring checkpoints")
    p_agy.add_argument("--cli-only", action="store_true", help="Only scan ~/.gemini/antigravity-cli")
    p_agy.add_argument("--app-only", action="store_true", help="Only scan ~/.gemini/antigravity")
    p_agy.add_argument("--home", default=argparse.SUPPRESS, help="Override $BTR_HOME")

    p_cop = sub.add_parser("copilot", help="Import GitHub Copilot CLI transcripts (~/.copilot/session-state)")
    p_cop.add_argument("--dry-run", action="store_true", help="Preview counts without writing to memory.db")
    p_cop.add_argument("--force", action="store_true", help="Re-read all files ignoring checkpoints")
    p_cop.add_argument("--copilot-home", default=None, help="Override $COPILOT_HOME (default: ~/.copilot)")
    p_cop.add_argument("--home", default=argparse.SUPPRESS, help="Override $BTR_HOME")

    p_all = sub.add_parser("all", help="Import transcripts from all supported local harnesses (AGY + Copilot)")
    p_all.add_argument("--dry-run", action="store_true", help="Preview counts without writing to memory.db")
    p_all.add_argument("--force", action="store_true", help="Re-read all files ignoring checkpoints")
    p_all.add_argument("--copilot-home", default=None, help="Override $COPILOT_HOME (default: ~/.copilot)")
    p_all.add_argument("--home", default=argparse.SUPPRESS, help="Override $BTR_HOME")

    args = p.parse_args(argv)
    home = ensure_home(args.home)
    db_path = memory_db_path(home)

    with MemoryStore(db_path) as store:
        if args.target in ("agy", "all"):
            sources = default_agy_sources()
            if getattr(args, "cli_only", False) and not getattr(args, "app_only", False):
                sources = [s for s in sources if s[0] == "agy-cli"]
            elif getattr(args, "app_only", False) and not getattr(args, "cli_only", False):
                sources = [s for s in sources if s[0] == "agy-app"]
            agy_summary = import_agy(store, sources=sources, dry_run=args.dry_run, force=args.force)
            _print_import_summary("AGY", db_path, agy_summary, dry_run=args.dry_run)

        if args.target in ("copilot", "all"):
            cop_sources = default_copilot_sources(getattr(args, "copilot_home", None))
            cop_summary = import_copilot(store, sources=cop_sources, dry_run=args.dry_run, force=args.force)
            _print_import_summary("Copilot CLI", db_path, cop_summary, dry_run=args.dry_run)
    return 0


def _cmd_sessions(argv: list[str], *, default_home: str | None = None) -> int:
    p = argparse.ArgumentParser(prog="btr sessions", description="List saved btr sessions.")
    p.add_argument("--limit", type=int, default=20, help="Max sessions to display (default: 20)")
    p.add_argument("--all-sources", action="store_true", help="Include backfilled agy / copilot sessions")
    p.add_argument("--home", default=default_home, help="Override $BTR_HOME")
    args = p.parse_args(argv)

    try:
        home = ensure_home(args.home)
    except OSError as exc:
        print(f"btr: invalid home directory: {exc}", file=sys.stderr)
        return 1
    db_path = memory_db_path(home)
    if not db_path.is_file():
        print("(no sessions yet)")
        return 0
    try:
        with MemoryReader(db_path) as reader:
            rows = reader.list_sessions(source=None if args.all_sources else "btr", limit=max(1, args.limit))
    except (FileNotFoundError, sqlite3.Error) as exc:
        print(f"btr: failed to read sessions from {db_path}: {exc}", file=sys.stderr)
        return 1
    if not rows:
        print("(no sessions yet)")
        return 0
    for r in rows:
        title = sanitize_terminal_text(str(r["title"] or "(untitled)"))[:70]
        print(f"{r['session_id']}  [{r['source']}]  {r['updated_at']}  {title}")
    return 0


async def _execute_turn(
    runtime: SessionRuntime,
    prompt: str,
    on_event: Callable[[HarnessEvent], None] | None,
) -> RunFinishedEvent:
    finished: RunFinishedEvent | None = None
    async for event in runtime.run_turn(prompt):
        if on_event is not None:
            on_event(event)
        if isinstance(event, RunFinishedEvent):
            finished = event
    if finished is None:
        return RunFinishedEvent(
            status="error",
            response="turn ended without completion event",
            turns=0,
            tool_calls=0,
            transcript_edits=0,
        )
    return finished


def _print_banner(runtime: SessionRuntime, *, resumed: bool, err_color: bool) -> None:
    s_count, e_count = runtime.memory_stats()
    banner = render_banner(
        session_id=runtime.session_id,
        title=runtime.title,
        provider=runtime.provider.name,
        shell=runtime.shell.shell_name,
        model=runtime.model,
        workdir=str(runtime.workdir),
        memory_sessions=s_count,
        memory_events=e_count,
        resumed=resumed,
        parent_id=runtime.parent_id,
        show_thinking=runtime.config.show_thinking,
        color=err_color,
    )
    print(banner, file=sys.stderr, flush=True)


def _open_in_editor(initial_text: str = "") -> str | None:
    """Launch `$VISUAL` / `$EDITOR` (fallback `vi`) on a temp `.md` file; return edited text or None."""
    editor_raw = (os.environ.get("VISUAL") or os.environ.get("EDITOR") or "vi").strip()
    try:
        editor_cmd = shlex.split(editor_raw)
    except ValueError:
        editor_cmd = [editor_raw]
    if not editor_cmd:
        editor_cmd = ["vi"]

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix="btr_prompt_",
            suffix=".md",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            if initial_text:
                f.write(initial_text)
                if not initial_text.endswith("\n"):
                    f.write("\n")

        proc = subprocess.run([*editor_cmd, str(tmp_path)])
        if proc.returncode != 0:
            return None
        edited = tmp_path.read_text(encoding="utf-8").strip()
        return edited if edited else None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def _format_prompt(runtime: SessionRuntime, *, out_color: bool) -> str:
    title = sanitize_terminal_text(runtime.title).strip()
    label = f"btr({title[:20]})" if title else "btr"
    if out_color:
        if _HAS_READLINE:
            # Wrap ANSI sequences in \001/\002 so readline calculates visible prompt width accurately.
            return f"\n\001{BOLD}{CYAN}\002{label}>\001{RESET}\002 "
        return f"\n{BOLD}{CYAN}{label}>{RESET} "
    return f"\n{label}> "


def _run_repl(runtime: SessionRuntime, *, quiet: bool = False) -> int:
    _setup_readline(runtime.home)
    err_color = supports_color(sys.stderr)
    out_color = supports_color(sys.stdout)

    state = {"show_thinking": runtime.config.show_thinking, "streamed_last_turn_text": False}
    base_renderer: Callable[[HarnessEvent], None] | None = (
        None
        if quiet
        else make_event_renderer(
            stream=sys.stderr,
            text_stream=sys.stdout,
            color=err_color,
            get_show_thinking=lambda: bool(state["show_thinking"]),
        )
    )

    def render_event(ev: HarnessEvent) -> None:
        if isinstance(ev, (ModelCallEvent, StreamResetEvent)):
            state["streamed_last_turn_text"] = False
        elif isinstance(ev, TextDeltaEvent) and ev.text:
            state["streamed_last_turn_text"] = True
        if base_renderer is not None:
            base_renderer(ev)

    _print_banner(runtime, resumed=runtime.resumed, err_color=err_color)
    if runtime.resumed and runtime.session is not None:
        recap = render_refresher(runtime.session.transcript.recent_exchanges(2), color=err_color)
        if recap:
            print(recap, file=sys.stderr, flush=True)

    with asyncio.Runner() as runner:
        try:
            while True:
                try:
                    line = _read_prompt_line(_format_prompt(runtime, out_color=out_color))
                except EOFError:
                    print(file=sys.stderr)
                    return 0
                except KeyboardInterrupt:
                    print("\n(use /quit or Ctrl+D to exit)", file=sys.stderr)
                    continue

                if not line:
                    continue

                parts = line.split(maxsplit=1)
                cmd = parts[0]
                rest = parts[1].strip() if len(parts) > 1 else ""

                match cmd:
                    case "/quit" | "/exit":
                        return 0
                    case "/help":
                        print(
                            "/edit [text]      Draft a prompt in $VISUAL/$EDITOR (empty cancels)\n"
                            "/export [path] [--full] Export session to Obsidian Markdown (clean prose by default)\n"
                            "/resume [id]      Pick and resume a saved btr session (or pass ID/prefix)\n"
                            "/rewind [n]       Rewind conversation before user prompt #n (files untouched)\n"
                            "/fork [title]     Branch current conversation into a new session\n"
                            "/merge <id> [--replay] [--summary \"...\"] Fold a forked branch into this session\n"
                            "/rename <title>   Set a custom title for the current session\n"
                            "/thinking [on|off]Toggle dimmed reasoning summaries in terminal output\n"
                            "/context          Show session ID, transcript path, item count, and meter\n"
                            "/model [slug]     Show current model or switch model (resets warm backend session)\n"
                            "/new              Start a brand-new session in the same workdir\n"
                            "/quit             Exit btr  (tip: end a line with \\ for multiline input)",
                            file=sys.stderr,
                        )
                        continue
                    case "/edit":
                        try:
                            draft = _open_in_editor(rest)
                        except OSError as exc:
                            print(f"btr: failed to launch editor: {exc}", file=sys.stderr)
                            continue
                        if not draft:
                            print("(edit cancelled)", file=sys.stderr)
                            continue
                        line = draft
                    case "/export":
                        if runtime.session is None:
                            print("(nothing to export yet — submit a prompt first)", file=sys.stderr)
                            continue
                        try:
                            tokens = shlex.split(rest) if rest else []
                        except ValueError as exc:
                            print(f"btr: invalid /export arguments: {exc}", file=sys.stderr)
                            continue
                        include_tools = False
                        explicit_path: str | None = None
                        bad_arg = False
                        for tok in tokens:
                            if tok == "--full":
                                include_tools = True
                            elif tok.startswith("-"):
                                print(f"Usage: /export [path.md] [--full] (unknown flag {tok!r})", file=sys.stderr)
                                bad_arg = True
                                break
                            elif explicit_path is None:
                                explicit_path = tok
                            else:
                                print("Usage: /export [path.md] [--full]", file=sys.stderr)
                                bad_arg = True
                                break
                        if bad_arg:
                            continue
                        dest = session_ops.resolve_export_path(runtime.session, explicit_path)
                        md_text = session_ops.export_markdown(runtime.session, include_tools=include_tools)
                        try:
                            write_bytes_atomic(dest, md_text.encode("utf-8"))
                        except OSError as exc:
                            print(f"btr: failed to export session to {dest}: {exc}", file=sys.stderr)
                            continue
                        mode_lbl = "full" if include_tools else "prose"
                        print(f"Exported ({mode_lbl}) to {dest}", file=sys.stderr)
                        continue
                    case "/context":
                        safe_parent = sanitize_terminal_text(runtime.parent_id)
                        parent_line = f"parent:     {safe_parent}\n" if safe_parent else ""
                        related = runtime.related_sessions(limit=8)
                        children_ids = [sanitize_terminal_text(str(r["session_id"])) for r in related["children"]]
                        sibling_ids = [sanitize_terminal_text(str(r["session_id"])) for r in related["siblings"]]
                        children_line = (
                            f"children:   {', '.join(children_ids)}  (inspect via `mem session <id>`)\n"
                            if children_ids
                            else ""
                        )
                        siblings_line = (
                            f"siblings:   {', '.join(sibling_ids)}  (inspect via `mem session <id>`)\n"
                            if sibling_ids
                            else ""
                        )
                        safe_title = sanitize_terminal_text(runtime.title)
                        safe_model = sanitize_terminal_text(runtime.model)
                        safe_transcript = sanitize_terminal_text(str(runtime.transcript_path))
                        safe_db = sanitize_terminal_text(str(runtime.db_path))
                        items_count = len(runtime.session.transcript.items) if runtime.session is not None else 0
                        meter = (
                            sanitize_terminal_text(runtime.session.status_line())
                            if runtime.session is not None
                            else "[btr] (not started yet)"
                        )
                        print(
                            f"session:    {runtime.session_id}\n"
                            f"title:      {safe_title or '(untitled)'}\n"
                            f"{parent_line}"
                            f"{children_line}"
                            f"{siblings_line}"
                            f"backend:    {runtime.provider.name} ({runtime.shell.shell_name})\n"
                            f"model:      {safe_model or f'({runtime.provider.name} default)'}\n"
                            f"thinking:   {'on' if state['show_thinking'] else 'off'}\n"
                            f"transcript: {safe_transcript}\n"
                            f"memory_db:  {safe_db}\n"
                            f"items:      {items_count}\n"
                            f"meter:      {meter}",
                            file=sys.stderr,
                        )
                        continue
                    case "/thinking":
                        if not rest:
                            print(f"thinking: {'on' if state['show_thinking'] else 'off'}", file=sys.stderr)
                        else:
                            val = rest.lower()
                            if val in ("on", "true", "1", "yes"):
                                state["show_thinking"] = True
                            elif val in ("off", "false", "0", "no"):
                                state["show_thinking"] = False
                            else:
                                print("Usage: /thinking [on|off]", file=sys.stderr)
                                continue
                            runtime.set_show_thinking(state["show_thinking"])
                            print(f"thinking display: {'on' if state['show_thinking'] else 'off'}", file=sys.stderr)
                        continue
                    case "/rename":
                        if not rest:
                            print("Usage: /rename <new title>", file=sys.stderr)
                            continue
                        try:
                            new_title = runtime.rename(rest)
                            print(f"Renamed session {runtime.session_id} -> {new_title!r}", file=sys.stderr)
                        except ValueError as exc:
                            print(f"btr: {exc}", file=sys.stderr)
                        continue
                    case "/fork":
                        fork_title = rest or None
                        old_id = runtime.session_id
                        try:
                            forked = runtime.spawn_fork(title=fork_title)
                        except (ValueError, OSError, ShellNotFoundError) as exc:
                            print(f"btr: {exc}", file=sys.stderr)
                            continue
                        runner.run(runtime.aclose())
                        runtime = forked
                        state["show_thinking"] = runtime.config.show_thinking
                        _print_banner(runtime, resumed=False, err_color=err_color)
                        print(f"Forked from {old_id}. Run `/resume {old_id}` to jump back anytime.", file=sys.stderr)
                        continue
                    case "/merge":
                        if runtime.session is None:
                            print("(submit a prompt first before merging a branch)", file=sys.stderr)
                            continue
                        try:
                            m_tokens = shlex.split(rest) if rest else []
                        except ValueError as exc:
                            print(f"btr: invalid /merge arguments: {exc}", file=sys.stderr)
                            continue
                        branch_query: str | None = None
                        merge_replay = False
                        merge_summary: str | None = None
                        bad_merge = False
                        mi = 0
                        while mi < len(m_tokens):
                            tok = m_tokens[mi]
                            if tok == "--replay":
                                merge_replay = True
                                mi += 1
                            elif tok == "--summary":
                                if mi + 1 >= len(m_tokens):
                                    print('Usage: /merge <branch_id> [--replay] [--summary "..."]', file=sys.stderr)
                                    bad_merge = True
                                    break
                                merge_summary = m_tokens[mi + 1]
                                mi += 2
                            elif tok.startswith("--summary="):
                                merge_summary = tok.split("=", 1)[1]
                                mi += 1
                            elif tok.startswith("-"):
                                print(f"Usage: /merge <branch_id> [--replay] [--summary \"...\"] (unknown flag {tok!r})", file=sys.stderr)
                                bad_merge = True
                                break
                            elif branch_query is None:
                                branch_query = tok
                                mi += 1
                            else:
                                print('Usage: /merge <branch_id> [--replay] [--summary "..."]', file=sys.stderr)
                                bad_merge = True
                                break
                        if bad_merge or not branch_query:
                            if not bad_merge:
                                print('Usage: /merge <branch_id> [--replay] [--summary "..."]', file=sys.stderr)
                            continue
                        try:
                            branch_id = runtime.store.resolve(branch_query)
                            if branch_id == runtime.session_id:
                                print("btr: cannot merge a session into itself.", file=sys.stderr)
                                continue
                            with runtime.store.open(branch_id) as branch_sess:
                                merged = session_ops.merge(
                                    runtime.session,
                                    branch_sess,
                                    mode="replay" if merge_replay else "squash",
                                    summary=merge_summary,
                                )
                        except (
                            FileNotFoundError,
                            InvalidSessionIdError,
                            SessionBusy,
                            TranscriptValidationError,
                            ValueError,
                            OSError,
                        ) as exc:
                            print(f"btr: {exc}", file=sys.stderr)
                            continue
                        print(
                            f"Merged {merged.branch_session_id} ({merged.mode}, {merged.merged_items} item(s) "
                            f"from fork index {merged.fork_item_index}).",
                            file=sys.stderr,
                        )
                        continue
                    case "/rewind":
                        if runtime.session is None:
                            print("(no user turns in transcript to rewind)", file=sys.stderr)
                            continue
                        turns = runtime.session.list_user_turns()
                        if not turns:
                            print("(no user turns in transcript to rewind)", file=sys.stderr)
                            continue
                        choice_num: int | None = None
                        if rest:
                            try:
                                choice_num = int(rest)
                            except ValueError:
                                print("Usage: /rewind [turn_number]", file=sys.stderr)
                                continue
                        else:
                            print(render_rewind_picker(turns, color=err_color), file=sys.stderr)
                            try:
                                raw_choice = input("Enter turn number (or Enter to cancel): ").strip()
                            except (EOFError, KeyboardInterrupt):
                                print(file=sys.stderr)
                                continue
                            if not raw_choice:
                                continue
                            try:
                                choice_num = int(raw_choice)
                            except ValueError:
                                print("Invalid turn number.", file=sys.stderr)
                                continue
                        try:
                            rw = session_ops.rewind(runtime.session, choice_num)
                        except ValueError as exc:
                            print(f"btr: {exc}", file=sys.stderr)
                            continue
                        print(
                            f"Rewound before prompt #{rw.turn_number} "
                            f"(removed {rw.removed_items} items, {rw.remaining_items} remaining; "
                            "history preserved in memory.db).",
                            file=sys.stderr,
                        )
                        if rw.rewound_prompt:
                            print("Rewound prompt (copy/edit to re-send):", file=sys.stderr)
                            print(f"  {sanitize_terminal_text(rw.rewound_prompt)}", file=sys.stderr)
                        continue
                    case "/resume":
                        target_id: str | None = None
                        if rest:
                            try:
                                target_id = runtime.store.resolve(rest)
                            except (FileNotFoundError, ValueError) as exc:
                                print(f"btr: {exc}", file=sys.stderr)
                                continue
                        else:
                            recent = runtime.store.list_recent(limit=15)
                            if not recent:
                                print("(no saved btr sessions)", file=sys.stderr)
                                continue
                            print(
                                render_session_picker(recent, current_id=runtime.session_id, color=err_color),
                                file=sys.stderr,
                            )
                            try:
                                raw_pick = input("Pick session # or ID prefix (Enter to cancel): ").strip()
                            except (EOFError, KeyboardInterrupt):
                                print(file=sys.stderr)
                                continue
                            if not raw_pick:
                                continue
                            if raw_pick.isdigit():
                                idx = int(raw_pick)
                                if 1 <= idx <= len(recent):
                                    target_id = str(recent[idx - 1]["session_id"])
                                else:
                                    print(f"Pick a number between 1 and {len(recent)}.", file=sys.stderr)
                                    continue
                            else:
                                try:
                                    target_id = runtime.store.resolve(raw_pick)
                                except (FileNotFoundError, ValueError) as exc:
                                    print(f"btr: {exc}", file=sys.stderr)
                                    continue

                        if target_id == runtime.session_id and runtime.is_materialized:
                            print(f"Already in session {target_id}.", file=sys.stderr)
                            continue

                        try:
                            resumed_rt = SessionRuntime.open(
                                store=runtime.store,
                                session_id=target_id,
                                provider_factory=runtime.provider_factory,
                            )
                        except (
                            FileNotFoundError,
                            InvalidSessionIdError,
                            SessionBusy,
                            ShellNotFoundError,
                            TranscriptValidationError,
                            ValueError,
                            OSError,
                        ) as exc:
                            print(f"btr: {exc}", file=sys.stderr)
                            continue

                        runner.run(runtime.aclose())
                        runtime = resumed_rt
                        state["show_thinking"] = runtime.config.show_thinking
                        _print_banner(runtime, resumed=True, err_color=err_color)
                        if runtime.session is not None:
                            recap = render_refresher(runtime.session.transcript.recent_exchanges(2), color=err_color)
                            if recap:
                                print(recap, file=sys.stderr, flush=True)
                        continue
                    case "/model":
                        default_lbl = f"({runtime.provider.name} default)"
                        if not rest:
                            print(f"model: {runtime.model or default_lbl}", file=sys.stderr)
                        else:
                            new_m = runtime.set_model(rest)
                            print(f"switched model to: {new_m or default_lbl}", file=sys.stderr)
                        continue
                    case "/new":
                        next_cfg = runtime.config.with_overrides(show_thinking=state["show_thinking"])
                        new_rt = SessionRuntime.pending(
                            store=runtime.store,
                            config=next_cfg,
                            shell=runtime.shell,
                            provider_factory=runtime.provider_factory,
                        )
                        runner.run(runtime.aclose())
                        runtime = new_rt
                        _print_banner(runtime, resumed=False, err_color=err_color)
                        continue
                    case _ if cmd.startswith("/"):
                        print(f"Unknown command {cmd!r}. Type /help for available commands.", file=sys.stderr)
                        continue
                    case _:
                        pass

                try:
                    finished = runner.run(_execute_turn(runtime, line, render_event))
                except KeyboardInterrupt:
                    print("\n[btr] turn interrupted.", file=sys.stderr)
                    continue

                if finished.status == "error":
                    safe_err = sanitize_terminal_text(finished.response)
                    msg = (
                        f"{RED}[btr] error: {safe_err}{RESET}"
                        if err_color
                        else f"[btr] error: {safe_err}"
                    )
                    print(msg, file=sys.stderr)
                else:
                    if finished.status != "done":
                        note = (
                            f"{YELLOW}[btr] {finished.status}{RESET}"
                            if err_color
                            else f"[btr] {finished.status}"
                        )
                        print(note, file=sys.stderr)
                    if not (state["streamed_last_turn_text"] and not quiet):
                        print()
                        print(render_markdown(finished.response, color=out_color))
        finally:
            runner.run(runtime.aclose())


def _build_root_parser() -> argparse.ArgumentParser:
    provider_choices = ("auto", *registered_providers())
    shell_choices = ("auto", *registered_shells())
    p = argparse.ArgumentParser(
        prog="btr",
        description=(
            "Minimal Bitter-Lesson agent harness (editable transcript, 1 shell tool, SQLite FTS5 memory, toolbox).\n"
            "Subcommands: `btr acp`, `btr import agy|copilot|all`, `btr mem ...`, `btr ctx ...`, `btr view ...`, `btr toolbox ...`, `btr sessions`."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("-p", "--print", "--prompt", dest="prompt", default=None, help="Run a single prompt headlessly")
    p.add_argument("-c", "--continue", dest="cont", action="store_true", help="Resume latest session in this workdir")
    p.add_argument("--session", default=None, help="Resume a specific session ID (or unambiguous prefix)")
    p.add_argument("--provider", choices=provider_choices, default=None, help="Model CLI backend (default: auto)")
    p.add_argument("--shell", choices=shell_choices, default=None, help="Shell executor (default: auto)")
    p.add_argument("--model", default=None, help="Override model slug (default: inherit provider default)")
    p.add_argument(
        "--reasoning-effort",
        choices=("none", "minimal", "low", "medium", "high", "xhigh", "max"),
        default=None,
        help="Optional reasoning effort level (Copilot CLI)",
    )
    p.add_argument("--workdir", default=None, help="Target working directory for shell commands (default: cwd)")
    p.add_argument("--max-turns", type=int, default=None, help="Max loop turns for this run")
    p.add_argument("--home", default=None, help="Override $BTR_HOME (default: ~/.btr)")
    p.add_argument("--json", action="store_true", help="In -p mode, emit a JSON result envelope on stdout")
    p.add_argument(
        "--thinking",
        dest="show_thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Show or hide reasoning summaries on stderr (overrides config)",
    )
    p.add_argument(
        "--cleanup",
        dest="cleanup_sessions",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Clean up or keep ephemeral btr-bare backend sessions on exit (overrides config)",
    )
    p.add_argument("--quiet", action="store_true", help="Suppress progress diagnostics on stderr")
    p.add_argument("--version", action="version", version=f"btr {__version__}")
    return p


_SUBCOMMANDS = frozenset({"acp", "mem", "ctx", "view", "toolbox", "import", "sessions"})


def _extract_subcommand_dispatch(argv: list[str]) -> tuple[str | None, list[str], str | None]:
    """Detect a subcommand even when global `--home` or `--quiet` precedes it."""
    home_override: str | None = None
    i = 0
    n = len(argv)
    while i < n:
        tok = argv[i]
        if tok == "--":
            return None, argv, None
        if tok == "--home":
            if i + 1 >= n:
                return None, argv, None
            home_override = argv[i + 1]
            i += 2
            continue
        if tok.startswith("--home="):
            home_override = tok.split("=", 1)[1]
            i += 1
            continue
        if tok == "--quiet":
            i += 1
            continue
        if tok.startswith("-"):
            return None, argv, None
        if tok in _SUBCOMMANDS:
            return tok, argv[i + 1 :], home_override
        return None, argv, None
    return None, argv, None


def _cli_config_overrides(args: argparse.Namespace, *, workdir: Path, include_workdir: bool) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if include_workdir:
        overrides["workdir"] = str(workdir)
    if args.provider is not None:
        with contextlib.suppress(ValueError):
            overrides["provider"] = ProviderKind(args.provider)
    if args.shell is not None:
        with contextlib.suppress(ValueError):
            overrides["shell"] = ShellKind(args.shell)
    if args.model is not None:
        norm_model = args.model.strip()
        overrides["model"] = None if (not norm_model or norm_model.lower() in ("default", "none")) else norm_model
    if args.reasoning_effort is not None:
        overrides["reasoning_effort"] = args.reasoning_effort
    if args.max_turns is not None:
        overrides["max_turns"] = args.max_turns
    if args.cleanup_sessions is not None:
        overrides["cleanup_sessions"] = args.cleanup_sessions
    if args.show_thinking is not None:
        overrides["show_thinking"] = args.show_thinking
    return overrides


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdio()
    args_list = list(sys.argv[1:] if argv is None else argv)

    subcmd, sub_argv, pre_home = _extract_subcommand_dispatch(args_list)
    if subcmd is not None:
        match subcmd:
            case "acp":
                return acp_main(sub_argv, default_home=pre_home)
            case "mem":
                forwarded = (["--home", pre_home, *sub_argv] if pre_home is not None else sub_argv)
                return mem_main(forwarded)
            case "ctx":
                if pre_home is not None:
                    os.environ["BTR_HOME"] = str(Path(pre_home).expanduser().resolve())
                return ctx_main(sub_argv)
            case "view":
                if pre_home is not None:
                    os.environ["BTR_HOME"] = str(Path(pre_home).expanduser().resolve())
                return view_main(sub_argv)
            case "toolbox":
                forwarded = (["--home", pre_home, *sub_argv] if pre_home is not None else sub_argv)
                return toolbox_main(forwarded)
            case "import":
                return _cmd_import(sub_argv, default_home=pre_home)
            case "sessions":
                return _cmd_sessions(sub_argv, default_home=pre_home)

    parser = _build_root_parser()
    args = parser.parse_args(args_list)

    prompt_text: str | None = None
    if args.prompt is not None:
        if args.prompt == "-":
            try:
                prompt_text = sys.stdin.read()
            except UnicodeDecodeError as exc:
                print(f"btr: failed to decode prompt from stdin as UTF-8: {exc}", file=sys.stderr)
                return 1
        else:
            prompt_text = args.prompt
        if not prompt_text.strip():
            print("btr: prompt cannot be empty.", file=sys.stderr)
            return 1

    try:
        home = ensure_home(args.home)
    except OSError as exc:
        print(f"btr: invalid home directory: {exc}", file=sys.stderr)
        return 1
    workdir = Path(args.workdir).expanduser().resolve() if args.workdir else Path.cwd().resolve()
    store = SessionStore(home)

    session_id: str | None = None
    try:
        if args.session:
            session_id = store.resolve(args.session)
        elif args.cont:
            session_id = store.find_latest_for_cwd(workdir)
            if session_id is None:
                print(f"btr: no previous session found for {workdir}; starting a new one.", file=sys.stderr)
    except (FileNotFoundError, ValueError) as exc:
        print(f"btr: {exc}", file=sys.stderr)
        return 1

    overrides = _cli_config_overrides(
        args, workdir=workdir, include_workdir=(args.workdir is not None or session_id is None)
    )

    custom_provider_factory: ProviderFactory | None = None
    if args.provider is not None and "provider" not in overrides:
        chosen_provider = str(args.provider)

        def _custom_provider_factory(*, home: Path, config: Any, shell_name: str) -> Any:
            return create_provider(chosen_provider, home=home, config=config, shell_name=shell_name)

        custom_provider_factory = _custom_provider_factory

    try:
        custom_shell = create_shell(args.shell, validate=True) if (args.shell is not None and "shell" not in overrides) else None
        if session_id is not None:
            runtime = SessionRuntime.open(
                store=store,
                session_id=session_id,
                config_overrides=overrides or None,
                shell=custom_shell,
                provider_factory=custom_provider_factory,
            )
        else:
            cfg = load_config(home)
            if overrides:
                cfg = cfg.with_overrides(**overrides)
            runtime = SessionRuntime.pending(
                store=store,
                config=cfg,
                shell=custom_shell,
                provider_factory=custom_provider_factory,
            )
    except SessionBusy as exc:
        print(f"btr: {exc}", file=sys.stderr)
        return 2
    except (ShellNotFoundError, TranscriptValidationError, ValueError, FileNotFoundError) as exc:
        print(f"btr: {exc}", file=sys.stderr)
        return 1

    if prompt_text is not None:
        show_t = runtime.config.show_thinking
        on_event = None if args.quiet else make_event_renderer(stream=sys.stderr, get_show_thinking=lambda: show_t)
        t0 = time.monotonic()
        with asyncio.Runner() as runner:
            try:
                finished = runner.run(_execute_turn(runtime, prompt_text, on_event))
            except SessionBusy as exc:
                print(f"btr: {exc}", file=sys.stderr)
                return 2
            except KeyboardInterrupt:
                print("\n[btr] interrupted.", file=sys.stderr)
                return 130
            finally:
                runner.run(runtime.aclose())

        meta = runtime.session.meta if runtime.session is not None else None
        if args.json:
            envelope = {
                "session_id": runtime.session_id,
                "status": finished.status,
                "response": finished.response,
                "provider": runtime.provider.name,
                "shell": runtime.shell.shell_name,
                "model": meta.model if meta is not None else runtime.model,
                "turns": finished.turns,
                "tool_calls": finished.tool_calls,
                "transcript_edits": finished.transcript_edits,
                "duration_s": round(time.monotonic() - t0, 2),
                "usage": {
                    "last_context_tokens": meta.last_context_tokens if meta is not None else 0,
                    "input_tokens": meta.input_tokens if meta is not None else 0,
                    "cached_tokens": meta.cached_tokens if meta is not None else 0,
                    "output_tokens": meta.output_tokens if meta is not None else 0,
                    "thinking_tokens": meta.thinking_tokens if meta is not None else 0,
                },
            }
            print(json.dumps(envelope, indent=2, ensure_ascii=False))
        else:
            if finished.status == "error":
                print(f"btr: {sanitize_terminal_text(finished.response)}", file=sys.stderr)
            else:
                print(render_markdown(finished.response, color=supports_color(sys.stdout)))
        return 0 if finished.status == "done" else 1

    return _run_repl(runtime, quiet=args.quiet)
