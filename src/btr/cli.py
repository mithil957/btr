"""Command-line interface and interactive REPL for `btr`."""
from __future__ import annotations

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
from typing import Annotated, Any, Literal

import cyclopts
from cyclopts import Parameter
from pydantic import BaseModel, ConfigDict

from . import __version__
from .acp import main as acp_main
from .branch_cli import cmd_diff, cmd_fanout, cmd_fork, cmd_merge, cmd_tree, cmd_worktree
from .cli_schemas import ReasoningEffort, run_cli_app
from .commands import SHARED_SLASH_COMMANDS, dispatch_slash_command
from .config import ensure_home, load_config, memory_db_path
from .ctx import main as ctx_main
from .dream import main as dream_main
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
from .repl_input import (
    SLASH_COMMANDS,
    ReplInputSession,
    format_repl_help,
    normalize_submitted_prompt,
    should_use_rich_input,
)
from .runtime import SessionRuntime
from .session import InvalidSessionIdError, SessionBusy, SessionStore
from .shell import ShellNotFoundError
from .toolbox import main as toolbox_main
from .transcript import TranscriptValidationError
from .types import ProviderKind, SandboxMode, ShellKind
from .view import main as view_main

_HAS_READLINE = False
_REPL_HELP_TEXT = format_repl_help()
_SUBCOMMANDS = frozenset({"acp", "dream", "mem", "ctx", "view", "toolbox", "import", "sessions", "fork", "fanout", "diff", "merge", "tree", "worktree"})
_ROOT_VALUE_FLAGS = frozenset({"-p", "--prompt", "-s", "--session", "-C", "--workdir", "--home", "--provider", "--shell", "--sandbox", "--model", "--reasoning-effort", "--max-turns"})


def _ensure_utf8_stdio() -> None:
    for s in (sys.stdout, sys.stderr):
        if callable(reconf := getattr(s, "reconfigure", None)):
            with contextlib.suppress(Exception):
                if (enc := (getattr(s, "encoding", "") or "").lower()) and "utf" not in enc:
                    reconf(encoding="utf-8", errors="replace")


def _setup_readline(home: Path) -> None:
    global _HAS_READLINE
    try:
        import readline
    except ImportError:  # pragma: no cover
        _HAS_READLINE = False
        return
    _HAS_READLINE = True
    hp = home / "history"
    with contextlib.suppress(OSError):
        if hp.is_file():
            readline.read_history_file(str(hp))
        readline.set_history_length(2000)

    def _save() -> None:
        with contextlib.suppress(OSError):
            hp.parent.mkdir(parents=True, exist_ok=True)
            readline.write_history_file(str(hp))

    def _comp(text: str, state: int) -> str | None:
        if not readline.get_line_buffer().lstrip().startswith("/"):
            return None
        ms = [c + " " for c in SLASH_COMMANDS if c.startswith(text)]
        return ms[state] if state < len(ms) else None

    atexit.register(_save)
    readline.set_completer(_comp)
    readline.set_completer_delims(" \t\n")
    with contextlib.suppress(Exception):
        readline.parse_and_bind("bind ^I rl_complete" if "libedit" in (getattr(readline, "__doc__", "") or "") else "tab: complete")


def _read_prompt_line(prompt_label: str) -> str:
    first = input(prompt_label)
    if not first.endswith("\\"):
        return normalize_submitted_prompt(first)
    lines = [first[:-1]]
    while (nxt := input("... ")).endswith("\\"):
        lines.append(nxt[:-1])
    return normalize_submitted_prompt("\n".join([*lines, nxt]))


def _print_import_summary(label: str, db_path: Path, s: ImportSummary, *, dry_run: bool) -> None:
    print(f"{'Dry run' if dry_run else 'Imported'} {label} transcripts into {db_path}\n  Sources scanned:      {', '.join(s.sources_scanned) or '(none found)'}\n  Sessions seen:        {s.sessions_seen}\n  Imported/updated:     {s.sessions_imported}\n  Skipped unchanged:    {s.sessions_skipped_unchanged}\n  Skipped btr wrappers: {s.sessions_skipped_btr_wrapper}\n  Events inserted:      {s.events_inserted}")
    if s.errors:
        print(f"  Errors ({len(s.errors)}):\n" + "\n".join(f"    - {e}" for e in s.errors[:10]), file=sys.stderr)


def _cmd_import(argv: list[str], *, default_home: str | None = None) -> int:
    app = cyclopts.App(name="btr import", help="Backfill external transcripts into memory.db.", help_format="plaintext")

    def _run_imp(target: str, *, dry_run: bool, force: bool, cli_only: bool = False, app_only: bool = False, copilot_home: str | None = None, home: str | None = None) -> int:
        rh = home or default_home
        db = memory_db_path(ensure_home(Path(rh) if rh else None))
        with MemoryStore(db) as store:
            if target in ("agy", "all"):
                srcs = [s for s in default_agy_sources() if (not cli_only or app_only or s[0] == "agy-cli") and (not app_only or cli_only or s[0] == "agy-app")]
                _print_import_summary("AGY", db, import_agy(store, sources=srcs, dry_run=dry_run, force=force), dry_run=dry_run)
            if target in ("copilot", "all"):
                _print_import_summary("Copilot CLI", db, import_copilot(store, sources=default_copilot_sources(copilot_home), dry_run=dry_run, force=force), dry_run=dry_run)
        return 0

    @app.command
    def agy(*, dry_run: Annotated[bool, Parameter(name="--dry-run", negative="")] = False, force: Annotated[bool, Parameter(negative="")] = False, cli_only: Annotated[bool, Parameter(name="--cli-only", negative="")] = False, app_only: Annotated[bool, Parameter(name="--app-only", negative="")] = False, home: str | None = None) -> int:
        return _run_imp("agy", dry_run=dry_run, force=force, cli_only=cli_only, app_only=app_only, home=home)

    @app.command
    def copilot(*, dry_run: Annotated[bool, Parameter(name="--dry-run", negative="")] = False, force: Annotated[bool, Parameter(negative="")] = False, copilot_home: Annotated[str | None, Parameter(name="--copilot-home")] = None, home: str | None = None) -> int:
        return _run_imp("copilot", dry_run=dry_run, force=force, copilot_home=copilot_home, home=home)

    @app.command(name="all")
    def all_cmd(*, dry_run: Annotated[bool, Parameter(name="--dry-run", negative="")] = False, force: Annotated[bool, Parameter(negative="")] = False, copilot_home: Annotated[str | None, Parameter(name="--copilot-home")] = None, home: str | None = None) -> int:
        return _run_imp("all", dry_run=dry_run, force=force, copilot_home=copilot_home, home=home)

    if len(argv) >= 2 and argv[0] == "--home":
        argv = [*argv[2:], argv[0], argv[1]]
    elif argv and argv[0].startswith("--home="):
        argv = [*argv[1:], argv[0]]
    return run_cli_app(app, argv, prog="btr import")


def _cmd_sessions(argv: list[str], *, default_home: str | None = None) -> int:
    app = cyclopts.App(name="btr sessions", help="List saved btr sessions.", help_format="plaintext")

    @app.default
    def _run(*, limit: int = 20, all_sources: Annotated[bool, Parameter(name="--all-sources", negative="")] = False, home: str | None = default_home) -> int:
        try:
            db = memory_db_path(ensure_home(Path(home) if home else None))
            if not db.is_file():
                print("(no sessions yet)")
                return 0
            with MemoryReader(db) as reader:
                rows = reader.list_sessions(source=None if all_sources else "btr", limit=max(1, limit))
        except (OSError, FileNotFoundError, sqlite3.Error) as exc:
            print(f"btr: {exc}", file=sys.stderr)
            return 1
        print("\n".join(f"{r['session_id']}  [{r['source']}]  {r['updated_at']}  {sanitize_terminal_text(str(r['title'] or '(untitled)'))[:70]}" for r in rows) if rows else "(no sessions yet)")
        return 0

    return run_cli_app(app, argv, prog="btr sessions")


async def _execute_turn(runtime: SessionRuntime, prompt: str, on_event: Callable[[HarnessEvent], None] | None) -> RunFinishedEvent:
    finished: RunFinishedEvent | None = None
    async for ev in runtime.run_turn(prompt):
        if on_event is not None:
            on_event(ev)
        if isinstance(ev, RunFinishedEvent):
            finished = ev
    return finished or RunFinishedEvent(status="error", response="turn ended without completion event", turns=0, tool_calls=0, transcript_edits=0)


def _print_banner(rt: SessionRuntime, *, resumed: bool, err_color: bool) -> None:
    sc, ec = rt.memory_stats()
    print(render_banner(session_id=rt.session_id, title=rt.title, provider=rt.provider.name, shell=rt.shell.shell_name, model=rt.model, workdir=str(rt.workdir), memory_sessions=sc, memory_events=ec, resumed=resumed, parent_id=rt.parent_id, show_thinking=rt.config.show_thinking, color=err_color), file=sys.stderr, flush=True)


def _open_in_editor(initial_text: str = "") -> str | None:
    raw = (os.environ.get("VISUAL") or os.environ.get("EDITOR") or "vi").strip()
    try:
        cmd = shlex.split(raw) or ["vi"]
    except ValueError:
        cmd = [raw]
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix="btr_prompt_", suffix=".md", delete=False) as f:
            tmp = Path(f.name)
            if initial_text:
                f.write(initial_text if initial_text.endswith("\n") else initial_text + "\n")
        return normalize_submitted_prompt(tmp.read_text(encoding="utf-8")) or None if subprocess.run([*cmd, str(tmp)]).returncode == 0 else None
    finally:
        if tmp is not None:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)


def _format_prompt(rt: SessionRuntime, *, out_color: bool) -> str:
    lbl = f"btr({t[:20]})" if (t := sanitize_terminal_text(rt.title).strip()) else "btr"
    if not out_color:
        return f"{lbl}> "
    return f"\001{BOLD}{CYAN}\002{lbl}>\001{RESET}\002 " if _HAS_READLINE else f"{BOLD}{CYAN}{lbl}>{RESET} "


def _format_toolbar_status(rt: SessionRuntime, *, show_thinking: bool) -> str:
    m = sanitize_terminal_text(rt.model).strip() or rt.provider.name
    bits = [m if len(m) <= 28 else m[:25] + "..."]
    if rt.session is not None and (br := sanitize_terminal_text(rt.session.meta.git_branch).strip()):
        bits.append(f"wt:{br[:18]}")
    if not show_thinking:
        bits.append("thinking:off")
    return " · ".join(bits)


def _read_picker_input(msg: str, read_choice: Callable[[str], str | None] | None) -> str | None:
    try:
        return ((read_choice(msg) or "").strip() if read_choice is not None else input(msg).strip()) or None
    except (EOFError, KeyboardInterrupt):
        print(file=sys.stderr)
        return None


def _pick_rewind_turn(turns: list[tuple[int, str]], *, err_color: bool, read_choice: Callable[[str], str | None] | None = None) -> int | None:
    print(render_rewind_picker(turns, color=err_color), file=sys.stderr)
    if not (raw := _read_picker_input("Enter turn number (or Enter to cancel): ", read_choice)):
        return None
    try:
        return int(raw)
    except ValueError:
        print("Invalid turn number.", file=sys.stderr)
        return None


def _handle_repl_thinking(rest: str, rt: SessionRuntime, state: dict[str, bool]) -> None:
    if not rest:
        print(f"thinking: {'on' if state['show_thinking'] else 'off'}", file=sys.stderr)
        return
    if (v := rest.lower()) in ("on", "true", "1", "yes"):
        state["show_thinking"] = True
    elif v in ("off", "false", "0", "no"):
        state["show_thinking"] = False
    else:
        print("Usage: /thinking [on|off]", file=sys.stderr)
        return
    rt.set_show_thinking(state["show_thinking"])
    print(f"thinking display: {'on' if state['show_thinking'] else 'off'}", file=sys.stderr)


def _handle_repl_resume(rest: str, rt: SessionRuntime, *, runner: asyncio.Runner, err_color: bool, read_choice: Callable[[str], str | None] | None = None) -> SessionRuntime | None:
    try:
        if rest:
            target_id = rt.store.resolve(rest)
        else:
            if not (recent := rt.store.list_recent(limit=15)):
                print("(no saved btr sessions)", file=sys.stderr)
                return None
            print(render_session_picker(recent, current_id=rt.session_id, color=err_color), file=sys.stderr)
            if not (raw := _read_picker_input("Pick session # or ID prefix (Enter to cancel): ", read_choice)):
                return None
            if raw.isdigit():
                if not (1 <= (idx := int(raw)) <= len(recent)):
                    print(f"Pick a number between 1 and {len(recent)}.", file=sys.stderr)
                    return None
                target_id = str(recent[idx - 1]["session_id"])
            else:
                target_id = rt.store.resolve(raw)
        if target_id == rt.session_id and rt.is_materialized:
            print(f"Already in session {target_id}.", file=sys.stderr)
            return None
        resumed_rt = SessionRuntime.open(store=rt.store, session_id=target_id, provider_factory=rt.provider_factory)
    except (FileNotFoundError, InvalidSessionIdError, SessionBusy, ShellNotFoundError, TranscriptValidationError, ValueError, OSError) as exc:
        print(f"btr: {exc}", file=sys.stderr)
        return None
    runner.run(rt.aclose())
    _print_banner(resumed_rt, resumed=True, err_color=err_color)
    if resumed_rt.session is not None and (recap := render_refresher(resumed_rt.session.transcript.recent_exchanges(2), color=err_color)):
        print(recap, file=sys.stderr, flush=True)
    return resumed_rt


def _run_repl(runtime: SessionRuntime, *, quiet: bool = False, repl_input: ReplInputSession | None = None) -> int:
    err_color, out_color, active = supports_color(sys.stderr), supports_color(sys.stdout), [runtime]
    if repl_input is None and should_use_rich_input():
        repl_input = ReplInputSession(history_path=runtime.home / "history", color=out_color, get_recent_sessions=lambda: active[0].store.list_recent(limit=12), open_in_editor=_open_in_editor)
    elif repl_input is None:
        _setup_readline(runtime.home)

    state = {"show_thinking": runtime.config.show_thinking, "streamed_last_turn_text": False}
    base_renderer = None if quiet else make_event_renderer(stream=sys.stderr, text_stream=sys.stdout, color=err_color, get_show_thinking=lambda: bool(state["show_thinking"]))

    def render_event(ev: HarnessEvent) -> None:
        if isinstance(ev, (ModelCallEvent, StreamResetEvent)):
            state["streamed_last_turn_text"] = False
        elif isinstance(ev, TextDeltaEvent) and ev.text:
            state["streamed_last_turn_text"] = True
        if base_renderer is not None:
            base_renderer(ev)

    _print_banner(runtime, resumed=runtime.resumed, err_color=err_color)
    if runtime.resumed and runtime.session is not None and (recap := render_refresher(runtime.session.transcript.recent_exchanges(2), color=err_color)):
        print(recap, file=sys.stderr, flush=True)

    with asyncio.Runner() as runner:
        prefill, need_gap = "", True
        read_choice = (lambda msg: runner.run(repl_input.prompt_choice_async(msg))) if repl_input is not None else None
        try:
            while True:
                active[0] = runtime
                try:
                    if repl_input is not None:
                        if need_gap:
                            print(flush=True)
                        line = runner.run(repl_input.prompt_async(title=runtime.title, status_right=_format_toolbar_status(runtime, show_thinking=bool(state["show_thinking"])), default=prefill))
                        prefill = ""
                    else:
                        if need_gap and sys.stdout.isatty():
                            print(flush=True)
                        line = _read_prompt_line(_format_prompt(runtime, out_color=out_color))
                except EOFError:
                    print(file=sys.stderr)
                    return 0
                except KeyboardInterrupt:
                    print("\n(use /quit or Ctrl+D to exit)", file=sys.stderr)
                    need_gap = False
                    continue
                if not line:
                    need_gap = False
                    continue
                need_gap = True
                parts = line.split(maxsplit=1)
                cmd, rest = parts[0], (parts[1].strip() if len(parts) > 1 else "")

                if cmd in SHARED_SLASH_COMMANDS:
                    res = dispatch_slash_command(cmd, rest, runtime, show_thinking=state["show_thinking"], sanitize=True, choose_rewind_turn=lambda ts: _pick_rewind_turn(ts, err_color=err_color, read_choice=read_choice))
                    if res.new_runtime is not None:
                        runner.run(runtime.aclose())
                        runtime = active[0] = res.new_runtime
                        state["show_thinking"] = runtime.config.show_thinking
                        _print_banner(runtime, resumed=False, err_color=err_color)
                        print(f"Forked from {res.old_session_id}. Run `/resume {res.old_session_id}` to jump back anytime.", file=sys.stderr)
                    elif res.message:
                        print(f"{'btr: ' if res.is_error else ''}{res.message}", file=sys.stderr)
                    if res.rewound_prompt:
                        if repl_input is not None:
                            prefill = res.rewound_prompt
                            print("Rewound prompt loaded into input (Enter to re-send, Ctrl+C to clear).", file=sys.stderr)
                        else:
                            print(f"Rewound prompt (copy/edit to re-send):\n  {sanitize_terminal_text(res.rewound_prompt)}", file=sys.stderr)
                    continue

                match cmd:
                    case "/quit" | "/exit":
                        return 0
                    case "/help":
                        print(_REPL_HELP_TEXT, file=sys.stderr)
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
                    case "/thinking":
                        _handle_repl_thinking(rest, runtime, state)
                        continue
                    case "/resume":
                        if (resumed_rt := _handle_repl_resume(rest, runtime, runner=runner, err_color=err_color, read_choice=read_choice)) is not None:
                            runtime = active[0] = resumed_rt
                            state["show_thinking"] = runtime.config.show_thinking
                        continue
                    case "/new":
                        new_rt = SessionRuntime.pending(store=runtime.store, config=runtime.config.with_overrides(show_thinking=state["show_thinking"]), shell=runtime.shell, provider_factory=runtime.provider_factory)
                        runner.run(runtime.aclose())
                        runtime = active[0] = new_rt
                        _print_banner(runtime, resumed=False, err_color=err_color)
                        continue
                    case _ if cmd.startswith("/") and "/" not in cmd[1:] and "\n" not in line:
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
                    safe = sanitize_terminal_text(finished.response)
                    print(f"{RED}[btr] error: {safe}{RESET}" if err_color else f"[btr] error: {safe}", file=sys.stderr)
                else:
                    if finished.status != "done":
                        print(f"{YELLOW}[btr] {finished.status}{RESET}" if err_color else f"[btr] {finished.status}", file=sys.stderr)
                    if not (state["streamed_last_turn_text"] and not quiet):
                        print(f"\n{render_markdown(finished.response, color=out_color)}")
        finally:
            runner.run(runtime.aclose())


class RootCliArgs(BaseModel):
    model_config = ConfigDict(frozen=True)
    prompt: Annotated[str | None, Parameter(name=["-p", "--print", "--prompt"])] = None
    cont: Annotated[bool, Parameter(name=["-c", "--continue"], negative="")] = False
    session: str | None = None
    provider: str | None = None
    shell: str | None = None
    sandbox: Literal["none", "workspace-rw"] | None = None
    model: str | None = None
    reasoning_effort: Annotated[ReasoningEffort | None, Parameter(name="--reasoning-effort")] = None
    workdir: str | None = None
    max_turns: Annotated[int | None, Parameter(name="--max-turns")] = None
    home: str | None = None
    json_out: Annotated[bool, Parameter(name="--json", negative="")] = False
    show_thinking: Annotated[bool | None, Parameter(name="--thinking")] = None
    cleanup_sessions: Annotated[bool | None, Parameter(name="--cleanup")] = None
    quiet: Annotated[bool, Parameter(negative="")] = False


_DEFAULT_ROOT_ARGS = RootCliArgs()


class _RootParserAdapter:
    def __init__(self) -> None:
        self._app = cyclopts.App(name="btr", version=f"btr {__version__}", help="Minimal Bitter-Lesson agent harness (editable transcript, 1 shell tool, SQLite FTS5 memory, toolbox).", help_format="plaintext")

        @self._app.default
        def _parse(*, opts: Annotated[RootCliArgs, Parameter(name="*")] = _DEFAULT_ROOT_ARGS) -> RootCliArgs:
            if opts.provider is not None and opts.provider not in ("auto", *registered_providers()):
                raise cyclopts.ValidationError(value=opts.provider, msg=f"invalid --provider {opts.provider!r}")
            if opts.shell is not None and opts.shell not in ("auto", *registered_shells()):
                raise cyclopts.ValidationError(value=opts.shell, msg=f"invalid --shell {opts.shell!r}")
            return opts

    def parse_args(self, argv: list[str]) -> RootCliArgs:
        try:
            res = self._app(argv, exit_on_error=False, result_action="return_value")
            if isinstance(res, RootCliArgs):
                return res
            raise SystemExit(0)
        except cyclopts.CycloptsError as exc:
            print(f"btr: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc


def _build_root_parser() -> _RootParserAdapter:
    return _RootParserAdapter()


def _find_misplaced_subcommand(argv: list[str]) -> str | None:
    i, n, saw_other = 0, len(argv), False
    while i < n:
        tok = argv[i]
        if tok == "--" or tok in ("-p", "--prompt") or tok.startswith("--prompt="):
            return None
        if tok in _ROOT_VALUE_FLAGS:
            saw_other, i = (saw_other or tok != "--home"), i + 2
        elif tok.startswith("-"):
            saw_other, i = (saw_other or not (tok.startswith("--home=") or tok == "--quiet")), i + 1
        else:
            return tok if (saw_other and tok in _SUBCOMMANDS) else None
    return None


def _extract_subcommand_dispatch(argv: list[str]) -> tuple[str | None, list[str], str | None]:
    home_override, i, n = None, 0, len(argv)
    while i < n:
        tok = argv[i]
        if tok == "--":
            return None, argv, None
        if tok == "--home":
            if i + 1 >= n:
                return None, argv, None
            home_override, i = argv[i + 1], i + 2
        elif tok.startswith("--home="):
            home_override, i = tok.split("=", 1)[1], i + 1
        elif tok == "--quiet":
            i += 1
        elif tok.startswith("-"):
            return None, argv, None
        elif tok in _SUBCOMMANDS:
            return tok, argv[i + 1 :], home_override
        else:
            return None, argv, None
    return None, argv, None


def _cli_config_overrides(args: RootCliArgs, *, workdir: Path, include_workdir: bool) -> dict[str, Any]:
    ov: dict[str, Any] = {"workdir": str(workdir)} if include_workdir else {}
    for attr, enum_cls in (("provider", ProviderKind), ("shell", ShellKind), ("sandbox", SandboxMode)):
        if (val := getattr(args, attr)) is not None:
            with contextlib.suppress(ValueError):
                ov[attr] = enum_cls(val)
    if args.model is not None:
        m = args.model.strip()
        ov["model"] = None if (not m or m.lower() in ("default", "none")) else m
    for attr in ("reasoning_effort", "max_turns", "cleanup_sessions", "show_thinking"):
        if (val := getattr(args, attr)) is not None:
            ov[attr] = val
    return ov


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdio()
    args_list = list(sys.argv[1:] if argv is None else argv)

    subcmd, sub_argv, pre_home = _extract_subcommand_dispatch(args_list)
    if subcmd is not None:
        if subcmd in ("ctx", "view") and pre_home is not None:
            os.environ["BTR_HOME"] = str(Path(pre_home).expanduser().resolve())
        fwd = ["--home", pre_home, *sub_argv] if pre_home is not None else sub_argv
        dispatch: dict[str, Callable[[], int]] = {
            "acp": lambda: acp_main(sub_argv, default_home=pre_home), "dream": lambda: dream_main(sub_argv, default_home=pre_home),
            "mem": lambda: mem_main(fwd), "ctx": lambda: ctx_main(sub_argv), "view": lambda: view_main(sub_argv), "toolbox": lambda: toolbox_main(fwd),
            "import": lambda: _cmd_import(sub_argv, default_home=pre_home), "sessions": lambda: _cmd_sessions(sub_argv, default_home=pre_home),
            "fork": lambda: cmd_fork(sub_argv, default_home=pre_home), "fanout": lambda: cmd_fanout(sub_argv, default_home=pre_home),
            "diff": lambda: cmd_diff(sub_argv, default_home=pre_home), "merge": lambda: cmd_merge(sub_argv, default_home=pre_home),
            "tree": lambda: cmd_tree(sub_argv, default_home=pre_home), "worktree": lambda: cmd_worktree(sub_argv, default_home=pre_home),
        }
        return dispatch[subcmd]()

    if (misplaced := _find_misplaced_subcommand(args_list)) is not None:
        print(f"btr: place flags after the subcommand (e.g. `btr {misplaced} ...`), not before `{misplaced}` (only `--home` and `--quiet` may precede a subcommand).", file=sys.stderr)
        return 2

    args = _build_root_parser().parse_args(args_list)
    prompt_text: str | None = None
    if args.prompt is not None:
        try:
            prompt_text = sys.stdin.read() if args.prompt == "-" else args.prompt
        except UnicodeDecodeError as exc:
            print(f"btr: failed to decode prompt from stdin as UTF-8: {exc}", file=sys.stderr)
            return 1
        if not prompt_text.strip():
            print("btr: prompt cannot be empty.", file=sys.stderr)
            return 1

    try:
        home = ensure_home(Path(args.home) if args.home else None)
    except OSError as exc:
        print(f"btr: invalid home directory: {exc}", file=sys.stderr)
        return 1
    workdir, store, session_id = (Path(args.workdir).expanduser().resolve() if args.workdir else Path.cwd().resolve()), SessionStore(home), None
    try:
        if args.session:
            session_id = store.resolve(args.session)
        elif args.cont and (session_id := store.find_latest_for_cwd(workdir)) is None:
            print(f"btr: no previous session found for {workdir}; starting a new one.", file=sys.stderr)
    except (FileNotFoundError, ValueError) as exc:
        print(f"btr: {exc}", file=sys.stderr)
        return 1

    overrides = _cli_config_overrides(args, workdir=workdir, include_workdir=(args.workdir is not None or session_id is None))
    custom_pf: ProviderFactory | None = (lambda *, home, config, shell_name, p=str(args.provider): create_provider(p, home=home, config=config, shell_name=shell_name)) if (args.provider is not None and "provider" not in overrides) else None  # type: ignore[misc]
    try:
        custom_shell = create_shell(args.shell, validate=True) if (args.shell is not None and "shell" not in overrides) else None
        if session_id is not None:
            runtime = SessionRuntime.open(store=store, session_id=session_id, config_overrides=overrides or None, shell=custom_shell, provider_factory=custom_pf)
        else:
            cfg = load_config(home)
            runtime = SessionRuntime.pending(store=store, config=cfg.with_overrides(**overrides) if overrides else cfg, shell=custom_shell, provider_factory=custom_pf)
    except SessionBusy as exc:
        print(f"btr: {exc}", file=sys.stderr)
        return 2
    except (ShellNotFoundError, TranscriptValidationError, ValueError, FileNotFoundError) as exc:
        print(f"btr: {exc}", file=sys.stderr)
        return 1

    if prompt_text is not None:
        show_t, t0 = runtime.config.show_thinking, time.monotonic()
        on_event = None if args.quiet else make_event_renderer(stream=sys.stderr, get_show_thinking=lambda: show_t)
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
        if args.json_out:
            print(json.dumps({
                "session_id": runtime.session_id, "status": finished.status, "response": finished.response,
                "provider": runtime.provider.name, "shell": runtime.shell.shell_name,
                "model": meta.model if meta is not None else runtime.model,
                "turns": finished.turns, "tool_calls": finished.tool_calls, "transcript_edits": finished.transcript_edits,
                "duration_s": round(time.monotonic() - t0, 2),
                "usage": {k: getattr(meta, k, 0) if meta is not None else 0 for k in ("last_context_tokens", "input_tokens", "cached_tokens", "output_tokens", "thinking_tokens")},
            }, indent=2, ensure_ascii=False))
        elif finished.status == "error":
            print(f"btr: {sanitize_terminal_text(finished.response)}", file=sys.stderr)
        else:
            print(render_markdown(finished.response, color=supports_color(sys.stdout)))
        return 0 if finished.status == "done" else 1

    return _run_repl(runtime, quiet=args.quiet)
