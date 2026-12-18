"""Command-line interface and interactive REPL for `btr`."""
from __future__ import annotations

import argparse
import atexit
import json
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__
from .agent import Agent, SessionBusy, list_recent_sessions
from .config import ensure_home, memory_db_path
from .importers.agy import ImportSummary, default_agy_sources, import_agy
from .importers.copilot import default_copilot_sources, import_copilot
from .memory import MemoryStore
from .memory import main as mem_main
from .render import (
    BOLD,
    CYAN,
    DIM,
    GREEN,
    RED,
    RESET,
    YELLOW,
    make_observer,
    render_banner,
    render_markdown,
    render_refresher,
    render_rewind_picker,
    render_session_picker,
    supports_color,
)
from .shell import ShellNotFoundError
from .toolbox import main as toolbox_main

SLASH_COMMANDS = (
    "/resume",
    "/rewind",
    "/fork",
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


def _find_latest_session_for_cwd(home: Path, workdir: Path) -> str | None:
    db_path = memory_db_path(home)
    if db_path.is_file():
        with MemoryStore(db_path) as store:
            row = store.conn.execute(
                "SELECT session_id FROM sessions WHERE source = 'btr' AND cwd = ? "
                "ORDER BY updated_at DESC LIMIT 1",
                (str(workdir.resolve()),),
            ).fetchone()
            if row is not None and (home / "sessions" / row["session_id"]).is_dir():
                return str(row["session_id"])
    sessions_dir = home / "sessions"
    if not sessions_dir.is_dir():
        return None
    candidates: list[tuple[float, str]] = []
    for d in sessions_dir.iterdir():
        meta_file = d / ".state" / "meta.json"
        if not meta_file.is_file():
            continue
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if str(meta.get("workdir") or "") == str(workdir.resolve()):
                candidates.append((meta_file.stat().st_mtime, d.name))
        except (OSError, ValueError):
            continue
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def _resolve_session_id(home: Path, prefix: str) -> str:
    sessions_dir = home / "sessions"
    exact = sessions_dir / prefix
    if exact.is_dir():
        return prefix
    if not sessions_dir.is_dir():
        raise FileNotFoundError(f"session {prefix!r} not found")
    matches = [d.name for d in sorted(sessions_dir.iterdir()) if d.is_dir() and d.name.startswith(prefix)]
    if not matches:
        matches = [d.name for d in sorted(sessions_dir.iterdir()) if d.is_dir() and d.name.endswith(prefix)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"ambiguous session identifier {prefix!r}; matches: {', '.join(matches[:5])}")
    raise FileNotFoundError(f"session {prefix!r} not found")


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


def _cmd_import(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="btr import", description="Backfill external transcripts into memory.db.")
    sub = p.add_subparsers(dest="target", required=True)

    p_agy = sub.add_parser("agy", help="Import Antigravity CLI and App transcripts")
    p_agy.add_argument("--dry-run", action="store_true", help="Preview counts without writing to memory.db")
    p_agy.add_argument("--force", action="store_true", help="Re-read all files ignoring checkpoints")
    p_agy.add_argument("--cli-only", action="store_true", help="Only scan ~/.gemini/antigravity-cli")
    p_agy.add_argument("--app-only", action="store_true", help="Only scan ~/.gemini/antigravity")
    p_agy.add_argument("--home", default=None, help="Override $BTR_HOME")

    p_cop = sub.add_parser("copilot", help="Import GitHub Copilot CLI transcripts (~/.copilot/session-state)")
    p_cop.add_argument("--dry-run", action="store_true", help="Preview counts without writing to memory.db")
    p_cop.add_argument("--force", action="store_true", help="Re-read all files ignoring checkpoints")
    p_cop.add_argument("--copilot-home", default=None, help="Override $COPILOT_HOME (default: ~/.copilot)")
    p_cop.add_argument("--home", default=None, help="Override $BTR_HOME")

    p_all = sub.add_parser("all", help="Import transcripts from all supported local harnesses (AGY + Copilot)")
    p_all.add_argument("--dry-run", action="store_true", help="Preview counts without writing to memory.db")
    p_all.add_argument("--force", action="store_true", help="Re-read all files ignoring checkpoints")
    p_all.add_argument("--copilot-home", default=None, help="Override $COPILOT_HOME (default: ~/.copilot)")
    p_all.add_argument("--home", default=None, help="Override $BTR_HOME")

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


def _cmd_sessions(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="btr sessions", description="List saved btr sessions.")
    p.add_argument("--limit", type=int, default=20, help="Max sessions to display (default: 20)")
    p.add_argument("--all-sources", action="store_true", help="Include backfilled agy / copilot sessions")
    p.add_argument("--home", default=None, help="Override $BTR_HOME")
    args = p.parse_args(argv)

    home = ensure_home(args.home)
    with MemoryStore(memory_db_path(home)) as store:
        if args.all_sources:
            rows = store.conn.execute(
                "SELECT session_id, source, updated_at, cwd, title FROM sessions "
                "ORDER BY updated_at DESC LIMIT ?",
                (max(1, args.limit),),
            ).fetchall()
        else:
            rows = store.conn.execute(
                "SELECT session_id, source, updated_at, cwd, title FROM sessions "
                "WHERE source = 'btr' ORDER BY updated_at DESC LIMIT ?",
                (max(1, args.limit),),
            ).fetchall()
    if not rows:
        print("(no sessions yet)")
        return 0
    for r in rows:
        title = (r["title"] or "(untitled)")[:70]
        print(f"{r['session_id']}  [{r['source']}]  {r['updated_at']}  {title}")
    return 0


def _print_banner(agent: Agent, *, resumed: bool, err_color: bool) -> None:
    s_count, e_count = agent.memory_stats()
    banner = render_banner(
        session_id=agent.session_id,
        title=str(agent.meta.get("title") or ""),
        provider=agent.provider.name,
        shell=agent.shell.shell_name,
        model=str(agent.meta.get("model") or agent.cfg.get("model") or ""),
        workdir=str(agent.workdir),
        memory_sessions=s_count,
        memory_events=e_count,
        resumed=resumed,
        parent_id=str(agent.meta.get("parent_id") or ""),
        show_thinking=bool(agent.cfg.get("show_thinking", True)),
        color=err_color,
    )
    print(banner, file=sys.stderr, flush=True)


def _format_prompt(agent: Agent, *, out_color: bool) -> str:
    title = str(agent.meta.get("title") or "").strip()
    label = f"btr({title[:20]})" if title else "btr"
    if out_color:
        if _HAS_READLINE:
            # Wrap ANSI sequences in \001/\002 so readline calculates visible prompt width accurately.
            return f"\n\001{BOLD}{CYAN}\002{label}>\001{RESET}\002 "
        return f"\n{BOLD}{CYAN}{label}>{RESET} "
    return f"\n{label}> "


def _run_repl(agent: Agent, *, quiet: bool = False) -> int:
    _setup_readline(agent.home)
    err_color = supports_color(sys.stderr)
    out_color = supports_color(sys.stdout)

    state = {"show_thinking": bool(agent.cfg.get("show_thinking", True))}

    def _make_obs() -> Any:
        if quiet:
            return None
        return make_observer(
            stream=sys.stderr,
            color=err_color,
            get_show_thinking=lambda: state["show_thinking"],
        )

    agent.observer = _make_obs()
    resumed = agent.start()
    state["show_thinking"] = bool(agent.cfg.get("show_thinking", True))
    _print_banner(agent, resumed=resumed, err_color=err_color)
    if resumed:
        recap = render_refresher(agent.transcript.recent_exchanges(2), color=err_color)
        if recap:
            print(recap, file=sys.stderr, flush=True)

    try:
        while True:
            try:
                line = _read_prompt_line(_format_prompt(agent, out_color=out_color))
            except EOFError:
                print(file=sys.stderr)
                return 0
            except KeyboardInterrupt:
                print("\n(use /quit or Ctrl+D to exit)", file=sys.stderr)
                continue

            if not line:
                continue
            if line in ("/quit", "/exit"):
                return 0
            if line == "/help":
                print(
                    "/resume [id]      Pick and resume a saved btr session (or pass ID/prefix)\n"
                    "/rewind [n]       Rewind conversation before user prompt #n (files untouched)\n"
                    "/fork [title]     Branch current conversation into a new session\n"
                    "/rename <title>   Set a custom title for the current session\n"
                    "/thinking [on|off]Toggle dimmed reasoning summaries in terminal output\n"
                    "/context          Show session ID, transcript path, item count, and meter\n"
                    "/model [slug]     Show current model or switch model (resets warm backend session)\n"
                    "/new              Start a brand-new session in the same workdir\n"
                    "/quit             Exit btr  (tip: end a line with \\ for multiline input)",
                    file=sys.stderr,
                )
                continue

            if line == "/context":
                parent_line = f"parent:     {agent.meta['parent_id']}\n" if agent.meta.get("parent_id") else ""
                print(
                    f"session:    {agent.session_id}\n"
                    f"title:      {agent.meta.get('title') or '(untitled)'}\n"
                    f"{parent_line}"
                    f"backend:    {agent.provider.name} ({agent.shell.shell_name})\n"
                    f"model:      {agent.meta.get('model') or agent.cfg.get('model') or f'({agent.provider.name} default)'}\n"
                    f"thinking:   {'on' if state['show_thinking'] else 'off'}\n"
                    f"transcript: {agent.transcript.path}\n"
                    f"memory_db:  {agent.db_path}\n"
                    f"items:      {len(agent.transcript.items)}\n"
                    f"meter:      {agent.status_line()}",
                    file=sys.stderr,
                )
                continue

            if line.startswith("/thinking"):
                parts = line.split(maxsplit=1)
                if len(parts) == 1:
                    print(f"thinking: {'on' if state['show_thinking'] else 'off'}", file=sys.stderr)
                else:
                    val = parts[1].strip().lower()
                    if val in ("on", "true", "1", "yes"):
                        state["show_thinking"] = True
                    elif val in ("off", "false", "0", "no"):
                        state["show_thinking"] = False
                    else:
                        print("Usage: /thinking [on|off]", file=sys.stderr)
                        continue
                    agent.cfg["show_thinking"] = state["show_thinking"]
                    agent._save_meta()
                    print(f"thinking display: {'on' if state['show_thinking'] else 'off'}", file=sys.stderr)
                continue

            if line.startswith("/rename"):
                parts = line.split(maxsplit=1)
                if len(parts) < 2 or not parts[1].strip():
                    print("Usage: /rename <new title>", file=sys.stderr)
                    continue
                try:
                    new_title = agent.rename(parts[1])
                    print(f"Renamed session {agent.session_id} -> {new_title!r}", file=sys.stderr)
                except ValueError as exc:
                    print(f"btr: {exc}", file=sys.stderr)
                continue

            if line.startswith("/fork"):
                parts = line.split(maxsplit=1)
                fork_title = parts[1].strip() if len(parts) > 1 else None
                old_id = agent.session_id
                old_cleanup = bool(agent.cfg.get("cleanup_sessions", agent.cfg.get("cleanup_agy_sessions", True)))
                forked = agent.fork(title=fork_title)
                forked.observer = _make_obs()
                agent.close(cleanup=old_cleanup)
                agent = forked
                state["show_thinking"] = bool(agent.cfg.get("show_thinking", True))
                _print_banner(agent, resumed=False, err_color=err_color)
                print(f"Forked from {old_id}. Run `/resume {old_id}` to jump back anytime.", file=sys.stderr)
                continue

            if line.startswith("/rewind"):
                parts = line.split(maxsplit=1)
                turns = agent.list_user_turns()
                if not turns:
                    print("(no user turns in transcript to rewind)", file=sys.stderr)
                    continue
                choice_num: int | None = None
                if len(parts) > 1 and parts[1].strip():
                    try:
                        choice_num = int(parts[1].strip())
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
                    info = agent.rewind(choice_num)
                except ValueError as exc:
                    print(f"btr: {exc}", file=sys.stderr)
                    continue
                print(
                    f"Rewound before prompt #{info['turn_number']} "
                    f"(removed {info['removed_items']} items, {info['remaining_items']} remaining; "
                    "history preserved in memory.db).",
                    file=sys.stderr,
                )
                if info["rewound_prompt"]:
                    print("Rewound prompt (copy/edit to re-send):", file=sys.stderr)
                    print(f"  {info['rewound_prompt']}", file=sys.stderr)
                continue

            if line.startswith("/resume"):
                parts = line.split(maxsplit=1)
                target_id: str | None = None
                if len(parts) > 1 and parts[1].strip():
                    try:
                        target_id = _resolve_session_id(agent.home, parts[1].strip())
                    except (FileNotFoundError, ValueError) as exc:
                        print(f"btr: {exc}", file=sys.stderr)
                        continue
                else:
                    recent = list_recent_sessions(agent.home, limit=15)
                    if not recent:
                        print("(no saved btr sessions)", file=sys.stderr)
                        continue
                    print(render_session_picker(recent, current_id=agent.session_id, color=err_color), file=sys.stderr)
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
                            target_id = _resolve_session_id(agent.home, raw_pick)
                        except (FileNotFoundError, ValueError) as exc:
                            print(f"btr: {exc}", file=sys.stderr)
                            continue

                if target_id == agent.session_id:
                    print(f"Already in session {target_id}.", file=sys.stderr)
                    continue

                old_home = agent.home
                old_cleanup = bool(agent.cfg.get("cleanup_sessions", agent.cfg.get("cleanup_agy_sessions", True)))
                agent.close(cleanup=old_cleanup)
                agent = Agent(
                    session_id=target_id,
                    home=old_home,
                    observer=_make_obs(),
                )
                agent.start()
                state["show_thinking"] = bool(agent.cfg.get("show_thinking", True))
                _print_banner(agent, resumed=True, err_color=err_color)
                recap = render_refresher(agent.transcript.recent_exchanges(2), color=err_color)
                if recap:
                    print(recap, file=sys.stderr, flush=True)
                continue

            if line.startswith("/model"):
                parts = line.split(maxsplit=1)
                default_lbl = f"({agent.provider.name} default)"
                if len(parts) == 1:
                    print(f"model: {agent.meta.get('model') or agent.cfg.get('model') or default_lbl}", file=sys.stderr)
                else:
                    new_m = parts[1].strip()
                    agent.switch_model(None if new_m.lower() in ("default", "none") else new_m)
                    print(f"switched model to: {agent.cfg.get('model') or default_lbl}", file=sys.stderr)
                continue

            if line == "/new":
                old_workdir = agent.workdir
                old_home = agent.home
                old_provider = agent.cfg.get("provider")
                old_shell = agent.cfg.get("shell")
                old_model = agent.cfg.get("model")
                old_effort = agent.cfg.get("reasoning_effort")
                old_cleanup = bool(agent.cfg.get("cleanup_sessions", agent.cfg.get("cleanup_agy_sessions", True)))
                old_thinking = state["show_thinking"]
                agent.close(cleanup=old_cleanup)
                agent = Agent(
                    workdir=old_workdir,
                    home=old_home,
                    provider_name=old_provider,
                    shell_name=old_shell,
                    model=old_model,
                    reasoning_effort=old_effort,
                    cleanup_sessions=old_cleanup,
                    observer=_make_obs(),
                )
                agent.cfg["show_thinking"] = old_thinking
                agent.start()
                _print_banner(agent, resumed=False, err_color=err_color)
                continue

            if line.startswith("/"):
                print(f"Unknown command {line.split()[0]!r}. Type /help for available commands.", file=sys.stderr)
                continue

            try:
                status, reply = agent.submit(line)
            except KeyboardInterrupt:
                print("\n[btr] turn interrupted.", file=sys.stderr)
                continue

            if status == "error":
                msg = f"{RED}[btr] error: {reply}{RESET}" if err_color else f"[btr] error: {reply}"
                print(msg, file=sys.stderr)
            else:
                if status != "done":
                    note = f"{YELLOW}[btr] {status}{RESET}" if err_color else f"[btr] {status}"
                    print(note, file=sys.stderr)
                print()
                print(render_markdown(reply, color=out_color))
    finally:
        agent.close(cleanup=bool(agent.cfg.get("cleanup_sessions", agent.cfg.get("cleanup_agy_sessions", True))))


def _build_root_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="btr",
        description=(
            "Minimal Bitter-Lesson agent harness (editable transcript, 1 shell tool, SQLite FTS5 memory, toolbox).\n"
            "Subcommands: `btr import agy|copilot|all`, `btr mem ...`, `btr toolbox ...`, `btr sessions`."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("-p", "--print", "--prompt", dest="prompt", default=None, help="Run a single prompt headlessly")
    p.add_argument("-c", "--continue", dest="cont", action="store_true", help="Resume latest session in this workdir")
    p.add_argument("--session", default=None, help="Resume a specific session ID (or unambiguous prefix)")
    p.add_argument("--provider", choices=("auto", "agy", "copilot"), default=None, help="Model CLI backend (default: auto)")
    p.add_argument("--shell", choices=("auto", "bash", "pwsh", "powershell"), default=None, help="Shell executor (default: auto)")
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
    p.add_argument("--no-thinking", action="store_true", help="Hide reasoning summaries on stderr")
    p.add_argument("--no-cleanup", action="store_true", help="Keep ephemeral btr-bare backend sessions on exit")
    p.add_argument("--quiet", action="store_true", help="Suppress progress diagnostics on stderr")
    p.add_argument("--version", action="version", version=f"btr {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdio()
    args_list = list(sys.argv[1:] if argv is None else argv)

    # Dispatch subcommands first so their own flags aren't intercepted by root options.
    if args_list:
        first = args_list[0]
        if first == "mem":
            return mem_main(args_list[1:])
        if first == "toolbox":
            return toolbox_main(args_list[1:])
        if first == "import":
            return _cmd_import(args_list[1:])
        if first == "sessions":
            return _cmd_sessions(args_list[1:])

    parser = _build_root_parser()
    args = parser.parse_args(args_list)

    home = ensure_home(args.home)
    workdir = Path(args.workdir).expanduser().resolve() if args.workdir else Path.cwd().resolve()

    session_id: str | None = None
    try:
        if args.session:
            session_id = _resolve_session_id(home, args.session)
        elif args.cont:
            session_id = _find_latest_session_for_cwd(home, workdir)
            if session_id is None:
                print(f"btr: no previous session found for {workdir}; starting a new one.", file=sys.stderr)
    except (FileNotFoundError, ValueError) as exc:
        print(f"btr: {exc}", file=sys.stderr)
        return 1

    cleanup_override = False if args.no_cleanup else None
    agent_workdir = workdir if (args.workdir or session_id is None) else None

    try:
        agent = Agent(
            workdir=agent_workdir,
            session_id=session_id,
            home=home,
            provider_name=args.provider,
            shell_name=args.shell,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            max_turns=args.max_turns,
            cleanup_sessions=cleanup_override,
        )
    except (ShellNotFoundError, ValueError) as exc:
        print(f"btr: {exc}", file=sys.stderr)
        return 1
    if args.no_thinking:
        agent.cfg["show_thinking"] = False

    if args.prompt is not None:
        if not args.quiet:
            show_t = bool(agent.cfg.get("show_thinking", True))
            agent.observer = make_observer(stream=sys.stderr, get_show_thinking=lambda: show_t)
        t0 = time.monotonic()
        try:
            agent.start()
            status, reply = agent.submit(args.prompt)
        except SessionBusy as exc:
            print(f"btr: {exc}", file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            print("\n[btr] interrupted.", file=sys.stderr)
            return 130
        finally:
            agent.close(cleanup=bool(agent.cfg.get("cleanup_sessions", agent.cfg.get("cleanup_agy_sessions", True))))

        if args.json:
            envelope = {
                "session_id": agent.session_id,
                "status": status,
                "response": reply,
                "provider": agent.provider.name,
                "shell": agent.shell.shell_name,
                "model": agent.meta.get("model") or "",
                "turns": agent.meta["turn"],
                "tool_calls": agent.meta["tool_calls"],
                "transcript_edits": agent.meta["transcript_edits"],
                "duration_s": round(time.monotonic() - t0, 2),
                "usage": {
                    "last_context_tokens": agent.meta["last_context_tokens"],
                    "input_tokens": agent.meta["input_tokens"],
                    "cached_tokens": agent.meta["cached_tokens"],
                    "output_tokens": agent.meta["output_tokens"],
                    "thinking_tokens": agent.meta["thinking_tokens"],
                },
            }
            print(json.dumps(envelope, indent=2, ensure_ascii=False))
        else:
            if status == "error":
                print(f"btr: {reply}", file=sys.stderr)
            else:
                print(render_markdown(reply, color=supports_color(sys.stdout)))
        return 0 if status == "done" else 1

    try:
        return _run_repl(agent, quiet=args.quiet)
    except SessionBusy as exc:
        print(f"btr: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
