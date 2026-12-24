"""Ring 3 offline dreaming orchestrator (`btr dream`, `btr dream status`, `btr dream reset`)."""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import shutil
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Config, ensure_home, load_config, memory_db_path
from .dream_shell import (
    DEFAULT_MAX_ARTIFACT_BYTES,
    SANDBOX_MODES,
    DreamSandboxUnavailableError,
    DreamShellExecutor,
)
from .engine import TurnEngine
from .events import RunFinishedEvent
from .memory import DREAM_MEMORY_SOURCE, MemoryStore, normalize_dream_scope
from .protocols import Provider
from .providers.agy import AgyProvider
from .providers.base import render_dream_prompt
from .providers.copilot import CopilotProvider
from .providers.gemini import GeminiHttpProvider
from .providers.openai_compat import OpenAICompatibleHttpProvider
from .registry import registered_providers, resolve_provider_name
from .render import make_event_renderer, supports_color
from .session import SessionBusy, SessionLock, SessionStore, new_session_id
from .shell import ShellNotFoundError
from .toolbox import ensure_builtin_shims
from .types import ProviderKind

__all__ = [
    "DEFAULT_DREAM_MAX_TURNS",
    "DreamRunResult",
    "build_dream_kickoff_prompt",
    "create_dream_provider",
    "main",
    "run_dream",
]

DEFAULT_DREAM_MAX_TURNS = 30


@dataclass(slots=True, frozen=True)
class DreamRunResult:
    """Structured outcome of one `btr dream` offline consolidation run."""

    dream_id: str
    status: str
    response: str
    turns: int
    tool_calls: int
    ops_committed: int
    flush_errors: int
    watermark_before: str
    watermark_after: str
    scope: str
    scratch_dir: str
    session_dir: str
    provider: str
    model: str
    sandbox: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "dream_id": self.dream_id,
            "status": self.status,
            "response": self.response,
            "turns": self.turns,
            "tool_calls": self.tool_calls,
            "ops_committed": self.ops_committed,
            "flush_errors": self.flush_errors,
            "watermark_before": self.watermark_before,
            "watermark_after": self.watermark_after,
            "scope": self.scope,
            "scratch_dir": self.scratch_dir,
            "session_dir": self.session_dir,
            "provider": self.provider,
            "model": self.model,
            "sandbox": self.sandbox,
        }


def create_dream_provider(
    pref: str | None = None,
    *,
    home: Path,
    config: Config,
    shell_name: str,
) -> Provider:
    """Instantiate the configured provider loaded with `dream_prompt.md` tailored to its protocol."""
    resolved = resolve_provider_name(pref if pref is not None else config.provider.value, home=home)
    reasoning = config.reasoning_effort.value if config.reasoning_effort else None

    if resolved == "agy":
        prompt_text = render_dream_prompt(shell_name=shell_name, response_mode="agy_finish_tool")
        return AgyProvider(
            home=home,
            model=config.model,
            cleanup_sessions=config.cleanup_sessions,
            prompt_text=prompt_text,
            shell_name=shell_name,
            timeout_s=config.provider_timeout_s,
        )
    if resolved == "copilot":
        prompt_text = render_dream_prompt(shell_name=shell_name, response_mode="raw_json")
        return CopilotProvider(
            home=home,
            model=config.model,
            reasoning_effort=reasoning,
            cleanup_sessions=config.cleanup_sessions,
            prompt_text=prompt_text,
            shell_name=shell_name,
            timeout_s=config.provider_timeout_s,
        )
    if resolved == "gemini":
        prompt_text = render_dream_prompt(shell_name=shell_name, response_mode="native_tool", supports_vision=True)
        return GeminiHttpProvider(
            home=home,
            model=config.model,
            reasoning_effort=reasoning,
            prompt_text=prompt_text,
            shell_name=shell_name,
            timeout_s=config.provider_timeout_s,
        )
    prompt_text = render_dream_prompt(shell_name=shell_name, response_mode="native_tool")
    return OpenAICompatibleHttpProvider(
        provider_name=resolved,
        home=home,
        model=config.model,
        reasoning_effort=reasoning,
        prompt_text=prompt_text,
        shell_name=shell_name,
        timeout_s=config.provider_timeout_s,
    )


def build_dream_kickoff_prompt(
    *,
    dream_id: str,
    scope: str,
    scratch_dir_display: str,
    watermark_before: str,
    watermark_target: str,
    custom_prompt: str | None = None,
) -> str:
    """Build the initial user turn prompt seeding a `btr dream` consolidation session."""
    lines = [
        "[DREAM RUN]",
        f"dream_id: {dream_id}",
        f"scope: {scope or '(global)'}",
        f"scratch_workdir: {scratch_dir_display}",
        f"watermark_before: {watermark_before or '(none — initial consolidation)'}",
        f"watermark_target: {watermark_target or '(no raw events yet)'}",
        "",
    ]
    if custom_prompt and custom_prompt.strip():
        lines.append("Focus instructions:")
        lines.append(custom_prompt.strip())
    else:
        scope_note = (
            f" Focus on sessions and knowledge relevant to scope `{scope}` (plus global patterns)."
            if scope
            else ""
        )
        wm_note = (
            f" Inspect raw sessions/events with `source != '{DREAM_MEMORY_SOURCE}'` and `ts > '{watermark_before}'`."
            if watermark_before
            else f" Inspect recent raw sessions/events with `source != '{DREAM_MEMORY_SOURCE}'`."
        )
        lines.append(
            "Run an offline memory consolidation pass."
            + wm_note
            + scope_note
            + " Review existing active dreams (`mem dream`), distill durable lessons/facts/procedures/"
            "links/artifacts via `dream put` / `dream apply` / `dream artifact` / `dream archive`, "
            "and summarize your changes when done."
        )
    return "\n".join(lines)


async def run_dream(
    *,
    home: Path | str | None = None,
    scope: str = "",
    custom_prompt: str | None = None,
    provider_pref: str | None = None,
    model: str | None = None,
    reasoning_effort: str | None = None,
    max_turns: int | None = None,
    sandbox: str = "auto",
    unsafe_no_sandbox: bool = False,
    allow_network: bool = False,
    docker_image: str = "python:3.13-slim",
    show_thinking: bool | None = None,
    cleanup_sessions: bool | None = None,
    max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
    quiet: bool = False,
    provider_override: Provider | None = None,
    user_home: Path | None = None,
) -> DreamRunResult:
    """Execute one locked, sandboxed offline consolidation run using Ring 1 `TurnEngine`."""
    resolved_home = ensure_home(Path(home) if home is not None else None)
    ensure_builtin_shims(resolved_home)
    norm_scope = normalize_dream_scope(scope)
    dream_id = f"dream-{new_session_id()}"
    scratch_dir = (resolved_home / "dreams" / "work" / dream_id).resolve()

    lock = SessionLock(resolved_home / "dream.lock", "dream")
    lock.acquire()
    try:
        db_path = memory_db_path(resolved_home)
        with MemoryStore(db_path) as store:
            prev_run = store.latest_dream_run(scope=norm_scope, completed_only=True)
            if prev_run is None and norm_scope:
                prev_run = store.latest_dream_run(scope="", completed_only=True)
            watermark_before = str(prev_run.get("payload", {}).get("watermark_after") or "") if prev_run else ""
            watermark_target = store.latest_raw_event_ts()

            cfg = load_config(resolved_home)
            overrides: dict[str, Any] = {
                "workdir": str(scratch_dir),
                "env_scrub_secrets": True,
                "max_turns": max_turns if max_turns is not None else DEFAULT_DREAM_MAX_TURNS,
            }
            if provider_pref is not None:
                with contextlib.suppress(ValueError):
                    overrides["provider"] = ProviderKind(provider_pref)
            if model is not None:
                norm_model = model.strip()
                overrides["model"] = None if (not norm_model or norm_model.lower() in ("default", "none")) else norm_model
            if reasoning_effort is not None:
                overrides["reasoning_effort"] = reasoning_effort
            if show_thinking is not None:
                overrides["show_thinking"] = show_thinking
            if cleanup_sessions is not None:
                overrides["cleanup_sessions"] = cleanup_sessions
            cfg = cfg.with_overrides(**overrides)

            scratch_dir.mkdir(parents=True, exist_ok=True)
            sess_store = SessionStore(resolved_home, store=store)
            title = f"dream ({norm_scope})" if norm_scope else "dream"

            # Create the Ring 2 session BEFORE instantiating the sandbox shell; this writes the
            # `source='btr-dream'` row into memory.db and materializes WAL `-shm` while `store` stays open.
            with sess_store.create(
                cfg,
                session_id=dream_id,
                title=title,
                memory_source=DREAM_MEMORY_SOURCE,
            ) as sess:
                shell = DreamShellExecutor(
                    home=resolved_home,
                    dream_id=dream_id,
                    scratch_dir=scratch_dir,
                    session_dir=sess.session_dir,
                    store=store,
                    sandbox=sandbox,
                    unsafe_no_sandbox=unsafe_no_sandbox,
                    allow_network=allow_network,
                    docker_image=docker_image,
                    max_artifact_bytes=max_artifact_bytes,
                    user_home=user_home,
                )
                shell.validate()
                provider = (
                    provider_override
                    if provider_override is not None
                    else create_dream_provider(
                        provider_pref,
                        home=resolved_home,
                        config=cfg,
                        shell_name=shell.shell_name,
                    )
                )

                renderer = (
                    None
                    if quiet
                    else make_event_renderer(
                        stream=sys.stderr,
                        text_stream=None,
                        color=supports_color(sys.stderr),
                        get_show_thinking=lambda: cfg.show_thinking,
                    )
                )

                kickoff = build_dream_kickoff_prompt(
                    dream_id=dream_id,
                    scope=norm_scope,
                    scratch_dir_display=shell.map_path(scratch_dir),
                    watermark_before=watermark_before,
                    watermark_target=watermark_target,
                    custom_prompt=custom_prompt,
                )

                engine = TurnEngine(session=sess, provider=provider, shell=shell)
                finished: RunFinishedEvent | None = None
                try:
                    async for ev in engine.run_turn(kickoff):
                        if renderer is not None:
                            renderer(ev)
                        if isinstance(ev, RunFinishedEvent):
                            finished = ev
                finally:
                    # Flush any remaining staged ops defensively and release provider/container resources.
                    with contextlib.suppress(Exception):
                        shell.flush_staged_ops()
                    with contextlib.suppress(Exception):
                        await provider.close()
                    if cfg.cleanup_sessions:
                        with contextlib.suppress(Exception):
                            await provider.cleanup()
                    with contextlib.suppress(Exception):
                        await shell.aclose()

                if finished is None:
                    run_status = "error"
                    response_text = "dream session ended without completion event"
                    turns = sess.meta.turn
                    tool_calls = sess.meta.tool_calls
                else:
                    run_status = "completed" if finished.status == "done" else finished.status
                    response_text = finished.response
                    turns = finished.turns
                    tool_calls = finished.tool_calls

                effective_wm_after = watermark_target if run_status == "completed" else watermark_before
                model_used = sess.meta.model or (cfg.model or "")
                run_payload: dict[str, Any] = {
                    "status": run_status,
                    "watermark_before": watermark_before,
                    "watermark_after": effective_wm_after,
                    "model": model_used,
                    "provider": provider.name,
                    "sandbox": shell.backend,
                    "scope": norm_scope,
                    "scratch_dir": str(scratch_dir),
                    "session_dir": str(sess.session_dir),
                    "ops_committed": shell.total_ops_committed,
                    "flush_errors": shell.total_flush_errors,
                    "turns": turns,
                    "tool_calls": tool_calls,
                }
                if custom_prompt and custom_prompt.strip():
                    run_payload["custom_prompt"] = custom_prompt.strip()

                store.upsert_dream(
                    f"run:{dream_id}",
                    kind="run",
                    scope=norm_scope,
                    title=f"Dream run {dream_id}",
                    content=response_text[:4000],
                    status="active",
                    dream_id=dream_id,
                    payload=run_payload,
                )

                return DreamRunResult(
                    dream_id=dream_id,
                    status=run_status,
                    response=response_text,
                    turns=turns,
                    tool_calls=tool_calls,
                    ops_committed=shell.total_ops_committed,
                    flush_errors=shell.total_flush_errors,
                    watermark_before=watermark_before,
                    watermark_after=effective_wm_after,
                    scope=norm_scope,
                    scratch_dir=str(scratch_dir),
                    session_dir=str(sess.session_dir),
                    provider=provider.name,
                    model=model_used,
                    sandbox=shell.backend,
                )
    finally:
        lock.release()


def _cmd_status(argv: list[str], *, default_home: str | None = None) -> int:
    p = argparse.ArgumentParser(prog="btr dream status", description="Show dream memory status and pending raw history.")
    p.add_argument("--home", default=default_home, help="Override $BTR_HOME")
    p.add_argument("--json", action="store_true", help="Emit JSON output")
    p.add_argument("--pretty", action="store_true", help="Pretty-print JSON output (implies --json)")
    args = p.parse_args(argv)

    home = ensure_home(Path(args.home) if args.home else None)
    db_path = memory_db_path(home)
    if not db_path.is_file():
        empty_info = {
            "db_path": str(db_path),
            "total_dreams": 0,
            "active_dreams": 0,
            "groups": [],
            "watermark": "",
            "latest_raw_ts": "",
            "pending_raw_sessions": 0,
            "pending_raw_events": 0,
            "last_run": None,
        }
        if args.json or args.pretty:
            print(json.dumps(empty_info, indent=2 if args.pretty else None, ensure_ascii=False))
        else:
            print(f"Database: {db_path} (not created yet)")
            print("Dreams: 0 active")
        return 0

    with MemoryStore(db_path) as store:
        info = store.dream_status_summary()

    if args.json or args.pretty:
        print(json.dumps(info, indent=2 if args.pretty else None, ensure_ascii=False))
        return 0

    print(f"Database: {info['db_path']}")
    print(f"Dreams: {info['active_dreams']} active ({info['total_dreams']} total including runs/archived)")
    if info["groups"]:
        for g in info["groups"]:
            print(f"  - {g['status']} / {g['kind']}: {g['count']}")
    print(f"Watermark: {info['watermark'] or '(none yet)'}")
    print(
        f"Pending raw history: {info['pending_raw_sessions']} session(s), "
        f"{info['pending_raw_events']} event(s)"
        + (f" (latest: {info['latest_raw_ts']})" if info["latest_raw_ts"] else "")
    )
    last = info.get("last_run")
    if isinstance(last, dict):
        lp = last.get("payload") or {}
        print(
            f"Last run: {last.get('dream_id') or last.get('id')} "
            f"[{lp.get('status', '?')}] at {last.get('updated_at')} "
            f"({lp.get('ops_committed', 0)} op(s), model={lp.get('model') or '?'}, "
            f"sandbox={lp.get('sandbox') or '?'})"
        )
        if lp.get("scratch_dir"):
            print(f"  scratch: {lp['scratch_dir']}")
    return 0


def _cmd_reset(argv: list[str], *, default_home: str | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="btr dream reset",
        description="Clear all rows in `dreams` (and synced `dreams_fts`) without touching raw `sessions` or `events`.",
    )
    p.add_argument("--home", default=default_home, help="Override $BTR_HOME")
    p.add_argument("-y", "--yes", action="store_true", help="Skip confirmation prompt")
    p.add_argument(
        "--remove-artifacts",
        action="store_true",
        help="Also remove stored files under ~/.btr/dreams/artifacts/",
    )
    args = p.parse_args(argv)

    home = ensure_home(Path(args.home) if args.home else None)
    db_path = memory_db_path(home)
    if not db_path.is_file():
        print("No memory.db found; nothing to reset.")
        return 0

    if not args.yes:
        if not sys.stdin.isatty():
            print("btr dream reset: pass --yes to confirm non-interactively.", file=sys.stderr)
            return 2
        try:
            ans = input("Clear all rows from `dreams` (raw sessions/events are preserved)? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            return 1
        if ans not in ("y", "yes"):
            print("Cancelled.")
            return 0

    lock = SessionLock(home / "dream.lock", "dream")
    try:
        lock.acquire()
    except SessionBusy as exc:
        print(f"btr dream reset: {exc}", file=sys.stderr)
        return 2
    try:
        with MemoryStore(db_path) as store:
            deleted = store.reset_dreams()
        removed_artifacts = False
        if args.remove_artifacts:
            art_dir = home / "dreams" / "artifacts"
            if art_dir.is_dir():
                shutil.rmtree(art_dir)
                removed_artifacts = True
        extra = " and removed ~/.btr/dreams/artifacts/" if removed_artifacts else ""
        print(f"Cleared {deleted} dream row(s) from {db_path}{extra} (raw sessions and events preserved).")
        return 0
    finally:
        lock.release()


def _build_dream_parser(*, default_home: str | None = None) -> argparse.ArgumentParser:
    provider_choices = ("auto", *registered_providers())
    p = argparse.ArgumentParser(
        prog="btr dream",
        description=(
            "Run an offline memory consolidation pass into `dreams` inside memory.db.\n"
            "Subcommands: `btr dream status`, `btr dream reset`."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--scope", default="", help="Optional scope filter (e.g. '.' for current workdir, or project path)")
    p.add_argument("-p", "--prompt", default=None, help="Optional custom consolidation focus prompt ('-' reads stdin)")
    p.add_argument("--provider", choices=provider_choices, default=None, help="Model backend (default: auto)")
    p.add_argument("--model", default=None, help="Override model slug")
    p.add_argument(
        "--reasoning-effort",
        choices=("none", "minimal", "low", "medium", "high", "xhigh", "max"),
        default=None,
        help="Optional reasoning effort level",
    )
    p.add_argument("--max-turns", type=int, default=None, help=f"Max turns (default: {DEFAULT_DREAM_MAX_TURNS})")
    p.add_argument(
        "--sandbox",
        choices=SANDBOX_MODES,
        default="auto",
        help="OS sandbox backend (default: auto -> seatbelt on macOS, bwrap on Linux)",
    )
    p.add_argument(
        "--unsafe-no-sandbox",
        action="store_true",
        help="Explicitly disable OS sandboxing (use only on unsupported platforms or trusted environments)",
    )
    p.add_argument("--allow-network", action="store_true", help="Allow outbound shell network inside the dream sandbox")
    p.add_argument("--docker-image", default="python:3.13-slim", help="Container image for --sandbox docker")
    p.add_argument("--home", default=default_home, help="Override $BTR_HOME (default: ~/.btr)")
    p.add_argument("--json", action="store_true", help="Emit JSON result envelope on stdout")
    p.add_argument(
        "--thinking",
        dest="show_thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Show or hide reasoning summaries on stderr",
    )
    p.add_argument(
        "--cleanup",
        dest="cleanup_sessions",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Clean up ephemeral backend sessions on exit",
    )
    p.add_argument("--quiet", action="store_true", help="Suppress progress diagnostics on stderr")
    return p


def main(argv: list[str] | None = None, *, default_home: str | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] == "status":
        return _cmd_status(args_list[1:], default_home=default_home)
    if args_list and args_list[0] == "reset":
        return _cmd_reset(args_list[1:], default_home=default_home)

    parser = _build_dream_parser(default_home=default_home)
    args = parser.parse_args(args_list)

    custom_prompt: str | None = args.prompt
    if custom_prompt == "-":
        try:
            custom_prompt = sys.stdin.read()
        except UnicodeDecodeError as exc:
            print(f"btr dream: failed to decode prompt from stdin: {exc}", file=sys.stderr)
            return 1

    scope_val = str(Path.cwd().resolve()) if args.scope == "." else args.scope

    try:
        res = asyncio.run(
            run_dream(
                home=args.home,
                scope=scope_val,
                custom_prompt=custom_prompt,
                provider_pref=args.provider,
                model=args.model,
                reasoning_effort=args.reasoning_effort,
                max_turns=args.max_turns,
                sandbox=args.sandbox,
                unsafe_no_sandbox=args.unsafe_no_sandbox,
                allow_network=args.allow_network,
                docker_image=args.docker_image,
                show_thinking=args.show_thinking,
                cleanup_sessions=args.cleanup_sessions,
                quiet=args.quiet or args.json,
            )
        )
    except SessionBusy as exc:
        print(f"btr dream: {exc}", file=sys.stderr)
        return 2
    except (DreamSandboxUnavailableError, ShellNotFoundError, ValueError, sqlite3.Error, OSError) as exc:
        print(f"btr dream: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nbtr dream: interrupted.", file=sys.stderr)
        return 130

    if args.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False))
    else:
        print(
            f"[btr dream] {res.dream_id} | status={res.status} | turns={res.turns} | "
            f"ops_committed={res.ops_committed} | sandbox={res.sandbox}",
            file=sys.stderr,
        )
        print(f"[btr dream] scratch preserved at: {res.scratch_dir}", file=sys.stderr)
        if res.response:
            print(res.response)
    return 0 if res.status == "completed" else 1
