"""Ring 3 offline dreaming orchestrator (`btr dream`, `btr dream status`, `btr dream reset`)."""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import shutil
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import cyclopts
from cyclopts import Parameter

from .cli_schemas import ReasoningEffort, run_cli_app
from .config import Config, ensure_home, load_config, memory_db_path
from .dream_shell import DEFAULT_MAX_ARTIFACT_BYTES, DreamSandboxUnavailableError, DreamShellExecutor
from .engine import TurnEngine
from .events import RunFinishedEvent
from .memory import DREAM_MEMORY_SOURCE, MemoryStore, normalize_dream_scope
from .protocols import Provider
from .providers.agy import AgyProvider
from .providers.anthropic import AnthropicHttpProvider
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

__all__ = ["DEFAULT_DREAM_MAX_TURNS", "DreamRunResult", "build_dream_kickoff_prompt", "create_dream_provider", "main", "run_dream"]

DEFAULT_DREAM_MAX_TURNS = 30
type DreamSandboxOpt = Literal["auto", "seatbelt", "bwrap", "docker"]


@dataclass(slots=True, frozen=True)
class DreamRunResult:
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
        return dataclasses.asdict(self)


def create_dream_provider(pref: str | None = None, *, home: Path, config: Config, shell_name: str) -> Provider:
    resolved = resolve_provider_name(pref if pref is not None else config.provider.value, home=home)
    reasoning = config.reasoning_effort.value if config.reasoning_effort else None
    common: dict[str, Any] = {"home": home, "model": config.model, "shell_name": shell_name, "timeout_s": config.provider_timeout_s}
    match resolved:
        case "agy":
            return AgyProvider(**common, cleanup_sessions=config.cleanup_sessions, prompt_text=render_dream_prompt(shell_name=shell_name, response_mode="agy_finish_tool"))
        case "copilot":
            return CopilotProvider(**common, reasoning_effort=reasoning, cleanup_sessions=config.cleanup_sessions, prompt_text=render_dream_prompt(shell_name=shell_name, response_mode="raw_json"))
        case "gemini":
            return GeminiHttpProvider(**common, reasoning_effort=reasoning, prompt_text=render_dream_prompt(shell_name=shell_name, response_mode="native_tool", supports_vision=True))
        case "anthropic":
            return AnthropicHttpProvider(**common, reasoning_effort=reasoning, prompt_text=render_dream_prompt(shell_name=shell_name, response_mode="native_tool", supports_vision=True))
        case _:
            return OpenAICompatibleHttpProvider(provider_name=resolved, **common, reasoning_effort=reasoning, prompt_text=render_dream_prompt(shell_name=shell_name, response_mode="native_tool"))


def build_dream_kickoff_prompt(
    *, dream_id: str, scope: str, scratch_dir_display: str,
    watermark_before: str, watermark_target: str, custom_prompt: str | None = None,
) -> str:
    lines = [
        "[DREAM RUN]", f"dream_id: {dream_id}", f"scope: {scope or '(global)'}",
        f"scratch_workdir: {scratch_dir_display}",
        f"watermark_before: {watermark_before or '(none — initial consolidation)'}",
        f"watermark_target: {watermark_target or '(no raw events yet)'}", "",
    ]
    if custom_prompt and custom_prompt.strip():
        lines += ["Focus instructions:", custom_prompt.strip()]
    else:
        wm_note = f" Inspect raw sessions/events with `source != '{DREAM_MEMORY_SOURCE}'` and `ts > '{watermark_before}'`." if watermark_before else f" Inspect recent raw sessions/events with `source != '{DREAM_MEMORY_SOURCE}'`."
        scope_note = f" Focus on sessions and knowledge relevant to scope `{scope}` (plus global patterns)." if scope else ""
        lines.append(f"Run an offline memory consolidation pass.{wm_note}{scope_note} Review existing active dreams (`mem dream`), distill durable lessons/facts/procedures/links/artifacts via `dream put` / `dream apply` / `dream artifact` / `dream archive`, and summarize your changes when done.")
    return "\n".join(lines)


async def run_dream(
    *, home: Path | str | None = None, scope: str = "", custom_prompt: str | None = None,
    provider_pref: str | None = None, model: str | None = None, reasoning_effort: str | None = None,
    max_turns: int | None = None, sandbox: str = "auto", unsafe_no_sandbox: bool = False,
    allow_network: bool = False, docker_image: str = "python:3.13-slim",
    show_thinking: bool | None = None, cleanup_sessions: bool | None = None,
    max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES, quiet: bool = False,
    provider_override: Provider | None = None, user_home: Path | None = None,
) -> DreamRunResult:
    resolved_home = ensure_home(Path(home) if home is not None else None)
    ensure_builtin_shims(resolved_home)
    norm_scope = normalize_dream_scope(scope)
    dream_id = f"dream-{new_session_id()}"
    scratch_dir = (resolved_home / "dreams" / "work" / dream_id).resolve()

    lock = SessionLock(resolved_home / "dream.lock", "dream")
    lock.acquire()
    try:
        with MemoryStore(memory_db_path(resolved_home)) as store:
            prev_run = store.latest_dream_run(scope=norm_scope, completed_only=True) or (store.latest_dream_run(scope="", completed_only=True) if norm_scope else None)
            wm_before = str(prev_run.get("payload", {}).get("watermark_after") or "") if prev_run else ""
            wm_target = store.latest_raw_event_ts()

            ov: dict[str, Any] = {"workdir": str(scratch_dir), "env_scrub_secrets": True, "max_turns": max_turns if max_turns is not None else DEFAULT_DREAM_MAX_TURNS}
            if provider_pref is not None:
                with contextlib.suppress(ValueError):
                    ov["provider"] = ProviderKind(provider_pref)
            if model is not None:
                m = model.strip()
                ov["model"] = None if (not m or m.lower() in ("default", "none")) else m
            for k, v in (("reasoning_effort", reasoning_effort), ("show_thinking", show_thinking), ("cleanup_sessions", cleanup_sessions)):
                if v is not None:
                    ov[k] = v
            cfg = load_config(resolved_home).with_overrides(**ov)

            scratch_dir.mkdir(parents=True, exist_ok=True)
            sess_store = SessionStore(resolved_home, store=store)
            with sess_store.create(cfg, session_id=dream_id, title=f"dream ({norm_scope})" if norm_scope else "dream", memory_source=DREAM_MEMORY_SOURCE) as sess:
                shell = DreamShellExecutor(
                    home=resolved_home, dream_id=dream_id, scratch_dir=scratch_dir, session_dir=sess.session_dir, store=store,
                    sandbox=sandbox, unsafe_no_sandbox=unsafe_no_sandbox, allow_network=allow_network, docker_image=docker_image,
                    max_artifact_bytes=max_artifact_bytes, user_home=user_home,
                )
                shell.validate()
                provider = provider_override or create_dream_provider(provider_pref, home=resolved_home, config=cfg, shell_name=shell.shell_name)
                renderer = None if quiet else make_event_renderer(stream=sys.stderr, text_stream=None, color=supports_color(sys.stderr), get_show_thinking=lambda: cfg.show_thinking)
                kickoff = build_dream_kickoff_prompt(dream_id=dream_id, scope=norm_scope, scratch_dir_display=shell.map_path(scratch_dir), watermark_before=wm_before, watermark_target=wm_target, custom_prompt=custom_prompt)

                finished: RunFinishedEvent | None = None
                try:
                    async for ev in TurnEngine(session=sess, provider=provider, shell=shell).run_turn(kickoff):
                        if renderer is not None:
                            renderer(ev)
                        if isinstance(ev, RunFinishedEvent):
                            finished = ev
                finally:
                    for fn in (shell.flush_staged_ops,):
                        with contextlib.suppress(Exception):
                            fn()
                    with contextlib.suppress(Exception):
                        await provider.close()
                    if cfg.cleanup_sessions:
                        with contextlib.suppress(Exception):
                            await provider.cleanup()
                    with contextlib.suppress(Exception):
                        await shell.aclose()

                if finished is None:
                    run_status, response_text, turns, tool_calls = "error", "dream session ended without completion event", sess.meta.turn, sess.meta.tool_calls
                else:
                    run_status, response_text, turns, tool_calls = ("completed" if finished.status == "done" else finished.status), finished.response, finished.turns, finished.tool_calls

                wm_after = wm_target if run_status == "completed" else wm_before
                model_used = sess.meta.model or (cfg.model or "")
                run_payload: dict[str, Any] = {
                    "status": run_status, "watermark_before": wm_before, "watermark_after": wm_after, "model": model_used,
                    "provider": provider.name, "sandbox": shell.backend, "scope": norm_scope, "scratch_dir": str(scratch_dir),
                    "session_dir": str(sess.session_dir), "ops_committed": shell.total_ops_committed, "flush_errors": shell.total_flush_errors,
                    "turns": turns, "tool_calls": tool_calls, **({"custom_prompt": custom_prompt.strip()} if custom_prompt and custom_prompt.strip() else {}),
                }
                store.upsert_dream(f"run:{dream_id}", kind="run", scope=norm_scope, title=f"Dream run {dream_id}", content=response_text[:4000], status="active", dream_id=dream_id, payload=run_payload)
                return DreamRunResult(
                    dream_id=dream_id, status=run_status, response=response_text, turns=turns, tool_calls=tool_calls,
                    ops_committed=shell.total_ops_committed, flush_errors=shell.total_flush_errors, watermark_before=wm_before,
                    watermark_after=wm_after, scope=norm_scope, scratch_dir=str(scratch_dir), session_dir=str(sess.session_dir),
                    provider=provider.name, model=model_used, sandbox=shell.backend,
                )
    finally:
        lock.release()


def _cmd_status(argv: list[str], *, default_home: str | None = None) -> int:
    app = cyclopts.App(name="btr dream status", help="Show dream memory status and pending raw history.", help_format="plaintext")

    @app.default
    def _run(*, home: str | None = default_home, as_json: Annotated[bool, Parameter(name="--json", negative="")] = False, pretty: Annotated[bool, Parameter(negative="")] = False) -> int:
        db_path = memory_db_path(ensure_home(Path(home) if home else None))
        if not db_path.is_file():
            empty = {"db_path": str(db_path), "total_dreams": 0, "active_dreams": 0, "groups": [], "watermark": "", "latest_raw_ts": "", "pending_raw_sessions": 0, "pending_raw_events": 0, "last_run": None}
            print(json.dumps(empty, indent=2 if pretty else None, ensure_ascii=False) if (as_json or pretty) else f"Database: {db_path} (not created yet)\nDreams: 0 active")
            return 0
        with MemoryStore(db_path) as store:
            info = store.dream_status_summary()
        if as_json or pretty:
            print(json.dumps(info, indent=2 if pretty else None, ensure_ascii=False))
            return 0
        lines = [
            f"Database: {info['db_path']}",
            f"Dreams: {info['active_dreams']} active ({info['total_dreams']} total including runs/archived)",
            *(f"  - {g['status']} / {g['kind']}: {g['count']}" for g in info["groups"]),
            f"Watermark: {info['watermark'] or '(none yet)'}",
            f"Pending raw history: {info['pending_raw_sessions']} session(s), {info['pending_raw_events']} event(s)" + (f" (latest: {info['latest_raw_ts']})" if info["latest_raw_ts"] else ""),
        ]
        if isinstance(last := info.get("last_run"), dict):
            lp = last.get("payload") or {}
            lines.append(f"Last run: {last.get('dream_id') or last.get('id')} [{lp.get('status', '?')}] at {last.get('updated_at')} ({lp.get('ops_committed', 0)} op(s), model={lp.get('model') or '?'}, sandbox={lp.get('sandbox') or '?'})")
            if lp.get("scratch_dir"):
                lines.append(f"  scratch: {lp['scratch_dir']}")
        print("\n".join(lines))
        return 0

    return run_cli_app(app, argv, prog="btr dream status")


def _cmd_reset(argv: list[str], *, default_home: str | None = None) -> int:
    app = cyclopts.App(name="btr dream reset", help="Clear all rows in `dreams` without touching raw `sessions` or `events`.", help_format="plaintext")

    @app.default
    def _run(*, home: str | None = default_home, yes: Annotated[bool, Parameter(name=["-y", "--yes"], negative="")] = False, remove_artifacts: Annotated[bool, Parameter(name="--remove-artifacts", negative="")] = False) -> int:
        resolved = ensure_home(Path(home) if home else None)
        db_path = memory_db_path(resolved)
        if not db_path.is_file():
            print("No memory.db found; nothing to reset.")
            return 0
        if not yes:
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
        lock = SessionLock(resolved / "dream.lock", "dream")
        try:
            lock.acquire()
        except SessionBusy as exc:
            print(f"btr dream reset: {exc}", file=sys.stderr)
            return 2
        try:
            with MemoryStore(db_path) as store:
                deleted = store.reset_dreams()
            removed = False
            if remove_artifacts and (art_dir := resolved / "dreams" / "artifacts").is_dir():
                shutil.rmtree(art_dir)
                removed = True
            print(f"Cleared {deleted} dream row(s) from {db_path}{' and removed ~/.btr/dreams/artifacts/' if removed else ''} (raw sessions and events preserved).")
            return 0
        finally:
            lock.release()

    return run_cli_app(app, argv, prog="btr dream reset")


def main(argv: list[str] | None = None, *, default_home: str | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] == "status":
        return _cmd_status(args_list[1:], default_home=default_home)
    if args_list and args_list[0] == "reset":
        return _cmd_reset(args_list[1:], default_home=default_home)

    app = cyclopts.App(name="btr dream", help="Run an offline memory consolidation pass into `dreams` inside memory.db.", help_format="plaintext")

    @app.default
    def _run(
        *, scope: str = "", prompt: Annotated[str | None, Parameter(name=["-p", "--prompt"])] = None,
        provider: str | None = None, model: str | None = None,
        reasoning_effort: Annotated[ReasoningEffort | None, Parameter(name="--reasoning-effort")] = None,
        max_turns: Annotated[int | None, Parameter(name="--max-turns")] = None,
        sandbox: DreamSandboxOpt = "auto",
        unsafe_no_sandbox: Annotated[bool, Parameter(name="--unsafe-no-sandbox", negative="")] = False,
        allow_network: Annotated[bool, Parameter(name="--allow-network", negative="")] = False,
        docker_image: Annotated[str, Parameter(name="--docker-image")] = "python:3.13-slim",
        home: str | None = default_home,
        as_json: Annotated[bool, Parameter(name="--json", negative="")] = False,
        show_thinking: Annotated[bool | None, Parameter(name="--thinking")] = None,
        cleanup_sessions: Annotated[bool | None, Parameter(name="--cleanup")] = None,
        quiet: Annotated[bool, Parameter(negative="")] = False,
    ) -> int:
        if provider is not None and provider not in ("auto", *registered_providers()):
            raise cyclopts.ValidationError(value=provider, msg=f"invalid --provider {provider!r}")
        custom_prompt = prompt
        if custom_prompt == "-":
            try:
                custom_prompt = sys.stdin.read()
            except UnicodeDecodeError as exc:
                print(f"btr dream: failed to decode prompt from stdin: {exc}", file=sys.stderr)
                return 1
        try:
            res = asyncio.run(run_dream(
                home=home, scope=str(Path.cwd().resolve()) if scope == "." else scope, custom_prompt=custom_prompt,
                provider_pref=provider, model=model, reasoning_effort=reasoning_effort, max_turns=max_turns,
                sandbox=sandbox, unsafe_no_sandbox=unsafe_no_sandbox, allow_network=allow_network, docker_image=docker_image,
                show_thinking=show_thinking, cleanup_sessions=cleanup_sessions, quiet=quiet or as_json,
            ))
        except SessionBusy as exc:
            print(f"btr dream: {exc}", file=sys.stderr)
            return 2
        except (DreamSandboxUnavailableError, ShellNotFoundError, ValueError, sqlite3.Error, OSError) as exc:
            print(f"btr dream: {exc}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("\nbtr dream: interrupted.", file=sys.stderr)
            return 130

        if as_json:
            print(json.dumps(res.to_dict(), ensure_ascii=False))
        else:
            print(f"[btr dream] {res.dream_id} | status={res.status} | turns={res.turns} | ops_committed={res.ops_committed} | sandbox={res.sandbox}\n[btr dream] scratch preserved at: {res.scratch_dir}", file=sys.stderr)
            if res.response:
                print(res.response)
        return 0 if res.status == "completed" else 1

    return run_cli_app(app, args_list, prog="btr dream")
