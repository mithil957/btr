"""Zero-dependency Agent Client Protocol (ACP v1) JSON-RPC 2.0 `stdio` adapter (`btr acp`).

Bridges ACP-compliant editors (Zed, Neovim, JetBrains, Emacs) or custom TUIs/GUIs directly onto
`btr`'s 3-ring Python core (`TurnEngine`, `SessionStore`, `session_ops`) using stdlib `asyncio` only.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import shlex
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, assert_never

from . import __version__, session_ops
from .config import Config, ensure_home, load_config, write_bytes_atomic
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
from .protocols import ShellExecutor
from .registry import ProviderFactory, create_provider, create_shell, registered_providers, registered_shells
from .runtime import SessionRuntime
from .session import InvalidSessionIdError, SessionBusy, SessionStore
from .shell import ShellNotFoundError
from .transcript import TranscriptValidationError
from .types import AssistantItem, ProviderKind, ShellKind, UserItem

__all__ = [
    "ACP_PROTOCOL_VERSION",
    "AcpServer",
    "build_parser",
    "extract_prompt_text",
    "main",
]

ACP_PROTOCOL_VERSION = 1

# Standard JSON-RPC 2.0 error codes
_ERR_PARSE = -32700
_ERR_INVALID_REQUEST = -32600
_ERR_METHOD_NOT_FOUND = -32601
_ERR_INVALID_PARAMS = -32602
_ERR_INTERNAL = -32603

_AVAILABLE_COMMANDS: list[dict[str, Any]] = [
    {
        "name": "fork",
        "description": "Branch the current btr session into a new independent session",
        "input": {"hint": "[optional title]"},
    },
    {
        "name": "merge",
        "description": "Merge a forked branch into this session (squash by default, or --replay)",
        "input": {"hint": "<branch_id> [--replay] [--summary \"...\"]"},
    },
    {
        "name": "rewind",
        "description": "Rewind conversation before 1-based user prompt #n (workspace files untouched)",
        "input": {"hint": "<turn_number>"},
    },
    {
        "name": "rename",
        "description": "Set a custom title for the active btr session",
        "input": {"hint": "<new title>"},
    },
    {
        "name": "model",
        "description": "Show current model or switch model slug (use 'default' to reset)",
        "input": {"hint": "[model_slug]"},
    },
    {
        "name": "export",
        "description": "Export session transcript to Obsidian-ready Markdown ([path.md] [--full])",
        "input": {"hint": "[path.md] [--full]"},
    },
    {
        "name": "context",
        "description": "Show session ID, transcript.json path, memory.db path, and token/cache meter",
    },
]


def extract_prompt_text(prompt_blocks: Any) -> str:
    """Extract plain prompt text from an ACP `ContentBlock[]` array (or string fallback)."""
    if isinstance(prompt_blocks, str):
        return prompt_blocks
    if not isinstance(prompt_blocks, list):
        raise ValueError("params.prompt must be a list of ACP content blocks")
    parts: list[str] = []
    for block in prompt_blocks:
        if isinstance(block, str):
            parts.append(block)
            continue
        if not isinstance(block, dict):
            continue
        btype = str(block.get("type") or "")
        if btype == "text":
            txt = block.get("text")
            if isinstance(txt, str) and txt:
                parts.append(txt)
        elif btype == "resource":
            res = block.get("resource")
            if isinstance(res, dict):
                uri = str(res.get("uri") or "")
                txt = res.get("text")
                if isinstance(txt, str) and txt:
                    header = f"[Resource: {uri}]\n" if uri else ""
                    parts.append(f"{header}{txt}")
                elif uri:
                    parts.append(f"[Resource: {uri}]")
        elif btype == "resource_link":
            uri = str(block.get("uri") or "")
            name = str(block.get("name") or "")
            if uri and name:
                parts.append(f"[Resource: {name} ({uri})]")
            elif uri or name:
                parts.append(f"[Resource: {uri or name}]")
    return "\n\n".join(p for p in parts if p).strip()


class AcpServer:
    """Async line-delimited JSON-RPC 2.0 server implementing ACP v1 over Ring 1-3 of `btr`."""

    def __init__(
        self,
        *,
        home: Path | None = None,
        config_overrides: dict[str, Any] | None = None,
        provider_factory: ProviderFactory | None = None,
        shell_factory: Callable[[], ShellExecutor] | None = None,
        write_line: Callable[[str], None] | None = None,
    ) -> None:
        self.home = ensure_home(home)
        self.store = SessionStore(self.home)
        self.config_overrides = dict(config_overrides or {})
        self.provider_factory = provider_factory
        self.shell_factory = shell_factory
        self._write_line = write_line

        self._writer: asyncio.StreamWriter | None = None
        self._write_lock = asyncio.Lock()
        self._sessions: dict[str, SessionRuntime] = {}
        self._active_prompts: dict[str, asyncio.Task[None]] = {}
        self._cancelled_sessions: set[str] = set()
        self._initialized = False

    async def _send(self, message: dict[str, Any]) -> None:
        line = json.dumps(message, separators=(",", ":"), ensure_ascii=False)
        async with self._write_lock:
            if self._write_line is not None:
                self._write_line(line)
                return
            if self._writer is not None:
                self._writer.write((line + "\n").encode("utf-8"))
                await self._writer.drain()
            else:
                sys.stdout.write(line + "\n")
                sys.stdout.flush()

    async def _send_result(self, req_id: Any, result: dict[str, Any]) -> None:
        await self._send({"jsonrpc": "2.0", "id": req_id, "result": result})

    async def _send_error(self, req_id: Any, code: int, message: str, *, data: Any = None) -> None:
        err: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            err["data"] = data
        await self._send({"jsonrpc": "2.0", "id": req_id, "error": err})

    async def _send_session_update(
        self,
        session_id: str,
        update: dict[str, Any],
        *,
        meta: dict[str, Any] | None = None,
    ) -> None:
        params: dict[str, Any] = {"sessionId": session_id, "update": update}
        if meta:
            params["_meta"] = meta
        await self._send({"jsonrpc": "2.0", "method": "session/update", "params": params})

    async def _send_text_chunk(
        self,
        session_id: str,
        text: str,
        *,
        kind: str = "agent_message_chunk",
        meta: dict[str, Any] | None = None,
    ) -> None:
        if not text:
            return
        await self._send_session_update(
            session_id,
            {"sessionUpdate": kind, "content": {"type": "text", "text": text}},
            meta=meta,
        )

    async def _advertise_commands(self, session_id: str) -> None:
        await self._send_session_update(
            session_id,
            {"sessionUpdate": "available_commands_update", "availableCommands": _AVAILABLE_COMMANDS},
        )

    def _build_session_config(self, cwd: str | None) -> Config:
        cfg = load_config(self.home)
        overrides = dict(self.config_overrides)
        if cwd:
            overrides["workdir"] = str(Path(cwd).expanduser().resolve())
        elif not cfg.workdir:
            overrides["workdir"] = str(Path.cwd().resolve())
        if overrides:
            cfg = cfg.with_overrides(**overrides)
        return cfg

    def _make_shell(self, cfg: Config) -> ShellExecutor:
        if self.shell_factory is not None:
            sh = self.shell_factory()
            sh.validate()
            return sh
        return create_shell(cfg.shell.value, validate=True)

    async def _handle_initialize(self, req_id: Any, params: dict[str, Any]) -> None:
        raw_ver = params.get("protocolVersion")
        proto_ver = raw_ver if isinstance(raw_ver, int) and not isinstance(raw_ver, bool) else ACP_PROTOCOL_VERSION
        negotiated = ACP_PROTOCOL_VERSION if proto_ver >= ACP_PROTOCOL_VERSION else proto_ver
        self._initialized = True
        await self._send_result(
            req_id,
            {
                "protocolVersion": negotiated,
                "agentCapabilities": {
                    "loadSession": True,
                    "promptCapabilities": {
                        "image": False,
                        "audio": False,
                        "embeddedContext": True,
                    },
                    "mcpCapabilities": {
                        "http": False,
                        "sse": False,
                    },
                    "sessionCapabilities": {},
                },
                "agentInfo": {
                    "name": "btr",
                    "title": "btr",
                    "version": __version__,
                },
                "authMethods": [],
            },
        )

    async def _handle_session_new(self, req_id: Any, params: dict[str, Any]) -> None:
        raw_cwd = params.get("cwd")
        cwd = str(raw_cwd) if isinstance(raw_cwd, str) and raw_cwd.strip() else None
        try:
            cfg = self._build_session_config(cwd)
            shell = self._make_shell(cfg)
            runtime = SessionRuntime.pending(
                store=self.store,
                config=cfg,
                shell=shell,
                provider_factory=self.provider_factory,
            )
        except (ValueError, OSError, ShellNotFoundError) as exc:
            await self._send_error(req_id, _ERR_INVALID_PARAMS, str(exc))
            return

        self._sessions[runtime.session_id] = runtime
        await self._send_result(req_id, {"sessionId": runtime.session_id})
        await self._advertise_commands(runtime.session_id)

    def _find_open_runtime_by_session_id(self, real_session_id: str) -> SessionRuntime | None:
        for rt in self._sessions.values():
            if rt.session_id == real_session_id:
                return rt
        return None

    def _has_active_prompt_for_runtime(self, target: SessionRuntime) -> bool:
        for slot_id, task in self._active_prompts.items():
            if not task.done() and self._sessions.get(slot_id) is target:
                return True
        return False

    async def _handle_session_load(self, req_id: Any, params: dict[str, Any]) -> None:
        raw_sid = params.get("sessionId")
        if not isinstance(raw_sid, str) or not raw_sid.strip():
            await self._send_error(req_id, _ERR_INVALID_PARAMS, "session/load requires a non-empty string sessionId")
            return
        try:
            resolved_id = self.store.resolve(raw_sid)
        except (FileNotFoundError, InvalidSessionIdError, ValueError) as exc:
            await self._send_error(req_id, _ERR_INVALID_PARAMS, str(exc))
            return

        existing = self._find_open_runtime_by_session_id(resolved_id)
        if existing is None:
            overrides = dict(self.config_overrides)
            raw_cwd = params.get("cwd")
            if isinstance(raw_cwd, str) and raw_cwd.strip():
                overrides["workdir"] = str(Path(raw_cwd).expanduser().resolve())
            try:
                shell = self.shell_factory() if self.shell_factory is not None else None
                existing = SessionRuntime.open(
                    store=self.store,
                    session_id=resolved_id,
                    config_overrides=overrides or None,
                    shell=shell,
                    provider_factory=self.provider_factory,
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
                await self._send_error(req_id, _ERR_INTERNAL, str(exc))
                return
            # If the slot key was previously aliased to a forked runtime, preserve that runtime under its own ID
            # rather than leaking its lock or silently replacing the requested parent session.
            prev = self._sessions.get(resolved_id)
            if prev is not None and prev is not existing and prev.session_id != resolved_id:
                self._sessions[prev.session_id] = prev
            self._sessions[resolved_id] = existing
        elif resolved_id not in self._sessions or self._sessions[resolved_id] is not existing:
            self._sessions[resolved_id] = existing

        # Replay historical user/assistant turns per ACP `session/load` contract.
        if existing.session is not None:
            for item in existing.session.transcript.items:
                if isinstance(item, UserItem) and item.content:
                    await self._send_text_chunk(resolved_id, item.content, kind="user_message_chunk")
                elif isinstance(item, AssistantItem) and item.content:
                    await self._send_text_chunk(resolved_id, item.content, kind="agent_message_chunk")

        await self._send_result(req_id, {})
        await self._advertise_commands(resolved_id)

    async def _handle_slash_command(
        self,
        session_id: str,
        runtime: SessionRuntime,
        text: str,
    ) -> tuple[bool, dict[str, Any] | None]:
        """Handle `btr` slash commands (`/fork`, `/rewind`, `/rename`, `/model`, `/export`, `/context`)."""
        parts = text.split(maxsplit=1)
        cmd = parts[0]
        rest = parts[1].strip() if len(parts) > 1 else ""

        match cmd:
            case "/context":
                items_count = len(runtime.session.transcript.items) if runtime.session is not None else 0
                meter = runtime.session.status_line() if runtime.session is not None else "[btr] (not started yet)"
                related = runtime.related_sessions(limit=8)
                children_ids = [str(r["session_id"]) for r in related["children"]]
                sibling_ids = [str(r["session_id"]) for r in related["siblings"]]
                extra = ""
                if runtime.parent_id:
                    extra += f"parent: {runtime.parent_id}\n"
                if children_ids:
                    extra += f"children: {', '.join(children_ids)} (inspect via `mem session <id>`)\n"
                if sibling_ids:
                    extra += f"siblings: {', '.join(sibling_ids)} (inspect via `mem session <id>`)\n"
                reply = (
                    f"session: {runtime.session_id}\n"
                    f"title: {runtime.title or '(untitled)'}\n"
                    f"{extra}"
                    f"backend: {runtime.provider.name} ({runtime.shell.shell_name})\n"
                    f"model: {runtime.model or f'({runtime.provider.name} default)'}\n"
                    f"transcript: {runtime.transcript_path}\n"
                    f"memory_db: {runtime.db_path}\n"
                    f"items: {items_count}\n"
                    f"meter: {meter}"
                )
                await self._send_text_chunk(session_id, reply)
                return True, {"stopReason": "end_turn"}

            case "/rename":
                if not rest:
                    await self._send_text_chunk(session_id, "Usage: /rename <new title>")
                    return True, {"stopReason": "end_turn"}
                try:
                    new_title = runtime.rename(rest)
                    await self._send_text_chunk(session_id, f"Renamed session {runtime.session_id} -> {new_title!r}")
                except ValueError as exc:
                    await self._send_text_chunk(session_id, f"Error: {exc}")
                return True, {"stopReason": "end_turn"}

            case "/model":
                default_lbl = f"({runtime.provider.name} default)"
                if not rest:
                    await self._send_text_chunk(session_id, f"model: {runtime.model or default_lbl}")
                else:
                    new_m = runtime.set_model(rest)
                    await self._send_text_chunk(session_id, f"Switched model to: {new_m or default_lbl}")
                return True, {"stopReason": "end_turn"}

            case "/rewind":
                if runtime.session is None:
                    await self._send_text_chunk(session_id, "(no user turns in transcript to rewind)")
                    return True, {"stopReason": "end_turn"}
                if not rest:
                    turns = runtime.session.list_user_turns()
                    if not turns:
                        await self._send_text_chunk(session_id, "(no user turns in transcript to rewind)")
                    else:
                        listing = "\n".join(f"{n}. {prev[:80]}" for n, prev in turns)
                        await self._send_text_chunk(session_id, f"Usage: /rewind <turn_number>\n\n{listing}")
                    return True, {"stopReason": "end_turn"}
                try:
                    num = int(rest)
                    rw = session_ops.rewind(runtime.session, num)
                    await self._send_text_chunk(
                        session_id,
                        f"Rewound before prompt #{rw.turn_number} "
                        f"(removed {rw.removed_items} items, {rw.remaining_items} remaining; history preserved in memory.db).",
                    )
                except ValueError as exc:
                    await self._send_text_chunk(session_id, f"Error: {exc}")
                return True, {"stopReason": "end_turn"}

            case "/fork":
                fork_title = rest or None
                old_id = runtime.session_id
                try:
                    forked = runtime.spawn_fork(title=fork_title)
                except (ValueError, OSError, ShellNotFoundError) as exc:
                    await self._send_text_chunk(session_id, f"Error: {exc}")
                    return True, {"stopReason": "end_turn"}
                # Switch active ACP session slot onto the new forked handle and evict all stale refs to old runtime.
                await runtime.aclose()
                for stale_key in [k for k, v in self._sessions.items() if v is runtime]:
                    del self._sessions[stale_key]
                self._sessions[session_id] = forked
                await self._send_text_chunk(
                    session_id,
                    f"Forked {old_id} -> {forked.session_id} (title: {forked.title!r}). "
                    "Subsequent prompts in this tab continue on the forked session.",
                    meta={"btr_forked_session_id": forked.session_id, "btr_parent_session_id": old_id},
                )
                return True, {"stopReason": "end_turn", "_meta": {"forkedSessionId": forked.session_id}}

            case "/merge":
                if runtime.session is None:
                    await self._send_text_chunk(session_id, "(submit a prompt first before merging a branch)")
                    return True, {"stopReason": "end_turn"}
                try:
                    m_tokens = shlex.split(rest) if rest else []
                except ValueError as exc:
                    await self._send_text_chunk(session_id, f"Error: invalid /merge arguments: {exc}")
                    return True, {"stopReason": "end_turn"}
                branch_query: str | None = None
                merge_replay = False
                merge_summary: str | None = None
                mi = 0
                while mi < len(m_tokens):
                    tok = m_tokens[mi]
                    if tok == "--replay":
                        merge_replay = True
                        mi += 1
                    elif tok == "--summary" and mi + 1 < len(m_tokens):
                        merge_summary = m_tokens[mi + 1]
                        mi += 2
                    elif tok.startswith("--summary="):
                        merge_summary = tok.split("=", 1)[1]
                        mi += 1
                    elif not tok.startswith("-") and branch_query is None:
                        branch_query = tok
                        mi += 1
                    else:
                        await self._send_text_chunk(session_id, 'Usage: /merge <branch_id> [--replay] [--summary "..."]')
                        return True, {"stopReason": "end_turn"}
                if not branch_query:
                    await self._send_text_chunk(session_id, 'Usage: /merge <branch_id> [--replay] [--summary "..."]')
                    return True, {"stopReason": "end_turn"}
                try:
                    branch_id = runtime.store.resolve(branch_query)
                    if branch_id == runtime.session_id:
                        await self._send_text_chunk(session_id, "Error: cannot merge a session into itself.")
                        return True, {"stopReason": "end_turn"}
                    open_branch = self._find_open_runtime_by_session_id(branch_id)
                    if open_branch is not None:
                        if self._has_active_prompt_for_runtime(open_branch):
                            await self._send_text_chunk(
                                session_id,
                                f"Error: branch session {branch_id} currently has a prompt in progress.",
                            )
                            return True, {"stopReason": "end_turn"}
                        if open_branch.session is None:
                            await self._send_text_chunk(
                                session_id,
                                f"Error: branch {branch_id!r} has no new turns after fork point to merge",
                            )
                            return True, {"stopReason": "end_turn"}
                        merged = session_ops.merge(
                            runtime.session,
                            open_branch.session,
                            mode="replay" if merge_replay else "squash",
                            summary=merge_summary,
                        )
                    else:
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
                    await self._send_text_chunk(session_id, f"Error: {exc}")
                    return True, {"stopReason": "end_turn"}
                await self._send_text_chunk(
                    session_id,
                    f"Merged {merged.branch_session_id} ({merged.mode}, {merged.merged_items} item(s) from fork index {merged.fork_item_index}).",
                )
                return True, {"stopReason": "end_turn", "_meta": {"mergedBranchId": merged.branch_session_id, "mode": merged.mode}}

            case "/export":
                if runtime.session is None:
                    await self._send_text_chunk(session_id, "(nothing to export yet — submit a prompt first)")
                    return True, {"stopReason": "end_turn"}
                try:
                    tokens = shlex.split(rest) if rest else []
                except ValueError as exc:
                    await self._send_text_chunk(session_id, f"Error: invalid /export arguments: {exc}")
                    return True, {"stopReason": "end_turn"}
                include_tools = False
                explicit_path: str | None = None
                for tok in tokens:
                    if tok == "--full":
                        include_tools = True
                    elif not tok.startswith("-") and explicit_path is None:
                        explicit_path = tok
                    else:
                        await self._send_text_chunk(session_id, "Usage: /export [path.md] [--full]")
                        return True, {"stopReason": "end_turn"}
                dest = session_ops.resolve_export_path(runtime.session, explicit_path)
                md = session_ops.export_markdown(runtime.session, include_tools=include_tools)
                try:
                    write_bytes_atomic(dest, md.encode("utf-8"))
                except OSError as exc:
                    await self._send_text_chunk(session_id, f"Error exporting to {dest}: {exc}")
                    return True, {"stopReason": "end_turn"}
                await self._send_text_chunk(session_id, f"Exported session to {dest}")
                return True, {"stopReason": "end_turn", "_meta": {"exportPath": str(dest)}}

            case _:
                return False, None

    async def _run_prompt_task(self, req_id: Any, session_id: str, prompt_text: str) -> None:
        runtime = self._sessions.get(session_id)
        if runtime is None:
            await self._send_error(req_id, _ERR_INVALID_PARAMS, f"unknown sessionId {session_id!r}")
            return

        self._cancelled_sessions.discard(session_id)
        try:
            if prompt_text.startswith("/"):
                handled, result = await self._handle_slash_command(session_id, runtime, prompt_text)
                if handled and result is not None:
                    await self._send_result(req_id, result)
                    return

            streamed_thought = False
            streamed_text = False
            finished: RunFinishedEvent | None = None

            async for event in runtime.run_turn(prompt_text):
                streamed_thought, streamed_text, fin = await self._emit_harness_event(
                    session_id,
                    event,
                    streamed_thought=streamed_thought,
                    streamed_text=streamed_text,
                )
                if fin is not None:
                    finished = fin

            if session_id in self._cancelled_sessions:
                await self._send_result(req_id, {"stopReason": "cancelled"})
                return

            if finished is None:
                await self._send_result(req_id, {"stopReason": "end_turn"})
                return

            if finished.status == "stopped_max_turns":
                await self._send_text_chunk(session_id, f"\n[btr] {finished.response}")
                await self._send_result(req_id, {"stopReason": "max_turn_requests"})
            elif finished.status == "error":
                await self._send_text_chunk(session_id, f"\n[btr] error: {finished.response}")
                await self._send_result(req_id, {"stopReason": "end_turn", "_meta": {"error": finished.response}})
            else:
                if not streamed_text and finished.response:
                    await self._send_text_chunk(session_id, finished.response)
                await self._send_result(req_id, {"stopReason": "end_turn"})

        except asyncio.CancelledError:
            await self._send_result(req_id, {"stopReason": "cancelled"})
        except Exception as exc:
            await self._send_error(req_id, _ERR_INTERNAL, f"prompt execution failed: {exc}")
        finally:
            if self._active_prompts.get(session_id) is asyncio.current_task():
                self._active_prompts.pop(session_id, None)

    async def _emit_harness_event(
        self,
        session_id: str,
        event: HarnessEvent,
        *,
        streamed_thought: bool,
        streamed_text: bool,
    ) -> tuple[bool, bool, RunFinishedEvent | None]:
        """Exhaustively translate a typed `HarnessEvent` into ACP `session/update` notifications."""
        match event:
            case ModelCallEvent():
                return False, False, None
            case ThoughtDeltaEvent(text=chunk):
                if chunk:
                    await self._send_text_chunk(session_id, chunk, kind="agent_thought_chunk")
                    return True, streamed_text, None
                return streamed_thought, streamed_text, None
            case ThoughtEvent(text=thought):
                if not streamed_thought and thought.strip():
                    await self._send_text_chunk(session_id, thought, kind="agent_thought_chunk")
                return streamed_thought, streamed_text, None
            case TextDeltaEvent(text=chunk):
                if chunk:
                    await self._send_text_chunk(session_id, chunk, kind="agent_message_chunk")
                    return streamed_thought, True, None
                return streamed_thought, streamed_text, None
            case StreamResetEvent(reason=reason):
                await self._send_text_chunk(
                    session_id,
                    f"\n[btr] stream interrupted ({reason}); retrying…\n",
                    kind="agent_thought_chunk",
                    meta={"btr_event": "stream_reset"},
                )
                return False, False, None
            case ProgressEvent(text=text):
                if not streamed_text and text.strip():
                    await self._send_text_chunk(session_id, text + "\n", kind="agent_message_chunk")
                return streamed_thought, streamed_text, None
            case ToolStartEvent(call=tc, output_path=opath):
                await self._send_session_update(
                    session_id,
                    {
                        "sessionUpdate": "tool_call",
                        "toolCallId": tc.id,
                        "title": tc.description or tc.command or "shell",
                        "kind": "execute",
                        "status": "in_progress",
                        "rawInput": {
                            "command": tc.command,
                            "description": tc.description,
                            **({"timeout_s": tc.timeout_s} if tc.timeout_s is not None else {}),
                        },
                    },
                    meta={"output_path": opath} if opath else None,
                )
                return streamed_thought, streamed_text, None
            case ToolEndEvent(call=tc, exit_code=rc, duration_s=dur, killed=killed, output=out):
                status = "completed" if (rc == 0 and not killed) else "failed"
                await self._send_session_update(
                    session_id,
                    {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": tc.id,
                        "status": status,
                        "content": [{"type": "content", "content": {"type": "text", "text": out}}],
                        "rawOutput": {
                            "exit_code": rc,
                            "duration_s": round(dur, 3),
                            "killed": killed,
                            "output": out,
                        },
                    },
                )
                return streamed_thought, streamed_text, None
            case TranscriptEditEvent(
                when=when,
                items_before=ib,
                items_after=ia,
                bytes_before=b0,
                bytes_after=b1,
            ):
                await self._send_text_chunk(
                    session_id,
                    f"[btr] transcript.json edited ({ib} -> {ia} items, {b0:,} -> {b1:,} bytes)\n",
                    kind="agent_thought_chunk",
                    meta={"btr_event": "transcript_edit", "when": when},
                )
                return streamed_thought, streamed_text, None
            case TranscriptEditErrorEvent(when=when, error=err, rejected_path=rp):
                await self._send_text_chunk(
                    session_id,
                    f"[btr] transcript.json edit error ({when}): {err}\n",
                    kind="agent_thought_chunk",
                    meta={"btr_event": "transcript_edit_error", "rejected_path": rp},
                )
                return streamed_thought, streamed_text, None
            case TranscriptRollbackEvent(error=err):
                await self._send_text_chunk(
                    session_id,
                    f"[btr] rolled back transcript.json: {err}\n",
                    kind="agent_thought_chunk",
                    meta={"btr_event": "transcript_rollback"},
                )
                return streamed_thought, streamed_text, None
            case TurnDoneEvent(turn=turn, meter=meter, tool_calls=tc_count, usage=u):
                await self._send_text_chunk(
                    session_id,
                    f"{meter}\n",
                    kind="agent_thought_chunk",
                    meta={
                        "btr_event": "turn_done",
                        "turn": turn,
                        "tool_calls": tc_count,
                        "usage": {
                            "input_tokens": u.input_tokens,
                            "cached_tokens": u.cached_tokens,
                            "output_tokens": u.output_tokens,
                            "thinking_tokens": u.thinking_tokens,
                        },
                    },
                )
                return streamed_thought, streamed_text, None
            case RunFinishedEvent() as fin:
                return streamed_thought, streamed_text, fin
            case _ as unreachable:
                assert_never(unreachable)

    async def _handle_session_prompt(self, req_id: Any, params: dict[str, Any]) -> None:
        raw_sid = params.get("sessionId")
        if not isinstance(raw_sid, str) or raw_sid not in self._sessions:
            await self._send_error(req_id, _ERR_INVALID_PARAMS, f"unknown sessionId {raw_sid!r}")
            return
        if raw_sid in self._active_prompts and not self._active_prompts[raw_sid].done():
            await self._send_error(req_id, _ERR_INVALID_REQUEST, f"session {raw_sid!r} already has a prompt in progress")
            return
        try:
            prompt_text = extract_prompt_text(params.get("prompt"))
        except ValueError as exc:
            await self._send_error(req_id, _ERR_INVALID_PARAMS, str(exc))
            return
        if not prompt_text:
            await self._send_error(req_id, _ERR_INVALID_PARAMS, "prompt content cannot be empty")
            return

        task = asyncio.create_task(
            self._run_prompt_task(req_id, raw_sid, prompt_text),
            name=f"btr-acp-prompt-{raw_sid}",
        )
        self._active_prompts[raw_sid] = task

    async def _handle_session_cancel(self, params: dict[str, Any]) -> None:
        raw_sid = params.get("sessionId")
        if not isinstance(raw_sid, str):
            return
        self._cancelled_sessions.add(raw_sid)
        runtime = self._sessions.get(raw_sid)
        if runtime is not None:
            runtime.cancel()
        task = self._active_prompts.get(raw_sid)
        if task is not None and not task.done():
            task.cancel()

    async def handle_line(self, raw_line: str) -> None:
        """Parse and dispatch one line-delimited JSON-RPC 2.0 message."""
        line = raw_line.strip()
        if not line:
            return
        try:
            msg = json.loads(line)
        except ValueError as exc:
            await self._send_error(None, _ERR_PARSE, f"Parse error: {exc}")
            return
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
            req_id = msg.get("id") if isinstance(msg, dict) else None
            await self._send_error(req_id, _ERR_INVALID_REQUEST, "Invalid JSON-RPC 2.0 request")
            return

        method = msg["method"]
        req_id = msg.get("id")
        is_notification = "id" not in msg
        raw_params = msg.get("params")
        params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}

        match method:
            case "initialize":
                await self._handle_initialize(req_id, params)
            case "authenticate":
                if not is_notification:
                    await self._send_result(req_id, {})
            case "session/new":
                await self._handle_session_new(req_id, params)
            case "session/load":
                await self._handle_session_load(req_id, params)
            case "session/prompt":
                await self._handle_session_prompt(req_id, params)
            case "session/cancel":
                await self._handle_session_cancel(params)
            case _:
                if not is_notification:
                    await self._send_error(req_id, _ERR_METHOD_NOT_FOUND, f"Method not found: {method}")

    async def serve_streams(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter | None = None,
    ) -> None:
        """Serve JSON-RPC lines from *reader* until EOF, then cleanly close all active sessions."""
        self._writer = writer
        try:
            while True:
                raw = await reader.readline()
                if not raw:
                    break
                await self.handle_line(raw.decode("utf-8", errors="replace"))
            # Wait for any in-flight prompts triggered just before EOF to finish responding.
            pending = [t for t in self._active_prompts.values() if not t.done()]
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        finally:
            await self.aclose()

    async def serve_stdio(self) -> None:
        """Attach directly to process stdin/stdout using stdlib asyncio (POSIX pipes + fallback)."""
        loop = asyncio.get_running_loop()
        reader = asyncio.StreamReader(limit=10 * 1024 * 1024)
        protocol = asyncio.StreamReaderProtocol(reader)
        await loop.connect_read_pipe(lambda: protocol, sys.stdin.buffer)
        await self.serve_streams(reader, writer=None)

    async def aclose(self) -> None:
        """Cancel active prompts and deterministically close all open `SessionRuntime` handles."""
        for sid, task in list(self._active_prompts.items()):
            rt = self._sessions.get(sid)
            if rt is not None:
                rt.cancel()
            if not task.done():
                task.cancel()
        if self._active_prompts:
            await asyncio.gather(*self._active_prompts.values(), return_exceptions=True)
        self._active_prompts.clear()

        unique_runtimes = {id(rt): rt for rt in self._sessions.values()}
        self._sessions.clear()
        for rt in unique_runtimes.values():
            with contextlib.suppress(Exception):
                await rt.aclose()


def build_parser() -> argparse.ArgumentParser:
    provider_choices = ("auto", *registered_providers())
    shell_choices = ("auto", *registered_shells())
    p = argparse.ArgumentParser(
        prog="btr acp",
        description="Run btr as a zero-dependency Agent Client Protocol (ACP v1) JSON-RPC 2.0 server over stdio.",
    )
    p.add_argument("--home", default=None, help="Override $BTR_HOME (default: ~/.btr)")
    p.add_argument("--provider", choices=provider_choices, default=None, help="Model backend (default: auto)")
    p.add_argument("--shell", choices=shell_choices, default=None, help="Shell executor (default: auto)")
    p.add_argument("--model", default=None, help="Default model slug override")
    p.add_argument("--max-turns", type=int, default=None, help="Max loop turns per prompt")
    p.add_argument(
        "--cleanup",
        dest="cleanup_sessions",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Clean up ephemeral backend sessions on exit",
    )
    return p


def main(argv: list[str] | None = None, *, default_home: str | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    home_arg = args.home if args.home is not None else default_home

    overrides: dict[str, Any] = {}
    if args.provider is not None:
        with contextlib.suppress(ValueError):
            overrides["provider"] = ProviderKind(args.provider)
    if args.shell is not None:
        with contextlib.suppress(ValueError):
            overrides["shell"] = ShellKind(args.shell)
    if args.model is not None:
        norm = args.model.strip()
        overrides["model"] = None if (not norm or norm.lower() in ("default", "none")) else norm
    if args.max_turns is not None:
        overrides["max_turns"] = args.max_turns
    if args.cleanup_sessions is not None:
        overrides["cleanup_sessions"] = args.cleanup_sessions

    custom_factory: ProviderFactory | None = None
    if args.provider is not None and "provider" not in overrides:
        chosen = str(args.provider)

        def _custom_factory(*, home: Path, config: Config, shell_name: str) -> Any:
            return create_provider(chosen, home=home, config=config, shell_name=shell_name)

        custom_factory = _custom_factory

    try:
        server = AcpServer(
            home=Path(home_arg) if home_arg is not None else None,
            config_overrides=overrides,
            provider_factory=custom_factory,
        )
    except (OSError, ValueError) as exc:
        print(f"btr acp: {exc}", file=sys.stderr)
        return 1

    try:
        asyncio.run(server.serve_stdio())
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
