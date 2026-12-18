"""Async bare GitHub Copilot CLI (`copilot`) provider with zero built-in tools, atomic runtime isolation, and `--resume` caching."""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..config import btr_home, write_bytes_atomic
from ..transcript import serialize_items
from ..types import TranscriptItem
from .base import (
    Provider,
    ProviderError,
    ProviderTransientError,
    TurnResult,
    Usage,
    classify_provider_error,
    extract_action_dict,
    parse_action_dict,
    render_prompt,
    runtime_subdir_key,
)

BARE_AGENT_NAME = "btr-bare"
_STREAM_READER_LIMIT = 10 * 1024 * 1024  # 10 MiB buffer

_SCRUB_COPILOT_VARS = {
    "COPILOT_AGENT_SESSION_ID",
    "COPILOT_CLI",
    "COPILOT_PROJECT_DIR",
    "COPILOT_SESSION_CWD",
    "COPILOT_HOOK_DIR",
    "COPILOT_HOOK_DEPTH",
    "COPILOT_TRACEPARENT",
    "COPILOT_TRACESTATE",
    "OSC7577_TOKEN",
}


def ensure_copilot_runtime(
    home: Path | None = None,
    prompt_text: str | None = None,
    *,
    shell_name: str = "pwsh",
) -> tuple[Path, Path]:
    """Atomically materialize an isolated `~/.btr/copilot-runtime/<shell>-<hash>/.github/agents/btr-bare.agent.md`."""
    root = btr_home(home)
    body = (
        prompt_text
        if prompt_text is not None
        else render_prompt(shell_name=shell_name, response_mode="raw_json")
    ).strip()
    runtime_dir = root / "copilot-runtime" / runtime_subdir_key(shell_name, body)
    agent_dir = runtime_dir / ".github" / "agents"
    agent_dir.mkdir(parents=True, exist_ok=True)

    agent_bytes = (
        "---\n"
        f"name: {BARE_AGENT_NAME}\n"
        "description: Minimal tool-less JSON model kernel for the btr harness.\n"
        "tools: []\n"
        "strict-tools-list: true\n"
        "include-custom-instructions: false\n"
        "skills: []\n"
        "disable-model-invocation: true\n"
        "user-invocable: false\n"
        "---\n\n"
        f"{body}\n"
    ).encode()
    agent_path = agent_dir / f"{BARE_AGENT_NAME}.agent.md"
    try:
        unchanged = agent_path.is_file() and agent_path.read_bytes() == agent_bytes
    except OSError:
        unchanged = False
    if not unchanged:
        write_bytes_atomic(agent_path, agent_bytes)

    return runtime_dir, agent_path


def resolve_copilot_command(copilot_bin: str | Sequence[str] | None = None) -> list[str]:
    """Resolve `copilot` into a safe subprocess argv prefix across Windows (.cmd/.ps1/.exe) and POSIX."""
    if isinstance(copilot_bin, (list, tuple)):
        return [str(x) for x in copilot_bin]

    raw = str(copilot_bin) if copilot_bin else (shutil.which("copilot") or "copilot")
    resolved = shutil.which(raw) or raw
    p = Path(resolved)
    suffix = p.suffix.lower()

    if suffix in (".cmd", ".bat", ".ps1"):
        loader = p.parent / "node_modules" / "@github" / "copilot" / "npm-loader.js"
        if loader.is_file():
            local_node = p.parent / ("node.exe" if os.name == "nt" else "node")
            node_bin = str(local_node) if local_node.is_file() else shutil.which("node")
            if node_bin:
                return [node_bin, str(loader)]

    if suffix in (".cmd", ".bat"):
        comspec = os.environ.get("COMSPEC", "cmd.exe")
        return [comspec, "/c", str(p)]

    if suffix == ".ps1":
        pwsh = shutil.which("pwsh") or shutil.which("powershell") or "pwsh"
        return [pwsh, "-NoProfile", "-File", str(p)]

    return [str(p)]


def _clean_copilot_env(copilot_home: Path | None = None) -> dict[str, str]:
    """Build an isolated env for child `copilot` without touching global settings or auth tokens."""
    env = {k: v for k, v in os.environ.items() if k.upper() not in _SCRUB_COPILOT_VARS}
    env.update(
        {
            "COPILOT_PLUGIN_DIR_ONLY": "true",
            "COPILOT_MCP_TOOL_CACHE": "false",
            "COPILOT_AUTO_UPDATE": "false",
            "COPILOT_DISABLE_LOGIN_SHELL_ENV": "1",
            "COPILOT_DISABLE_RESUME_AUTO_CD": "1",
            "COPILOT_DISABLE_DESKTOP_NOTIFICATIONS": "1",
            "USE_TGREP": "false",
            "NO_COLOR": "1",
        }
    )
    if copilot_home is not None:
        env["COPILOT_HOME"] = str(Path(copilot_home).expanduser().resolve())
    return env


def _active_copilot_home(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("COPILOT_HOME")
    if env:
        return Path(env).expanduser().resolve()
    return (Path.home() / ".copilot").resolve()


def _parse_usage_file(path: Path) -> tuple[Usage, int, int, str]:
    """Parse Copilot CLI `--usage-output-file` JSON.

    Returns `(cumulative_usage, last_call_input, last_call_output, current_model)`.
    Note: Copilot's `inputTokens` already includes `cacheReadTokens`.
    """
    if not path.is_file():
        return Usage(), 0, 0, ""
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return Usage(), 0, 0, ""
    if not isinstance(data, dict):
        return Usage(), 0, 0, ""

    cum_in = 0
    cum_cached = 0
    cum_out = 0
    cum_think = 0
    metrics = data.get("modelMetrics")
    if isinstance(metrics, dict):
        for entry in metrics.values():
            if not isinstance(entry, dict):
                continue
            u = entry.get("usage")
            if not isinstance(u, dict):
                continue
            cum_in += int(u.get("inputTokens") or 0)
            cum_cached += int(u.get("cacheReadTokens") or 0)
            cum_out += int(u.get("outputTokens") or 0)
            cum_think += int(u.get("reasoningTokens") or 0)

    last_in = int(data.get("lastCallInputTokens") or 0)
    last_out = int(data.get("lastCallOutputTokens") or 0)
    model = str(data.get("currentModel") or "")
    return Usage(cum_in, cum_cached, cum_out, cum_think), last_in, last_out, model


def _parse_copilot_jsonl(stdout_text: str) -> dict[str, Any]:
    """Extract assistant response, reasoning, model, session ID, and exit status from JSONL stdout."""
    session_id = ""
    assistant_text = ""
    assistant_model = ""
    thoughts_parts: list[str] = []
    result_obj: dict[str, Any] | None = None
    error_messages: list[str] = []

    for raw_line in stdout_text.splitlines():
        line = raw_line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        ev_type = str(ev.get("type") or "")
        raw_data = ev.get("data")
        data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else {}

        if ev_type == "session.start" and data.get("sessionId"):
            session_id = str(data["sessionId"])
        elif ev_type == "session.auto_mode_resolved" and data.get("chosenModel") and not assistant_model:
            assistant_model = str(data["chosenModel"])
        elif ev_type == "assistant.reasoning":
            txt = str(data.get("content") or "").strip()
            if txt:
                thoughts_parts.append(txt)
        elif ev_type == "assistant.message":
            content = str(data.get("content") or "")
            if content:
                assistant_text = content
            if data.get("model"):
                assistant_model = str(data["model"])
            rt = str(data.get("reasoningText") or "").strip()
            if rt and rt not in thoughts_parts:
                thoughts_parts.append(rt)
        elif ev_type in ("session.error", "error"):
            msg = str(data.get("message") or data.get("error") or ev.get("error") or "").strip()
            if msg:
                error_messages.append(msg)
        elif ev_type == "result":
            result_obj = ev
            if ev.get("sessionId"):
                session_id = str(ev["sessionId"])

    return {
        "session_id": session_id,
        "assistant_text": assistant_text,
        "model": assistant_model,
        "thoughts": "\n\n".join(thoughts_parts),
        "result": result_obj,
        "errors": error_messages,
    }


def _kill_proc_now(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    if sys.platform != "win32":
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGKILL)
            return
    with contextlib.suppress(ProcessLookupError, OSError):
        proc.kill()


async def _kill_proc_tree_async(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    if sys.platform == "win32":
        with contextlib.suppress(OSError, TimeoutError):
            tk = await asyncio.create_subprocess_exec(
                "taskkill",
                "/T",
                "/F",
                "/PID",
                str(proc.pid),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                stdin=asyncio.subprocess.DEVNULL,
            )
            async with asyncio.timeout(5):
                await tk.wait()
        with contextlib.suppress(ProcessLookupError, OSError):
            if proc.returncode is None:
                proc.kill()
    else:
        _kill_proc_now(proc)
    with contextlib.suppress(OSError):
        await proc.wait()


class CopilotProvider(Provider):
    """Async bare GitHub Copilot CLI provider using `--agent btr-bare`, stdin prompts, and `--resume` caching."""

    name = "copilot"

    def __init__(
        self,
        *,
        home: Path | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        cleanup_sessions: bool = True,
        copilot_bin: str | Sequence[str] | None = None,
        copilot_home: Path | None = None,
        prompt_text: str | None = None,
        shell_name: str = "pwsh",
        timeout_s: int = 600,
    ) -> None:
        self.home = btr_home(home)
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.cleanup_sessions = cleanup_sessions
        self.copilot_bin = copilot_bin
        self.copilot_home = Path(copilot_home).expanduser().resolve() if copilot_home else None
        self.prompt_text = prompt_text
        self.shell_name = shell_name
        self.timeout_s = max(1, int(timeout_s))

        self.runtime_dir, self.agent_path = ensure_copilot_runtime(
            self.home, self.prompt_text, shell_name=self.shell_name
        )

        self._lock = asyncio.Lock()
        self._proc: asyncio.subprocess.Process | None = None
        self._session_id: str = ""
        self._synced_len: int = 0
        self._prev_cum_usage: Usage = Usage()
        self.spawned_session_ids: list[str] = []

    async def step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        async with self._lock:
            self.runtime_dir, self.agent_path = ensure_copilot_runtime(
                self.home, self.prompt_text, shell_name=self.shell_name
            )

            fresh = reset or not self._session_id or self._synced_len > len(items)
            if fresh:
                sid = str(uuid.uuid4())
                self._session_id = sid
                self._synced_len = 0
                self._prev_cum_usage = Usage()
                payload_text = session_header.rstrip() + "\n\n" + serialize_items(items)
            else:
                sid = self._session_id
                delta = items[self._synced_len :]
                payload_text = serialize_items(delta) if delta else "[btr] Continue."

            usage_fd, usage_tmp = tempfile.mkstemp(prefix="btr_copilot_usage_", suffix=".json")
            os.close(usage_fd)
            usage_path = Path(usage_tmp)

            cmd_prefix = resolve_copilot_command(self.copilot_bin)
            cmd = [
                *cmd_prefix,
                "-C",
                str(self.runtime_dir),
                "--add-dir",
                str(self.runtime_dir),
                "--agent",
                BARE_AGENT_NAME,
                "--excluded-tools",
                "skill",
                "sql",
                "--disable-builtin-mcps",
                "--no-custom-instructions",
                "--no-ask-user",
                "--no-eager-powershell-resolution",
                "--no-auto-update",
                "--no-color",
                "--output-format",
                "json",
                "--stream",
                "off",
                "--usage-output-file",
                str(usage_path),
            ]
            if fresh:
                cmd.extend(["--session-id", sid])
            else:
                cmd.extend(["--resume", sid])
            if self.model:
                cmd.extend(["--model", self.model])
            if self.reasoning_effort:
                cmd.extend(["--reasoning-effort", self.reasoning_effort])

            try:
                try:
                    if sys.platform == "win32":
                        creationflags = int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
                        proc = await asyncio.create_subprocess_exec(
                            *cmd,
                            cwd=str(self.runtime_dir),
                            stdin=asyncio.subprocess.PIPE,
                            stdout=asyncio.subprocess.PIPE,
                            stderr=asyncio.subprocess.PIPE,
                            limit=_STREAM_READER_LIMIT,
                            env=_clean_copilot_env(self.copilot_home),
                            creationflags=creationflags,
                        )
                    else:
                        proc = await asyncio.create_subprocess_exec(
                            *cmd,
                            cwd=str(self.runtime_dir),
                            stdin=asyncio.subprocess.PIPE,
                            stdout=asyncio.subprocess.PIPE,
                            stderr=asyncio.subprocess.PIPE,
                            limit=_STREAM_READER_LIMIT,
                            env=_clean_copilot_env(self.copilot_home),
                            start_new_session=True,
                        )
                except OSError as exc:
                    self._session_id = ""
                    raise ProviderError(f"Failed to launch `copilot`: {exc}") from exc

                self._proc = proc
                try:
                    async with asyncio.timeout(self.timeout_s):
                        stdout_bytes, stderr_bytes = await proc.communicate(payload_text.encode("utf-8"))
                except TimeoutError:
                    await _kill_proc_tree_async(proc)
                    self._session_id = ""
                    raise ProviderTransientError(f"`copilot` timed out after {self.timeout_s}s") from None
                except asyncio.CancelledError:
                    await _kill_proc_tree_async(proc)
                    self._session_id = ""
                    raise
                finally:
                    if self._proc is proc:
                        self._proc = None

                stdout_text = stdout_bytes.decode("utf-8", errors="replace")
                stderr_text = stderr_bytes.decode("utf-8", errors="replace")

                parsed = _parse_copilot_jsonl(stdout_text)
                reported_sid = parsed["session_id"] or sid
                if reported_sid and reported_sid not in self.spawned_session_ids:
                    self.spawned_session_ids.append(reported_sid)
                self._session_id = reported_sid

                result_obj = parsed["result"]
                exit_code = proc.returncode if proc.returncode is not None else -1
                if isinstance(result_obj, dict) and result_obj.get("exitCode") is not None:
                    with contextlib.suppress(TypeError, ValueError):
                        exit_code = int(result_obj["exitCode"])

                if exit_code != 0:
                    self._session_id = ""
                    err_parts = list(parsed["errors"])
                    if stderr_text.strip():
                        err_parts.append(stderr_text.strip())
                    detail = "\n".join(err_parts) if err_parts else f"copilot exited with code {exit_code}"
                    raise classify_provider_error(detail)

                cum_usage, last_in, last_out, usage_model = _parse_usage_file(usage_path)
                turn_in = last_in if last_in > 0 else max(0, cum_usage.input_tokens - self._prev_cum_usage.input_tokens)
                turn_cached = max(0, cum_usage.cached_tokens - self._prev_cum_usage.cached_tokens)
                if turn_in > 0 and turn_cached > turn_in:
                    turn_cached = turn_in
                turn_out = last_out if last_out > 0 else max(0, cum_usage.output_tokens - self._prev_cum_usage.output_tokens)
                turn_think = max(0, cum_usage.thinking_tokens - self._prev_cum_usage.thinking_tokens)
                self._prev_cum_usage = cum_usage
                self._synced_len = len(items)

                assistant_text = parsed["assistant_text"]
                structured = extract_action_dict(assistant_text)
                if isinstance(structured, dict):
                    text, calls = parse_action_dict(structured)
                else:
                    text, calls = assistant_text.strip(), []

                resolved_model = usage_model or parsed["model"] or (self.model or "")
                return TurnResult(
                    text=text,
                    tool_calls=calls,
                    usage=Usage(
                        input_tokens=turn_in,
                        cached_tokens=turn_cached,
                        output_tokens=turn_out,
                        thinking_tokens=turn_think,
                    ),
                    thoughts=parsed["thoughts"],
                    model=resolved_model,
                    provider_session_id=self._session_id,
                    raw=result_obj if isinstance(result_obj, dict) else {"assistant_text": assistant_text},
                )
            finally:
                with contextlib.suppress(OSError):
                    usage_path.unlink(missing_ok=True)

    def mark_synced(self, item_count: int) -> None:
        self._synced_len = item_count

    def cancel(self) -> None:
        proc = self._proc
        if proc is not None:
            _kill_proc_now(proc)

    async def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            await _kill_proc_tree_async(proc)
        self._session_id = ""
        self._synced_len = 0
        self._prev_cum_usage = Usage()

    async def cleanup(self) -> None:
        """Delete ephemeral `btr-bare` Copilot session-state directories spawned by this provider."""
        await self.close()
        if not self.cleanup_sessions or not self.spawned_session_ids:
            return
        chome = _active_copilot_home(self.copilot_home)
        ss_root = chome / "session-state"
        ids = list(dict.fromkeys(self.spawned_session_ids))
        self.spawned_session_ids.clear()
        for sid in ids:
            sdir = ss_root / sid
            if sdir.is_dir():
                shutil.rmtree(sdir, ignore_errors=True)
            lock_file = ss_root / ".session-operation-locks" / f"{sid}.lock"
            if lock_file.is_file():
                with contextlib.suppress(OSError):
                    lock_file.unlink(missing_ok=True)
