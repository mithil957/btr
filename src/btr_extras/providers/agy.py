"""Async bare Antigravity (`agy`) provider with persistent `stream-json`, atomic runtime isolation, and byte-offset transcript tailing."""
from __future__ import annotations

import asyncio
import collections
import contextlib
import json
import os
import shutil
import signal
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from btr.config import btr_home, write_bytes_atomic
from btr.providers.base import (
    Provider,
    ProviderError,
    ProviderTransientError,
    ToolCall,
    TurnResult,
    Usage,
    classify_provider_error,
    extract_action_dict,
    parse_action_dict,
    render_prompt,
    runtime_subdir_key,
)
from btr.shell import kill_process_tree_async
from btr.transcript import serialize_items
from btr.types import TranscriptItem

BARE_AGENT_NAME = "btr-bare"
_STREAM_READER_LIMIT = 10 * 1024 * 1024  # 10 MiB line buffer for large JSON events


def build_action_json_schema(shell_name: str = "bash -c") -> dict[str, Any]:
    """Build the `--json-schema` definition dynamically tailored to the active shell."""
    return {
        "type": "object",
        "properties": {
            "message": {
                "type": "string",
                "description": (
                    "Optional brief progress note when calling tools, or the complete final reply "
                    "when tool_calls is empty."
                ),
            },
            "tool_calls": {
                "type": "array",
                "description": "Shell commands to execute in order. Pass [] when the task is complete.",
                "items": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": f"Shell command to execute via {shell_name} in the session workdir.",
                        },
                        "description": {
                            "type": "string",
                            "description": "Concise active-voice summary of what this command does.",
                        },
                        "timeout_s": {
                            "type": "integer",
                            "description": "Optional timeout in seconds (1-86400).",
                        },
                    },
                    "required": ["command", "description"],
                },
            },
        },
        "required": ["message", "tool_calls"],
    }


ACTION_JSON_SCHEMA: dict[str, Any] = build_action_json_schema("bash -c")


def load_prompt_template(shell_name: str = "bash -c") -> str:
    return render_prompt(shell_name=shell_name, response_mode="agy_finish_tool")


def _write_if_changed_atomic(path: Path, desired: bytes) -> None:
    try:
        if path.is_file() and path.read_bytes() == desired:
            return
    except OSError:
        pass
    write_bytes_atomic(path, desired)


def ensure_agy_runtime(
    home: Path | None = None,
    prompt_text: str | None = None,
    *,
    shell_name: str = "bash -c",
) -> tuple[Path, Path, Path]:
    """Atomically materialize an isolated `~/.btr/agy-runtime/<shell>-<hash>/` runtime dir."""
    root = btr_home(home)
    body = (prompt_text if prompt_text is not None else load_prompt_template(shell_name=shell_name)).strip()
    runtime_dir = root / "agy-runtime" / runtime_subdir_key(shell_name, body)
    agent_dir = runtime_dir / ".agents" / "agents"
    agent_dir.mkdir(parents=True, exist_ok=True)

    agent_md = (
        "---\n"
        f"name: {BARE_AGENT_NAME}\n"
        "description: Bare single-turn model kernel for the btr harness.\n"
        "excludeDefaultComponents: true\n"
        "mainAgent: true\n"
        "subagent: false\n"
        "tools:\n"
        "  - finish\n"
        "---\n\n"
        f"{body}\n"
    ).encode()
    agent_path = agent_dir / f"{BARE_AGENT_NAME}.md"
    _write_if_changed_atomic(agent_path, agent_md)

    schema = build_action_json_schema(shell_name)
    schema_path = runtime_dir / "action_schema.json"
    schema_bytes = (json.dumps(schema, indent=2) + "\n").encode("utf-8")
    _write_if_changed_atomic(schema_path, schema_bytes)

    return runtime_dir, agent_path, schema_path


def _clean_agy_env() -> dict[str, str]:
    """Scrub parent ANTIGRAVITY_* env vars so child `agy` never inherits a parent session."""
    return {k: v for k, v in os.environ.items() if not k.upper().startswith("ANTIGRAVITY_")}


def _default_agy_brain_root() -> Path:
    env_dir = os.environ.get("ANTIGRAVITY_CLI_HOME")
    if env_dir:
        return Path(env_dir).expanduser().resolve() / "brain"
    return Path.home() / ".gemini" / "antigravity-cli" / "brain"


class _AgyTranscriptTailer:
    """Incrementally tails AGY's `transcript.jsonl` by byte offset (O(new bytes) per turn)."""

    def __init__(self, conv_id: str, *, brain_root: Path | None = None) -> None:
        self.conv_id = conv_id
        self.brain_root = brain_root if brain_root is not None else _default_agy_brain_root()
        self.byte_offset: int = 0
        self.seen_steps: set[int] = set()
        self.resolved_model: str = ""

    @property
    def transcript_path(self) -> Path:
        return self.brain_root / self.conv_id / ".system_generated" / "logs" / "transcript.jsonl"

    def read_new(self) -> tuple[str, str]:
        if not self.conv_id:
            return "", self.resolved_model
        path = self.transcript_path
        if not path.is_file():
            return "", self.resolved_model
        thoughts: list[str] = []
        try:
            st_size = path.stat().st_size
            if st_size < self.byte_offset:
                self.byte_offset = 0
                self.seen_steps.clear()
            with path.open("rb") as f:
                if self.byte_offset > 0:
                    f.seek(self.byte_offset)
                while True:
                    raw_line = f.readline()
                    if not raw_line:
                        break
                    ended_nl = raw_line.endswith(b"\n")
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        if ended_nl:
                            self.byte_offset = f.tell()
                        continue
                    try:
                        step = json.loads(line)
                    except ValueError:
                        if ended_nl:
                            self.byte_offset = f.tell()
                            continue
                        break
                    self.byte_offset = f.tell()
                    if not isinstance(step, dict) or step.get("type") != "PLANNER_RESPONSE":
                        continue
                    if step.get("model"):
                        self.resolved_model = str(step["model"])
                    idx = int(step.get("step_index", -1))
                    if idx in self.seen_steps:
                        continue
                    self.seen_steps.add(idx)
                    t = str(step.get("thinking") or "").strip()
                    if t:
                        thoughts.append(t)
        except OSError:
            return "", self.resolved_model
        return "\n\n".join(thoughts), self.resolved_model


def _parse_action_payload(result_obj: dict[str, Any]) -> tuple[str, list[ToolCall]]:
    """Parse structured_output (or JSON fallback from response) into (message, tool_calls)."""
    structured = result_obj.get("structured_output")
    if not isinstance(structured, dict):
        raw_resp = str(result_obj.get("response") or "").strip()
        structured = extract_action_dict(raw_resp)
        if not isinstance(structured, dict):
            return raw_resp, []
    return parse_action_dict(structured)


parse_action_payload = _parse_action_payload


def extract_usage_from_steps(steps: Sequence[dict[str, Any]]) -> tuple[Usage, str, str]:
    """Aggregate usage (uncached + cache_read), thoughts, and resolved model from AGY transcript steps."""
    in_tok = 0
    cached_tok = 0
    out_tok = 0
    think_tok = 0
    last_step_ctx = 0
    thoughts: list[str] = []
    model = ""
    for step in steps:
        if step.get("type") != "PLANNER_RESPONSE":
            continue
        if step.get("model"):
            model = str(step["model"])
        t = str(step.get("thinking") or "").strip()
        if t:
            thoughts.append(t)
        raw_u = step.get("usage")
        if isinstance(raw_u, dict):
            uncached = int(raw_u.get("input_tokens") or 0)
            cached = int(raw_u.get("cache_read_tokens") or raw_u.get("cache_read_input_tokens") or 0)
            step_ctx = uncached + cached
            in_tok += step_ctx
            cached_tok += cached
            out_tok += int(raw_u.get("output_tokens") or 0)
            think_tok += int(raw_u.get("thinking_tokens") or 0)
            if step_ctx > 0:
                last_step_ctx = step_ctx
    return (
        Usage(
            input_tokens=in_tok,
            cached_tokens=cached_tok,
            output_tokens=out_tok,
            thinking_tokens=think_tok,
            context_tokens=last_step_ctx,
        ),
        "\n\n".join(thoughts),
        model,
    )


class AgyProvider(Provider):
    """Persistent async `agy --agent btr-bare --input-format stream-json --output-format stream-json --json-schema`."""

    name = "agy"

    def __init__(
        self,
        *,
        home: Path | None = None,
        model: str | None = None,
        cleanup_sessions: bool = True,
        agy_bin: str | None = None,
        prompt_text: str | None = None,
        shell_name: str = "bash -c",
        timeout_s: int = 600,
        agy_brain_root: Path | None = None,
    ) -> None:
        self.home = btr_home(home)
        self.model = model
        self.cleanup_sessions = cleanup_sessions
        self.agy_bin = agy_bin or shutil.which("agy") or "agy"
        self.prompt_text = prompt_text
        self.shell_name = shell_name
        self.timeout_s = max(1, int(timeout_s))
        self._agy_brain_root = agy_brain_root

        self.runtime_dir, self.agent_path, self.schema_path = ensure_agy_runtime(
            self.home, self.prompt_text, shell_name=self.shell_name
        )

        self._lock = asyncio.Lock()
        self._proc: asyncio.subprocess.Process | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._stderr_lines: collections.deque[str] = collections.deque(maxlen=200)
        self._conv_id: str = ""
        self._tailer: _AgyTranscriptTailer | None = None
        self._synced_len: int = 0
        self._prev_cum_usage: Usage = Usage()
        self.spawned_conversation_ids: list[str] = []

    def _get_tailer(self, conv_id: str) -> _AgyTranscriptTailer:
        if self._tailer is None or self._tailer.conv_id != conv_id:
            self._tailer = _AgyTranscriptTailer(conv_id, brain_root=self._agy_brain_root)
        return self._tailer

    async def _drain_stderr(self, proc: asyncio.subprocess.Process) -> None:
        assert proc.stderr is not None
        try:
            while True:
                raw = await proc.stderr.readline()
                if not raw:
                    break
                self._stderr_lines.append(raw.decode("utf-8", errors="replace").rstrip("\r\n"))
        except (asyncio.CancelledError, OSError, ValueError):
            pass

    async def _close_proc_unlocked(self) -> None:
        proc, self._proc = self._proc, None
        task, self._stderr_task = self._stderr_task, None

        if proc is not None:
            if proc.stdin is not None:
                with contextlib.suppress(OSError):
                    proc.stdin.close()
            if proc.returncode is None:
                if sys.platform != "win32" and getattr(proc, "pid", None):
                    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                        os.killpg(proc.pid, signal.SIGTERM)
                with contextlib.suppress(ProcessLookupError, OSError):
                    proc.terminate()
                try:
                    async with asyncio.timeout(2.0):
                        await proc.wait()
                except TimeoutError:
                    await kill_process_tree_async(proc)

        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def _start_proc(self) -> asyncio.subprocess.Process:
        await self._close_proc_unlocked()
        self.runtime_dir, self.agent_path, self.schema_path = ensure_agy_runtime(
            self.home, self.prompt_text, shell_name=self.shell_name
        )
        settings_json = json.dumps({"trustedWorkspaces": [str(self.runtime_dir)]})
        cmd = [
            self.agy_bin,
            "--agent",
            BARE_AGENT_NAME,
            "--disable-slash-commands",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--json-schema",
            str(self.schema_path),
            "--settings",
            settings_json,
        ]
        if self.model:
            cmd.extend(["--model", self.model])

        self._stderr_lines.clear()
        self._conv_id = ""
        self._tailer = None
        self._synced_len = 0
        self._prev_cum_usage = Usage()

        try:
            subproc_kwargs: dict[str, Any] = {
                "cwd": str(self.runtime_dir),
                "stdin": asyncio.subprocess.PIPE,
                "stdout": asyncio.subprocess.PIPE,
                "stderr": asyncio.subprocess.PIPE,
                "limit": _STREAM_READER_LIMIT,
                "env": _clean_agy_env(),
            }
            if sys.platform != "win32":
                subproc_kwargs["start_new_session"] = True
            proc = await asyncio.create_subprocess_exec(*cmd, **subproc_kwargs)
        except OSError as exc:
            raise ProviderError(f"Failed to launch `{self.agy_bin}`: {exc}") from exc

        self._proc = proc
        self._stderr_task = asyncio.create_task(self._drain_stderr(proc), name="btr-agy-stderr")
        return proc

    async def _ensure_proc(self, *, reset: bool) -> tuple[asyncio.subprocess.Process, bool]:
        if reset or self._proc is None or self._proc.returncode is not None:
            return await self._start_proc(), True
        return self._proc, False

    async def step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        async with self._lock:
            proc, fresh = await self._ensure_proc(reset=reset)
            assert proc.stdin is not None and proc.stdout is not None

            if fresh or self._synced_len > len(items):
                payload_text = session_header.rstrip() + "\n\n" + serialize_items(items)
            else:
                delta = items[self._synced_len :]
                payload_text = serialize_items(delta) if delta else "[btr] Continue."

            msg = {"event": "user", "message": {"content": payload_text}}
            encoded = (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8")

            step_usage_count = 0
            step_uncached = 0
            step_cached = 0
            step_out = 0
            step_think = 0
            last_step_context = 0
            result_obj: dict[str, Any] | None = None

            try:
                async with asyncio.timeout(self.timeout_s):
                    try:
                        proc.stdin.write(encoded)
                        await proc.stdin.drain()
                    except OSError as exc:
                        await self._close_proc_unlocked()
                        raise ProviderTransientError(f"Failed writing prompt to `agy`: {exc}") from exc

                    while True:
                        try:
                            raw_line = await proc.stdout.readline()
                        except ValueError as exc:
                            await self._close_proc_unlocked()
                            raise ProviderError(
                                f"`agy` stdout line exceeded {_STREAM_READER_LIMIT} bytes: {exc}"
                            ) from exc
                        if not raw_line:
                            break
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        try:
                            ev = json.loads(line)
                        except ValueError:
                            continue
                        if not isinstance(ev, dict):
                            continue

                        kind = ev.get("event")
                        if kind == "init":
                            cid = str(ev.get("conversation_id") or "")
                            if cid:
                                self._conv_id = cid
                                if cid not in self.spawned_conversation_ids:
                                    self.spawned_conversation_ids.append(cid)
                        elif kind == "step_update":
                            su = ev.get("step_update") or {}
                            if isinstance(su, dict):
                                if su.get("conversation_id") and not self._conv_id:
                                    self._conv_id = str(su["conversation_id"])
                                    if self._conv_id not in self.spawned_conversation_ids:
                                        self.spawned_conversation_ids.append(self._conv_id)
                                raw_u = su.get("usage")
                                if isinstance(raw_u, dict) and su.get("step_type") == "agent_response":
                                    u_unc = int(raw_u.get("input_tokens") or 0)
                                    u_cac = int(raw_u.get("cache_read_tokens") or 0)
                                    step_usage_count += 1
                                    step_uncached += u_unc
                                    step_cached += u_cac
                                    step_out += int(raw_u.get("output_tokens") or 0)
                                    step_think += int(raw_u.get("thinking_tokens") or 0)
                                    if u_unc + u_cac > 0:
                                        last_step_context = u_unc + u_cac
                        elif kind == "result":
                            raw_res = ev.get("result")
                            result_obj = raw_res if isinstance(raw_res, dict) else {}
                            cid = str(result_obj.get("conversation_id") or self._conv_id)
                            if cid:
                                self._conv_id = cid
                                if cid not in self.spawned_conversation_ids:
                                    self.spawned_conversation_ids.append(cid)
                            break
            except TimeoutError:
                await self._close_proc_unlocked()
                raise ProviderTransientError(f"`agy` timed out after {self.timeout_s}s") from None
            except asyncio.CancelledError:
                await self._close_proc_unlocked()
                raise

            if result_obj is None:
                rc = proc.returncode
                stderr_tail = "\n".join(list(self._stderr_lines)[-20:])
                await self._close_proc_unlocked()
                raise classify_provider_error(
                    f"`agy` stream ended without a result event (exit={rc})."
                    + (f"\nstderr:\n{stderr_tail}" if stderr_tail else ""),
                    stream_eof=True,
                )

            status = str(result_obj.get("status") or "")
            if status != "SUCCESS":
                err_msg = str(result_obj.get("error") or f"agy returned status={status}")
                await self._close_proc_unlocked()
                raise classify_provider_error(err_msg)

            # Compute exact single-turn usage.
            # Note: agy reports `input_tokens` as UNCACHED input only, so total prompt context is
            # `input_tokens + cache_read_tokens`. `step_update.usage` is per-turn; `result.usage` is cumulative.
            cum_raw = result_obj.get("usage") or {}
            cum_uncached = int(cum_raw.get("input_tokens") or 0)
            cum_cached = int(cum_raw.get("cache_read_tokens") or 0)
            cum_out = int(cum_raw.get("output_tokens") or 0)
            cum_think = int(cum_raw.get("thinking_tokens") or 0)
            cum = Usage(
                input_tokens=cum_uncached + cum_cached,
                cached_tokens=cum_cached,
                output_tokens=cum_out,
                thinking_tokens=cum_think,
            )
            if step_usage_count > 0:
                turn_usage = Usage(
                    input_tokens=step_uncached + step_cached,
                    cached_tokens=step_cached,
                    output_tokens=step_out,
                    thinking_tokens=step_think,
                    context_tokens=last_step_context,
                )
            else:
                delta_in = max(0, cum.input_tokens - self._prev_cum_usage.input_tokens)
                turn_usage = Usage(
                    input_tokens=delta_in,
                    cached_tokens=max(0, cum.cached_tokens - self._prev_cum_usage.cached_tokens),
                    output_tokens=max(0, cum.output_tokens - self._prev_cum_usage.output_tokens),
                    thinking_tokens=max(0, cum.thinking_tokens - self._prev_cum_usage.thinking_tokens),
                    context_tokens=delta_in,
                )
            self._prev_cum_usage = cum
            self._synced_len = len(items)

            text, calls = _parse_action_payload(result_obj)
            thoughts, resolved_model = "", ""
            if self._conv_id:
                tailer = self._get_tailer(self._conv_id)
                thoughts, resolved_model = tailer.read_new()
                # Guard against a brief stdout-vs-transcript.jsonl flush race when thinking tokens were reported.
                if turn_usage.thinking_tokens > 0 and not thoughts:
                    await asyncio.sleep(0.05)
                    thoughts, resolved_model = tailer.read_new()

            return TurnResult(
                text=text,
                tool_calls=calls,
                usage=turn_usage,
                thoughts=thoughts,
                model=resolved_model or (self.model or ""),
                provider_session_id=self._conv_id,
                raw=result_obj,
            )

    def mark_synced(self, item_count: int) -> None:
        """Advance synced_len after the caller appends the assistant reply to items."""
        self._synced_len = item_count

    def cancel(self) -> None:
        proc = self._proc
        if proc is not None and proc.returncode is None:
            if sys.platform != "win32" and getattr(proc, "pid", None):
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(proc.pid, signal.SIGTERM)
            with contextlib.suppress(ProcessLookupError, OSError):
                proc.terminate()

    async def close(self) -> None:
        async with self._lock:
            await self._close_proc_unlocked()

    async def cleanup(self) -> None:
        """Delete ephemeral `btr-bare` AGY conversations spawned by this provider."""
        await self.close()
        if not self.cleanup_sessions or not self.spawned_conversation_ids:
            return
        ids = list(dict.fromkeys(self.spawned_conversation_ids))
        self.spawned_conversation_ids.clear()
        with contextlib.suppress(OSError, TimeoutError):
            proc = await asyncio.create_subprocess_exec(
                self.agy_bin,
                "conversations",
                "clean",
                "--yes",
                *ids,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                stdin=asyncio.subprocess.DEVNULL,
                env=_clean_agy_env(),
            )
            try:
                async with asyncio.timeout(30):
                    await proc.wait()
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError, OSError):
                    proc.kill()
                with contextlib.suppress(OSError):
                    await proc.wait()
