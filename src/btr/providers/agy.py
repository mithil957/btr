"""Bare Antigravity (`agy`) provider using hybrid persistent `stream-json` + `--json-schema`."""
from __future__ import annotations

import collections
import json
import os
import shutil
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Any

from ..config import btr_home, write_json_atomic
from ..transcript import serialize_items
from .base import Provider, ProviderError, ToolCall, TurnResult, Usage

BARE_AGENT_NAME = "btr-bare"

ACTION_JSON_SCHEMA: dict[str, Any] = {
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
                        "description": "Shell command to execute via bash -lc in the session workdir.",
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


def load_prompt_template() -> str:
    prompt_file = Path(__file__).resolve().parents[1] / "prompt.md"
    return prompt_file.read_text(encoding="utf-8").strip()


def ensure_agy_runtime(home: Path | None = None, prompt_text: str | None = None) -> tuple[Path, Path, Path]:
    """Ensure `~/.btr/agy-runtime` has an up-to-date `btr-bare.md` agent and `action_schema.json`."""
    root = btr_home(home)
    runtime_dir = root / "agy-runtime"
    agent_dir = runtime_dir / ".agents" / "agents"
    agent_dir.mkdir(parents=True, exist_ok=True)

    body = (prompt_text if prompt_text is not None else load_prompt_template()).strip()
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
    )
    agent_path = agent_dir / f"{BARE_AGENT_NAME}.md"
    if not agent_path.exists() or agent_path.read_text(encoding="utf-8") != agent_md:
        agent_path.write_text(agent_md, encoding="utf-8")

    schema_path = runtime_dir / "action_schema.json"
    schema_bytes = (json.dumps(ACTION_JSON_SCHEMA, indent=2) + "\n").encode("utf-8")
    if not schema_path.exists() or schema_path.read_bytes() != schema_bytes:
        write_json_atomic(schema_path, ACTION_JSON_SCHEMA)

    return runtime_dir, agent_path, schema_path


def _clean_agy_env() -> dict[str, str]:
    """Scrub parent ANTIGRAVITY_* env vars so child `agy` never inherits a parent session."""
    return {k: v for k, v in os.environ.items() if not k.upper().startswith("ANTIGRAVITY_")}


def _read_latest_transcript_meta(conv_id: str, seen_steps: set[int]) -> tuple[str, str]:
    """Read any newly emitted `thinking` text and resolved `model` slug from AGY's transcript.jsonl."""
    if not conv_id:
        return "", ""
    path = Path.home() / ".gemini" / "antigravity-cli" / "brain" / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
    if not path.is_file():
        return "", ""
    thoughts: list[str] = []
    resolved_model = ""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    step = json.loads(line)
                except ValueError:
                    continue
                if step.get("type") != "PLANNER_RESPONSE":
                    continue
                if step.get("model"):
                    resolved_model = str(step["model"])
                idx = int(step.get("step_index", -1))
                if idx in seen_steps:
                    continue
                seen_steps.add(idx)
                t = str(step.get("thinking") or "").strip()
                if t:
                    thoughts.append(t)
    except OSError:
        return "", ""
    return "\n\n".join(thoughts), resolved_model


def _parse_action_payload(result_obj: dict[str, Any]) -> tuple[str, list[ToolCall]]:
    """Parse structured_output (or JSON fallback from response) into (message, tool_calls)."""
    structured = result_obj.get("structured_output")
    if not isinstance(structured, dict):
        raw_resp = str(result_obj.get("response") or "").strip()
        if raw_resp.startswith("{"):
            try:
                parsed = json.loads(raw_resp)
                if isinstance(parsed, dict):
                    structured = parsed
            except ValueError:
                structured = None
        if not isinstance(structured, dict):
            return raw_resp, []

    message = str(structured.get("message") or "")
    raw_calls = structured.get("tool_calls") or []
    calls: list[ToolCall] = []
    if isinstance(raw_calls, list):
        for tc in raw_calls:
            if not isinstance(tc, dict):
                continue
            cmd = str(tc.get("command") or "").strip()
            if not cmd:
                continue
            desc = str(tc.get("description") or cmd[:80]).strip()
            raw_t = tc.get("timeout_s")
            timeout_s: int | None = None
            if raw_t is not None:
                try:
                    timeout_s = int(float(raw_t))
                except (TypeError, ValueError):
                    timeout_s = None
            calls.append(
                ToolCall(
                    id=f"c_{uuid.uuid4().hex[:8]}",
                    name="shell",
                    command=cmd,
                    description=desc,
                    timeout_s=timeout_s,
                )
            )
    return message, calls


class AgyProvider(Provider):
    """Persistent `agy --agent btr-bare --input-format stream-json --output-format stream-json --json-schema`."""

    name = "agy"

    def __init__(
        self,
        *,
        home: Path | None = None,
        model: str | None = None,
        cleanup_sessions: bool = True,
        agy_bin: str | None = None,
        prompt_text: str | None = None,
    ) -> None:
        self.home = btr_home(home)
        self.model = model
        self.cleanup_sessions = cleanup_sessions
        self.agy_bin = agy_bin or shutil.which("agy") or "agy"
        self.prompt_text = prompt_text

        self.runtime_dir, self.agent_path, self.schema_path = ensure_agy_runtime(self.home, self.prompt_text)

        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_lines: collections.deque[str] = collections.deque(maxlen=200)
        self._conv_id: str = ""
        self._synced_len: int = 0
        self._prev_cum_usage: Usage = Usage()
        self._seen_thinking_steps: set[int] = set()
        self.spawned_conversation_ids: list[str] = []

    def _start_proc(self) -> subprocess.Popen[str]:
        self.close()
        self.runtime_dir, self.agent_path, self.schema_path = ensure_agy_runtime(self.home, self.prompt_text)
        settings_json = json.dumps({"trustedWorkspaces": [str(self.runtime_dir)]})
        cmd = [
            self.agy_bin,
            "--agent", BARE_AGENT_NAME,
            "--disable-slash-commands",
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--json-schema", str(self.schema_path),
            "--settings", settings_json,
        ]
        if self.model:
            cmd.extend(["--model", self.model])

        self._stderr_lines.clear()
        self._conv_id = ""
        self._synced_len = 0
        self._prev_cum_usage = Usage()
        self._seen_thinking_steps.clear()

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.runtime_dir),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env=_clean_agy_env(),
            )
        except OSError as exc:
            raise ProviderError(f"Failed to launch `{self.agy_bin}`: {exc}") from exc

        self._proc = proc

        def _drain_stderr() -> None:
            assert proc.stderr is not None
            try:
                for line in proc.stderr:
                    self._stderr_lines.append(line.rstrip("\r\n"))
            except (OSError, ValueError):
                pass

        threading.Thread(target=_drain_stderr, name="btr-agy-stderr", daemon=True).start()
        return proc

    def _ensure_proc(self, *, reset: bool) -> tuple[subprocess.Popen[str], bool]:
        if reset or self._proc is None or self._proc.poll() is not None:
            return self._start_proc(), True
        return self._proc, False

    def step(
        self,
        items: list[dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        proc, fresh = self._ensure_proc(reset=reset)
        assert proc.stdin is not None and proc.stdout is not None

        if fresh or self._synced_len > len(items):
            payload_text = session_header.rstrip() + "\n\n" + serialize_items(items)
        else:
            delta = items[self._synced_len:]
            payload_text = serialize_items(delta) if delta else "[btr] Continue."

        msg = {"event": "user", "message": {"content": payload_text}}
        try:
            proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
            proc.stdin.flush()
        except OSError as exc:
            self.close()
            raise ProviderError(f"Failed writing prompt to `agy`: {exc}") from exc

        step_usage: dict[str, Any] | None = None
        result_obj: dict[str, Any] | None = None

        for raw_line in proc.stdout:
            line = raw_line.strip()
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
                if su.get("conversation_id") and not self._conv_id:
                    self._conv_id = str(su["conversation_id"])
                    if self._conv_id not in self.spawned_conversation_ids:
                        self.spawned_conversation_ids.append(self._conv_id)
                if isinstance(su.get("usage"), dict) and su.get("step_type") == "agent_response":
                    step_usage = su["usage"]
            elif kind == "result":
                result_obj = ev.get("result") or {}
                cid = str(result_obj.get("conversation_id") or self._conv_id)
                if cid:
                    self._conv_id = cid
                    if cid not in self.spawned_conversation_ids:
                        self.spawned_conversation_ids.append(cid)
                break

        if result_obj is None:
            rc = proc.poll()
            stderr_tail = "\n".join(list(self._stderr_lines)[-20:])
            self.close()
            raise ProviderError(
                f"`agy` stream ended without a result event (exit={rc})."
                + (f"\nstderr:\n{stderr_tail}" if stderr_tail else "")
            )

        status = str(result_obj.get("status") or "")
        if status != "SUCCESS":
            err_msg = str(result_obj.get("error") or f"agy returned status={status}")
            self.close()
            raise ProviderError(err_msg)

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
        if step_usage:
            s_uncached = int(step_usage.get("input_tokens") or 0)
            s_cached = int(step_usage.get("cache_read_tokens") or 0)
            turn_usage = Usage(
                input_tokens=s_uncached + s_cached,
                cached_tokens=s_cached,
                output_tokens=int(step_usage.get("output_tokens") or 0),
                thinking_tokens=int(step_usage.get("thinking_tokens") or 0),
            )
        else:
            turn_usage = Usage(
                input_tokens=max(0, cum.input_tokens - self._prev_cum_usage.input_tokens),
                cached_tokens=max(0, cum.cached_tokens - self._prev_cum_usage.cached_tokens),
                output_tokens=max(0, cum.output_tokens - self._prev_cum_usage.output_tokens),
                thinking_tokens=max(0, cum.thinking_tokens - self._prev_cum_usage.thinking_tokens),
            )
        self._prev_cum_usage = cum
        self._synced_len = len(items)

        text, calls = _parse_action_payload(result_obj)
        thoughts, resolved_model = _read_latest_transcript_meta(self._conv_id, self._seen_thinking_steps)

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
        self.close()

    def close(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
        except OSError:
            pass
        for pipe in (proc.stdout, proc.stderr):
            if pipe and not pipe.closed:
                try:
                    pipe.close()
                except OSError:
                    pass

    def cleanup(self) -> None:
        """Delete ephemeral `btr-bare` AGY conversations spawned by this provider."""
        self.close()
        if not self.cleanup_sessions or not self.spawned_conversation_ids:
            return
        ids = list(dict.fromkeys(self.spawned_conversation_ids))
        self.spawned_conversation_ids.clear()
        try:
            subprocess.run(
                [self.agy_bin, "conversations", "clean", "--yes", *ids],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                timeout=30,
                env=_clean_agy_env(),
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass
