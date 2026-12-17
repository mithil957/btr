"""Provider interface, shared prompt rendering, and structured action payload helpers."""
from __future__ import annotations

import json
import re
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class ProviderError(RuntimeError):
    """Raised when a provider backend fails to return a valid turn response."""


@dataclass
class ToolCall:
    id: str
    name: str
    command: str
    description: str
    timeout_s: int | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "command": self.command,
            "description": self.description,
        }
        if self.timeout_s is not None:
            d["timeout_s"] = self.timeout_s
        return d


@dataclass
class Usage:
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0


@dataclass
class TurnResult:
    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    thoughts: str = ""
    model: str = ""
    provider_session_id: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


def render_prompt(*, shell_name: str = "bash -lc", response_mode: str = "agy_finish_tool") -> str:
    """Render the minimal btr system prompt for the active shell and provider protocol."""
    prompt_file = Path(__file__).resolve().parents[1] / "prompt.md"
    template = prompt_file.read_text(encoding="utf-8").strip()

    is_pwsh = "pwsh" in shell_name.lower() or "powershell" in shell_name.lower()
    if is_pwsh:
        shell_instructions = (
            f"Commands run via PowerShell (`{shell_name}`) in the session workdir and return combined "
            "stdout+stderr plus exit code and duration. Write valid PowerShell syntax. "
            "For detached jobs, use `Start-Process` redirecting output to a log file and read the log later."
        )
    else:
        shell_instructions = (
            f"Commands run via `{shell_name}` in the session workdir and return combined stdout+stderr "
            "plus exit code and duration. For detached jobs, start them with `nohup CMD > LOG 2>&1 &` "
            "and read `LOG` later."
        )

    if response_mode == "raw_json":
        response_instructions = (
            "Respond on every turn with ONLY a single raw JSON object (no markdown fences, no prose outside the JSON) "
            "matching `{\"message\": \"...\", \"tool_calls\": [{\"command\": \"...\", \"description\": \"...\", \"timeout_s\": 120}]}` "
            "(`timeout_s` is optional). Never invoke any built-in CLI tools; always emit shell commands inside `tool_calls`."
        )
    else:
        response_instructions = (
            "Respond on every turn via the `finish` tool using the JSON schema:\n"
            "- Never call any other declared tool besides `finish`."
        )

    return (
        template.replace("{{RESPONSE_INSTRUCTIONS}}", response_instructions)
        .replace("{{SHELL_INSTRUCTIONS}}", shell_instructions)
    )


_CODE_FENCE_RE = re.compile(r"^\s*```(?:json|JSON)?\s*\n(.*?)\n\s*```\s*$", re.S)


def extract_action_dict(text: str) -> dict[str, Any] | None:
    """Extract a JSON action object (`message` / `tool_calls`) from raw or fenced model output."""
    s = (text or "").strip()
    if not s:
        return None

    # 1. Direct JSON parse.
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass

    # 2. Markdown ```json ... ``` fence.
    fm = _CODE_FENCE_RE.match(s)
    if fm:
        try:
            obj = json.loads(fm.group(1).strip())
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass

    # 3. Scan for embedded JSON objects using JSONDecoder.raw_decode (prefer one with action keys).
    dec = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    idx = 0
    while True:
        pos = s.find("{", idx)
        if pos < 0:
            break
        try:
            obj, end = dec.raw_decode(s, pos)
        except ValueError:
            idx = pos + 1
            continue
        if isinstance(obj, dict):
            candidates.append(obj)
        idx = max(pos + 1, end)

    for cand in reversed(candidates):
        if "tool_calls" in cand or "message" in cand:
            return cand
    return None


def parse_action_dict(structured: dict[str, Any]) -> tuple[str, list[ToolCall]]:
    """Parse a validated action dictionary into `(message, tool_calls)`."""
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


class Provider(ABC):
    name: str = "base"

    @abstractmethod
    def step(
        self,
        items: list[dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        """Execute one model turn and return parsed text, tool calls, and usage."""

    def cancel(self) -> None:
        """Best-effort abort of an in-flight model call."""

    def close(self) -> None:
        """Release persistent subprocesses or connections."""

    def cleanup(self) -> None:
        """Optional cleanup of ephemeral backend state when a session finishes."""
