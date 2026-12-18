"""Provider interface, shared prompt rendering, and structured action payload helpers."""
from __future__ import annotations

import importlib.resources
import json
import re
import uuid
from collections.abc import Sequence
from typing import Any

from ..types import ToolCall, TranscriptItem, TurnResult, Usage

__all__ = [
    "Provider",
    "ProviderError",
    "ProviderRequestError",
    "ProviderTransientError",
    "ToolCall",
    "TurnResult",
    "Usage",
    "classify_provider_error",
    "extract_action_dict",
    "parse_action_dict",
    "render_prompt",
]


class ProviderError(RuntimeError):
    """Base error raised when a provider backend fails to return a valid turn response."""


class ProviderTransientError(ProviderError):
    """Transient backend error (timeout, 429, 5xx, network/stream EOF); retry without discarding edits."""


class ProviderRequestError(ProviderError):
    """Request/payload/context-limit error (400, rejected transcript); eligible for edit rollback."""


_TRANSIENT_HINTS: tuple[str, ...] = (
    "429",
    "rate limit",
    "rate_limit",
    "too many requests",
    "500",
    "502",
    "503",
    "504",
    "529",
    "overloaded",
    "service unavailable",
    "temporarily unavailable",
    "internal server error",
    "bad gateway",
    "gateway timeout",
    "timed out",
    "timeout",
    "connection reset",
    "connection refused",
    "broken pipe",
    "econnreset",
    "etimedout",
    "socket hang up",
    "network error",
    "unexpected eof",
    "stream ended without",
)

_REQUEST_HINTS: tuple[str, ...] = (
    "400",
    "413",
    "422",
    "bad request",
    "invalid request",
    "invalid_request",
    "invalid argument",
    "invalid_argument",
    "context length",
    "context_length",
    "maximum context",
    "token limit",
    "too many tokens",
    "prompt is too long",
    "payload too large",
    "exceeds maximum",
    "malformed",
)


def classify_provider_error(
    detail: str,
    *,
    timed_out: bool = False,
    stream_eof: bool = False,
) -> ProviderError:
    """Classify a backend failure message into `ProviderTransientError` or `ProviderRequestError`."""
    if timed_out or stream_eof:
        return ProviderTransientError(detail)
    low = detail.lower()
    if any(h in low for h in _REQUEST_HINTS):
        return ProviderRequestError(detail)
    if any(h in low for h in _TRANSIENT_HINTS):
        return ProviderTransientError(detail)
    return ProviderRequestError(detail)


def render_prompt(*, shell_name: str = "bash -c", response_mode: str = "agy_finish_tool") -> str:
    """Render the minimal btr system prompt for the active shell and provider protocol."""
    template = importlib.resources.files("btr").joinpath("prompt.md").read_text(encoding="utf-8").strip()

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


_CODE_FENCE_RE = re.compile(r"^\s*```(?:json|JSON)?\s*\n(.*?)\n\s*```\s*$", re.DOTALL)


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


class Provider:
    """Base implementation with default lifecycle no-ops satisfying `btr.protocols.Provider`."""

    name: str = "base"
    model: str | None = None

    def set_model(self, model: str | None) -> None:
        """Update the active model slug and close any warm backend session."""
        self.model = model
        self.close()

    def mark_synced(self, item_count: int) -> None:
        """Record the transcript item count already synced with the backend."""

    def step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        """Execute one model turn and return parsed text, tool calls, and usage."""
        raise NotImplementedError

    def cancel(self) -> None:
        """Best-effort abort of an in-flight model call."""

    def close(self) -> None:
        """Release persistent subprocesses or connections."""

    def cleanup(self) -> None:
        """Optional cleanup of ephemeral backend state when a session finishes."""
