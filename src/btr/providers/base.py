"""Provider interface, shared prompt rendering, typed errors, and hardened JSON action helpers."""
from __future__ import annotations

import hashlib
import importlib.resources
import json
import math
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
    "parse_timeout_s",
    "render_dream_prompt",
    "render_prompt",
    "runtime_subdir_key",
]


class ProviderError(RuntimeError):
    """Base error raised when a provider backend fails to return a valid turn response."""


class ProviderTransientError(ProviderError):
    """Transient backend error (timeout, 429, 5xx, network/stream EOF); retry without discarding edits."""


class ProviderRequestError(ProviderError):
    """Request/payload/context-limit error (400, rejected transcript); eligible for edit rollback."""


_TRANSIENT_STATUS_RE = re.compile(
    r"(?:^|\bhttp(?:/\d(?:\.\d)?)?\s+|\bstatus(?:[_\s]*code)?[\s:=]+|\berror[\s:=]+)"
    r"(?:429|500|502|503|504|529)\b"
    r"|\b(?:429|500|502|503|504|529)\s+"
    r"(?:too many requests|internal server error|bad gateway|service unavailable|gateway timeout|overloaded)\b"
)
_REQUEST_STATUS_RE = re.compile(
    r"(?:^|\bhttp(?:/\d(?:\.\d)?)?\s+|\bstatus(?:[_\s]*code)?[\s:=]+|\berror[\s:=]+)"
    r"(?:400|413|422)\b"
    r"|\b(?:400|413|422)\s+"
    r"(?:bad request|payload too large|request entity too large|unprocessable|invalid)\b"
)

_TRANSIENT_HINTS: tuple[str, ...] = (
    "rate limit",
    "rate_limit",
    "too many requests",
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
    has_transient_status = _TRANSIENT_STATUS_RE.search(low) is not None
    has_request_status = _REQUEST_STATUS_RE.search(low) is not None
    if has_request_status and not has_transient_status:
        return ProviderRequestError(detail)
    if has_transient_status or any(h in low for h in _TRANSIENT_HINTS):
        return ProviderTransientError(detail)
    if any(h in low for h in _REQUEST_HINTS):
        return ProviderRequestError(detail)
    return ProviderRequestError(detail)


def runtime_subdir_key(shell_name: str, prompt_body: str) -> str:
    """Derive a collision-free directory name from `(shell_name, prompt_body)` for concurrent isolation."""
    slug = re.sub(r"[^a-z0-9]+", "-", shell_name.strip().lower()).strip("-") or "shell"
    digest = hashlib.sha256(f"{shell_name}\0{prompt_body}".encode()).hexdigest()[:12]
    return f"{slug}-{digest}"


def _render_template(
    template_name: str,
    *,
    shell_name: str = "bash -c",
    response_mode: str = "agy_finish_tool",
    supports_vision: bool = False,
) -> str:
    """Render a packaged system prompt template for the active shell, provider protocol, and vision capability."""
    template = importlib.resources.files("btr").joinpath(template_name).read_text(encoding="utf-8").strip()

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

    json_action_bullets = (
        "- To run one or more shell commands in the target working directory, return `tool_calls` "
        "(each with `command`, concise active-voice `description`, and optional `timeout_s`) and an "
        "optional short progress `message`.\n"
        "- When the task is complete, return an empty `tool_calls` array `[]` and put your complete "
        "final answer in `message`."
    )

    if response_mode == "raw_json":
        response_instructions = (
            "Respond on every turn with ONLY a single raw JSON object (no markdown fences, no prose outside the JSON) "
            'matching `{"message": "...", "tool_calls": [{"command": "...", "description": "...", "timeout_s": 120}]}` '
            "(`timeout_s` is optional). Never invoke any built-in CLI tools; always emit shell commands inside `tool_calls`.\n"
            f"{json_action_bullets}"
        )
    elif response_mode == "native_tool":
        response_instructions = (
            "Use the declared `shell` tool whenever you need to run shell commands, inspect files, or edit code "
            "(each call takes `command`, a concise active-voice `description`, and optional `timeout_s`).\n"
            "- When the task is complete, respond directly in plain text with no tool calls."
        )
    else:
        response_instructions = (
            "Respond on every turn via the `finish` tool using the JSON schema:\n"
            "- Never call any other declared tool besides `finish`.\n"
            f"{json_action_bullets}"
        )

    vision_instructions = (
        "\n- To visually inspect local images or PDFs (PNG, JPEG, GIF, WebP, PDF), run `view <path>` "
        "in the shell; it attaches the file directly to your next turn."
        if supports_vision
        else ""
    )

    return (
        template.replace("{{RESPONSE_INSTRUCTIONS}}", response_instructions)
        .replace("{{SHELL_INSTRUCTIONS}}", shell_instructions)
        .replace("{{VISION_INSTRUCTIONS}}", vision_instructions)
    )


def render_prompt(
    *,
    shell_name: str = "bash -c",
    response_mode: str = "agy_finish_tool",
    supports_vision: bool = False,
) -> str:
    """Render the minimal btr system prompt for the active shell, provider protocol, and vision capability."""
    return _render_template(
        "prompt.md",
        shell_name=shell_name,
        response_mode=response_mode,
        supports_vision=supports_vision,
    )


def render_dream_prompt(
    *,
    shell_name: str = "bash -c",
    response_mode: str = "native_tool",
    supports_vision: bool = False,
) -> str:
    """Render the minimal offline consolidation prompt (`dream_prompt.md`) for `btr dream`."""
    return _render_template(
        "dream_prompt.md",
        shell_name=shell_name,
        response_mode=response_mode,
        supports_vision=supports_vision,
    )


_CODE_FENCE_RE = re.compile(r"^\s*```(?:json|JSON)?\s*\n(.*?)\n\s*```\s*$", re.DOTALL)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token!r}")


def _loads_strict_json(raw: str) -> Any:
    return json.loads(raw, parse_constant=_reject_json_constant)


def _is_action_dict(obj: Any, *, require_both: bool = False) -> bool:
    """Return True only when *obj* matches btr's action schema (never plain non-action JSON)."""
    if not isinstance(obj, dict):
        return False
    if "tool_calls" not in obj or not isinstance(obj["tool_calls"], list):
        return False
    if require_both and "message" not in obj:
        return False
    return not ("message" in obj and obj["message"] is not None and not isinstance(obj["message"], str))


def _is_inline_code_wrapped(text: str, start: int, end: int) -> bool:
    """Return True if the slice `text[start:end]` is immediately wrapped in inline backticks."""
    before = start > 0 and text[start - 1] == "`"
    after = end < len(text) and text[end] == "`"
    return before and after


def extract_action_dict(text: str) -> dict[str, Any] | None:
    """Extract a validated JSON action object (`message` / `tool_calls`) from raw or whole-string fenced output.

    Never swallows plain non-action JSON (`{"host": ...}`), never hijacks inline prose examples
    or prose responses ending in fenced JSON code blocks as executable `tool_calls`, and rejects `NaN`/`Infinity`.
    """
    s = (text or "").strip()
    if not s:
        return None

    # 1. Direct whole-string JSON parse.
    if s.startswith("{"):
        try:
            obj = _loads_strict_json(s)
        except ValueError:
            obj = None
        if _is_action_dict(obj):
            return obj

    # 2. Whole-string Markdown ```json ... ``` fence (no prose outside the fence).
    fm = _CODE_FENCE_RE.match(s)
    if fm:
        try:
            obj = _loads_strict_json(fm.group(1).strip())
        except ValueError:
            obj = None
        if _is_action_dict(obj):
            return obj

    # 3. Unfenced trailing JSON action with empty tool_calls after a short single-line preamble.
    #    Refuses fenced code blocks preceded by prose AND refuses executing tool_calls embedded after prose.
    if "```" in s or "~~~" in s:
        return None
    dec = json.JSONDecoder(parse_constant=_reject_json_constant)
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
        preamble = s[:pos].strip()
        if (
            _is_action_dict(obj, require_both=True)
            and obj["tool_calls"] == []
            and not _is_inline_code_wrapped(s, pos, end)
            and not s[end:].strip()
            and "\n" not in preamble
        ):
            candidates.append(obj)
        idx = max(pos + 1, end)

    if candidates:
        return candidates[-1]
    return None


def parse_timeout_s(raw_t: Any) -> int | None:
    """Parse an optional finite integer timeout, explicitly rejecting booleans and NaN/Infinity."""
    if raw_t is None or isinstance(raw_t, bool):
        return None
    if isinstance(raw_t, int):
        return raw_t
    if isinstance(raw_t, float):
        return int(raw_t) if math.isfinite(raw_t) else None
    if isinstance(raw_t, str):
        try:
            parsed = float(raw_t.strip())
        except ValueError:
            return None
        return int(parsed) if math.isfinite(parsed) else None
    return None


def parse_action_dict(structured: dict[str, Any]) -> tuple[str, list[ToolCall]]:
    """Parse a validated action dictionary into `(message, tool_calls)`."""
    raw_msg = structured.get("message")
    message = raw_msg if isinstance(raw_msg, str) else ("" if raw_msg is None else str(raw_msg))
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
            timeout_s = parse_timeout_s(tc.get("timeout_s"))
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
    """Base async provider with default lifecycle no-ops satisfying `btr.protocols.Provider`."""

    name: str = "base"
    model: str | None = None
    supports_vision: bool = False

    def set_model(self, model: str | None) -> None:
        """Update the active model slug (caller resets backend session on next step)."""
        self.model = model

    def mark_synced(self, item_count: int) -> None:
        """Record the transcript item count already synced with the backend."""

    async def step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        """Execute one model turn asynchronously and return parsed text, tool calls, and usage."""
        raise NotImplementedError

    def cancel(self) -> None:
        """Best-effort immediate abort of an in-flight model call."""

    async def close(self) -> None:
        """Release persistent subprocesses or connections."""

    async def cleanup(self) -> None:
        """Optional cleanup of ephemeral backend state when a session finishes."""
