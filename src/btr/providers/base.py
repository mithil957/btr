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
    "Provider", "ProviderError", "ProviderRequestError", "ProviderTransientError",
    "ToolCall", "TurnResult", "Usage", "classify_provider_error", "extract_action_dict",
    "parse_action_dict", "parse_timeout_s", "render_dream_prompt", "render_prompt", "runtime_subdir_key",
]


class ProviderError(RuntimeError):
    """Base error raised when a provider backend fails to return a valid turn response."""


class ProviderTransientError(ProviderError):
    """Transient backend error (timeout, 429, 5xx, network/stream EOF); retry without discarding edits."""


class ProviderRequestError(ProviderError):
    """Request/payload/context-limit error (400, rejected transcript); eligible for edit rollback."""


_TRANSIENT_STATUS_RE = re.compile(
    r"(?:^|\bhttp(?:/\d(?:\.\d)?)?\s+|\bstatus(?:[_\s]*code)?[\s:=]+|\berror[\s:=]+)(?:429|500|502|503|504|529)\b"
    r"|\b(?:429|500|502|503|504|529)\s+(?:too many requests|internal server error|bad gateway|service unavailable|gateway timeout|overloaded)\b"
)
_REQUEST_STATUS_RE = re.compile(
    r"(?:^|\bhttp(?:/\d(?:\.\d)?)?\s+|\bstatus(?:[_\s]*code)?[\s:=]+|\berror[\s:=]+)(?:400|413|422)\b"
    r"|\b(?:400|413|422)\s+(?:bad request|payload too large|request entity too large|unprocessable|invalid)\b"
)
_TRANSIENT_HINTS = (
    "rate limit", "rate_limit", "too many requests", "overloaded", "service unavailable", "temporarily unavailable",
    "internal server error", "bad gateway", "gateway timeout", "timed out", "timeout", "connection reset",
    "connection refused", "broken pipe", "econnreset", "etimedout", "socket hang up", "network error",
    "unexpected eof", "stream ended without",
)
_REQUEST_HINTS = (
    "bad request", "invalid request", "invalid_request", "invalid argument", "invalid_argument", "context length",
    "context_length", "maximum context", "token limit", "too many tokens", "prompt is too long",
    "payload too large", "exceeds maximum", "malformed",
)
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json|JSON)?\s*\n(.*?)\n\s*```\s*$", re.DOTALL)


def classify_provider_error(detail: str, *, timed_out: bool = False, stream_eof: bool = False) -> ProviderError:
    if timed_out or stream_eof:
        return ProviderTransientError(detail)
    low = detail.lower()
    has_tr, has_rq = _TRANSIENT_STATUS_RE.search(low) is not None, _REQUEST_STATUS_RE.search(low) is not None
    if has_rq and not has_tr:
        return ProviderRequestError(detail)
    if has_tr or any(h in low for h in _TRANSIENT_HINTS):
        return ProviderTransientError(detail)
    return ProviderRequestError(detail)


def runtime_subdir_key(shell_name: str, prompt_body: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", shell_name.strip().lower()).strip("-") or "shell"
    return f"{slug}-{hashlib.sha256(f'{shell_name}\0{prompt_body}'.encode()).hexdigest()[:12]}"


def _render_template(template_name: str, *, shell_name: str = "bash -c", response_mode: str = "agy_finish_tool", supports_vision: bool = False) -> str:
    template = importlib.resources.files("btr").joinpath(template_name).read_text(encoding="utf-8").strip()
    is_pwsh = "pwsh" in shell_name.lower() or "powershell" in shell_name.lower()
    shell_instr = (
        f"Commands run via PowerShell (`{shell_name}`) in the session workdir and return combined stdout+stderr plus exit code and duration. Write valid PowerShell syntax. For detached jobs, use `Start-Process` redirecting output to a log file and read the log later."
        if is_pwsh
        else f"Commands run via `{shell_name}` in the session workdir and return combined stdout+stderr plus exit code and duration. For detached jobs, start them with `nohup CMD > LOG 2>&1 &` and read `LOG` later."
    )
    bullets = (
        "- To run one or more shell commands in the target working directory, return `tool_calls` "
        "(each with `command`, concise active-voice `description`, and optional `timeout_s`) and an optional short progress `message`.\n"
        "- When the task is complete, return an empty `tool_calls` array `[]` and put your complete final answer in `message`."
    )
    if response_mode == "raw_json":
        resp_instr = (
            'Respond on every turn with ONLY a single raw JSON object (no markdown fences, no prose outside the JSON) '
            'matching `{"message": "...", "tool_calls": [{"command": "...", "description": "...", "timeout_s": 120}]}` '
            "(`timeout_s` is optional). Never invoke any built-in CLI tools; always emit shell commands inside `tool_calls`.\n" + bullets
        )
    elif response_mode == "native_tool":
        resp_instr = (
            "Use the declared `shell` tool whenever you need to run shell commands, inspect files, or edit code "
            "(each call takes `command`, a concise active-voice `description`, and optional `timeout_s`).\n"
            "- When the task is complete, respond directly in plain text with no tool calls."
        )
    else:
        resp_instr = "Respond on every turn via the `finish` tool using the JSON schema:\n- Never call any other declared tool besides `finish`.\n" + bullets
    vis_instr = "\n- To visually inspect local images or PDFs (PNG, JPEG, GIF, WebP, PDF), run `view <path>` in the shell; it attaches the file directly to your next turn." if supports_vision else ""
    return template.replace("{{RESPONSE_INSTRUCTIONS}}", resp_instr).replace("{{SHELL_INSTRUCTIONS}}", shell_instr).replace("{{VISION_INSTRUCTIONS}}", vis_instr)


def render_prompt(*, shell_name: str = "bash -c", response_mode: str = "agy_finish_tool", supports_vision: bool = False) -> str:
    return _render_template("prompt.md", shell_name=shell_name, response_mode=response_mode, supports_vision=supports_vision)


def render_dream_prompt(*, shell_name: str = "bash -c", response_mode: str = "native_tool", supports_vision: bool = False) -> str:
    return _render_template("dream_prompt.md", shell_name=shell_name, response_mode=response_mode, supports_vision=supports_vision)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token!r}")


def _loads_strict_json(raw: str) -> Any:
    return json.loads(raw, parse_constant=_reject_json_constant)


def _is_action_dict(obj: Any, *, require_both: bool = False) -> bool:
    return (
        isinstance(obj, dict)
        and isinstance(obj.get("tool_calls"), list)
        and (not require_both or "message" in obj)
        and not ("message" in obj and obj["message"] is not None and not isinstance(obj["message"], str))
    )


def extract_action_dict(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if not s:
        return None
    if s.startswith("{"):
        try:
            if _is_action_dict(obj := _loads_strict_json(s)):
                return obj
        except ValueError:
            pass
    if fm := _CODE_FENCE_RE.match(s):
        try:
            if _is_action_dict(obj := _loads_strict_json(fm.group(1).strip())):
                return obj
        except ValueError:
            pass
    if "```" in s or "~~~" in s:
        return None
    dec, candidates, idx = json.JSONDecoder(parse_constant=_reject_json_constant), [], 0
    while (pos := s.find("{", idx)) >= 0:
        try:
            obj, end = dec.raw_decode(s, pos)
        except ValueError:
            idx = pos + 1
            continue
        in_ticks = pos > 0 and s[pos - 1] == "`" and end < len(s) and s[end] == "`"
        if _is_action_dict(obj, require_both=True) and obj["tool_calls"] == [] and not in_ticks and not s[end:].strip() and "\n" not in s[:pos].strip():
            candidates.append(obj)
        idx = max(pos + 1, end)
    return candidates[-1] if candidates else None


def parse_timeout_s(raw_t: Any) -> int | None:
    if raw_t is None or isinstance(raw_t, bool):
        return None
    if isinstance(raw_t, int):
        return raw_t
    if isinstance(raw_t, float):
        return int(raw_t) if math.isfinite(raw_t) else None
    if isinstance(raw_t, str):
        try:
            v = float(raw_t.strip())
        except ValueError:
            return None
        return int(v) if math.isfinite(v) else None
    return None


def parse_action_dict(structured: dict[str, Any]) -> tuple[str, list[ToolCall]]:
    raw_msg = structured.get("message")
    msg = raw_msg if isinstance(raw_msg, str) else ("" if raw_msg is None else str(raw_msg))
    raw_calls = structured.get("tool_calls") or []
    calls = [
        ToolCall(id=f"c_{uuid.uuid4().hex[:8]}", name="shell", command=cmd, description=str(tc.get("description") or cmd[:80]).strip(), timeout_s=parse_timeout_s(tc.get("timeout_s")))
        for tc in (raw_calls if isinstance(raw_calls, list) else ())
        if isinstance(tc, dict) and (cmd := str(tc.get("command") or "").strip())
    ]
    return msg, calls


class Provider:
    """Base async provider with default lifecycle no-ops satisfying `btr.protocols.Provider`."""

    name: str = "base"
    model: str | None = None
    supports_vision: bool = False

    def set_model(self, model: str | None) -> None:
        self.model = model

    def mark_synced(self, item_count: int) -> None:
        pass

    async def step(self, items: Sequence[TranscriptItem | dict[str, Any]], *, session_header: str, reset: bool = False) -> TurnResult:
        raise NotImplementedError

    def cancel(self) -> None:
        pass

    async def close(self) -> None:
        pass

    async def cleanup(self) -> None:
        pass
