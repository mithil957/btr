"""Shared async HTTP provider base class, lazy `httpx`, status/SSE classification, SSE framing, and attachment encoding."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..auth import redact_secret
from ..protocols import StreamStepItem
from ..transcript import parse_transcript_item
from ..types import (
    ALLOWED_ATTACHMENT_MIME_TYPES,
    AssistantItem,
    Attachment,
    CustomItem,
    HarnessNote,
    ToolResultItem,
    TranscriptItem,
    TurnResult,
    UserItem,
)
from ..view import MAX_ATTACHMENT_BYTES
from .base import Provider, ProviderError, ProviderRequestError, ProviderTransientError, render_prompt

__all__ = [
    "HttpProviderBase",
    "build_system_prompt",
    "classify_http_status",
    "classify_sse_error",
    "extract_http_error_detail",
    "import_httpx",
    "iter_sse_json",
    "iter_transcript_items",
    "read_attachment_base64",
    "shell_tool_description",
    "shell_tool_parameters",
]

_TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504, 529})
_REQUEST_HTTP_CODES = frozenset({400, 401, 403, 404, 413, 422})
_TRANSIENT_ERROR_TOKENS = frozenset({
    "server_error", "overloaded_error", "overloaded", "rate_limit_error", "rate_limit_exceeded",
    "timeout", "unavailable", "resource_exhausted", "internal", "internal_error", "deadline_exceeded", "aborted", "api_error",
})
_REQUEST_ERROR_TOKENS = frozenset({
    "invalid_request_error", "authentication_error", "permission_error", "not_found_error",
    "invalid_argument", "permission_denied", "unauthenticated", "failed_precondition", "content_filter", "safety", "request_too_large",
})
_ITEM_TYPES = (UserItem, AssistantItem, ToolResultItem, HarnessNote, CustomItem)


def import_httpx(provider_label: str = "Direct HTTP") -> Any:
    try:
        import httpx
    except ImportError as exc:
        raise ProviderError(f"{provider_label} provider requires dependency `httpx`. Install it with: uv pip install 'btr[http]' (or pip install httpx).") from exc
    return httpx


def shell_tool_description(shell_name: str) -> str:
    return f"Execute a shell command via `{shell_name}` in the session workdir and return combined stdout+stderr, exit code, and duration."


def shell_tool_parameters(shell_name: str, *, uppercase_types: bool = False) -> dict[str, Any]:
    t = (lambda s: s.upper()) if uppercase_types else (lambda s: s)
    return {
        "type": t("object"),
        "properties": {
            "command": {"type": t("string"), "description": f"Shell command to execute via {shell_name} in the session workdir."},
            "description": {"type": t("string"), "description": "Concise active-voice summary of what this command does."},
            "timeout_s": {"type": t("integer"), "description": "Optional timeout in seconds (1-86400)."},
        },
        "required": ["command", "description"],
    }


def build_system_prompt(prompt_text: str | None, session_header: str, *, shell_name: str, supports_vision: bool) -> str:
    base = (prompt_text if prompt_text is not None else render_prompt(shell_name=shell_name, response_mode="native_tool", supports_vision=supports_vision)).strip()
    return f"{base}\n\n{hdr}" if (hdr := session_header.strip()) else base


def iter_transcript_items(items: Sequence[TranscriptItem | Mapping[str, Any]]) -> Iterator[tuple[int, TranscriptItem]]:
    for idx, raw in enumerate(items):
        yield idx, raw if isinstance(raw, _ITEM_TYPES) else parse_transcript_item(raw, idx)


def classify_http_status(status_code: int, detail: str, *, provider_label: str = "HTTP", secret: str | None = None) -> ProviderError:
    safe = redact_secret(detail.strip(), secret)
    msg = f"{provider_label} HTTP {status_code}: {safe}" if safe else f"{provider_label} HTTP {status_code}"
    if status_code in _TRANSIENT_HTTP_CODES or status_code >= 500:
        return ProviderTransientError(msg)
    if status_code in _REQUEST_HTTP_CODES or 400 <= status_code < 500:
        return ProviderRequestError(msg)
    return ProviderError(msg)


def classify_sse_error(err_obj: Any, *, provider_label: str = "HTTP", secret: str | None = None) -> ProviderError:
    code_int: int | None = None
    tokens: list[str] = []
    if isinstance(err_obj, dict):
        raw_code = err_obj.get("code")
        if isinstance(raw_code, int) and not isinstance(raw_code, bool):
            code_int = raw_code
        elif isinstance(raw_code, str) and (sc := raw_code.strip()):
            if sc.isdigit():
                code_int = int(sc)
            else:
                tokens.append(sc.lower())
        tokens += [v.strip().lower() for k in ("type", "status") if isinstance(v := err_obj.get(k), str) and v.strip()]
        raw_msg = err_obj.get("message")
        msg = (str(raw_msg).strip() if raw_msg is not None else "") or json.dumps(err_obj, ensure_ascii=False)[:500]
    else:
        msg = str(err_obj).strip()[:500]

    label_tok = "/".join(dict.fromkeys(tokens))
    detail = f"{label_tok}: {msg}" if (label_tok and msg and not msg.lower().startswith(label_tok)) else (msg or label_tok)
    safe = redact_secret(detail, secret)
    if code_int is not None and 400 <= code_int <= 599:
        return classify_http_status(code_int, safe, provider_label=provider_label, secret=secret)
    full = f"{provider_label} SSE error: {safe}" if safe else f"{provider_label} SSE error"
    if any(t in _TRANSIENT_ERROR_TOKENS for t in tokens):
        return ProviderTransientError(full)
    if any(t in _REQUEST_ERROR_TOKENS for t in tokens):
        return ProviderRequestError(full)
    if any(kw in safe.lower() for kw in ("overloaded", "rate limit", "temporarily unavailable", "try again", "server error")):
        return ProviderTransientError(full)
    return ProviderError(full)


def extract_http_error_detail(raw_body: str, *, secret: str | None = None) -> str:
    txt = redact_secret(raw_body.strip(), secret)
    if not txt:
        return ""
    try:
        parsed = json.loads(txt)
    except ValueError:
        return txt[:500]
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict):
            msg = str(err.get("message") or "").strip()
            status = str(err.get("status") or err.get("code") or err.get("type") or "").strip()
            if status and msg:
                return redact_secret(f"{status}: {msg}", secret)
            if msg:
                return redact_secret(msg, secret)
        elif isinstance(err, str) and err.strip():
            return redact_secret(err.strip(), secret)
    return txt[:500]


async def iter_sse_json(response: Any) -> AsyncIterator[dict[str, Any]]:
    data_buf: list[str] = []
    async for raw_line in response.aiter_lines():
        line = raw_line.rstrip("\r")
        if not line:
            if not data_buf:
                continue
            payload = "\n".join(data_buf).strip()
            data_buf.clear()
            if not payload or payload == "[DONE]":
                continue
            with contextlib.suppress(ValueError):
                if isinstance(chunk := json.loads(payload), dict):
                    yield chunk
        elif line.startswith("data:"):
            data_buf.append(line[5:].lstrip())
    if data_buf and (payload := "\n".join(data_buf).strip()) and payload != "[DONE]":
        with contextlib.suppress(ValueError):
            if isinstance(chunk := json.loads(payload), dict):
                yield chunk


def read_attachment_base64(att: Attachment, *, cache: dict[tuple[str, int, int], str] | None = None) -> tuple[str | None, str | None]:
    if att.mime_type not in ALLOWED_ATTACHMENT_MIME_TYPES:
        return None, f"[btr] skipped attachment with unsupported mime_type {att.mime_type!r}"
    path = Path(att.path)
    try:
        if not path.is_file():
            return None, f"[btr] attachment is not a regular file: {att.path}"
        st = path.stat()
        if st.st_size <= 0 or st.st_size > MAX_ATTACHMENT_BYTES:
            return None, f"[btr] attachment {att.path} size {st.st_size} bytes out of allowed range"
        key = (str(path), st.st_mtime_ns, st.st_size)
        if cache is not None and key in cache:
            return cache[key], None
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    except OSError as exc:
        return None, f"[btr] could not read attachment {att.path}: {exc}"
    if cache is not None:
        cache[key] = b64
    return b64, None


class HttpProviderBase(Provider):
    """Shared async HTTP SSE transport lifecycle for Gemini, Anthropic, and OpenAI-compatible providers."""

    def _init_http(
        self,
        *,
        api_key: str | None,
        model: str | None,
        base_url: str | None,
        reasoning_effort: str | None,
        home: Path | None,
        shell_name: str,
        prompt_text: str | None,
        timeout_s: int,
        transport: Any,
    ) -> None:
        self._explicit_api_key = api_key
        self._explicit_base_url = base_url.rstrip("/") if base_url else None
        self.home = home
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.shell_name = shell_name
        self.prompt_text = prompt_text
        self.timeout_s = max(1, int(timeout_s))
        self._transport = transport
        self._client: Any = None
        self._active_response: Any = None
        self._cancel_tasks: set[asyncio.Task[Any]] = set()
        self._attachment_cache: dict[tuple[str, int, int], str] = {}

    def _ensure_client(self, *, label: str | None = None) -> Any:
        if self._client is None:
            httpx = import_httpx(label or self.name)
            kwargs: dict[str, Any] = {"timeout": httpx.Timeout(connect=30.0, read=float(self.timeout_s), write=60.0, pool=30.0)}
            if self._transport is not None:
                kwargs["transport"] = self._transport
            self._client = httpx.AsyncClient(**kwargs)
        return self._client

    async def _post_sse(
        self,
        url: str,
        *,
        headers: dict[str, str],
        body: dict[str, Any],
        api_key: str,
        provider_label: str,
        params: dict[str, Any] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        httpx = import_httpx(provider_label)
        client = self._ensure_client(label=provider_label)
        req_kw: dict[str, Any] = {"headers": headers, "json": body}
        if params is not None:
            req_kw["params"] = params
        try:
            async with asyncio.timeout(self.timeout_s), client.stream("POST", url, **req_kw) as response:
                self._active_response = response
                try:
                    if response.status_code != 200:
                        raw_err = (await response.aread()).decode("utf-8", errors="replace")
                        raise classify_http_status(response.status_code, extract_http_error_detail(raw_err, secret=api_key), provider_label=provider_label, secret=api_key)
                    async for chunk in iter_sse_json(response):
                        yield chunk
                finally:
                    if self._active_response is response:
                        self._active_response = None
        except TimeoutError:
            raise ProviderTransientError(f"{provider_label} HTTP request timed out after {self.timeout_s}s") from None
        except httpx.TimeoutException as exc:
            raise ProviderTransientError(redact_secret(f"{provider_label} HTTP timeout: {exc}", api_key)) from exc
        except (httpx.NetworkError, httpx.RemoteProtocolError) as exc:
            raise ProviderTransientError(redact_secret(f"{provider_label} HTTP network error: {exc}", api_key)) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(redact_secret(f"{provider_label} HTTP error: {exc}", api_key)) from exc

    async def stream_step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> AsyncIterator[StreamStepItem]:
        raise NotImplementedError
        yield  # pragma: no cover

    async def step(self, items: Sequence[TranscriptItem | dict[str, Any]], *, session_header: str, reset: bool = False) -> TurnResult:
        result: TurnResult | None = None
        async for ev in self.stream_step(items, session_header=session_header, reset=reset):
            if isinstance(ev, TurnResult):
                result = ev
        if result is None:
            raise ProviderTransientError(f"{self.name} stream ended without a TurnResult")
        return result

    def cancel(self) -> None:
        if (resp := self._active_response) is not None:
            with contextlib.suppress(RuntimeError, OSError):
                task = asyncio.get_running_loop().create_task(resp.aclose())
                self._cancel_tasks.add(task)
                task.add_done_callback(self._cancel_tasks.discard)

    async def close(self) -> None:
        client, self._client = self._client, None
        self._active_response = None
        if client is not None:
            with contextlib.suppress(Exception):
                await client.aclose()

    async def cleanup(self) -> None:
        await self.close()
