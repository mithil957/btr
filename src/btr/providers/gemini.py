"""Direct Gemini Developer API (`v1beta`) async HTTP provider with SSE streaming, native tool calling, and vision.

Requires the optional `http` extra (`httpx>=0.28`): `uv pip install 'btr[http]'`.
Core `btr` remains strictly zero-dependency because `httpx` is imported lazily inside this module.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any, assert_never

from ..events import TextDeltaEvent, ThoughtDeltaEvent
from ..protocols import StreamStepItem
from ..transcript import parse_transcript_item
from ..types import (
    ALLOWED_ATTACHMENT_MIME_TYPES,
    AssistantItem,
    Attachment,
    CustomItem,
    HarnessNote,
    ToolCall,
    ToolResultItem,
    TranscriptItem,
    TurnResult,
    Usage,
    UserItem,
)
from ..view import MAX_ATTACHMENT_BYTES
from .base import (
    Provider,
    ProviderError,
    ProviderRequestError,
    ProviderTransientError,
    parse_timeout_s,
    render_prompt,
)

__all__ = [
    "DEFAULT_GEMINI_BASE_URL",
    "DEFAULT_GEMINI_MODEL",
    "GeminiHttpProvider",
    "build_gemini_request_body",
    "classify_http_status",
]

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

_TRANSIENT_HTTP_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504, 529})
_REQUEST_HTTP_CODES: frozenset[int] = frozenset({400, 401, 403, 404, 413, 422})


def _import_httpx() -> Any:
    try:
        import httpx
    except ImportError as exc:
        raise ProviderError(
            "Direct Gemini HTTP provider requires optional dependency `httpx`. "
            "Install it with: uv pip install 'btr[http]' (or pip install 'btr[http]')."
        ) from exc
    return httpx


def classify_http_status(status_code: int, detail: str) -> ProviderError:
    """Map an HTTP response status code directly to `ProviderTransientError` or `ProviderRequestError`."""
    msg = f"Gemini HTTP {status_code}: {detail.strip()}" if detail.strip() else f"Gemini HTTP {status_code}"
    if status_code in _TRANSIENT_HTTP_CODES or status_code >= 500:
        return ProviderTransientError(msg)
    if status_code in _REQUEST_HTTP_CODES or 400 <= status_code < 500:
        return ProviderRequestError(msg)
    return ProviderError(msg)


def _shell_tool_declaration(shell_name: str) -> list[dict[str, Any]]:
    return [
        {
            "functionDeclarations": [
                {
                    "name": "shell",
                    "description": (
                        f"Execute a shell command via `{shell_name}` in the session workdir and return "
                        "combined stdout+stderr, exit code, and duration."
                    ),
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "command": {
                                "type": "STRING",
                                "description": f"Shell command to execute via {shell_name} in the session workdir.",
                            },
                            "description": {
                                "type": "STRING",
                                "description": "Concise active-voice summary of what this command does.",
                            },
                            "timeout_s": {
                                "type": "INTEGER",
                                "description": "Optional timeout in seconds (1-86400).",
                            },
                        },
                        "required": ["command", "description"],
                    },
                }
            ]
        }
    ]


def _encode_attachment_part(att: Attachment) -> dict[str, Any]:
    if att.mime_type not in ALLOWED_ATTACHMENT_MIME_TYPES:
        return {"text": f"[btr] skipped attachment with unsupported mime_type {att.mime_type!r}"}
    path = Path(att.path)
    try:
        if not path.is_file():
            return {"text": f"[btr] attachment is not a regular file: {att.path}"}
        size = path.stat().st_size
        if size <= 0 or size > MAX_ATTACHMENT_BYTES:
            return {"text": f"[btr] attachment {att.path} size {size} bytes out of allowed range"}
        raw = path.read_bytes()
    except OSError as exc:
        return {"text": f"[btr] could not read attachment {att.path}: {exc}"}
    b64 = base64.b64encode(raw).decode("ascii")
    return {
        "inlineData": {
            "mimeType": att.mime_type,
            "data": b64,
        }
    }


def _append_content(contents: list[dict[str, Any]], role: str, parts: list[dict[str, Any]]) -> None:
    if not parts:
        return
    if contents and contents[-1]["role"] == role:
        contents[-1]["parts"].extend(parts)
    else:
        contents.append({"role": role, "parts": list(parts)})


def _transcript_to_gemini_contents(
    items: Sequence[TranscriptItem | Mapping[str, Any]],
    *,
    thought_signatures: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Convert canonical `TranscriptItem`s into Gemini `contents` with native functionCall/functionResponse and vision parts."""
    contents: list[dict[str, Any]] = []
    sigs = thought_signatures or {}

    for idx, raw in enumerate(items):
        item = (
            raw
            if isinstance(raw, (UserItem, AssistantItem, ToolResultItem, HarnessNote, CustomItem))
            else parse_transcript_item(raw, idx)
        )
        match item:
            case UserItem(content=content):
                _append_content(contents, "user", [{"text": content}])
            case AssistantItem(content=content, tool_calls=calls):
                parts: list[dict[str, Any]] = []
                if content.strip():
                    parts.append({"text": content})
                for tc in calls:
                    args: dict[str, Any] = {
                        "command": tc.command,
                        "description": tc.description,
                    }
                    if tc.timeout_s is not None:
                        args["timeout_s"] = tc.timeout_s
                    fc_part: dict[str, Any] = {
                        "functionCall": {
                            "name": tc.name or "shell",
                            "args": args,
                        }
                    }
                    if tc.id and tc.id in sigs:
                        fc_part["thoughtSignature"] = sigs[tc.id]
                    parts.append(fc_part)
                if not parts:
                    parts.append({"text": ""})
                _append_content(contents, "model", parts)
            case ToolResultItem(call_id=cid, command=cmd, exit_code=rc, output=out, attachments=atts):
                resp_payload: dict[str, Any] = {
                    "call_id": cid,
                    "command": cmd,
                    "exit_code": rc,
                    "output": out,
                }
                parts = [
                    {
                        "functionResponse": {
                            "name": "shell",
                            "response": resp_payload,
                        }
                    }
                ]
                for att in atts:
                    parts.append(_encode_attachment_part(att))
                _append_content(contents, "user", parts)
            case HarnessNote(content=content):
                if content.strip():
                    _append_content(contents, "user", [{"text": content}])
            case CustomItem(role=role, data=data):
                text = data.get("content")
                rendered = text if isinstance(text, str) else json.dumps(dict(data), ensure_ascii=False)
                _append_content(contents, "user", [{"text": f"[{role.upper()}]\n{rendered}"}])
            case _ as unreachable:
                assert_never(unreachable)

    if not contents:
        contents.append({"role": "user", "parts": [{"text": "Continue."}]})
    return contents


def build_gemini_request_body(
    items: Sequence[TranscriptItem | Mapping[str, Any]],
    *,
    session_header: str,
    shell_name: str = "bash -c",
    prompt_text: str | None = None,
    include_thoughts: bool = True,
    thought_signatures: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build the JSON payload for Gemini `models/{model}:streamGenerateContent?alt=sse`."""
    system_prompt = (
        prompt_text
        if prompt_text is not None
        else render_prompt(shell_name=shell_name, response_mode="native_tool")
    ).strip()
    full_system = f"{system_prompt}\n\n{session_header.strip()}" if session_header.strip() else system_prompt

    body: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": full_system}]},
        "contents": _transcript_to_gemini_contents(items, thought_signatures=thought_signatures),
        "tools": _shell_tool_declaration(shell_name),
    }
    if include_thoughts:
        body["generationConfig"] = {"thinkingConfig": {"includeThoughts": True}}
    return body


def _extract_error_detail(raw_body: str) -> str:
    txt = raw_body.strip()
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
            status = str(err.get("status") or "").strip()
            if status and msg:
                return f"{status}: {msg}"
            if msg:
                return msg
    return txt[:500]


class GeminiHttpProvider(Provider):
    """Direct Gemini Developer API HTTP provider with SSE token streaming, native `shell` tool, and vision."""

    name = "gemini"
    supports_vision = True

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        shell_name: str = "bash -c",
        prompt_text: str | None = None,
        timeout_s: int = 600,
        include_thoughts: bool = True,
        transport: Any = None,
    ) -> None:
        self._explicit_api_key = api_key
        self.model = model
        self.base_url = (
            (base_url or os.environ.get("BTR_GEMINI_BASE_URL") or DEFAULT_GEMINI_BASE_URL).rstrip("/")
        )
        self.shell_name = shell_name
        self.prompt_text = prompt_text
        self.timeout_s = max(1, int(timeout_s))
        self.include_thoughts = include_thoughts
        self._transport = transport

        self._client: Any = None
        self._active_response: Any = None
        self._cancel_tasks: set[asyncio.Task[Any]] = set()
        self._thought_signatures: dict[str, str] = {}

    def _resolve_api_key(self) -> str:
        key = (
            self._explicit_api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        ).strip()
        if not key:
            raise ProviderRequestError(
                "Gemini API key not found. Export `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) to use `--provider gemini`."
            )
        return key

    def _effective_model(self) -> str:
        raw = (self.model or DEFAULT_GEMINI_MODEL).strip()
        return raw.removeprefix("models/")

    def _ensure_client(self) -> Any:
        if self._client is None:
            httpx = _import_httpx()
            kwargs: dict[str, Any] = {
                "timeout": httpx.Timeout(
                    connect=30.0,
                    read=float(self.timeout_s),
                    write=60.0,
                    pool=30.0,
                ),
            }
            if self._transport is not None:
                kwargs["transport"] = self._transport
            self._client = httpx.AsyncClient(**kwargs)
        return self._client

    def set_model(self, model: str | None) -> None:
        self.model = model
        self._thought_signatures.clear()

    async def stream_step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> AsyncIterator[StreamStepItem]:
        """Stream incremental `ThoughtDeltaEvent`/`TextDeltaEvent` chunks and yield the final `TurnResult`."""
        httpx = _import_httpx()
        api_key = self._resolve_api_key()
        model_slug = self._effective_model()
        if reset:
            self._thought_signatures.clear()

        url = f"{self.base_url}/models/{model_slug}:streamGenerateContent"
        body = build_gemini_request_body(
            items,
            session_header=session_header,
            shell_name=self.shell_name,
            prompt_text=self.prompt_text,
            include_thoughts=self.include_thoughts,
            thought_signatures=self._thought_signatures,
        )
        headers = {
            "x-goog-api-key": api_key,
            "content-type": "application/json",
            "accept": "text/event-stream",
        }
        client = self._ensure_client()

        text_parts: list[str] = []
        thought_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        last_usage: dict[str, Any] = {}
        resolved_model = model_slug
        saw_any_chunk = False

        try:
            async with asyncio.timeout(self.timeout_s):
                async with client.stream(
                    "POST",
                    url,
                    params={"alt": "sse"},
                    headers=headers,
                    json=body,
                ) as response:
                    self._active_response = response
                    try:
                        if response.status_code != 200:
                            raw_err = (await response.aread()).decode("utf-8", errors="replace")
                            raise classify_http_status(response.status_code, _extract_error_detail(raw_err))

                        data_buf: list[str] = []
                        async for raw_line in response.aiter_lines():
                            line = raw_line.rstrip("\r")
                            if not line:
                                if not data_buf:
                                    continue
                                payload_str = "\n".join(data_buf).strip()
                                data_buf.clear()
                                if not payload_str or payload_str == "[DONE]":
                                    continue
                                try:
                                    chunk = json.loads(payload_str)
                                except ValueError:
                                    continue
                                if not isinstance(chunk, dict):
                                    continue
                                saw_any_chunk = True
                                for delta in self._ingest_chunk(
                                    chunk,
                                    text_parts=text_parts,
                                    thought_parts=thought_parts,
                                    tool_calls=tool_calls,
                                    usage_out=last_usage,
                                ):
                                    yield delta
                                if chunk.get("modelVersion"):
                                    resolved_model = str(chunk["modelVersion"])
                                continue

                            if line.startswith("data:"):
                                data_buf.append(line[5:].lstrip())

                        # Handle any trailing SSE payload if stream closed without trailing blank line.
                        if data_buf:
                            payload_str = "\n".join(data_buf).strip()
                            if payload_str and payload_str != "[DONE]":
                                with contextlib.suppress(ValueError):
                                    chunk = json.loads(payload_str)
                                    if isinstance(chunk, dict):
                                        saw_any_chunk = True
                                        for delta in self._ingest_chunk(
                                            chunk,
                                            text_parts=text_parts,
                                            thought_parts=thought_parts,
                                            tool_calls=tool_calls,
                                            usage_out=last_usage,
                                        ):
                                            yield delta
                                        if chunk.get("modelVersion"):
                                            resolved_model = str(chunk["modelVersion"])
                    finally:
                        if self._active_response is response:
                            self._active_response = None
        except TimeoutError:
            raise ProviderTransientError(f"Gemini HTTP request timed out after {self.timeout_s}s") from None
        except httpx.TimeoutException as exc:
            raise ProviderTransientError(f"Gemini HTTP timeout: {exc}") from exc
        except (httpx.NetworkError, httpx.RemoteProtocolError) as exc:
            raise ProviderTransientError(f"Gemini HTTP network error: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"Gemini HTTP error: {exc}") from exc

        if not saw_any_chunk:
            raise ProviderTransientError("Gemini SSE stream ended without any response chunks")

        prompt_tok = int(last_usage.get("promptTokenCount") or 0)
        cached_tok = int(last_usage.get("cachedContentTokenCount") or 0)
        cand_tok = int(last_usage.get("candidatesTokenCount") or 0)
        think_tok = int(last_usage.get("thoughtsTokenCount") or 0)
        # Keep btr's uniform accounting convention: output_tokens includes thinking_tokens.
        total_out_tok = cand_tok + think_tok

        yield TurnResult(
            text="".join(text_parts),
            tool_calls=tool_calls,
            usage=Usage(
                input_tokens=prompt_tok,
                cached_tokens=cached_tok,
                output_tokens=total_out_tok,
                thinking_tokens=think_tok,
            ),
            thoughts="".join(thought_parts).strip(),
            model=resolved_model,
            raw={"usageMetadata": dict(last_usage)},
        )

    def _ingest_chunk(
        self,
        chunk: dict[str, Any],
        *,
        text_parts: list[str],
        thought_parts: list[str],
        tool_calls: list[ToolCall],
        usage_out: dict[str, Any],
    ) -> list[TextDeltaEvent | ThoughtDeltaEvent]:
        deltas: list[TextDeltaEvent | ThoughtDeltaEvent] = []
        raw_usage = chunk.get("usageMetadata")
        if isinstance(raw_usage, dict):
            usage_out.update(raw_usage)

        candidates = chunk.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            return deltas
        first = candidates[0]
        if not isinstance(first, dict):
            return deltas
        content = first.get("content")
        if not isinstance(content, dict):
            return deltas
        parts = content.get("parts")
        if not isinstance(parts, list):
            return deltas

        for part in parts:
            if not isinstance(part, dict):
                continue
            if "functionCall" in part and isinstance(part["functionCall"], dict):
                fc = part["functionCall"]
                fc_name = str(fc.get("name") or "shell")
                raw_args = fc.get("args")
                args: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
                cmd = str(args.get("command") or "").strip()
                if cmd:
                    desc = str(args.get("description") or cmd[:80]).strip()
                    timeout_s = parse_timeout_s(args.get("timeout_s"))
                    cid = str(fc.get("id") or f"c_{uuid.uuid4().hex[:8]}")
                    if isinstance(part.get("thoughtSignature"), str) and part["thoughtSignature"]:
                        self._thought_signatures[cid] = part["thoughtSignature"]
                    tool_calls.append(
                        ToolCall(
                            id=cid,
                            name=fc_name,
                            command=cmd,
                            description=desc,
                            timeout_s=timeout_s,
                        )
                    )
                continue

            txt = part.get("text")
            if isinstance(txt, str) and txt:
                if part.get("thought") is True:
                    thought_parts.append(txt)
                    deltas.append(ThoughtDeltaEvent(text=txt))
                else:
                    text_parts.append(txt)
                    deltas.append(TextDeltaEvent(text=txt))

        return deltas

    async def step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        """Execute one turn (draining `stream_step`) and return the final `TurnResult`."""
        result: TurnResult | None = None
        async for ev in self.stream_step(items, session_header=session_header, reset=reset):
            if isinstance(ev, TurnResult):
                result = ev
        if result is None:
            raise ProviderTransientError("Gemini stream ended without a TurnResult")
        return result

    def cancel(self) -> None:
        resp = self._active_response
        if resp is not None:
            with contextlib.suppress(RuntimeError, OSError):
                loop = asyncio.get_running_loop()
                task = loop.create_task(resp.aclose())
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
