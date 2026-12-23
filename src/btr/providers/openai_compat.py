"""Direct OpenAI-compatible (`/chat/completions`) async HTTP provider with SSE streaming, tools, reasoning, and vision."""
from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any, assert_never

from ..auth import redact_secret, resolve_api_key
from ..events import TextDeltaEvent, ThoughtDeltaEvent
from ..models import ModelSpec, map_reasoning_effort, resolve_model_spec
from ..protocols import StreamStepItem
from ..transcript import parse_transcript_item
from ..types import (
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
from .base import (
    Provider,
    ProviderError,
    ProviderRequestError,
    ProviderTransientError,
    parse_timeout_s,
    render_prompt,
)
from .http_common import (
    classify_http_status,
    extract_http_error_detail,
    import_httpx,
    iter_sse_json,
    read_attachment_base64,
)

__all__ = [
    "OpenAICompatibleHttpProvider",
    "build_openai_request_body",
]

_OPENAI_IMAGE_MIMES: frozenset[str] = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})
_PROMPT_CACHE_KEY_PROVIDERS: frozenset[str] = frozenset({"meta", "openai", "deepseek"})


def _extract_session_id(session_header: str) -> str:
    for line in session_header.splitlines():
        s = line.strip()
        if s.startswith("session_id:"):
            val = s.split(":", 1)[1].strip()
            if val:
                return val
    return ""


def _shell_tool_schema(shell_name: str) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "shell",
                "description": (
                    f"Execute a shell command via `{shell_name}` in the session workdir and return "
                    "combined stdout+stderr, exit code, and duration."
                ),
                "parameters": {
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
        }
    ]


def _encode_openai_attachment(
    att: Attachment,
    *,
    cache: dict[tuple[str, int, int], str] | None = None,
) -> dict[str, Any]:
    if att.mime_type not in _OPENAI_IMAGE_MIMES:
        return {"type": "text", "text": f"[btr] attachment {att.path} ({att.mime_type}) cannot be sent as image_url"}
    b64, err = read_attachment_base64(att, cache=cache)
    if err is not None or b64 is None:
        return {"type": "text", "text": err or f"[btr] failed to encode attachment {att.path}"}
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{att.mime_type};base64,{b64}"},
    }


def _flush_pending_attachments(
    messages: list[dict[str, Any]],
    pending: list[Attachment],
    *,
    supports_vision: bool,
    cache: dict[tuple[str, int, int], str] | None,
) -> None:
    if not pending:
        return
    if supports_vision:
        parts: list[dict[str, Any]] = [{"type": "text", "text": "[Attached media from view tool]"}]
        for att in pending:
            parts.append(_encode_openai_attachment(att, cache=cache))
        messages.append({"role": "user", "content": parts})
    else:
        desc = ", ".join(f"{a.path} ({a.mime_type})" for a in pending)
        messages.append({"role": "user", "content": f"[Attached media (model is text-only): {desc}]"})
    pending.clear()


def _transcript_to_openai_messages(
    items: Sequence[TranscriptItem | Mapping[str, Any]],
    *,
    system_prompt: str,
    supports_vision: bool,
    attachment_cache: dict[tuple[str, int, int], str] | None = None,
) -> list[dict[str, Any]]:
    """Convert canonical `TranscriptItem`s into OpenAI Chat Completions `messages`."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    pending_attachments: list[Attachment] = []

    for idx, raw in enumerate(items):
        item = (
            raw
            if isinstance(raw, (UserItem, AssistantItem, ToolResultItem, HarnessNote, CustomItem))
            else parse_transcript_item(raw, idx)
        )
        if not isinstance(item, ToolResultItem) and pending_attachments:
            _flush_pending_attachments(
                messages,
                pending_attachments,
                supports_vision=supports_vision,
                cache=attachment_cache,
            )

        match item:
            case UserItem(content=content):
                messages.append({"role": "user", "content": content})
            case AssistantItem(content=content, tool_calls=calls):
                msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": content if content else (None if calls else ""),
                }
                if calls:
                    oai_calls: list[dict[str, Any]] = []
                    for tc in calls:
                        args_obj: dict[str, Any] = {
                            "command": tc.command,
                            "description": tc.description,
                        }
                        if tc.timeout_s is not None:
                            args_obj["timeout_s"] = tc.timeout_s
                        oai_calls.append(
                            {
                                "id": tc.id or f"call_{uuid.uuid4().hex[:8]}",
                                "type": "function",
                                "function": {
                                    "name": tc.name or "shell",
                                    "arguments": json.dumps(args_obj, ensure_ascii=False),
                                },
                            }
                        )
                    msg["tool_calls"] = oai_calls
                messages.append(msg)
            case ToolResultItem(call_id=cid, command=cmd, exit_code=rc, output=out, attachments=atts):
                payload_text = json.dumps(
                    {
                        "command": cmd,
                        "exit_code": rc,
                        "output": out,
                    },
                    ensure_ascii=False,
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": cid or f"call_{idx}",
                        "content": payload_text,
                    }
                )
                if atts:
                    pending_attachments.extend(atts)
            case HarnessNote(content=content):
                if content.strip():
                    messages.append({"role": "user", "content": content})
            case CustomItem(role=role, data=data):
                text = data.get("content")
                rendered = text if isinstance(text, str) else json.dumps(dict(data), ensure_ascii=False)
                messages.append({"role": "user", "content": f"[{role.upper()}]\n{rendered}"})
            case _ as unreachable:
                assert_never(unreachable)

    if pending_attachments:
        _flush_pending_attachments(
            messages,
            pending_attachments,
            supports_vision=supports_vision,
            cache=attachment_cache,
        )

    if len(messages) == 1:
        messages.append({"role": "user", "content": "Continue."})
    return messages


def build_openai_request_body(
    items: Sequence[TranscriptItem | Mapping[str, Any]],
    *,
    spec: ModelSpec,
    session_header: str,
    shell_name: str = "bash -c",
    prompt_text: str | None = None,
    reasoning_effort: str | None = None,
    attachment_cache: dict[tuple[str, int, int], str] | None = None,
) -> dict[str, Any]:
    """Build the JSON request body for `POST <base_url>/chat/completions`."""
    system_prompt = (
        prompt_text
        if prompt_text is not None
        else render_prompt(
            shell_name=shell_name,
            response_mode="native_tool",
            supports_vision=spec.supports_vision,
        )
    ).strip()
    full_system = f"{system_prompt}\n\n{session_header.strip()}" if session_header.strip() else system_prompt

    body: dict[str, Any] = {
        "model": spec.id,
        "messages": _transcript_to_openai_messages(
            items,
            system_prompt=full_system,
            supports_vision=spec.supports_vision,
            attachment_cache=attachment_cache,
        ),
        "tools": _shell_tool_schema(shell_name),
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    session_id = _extract_session_id(session_header)
    if session_id and spec.provider in _PROMPT_CACHE_KEY_PROVIDERS:
        body["prompt_cache_key"] = session_id

    mapped_effort, toggle_enabled = map_reasoning_effort(spec, reasoning_effort)
    if toggle_enabled is True:
        body["thinking"] = {"type": "enabled"}
    elif toggle_enabled is False and spec.reasoning_toggle:
        body["thinking"] = {"type": "disabled"}
    if mapped_effort:
        body["reasoning_effort"] = mapped_effort

    return body


def _parse_openai_usage(raw_usage: Mapping[str, Any]) -> Usage:
    prompt_tok = int(raw_usage.get("prompt_tokens") or 0)
    completion_tok = int(raw_usage.get("completion_tokens") or 0)

    cached_tok = 0
    pt_details = raw_usage.get("prompt_tokens_details")
    if isinstance(pt_details, Mapping) and pt_details.get("cached_tokens") is not None:
        cached_tok = int(pt_details.get("cached_tokens") or 0)
    elif raw_usage.get("prompt_cache_hit_tokens") is not None:
        cached_tok = int(raw_usage.get("prompt_cache_hit_tokens") or 0)

    thinking_tok = 0
    ct_details = raw_usage.get("completion_tokens_details")
    if isinstance(ct_details, Mapping) and ct_details.get("reasoning_tokens") is not None:
        thinking_tok = int(ct_details.get("reasoning_tokens") or 0)
    elif raw_usage.get("reasoning_tokens") is not None:
        thinking_tok = int(raw_usage.get("reasoning_tokens") or 0)

    # OpenAI-compatible servers already include reasoning tokens inside completion_tokens.
    return Usage(
        input_tokens=prompt_tok,
        cached_tokens=cached_tok,
        output_tokens=completion_tok,
        thinking_tokens=thinking_tok,
        context_tokens=prompt_tok,
    )


def _finalize_streamed_tool_calls(slots: Mapping[int, dict[str, Any]]) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for idx in sorted(slots):
        slot = slots[idx]
        name = str(slot.get("name") or "shell").strip() or "shell"
        raw_args = str(slot.get("arguments") or "").strip()
        if not raw_args:
            continue
        try:
            parsed = json.loads(raw_args)
        except ValueError as exc:
            raise ProviderTransientError(f"Malformed JSON in streamed tool call arguments: {exc}") from exc
        if not isinstance(parsed, Mapping):
            continue
        cmd = str(parsed.get("command") or "").strip()
        if not cmd:
            continue
        desc = str(parsed.get("description") or cmd[:80]).strip()
        timeout_s = parse_timeout_s(parsed.get("timeout_s"))
        cid = str(slot.get("id") or f"call_{uuid.uuid4().hex[:8]}")
        calls.append(
            ToolCall(
                id=cid,
                name=name,
                command=cmd,
                description=desc,
                timeout_s=timeout_s,
            )
        )
    return calls


class OpenAICompatibleHttpProvider(Provider):
    """Async OpenAI-compatible HTTP provider supporting Meta, DeepSeek, MiMo, OpenAI, and custom endpoints."""

    def __init__(
        self,
        *,
        provider_name: str = "openai",
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        reasoning_effort: str | None = None,
        home: Path | None = None,
        shell_name: str = "bash -c",
        prompt_text: str | None = None,
        timeout_s: int = 600,
        transport: Any = None,
    ) -> None:
        self.name = provider_name.strip().lower() or "openai"
        self._explicit_api_key = api_key
        self._explicit_base_url = base_url
        self.home = home
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.shell_name = shell_name
        self.prompt_text = prompt_text
        self.timeout_s = max(1, int(timeout_s))
        self._transport = transport

        self._spec = resolve_model_spec(self.name, self.model, home=self.home, base_url=self._explicit_base_url)
        self.supports_vision = self._spec.supports_vision

        self._client: Any = None
        self._active_response: Any = None
        self._cancel_tasks: set[asyncio.Task[Any]] = set()
        self._attachment_cache: dict[tuple[str, int, int], str] = {}

    def _current_spec(self) -> ModelSpec:
        self._spec = resolve_model_spec(self.name, self.model, home=self.home, base_url=self._explicit_base_url)
        self.supports_vision = self._spec.supports_vision
        return self._spec

    def _resolve_api_key(self, spec: ModelSpec) -> str:
        key = resolve_api_key(
            self.name,
            explicit=self._explicit_api_key,
            home=self.home,
            extra_env_vars=spec.env_vars,
        )
        if not key:
            env_hint = spec.env_vars[0] if spec.env_vars else f"{self.name.upper()}_API_KEY"
            raise ProviderRequestError(
                f"{self.name} API key not found. Export `{env_hint}` or add `{self.name}` to ~/.btr/auth.json."
            )
        return key

    def _ensure_client(self) -> Any:
        if self._client is None:
            httpx = import_httpx(self.name)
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
        self._current_spec()

    async def stream_step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> AsyncIterator[StreamStepItem]:
        """Stream incremental `ThoughtDeltaEvent`/`TextDeltaEvent` chunks and yield the final `TurnResult`."""
        _ = reset
        httpx = import_httpx(self.name)
        spec = self._current_spec()
        api_key = self._resolve_api_key(spec)

        if not spec.base_url:
            raise ProviderRequestError(f"No base_url configured for provider {self.name!r}")
        if not spec.id:
            raise ProviderRequestError(f"No model configured for provider {self.name!r}")

        url = f"{spec.base_url.rstrip('/')}/chat/completions"
        body = build_openai_request_body(
            items,
            spec=spec,
            session_header=session_header,
            shell_name=self.shell_name,
            prompt_text=self.prompt_text,
            reasoning_effort=self.reasoning_effort,
            attachment_cache=self._attachment_cache,
        )
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        session_id = _extract_session_id(session_header)
        if session_id:
            headers["X-Session-ID"] = session_id
        client = self._ensure_client()

        text_parts: list[str] = []
        thought_parts: list[str] = []
        tc_slots: dict[int, dict[str, Any]] = {}
        last_usage: dict[str, Any] = {}
        resolved_model = spec.id
        saw_any_chunk = False

        try:
            async with asyncio.timeout(self.timeout_s):
                async with client.stream("POST", url, headers=headers, json=body) as response:
                    self._active_response = response
                    try:
                        if response.status_code != 200:
                            raw_err = (await response.aread()).decode("utf-8", errors="replace")
                            detail = extract_http_error_detail(raw_err, secret=api_key)
                            raise classify_http_status(
                                response.status_code,
                                detail,
                                provider_label=self.name,
                                secret=api_key,
                            )

                        async for chunk in iter_sse_json(response):
                            saw_any_chunk = True
                            if chunk.get("model"):
                                resolved_model = str(chunk["model"])
                            raw_usage = chunk.get("usage")
                            if isinstance(raw_usage, Mapping):
                                last_usage = dict(raw_usage)

                            choices = chunk.get("choices")
                            if not isinstance(choices, list) or not choices:
                                continue
                            first = choices[0]
                            if not isinstance(first, Mapping):
                                continue
                            delta = first.get("delta")
                            if not isinstance(delta, Mapping):
                                continue

                            for rkey in ("reasoning_content", "reasoning"):
                                rval = delta.get(rkey)
                                if isinstance(rval, str) and rval:
                                    thought_parts.append(rval)
                                    yield ThoughtDeltaEvent(text=rval)
                                    break

                            cval = delta.get("content")
                            if isinstance(cval, str) and cval:
                                text_parts.append(cval)
                                yield TextDeltaEvent(text=cval)

                            raw_tcs = delta.get("tool_calls")
                            if isinstance(raw_tcs, list):
                                for raw_tc in raw_tcs:
                                    if not isinstance(raw_tc, Mapping):
                                        continue
                                    raw_idx = raw_tc.get("index", 0)
                                    idx = raw_idx if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) else 0
                                    slot = tc_slots.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                                    if isinstance(raw_tc.get("id"), str) and raw_tc["id"]:
                                        slot["id"] = raw_tc["id"]
                                    fn = raw_tc.get("function")
                                    if isinstance(fn, Mapping):
                                        if isinstance(fn.get("name"), str) and fn["name"]:
                                            slot["name"] += fn["name"]
                                        if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                                            slot["arguments"] += fn["arguments"]
                    finally:
                        if self._active_response is response:
                            self._active_response = None
        except TimeoutError:
            raise ProviderTransientError(f"{self.name} HTTP request timed out after {self.timeout_s}s") from None
        except httpx.TimeoutException as exc:
            raise ProviderTransientError(redact_secret(f"{self.name} HTTP timeout: {exc}", api_key)) from exc
        except (httpx.NetworkError, httpx.RemoteProtocolError) as exc:
            raise ProviderTransientError(redact_secret(f"{self.name} HTTP network error: {exc}", api_key)) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(redact_secret(f"{self.name} HTTP error: {exc}", api_key)) from exc

        if not saw_any_chunk:
            raise ProviderTransientError(f"{self.name} SSE stream ended without any response chunks")

        tool_calls = _finalize_streamed_tool_calls(tc_slots)
        usage = _parse_openai_usage(last_usage)

        yield TurnResult(
            text="".join(text_parts),
            tool_calls=tool_calls,
            usage=usage,
            thoughts="".join(thought_parts).strip(),
            model=resolved_model,
            raw={"usage": dict(last_usage)},
        )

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
            raise ProviderTransientError(f"{self.name} stream ended without a TurnResult")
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
