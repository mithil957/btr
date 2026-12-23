"""Direct Gemini Developer API (`v1beta`) async HTTP provider with SSE streaming, native tool calling, and vision."""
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
    classify_http_status as _classify_http_status_generic,
)
from .http_common import (
    extract_http_error_detail,
    import_httpx,
    iter_sse_json,
    read_attachment_base64,
)

__all__ = [
    "DEFAULT_GEMINI_BASE_URL",
    "DEFAULT_GEMINI_MODEL",
    "GeminiHttpProvider",
    "build_gemini_request_body",
    "classify_http_status",
]

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"


def classify_http_status(status_code: int, detail: str, *, secret: str | None = None) -> ProviderError:
    """Map an HTTP response status code directly to `ProviderTransientError` or `ProviderRequestError`."""
    return _classify_http_status_generic(status_code, detail, provider_label="Gemini", secret=secret)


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


def _encode_attachment_part(
    att: Attachment,
    *,
    cache: dict[tuple[str, int, int], str] | None = None,
) -> dict[str, Any]:
    b64, err = read_attachment_base64(att, cache=cache)
    if err is not None or b64 is None:
        return {"text": err or f"[btr] could not encode attachment {att.path}"}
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
    attachment_cache: dict[tuple[str, int, int], str] | None = None,
) -> list[dict[str, Any]]:
    """Convert canonical `TranscriptItem`s into Gemini `contents`, guaranteeing a valid `user`-first sequence."""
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
                    sig = tc.thought_signature or (sigs.get(tc.id, "") if tc.id else "")
                    if sig:
                        fc_part["thoughtSignature"] = sig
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
                    parts.append(_encode_attachment_part(att, cache=attachment_cache))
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

    if not contents or contents[0]["role"] != "user":
        contents.insert(0, {"role": "user", "parts": [{"text": "Continue."}]})
    return contents


def build_gemini_request_body(
    items: Sequence[TranscriptItem | Mapping[str, Any]],
    *,
    session_header: str,
    shell_name: str = "bash -c",
    prompt_text: str | None = None,
    include_thoughts: bool = True,
    reasoning_effort: str | None = None,
    spec: ModelSpec | None = None,
    thought_signatures: Mapping[str, str] | None = None,
    attachment_cache: dict[tuple[str, int, int], str] | None = None,
) -> dict[str, Any]:
    """Build the JSON payload for Gemini `models/{model}:streamGenerateContent?alt=sse`."""
    system_prompt = (
        prompt_text
        if prompt_text is not None
        else render_prompt(shell_name=shell_name, response_mode="native_tool", supports_vision=True)
    ).strip()
    full_system = f"{system_prompt}\n\n{session_header.strip()}" if session_header.strip() else system_prompt

    body: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": full_system}]},
        "contents": _transcript_to_gemini_contents(
            items,
            thought_signatures=thought_signatures,
            attachment_cache=attachment_cache,
        ),
        "tools": _shell_tool_declaration(shell_name),
    }

    thinking_cfg: dict[str, Any] = {}
    if reasoning_effort is not None:
        if spec is not None:
            mapped_level, toggle = map_reasoning_effort(spec, reasoning_effort)
        else:
            norm = reasoning_effort.strip().lower()
            if norm in ("none", "off"):
                mapped_level, toggle = None, False
            else:
                mapped_level, toggle = norm, None

        if toggle is False:
            # Explicit reasoning disable: omit thinkingConfig cleanly.
            thinking_cfg = {}
        else:
            if include_thoughts:
                thinking_cfg["includeThoughts"] = True
            if mapped_level:
                thinking_cfg["thinkingLevel"] = mapped_level
    elif include_thoughts and (spec is None or spec.reasoning or not spec.id):
        thinking_cfg["includeThoughts"] = True

    if thinking_cfg:
        body["generationConfig"] = {"thinkingConfig": thinking_cfg}
    return body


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
        reasoning_effort: str | None = None,
        home: Path | None = None,
        shell_name: str = "bash -c",
        prompt_text: str | None = None,
        timeout_s: int = 600,
        include_thoughts: bool = True,
        transport: Any = None,
    ) -> None:
        self._explicit_api_key = api_key
        self._explicit_base_url = base_url
        self.home = home
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.shell_name = shell_name
        self.prompt_text = prompt_text
        self.timeout_s = max(1, int(timeout_s))
        self.include_thoughts = include_thoughts
        self._transport = transport

        spec = self._current_spec()
        self.base_url = (spec.base_url or DEFAULT_GEMINI_BASE_URL).rstrip("/")

        self._client: Any = None
        self._active_response: Any = None
        self._cancel_tasks: set[asyncio.Task[Any]] = set()
        self._thought_signatures: dict[str, str] = {}
        self._attachment_cache: dict[tuple[str, int, int], str] = {}

    def _current_spec(self) -> ModelSpec:
        spec = resolve_model_spec(
            "gemini",
            self.model,
            home=self.home,
            base_url=self._explicit_base_url,
        )
        self.base_url = (spec.base_url or DEFAULT_GEMINI_BASE_URL).rstrip("/")
        return spec

    def _resolve_api_key(self) -> str:
        key = resolve_api_key("gemini", explicit=self._explicit_api_key, home=self.home)
        if not key:
            raise ProviderRequestError(
                "Gemini API key not found. Export `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) or add `google` to ~/.btr/auth.json."
            )
        return key

    def _effective_model(self) -> str:
        raw = (self.model or DEFAULT_GEMINI_MODEL).strip()
        return raw.removeprefix("google/").removeprefix("gemini/").removeprefix("models/")

    def _ensure_client(self) -> Any:
        if self._client is None:
            httpx = import_httpx("Direct Gemini HTTP")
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
        self._current_spec()

    async def stream_step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> AsyncIterator[StreamStepItem]:
        """Stream incremental `ThoughtDeltaEvent`/`TextDeltaEvent` chunks and yield the final `TurnResult`."""
        httpx = import_httpx("Direct Gemini HTTP")
        api_key = self._resolve_api_key()
        spec = self._current_spec()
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
            reasoning_effort=self.reasoning_effort,
            spec=spec,
            thought_signatures=self._thought_signatures,
            attachment_cache=self._attachment_cache,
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
                            detail = extract_http_error_detail(raw_err, secret=api_key)
                            raise classify_http_status(response.status_code, detail, secret=api_key)

                        async for chunk in iter_sse_json(response):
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
            raise ProviderTransientError(redact_secret(f"Gemini HTTP timeout: {exc}", api_key)) from exc
        except (httpx.NetworkError, httpx.RemoteProtocolError) as exc:
            raise ProviderTransientError(redact_secret(f"Gemini HTTP network error: {exc}", api_key)) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(redact_secret(f"Gemini HTTP error: {exc}", api_key)) from exc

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
                context_tokens=prompt_tok,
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
                    sig = part.get("thoughtSignature") if isinstance(part.get("thoughtSignature"), str) else ""
                    if sig:
                        self._thought_signatures[cid] = sig
                    tool_calls.append(
                        ToolCall(
                            id=cid,
                            name=fc_name,
                            command=cmd,
                            description=desc,
                            timeout_s=timeout_s,
                            thought_signature=sig,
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
