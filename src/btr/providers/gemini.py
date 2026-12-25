"""Direct Gemini Developer API (`v1beta`) async HTTP provider with SSE streaming, native tool calling, and vision."""
from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any, assert_never

from ..auth import resolve_api_key
from ..events import TextDeltaEvent, ThoughtDeltaEvent
from ..models import ModelSpec, map_reasoning_effort, resolve_model_spec
from ..protocols import StreamStepItem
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
from .base import ProviderError, ProviderRequestError, ProviderTransientError, parse_timeout_s
from .http_common import (
    HttpProviderBase,
    build_system_prompt,
    classify_sse_error,
    iter_transcript_items,
    read_attachment_base64,
    shell_tool_description,
    shell_tool_parameters,
)
from .http_common import classify_http_status as _classify_http_status_generic

__all__ = ["DEFAULT_GEMINI_BASE_URL", "DEFAULT_GEMINI_MODEL", "GeminiHttpProvider", "build_gemini_request_body", "classify_http_status"]

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"


def classify_http_status(status_code: int, detail: str, *, secret: str | None = None) -> ProviderError:
    return _classify_http_status_generic(status_code, detail, provider_label="Gemini", secret=secret)


def _encode_attachment_part(att: Attachment, *, cache: dict[tuple[str, int, int], str] | None = None) -> dict[str, Any]:
    b64, err = read_attachment_base64(att, cache=cache)
    if err is not None or b64 is None:
        return {"text": err or f"[btr] could not encode attachment {att.path}"}
    return {"inlineData": {"mimeType": att.mime_type, "data": b64}}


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
    contents: list[dict[str, Any]] = []
    sigs = thought_signatures or {}
    for _, item in iter_transcript_items(items):
        match item:
            case UserItem(content=content):
                _append_content(contents, "user", [{"text": content}])
            case AssistantItem(content=content, tool_calls=calls):
                parts: list[dict[str, Any]] = [{"text": content}] if content.strip() else []
                for tc in calls:
                    args: dict[str, Any] = {"command": tc.command, "description": tc.description, **({"timeout_s": tc.timeout_s} if tc.timeout_s is not None else {})}
                    sig = tc.thought_signature or (sigs.get(tc.id, "") if tc.id else "")
                    parts.append({"functionCall": {"name": tc.name or "shell", "args": args}, **({"thoughtSignature": sig} if sig else {})})
                _append_content(contents, "model", parts or [{"text": ""}])
            case ToolResultItem(call_id=cid, command=cmd, exit_code=rc, output=out, attachments=atts):
                parts = [{"functionResponse": {"name": "shell", "response": {"call_id": cid, "command": cmd, "exit_code": rc, "output": out}}}, *(_encode_attachment_part(a, cache=attachment_cache) for a in atts)]
                _append_content(contents, "user", parts)
            case HarnessNote(content=content):
                if content.strip():
                    _append_content(contents, "user", [{"text": content}])
            case CustomItem(role=role, data=data):
                rendered = data["content"] if isinstance(data.get("content"), str) else json.dumps(dict(data), ensure_ascii=False)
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
    body: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": build_system_prompt(prompt_text, session_header, shell_name=shell_name, supports_vision=True)}]},
        "contents": _transcript_to_gemini_contents(items, thought_signatures=thought_signatures, attachment_cache=attachment_cache),
        "tools": [{"functionDeclarations": [{"name": "shell", "description": shell_tool_description(shell_name), "parameters": shell_tool_parameters(shell_name, uppercase_types=True)}]}],
    }
    thinking_cfg: dict[str, Any] = {}
    if reasoning_effort is not None:
        if spec is not None:
            mapped, toggle = map_reasoning_effort(spec, reasoning_effort)
        else:
            norm = reasoning_effort.strip().lower()
            mapped, toggle = (None, False) if norm in ("none", "off") else (norm, None)
        if toggle is not False:
            if include_thoughts:
                thinking_cfg["includeThoughts"] = True
            if mapped:
                thinking_cfg["thinkingLevel"] = mapped
    elif include_thoughts and (spec is None or spec.reasoning or not spec.id):
        thinking_cfg["includeThoughts"] = True
    if thinking_cfg:
        body["generationConfig"] = {"thinkingConfig": thinking_cfg}
    return body


class GeminiHttpProvider(HttpProviderBase):
    """Direct Gemini Developer API HTTP provider with SSE token streaming, native `shell` tool, and vision."""

    name = "gemini"
    supports_vision = True

    def __init__(
        self, *, api_key: str | None = None, model: str | None = None, base_url: str | None = None,
        reasoning_effort: str | None = None, home: Path | None = None, shell_name: str = "bash -c",
        prompt_text: str | None = None, timeout_s: int = 600, include_thoughts: bool = True, transport: Any = None,
    ) -> None:
        self._init_http(api_key=api_key, model=model, base_url=base_url, reasoning_effort=reasoning_effort, home=home, shell_name=shell_name, prompt_text=prompt_text, timeout_s=timeout_s, transport=transport)
        self.include_thoughts = include_thoughts
        self._thought_signatures: dict[str, str] = {}
        self.base_url = (self._current_spec().base_url or DEFAULT_GEMINI_BASE_URL).rstrip("/")

    def _current_spec(self) -> ModelSpec:
        spec = resolve_model_spec("gemini", self.model, home=self.home, base_url=self._explicit_base_url)
        self.base_url = (spec.base_url or DEFAULT_GEMINI_BASE_URL).rstrip("/")
        return spec

    def _resolve_api_key(self) -> str:
        if not (key := resolve_api_key("gemini", explicit=self._explicit_api_key, home=self.home)):
            raise ProviderRequestError("Gemini API key not found. Export `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) or add `google` to ~/.btr/auth.json.")
        return key

    def _effective_model(self) -> str:
        return (self.model or DEFAULT_GEMINI_MODEL).strip().removeprefix("google/").removeprefix("gemini/").removeprefix("models/")

    def set_model(self, model: str | None) -> None:
        self.model = model
        self._thought_signatures.clear()
        self._current_spec()

    @property
    def context_window(self) -> int:
        return self._current_spec().context_window

    async def stream_step(self, items: Sequence[TranscriptItem | dict[str, Any]], *, session_header: str, reset: bool = False) -> AsyncIterator[StreamStepItem]:
        api_key, spec, model_slug = self._resolve_api_key(), self._current_spec(), self._effective_model()
        if reset:
            self._thought_signatures.clear()
        body = build_gemini_request_body(items, session_header=session_header, shell_name=self.shell_name, prompt_text=self.prompt_text, include_thoughts=self.include_thoughts, reasoning_effort=self.reasoning_effort, spec=spec, thought_signatures=self._thought_signatures, attachment_cache=self._attachment_cache)
        headers = {"x-goog-api-key": api_key, "content-type": "application/json", "accept": "text/event-stream"}

        text_parts: list[str] = []
        thought_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        last_usage: dict[str, Any] = {}
        finish_reason, resolved_model, saw_any = "", model_slug, False

        async for chunk in self._post_sse(f"{self.base_url}/models/{model_slug}:streamGenerateContent", headers=headers, body=body, api_key=api_key, provider_label="Gemini", params={"alt": "sse"}):
            saw_any = True
            if chunk.get("error"):
                raise classify_sse_error(chunk["error"], provider_label="Gemini", secret=api_key)
            if isinstance(fb := chunk.get("promptFeedback"), Mapping) and fb.get("blockReason"):
                msg = str(fb.get("blockReasonMessage") or "").strip()
                raise ProviderRequestError(f"Gemini prompt blocked ({fb['blockReason']}){f': {msg}' if msg else ''}")
            if isinstance(raw_u := chunk.get("usageMetadata"), dict):
                last_usage.update(raw_u)
            if chunk.get("modelVersion"):
                resolved_model = str(chunk["modelVersion"])
            cands = chunk.get("candidates")
            if not (isinstance(cands, list) and cands and isinstance(first := cands[0], Mapping)):
                continue
            if isinstance(raw_fr := first.get("finishReason"), str) and raw_fr:
                finish_reason = raw_fr
            parts = first["content"].get("parts") if isinstance(first.get("content"), Mapping) else None
            for part in (parts if isinstance(parts, list) else ()):
                if not isinstance(part, dict):
                    continue
                if isinstance(fc := part.get("functionCall"), dict):
                    args = fc["args"] if isinstance(fc.get("args"), dict) else {}
                    if cmd := str(args.get("command") or "").strip():
                        cid = str(fc.get("id") or f"c_{uuid.uuid4().hex[:8]}")
                        sig = part["thoughtSignature"] if isinstance(part.get("thoughtSignature"), str) else ""
                        if sig:
                            self._thought_signatures[cid] = sig
                        tool_calls.append(ToolCall(id=cid, name=str(fc.get("name") or "shell"), command=cmd, description=str(args.get("description") or cmd[:80]).strip(), timeout_s=parse_timeout_s(args.get("timeout_s")), thought_signature=sig))
                elif isinstance(txt := part.get("text"), str) and txt:
                    if part.get("thought") is True:
                        thought_parts.append(txt)
                        yield ThoughtDeltaEvent(text=txt)
                    else:
                        text_parts.append(txt)
                        yield TextDeltaEvent(text=txt)

        if not saw_any:
            raise ProviderTransientError("Gemini SSE stream ended without any response chunks")
        norm_fr = finish_reason.upper()
        if norm_fr in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION"):
            raise ProviderRequestError(f"Gemini response blocked (finishReason={finish_reason})")
        if norm_fr == "MALFORMED_FUNCTION_CALL" and not tool_calls:
            raise ProviderTransientError("Gemini returned finishReason=MALFORMED_FUNCTION_CALL")

        prompt_tok, cached_tok = int(last_usage.get("promptTokenCount") or 0), int(last_usage.get("cachedContentTokenCount") or 0)
        cand_tok, think_tok = int(last_usage.get("candidatesTokenCount") or 0), int(last_usage.get("thoughtsTokenCount") or 0)
        yield TurnResult(
            text="".join(text_parts), tool_calls=tool_calls,
            usage=Usage(input_tokens=prompt_tok, cached_tokens=cached_tok, output_tokens=cand_tok + think_tok, thinking_tokens=think_tok, context_tokens=prompt_tok),
            thoughts="".join(thought_parts).strip(), model=resolved_model, finish_reason=finish_reason,
            raw={"usageMetadata": dict(last_usage), **({"finishReason": finish_reason} if finish_reason else {})},
        )
