"""Direct OpenAI-compatible (`/chat/completions` & `/responses`) async HTTP provider with SSE streaming, tools, reasoning, and vision."""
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
from .base import ProviderRequestError, ProviderTransientError, parse_timeout_s
from .http_common import (
    HttpProviderBase,
    build_system_prompt,
    classify_sse_error,
    iter_transcript_items,
    read_attachment_base64,
    shell_tool_description,
    shell_tool_parameters,
)

__all__ = ["OpenAICompatibleHttpProvider", "build_openai_request_body", "build_openai_responses_body"]

_IMAGE_MIMES = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})
_PROMPT_CACHE_KEY_PROVIDERS = frozenset({"meta", "openai", "deepseek"})


def _extract_session_id(session_header: str) -> str:
    for line in session_header.splitlines():
        if line.strip().startswith("session_id:") and (val := line.split(":", 1)[1].strip()):
            return val
    return ""


def _encode_attachment(att: Attachment, *, responses_api: bool, cache: dict[tuple[str, int, int], str] | None) -> dict[str, Any]:
    txt_key, img_key = ("input_text", "input_image") if responses_api else ("text", "image_url")
    if att.mime_type not in _IMAGE_MIMES:
        return {"type": txt_key, "text": f"[btr] attachment {att.path} ({att.mime_type}) cannot be sent as {img_key}"}
    b64, err = read_attachment_base64(att, cache=cache)
    if err is not None or b64 is None:
        return {"type": txt_key, "text": err or f"[btr] failed to encode attachment {att.path}"}
    url = f"data:{att.mime_type};base64,{b64}"
    return {"type": "input_image", "image_url": url} if responses_api else {"type": "image_url", "image_url": {"url": url}}


def _flush_atts(out: list[dict[str, Any]], pending: list[Attachment], *, supports_vision: bool, responses_api: bool, cache: dict[tuple[str, int, int], str] | None) -> None:
    if not pending:
        return
    if supports_vision:
        txt_key = "input_text" if responses_api else "text"
        out.append({"role": "user", "content": [{"type": txt_key, "text": "[Attached media from view tool]"}, *(_encode_attachment(a, responses_api=responses_api, cache=cache) for a in pending)]})
    else:
        out.append({"role": "user", "content": f"[Attached media (model is text-only): {', '.join(f'{a.path} ({a.mime_type})' for a in pending)}]"})
    pending.clear()


def _transcript_to_items(
    items: Sequence[TranscriptItem | Mapping[str, Any]],
    *,
    responses_api: bool,
    supports_vision: bool,
    system_prompt: str = "",
    attachment_cache: dict[tuple[str, int, int], str] | None = None,
    fold_midturn_fork: bool = False,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [] if responses_api else [{"role": "system", "content": system_prompt}]
    pending: list[Attachment] = []
    parsed = list(iter_transcript_items(items))
    pos = 0
    while pos < len(parsed):
        idx, item = parsed[pos]
        pos += 1
        if not isinstance(item, ToolResultItem) and pending:
            _flush_atts(out, pending, supports_vision=supports_vision, responses_api=responses_api, cache=attachment_cache)
        match item:
            case UserItem(content=content):
                out.append({"role": "user", "content": content})
            case AssistantItem(content=content, tool_calls=calls):
                if responses_api:
                    if content:
                        out.append({"role": "assistant", "content": content})
                    for tc in calls:
                        args_obj: dict[str, Any] = {"command": tc.command, "description": tc.description, **({"timeout_s": tc.timeout_s} if tc.timeout_s is not None else {})}
                        out.append({"type": "function_call", "call_id": tc.id or f"call_{uuid.uuid4().hex[:8]}", "name": tc.name or "shell", "arguments": json.dumps(args_obj, ensure_ascii=False)})
                else:
                    msg: dict[str, Any] = {"role": "assistant", "content": content if content else (None if calls else "")}
                    if calls:
                        msg["tool_calls"] = [
                            {"id": tc.id or f"call_{uuid.uuid4().hex[:8]}", "type": "function", "function": {"name": tc.name or "shell", "arguments": json.dumps({"command": tc.command, "description": tc.description, **({"timeout_s": tc.timeout_s} if tc.timeout_s is not None else {})}, ensure_ascii=False)}}
                            for tc in calls
                        ]
                    out.append(msg)
            case ToolResultItem(call_id=cid, command=cmd, exit_code=rc, output=out_txt, attachments=atts):
                if fold_midturn_fork and out_txt.startswith("[btr: forked child branch"):
                    folded_parts = [out_txt]
                    while pos < len(parsed) and isinstance(nxt := parsed[pos][1], HarnessNote) and nxt.id.startswith("h_fork_"):
                        if nxt.content.strip():
                            folded_parts.append(nxt.content.strip())
                        pos += 1
                    if pos < len(parsed) and isinstance(nxt := parsed[pos][1], UserItem):
                        if nxt.content.strip():
                            folded_parts.append(f"[Branch task]\n{nxt.content}")
                        pos += 1
                    out_txt = "\n\n".join(folded_parts)
                payload = json.dumps({"command": cmd, "exit_code": rc, "output": out_txt}, ensure_ascii=False)
                out.append({"type": "function_call_output", "call_id": cid or f"call_{idx}", "output": payload} if responses_api else {"role": "tool", "tool_call_id": cid or f"call_{idx}", "content": payload})
                pending.extend(atts)
            case HarnessNote(content=content):
                if content.strip():
                    out.append({"role": "user", "content": content})
            case CustomItem(role=role, data=data):
                rendered = data["content"] if isinstance(data.get("content"), str) else json.dumps(dict(data), ensure_ascii=False)
                out.append({"role": "user", "content": f"[{role.upper()}]\n{rendered}"})
            case _ as unreachable:
                assert_never(unreachable)
    _flush_atts(out, pending, supports_vision=supports_vision, responses_api=responses_api, cache=attachment_cache)
    if (responses_api and not out) or (not responses_api and len(out) == 1):
        out.append({"role": "user", "content": "Continue."})
    return out


def build_openai_request_body(
    items: Sequence[TranscriptItem | Mapping[str, Any]], *, spec: ModelSpec, session_header: str,
    shell_name: str = "bash -c", prompt_text: str | None = None, reasoning_effort: str | None = None,
    attachment_cache: dict[tuple[str, int, int], str] | None = None,
) -> dict[str, Any]:
    full_system = build_system_prompt(prompt_text, session_header, shell_name=shell_name, supports_vision=spec.supports_vision)
    mapped, toggle = map_reasoning_effort(spec, reasoning_effort)
    body: dict[str, Any] = {
        "model": spec.id, "stream": True, "stream_options": {"include_usage": True},
        "messages": _transcript_to_items(items, responses_api=False, supports_vision=spec.supports_vision, system_prompt=full_system, attachment_cache=attachment_cache, fold_midturn_fork=(spec.provider == "deepseek" and toggle is True)),
        "tools": [{"type": "function", "function": {"name": "shell", "description": shell_tool_description(shell_name), "parameters": shell_tool_parameters(shell_name)}}],
    }
    if (sid := _extract_session_id(session_header)) and spec.provider in _PROMPT_CACHE_KEY_PROVIDERS:
        body["prompt_cache_key"] = sid
    if toggle is True:
        body["thinking"] = {"type": "enabled"}
    elif toggle is False and spec.reasoning_toggle:
        body["thinking"] = {"type": "disabled"}
    if mapped:
        body["reasoning_effort"] = mapped
    return body


def build_openai_responses_body(
    items: Sequence[TranscriptItem | Mapping[str, Any]], *, spec: ModelSpec, session_header: str,
    shell_name: str = "bash -c", prompt_text: str | None = None, reasoning_effort: str | None = None,
    attachment_cache: dict[tuple[str, int, int], str] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": spec.id, "stream": True, "store": False,
        "instructions": build_system_prompt(prompt_text, session_header, shell_name=shell_name, supports_vision=spec.supports_vision),
        "input": _transcript_to_items(items, responses_api=True, supports_vision=spec.supports_vision, attachment_cache=attachment_cache),
        "tools": [{"type": "function", "name": "shell", "description": shell_tool_description(shell_name), "parameters": shell_tool_parameters(shell_name)}],
    }
    if (sid := _extract_session_id(session_header)) and spec.provider in _PROMPT_CACHE_KEY_PROVIDERS:
        body["prompt_cache_key"] = sid
    mapped, _ = map_reasoning_effort(spec, reasoning_effort)
    if mapped:
        body["reasoning"] = {"effort": mapped, "summary": "auto"}
    return body


def _parse_usage(raw: Mapping[str, Any], *, responses_api: bool) -> Usage:
    if responses_api:
        in_tok, out_tok = int(raw.get("input_tokens") or 0), int(raw.get("output_tokens") or 0)
        cached = int(d.get("cached_tokens") or 0) if isinstance(d := raw.get("input_tokens_details"), Mapping) else 0
        reason = int(d.get("reasoning_tokens") or 0) if isinstance(d := raw.get("output_tokens_details"), Mapping) else 0
        return Usage(input_tokens=in_tok, cached_tokens=cached, output_tokens=out_tok, thinking_tokens=reason, context_tokens=in_tok)
    pt, ct = int(raw.get("prompt_tokens") or 0), int(raw.get("completion_tokens") or 0)
    ptd, ctd = raw.get("prompt_tokens_details"), raw.get("completion_tokens_details")
    cached = int(ptd.get("cached_tokens") or 0) if isinstance(ptd, Mapping) and ptd.get("cached_tokens") is not None else int(raw.get("prompt_cache_hit_tokens") or 0)
    think = int(ctd.get("reasoning_tokens") or 0) if isinstance(ctd, Mapping) and ctd.get("reasoning_tokens") is not None else int(raw.get("reasoning_tokens") or 0)
    return Usage(input_tokens=pt, cached_tokens=cached, output_tokens=ct, thinking_tokens=think, context_tokens=pt)


def _finalize_streamed_tool_calls(slots: Mapping[int, dict[str, Any]]) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for idx in sorted(slots):
        slot = slots[idx]
        if not (raw_args := str(slot.get("arguments") or "").strip()):
            continue
        try:
            parsed = json.loads(raw_args)
        except ValueError as exc:
            raise ProviderTransientError(f"Malformed JSON in streamed tool call arguments: {exc}") from exc
        if isinstance(parsed, Mapping) and (cmd := str(parsed.get("command") or "").strip()):
            calls.append(ToolCall(id=str(slot.get("id") or f"call_{uuid.uuid4().hex[:8]}"), name=str(slot.get("name") or "shell").strip() or "shell", command=cmd, description=str(parsed.get("description") or cmd[:80]).strip(), timeout_s=parse_timeout_s(parsed.get("timeout_s"))))
    return calls


class OpenAICompatibleHttpProvider(HttpProviderBase):
    """Async OpenAI-compatible HTTP provider supporting Meta, DeepSeek, MiMo, OpenAI, and custom endpoints."""

    def __init__(
        self, *, provider_name: str = "openai", api_key: str | None = None, model: str | None = None,
        base_url: str | None = None, reasoning_effort: str | None = None, home: Path | None = None,
        shell_name: str = "bash -c", prompt_text: str | None = None, timeout_s: int = 600,
        transport: Any = None, api: str | None = None,
    ) -> None:
        self.name = provider_name.strip().lower() or "openai"
        self._explicit_api = api.strip() if api else None
        self._init_http(api_key=api_key, model=model, base_url=base_url, reasoning_effort=reasoning_effort, home=home, shell_name=shell_name, prompt_text=prompt_text, timeout_s=timeout_s, transport=transport)
        self._spec = self._current_spec()

    @property
    def context_window(self) -> int:
        return self._spec.context_window

    def _current_spec(self) -> ModelSpec:
        self._spec = resolve_model_spec(self.name, self.model, home=self.home, base_url=self._explicit_base_url)
        self.supports_vision = self._spec.supports_vision
        return self._spec

    def _resolve_api_key(self, spec: ModelSpec) -> str:
        if not (key := resolve_api_key(self.name, explicit=self._explicit_api_key, home=self.home, extra_env_vars=spec.env_vars)):
            hint = spec.env_vars[0] if spec.env_vars else f"{self.name.upper()}_API_KEY"
            raise ProviderRequestError(f"{self.name} API key not found. Export `{hint}` or add `{self.name}` to ~/.btr/auth.json.")
        return key

    def set_model(self, model: str | None) -> None:
        self.model = model
        self._current_spec()

    def _headers(self, api_key: str, session_header: str) -> dict[str, str]:
        h = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "Accept": "text/event-stream"}
        if sid := _extract_session_id(session_header):
            h["X-Session-ID"] = sid
        return h

    async def _stream_responses_api(self, items: Sequence[TranscriptItem | dict[str, Any]], *, spec: ModelSpec, api_key: str, session_header: str) -> AsyncIterator[StreamStepItem]:
        body = build_openai_responses_body(items, spec=spec, session_header=session_header, shell_name=self.shell_name, prompt_text=self.prompt_text, reasoning_effort=self.reasoning_effort, attachment_cache=self._attachment_cache)
        text_parts: list[str] = []
        thought_parts: list[str] = []
        tc_slots: dict[int, dict[str, Any]] = {}
        item_to_slot: dict[str, int] = {}
        last_usage: dict[str, Any] = {}
        resolved_model, finish_reason, saw_any = spec.id, "", False

        async for chunk in self._post_sse(f"{spec.base_url.rstrip('/')}/responses", headers=self._headers(api_key, session_header), body=body, api_key=api_key, provider_label=self.name):
            saw_any = True
            ev = str(chunk.get("type") or "")
            if ev == "error" or chunk.get("error"):
                raise classify_sse_error(chunk.get("error") or chunk, provider_label=self.name, secret=api_key)
            if ev == "response.failed":
                err = chunk["response"].get("error") if isinstance(chunk.get("response"), Mapping) else None
                raise classify_sse_error(err or chunk, provider_label=self.name, secret=api_key)
            if ev == "response.output_text.delta" and isinstance(d := chunk.get("delta"), str) and d:
                text_parts.append(d)
                yield TextDeltaEvent(text=d)
            elif ev in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta") and isinstance(d := chunk.get("delta"), str) and d:
                thought_parts.append(d)
                yield ThoughtDeltaEvent(text=d)
            elif ev == "response.output_item.added" and isinstance(it := chunk.get("item"), Mapping) and it.get("type") == "function_call":
                oi = int(chunk.get("output_index") or len(tc_slots))
                slot = tc_slots.setdefault(oi, {"id": str(it.get("call_id") or it.get("id") or ""), "name": str(it.get("name") or "shell"), "arguments": str(it.get("arguments") or "")})
                if isinstance(iid := it.get("id"), str) and iid:
                    item_to_slot[iid] = oi
                if it.get("call_id"):
                    slot["id"] = str(it["call_id"])
                if it.get("name"):
                    slot["name"] = str(it["name"])
            elif ev in ("response.function_call_arguments.delta", "response.function_call_arguments.done"):
                raw_iid = chunk.get("item_id")
                oi = item_to_slot[raw_iid] if isinstance(raw_iid, str) and raw_iid in item_to_slot else int(chunk.get("output_index") or 0)
                slot = tc_slots.setdefault(oi, {"id": "", "name": "shell", "arguments": ""})
                if ev.endswith(".delta") and isinstance(d := chunk.get("delta"), str) and d:
                    slot["arguments"] += d
                elif ev.endswith(".done") and isinstance(fa := chunk.get("arguments"), str) and fa and not slot["arguments"]:
                    slot["arguments"] = fa
            elif ev in ("response.completed", "response.incomplete") and isinstance(ro := chunk.get("response"), Mapping):
                if ro.get("model"):
                    resolved_model = str(ro["model"])
                if isinstance(ru := ro.get("usage"), Mapping):
                    last_usage = dict(ru)
                if isinstance(inc := ro.get("incomplete_details"), Mapping):
                    r = str(inc.get("reason") or "").strip().lower()
                    finish_reason = "length" if r == "max_output_tokens" else (r or finish_reason)
                elif ev == "response.incomplete":
                    finish_reason = "length"
                if not text_parts and not tc_slots and isinstance(ro.get("output"), list):
                    for oi, oit in enumerate(ro["output"]):
                        if not isinstance(oit, Mapping):
                            continue
                        if oit.get("type") == "function_call":
                            tc_slots[oi] = {"id": str(oit.get("call_id") or oit.get("id") or ""), "name": str(oit.get("name") or "shell"), "arguments": str(oit.get("arguments") or "")}
                        elif oit.get("type") == "message" and isinstance(oit.get("content"), list):
                            for part in oit["content"]:
                                if isinstance(part, Mapping) and part.get("type") == "output_text" and isinstance(t := part.get("text"), str) and t:
                                    text_parts.append(t)
                                    yield TextDeltaEvent(text=t)

        if not saw_any:
            raise ProviderTransientError(f"{self.name} Responses SSE stream ended without any response chunks")
        tool_calls, text = _finalize_streamed_tool_calls(tc_slots), "".join(text_parts)
        if finish_reason.lower() == "content_filter" and not text.strip() and not tool_calls:
            raise ProviderRequestError(f"{self.name} response blocked by content_filter")
        yield TurnResult(
            text=text, tool_calls=tool_calls, usage=_parse_usage(last_usage, responses_api=True),
            thoughts="".join(thought_parts).strip(), model=resolved_model, finish_reason=finish_reason,
            raw={"usage": dict(last_usage), "api": "openai-responses", **({"finish_reason": finish_reason} if finish_reason else {})},
        )

    async def stream_step(self, items: Sequence[TranscriptItem | dict[str, Any]], *, session_header: str, reset: bool = False) -> AsyncIterator[StreamStepItem]:
        _ = reset
        spec = self._current_spec()
        api_key = self._resolve_api_key(spec)
        if not spec.base_url:
            raise ProviderRequestError(f"No base_url configured for provider {self.name!r}")
        if not spec.id:
            raise ProviderRequestError(f"No model configured for provider {self.name!r}")
        if (self._explicit_api or spec.api) == "openai-responses":
            async for ev in self._stream_responses_api(items, spec=spec, api_key=api_key, session_header=session_header):
                yield ev
            return

        body = build_openai_request_body(items, spec=spec, session_header=session_header, shell_name=self.shell_name, prompt_text=self.prompt_text, reasoning_effort=self.reasoning_effort, attachment_cache=self._attachment_cache)
        text_parts: list[str] = []
        thought_parts: list[str] = []
        tc_slots: dict[int, dict[str, Any]] = {}
        last_usage: dict[str, Any] = {}
        resolved_model, finish_reason, saw_any = spec.id, "", False

        async for chunk in self._post_sse(f"{spec.base_url.rstrip('/')}/chat/completions", headers=self._headers(api_key, session_header), body=body, api_key=api_key, provider_label=self.name):
            saw_any = True
            if chunk.get("error"):
                raise classify_sse_error(chunk["error"], provider_label=self.name, secret=api_key)
            if chunk.get("model"):
                resolved_model = str(chunk["model"])
            if isinstance(ru := chunk.get("usage"), Mapping):
                last_usage = dict(ru)
            choices = chunk.get("choices")
            if not (isinstance(choices, list) and choices and isinstance(first := choices[0], Mapping)):
                continue
            if isinstance(raw_fr := first.get("finish_reason"), str) and raw_fr:
                finish_reason = raw_fr
            if not isinstance(delta := first.get("delta"), Mapping):
                continue
            for rkey in ("reasoning_content", "reasoning"):
                if isinstance(rval := delta.get(rkey), str) and rval:
                    thought_parts.append(rval)
                    yield ThoughtDeltaEvent(text=rval)
                    break
            if isinstance(cval := delta.get("content"), str) and cval:
                text_parts.append(cval)
                yield TextDeltaEvent(text=cval)
            for raw_tc in (delta["tool_calls"] if isinstance(delta.get("tool_calls"), list) else ()):
                if not isinstance(raw_tc, Mapping):
                    continue
                raw_idx = raw_tc.get("index", 0)
                idx = raw_idx if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) else 0
                slot = tc_slots.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                if isinstance(raw_tc.get("id"), str) and raw_tc["id"]:
                    slot["id"] = raw_tc["id"]
                if isinstance(fn := raw_tc.get("function"), Mapping):
                    if isinstance(fn.get("name"), str) and fn["name"]:
                        slot["name"] += fn["name"]
                    if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                        slot["arguments"] += fn["arguments"]

        if not saw_any:
            raise ProviderTransientError(f"{self.name} SSE stream ended without any response chunks")
        tool_calls, text = _finalize_streamed_tool_calls(tc_slots), "".join(text_parts)
        if finish_reason.lower() == "content_filter" and not text.strip() and not tool_calls:
            raise ProviderRequestError(f"{self.name} response blocked by content_filter")
        yield TurnResult(
            text=text, tool_calls=tool_calls, usage=_parse_usage(last_usage, responses_api=False),
            thoughts="".join(thought_parts).strip(), model=resolved_model, finish_reason=finish_reason,
            raw={"usage": dict(last_usage), **({"finish_reason": finish_reason} if finish_reason else {})},
        )
