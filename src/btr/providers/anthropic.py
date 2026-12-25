"""Direct Anthropic Messages API (`/v1/messages`) async HTTP provider with SSE streaming, tools, thinking, vision/PDF, and cache_control."""
from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any, assert_never

from ..auth import resolve_api_key
from ..events import TextDeltaEvent, ThoughtDeltaEvent
from ..models import ModelSpec, resolve_model_spec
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

__all__ = ["ANTHROPIC_VERSION", "AnthropicHttpProvider", "build_anthropic_request_body"]

ANTHROPIC_VERSION = "2023-06-01"
_IMAGE_MIMES = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})
_THINKING_BUDGETS = {"minimal": 1024, "low": 2048, "medium": 8192, "high": 16384, "xhigh": 24576, "max": 32768}


def _encode_anthropic_attachment(att: Attachment, *, cache: dict[tuple[str, int, int], str] | None = None) -> dict[str, Any]:
    b64, err = read_attachment_base64(att, cache=cache)
    if err is not None or b64 is None:
        return {"type": "text", "text": err or f"[btr] failed to encode attachment {att.path}"}
    if att.mime_type == "application/pdf":
        return {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": b64}}
    if att.mime_type in _IMAGE_MIMES:
        return {"type": "image", "source": {"type": "base64", "media_type": att.mime_type, "data": b64}}
    return {"type": "text", "text": f"[btr] unsupported attachment mime_type {att.mime_type!r}: {att.path}"}


def _append_role_blocks(messages: list[dict[str, Any]], role: str, blocks: list[dict[str, Any]]) -> None:
    if not blocks:
        return
    if messages and messages[-1]["role"] == role and isinstance(messages[-1].get("content"), list):
        messages[-1]["content"].extend(blocks)
    else:
        messages.append({"role": role, "content": list(blocks)})


def _transcript_to_anthropic_messages(
    items: Sequence[TranscriptItem | Mapping[str, Any]],
    *,
    supports_vision: bool,
    thinking_blocks_by_key: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    attachment_cache: dict[tuple[str, int, int], str] | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
    messages: list[dict[str, Any]] = []
    fork_locs: list[tuple[int, int]] = []
    for idx, item in iter_transcript_items(items):
        match item:
            case UserItem(content=content):
                _append_role_blocks(messages, "user", [{"type": "text", "text": content if content.strip() else "(empty)"}])
            case AssistantItem(id=iid, content=content, tool_calls=calls):
                blocks: list[dict[str, Any]] = []
                if thinking_blocks_by_key and (saved := thinking_blocks_by_key.get(iid) or (thinking_blocks_by_key.get(calls[0].id) if calls else None)):
                    blocks.extend(dict(b) for b in saved)
                if content:
                    blocks.append({"type": "text", "text": content})
                for tc in calls:
                    inp: dict[str, Any] = {"command": tc.command, "description": tc.description, **({"timeout_s": tc.timeout_s} if tc.timeout_s is not None else {})}
                    blocks.append({"type": "tool_use", "id": tc.id or f"toolu_{uuid.uuid4().hex[:12]}", "name": tc.name or "shell", "input": inp})
                _append_role_blocks(messages, "assistant", blocks)
            case ToolResultItem(call_id=cid, command=cmd, exit_code=rc, output=out, attachments=atts):
                payload = json.dumps({"command": cmd, "exit_code": rc, "output": out}, ensure_ascii=False)
                if atts and supports_vision:
                    tr_content: str | list[dict[str, Any]] = [{"type": "text", "text": payload}, *(_encode_anthropic_attachment(a, cache=attachment_cache) for a in atts)]
                elif atts:
                    tr_content = f"{payload}\n[Attached media (model is text-only): {', '.join(f'{a.path} ({a.mime_type})' for a in atts)}]"
                else:
                    tr_content = payload
                _append_role_blocks(messages, "user", [{"type": "tool_result", "tool_use_id": cid or f"toolu_{idx}", "content": tr_content, **({"is_error": True} if rc != 0 else {})}])
            case HarnessNote(id=hid, content=content):
                if content.strip():
                    if hid.startswith("h_fork_") and messages and isinstance(lc := messages[-1].get("content"), list) and lc:
                        fork_locs.append((len(messages) - 1, len(lc) - 1))
                    _append_role_blocks(messages, "user", [{"type": "text", "text": content}])
            case CustomItem(role=role, data=data):
                rendered = data["content"] if isinstance(data.get("content"), str) else json.dumps(dict(data), ensure_ascii=False)
                _append_role_blocks(messages, "user", [{"type": "text", "text": f"[{role.upper()}]\n{rendered}"}])
            case _ as unreachable:
                assert_never(unreachable)
    if not messages:
        messages.append({"role": "user", "content": [{"type": "text", "text": "Continue."}]})
    elif messages[0]["role"] != "user":
        messages.insert(0, {"role": "user", "content": [{"type": "text", "text": "Continue."}]})
        fork_locs = [(mi + 1, bi) for mi, bi in fork_locs]
    return messages, fork_locs


def build_anthropic_request_body(
    items: Sequence[TranscriptItem | Mapping[str, Any]],
    *,
    spec: ModelSpec,
    session_header: str,
    shell_name: str = "bash -c",
    prompt_text: str | None = None,
    reasoning_effort: str | None = None,
    thinking_blocks_by_key: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    attachment_cache: dict[tuple[str, int, int], str] | None = None,
) -> dict[str, Any]:
    messages, fork_locs = _transcript_to_anthropic_messages(items, supports_vision=spec.supports_vision, thinking_blocks_by_key=thinking_blocks_by_key, attachment_cache=attachment_cache)
    if fork_locs:
        mi, bi = fork_locs[-1]
        if 0 <= mi < len(messages) and isinstance(c := messages[mi].get("content"), list) and 0 <= bi < len(c) and isinstance(b := c[bi], dict) and b.get("type") not in ("thinking", "redacted_thinking"):
            b["cache_control"] = {"type": "ephemeral"}
    if messages and isinstance(lc := messages[-1].get("content"), list):
        for blk in reversed(lc):
            if isinstance(blk, dict) and blk.get("type") not in ("thinking", "redacted_thinking"):
                blk["cache_control"] = {"type": "ephemeral"}
                break

    norm_eff = (reasoning_effort or "").strip().lower()
    thinking_cfg: dict[str, Any] | None = None
    max_tokens = min(spec.max_tokens if spec.max_tokens > 0 else 16384, 16384)
    if spec.reasoning and norm_eff in _THINKING_BUDGETS:
        budget = _THINKING_BUDGETS[norm_eff]
        if spec.max_tokens > 0:
            budget = min(budget, max(1024, spec.max_tokens - 1024))
            max_tokens = min(spec.max_tokens, max(budget + 4096, 8192))
        else:
            max_tokens = max(budget + 4096, 8192)
        thinking_cfg = {"type": "enabled", "budget_tokens": budget}

    full_system = build_system_prompt(prompt_text, session_header, shell_name=shell_name, supports_vision=spec.supports_vision)
    body: dict[str, Any] = {
        "model": spec.id, "max_tokens": max_tokens, "stream": True, "messages": messages,
        "system": [{"type": "text", "text": full_system, "cache_control": {"type": "ephemeral"}}],
        "tools": [{"name": "shell", "description": shell_tool_description(shell_name), "input_schema": shell_tool_parameters(shell_name), "cache_control": {"type": "ephemeral"}}],
    }
    if thinking_cfg is not None:
        body["thinking"] = thinking_cfg
    return body


def _messages_endpoint(base_url: str) -> str:
    clean = base_url.rstrip("/")
    return clean if clean.endswith("/v1/messages") else (f"{clean}/messages" if clean.endswith("/v1") else f"{clean}/v1/messages")


class AnthropicHttpProvider(HttpProviderBase):
    """Direct async Anthropic Messages API provider (`--provider anthropic`)."""

    name = "anthropic"

    def __init__(
        self, *, api_key: str | None = None, model: str | None = None, base_url: str | None = None,
        reasoning_effort: str | None = None, home: Path | None = None, shell_name: str = "bash -c",
        prompt_text: str | None = None, timeout_s: int = 600, transport: Any = None,
    ) -> None:
        self._init_http(api_key=api_key, model=model, base_url=base_url, reasoning_effort=reasoning_effort, home=home, shell_name=shell_name, prompt_text=prompt_text, timeout_s=timeout_s, transport=transport)
        self._thinking_blocks: dict[str, list[dict[str, Any]]] = {}
        self._spec = self._resolve_spec()

    def _resolve_spec(self) -> ModelSpec:
        self._spec = resolve_model_spec("anthropic", self.model, home=self.home, base_url=self._explicit_base_url)
        self.supports_vision = self._spec.supports_vision
        return self._spec

    @property
    def context_window(self) -> int:
        return self._spec.context_window

    def set_model(self, model: str | None) -> None:
        self.model = model
        self._resolve_spec()

    def _resolve_key(self, spec: ModelSpec) -> str:
        if not (key := resolve_api_key("anthropic", explicit=self._explicit_api_key, home=self.home, extra_env_vars=spec.env_vars)):
            raise ProviderRequestError('No API key found for provider \'anthropic\'. Set ANTHROPIC_API_KEY (or BTR_ANTHROPIC_API_KEY) or add `"anthropic"` to ~/.btr/auth.json.')
        return key

    async def stream_step(self, items: Sequence[TranscriptItem | dict[str, Any]], *, session_header: str, reset: bool = False) -> AsyncIterator[StreamStepItem]:
        spec = self._resolve_spec()
        api_key = self._resolve_key(spec)
        if reset:
            self._thinking_blocks.clear()
        body = build_anthropic_request_body(items, spec=spec, session_header=session_header, shell_name=self.shell_name, prompt_text=self.prompt_text, reasoning_effort=self.reasoning_effort, thinking_blocks_by_key=self._thinking_blocks, attachment_cache=self._attachment_cache)
        headers = {"x-api-key": api_key, "anthropic-version": ANTHROPIC_VERSION, "content-type": "application/json", "accept": "text/event-stream"}

        text_parts: list[str] = []
        thought_parts: list[str] = []
        blocks: dict[int, dict[str, Any]] = {}
        input_tok = cache_read_tok = cache_create_tok = output_tok = 0
        stop_reason, resolved_model, saw_any = "", spec.id, False

        async for chunk in self._post_sse(_messages_endpoint(spec.base_url), headers=headers, body=body, api_key=api_key, provider_label="Anthropic"):
            saw_any = True
            ev = str(chunk.get("type") or "")
            if ev == "error" or chunk.get("error"):
                raise classify_sse_error(chunk.get("error") or chunk, provider_label="Anthropic", secret=api_key)
            if ev == "message_start" and isinstance(m := chunk.get("message"), Mapping):
                if m.get("model"):
                    resolved_model = str(m["model"])
                if isinstance(u := m.get("usage"), Mapping):
                    input_tok, cache_read_tok, cache_create_tok = int(u.get("input_tokens") or 0), int(u.get("cache_read_input_tokens") or 0), int(u.get("cache_creation_input_tokens") or 0)
                    if u.get("output_tokens") is not None:
                        output_tok = max(output_tok, int(u.get("output_tokens") or 0))
            elif ev == "content_block_start" and isinstance(cb := chunk.get("content_block"), Mapping):
                idx, cbt = int(chunk.get("index") or 0), str(cb.get("type") or "")
                if cbt == "tool_use":
                    blocks[idx] = {"type": "tool_use", "id": str(cb.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"), "name": str(cb.get("name") or "shell"), "input_obj": dict(cb["input"]) if isinstance(cb.get("input"), Mapping) and cb["input"] else None, "input_json": ""}
                elif cbt == "thinking":
                    init_t = str(cb.get("thinking") or "")
                    blocks[idx] = {"type": "thinking", "thinking": init_t, "signature": str(cb.get("signature") or "")}
                    if init_t:
                        thought_parts.append(init_t)
                        yield ThoughtDeltaEvent(text=init_t)
                elif cbt == "redacted_thinking":
                    blocks[idx] = {"type": "redacted_thinking", "data": str(cb.get("data") or "")}
                elif cbt == "text":
                    init_txt = str(cb.get("text") or "")
                    blocks[idx] = {"type": "text", "text": init_txt}
                    if init_txt:
                        text_parts.append(init_txt)
                        yield TextDeltaEvent(text=init_txt)
            elif ev == "content_block_delta" and isinstance(delta := chunk.get("delta"), Mapping):
                idx, dt = int(chunk.get("index") or 0), str(delta.get("type") or "")
                if dt == "text_delta" and isinstance(txt := delta.get("text"), str) and txt:
                    text_parts.append(txt)
                    yield TextDeltaEvent(text=txt)
                elif dt == "thinking_delta" and isinstance(th := delta.get("thinking"), str) and th:
                    thought_parts.append(th)
                    slot = blocks.setdefault(idx, {"type": "thinking", "thinking": "", "signature": ""})
                    slot["thinking"] = str(slot.get("thinking") or "") + th
                    yield ThoughtDeltaEvent(text=th)
                elif dt == "signature_delta" and isinstance(sig := delta.get("signature"), str) and sig:
                    slot = blocks.setdefault(idx, {"type": "thinking", "thinking": "", "signature": ""})
                    slot["signature"] = str(slot.get("signature") or "") + sig
                elif dt == "input_json_delta" and isinstance(pj := delta.get("partial_json"), str) and pj:
                    slot = blocks.setdefault(idx, {"type": "tool_use", "id": "", "name": "shell", "input_obj": None, "input_json": ""})
                    slot["input_json"] = str(slot.get("input_json") or "") + pj
            elif ev == "message_delta":
                if isinstance(delta := chunk.get("delta"), Mapping) and isinstance(sr := delta.get("stop_reason"), str) and sr:
                    stop_reason = sr
                if isinstance(u := chunk.get("usage"), Mapping) and u.get("output_tokens") is not None:
                    output_tok = max(output_tok, int(u.get("output_tokens") or 0))

        if not saw_any:
            raise ProviderTransientError("Anthropic SSE stream ended without any response chunks")
        if stop_reason.lower() == "refusal":
            raise ProviderRequestError("Anthropic refused to complete the request (stop_reason=refusal)")

        tool_calls: list[ToolCall] = []
        saved_thinking: list[dict[str, Any]] = []
        for idx in sorted(blocks):
            blk, btype = blocks[idx], blocks[idx].get("type")
            if btype == "thinking" and blk.get("signature"):
                saved_thinking.append({"type": "thinking", "thinking": str(blk.get("thinking") or ""), "signature": str(blk["signature"])})
            elif btype == "redacted_thinking" and blk.get("data"):
                saved_thinking.append({"type": "redacted_thinking", "data": str(blk["data"])})
            elif btype == "tool_use":
                raw_json = str(blk.get("input_json") or "").strip()
                parsed_in: Mapping[str, Any] | None = None
                if raw_json:
                    try:
                        loaded = json.loads(raw_json)
                    except ValueError as exc:
                        raise ProviderTransientError(f"Malformed JSON in Anthropic tool_use input: {exc}") from exc
                    parsed_in = loaded if isinstance(loaded, Mapping) else None
                elif isinstance(blk.get("input_obj"), Mapping):
                    parsed_in = blk["input_obj"]
                if parsed_in and (cmd := str(parsed_in.get("command") or "").strip()):
                    tool_calls.append(ToolCall(id=str(blk.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"), name=str(blk.get("name") or "shell"), command=cmd, description=str(parsed_in.get("description") or cmd[:80]).strip(), timeout_s=parse_timeout_s(parsed_in.get("timeout_s"))))
        if saved_thinking and tool_calls:
            self._thinking_blocks[tool_calls[0].id] = saved_thinking

        total_in = input_tok + cache_read_tok + cache_create_tok
        yield TurnResult(
            text="".join(text_parts), tool_calls=tool_calls,
            usage=Usage(input_tokens=total_in, cached_tokens=cache_read_tok, output_tokens=output_tok, context_tokens=total_in),
            thoughts="".join(thought_parts).strip(), model=resolved_model, finish_reason=stop_reason,
            raw={"stop_reason": stop_reason, "usage": {"input_tokens": input_tok, "cache_read_input_tokens": cache_read_tok, "cache_creation_input_tokens": cache_create_tok, "output_tokens": output_tok}},
        )
