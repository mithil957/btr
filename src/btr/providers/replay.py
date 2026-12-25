"""Deterministic offline `ReplayProvider` for replaying recorded AGY / Copilot / structured JSONL fixtures."""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..types import ToolCall, TranscriptItem, TurnResult, Usage
from .agy import extract_usage_from_steps, parse_action_payload
from .base import Provider, classify_provider_error, extract_action_dict, parse_action_dict

__all__ = ["ReplayCallRecord", "ReplayProvider"]


@dataclass(slots=True, frozen=True, kw_only=True)
class ReplayCallRecord:
    turn_index: int
    reset: bool
    model: str | None
    session_header: str
    item_count: int
    delta_count: int
    items: tuple[TranscriptItem | dict[str, Any], ...]
    delta_items: tuple[TranscriptItem | dict[str, Any], ...]


def _parse_usage(raw: Any) -> Usage:
    if not isinstance(raw, Mapping):
        return Usage()
    return Usage(**{k: int(raw.get(k) or 0) for k in ("input_tokens", "cached_tokens", "output_tokens", "thinking_tokens")})


def _decode_fixture_entry(obj: Mapping[str, Any]) -> TurnResult | Exception:
    kind = str(obj.get("kind") or "turn").strip().lower()
    if kind == "error":
        return classify_provider_error(str(obj.get("detail") or "simulated replay error"), timed_out=bool(obj.get("timed_out", False)), stream_eof=bool(obj.get("stream_eof", False)))
    if kind == "agy_turn":
        resp_dict = dict(r) if isinstance(r := obj.get("response"), Mapping) else {}
        text, calls = parse_action_payload(resp_dict)
        steps = [dict(s) for s in rs if isinstance(s, Mapping)] if isinstance(rs := obj.get("steps"), list) else []
        usage, thoughts, step_model = extract_usage_from_steps(steps)
        return TurnResult(text=text, tool_calls=calls, usage=usage, thoughts=thoughts, model=str(obj.get("model") or resp_dict.get("model") or step_model or ""), provider_session_id=str(obj.get("conversation_id") or resp_dict.get("conversation_id") or ""), raw=resp_dict)
    if kind == "copilot_turn":
        raw_text = str(obj.get("raw_text") or "")
        text, calls = parse_action_dict(p) if (p := extract_action_dict(raw_text)) is not None else (raw_text.strip(), [])
        return TurnResult(text=text, tool_calls=calls, usage=_parse_usage(obj.get("usage")), thoughts=str(obj.get("thoughts") or ""), model=str(obj.get("model") or ""), provider_session_id=str(obj.get("session_id") or ""), raw={"raw_text": raw_text})
    calls = [ToolCall.from_dict(c) for c in (obj.get("tool_calls") or ()) if isinstance(c, Mapping)]
    return TurnResult(text=str(obj.get("text") or ""), tool_calls=calls, usage=_parse_usage(obj.get("usage")), thoughts=str(obj.get("thoughts") or ""), model=str(obj.get("model") or ""), provider_session_id=str(obj.get("provider_session_id") or ""))


class ReplayProvider(Provider):
    """Deterministic `Provider` replaying recorded JSONL turns or scripted outcomes with zero network I/O."""

    name = "replay"

    def __init__(self, outcomes: Sequence[TurnResult | Exception], *, model: str | None = None, name: str = "replay") -> None:
        self.name, self.model = name, model
        self._outcomes: list[TurnResult | Exception] = list(outcomes)
        self._synced_len = self.closed_count = self.cleanup_count = self.cancelled_count = 0
        self.calls: list[ReplayCallRecord] = []

    @classmethod
    def from_jsonl(cls, path: Path | str, *, model: str | None = None, name: str = "replay") -> ReplayProvider:
        p = Path(path)
        outcomes: list[TurnResult | Exception] = []
        for lineno, raw_line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if not (line := raw_line.strip()) or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"Invalid JSON in replay fixture {p}:{lineno}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object in replay fixture {p}:{lineno}")
            outcomes.append(_decode_fixture_entry(obj))
        return cls(outcomes, model=model, name=name)

    def set_model(self, model: str | None) -> None:
        super().set_model(model)
        self._synced_len = 0

    def mark_synced(self, item_count: int) -> None:
        self._synced_len = item_count

    async def step(self, items: Sequence[TranscriptItem | dict[str, Any]], *, session_header: str, reset: bool = False) -> TurnResult:
        all_items = tuple(items)
        if reset:
            self._synced_len = 0
        delta = all_items[self._synced_len :]
        self.calls.append(ReplayCallRecord(turn_index=len(self.calls) + 1, reset=reset, model=self.model, session_header=session_header, item_count=len(all_items), delta_count=len(delta), items=all_items, delta_items=delta))
        if not self._outcomes:
            raise RuntimeError("ReplayProvider exhausted all scripted outcomes")
        nxt = self._outcomes.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    def cancel(self) -> None:
        self.cancelled_count += 1

    async def close(self) -> None:
        self.closed_count += 1
        self._synced_len = 0

    async def cleanup(self) -> None:
        self.cleanup_count += 1
        await self.close()
