"""Typed harness event sum type yielded by `TurnEngine` and consumed by CLI/REPL/benchmarks."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .types import ToolCall, Usage


@dataclass(slots=True, frozen=True, kw_only=True)
class ModelCallEvent:
    turn: int
    reset: bool


@dataclass(slots=True, frozen=True, kw_only=True)
class ThoughtDeltaEvent:
    text: str


@dataclass(slots=True, frozen=True, kw_only=True)
class ThoughtEvent:
    text: str


@dataclass(slots=True, frozen=True, kw_only=True)
class TextDeltaEvent:
    text: str


@dataclass(slots=True, frozen=True, kw_only=True)
class StreamResetEvent:
    reason: str


@dataclass(slots=True, frozen=True, kw_only=True)
class ProgressEvent:
    text: str


@dataclass(slots=True, frozen=True, kw_only=True)
class ToolStartEvent:
    index: int
    call: ToolCall
    output_path: str


@dataclass(slots=True, frozen=True, kw_only=True)
class ToolEndEvent:
    index: int
    call: ToolCall
    exit_code: int
    duration_s: float
    killed: bool
    output: str


@dataclass(slots=True, frozen=True, kw_only=True)
class TranscriptEditEvent:
    when: str
    items_before: int
    items_after: int
    tail_kept: int
    bytes_before: int
    bytes_after: int


@dataclass(slots=True, frozen=True, kw_only=True)
class TranscriptEditErrorEvent:
    when: str
    error: str
    rejected_path: str = ""


@dataclass(slots=True, frozen=True, kw_only=True)
class TranscriptRollbackEvent:
    error: str


@dataclass(slots=True, frozen=True, kw_only=True)
class TurnDoneEvent:
    turn: int
    meter: str
    tool_calls: int
    usage: Usage = field(default_factory=Usage)


@dataclass(slots=True, frozen=True, kw_only=True)
class RunFinishedEvent:
    status: Literal["done", "error", "stopped_max_turns"]
    response: str
    turns: int
    tool_calls: int
    transcript_edits: int


type HarnessEvent = (
    ModelCallEvent
    | ThoughtDeltaEvent
    | ThoughtEvent
    | TextDeltaEvent
    | StreamResetEvent
    | ProgressEvent
    | ToolStartEvent
    | ToolEndEvent
    | TranscriptEditEvent
    | TranscriptEditErrorEvent
    | TranscriptRollbackEvent
    | TurnDoneEvent
    | RunFinishedEvent
)
