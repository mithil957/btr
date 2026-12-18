"""Typed harness event sum type yielded by `TurnEngine` and consumed by CLI/REPL/benchmarks."""
from __future__ import annotations

from dataclasses import dataclass, field

from .types import ToolCall, Usage


@dataclass(slots=True, frozen=True, kw_only=True)
class ModelCallEvent:
    turn: int
    reset: bool


@dataclass(slots=True, frozen=True, kw_only=True)
class ThoughtEvent:
    text: str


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


@dataclass(slots=True, frozen=True, kw_only=True)
class TranscriptRollbackEvent:
    error: str


@dataclass(slots=True, frozen=True, kw_only=True)
class TurnDoneEvent:
    turn: int
    meter: str
    tool_calls: int
    usage: Usage = field(default_factory=Usage)


type HarnessEvent = (
    ModelCallEvent
    | ThoughtEvent
    | ProgressEvent
    | ToolStartEvent
    | ToolEndEvent
    | TranscriptEditEvent
    | TranscriptEditErrorEvent
    | TranscriptRollbackEvent
    | TurnDoneEvent
)
