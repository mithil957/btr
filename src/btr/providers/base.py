"""Provider interface decoupling the FreeHand agent loop from specific CLI/API backends."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class ProviderError(RuntimeError):
    """Raised when a provider backend fails to return a valid turn response."""


@dataclass
class ToolCall:
    id: str
    name: str
    command: str
    description: str
    timeout_s: int | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "command": self.command,
            "description": self.description,
        }
        if self.timeout_s is not None:
            d["timeout_s"] = self.timeout_s
        return d


@dataclass
class Usage:
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0


@dataclass
class TurnResult:
    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    thoughts: str = ""
    model: str = ""
    provider_session_id: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


class Provider(ABC):
    name: str = "base"

    @abstractmethod
    def step(
        self,
        items: list[dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        """Execute one model turn and return parsed text, tool calls, and usage."""

    def cancel(self) -> None:
        """Best-effort abort of an in-flight model call."""

    def close(self) -> None:
        """Release persistent subprocesses or connections."""

    def cleanup(self) -> None:
        """Optional cleanup of ephemeral backend state when a session finishes."""
