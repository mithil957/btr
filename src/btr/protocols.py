"""Structural async `typing.Protocol` contracts for pluggable providers and shell executors."""
from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .events import TextDeltaEvent, ThoughtDeltaEvent
from .types import ShellContextPaths, ShellResult, TranscriptItem, TurnResult

type StreamStepItem = TextDeltaEvent | ThoughtDeltaEvent | TurnResult


@runtime_checkable
class Provider(Protocol):
    """Async model backend contract consumed by the harness loop."""

    name: str
    model: str | None

    def set_model(self, model: str | None) -> None:
        """Update the active model slug (forcing a reset on the next step)."""
        ...

    def mark_synced(self, item_count: int) -> None:
        """Record the transcript item index already synced with the backend session."""
        ...

    async def step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        """Execute one model turn asynchronously and return parsed text, tool calls, and usage."""
        ...

    def cancel(self) -> None:
        """Best-effort immediate abort of an in-flight model call."""
        ...

    async def close(self) -> None:
        """Release persistent subprocesses, tasks, or connections."""
        ...

    async def cleanup(self) -> None:
        """Clean up ephemeral backend state when a session ends."""
        ...


@runtime_checkable
class StreamingProvider(Provider, Protocol):
    """Optional extension for providers that stream incremental text/thought deltas before yielding `TurnResult`."""

    def stream_step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> AsyncIterator[StreamStepItem]:
        """Yield incremental `ThoughtDeltaEvent` / `TextDeltaEvent` chunks ending with the final `TurnResult`."""
        ...


@runtime_checkable
class ShellExecutor(Protocol):
    """Async shell execution contract with host<->guest path mapping support."""

    shell_name: str

    def validate(self) -> None:
        """Verify the underlying shell binary or runtime is available."""
        ...

    def map_path(self, host_path: Path) -> str:
        """Map a host path to the path visible inside the executed shell."""
        ...

    def context_paths(
        self,
        *,
        workdir: Path,
        session_dir: Path,
        memory_db: Path,
        transcript_path: Path | None = None,
    ) -> ShellContextPaths:
        """Return shell-visible paths advertised in `[SESSION CONTEXT]`."""
        ...

    async def run(
        self,
        command: str,
        *,
        cwd: Path,
        timeout_s: int,
        out_file: Path,
        env: dict[str, str],
        max_chars: int = 40_000,
    ) -> ShellResult:
        """Run *command* asynchronously in *cwd*, spilling combined output to *out_file*."""
        ...

    def cancel(self) -> None:
        """Best-effort immediate termination of any active shell subprocess."""
        ...
