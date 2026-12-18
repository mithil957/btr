"""Structural `typing.Protocol` contracts for pluggable providers and shell executors."""
from __future__ import annotations

import subprocess
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .types import ShellContextPaths, ShellResult, TranscriptItem, TurnResult


@runtime_checkable
class Provider(Protocol):
    """Model backend contract consumed by the harness loop."""

    name: str
    model: str | None

    def set_model(self, model: str | None) -> None:
        """Update the active model slug (closing any warm backend session if needed)."""
        ...

    def mark_synced(self, item_count: int) -> None:
        """Record the transcript item index already synced with the backend session."""
        ...

    def step(
        self,
        items: Sequence[TranscriptItem | dict[str, Any]],
        *,
        session_header: str,
        reset: bool = False,
    ) -> TurnResult:
        """Execute one model turn and return parsed text, tool calls, and usage."""
        ...

    def cancel(self) -> None:
        """Best-effort abort of an in-flight model call."""
        ...

    def close(self) -> None:
        """Release persistent subprocesses or connections."""
        ...

    def cleanup(self) -> None:
        """Clean up ephemeral backend state when a session ends."""
        ...


@runtime_checkable
class ShellExecutor(Protocol):
    """Shell execution contract with host<->guest path mapping support."""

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

    def run(
        self,
        command: str,
        *,
        cwd: Path,
        timeout_s: int,
        out_file: Path,
        env: dict[str, str],
        max_chars: int = 40_000,
        cancel_event: threading.Event | None = None,
        on_proc: Callable[[subprocess.Popen[bytes] | None], None] | None = None,
    ) -> ShellResult:
        """Run *command* in *cwd*, spilling combined output to *out_file*."""
        ...

    def kill_proc(self, proc: subprocess.Popen[bytes]) -> None:
        """Terminate an active shell process (and its process group/tree)."""
        ...
