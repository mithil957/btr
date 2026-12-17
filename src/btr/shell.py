"""Cross-platform shell execution interface with POSIX bash implementation and output spillover."""
from __future__ import annotations

import fnmatch
import os
import shutil
import signal
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .toolbox import tool_bin_dirs

DEFAULT_SECRET_PATTERNS = ("*KEY*", "*SECRET*", "*TOKEN*")
MAX_READ_BYTES = 4_000_000


@dataclass
class ShellResult:
    exit_code: int
    duration_s: float
    killed: bool
    output_path: str
    shown_output: str
    full_text: str
    full_chars: int


def truncate_middle(text: str, limit: int, full_path: str | None = None) -> str:
    """Truncate long outputs in the middle, preserving head + tail and pointing to full output file."""
    if limit <= 0 or len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    removed = len(text) - head - tail
    where = f"; full output: {full_path}" if full_path else ""
    return text[:head] + f"\n…[{removed} chars truncated{where}]…\n" + text[-tail:]


def build_shell_env(
    *,
    home: Path,
    memory_db: Path,
    session_dir: Path,
    scrub_secrets: bool = False,
    extra_bin_dirs: list[Path] | None = None,
) -> dict[str, str]:
    env = dict(os.environ)
    if scrub_secrets:
        pats = [p.upper() for p in DEFAULT_SECRET_PATTERNS]
        env = {k: v for k, v in env.items() if not any(fnmatch.fnmatchcase(k.upper(), p) for p in pats)}

    bins = list(tool_bin_dirs(home=home))
    if extra_bin_dirs:
        for d in extra_bin_dirs:
            if d not in bins:
                bins.append(d)
    existing_path = env.get("PATH", "")
    path_parts = [str(d) for d in bins] + ([existing_path] if existing_path else [])
    env["PATH"] = os.pathsep.join(path_parts)
    if bins:
        env["BTR_TOOL_PATH"] = os.pathsep.join(str(d) for d in bins)
    env["BTR_HOME"] = str(home)
    env["BTR_MEMORY_DB"] = str(memory_db)
    env["BTR_SESSION_DIR"] = str(session_dir)
    return env


class ShellExecutor(ABC):
    shell_name: str = "shell"

    @abstractmethod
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
    ) -> ShellResult: ...


class PosixBashExecutor(ShellExecutor):
    """Runs commands via `bash -lc` in an isolated process group, spilling full output to disk."""

    shell_name = "bash -lc"

    def __init__(self, bash_path: str | None = None) -> None:
        self.bash_path = bash_path or shutil.which("bash") or shutil.which("sh") or "/bin/bash"

    @staticmethod
    def _kill_group(proc: subprocess.Popen[bytes]) -> None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except OSError:
                pass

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
        cwd.mkdir(parents=True, exist_ok=True)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        killed = False
        rc = -1

        with out_file.open("wb") as f:
            header = f"$ {command}\n".encode("utf-8", errors="replace")
            f.write(header)
            f.flush()

            exec_cmd = f'PATH="$BTR_TOOL_PATH:$PATH"\n{command}' if env.get("BTR_TOOL_PATH") else command
            proc = subprocess.Popen(
                [self.bash_path, "-lc", exec_cmd],
                cwd=str(cwd),
                stdout=f,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                env=env,
            )
            if on_proc:
                on_proc(proc)
            try:
                deadline = t0 + max(1, int(timeout_s))
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        self._kill_group(proc)
                        proc.wait()
                        raise KeyboardInterrupt("cancelled")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        killed = True
                        self._kill_group(proc)
                        rc = proc.wait()
                        break
                    try:
                        rc = proc.wait(timeout=min(remaining, 0.2))
                        break
                    except subprocess.TimeoutExpired:
                        continue
            except KeyboardInterrupt:
                self._kill_group(proc)
                proc.wait()
                raise
            finally:
                if on_proc:
                    on_proc(None)

        dur = time.monotonic() - t0
        size = out_file.stat().st_size
        with out_file.open("rb") as f:
            if size <= MAX_READ_BYTES:
                raw = f.read()
            else:
                half = MAX_READ_BYTES // 2
                raw = (
                    f.read(half)
                    + f"\n…[{size - MAX_READ_BYTES} bytes omitted here; full output: {out_file}]…\n".encode("utf-8")
                )
                f.seek(size - half)
                raw += f.read()

        text = raw.decode("utf-8", errors="replace")
        prefix = f"$ {command}\n"
        if text.startswith(prefix):
            text = text[len(prefix):]

        shown = truncate_middle(text, max_chars, str(out_file))
        tail = f"[killed after {timeout_s}s timeout]" if killed else f"[exit {rc}, {dur:.1f}s]"
        formatted = (shown.rstrip("\n") + "\n" if shown.strip() else "") + tail
        return ShellResult(
            exit_code=rc,
            duration_s=dur,
            killed=killed,
            output_path=str(out_file),
            shown_output=formatted,
            full_text=text,
            full_chars=len(text),
        )
