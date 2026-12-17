"""Cross-platform shell execution interface with POSIX bash and PowerShell implementations."""
from __future__ import annotations

import base64
import fnmatch
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .toolbox import tool_bin_dirs

DEFAULT_SECRET_PATTERNS = ("*KEY*", "*SECRET*", "*TOKEN*")
MAX_READ_BYTES = 4_000_000
_PWSH_MAX_ENCODED_CHARS = 12_000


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
    env["BTR_PYTHON"] = sys.executable
    env["BTR_HOME"] = str(home)
    env["BTR_MEMORY_DB"] = str(memory_db)
    env["BTR_SESSION_DIR"] = str(session_dir)
    return env


def _finalize_shell_output(
    *,
    out_file: Path,
    prefix: str,
    rc: int,
    dur: float,
    killed: bool,
    timeout_s: int,
    max_chars: int,
) -> ShellResult:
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

    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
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


def _wait_with_timeout(
    proc: subprocess.Popen[bytes],
    *,
    t0: float,
    timeout_s: int,
    cancel_event: threading.Event | None,
    kill_fn: Callable[[subprocess.Popen[bytes]], None],
) -> tuple[int, bool]:
    deadline = t0 + max(1, int(timeout_s))
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                kill_fn(proc)
                proc.wait()
                raise KeyboardInterrupt("cancelled")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                kill_fn(proc)
                rc = proc.wait()
                return rc, True
            try:
                rc = proc.wait(timeout=min(remaining, 0.2))
                return rc, False
            except subprocess.TimeoutExpired:
                continue
    except KeyboardInterrupt:
        kill_fn(proc)
        proc.wait()
        raise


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

    def kill_proc(self, proc: subprocess.Popen[bytes]) -> None:
        try:
            proc.kill()
        except OSError:
            pass


class PosixBashExecutor(ShellExecutor):
    """Runs commands via `bash -lc` in an isolated process group, spilling full output to disk."""

    shell_name = "bash -lc"

    def __init__(self, bash_path: str | None = None) -> None:
        self.bash_path = bash_path or shutil.which("bash") or shutil.which("sh") or "/bin/bash"

    @staticmethod
    def _kill_group(proc: subprocess.Popen[bytes]) -> None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError, AttributeError):
            try:
                proc.kill()
            except OSError:
                pass

    def kill_proc(self, proc: subprocess.Popen[bytes]) -> None:
        self._kill_group(proc)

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
        prefix = f"$ {command}\n"

        with out_file.open("wb") as f:
            f.write(prefix.encode("utf-8", errors="replace"))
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
                rc, killed = _wait_with_timeout(
                    proc,
                    t0=t0,
                    timeout_s=timeout_s,
                    cancel_event=cancel_event,
                    kill_fn=self._kill_group,
                )
            finally:
                if on_proc:
                    on_proc(None)

        dur = time.monotonic() - t0
        return _finalize_shell_output(
            out_file=out_file,
            prefix=prefix,
            rc=rc,
            dur=dur,
            killed=killed,
            timeout_s=timeout_s,
            max_chars=max_chars,
        )


class PowerShellExecutor(ShellExecutor):
    """Runs commands via `pwsh` (falling back to `powershell`) with UTF-8 output and process-tree kill."""

    shell_name = "pwsh"

    def __init__(self, pwsh_path: str | None = None) -> None:
        resolved = pwsh_path or shutil.which("pwsh") or shutil.which("powershell") or "pwsh"
        self.pwsh_path = resolved
        base = Path(resolved).stem.lower()
        self.shell_name = "pwsh" if "pwsh" in base else "powershell"

    @staticmethod
    def _kill_tree(proc: subprocess.Popen[bytes]) -> None:
        if os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                    timeout=5,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                pass
            try:
                if proc.poll() is None:
                    proc.kill()
            except OSError:
                pass
        else:
            PosixBashExecutor._kill_group(proc)

    def kill_proc(self, proc: subprocess.Popen[bytes]) -> None:
        self._kill_tree(proc)

    @staticmethod
    def _wrap_script(command: str) -> str:
        return (
            "$ErrorActionPreference = 'Continue'\n"
            "$ProgressPreference = 'SilentlyContinue'\n"
            "[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false\n"
            "$OutputEncoding = New-Object System.Text.UTF8Encoding $false\n"
            "if ($env:BTR_TOOL_PATH) { $env:PATH = \"$env:BTR_TOOL_PATH;$env:PATH\" }\n"
            "$global:LASTEXITCODE = 0\n"
            f"{command}\n"
            "if (-not $?) {\n"
            "  if ($LASTEXITCODE -is [int] -and $LASTEXITCODE -ne 0) { exit $LASTEXITCODE }\n"
            "  exit 1\n"
            "}\n"
        )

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
        prefix = f"PS> {command}\n"

        wrapped = self._wrap_script(command)
        encoded = base64.b64encode(wrapped.encode("utf-16le")).decode("ascii")
        temp_script: Path | None = None
        if len(encoded) <= _PWSH_MAX_ENCODED_CHARS:
            cmd = [
                self.pwsh_path,
                "-NoProfile",
                "-NonInteractive",
                "-OutputFormat",
                "Text",
                "-EncodedCommand",
                encoded,
            ]
        else:
            temp_script = out_file.parent / f".btr_cmd_{uuid.uuid4().hex[:8]}.ps1"
            temp_script.write_text(wrapped, encoding="utf-8-sig")
            cmd = [
                self.pwsh_path,
                "-NoProfile",
                "-NonInteractive",
                "-OutputFormat",
                "Text",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(temp_script),
            ]

        popen_kwargs: dict[str, object] = {}
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["start_new_session"] = True

        try:
            with out_file.open("wb") as f:
                f.write(prefix.encode("utf-8", errors="replace"))
                f.flush()

                proc = subprocess.Popen(
                    cmd,
                    cwd=str(cwd),
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    env=env,
                    **popen_kwargs,
                )
                if on_proc:
                    on_proc(proc)
                try:
                    rc, killed = _wait_with_timeout(
                        proc,
                        t0=t0,
                        timeout_s=timeout_s,
                        cancel_event=cancel_event,
                        kill_fn=self._kill_tree,
                    )
                finally:
                    if on_proc:
                        on_proc(None)
        finally:
            if temp_script is not None:
                try:
                    temp_script.unlink(missing_ok=True)
                except OSError:
                    pass

        dur = time.monotonic() - t0
        return _finalize_shell_output(
            out_file=out_file,
            prefix=prefix,
            rc=rc,
            dur=dur,
            killed=killed,
            timeout_s=timeout_s,
            max_chars=max_chars,
        )


def default_shell_executor(shell_pref: str | None = None) -> ShellExecutor:
    """Instantiate the appropriate ShellExecutor from config/CLI preference."""
    pref = (shell_pref or "auto").strip().lower()
    if pref in ("bash", "sh", "posix"):
        return PosixBashExecutor()
    if pref == "pwsh":
        return PowerShellExecutor(shutil.which("pwsh") or "pwsh")
    if pref == "powershell":
        return PowerShellExecutor(shutil.which("powershell") or "powershell")
    if pref != "auto":
        raise ValueError(f"Unknown shell {shell_pref!r} (expected: auto, bash, pwsh, powershell)")
    if os.name == "nt":
        return PowerShellExecutor()
    return PosixBashExecutor()
