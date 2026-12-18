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


class ShellNotFoundError(FileNotFoundError):
    """Raised when the requested shell executable cannot be found or executed."""


@dataclass(frozen=True, slots=True)
class ShellContextPaths:
    """Shell-visible paths advertised in `[SESSION CONTEXT]` (mapped by containerized shells)."""

    workdir: str
    session_dir: str
    transcript_path: str
    memory_db: str


@dataclass
class ShellResult:
    exit_code: int
    duration_s: float
    killed: bool
    output_path: str
    shown_output: str
    full_text: str
    full_chars: int


def _resolve_shell_binary(binary: str) -> str | None:
    """Resolve *binary* to an executable path, or return None if missing/non-executable."""
    if not binary:
        return None
    has_sep = os.path.sep in binary or (os.altsep is not None and os.altsep in binary)
    if has_sep or Path(binary).is_absolute():
        p = Path(binary)
        if not p.is_file():
            return None
        if os.name != "nt" and not os.access(p, os.X_OK):
            return None
        return str(p)
    return shutil.which(binary)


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
    display_output_path: str | None = None,
) -> ShellResult:
    shown_path = display_output_path or str(out_file)
    size = out_file.stat().st_size
    prefix_bytes = prefix.encode("utf-8", errors="replace")
    with out_file.open("rb") as f:
        head_check = f.read(len(prefix_bytes))
        if head_check == prefix_bytes:
            body_offset = len(prefix_bytes)
        else:
            body_offset = 0
            f.seek(0)
        body_size = max(0, size - body_offset)
        if body_size <= MAX_READ_BYTES:
            raw = f.read()
        else:
            half = MAX_READ_BYTES // 2
            raw = (
                f.read(half)
                + f"\n…[{body_size - MAX_READ_BYTES} bytes omitted here; full output: {shown_path}]…\n".encode("utf-8")
            )
            f.seek(size - half)
            raw += f.read()

    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")

    shown = truncate_middle(text, max_chars, shown_path)
    tail = f"[killed after {timeout_s}s timeout]" if killed else f"[exit {rc}, {dur:.1f}s]"
    formatted = (shown.rstrip("\n") + "\n" if shown.strip() else "") + tail
    return ShellResult(
        exit_code=rc,
        duration_s=dur,
        killed=killed,
        output_path=shown_path,
        shown_output=formatted,
        full_text=text,
        full_chars=len(text),
    )


def _failed_launch_result(
    *,
    out_file: Path,
    prefix: str,
    exc: OSError,
    dur: float,
    display_output_path: str | None = None,
) -> ShellResult:
    """Record a subprocess launch OSError to *out_file* and return a clean exit_code=-1 ShellResult."""
    shown_path = display_output_path or str(out_file)
    msg = f"shell: failed to execute command: {exc}"
    try:
        with out_file.open("wb") as f:
            f.write(prefix.encode("utf-8", errors="replace"))
            f.write((msg + "\n").encode("utf-8", errors="replace"))
    except OSError:
        pass
    full_text = msg + "\n"
    return ShellResult(
        exit_code=-1,
        duration_s=dur,
        killed=False,
        output_path=shown_path,
        shown_output=f"{msg}\n[exit -1, {dur:.1f}s]",
        full_text=full_text,
        full_chars=len(full_text),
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

    def validate(self) -> None:
        """Validate that the configured shell backend is available before starting turns."""

    def map_path(self, host_path: Path) -> str:
        """Map a host filesystem path to the path visible inside this shell (pass-through locally)."""
        return str(host_path)

    def context_paths(
        self,
        *,
        workdir: Path,
        session_dir: Path,
        memory_db: Path,
        transcript_path: Path | None = None,
    ) -> ShellContextPaths:
        """Return the shell-visible paths advertised in `[SESSION CONTEXT]`."""
        tpath = transcript_path if transcript_path is not None else (session_dir / "transcript.json")
        return ShellContextPaths(
            workdir=self.map_path(workdir),
            session_dir=self.map_path(session_dir),
            transcript_path=self.map_path(tpath),
            memory_db=self.map_path(memory_db),
        )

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
    """Runs commands via non-login `bash -c` in an isolated process group, spilling full output to disk."""

    shell_name = "bash -c"

    def __init__(self, bash_path: str | None = None) -> None:
        self.bash_path = bash_path or shutil.which("bash") or shutil.which("sh") or "/bin/bash"
        base = Path(self.bash_path).name.lower()
        self.shell_name = "sh -c" if base == "sh" else "bash -c"

    def validate(self) -> None:
        if _resolve_shell_binary(self.bash_path) is None:
            raise ShellNotFoundError(
                f"POSIX shell executable not found or not executable: {self.bash_path!r}"
            )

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
        display_out = self.map_path(out_file)

        try:
            with out_file.open("wb") as f:
                f.write(prefix.encode("utf-8", errors="replace"))
                f.flush()

                proc = subprocess.Popen(
                    [self.bash_path, "-c", command],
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
        except OSError as exc:
            return _failed_launch_result(
                out_file=out_file,
                prefix=prefix,
                exc=exc,
                dur=time.monotonic() - t0,
                display_output_path=display_out,
            )

        dur = time.monotonic() - t0
        return _finalize_shell_output(
            out_file=out_file,
            prefix=prefix,
            rc=rc,
            dur=dur,
            killed=killed,
            timeout_s=timeout_s,
            max_chars=max_chars,
            display_output_path=display_out,
        )


class PowerShellExecutor(ShellExecutor):
    """Runs commands via `pwsh` (falling back to `powershell`) with UTF-8 output and process-tree kill."""

    shell_name = "pwsh"

    def __init__(self, pwsh_path: str | None = None) -> None:
        resolved = pwsh_path or shutil.which("pwsh") or shutil.which("powershell") or "pwsh"
        self.pwsh_path = resolved
        base = Path(resolved).stem.lower()
        self.shell_name = "pwsh" if "pwsh" in base else "powershell"

    def validate(self) -> None:
        if _resolve_shell_binary(self.pwsh_path) is None:
            raise ShellNotFoundError(
                f"PowerShell executable not found: {self.pwsh_path!r}. "
                "Install PowerShell (`pwsh`) or select another shell with `--shell`."
            )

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

        display_out = self.map_path(out_file)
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
        except OSError as exc:
            return _failed_launch_result(
                out_file=out_file,
                prefix=prefix,
                exc=exc,
                dur=time.monotonic() - t0,
                display_output_path=display_out,
            )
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
            display_output_path=display_out,
        )


def default_shell_executor(shell_pref: str | None = None) -> ShellExecutor:
    """Instantiate and validate the appropriate ShellExecutor from config/CLI preference."""
    pref = (shell_pref or "auto").strip().lower()
    if pref in ("bash", "sh", "posix"):
        executor: ShellExecutor = PosixBashExecutor()
    elif pref == "pwsh":
        executor = PowerShellExecutor(shutil.which("pwsh") or "pwsh")
    elif pref == "powershell":
        executor = PowerShellExecutor(shutil.which("powershell") or "powershell")
    elif pref == "auto":
        executor = PowerShellExecutor() if os.name == "nt" else PosixBashExecutor()
    else:
        raise ValueError(f"Unknown shell {shell_pref!r} (expected: auto, bash, pwsh, powershell)")
    executor.validate()
    return executor
