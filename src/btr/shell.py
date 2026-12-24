"""Async cross-platform shell execution with POSIX bash and PowerShell implementations."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import fnmatch
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Mapping
from pathlib import Path

from .toolbox import tool_bin_dirs
from .types import ShellContextPaths, ShellResult

__all__ = [
    "DEFAULT_MAX_FORK_DEPTH",
    "DEFAULT_SECRET_PATTERNS",
    "MAX_READ_BYTES",
    "PosixBashExecutor",
    "PowerShellExecutor",
    "ShellExecutor",
    "ShellNotFoundError",
    "build_shell_env",
    "current_fork_depth",
    "default_shell_executor",
    "failed_launch_result",
    "finalize_shell_output",
    "kill_process_tree_async",
    "resolve_max_fork_depth",
    "truncate_middle",
    "wait_proc_with_timeout",
]

DEFAULT_SECRET_PATTERNS = ("*KEY*", "*SECRET*", "*TOKEN*")
DEFAULT_MAX_FORK_DEPTH = 3
MAX_READ_BYTES = 4_000_000
_PWSH_MAX_ENCODED_CHARS = 12_000


class ShellNotFoundError(FileNotFoundError):
    """Raised when the requested shell executable cannot be found or executed."""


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


def current_fork_depth(env: Mapping[str, str] | None = None) -> int:
    """Return the current non-negative `BTR_DEPTH` nesting level (default `0`)."""
    src = os.environ if env is None else env
    raw = (src.get("BTR_DEPTH") or "").strip()
    if not raw:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def resolve_max_fork_depth(
    override: int | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> int:
    """Resolve the active maximum nested fork depth from override, `$BTR_MAX_DEPTH`, or default."""
    if override is not None:
        if override < 0:
            raise ValueError(f"max_depth must be >= 0, got {override}")
        return override
    src = os.environ if env is None else env
    raw = (src.get("BTR_MAX_DEPTH") or "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 0:
                return val
        except ValueError:
            pass
    return DEFAULT_MAX_FORK_DEPTH


def build_shell_env(
    *,
    home: Path,
    memory_db: Path,
    session_dir: Path,
    session_id: str | None = None,
    transcript_path: Path | None = None,
    parent_session_id: str | None = None,
    fork_depth: int | None = None,
    max_fork_depth: int | None = None,
    scrub_secrets: bool = False,
    extra_bin_dirs: list[Path] | None = None,
    extra_env: Mapping[str, str] | None = None,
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
    env["BTR_SESSION_ID"] = session_id if session_id is not None else session_dir.name
    env["BTR_TRANSCRIPT"] = str(transcript_path if transcript_path is not None else session_dir / "transcript.json")
    if parent_session_id is not None:
        if parent_session_id:
            env["BTR_PARENT_SESSION_ID"] = parent_session_id
        else:
            env.pop("BTR_PARENT_SESSION_ID", None)
    effective_depth = current_fork_depth(env) if fork_depth is None else max(0, int(fork_depth))
    env["BTR_DEPTH"] = str(effective_depth)
    if max_fork_depth is not None:
        env["BTR_MAX_DEPTH"] = str(max(0, int(max_fork_depth)))
    if extra_env:
        env.update(extra_env)
    return env


def finalize_shell_output(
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
    tail = f"[killed after {timeout_s}s timeout]" if killed else f"[exit {rc}, {dur:.1f}s]"
    try:
        if not out_file.is_file():
            raise FileNotFoundError(f"output file missing: {out_file}")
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
                    + f"\n…[{body_size - MAX_READ_BYTES} bytes omitted here; full output: {shown_path}]…\n".encode()
                )
                f.seek(size - half)
                raw += f.read()
    except OSError as exc:
        note = f"[btr] shell output file could not be read ({exc})"
        return ShellResult(
            exit_code=rc,
            duration_s=dur,
            killed=killed,
            output_path=shown_path,
            shown_output=f"{note}\n{tail}",
            full_text=note + "\n",
            full_chars=len(note) + 1,
        )

    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")

    shown = truncate_middle(text, max_chars, shown_path)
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


def failed_launch_result(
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


def _kill_proc_now(proc: asyncio.subprocess.Process) -> None:
    """Best-effort synchronous process-group / process termination."""
    if proc.returncode is not None:
        return
    if sys.platform != "win32":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    with contextlib.suppress(ProcessLookupError, OSError):
        proc.kill()


async def kill_process_tree_async(proc: asyncio.subprocess.Process) -> int:
    """Terminate *proc* (and its entire process group/tree) asynchronously and reap it."""
    if proc.returncode is not None:
        return proc.returncode
    if sys.platform == "win32":
        with contextlib.suppress(OSError, TimeoutError):
            tk = await asyncio.create_subprocess_exec(
                "taskkill",
                "/T",
                "/F",
                "/PID",
                str(proc.pid),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                stdin=asyncio.subprocess.DEVNULL,
            )
            async with asyncio.timeout(5):
                await tk.wait()
        with contextlib.suppress(ProcessLookupError, OSError):
            if proc.returncode is None:
                proc.kill()
    else:
        _kill_proc_now(proc)
    with contextlib.suppress(OSError):
        return await proc.wait()
    return proc.returncode if proc.returncode is not None else -1


async def wait_proc_with_timeout(
    proc: asyncio.subprocess.Process,
    *,
    timeout_s: int,
) -> tuple[int, bool]:
    """Wait for *proc* with `asyncio.timeout`; kills process tree cleanly on timeout or cancellation."""
    try:
        async with asyncio.timeout(max(1, int(timeout_s))):
            rc = await proc.wait()
            return rc, False
    except TimeoutError:
        rc = await kill_process_tree_async(proc)
        return rc, True
    except asyncio.CancelledError:
        await kill_process_tree_async(proc)
        raise


class ShellExecutor:
    """Base async shell executor providing pass-through path mapping and default hooks."""

    shell_name: str = "shell"

    def __init__(self) -> None:
        self._active_proc: asyncio.subprocess.Process | None = None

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
        raise NotImplementedError

    def cancel(self) -> None:
        proc = self._active_proc
        if proc is not None:
            _kill_proc_now(proc)


class PosixBashExecutor(ShellExecutor):
    """Runs commands via non-login `bash -c` in an isolated process group, spilling full output to disk."""

    shell_name = "bash -c"

    def __init__(self, bash_path: str | None = None) -> None:
        super().__init__()
        self.bash_path = bash_path or shutil.which("bash") or shutil.which("sh") or "/bin/bash"
        base = Path(self.bash_path).name.lower()
        self.shell_name = "sh -c" if base == "sh" else "bash -c"

    def validate(self) -> None:
        if _resolve_shell_binary(self.bash_path) is None:
            raise ShellNotFoundError(
                f"POSIX shell executable not found or not executable: {self.bash_path!r}"
            )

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
        cwd.mkdir(parents=True, exist_ok=True)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        prefix = f"$ {command}\n"
        display_out = self.map_path(out_file)

        try:
            with out_file.open("wb") as f:
                f.write(prefix.encode("utf-8", errors="replace"))
                f.flush()

                proc = await asyncio.create_subprocess_exec(
                    self.bash_path,
                    "-c",
                    command,
                    cwd=str(cwd),
                    stdout=f,
                    stderr=asyncio.subprocess.STDOUT,
                    stdin=asyncio.subprocess.DEVNULL,
                    start_new_session=True,
                    env=env,
                )
                self._active_proc = proc
                try:
                    rc, killed = await wait_proc_with_timeout(proc, timeout_s=timeout_s)
                finally:
                    if self._active_proc is proc:
                        self._active_proc = None
        except OSError as exc:
            return failed_launch_result(
                out_file=out_file,
                prefix=prefix,
                exc=exc,
                dur=time.monotonic() - t0,
                display_output_path=display_out,
            )

        dur = time.monotonic() - t0
        return finalize_shell_output(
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
        super().__init__()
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

        display_out = self.map_path(out_file)
        try:
            with out_file.open("wb") as f:
                f.write(prefix.encode("utf-8", errors="replace"))
                f.flush()

                if sys.platform == "win32":
                    creationflags = int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
                    proc = await asyncio.create_subprocess_exec(
                        *cmd,
                        cwd=str(cwd),
                        stdout=f,
                        stderr=asyncio.subprocess.STDOUT,
                        stdin=asyncio.subprocess.DEVNULL,
                        env=env,
                        creationflags=creationflags,
                    )
                else:
                    proc = await asyncio.create_subprocess_exec(
                        *cmd,
                        cwd=str(cwd),
                        stdout=f,
                        stderr=asyncio.subprocess.STDOUT,
                        stdin=asyncio.subprocess.DEVNULL,
                        env=env,
                        start_new_session=True,
                    )
                self._active_proc = proc
                try:
                    rc, killed = await wait_proc_with_timeout(proc, timeout_s=timeout_s)
                finally:
                    if self._active_proc is proc:
                        self._active_proc = None
        except OSError as exc:
            return failed_launch_result(
                out_file=out_file,
                prefix=prefix,
                exc=exc,
                dur=time.monotonic() - t0,
                display_output_path=display_out,
            )
        finally:
            if temp_script is not None:
                with contextlib.suppress(OSError):
                    temp_script.unlink(missing_ok=True)

        dur = time.monotonic() - t0
        return finalize_shell_output(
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
