"""Unified async shell execution, composable `ShellRunner`, OS `SandboxStrategy` (Seatbelt/bwrap), and `PostRunHook`."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import fnmatch
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from .toolbox import tool_bin_dirs
from .types import ShellContextPaths, ShellResult

__all__ = [
    "DEFAULT_MAX_FORK_DEPTH", "DEFAULT_SECRET_PATTERNS", "MAX_READ_BYTES",
    "BwrapStrategy", "NoSandboxStrategy", "PosixBashExecutor", "PostRunHook",
    "PowerShellExecutor", "SandboxStrategy", "SeatbeltStrategy", "ShellExecutor",
    "ShellNotFoundError", "ShellRunner", "build_bwrap_args", "build_seatbelt_profile",
    "build_shell_env", "canonical_path", "current_fork_depth", "default_shell_executor",
    "failed_launch_result", "finalize_shell_output", "kill_process_tree_async",
    "resolve_max_fork_depth", "resolve_os_sandbox_backend", "scrub_secret_env",
    "sensitive_credential_paths", "truncate_middle", "wait_proc_with_timeout",
]

DEFAULT_SECRET_PATTERNS = ("*KEY*", "*SECRET*", "*TOKEN*")
DEFAULT_MAX_FORK_DEPTH = 3
MAX_READ_BYTES = 4_000_000
_PWSH_MAX_ENCODED_CHARS = 12_000
_ERE_META_RE = re.compile(r"([\\.^$*+?()\[\]{}|])")


class ShellNotFoundError(FileNotFoundError):
    """Raised when the requested shell executable cannot be found or executed."""


type PostRunHook = Callable[[ShellResult], ShellResult]


class SandboxStrategy(Protocol):
    backend: str

    def validate(self) -> None: ...
    def wrap_command(self, command: str, *, env: Mapping[str, str]) -> list[str]: ...


def canonical_path(path: Path) -> Path:
    p = path.expanduser()
    try:
        return p.resolve(strict=False)
    except OSError:
        return p


def scrub_secret_env(env: Mapping[str, str], patterns: Sequence[str] = DEFAULT_SECRET_PATTERNS) -> dict[str, str]:
    pats = [p.upper() for p in patterns]
    return {k: v for k, v in env.items() if not any(fnmatch.fnmatchcase(k.upper(), p) for p in pats)}


def sensitive_credential_paths(*, btr_home_dir: Path, user_home: Path | None = None) -> tuple[Path, ...]:
    uh, bh = canonical_path(user_home or Path.home()), canonical_path(btr_home_dir)
    cands = (
        bh / "auth.json", uh / ".btr" / "auth.json", uh / ".gemini" / "antigravity-cli" / "antigravity-oauth-token",
        uh / ".pi" / "agent" / "auth.json", uh / ".ssh", uh / ".aws", uh / ".config" / "gh", uh / ".gnupg", uh / ".netrc",
    )
    return tuple(dict.fromkeys(canonical_path(c) for c in cands))


def _sbpl_esc(val: str) -> str:
    return val.replace("\\", "\\\\").replace('"', '\\"')


def build_seatbelt_profile(
    *, scratch_dir: Path, session_dir: Path, extra_rw_paths: Sequence[Path] = (),
    deny_read_paths: Sequence[Path] = (), allow_network: bool = False,
) -> str:
    rw_scratch, canon_session = _sbpl_esc(str(canonical_path(scratch_dir))), str(canonical_path(session_dir))
    rw_session, re_session = _sbpl_esc(canon_session), _ERE_META_RE.sub(r"\\\1", canon_session).replace('"', '\\"')
    allow_rules = [
        *(f'  (literal "{dev}")' for dev in ("/dev/null", "/dev/zero", "/dev/tty", "/dev/stdout", "/dev/stderr", "/dev/dtracehelper")),
        '  (subpath "/dev/fd")', f'  (subpath "{rw_scratch}")',
        f'  (literal "{rw_session}/transcript.json")',
        f'  (regex #"^{re_session}/\\.transcript\\.json\\.[^/]+\\.tmp$")',
        f'  (regex #"^{re_session}/\\.state/pending_attachments[^/]*\\.jsonl$")',
        *(f'  (subpath "{_sbpl_esc(str(canonical_path(e)))}")' for e in extra_rw_paths),
    ]
    lines = ["(version 1)", "(allow default)", "(deny file-write*)", "(allow file-write*", *allow_rules]
    lines[-1] += ")"
    if deny_read_paths:
        lines += ["(deny file-read*", *(f'  (subpath "{_sbpl_esc(str(canonical_path(p)))}")' for p in deny_read_paths)]
        lines[-1] += ")"
    if not allow_network:
        lines.append("(deny network-outbound)")
    return "\n".join(lines) + "\n"


def build_bwrap_args(
    *, scratch_dir: Path, session_dir: Path, command: str, bash_path: str = "/bin/bash",
    bwrap_path: str = "bwrap", extra_rw_paths: Sequence[Path] = (), attachments_file: Path | None = None,
    deny_read_paths: Sequence[Path] = (), allow_network: bool = False,
) -> list[str]:
    cs, cses = canonical_path(scratch_dir), canonical_path(session_dir)
    args = [bwrap_path, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--bind", str(cses), str(cses)]
    if (cfg := cses / "config.toml").exists():
        args += ["--ro-bind", str(cfg), str(cfg)]
    if (st := cses / ".state").is_dir():
        args += ["--ro-bind", str(st), str(st)]
        att = canonical_path(attachments_file) if attachments_file is not None else (st / "pending_attachments.jsonl")
        if att.exists():
            args += ["--bind", str(att), str(att)]
    args += ["--bind", str(cs), str(cs)]
    for e in extra_rw_paths:
        es = str(canonical_path(e))
        args += ["--bind", es, es]
    if not allow_network:
        args.append("--unshare-net")
    for p in deny_read_paths:
        r = canonical_path(p)
        if r.exists() or r.is_symlink():
            args += ["--tmpfs", str(r)] if r.is_dir() else ["--ro-bind", "/dev/null", str(r)]
    return [*args, "--", bash_path, "-c", command]


def resolve_os_sandbox_backend(
    requested: str = "auto", *, allowed_modes: Sequence[str] = ("auto", "seatbelt", "bwrap", "unsafe-none"),
    error_cls: type[RuntimeError] = RuntimeError, platform: str | None = None, which_fn: Any = shutil.which,
    seatbelt_bin: str = "/usr/bin/sandbox-exec", allow_docker: bool = False, unsafe_override: bool = False,
) -> str:
    if unsafe_override:
        return "unsafe-none"
    plat, mode = (platform if platform is not None else sys.platform), (requested or "auto").strip().lower()
    if mode not in allowed_modes:
        raise ValueError(f"Unknown sandbox {requested!r} (expected: {', '.join(allowed_modes)})")
    if mode == "unsafe-none":
        return "unsafe-none"
    if mode == "docker" and allow_docker:
        if which_fn("docker") is None:
            raise error_cls("Requested --sandbox docker, but `docker` CLI was not found on PATH.")
        return "docker"
    has_sb = Path(seatbelt_bin).is_file() or which_fn("sandbox-exec") is not None
    if mode == "seatbelt":
        if plat != "darwin":
            raise error_cls(f"`--sandbox seatbelt` is only supported on macOS (current platform: {plat}).")
        if not has_sb:
            raise error_cls(f"macOS `sandbox-exec` not found at {seatbelt_bin!r} or on PATH.")
        return "seatbelt"
    if mode == "bwrap":
        if not plat.startswith("linux"):
            raise error_cls(f"`--sandbox bwrap` is only supported on Linux (current platform: {plat}).")
        if which_fn("bwrap") is None:
            raise error_cls("Requested `--sandbox bwrap`, but `bubblewrap` (`bwrap`) was not found on PATH.")
        return "bwrap"
    if plat == "darwin" and has_sb:
        return "seatbelt"
    if plat.startswith("linux") and which_fn("bwrap") is not None:
        return "bwrap"
    raise error_cls(f"No native OS sandbox available on platform {plat!r} (macOS requires `sandbox-exec`; Linux requires `bwrap`).")


def _resolve_shell_binary(binary: str) -> str | None:
    if not binary:
        return None
    if os.path.sep in binary or (os.altsep and os.altsep in binary) or Path(binary).is_absolute():
        p = Path(binary)
        return str(p) if p.is_file() and (os.name == "nt" or os.access(p, os.X_OK)) else None
    return shutil.which(binary)


def truncate_middle(text: str, limit: int, full_path: str | None = None) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    return text[:head] + f"\n…[{len(text) - head - tail} chars truncated{f'; full output: {full_path}' if full_path else ''}]…\n" + text[-tail:]


def current_fork_depth(env: Mapping[str, str] | None = None) -> int:
    raw = ((os.environ if env is None else env).get("BTR_DEPTH") or "").strip()
    try:
        return max(0, int(raw)) if raw else 0
    except ValueError:
        return 0


def resolve_max_fork_depth(override: int | None = None, *, env: Mapping[str, str] | None = None) -> int:
    if override is not None:
        if override < 0:
            raise ValueError(f"max_depth must be >= 0, got {override}")
        return override
    if raw := ((os.environ if env is None else env).get("BTR_MAX_DEPTH") or "").strip():
        with contextlib.suppress(ValueError):
            if (val := int(raw)) >= 0:
                return val
    return DEFAULT_MAX_FORK_DEPTH


def build_shell_env(
    *, home: Path, memory_db: Path, session_dir: Path, session_id: str | None = None,
    transcript_path: Path | None = None, parent_session_id: str | None = None,
    fork_depth: int | None = None, max_fork_depth: int | None = None,
    scrub_secrets: bool = False, extra_bin_dirs: list[Path] | None = None, extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    env = scrub_secret_env(os.environ) if scrub_secrets else dict(os.environ)
    bins = list(dict.fromkeys([*tool_bin_dirs(home=home), *(extra_bin_dirs or ())]))
    existing_path = env.get("PATH", "")
    env["PATH"] = os.pathsep.join([*(str(d) for d in bins), *([existing_path] if existing_path else [])])
    if bins:
        env["BTR_TOOL_PATH"] = os.pathsep.join(str(d) for d in bins)
    env.update(
        BTR_PYTHON=sys.executable, BTR_HOME=str(home), BTR_MEMORY_DB=str(memory_db), BTR_SESSION_DIR=str(session_dir),
        BTR_SESSION_ID=session_id if session_id is not None else session_dir.name,
        BTR_TRANSCRIPT=str(transcript_path or session_dir / "transcript.json"),
        BTR_DEPTH=str(current_fork_depth(env) if fork_depth is None else max(0, int(fork_depth))),
    )
    if parent_session_id is not None:
        if parent_session_id:
            env["BTR_PARENT_SESSION_ID"] = parent_session_id
        else:
            env.pop("BTR_PARENT_SESSION_ID", None)
    if max_fork_depth is not None:
        env["BTR_MAX_DEPTH"] = str(max(0, int(max_fork_depth)))
    if extra_env:
        env.update(extra_env)
    return env


def finalize_shell_output(
    *, out_file: Path, prefix: str, rc: int, dur: float, killed: bool,
    timeout_s: int, max_chars: int, display_output_path: str | None = None,
) -> ShellResult:
    shown_path = display_output_path or str(out_file)
    tail = f"[killed after {timeout_s}s timeout]" if killed else f"[exit {rc}, {dur:.1f}s]"
    try:
        if not out_file.is_file():
            raise FileNotFoundError(f"output file missing: {out_file}")
        size, pfx_b = out_file.stat().st_size, prefix.encode("utf-8", errors="replace")
        with out_file.open("rb") as f:
            off = len(pfx_b) if f.read(len(pfx_b)) == pfx_b else 0
            if off == 0:
                f.seek(0)
            body_sz = max(0, size - off)
            if body_sz <= MAX_READ_BYTES:
                raw = f.read()
            else:
                half = MAX_READ_BYTES // 2
                head_b = f.read(half)
                f.seek(size - half)
                raw = head_b + f"\n…[{body_sz - MAX_READ_BYTES} bytes omitted here; full output: {shown_path}]…\n".encode() + f.read()
    except OSError as exc:
        note = f"[btr] shell output file could not be read ({exc})"
        return ShellResult(exit_code=rc, duration_s=dur, killed=killed, output_path=shown_path, shown_output=f"{note}\n{tail}", full_text=note + "\n", full_chars=len(note) + 1)
    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
    shown = truncate_middle(text, max_chars, shown_path)
    return ShellResult(exit_code=rc, duration_s=dur, killed=killed, output_path=shown_path, shown_output=(shown.rstrip("\n") + "\n" if shown.strip() else "") + tail, full_text=text, full_chars=len(text))


def failed_launch_result(*, out_file: Path, prefix: str, exc: OSError, dur: float, display_output_path: str | None = None) -> ShellResult:
    shown_path, msg = display_output_path or str(out_file), f"shell: failed to execute command: {exc}"
    with contextlib.suppress(OSError), out_file.open("wb") as f:
        f.write((prefix + msg + "\n").encode("utf-8", errors="replace"))
    return ShellResult(exit_code=-1, duration_s=dur, killed=False, output_path=shown_path, shown_output=f"{msg}\n[exit -1, {dur:.1f}s]", full_text=msg + "\n", full_chars=len(msg) + 1)


def _kill_proc_now(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    if sys.platform != "win32":
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGKILL)
            return
    with contextlib.suppress(ProcessLookupError, OSError):
        proc.kill()


async def kill_process_tree_async(proc: asyncio.subprocess.Process) -> int:
    if proc.returncode is not None:
        return proc.returncode
    if sys.platform == "win32":
        with contextlib.suppress(OSError, TimeoutError):
            tk = await asyncio.create_subprocess_exec("taskkill", "/T", "/F", "/PID", str(proc.pid), stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL, stdin=asyncio.subprocess.DEVNULL)
            async with asyncio.timeout(5.0):
                await tk.wait()
    else:
        _kill_proc_now(proc)
    with contextlib.suppress(ProcessLookupError, OSError):
        proc.kill()
    try:
        async with asyncio.timeout(5.0):
            return await proc.wait()
    except TimeoutError:
        return -1


async def wait_proc_with_timeout(proc: asyncio.subprocess.Process, *, timeout_s: int) -> tuple[int, bool]:
    try:
        async with asyncio.timeout(timeout_s):
            return await proc.wait(), False
    except TimeoutError:
        await kill_process_tree_async(proc)
        return -1, True
    except asyncio.CancelledError:
        await kill_process_tree_async(proc)
        raise


class ShellExecutor:
    shell_name: str = "shell"

    def __init__(self) -> None:
        self._active_proc: asyncio.subprocess.Process | None = None
        self._active_procs: set[asyncio.subprocess.Process] = set()

    def _track_proc(self, proc: asyncio.subprocess.Process) -> None:
        self._active_proc = proc
        self._active_procs.add(proc)

    def _untrack_proc(self, proc: asyncio.subprocess.Process) -> None:
        self._active_procs.discard(proc)
        if self._active_proc is proc:
            self._active_proc = next(iter(self._active_procs), None)

    def validate(self) -> None:
        pass

    def map_path(self, host_path: Path) -> str:
        return str(host_path)

    def context_paths(self, *, workdir: Path, session_dir: Path, memory_db: Path, transcript_path: Path | None = None) -> ShellContextPaths:
        return ShellContextPaths(workdir=self.map_path(workdir), session_dir=self.map_path(session_dir), transcript_path=self.map_path(transcript_path or session_dir / "transcript.json"), memory_db=self.map_path(memory_db))

    async def _exec_argv(
        self, argv: Sequence[str], *, cwd: Path | None, timeout_s: int, out_file: Path,
        env: Mapping[str, str] | None, max_chars: int, prefix: str, win_group: bool = False,
    ) -> ShellResult:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        t0, display_out = time.monotonic(), self.map_path(out_file)
        kw: dict[str, Any] = {"stderr": asyncio.subprocess.STDOUT, "stdin": asyncio.subprocess.DEVNULL}
        if cwd is not None:
            kw["cwd"] = str(cwd)
        if env is not None:
            kw["env"] = dict(env)
        if win_group and sys.platform == "win32":
            kw["creationflags"] = int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        elif sys.platform != "win32":
            kw["start_new_session"] = True
        try:
            with out_file.open("wb") as f:
                f.write(prefix.encode("utf-8", errors="replace"))
                f.flush()
                proc = await asyncio.create_subprocess_exec(*argv, stdout=f, **kw)
                self._track_proc(proc)
                try:
                    rc, killed = await wait_proc_with_timeout(proc, timeout_s=timeout_s)
                finally:
                    self._untrack_proc(proc)
        except OSError as exc:
            return failed_launch_result(out_file=out_file, prefix=prefix, exc=exc, dur=time.monotonic() - t0, display_output_path=display_out)
        return finalize_shell_output(out_file=out_file, prefix=prefix, rc=rc, dur=time.monotonic() - t0, killed=killed, timeout_s=timeout_s, max_chars=max_chars, display_output_path=display_out)

    async def run(self, command: str, *, cwd: Path, timeout_s: int, out_file: Path, env: dict[str, str], max_chars: int = 40_000) -> ShellResult:
        raise NotImplementedError

    def cancel(self) -> None:
        procs = list(self._active_procs)
        if self._active_proc is not None and self._active_proc not in procs:
            procs.append(self._active_proc)
        for p in procs:
            _kill_proc_now(p)


class NoSandboxStrategy:
    backend = "unsafe-none"

    def __init__(self, *, bash_path: str) -> None:
        self.bash_path = bash_path

    def validate(self) -> None:
        if _resolve_shell_binary(self.bash_path) is None:
            raise ShellNotFoundError(f"POSIX shell executable not found or not executable: {self.bash_path!r}")

    def wrap_command(self, command: str, *, env: Mapping[str, str]) -> list[str]:
        _ = env
        return [self.bash_path, "-c", command]


class _OsSandboxStrategyBase:
    def __init__(self, *, bash_path: str, scratch_dir: Path, session_dir: Path, extra_rw_paths: Sequence[Path] = (), deny_read_paths: Sequence[Path] = (), allow_network: bool = False) -> None:
        self.bash_path, self.scratch_dir, self.session_dir = bash_path, scratch_dir, session_dir
        self.extra_rw_paths, self.deny_read_paths, self.allow_network = tuple(extra_rw_paths), tuple(deny_read_paths), allow_network

    def validate(self) -> None:
        if not (Path(self.bash_path).is_file() or shutil.which(self.bash_path)):
            raise ShellNotFoundError(f"POSIX shell not found: {self.bash_path!r}")


class SeatbeltStrategy(_OsSandboxStrategyBase):
    backend = "seatbelt"

    def __init__(self, *, seatbelt_bin: str | None = None, **kw: Any) -> None:
        super().__init__(**kw)
        self.seatbelt_bin = seatbelt_bin or ("/usr/bin/sandbox-exec" if Path("/usr/bin/sandbox-exec").is_file() else (shutil.which("sandbox-exec") or "/usr/bin/sandbox-exec"))

    def wrap_command(self, command: str, *, env: Mapping[str, str]) -> list[str]:
        _ = env
        return [self.seatbelt_bin, "-p", build_seatbelt_profile(scratch_dir=self.scratch_dir, session_dir=self.session_dir, extra_rw_paths=self.extra_rw_paths, deny_read_paths=self.deny_read_paths, allow_network=self.allow_network), self.bash_path, "-c", command]


class BwrapStrategy(_OsSandboxStrategyBase):
    backend = "bwrap"

    def __init__(self, *, bwrap_bin: str | None = None, **kw: Any) -> None:
        super().__init__(**kw)
        self.bwrap_bin = bwrap_bin or shutil.which("bwrap") or "bwrap"

    def wrap_command(self, command: str, *, env: Mapping[str, str]) -> list[str]:
        att = Path(env["BTR_ATTACHMENTS_FILE"]) if env.get("BTR_ATTACHMENTS_FILE") else (self.session_dir / ".state" / "pending_attachments.jsonl")
        if att.parent.is_dir():
            with contextlib.suppress(OSError):
                att.touch(exist_ok=True)
        return build_bwrap_args(scratch_dir=self.scratch_dir, session_dir=self.session_dir, command=command, bash_path=self.bash_path, bwrap_path=self.bwrap_bin, extra_rw_paths=self.extra_rw_paths, attachments_file=att, deny_read_paths=self.deny_read_paths, allow_network=self.allow_network)


class ShellRunner(ShellExecutor):
    def __init__(self, *, strategy: SandboxStrategy, shell_name: str, deny_read_paths: tuple[Path, ...] = (), post_run_hooks: Sequence[PostRunHook] = ()) -> None:
        super().__init__()
        self.strategy, self.shell_name, self.deny_read_paths = strategy, shell_name, deny_read_paths
        self._post_run_hooks: list[PostRunHook] = list(post_run_hooks)

    def validate(self) -> None:
        self.strategy.validate()

    def _prepare_run(self, env: Mapping[str, str]) -> dict[str, str]:
        return dict(env)

    async def run(self, command: str, *, cwd: Path, timeout_s: int, out_file: Path, env: dict[str, str], max_chars: int = 40_000) -> ShellResult:
        run_env = self._prepare_run(env)
        cwd.mkdir(parents=True, exist_ok=True)
        res = await self._exec_argv(self.strategy.wrap_command(command, env=run_env), cwd=cwd, timeout_s=timeout_s, out_file=out_file, env=run_env, max_chars=max_chars, prefix=f"$ {command}\n")
        for hook in self._post_run_hooks:
            res = hook(res)
        return res


class PosixBashExecutor(ShellRunner):
    def __init__(self, bash_path: str | None = None) -> None:
        resolved = bash_path or shutil.which("bash") or shutil.which("sh") or "/bin/bash"
        self.bash_path = resolved
        super().__init__(strategy=NoSandboxStrategy(bash_path=resolved), shell_name="sh -c" if Path(resolved).name.lower() == "sh" else "bash -c")


class PowerShellExecutor(ShellExecutor):
    shell_name = "pwsh"

    def __init__(self, pwsh_path: str | None = None) -> None:
        super().__init__()
        resolved = pwsh_path or shutil.which("pwsh") or shutil.which("powershell") or "pwsh"
        self.pwsh_path = resolved
        self.shell_name = "pwsh" if "pwsh" in Path(resolved).stem.lower() else "powershell"

    def validate(self) -> None:
        if _resolve_shell_binary(self.pwsh_path) is None:
            raise ShellNotFoundError(f"PowerShell executable not found: {self.pwsh_path!r}.")

    @staticmethod
    def _wrap_script(command: str) -> str:
        return (
            "$ErrorActionPreference = 'Continue'\n$ProgressPreference = 'SilentlyContinue'\n"
            "[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false\n"
            "$OutputEncoding = New-Object System.Text.UTF8Encoding $false\n"
            "if ($env:BTR_TOOL_PATH) { $env:PATH = \"$env:BTR_TOOL_PATH;$env:PATH\" }\n"
            f"$global:LASTEXITCODE = 0\n{command}\n"
            "if (-not $?) {\n  if ($LASTEXITCODE -is [int] -and $LASTEXITCODE -ne 0) { exit $LASTEXITCODE }\n  exit 1\n}\n"
        )

    async def run(self, command: str, *, cwd: Path, timeout_s: int, out_file: Path, env: dict[str, str], max_chars: int = 40_000) -> ShellResult:
        cwd.mkdir(parents=True, exist_ok=True)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        wrapped = self._wrap_script(command)
        encoded = base64.b64encode(wrapped.encode("utf-16le")).decode("ascii")
        temp_script: Path | None = None
        if len(encoded) <= _PWSH_MAX_ENCODED_CHARS:
            cmd = [self.pwsh_path, "-NoProfile", "-NonInteractive", "-OutputFormat", "Text", "-EncodedCommand", encoded]
        else:
            temp_script = out_file.parent / f".btr_cmd_{uuid.uuid4().hex[:8]}.ps1"
            temp_script.write_text(wrapped, encoding="utf-8-sig")
            cmd = [self.pwsh_path, "-NoProfile", "-NonInteractive", "-OutputFormat", "Text", "-ExecutionPolicy", "Bypass", "-File", str(temp_script)]
        try:
            return await self._exec_argv(cmd, cwd=cwd, timeout_s=timeout_s, out_file=out_file, env=env, max_chars=max_chars, prefix=f"PS> {command}\n", win_group=True)
        finally:
            if temp_script is not None:
                with contextlib.suppress(OSError):
                    temp_script.unlink(missing_ok=True)


def default_shell_executor(shell_pref: str | None = None) -> ShellExecutor:
    pref = (shell_pref or "auto").strip().lower()
    if pref in ("bash", "sh", "posix"):
        ex: ShellExecutor = PosixBashExecutor()
    elif pref in ("pwsh", "powershell"):
        ex = PowerShellExecutor(shutil.which(pref) or pref)
    elif pref == "auto":
        ex = PowerShellExecutor() if os.name == "nt" else PosixBashExecutor()
    else:
        raise ValueError(f"Unknown shell {shell_pref!r} (expected: auto, bash, pwsh, powershell)")
    ex.validate()
    return ex
