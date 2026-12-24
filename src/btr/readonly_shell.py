"""OS-enforced read-only shell executor (`seatbelt` / `bwrap`) for safe parallel forked investigations."""
from __future__ import annotations

import asyncio
import fnmatch
import shutil
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .dream_shell import (
    build_bwrap_args,
    build_seatbelt_profile,
    sensitive_credential_paths,
)
from .shell import (
    DEFAULT_SECRET_PATTERNS,
    PosixBashExecutor,
    ShellExecutor,
    ShellNotFoundError,
    failed_launch_result,
    finalize_shell_output,
    wait_proc_with_timeout,
)
from .types import ShellResult

__all__ = [
    "READONLY_SANDBOX_MODES",
    "ReadOnlySandboxUnavailableError",
    "ReadOnlyShellExecutor",
    "resolve_readonly_sandbox_backend",
]

READONLY_SANDBOX_MODES: tuple[str, ...] = ("auto", "seatbelt", "bwrap", "unsafe-none")


def _canonical_path(path: Path) -> Path:
    try:
        return path.expanduser().resolve()
    except OSError:
        return path.expanduser()


def _scrub_secret_env(env: Mapping[str, str]) -> dict[str, str]:
    pats = [p.upper() for p in DEFAULT_SECRET_PATTERNS]
    return {k: v for k, v in env.items() if not any(fnmatch.fnmatchcase(k.upper(), p) for p in pats)}


class ReadOnlySandboxUnavailableError(RuntimeError):
    """Raised fail-closed when no native OS read-only sandbox (`seatbelt`/`bwrap`) is available."""


def resolve_readonly_sandbox_backend(
    requested: str = "auto",
    *,
    platform: str | None = None,
    which_fn: Any = shutil.which,
    seatbelt_bin: str = "/usr/bin/sandbox-exec",
) -> str:
    """Resolve the OS read-only sandbox backend fail-closed (`seatbelt`, `bwrap`, or `unsafe-none`)."""
    plat = platform if platform is not None else sys.platform
    mode = (requested or "auto").strip().lower()
    if mode not in READONLY_SANDBOX_MODES:
        allowed = ", ".join(READONLY_SANDBOX_MODES)
        raise ValueError(f"Unknown readonly sandbox {requested!r} (expected: {allowed})")

    if mode == "unsafe-none":
        return "unsafe-none"

    if mode == "seatbelt":
        if plat != "darwin":
            raise ReadOnlySandboxUnavailableError("`--sandbox seatbelt` is only supported on macOS.")
        if not (Path(seatbelt_bin).is_file() or which_fn("sandbox-exec") is not None):
            raise ReadOnlySandboxUnavailableError(
                f"macOS `sandbox-exec` not found at {seatbelt_bin!r} or on PATH."
            )
        return "seatbelt"

    if mode == "bwrap":
        if not plat.startswith("linux"):
            raise ReadOnlySandboxUnavailableError("`--sandbox bwrap` is only supported on Linux.")
        if which_fn("bwrap") is None:
            raise ReadOnlySandboxUnavailableError(
                "Requested `--sandbox bwrap`, but `bubblewrap` (`bwrap`) was not found on PATH."
            )
        return "bwrap"

    # mode == "auto": fail-closed to native OS sandbox.
    if plat == "darwin" and (Path(seatbelt_bin).is_file() or which_fn("sandbox-exec") is not None):
        return "seatbelt"
    if plat.startswith("linux") and which_fn("bwrap") is not None:
        return "bwrap"

    raise ReadOnlySandboxUnavailableError(
        f"No native OS read-only sandbox available on platform {plat!r} "
        "(macOS requires `sandbox-exec`; Linux requires `bwrap`). "
        "Pass `--sandbox unsafe-none` only if you explicitly accept unsandboxed execution."
    )


class ReadOnlyShellExecutor(ShellExecutor):
    """Read-only POSIX sandbox executor for parallel read-only forked agents.

    Guarantees:
      - Host filesystem outside `<session_dir>` and `<scratch_dir>` is strictly read-only.
      - Sensitive credential files/dirs (`~/.ssh`, `~/.aws`, `~/.btr/auth.json`, etc.) are read-denied.
      - Secret environment variables (`*KEY*`, `*SECRET*`, `*TOKEN*`) are scrubbed by default.
      - Outbound shell network is blocked by default (`allow_network=False`).
    """

    is_readonly: bool = True

    def __init__(
        self,
        *,
        home: Path,
        session_dir: Path,
        scratch_dir: Path | None = None,
        sandbox: str = "auto",
        allow_network: bool = False,
        scrub_secrets: bool = True,
        bash_path: str | None = None,
        user_home: Path | None = None,
    ) -> None:
        super().__init__()
        self.home = _canonical_path(home)
        self.session_dir = _canonical_path(session_dir)
        self.scratch_dir = _canonical_path(scratch_dir or (self.session_dir / ".ro_scratch"))
        self.allow_network = allow_network
        self.scrub_secrets = scrub_secrets
        self.bash_path = bash_path or shutil.which("bash") or shutil.which("sh") or "/bin/bash"
        self.user_home = _canonical_path(user_home) if user_home is not None else _canonical_path(Path.home())

        self.backend = resolve_readonly_sandbox_backend(sandbox)
        self.shell_name = f"readonly-{self.backend} bash -c"
        self.deny_read_paths = sensitive_credential_paths(btr_home_dir=self.home, user_home=self.user_home)

        self._seatbelt_bin = (
            "/usr/bin/sandbox-exec"
            if Path("/usr/bin/sandbox-exec").is_file()
            else (shutil.which("sandbox-exec") or "/usr/bin/sandbox-exec")
        )
        self._bwrap_bin = shutil.which("bwrap") or "bwrap"
        self._unsafe_exec: PosixBashExecutor | None = (
            PosixBashExecutor(bash_path=self.bash_path) if self.backend == "unsafe-none" else None
        )
        self.scratch_dir.mkdir(parents=True, exist_ok=True)

    def validate(self) -> None:
        if self._unsafe_exec is not None:
            self._unsafe_exec.validate()
            return
        if not (Path(self.bash_path).is_file() or shutil.which(self.bash_path)):
            raise ShellNotFoundError(f"POSIX shell not found: {self.bash_path!r}")

    def cancel(self) -> None:
        if self._unsafe_exec is not None:
            self._unsafe_exec.cancel()
        super().cancel()

    def _sandbox_env(self, base_env: Mapping[str, str]) -> dict[str, str]:
        env = _scrub_secret_env(base_env) if self.scrub_secrets else dict(base_env)
        env["TMPDIR"] = str(self.scratch_dir)
        env["BTR_SCRATCH_DIR"] = str(self.scratch_dir)
        env["BTR_READONLY"] = "1"
        return env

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
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        ro_env = self._sandbox_env(env)

        if self._unsafe_exec is not None:
            return await self._unsafe_exec.run(
                command,
                cwd=cwd,
                timeout_s=timeout_s,
                out_file=out_file,
                env=ro_env,
                max_chars=max_chars,
            )

        out_file.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        prefix = f"$ {command}\n"
        display_out = self.map_path(out_file)

        if self.backend == "seatbelt":
            profile = build_seatbelt_profile(
                scratch_dir=self.scratch_dir,
                session_dir=self.session_dir,
                deny_read_paths=self.deny_read_paths,
                allow_network=self.allow_network,
            )
            argv = [self._seatbelt_bin, "-p", profile, self.bash_path, "-c", command]
        elif self.backend == "bwrap":
            argv = build_bwrap_args(
                scratch_dir=self.scratch_dir,
                session_dir=self.session_dir,
                command=command,
                bash_path=self.bash_path,
                bwrap_path=self._bwrap_bin,
                deny_read_paths=self.deny_read_paths,
                allow_network=self.allow_network,
            )
        else:
            raise ReadOnlySandboxUnavailableError(f"Unsupported readonly sandbox backend: {self.backend!r}")

        try:
            with out_file.open("wb") as f:
                f.write(prefix.encode("utf-8", errors="replace"))
                f.flush()
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    cwd=str(cwd),
                    stdout=f,
                    stderr=asyncio.subprocess.STDOUT,
                    stdin=asyncio.subprocess.DEVNULL,
                    start_new_session=True,
                    env=ro_env,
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
