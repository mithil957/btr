"""OS-enforced read-only and workspace-rw shell executors built on `ShellRunner` + `SandboxStrategy`."""
from __future__ import annotations

import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .shell import (
    BwrapStrategy,
    NoSandboxStrategy,
    SandboxStrategy,
    SeatbeltStrategy,
    ShellRunner,
    canonical_path,
    resolve_os_sandbox_backend,
    scrub_secret_env,
    sensitive_credential_paths,
)

__all__ = [
    "READONLY_SANDBOX_MODES",
    "ReadOnlySandboxUnavailableError",
    "ReadOnlyShellExecutor",
    "WorkspaceSandboxShellExecutor",
    "resolve_readonly_sandbox_backend",
]

READONLY_SANDBOX_MODES: tuple[str, ...] = ("auto", "seatbelt", "bwrap", "unsafe-none")


class ReadOnlySandboxUnavailableError(RuntimeError):
    """Raised fail-closed when no native OS read-only sandbox (`seatbelt`/`bwrap`) is available."""


def resolve_readonly_sandbox_backend(
    requested: str = "auto",
    *,
    platform: str | None = None,
    which_fn: Any = shutil.which,
    seatbelt_bin: str = "/usr/bin/sandbox-exec",
) -> str:
    return resolve_os_sandbox_backend(
        requested,
        allowed_modes=READONLY_SANDBOX_MODES,
        error_cls=ReadOnlySandboxUnavailableError,
        platform=platform,
        which_fn=which_fn,
        seatbelt_bin=seatbelt_bin,
    )


def _make_os_strategy(
    backend: str,
    *,
    bash_path: str,
    scratch_dir: Path,
    session_dir: Path,
    extra_rw_paths: tuple[Path, ...],
    deny_read_paths: tuple[Path, ...],
    allow_network: bool,
) -> SandboxStrategy:
    if backend == "unsafe-none":
        return NoSandboxStrategy(bash_path=bash_path)
    if backend == "seatbelt":
        return SeatbeltStrategy(
            bash_path=bash_path, scratch_dir=scratch_dir, session_dir=session_dir,
            extra_rw_paths=extra_rw_paths, deny_read_paths=deny_read_paths, allow_network=allow_network,
        )
    if backend == "bwrap":
        return BwrapStrategy(
            bash_path=bash_path, scratch_dir=scratch_dir, session_dir=session_dir,
            extra_rw_paths=extra_rw_paths, deny_read_paths=deny_read_paths, allow_network=allow_network,
        )
    raise ReadOnlySandboxUnavailableError(f"Unsupported sandbox backend: {backend!r}")


class ReadOnlyShellExecutor(ShellRunner):
    """Read-only POSIX sandbox executor for parallel read-only forked agents."""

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
        extra_rw_paths: tuple[Path, ...] = (),
        create_scratch_on_init: bool = True,
    ) -> None:
        self.home = canonical_path(home)
        self.session_dir = canonical_path(session_dir)
        self.scratch_dir = canonical_path(scratch_dir or (self.session_dir / ".ro_scratch"))
        self.extra_rw_paths = tuple(canonical_path(p) for p in extra_rw_paths)
        self.allow_network = allow_network
        self.scrub_secrets = scrub_secrets
        self.bash_path = bash_path or shutil.which("bash") or shutil.which("sh") or "/bin/bash"
        self.user_home = canonical_path(user_home) if user_home is not None else canonical_path(Path.home())
        self.backend = resolve_readonly_sandbox_backend(sandbox)
        deny_paths = sensitive_credential_paths(btr_home_dir=self.home, user_home=self.user_home)
        super().__init__(
            strategy=_make_os_strategy(
                self.backend, bash_path=self.bash_path, scratch_dir=self.scratch_dir,
                session_dir=self.session_dir, extra_rw_paths=self.extra_rw_paths,
                deny_read_paths=deny_paths, allow_network=self.allow_network,
            ),
            shell_name=f"readonly-{self.backend} bash -c",
            deny_read_paths=deny_paths,
        )
        if create_scratch_on_init:
            self.scratch_dir.mkdir(parents=True, exist_ok=True)

    def allowed_attachment_roots(self, *, workdir: Path, session_dir: Path) -> tuple[Path, ...]:
        _ = session_dir
        return (workdir.expanduser().resolve(), self.scratch_dir.expanduser().resolve())

    def _prepare_run(self, env: Mapping[str, str]) -> dict[str, str]:
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        out = scrub_secret_env(env) if self.scrub_secrets else dict(env)
        out["TMPDIR"] = str(self.scratch_dir)
        out["BTR_SCRATCH_DIR"] = str(self.scratch_dir)
        if self.is_readonly:
            out["BTR_READONLY"] = "1"
        return out


class WorkspaceSandboxShellExecutor(ReadOnlyShellExecutor):
    """Opt-in awake sandbox (`--sandbox workspace-rw`) allowing writes strictly in `workdir` + scratch."""

    is_readonly: bool = False

    def __init__(
        self,
        *,
        home: Path,
        session_dir: Path,
        workdir: Path,
        scratch_dir: Path | None = None,
        sandbox: str = "auto",
        allow_network: bool = True,
        scrub_secrets: bool = True,
        bash_path: str | None = None,
        user_home: Path | None = None,
    ) -> None:
        self.workdir = canonical_path(workdir)
        super().__init__(
            home=home,
            session_dir=session_dir,
            scratch_dir=scratch_dir or (canonical_path(session_dir) / ".sbx_scratch"),
            sandbox=sandbox,
            allow_network=allow_network,
            scrub_secrets=scrub_secrets,
            bash_path=bash_path,
            user_home=user_home,
            extra_rw_paths=(self.workdir,),
            create_scratch_on_init=False,
        )
        self.shell_name = f"workspace-rw-{self.backend} bash -c"
