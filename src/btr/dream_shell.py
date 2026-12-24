"""OS-level read-only sandbox (`sandbox-exec` / `bwrap` / `docker`) and host-committed staging bridge for `btr dream`."""
from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import hashlib
import json
import mimetypes
import os
import re
import shutil
import stat
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .config import write_bytes_atomic
from .docker_shell import DockerShellExecutor
from .memory import MemoryStore
from .shell import (
    DEFAULT_SECRET_PATTERNS,
    PosixBashExecutor,
    ShellExecutor,
    ShellNotFoundError,
    failed_launch_result,
    finalize_shell_output,
    wait_proc_with_timeout,
)
from .toolbox import write_module_shim
from .types import ShellContextPaths, ShellResult

__all__ = [
    "DEFAULT_MAX_ARTIFACT_BYTES",
    "DREAM_ARTIFACTS_STAGE_DIRNAME",
    "DREAM_BIN_DIRNAME",
    "DREAM_OPS_FILENAME",
    "SANDBOX_MODES",
    "DreamFlushSummary",
    "DreamSandboxUnavailableError",
    "DreamShellExecutor",
    "build_bwrap_args",
    "build_seatbelt_profile",
    "resolve_sandbox_backend",
    "sanitize_artifact_filename",
    "sensitive_credential_paths",
]

SANDBOX_MODES: tuple[str, ...] = ("auto", "seatbelt", "bwrap", "docker", "unsafe-none")
DEFAULT_MAX_ARTIFACT_BYTES = 10 * 1024 * 1024  # 10 MiB per artifact
MAX_STAGED_OPS_BYTES = 16 * 1024 * 1024  # 16 MiB cap on staged ops file
DREAM_OPS_FILENAME = ".dream_ops.jsonl"
DREAM_ARTIFACTS_STAGE_DIRNAME = ".dream_artifacts"
DREAM_BIN_DIRNAME = ".dream_bin"

_SAFE_ARTIFACT_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class DreamSandboxUnavailableError(RuntimeError):
    """Raised fail-closed when no supported OS sandbox is available for `btr dream`."""


@dataclass(slots=True, frozen=True)
class DreamFlushSummary:
    """Result of draining and committing scratch-staged dream operations on the host."""

    staged_found: bool = False
    committed: int = 0
    upserted: int = 0
    archived: int = 0
    artifacts_copied: int = 0
    ids: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    def format_footer(self) -> str:
        """Render a compact 1-line confirmation/error footer appended to `ShellResult.shown_output`."""
        details: list[str] = []
        if self.upserted:
            details.append(f"{self.upserted} upserted")
        if self.archived:
            details.append(f"{self.archived} archived")
        if self.artifacts_copied:
            details.append(f"{self.artifacts_copied} artifact(s)")
        if self.errors:
            err_preview = "; ".join(self.errors[:3])
            if len(self.errors) > 3:
                err_preview += f"; +{len(self.errors) - 3} more"
            details.append(f"{len(self.errors)} error(s): {err_preview}")
        detail_str = f" ({', '.join(details)})" if details else ""
        return f"[dream] committed {self.committed} op(s){detail_str}"


def sanitize_artifact_filename(raw_name: str) -> str:
    """Normalize an artifact filename to a safe single-segment basename."""
    base = Path(raw_name).name.strip()
    cleaned = _SAFE_ARTIFACT_NAME_RE.sub("_", base).strip("._")
    if not cleaned or cleaned in (".", ".."):
        return "artifact.bin"
    return cleaned[:160]


def _canonical_path(path: Path) -> Path:
    """Resolve symlinks on existing ancestors even if the leaf does not exist yet (important for macOS /var -> /private/var)."""
    p = path.expanduser()
    try:
        return p.resolve(strict=False)
    except OSError:
        return p


def sensitive_credential_paths(
    *,
    btr_home_dir: Path,
    user_home: Path | None = None,
) -> tuple[Path, ...]:
    """Return canonical credential file and directory paths read-denied inside the dream shell sandbox."""
    uh = _canonical_path(user_home if user_home is not None else Path.home())
    bh = _canonical_path(btr_home_dir)
    raw_candidates = [
        bh / "auth.json",
        uh / ".btr" / "auth.json",
        uh / ".gemini" / "antigravity-cli" / "antigravity-oauth-token",
        uh / ".pi" / "agent" / "auth.json",
        uh / ".ssh",
        uh / ".aws",
        uh / ".config" / "gh",
        uh / ".gnupg",
        uh / ".netrc",
    ]
    out: list[Path] = []
    seen: set[str] = set()
    for cand in raw_candidates:
        resolved = _canonical_path(cand)
        key = str(resolved)
        if key not in seen:
            seen.add(key)
            out.append(resolved)
    return tuple(out)


def _sbpl_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def build_seatbelt_profile(
    *,
    scratch_dir: Path,
    session_dir: Path,
    deny_read_paths: Sequence[Path] = (),
    allow_network: bool = False,
) -> str:
    """Build a macOS Seatbelt (`sandbox-exec -p`) profile allowing writes only in scratch + session dirs."""
    rw_scratch = _sbpl_escape(str(_canonical_path(scratch_dir)))
    rw_session = _sbpl_escape(str(_canonical_path(session_dir)))

    lines = [
        "(version 1)",
        "(allow default)",
        "(deny file-write*)",
        "(allow file-write*",
        '  (literal "/dev/null")',
        '  (literal "/dev/zero")',
        '  (literal "/dev/tty")',
        '  (literal "/dev/stdout")',
        '  (literal "/dev/stderr")',
        '  (literal "/dev/dtracehelper")',
        '  (subpath "/dev/fd")',
        f'  (subpath "{rw_scratch}")',
        f'  (subpath "{rw_session}"))',
    ]

    if deny_read_paths:
        lines.append("(deny file-read*")
        for p in deny_read_paths:
            escaped = _sbpl_escape(str(_canonical_path(p)))
            lines.append(f'  (subpath "{escaped}")')
        lines[-1] = lines[-1] + ")"

    if not allow_network:
        lines.append("(deny network-outbound)")

    return "\n".join(lines) + "\n"


def build_bwrap_args(
    *,
    scratch_dir: Path,
    session_dir: Path,
    command: str,
    bash_path: str = "/bin/bash",
    bwrap_path: str = "bwrap",
    deny_read_paths: Sequence[Path] = (),
    allow_network: bool = False,
) -> list[str]:
    """Build a Linux `bubblewrap` (`bwrap`) argv executing *command* in a read-only rootfs sandbox.

    Masks only *existing* credential paths (`--ro-bind /dev/null <file>`, `--tmpfs <dir>`) so
    missing paths never cause `bwrap` launch errors.
    """
    rw_scratch = str(_canonical_path(scratch_dir))
    rw_session = str(_canonical_path(session_dir))
    args = [
        bwrap_path,
        "--ro-bind",
        "/",
        "/",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--bind",
        rw_scratch,
        rw_scratch,
        "--bind",
        rw_session,
        rw_session,
    ]
    if not allow_network:
        args.append("--unshare-net")

    for p in deny_read_paths:
        resolved = _canonical_path(p)
        if not (resolved.exists() or resolved.is_symlink()):
            continue
        if resolved.is_dir():
            args.extend(["--tmpfs", str(resolved)])
        else:
            args.extend(["--ro-bind", "/dev/null", str(resolved)])

    args.extend(["--", bash_path, "-c", command])
    return args


def resolve_sandbox_backend(
    requested: str = "auto",
    *,
    platform: str | None = None,
    which_fn: Any = shutil.which,
    seatbelt_bin: str = "/usr/bin/sandbox-exec",
    unsafe_no_sandbox: bool = False,
) -> str:
    """Resolve the sandbox backend fail-closed (`seatbelt`, `bwrap`, `docker`, or `unsafe-none`)."""
    plat = platform if platform is not None else sys.platform
    mode = (requested or "auto").strip().lower()
    if unsafe_no_sandbox:
        return "unsafe-none"
    if mode not in SANDBOX_MODES:
        allowed = ", ".join(SANDBOX_MODES)
        raise ValueError(f"Unknown dream sandbox {requested!r} (expected: {allowed})")

    if mode == "unsafe-none":
        return "unsafe-none"

    if mode == "docker":
        if which_fn("docker") is None:
            raise DreamSandboxUnavailableError(
                "Requested --sandbox docker, but `docker` CLI was not found on PATH."
            )
        return "docker"

    if mode == "seatbelt":
        if plat != "darwin":
            raise DreamSandboxUnavailableError(
                f"Requested --sandbox seatbelt, which is only supported on macOS (current platform: {plat})."
            )
        if not (Path(seatbelt_bin).is_file() or which_fn("sandbox-exec")):
            raise DreamSandboxUnavailableError("macOS `/usr/bin/sandbox-exec` was not found.")
        return "seatbelt"

    if mode == "bwrap":
        if not plat.startswith("linux"):
            raise DreamSandboxUnavailableError(
                f"Requested --sandbox bwrap, which is only supported on Linux (current platform: {plat})."
            )
        if which_fn("bwrap") is None:
            raise DreamSandboxUnavailableError(
                "Requested --sandbox bwrap, but `bwrap` (bubblewrap) was not found on PATH. "
                "Install bubblewrap, or pass --sandbox docker or --unsafe-no-sandbox."
            )
        return "bwrap"

    # mode == "auto"
    if plat == "darwin":
        if Path(seatbelt_bin).is_file() or which_fn("sandbox-exec"):
            return "seatbelt"
        raise DreamSandboxUnavailableError(
            "macOS sandbox-exec was not found. Pass --sandbox docker or --unsafe-no-sandbox to override."
        )
    if plat.startswith("linux"):
        if which_fn("bwrap") is not None:
            return "bwrap"
        raise DreamSandboxUnavailableError(
            "Linux `bwrap` (bubblewrap) is required for automatic dream sandboxing. "
            "Install `bubblewrap`, or explicitly pass --sandbox docker or --unsafe-no-sandbox."
        )
    raise DreamSandboxUnavailableError(
        f"No native OS read-only sandbox is available on platform {plat!r}. "
        "Pass --sandbox docker or explicitly opt in with --unsafe-no-sandbox."
    )


def _scrub_secret_env(env: Mapping[str, str]) -> dict[str, str]:
    pats = [p.upper() for p in DEFAULT_SECRET_PATTERNS]
    return {k: v for k, v in env.items() if not any(fnmatch.fnmatchcase(k.upper(), p) for p in pats)}


def _read_regular_file_nofollow(
    path: Path,
    *,
    allowed_root: Path,
    max_bytes: int,
) -> bytes:
    """Safely read a regular file strictly inside *allowed_root* using `O_NOFOLLOW` + `fstat`."""
    resolved_root = _canonical_path(allowed_root)
    if path.is_symlink():
        raise ValueError(f"symlinks are not allowed for staged artifact {path.name!r}")
    resolved_path = _canonical_path(path)
    if not resolved_path.is_relative_to(resolved_root) or resolved_path == resolved_root:
        raise ValueError(f"staged artifact {path.name!r} escapes staging directory")

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise ValueError(f"cannot open staged artifact {path.name!r}: {exc}") from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"staged artifact {path.name!r} is not a regular file")
        if st.st_size > max_bytes:
            raise ValueError(
                f"staged artifact {path.name!r} exceeds size cap ({st.st_size} > {max_bytes} bytes)"
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(
                    f"staged artifact {path.name!r} exceeded size cap while reading (> {max_bytes} bytes)"
                )
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


class DreamShellExecutor(ShellExecutor):
    """Sandboxed shell executor for `btr dream` that flushes scratch-staged ops into `memory.db` on the host.

    Guarantees:
      - Host filesystem outside `<scratch_dir>` and `<session_dir>` is read-only inside the sandbox.
      - Sensitive credential files/dirs are read-denied and secret env vars are scrubbed.
      - Outbound shell network is blocked by default (`allow_network=False`).
      - `memory.db` is strictly read-only inside the sandbox; all writes to `dreams` and
        `~/.btr/dreams/artifacts/<dream_id>/` are validated and committed transactionally by the host
        immediately after each shell command returns.
    """

    def __init__(
        self,
        *,
        home: Path,
        dream_id: str,
        scratch_dir: Path,
        session_dir: Path,
        store: MemoryStore,
        sandbox: str = "auto",
        unsafe_no_sandbox: bool = False,
        allow_network: bool = False,
        docker_image: str = "python:3.13-slim",
        max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
        bash_path: str | None = None,
        user_home: Path | None = None,
    ) -> None:
        super().__init__()
        self.home = _canonical_path(home)
        self.dream_id = dream_id
        self.scratch_dir = _canonical_path(scratch_dir)
        self.session_dir = _canonical_path(session_dir)
        self.store = store
        self.allow_network = allow_network
        self.max_artifact_bytes = max(1, int(max_artifact_bytes))
        self.bash_path = bash_path or shutil.which("bash") or shutil.which("sh") or "/bin/bash"
        self.user_home = _canonical_path(user_home) if user_home is not None else _canonical_path(Path.home())

        self.backend = resolve_sandbox_backend(sandbox, unsafe_no_sandbox=unsafe_no_sandbox)
        self.shell_name = f"dream-{self.backend} bash -c"

        self.tmp_dir = self.scratch_dir / ".tmp"
        # Place the private `dream` shim under `<home>/dreams/.bin` (strictly read-only inside all
        # sandboxes and excluded from normal awake `PATH` so only `btr dream` sessions see it).
        self.bin_dir = self.home / "dreams" / ".bin"
        self.artifacts_stage_dir = self.scratch_dir / DREAM_ARTIFACTS_STAGE_DIRNAME
        self.ops_file = self.scratch_dir / DREAM_OPS_FILENAME
        self.artifacts_dest_dir = self.home / "dreams" / "artifacts" / self.dream_id
        self.deny_read_paths = sensitive_credential_paths(btr_home_dir=self.home, user_home=self.user_home)

        self._seatbelt_bin = "/usr/bin/sandbox-exec" if Path("/usr/bin/sandbox-exec").is_file() else (shutil.which("sandbox-exec") or "/usr/bin/sandbox-exec")
        self._bwrap_bin = shutil.which("bwrap") or "bwrap"
        self._docker_image = docker_image
        self._docker_exec: DockerShellExecutor | None = None
        self._unsafe_exec: PosixBashExecutor | None = None
        self.total_ops_committed: int = 0
        self.total_flush_errors: int = 0

        self._prepare_scratch_dirs()
        self._init_backend_delegate()

    def _prepare_scratch_dirs(self) -> None:
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_stage_dir.mkdir(parents=True, exist_ok=True)
        self.bin_dir.mkdir(parents=True, exist_ok=True)
        self._materialize_dream_shim()

    def _materialize_dream_shim(self) -> None:
        py = "python3" if self.backend == "docker" else sys.executable
        use_win = os.name == "nt" and self.backend != "docker"
        write_module_shim(self.bin_dir, "dream", "btr.dream_cli", python_executable=py, windows=use_win)

    def _init_backend_delegate(self) -> None:
        if self.backend == "docker":
            extra_mounts: list[tuple[Path, str, bool]] = [
                (self.session_dir, f"/btr_home/sessions/{self.dream_id}", False),
            ]
            auth_file = self.home / "auth.json"
            if auth_file.exists():
                extra_mounts.append((Path("/dev/null"), "/btr_home/auth.json", True))
            self._docker_exec = DockerShellExecutor(
                host_workdir=self.scratch_dir,
                host_home=self.home,
                image=self._docker_image,
                guest_workdir="/workspace",
                guest_home="/btr_home",
                extra_mounts=extra_mounts,
                network=None if self.allow_network else "none",
                read_only_home=True,
                extra_env={
                    "BTR_DREAM_RUN_ID": self.dream_id,
                    "BTR_DREAM_STAGE_DIR": "/workspace",
                    "TMPDIR": "/workspace/.tmp",
                    "BTR_DREAM_MAX_ARTIFACT_BYTES": str(self.max_artifact_bytes),
                },
            )
        elif self.backend == "unsafe-none":
            self._unsafe_exec = PosixBashExecutor(bash_path=self.bash_path)

    def validate(self) -> None:
        if self._docker_exec is not None:
            self._docker_exec.validate()
        elif self._unsafe_exec is not None:
            self._unsafe_exec.validate()
        else:
            if not (Path(self.bash_path).is_file() or shutil.which(self.bash_path)):
                raise ShellNotFoundError(f"POSIX shell not found: {self.bash_path!r}")

    def map_path(self, host_path: Path) -> str:
        if self._docker_exec is not None:
            return self._docker_exec.map_path(host_path)
        return str(host_path)

    def context_paths(
        self,
        *,
        workdir: Path,
        session_dir: Path,
        memory_db: Path,
        transcript_path: Path | None = None,
    ) -> ShellContextPaths:
        if self._docker_exec is not None:
            return self._docker_exec.context_paths(
                workdir=workdir,
                session_dir=session_dir,
                memory_db=memory_db,
                transcript_path=transcript_path,
            )
        return super().context_paths(
            workdir=workdir,
            session_dir=session_dir,
            memory_db=memory_db,
            transcript_path=transcript_path,
        )

    def cancel(self) -> None:
        if self._docker_exec is not None:
            self._docker_exec.cancel()
        elif self._unsafe_exec is not None:
            self._unsafe_exec.cancel()
        super().cancel()

    async def aclose(self) -> None:
        if self._docker_exec is not None:
            await self._docker_exec.stop()

    def _dream_env(self, base_env: Mapping[str, str]) -> dict[str, str]:
        env = _scrub_secret_env(base_env)
        existing_path = env.get("PATH", "")
        bin_str = str(self.bin_dir)
        path_parts = [p for p in existing_path.split(os.pathsep) if p and p != bin_str]
        env["PATH"] = os.pathsep.join([bin_str, *path_parts])
        env["TMPDIR"] = str(self.tmp_dir)
        env["BTR_DREAM_RUN_ID"] = self.dream_id
        env["BTR_DREAM_STAGE_DIR"] = str(self.scratch_dir)
        env["BTR_DREAM_MAX_ARTIFACT_BYTES"] = str(self.max_artifact_bytes)
        return env

    def _prepare_artifact_op(self, op: Mapping[str, Any]) -> dict[str, Any]:
        """Verify a staged artifact with `O_NOFOLLOW` + `fstat`, copy+hash on host, and enrich op payload."""
        staged_name = str(op.get("staged_file") or "").strip()
        if not staged_name or "/" in staged_name or "\\" in staged_name or ".." in staged_name or "\x00" in staged_name:
            raise ValueError(f"invalid staged_file name: {staged_name!r}")

        staged_path = self.artifacts_stage_dir / staged_name
        data = _read_regular_file_nofollow(
            staged_path,
            allowed_root=self.artifacts_stage_dir,
            max_bytes=self.max_artifact_bytes,
        )
        digest = hashlib.sha256(data).hexdigest()

        raw_dest_name = str(op.get("artifact_name") or staged_name)
        dest_name = sanitize_artifact_filename(raw_dest_name)
        self.artifacts_dest_dir.mkdir(parents=True, exist_ok=True)
        dest_root = _canonical_path(self.artifacts_dest_dir)
        dest_path = _canonical_path(dest_root / dest_name)
        if not dest_path.is_relative_to(dest_root) or dest_path == dest_root:
            raise ValueError(f"artifact destination {dest_name!r} escapes artifacts directory")
        # Avoid silent clobbering if two distinct artifacts in the same dream share a basename.
        if dest_path.is_file():
            with contextlib.suppress(OSError):
                if dest_path.read_bytes() != data:
                    stem = dest_path.stem[:140]
                    suffix = dest_path.suffix[:20]
                    dest_name = f"{stem}_{digest[:8]}{suffix}"
                    dest_path = _canonical_path(dest_root / dest_name)

        write_bytes_atomic(dest_path, data)
        with contextlib.suppress(OSError):
            staged_path.unlink(missing_ok=True)

        guessed_mime = mimetypes.guess_type(dest_name)[0] or "application/octet-stream"
        media_type = str(op.get("media_type") or guessed_mime).strip() or guessed_mime

        raw_payload = op.get("payload")
        payload: dict[str, Any] = dict(raw_payload) if isinstance(raw_payload, Mapping) else {}
        payload.update(
            {
                "path": str(dest_path),
                "sha256": digest,
                "size_bytes": len(data),
                "media_type": media_type,
                "source_name": raw_dest_name,
            }
        )
        enriched = dict(op)
        enriched["op"] = "artifact"
        enriched["kind"] = str(op.get("kind") or "artifact")
        enriched["payload"] = payload
        enriched.pop("staged_file", None)
        return enriched

    def flush_staged_ops(self) -> DreamFlushSummary:
        """Atomically drain `<scratch_dir>/.dream_ops.jsonl` and commit all valid ops into `memory.db`."""
        try:
            st = os.lstat(self.ops_file)
        except FileNotFoundError:
            return DreamFlushSummary(staged_found=False)
        except OSError as exc:
            self.total_flush_errors += 1
            return DreamFlushSummary(staged_found=True, errors=(f"cannot stat staging file: {exc}",))

        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            with contextlib.suppress(OSError):
                self.ops_file.unlink(missing_ok=True)
            self.total_flush_errors += 1
            return DreamFlushSummary(
                staged_found=True,
                errors=("staging file must be a regular file (symlinks rejected)",),
            )

        flushing_path = self.scratch_dir / f".dream_ops.flushing.{uuid.uuid4().hex[:12]}.jsonl"
        try:
            os.replace(self.ops_file, flushing_path)
        except FileNotFoundError:
            return DreamFlushSummary(staged_found=False)
        except OSError as exc:
            self.total_flush_errors += 1
            return DreamFlushSummary(staged_found=True, errors=(f"failed to drain staging file: {exc}",))

        errors: list[str] = []
        valid_ops: list[dict[str, Any]] = []
        artifacts_copied = 0

        try:
            raw_bytes = _read_regular_file_nofollow(
                flushing_path,
                allowed_root=self.scratch_dir,
                max_bytes=MAX_STAGED_OPS_BYTES,
            )
            lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
            for line_no, raw_line in enumerate(lines, 1):
                s = raw_line.strip()
                if not s:
                    continue
                try:
                    item = json.loads(s)
                except ValueError as exc:
                    errors.append(f"line {line_no}: malformed JSON ({exc})")
                    continue
                if not isinstance(item, dict):
                    errors.append(f"line {line_no}: expected JSON object")
                    continue
                batch_items: list[Any]
                if str(item.get("op") or "").strip().lower() == "batch" and isinstance(item.get("ops"), list):
                    batch_items = list(item["ops"])
                else:
                    batch_items = [item]

                for sub_idx, raw_op in enumerate(batch_items):
                    if not isinstance(raw_op, dict):
                        errors.append(f"line {line_no}[{sub_idx}]: op must be an object")
                        continue
                    op_kind = str(raw_op.get("op") or "").strip().lower()
                    if op_kind == "artifact" and raw_op.get("staged_file"):
                        try:
                            prepared = self._prepare_artifact_op(raw_op)
                            valid_ops.append(prepared)
                            artifacts_copied += 1
                        except ValueError as exc:
                            errors.append(f"artifact {raw_op.get('id', '?')!r}: {exc}")
                    else:
                        valid_ops.append(raw_op)
        except ValueError as exc:
            errors.append(str(exc))
        finally:
            with contextlib.suppress(OSError):
                flushing_path.unlink(missing_ok=True)

        committed = 0
        upserted = 0
        archived = 0
        ids: list[str] = []
        if valid_ops:
            try:
                res = self.store.apply_dream_ops(valid_ops, default_dream_id=self.dream_id)
                committed = int(res["committed"])
                upserted = int(res["upserted"])
                archived = int(res["archived"])
                ids = list(res["ids"])
                for missing_id in res.get("missing_archive_ids", ()):
                    errors.append(f"archive target {missing_id!r} not found")
            except Exception as exc:
                errors.append(f"commit failed: {exc}")

        self.total_ops_committed += committed
        self.total_flush_errors += len(errors)
        return DreamFlushSummary(
            staged_found=True,
            committed=committed,
            upserted=upserted,
            archived=archived,
            artifacts_copied=artifacts_copied,
            ids=tuple(ids),
            errors=tuple(errors),
        )

    def _attach_flush_footer(self, res: ShellResult, summary: DreamFlushSummary) -> ShellResult:
        if not summary.staged_found:
            return res
        footer = summary.format_footer()
        shown = f"{res.shown_output}\n{footer}" if res.shown_output else footer
        full = f"{res.full_text.rstrip()}\n{footer}\n" if res.full_text.strip() else f"{footer}\n"
        return replace(res, shown_output=shown, full_text=full, full_chars=len(full))

    async def _run_sandboxed_posix(
        self,
        command: str,
        *,
        cwd: Path,
        timeout_s: int,
        out_file: Path,
        env: dict[str, str],
        max_chars: int,
    ) -> ShellResult:
        cwd.mkdir(parents=True, exist_ok=True)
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
            raise DreamSandboxUnavailableError(f"Unsupported POSIX sandbox backend: {self.backend!r}")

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
        self._prepare_scratch_dirs()
        dream_env = self._dream_env(env)

        if self._docker_exec is not None:
            wrapped_cmd = f'export PATH="/btr_home/dreams/.bin:$PATH"; {command}'
            res = await self._docker_exec.run(
                wrapped_cmd,
                cwd=cwd,
                timeout_s=timeout_s,
                out_file=out_file,
                env=dream_env,
                max_chars=max_chars,
            )
        elif self._unsafe_exec is not None:
            res = await self._unsafe_exec.run(
                command,
                cwd=cwd,
                timeout_s=timeout_s,
                out_file=out_file,
                env=dream_env,
                max_chars=max_chars,
            )
        else:
            res = await self._run_sandboxed_posix(
                command,
                cwd=cwd,
                timeout_s=timeout_s,
                out_file=out_file,
                env=dream_env,
                max_chars=max_chars,
            )

        summary = self.flush_staged_ops()
        return self._attach_flush_footer(res, summary)
