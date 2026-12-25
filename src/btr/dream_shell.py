"""Sandboxed `DreamShellExecutor` built on `ShellRunner` + `PostRunHook` for transactional host commits."""
from __future__ import annotations

import contextlib
import hashlib
import json
import mimetypes
import os
import re
import shutil
import stat
import sys
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .config import write_bytes_atomic
from .docker_shell import DockerShellExecutor
from .memory import MemoryStore
from .shell import (
    BwrapStrategy,
    NoSandboxStrategy,
    SandboxStrategy,
    SeatbeltStrategy,
    ShellRunner,
    build_bwrap_args,
    build_seatbelt_profile,
    canonical_path,
    resolve_os_sandbox_backend,
    scrub_secret_env,
    sensitive_credential_paths,
)
from .toolbox import write_module_shim
from .types import ShellContextPaths, ShellResult

__all__ = [
    "DEFAULT_MAX_ARTIFACT_BYTES", "DREAM_ARTIFACTS_STAGE_DIRNAME", "DREAM_BIN_DIRNAME",
    "DREAM_OPS_FILENAME", "SANDBOX_MODES", "DreamFlushSummary", "DreamSandboxUnavailableError",
    "DreamShellExecutor", "build_bwrap_args", "build_seatbelt_profile", "resolve_sandbox_backend",
    "sanitize_artifact_filename", "sensitive_credential_paths",
]

SANDBOX_MODES: tuple[str, ...] = ("auto", "seatbelt", "bwrap", "docker", "unsafe-none")
DEFAULT_MAX_ARTIFACT_BYTES = 10 * 1024 * 1024
MAX_STAGED_OPS_BYTES = 16 * 1024 * 1024
DREAM_OPS_FILENAME = ".dream_ops.jsonl"
DREAM_ARTIFACTS_STAGE_DIRNAME = ".dream_artifacts"
DREAM_BIN_DIRNAME = ".dream_bin"
_SAFE_ARTIFACT_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class DreamSandboxUnavailableError(RuntimeError):
    """Raised fail-closed when no supported OS sandbox is available for `btr dream`."""


@dataclass(slots=True, frozen=True)
class DreamFlushSummary:
    staged_found: bool = False
    committed: int = 0
    upserted: int = 0
    archived: int = 0
    artifacts_copied: int = 0
    ids: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    def format_footer(self) -> str:
        details = [
            *([f"{self.upserted} upserted"] if self.upserted else []),
            *([f"{self.archived} archived"] if self.archived else []),
            *([f"{self.artifacts_copied} artifact(s)"] if self.artifacts_copied else []),
            *([f"{len(self.errors)} error(s): {'; '.join(self.errors[:3])}{f'; +{len(self.errors) - 3} more' if len(self.errors) > 3 else ''}"] if self.errors else []),
        ]
        return f"[dream] committed {self.committed} op(s)" + (f" ({', '.join(details)})" if details else "")


def sanitize_artifact_filename(raw_name: str) -> str:
    cleaned = _SAFE_ARTIFACT_NAME_RE.sub("_", Path(raw_name).name.strip()).strip("._")
    return "artifact.bin" if (not cleaned or cleaned in (".", "..")) else cleaned[:160]


def resolve_sandbox_backend(requested: str = "auto", *, platform: str | None = None, which_fn: Any = shutil.which, seatbelt_bin: str = "/usr/bin/sandbox-exec", unsafe_no_sandbox: bool = False) -> str:
    return resolve_os_sandbox_backend(requested, allowed_modes=SANDBOX_MODES, error_cls=DreamSandboxUnavailableError, platform=platform, which_fn=which_fn, seatbelt_bin=seatbelt_bin, allow_docker=True, unsafe_override=unsafe_no_sandbox)


def _read_regular_file_nofollow(path: Path, *, allowed_root: Path, max_bytes: int) -> bytes:
    resolved_root = canonical_path(allowed_root)
    if path.is_symlink():
        raise ValueError(f"symlinks are not allowed for staged artifact {path.name!r}")
    rp = canonical_path(path)
    if not rp.is_relative_to(resolved_root) or rp == resolved_root:
        raise ValueError(f"staged artifact {path.name!r} escapes staging directory")
    try:
        fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except OSError as exc:
        raise ValueError(f"cannot open staged artifact {path.name!r}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"staged artifact {path.name!r} is not a regular file")
        if st.st_size > max_bytes:
            raise ValueError(f"staged artifact {path.name!r} exceeds size cap ({st.st_size} > {max_bytes} bytes)")
        chunks, total = [], 0
        while chunk := os.read(fd, 65536):
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"staged artifact {path.name!r} exceeded size cap while reading (> {max_bytes} bytes)")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


class DreamShellExecutor(ShellRunner):
    """Sandboxed shell executor for `btr dream` committing scratch-staged ops via a `PostRunHook`."""

    def __init__(
        self, *, home: Path, dream_id: str, scratch_dir: Path, session_dir: Path, store: MemoryStore,
        sandbox: str = "auto", unsafe_no_sandbox: bool = False, allow_network: bool = False,
        docker_image: str = "python:3.13-slim", max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
        bash_path: str | None = None, user_home: Path | None = None,
    ) -> None:
        self.home, self.dream_id, self.scratch_dir, self.session_dir, self.store = canonical_path(home), dream_id, canonical_path(scratch_dir), canonical_path(session_dir), store
        self.allow_network, self.max_artifact_bytes = allow_network, max(1, int(max_artifact_bytes))
        self.bash_path = bash_path or shutil.which("bash") or shutil.which("sh") or "/bin/bash"
        self.user_home = canonical_path(user_home or Path.home())
        self.backend = resolve_sandbox_backend(sandbox, unsafe_no_sandbox=unsafe_no_sandbox)
        self.tmp_dir, self.bin_dir = self.scratch_dir / ".tmp", self.home / "dreams" / ".bin"
        self.artifacts_stage_dir, self.ops_file = self.scratch_dir / DREAM_ARTIFACTS_STAGE_DIRNAME, self.scratch_dir / DREAM_OPS_FILENAME
        self.artifacts_dest_dir = self.home / "dreams" / "artifacts" / self.dream_id
        deny_paths = sensitive_credential_paths(btr_home_dir=self.home, user_home=self.user_home)

        strat_kw: dict[str, Any] = {"bash_path": self.bash_path, "scratch_dir": self.scratch_dir, "session_dir": self.session_dir, "deny_read_paths": deny_paths, "allow_network": self.allow_network}
        strategy: SandboxStrategy = SeatbeltStrategy(**strat_kw) if self.backend == "seatbelt" else (BwrapStrategy(**strat_kw) if self.backend == "bwrap" else NoSandboxStrategy(bash_path=self.bash_path))
        super().__init__(strategy=strategy, shell_name=f"dream-{self.backend} bash -c", deny_read_paths=deny_paths, post_run_hooks=(self._flush_post_run_hook,))
        self._docker_exec: DockerShellExecutor | None = None
        self.total_ops_committed = self.total_flush_errors = 0
        self._prepare_scratch_dirs()
        if self.backend == "docker":
            mounts: list[tuple[Path, str, bool]] = [(self.session_dir, f"/btr_home/sessions/{self.dream_id}", False), *([(Path("/dev/null"), "/btr_home/auth.json", True)] if (self.home / "auth.json").exists() else [])]
            self._docker_exec = DockerShellExecutor(
                host_workdir=self.scratch_dir, host_home=self.home, image=docker_image, guest_workdir="/workspace", guest_home="/btr_home",
                extra_mounts=mounts, network=None if self.allow_network else "none", read_only_home=True,
                extra_env={"BTR_DREAM_RUN_ID": self.dream_id, "BTR_DREAM_STAGE_DIR": "/workspace", "TMPDIR": "/workspace/.tmp", "BTR_DREAM_MAX_ARTIFACT_BYTES": str(self.max_artifact_bytes)},
            )

    def _prepare_scratch_dirs(self) -> None:
        for d in (self.scratch_dir, self.tmp_dir, self.artifacts_stage_dir, self.bin_dir):
            d.mkdir(parents=True, exist_ok=True)
        write_module_shim(self.bin_dir, "dream", "btr.dream_cli", python_executable=("python3" if self.backend == "docker" else sys.executable), windows=(os.name == "nt" and self.backend != "docker"))

    def validate(self) -> None:
        self._docker_exec.validate() if self._docker_exec is not None else super().validate()

    def map_path(self, host_path: Path) -> str:
        return self._docker_exec.map_path(host_path) if self._docker_exec is not None else str(host_path)

    def unmap_path(self, guest_path: str) -> Path | None:
        return self._docker_exec.unmap_path(guest_path) if self._docker_exec is not None else Path(guest_path).expanduser().resolve()

    def allowed_attachment_roots(self, *, workdir: Path, session_dir: Path) -> tuple[Path, ...]:
        _ = workdir, session_dir
        return (self.scratch_dir.expanduser().resolve(),)

    def context_paths(self, *, workdir: Path, session_dir: Path, memory_db: Path, transcript_path: Path | None = None) -> ShellContextPaths:
        return (self._docker_exec or super()).context_paths(workdir=workdir, session_dir=session_dir, memory_db=memory_db, transcript_path=transcript_path)

    def cancel(self) -> None:
        if self._docker_exec is not None:
            self._docker_exec.cancel()
        super().cancel()

    async def aclose(self) -> None:
        if self._docker_exec is not None:
            await self._docker_exec.stop()

    def _prepare_run(self, env: Mapping[str, str]) -> dict[str, str]:
        self._prepare_scratch_dirs()
        out, bin_str = scrub_secret_env(env), str(self.bin_dir)
        out["PATH"] = os.pathsep.join([bin_str, *(p for p in out.get("PATH", "").split(os.pathsep) if p and p != bin_str)])
        out.update(TMPDIR=str(self.tmp_dir), BTR_DREAM_RUN_ID=self.dream_id, BTR_DREAM_STAGE_DIR=str(self.scratch_dir), BTR_DREAM_MAX_ARTIFACT_BYTES=str(self.max_artifact_bytes))
        return out

    def _prepare_artifact_op(self, op: Mapping[str, Any]) -> dict[str, Any]:
        staged_name = str(op.get("staged_file") or "").strip()
        if not staged_name or any(c in staged_name for c in ("/", "\\", "\x00")) or ".." in staged_name:
            raise ValueError(f"invalid staged_file name: {staged_name!r}")
        staged_path = self.artifacts_stage_dir / staged_name
        data = _read_regular_file_nofollow(staged_path, allowed_root=self.artifacts_stage_dir, max_bytes=self.max_artifact_bytes)
        digest, raw_dest = hashlib.sha256(data).hexdigest(), str(op.get("artifact_name") or staged_name)
        dest_name = sanitize_artifact_filename(raw_dest)
        self.artifacts_dest_dir.mkdir(parents=True, exist_ok=True)
        dest_root = canonical_path(self.artifacts_dest_dir)
        dest_path = canonical_path(dest_root / dest_name)
        if not dest_path.is_relative_to(dest_root) or dest_path == dest_root:
            raise ValueError(f"artifact destination {dest_name!r} escapes artifacts directory")
        if dest_path.is_file():
            with contextlib.suppress(OSError):
                if dest_path.read_bytes() != data:
                    dest_name = f"{dest_path.stem[:140]}_{digest[:8]}{dest_path.suffix[:20]}"
                    dest_path = canonical_path(dest_root / dest_name)
        write_bytes_atomic(dest_path, data)
        with contextlib.suppress(OSError):
            staged_path.unlink(missing_ok=True)
        guessed = mimetypes.guess_type(dest_name)[0] or "application/octet-stream"
        payload = {**(dict(op["payload"]) if isinstance(op.get("payload"), Mapping) else {}), "path": str(dest_path), "sha256": digest, "size_bytes": len(data), "media_type": str(op.get("media_type") or guessed).strip() or guessed, "source_name": raw_dest}
        return {k: v for k, v in op.items() if k != "staged_file"} | {"op": "artifact", "kind": str(op.get("kind") or "artifact"), "payload": payload}

    def flush_staged_ops(self) -> DreamFlushSummary:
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
            return DreamFlushSummary(staged_found=True, errors=("staging file must be a regular file (symlinks rejected)",))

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
            raw_bytes = _read_regular_file_nofollow(flushing_path, allowed_root=self.scratch_dir, max_bytes=MAX_STAGED_OPS_BYTES)
            for line_no, raw_line in enumerate(raw_bytes.decode("utf-8", errors="replace").splitlines(), 1):
                if not (s := raw_line.strip()):
                    continue
                try:
                    item = json.loads(s)
                except ValueError as exc:
                    errors.append(f"line {line_no}: malformed JSON ({exc})")
                    continue
                if not isinstance(item, dict):
                    errors.append(f"line {line_no}: expected JSON object")
                    continue
                batch = list(item["ops"]) if (str(item.get("op") or "").strip().lower() == "batch" and isinstance(item.get("ops"), list)) else [item]
                for sub_idx, raw_op in enumerate(batch):
                    if not isinstance(raw_op, dict):
                        errors.append(f"line {line_no}[{sub_idx}]: op must be an object")
                    elif str(raw_op.get("op") or "").strip().lower() == "artifact" and raw_op.get("staged_file"):
                        try:
                            valid_ops.append(self._prepare_artifact_op(raw_op))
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

        committed = upserted = archived = 0
        ids: list[str] = []
        if valid_ops:
            try:
                res = self.store.apply_dream_ops(valid_ops, default_dream_id=self.dream_id, skip_invalid=True)
                committed, upserted, archived, ids = int(res["committed"]), int(res["upserted"]), int(res["archived"]), list(res["ids"])
                errors += [*(f"archive target {m!r} not found" for m in res.get("missing_archive_ids", ())), *(str(e) for e in res.get("errors", ()))]
            except Exception as exc:
                errors.append(f"commit failed: {exc}")
        self.total_ops_committed += committed
        self.total_flush_errors += len(errors)
        return DreamFlushSummary(staged_found=True, committed=committed, upserted=upserted, archived=archived, artifacts_copied=artifacts_copied, ids=tuple(ids), errors=tuple(errors))

    def _flush_post_run_hook(self, res: ShellResult) -> ShellResult:
        summary = self.flush_staged_ops()
        if not summary.staged_found:
            return res
        footer = summary.format_footer()
        full = f"{res.full_text.rstrip()}\n{footer}\n" if res.full_text.strip() else f"{footer}\n"
        return replace(res, shown_output=f"{res.shown_output}\n{footer}" if res.shown_output else footer, full_text=full, full_chars=len(full))

    async def run(self, command: str, *, cwd: Path, timeout_s: int, out_file: Path, env: dict[str, str], max_chars: int = 40_000) -> ShellResult:
        if self._docker_exec is not None:
            return self._flush_post_run_hook(await self._docker_exec.run(f'export PATH="/btr_home/dreams/.bin:$PATH"; {command}', cwd=cwd, timeout_s=timeout_s, out_file=out_file, env=self._prepare_run(env), max_chars=max_chars))
        return await super().run(command, cwd=cwd, timeout_s=timeout_s, out_file=out_file, env=env, max_chars=max_chars)
