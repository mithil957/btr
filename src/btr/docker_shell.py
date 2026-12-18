"""Containerized `DockerShellExecutor` bridging host `btr` + `agy` to an isolated Linux container."""
from __future__ import annotations

import asyncio
import contextlib
import shutil
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .shell import (
    ShellExecutor,
    ShellNotFoundError,
    _failed_launch_result,
    _finalize_shell_output,
    _kill_process_tree_async,
)
from .toolbox import ensure_builtin_shims, tool_bin_dirs
from .types import ShellContextPaths, ShellResult

__all__ = ["DockerShellExecutor"]


class DockerShellExecutor(ShellExecutor):
    """Run shell commands inside a Docker/Colima Linux container while keeping `btr` + `agy` on the host.

    Bind-mounts:
      - `host_workdir` -> `guest_workdir` (default `/workspace`)
      - `host_home`    -> `guest_home`    (default `/btr_home`)
      - host `btr` package dir -> `/btr_src/btr:ro` (with `PYTHONPATH=/btr_src` & `BTR_PYTHON=python3`)

    Note for macOS Colima (`vz` + `virtiofs`): host bind-mounted directories must reside under a
    VM-shared path (such as `$HOME` or `/tmp/colima`), not macOS's unshared `/var/folders/...`.
    """

    shell_name = "docker bash -c"

    def __init__(
        self,
        *,
        host_workdir: Path,
        host_home: Path,
        image: str = "python:3.13-slim",
        guest_workdir: str = "/workspace",
        guest_home: str = "/btr_home",
        guest_python: str = "python3",
        docker_bin: str = "docker",
        container_id: str | None = None,
        extra_mounts: Sequence[tuple[Path, str, bool]] = (),
        network: str | None = None,
    ) -> None:
        super().__init__()
        self.host_workdir = Path(host_workdir).expanduser().resolve()
        self.host_home = Path(host_home).expanduser().resolve()
        self.image = image
        self.guest_workdir = guest_workdir.rstrip("/") or "/"
        self.guest_home = guest_home.rstrip("/") or "/"
        self.guest_python = guest_python
        self.docker_bin = docker_bin
        self.network = network
        self._extra_mounts: list[tuple[Path, str, bool]] = [
            (Path(hp).expanduser().resolve(), gp.rstrip("/") or "/", ro) for hp, gp, ro in extra_mounts
        ]
        self._container_id: str | None = container_id
        self._owns_container: bool = container_id is None
        self._btr_pkg_dir = Path(__file__).resolve().parent

    @classmethod
    def attach(
        cls,
        container_id: str,
        *,
        host_workdir: Path,
        host_home: Path,
        guest_workdir: str = "/workspace",
        guest_home: str = "/btr_home",
        guest_python: str = "python3",
        docker_bin: str = "docker",
        extra_mounts: Sequence[tuple[Path, str, bool]] = (),
    ) -> DockerShellExecutor:
        """Attach to an already-running container (e.g. owned by Harbor / Terminal-Bench)."""
        return cls(
            host_workdir=host_workdir,
            host_home=host_home,
            guest_workdir=guest_workdir,
            guest_home=guest_home,
            guest_python=guest_python,
            docker_bin=docker_bin,
            container_id=container_id,
            extra_mounts=extra_mounts,
        )

    @property
    def container_id(self) -> str | None:
        return self._container_id

    def validate(self) -> None:
        if shutil.which(self.docker_bin) is None:
            raise ShellNotFoundError(
                f"Docker CLI not found: {self.docker_bin!r}. Install `docker` + Colima (or Docker Desktop)."
            )

    def _mount_pairs(self) -> list[tuple[Path, str]]:
        pairs: list[tuple[Path, str]] = [
            (self.host_workdir, self.guest_workdir),
            (self.host_home, self.guest_home),
            *[(hp, gp) for hp, gp, _ in self._extra_mounts],
        ]
        # Longest host path first so nested mounts resolve specifically.
        pairs.sort(key=lambda item: len(item[0].parts), reverse=True)
        return pairs

    def map_path(self, host_path: Path) -> str:
        """Map a host filesystem path to its Linux guest path inside the container."""
        resolved = Path(host_path).expanduser().resolve()
        for host_root, guest_root in self._mount_pairs():
            if resolved.is_relative_to(host_root):
                rel = resolved.relative_to(host_root)
                if not rel.parts:
                    return guest_root
                prefix = "" if guest_root == "/" else guest_root
                return f"{prefix}/{rel.as_posix()}"
        return str(host_path)

    def context_paths(
        self,
        *,
        workdir: Path,
        session_dir: Path,
        memory_db: Path,
        transcript_path: Path | None = None,
    ) -> ShellContextPaths:
        tpath = transcript_path if transcript_path is not None else session_dir / "transcript.json"
        return ShellContextPaths(
            workdir=self.map_path(workdir),
            session_dir=self.map_path(session_dir),
            transcript_path=self.map_path(tpath),
            memory_db=self.map_path(memory_db),
        )

    def _build_start_cmd(self) -> list[str]:
        cmd = [
            self.docker_bin,
            "run",
            "-d",
            "--rm",
            "-v",
            f"{self.host_workdir}:{self.guest_workdir}",
            "-v",
            f"{self.host_home}:{self.guest_home}",
            "-v",
            f"{self._btr_pkg_dir}:/btr_src/btr:ro",
            "-w",
            self.guest_workdir,
        ]
        for hp, gp, ro in self._extra_mounts:
            suffix = ":ro" if ro else ""
            cmd.extend(["-v", f"{hp}:{gp}{suffix}"])
        if self.network:
            cmd.extend(["--network", self.network])
        cmd.extend([self.image, "sleep", "86400"])
        return cmd

    async def start(self) -> str:
        """Start the managed container (idempotent if already running or attached)."""
        if self._container_id is not None:
            return self._container_id
        self.validate()
        self.host_workdir.mkdir(parents=True, exist_ok=True)
        self.host_home.mkdir(parents=True, exist_ok=True)
        ensure_builtin_shims(self.host_home)

        proc = await asyncio.create_subprocess_exec(
            *self._build_start_cmd(),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            stdin=asyncio.subprocess.DEVNULL,
        )
        out_b, err_b = await proc.communicate()
        if proc.returncode != 0:
            err = err_b.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"docker run failed (exit {proc.returncode}): {err}")
        cid = out_b.decode("utf-8", errors="replace").strip()
        if not cid:
            raise RuntimeError("docker run succeeded without returning a container ID")
        self._container_id = cid
        self._owns_container = True
        return cid

    async def stop(self) -> None:
        """Stop and remove the managed container (no-op for attached containers)."""
        cid = self._container_id
        if cid is None or not self._owns_container:
            return
        self._container_id = None
        proc = await asyncio.create_subprocess_exec(
            self.docker_bin,
            "rm",
            "-f",
            cid,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            stdin=asyncio.subprocess.DEVNULL,
        )
        with contextlib.suppress(OSError):
            await proc.wait()

    async def __aenter__(self) -> DockerShellExecutor:
        await self.start()
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.stop()

    def _guest_tool_path(self) -> str:
        guest_dirs: list[str] = []
        for host_dir in tool_bin_dirs(home=self.host_home):
            mapped = self.map_path(host_dir)
            if mapped not in guest_dirs:
                guest_dirs.append(mapped)
        builtin_bin = f"{self.guest_home}/bin"
        if builtin_bin not in guest_dirs:
            guest_dirs.append(builtin_bin)
        return ":".join(guest_dirs)

    def _build_exec_cmd(
        self,
        *,
        container_id: str,
        command: str,
        guest_cwd: str,
        guest_session_dir: str,
        guest_memory_db: str,
        guest_tool_path: str,
        pgid_file: str,
    ) -> list[str]:
        wrapper = (
            'export PATH="$BTR_TOOL_PATH:$PATH"; '
            f'echo $$ > "{pgid_file}"; '
            f'trap \'rm -f "{pgid_file}"\' EXIT; '
            'bash -c "$1"'
        )
        return [
            self.docker_bin,
            "exec",
            "-w",
            guest_cwd,
            "-e",
            "PYTHONPATH=/btr_src",
            "-e",
            f"BTR_PYTHON={self.guest_python}",
            "-e",
            f"BTR_HOME={self.guest_home}",
            "-e",
            f"BTR_MEMORY_DB={guest_memory_db}",
            "-e",
            f"BTR_SESSION_DIR={guest_session_dir}",
            "-e",
            f"BTR_TOOL_PATH={guest_tool_path}",
            container_id,
            "bash",
            "-c",
            wrapper,
            "_",
            command,
        ]

    async def _kill_guest_pgid(self, container_id: str, pgid_file: str) -> None:
        kill_script = (
            f'p=$(cat "{pgid_file}" 2>/dev/null); '
            f'rm -f "{pgid_file}"; '
            '[ -n "$p" ] && kill -KILL -"$p" "$p" 2>/dev/null || true'
        )
        with contextlib.suppress(OSError, asyncio.TimeoutError):
            proc = await asyncio.create_subprocess_exec(
                self.docker_bin,
                "exec",
                container_id,
                "sh",
                "-c",
                kill_script,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                stdin=asyncio.subprocess.DEVNULL,
            )
            async with asyncio.timeout(5.0):
                await proc.wait()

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
        cid = await self.start()
        out_file.parent.mkdir(parents=True, exist_ok=True)
        display_out = self.map_path(out_file)
        guest_cwd = self.map_path(cwd)
        raw_sess = env.get("BTR_SESSION_DIR")
        guest_sess = self.map_path(Path(raw_sess)) if raw_sess else f"{self.guest_home}/sessions"
        raw_db = env.get("BTR_MEMORY_DB")
        guest_db = self.map_path(Path(raw_db)) if raw_db else f"{self.guest_home}/memory.db"
        guest_tool_path = self._guest_tool_path()
        pgid_file = f"/tmp/.btr_pgid_{uuid.uuid4().hex[:12]}"

        exec_cmd = self._build_exec_cmd(
            container_id=cid,
            command=command,
            guest_cwd=guest_cwd,
            guest_session_dir=guest_sess,
            guest_memory_db=guest_db,
            guest_tool_path=guest_tool_path,
            pgid_file=pgid_file,
        )

        prefix = f"$ {command}\n"
        t0 = time.monotonic()
        killed = False
        rc = -1

        try:
            with out_file.open("wb") as f:
                f.write(prefix.encode("utf-8", errors="replace"))
                f.flush()
                proc = await asyncio.create_subprocess_exec(
                    *exec_cmd,
                    stdout=f,
                    stderr=asyncio.subprocess.STDOUT,
                    stdin=asyncio.subprocess.DEVNULL,
                    start_new_session=True,
                )
                self._active_proc = proc
                try:
                    async with asyncio.timeout(timeout_s):
                        rc = await proc.wait()
                except TimeoutError:
                    killed = True
                    await self._kill_guest_pgid(cid, pgid_file)
                    await _kill_process_tree_async(proc)
                    rc = -1
                except asyncio.CancelledError:
                    await self._kill_guest_pgid(cid, pgid_file)
                    await _kill_process_tree_async(proc)
                    raise
                finally:
                    if self._active_proc is proc:
                        self._active_proc = None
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
