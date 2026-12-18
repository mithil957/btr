"""Tests for async POSIX bash & PowerShell executors, spillover truncation, timeouts, cancellation, and toolbox PATH wiring."""
from __future__ import annotations

import asyncio
import contextlib
import io
import os
import shutil
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from btr.agent import Agent
from btr.cli import main as cli_main
from btr.memory import MemoryStore
from btr.providers.base import Provider, TurnResult, Usage
from btr.shell import (
    PosixBashExecutor,
    PowerShellExecutor,
    ShellNotFoundError,
    build_shell_env,
    default_shell_executor,
    truncate_middle,
)
from btr.types import ShellContextPaths


class _DummyProvider(Provider):
    name = "dummy"

    async def step(self, items, *, session_header: str, reset: bool = False) -> TurnResult:
        return TurnResult(text="ok", tool_calls=[], usage=Usage())


class _MappedPosixShell(PosixBashExecutor):
    """Test double simulating DockerShellExecutor host->guest path translation."""

    def __init__(self, host_root: Path, guest_root: str = "/guest") -> None:
        super().__init__()
        self._host_root = host_root.resolve()
        self._guest_root = guest_root.rstrip("/")

    def map_path(self, host_path: Path) -> str:
        rel = host_path.resolve().relative_to(self._host_root).as_posix()
        return f"{self._guest_root}/{rel}"


class TestShellHelpers(unittest.TestCase):
    def test_truncate_middle_and_env_python(self) -> None:
        self.assertEqual(truncate_middle("hello", 100), "hello")
        trunc = truncate_middle("A" * 50 + "B" * 50, 20, full_path="/tmp/out.txt")
        self.assertIn("80 chars truncated; full output: /tmp/out.txt", trunc)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = build_shell_env(home=root, memory_db=root / "memory.db", session_dir=root / "s1")
            self.assertEqual(env["BTR_PYTHON"], sys.executable)

    def test_powershell_wrap_script_sets_utf8_path_and_exit_propagation(self) -> None:
        wrapped = PowerShellExecutor._wrap_script("Write-Output 'hi'")
        self.assertIn("UTF8Encoding", wrapped)
        self.assertIn("BTR_TOOL_PATH", wrapped)
        self.assertIn("LASTEXITCODE", wrapped)
        self.assertIn("Write-Output 'hi'", wrapped)

    def test_default_shell_executor_selection_and_validation(self) -> None:
        sh = default_shell_executor("auto")
        if os.name == "nt":
            self.assertIsInstance(sh, PowerShellExecutor)
        else:
            self.assertIsInstance(sh, PosixBashExecutor)
            self.assertEqual(sh.shell_name, "bash -c")
            self.assertIsInstance(default_shell_executor("bash"), PosixBashExecutor)

        with self.assertRaises(ValueError):
            default_shell_executor("fish")

        with mock.patch("btr.shell.shutil.which", return_value=None), self.assertRaises(ShellNotFoundError):
            default_shell_executor("pwsh")

        with tempfile.TemporaryDirectory() as tmp:
            fake_pwsh = Path(tmp) / ("pwsh.exe" if os.name == "nt" else "pwsh")
            fake_pwsh.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            if os.name != "nt":
                fake_pwsh.chmod(fake_pwsh.stat().st_mode | stat.S_IXUSR)
            with mock.patch("btr.shell.shutil.which", return_value=str(fake_pwsh)):
                pwsh_exec = default_shell_executor("pwsh")
                self.assertIsInstance(pwsh_exec, PowerShellExecutor)

    def test_missing_shell_fails_fast_at_cli_without_creating_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            stderr_buf = io.StringIO()
            with (
                mock.patch("btr.shell.shutil.which", return_value=None),
                contextlib.redirect_stderr(stderr_buf),
            ):
                rc = cli_main(["--home", str(home), "--shell", "pwsh", "-p", "hello"])
            self.assertEqual(rc, 1)
            self.assertIn("not found", stderr_buf.getvalue().lower())
            sessions_dir = home / "sessions"
            self.assertEqual(list(sessions_dir.iterdir()) if sessions_dir.is_dir() else [], [])

    def test_shell_run_catches_oserror_as_failed_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = dict(os.environ)

            bad_bash = PosixBashExecutor("/nonexistent/btr_missing_bash")
            res_b = asyncio.run(bad_bash.run("echo hi", cwd=root, timeout_s=5, out_file=root / "b.txt", env=env))
            self.assertEqual(res_b.exit_code, -1)
            self.assertFalse(res_b.killed)
            self.assertIn("[exit -1,", res_b.shown_output)

            bad_pwsh = PowerShellExecutor("/nonexistent/btr_missing_pwsh")
            res_p = asyncio.run(bad_pwsh.run("Write-Output hi", cwd=root, timeout_s=5, out_file=root / "p.txt", env=env))
            self.assertEqual(res_p.exit_code, -1)
            self.assertFalse(res_p.killed)
            self.assertIn("[exit -1,", res_p.shown_output)

    def test_context_paths_mapping_hook(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            home = root / "home"
            workdir = root / "work"
            workdir.mkdir()

            local = PosixBashExecutor()
            local_paths = local.context_paths(
                workdir=workdir,
                session_dir=home / "sessions" / "s1",
                memory_db=home / "memory.db",
            )
            self.assertEqual(
                local_paths,
                ShellContextPaths(
                    workdir=str(workdir),
                    session_dir=str(home / "sessions" / "s1"),
                    transcript_path=str(home / "sessions" / "s1" / "transcript.json"),
                    memory_db=str(home / "memory.db"),
                ),
            )

            mapped = _MappedPosixShell(root, guest_root="/workspace_mount")
            agent = Agent(
                workdir=workdir,
                session_id="s-map",
                home=home,
                provider=_DummyProvider(),
                shell=mapped,
            )
            try:
                header = agent.session_header()
                self.assertIn("workdir: /workspace_mount/work", header)
                self.assertIn("transcript_path: /workspace_mount/home/sessions/s-map/transcript.json", header)
                self.assertIn("memory_db: /workspace_mount/home/memory.db", header)
            finally:
                agent.close(cleanup=False)


@unittest.skipIf(os.name == "nt" or not shutil.which("bash"), "POSIX bash not available")
class TestPosixBashShell(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.home = self.root / "home"
        self.home.mkdir()
        self.db_path = self.home / "memory.db"
        self.sess_dir = self.home / "sessions" / "s1"
        self.sess_dir.mkdir(parents=True)
        self.workdir = self.root / "work"
        self.workdir.mkdir()
        self.sh = PosixBashExecutor()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_basic_execution_and_truncation(self) -> None:
        env = build_shell_env(home=self.home, memory_db=self.db_path, session_dir=self.sess_dir)
        out = self.sess_dir / "out1.txt"
        res = asyncio.run(
            self.sh.run(
                f'"{sys.executable}" -c \'print("A" * 500 + "B" * 500)\'',
                cwd=self.workdir,
                timeout_s=10,
                out_file=out,
                env=env,
                max_chars=200,
            )
        )
        self.assertEqual(res.exit_code, 0)
        self.assertFalse(res.killed)
        self.assertTrue(out.is_file())
        self.assertIn("chars truncated; full output:", res.shown_output)
        self.assertIn("[exit 0,", res.shown_output)
        self.assertGreaterEqual(res.full_chars, 1000)

    def test_non_login_shell_has_low_overhead(self) -> None:
        env = build_shell_env(home=self.home, memory_db=self.db_path, session_dir=self.sess_dir)
        out = self.sess_dir / "out_fast.txt"
        res = asyncio.run(self.sh.run("true", cwd=self.workdir, timeout_s=5, out_file=out, env=env))
        self.assertEqual(res.exit_code, 0)
        self.assertLess(res.duration_s, 0.25, f"expected fast non-login bash -c, took {res.duration_s:.3f}s")

    def test_crlf_command_does_not_leak_prefix(self) -> None:
        env = build_shell_env(home=self.home, memory_db=self.db_path, session_dir=self.sess_dir)
        out = self.sess_dir / "out_crlf.txt"
        res = asyncio.run(
            self.sh.run("echo alpha # crlf\r\necho beta", cwd=self.workdir, timeout_s=5, out_file=out, env=env)
        )
        self.assertEqual(res.exit_code, 0, msg=res.shown_output)
        self.assertNotIn("$ echo", res.shown_output)
        self.assertNotIn("$ echo", res.full_text)
        self.assertEqual(res.full_text, "alpha\nbeta\n")

    def test_timeout_kills_process_group(self) -> None:
        env = build_shell_env(home=self.home, memory_db=self.db_path, session_dir=self.sess_dir)
        out = self.sess_dir / "out_timeout.txt"
        res = asyncio.run(self.sh.run("sleep 30", cwd=self.workdir, timeout_s=1, out_file=out, env=env))
        self.assertTrue(res.killed)
        self.assertIn("[killed after 1s timeout]", res.shown_output)

    def test_async_cancellation_kills_process_group_cleanly(self) -> None:
        env = build_shell_env(home=self.home, memory_db=self.db_path, session_dir=self.sess_dir)
        out = self.sess_dir / "out_cancel.txt"

        async def _scenario() -> None:
            task = asyncio.create_task(self.sh.run("sleep 30", cwd=self.workdir, timeout_s=30, out_file=out, env=env))
            await asyncio.sleep(0.05)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertIsNone(self.sh._active_proc)

        asyncio.run(_scenario())

    def test_toolbox_and_mem_available_on_path(self) -> None:
        with MemoryStore(self.db_path) as store:
            store.upsert_session("s1", source="btr", cwd=str(self.workdir), title="Path test")
            store.append_event("s1", 0, source="btr", event_type="user", role="user", content="unique_canary_token_991")

        env = build_shell_env(home=self.home, memory_db=self.db_path, session_dir=self.sess_dir)
        out = self.sess_dir / "out_tools.txt"
        res = asyncio.run(
            self.sh.run(
                "toolbox list && mem search unique_canary_token_991",
                cwd=self.workdir,
                timeout_s=15,
                out_file=out,
                env=env,
            )
        )
        self.assertEqual(res.exit_code, 0, msg=res.shown_output)
        self.assertIn("mem:", res.shown_output)
        self.assertIn("unique_canary_token_991", res.shown_output)


@unittest.skipUnless(shutil.which("pwsh") or shutil.which("powershell"), "PowerShell not available")
class TestPowerShell(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.home = self.root / "home"
        self.home.mkdir()
        self.db_path = self.home / "memory.db"
        self.sess_dir = self.home / "sessions" / "s1"
        self.sess_dir.mkdir(parents=True)
        self.workdir = self.root / "work"
        self.workdir.mkdir()
        self.sh = PowerShellExecutor()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_basic_execution_truncation_and_exit_codes(self) -> None:
        env = build_shell_env(home=self.home, memory_db=self.db_path, session_dir=self.sess_dir)
        out = self.sess_dir / "pwsh_out1.txt"
        res = asyncio.run(
            self.sh.run(
                'Write-Output (("A" * 500) + ("B" * 500))',
                cwd=self.workdir,
                timeout_s=15,
                out_file=out,
                env=env,
                max_chars=200,
            )
        )
        self.assertEqual(res.exit_code, 0, msg=res.shown_output)
        self.assertFalse(res.killed)
        self.assertIn("chars truncated; full output:", res.shown_output)
        self.assertGreaterEqual(res.full_chars, 1000)

        out_err = self.sess_dir / "pwsh_err.txt"
        res_err = asyncio.run(
            self.sh.run(
                '& $env:BTR_PYTHON -c "import sys; sys.exit(7)"',
                cwd=self.workdir,
                timeout_s=15,
                out_file=out_err,
                env=env,
            )
        )
        self.assertEqual(res_err.exit_code, 7, msg=res_err.shown_output)

    def test_timeout_kills_powershell_tree(self) -> None:
        env = build_shell_env(home=self.home, memory_db=self.db_path, session_dir=self.sess_dir)
        out = self.sess_dir / "pwsh_timeout.txt"
        res = asyncio.run(self.sh.run("Start-Sleep -Seconds 30", cwd=self.workdir, timeout_s=1, out_file=out, env=env))
        self.assertTrue(res.killed)
        self.assertIn("[killed after 1s timeout]", res.shown_output)

    def test_toolbox_and_mem_available_on_powershell_path(self) -> None:
        with MemoryStore(self.db_path) as store:
            store.upsert_session("s1", source="btr", cwd=str(self.workdir), title="PWSH Path test")
            store.append_event("s1", 0, source="btr", event_type="user", role="user", content="pwsh_canary_token_552")

        env = build_shell_env(home=self.home, memory_db=self.db_path, session_dir=self.sess_dir)
        out = self.sess_dir / "pwsh_tools.txt"
        res = asyncio.run(
            self.sh.run(
                "toolbox list; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; mem search pwsh_canary_token_552",
                cwd=self.workdir,
                timeout_s=20,
                out_file=out,
                env=env,
            )
        )
        self.assertEqual(res.exit_code, 0, msg=res.shown_output)
        self.assertIn("mem:", res.shown_output)
        self.assertIn("pwsh_canary_token_552", res.shown_output)


if __name__ == "__main__":
    unittest.main()
