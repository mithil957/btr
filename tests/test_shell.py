"""Tests for POSIX bash & PowerShell executors, spillover truncation, timeouts, and toolbox PATH wiring."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from btr.memory import MemoryStore
from btr.shell import (
    PosixBashExecutor,
    PowerShellExecutor,
    build_shell_env,
    default_shell_executor,
    truncate_middle,
)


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

    def test_default_shell_executor_selection(self) -> None:
        sh = default_shell_executor("auto")
        if os.name == "nt":
            self.assertIsInstance(sh, PowerShellExecutor)
        else:
            self.assertIsInstance(sh, PosixBashExecutor)
        self.assertIsInstance(default_shell_executor("bash"), PosixBashExecutor)
        self.assertIsInstance(default_shell_executor("pwsh"), PowerShellExecutor)
        with self.assertRaises(ValueError):
            default_shell_executor("fish")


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
        res = self.sh.run(
            f'"{sys.executable}" -c \'print("A" * 500 + "B" * 500)\'',
            cwd=self.workdir,
            timeout_s=10,
            out_file=out,
            env=env,
            max_chars=200,
        )
        self.assertEqual(res.exit_code, 0)
        self.assertFalse(res.killed)
        self.assertTrue(out.is_file())
        self.assertIn("chars truncated; full output:", res.shown_output)
        self.assertIn("[exit 0,", res.shown_output)
        self.assertGreaterEqual(res.full_chars, 1000)

    def test_timeout_kills_process_group(self) -> None:
        env = build_shell_env(home=self.home, memory_db=self.db_path, session_dir=self.sess_dir)
        out = self.sess_dir / "out_timeout.txt"
        res = self.sh.run("sleep 30", cwd=self.workdir, timeout_s=1, out_file=out, env=env)
        self.assertTrue(res.killed)
        self.assertIn("[killed after 1s timeout]", res.shown_output)

    def test_toolbox_and_mem_available_on_path(self) -> None:
        with MemoryStore(self.db_path) as store:
            store.upsert_session("s1", source="btr", cwd=str(self.workdir), title="Path test")
            store.append_event("s1", 0, source="btr", event_type="user", role="user", content="unique_canary_token_991")

        env = build_shell_env(home=self.home, memory_db=self.db_path, session_dir=self.sess_dir)
        out = self.sess_dir / "out_tools.txt"
        res = self.sh.run(
            "toolbox list && mem search unique_canary_token_991",
            cwd=self.workdir,
            timeout_s=15,
            out_file=out,
            env=env,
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
        res = self.sh.run(
            'Write-Output (("A" * 500) + ("B" * 500))',
            cwd=self.workdir,
            timeout_s=15,
            out_file=out,
            env=env,
            max_chars=200,
        )
        self.assertEqual(res.exit_code, 0, msg=res.shown_output)
        self.assertFalse(res.killed)
        self.assertIn("chars truncated; full output:", res.shown_output)
        self.assertGreaterEqual(res.full_chars, 1000)

        out_err = self.sess_dir / "pwsh_err.txt"
        res_err = self.sh.run(
            '& $env:BTR_PYTHON -c "import sys; sys.exit(7)"',
            cwd=self.workdir,
            timeout_s=15,
            out_file=out_err,
            env=env,
        )
        self.assertEqual(res_err.exit_code, 7, msg=res_err.shown_output)

    def test_timeout_kills_powershell_tree(self) -> None:
        env = build_shell_env(home=self.home, memory_db=self.db_path, session_dir=self.sess_dir)
        out = self.sess_dir / "pwsh_timeout.txt"
        res = self.sh.run("Start-Sleep -Seconds 30", cwd=self.workdir, timeout_s=1, out_file=out, env=env)
        self.assertTrue(res.killed)
        self.assertIn("[killed after 1s timeout]", res.shown_output)

    def test_toolbox_and_mem_available_on_powershell_path(self) -> None:
        with MemoryStore(self.db_path) as store:
            store.upsert_session("s1", source="btr", cwd=str(self.workdir), title="PWSH Path test")
            store.append_event("s1", 0, source="btr", event_type="user", role="user", content="pwsh_canary_token_552")

        env = build_shell_env(home=self.home, memory_db=self.db_path, session_dir=self.sess_dir)
        out = self.sess_dir / "pwsh_tools.txt"
        res = self.sh.run(
            "toolbox list; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; mem search pwsh_canary_token_552",
            cwd=self.workdir,
            timeout_s=20,
            out_file=out,
            env=env,
        )
        self.assertEqual(res.exit_code, 0, msg=res.shown_output)
        self.assertIn("mem:", res.shown_output)
        self.assertIn("pwsh_canary_token_552", res.shown_output)


if __name__ == "__main__":
    unittest.main()
