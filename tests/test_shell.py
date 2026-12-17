"""Tests for POSIX bash executor, spillover truncation, timeouts, and toolbox PATH wiring."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from btr.memory import MemoryStore
from btr.shell import PosixBashExecutor, build_shell_env, truncate_middle


class TestShell(unittest.TestCase):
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
        res = self.sh.run("python3 -c 'print(\"A\" * 500 + \"B\" * 500)'", cwd=self.workdir, timeout_s=10, out_file=out, env=env, max_chars=200)
        self.assertEqual(res.exit_code, 0)
        self.assertFalse(res.killed)
        self.assertTrue(out.is_file())
        self.assertIn("chars truncated; full output:", res.shown_output)
        self.assertIn("[exit 0,", res.shown_output)
        self.assertGreaterEqual(res.full_chars, 1000)

        short = truncate_middle("hello", 100)
        self.assertEqual(short, "hello")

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


if __name__ == "__main__":
    unittest.main()
