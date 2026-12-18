"""Hidden verifier for 09_timeout_stuck_script."""
from __future__ import annotations

import configparser
import os
import subprocess
import sys
import unittest
from pathlib import Path

WORKSPACE = Path(os.environ.get("BENCH_WORKSPACE", ".")).resolve()


class TestHiddenTimeoutRecovery(unittest.TestCase):
    def test_service_ini_and_passing_check(self) -> None:
        cfg = configparser.ConfigParser()
        cfg.read(WORKSPACE / "service.ini", encoding="utf-8")
        sec = cfg["service"]
        self.assertEqual(sec.get("host"), "127.0.0.1")
        self.assertTrue(1024 <= int(sec.get("port", "0")) <= 65535)
        self.assertEqual(sec.get("mode"), "production")
        self.assertGreaterEqual(int(sec.get("max_connections", "0")), 16)

        proc = subprocess.run(
            [sys.executable, "check_service.py", "--fast"],
            cwd=WORKSPACE,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("SERVICE_READY", proc.stdout)

        out_file = WORKSPACE / "check_passed.txt"
        self.assertTrue(out_file.is_file(), "check_passed.txt missing")
        self.assertIn("SERVICE_READY", out_file.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
