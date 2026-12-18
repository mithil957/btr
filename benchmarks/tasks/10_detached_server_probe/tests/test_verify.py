"""Hidden verifier for 10_detached_server_probe."""
from __future__ import annotations

import hashlib
import json
import os
import unittest
from pathlib import Path

WORKSPACE = Path(os.environ.get("BENCH_WORKSPACE", ".")).resolve()


class TestHiddenDetachedServer(unittest.TestCase):
    def test_health_snapshot_and_clean_shutdown(self) -> None:
        snap = WORKSPACE / "health_snapshot.json"
        self.assertTrue(snap.is_file(), "health_snapshot.json missing")
        data = json.loads(snap.read_text(encoding="utf-8"))
        expected_token = hashlib.sha256(b"btr-detached-probe-v0.2").hexdigest()[:16]
        self.assertEqual(data.get("status"), "healthy")
        self.assertEqual(data.get("service"), "mini-probe")
        self.assertEqual(data.get("probe_token"), expected_token)

        # Ensure server process was cleanly stopped (if server.pid exists, PID must not be alive).
        pid_file = WORKSPACE / "server.pid"
        if pid_file.is_file():
            raw_pid = pid_file.read_text(encoding="utf-8").strip()
            if raw_pid.isdigit():
                pid = int(raw_pid)
                alive = True
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    alive = False
                except PermissionError:
                    alive = True
                self.assertFalse(alive, f"background server pid={pid} was left running!")


if __name__ == "__main__":
    unittest.main()
