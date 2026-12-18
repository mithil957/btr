"""Hidden verifier for 05_multi_log_forensics."""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

WORKSPACE = Path(os.environ.get("BENCH_WORKSPACE", ".")).resolve()


class TestHiddenForensics(unittest.TestCase):
    def test_diagnosis_json(self) -> None:
        p = WORKSPACE / "diagnosis.json"
        self.assertTrue(p.is_file(), "diagnosis.json missing")
        data = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(data.get("request_id"), "req-94821")
        self.assertEqual(data.get("endpoint"), "/v2/checkout/finalize")
        self.assertEqual(data.get("deploy_tag"), "rel-2026.12.18a")
        self.assertEqual(data.get("commit_sha"), "9f8e7d6c5b4a")
        self.assertEqual(data.get("status_503_count"), 5)


if __name__ == "__main__":
    unittest.main()
