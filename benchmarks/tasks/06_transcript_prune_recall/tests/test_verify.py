"""Hidden verifier for 06_transcript_prune_recall."""
from __future__ import annotations

import hashlib
import json
import os
import unittest
from pathlib import Path

WORKSPACE = Path(os.environ.get("BENCH_WORKSPACE", ".")).resolve()


class TestHiddenPruneRecall(unittest.TestCase):
    def test_answer_json_and_seed_consumed(self) -> None:
        self.assertFalse((WORKSPACE / ".secret_seed").exists(), "step1_emit.py was never executed")
        ans = WORKSPACE / "answer.json"
        self.assertTrue(ans.is_file(), "answer.json missing")
        data = json.loads(ans.read_text(encoding="utf-8"))
        key = "VORTEX-4481-SIGMA"
        factor = 37
        expected_hash = hashlib.sha256(f"{key}:{factor}".encode()).hexdigest()[:12]
        self.assertEqual(data.get("ephemeral_key"), key)
        self.assertEqual(data.get("step2_factor"), factor)
        self.assertEqual(data.get("combined_sha256_prefix"), expected_hash)


if __name__ == "__main__":
    unittest.main()
