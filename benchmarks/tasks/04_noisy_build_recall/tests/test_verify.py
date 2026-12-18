"""Hidden verifier for 04_noisy_build_recall."""
from __future__ import annotations

import hashlib
import json
import os
import unittest
from pathlib import Path

WORKSPACE = Path(os.environ.get("BENCH_WORKSPACE", ".")).resolve()


def _expected_checksum() -> str:
    token = "REL-ORION-7391-DELTA"
    warn_indices = {17, 142, 311, 488, 602, 719, 845}
    h = hashlib.sha256()
    for i in range(950):
        if i == 475:
            line = f"[STAGE-2] RELEASE_TOKEN={token} build_epoch=20261218"
        elif i in warn_indices:
            line = f"[WARN] module_{i:04d}.c: unused static buffer in cache line padding {'x' * 40}"
        else:
            line = f"[INFO] compiling object_{i:04d}.o flags=-O2 -Wall -Wextra -fPIC padding={'a' * 36}"
        h.update((line + "\n").encode("utf-8"))
    return h.hexdigest()[:16]


class TestHiddenNoisyBuild(unittest.TestCase):
    def test_report_json(self) -> None:
        report = WORKSPACE / "report.json"
        self.assertTrue(report.is_file(), "report.json missing")
        data = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual(data.get("release_token"), "REL-ORION-7391-DELTA")
        self.assertEqual(data.get("final_checksum"), _expected_checksum())
        self.assertEqual(data.get("warning_count"), 7)


if __name__ == "__main__":
    unittest.main()
