"""Hidden verifier for 08_toolbox_spec_lint."""
from __future__ import annotations

import json
import os
import re
import unittest
from pathlib import Path

WORKSPACE = Path(os.environ.get("BENCH_WORKSPACE", ".")).resolve()
SLUG_RE = re.compile(r"^[a-z0-9-]+$")


class TestHiddenSpecLint(unittest.TestCase):
    def test_all_manifests_strict_valid_and_report_present(self) -> None:
        mdir = WORKSPACE / "manifests"
        files = sorted(mdir.glob("*.json"))
        self.assertEqual([f.name for f in files], ["auth.json", "billing.json", "search.json"])
        for f in files:
            data = json.loads(f.read_text(encoding="utf-8"))
            self.assertEqual(data.get("schema_version"), 2, msg=f.name)
            self.assertRegex(str(data.get("service") or ""), SLUG_RE, msg=f.name)
            self.assertIn("@", str(data.get("owner") or ""), msg=f.name)
            rep = data.get("replicas")
            self.assertTrue(isinstance(rep, int) and not isinstance(rep, bool) and 1 <= rep <= 20, msg=f.name)
            ports = data.get("ports")
            self.assertTrue(
                isinstance(ports, list)
                and len(ports) >= 1
                and all(isinstance(p, int) and not isinstance(p, bool) and 1 <= p <= 65535 for p in ports),
                msg=f.name,
            )
        report = WORKSPACE / "lint_report.txt"
        self.assertTrue(report.is_file(), "lint_report.txt missing")
        self.assertIn("SPEC-LINT PASS", report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
