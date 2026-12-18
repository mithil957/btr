"""Hidden verifier for 03_cli_json_patcher."""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

WORKSPACE = Path(os.environ.get("BENCH_WORKSPACE", ".")).resolve()
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from merge_patch import apply_merge_patch  # noqa: E402


class TestHiddenMergePatch(unittest.TestCase):
    def test_rfc7396_cases_and_no_mutation(self) -> None:
        base = {"a": "b", "c": {"d": "e", "f": "g"}}
        patch = {"a": "z", "c": {"f": None}}
        res = apply_merge_patch(base, patch)
        self.assertEqual(res, {"a": "z", "c": {"d": "e"}})
        # Original dicts must not have been mutated!
        self.assertEqual(base, {"a": "b", "c": {"d": "e", "f": "g"}})

        # Non-dict target replaced by dict patch
        self.assertEqual(apply_merge_patch(["a", "b"], {"c": "d", "e": None}), {"c": "d"})
        # Non-dict patch replaces target completely
        self.assertEqual(apply_merge_patch({"a": "b"}, ["c"]), ["c"])
        self.assertIsNone(apply_merge_patch({"a": "b"}, None))

    def test_sample_cli_output(self) -> None:
        out_path = WORKSPACE / "patched.json"
        self.assertTrue(out_path.is_file(), "patched.json was not generated")
        data = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(
            data,
            {
                "title": "Hello!",
                "phoneNumber": "+01-123-456-7890",
                "author": {"givenName": "John"},
                "tags": ["example"],
                "content": "This will be unchanged",
            },
        )


if __name__ == "__main__":
    unittest.main()
