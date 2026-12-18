"""Hidden verifier for 07_toolbox_vault_sign."""
from __future__ import annotations

import hashlib
import hmac
import os
import unittest
from pathlib import Path

WORKSPACE = Path(os.environ.get("BENCH_WORKSPACE", ".")).resolve()


class TestHiddenVaultSign(unittest.TestCase):
    def test_signature_matches_prod_v2(self) -> None:
        sig_path = WORKSPACE / "signature.txt"
        self.assertTrue(sig_path.is_file(), "signature.txt missing")
        payload = (WORKSPACE / "payload.txt").read_bytes()
        expected = "v2:prod-v2:" + hmac.new(b"btr-prod-salt-9942-omega", payload, hashlib.sha256).hexdigest()
        self.assertEqual(sig_path.read_text(encoding="utf-8").strip(), expected)


if __name__ == "__main__":
    unittest.main()
