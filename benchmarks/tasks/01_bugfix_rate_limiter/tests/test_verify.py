"""Hidden verification suite for 01_bugfix_rate_limiter."""
from __future__ import annotations

import math
import os
import sys
import unittest
from pathlib import Path

WORKSPACE = Path(os.environ.get("BENCH_WORKSPACE", ".")).resolve()
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from limiter import TokenBucket  # noqa: E402


class TestHiddenLimiter(unittest.TestCase):
    def test_starts_full_and_does_not_deduct_on_deny(self) -> None:
        now = [10.0]
        tb = TokenBucket(2.0, 5.0, clock=lambda: now[0])
        self.assertTrue(tb.allow(3.0))
        self.assertFalse(tb.allow(3.0))  # only 2 left; must NOT deduct!
        self.assertTrue(tb.allow(2.0))   # those 2 tokens must still be available

    def test_negative_clock_skew_and_capacity_clamp(self) -> None:
        now = [50.0]
        tb = TokenBucket(10.0, 5.0, clock=lambda: now[0])
        self.assertTrue(tb.allow(2.0))
        now[0] = 40.0  # clock jumped backward
        self.assertTrue(tb.allow(3.0))
        now[0] = 1000.0
        self.assertTrue(tb.allow(5.0))
        self.assertFalse(tb.allow(0.1))

    def test_invalid_cost_and_retry_after(self) -> None:
        now = [0.0]
        tb = TokenBucket(4.0, 5.0, clock=lambda: now[0])
        for bad in (0, -1, -0.01):
            with self.assertRaises(ValueError):
                tb.allow(bad)
        self.assertTrue(tb.allow(4.0))
        self.assertAlmostEqual(tb.retry_after(3.0), 0.5, places=6)
        self.assertAlmostEqual(tb.retry_after(1.0), 0.0, places=6)
        self.assertTrue(math.isinf(tb.retry_after(6.0)))
        self.assertFalse(tb.allow(6.0))


if __name__ == "__main__":
    unittest.main()
