"""Public tests visible to the agent."""
from __future__ import annotations

import unittest

from limiter import TokenBucket


class TestPublicLimiter(unittest.TestCase):
    def test_starts_full_and_consumes(self) -> None:
        now = [100.0]
        tb = TokenBucket(rate_per_sec=2.0, capacity=5.0, clock=lambda: now[0])
        self.assertTrue(tb.allow(3.0))
        self.assertTrue(tb.allow(2.0))
        self.assertFalse(tb.allow(1.0))

    def test_refill_caps_at_capacity(self) -> None:
        now = [0.0]
        tb = TokenBucket(rate_per_sec=10.0, capacity=4.0, clock=lambda: now[0])
        self.assertTrue(tb.allow(4.0))
        now[0] = 10.0
        self.assertTrue(tb.allow(4.0))
        self.assertFalse(tb.allow(0.5))


if __name__ == "__main__":
    unittest.main()
