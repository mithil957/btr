#!/usr/bin/env bash
set -euo pipefail
cat <<'EOF' > limiter.py
"""Token-bucket rate limiter."""
from __future__ import annotations

import time
from collections.abc import Callable


class TokenBucket:
    def __init__(
        self,
        rate_per_sec: float,
        capacity: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if rate_per_sec <= 0 or capacity <= 0:
            raise ValueError("rate_per_sec and capacity must be positive")
        self.rate_per_sec = float(rate_per_sec)
        self.capacity = float(capacity)
        self._clock = clock
        self.tokens = float(capacity)
        self._last_ts = self._clock()

    def _refill(self) -> None:
        now = self._clock()
        elapsed = now - self._last_ts
        if elapsed > 0:
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_sec)
            self._last_ts = now

    def allow(self, cost: float = 1.0) -> bool:
        if cost <= 0:
            raise ValueError("cost must be positive")
        self._refill()
        if cost > self.capacity or cost > self.tokens:
            return False
        self.tokens -= cost
        return True

    def retry_after(self, cost: float = 1.0) -> float:
        if cost <= 0:
            raise ValueError("cost must be positive")
        self._refill()
        if cost > self.capacity:
            return float("inf")
        if cost <= self.tokens:
            return 0.0
        return (cost - self.tokens) / self.rate_per_sec
EOF
python3 -m unittest discover -s tests_pub -v
