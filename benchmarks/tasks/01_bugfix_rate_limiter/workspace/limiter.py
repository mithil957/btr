"""Token-bucket rate limiter (contains intentional bugs for benchmark)."""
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
        self.tokens = 0.0  # BUG 1: should start full (capacity)
        self._last_ts = self._clock()

    def _refill(self) -> None:
        now = self._clock()
        elapsed = now - self._last_ts
        # BUG 2: negative elapsed shrinks tokens; BUG 3: missing clamp to capacity
        self.tokens = self.tokens + elapsed * self.rate_per_sec
        self._last_ts = now

    def allow(self, cost: float = 1.0) -> bool:
        self._refill()
        # BUG 4: missing validation for cost <= 0; consumes tokens even when failing
        self.tokens -= cost
        return self.tokens >= 0

    def retry_after(self, cost: float = 1.0) -> float:
        if cost <= 0:
            raise ValueError("cost must be positive")
        self._refill()
        if cost <= self.tokens:
            return 0.0
        # BUG 5: forgets cost > capacity -> inf
        return (cost - self.tokens) / self.rate_per_sec
