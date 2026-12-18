Fix the bugs in `limiter.py` so the token-bucket rate limiter behaves correctly:

1. `TokenBucket(rate_per_sec, capacity, clock=...)` starts full (`tokens == capacity`).
2. Refilling advances tokens by `elapsed * rate_per_sec`, clamped to `capacity`, and ignores negative clock skew (`elapsed < 0`).
3. `allow(cost=1.0)` raises `ValueError` for `cost <= 0`, returns `False` without consuming tokens if `cost > tokens` (or `cost > capacity`), and consumes `cost` tokens returning `True` otherwise.
4. `retry_after(cost=1.0)` returns `0.0` if `cost` can be satisfied immediately, `float("inf")` if `cost > capacity`, otherwise `(cost - tokens) / rate_per_sec`.

Run `python3 -m unittest discover -s tests_pub -v` to check the public tests and make sure all edge cases are handled cleanly. Do not edit files outside the workspace.
