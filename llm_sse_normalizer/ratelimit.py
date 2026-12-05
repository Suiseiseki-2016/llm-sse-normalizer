"""Thread-safe per-tenant sliding-window RPM and concurrency rate limiter."""

from __future__ import annotations

import collections
import math
import threading
import time
from typing import Callable


class SlidingWindowRateLimiter:
    """Bounds per-tenant request rate and simultaneous in-flight streams."""

    def __init__(
        self,
        max_rpm: int = 180,
        max_concurrent: int = 24,
        window_seconds: float = 60.0,
        *,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.max_rpm = max_rpm
        self.max_concurrent = max_concurrent
        self.window_seconds = window_seconds
        self._clock = clock_fn or time.monotonic
        self._lock = threading.Lock()
        self._hits: dict[str, collections.deque[float]] = {}
        self._inflight: dict[str, int] = {}
        self._log_throttle: dict[str, tuple[float, int]] = {}

    def reset(self) -> None:
        """Clear all tracked per-tenant buckets and counters."""
        with self._lock:
            self._hits.clear()
            self._inflight.clear()
            self._log_throttle.clear()

    def acquire(self, key: str) -> tuple[bool, str, int]:
        """Attempt to reserve both a concurrency slot and RPM window token."""
        now = self._clock()
        with self._lock:
            dq = self._hits.get(key)
            if dq is not None:
                cutoff = now - self.window_seconds
                while dq and dq[0] <= cutoff:
                    dq.popleft()
                if not dq and self._inflight.get(key, 0) == 0:
                    self._hits.pop(key, None)
                    dq = None

            if self.max_concurrent > 0 and self._inflight.get(key, 0) >= self.max_concurrent:
                return False, "concurrency", 2

            if self.max_rpm > 0 and dq is not None and len(dq) >= self.max_rpm:
                retry_after = max(1, math.ceil(self.window_seconds - (now - dq[0])))
                return False, "rpm", retry_after

            if dq is None:
                dq = collections.deque()
                self._hits[key] = dq
            dq.append(now)
            self._inflight[key] = self._inflight.get(key, 0) + 1
            return True, "", 0

    def release(self, key: str) -> None:
        """Release an acquired concurrency slot once the upstream request finishes."""
        with self._lock:
            cur = self._inflight.get(key, 0)
            if cur <= 1:
                self._inflight.pop(key, None)
                dq = self._hits.get(key)
                if dq is not None and not dq:
                    self._hits.pop(key, None)
            else:
                self._inflight[key] = cur - 1

    def should_log_reject(self, key: str, reason: str, interval: float = 10.0) -> tuple[bool, int]:
        """Rate-limit noisy rejection logs per tenant and rejection category."""
        bucket = f"{key}:{reason}"
        now = self._clock()
        with self._lock:
            prev = self._log_throttle.get(bucket)
            if prev is None or (now - prev[0]) >= interval:
                suppressed = prev[1] if prev is not None else 0
                self._log_throttle[bucket] = (now, 0)
                return True, suppressed
            self._log_throttle[bucket] = (prev[0], prev[1] + 1)
            return False, 0
