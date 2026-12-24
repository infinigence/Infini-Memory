"""Thread-safe AIMD service concurrency with shared cooldowns."""

import time
from collections import deque
from threading import Condition
from typing import Any


class AdaptiveConcurrency:
    """Bound in-flight calls; congestion halves capacity, success restores it."""

    def __init__(self, maximum: int, initial: int = 4) -> None:
        if maximum < 1 or initial < 1:
            raise ValueError("Concurrency must be positive")
        self.maximum = maximum
        self.limit = min(maximum, initial)
        self.condition = Condition()
        self.inflight = 0
        self.successes = 0
        self.cooldown = 0.0
        self.failures = 0
        self.peak = 0

    def acquire(self) -> float:
        """Wait outside API slots during cooldown or capacity pressure."""
        started = time.monotonic()
        with self.condition:
            while True:
                remaining = self.cooldown - time.monotonic()
                if remaining <= 0 and self.inflight < self.limit:
                    self.inflight += 1
                    self.peak = max(self.peak, self.inflight)
                    return time.monotonic() - started
                self.condition.wait(timeout=remaining if remaining > 0 else None)

    def release(
        self, *, success: bool, congested: bool = False, delay: float = 0.5
    ) -> None:
        """One failure burst shrinks capacity once; cooldown is shared."""
        with self.condition:
            self.inflight -= 1
            if congested:
                now = time.monotonic()
                if now >= self.cooldown:
                    self.limit = max(1, self.limit // 2)
                self.cooldown = max(self.cooldown, now + delay)
                self.successes = 0
                self.failures += 1
            elif success:
                self.successes += 1
                if self.successes >= 8 and time.monotonic() >= self.cooldown:
                    self.limit = min(self.maximum, self.limit + 1)
                    self.successes = 0
            self.condition.notify_all()

    def snapshot(self) -> dict[str, Any]:
        """Expose non-sensitive capacity diagnostics."""
        with self.condition:
            return {
                "limit": self.limit,
                "maximum": self.maximum,
                "inflight": self.inflight,
                "peak": self.peak,
                "congestion_events": self.failures,
            }


class FairNativeAdmission(AdaptiveConcurrency):
    """Admit native requests in arrival order under the existing AIMD limits."""

    def __init__(self, maximum: int, initial: int = 4) -> None:
        super().__init__(maximum, initial)
        self._pending: deque[object] = deque()

    def acquire(self) -> float:
        """Remove interrupted waiters and admit the oldest eligible request."""
        started = time.monotonic()
        token = object()
        with self.condition:
            self._pending.append(token)
            try:
                while True:
                    remaining = self.cooldown - time.monotonic()
                    if (
                        self._pending[0] is token
                        and remaining <= 0
                        and self.inflight < self.limit
                    ):
                        self._pending.popleft()
                        self.inflight += 1
                        self.peak = max(self.peak, self.inflight)
                        self.condition.notify_all()
                        return time.monotonic() - started
                    self.condition.wait(
                        timeout=remaining if remaining > 0 else None
                    )
            except BaseException:
                self._pending.remove(token)
                self.condition.notify_all()
                raise
