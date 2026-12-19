"""In-process sliding-window rate limiter.

Limits how often one client (by IP address) may call the authentication
endpoints. It slows down password guessing and mass registration from a
single address; account lockout covers guessing against one account from
many addresses.

Limitations (documented, accepted for now):

* State lives in this process. With several workers or replicas each keeps
  its own count, so the effective limit is multiplied. Production should
  also rate-limit at the reverse proxy, or move this to a shared store.
* Behind a reverse proxy every request seems to come from the proxy unless
  Uvicorn is started with ``--proxy-headers`` and ``--forwarded-allow-ips``
  set to the proxy's address. ``X-Forwarded-For`` is never trusted here
  directly, because clients can forge it.
"""

import math
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass

WINDOW_SECONDS = 60.0
# Upper bound on tracked clients, so a flood of distinct addresses cannot
# exhaust memory. The least recently seen client is forgotten first.
MAX_TRACKED_KEYS = 10_000


@dataclass(frozen=True, slots=True)
class RateLimitResult:
    allowed: bool
    retry_after_seconds: int = 0


class SlidingWindowRateLimiter:
    """At most ``limit`` hits per key within any ``window_seconds`` interval."""

    def __init__(
        self,
        limit: int,
        *,
        window_seconds: float = WINDOW_SECONDS,
        max_keys: int = MAX_TRACKED_KEYS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        self.limit = limit
        self.window_seconds = window_seconds
        self._max_keys = max_keys
        self._clock = clock
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def hit(self, key: str) -> RateLimitResult:
        """Record one request for ``key`` unless it is over the limit.

        Rejected requests are not recorded, so a client that keeps retrying
        is let in again as soon as its oldest counted request leaves the
        window.
        """
        now = self._clock()
        window_start = now - self.window_seconds
        with self._lock:
            hits = self._hits.get(key)
            if hits is None:
                hits = deque()
                self._hits[key] = hits
                self._evict_if_full()
            else:
                self._hits.move_to_end(key)
            while hits and hits[0] <= window_start:
                hits.popleft()
            if len(hits) >= self.limit:
                retry_after = hits[0] + self.window_seconds - now
                return RateLimitResult(False, max(1, math.ceil(retry_after)))
            hits.append(now)
            return RateLimitResult(True)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()

    def __len__(self) -> int:
        return len(self._hits)

    def _evict_if_full(self) -> None:
        while len(self._hits) > self._max_keys:
            self._hits.popitem(last=False)
