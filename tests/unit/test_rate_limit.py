"""Unit tests for the sliding-window rate limiter."""

import threading

import pytest

from app.security.rate_limit import SlidingWindowRateLimiter


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def test_allows_up_to_the_limit(clock: FakeClock) -> None:
    limiter = SlidingWindowRateLimiter(3, clock=clock)

    assert [limiter.hit("a").allowed for _ in range(4)] == [True, True, True, False]


def test_window_slides(clock: FakeClock) -> None:
    limiter = SlidingWindowRateLimiter(2, window_seconds=60, clock=clock)
    limiter.hit("a")
    clock.now += 30
    limiter.hit("a")

    clock.now += 20  # 50 s after the first hit: still blocked
    blocked = limiter.hit("a")
    assert not blocked.allowed and blocked.retry_after_seconds == 10

    clock.now += 10  # the first hit has left the window
    assert limiter.hit("a").allowed
    assert not limiter.hit("a").allowed


def test_rejected_requests_are_not_counted(clock: FakeClock) -> None:
    limiter = SlidingWindowRateLimiter(1, window_seconds=60, clock=clock)
    limiter.hit("a")
    for _ in range(100):
        clock.now += 0.5
        limiter.hit("a")

    clock.now = 1000.0 + 60.1
    assert limiter.hit("a").allowed


def test_keys_are_independent(clock: FakeClock) -> None:
    limiter = SlidingWindowRateLimiter(1, clock=clock)

    assert limiter.hit("login:10.0.0.1").allowed
    assert limiter.hit("login:10.0.0.2").allowed
    assert limiter.hit("register:10.0.0.1").allowed
    assert not limiter.hit("login:10.0.0.1").allowed


def test_retry_after_is_at_least_one_second(clock: FakeClock) -> None:
    limiter = SlidingWindowRateLimiter(1, window_seconds=60, clock=clock)
    limiter.hit("a")
    clock.now += 59.99

    assert limiter.hit("a").retry_after_seconds == 1


def test_memory_is_bounded(clock: FakeClock) -> None:
    limiter = SlidingWindowRateLimiter(1, max_keys=100, clock=clock)
    limiter.hit("first")

    for number in range(1000):
        limiter.hit(f"client-{number}")

    assert len(limiter) == 100
    assert limiter.hit("first").allowed  # forgotten, least recently seen


def test_recently_seen_keys_are_kept(clock: FakeClock) -> None:
    limiter = SlidingWindowRateLimiter(1, max_keys=3, clock=clock)
    limiter.hit("attacker")
    limiter.hit("b")
    limiter.hit("attacker")  # seen again: moves to the back
    limiter.hit("c")
    limiter.hit("d")  # evicts "b", not "attacker"

    assert not limiter.hit("attacker").allowed


def test_thread_safety() -> None:
    limiter = SlidingWindowRateLimiter(50)
    allowed: list[bool] = []
    lock = threading.Lock()

    def worker() -> None:
        for _ in range(20):
            result = limiter.hit("shared").allowed
            with lock:
                allowed.append(result)

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert allowed.count(True) == 50


def test_reset_and_validation(clock: FakeClock) -> None:
    limiter = SlidingWindowRateLimiter(1, clock=clock)
    limiter.hit("a")
    limiter.reset()

    assert limiter.hit("a").allowed
    with pytest.raises(ValueError):
        SlidingWindowRateLimiter(0)
