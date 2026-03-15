"""Tests for the rate limiter module."""

import asyncio
import time

import pytest

from deep_research.rate_limiter import (
    DomainThrottler,
    SearXNGPool,
    TokenBucketLimiter,
    reset_all,
)


@pytest.fixture(autouse=True)
def _reset():
    """Reset singletons between tests."""
    reset_all()
    yield
    reset_all()


# ---------------------------------------------------------------------------
# TokenBucketLimiter
# ---------------------------------------------------------------------------


class TestTokenBucketLimiter:
    @pytest.mark.asyncio
    async def test_acquire_within_budget(self):
        limiter = TokenBucketLimiter(rpm=60)
        # Should acquire immediately (60 tokens available)
        start = time.monotonic()
        await limiter.acquire()
        elapsed = time.monotonic() - start
        assert elapsed < 0.1

    @pytest.mark.asyncio
    async def test_acquire_depletes_tokens(self):
        limiter = TokenBucketLimiter(rpm=3)
        # Use all 3 tokens
        for _ in range(3):
            await limiter.acquire(timeout=1.0)
        # 4th should block (and timeout quickly)
        with pytest.raises(asyncio.TimeoutError):
            await limiter.acquire(timeout=0.5)

    @pytest.mark.asyncio
    async def test_tokens_refill_over_time(self):
        limiter = TokenBucketLimiter(rpm=60)  # 1 per second
        # Exhaust all tokens
        for _ in range(60):
            await limiter.acquire(timeout=1.0)
        # Wait for 1 token to refill (~1 second at 60 RPM)
        await asyncio.sleep(1.1)
        # Should succeed now
        await limiter.acquire(timeout=0.5)

    @pytest.mark.asyncio
    async def test_stats(self):
        limiter = TokenBucketLimiter(rpm=10)
        await limiter.acquire()
        await limiter.acquire()
        stats = limiter.stats()
        assert stats["rpm"] == 10
        assert stats["total_acquired"] == 2

    @pytest.mark.asyncio
    async def test_concurrent_acquires(self):
        limiter = TokenBucketLimiter(rpm=5)
        # 5 concurrent acquires should all succeed
        results = await asyncio.gather(
            *[limiter.acquire(timeout=2.0) for _ in range(5)]
        )
        assert len(results) == 5
        assert limiter.stats()["total_acquired"] == 5


# ---------------------------------------------------------------------------
# SearXNGPool
# ---------------------------------------------------------------------------


class TestSearXNGPool:
    @pytest.mark.asyncio
    async def test_single_instance(self):
        pool = SearXNGPool(["http://localhost:8888"])
        url = await pool.next_url()
        assert url == "http://localhost:8888"

    @pytest.mark.asyncio
    async def test_round_robin(self):
        pool = SearXNGPool([
            "http://localhost:8888",
            "http://localhost:8889",
            "http://localhost:8890",
        ])
        urls = [await pool.next_url() for _ in range(6)]
        # Should cycle through all 3
        assert urls[0] == "http://localhost:8888"
        assert urls[1] == "http://localhost:8889"
        assert urls[2] == "http://localhost:8890"
        assert urls[3] == "http://localhost:8888"

    @pytest.mark.asyncio
    async def test_skip_unhealthy(self):
        pool = SearXNGPool([
            "http://localhost:8888",
            "http://localhost:8889",
        ])
        await pool.mark_unhealthy("http://localhost:8888")
        # Should skip unhealthy and return healthy one
        url = await pool.next_url()
        assert url == "http://localhost:8889"

    @pytest.mark.asyncio
    async def test_all_unhealthy_fallback(self):
        pool = SearXNGPool([
            "http://localhost:8888",
            "http://localhost:8889",
        ])
        await pool.mark_unhealthy("http://localhost:8888")
        await pool.mark_unhealthy("http://localhost:8889")
        # Should still return something (least-stale)
        url = await pool.next_url()
        assert url in ("http://localhost:8888", "http://localhost:8889")

    @pytest.mark.asyncio
    async def test_recovery(self):
        pool = SearXNGPool(["http://localhost:8888"])
        await pool.mark_unhealthy("http://localhost:8888")
        await pool.mark_healthy("http://localhost:8888")
        stats = pool.stats()
        assert stats["healthy"] == 1

    def test_empty_urls_raises(self):
        with pytest.raises(ValueError, match="at least one URL"):
            SearXNGPool([])

    @pytest.mark.asyncio
    async def test_stats(self):
        pool = SearXNGPool(["http://a", "http://b"])
        await pool.mark_unhealthy("http://a")
        stats = pool.stats()
        assert stats["total_instances"] == 2
        assert stats["healthy"] == 1

    @pytest.mark.asyncio
    async def test_trailing_slash_normalization(self):
        pool = SearXNGPool(["http://localhost:8888/"])
        url = await pool.next_url()
        assert url == "http://localhost:8888"
        # mark_unhealthy with trailing slash should still match
        await pool.mark_unhealthy("http://localhost:8888/")
        stats = pool.stats()
        assert stats["healthy"] == 0


# ---------------------------------------------------------------------------
# DomainThrottler
# ---------------------------------------------------------------------------


class TestDomainThrottler:
    @pytest.mark.asyncio
    async def test_first_request_no_delay(self):
        throttler = DomainThrottler(min_delay=1.0)
        start = time.monotonic()
        await throttler.wait_for_domain("https://example.com/page1")
        elapsed = time.monotonic() - start
        assert elapsed < 0.1

    @pytest.mark.asyncio
    async def test_second_request_same_domain_delayed(self):
        throttler = DomainThrottler(min_delay=0.3)
        await throttler.wait_for_domain("https://example.com/page1")
        start = time.monotonic()
        await throttler.wait_for_domain("https://example.com/page2")
        elapsed = time.monotonic() - start
        # Should have waited ~0.3s
        assert elapsed >= 0.2

    @pytest.mark.asyncio
    async def test_different_domains_no_delay(self):
        throttler = DomainThrottler(min_delay=1.0)
        start = time.monotonic()
        await throttler.wait_for_domain("https://example.com/page1")
        await throttler.wait_for_domain("https://other.com/page1")
        elapsed = time.monotonic() - start
        # Different domains, no delay
        assert elapsed < 0.2
