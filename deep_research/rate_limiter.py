"""Global rate limiters for LLM, SearXNG, and scraping.

Module-level singletons shared across all agents in the process.

Architecture:
  ┌──────────────┐   ┌──────────────┐   ┌──────────────────┐
  │ LLM Limiter  │   │ SearXNG Pool │   │ Domain Throttler │
  │ (token bucket│   │ (round-robin │   │ (per-host delay)  │
  │  RPM-based)  │   │  N instances)│   │                   │
  └──────────────┘   └──────────────┘   └──────────────────┘
  All are module-level singletons. Import and use directly.
"""

from __future__ import annotations

import asyncio
import time
from urllib.parse import urlparse

from rich.console import Console

console = Console()


class TokenBucketLimiter:
    """Async token-bucket rate limiter for RPM-based throttling.

    Tokens refill at a steady rate. Each acquire() consumes one token.
    If no tokens are available, the caller awaits until one refills.
    """

    def __init__(self, rpm: int):
        self._rpm = rpm
        self._max_tokens = rpm
        self._tokens = float(rpm)
        self._refill_rate = rpm / 60.0  # tokens per second
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()
        self._total_waits = 0
        self._total_acquired = 0

    @property
    def rpm(self) -> int:
        return self._rpm

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(self._max_tokens, self._tokens + elapsed * self._refill_rate)
        self._last_refill = now

    async def acquire(self, timeout: float = 120.0) -> None:
        """Wait until a token is available, then consume it.

        Raises asyncio.TimeoutError if no token becomes available within timeout.
        """
        deadline = time.monotonic() + timeout

        while True:
            async with self._lock:
                self._refill()
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    self._total_acquired += 1
                    return

            # Calculate wait time until next token
            async with self._lock:
                wait_time = (1.0 - self._tokens) / self._refill_rate
            wait_time = min(wait_time, 0.5)  # Check at least every 500ms

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise asyncio.TimeoutError(
                    f"Rate limiter timeout: waited {timeout}s for LLM token ({self._rpm} RPM)"
                )

            self._total_waits += 1
            if self._total_waits % 5 == 1:
                console.print(
                    f"[dim]Rate limiter: waiting {wait_time:.1f}s for LLM token "
                    f"({self._rpm} RPM, {self._total_acquired} calls made)[/dim]"
                )

            await asyncio.sleep(min(wait_time, remaining))

    def stats(self) -> dict:
        return {
            "rpm": self._rpm,
            "tokens_available": round(self._tokens, 1),
            "total_acquired": self._total_acquired,
            "total_waits": self._total_waits,
        }


class SearXNGPool:
    """Round-robin pool of SearXNG instances with health tracking."""

    def __init__(self, urls: list[str]):
        if not urls:
            raise ValueError("SearXNG pool requires at least one URL")
        self._urls = [u.rstrip("/") for u in urls]
        self._index = 0
        self._health: dict[str, bool] = {u: True for u in self._urls}
        self._lock = asyncio.Lock()

    @property
    def urls(self) -> list[str]:
        return list(self._urls)

    @property
    def size(self) -> int:
        return len(self._urls)

    async def next_url(self) -> str:
        """Get next healthy URL via round-robin. Falls back to least-stale if all unhealthy."""
        async with self._lock:
            # Try to find a healthy instance
            for _ in range(len(self._urls)):
                url = self._urls[self._index % len(self._urls)]
                self._index += 1
                if self._health.get(url, True):
                    return url

            # All unhealthy — return next anyway (least-stale round-robin)
            url = self._urls[self._index % len(self._urls)]
            self._index += 1
            console.print(
                f"[yellow]SearXNG pool: all {len(self._urls)} instances unhealthy, "
                f"trying {url} anyway[/yellow]"
            )
            return url

    async def mark_unhealthy(self, url: str) -> None:
        async with self._lock:
            url = url.rstrip("/")
            if url in self._health:
                self._health[url] = False
                healthy_count = sum(1 for v in self._health.values() if v)
                console.print(
                    f"[yellow]SearXNG pool: {url} marked unhealthy "
                    f"({healthy_count}/{len(self._urls)} healthy)[/yellow]"
                )

    async def mark_healthy(self, url: str) -> None:
        async with self._lock:
            url = url.rstrip("/")
            if url in self._health:
                self._health[url] = True

    def stats(self) -> dict:
        return {
            "total_instances": len(self._urls),
            "healthy": sum(1 for v in self._health.values() if v),
            "urls": {u: "healthy" if h else "unhealthy" for u, h in self._health.items()},
        }


class DomainThrottler:
    """Per-domain delay to avoid triggering scraping rate limits."""

    def __init__(self, min_delay: float = 1.0):
        self._min_delay = min_delay
        self._last_access: dict[str, float] = {}
        self._lock = asyncio.Lock()

    async def wait_for_domain(self, url: str) -> None:
        """Wait if we've recently scraped this domain."""
        domain = urlparse(url).netloc

        async with self._lock:
            last = self._last_access.get(domain, 0.0)
            now = time.monotonic()
            elapsed = now - last

            if elapsed < self._min_delay and last > 0:
                wait_time = self._min_delay - elapsed
                self._last_access[domain] = now + wait_time
            else:
                self._last_access[domain] = now
                return

        # Wait outside the lock
        await asyncio.sleep(wait_time)


# ---------------------------------------------------------------------------
# Module-level singletons — initialized lazily on first use
# ---------------------------------------------------------------------------

_llm_limiter: TokenBucketLimiter | None = None
_searxng_pool: SearXNGPool | None = None
_domain_throttler: DomainThrottler | None = None


def get_llm_limiter() -> TokenBucketLimiter:
    """Get or create the global LLM rate limiter."""
    global _llm_limiter
    if _llm_limiter is None:
        from config import settings
        _llm_limiter = TokenBucketLimiter(rpm=settings.llm_rpm_limit)
    return _llm_limiter


def get_searxng_pool() -> SearXNGPool:
    """Get or create the global SearXNG instance pool."""
    global _searxng_pool
    if _searxng_pool is None:
        from config import settings
        urls = [u.strip() for u in settings.searxng_urls.split(",") if u.strip()]
        if not urls:
            urls = [settings.searxng_base_url]
        _searxng_pool = SearXNGPool(urls)
        if len(urls) > 1:
            console.print(f"[green]SearXNG pool: {len(urls)} instances configured[/green]")
    return _searxng_pool


def get_domain_throttler() -> DomainThrottler:
    """Get or create the global domain throttler."""
    global _domain_throttler
    if _domain_throttler is None:
        from config import settings
        _domain_throttler = DomainThrottler(min_delay=settings.scrape_domain_delay)
    return _domain_throttler


def reset_all() -> None:
    """Reset all singletons (for testing)."""
    global _llm_limiter, _searxng_pool, _domain_throttler
    _llm_limiter = None
    _searxng_pool = None
    _domain_throttler = None
