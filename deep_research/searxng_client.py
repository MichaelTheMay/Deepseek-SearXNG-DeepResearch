"""Async SearXNG API client with multi-instance pool and rate-limit detection."""

from __future__ import annotations

import asyncio
from urllib.parse import urljoin

import httpx
from rich.console import Console

from config import settings
from deep_research.models import SearchQuery, SearchResult, SearchType
from deep_research.rate_limiter import get_searxng_pool

console = Console()

# Map our search types to SearXNG categories
_CATEGORY_MAP = {
    SearchType.GENERAL: "general",
    SearchType.NEWS: "news",
    SearchType.SCIENCE: "science",
}


class SearXNGClient:
    def __init__(self, base_url: str | None = None):
        self._explicit_url = base_url.rstrip("/") if base_url else None
        self._semaphore = asyncio.Semaphore(settings.max_queries_per_iteration)

    def _get_base_url(self) -> str:
        """Return explicit URL if set, otherwise unused (pool handles it)."""
        return self._explicit_url or settings.searxng_base_url.rstrip("/")

    async def health_check(self) -> bool:
        """Check if at least one SearXNG instance is reachable."""
        pool = get_searxng_pool()
        for url in pool.urls:
            try:
                async with httpx.AsyncClient(timeout=10) as client:
                    resp = await client.get(
                        urljoin(url + "/", "search"),
                        params={"q": "test", "format": "json"},
                    )
                    if resp.status_code == 200:
                        await pool.mark_healthy(url)
                        return True
                    else:
                        await pool.mark_unhealthy(url)
            except Exception:
                await pool.mark_unhealthy(url)
        return False

    async def search(self, query: SearchQuery) -> list[SearchResult]:
        async with self._semaphore:
            return await self._do_search(query)

    async def _do_search(self, query: SearchQuery) -> list[SearchResult]:
        params = {
            "q": query.query,
            "format": "json",
            "categories": _CATEGORY_MAP.get(query.search_type, "general"),
        }

        pool = get_searxng_pool()
        last_error: Exception | None = None

        for attempt in range(settings.search_retry_attempts):
            # Pick instance from pool (use explicit URL if provided)
            if self._explicit_url:
                base_url = self._explicit_url
            else:
                base_url = await pool.next_url()

            try:
                async with httpx.AsyncClient(timeout=30) as client:
                    resp = await client.post(
                        urljoin(base_url + "/", "search"),
                        data=params,
                    )
                    resp.raise_for_status()
                    data = resp.json()

                results = []
                for item in data.get("results", []):
                    results.append(SearchResult(
                        title=item.get("title", ""),
                        url=item.get("url", ""),
                        snippet=item.get("content", ""),
                        score=item.get("score", 0.0),
                        engine=", ".join(item.get("engines", [])),
                    ))

                # Mark instance healthy on success
                await pool.mark_healthy(base_url)
                return results

            except Exception as e:
                last_error = e
                await pool.mark_unhealthy(base_url)
                if attempt < settings.search_retry_attempts - 1:
                    console.print(
                        f"[yellow]Search attempt {attempt + 1} failed for "
                        f"'{query.query}' on {base_url}: {e}, retrying...[/yellow]"
                    )
                    await asyncio.sleep(settings.search_retry_delay)

        console.print(
            f"[yellow]Search failed for '{query.query}' after "
            f"{settings.search_retry_attempts} attempts: {last_error}[/yellow]"
        )
        return []

    async def batch_search(self, queries: list[SearchQuery]) -> list[SearchResult]:
        tasks = [self.search(q) for q in queries]
        results_lists = await asyncio.gather(*tasks)

        # Detect batch-wide empty results (likely upstream rate limiting)
        non_empty = sum(1 for r in results_lists if r)
        if queries and non_empty == 0:
            console.print(
                f"[bold yellow]WARNING: 0/{len(queries)} search queries returned results. "
                f"Upstream engines may be rate-limiting. Backing off 10s...[/bold yellow]"
            )
            await asyncio.sleep(10)

            # Retry once on a different instance
            pool = get_searxng_pool()
            if pool.size > 1:
                console.print("[yellow]Retrying batch on alternate SearXNG instance...[/yellow]")
                results_lists = await asyncio.gather(*[self.search(q) for q in queries])

        # Deduplicate by URL
        seen_urls: set[str] = set()
        deduped: list[SearchResult] = []
        for results in results_lists:
            for r in results:
                if r.url not in seen_urls:
                    seen_urls.add(r.url)
                    deduped.append(r)
        return deduped
