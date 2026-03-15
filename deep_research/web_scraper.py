"""3-tier web content extraction with URL prioritization."""

from __future__ import annotations

import asyncio
import re
from urllib.parse import urlparse

import httpx
from rich.console import Console

from config import settings
from deep_research.models import ExtractionMethod, ScrapedContent, SearchResult

console = Console()

# High-quality domains get a boost
_QUALITY_DOMAINS = {".edu", ".gov", ".org", ".ac.uk"}
_PDF_EXTENSIONS = {".pdf", ".PDF"}


def _domain_quality_score(url: str) -> float:
    parsed = urlparse(url)
    domain = parsed.netloc.lower()
    suffix = "." + domain.split(".")[-1] if "." in domain else ""
    # Check for academic/gov TLDs
    for q in _QUALITY_DOMAINS:
        if domain.endswith(q):
            return 2.0
    return 0.0


def _is_pdf(url: str) -> bool:
    path = urlparse(url).path
    return any(path.endswith(ext) for ext in _PDF_EXTENSIONS)


def prioritize_urls(results: list[SearchResult], max_urls: int) -> list[SearchResult]:
    scored: list[tuple[float, SearchResult]] = []
    seen_domains: set[str] = set()

    for r in results:
        if _is_pdf(r.url):
            continue  # Skip PDFs — hard to extract

        domain = urlparse(r.url).netloc
        score = r.score + _domain_quality_score(r.url)

        # Diversity penalty: reduce score for same domain
        if domain in seen_domains:
            score *= 0.5
        seen_domains.add(domain)

        # Snippet relevance: longer snippets tend to be more useful
        if len(r.snippet) > 100:
            score += 0.5

        scored.append((score, r))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [r for _, r in scored[:max_urls]]


def _extract_trafilatura(html: str, url: str) -> str | None:
    try:
        import trafilatura
        result = trafilatura.extract(html, url=url, include_comments=False,
                                      include_tables=True, favor_recall=True)
        return result
    except Exception:
        return None


def _extract_readability(html: str, url: str) -> str | None:
    try:
        from readability import Document
        from bs4 import BeautifulSoup
        doc = Document(html, url=url)
        soup = BeautifulSoup(doc.summary(), "lxml")
        text = soup.get_text(separator="\n", strip=True)
        return text if len(text) > 50 else None
    except Exception:
        return None


def _extract_beautifulsoup(html: str) -> str | None:
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "lxml")
        # Remove script/style elements
        for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        # Collapse blank lines
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text if len(text) > 50 else None
    except Exception:
        return None


def _extract_title(html: str) -> str:
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "lxml")
        tag = soup.find("title")
        return tag.get_text(strip=True) if tag else ""
    except Exception:
        return ""


def chunk_content(text: str, max_tokens: int, chars_per_token: int = 4) -> str:
    max_chars = max_tokens * chars_per_token
    if len(text) <= max_chars:
        return text
    # Cut at sentence boundary
    truncated = text[:max_chars]
    last_period = truncated.rfind(". ")
    if last_period > max_chars // 2:
        return truncated[: last_period + 1]
    return truncated


class WebScraper:
    def __init__(self):
        self._semaphore = asyncio.Semaphore(settings.scraper_concurrency)
        self.timeout = settings.scraper_timeout

    async def scrape_url(self, url: str) -> ScrapedContent:
        async with self._semaphore:
            return await self._do_scrape(url)

    async def _do_scrape(self, url: str) -> ScrapedContent:
        # Per-domain throttle to avoid triggering rate limits
        from deep_research.rate_limiter import get_domain_throttler
        await get_domain_throttler().wait_for_domain(url)

        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                          "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout,
                follow_redirects=True,
                headers=headers,
            ) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                html = resp.text
        except Exception as e:
            console.print(f"[dim]Fetch failed: {url} — {e}[/dim]")
            return ScrapedContent(url=url)

        title = _extract_title(html)

        # Tier 1: trafilatura
        content = _extract_trafilatura(html, url)
        if content and len(content) > 100:
            return ScrapedContent(
                url=url, title=title, content=content,
                extraction_method=ExtractionMethod.TRAFILATURA,
                content_length=len(content),
            )

        # Tier 2: readability
        content = _extract_readability(html, url)
        if content and len(content) > 100:
            return ScrapedContent(
                url=url, title=title, content=content,
                extraction_method=ExtractionMethod.READABILITY,
                content_length=len(content),
            )

        # Tier 3: beautifulsoup
        content = _extract_beautifulsoup(html)
        if content and len(content) > 100:
            return ScrapedContent(
                url=url, title=title, content=content,
                extraction_method=ExtractionMethod.BEAUTIFULSOUP,
                content_length=len(content),
            )

        return ScrapedContent(url=url, title=title)

    async def scrape_many(self, urls: list[str]) -> list[ScrapedContent]:
        tasks = [self.scrape_url(u) for u in urls]
        results = await asyncio.gather(*tasks)
        # Only return successful extractions
        return [r for r in results if r.extraction_method != ExtractionMethod.FAILED]
