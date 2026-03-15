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
    # Status codes that indicate transient failures worth retrying
    _RETRYABLE_STATUS_CODES = {429, 503, 502, 500}
    _MAX_RETRIES = 3
    _BACKOFF_DELAYS = (1, 2, 4)
    # DNS error indicators that make a ConnectError permanent
    _DNS_ERROR_MARKERS = ("Name or service not known", "getaddrinfo failed",
                          "nodename nor servname", "No address associated")

    def __init__(self):
        self._semaphore = asyncio.Semaphore(settings.scraper_concurrency)
        self.timeout = settings.scraper_timeout

    # ------------------------------------------------------------------
    # Error classification (4A: single classifier returning both fields)
    # ------------------------------------------------------------------

    @staticmethod
    def _classify_error(exc: Exception) -> tuple[bool, str]:
        """Classify an exception as retryable or permanent.

        Returns (retryable, human_readable_message).
        """
        # --- HTTP status errors ---
        if isinstance(exc, httpx.HTTPStatusError):
            code = exc.response.status_code
            retryable = code in WebScraper._RETRYABLE_STATUS_CODES
            return retryable, f"HTTP {code}"

        # --- Connection errors (3A: carve out DNS as permanent) ---
        if isinstance(exc, httpx.ConnectError):
            msg = str(exc)
            for marker in WebScraper._DNS_ERROR_MARKERS:
                if marker in msg:
                    return False, "DNS resolution failed"
            return True, f"connection error: {msg}"

        # --- Timeouts are always transient ---
        if isinstance(exc, (httpx.TimeoutException, httpx.PoolTimeout,
                            asyncio.TimeoutError)):
            return True, f"timeout: {exc}"

        # --- Protocol / read errors are transient ---
        if isinstance(exc, (httpx.RemoteProtocolError, httpx.ReadError)):
            return True, str(exc)

        # --- Unsupported protocol is permanent ---
        if isinstance(exc, httpx.UnsupportedProtocol):
            return False, "unsupported protocol"

        # --- Generic OS errors ---
        if isinstance(exc, OSError):
            msg = str(exc)
            for marker in WebScraper._DNS_ERROR_MARKERS:
                if marker in msg:
                    return False, "DNS resolution failed"
            return False, f"OS error: {msg}"

        # --- Anything else is permanent ---
        return False, str(exc)

    # ------------------------------------------------------------------
    # HTML fetching with retry (2A: client outside loop, 8A: throttle
    # only on first attempt, 5: log every failed attempt)
    # ------------------------------------------------------------------

    async def _fetch_html(self, url: str) -> str:
        """Fetch HTML with retry and exponential backoff for transient errors.

        Raises the underlying exception on permanent failure.
        """
        from deep_research.rate_limiter import get_domain_throttler

        # 8A: throttle once before the first attempt — backoff provides
        # spacing for retries so we don't add domain delay again.
        await get_domain_throttler().wait_for_domain(url)

        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                          "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }
        last_exc: Exception | None = None

        # 2A: single client for all retry attempts — reuses TCP connection
        async with httpx.AsyncClient(
            timeout=self.timeout,
            follow_redirects=True,
            headers=headers,
        ) as client:
            for attempt in range(1, self._MAX_RETRIES + 1):
                try:
                    resp = await client.get(url)
                    resp.raise_for_status()
                    return resp.text
                except Exception as exc:
                    last_exc = exc
                    retryable, msg = self._classify_error(exc)
                    if not retryable:
                        raise  # Permanent — don't retry

                    # 5: log every failed attempt, only mention backoff if retrying
                    if attempt < self._MAX_RETRIES:
                        delay = self._BACKOFF_DELAYS[attempt - 1]
                        console.print(
                            f"[dim]Attempt {attempt}/{self._MAX_RETRIES} failed for "
                            f"{url} ({msg}), retrying in {delay}s[/dim]"
                        )
                        # 1B: release semaphore during backoff sleep
                        self._semaphore.release()
                        try:
                            await asyncio.sleep(delay)
                        finally:
                            await self._semaphore.acquire()
                    else:
                        console.print(
                            f"[dim]Attempt {attempt}/{self._MAX_RETRIES} failed for "
                            f"{url} ({msg}), no retries left[/dim]"
                        )

        # All retries exhausted
        raise last_exc  # type: ignore[misc]

    # ------------------------------------------------------------------
    # Scraping orchestration
    # ------------------------------------------------------------------

    async def scrape_url(self, url: str) -> ScrapedContent:
        async with self._semaphore:
            return await self._do_scrape(url)

    async def _do_scrape(self, url: str) -> ScrapedContent:
        try:
            html = await self._fetch_html(url)
        except Exception as exc:
            retryable, msg = self._classify_error(exc)
            if retryable:
                error_msg = f"transient failure after {self._MAX_RETRIES} retries: {msg}"
            else:
                error_msg = msg
            console.print(f"[dim]Fetch failed: {url} — {error_msg}[/dim]")
            return ScrapedContent(url=url, error=error_msg)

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
        successful = [r for r in results if r.extraction_method != ExtractionMethod.FAILED]

        # 7A: warn when all scrapes failed so callers know it's not just "no content"
        if urls and not successful:
            failed_errors = [r.error for r in results if r.error]
            console.print(
                f"[yellow]Warning: all {len(urls)} URLs failed scraping. "
                f"Errors: {failed_errors[:3]}{'...' if len(failed_errors) > 3 else ''}[/yellow]"
            )

        return successful
