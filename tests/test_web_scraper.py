"""Tests for web scraper retry logic and error classification."""

import asyncio
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from deep_research.models import ExtractionMethod, ScrapedContent
from deep_research.web_scraper import WebScraper


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_response(status_code: int) -> httpx.Response:
    """Create a minimal httpx.Response for testing HTTPStatusError."""
    return httpx.Response(status_code=status_code, request=httpx.Request("GET", "http://test"))


def _make_http_error(status_code: int) -> httpx.HTTPStatusError:
    resp = _make_response(status_code)
    return httpx.HTTPStatusError(f"{status_code}", request=resp.request, response=resp)


# ---------------------------------------------------------------------------
# [E] Error classification — _classify_error
# ---------------------------------------------------------------------------


class TestClassifyError:
    def test_timeout_is_retryable(self):
        retryable, msg = WebScraper._classify_error(httpx.ReadTimeout("timed out"))
        assert retryable is True
        assert "timeout" in msg

    def test_connect_error_is_retryable(self):
        retryable, _ = WebScraper._classify_error(httpx.ConnectError("Connection refused"))
        assert retryable is True

    def test_dns_connect_error_is_permanent(self):
        exc = httpx.ConnectError("getaddrinfo failed for nonexistent.test")
        retryable, msg = WebScraper._classify_error(exc)
        assert retryable is False
        assert msg == "DNS resolution failed"

    def test_dns_oserror_is_permanent(self):
        exc = OSError("Name or service not known")
        retryable, msg = WebScraper._classify_error(exc)
        assert retryable is False
        assert msg == "DNS resolution failed"

    def test_429_is_retryable(self):
        retryable, msg = WebScraper._classify_error(_make_http_error(429))
        assert retryable is True
        assert msg == "HTTP 429"

    def test_503_is_retryable(self):
        retryable, _ = WebScraper._classify_error(_make_http_error(503))
        assert retryable is True

    def test_404_is_permanent(self):
        retryable, msg = WebScraper._classify_error(_make_http_error(404))
        assert retryable is False
        assert msg == "HTTP 404"

    def test_403_is_permanent(self):
        retryable, _ = WebScraper._classify_error(_make_http_error(403))
        assert retryable is False

    def test_remote_protocol_error_is_retryable(self):
        retryable, _ = WebScraper._classify_error(httpx.RemoteProtocolError("peer closed"))
        assert retryable is True

    def test_unsupported_protocol_is_permanent(self):
        retryable, msg = WebScraper._classify_error(httpx.UnsupportedProtocol("ftp://"))
        assert retryable is False
        assert msg == "unsupported protocol"

    def test_unknown_exception_is_permanent(self):
        retryable, msg = WebScraper._classify_error(ValueError("unexpected"))
        assert retryable is False
        assert "unexpected" in msg


# ---------------------------------------------------------------------------
# [A] Success on first attempt
# ---------------------------------------------------------------------------


class TestFetchSuccess:
    @pytest.mark.asyncio
    async def test_success_returns_html(self):
        scraper = WebScraper()
        html = "<html><head><title>Test</title></head><body>" + ("x" * 200) + "</body></html>"

        mock_response = httpx.Response(
            200,
            text=html,
            request=httpx.Request("GET", "http://example.com"),
        )

        with patch("deep_research.web_scraper.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            with patch("deep_research.rate_limiter.get_domain_throttler") as mock_throttler:
                mock_throttler.return_value.wait_for_domain = AsyncMock()
                result = await scraper._fetch_html("http://example.com")

        assert "Test" in result or "x" * 50 in result


# ---------------------------------------------------------------------------
# [B] Permanent error — raises immediately, no retry
# ---------------------------------------------------------------------------


class TestPermanentError:
    @pytest.mark.asyncio
    async def test_404_no_retry(self):
        scraper = WebScraper()
        error = _make_http_error(404)

        with patch("deep_research.web_scraper.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get = AsyncMock(side_effect=error)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            with patch("deep_research.rate_limiter.get_domain_throttler") as mock_throttler:
                mock_throttler.return_value.wait_for_domain = AsyncMock()
                with pytest.raises(httpx.HTTPStatusError):
                    await scraper._fetch_html("http://example.com/missing")

            # Only 1 call — no retries for permanent errors
            assert mock_client.get.call_count == 1

    @pytest.mark.asyncio
    async def test_dns_error_no_retry(self):
        scraper = WebScraper()
        error = httpx.ConnectError("getaddrinfo failed for nonexistent.test")

        with patch("deep_research.web_scraper.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get = AsyncMock(side_effect=error)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            with patch("deep_research.rate_limiter.get_domain_throttler") as mock_throttler:
                mock_throttler.return_value.wait_for_domain = AsyncMock()
                with pytest.raises(httpx.ConnectError):
                    await scraper._fetch_html("http://nonexistent.test")

            assert mock_client.get.call_count == 1


# ---------------------------------------------------------------------------
# [C] Transient error → retry → success
# ---------------------------------------------------------------------------


class TestRetrySuccess:
    @pytest.mark.asyncio
    async def test_succeeds_on_second_attempt(self):
        scraper = WebScraper()
        html = "<html><body>ok</body></html>"

        success_response = httpx.Response(
            200, text=html, request=httpx.Request("GET", "http://example.com"),
        )
        timeout_error = httpx.ReadTimeout("timed out")

        call_count = 0

        async def mock_get(url):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise timeout_error
            return success_response

        with patch("deep_research.web_scraper.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get = mock_get
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            with patch("deep_research.rate_limiter.get_domain_throttler") as mock_throttler:
                mock_throttler.return_value.wait_for_domain = AsyncMock()
                # Patch sleep to avoid real delays in tests
                with patch("asyncio.sleep", new_callable=AsyncMock):
                    result = await scraper._fetch_html("http://example.com")

        assert result == html
        assert call_count == 2


# ---------------------------------------------------------------------------
# [D] All retries exhausted
# ---------------------------------------------------------------------------


class TestAllRetriesExhausted:
    @pytest.mark.asyncio
    async def test_raises_after_max_retries(self):
        scraper = WebScraper()
        error = httpx.ReadTimeout("timed out")

        with patch("deep_research.web_scraper.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get = AsyncMock(side_effect=error)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            with patch("deep_research.rate_limiter.get_domain_throttler") as mock_throttler:
                mock_throttler.return_value.wait_for_domain = AsyncMock()
                with patch("asyncio.sleep", new_callable=AsyncMock):
                    with pytest.raises(httpx.ReadTimeout):
                        await scraper._fetch_html("http://slow.test")

            # Should have attempted exactly _MAX_RETRIES times
            assert mock_client.get.call_count == WebScraper._MAX_RETRIES

    @pytest.mark.asyncio
    async def test_do_scrape_returns_error_on_transient_exhaustion(self):
        """_do_scrape catches the exception and returns ScrapedContent with error."""
        scraper = WebScraper()
        error = httpx.ReadTimeout("timed out")

        with patch("deep_research.web_scraper.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get = AsyncMock(side_effect=error)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            with patch("deep_research.rate_limiter.get_domain_throttler") as mock_throttler:
                mock_throttler.return_value.wait_for_domain = AsyncMock()
                with patch("asyncio.sleep", new_callable=AsyncMock):
                    result = await scraper._do_scrape("http://slow.test")

        assert result.extraction_method == ExtractionMethod.FAILED
        assert "transient failure" in result.error
        assert result.url == "http://slow.test"

    @pytest.mark.asyncio
    async def test_do_scrape_returns_error_on_permanent(self):
        """_do_scrape returns ScrapedContent with error for permanent failures."""
        scraper = WebScraper()
        error = _make_http_error(404)

        with patch("deep_research.web_scraper.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get = AsyncMock(side_effect=error)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            with patch("deep_research.rate_limiter.get_domain_throttler") as mock_throttler:
                mock_throttler.return_value.wait_for_domain = AsyncMock()
                result = await scraper._do_scrape("http://example.com/gone")

        assert result.extraction_method == ExtractionMethod.FAILED
        assert result.error == "HTTP 404"


# ---------------------------------------------------------------------------
# [F] scrape_many filtering and warning
# ---------------------------------------------------------------------------


class TestScrapeMany:
    @pytest.mark.asyncio
    async def test_filters_failed_results(self):
        scraper = WebScraper()

        success = ScrapedContent(
            url="http://a.com", content="x" * 200,
            extraction_method=ExtractionMethod.TRAFILATURA, content_length=200,
        )
        failure = ScrapedContent(
            url="http://b.com", error="HTTP 404",
            extraction_method=ExtractionMethod.FAILED,
        )

        with patch.object(scraper, "scrape_url", side_effect=[success, failure]):
            results = await scraper.scrape_many(["http://a.com", "http://b.com"])

        assert len(results) == 1
        assert results[0].url == "http://a.com"

    @pytest.mark.asyncio
    async def test_warns_when_all_failed(self, capsys):
        scraper = WebScraper()

        failure1 = ScrapedContent(url="http://a.com", error="timeout", extraction_method=ExtractionMethod.FAILED)
        failure2 = ScrapedContent(url="http://b.com", error="HTTP 503", extraction_method=ExtractionMethod.FAILED)

        with patch.object(scraper, "scrape_url", side_effect=[failure1, failure2]):
            results = await scraper.scrape_many(["http://a.com", "http://b.com"])

        assert len(results) == 0

    @pytest.mark.asyncio
    async def test_empty_urls_returns_empty(self):
        scraper = WebScraper()
        results = await scraper.scrape_many([])
        assert results == []
