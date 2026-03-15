# TODOS

## P2: Adaptive Rate Limit Detection
**What:** When the LLM limiter is set too high and 429s still occur, automatically lower the RPM and persist the learned limit.
**Why:** Makes the system zero-config for any DeepSeek plan tier instead of requiring manual tuning.
**Depends on:** Rate limiter (shipped).
**Effort:** M

## P3: Multi-Process Rate Limit Coordination via Valkey
**What:** Use the existing Valkey/Redis instance for shared rate limit counters across processes.
**Why:** If MCP server and CLI extract_runner run simultaneously, they each use full RPM budget, doubling actual load. Shared counters in Valkey would coordinate.
**Depends on:** Rate limiter (shipped) + multi-process usage pattern emerging.
**Effort:** M

## P3: Return Scrape Errors Alongside Successes from scrape_many
**What:** Change `scrape_many` return type to `(list[ScrapedContent], list[ScrapedContent])` — successes and errors — so callers can distinguish "no content found" from "all URLs errored".
**Why:** Currently `scrape_many` silently drops error results. Callers (`agent.py`, `extraction_agent.py`) get `[]` and can't tell if scraping failed or if content was just empty. With errors surfaced, callers could retry with different URLs or report the failure.
**Depends on:** Web scraper retry logic (this PR).
**Effort:** S

## P4: Make Scraper Retry Count and Backoff Delays Configurable
**What:** Add `scraper_max_retries` and `scraper_backoff_delays` to `config.py` Settings and wire into `WebScraper.__init__`.
**Why:** Currently `_MAX_RETRIES=3` and `_BACKOFF_DELAYS=(1,2,4)` are hardcoded. Users on unreliable networks or scraping aggressive sites may need to tune these without code changes.
**Depends on:** Web scraper retry logic (this PR).
**Effort:** S
