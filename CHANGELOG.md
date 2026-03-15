# Changelog

All notable changes to this project will be documented in this file.

## [0.1.1.0] - 2026-03-15

### Added
- Exponential backoff retry (3 attempts: 1s, 2s, 4s) for transient HTTP failures in web scraper
- Unified error classifier (`_classify_error`) that categorizes exceptions as retryable or permanent
- DNS resolution failures correctly identified as permanent errors (no wasted retries)
- `error` field on `ScrapedContent` model to surface failure reasons instead of silently returning empty
- Warning log when `scrape_many` returns zero successful results
- 21 new tests covering all retry/classification/filtering codepaths

### Changed
- HTTP client reused across retry attempts (single TCP connection per URL)
- Semaphore released during backoff sleep so other URLs can proceed
- Domain throttle applied only on first attempt (backoff already provides spacing)
- Retry log messages now show every failed attempt with categorized error info

## [0.1.0.0] - 2026-03-15

### Added
- Initial project setup with ReAct research loop, field extraction, and SearXNG search
