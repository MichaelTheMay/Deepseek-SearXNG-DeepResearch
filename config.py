"""Configuration via environment variables with DR_ prefix."""

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    model_config = {"env_prefix": "DR_", "env_file": ".env", "env_file_encoding": "utf-8"}

    # LLM
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = "your-api-key-here"
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 4096
    llm_timeout: int = 60

    # LLM Rate Limiting
    llm_rpm_limit: int = 30  # requests per minute (adjust to your DeepSeek plan tier)

    # SearXNG
    searxng_base_url: str = "http://localhost:8888"
    searxng_urls: str = ""  # comma-separated URLs for multi-instance pool (overrides searxng_base_url)

    # Agent
    max_iterations: int = 5
    max_queries_per_iteration: int = 3
    max_urls_to_scrape: int = 5
    min_sources: int = 3
    context_budget_tokens: int = 60000

    # Extraction reliability
    use_research_preamble: bool = True
    research_preamble_max_iterations: int = 2
    search_retry_attempts: int = 2
    search_retry_delay: float = 1.0

    # Scraper
    scraper_timeout: int = 15
    scraper_concurrency: int = 5
    scrape_domain_delay: float = 1.0  # minimum seconds between requests to same domain

    # CSV Runner
    csv_concurrency: int = 3
    checkpoint_interval: int = 5

    # Output
    output_dir: str = "output"

    # Debug / Observability
    debug: bool = False
    trace_dir: str = "output/traces"


settings = Settings()
