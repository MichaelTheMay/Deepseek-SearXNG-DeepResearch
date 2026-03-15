"""Async OpenAI-compatible LLM client with JSON mode and retry logic."""

from __future__ import annotations

import asyncio
import json
import time
from typing import TYPE_CHECKING, TypeVar

from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError
from rich.console import Console
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from config import settings

if TYPE_CHECKING:
    from deep_research.observability import ResearchTracer

console = Console()

T = TypeVar("T", bound=BaseModel)


class LLMClient:
    def __init__(self):
        self.client = AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=settings.llm_timeout,
        )
        self.model = settings.llm_model
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.llm_max_tokens

    async def health_check(self) -> bool:
        try:
            resp = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "Say 'ok'"}],
                max_tokens=5,
            )
            return bool(resp.choices)
        except Exception:
            return False

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((Exception,)),
        before_sleep=lambda rs: console.print(f"[yellow]LLM retry {rs.attempt_number}...[/yellow]"),
    )
    async def complete(
        self,
        system: str,
        user: str,
        json_mode: bool = False,
        tracer: ResearchTracer | None = None,
    ) -> str:
        kwargs: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        # Acquire rate limit token before making the API call
        from deep_research.rate_limiter import get_llm_limiter
        try:
            await get_llm_limiter().acquire()
        except asyncio.TimeoutError:
            raise RuntimeError("LLM rate limiter timeout — too many concurrent requests")

        start = time.time()
        resp = await self.client.chat.completions.create(**kwargs)
        content = resp.choices[0].message.content or ""
        latency_ms = (time.time() - start) * 1000

        if tracer:
            usage = resp.usage
            tracer.record_llm_call(
                system_prompt=system,
                user_prompt=user,
                response=content,
                model=self.model,
                tokens_prompt=usage.prompt_tokens if usage else 0,
                tokens_completion=usage.completion_tokens if usage else 0,
                latency_ms=latency_ms,
                json_mode=json_mode,
            )

        return content

    async def structured_output(
        self,
        system: str,
        user: str,
        model_class: type[T],
        tracer: ResearchTracer | None = None,
    ) -> T:
        schema_info = model_class.model_json_schema()
        system_with_schema = (
            f"{system}\n\n"
            f"You MUST respond with valid JSON matching this schema:\n"
            f"```json\n{json.dumps(schema_info, indent=2)}\n```\n"
            f"Respond ONLY with the JSON object, no other text."
        )

        max_retries = 2
        last_error = ""

        for attempt in range(max_retries + 1):
            prompt = user
            if attempt > 0 and last_error:
                prompt = (
                    f"{user}\n\n"
                    f"PREVIOUS ATTEMPT FAILED VALIDATION: {last_error}\n"
                    f"Please fix the JSON and try again."
                )

            raw = await self.complete(system_with_schema, prompt, json_mode=True, tracer=tracer)

            try:
                data = json.loads(raw)
                return model_class.model_validate(data)
            except (json.JSONDecodeError, ValidationError) as e:
                last_error = str(e)
                console.print(f"[yellow]Structured output attempt {attempt + 1} failed: {last_error[:100]}[/yellow]")

        if tracer:
            tracer.record_llm_call(
                system_prompt="[structured_output validation]",
                user_prompt=model_class.__name__,
                response="FAILED",
                model=self.model,
                model_class=model_class.__name__,
                validation_attempts=max_retries + 1,
                error=last_error[:200],
            )
        raise ValueError(f"Failed to get valid structured output after {max_retries + 1} attempts: {last_error}")
