"""Structured LLM call and agent step recording with JSON export."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class LLMCallRecord:
    call_id: str = ""
    timestamp: str = ""
    system_prompt: str = ""
    user_prompt: str = ""
    response: str = ""
    model: str = ""
    tokens_prompt: int = 0
    tokens_completion: int = 0
    latency_ms: float = 0.0
    json_mode: bool = False
    model_class: str = ""
    validation_attempts: int = 1
    error: str = ""

    def __post_init__(self):
        if not self.call_id:
            self.call_id = uuid.uuid4().hex[:12]
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()


@dataclass
class AgentStepRecord:
    step_type: str = ""
    iteration: int = 0
    timestamp: str = ""
    duration_ms: float = 0.0
    input_summary: str = ""
    output_summary: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()


class ResearchTracer:
    """Records LLM calls and agent steps for observability/debugging."""

    def __init__(self, entity_name: str = ""):
        self.entity_name = entity_name
        self.llm_calls: list[LLMCallRecord] = []
        self.agent_steps: list[AgentStepRecord] = []
        self.start_time = time.time()

    def record_llm_call(
        self,
        system_prompt: str,
        user_prompt: str,
        response: str,
        model: str = "",
        tokens_prompt: int = 0,
        tokens_completion: int = 0,
        latency_ms: float = 0.0,
        json_mode: bool = False,
        model_class: str = "",
        validation_attempts: int = 1,
        error: str = "",
    ) -> None:
        record = LLMCallRecord(
            system_prompt=system_prompt[:500],
            user_prompt=user_prompt[:1000],
            response=response[:1000],
            model=model,
            tokens_prompt=tokens_prompt,
            tokens_completion=tokens_completion,
            latency_ms=latency_ms,
            json_mode=json_mode,
            model_class=model_class,
            validation_attempts=validation_attempts,
            error=error,
        )
        self.llm_calls.append(record)

    def record_step(
        self,
        step_type: str,
        iteration: int = 0,
        duration_ms: float = 0.0,
        input_summary: str = "",
        output_summary: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        record = AgentStepRecord(
            step_type=step_type,
            iteration=iteration,
            duration_ms=duration_ms,
            input_summary=input_summary,
            output_summary=output_summary,
            metadata=metadata or {},
        )
        self.agent_steps.append(record)

    def export_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        trace = {
            "entity_name": self.entity_name,
            "total_duration_ms": (time.time() - self.start_time) * 1000,
            "total_llm_calls": len(self.llm_calls),
            "total_agent_steps": len(self.agent_steps),
            "llm_calls": [asdict(c) for c in self.llm_calls],
            "agent_steps": [asdict(s) for s in self.agent_steps],
        }

        path.write_text(json.dumps(trace, indent=2), encoding="utf-8")
        return path
