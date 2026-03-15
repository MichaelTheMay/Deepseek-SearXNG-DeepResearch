"""Pydantic models for structured field extraction."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

from deep_research.models import Confidence, SearchQuery


class FieldCompleteness(str, Enum):
    FOUND = "found"
    UNCERTAIN = "uncertain"
    NOT_FOUND = "not_found"


class FieldSpec(BaseModel):
    name: str
    description: str = ""
    expected_type: str = "text"  # text | number | date | list


class FieldValue(BaseModel):
    field_name: str
    value: str = ""
    confidence: Confidence = Confidence.LOW
    source_url: str = ""
    evidence: str = ""
    conflicting_values: list[str] = Field(default_factory=list)


class FieldStatus(BaseModel):
    field_name: str
    status: FieldCompleteness = FieldCompleteness.NOT_FOUND
    best_value: str = ""
    confidence: Confidence = Confidence.LOW
    candidates: list[FieldValue] = Field(default_factory=list)

    def is_resolved(self) -> bool:
        return self.status == FieldCompleteness.FOUND and self.confidence in (
            Confidence.HIGH,
            Confidence.MEDIUM,
        )


class ExtractionState(BaseModel):
    entity_name: str
    fields: list[FieldSpec]
    row_context: dict[str, str] = Field(default_factory=dict)  # all known data for this row
    field_statuses: dict[str, FieldStatus] = Field(default_factory=dict)
    iteration: int = 0
    queries_used: list[str] = Field(default_factory=list)
    urls_scraped: list[str] = Field(default_factory=list)
    research_context: str = ""

    def init_field_statuses(self) -> None:
        for f in self.fields:
            if f.name not in self.field_statuses:
                self.field_statuses[f.name] = FieldStatus(field_name=f.name)

    def unresolved_fields(self) -> list[str]:
        return [
            name
            for name, status in self.field_statuses.items()
            if not status.is_resolved()
        ]

    def field_summary_text(self) -> str:
        lines = []
        for name, status in self.field_statuses.items():
            if status.best_value:
                lines.append(
                    f"- {name}: {status.best_value} "
                    f"({status.confidence.value}, {status.status.value})"
                )
            else:
                lines.append(f"- {name}: [not found]")
        return "\n".join(lines) if lines else "No fields extracted yet."


class ExtractionResult(BaseModel):
    entity_name: str
    fields: dict[str, str] = Field(default_factory=dict)
    confidences: dict[str, str] = Field(default_factory=dict)
    evidence: dict[str, str] = Field(default_factory=dict)       # field -> evidence quote
    field_sources: dict[str, str] = Field(default_factory=dict)  # field -> best source URL
    sources: list[str] = Field(default_factory=list)
    iterations_used: int = 0


# --- LLM Response Models ---


class FieldQueryGenerationResponse(BaseModel):
    queries: list[SearchQuery]


class ExtractedFieldValue(BaseModel):
    field_name: str
    value: str = ""
    confidence: Confidence = Confidence.LOW
    evidence: str = ""


class FieldExtractionResponse(BaseModel):
    extracted_fields: list[ExtractedFieldValue]
    contradictions: list[str] = Field(default_factory=list)


class FieldEvaluationAction(str, Enum):
    SEARCH_MORE = "search_more"
    FINALIZE = "finalize"


class FieldEvaluationResponse(BaseModel):
    action: FieldEvaluationAction
    reasoning: str = ""
    unresolved_fields: list[str] = Field(default_factory=list)


class ConsolidatedFieldValue(BaseModel):
    field_name: str
    final_value: str = ""
    confidence: Confidence = Confidence.LOW
    reasoning: str = ""


class FieldConsolidationResponse(BaseModel):
    consolidated_fields: list[ConsolidatedFieldValue]
