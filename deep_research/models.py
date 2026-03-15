"""Pydantic models for the deep research agent."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# --- Search ---

class SearchType(str, Enum):
    GENERAL = "general"
    NEWS = "news"
    SCIENCE = "science"


class SearchQuery(BaseModel):
    query: str
    intent: str = Field(description="Why this query is useful")
    search_type: SearchType = SearchType.GENERAL


class SearchResult(BaseModel):
    title: str
    url: str
    snippet: str = ""
    score: float = 0.0
    engine: str = ""


# --- Scraping ---

class ExtractionMethod(str, Enum):
    TRAFILATURA = "trafilatura"
    READABILITY = "readability"
    BEAUTIFULSOUP = "beautifulsoup"
    FAILED = "failed"


class ScrapedContent(BaseModel):
    url: str
    title: str = ""
    content: str = ""
    extraction_method: ExtractionMethod = ExtractionMethod.FAILED
    content_length: int = 0
    error: str = ""


# --- Knowledge ---

class Confidence(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class KnowledgeItem(BaseModel):
    fact: str
    source_url: str
    confidence: Confidence = Confidence.MEDIUM
    category: str = ""


# --- Agent Decisions ---

class ActionType(str, Enum):
    SEARCH_MORE = "search_more"
    SYNTHESIZE = "synthesize"


class AgentDecision(BaseModel):
    action: ActionType
    reasoning: str = ""
    knowledge_gaps: list[str] = Field(default_factory=list)
    new_queries: list[SearchQuery] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


# --- Synthesis ---

class SynthesisResult(BaseModel):
    report: str = Field(description="Full markdown report")
    summary: str = Field(description="One-paragraph summary for CSV")
    sources: list[str] = Field(default_factory=list)
    quality_score: float = Field(default=0.0, ge=0.0, le=1.0)


# --- Research State (for checkpointing) ---

class ResearchState(BaseModel):
    query: str
    iteration: int = 0
    all_search_results: list[SearchResult] = Field(default_factory=list)
    scraped_contents: list[ScrapedContent] = Field(default_factory=list)
    knowledge_items: list[KnowledgeItem] = Field(default_factory=list)
    queries_used: list[str] = Field(default_factory=list)
    urls_scraped: list[str] = Field(default_factory=list)
    status: str = "in_progress"
    result: Optional[SynthesisResult] = None

    def unique_sources(self) -> list[str]:
        return list({k.source_url for k in self.knowledge_items})

    def knowledge_text(self) -> str:
        if not self.knowledge_items:
            return "No knowledge gathered yet."
        lines = []
        for i, k in enumerate(self.knowledge_items, 1):
            lines.append(f"[{i}] ({k.confidence.value}) {k.fact} [Source: {k.source_url}]")
        return "\n".join(lines)


# --- LLM Responses ---

class QueryGenerationResponse(BaseModel):
    queries: list[SearchQuery]


class ContentAnalysisResponse(BaseModel):
    knowledge_items: list[KnowledgeItem]
    contradictions: list[str] = Field(default_factory=list)


class QualityAssessment(BaseModel):
    completeness: float = Field(ge=0.0, le=1.0)
    citations: float = Field(ge=0.0, le=1.0)
    organization: float = Field(ge=0.0, le=1.0)
    overall: float = Field(ge=0.0, le=1.0)
    feedback: str = ""
