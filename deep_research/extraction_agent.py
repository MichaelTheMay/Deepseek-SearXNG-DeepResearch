"""Field extraction agent — structured data extraction via ReAct loop."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

import sys

from config import settings
from deep_research.extraction_models import (
    ExtractionResult,
    ExtractionState,
    ExtractedFieldValue,
    FieldCompleteness,
    FieldConsolidationResponse,
    FieldEvaluationAction,
    FieldEvaluationResponse,
    FieldExtractionResponse,
    FieldQueryGenerationResponse,
    FieldSpec,
    FieldValue,
)
from deep_research.extraction_prompts import (
    FIELD_CONSOLIDATION,
    FIELD_CONTENT_ANALYSIS,
    FIELD_EVALUATION,
    FIELD_EXTRACTION_FROM_CONTEXT,
    FIELD_QUERY_GENERATION,
)
from deep_research.llm_client import LLMClient
from deep_research.models import (
    Confidence,
    ContentAnalysisResponse,
    QueryGenerationResponse,
    SearchQuery,
)
from deep_research.prompts import CONTENT_ANALYSIS, QUERY_GENERATION
from deep_research.searxng_client import SearXNGClient
from deep_research.token_utils import truncate_to_budget
from deep_research.web_scraper import WebScraper, chunk_content, prioritize_urls

if TYPE_CHECKING:
    from deep_research.observability import ResearchTracer

_SPINNER = "line" if sys.platform == "win32" else "dots"
console = Console()


class FieldExtractionAgent:
    def __init__(self, tracer: ResearchTracer | None = None):
        self.llm = LLMClient()
        self.searxng = SearXNGClient()
        self.scraper = WebScraper()
        self.tracer = tracer

    async def extract(
        self,
        entity_name: str,
        fields: list[FieldSpec],
        row_context: dict[str, str] | None = None,
    ) -> ExtractionResult:
        state = ExtractionState(
            entity_name=entity_name,
            fields=fields,
            row_context=row_context or {},
        )
        state.init_field_statuses()

        console.print(
            Panel(
                f"[bold]Extracting fields for:[/bold] {entity_name}\n"
                f"Fields: {', '.join(f.name for f in fields)}",
                style="blue",
            )
        )

        # Phase 1 & 2: Research preamble — gather broad knowledge, then extract fields
        if settings.use_research_preamble:
            knowledge_text = await self._research_preamble(state)
            if knowledge_text:
                await self._extract_from_context(state, knowledge_text)
                state.research_context = knowledge_text
                if not state.unresolved_fields():
                    console.print("[green]All fields resolved from research context![/green]")
                    return self._build_result(state)

        # Phase 3: Targeted field extraction for remaining gaps
        resolved_count = 0

        with Progress(
            SpinnerColumn(_SPINNER),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Starting extraction...", total=None)

            while state.iteration < settings.max_iterations:
                state.iteration += 1
                step_start = time.time()
                progress.update(
                    task,
                    description=f"Iteration {state.iteration}/{settings.max_iterations}",
                )

                # 1. Generate field-targeted queries
                progress.update(
                    task,
                    description=f"[{state.iteration}] Generating queries for unresolved fields...",
                )
                queries = await self._generate_field_queries(state)
                if not queries:
                    console.print(
                        "[yellow]No new queries generated, moving to consolidation.[/yellow]"
                    )
                    break

                # 2. Search
                progress.update(
                    task,
                    description=f"[{state.iteration}] Searching ({len(queries)} queries)...",
                )
                search_results = await self.searxng.batch_search(queries)
                new_results = [
                    r for r in search_results if r.url not in state.urls_scraped
                ]

                if not new_results:
                    console.print(
                        "[yellow]No new search results, moving to consolidation.[/yellow]"
                    )
                    break

                # 3. Prioritize & scrape
                progress.update(
                    task,
                    description=f"[{state.iteration}] Scraping top URLs...",
                )
                prioritized = prioritize_urls(
                    new_results, settings.max_urls_to_scrape
                )
                urls_to_scrape = [r.url for r in prioritized]
                scraped = await self.scraper.scrape_many(urls_to_scrape)
                state.urls_scraped.extend(urls_to_scrape)

                if not scraped:
                    console.print(
                        "[yellow]No content extracted, moving to consolidation.[/yellow]"
                    )
                    break

                # 4. Extract field values from content
                progress.update(
                    task,
                    description=f"[{state.iteration}] Extracting fields from {len(scraped)} pages...",
                )
                await self._extract_fields_from_content(state, scraped)

                # Report progress
                unresolved = state.unresolved_fields()
                resolved_count = len(state.fields) - len(unresolved)
                console.print(
                    f"  [green]{resolved_count}/{len(state.fields)} fields resolved[/green]"
                )

                # 5. Early exit if all fields resolved
                if not unresolved:
                    console.print(
                        "[green]All fields resolved at sufficient confidence.[/green]"
                    )
                    if self.tracer:
                        self.tracer.record_step(
                            step_type="iteration_complete",
                            iteration=state.iteration,
                            duration_ms=(time.time() - step_start) * 1000,
                            input_summary=f"resolved: {resolved_count}/{len(state.fields)}",
                            output_summary="all_fields_resolved",
                        )
                    break

                # 6. Evaluate field completeness
                progress.update(
                    task,
                    description=f"[{state.iteration}] Evaluating field completeness...",
                )
                decision = await self._evaluate_field_completeness(state)
                decision_str = decision.action.value

                if self.tracer:
                    self.tracer.record_step(
                        step_type="iteration",
                        iteration=state.iteration,
                        duration_ms=(time.time() - step_start) * 1000,
                        input_summary=f"unresolved: {unresolved}",
                        output_summary=f"decision: {decision_str}",
                    )

                if decision.action == FieldEvaluationAction.FINALIZE:
                    console.print(
                        f"  Decision: [bold]finalize[/bold] — {decision.reasoning}"
                    )
                    break

                console.print(
                    f"  Decision: [bold]search_more[/bold] — "
                    f"targeting: {', '.join(decision.unresolved_fields[:3])}"
                )

            # 7. Consolidation — resolve conflicts, finalize values
            progress.update(task, description="Consolidating field values...")
            await self._consolidate_fields(state)

        result = self._build_result(state)

        console.print(
            f"\n[green bold]Extraction complete![/green bold] "
            f"Entity: {entity_name} | "
            f"Fields: {resolved_count}/{len(state.fields)} | "
            f"Iterations: {state.iteration}"
        )

        return result

    async def _research_preamble(self, state: ExtractionState) -> str:
        """Phase 1: Broad research to gather general knowledge about the entity."""
        console.print("[cyan]Phase 1: Broad research preamble...[/cyan]")

        # Generate broad, multi-faceted queries about the entity
        entity_topic = state.entity_name
        if state.row_context:
            context_parts = [f"{k}: {v}" for k, v in state.row_context.items() if v and k != ""]
            if context_parts:
                entity_topic += " (" + ", ".join(context_parts[:3]) + ")"

        prompt = QUERY_GENERATION.render(
            topic=entity_topic,
            num_queries=6,
            prior_queries=[],
            knowledge_gaps=[],
        )

        try:
            resp = await self.llm.structured_output(
                system="You are a research query strategist. Generate diverse search queries.",
                user=prompt,
                model_class=QueryGenerationResponse,
                tracer=self.tracer,
            )
            queries = resp.queries
        except (ValueError, Exception) as e:
            console.print(f"[yellow]Research preamble query generation failed: {e}[/yellow]")
            return ""

        if not queries:
            return ""

        # Search
        search_results = await self.searxng.batch_search(queries)
        if not search_results:
            return ""

        # Scrape top results
        prioritized = prioritize_urls(search_results, settings.max_urls_to_scrape)
        urls_to_scrape = [r.url for r in prioritized]
        scraped = await self.scraper.scrape_many(urls_to_scrape)
        state.urls_scraped.extend(urls_to_scrape)

        if not scraped:
            return ""

        # Analyze each page to extract knowledge items
        all_knowledge: list[str] = []
        for page in scraped:
            content = chunk_content(page.content, max_tokens=3000)
            if not content:
                continue

            analysis_prompt = CONTENT_ANALYSIS.render(
                topic=state.entity_name,
                source_url=page.url,
                content=content,
                existing_knowledge="\n".join(all_knowledge[-20:]) if all_knowledge else None,
            )

            try:
                analysis = await self.llm.structured_output(
                    system="You are a research analyst. Extract factual claims from the provided source content.",
                    user=analysis_prompt,
                    model_class=ContentAnalysisResponse,
                    tracer=self.tracer,
                )
                for item in analysis.knowledge_items:
                    all_knowledge.append(f"({item.confidence.value}) {item.fact} [Source: {page.url}]")
            except (ValueError, Exception) as e:
                console.print(f"[yellow]Content analysis failed for {page.url}: {e}[/yellow]")

        if not all_knowledge:
            return ""

        knowledge_text = "\n".join(all_knowledge)
        knowledge_text = truncate_to_budget(knowledge_text, 4000)

        console.print(f"  [green]Gathered {len(all_knowledge)} knowledge items from {len(scraped)} pages[/green]")
        return knowledge_text

    async def _extract_from_context(self, state: ExtractionState, knowledge_text: str) -> None:
        """Phase 2: Extract all field values from gathered knowledge in a single LLM call."""
        console.print("[cyan]Phase 2: Extracting fields from research context...[/cyan]")

        prompt = FIELD_EXTRACTION_FROM_CONTEXT.render(
            entity_name=state.entity_name,
            target_fields=state.fields,
            knowledge_text=knowledge_text,
            row_context=state.row_context if state.row_context else None,
        )

        try:
            resp = await self.llm.structured_output(
                system="You are a data extraction specialist. Extract specific field values from gathered knowledge.",
                user=prompt,
                model_class=FieldExtractionResponse,
                tracer=self.tracer,
            )

            for extracted in resp.extracted_fields:
                if not extracted.value or extracted.field_name not in state.field_statuses:
                    continue

                fv = FieldValue(
                    field_name=extracted.field_name,
                    value=extracted.value,
                    confidence=extracted.confidence,
                    source_url="research_preamble",
                    evidence=extracted.evidence,
                )

                fs = state.field_statuses[extracted.field_name]
                fs.candidates.append(fv)

                confidence_rank = {Confidence.HIGH: 3, Confidence.MEDIUM: 2, Confidence.LOW: 1}
                if confidence_rank.get(extracted.confidence, 0) > confidence_rank.get(fs.confidence, 0):
                    fs.best_value = extracted.value
                    fs.confidence = extracted.confidence
                    fs.status = (
                        FieldCompleteness.FOUND
                        if extracted.confidence in (Confidence.HIGH, Confidence.MEDIUM)
                        else FieldCompleteness.UNCERTAIN
                    )
                elif not fs.best_value:
                    fs.best_value = extracted.value
                    fs.confidence = extracted.confidence
                    fs.status = FieldCompleteness.UNCERTAIN

            resolved = len(state.fields) - len(state.unresolved_fields())
            console.print(f"  [green]{resolved}/{len(state.fields)} fields resolved from context[/green]")

        except (ValueError, Exception) as e:
            console.print(f"[yellow]Context extraction failed: {e}[/yellow]")

    async def _generate_field_queries(self, state: ExtractionState) -> list:
        unresolved = state.unresolved_fields()
        if not unresolved:
            return []

        known_values = {
            name: status.best_value
            for name, status in state.field_statuses.items()
            if status.best_value
        }
        # Full FieldSpec objects for unresolved fields (carries descriptions)
        unresolved_specs = [f for f in state.fields if f.name in unresolved]

        prompt = FIELD_QUERY_GENERATION.render(
            entity_name=state.entity_name,
            unresolved_fields_full=unresolved_specs,
            row_context=state.row_context if state.row_context else None,
            num_queries=min(settings.max_queries_per_iteration, len(unresolved) * 2),
            prior_queries=state.queries_used,
            known_values=known_values if known_values else None,
            research_context=state.research_context if state.research_context else None,
        )

        try:
            resp = await self.llm.structured_output(
                system="You are a research query strategist. Generate targeted search queries to find specific data fields.",
                user=prompt,
                model_class=FieldQueryGenerationResponse,
                tracer=self.tracer,
            )
        except (ValueError, Exception) as e:
            console.print(f"[yellow]Query generation failed: {e}[/yellow]")
            return []

        # Deduplicate
        novel = []
        for q in resp.queries:
            if q.query not in state.queries_used:
                novel.append(q)
                state.queries_used.append(q.query)

        return novel

    async def _extract_fields_from_content(self, state: ExtractionState, scraped: list) -> None:
        unresolved = state.unresolved_fields()
        target_fields = [f for f in state.fields if f.name in unresolved]
        if not target_fields:
            target_fields = state.fields  # Re-check all fields for better values

        known_values = {
            name: status.best_value
            for name, status in state.field_statuses.items()
            if status.best_value
        }

        for page in scraped:
            content = chunk_content(page.content, max_tokens=3000)
            if not content:
                continue

            prompt = FIELD_CONTENT_ANALYSIS.render(
                entity_name=state.entity_name,
                target_fields=target_fields,
                source_url=page.url,
                content=content,
                row_context=state.row_context if state.row_context else None,
                known_values=known_values if known_values else None,
            )

            try:
                resp = await self.llm.structured_output(
                    system="You are a data extraction specialist. Extract specific field values from content.",
                    user=prompt,
                    model_class=FieldExtractionResponse,
                    tracer=self.tracer,
                )

                for extracted in resp.extracted_fields:
                    if not extracted.value or extracted.field_name not in state.field_statuses:
                        continue

                    fv = FieldValue(
                        field_name=extracted.field_name,
                        value=extracted.value,
                        confidence=extracted.confidence,
                        source_url=page.url,
                        evidence=extracted.evidence,
                    )

                    fs = state.field_statuses[extracted.field_name]
                    fs.candidates.append(fv)

                    # Update best value if this is higher confidence
                    confidence_rank = {Confidence.HIGH: 3, Confidence.MEDIUM: 2, Confidence.LOW: 1}
                    if confidence_rank.get(extracted.confidence, 0) > confidence_rank.get(fs.confidence, 0):
                        fs.best_value = extracted.value
                        fs.confidence = extracted.confidence
                        fs.status = (
                            FieldCompleteness.FOUND
                            if extracted.confidence in (Confidence.HIGH, Confidence.MEDIUM)
                            else FieldCompleteness.UNCERTAIN
                        )
                    elif not fs.best_value:
                        fs.best_value = extracted.value
                        fs.confidence = extracted.confidence
                        fs.status = FieldCompleteness.UNCERTAIN

            except Exception as e:
                console.print(
                    f"[yellow]Field extraction failed for {page.url}: {e}[/yellow]"
                )

    async def _evaluate_field_completeness(
        self, state: ExtractionState
    ) -> FieldEvaluationResponse:
        found_count = sum(
            1
            for s in state.field_statuses.values()
            if s.status == FieldCompleteness.FOUND
        )

        prompt = FIELD_EVALUATION.render(
            entity_name=state.entity_name,
            field_statuses=state.field_statuses,
            found_count=found_count,
            total_count=len(state.fields),
            iteration=state.iteration,
            max_iterations=settings.max_iterations,
            queries_used=len(state.queries_used),
            urls_scraped=len(state.urls_scraped),
        )

        try:
            return await self.llm.structured_output(
                system="You are a data completeness evaluator.",
                user=prompt,
                model_class=FieldEvaluationResponse,
                tracer=self.tracer,
            )
        except (ValueError, Exception) as e:
            console.print(f"[yellow]Field evaluation failed: {e}[/yellow]")
            return FieldEvaluationResponse(action=FieldEvaluationAction.FINALIZE, reasoning=f"Evaluation error: {e}")

    async def _consolidate_fields(self, state: ExtractionState) -> None:
        # Only consolidate if there are candidates with conflicts
        needs_consolidation = any(
            len(s.candidates) > 1 for s in state.field_statuses.values()
        )
        if not needs_consolidation:
            return

        prompt = FIELD_CONSOLIDATION.render(
            entity_name=state.entity_name,
            field_statuses=state.field_statuses,
        )

        try:
            resp = await self.llm.structured_output(
                system="You are a data consolidation specialist. Resolve conflicting values and pick the best-supported one.",
                user=prompt,
                model_class=FieldConsolidationResponse,
                tracer=self.tracer,
            )

            for consolidated in resp.consolidated_fields:
                if consolidated.field_name in state.field_statuses:
                    fs = state.field_statuses[consolidated.field_name]
                    fs.best_value = consolidated.final_value
                    fs.confidence = consolidated.confidence
                    if consolidated.final_value:
                        fs.status = FieldCompleteness.FOUND
                    else:
                        fs.status = FieldCompleteness.NOT_FOUND

        except Exception as e:
            console.print(f"[yellow]Consolidation failed: {e}[/yellow]")

    def _build_result(self, state: ExtractionState) -> ExtractionResult:
        fields_out: dict[str, str] = {}
        confidences_out: dict[str, str] = {}
        evidence_out: dict[str, str] = {}
        field_sources_out: dict[str, str] = {}

        for name, status in state.field_statuses.items():
            # Treat empty/whitespace-only values as LOW confidence
            if not status.best_value or not status.best_value.strip():
                status.best_value = ""
                status.confidence = Confidence.LOW
            fields_out[name] = status.best_value
            confidences_out[name] = status.confidence.value
            # Find best candidate's evidence and source
            best_candidate = None
            for c in status.candidates:
                if c.value == status.best_value:
                    best_candidate = c
                    break
            if not best_candidate and status.candidates:
                best_candidate = status.candidates[0]
            evidence_out[name] = best_candidate.evidence if best_candidate else ""
            field_sources_out[name] = best_candidate.source_url if best_candidate else ""

        all_sources = list(
            {
                fv.source_url
                for s in state.field_statuses.values()
                for fv in s.candidates
                if fv.source_url
            }
        )

        return ExtractionResult(
            entity_name=state.entity_name,
            fields=fields_out,
            confidences=confidences_out,
            evidence=evidence_out,
            field_sources=field_sources_out,
            sources=all_sources,
            iterations_used=state.iteration,
        )
