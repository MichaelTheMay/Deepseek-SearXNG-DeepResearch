"""Core ReAct research loop — the heart of the deep research agent."""

from __future__ import annotations

import asyncio

from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from config import settings
from deep_research.llm_client import LLMClient
from deep_research.models import (
    ActionType,
    AgentDecision,
    ContentAnalysisResponse,
    KnowledgeItem,
    QualityAssessment,
    QueryGenerationResponse,
    ResearchState,
    SynthesisResult,
)
from deep_research.prompts import (
    CONTENT_ANALYSIS,
    EVALUATION,
    QUALITY_ASSESSMENT,
    QUERY_GENERATION,
    SUMMARY_FOR_CSV,
    SYNTHESIS,
)
from deep_research.searxng_client import SearXNGClient
from deep_research.token_utils import count_tokens, truncate_to_budget
from deep_research.web_scraper import WebScraper, chunk_content, prioritize_urls

console = Console()


def _jaccard_similarity(a: str, b: str) -> float:
    set_a = set(a.lower().split())
    set_b = set(b.lower().split())
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


class DeepResearchAgent:
    def __init__(self):
        self.llm = LLMClient()
        self.searxng = SearXNGClient()
        self.scraper = WebScraper()

    async def research(self, topic: str) -> SynthesisResult:
        state = ResearchState(query=topic)

        console.print(Panel(f"[bold]Researching:[/bold] {topic}", style="blue"))

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Starting research...", total=None)

            while state.iteration < settings.max_iterations:
                state.iteration += 1
                progress.update(task, description=f"Iteration {state.iteration}/{settings.max_iterations}")

                # Step 1: Generate search queries
                progress.update(task, description=f"[{state.iteration}] Generating queries...")
                queries = await self._generate_queries(state)

                if not queries:
                    console.print("[yellow]No new queries generated, moving to synthesis.[/yellow]")
                    break

                # Step 2: Search
                progress.update(task, description=f"[{state.iteration}] Searching ({len(queries)} queries)...")
                search_results = await self.searxng.batch_search(queries)

                # Filter already-scraped URLs
                new_results = [r for r in search_results if r.url not in state.urls_scraped]
                state.all_search_results.extend(new_results)

                if not new_results:
                    console.print("[yellow]No new search results, moving to synthesis.[/yellow]")
                    break

                # Step 3: Prioritize and scrape
                progress.update(task, description=f"[{state.iteration}] Scraping top URLs...")
                prioritized = prioritize_urls(new_results, settings.max_urls_to_scrape)
                urls_to_scrape = [r.url for r in prioritized]
                scraped = await self.scraper.scrape_many(urls_to_scrape)
                state.urls_scraped.extend(urls_to_scrape)
                state.scraped_contents.extend(scraped)

                if not scraped:
                    console.print("[yellow]No content extracted, moving to synthesis.[/yellow]")
                    break

                # Step 4: Analyze content with LLM
                progress.update(task, description=f"[{state.iteration}] Analyzing {len(scraped)} pages...")
                new_items = await self._analyze_contents(state, scraped)

                if not new_items:
                    console.print("[yellow]No new knowledge extracted, moving to synthesis.[/yellow]")
                    break

                state.knowledge_items.extend(new_items)
                console.print(
                    f"  [green]+{len(new_items)} facts[/green] "
                    f"(total: {len(state.knowledge_items)} from {len(state.unique_sources())} sources)"
                )

                # Step 5: Check context budget
                knowledge_tokens = count_tokens(state.knowledge_text())
                if knowledge_tokens > settings.context_budget_tokens * 0.8:
                    console.print("[yellow]Context budget nearly full, moving to synthesis.[/yellow]")
                    break

                # Step 6: Evaluate completeness
                progress.update(task, description=f"[{state.iteration}] Evaluating completeness...")
                decision = await self._evaluate(state)

                console.print(
                    f"  Decision: [bold]{decision.action.value}[/bold] "
                    f"(confidence: {decision.confidence:.0%})"
                )

                if decision.action == ActionType.SYNTHESIZE:
                    break

                # Feed gaps back for next iteration
                if decision.knowledge_gaps:
                    console.print(f"  Gaps: {', '.join(decision.knowledge_gaps[:3])}")

            # Synthesize final report
            progress.update(task, description="Synthesizing report...")
            result = await self._synthesize(state)

            # Quality assessment
            progress.update(task, description="Assessing quality...")
            quality = await self._assess_quality(state.query, result.report)
            result.quality_score = quality.overall

            console.print(
                f"\n[green bold]Research complete![/green bold] "
                f"Quality: {quality.overall:.0%} | "
                f"Sources: {len(result.sources)} | "
                f"Iterations: {state.iteration}"
            )
            if quality.feedback:
                console.print(f"  [dim]{quality.feedback}[/dim]")

        state.status = "complete"
        state.result = result
        return result

    async def _generate_queries(self, state: ResearchState) -> list:
        prompt = QUERY_GENERATION.render(
            topic=state.query,
            num_queries=settings.max_queries_per_iteration,
            prior_queries=state.queries_used,
            knowledge_gaps=[],
        )

        resp = await self.llm.structured_output(
            system="You are a research query strategist. Generate diverse search queries.",
            user=prompt,
            model_class=QueryGenerationResponse,
        )

        # Deduplicate: reject queries too similar to prior ones
        novel_queries = []
        for q in resp.queries:
            is_duplicate = any(
                _jaccard_similarity(q.query, prior) > 0.7
                for prior in state.queries_used
            )
            if not is_duplicate:
                novel_queries.append(q)
                state.queries_used.append(q.query)

        return novel_queries

    async def _analyze_contents(
        self, state: ResearchState, scraped: list
    ) -> list[KnowledgeItem]:
        all_items: list[KnowledgeItem] = []
        existing_knowledge = state.knowledge_text() if state.knowledge_items else ""

        for page in scraped:
            # Chunk content to fit budget
            content = chunk_content(page.content, max_tokens=3000)
            if not content:
                continue

            prompt = CONTENT_ANALYSIS.render(
                topic=state.query,
                source_url=page.url,
                content=content,
                existing_knowledge=existing_knowledge if existing_knowledge else None,
            )

            try:
                resp = await self.llm.structured_output(
                    system="You are a research analyst. Extract factual claims.",
                    user=prompt,
                    model_class=ContentAnalysisResponse,
                )
                # Set source URL for all items
                for item in resp.knowledge_items:
                    item.source_url = page.url
                all_items.extend(resp.knowledge_items)
            except Exception as e:
                console.print(f"[yellow]Analysis failed for {page.url}: {e}[/yellow]")

        return all_items

    async def _evaluate(self, state: ResearchState) -> AgentDecision:
        # Truncate knowledge summary if too long
        knowledge_summary = state.knowledge_text()
        if count_tokens(knowledge_summary) > 4000:
            knowledge_summary = truncate_to_budget(knowledge_summary, 4000)

        prompt = EVALUATION.render(
            topic=state.query,
            num_items=len(state.knowledge_items),
            num_sources=len(state.unique_sources()),
            knowledge_summary=knowledge_summary,
            iteration=state.iteration,
            max_iterations=settings.max_iterations,
            min_sources=settings.min_sources,
        )

        return await self.llm.structured_output(
            system="You are a research completeness evaluator.",
            user=prompt,
            model_class=AgentDecision,
        )

    async def _synthesize(self, state: ResearchState) -> SynthesisResult:
        sources = state.unique_sources()
        knowledge = state.knowledge_text()

        # Truncate if needed
        if count_tokens(knowledge) > settings.context_budget_tokens:
            knowledge = truncate_to_budget(knowledge, settings.context_budget_tokens)

        prompt = SYNTHESIS.render(
            topic=state.query,
            knowledge=knowledge,
            sources=sources,
        )

        report = await self.llm.complete(
            system="You are a research report writer. Produce a comprehensive markdown report.",
            user=prompt,
        )

        # Generate CSV summary
        summary_prompt = SUMMARY_FOR_CSV.render(report=report[:3000])
        summary = await self.llm.complete(
            system="Summarize concisely in one paragraph.",
            user=summary_prompt,
        )

        return SynthesisResult(
            report=report,
            summary=summary.strip(),
            sources=sources,
        )

    async def _assess_quality(self, topic: str, report: str) -> QualityAssessment:
        prompt = QUALITY_ASSESSMENT.render(
            topic=topic,
            report=report[:5000],
        )

        try:
            return await self.llm.structured_output(
                system="You are a research quality assessor.",
                user=prompt,
                model_class=QualityAssessment,
            )
        except Exception:
            return QualityAssessment(
                completeness=0.5, citations=0.5,
                organization=0.5, overall=0.5,
                feedback="Quality assessment failed.",
            )
