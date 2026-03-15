"""CLI entry point for the Deep Research Agent."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from config import settings

app = typer.Typer(
    name="deep-research",
    help="Deep Research Agent — DeepSeek V3 + SearXNG",
    add_completion=False,
)
console = Console()


@app.command()
def research(
    topic: str = typer.Argument(help="Research topic or question"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output markdown file path"),
):
    """Run a deep research session on a single topic."""
    from deep_research.agent import DeepResearchAgent

    agent = DeepResearchAgent()
    result = asyncio.run(agent.research(topic))

    # Determine output path
    if output is None:
        out_dir = Path(settings.output_dir) / "reports"
        out_dir.mkdir(parents=True, exist_ok=True)
        # Sanitize topic for filename
        safe_name = "".join(c if c.isalnum() or c in " -_" else "" for c in topic)[:60].strip()
        output = str(out_dir / f"{safe_name}.md")

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(result.report, encoding="utf-8")
    console.print(f"\nReport saved to: [bold]{output}[/bold]")
    console.print(f"Quality score: {result.quality_score:.0%}")


@app.command(name="csv")
def csv_batch(
    csv_path: str = typer.Argument(help="Path to input CSV file"),
    template: str = typer.Option(..., "--template", "-t", help="Jinja2 template using column names, e.g. 'Research {{company_name}}'"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output CSV file path"),
    resume: bool = typer.Option(False, "--resume", "-r", help="Resume from checkpoint"),
):
    """Run batch research from a CSV file."""
    from csv_runner import run_csv_batch

    result_path = asyncio.run(run_csv_batch(csv_path, template, output, resume))
    console.print(f"\nResults written to: [bold]{result_path}[/bold]")


@app.command()
def extract(
    csv_path: str = typer.Argument(help="Path to input CSV file"),
    subject: str = typer.Option(..., "--subject", "-s", help="Jinja2 template for entity name, e.g. '{{company_name}}'"),
    fields: str = typer.Option(..., "--fields", "-f", help="Comma-separated field names to extract, e.g. 'founder,year_founded,revenue'"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output CSV file path"),
    resume: bool = typer.Option(False, "--resume", "-r", help="Resume from checkpoint"),
    debug: bool = typer.Option(False, "--debug", "-d", help="Enable LLM observability traces"),
):
    """Extract structured fields from a CSV using research-backed extraction."""
    from extract_runner import run_csv_extract

    result_path = asyncio.run(
        run_csv_extract(csv_path, subject, fields, output, resume, debug)
    )
    console.print(f"\nResults written to: [bold]{result_path}[/bold]")


@app.command()
def propose(
    csv_path: str = typer.Argument(help="Path to input CSV file"),
    subject: Optional[str] = typer.Option(None, "--subject", "-s", help="Which column identifies the entity"),
    num_fields: int = typer.Option(10, "--num", "-n", help="Number of fields to propose"),
    context: str = typer.Option("", "--context", "-c", help="Additional context about what you want to extract"),
    json_output: bool = typer.Option(False, "--json", "-j", help="Output as JSON for programmatic use"),
):
    """Analyze a CSV and propose fields to extract via deep research."""
    from deep_research.field_proposer import propose_fields

    import json as _json

    result = asyncio.run(propose_fields(csv_path, subject, num_fields, context))

    if json_output:
        console.print(_json.dumps(result.model_dump(), indent=2))
    else:
        console.print(f"\n[bold]Analysis:[/bold] {result.analysis}\n")
        console.print("[bold]Proposed Fields:[/bold]\n")
        for i, f in enumerate(result.proposed_fields, 1):
            console.print(f"  [green]{i}.[/green] [bold]{f.name}[/bold] [{f.expected_type}] ({f.difficulty})")
            console.print(f"     {f.description}")
            console.print(f"     [dim]{f.reasoning}[/dim]\n")

        # Print the extract command
        field_names = ",".join(f.name for f in result.proposed_fields)
        subj = subject or "{{" + "name" + "}}"
        console.print("[bold]Run extraction with:[/bold]")
        console.print(f"  deep-research extract {csv_path} -s '{subj}' -f '{field_names}'\n")


@app.command()
def health():
    """Check SearXNG and LLM connectivity."""
    from deep_research.llm_client import LLMClient
    from deep_research.searxng_client import SearXNGClient

    async def _check():
        searxng = SearXNGClient()
        llm = LLMClient()

        console.print("Checking SearXNG...", end=" ")
        if await searxng.health_check():
            console.print("[green]OK[/green]")
        else:
            console.print(f"[red]FAILED[/red] (is it running at {settings.searxng_base_url}?)")

        console.print("Checking LLM...", end=" ")
        if await llm.health_check():
            console.print("[green]OK[/green]")
        else:
            console.print(f"[red]FAILED[/red] (check {settings.llm_base_url} and API key)")

    asyncio.run(_check())


if __name__ == "__main__":
    app()
