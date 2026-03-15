"""CSV batch runner: template rendering, concurrency, checkpoints."""

from __future__ import annotations

import asyncio
import csv
from pathlib import Path

from jinja2 import Template
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
)

from config import settings
from deep_research.agent import DeepResearchAgent
from deep_research.checkpoint import (
    checkpoint_key,
    clear_checkpoint,
    load_checkpoint,
    save_checkpoint,
)

console = Console()


def _render_template(template_str: str, row: dict[str, str]) -> str:
    tpl = Template(template_str)
    return tpl.render(**row)


def _validate_template(template_str: str, columns: list[str]) -> list[str]:
    """Check that all variables in the template exist as CSV columns."""
    from jinja2 import Environment, meta
    env = Environment()
    ast = env.parse(template_str)
    referenced = meta.find_undeclared_variables(ast)
    missing = [v for v in referenced if v not in columns]
    return missing


async def run_csv_batch(
    csv_path: str,
    template_str: str,
    output_path: str | None = None,
    resume: bool = False,
) -> str:
    csv_file = Path(csv_path)
    if not csv_file.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    # Read CSV
    with open(csv_file, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        rows = list(reader)

    if not rows:
        raise ValueError("CSV file is empty")

    # Validate template
    missing = _validate_template(template_str, columns)
    if missing:
        raise ValueError(f"Template references columns not in CSV: {', '.join(missing)}")

    # Checkpoint setup
    ck_key = checkpoint_key(csv_path, template_str)
    completed: dict[int, str] = {}
    if resume:
        completed = load_checkpoint(ck_key)
        if completed:
            console.print(f"[green]Resuming: {len(completed)}/{len(rows)} rows already complete[/green]")

    # Output paths
    if output_path is None:
        output_path = str(csv_file.with_name(f"{csv_file.stem}_results.csv"))

    reports_dir = Path(settings.output_dir) / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Semaphore for concurrency control
    semaphore = asyncio.Semaphore(settings.csv_concurrency)
    agent = DeepResearchAgent()

    async def process_row(idx: int, row: dict[str, str]) -> tuple[int, str]:
        if idx in completed:
            return idx, completed[idx]

        async with semaphore:
            topic = _render_template(template_str, row)
            console.print(f"\n[bold]Row {idx + 1}/{len(rows)}:[/bold] {topic}")

            try:
                result = await agent.research(topic)

                # Save individual report
                report_file = reports_dir / f"row_{idx + 1:04d}.md"
                report_file.write_text(result.report, encoding="utf-8")

                return idx, result.summary
            except Exception as e:
                console.print(f"[red]Row {idx + 1} failed: {e}[/red]")
                return idx, f"ERROR: {e}"

    # Process rows with progress bar
    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Processing rows", total=len(rows))
        progress.update(task, completed=len(completed))

        # Process in batches respecting concurrency
        pending_indices = [i for i in range(len(rows)) if i not in completed]

        tasks = [process_row(i, rows[i]) for i in pending_indices]
        for coro in asyncio.as_completed(tasks):
            idx, summary = await coro
            completed[idx] = summary
            progress.update(task, completed=len(completed))

            # Periodic checkpoint
            if len(completed) % settings.checkpoint_interval == 0:
                save_checkpoint(ck_key, completed)

    # Final checkpoint save
    save_checkpoint(ck_key, completed)

    # Write output CSV
    output_columns = list(columns) + ["research_summary"]
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=output_columns)
        writer.writeheader()
        for i, row in enumerate(rows):
            row_out = dict(row)
            row_out["research_summary"] = completed.get(i, "NOT_PROCESSED")
            writer.writerow(row_out)

    # Clear checkpoint on success
    clear_checkpoint(ck_key)

    console.print(f"\n[green bold]Batch complete![/green bold] Output: {output_path}")
    console.print(f"Reports saved to: {reports_dir}")

    return output_path
