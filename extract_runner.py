"""CSV batch runner for structured field extraction."""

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
from deep_research.checkpoint import (
    checkpoint_key,
    clear_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from deep_research.extraction_agent import FieldExtractionAgent
from deep_research.extraction_models import FieldSpec

console = Console()


def _parse_fields(fields_str: str) -> list[FieldSpec]:
    """Parse comma-separated field names into FieldSpec list."""
    return [
        FieldSpec(name=name.strip())
        for name in fields_str.split(",")
        if name.strip()
    ]


def _render_subject(template_str: str, row: dict[str, str]) -> str:
    tpl = Template(template_str)
    return tpl.render(**row)


def _validate_subject_template(template_str: str, columns: list[str]) -> list[str]:
    from jinja2 import Environment, meta

    env = Environment()
    ast = env.parse(template_str)
    referenced = meta.find_undeclared_variables(ast)
    return [v for v in referenced if v not in columns]


def _safe_column_name(name: str, existing_columns: list[str]) -> str:
    """Prefix with 'extracted_' if name collides with existing CSV column."""
    if name in existing_columns:
        return f"extracted_{name}"
    return name


async def run_csv_extract(
    csv_path: str,
    subject_template: str,
    fields_str: str,
    output_path: str | None = None,
    resume: bool = False,
    debug: bool = False,
) -> str:
    csv_file = Path(csv_path)
    if not csv_file.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    # Read CSV
    with open(csv_file, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        rows = list(reader)

    if not rows:
        raise ValueError("CSV file is empty")

    # Validate subject template
    missing = _validate_subject_template(subject_template, columns)
    if missing:
        raise ValueError(
            f"Subject template references columns not in CSV: {', '.join(missing)}"
        )

    # Parse fields
    field_specs = _parse_fields(fields_str)
    if not field_specs:
        raise ValueError("No fields specified")

    # Checkpoint setup
    ck_key = checkpoint_key(csv_path, f"{subject_template}:{fields_str}", mode="extract")
    completed: dict[int, dict] = {}
    if resume:
        loaded = load_checkpoint(ck_key)
        if loaded:
            completed = loaded
            console.print(
                f"[green]Resuming: {len(completed)}/{len(rows)} rows already complete[/green]"
            )

    # Output path
    if output_path is None:
        output_path = str(csv_file.with_name(f"{csv_file.stem}_extracted.csv"))

    # Trace directory
    trace_dir = Path(settings.trace_dir) if debug else None
    if trace_dir:
        trace_dir.mkdir(parents=True, exist_ok=True)

    # Semaphore for concurrency control
    semaphore = asyncio.Semaphore(settings.csv_concurrency)

    async def process_row(idx: int, row: dict[str, str]) -> tuple[int, dict]:
        if idx in completed:
            return idx, completed[idx]

        subject = _render_subject(subject_template, row)
        if not subject.strip():
            # Empty subject — mark all fields NOT_PROCESSED
            result_data = {
                "fields": {f.name: "" for f in field_specs},
                "confidences": {f.name: "low" for f in field_specs},
            }
            return idx, result_data

        async with semaphore:
            console.print(f"\n[bold]Row {idx + 1}/{len(rows)}:[/bold] {subject}")

            # Create tracer if debug mode
            tracer = None
            if debug:
                from deep_research.observability import ResearchTracer

                tracer = ResearchTracer(entity_name=subject)

            agent = FieldExtractionAgent(tracer=tracer)

            try:
                result = await agent.extract(subject, field_specs)

                # Export trace if debug
                if tracer and trace_dir:
                    safe_name = "".join(
                        c if c.isalnum() or c in " -_" else "" for c in subject
                    )[:50].strip()
                    tracer.export_json(trace_dir / f"{safe_name}_{idx}.json")

                return idx, {
                    "fields": result.fields,
                    "confidences": result.confidences,
                }
            except Exception as e:
                console.print(f"[red]Row {idx + 1} failed: {e}[/red]")
                return idx, {
                    "fields": {f.name: f"ERROR: {e}" for f in field_specs},
                    "confidences": {f.name: "low" for f in field_specs},
                }

    # Process rows with progress bar
    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Extracting fields", total=len(rows))
        progress.update(task, completed=len(completed))

        pending_indices = [i for i in range(len(rows)) if i not in completed]

        tasks = [process_row(i, rows[i]) for i in pending_indices]
        for coro in asyncio.as_completed(tasks):
            idx, result_data = await coro
            completed[idx] = result_data
            progress.update(task, completed=len(completed))

            # Periodic checkpoint
            if len(completed) % settings.checkpoint_interval == 0:
                save_checkpoint(ck_key, completed)

    # Final checkpoint save
    save_checkpoint(ck_key, completed)

    # Build output columns: original + field + field_confidence for each field
    field_column_map = {}
    for f in field_specs:
        col_name = _safe_column_name(f.name, columns)
        conf_col_name = _safe_column_name(f"{f.name}_confidence", columns)
        field_column_map[f.name] = (col_name, conf_col_name)

    output_columns = list(columns)
    for f in field_specs:
        col_name, conf_col_name = field_column_map[f.name]
        output_columns.append(col_name)
        output_columns.append(conf_col_name)

    # Write output CSV
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=output_columns)
        writer.writeheader()
        for i, row in enumerate(rows):
            row_out = dict(row)
            result_data = completed.get(i, {})
            fields_data = result_data.get("fields", {})
            conf_data = result_data.get("confidences", {})

            for field_spec in field_specs:
                col_name, conf_col_name = field_column_map[field_spec.name]
                row_out[col_name] = fields_data.get(field_spec.name, "NOT_PROCESSED")
                row_out[conf_col_name] = conf_data.get(field_spec.name, "low")

            writer.writerow(row_out)

    # Clear checkpoint on success
    clear_checkpoint(ck_key)

    console.print(f"\n[green bold]Extraction complete![/green bold] Output: {output_path}")
    if debug and trace_dir:
        console.print(f"Traces saved to: {trace_dir}")

    return output_path
