"""
MCP Server for Deep Research Agent.

Exposes research and extraction capabilities as tools that AI agents can call.
Run with: python mcp_server.py
Or via: mcp run mcp_server.py
"""

from __future__ import annotations

import asyncio
import csv
import json
import sys
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

# Ensure project root is on path for imports
sys.path.insert(0, str(Path(__file__).parent))

from config import settings

mcp = FastMCP(
    "deep-research",
    instructions="Deep Research Agent — web research and structured data extraction for CSV enrichment. "
    "Workflow: 1) health_check 2) load_csv 3) propose_fields 4) set_fields 5) extract_row/extract_batch 6) get_results",
)

# ---------------------------------------------------------------------------
# Session state — tracks loaded CSV and extraction progress across tool calls
# ---------------------------------------------------------------------------

_state: dict[str, Any] = {
    "csv_path": None,
    "columns": [],
    "rows": [],
    "subject_column": None,
    "fields": [],          # list of FieldSpec dicts
    "results": {},         # row_index -> extraction result
    "reports": {},         # row_index -> research report
}


def _reset_state():
    _state.update({
        "csv_path": None,
        "columns": [],
        "rows": [],
        "subject_column": None,
        "fields": [],
        "results": {},
        "reports": {},
    })


# ---------------------------------------------------------------------------
# Tool: health_check
# ---------------------------------------------------------------------------

@mcp.tool()
async def health_check() -> str:
    """Check connectivity to the LLM (DeepSeek) and SearXNG search engine.
    Call this first to verify the system is ready."""
    from deep_research.llm_client import LLMClient
    from deep_research.searxng_client import SearXNGClient

    llm = LLMClient()
    searxng = SearXNGClient()

    llm_ok = await llm.health_check()
    searxng_ok = await searxng.health_check()

    return json.dumps({
        "llm": {"status": "ok" if llm_ok else "failed", "url": settings.llm_base_url, "model": settings.llm_model},
        "searxng": {"status": "ok" if searxng_ok else "failed", "url": settings.searxng_base_url},
        "ready": llm_ok and searxng_ok,
    }, indent=2)


# ---------------------------------------------------------------------------
# Tool: load_csv
# ---------------------------------------------------------------------------

@mcp.tool()
async def load_csv(csv_path: str, subject_column: str | None = None) -> str:
    """Load a CSV file and return its structure and sample data.

    Args:
        csv_path: Path to the CSV file
        subject_column: Which column identifies the entity (e.g., 'company_name'). If not provided, the first column is used.

    Returns:
        JSON with columns, row count, sample rows, and suggested subject column.
    """
    path = Path(csv_path)
    if not path.exists():
        return json.dumps({"error": f"File not found: {csv_path}"})

    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        rows = list(reader)

    if not rows:
        return json.dumps({"error": "CSV is empty"})

    _state["csv_path"] = str(path.resolve())
    _state["columns"] = columns
    _state["rows"] = rows
    _state["subject_column"] = subject_column or columns[0]
    _state["fields"] = []
    _state["results"] = {}
    _state["reports"] = {}

    sample = rows[:5]
    # Truncate long values in samples
    for row in sample:
        for k, v in row.items():
            if len(str(v)) > 100:
                row[k] = str(v)[:100] + "..."

    return json.dumps({
        "status": "loaded",
        "csv_path": str(path.resolve()),
        "row_count": len(rows),
        "columns": columns,
        "subject_column": _state["subject_column"],
        "sample_rows": sample,
    }, indent=2)


# ---------------------------------------------------------------------------
# Tool: propose_fields
# ---------------------------------------------------------------------------

@mcp.tool()
async def propose_fields(
    num_fields: int = 10,
    context: str = "",
) -> str:
    """Analyze the loaded CSV and propose fields to extract via web research.

    Call load_csv first. The LLM will analyze the data and suggest valuable
    fields that can be populated by searching the web.

    Args:
        num_fields: Number of fields to propose (default 10)
        context: Additional context about what you want to extract (e.g., "I need financial data" or "focus on founders and leadership")

    Returns:
        JSON with analysis and proposed fields, each with name, description, type, reasoning, and difficulty.
    """
    if not _state["rows"]:
        return json.dumps({"error": "No CSV loaded. Call load_csv first."})

    from deep_research.field_proposer import propose_fields as _propose

    result = await _propose(
        csv_path=_state["csv_path"],
        subject_column=_state["subject_column"],
        num_fields=num_fields,
        context=context,
    )

    return json.dumps(result.model_dump(), indent=2)


# ---------------------------------------------------------------------------
# Tool: set_fields
# ---------------------------------------------------------------------------

@mcp.tool()
async def set_fields(fields: str) -> str:
    """Set the fields to extract. Call this after reviewing proposed fields.

    Args:
        fields: JSON array of field objects, each with 'name', 'description', and 'expected_type'.
               Example: [{"name": "year_founded", "description": "Year the company was founded", "expected_type": "number"}]
               Or a simple comma-separated string of field names: "year_founded,revenue,employee_count"

    Returns:
        Confirmation with the registered fields.
    """
    if not _state["rows"]:
        return json.dumps({"error": "No CSV loaded. Call load_csv first."})

    # Parse fields — accept JSON array or comma-separated string
    try:
        parsed = json.loads(fields)
        if isinstance(parsed, list):
            field_list = []
            for f in parsed:
                if isinstance(f, str):
                    field_list.append({"name": f, "description": "", "expected_type": "text"})
                elif isinstance(f, dict):
                    field_list.append({
                        "name": f.get("name", ""),
                        "description": f.get("description", ""),
                        "expected_type": f.get("expected_type", "text"),
                    })
            _state["fields"] = field_list
        else:
            return json.dumps({"error": "Fields must be a JSON array"})
    except json.JSONDecodeError:
        # Treat as comma-separated
        names = [n.strip() for n in fields.split(",") if n.strip()]
        _state["fields"] = [{"name": n, "description": "", "expected_type": "text"} for n in names]

    _state["results"] = {}  # reset results when fields change

    return json.dumps({
        "status": "fields_set",
        "fields": _state["fields"],
        "total_cells": len(_state["rows"]) * len(_state["fields"]),
    }, indent=2)


# ---------------------------------------------------------------------------
# Tool: extract_row
# ---------------------------------------------------------------------------

@mcp.tool()
async def extract_row(row_index: int) -> str:
    """Extract field values for a single row using web research.

    The agent will search the web, scrape relevant pages, and extract
    structured data for the configured fields.

    Args:
        row_index: Zero-based row index to extract

    Returns:
        JSON with extracted field values, confidence scores, sources, and evidence.
    """
    if not _state["rows"]:
        return json.dumps({"error": "No CSV loaded. Call load_csv first."})
    if not _state["fields"]:
        return json.dumps({"error": "No fields set. Call set_fields first."})
    if row_index < 0 or row_index >= len(_state["rows"]):
        return json.dumps({"error": f"Row index {row_index} out of range (0-{len(_state['rows'])-1})"})

    from deep_research.extraction_agent import FieldExtractionAgent
    from deep_research.extraction_models import FieldSpec

    row = _state["rows"][row_index]
    entity = row.get(_state["subject_column"], f"Row {row_index}")

    specs = [
        FieldSpec(name=f["name"], description=f.get("description", ""), expected_type=f.get("expected_type", "text"))
        for f in _state["fields"]
    ]

    # Merge row data with any previously extracted values for richer context
    row_context = dict(row)
    prev_result = _state["results"].get(row_index)
    if prev_result:
        for fname, fval in prev_result.get("fields", {}).items():
            if fval and fname not in row_context:
                row_context[fname] = fval

    agent = FieldExtractionAgent()
    result = await agent.extract(entity, specs, row_context=row_context)

    _state["results"][row_index] = result.model_dump()

    return json.dumps({
        "entity": entity,
        "row_index": row_index,
        "fields": result.fields,
        "confidences": result.confidences,
        "evidence": result.evidence,
        "sources": result.sources,
        "iterations_used": result.iterations_used,
    }, indent=2)


# ---------------------------------------------------------------------------
# Tool: extract_batch
# ---------------------------------------------------------------------------

@mcp.tool()
async def extract_batch(
    start_row: int = 0,
    end_row: int | None = None,
    concurrency: int = 2,
) -> str:
    """Extract fields for multiple rows in parallel.

    Args:
        start_row: First row index (inclusive, default 0)
        end_row: Last row index (exclusive, default all rows)
        concurrency: Number of rows to process in parallel (default 2)

    Returns:
        JSON summary with per-row results.
    """
    if not _state["rows"]:
        return json.dumps({"error": "No CSV loaded. Call load_csv first."})
    if not _state["fields"]:
        return json.dumps({"error": "No fields set. Call set_fields first."})

    from deep_research.extraction_agent import FieldExtractionAgent
    from deep_research.extraction_models import FieldSpec

    if end_row is None:
        end_row = len(_state["rows"])
    end_row = min(end_row, len(_state["rows"]))

    specs = [
        FieldSpec(name=f["name"], description=f.get("description", ""), expected_type=f.get("expected_type", "text"))
        for f in _state["fields"]
    ]

    semaphore = asyncio.Semaphore(concurrency)
    summary = []

    async def _process(idx: int):
        async with semaphore:
            row = _state["rows"][idx]
            entity = row.get(_state["subject_column"], f"Row {idx}")
            agent = FieldExtractionAgent()
            try:
                result = await agent.extract(entity, specs, row_context=row)
                _state["results"][idx] = result.model_dump()
                return {"row": idx, "entity": entity, "status": "done", "fields": result.fields, "confidences": result.confidences}
            except Exception as e:
                return {"row": idx, "entity": entity, "status": "error", "error": str(e)}

    tasks = [_process(i) for i in range(start_row, end_row) if i not in _state["results"]]
    results = await asyncio.gather(*tasks)
    summary = sorted(results, key=lambda r: r["row"])

    return json.dumps({
        "processed": len(summary),
        "total_rows": len(_state["rows"]),
        "completed_rows": len(_state["results"]),
        "results": summary,
    }, indent=2)


# ---------------------------------------------------------------------------
# Tool: deep_research
# ---------------------------------------------------------------------------

@mcp.tool()
async def deep_research(topic: str) -> str:
    """Run a deep research session on a topic or entity.

    Performs iterative web search, content analysis, and synthesis
    to produce a comprehensive markdown report.

    Args:
        topic: The research topic or question

    Returns:
        JSON with the full report, summary, sources, and quality score.
    """
    from deep_research.agent import DeepResearchAgent

    agent = DeepResearchAgent()
    result = await agent.research(topic)

    # Save report to file
    out_dir = Path(settings.output_dir) / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(c if c.isalnum() or c in " -_" else "" for c in topic)[:60].strip()
    report_path = out_dir / f"{safe_name}.md"
    report_path.write_text(result.report, encoding="utf-8")

    return json.dumps({
        "topic": topic,
        "report": result.report,
        "summary": result.summary,
        "sources": result.sources,
        "quality_score": result.quality_score,
        "report_path": str(report_path),
    }, indent=2)


# ---------------------------------------------------------------------------
# Tool: get_results
# ---------------------------------------------------------------------------

@mcp.tool()
async def get_results(format: str = "json") -> str:
    """Get all extraction results so far.

    Args:
        format: Output format — 'json' for raw data, 'csv' to write enriched CSV

    Returns:
        JSON with all results, or path to the enriched CSV file.
    """
    if not _state["results"]:
        return json.dumps({"error": "No results yet. Run extract_row or extract_batch first."})

    if format == "csv":
        # Write enriched CSV
        out_path = Path(_state["csv_path"]).with_name(
            Path(_state["csv_path"]).stem + "_enriched.csv"
        )

        field_names = [f["name"] for f in _state["fields"]]
        out_columns = _state["columns"] + field_names + [f"{fn}_confidence" for fn in field_names]

        with open(out_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=out_columns)
            writer.writeheader()
            for i, row in enumerate(_state["rows"]):
                out_row = dict(row)
                result = _state["results"].get(i, {})
                fields_data = result.get("fields", {})
                conf_data = result.get("confidences", {})
                for fn in field_names:
                    out_row[fn] = fields_data.get(fn, "")
                    out_row[f"{fn}_confidence"] = conf_data.get(fn, "")
                writer.writerow(out_row)

        return json.dumps({
            "status": "csv_written",
            "path": str(out_path),
            "rows_with_data": len(_state["results"]),
            "total_rows": len(_state["rows"]),
        }, indent=2)

    # JSON format
    return json.dumps({
        "csv_path": _state["csv_path"],
        "subject_column": _state["subject_column"],
        "fields": _state["fields"],
        "rows_total": len(_state["rows"]),
        "rows_completed": len(_state["results"]),
        "results": {str(k): v for k, v in _state["results"].items()},
    }, indent=2)


# ---------------------------------------------------------------------------
# Tool: get_status
# ---------------------------------------------------------------------------

@mcp.tool()
async def get_status() -> str:
    """Get current session status — loaded CSV, configured fields, extraction progress."""
    return json.dumps({
        "csv_loaded": _state["csv_path"] is not None,
        "csv_path": _state["csv_path"],
        "row_count": len(_state["rows"]),
        "subject_column": _state["subject_column"],
        "columns": _state["columns"],
        "fields": _state["fields"],
        "rows_completed": len(_state["results"]),
        "rows_total": len(_state["rows"]),
        "progress_pct": round(len(_state["results"]) / max(len(_state["rows"]), 1) * 100, 1),
    }, indent=2)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()
