"""Field proposal engine — analyzes a CSV and proposes extraction fields."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from jinja2 import Template
from pydantic import BaseModel, Field

from deep_research.extraction_models import FieldSpec
from deep_research.llm_client import LLMClient


class ProposedField(BaseModel):
    name: str = Field(description="Snake_case column name")
    description: str = Field(description="What exactly to extract")
    expected_type: str = Field(description="text, number, date, or list")
    reasoning: str = Field(description="Why this field would be valuable")
    difficulty: str = Field(description="easy, medium, or hard — how likely the data is findable online")


class FieldProposalResponse(BaseModel):
    analysis: str = Field(description="Brief analysis of the CSV data and what enrichment would be valuable")
    proposed_fields: list[ProposedField]


PROPOSE_FIELDS_PROMPT = Template("""\
You are a data enrichment strategist. Analyze this CSV dataset and propose \
fields that could be extracted via web research to make the data more valuable.

## CSV Summary
- **Rows:** {{ row_count }}
- **Columns:** {{ columns | join(', ') }}

## Sample Rows (first {{ sample_rows | length }})
{% for row in sample_rows %}
Row {{ loop.index }}:
{% for key, val in row.items() %}  - {{ key }}: {{ val }}
{% endfor %}
{% endfor %}

{% if context %}
## User Context
{{ context }}
{% endif %}

## Instructions
- Propose {{ num_fields }} fields that would enrich this dataset
- Focus on fields that are:
  1. **Findable** — data likely exists online (company websites, LinkedIn, Crunchbase, news)
  2. **Valuable** — adds meaningful insight beyond what's already in the CSV
  3. **Specific** — clear enough that an extraction agent knows exactly what to find
- For each field, provide a detailed description that serves as extraction instructions
- Use the existing columns as context clues about the entity type
- field name should be snake_case and descriptive
- Avoid proposing fields that already exist in the CSV
- Consider the entity type: if it's people, propose person-related fields; if companies, company fields
""")


async def propose_fields(
    csv_path: str,
    subject_column: str | None = None,
    num_fields: int = 10,
    context: str = "",
) -> FieldProposalResponse:
    """Analyze a CSV and propose extraction fields."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        rows = list(reader)

    if not rows:
        raise ValueError("CSV is empty")

    # Take sample rows (up to 5)
    sample_rows = rows[:5]

    prompt = PROPOSE_FIELDS_PROMPT.render(
        row_count=len(rows),
        columns=columns,
        sample_rows=sample_rows,
        num_fields=num_fields,
        context=context,
    )

    llm = LLMClient()
    result = await llm.structured_output(
        system=(
            "You are a data enrichment strategist. "
            "Propose fields that would add the most value to the dataset "
            "and are most likely to be findable via web research."
        ),
        user=prompt,
        model_class=FieldProposalResponse,
    )

    return result


def proposals_to_field_specs(proposals: list[ProposedField]) -> list[FieldSpec]:
    """Convert proposed fields to FieldSpec objects for extraction."""
    return [
        FieldSpec(
            name=p.name,
            description=p.description,
            expected_type=p.expected_type,
        )
        for p in proposals
    ]
