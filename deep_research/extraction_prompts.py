"""Jinja2 prompt templates for schema-guided field extraction."""

from __future__ import annotations

from jinja2 import Template

# ---------- Stage 1: Schema-Guided Query Generation ----------
# Uses field descriptions as search intent, known data as narrowing context.

FIELD_QUERY_GENERATION = Template("""\
You are a research query strategist. Generate targeted search queries to find \
specific data fields for a named entity.

## Entity
{{ entity_name }}
{% if row_context %}

## Known Context (use to NARROW searches, do NOT search for these)
{% for key, val in row_context.items() %}
- {{ key }}: {{ val }}
{% endfor %}
{% endif %}

## Fields to Find (with schema descriptions)
{% for field in unresolved_fields_full %}
- **{{ field.name }}** [{{ field.expected_type }}]{% if field.description %}: {{ field.description }}{% endif %}
{% endfor %}

## Query Strategy
- Generate {{ num_queries }} search queries
- Each query should target ONE or TWO specific missing fields
- Use the known context above to make queries MORE SPECIFIC:
  - If you know the industry/location/year, include it to narrow results
  - If you know the person's role, use it to disambiguate
- Use field descriptions as search intent (e.g., description "Annual recurring revenue" -> query "{{ entity_name }} ARR revenue 2024")
- Vary query formulations: direct ("X founder"), question ("who founded X"), contextual ("X founding team leadership")
{% if research_context %}

## Background Research (use this context to generate BETTER, more specific queries)
{{ research_context }}
{% endif %}
{% if prior_queries %}

## Previously Used Queries (DO NOT repeat or closely paraphrase)
{% for q in prior_queries %}
- {{ q }}
{% endfor %}
{% endif %}
{% if known_values %}

## Already Extracted Values (DO NOT search for these, but use as context)
{% for name, value in known_values.items() %}
- {{ name }}: {{ value }}
{% endfor %}
{% endif %}
""")


# ---------- Stage 2: Field Value Extraction from Content ----------

FIELD_CONTENT_ANALYSIS = Template("""\
You are a data extraction specialist. Extract specific field values from the \
provided source content for the given entity.

## Entity
{{ entity_name }}
{% if row_context %}

## Known Context About This Entity
{% for key, val in row_context.items() %}
- {{ key }}: {{ val }}
{% endfor %}
{% endif %}

## Fields to Extract (with schema descriptions)
{% for field in target_fields %}
- **{{ field.name }}** [{{ field.expected_type }}]{% if field.description %}: {{ field.description }}{% endif %}
{% endfor %}

## Source URL
{{ source_url }}

## Source Content
{{ content }}

## Instructions
- Extract ONLY the fields listed above from this content
- Match values to the SCHEMA DESCRIPTION, not just the field name
  (e.g., "year_founded" with description "Year the company was incorporated" means the legal incorporation year, not when the idea started)
- For each field found, provide:
  - The extracted value (matching the expected type: {{ target_fields[0].expected_type if target_fields else 'text' }})
  - A confidence rating: high (directly stated, authoritative), medium (implied or secondary source), low (speculative)
  - A brief evidence quote from the text supporting the value
- OMIT fields that are not mentioned in this content
- If a value conflicts with a previously known value, still report it
{% if known_values %}

## Previously Extracted Values (flag conflicts if found)
{% for name, value in known_values.items() %}
- {{ name }}: {{ value }}
{% endfor %}
{% endif %}
""")


# ---------- Stage 3: Field Completeness Evaluation ----------

FIELD_EVALUATION = Template("""\
You are a data completeness evaluator. Decide whether enough field values have been \
found or if more searching is needed.

## Entity
{{ entity_name }}

## Field Status
{% for name, status in field_statuses.items() %}
- {{ name }}: {% if status.best_value %}{{ status.best_value }} ({{ status.confidence.value }}){% else %}[not found]{% endif %}
{% endfor %}

## Statistics
- Fields found: {{ found_count }} / {{ total_count }}
- Current iteration: {{ iteration }} of {{ max_iterations }}
- Queries used: {{ queries_used }}
- URLs scraped: {{ urls_scraped }}

## Decision
- Choose "search_more" if important fields are still missing AND iterations remain
- Choose "finalize" if:
  - All fields are found with at least medium confidence, OR
  - We are at or near max iterations, OR
  - Remaining unfound fields are unlikely to be findable with more searching
- If choosing "search_more", list which unresolved fields to prioritize
""")


# ---------- Stage 4: Field Consolidation ----------

FIELD_CONSOLIDATION = Template("""\
You are a data consolidation specialist. For each field, review all candidate values \
and select the best-supported one.

## Entity
{{ entity_name }}

## Fields to Consolidate
{% for name, status in field_statuses.items() %}
### {{ name }}
{% if status.candidates %}
Candidates:
{% for c in status.candidates %}
  {{ loop.index }}. Value: "{{ c.value }}" ({{ c.confidence.value }}) \
-- Source: {{ c.source_url }}
     Evidence: {{ c.evidence }}
{% endfor %}
{% else %}
No candidates found.
{% endif %}
{% endfor %}

## Instructions
- For each field, pick the value with the strongest evidence and most reliable source
- If candidates conflict, prefer: authoritative sources > multiple agreeing sources > recency
- Set confidence: high (multiple agreeing sources or single authoritative), medium (single source, plausible), low (uncertain or conflicting)
- For fields with NO candidates: set value to empty string, confidence to low
- NEVER fabricate values -- if no evidence exists, leave the value empty
""")


# ---------- Phase 2: Extract Fields from Research Context ----------
# Used after the research preamble to extract all fields in a single LLM call
# from gathered knowledge, WITHOUT additional web searches.

FIELD_EXTRACTION_FROM_CONTEXT = Template("""\
You are a data extraction specialist. Extract specific field values from the \
gathered research knowledge below. Do NOT search the web — use ONLY the provided knowledge.

## Entity
{{ entity_name }}
{% if row_context %}

## Known Context About This Entity
{% for key, val in row_context.items() %}
- {{ key }}: {{ val }}
{% endfor %}
{% endif %}

## Fields to Extract (with schema descriptions)
{% for field in target_fields %}
- **{{ field.name }}** [{{ field.expected_type }}]{% if field.description %}: {{ field.description }}{% endif %}
{% endfor %}

## Gathered Research Knowledge
{{ knowledge_text }}

## Instructions
- Extract ONLY the fields listed above from the knowledge provided
- Match values to the SCHEMA DESCRIPTION, not just the field name
- For each field found, provide:
  - The extracted value (matching the expected type)
  - A confidence rating: high (directly stated, multiple sources agree), medium (stated once or implied), low (speculative or weak evidence)
  - A brief evidence quote from the knowledge supporting the value
- OMIT fields where no relevant information exists in the knowledge
- NEVER fabricate values — if the knowledge does not contain the answer, do not guess
""")
