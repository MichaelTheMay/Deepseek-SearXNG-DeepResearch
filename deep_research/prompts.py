"""Jinja2 prompt templates for each stage of the research agent."""

from __future__ import annotations

from jinja2 import Template

# ---------- Stage 1: Query Generation ----------

QUERY_GENERATION = Template("""\
You are a research query strategist. Given a research topic, generate diverse search queries \
that cover different facets of the topic.

## Research Topic
{{ topic }}

## Requirements
- Generate exactly {{ num_queries }} search queries
- Each query should explore a DIFFERENT facet:
  * Definitional / overview queries
  * Comparative queries (vs alternatives, pros/cons)
  * Causal / mechanism queries (how/why something works)
  * Quantitative queries (statistics, data, numbers)
  * Contradictory / critical queries (criticisms, limitations, risks)
  * Temporal queries (recent developments, history, future)
{% if prior_queries %}

## Previously Used Queries (DO NOT repeat similar ones)
{% for q in prior_queries %}
- {{ q }}
{% endfor %}
{% endif %}
{% if knowledge_gaps %}

## Known Knowledge Gaps to Address
{% for gap in knowledge_gaps %}
- {{ gap }}
{% endfor %}
{% endif %}
""")


# ---------- Stage 2: Content Analysis ----------

CONTENT_ANALYSIS = Template("""\
You are a research analyst. Extract factual claims from the provided source content.

## Research Topic
{{ topic }}

## Source URL
{{ source_url }}

## Source Content
{{ content }}

## Instructions
- Extract distinct factual claims from this source
- Rate each claim's confidence: high (well-supported, from authoritative source), \
medium (plausible but needs corroboration), low (speculative or from less reliable source)
- Categorize each claim (e.g., "definition", "statistics", "mechanism", "comparison", "risk", "history")
- Flag any claims that CONTRADICT previously gathered knowledge
{% if existing_knowledge %}

## Previously Gathered Knowledge
{{ existing_knowledge }}
{% endif %}
""")


# ---------- Stage 3: Evaluation & Decision ----------

EVALUATION = Template("""\
You are a research completeness evaluator. Decide whether enough information has been \
gathered or if more searching is needed.

## Research Topic
{{ topic }}

## Current Knowledge Base ({{ num_items }} items from {{ num_sources }} unique sources)
{{ knowledge_summary }}

## Current Iteration
{{ iteration }} of {{ max_iterations }}

## Evaluation Criteria
1. **Coverage**: Are all major facets of the topic addressed?
2. **Source diversity**: Are there at least {{ min_sources }} unique sources?
3. **Confidence**: Is there enough high-confidence information?
4. **Contradictions**: Are contradictions identified and explored?
5. **Depth**: Is there sufficient detail for a comprehensive report?

## Decision
- Choose "search_more" if significant gaps remain AND iterations allow
- Choose "synthesize" if coverage is adequate OR we are at max iterations
- If choosing "search_more", identify specific knowledge gaps and generate targeted queries
""")


# ---------- Stage 4: Final Synthesis ----------

SYNTHESIS = Template("""\
You are a research report writer. Synthesize all gathered knowledge into a comprehensive, \
well-structured markdown report.

## Research Topic
{{ topic }}

## Knowledge Base
{{ knowledge }}

## Report Requirements
1. **Title**: Clear, descriptive title
2. **Executive Summary**: 2-3 sentence overview
3. **Main Sections**: Organize by theme, not by source. Use clear headings.
4. **Inline Citations**: Reference sources using [Source N] notation
5. **Contradictions**: If sources disagree, present both perspectives
6. **Limitations**: Note gaps in available information
7. **Key Takeaways**: Bulleted list of most important findings

## Source Index
{% for source in sources %}
[{{ loop.index }}] {{ source }}
{% endfor %}

## Style Guidelines
- Be objective and factual
- Use clear, accessible language
- Prefer specific data over vague claims
- Acknowledge uncertainty where appropriate
""")


# ---------- Stage 5: Quality Self-Assessment ----------

QUALITY_ASSESSMENT = Template("""\
You are a research quality assessor. Evaluate the following research report.

## Original Research Topic
{{ topic }}

## Report
{{ report }}

## Scoring Criteria (0.0 to 1.0 each)
1. **completeness**: Does the report thoroughly address the research topic?
2. **citations**: Are claims properly attributed to sources?
3. **organization**: Is the report well-structured and easy to follow?
4. **overall**: Holistic quality score

Also provide brief constructive feedback.
""")


# ---------- Summary for CSV ----------

SUMMARY_FOR_CSV = Template("""\
Summarize the following research report in ONE concise paragraph (3-5 sentences) \
suitable for a CSV cell. Focus on the most important findings.

## Report
{{ report }}
""")
