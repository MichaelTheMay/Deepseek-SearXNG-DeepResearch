"""
Deep Research Agent -- parallel extraction + context-aware deep research.
Firecrawl-style live table with cell-level re-run, confidence filtering,
source preview, and per-row dynamic research queries.
"""

from __future__ import annotations

import asyncio
import io
import json
import time

import pandas as pd
import streamlit as st

# -- async bridge --------------------------------------------------------

def _run(coro):
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                return pool.submit(asyncio.run, coro).result()
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


# -- backend wrappers ----------------------------------------------------

async def _health():
    from deep_research.llm_client import LLMClient
    from deep_research.searxng_client import SearXNGClient
    return await LLMClient().health_check(), await SearXNGClient().health_check()


async def _extract(entity, specs, debug, row_context=None):
    from deep_research.extraction_agent import FieldExtractionAgent
    from deep_research.observability import ResearchTracer
    tracer = ResearchTracer(entity_name=entity) if debug else None
    agent = FieldExtractionAgent(tracer=tracer)
    result = await agent.extract(entity, specs, row_context=row_context)
    trace = None
    if tracer:
        from dataclasses import asdict
        trace = {
            "entity_name": tracer.entity_name,
            "total_duration_ms": (time.time() - tracer.start_time) * 1000,
            "total_llm_calls": len(tracer.llm_calls),
            "total_agent_steps": len(tracer.agent_steps),
            "llm_calls": [asdict(c) for c in tracer.llm_calls],
            "agent_steps": [asdict(s) for s in tracer.agent_steps],
        }
    return result, trace


async def _deep_research(topic):
    from deep_research.agent import DeepResearchAgent
    return await DeepResearchAgent().research(topic)


# -- row context builder --------------------------------------------------

def _build_row_context(df, ri, cells, fields, subject_col):
    """Gather ALL known data for a row: CSV columns + extracted values."""
    ctx = {}
    for col in df.columns:
        val = str(df.at[ri, col]).strip()
        if val and val.lower() not in ("nan", "none", ""):
            ctx[col] = val
    for f in fields:
        cell = cells.get((ri, f["name"]))
        if cell and cell.get("value") and cell["status"] == "done" and not cell["value"].startswith("ERROR"):
            ctx[f["name"]] = cell["value"]
    return ctx


def _build_research_query(df, ri, cells, fields, subject_col, template):
    """Build context-rich deep research query for a specific row."""
    entity = str(df.at[ri, subject_col])
    ctx = _build_row_context(df, ri, cells, fields, subject_col)
    facts = "\n".join(f"- {k}: {v}" for k, v in ctx.items())
    field_descs = []
    for f in fields:
        desc = f.get("description", "") or f["name"]
        field_descs.append(f"- {f['name']}: {desc}")
    schema_desc = "\n".join(field_descs) if field_descs else "N/A"
    try:
        return template.format(
            entity=entity,
            known_facts=facts or "No prior data.",
            schema_description=schema_desc,
            field_list=", ".join(f["name"] for f in fields),
            columns=", ".join(df.columns.tolist()),
        )
    except (KeyError, IndexError):
        return f"Research {entity}.\n\nKnown:\n{facts}"


_DEFAULT_TEMPLATE = """\
Conduct deep research on {entity}.

Known information:
{known_facts}

Data schema being populated:
{schema_description}

Produce a comprehensive report covering background, key people, products, \
market position, financials, recent news, and future outlook. \
Prioritize areas where the known information is thin or missing. \
Cross-reference with multiple sources."""


# -- usage tracking -------------------------------------------------------

def _track(event, tokens_in=0, tokens_out=0, latency_ms=0, searches=0, urls=0):
    log = st.session_state.setdefault("usage_log", [])
    log.append({"event": event, "tokens_in": tokens_in, "tokens_out": tokens_out,
                "latency_ms": round(latency_ms, 1), "searches": searches, "urls": urls})


def _usage_totals():
    log = st.session_state.get("usage_log", [])
    t = {"tokens_in": 0, "tokens_out": 0, "latency_ms": 0, "searches": 0, "urls": 0, "calls": len(log)}
    for e in log:
        for k in ("tokens_in", "tokens_out", "latency_ms", "searches", "urls"):
            t[k] += e.get(k, 0)
    t["cost_in"] = t["tokens_in"] / 1e6 * 0.14
    t["cost_out"] = t["tokens_out"] / 1e6 * 0.28
    t["cost"] = t["cost_in"] + t["cost_out"]
    return t


def _record_trace(trace, event="extract"):
    tin = sum(c.get("tokens_prompt", 0) for c in trace.get("llm_calls", []))
    tout = sum(c.get("tokens_completion", 0) for c in trace.get("llm_calls", []))
    tlat = sum(c.get("latency_ms", 0) for c in trace.get("llm_calls", []))
    _track(event, tokens_in=tin, tokens_out=tout, latency_ms=tlat,
           searches=trace.get("total_agent_steps", 0))


# -- page setup -----------------------------------------------------------

st.set_page_config(page_title="Deep Research Agent", layout="wide")

st.markdown("""<style>
.block-container{padding:.7rem 1.5rem 1.5rem;max-width:1500px}
.pill{display:inline-flex;align-items:center;gap:4px;background:#1e293b;border:1px solid #334155;border-radius:14px;padding:2px 10px;font-size:.73rem;font-weight:500;color:#cbd5e1;margin:1px 3px 1px 0}
.pill .t{color:#475569;font-size:.66rem}
table.tbl{width:100%;border-collapse:collapse;font-size:.76rem;line-height:1.25}
table.tbl th{text-align:left;padding:4px 7px;background:#0f172a;border-bottom:2px solid #1e293b;color:#64748b;font-weight:600;font-size:.68rem;text-transform:uppercase;letter-spacing:.04em}
table.tbl td{padding:3px 7px;border-bottom:1px solid #1e293b;vertical-align:top;max-width:200px}
table.tbl tr:hover td{background:#1e293b33}
td.c-d{border-left:2px solid #22c55e}td.c-r{border-left:2px solid #facc15;background:#facc1506}
td.c-e{border-left:2px solid #ef4444}td.c-p{border-left:2px solid #1e293b;color:#334155}
td .v{font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;display:inline-block;max-width:170px;cursor:pointer}
td .cb{font-size:.6rem;font-weight:700;padding:0 3px;border-radius:3px;margin-left:3px;vertical-align:middle}
td .ch{background:#22c55e22;color:#22c55e}td .cm{background:#f59e0b22;color:#f59e0b}td .cl{background:#ef444422;color:#ef4444}
td .sr{display:block;font-size:.6rem;color:#475569;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:170px}
td .sr a{color:#475569;text-decoration:none}
.s-d{color:#22c55e}.s-r{color:#eab308}.s-e{color:#ef4444}
.mcard{background:#0f172a;border:1px solid #1e293b;border-radius:8px;padding:10px 14px;min-width:110px;flex:1}
.mcard .l{font-size:.66rem;color:#64748b;text-transform:uppercase;letter-spacing:.04em}
.mcard .val{font-size:1.2rem;font-weight:700;color:#e2e8f0}.mcard .s{font-size:.68rem;color:#475569}
.dim{color:#475569;font-size:.72rem}
</style>""", unsafe_allow_html=True)

# -- session state --------------------------------------------------------

for k, v in {
    "df": None, "fields": [], "cells": {}, "traces": {}, "reports": {},
    "running": False, "run_progress": {}, "uploaded_name": None,
    "subject_col": None, "debug": True, "usage_log": [],
    "research_template": _DEFAULT_TEMPLATE, "concurrency": 2,
    "conf_filter": "all", "selected_cell": None,
}.items():
    st.session_state.setdefault(k, v)


def _cell(r, f):
    return st.session_state.cells.get((r, f))


def _set_cell(r, f, value="", confidence="", source="", evidence="", status="done"):
    st.session_state.cells[(r, f)] = {
        "value": value, "confidence": confidence, "source": source,
        "evidence": evidence, "status": status,
    }


def _esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")

# -- table renderer -------------------------------------------------------

def _render_table(df, fields, subject_col, running_rows=None, conf_filter="all"):
    running_rows = running_rows or {}
    fnames = [f["name"] for f in fields]
    html = '<table class="tbl"><thead><tr><th style="width:22px">#</th>'
    for col in df.columns:
        html += f'<th>{_esc(col)}</th>'
    for fn in fnames:
        html += f'<th>{_esc(fn)}</th>'
    html += '</tr></thead><tbody>'

    for ri in range(len(df)):
        rs = running_rows.get(ri, "")
        # Confidence filter: skip rows where all filled cells meet threshold
        if conf_filter != "all" and fields:
            dominated = True
            for fn in fnames:
                c = _cell(ri, fn)
                if c and c["status"] == "done" and c["value"]:
                    if conf_filter == "low_only" and c["confidence"] != "low":
                        pass
                    elif conf_filter == "below_high" and c["confidence"] == "high":
                        pass
                    else:
                        dominated = False
                        break
                else:
                    dominated = False
                    break
            if dominated and conf_filter in ("low_only", "below_high"):
                continue

        html += '<tr>'
        dot = ""
        if rs == "running": dot = ' <span class="s-r">&#9679;</span>'
        elif rs == "done": dot = ' <span class="s-d">&#10003;</span>'
        elif rs == "error": dot = ' <span class="s-e">&#10007;</span>'
        html += f'<td style="color:#475569">{ri+1}{dot}</td>'
        for col in df.columns:
            html += f'<td style="font-weight:500">{_esc(str(df.at[ri, col]))}</td>'
        for fn in fnames:
            cell = _cell(ri, fn)
            if cell and cell["status"] == "done" and cell["value"]:
                v = _esc(cell["value"])
                c = cell["confidence"]
                cb = f'<span class="cb c{c[0]}">{c}</span>' if c else ""
                sr = ""
                if cell.get("source"):
                    parts = cell["source"].split("/")
                    dom = parts[2] if len(parts) > 2 else ""
                    sr = f'<span class="sr"><a href="{_esc(cell["source"])}" target="_blank">{_esc(dom)}</a></span>'
                html += f'<td class="c-d"><span class="v" title="{v}">{v}</span>{cb}{sr}</td>'
            elif cell and cell["status"] == "running":
                html += '<td class="c-r"><span style="color:#eab308;font-size:.7rem">extracting...</span></td>'
            elif cell and cell["status"] == "error":
                html += f'<td class="c-e"><span style="color:#ef4444;font-size:.7rem">{_esc(cell["value"][:40])}</span></td>'
            elif rs == "running":
                html += '<td class="c-r"><span style="color:#eab308;opacity:.4;font-size:.7rem">queued</span></td>'
            else:
                html += '<td class="c-p">-</td>'
        html += '</tr>'
    html += '</tbody></table>'
    return html

# -- header ---------------------------------------------------------------

# -- top bar --------------------------------------------------------------

t1, t2, t3, t4, t5 = st.columns([2, 1, 0.7, 0.6, 0.3])
with t1:
    uploaded = st.file_uploader("CSV", type=["csv"], label_visibility="collapsed")
    if uploaded and uploaded.name != st.session_state.uploaded_name:
        st.session_state.df = pd.read_csv(io.StringIO(uploaded.read().decode("utf-8-sig")))
        st.session_state.uploaded_name = uploaded.name
        for k in ("cells", "traces", "reports", "run_progress"):
            st.session_state[k] = {}
        st.rerun()
with t2:
    if st.session_state.df is None:
        if st.button("Demo data", use_container_width=True):
            st.session_state.df = pd.DataFrame({
                "name": ["Sam Altman", "Dario Amodei", "Arthur Mensch", "Aidan Gomez", "Yann LeCun"],
                "company": ["OpenAI", "Anthropic", "Mistral AI", "Cohere", "Meta AI"],
                "role": ["CEO", "CEO", "CEO", "CEO", "Chief AI Scientist"],
            })
            st.session_state.uploaded_name = "demo"
            st.rerun()
    else:
        cols = list(st.session_state.df.columns)
        idx = cols.index(st.session_state.subject_col) if st.session_state.subject_col in cols else 0
        st.session_state.subject_col = st.selectbox("Subject", cols, index=idx, label_visibility="collapsed")
with t3:
    c1, c2 = st.columns(2)
    with c1: st.session_state.debug = st.toggle("Trace", value=st.session_state.debug)
    with c2: st.session_state.concurrency = st.number_input("||", min_value=1, max_value=10,
                                                             value=st.session_state.concurrency, label_visibility="collapsed")
with t4:
    view = st.radio("View", ["Table", "Dashboard"], horizontal=True, label_visibility="collapsed")
with t5:
    if st.button("Hlth"):
        l, s = _run(_health())
        st.session_state["_health"] = (l, s)
    if "_health" in st.session_state:
        l, s = st.session_state["_health"]
        st.caption(f"{'OK' if l else 'X'}/{'OK' if s else 'X'}")

if st.session_state.df is None:
    st.info("Upload a CSV or load demo data.")
    st.stop()

df = st.session_state.df
fields = st.session_state.fields
subject_col = st.session_state.subject_col

# =========================================================================
# DASHBOARD VIEW
# =========================================================================

if view == "Dashboard":
    u = _usage_totals()
    st.markdown(f"""<div style="display:flex;gap:8px;flex-wrap:wrap">
    <div class="mcard"><div class="l">Cost</div><div class="val">${u['cost']:.4f}</div><div class="s">in ${u['cost_in']:.4f} out ${u['cost_out']:.4f}</div></div>
    <div class="mcard"><div class="l">Tokens In</div><div class="val">{u['tokens_in']:,}</div><div class="s">@ $0.14/M</div></div>
    <div class="mcard"><div class="l">Tokens Out</div><div class="val">{u['tokens_out']:,}</div><div class="s">@ $0.28/M</div></div>
    <div class="mcard"><div class="l">LLM Calls</div><div class="val">{u['calls']}</div><div class="s">{u['latency_ms']/1000:.1f}s total</div></div>
    <div class="mcard"><div class="l">SearXNG</div><div class="val">{u['searches']}</div><div class="s">searches</div></div>
    </div>""", unsafe_allow_html=True)
    if st.session_state.traces:
        st.markdown("##### Per-Entity Breakdown")
        rows = []
        for ri in sorted(st.session_state.traces):
            tr = st.session_state.traces[ri]
            tin = sum(c.get("tokens_prompt", 0) for c in tr.get("llm_calls", []))
            tout = sum(c.get("tokens_completion", 0) for c in tr.get("llm_calls", []))
            rows.append({"Entity": tr["entity_name"], "Calls": tr["total_llm_calls"],
                         "Tok In": tin, "Tok Out": tout,
                         "Cost": f"${tin/1e6*0.14+tout/1e6*0.28:.4f}",
                         "Time": f"{tr['total_duration_ms']/1000:.1f}s"})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    log = st.session_state.get("usage_log", [])
    if log:
        with st.expander(f"Event Log ({len(log)})"):
            st.dataframe(pd.DataFrame(log), use_container_width=True, hide_index=True)
    if st.session_state.traces:
        st.markdown("##### LLM Drilldown")
        tkeys = sorted(st.session_state.traces)
        sel = st.selectbox("Entity", [f"Row {k+1}: {st.session_state.traces[k]['entity_name']}" for k in tkeys])
        if sel:
            tr = st.session_state.traces[tkeys[[f"Row {k+1}: {st.session_state.traces[k]['entity_name']}" for k in tkeys].index(sel)]]
            for j, c in enumerate(tr["llm_calls"]):
                with st.expander(f"Call {j+1} -- {c['latency_ms']:.0f}ms -- {c['tokens_prompt']}+{c['tokens_completion']} tok"):
                    c1, c2 = st.columns(2)
                    with c1: st.code(c["system_prompt"], language=None)
                    with c2: st.code(c["user_prompt"], language=None)
                    st.code(c["response"], language=None)
    st.stop()

# =========================================================================
# TABLE VIEW
# =========================================================================

# -- column bar -----------------------------------------------------------

if fields:
    st.markdown("".join(f'<span class="pill">{f["name"]} <span class="t">{f.get("expected_type","text")}</span></span>' for f in fields), unsafe_allow_html=True)

ac1, ac2, ac3, ac4, ac5 = st.columns([2.5, 1, 2.5, 0.6, 0.7])
with ac1:
    nn = st.text_input("c", placeholder="column name", label_visibility="collapsed", key="nc")
with ac2:
    nt = st.selectbox("t", ["text", "number", "date", "list"], label_visibility="collapsed", key="nt")
with ac3:
    nd = st.text_input("d", placeholder="schema description (what exactly to find)", label_visibility="collapsed", key="nd")
with ac4:
    if st.button("Add", use_container_width=True):
        name = nn.strip().replace(" ", "_").lower() if nn else ""
        if name and name not in [f["name"] for f in fields]:
            st.session_state.fields.append({"name": name, "description": nd.strip(), "expected_type": nt})
            st.rerun()
with ac5:
    if fields:
        rm = st.selectbox("x", ["remove..."] + [f["name"] for f in fields], label_visibility="collapsed", key="rm")
        if rm and rm != "remove...":
            st.session_state.fields = [f for f in fields if f["name"] != rm]
            st.session_state.cells = {k: v for k, v in st.session_state.cells.items() if k[1] != rm}
            st.rerun()

# -- run bar + confidence filter ------------------------------------------

fnames = [f["name"] for f in fields] if fields else []
total_cells = len(df) * len(fields) if fields else 0
filled = sum(1 for ri in range(len(df)) for fn in fnames
             if _cell(ri, fn) and _cell(ri, fn)["status"] == "done" and _cell(ri, fn)["value"]) if fields else 0
empty = total_cells - filled

st.markdown('<div style="height:1px;background:#1e293b;margin:4px 0"></div>', unsafe_allow_html=True)

r1, r2, r3, r4, r5, r6 = st.columns([1.8, 1, 1, 1.2, 1, 0.8])
with r1:
    st.caption(f"{len(df)} rows / {len(fields)} fields / {filled}/{total_cells} filled")
with r2:
    run_empty = st.button(f"Extract ({empty})", type="primary", use_container_width=True,
                          disabled=st.session_state.running or empty == 0)
with r3:
    run_all = st.button("Re-extract all", use_container_width=True,
                        disabled=st.session_state.running or total_cells == 0)
with r4:
    run_research = st.button("Deep Research All", use_container_width=True,
                             disabled=st.session_state.running or len(df) == 0)
with r5:
    # Confidence filter (improvement #3)
    st.session_state.conf_filter = st.selectbox(
        "cf", ["all", "low_only", "below_high"], label_visibility="collapsed",
        index=["all", "low_only", "below_high"].index(st.session_state.conf_filter),
        key="cf", format_func=lambda x: {"all": "All cells", "low_only": "Low conf only", "below_high": "< High conf"}[x])
with r6:
    if filled > 0:
        buf = io.StringIO()
        out = df.copy()
        for fn in fnames:
            out[fn] = [(_cell(i, fn) or {}).get("value", "") for i in range(len(df))]
            out[f"{fn}_confidence"] = [(_cell(i, fn) or {}).get("confidence", "") for i in range(len(df))]
        out.to_csv(buf, index=False)
        st.download_button("CSV", buf.getvalue(), file_name="enriched.csv", mime="text/csv", use_container_width=True)

# -- cell-level re-run (improvement #2) -----------------------------------

if fields and filled > 0:
    cr1, cr2, cr3 = st.columns([1.5, 1.5, 2])
    with cr1:
        rerun_row = st.selectbox("Row", [f"{i+1}. {df.at[i, subject_col]}" for i in range(len(df))],
                                  key="rr_row", label_visibility="collapsed")
    with cr2:
        rerun_field = st.selectbox("Field", fnames, key="rr_field", label_visibility="collapsed")
    with cr3:
        rerun_btn = st.button("Re-run this cell", use_container_width=True, disabled=st.session_state.running)
else:
    rerun_btn = False

# -- the live table -------------------------------------------------------

table_ph = st.empty()
if fields:
    table_ph.markdown(
        _render_table(df, fields, subject_col, st.session_state.run_progress, st.session_state.conf_filter),
        unsafe_allow_html=True)
else:
    st.dataframe(df, use_container_width=True)

# -- source preview panel (improvement #4) --------------------------------

if fields and filled > 0:
    with st.expander("Source & Evidence Preview", expanded=False):
        sp1, sp2 = st.columns([1, 1])
        with sp1:
            prev_row = st.selectbox("Row", [f"{i+1}. {df.at[i, subject_col]}" for i in range(len(df))],
                                     key="sp_row", label_visibility="collapsed")
        with sp2:
            prev_field = st.selectbox("Field", fnames, key="sp_field", label_visibility="collapsed")

        if prev_row and prev_field:
            pri = int(prev_row.split(".")[0]) - 1
            cell = _cell(pri, prev_field)
            if cell and cell["status"] == "done" and cell["value"]:
                st.markdown(f"**Value:** {cell['value']}")
                st.markdown(f"**Confidence:** {cell['confidence']}")
                if cell.get("evidence"):
                    st.info(f"**Evidence:** {cell['evidence']}")
                if cell.get("source"):
                    st.markdown(f"**Source:** [{cell['source']}]({cell['source']})")
            else:
                st.caption("No data extracted for this cell yet.")

# -- extraction execution ------------------------------------------------

def _do_extract(rows_to_run, field_map, table_ph, show_rpt=False):
    """Run extraction for given row->fields mapping."""
    from deep_research.extraction_models import FieldSpec
    specs_all = [
        FieldSpec(name=f["name"], description=f.get("description", ""), expected_type=f.get("expected_type", "text"))
        for f in fields
    ]
    for ri in rows_to_run:
        st.session_state.run_progress[ri] = "pending"
    table_ph.markdown(_render_table(df, fields, subject_col, st.session_state.run_progress, st.session_state.conf_filter), unsafe_allow_html=True)

    t0 = time.time()
    status = st.empty()
    for i, ri in enumerate(rows_to_run):
        entity = str(df.at[ri, subject_col])
        target_fnames = field_map[ri]
        row_ctx = _build_row_context(df, ri, st.session_state.cells, fields, subject_col)

        st.session_state.run_progress[ri] = "running"
        for fn in target_fnames:
            _set_cell(ri, fn, status="running")
        table_ph.markdown(_render_table(df, fields, subject_col, st.session_state.run_progress, st.session_state.conf_filter), unsafe_allow_html=True)
        status.caption(f"Extracting **{entity}** [{', '.join(target_fnames)}] ({i+1}/{len(rows_to_run)})")

        row_specs = [s for s in specs_all if s.name in target_fnames]
        try:
            result, trace = _run(_extract(entity, row_specs, st.session_state.debug, row_context=row_ctx))
            for fn in target_fnames:
                _set_cell(ri, fn,
                          value=result.fields.get(fn, ""),
                          confidence=result.confidences.get(fn, "low"),
                          source=result.field_sources.get(fn, ""),
                          evidence=result.evidence.get(fn, ""),
                          status="done")
            st.session_state.run_progress[ri] = "done"
            if trace:
                st.session_state.traces[ri] = trace
                _record_trace(trace, event=f"extract:{entity}")
        except Exception as e:
            for fn in target_fnames:
                _set_cell(ri, fn, value=str(e)[:80], confidence="low", status="error")
            st.session_state.run_progress[ri] = "error"
        table_ph.markdown(_render_table(df, fields, subject_col, st.session_state.run_progress, st.session_state.conf_filter), unsafe_allow_html=True)

    status.caption(f"Done -- {len(rows_to_run)} entities in {time.time()-t0:.1f}s")


if fields and (run_empty or run_all):
    st.session_state.running = True
    row_fields = {}
    for ri in range(len(df)):
        if run_all:
            row_fields[ri] = fnames[:]
        else:
            missing = [fn for fn in fnames
                       if not (_cell(ri, fn) and _cell(ri, fn)["status"] == "done"
                               and _cell(ri, fn)["value"] and not _cell(ri, fn)["value"].startswith("ERROR"))]
            if missing:
                row_fields[ri] = missing
    _do_extract(list(row_fields.keys()), row_fields, table_ph)
    st.session_state.running = False
    st.session_state.run_progress = {}
    time.sleep(0.3)
    st.rerun()

# -- cell-level re-run execution ------------------------------------------

if rerun_btn and rerun_row and rerun_field:
    st.session_state.running = True
    ri = int(rerun_row.split(".")[0]) - 1
    _do_extract([ri], {ri: [rerun_field]}, table_ph)
    st.session_state.running = False
    st.session_state.run_progress = {}
    time.sleep(0.3)
    st.rerun()

# -- deep research execution (dynamic per-row queries) --------------------

if run_research:
    st.session_state.running = True
    for ri in range(len(df)):
        st.session_state.run_progress[ri] = "pending"
    table_ph.markdown(_render_table(df, fields, subject_col, st.session_state.run_progress, st.session_state.conf_filter), unsafe_allow_html=True)

    t0 = time.time()
    status = st.empty()
    template = st.session_state.research_template
    for ri in range(len(df)):
        entity = str(df.at[ri, subject_col])
        st.session_state.run_progress[ri] = "running"
        table_ph.markdown(_render_table(df, fields, subject_col, st.session_state.run_progress, st.session_state.conf_filter), unsafe_allow_html=True)
        query = _build_research_query(df, ri, st.session_state.cells, fields, subject_col, template)
        status.caption(f"Researching **{entity}** ({ri+1}/{len(df)})")
        try:
            result = _run(_deep_research(query))
            st.session_state.reports[ri] = {
                "topic": query, "report": result.report, "summary": result.summary,
                "sources": result.sources, "quality_score": result.quality_score, "entity": entity,
            }
            st.session_state.run_progress[ri] = "done"
            _track(f"research:{entity}", tokens_in=len(query)//4, tokens_out=len(result.report)//4,
                   searches=1, urls=len(result.sources))
        except Exception as e:
            st.session_state.run_progress[ri] = "error"
            st.error(f"{entity}: {e}")
        table_ph.markdown(_render_table(df, fields, subject_col, st.session_state.run_progress, st.session_state.conf_filter), unsafe_allow_html=True)
    status.caption(f"Research done -- {len(df)} reports in {time.time()-t0:.1f}s")
    st.session_state.running = False
    st.session_state.run_progress = {}
    time.sleep(0.3)
    st.rerun()

# -- research reports -----------------------------------------------------

if st.session_state.reports:
    st.markdown('<div style="height:1px;background:#1e293b;margin:6px 0"></div>', unsafe_allow_html=True)
    st.markdown("##### Reports")
    for ri in sorted(st.session_state.reports):
        rpt = st.session_state.reports[ri]
        ent = rpt.get("entity", "?")
        with st.expander(f"{ent} -- {rpt.get('quality_score',0):.0%} quality"):
            with st.expander("Generated query (built from ALL row data)", expanded=False):
                st.code(rpt["topic"], language=None)
            st.markdown(rpt["report"])
            if rpt.get("sources"):
                st.caption("Sources: " + " | ".join(rpt["sources"][:8]))

# -- research template config --------------------------------------------

with st.expander("Research query template", expanded=False):
    st.caption("Placeholders: `{entity}`, `{known_facts}`, `{schema_description}`, `{field_list}`, `{columns}`")
    st.session_state.research_template = st.text_area(
        "t", value=st.session_state.research_template,
        height=180, label_visibility="collapsed", key="tmpl")
    if len(df) > 0:
        st.caption("Preview (Row 1):")
        st.code(_build_research_query(df, 0, st.session_state.cells, fields, subject_col,
                                       st.session_state.research_template), language=None)
