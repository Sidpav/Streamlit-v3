from __future__ import annotations

import json
import os
from datetime import datetime

import pandas as pd
import streamlit as st

from document_processing import chunk_documents, read_uploaded_file
from llm import QwenClient, normalize_discrepancy_payload, normalize_novelty_payload, parse_json_response
from heuristic_analysis import heuristic_discrepancies, heuristic_novel_insights
from fact_analysis import extract_structured_facts, structured_discrepancies, structured_novel_insights
from prompts import (
    DISCREPANCY_SYSTEM_PROMPT,
    NOVELTY_SYSTEM_PROMPT,
    build_discrepancy_prompt,
    build_novelty_prompt,
)
from retrieval import ChunkRetriever


st.set_page_config(page_title="Cortexa Chunk Intelligence Demo", layout="wide")

# Allow Streamlit Cloud secrets to behave like env vars for the demo.
for key in ["LLM_BACKEND", "OPENROUTER_API_KEY", "OPENROUTER_MODEL", "GROQ_API_KEY", "GROQ_MODEL", "OLLAMA_MODEL", "QWEN_MODEL_ID"]:
    try:
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = str(st.secrets[key])
    except Exception:
        pass

st.title("Cortexa Chunk Intelligence Demo")
st.caption("Upload documents, ask a query, retrieve chunks, and run inconsistency + novelty analysis in one window. Version: v4 structured fact extraction demo.")

with st.sidebar:
    st.header("Demo Settings")
    top_k = st.slider("Chunks to retrieve", min_value=5, max_value=60, value=30, step=5)
    experiment_counts = st.multiselect(
        "Experiment with chunk counts",
        options=[10, 15, 20, 30, 40, 50, 60],
        default=[10, 20, 30, 40],
        help="Run the same query with different retrieval counts to test when retrieved chunks become sufficient.",
    )
    chunk_words = st.slider("Chunk size", min_value=120, max_value=700, value=320, step=20)
    overlap_words = st.slider("Chunk overlap", min_value=0, max_value=200, value=60, step=10)
    st.divider()
    st.markdown("**Analysis Modules**")
    run_discrepancy_module = st.checkbox("Find gaps / inconsistencies", value=True)
    run_novelty_module = st.checkbox("Find novel insights", value=True)
    use_heuristic_fallback = st.checkbox(
        "Use demo fallback / rule-based backup if model returns empty output",
        value=True,
        help="Useful for demos and small models. If the LLM returns no inconsistencies/insights, the app surfaces evidence-grounded candidate findings from the retrieved chunks."
    )
    use_structured_analysis = st.checkbox(
        "Use structured financial fact extraction",
        value=True,
        help="Version 3-style upgrade: extracts metric, value, period, scope/entity, unit and compares only more comparable facts. Strongly recommended for financial documents."
    )
    st.divider()
    st.markdown("**Model Backend**")
    st.write(f"Current backend: `{os.getenv('LLM_BACKEND', 'mock')}`")
    st.caption("Use mock for UI testing. Use OpenRouter/Groq/Ollama/Transformers for real reasoning.")


st.warning(
    "For demo testing: keep fallback ON, use Top K 30 or 40, and upload the large Alpha Retail test pack. "
    "If this version is deployed correctly, the header should say 'Version: v4 structured fact extraction demo'."
)

uploaded_files = st.file_uploader(
    "Upload one or more documents",
    type=["pdf", "docx", "txt", "csv", "xlsx"],
    accept_multiple_files=True,
)

if "history" not in st.session_state:
    st.session_state.history = []

if uploaded_files:
    with st.spinner("Reading and chunking documents..."):
        raw_docs = []
        for file in uploaded_files:
            raw_docs.extend(read_uploaded_file(file))
        chunks = chunk_documents(raw_docs, chunk_words=chunk_words, overlap_words=overlap_words)
        st.session_state.chunks = chunks
        st.session_state.retriever = ChunkRetriever(chunks) if chunks else None

    st.success(f"Loaded {len(uploaded_files)} file(s), created {len(chunks)} chunks.")

    with st.expander("Preview chunks"):
        preview = pd.DataFrame([
            {"chunk_id": c.chunk_id, "source": c.source, "page": c.page, "text_preview": c.text[:240] + "..."}
            for c in chunks[:30]
        ])
        st.dataframe(preview, use_container_width=True)
else:
    st.info("Upload documents to begin.")

st.divider()
query = st.text_area(
    "User query",
    placeholder="Example: Are there any inconsistencies or novel insights in revenue, margins, cash generation, valuation, or risks?",
)
run = st.button("Run analysis", type="primary", disabled=not uploaded_files or not query.strip())


def run_one_query(user_query: str, k: int) -> dict:
    retrieved = st.session_state.retriever.retrieve(user_query, top_k=k)
    qwen = QwenClient()

    output = {
        "user_query": user_query,
        "top_k": k,
        "retrieved_chunk_ids": [c["chunk_id"] for c in retrieved],
        "retrieved_chunks": retrieved,
        "structured_facts": [],
        "time": datetime.now().isoformat(timespec="seconds"),
        "discrepancy": None,
        "novelty": None,
    }

    if use_structured_analysis:
        output["structured_facts"] = extract_structured_facts(retrieved)

    if run_discrepancy_module:
        discrepancy_prompt = build_discrepancy_prompt(user_query, retrieved)
        raw_discrepancy = qwen.generate(DISCREPANCY_SYSTEM_PROMPT, discrepancy_prompt)
        parsed_discrepancy = parse_json_response(raw_discrepancy, fallback_kind="discrepancy")
        parsed_discrepancy["user_question"] = user_query
        parsed_discrepancy["retrieved_chunk_ids"] = output["retrieved_chunk_ids"]
        parsed_discrepancy["raw_model_output"] = raw_discrepancy
        output["discrepancy"] = normalize_discrepancy_payload(parsed_discrepancy, limit=3)
        if use_heuristic_fallback and not output["discrepancy"].get("discrepancies"):
            fallback_items = []
            if use_structured_analysis:
                fallback_items = structured_discrepancies(output.get("structured_facts", []), limit=5)
            if not fallback_items:
                fallback_items = heuristic_discrepancies(user_query, retrieved, limit=3)
            if fallback_items:
                output["discrepancy"]["discrepancies"] = fallback_items
                output["discrepancy"]["discrepancies_found"] = True
                output["discrepancy"]["message"] = "Discrepancies found"
                output["discrepancy"].setdefault("answer", {})["limitations"] = "LLM returned no discrepancies; structured extraction/fallback surfaced candidate issues from retrieved chunks."

    if run_novelty_module:
        novelty_prompt = build_novelty_prompt(user_query, retrieved)
        raw_novelty = qwen.generate(NOVELTY_SYSTEM_PROMPT, novelty_prompt)
        parsed_novelty = parse_json_response(raw_novelty, fallback_kind="novelty")
        parsed_novelty["user_question"] = user_query
        parsed_novelty["retrieved_chunk_ids"] = output["retrieved_chunk_ids"]
        parsed_novelty["raw_model_output"] = raw_novelty
        output["novelty"] = normalize_novelty_payload(parsed_novelty, limit=3)
        if use_heuristic_fallback and not output["novelty"].get("novel_insights"):
            fallback_items = []
            if use_structured_analysis:
                fallback_items = structured_novel_insights(output.get("structured_facts", []), retrieved, limit=5)
            if not fallback_items:
                fallback_items = heuristic_novel_insights(user_query, retrieved, limit=3)
            if fallback_items:
                output["novelty"]["novel_insights"] = fallback_items
                output["novelty"]["novel_insights_found"] = True
                output["novelty"]["message"] = "Novel insights found"
                output["novelty"].setdefault("answer", {})["limitations"] = "LLM returned no novel insights; structured extraction/fallback surfaced candidate insights from retrieved chunks."

    return output


if run:
    counts = experiment_counts or [top_k]
    if top_k not in counts:
        counts = [top_k] + counts
    counts = sorted(set(counts))

    results = []
    for k in counts:
        with st.spinner(f"Running inconsistency + novelty analysis with top {k} chunks..."):
            try:
                results.append(run_one_query(query.strip(), k))
            except Exception as exc:
                st.error(f"Run failed for top {k}: {exc}")
                results.append({
                    "user_query": query.strip(),
                    "top_k": k,
                    "retrieved_chunk_ids": [],
                    "retrieved_chunks": [],
                    "error": str(exc),
                    "discrepancy": None,
                    "novelty": None,
                })

    st.session_state.history.append({"query": query.strip(), "results": results, "time": datetime.now().isoformat(timespec="seconds")})

if st.session_state.history:
    latest = st.session_state.history[-1]
    st.subheader("Latest Result")

    summary_rows = []
    for result in latest["results"]:
        d = result.get("discrepancy") or {}
        n = result.get("novelty") or {}
        summary_rows.append({
            "Top K Chunks": result.get("top_k"),
            "Retrieved Chunk IDs": ", ".join(result.get("retrieved_chunk_ids", [])),
            "Discrepancies": len(d.get("discrepancies", [])) if d else "Not run",
            "Novel Insights": len(n.get("novel_insights", [])) if n else "Not run",
            "Structured Facts": len(result.get("structured_facts", [])),
            "Status": "Error" if result.get("error") else "Completed",
        })
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

    for result in latest["results"]:
        st.markdown(f"## Top {result.get('top_k')} chunk result")
        st.markdown(f"**User query:** {result.get('user_query')}")
        st.markdown(f"**Chunk IDs:** {', '.join(result.get('retrieved_chunk_ids', [])) if result.get('retrieved_chunk_ids') else '—'}")

        if result.get("error"):
            st.error(result["error"])
            continue

        tab1, tab2, tab3, tab4, tab5 = st.tabs(["Gaps / Inconsistencies", "Novel Insights", "Structured Facts", "Retrieved Chunks", "Raw JSON"])

        with tab1:
            discrepancy = result.get("discrepancy")
            if not discrepancy:
                st.info("Discrepancy module was not run.")
            else:
                answer = discrepancy.get("answer", {})
                if answer.get("text"):
                    st.markdown("**Answer based on retrieved chunks**")
                    st.write(answer.get("text"))
                discrepancies = discrepancy.get("discrepancies", [])
                if not discrepancies:
                    st.success(f"{result.get('user_query')} — No discrepancies found")
                else:
                    for item in discrepancies:
                        severity = item.get("severity", "LOW").upper()
                        header = f"{item.get('id', 'INC')} — {severity}: {item.get('title', '')}"
                        if severity == "HIGH":
                            st.error(header)
                        elif severity == "MEDIUM":
                            st.warning(header)
                        else:
                            st.info(header)
                        st.write(item.get("description", ""))
                        if item.get("why_it_matters"):
                            st.markdown(f"**Why it matters:** {item.get('why_it_matters')}")
                        if item.get("evidence"):
                            st.markdown("**Evidence**")
                            st.dataframe(pd.DataFrame(item.get("evidence")), use_container_width=True)
                        if item.get("suggested_resolution"):
                            st.markdown(f"**Suggested resolution:** {item.get('suggested_resolution')}")

        with tab2:
            novelty = result.get("novelty")
            if not novelty:
                st.info("Novelty module was not run.")
            else:
                answer = novelty.get("answer", {})
                if answer.get("text"):
                    st.markdown("**Answer based on retrieved chunks**")
                    st.write(answer.get("text"))
                insights = novelty.get("novel_insights", [])
                if not insights:
                    st.success(f"{result.get('user_query')} — No novel insights found")
                else:
                    for item in insights:
                        strength = item.get("strength", "LOW").upper()
                        header = f"{item.get('id', 'NOV')} — {strength}: {item.get('title', '')}"
                        if strength == "HIGH":
                            st.success(header)
                        elif strength == "MEDIUM":
                            st.warning(header)
                        else:
                            st.info(header)
                        st.write(item.get("insight", ""))
                        if item.get("why_it_matters"):
                            st.markdown(f"**Why it matters:** {item.get('why_it_matters')}")
                        if item.get("evidence"):
                            st.markdown("**Evidence**")
                            st.dataframe(pd.DataFrame(item.get("evidence")), use_container_width=True)
                        if item.get("suggested_follow_up"):
                            st.markdown(f"**Suggested follow-up:** {item.get('suggested_follow_up')}")

        with tab3:
            facts = result.get("structured_facts", [])
            if not facts:
                st.info("No structured facts extracted. Try increasing Top K or using a query with financial metrics such as revenue, EBITDA, PAT, debt, capex, margin, volume, or guidance.")
            else:
                fact_df = pd.DataFrame(facts)
                display_cols = ["metric", "value", "period", "scope_entity", "unit", "chunk_id", "source", "sentence"]
                st.dataframe(fact_df[[c for c in display_cols if c in fact_df.columns]], use_container_width=True)
                st.caption("This table is the key Version 3 upgrade: the app extracts metric, value, period, scope/entity, unit, source and chunk ID before comparing facts.")

        with tab4:
            chunk_df = pd.DataFrame([
                {
                    "chunk_id": c["chunk_id"],
                    "score": round(c.get("score", 0), 4),
                    "source": c.get("source"),
                    "page": c.get("page"),
                    "text": c.get("text", "")[:900] + "...",
                }
                for c in result.get("retrieved_chunks", [])
            ])
            st.dataframe(chunk_df, use_container_width=True)

        with tab5:
            compact = {k: v for k, v in result.items() if k not in {"retrieved_chunks"}}
            st.code(json.dumps(compact, indent=2), language="json")

st.divider()
with st.expander("Conversation history"):
    for item in reversed(st.session_state.history):
        st.markdown(f"**{item['time']}** — {item['query']}")
# ============================================================
# DOWNLOAD EXPORTS — EXCEL / JSON / MARKDOWN
# Paste this near the bottom of app.py after results are created
# ============================================================

from io import BytesIO
from datetime import datetime
import json
import pandas as pd
import streamlit as st


def _safe_json_string(value):
    """
    Converts lists/dicts/objects into readable JSON strings for Excel cells.
    Keeps normal strings/numbers as-is.
    """
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        try:
            return json.dumps(value, ensure_ascii=False, indent=2)
        except Exception:
            return str(value)
    return value


def _to_dataframe(data):
    """
    Safely converts result objects into a clean DataFrame.
    Handles list[dict], dict, DataFrame, list[str], None.
    """
    if data is None:
        return pd.DataFrame()

    if isinstance(data, pd.DataFrame):
        df = data.copy()

    elif isinstance(data, list):
        if len(data) == 0:
            return pd.DataFrame()
        if all(isinstance(x, dict) for x in data):
            try:
                df = pd.json_normalize(data)
            except Exception:
                df = pd.DataFrame(data)
        else:
            df = pd.DataFrame({"value": data})

    elif isinstance(data, dict):
        try:
            df = pd.json_normalize(data)
        except Exception:
            df = pd.DataFrame([data])

    else:
        df = pd.DataFrame({"value": [str(data)]})

    for col in df.columns:
        df[col] = df[col].apply(_safe_json_string)

    return df


def _clean_sheet_name(name):
    """
    Excel sheet names must be <=31 chars and cannot contain certain characters.
    """
    invalid_chars = ["\\", "/", "*", "[", "]", ":", "?"]
    for ch in invalid_chars:
        name = name.replace(ch, " ")
    return name[:31]


def _autosize_excel_columns(writer, sheet_name, df):
    """
    Makes Excel columns easier to read.
    """
    try:
        worksheet = writer.sheets[sheet_name]
        for idx, col in enumerate(df.columns, 1):
            max_len = max(
                [len(str(col))]
                + [len(str(x)) for x in df[col].astype(str).head(200).values]
            )
            adjusted_width = min(max(max_len + 2, 12), 60)
            worksheet.column_dimensions[worksheet.cell(row=1, column=idx).column_letter].width = adjusted_width
    except Exception:
        pass


def _extract_from_result_dict(result_dict):
    """
    Pulls common fields from a result dictionary, regardless of slightly different key names.
    """
    if not isinstance(result_dict, dict):
        return [], [], [], []

    inconsistencies = (
        result_dict.get("discrepancies")
        or result_dict.get("inconsistencies")
        or result_dict.get("gaps_inconsistencies")
        or result_dict.get("issues")
        or []
    )

    novel_insights = (
        result_dict.get("novel_insights")
        or result_dict.get("novelty")
        or result_dict.get("insights")
        or result_dict.get("novelty_insights")
        or []
    )

    structured_facts = (
        result_dict.get("structured_facts")
        or result_dict.get("facts")
        or result_dict.get("extracted_facts")
        or []
    )

    retrieved_chunks = (
        result_dict.get("retrieved_chunks")
        or result_dict.get("chunks")
        or result_dict.get("retrieved_context")
        or []
    )

    return inconsistencies, novel_insights, structured_facts, retrieved_chunks


def _get_first_available(name_candidates, default=None):
    """
    Tries to get a variable from globals() first, then Streamlit session_state.
    This makes the export code work even if your variable names differ slightly.
    """
    for name in name_candidates:
        if name in globals():
            value = globals().get(name)
            if value is not None:
                return value

        if name in st.session_state:
            value = st.session_state.get(name)
            if value is not None:
                return value

    return default


def collect_export_payload():
    """
    Collects all available app outputs into one export payload.

    It tries common variable names:
    - user query: user_query, query, prompt, question
    - main result: result, final_result, latest_result, analysis_result
    - inconsistencies: inconsistencies, discrepancies, gaps
    - novelty: novel_insights, novelty_insights
    - structured facts: structured_facts, facts, extracted_facts
    - chunks: retrieved_chunks, chunks
    """

    user_query_value = _get_first_available(
        ["user_query", "query", "prompt", "question", "user_prompt"],
        default=""
    )

    result_dict = _get_first_available(
        ["result", "final_result", "latest_result", "analysis_result", "combined_result"],
        default={}
    )

    inc_from_result, nov_from_result, facts_from_result, chunks_from_result = _extract_from_result_dict(result_dict)

    inconsistencies_value = _get_first_available(
        ["inconsistencies", "discrepancies", "gaps_inconsistencies", "issues"],
        default=inc_from_result
    )

    novel_insights_value = _get_first_available(
        ["novel_insights", "novelty_insights", "novelty", "insights"],
        default=nov_from_result
    )

    structured_facts_value = _get_first_available(
        ["structured_facts", "facts", "extracted_facts", "financial_facts"],
        default=facts_from_result
    )

    retrieved_chunks_value = _get_first_available(
        ["retrieved_chunks", "chunks", "retrieved_context", "top_chunks"],
        default=chunks_from_result
    )

    experiment_results_value = _get_first_available(
        ["experiment_results", "top_k_results", "latest_result_df", "results_df"],
        default=[]
    )

    payload = {
        "user_query": user_query_value,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "inconsistencies": inconsistencies_value or [],
        "novel_insights": novel_insights_value or [],
        "structured_facts": structured_facts_value or [],
        "retrieved_chunks": retrieved_chunks_value or [],
        "experiment_results": experiment_results_value or [],
        "raw_result": result_dict or {},
    }

    return payload


def create_excel_export(payload):
    """
    Creates one Excel workbook with all app outputs.
    Sheets:
    1. Summary
    2. Inconsistencies
    3. Novel Insights
    4. Structured Facts
    5. Retrieved Chunks
    6. Top K Results
    7. Raw Result
    """

    inconsistencies_df = _to_dataframe(payload.get("inconsistencies", []))
    novel_insights_df = _to_dataframe(payload.get("novel_insights", []))
    structured_facts_df = _to_dataframe(payload.get("structured_facts", []))
    retrieved_chunks_df = _to_dataframe(payload.get("retrieved_chunks", []))
    experiment_results_df = _to_dataframe(payload.get("experiment_results", []))
    raw_result_df = _to_dataframe(payload.get("raw_result", {}))

    summary_df = pd.DataFrame([
        {
            "User Query": payload.get("user_query", ""),
            "Generated At": payload.get("generated_at", ""),
            "Total Inconsistencies / Gaps": len(inconsistencies_df),
            "Total Novel Insights": len(novel_insights_df),
            "Total Structured Facts": len(structured_facts_df),
            "Total Retrieved Chunks": len(retrieved_chunks_df),
            "Total Top-K Experiment Rows": len(experiment_results_df),
        }
    ])

    output = BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        sheets = {
            "Summary": summary_df,
            "Inconsistencies": inconsistencies_df,
            "Novel Insights": novel_insights_df,
            "Structured Facts": structured_facts_df,
            "Retrieved Chunks": retrieved_chunks_df,
            "Top K Results": experiment_results_df,
            "Raw Result": raw_result_df,
        }

        for sheet_name, df in sheets.items():
            clean_name = _clean_sheet_name(sheet_name)

            if df.empty:
                df = pd.DataFrame([{"Message": "No data available"}])

            df.to_excel(writer, index=False, sheet_name=clean_name)
            _autosize_excel_columns(writer, clean_name, df)

    output.seek(0)
    return output


def create_json_export(payload):
    """
    Creates raw JSON export for debugging/dev review.
    """
    return json.dumps(payload, indent=2, ensure_ascii=False, default=str)


def _format_evidence(evidence):
    """
    Formats evidence cleanly for Markdown export.
    """
    if not evidence:
        return "No evidence available."

    if isinstance(evidence, str):
        return evidence

    if isinstance(evidence, dict):
        evidence = [evidence]

    if isinstance(evidence, list):
        lines = []
        for idx, item in enumerate(evidence, 1):
            if isinstance(item, dict):
                chunk_id = item.get("chunk_id", "")
                source = item.get("source", "")
                quote = (
                    item.get("quote_or_phrase")
                    or item.get("quote")
                    or item.get("evidence")
                    or item.get("sentence")
                    or ""
                )

                line = f"{idx}. "
                if chunk_id:
                    line += f"Chunk: {chunk_id}. "
                if source:
                    line += f"Source: {source}. "
                if quote:
                    line += f"Evidence: {quote}"

                lines.append(line.strip())
            else:
                lines.append(f"{idx}. {str(item)}")

        return "\n".join(lines)

    return str(evidence)


def create_markdown_report(payload):
    """
    Creates a readable Markdown report for managers/analysts.
    """

    user_query_value = payload.get("user_query", "")
    generated_at_value = payload.get("generated_at", "")

    inconsistencies = payload.get("inconsistencies", []) or []
    novel_insights = payload.get("novel_insights", []) or []
    structured_facts = payload.get("structured_facts", []) or []
    retrieved_chunks = payload.get("retrieved_chunks", []) or []

    md = []
    md.append("# Cortexa Chunk Intelligence Analysis Report")
    md.append("")
    md.append(f"**Generated At:** {generated_at_value}")
    md.append("")
    md.append(f"**User Query:** {user_query_value}")
    md.append("")
    md.append("## Summary")
    md.append("")
    md.append(f"- Total inconsistencies / gaps: {len(inconsistencies)}")
    md.append(f"- Total novel insights: {len(novel_insights)}")
    md.append(f"- Total structured facts: {len(structured_facts)}")
    md.append(f"- Total retrieved chunks: {len(retrieved_chunks)}")
    md.append("")

    md.append("## Inconsistencies / Gaps")
    md.append("")

    if inconsistencies:
        for idx, item in enumerate(inconsistencies, 1):
            if not isinstance(item, dict):
                md.append(f"### INC-{idx:03d}")
                md.append(str(item))
                md.append("")
                continue

            title = (
                item.get("title")
                or item.get("issue_title")
                or item.get("gap_title")
                or item.get("finding")
                or f"INC-{idx:03d}"
            )
            severity = item.get("severity", "")
            description = (
                item.get("description")
                or item.get("finding")
                or item.get("issue")
                or item.get("gap")
                or ""
            )
            why_it_matters = item.get("why_it_matters", "")
            suggested_resolution = (
                item.get("suggested_resolution")
                or item.get("suggested_action")
                or item.get("analyst_action")
                or ""
            )
            evidence = item.get("evidence", "")

            md.append(f"### {idx}. {title}")
            if severity:
                md.append(f"**Severity:** {severity}")
                md.append("")
            if description:
                md.append(f"**Finding:** {description}")
                md.append("")
            if why_it_matters:
                md.append(f"**Why it matters:** {why_it_matters}")
                md.append("")
            md.append("**Evidence:**")
            md.append("")
            md.append(_format_evidence(evidence))
            md.append("")
            if suggested_resolution:
                md.append(f"**Suggested resolution:** {suggested_resolution}")
                md.append("")
    else:
        md.append("No inconsistencies or gaps were detected.")
        md.append("")

    md.append("## Novel Insights")
    md.append("")

    if novel_insights:
        for idx, item in enumerate(novel_insights, 1):
            if not isinstance(item, dict):
                md.append(f"### NOV-{idx:03d}")
                md.append(str(item))
                md.append("")
                continue

            title = (
                item.get("title")
                or item.get("insight_title")
                or item.get("finding")
                or f"NOV-{idx:03d}"
            )
            insight = (
                item.get("insight")
                or item.get("description")
                or item.get("finding")
                or ""
            )
            why_it_matters = item.get("why_it_matters", "")
            implication = (
                item.get("investment_implication")
                or item.get("business_implication")
                or item.get("implication")
                or ""
            )
            confidence = item.get("confidence", "")
            evidence = item.get("evidence", "")

            md.append(f"### {idx}. {title}")
            if confidence:
                md.append(f"**Confidence:** {confidence}")
                md.append("")
            if insight:
                md.append(f"**Insight:** {insight}")
                md.append("")
            if why_it_matters:
                md.append(f"**Why it matters:** {why_it_matters}")
                md.append("")
            if implication:
                md.append(f"**Implication:** {implication}")
                md.append("")
            md.append("**Evidence:**")
            md.append("")
            md.append(_format_evidence(evidence))
            md.append("")
    else:
        md.append("No novel insights were detected.")
        md.append("")

    md.append("## Notes")
    md.append("")
    md.append(
        "This report is generated from retrieved document chunks. "
        "Findings should be reviewed against the original source documents before being used for final decisions."
    )

    return "\n".join(md)


def render_download_exports():
    """
    Renders export buttons in Streamlit.
    Call this after your app has generated the latest analysis.
    """

    payload = collect_export_payload()

    has_anything_to_export = any([
        payload.get("inconsistencies"),
        payload.get("novel_insights"),
        payload.get("structured_facts"),
        payload.get("retrieved_chunks"),
        payload.get("experiment_results"),
        payload.get("raw_result"),
    ])

    st.markdown("---")
    st.subheader("Download Analysis")

    if not has_anything_to_export:
        st.info("Run an analysis first. Once results are generated, downloadable files will appear here.")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    excel_file = create_excel_export(payload)
    json_file = create_json_export(payload)
    markdown_report = create_markdown_report(payload)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.download_button(
            label="Download Excel Workbook",
            data=excel_file,
            file_name=f"cortexa_chunk_analysis_{timestamp}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    with col2:
        st.download_button(
            label="Download JSON",
            data=json_file,
            file_name=f"cortexa_chunk_analysis_{timestamp}.json",
            mime="application/json",
            use_container_width=True,
        )

    with col3:
        st.download_button(
            label="Download Markdown Report",
            data=markdown_report,
            file_name=f"cortexa_chunk_analysis_{timestamp}.md",
            mime="text/markdown",
            use_container_width=True,
        )


# Actually show the download buttons
render_download_exports()
st.write("EXPORT SECTION LOADED")