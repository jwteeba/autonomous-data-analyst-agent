from __future__ import annotations

import uuid
from io import BytesIO

import streamlit as st
from api import (
    API_BASE_URL,
    DEFAULT_PG_HOST,
    DEFAULT_PG_PORT,
    DEFAULT_PG_DB,
    DEFAULT_PG_USER,
    api_get,
    api_get_raw,
    api_patch,
    api_post,
    fetch_image_bytes,
)

st.set_page_config(
    page_title="Data Analyst Agent",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.session_state.setdefault("anthropic_api_key", "")
st.session_state.setdefault("anthropic_model", "claude-sonnet-4-6")
st.session_state.setdefault("datasets", {})  # local_id -> {"name": str, "source": dict}


def _add_dataset(name: str, source: dict) -> bool:
    """Add a dataset only if the same dataset_id isn't already listed.
    Returns True if added, False if duplicate."""
    new_id = source.get("dataset_id")
    for d in st.session_state["datasets"].values():
        if d["source"].get("dataset_id") == new_id:
            return False
    st.session_state["datasets"][uuid.uuid4().hex[:8]] = {
        "name": name,
        "source": source,
    }
    return True


# Deliberate visual polish beyond the theme file: a console-like monospace
# treatment for anything code/data (SQL, trace, stats) so it reads as an
# analytical instrument rather than a generic chat wrapper.

st.markdown(
    """
<style>
    .stApp { font-feature-settings: "tnum"; }
    .agent-card {
        background: #FFFFFF;
        border: 1px solid #E4E6EB;
        border-radius: 10px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 0.9rem;
    }
    .agent-eyebrow {
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-size: 0.72rem;
        font-weight: 600;
        color: #6B7280;
        margin-bottom: 0.3rem;
    }
    .confidence-badge {
        display: inline-block;
        padding: 0.18rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .confidence-high { background: #DCFCE7; color: #166534; }
    .confidence-medium { background: #FEF3C7; color: #92400E; }
    .confidence-low { background: #FEE2E2; color: #991B1B; }
    .trace-ok { color: #166534; }
    .trace-flagged { color: #92400E; }
    .trace-error { color: #991B1B; }
    .trace-skipped { color: #9CA3AF; }
    code, pre { font-size: 0.85rem !important; }
</style>
""",
    unsafe_allow_html=True,
)


# Shared rendering: an analysis record (from /analyze or /analysis/{id})
# renders identically whether it's fresh or pulled from history.


def render_analysis(record: dict, key_prefix: str = "analyze"):
    insights = record.get("insights") or {}
    confidence = (insights.get("confidence_level") or "unknown").lower()
    badge_class = {
        "high": "confidence-high",
        "medium": "confidence-medium",
        "low": "confidence-low",
    }.get(confidence, "confidence-medium")

    st.markdown(
        f'<span class="confidence-badge {badge_class}">Confidence: {confidence.upper()}</span>'
        f'&nbsp;&nbsp;<span style="color:#6B7280;font-size:0.85rem;">'
        f'{record.get("elapsed_seconds", "?")}s · LLM: {record.get("llm_provider", "?")}</span>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="agent-eyebrow">Executive Summary</div>', unsafe_allow_html=True
    )
    st.write(insights.get("executive_summary", "No summary generated."))

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="agent-card">', unsafe_allow_html=True)
        st.markdown(
            '<div class="agent-eyebrow">Key Findings</div>', unsafe_allow_html=True
        )
        for f in insights.get("key_findings", []):
            st.markdown(f"- {f}")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="agent-card">', unsafe_allow_html=True)
        st.markdown(
            '<div class="agent-eyebrow">Opportunities</div>', unsafe_allow_html=True
        )
        for o in insights.get("opportunities", []):
            st.markdown(f"- {o}")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="agent-card">', unsafe_allow_html=True)
        st.markdown('<div class="agent-eyebrow">Risks</div>', unsafe_allow_html=True)
        for r in insights.get("risks", []):
            st.markdown(f"- {r}")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="agent-card">', unsafe_allow_html=True)
        st.markdown(
            '<div class="agent-eyebrow">Recommendations</div>', unsafe_allow_html=True
        )
        for r in insights.get("recommendations", []):
            st.markdown(f"- {r}")
        st.markdown("</div>", unsafe_allow_html=True)

    charts = record.get("charts") or []
    if charts:
        st.markdown(
            '<div class="agent-eyebrow" style="margin-top:0.5rem;">Charts</div>',
            unsafe_allow_html=True,
        )
        chart_cols = st.columns(2)
        for i, c in enumerate(charts):
            img_bytes = fetch_image_bytes(c["url"])
            with chart_cols[i % 2]:
                if img_bytes:
                    st.image(
                        BytesIO(img_bytes),
                        caption=c.get("caption", ""),
                        width="stretch",
                    )
                else:
                    st.warning(f"Could not load chart: {c.get('title')}")

    with st.expander("SQL query used"):
        st.code(record.get("sql_query") or "-- none", language="sql")

    cleaning = record.get("cleaning_report") or {}
    with st.expander("Data quality report"):
        st.write(f"Duplicate rows: {cleaning.get('duplicate_rows', 0)}")
        if cleaning.get("auto_repaired"):
            st.info(
                cleaning["auto_repaired"]["action"]
                + f" — {cleaning['auto_repaired']['rows_repaired_by_column']}"
            )
        if cleaning.get("columns"):
            st.json(cleaning["columns"])
        else:
            st.write("No significant issues detected.")

    with st.expander("Execution trace"):
        for t in record.get("trace", []):
            css = {
                "ok": "trace-ok",
                "flagged": "trace-flagged",
                "error": "trace-error",
                "skipped": "trace-skipped",
            }.get(t["status"], "")
            st.markdown(
                f'`{t["node"]}` — <span class="{css}">{t["status"]}</span> — '
                f'{t["duration_ms"]}ms — {t["detail"]}',
                unsafe_allow_html=True,
            )

    if record.get("report_url"):
        report_text = api_get_raw(record["report_url"])
        if report_text:
            st.download_button(
                "Download full report (Markdown)",
                data=report_text,
                file_name=f"report_{record['id']}.md",
                mime="text/markdown",
                key=f"dl_{key_prefix}_{record['id']}",
            )


# Sidebar: connection status + all credentials, session-scoped only

with st.sidebar:
    st.markdown("### ◆ Data Analyst Agent")
    st.caption("Frontend for the LangGraph backend")

    st.caption(f"Backend: `{API_BASE_URL}`")
    health, health_err = api_get("/health")
    if health:
        st.success("Backend reachable")
    else:
        st.error(health_err or "Backend unreachable")

    st.divider()
    st.markdown("**LLM**")

    # Registry — add new providers here; the UI updates automatically.
    LLM_PROVIDERS = {
        "anthropic": {
            "label": "Anthropic (Claude)",
            "placeholder": "sk-ant-...",
            "default_model": "claude-sonnet-4-6",
        },
        "openai": {
            "label": "OpenAI (ChatGPT)",
            "placeholder": "sk-...",
            "default_model": "gpt-4o",
        },
    }
    provider_keys = list(LLM_PROVIDERS.keys())
    st.session_state.setdefault("llm_provider", provider_keys[0])
    st.session_state.setdefault("llm_api_key", "")

    selected_provider = st.selectbox(
        "Provider",
        options=provider_keys,
        format_func=lambda k: LLM_PROVIDERS[k]["label"],
        key="llm_provider",
    )
    cfg = LLM_PROVIDERS[selected_provider]

    entered_key = st.text_input(
        "API key",
        value=st.session_state.get("llm_api_key", ""),
        type="password",
        placeholder=cfg["placeholder"],
    )
    st.session_state["llm_api_key"] = entered_key
    # Model: always default to the selected provider's model.
    # Use a plain key derived from the provider so switching providers
    # resets the field to the correct default automatically.
    model_key = f"llm_model_{selected_provider}"
    st.session_state.setdefault(model_key, cfg["default_model"])
    st.text_input("Model", key=model_key)

    if entered_key:
        st.caption(f"Live {cfg['label']} calls enabled.")
    else:
        st.caption("No key — rule-based fallback will be used.")

    st.divider()
    st.caption(
        "🔒 Everything above, and every database password entered in "
        "**Connect Data**, is held only in this browser tab's session "
        "state. Nothing is written to disk or shared between sessions — "
        "closing this tab discards it all."
    )


st.title("Autonomous Data Analyst Agent")
tab_analyze, tab_connect, tab_history = st.tabs(["Analyze", "Connect Data", "History"])


# Tab: Analyze

with tab_analyze:
    datasets = st.session_state["datasets"]

    if not datasets:
        st.info(
            "No datasets connected yet. Go to the **Connect Data** tab to "
            "upload a file or connect a database."
        )
    else:
        col_q, col_d = st.columns([3, 1])
        with col_d:
            local_ids = list(datasets.keys())
            selected_local_id = st.selectbox(
                "Connection",
                options=local_ids,
                format_func=lambda lid: datasets[lid]["name"],
            )
            selected = datasets[selected_local_id]
            src = selected["source"]
            is_db = src.get("_ref") and src.get("db_connection")

            # For DB connections, fetch the table list and let the user pick
            selected_table = None
            extra_tables: list[dict] = []
            if is_db:
                tables_resp, tables_err = api_get(
                    f"/connections/{src['dataset_id']}/tables"
                )
                if tables_err:
                    st.error(tables_err)
                else:
                    table_labels = [
                        f"{t['schema']}.{t['table']}"
                        for t in tables_resp.get("tables", [])
                    ]
                    if table_labels:
                        chosen_label = st.selectbox("Primary table", table_labels)
                        selected_table = chosen_label.split(".", 1)[1]
                        extra_labels = st.multiselect(
                            "Join with (optional)",
                            [l for l in table_labels if l != chosen_label],
                        )
                        for lbl in extra_labels:
                            tbl = lbl.split(".", 1)[1]
                            extra_tables.append(
                                {
                                    "dataset_id": src["dataset_id"],
                                    "table_name": tbl,
                                    "table": tbl,
                                }
                            )
                    else:
                        st.warning("No tables found in this connection.")
            else:
                src_type = src.get("type", "file")
                if src_type == "file":
                    st.caption("uploaded file")

        with col_q:
            question = st.text_area(
                "Business question",
                placeholder="e.g. What is our revenue trend and forecast next quarter?",
                height=100,
            )
            run = st.button("Run Analysis", type="primary", width="stretch")

        if run:
            if not question.strip():
                st.warning("Enter a question first.")
            elif is_db and not selected_table:
                st.warning("Select a table first.")
            else:
                api_key_present = bool(st.session_state.get("llm_api_key"))
                with st.spinner(
                    "Planning, cleaning, querying, analyzing, charting, and writing the report..."
                ):
                    payload = {
                        "question": question,
                        "dataset_id": src["dataset_id"],
                        "dataset_name": (
                            f"{selected['name']} · {selected_table}"
                            if selected_table
                            else selected["name"]
                        ),
                        "llm_provider": st.session_state["llm_provider"],
                        "llm_api_key": st.session_state["llm_api_key"] or None,
                        "llm_model": st.session_state.get(
                            f"llm_model_{st.session_state['llm_provider']}"
                        )
                        or None,
                        "extra_sources": extra_tables,
                    }
                    if selected_table:
                        payload["table"] = selected_table
                    record, err = api_post("/analyze", json=payload)
                if err:
                    st.error(err)
                else:
                    if not api_key_present:
                        st.warning(
                            "No API key was sent — rule-based fallback was used. Enter your key in the sidebar and click Run again."
                        )
                    st.session_state["last_result"] = record

        if st.session_state.get("last_result"):
            st.divider()
            render_analysis(st.session_state["last_result"])


# Tab: Connect Data

with tab_connect:
    upload_tab, pg_tab, sf_tab = st.tabs(
        ["📁 Upload File", "🐘 PostgreSQL", "❄️ Snowflake"]
    )

    # --- Upload ---
    with upload_tab:
        st.caption("CSV, Excel, JSON, or Parquet")
        uploaded = st.file_uploader(
            "Choose a file", type=["csv", "xlsx", "xls", "json", "parquet"]
        )
        if uploaded is not None and st.button("Upload", key="upload_btn"):
            with st.spinner("Uploading..."):
                files = {"file": (uploaded.name, uploaded.getvalue())}
                resp, err = api_post("/upload", files=files)
                if err:
                    st.error(f"Upload failed: {err}")
                else:
                    added = _add_dataset(
                        resp["name"], {"_ref": True, "dataset_id": resp["dataset_id"]}
                    )
                    if added:
                        st.success(f"Added: {resp['name']}")
                        st.rerun()
                    else:
                        st.info(f"{resp['name']} is already in your list.")

    # Postgres
    with pg_tab:
        st.caption("Connects to the full schema — choose a table in the Analyze tab.")
        with st.form("pg_form"):
            pg_name = st.text_input("Display name", placeholder="e.g. Production DB")
            c1, c2 = st.columns(2)
            with c1:
                pg_host = st.text_input("Host", value=DEFAULT_PG_HOST)
                pg_db = st.text_input("Database", value=DEFAULT_PG_DB)
                pg_user = st.text_input("User", value=DEFAULT_PG_USER)
            with c2:
                pg_port = st.number_input("Port", value=DEFAULT_PG_PORT, step=1)
                pg_schema = st.text_input("Schema", value="public")
                pg_password = st.text_input("Password", type="password")
            pg_submitted = st.form_submit_button(
                "Test & Connect", type="primary", width="stretch"
            )

        if pg_submitted:
            with st.spinner("Connecting..."):
                resp, err = api_post(
                    "/connect-database",
                    json={
                        "name": pg_name or f"{pg_db} (postgres)",
                        "db_type": "postgres",
                        "host": pg_host,
                        "port": int(pg_port),
                        "database": pg_db,
                        "user": pg_user,
                        "password": pg_password,
                        "db_schema": pg_schema,
                    },
                )
            if err:
                st.error(err)
            else:
                added = _add_dataset(
                    resp["name"],
                    {
                        "_ref": True,
                        "db_connection": True,
                        "dataset_id": resp["dataset_id"],
                    },
                )
                if added:
                    st.success(
                        f"Connected: **{resp['name']}** — pick a table in the Analyze tab."
                    )
                    st.rerun()
                else:
                    st.info("This connection is already in your list.")

    # Snowflake
    with sf_tab:
        st.caption("Connects to the full schema — choose a table in the Analyze tab.")
        with st.form("sf_form"):
            sf_name = st.text_input("Display name", placeholder="e.g. Data Warehouse")
            c1, c2 = st.columns(2)
            with c1:
                sf_account = st.text_input("Account", placeholder="xy12345.us-east-1")
                sf_db = st.text_input("Database")
                sf_schema = st.text_input("Schema", value="PUBLIC")
                sf_user = st.text_input("User")
            with c2:
                sf_warehouse = st.text_input("Warehouse (optional)")
                sf_role = st.text_input("Role (optional)")
                sf_password = st.text_input("Password", type="password")
            sf_submitted = st.form_submit_button(
                "Test & Connect", type="primary", width="stretch"
            )

        if sf_submitted:
            with st.spinner("Connecting..."):
                resp, err = api_post(
                    "/connect-database",
                    json={
                        "name": sf_name or f"{sf_db} (snowflake)",
                        "db_type": "snowflake",
                        "account": sf_account,
                        "database": sf_db,
                        "db_schema": sf_schema,
                        "user": sf_user,
                        "password": sf_password,
                        "warehouse": sf_warehouse or None,
                        "role": sf_role or None,
                    },
                )
            if err:
                st.error(err)
            else:
                added = _add_dataset(
                    resp["name"],
                    {
                        "_ref": True,
                        "db_connection": True,
                        "dataset_id": resp["dataset_id"],
                    },
                )
                if added:
                    st.success(
                        f"Connected: **{resp['name']}** — pick a table in the Analyze tab."
                    )
                    st.rerun()
                else:
                    st.info("This connection is already in your list.")

    st.divider()
    st.subheader("Connected sources (this session)")
    # Deduplicate by dataset_id at render time — last entry wins
    seen: dict[str, tuple[str, dict]] = {}
    for local_id, d in st.session_state["datasets"].items():
        key = d["source"].get("dataset_id", local_id)
        seen[key] = (local_id, d)
    if not seen:
        st.caption("None yet.")
    else:
        for _did, (local_id, d) in seen.items():
            src = d["source"]
            detail = "db connection" if src.get("db_connection") else "uploaded file"
            c1, c2 = st.columns([5, 1])
            with c1:
                st.markdown(f"**{d['name']}** &nbsp;·&nbsp; {detail}")
            with c2:
                if st.button("Remove", key=f"remove_{local_id}"):
                    del st.session_state["datasets"][local_id]
                    st.rerun()


# Tab: History

with tab_history:
    history_resp, err = api_get("/history")
    if err:
        st.error(err)
    else:
        analyses = history_resp.get("analyses", [])
        if not analyses:
            st.caption("No analyses run yet.")
        else:
            for a in reversed(analyses):
                with st.expander(
                    f"{a['question']}  ·  {a['dataset_name']}  ·  {a['elapsed_seconds']}s"
                ):
                    if st.button("Load full result", key=f"load_{a['id']}"):
                        record, rec_err = api_get(f"/analysis/{a['id']}")
                        if rec_err:
                            st.error(rec_err)
                        else:
                            st.session_state["history_result"] = record

                    if st.session_state.get("history_result", {}).get("id") == a["id"]:
                        render_analysis(
                            st.session_state["history_result"], key_prefix="history"
                        )
