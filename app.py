"""Streamlit chat UI for the hybrid Text-to-SQL + RAG router with trust scores.

Run with ``streamlit run app.py``. The sidebar selects the mode (offline core or
real LlamaIndex/OpenRouter/Milvus/Codex backends), takes API keys for the
current session only (they are never written to disk), lets you upload
documents and tune the guardrail threshold. Every assistant message shows its
Trust Score badge and an expandable panel with the per-check evaluation
details, the SQL or the retrieved chunks, and the step trace.
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag_sql_router import __version__  # noqa: E402
from rag_sql_router.backends import real_dependencies_available  # noqa: E402
from rag_sql_router.config import (  # noqa: E402
    DEFAULT_DB_PATH,
    DEFAULT_MILVUS_URI,
    DEFAULT_OPENROUTER_MODEL,
    DEFAULT_TOP_K,
    DEFAULT_TRUST_THRESHOLD,
    Settings,
    default_docs_dir,
)
from rag_sql_router.core.db import CityStatsDatabase, UnsafeSQLError, create_city_database, ensure_city_database  # noqa: E402
from rag_sql_router.factory import build_workflow  # noqa: E402

OFFLINE_DOC_TYPES = ["md", "txt"]
REAL_DOC_TYPES = ["pdf", "docx", "pptx", "txt", "md"]


# ----------------------------------------------------------------- helpers
def _init_state() -> None:
    defaults = {
        "messages": [],
        "workflow": None,
        "workflow_signature": None,
        "upload_dir": None,
        "uploaded_names": [],
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _trust_badge(trust: dict) -> str:
    score = float(trust.get("trust_score", 0.0))
    color = "red" if trust.get("should_guardrail") else "green" if score >= 0.8 else "orange"
    status = "guardrailed" if trust.get("should_guardrail") else "passed"
    return f":{color}[**Trust score {score:.2f}** - {status} | validator: {trust.get('validator')}]"


def _render_result(result: dict) -> None:
    """Show one assistant answer with its badge and the evaluation details panel."""
    st.markdown(result["answer"])
    trust = result["trust"]
    st.markdown(_trust_badge(trust))
    with st.expander("Evaluation details", expanded=False):
        st.caption(
            f"Tool: `{result.get('tool_used')}` | mode: {result.get('mode')} | "
            f"threshold: {trust.get('threshold')} | {result.get('elapsed_ms', 0):.0f} ms"
        )
        st.write(trust.get("reasoning", ""))
        if trust.get("escalated"):
            st.info("Escalated to a subject-matter expert; the expert answer is shown.")
        if result.get("guardrailed"):
            st.warning(f"Draft answer replaced by the safe fallback. Draft was: {result.get('draft_answer')}")
        evals = trust.get("evals") or {}
        if evals:
            st.table(
                pd.DataFrame(
                    [{"check": name, "score": entry["score"], "reasoning": entry["reasoning"]} for name, entry in evals.items()]
                )
            )
        st.markdown(f"**Routing:** {result['routing'].get('reason', '')}")
        if result.get("sql"):
            st.markdown("**SQL**")
            st.code(result["sql"], language="sql")
            if result.get("rows"):
                st.dataframe(pd.DataFrame(result["rows"], columns=result.get("columns") or None))
        elif result.get("translated_query") and result["translated_query"].get("reason"):
            st.markdown(f"**Query translation:** {result['translated_query']['reason']}")
        if result.get("chunks"):
            st.markdown("**Retrieved chunks**")
            for chunk in result["chunks"]:
                st.markdown(f"`{chunk.get('source')}` | {chunk.get('heading')} | score {chunk.get('score', 0):.2f}")
                st.text(chunk.get("text", ""))
        if result.get("trace"):
            st.markdown("**Workflow trace**")
            for step in result["trace"]:
                st.markdown(f"{step['step']}. **{step['name']}** - {step['detail']}")


def _save_uploads(files) -> Path:
    if not st.session_state.upload_dir:
        st.session_state.upload_dir = tempfile.mkdtemp(prefix="rag_sql_router_")
    folder = Path(st.session_state.upload_dir)
    for uploaded in files:
        (folder / uploaded.name).write_bytes(uploaded.getbuffer())
        if uploaded.name not in st.session_state.uploaded_names:
            st.session_state.uploaded_names.append(uploaded.name)
    return folder


def _signature(settings: Settings) -> str:
    raw = "|".join(
        [
            settings.mode,
            str(settings.db_path),
            str(settings.docs_dir),
            f"{settings.trust_threshold:.3f}",
            str(settings.top_k),
            settings.openrouter_model,
            settings.milvus_uri,
            hashlib.sha256((settings.openrouter_api_key or "").encode()).hexdigest()[:12],
            hashlib.sha256((settings.codex_api_key or "").encode()).hexdigest()[:12],
        ]
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def _get_workflow(settings: Settings, force: bool = False):
    signature = _signature(settings)
    if force or st.session_state.workflow is None or st.session_state.workflow_signature != signature:
        with st.spinner("Building workflow (indexing documents)..."):
            st.session_state.workflow = build_workflow(settings)
            st.session_state.workflow_signature = signature
    return st.session_state.workflow


def _render_database_tab(db_path: Path) -> None:
    st.subheader("city_stats table")
    db = CityStatsDatabase(db_path)
    if not db.exists():
        st.warning("Database not found yet.")
        if st.button("Create database"):
            create_city_database(db_path)
            st.rerun()
        return
    result = db.all_rows()
    frame = pd.DataFrame(result.rows, columns=result.columns)
    col_table, col_chart = st.columns([1, 1])
    with col_table:
        st.dataframe(frame)
        st.caption(db.schema_description())
    with col_chart:
        st.bar_chart(frame.set_index("city_name")["population"])
    st.markdown("**Run a read-only SQL query**")
    sql = st.text_area("SQL", value="SELECT city_name, population FROM city_stats ORDER BY population DESC", height=80)
    if st.button("Run query"):
        try:
            out = db.run_query(sql)
            st.dataframe(pd.DataFrame(out.rows, columns=out.columns))
        except UnsafeSQLError as exc:
            st.error(f"Rejected by the SELECT-only guard: {exc}")
        except Exception as exc:  # sqlite errors
            st.error(f"Query failed: {exc}")
    if st.button("Recreate database from seed rows"):
        create_city_database(db_path, overwrite=True)
        st.success("Database recreated.")
        st.rerun()


# -------------------------------------------------------------------- main
def main() -> None:
    st.set_page_config(page_title="RAG + SQL Router", layout="wide")
    _init_state()

    with st.sidebar:
        st.title("Configuration")
        st.caption(f"rag-sql-router v{__version__}")
        mode = st.radio("Mode", ["offline", "real"], horizontal=True,
                        help="offline: local Text-to-SQL, hashed TF-IDF retrieval and heuristic validator. "
                             "real: LlamaIndex + OpenRouter (Qwen3) + Milvus + Cleanlab Codex.")
        if mode == "real" and not real_dependencies_available():
            st.error("Real-mode packages are missing: pip install -r requirements-real.txt")

        st.subheader("API keys (session only)")
        st.caption("Keys stay in this browser session and the running process; nothing is written to disk.")
        openrouter_key = st.text_input("OPENROUTER_API_KEY", type="password", value=os.environ.get("OPENROUTER_API_KEY", ""))
        codex_key = st.text_input("CODEX_API_KEY", type="password", value=os.environ.get("CODEX_API_KEY", ""))
        model = st.text_input("OpenRouter model", value=os.environ.get("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL))
        milvus_uri = st.text_input("MILVUS_URI", value=os.environ.get("MILVUS_URI", DEFAULT_MILVUS_URI))
        if openrouter_key:
            os.environ["OPENROUTER_API_KEY"] = openrouter_key
        if codex_key:
            os.environ["CODEX_API_KEY"] = codex_key

        st.subheader("Documents")
        default_docs = default_docs_dir()
        docs_choice = st.text_input("Document folder", value=str(default_docs) if default_docs else "")
        uploads = st.file_uploader(
            "Upload documents",
            type=REAL_DOC_TYPES if mode == "real" else OFFLINE_DOC_TYPES,
            accept_multiple_files=True,
            help="Offline mode indexes .md/.txt files; real mode converts PDF/DOCX/PPTX/TXT/MD with Docling.",
        )
        if uploads and st.button("Index uploaded files"):
            folder = _save_uploads(uploads)
            st.success(f"Saved {len(uploads)} file(s) to {folder}")
        if st.session_state.uploaded_names:
            st.caption("Uploaded: " + ", ".join(st.session_state.uploaded_names))
            use_uploads = st.checkbox("Use uploaded files instead of the folder", value=True)
        else:
            use_uploads = False

        st.subheader("Validation")
        threshold = st.slider("Guardrail trust threshold", 0.0, 1.0, DEFAULT_TRUST_THRESHOLD, 0.05)
        top_k = st.slider("Chunks to retrieve (top_k)", 1, 8, DEFAULT_TOP_K)
        db_path_text = st.text_input("SQLite database", value=os.environ.get("RAG_SQL_ROUTER_DB", str(DEFAULT_DB_PATH)))
        rebuild = st.button("Rebuild workflow")
        if st.button("Reset chat"):
            st.session_state.messages = []
            st.rerun()

    docs_dir: Path | None
    if use_uploads and st.session_state.upload_dir:
        docs_dir = Path(st.session_state.upload_dir)
    elif docs_choice.strip():
        docs_dir = Path(docs_choice.strip())
    else:
        docs_dir = None
    if docs_dir is not None and not docs_dir.is_dir():
        st.sidebar.warning(f"Document folder not found: {docs_dir}. Only the SQL tool will be registered.")
        docs_dir = None

    db_path = Path(db_path_text.strip() or DEFAULT_DB_PATH)
    ensure_city_database(db_path)
    settings = Settings.from_env(
        mode=mode,
        db_path=db_path,
        docs_dir=docs_dir,
        trust_threshold=threshold,
        top_k=top_k,
        openrouter_api_key=openrouter_key or None,
        openrouter_model=model or DEFAULT_OPENROUTER_MODEL,
        codex_api_key=codex_key or None,
        milvus_uri=milvus_uri or DEFAULT_MILVUS_URI,
    )

    st.title("RAG + SQL Router")
    st.caption(
        "Hybrid agentic workflow: route -> Text-to-SQL or document RAG -> answer -> validate with a trust score."
    )
    tab_chat, tab_db = st.tabs(["Chat", "Database"])

    with tab_db:
        _render_database_tab(db_path)

    with tab_chat:
        if mode == "real" and not settings.has_llm_key:
            st.info("Real mode needs an OpenRouter API key (sidebar). Switch to offline mode to run without keys.")
        tools_note = "sql_tool" + (" + document_tool" if docs_dir else " only (no document folder)")
        st.caption(f"Mode: {mode} | tools: {tools_note} | validator: "
                   f"{'codex' if mode == 'real' and settings.has_codex_key else 'local (heuristic)'}")

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                if message["role"] == "assistant" and message.get("result"):
                    _render_result(message["result"])
                else:
                    st.markdown(message["content"])

        question = st.chat_input("Ask about city populations or the documents...")
        if rebuild:
            try:
                _get_workflow(settings, force=True)
                st.success("Workflow rebuilt.")
            except Exception as exc:
                st.error(f"Could not build the workflow: {exc}")
        if question:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                try:
                    workflow = _get_workflow(settings)
                    with st.spinner("Routing, executing and validating..."):
                        result = workflow.run(question).to_dict()
                except Exception as exc:
                    st.error(f"The workflow failed: {exc}")
                    st.session_state.messages.append({"role": "assistant", "content": f"Error: {exc}"})
                else:
                    _render_result(result)
                    st.session_state.messages.append({"role": "assistant", "content": result["answer"], "result": result})


if __name__ == "__main__":  # `streamlit run app.py` executes the script as __main__
    main()
