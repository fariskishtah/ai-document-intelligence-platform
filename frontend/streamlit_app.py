from __future__ import annotations

import csv
import io
import json
import os
from typing import Any

import requests
import streamlit as st

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Document Intelligence Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 0.75rem; }
    [data-testid="stSidebar"] { border-right: 1px solid rgba(49,51,63,0.16); }
    .app-header {
        display: flex; align-items: center; justify-content: space-between;
        padding: 0.45rem 0.9rem; margin-bottom: 0.6rem;
        background: linear-gradient(90deg,#1a1f36 0%,#2d3561 100%);
        border-radius: 8px; color: #fff;
    }
    .app-header h1 { font-size: 1.2rem; margin: 0; font-weight: 700; color: #fff; }
    .app-header .sub  { font-size: 0.78rem; color: #b0b8d1; margin-top: 1px; }
    .app-header .meta { text-align: right; font-size: 0.78rem; color: #b0b8d1; }
    .status-ok  { color: #4ade80; font-weight: 700; }
    .status-err { color: #f87171; font-weight: 700; }
    .kpi {
        border: 1px solid rgba(49,51,63,0.14); border-radius: 8px;
        padding: 0.7rem 0.9rem; background: #f8f9fa;
    }
    .kpi-label { color: #5f6368; font-size: 0.76rem; }
    .kpi-value { font-size: 1.3rem; font-weight: 700; }
    .confidence {
        display: inline-flex; border-radius: 999px;
        padding: 0.15rem 0.55rem; font-size: 0.78rem; font-weight: 700;
    }
    .confidence-high   { background:#d8f3dc; color:#1b4332; }
    .confidence-medium { background:#fff3bf; color:#7c5c00; }
    .confidence-low    { background:#ffe3e3; color:#9d0208; }
    .graphrag-card {
        border: 1px solid rgba(49,51,63,0.14); border-radius: 10px;
        padding: 1.25rem 1.5rem; background: #f8f9fa; max-width: 560px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session defaults ──────────────────────────────────────────────────────────
if "user"       not in st.session_state: st.session_state.user       = None
if "messages"   not in st.session_state: st.session_state.messages   = []
if "backend_url" not in st.session_state:
    st.session_state.backend_url = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")


def _base() -> str:
    return st.session_state.backend_url.rstrip("/")


# ── API helpers ───────────────────────────────────────────────────────────────
def api_get(path: str, timeout: int = 60) -> Any:
    r = requests.get(f"{_base()}{path}", timeout=timeout)
    r.raise_for_status()
    return r.json()


def api_post(path: str, payload: dict[str, Any], timeout: int = 180) -> Any:
    r = requests.post(f"{_base()}{path}", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()


def api_post_bytes(path: str, payload: dict[str, Any], timeout: int = 180) -> bytes:
    r = requests.post(f"{_base()}{path}", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.content


def api_delete(path: str, timeout: int = 60) -> Any:
    r = requests.delete(f"{_base()}{path}", timeout=timeout)
    r.raise_for_status()
    return r.json()


def backend_healthy() -> bool:
    try:
        api_get("/health", timeout=5)
        return True
    except Exception:
        return False


def load_documents() -> list[dict[str, Any]]:
    try:
        return api_get("/documents")
    except Exception:
        return []


# ── UI helpers ────────────────────────────────────────────────────────────────
def confidence_badge(confidence: str) -> None:
    level = (confidence or "low").lower()
    st.markdown(
        f'<span class="confidence confidence-{level}">{level.upper()} CONFIDENCE</span>',
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: Any) -> None:
    st.markdown(
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        st.info("No sources returned.")
        return
    for i, src in enumerate(sources, 1):
        score = float(src.get("score", 0))
        title = f"{i}. {src.get('file_name')} | page {src.get('page')} | score {score:.3f}"
        with st.expander(title):
            st.caption(
                f"Chunk: {src.get('chunk_id')} | Method: {src.get('retrieval_method')} | "
                f"Vector: {float(src.get('vector_score', 0)):.3f} | "
                f"Keyword: {float(src.get('keyword_score', 0)):.3f}"
            )
            if src.get("selection_reason"):
                st.info(src["selection_reason"])
            st.write(src.get("text_preview", ""))


def render_retrieval_debug(debug: dict[str, Any]) -> None:
    chunks = debug.get("chunks", [])
    summary = {k: v for k, v in debug.items() if k != "chunks"}
    st.json(summary)
    if chunks:
        st.dataframe(
            [
                {
                    "rank":    c.get("rank"),
                    "method":  c.get("retrieval_method"),
                    "file":    c.get("file_name"),
                    "page":    c.get("page"),
                    "final":   c.get("final_score"),
                    "vector":  c.get("vector_score"),
                    "keyword": c.get("keyword_score"),
                    "reason":  c.get("selection_reason"),
                }
                for c in chunks
            ],
            use_container_width=True,
            hide_index=True,
        )


def export_messages_json() -> str:
    return json.dumps(st.session_state.get("messages", []), ensure_ascii=False, indent=2)


def export_messages_csv() -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["role", "content", "answer", "confidence"])
    writer.writeheader()
    for m in st.session_state.get("messages", []):
        writer.writerow({
            "role": m.get("role", ""), "content": m.get("content", ""),
            "answer": m.get("answer", ""), "confidence": m.get("confidence", ""),
        })
    return buf.getvalue()


# ── Login screen ──────────────────────────────────────────────────────────────
def login_screen() -> None:
    col = st.columns([1, 1.4, 1])[1]
    with col:
        st.markdown("## 🧠 AI Document Intelligence Platform")
        st.caption("Multi-document RAG with hybrid retrieval, citations & Arabic-English support")
        st.divider()
        with st.form("login-form"):
            username = st.text_input("Username", value=os.getenv("DEMO_USERNAME", "admin"))
            password = st.text_input(
                "Password", value=os.getenv("DEMO_PASSWORD", "admin123"), type="password"
            )
            submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)
        if submitted:
            try:
                result = api_post("/auth/login", {"username": username, "password": password})
                st.session_state.user = result["user"]
                st.rerun()
            except requests.exceptions.ConnectionError:
                st.error("⚠️ Cannot reach backend. Is it running?")
            except requests.exceptions.HTTPError as exc:
                st.error(f"Login failed: {exc.response.json().get('detail', str(exc))}")
            except Exception as exc:
                st.error(f"Login error: {exc}")


if not st.session_state.user:
    login_screen()
    st.stop()

# ── After login: load shared data ─────────────────────────────────────────────
documents      = load_documents()
doc_options    = {f"{d['file_name']} ({d['chunk_count']} chunks)": d["document_id"] for d in documents}
is_healthy     = backend_healthy()

# ── Compact header ────────────────────────────────────────────────────────────
status_html = '<span class="status-ok">● Online</span>' if is_healthy else '<span class="status-err">● Offline</span>'
user_info   = st.session_state.user
st.markdown(
    f"""
    <div class="app-header">
      <div>
        <h1>🧠 AI Document Intelligence Platform</h1>
        <div class="sub">Multi-document RAG · Hybrid retrieval · Citations · Arabic-English</div>
      </div>
      <div class="meta">
        Backend: {status_html}<br>
        Signed in as <b>{user_info['username']}</b> ({user_info['role']})
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"**{user_info['username']}** · {user_info['role']}")
    if st.button("Logout", use_container_width=True):
        st.session_state.user     = None
        st.session_state.messages = []
        st.rerun()

    st.divider()

    # Backend URL (editable)
    new_url = st.text_input("Backend URL", value=st.session_state.backend_url, key="backend_url_input")
    if new_url.rstrip("/") != st.session_state.backend_url:
        st.session_state.backend_url = new_url.rstrip("/")
        st.rerun()

    st.divider()

    # Upload
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        label_visibility="visible",
    )
    if st.button("Upload", use_container_width=True, disabled=not uploaded_files):
        files = [
            ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
            for f in uploaded_files
        ]
        try:
            r = requests.post(f"{_base()}/documents/upload", files=files, timeout=240)
            r.raise_for_status()
            st.success("Upload complete.")
            st.rerun()
        except Exception as exc:
            st.error(f"Upload failed: {exc}")

    st.divider()

    # Search controls
    # Filter graph modes if GraphRAG is disabled (read cached status quietly)
    _graph_enabled = False
    try:
        _gs = api_get("/graph/status", timeout=4)
        _graph_enabled = bool(_gs.get("enabled")) and bool(_gs.get("connected"))
    except Exception:
        pass

    all_modes   = ["hybrid", "vector", "keyword"]
    graph_modes = ["graph", "hybrid_graph"]
    search_modes_available = all_modes + (graph_modes if _graph_enabled else [])

    search_mode       = st.selectbox("Search mode", search_modes_available)
    top_k             = st.slider("Top K", 1, 20, 5)
    use_reranking     = st.toggle("Reranking", value=True)
    response_language = st.selectbox("Response language", ["auto", "arabic", "english"])

    st.divider()
    selected_labels      = st.multiselect(
        "Selected documents",
        options=list(doc_options.keys()),
        default=list(doc_options.keys()),
    )
    selected_document_ids = [doc_options[label] for label in selected_labels]

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_chat, tab_docs, tab_reports, tab_eval, tab_analytics, tab_graph, tab_settings = st.tabs(
    ["💬 Chat", "📄 Documents", "📊 Reports", "🔬 Evaluation",
     "📈 Analytics", "🕸️ GraphRAG", "⚙️ Settings"]
)

# ════════════════════════════════════════════════════════════════════════════
# CHAT TAB
# ════════════════════════════════════════════════════════════════════════════
with tab_chat:
    if not is_healthy:
        st.error("⚠️ Backend is offline. Start the backend then refresh the page.")
        st.stop()

    if not documents:
        st.warning("📂 No documents uploaded yet. Upload documents in the sidebar to get started.")

    if not st.session_state.messages:
        st.info(
            "👋 Welcome! Upload a document in the sidebar, select it, then ask a question below."
        )
    else:
        # Export row
        exp_l, exp_r = st.columns([0.75, 0.25])
        with exp_r:
            st.download_button(
                "⬇️ JSON", export_messages_json(), "chat_history.json", "application/json",
                use_container_width=True,
            )
            st.download_button(
                "⬇️ CSV", export_messages_csv(), "chat_history.csv", "text/csv",
                use_container_width=True,
            )

    # Chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.write(msg["content"])
            else:
                st.write(msg.get("answer", ""))
                confidence_badge(msg.get("confidence", "low"))
                latency = msg.get("latency", {})
                st.caption(
                    f"Mode: {msg.get('search_mode')} | "
                    f"Sources: {len(msg.get('sources', []))} | "
                    f"Retrieval: {latency.get('retrieval_latency_ms', 0):.0f} ms | "
                    f"Generation: {latency.get('generation_latency_ms', 0):.0f} ms | "
                    f"Total: {latency.get('total_latency_ms', 0):.0f} ms | "
                    f"Language: {msg.get('detected_language', '—')} | "
                    f"GraphRAG: {msg.get('graphrag_used', False)}"
                )
                render_sources(msg.get("sources", []))
                with st.expander("🔍 Retrieval debug"):
                    render_retrieval_debug(msg.get("retrieval_debug", {}))
                with st.expander("💬 Feedback"):
                    comment = st.text_input(
                        "Optional comment", key=f"comment-{msg.get('query_log_id')}"
                    )
                    fb_l, fb_r = st.columns(2)
                    if fb_l.button("👍 Helpful", key=f"helpful-{msg.get('query_log_id')}"):
                        try:
                            api_post("/feedback", {
                                "query_log_id": msg.get("query_log_id"),
                                "question": msg.get("question", ""),
                                "answer": msg.get("answer", ""),
                                "feedback_value": "helpful",
                                "comment": comment,
                            })
                            st.success("Feedback saved.")
                        except Exception:
                            st.error("Could not save feedback.")
                    if fb_r.button("👎 Not helpful", key=f"not-helpful-{msg.get('query_log_id')}"):
                        try:
                            api_post("/feedback", {
                                "query_log_id": msg.get("query_log_id"),
                                "question": msg.get("question", ""),
                                "answer": msg.get("answer", ""),
                                "feedback_value": "not_helpful",
                                "comment": comment,
                            })
                            st.success("Feedback saved.")
                        except Exception:
                            st.error("Could not save feedback.")

    # Chat input
    question = st.chat_input("Ask a question about your documents…")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.spinner("Retrieving evidence and generating answer…"):
            try:
                result = api_post(
                    "/chat/query",
                    {
                        "question": question,
                        "top_k": top_k,
                        "use_reranking": use_reranking,
                        "document_ids": selected_document_ids,
                        "search_mode": search_mode,
                        "response_language": response_language,
                        "user_id": user_info["id"],
                    },
                )
                result["role"]     = "assistant"
                result["question"] = question
                st.session_state.messages.append(result)
                st.rerun()
            except requests.exceptions.ConnectionError:
                st.error("⚠️ Backend is offline. Please start the backend and try again.")
            except requests.exceptions.HTTPError as exc:
                st.error(f"Query failed ({exc.response.status_code}): {exc.response.text[:300]}")
            except Exception as exc:
                st.error(f"Unexpected error: {exc}")

# ════════════════════════════════════════════════════════════════════════════
# DOCUMENTS TAB
# ════════════════════════════════════════════════════════════════════════════
with tab_docs:
    st.subheader("Document Management")
    if not documents:
        st.info("📂 No documents uploaded yet. Use the sidebar to upload PDF, DOCX, TXT or MD files.")
    else:
        # Compact summary table
        table_data = [
            {
                "File": d["file_name"],
                "Type": d.get("file_type", ""),
                "Chunks": d["chunk_count"],
                "Uploaded": str(d.get("upload_timestamp", ""))[:19],
            }
            for d in documents
        ]
        st.dataframe(table_data, use_container_width=True, hide_index=True)

        st.divider()
        for doc in documents:
            with st.expander(f"📄 {doc['file_name']}  |  ID: `{doc['document_id']}`"):
                c1, c2, c3 = st.columns(3)

                if c1.button("📊 View stats", key=f"stats-{doc['document_id']}"):
                    try:
                        st.json(api_get(f"/documents/{doc['document_id']}/stats"))
                    except Exception as exc:
                        st.error(f"Could not load stats: {exc}")

                # Re-index: only show if the stored file exists (best-effort)
                if c2.button("🔄 Re-index", key=f"reindex-{doc['document_id']}"):
                    try:
                        api_post(f"/documents/{doc['document_id']}/reindex", {})
                        st.success("Document re-indexed successfully.")
                        st.rerun()
                    except requests.exceptions.HTTPError as exc:
                        detail = exc.response.json().get("detail", str(exc))
                        st.error(f"Re-index failed: {detail}")
                    except Exception as exc:
                        st.error(f"Re-index error: {exc}")

                if c3.button("🗑️ Delete", key=f"delete-{doc['document_id']}"):
                    try:
                        api_delete(f"/documents/{doc['document_id']}")
                        st.success("Document deleted.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Delete failed: {exc}")

# ════════════════════════════════════════════════════════════════════════════
# REPORTS TAB
# ════════════════════════════════════════════════════════════════════════════
with tab_reports:
    st.subheader("AI Report Generator")

    if not documents:
        st.warning("📂 Upload documents first to generate a report.")
    else:
        report_topic  = st.text_input("Report topic", placeholder="e.g. Data privacy policy summary")
        style         = st.selectbox("Style", ["Executive Summary", "Technical Report", "Academic Summary", "Business Memo"])
        length        = st.selectbox("Length", ["Short", "Medium", "Detailed"], index=1)
        output_format = st.selectbox("Output format", ["Markdown", "JSON", "PDF"])

        if st.button("Generate report", type="primary", disabled=not report_topic):
            with st.spinner("Planning, retrieving, drafting and verifying…"):
                try:
                    result = api_post(
                        "/reports/generate",
                        {
                            "topic": report_topic,
                            "document_ids": selected_document_ids,
                            "style": style,
                            "length": length,
                            "output_format": output_format,
                            "response_language": response_language,
                            "top_k": max(top_k, 8),
                        },
                    )
                    st.session_state.last_report = result
                except requests.exceptions.HTTPError as exc:
                    detail = exc.response.json().get("detail", str(exc))
                    st.error(f"Report generation failed: {detail}")
                except Exception as exc:
                    st.error(f"Report error: {exc}")

        report = st.session_state.get("last_report")
        if report:
            # Check if it's a mock/local report and label it
            if report.get("mock"):
                st.info("ℹ️ No LLM API key configured — showing mock/local report.")
            st.markdown(report.get("markdown", "*(no content)*"))
            st.divider()
            dl1, dl2, dl3 = st.columns(3)
            dl1.download_button(
                "⬇️ Markdown", report.get("markdown", ""), "report.md", "text/markdown",
                use_container_width=True,
            )
            dl2.download_button(
                "⬇️ JSON",
                json.dumps(report.get("json_report", {}), ensure_ascii=False, indent=2),
                "report.json", "application/json",
                use_container_width=True,
            )
            try:
                pdf_bytes = api_post_bytes(
                    "/reports/export/pdf",
                    {"title": report.get("title", "Report"),
                     "markdown": report.get("markdown", ""),
                     "sources": report.get("sources", [])},
                )
                dl3.download_button(
                    "⬇️ PDF", pdf_bytes, "report.pdf", "application/pdf",
                    use_container_width=True,
                )
            except Exception:
                dl3.info("PDF export unavailable")

# ════════════════════════════════════════════════════════════════════════════
# EVALUATION TAB
# ════════════════════════════════════════════════════════════════════════════
with tab_eval:
    st.subheader("Evaluation")

    dataset: list[dict] = []
    try:
        dataset = api_get("/evaluate/dataset")
    except Exception:
        pass

    selected_case: dict[str, Any] | None = None

    if dataset:
        labels  = ["Custom"] + [f"{item['id']} | {item['question']}" for item in dataset]
        choice  = st.selectbox("Evaluation dataset", labels)
        if choice != "Custom":
            selected_case = dataset[labels.index(choice) - 1]
    else:
        st.info(
            "📋 No evaluation dataset found. Place `evaluation_dataset.json` in `docs/` or "
            "`backend/app/` to enable dataset-based evaluation."
        )

    eval_question = st.text_area(
        "Test question",
        value=selected_case.get("question", "") if selected_case else "",
    )
    expected = st.text_area(
        "Expected answer",
        value=selected_case.get("expected_answer", "") if selected_case else "",
    )

    if st.button("Run evaluation", type="primary", disabled=not eval_question):
        with st.spinner("Running evaluation…"):
            try:
                result = api_post(
                    "/evaluate/query",
                    {
                        "question": eval_question,
                        "expected_answer": expected,
                        "top_k": top_k,
                        "use_reranking": use_reranking,
                        "document_ids": selected_document_ids,
                        "search_mode": search_mode,
                        "response_language": response_language,
                        "relevant_keywords": (
                            selected_case.get("relevant_keywords", []) if selected_case else []
                        ),
                    },
                )
                metrics = result.get("metrics", {})
                if metrics:
                    cols = st.columns(len(metrics))
                    for i, (name, value) in enumerate(metrics.items()):
                        cols[i].metric(name.replace("_", " ").title(), f"{value:.2f}")
                st.write(result.get("answer", ""))
                render_sources(result.get("sources", []))
                with st.expander("🔍 Retrieval debug"):
                    render_retrieval_debug(result.get("retrieval_debug", {}))
            except requests.exceptions.HTTPError as exc:
                st.error(f"Evaluation failed ({exc.response.status_code}): {exc.response.text[:300]}")
            except Exception as exc:
                st.error(f"Evaluation error: {exc}")

# ════════════════════════════════════════════════════════════════════════════
# ANALYTICS TAB
# ════════════════════════════════════════════════════════════════════════════
with tab_analytics:
    st.subheader("Analytics Dashboard")

    if not is_healthy:
        st.error("⚠️ Backend is offline.")
    else:
        try:
            stats = api_get("/admin/stats")

            # KPI row
            kpi_labels = {
                "total_uploaded_documents":  "Documents",
                "total_chunks_indexed":      "Chunks indexed",
                "total_questions_asked":     "Questions asked",
                "average_confidence_score":  "Avg confidence",
                "average_latency":           "Avg latency (ms)",
                "positive_feedback_count":   "👍 Positive feedback",
            }
            kpi_cols = st.columns(len(kpi_labels))
            for i, (key, label) in enumerate(kpi_labels.items()):
                with kpi_cols[i]:
                    kpi_card(label, stats.get(key, "—"))

            st.divider()

            analytics = api_get("/admin/analytics")

            # Charts — only if data exists
            qt = analytics.get("questions_over_time", {})
            cd = analytics.get("confidence_distribution", {})
            sm = analytics.get("search_mode_usage", {})
            fd = analytics.get("feedback_distribution", {})

            chart_data_exists = any([qt, cd, sm, fd])
            if chart_data_exists:
                cc = st.columns(4)
                if qt: cc[0].bar_chart(qt)
                else:  cc[0].info("No question data yet")
                if cd: cc[1].bar_chart(cd)
                else:  cc[1].info("No confidence data yet")
                if sm: cc[2].bar_chart(sm)
                else:  cc[2].info("No search mode data yet")
                if fd: cc[3].bar_chart(fd)
                else:  cc[3].info("No feedback data yet")
                if qt: cc[0].caption("Questions over time")
                if cd: cc[1].caption("Confidence distribution")
                if sm: cc[2].caption("Search mode usage")
                if fd: cc[3].caption("Feedback distribution")
            else:
                st.info("📊 No query data yet. Ask some questions in the Chat tab.")

            # Tables — only if data exists
            low_conf = analytics.get("lowest_confidence_answers", [])
            most_docs = analytics.get("most_used_documents", [])

            if low_conf or most_docs:
                tl, tr = st.columns(2)
                with tl:
                    if low_conf:
                        st.subheader("Low-confidence answers")
                        st.dataframe(low_conf, use_container_width=True, hide_index=True)
                with tr:
                    if most_docs:
                        st.subheader("Most-used documents")
                        st.dataframe(most_docs, use_container_width=True, hide_index=True)

        except Exception as exc:
            st.error(f"Could not load analytics: {exc}")

# ════════════════════════════════════════════════════════════════════════════
# GRAPHRAG TAB
# ════════════════════════════════════════════════════════════════════════════
with tab_graph:
    st.subheader("GraphRAG")

    # Always check status first, with graceful fallback
    graph_status: dict[str, Any] = {"enabled": False, "connected": False, "message": ""}
    try:
        graph_status = api_get("/graph/status", timeout=8)
    except requests.exceptions.ConnectionError:
        st.error("⚠️ Cannot reach backend to check GraphRAG status.")
        graph_status = None  # type: ignore[assignment]
    except Exception as exc:
        st.error(f"GraphRAG status error: {exc}")
        graph_status = None  # type: ignore[assignment]

    if graph_status is not None:
        g_enabled   = bool(graph_status.get("enabled"))
        g_connected = bool(graph_status.get("connected"))

        if not g_enabled:
            # Show clean explanation card — NO action buttons
            st.markdown(
                """
                <div class="graphrag-card">
                  <h4>🕸️ GraphRAG is currently disabled</h4>
                  <p style="color:#5f6368; margin-bottom:0.8rem;">
                    GraphRAG adds entity/relationship extraction on top of standard RAG using Neo4j.
                    Enable it when you want richer, graph-aware answers.
                  </p>
                  <b>Setup steps:</b>
                  <ol>
                    <li>Set <code>ENABLE_GRAPHRAG=true</code> in your <code>.env</code></li>
                    <li>Start Neo4j (e.g. <code>docker compose up neo4j</code>)</li>
                    <li>Configure <code>NEO4J_URI</code>, <code>NEO4J_USERNAME</code>, <code>NEO4J_PASSWORD</code></li>
                    <li>Restart the backend</li>
                  </ol>
                </div>
                """,
                unsafe_allow_html=True,
            )

        elif g_enabled and not g_connected:
            st.warning(
                f"⚠️ GraphRAG is enabled but Neo4j is unreachable.  \n"
                f"Check that Neo4j is running at the configured URI.  \n"
                f"Message: *{graph_status.get('message', '')}*"
            )

        else:
            # Fully operational
            st.success(f"✅ {graph_status.get('message', 'GraphRAG connected.')}")

            if not selected_document_ids:
                st.info("Select at least one document in the sidebar to use GraphRAG tools.")
            else:
                graph_doc_id = st.selectbox("Document", selected_document_ids)
                g1, g2, g3 = st.columns(3)

                if g1.button("🔨 Build graph"):
                    with st.spinner("Building graph…"):
                        try:
                            st.json(api_post(f"/graph/build/{graph_doc_id}", {}))
                        except Exception as exc:
                            st.error(f"Build failed: {exc}")

                if g2.button("🔎 Show entities"):
                    with st.spinner("Loading entities…"):
                        try:
                            st.session_state.graph_entities = api_get(f"/graph/entities/{graph_doc_id}")
                        except Exception as exc:
                            st.error(f"Could not load entities: {exc}")

                if g3.button("🔗 Show relationships"):
                    with st.spinner("Loading relationships…"):
                        try:
                            st.session_state.graph_relationships = api_get(f"/graph/relationships/{graph_doc_id}")
                        except Exception as exc:
                            st.error(f"Could not load relationships: {exc}")

                entities      = st.session_state.get("graph_entities", [])
                relationships = st.session_state.get("graph_relationships", [])

                if entities:
                    st.subheader("Entities")
                    st.dataframe(entities, use_container_width=True, hide_index=True)

                if relationships:
                    st.subheader("Relationships")
                    st.dataframe(relationships, use_container_width=True, hide_index=True)
                    dot_lines = ["digraph G {"]
                    for row in relationships[:30]:
                        dot_lines.append(
                            f'  "{row.get("subject","?")}" -> "{row.get("object","?")}" '
                            f'[label="{row.get("relation","?")}"];'
                        )
                    dot_lines.append("}")
                    st.graphviz_chart("\n".join(dot_lines))

# ════════════════════════════════════════════════════════════════════════════
# SETTINGS TAB
# ════════════════════════════════════════════════════════════════════════════
with tab_settings:
    st.subheader("Settings & Environment")

    # Backend URL
    st.markdown("### Backend")
    new_backend = st.text_input(
        "Backend URL", value=st.session_state.backend_url, key="settings_backend_url"
    )
    if st.button("Apply URL"):
        st.session_state.backend_url = new_backend.rstrip("/")
        st.rerun()

    # Health check
    try:
        health = api_get("/health", timeout=5)
        st.success(f"✅ Backend healthy — {health.get('service', '')}")
    except Exception:
        st.error("❌ Backend is not reachable at the configured URL.")

    st.divider()

    # Config info from graph status (no secrets)
    st.markdown("### Configuration")
    try:
        gs = api_get("/graph/status", timeout=5)
        g_on  = gs.get("enabled", False)
        g_con = gs.get("connected", False)
    except Exception:
        g_on = g_con = False

    env_rows = [
        ("LLM provider",    "openai-compatible (mock if no key)"),
        ("Embedding model", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (local default)"),
        ("GraphRAG",        ("✅ Enabled & connected" if g_con else
                             "⚠️ Enabled but Neo4j unreachable" if g_on else
                             "❌ Disabled")),
        ("Vector store",    "ChromaDB"),
        ("Database",        "SQLite"),
        ("Auth",            "JWT / demo credentials"),
    ]
    for label, val in env_rows:
        c1, c2 = st.columns([0.3, 0.7])
        c1.markdown(f"**{label}**")
        c2.markdown(val)

    st.divider()
    st.markdown("### Environment checklist")
    checklist = [
        ("Backend reachable",         is_healthy),
        ("Documents uploaded",        bool(documents)),
        ("GraphRAG enabled",          g_on),
        ("Neo4j connected",           g_con),
    ]
    for label, ok in checklist:
        icon = "✅" if ok else "❌"
        st.markdown(f"{icon} {label}")

    st.caption(
        "API keys and passwords are not displayed here. "
        "Edit your `.env` file to change LLM or embedding credentials."
    )
