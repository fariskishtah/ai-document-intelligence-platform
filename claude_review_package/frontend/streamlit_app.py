from __future__ import annotations

import csv
import io
import json
import os
from typing import Any

import requests
import streamlit as st


BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="AI Document Intelligence Platform",
    page_icon=":material/article:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.25rem; }
    [data-testid="stSidebar"] { border-right: 1px solid rgba(49, 51, 63, 0.16); }
    .kpi {
        border: 1px solid rgba(49, 51, 63, 0.16);
        border-radius: 8px;
        padding: 0.75rem;
        background: #ffffff;
    }
    .kpi-label { color: #5f6368; font-size: 0.78rem; }
    .kpi-value { font-size: 1.35rem; font-weight: 700; }
    .confidence {
        display: inline-flex;
        border-radius: 999px;
        padding: 0.18rem 0.6rem;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0;
    }
    .confidence-high { background: #d8f3dc; color: #1b4332; }
    .confidence-medium { background: #fff3bf; color: #7c5c00; }
    .confidence-low { background: #ffe3e3; color: #9d0208; }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_get(path: str) -> Any:
    response = requests.get(f"{BACKEND_URL}{path}", timeout=60)
    response.raise_for_status()
    return response.json()


def api_post(path: str, payload: dict[str, Any]) -> Any:
    response = requests.post(f"{BACKEND_URL}{path}", json=payload, timeout=180)
    response.raise_for_status()
    return response.json()


def api_post_bytes(path: str, payload: dict[str, Any]) -> bytes:
    response = requests.post(f"{BACKEND_URL}{path}", json=payload, timeout=180)
    response.raise_for_status()
    return response.content


def api_delete(path: str) -> Any:
    response = requests.delete(f"{BACKEND_URL}{path}", timeout=60)
    response.raise_for_status()
    return response.json()


def load_documents() -> list[dict[str, Any]]:
    try:
        return api_get("/documents")
    except requests.RequestException:
        return []


def confidence_badge(confidence: str) -> None:
    level = confidence.lower()
    st.markdown(
        f'<span class="confidence confidence-{level}">{level.upper()} CONFIDENCE</span>',
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: Any) -> None:
    st.markdown(
        f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        st.info("No sources returned.")
        return
    for index, source in enumerate(sources, start=1):
        score = float(source.get("score", 0))
        title = f"{index}. {source.get('file_name')} | page {source.get('page')} | score {score:.3f}"
        with st.expander(title):
            st.caption(
                f"Chunk: {source.get('chunk_id')} | Method: {source.get('retrieval_method')} | "
                f"Vector: {float(source.get('vector_score', 0)):.3f} | "
                f"Keyword: {float(source.get('keyword_score', 0)):.3f}"
            )
            if source.get("selection_reason"):
                st.info(source["selection_reason"])
            st.write(source.get("text_preview", ""))


def render_retrieval_debug(debug: dict[str, Any]) -> None:
    chunks = debug.get("chunks", [])
    summary = {key: value for key, value in debug.items() if key != "chunks"}
    st.json(summary)
    if chunks:
        st.dataframe(
            [
                {
                    "rank": item.get("rank"),
                    "method": item.get("retrieval_method"),
                    "file": item.get("file_name"),
                    "page": item.get("page"),
                    "final": item.get("final_score"),
                    "vector": item.get("vector_score"),
                    "keyword": item.get("keyword_score"),
                    "reason": item.get("selection_reason"),
                }
                for item in chunks
            ],
            use_container_width=True,
            hide_index=True,
        )


def login_screen() -> None:
    st.title("AI Document Intelligence Platform")
    st.subheader("Sign in")
    with st.form("login-form"):
        username = st.text_input("Username", value=os.getenv("DEMO_USERNAME", "admin"))
        password = st.text_input("Password", value=os.getenv("DEMO_PASSWORD", "admin123"), type="password")
        submitted = st.form_submit_button("Login", type="primary")
    if submitted:
        try:
            result = api_post("/auth/login", {"username": username, "password": password})
            st.session_state.user = result["user"]
            st.rerun()
        except requests.RequestException:
            st.error("Invalid credentials or backend unavailable.")


def export_messages_json() -> str:
    return json.dumps(st.session_state.get("messages", []), ensure_ascii=False, indent=2)


def export_messages_csv() -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=["role", "content", "answer", "confidence"])
    writer.writeheader()
    for message in st.session_state.get("messages", []):
        writer.writerow(
            {
                "role": message.get("role", ""),
                "content": message.get("content", ""),
                "answer": message.get("answer", ""),
                "confidence": message.get("confidence", ""),
            }
        )
    return buffer.getvalue()


if "user" not in st.session_state:
    st.session_state.user = None
if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.user:
    login_screen()
    st.stop()

documents = load_documents()
document_options = {
    f"{doc['file_name']} ({doc['chunk_count']} chunks)": doc["document_id"]
    for doc in documents
}

with st.sidebar:
    st.title("AI Document Intelligence Platform")
    st.caption(f"Signed in as {st.session_state.user['username']} ({st.session_state.user['role']})")
    if st.button("Logout", use_container_width=True):
        st.session_state.user = None
        st.session_state.messages = []
        st.rerun()

    st.divider()
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )
    if st.button("Upload", use_container_width=True, disabled=not uploaded_files):
        files = [
            (
                "files",
                (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    uploaded_file.type or "application/octet-stream",
                ),
            )
            for uploaded_file in uploaded_files
        ]
        try:
            response = requests.post(f"{BACKEND_URL}/documents/upload", files=files, timeout=240)
            response.raise_for_status()
            st.success("Upload complete.")
            st.rerun()
        except requests.RequestException as exc:
            st.error(f"Upload failed: {exc}")

    st.divider()
    selected_labels = st.multiselect(
        "Selected documents",
        options=list(document_options.keys()),
        default=list(document_options.keys()),
    )
    selected_document_ids = [document_options[label] for label in selected_labels]
    top_k = st.slider("Top K", 1, 20, 5)
    search_mode = st.selectbox("Search mode", ["hybrid", "vector", "keyword", "graph", "hybrid_graph"])
    response_language = st.selectbox("Response language", ["auto", "arabic", "english"])
    use_reranking = st.toggle("Reranking", value=True)
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

tab_chat, tab_docs, tab_reports, tab_eval, tab_graph, tab_admin = st.tabs(
    ["Chat", "Documents", "Reports", "Evaluation", "GraphRAG", "Admin Dashboard"]
)

with tab_chat:
    left, right = st.columns([0.72, 0.28])
    with right:
        st.download_button("Export chat JSON", export_messages_json(), "chat_history.json", "application/json")
        st.download_button("Export chat CSV", export_messages_csv(), "chat_history.csv", "text/csv")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.write(message["content"])
            else:
                st.write(message["answer"])
                confidence_badge(message.get("confidence", "low"))
                metrics = message.get("latency", {})
                st.caption(
                    f"Mode: {message.get('search_mode')} | Sources: {len(message.get('sources', []))} | "
                    f"Retrieval: {metrics.get('retrieval_latency_ms', 0)} ms | "
                    f"Generation: {metrics.get('generation_latency_ms', 0)} ms | "
                    f"Total: {metrics.get('total_latency_ms', 0)} ms | "
                    f"Language: {message.get('detected_language')} | "
                    f"GraphRAG: {message.get('graphrag_used')}"
                )
                render_sources(message.get("sources", []))
                with st.expander("Retrieval debug"):
                    render_retrieval_debug(message.get("retrieval_debug", {}))
                with st.expander("Feedback"):
                    comment = st.text_input("Optional comment", key=f"comment-{message.get('query_log_id')}")
                    cols = st.columns(2)
                    if cols[0].button("Helpful", key=f"helpful-{message.get('query_log_id')}"):
                        api_post(
                            "/feedback",
                            {
                                "query_log_id": message.get("query_log_id"),
                                "question": message.get("question", ""),
                                "answer": message.get("answer", ""),
                                "feedback_value": "helpful",
                                "comment": comment,
                            },
                        )
                        st.success("Feedback saved.")
                    if cols[1].button("Not helpful", key=f"not-helpful-{message.get('query_log_id')}"):
                        api_post(
                            "/feedback",
                            {
                                "query_log_id": message.get("query_log_id"),
                                "question": message.get("question", ""),
                                "answer": message.get("answer", ""),
                                "feedback_value": "not_helpful",
                                "comment": comment,
                            },
                        )
                        st.success("Feedback saved.")

    question = st.chat_input("Ask a question about your selected documents")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.spinner("Retrieving evidence and generating answer..."):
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
                        "user_id": st.session_state.user["id"],
                    },
                )
                result["role"] = "assistant"
                result["question"] = question
                st.session_state.messages.append(result)
                st.rerun()
            except requests.RequestException as exc:
                st.error(f"Query failed: {exc}")

with tab_docs:
    st.subheader("Document Management")
    if documents:
        st.dataframe(documents, use_container_width=True, hide_index=True)
        for doc in documents:
            with st.expander(f"{doc['file_name']} | {doc['document_id']}"):
                st.json(doc)
                stats_cols = st.columns(3)
                if stats_cols[0].button("Refresh stats", key=f"stats-{doc['document_id']}"):
                    st.json(api_get(f"/documents/{doc['document_id']}/stats"))
                if stats_cols[1].button("Re-index", key=f"reindex-{doc['document_id']}"):
                    api_post(f"/documents/{doc['document_id']}/reindex", {})
                    st.success("Document re-indexed.")
                    st.rerun()
                if stats_cols[2].button("Delete", key=f"delete-{doc['document_id']}"):
                    api_delete(f"/documents/{doc['document_id']}")
                    st.success("Document deleted.")
                    st.rerun()
    else:
        st.info("No documents uploaded.")

with tab_reports:
    st.subheader("AI Report Generator")
    report_topic = st.text_input("Report topic")
    style = st.selectbox("Report style", ["Executive Summary", "Technical Report", "Academic Summary", "Business Memo"])
    length = st.selectbox("Report length", ["Short", "Medium", "Detailed"], index=1)
    output_format = st.selectbox("Output format", ["Markdown", "JSON", "PDF"])
    if st.button("Generate report", type="primary", disabled=not report_topic):
        with st.spinner("Planning, retrieving, drafting, and verifying report..."):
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
    report = st.session_state.get("last_report")
    if report:
        st.markdown(report["markdown"])
        st.download_button("Download Markdown", report["markdown"], "report.md", "text/markdown")
        st.download_button(
            "Download JSON",
            json.dumps(report["json_report"], ensure_ascii=False, indent=2),
            "report.json",
            "application/json",
        )
        try:
            pdf_bytes = api_post_bytes(
                "/reports/export/pdf",
                {"title": report["title"], "markdown": report["markdown"], "sources": report["sources"]},
            )
            st.download_button("Download PDF", pdf_bytes, "report.pdf", "application/pdf")
        except requests.RequestException:
            st.info("PDF export is unavailable. Markdown and JSON exports are ready.")

with tab_eval:
    st.subheader("Evaluation")
    dataset = []
    try:
        dataset = api_get("/evaluate/dataset")
    except requests.RequestException:
        pass
    selected_case: dict[str, Any] | None = None
    if dataset:
        labels = ["Custom"] + [f"{item['id']} | {item['question']}" for item in dataset]
        choice = st.selectbox("Evaluation dataset", labels)
        if choice != "Custom":
            selected_case = dataset[labels.index(choice) - 1]
    eval_question = st.text_area("Test question", value=selected_case.get("question", "") if selected_case else "")
    expected = st.text_area("Expected answer", value=selected_case.get("expected_answer", "") if selected_case else "")
    if st.button("Run evaluation", type="primary"):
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
                "relevant_keywords": selected_case.get("relevant_keywords", []) if selected_case else [],
            },
        )
        cols = st.columns(len(result["metrics"]))
        for index, (name, value) in enumerate(result["metrics"].items()):
            cols[index].metric(name.replace("_", " ").title(), f"{value:.2f}")
        st.write(result["answer"])
        render_sources(result.get("sources", []))
        with st.expander("Retrieval debug"):
            render_retrieval_debug(result.get("retrieval_debug", {}))

with tab_graph:
    st.subheader("GraphRAG")
    status = api_get("/graph/status")
    if not status["enabled"] or not status["connected"]:
        st.info(status["message"])
    else:
        st.success(status["message"])
    if selected_document_ids:
        graph_doc_id = st.selectbox("Document", selected_document_ids)
        cols = st.columns(3)
        if cols[0].button("Build graph"):
            st.json(api_post(f"/graph/build/{graph_doc_id}", {}))
        if cols[1].button("Show entities"):
            st.session_state.graph_entities = api_get(f"/graph/entities/{graph_doc_id}")
        if cols[2].button("Show relationships"):
            st.session_state.graph_relationships = api_get(f"/graph/relationships/{graph_doc_id}")
        entities = st.session_state.get("graph_entities", [])
        relationships = st.session_state.get("graph_relationships", [])
        if entities:
            st.dataframe(entities, use_container_width=True, hide_index=True)
        if relationships:
            st.dataframe(relationships, use_container_width=True, hide_index=True)
            dot_lines = ["digraph G {"]
            for row in relationships[:30]:
                dot_lines.append(f'"{row["subject"]}" -> "{row["object"]}" [label="{row["relation"]}"];')
            dot_lines.append("}")
            st.graphviz_chart("\n".join(dot_lines))

with tab_admin:
    st.subheader("Admin Dashboard")
    if st.session_state.user["role"] != "admin":
        st.warning("Admin dashboard requires an admin user.")
    else:
        stats = api_get("/admin/stats")
        kpi_cols = st.columns(5)
        kpi_items = list(stats.items())
        for index, (label, value) in enumerate(kpi_items):
            with kpi_cols[index % 5]:
                kpi_card(label.replace("_", " ").title(), value)
        st.divider()
        analytics = api_get("/admin/analytics")
        chart_cols = st.columns(4)
        chart_cols[0].bar_chart(analytics.get("questions_over_time", {}))
        chart_cols[1].bar_chart(analytics.get("confidence_distribution", {}))
        chart_cols[2].bar_chart(analytics.get("search_mode_usage", {}))
        chart_cols[3].bar_chart(analytics.get("feedback_distribution", {}))
        table_cols = st.columns(2)
        with table_cols[0]:
            st.subheader("Recent Questions")
            st.dataframe(api_get("/admin/recent-questions"), use_container_width=True, hide_index=True)
            st.subheader("Lowest Confidence Answers")
            st.dataframe(analytics.get("lowest_confidence_answers", []), use_container_width=True, hide_index=True)
            st.subheader("Most Common Matched Terms")
            st.dataframe(analytics.get("most_common_matched_terms", []), use_container_width=True, hide_index=True)
        with table_cols[1]:
            st.subheader("Recent Documents")
            st.dataframe(api_get("/admin/recent-documents"), use_container_width=True, hide_index=True)
            st.subheader("Most Used Documents")
            st.dataframe(analytics.get("most_used_documents", []), use_container_width=True, hide_index=True)
            st.subheader("Feedback Summary")
            st.json(api_get("/admin/feedback-summary"))

