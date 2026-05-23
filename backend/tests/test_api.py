from __future__ import annotations

import importlib

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch) -> TestClient:
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "vectors"))
    monkeypatch.setenv("SQLITE_DIR", str(tmp_path / "sqlite"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'sqlite' / 'app.db'}")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hash")
    monkeypatch.setenv("VECTOR_STORE_BACKEND", "json")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("CHUNK_SIZE", "260")
    monkeypatch.setenv("CHUNK_OVERLAP", "40")

    from app.config import get_settings
    from app.database import reset_database_caches

    get_settings.cache_clear()
    reset_database_caches()
    main = importlib.import_module("app.main")
    main = importlib.reload(main)
    main.reset_runtime_caches()

    with TestClient(main.app) as test_client:
        yield test_client


def test_upload_query_and_history_flow(client: TestClient) -> None:
    login_response = client.post("/auth/login", json={"username": "admin", "password": "admin123"})
    assert login_response.status_code == 200
    user_id = login_response.json()["user"]["id"]

    document_text = (
        "Refund Policy\n"
        "Customers may request a refund within 30 days of purchase. "
        "Approved refunds are returned to the original payment method."
    )
    upload_response = client.post(
        "/documents/upload",
        files=[("files", ("policy.txt", document_text.encode("utf-8"), "text/plain"))],
    )
    assert upload_response.status_code == 201
    uploaded = upload_response.json()["documents"]
    assert len(uploaded) == 1

    documents_response = client.get("/documents")
    assert documents_response.status_code == 200
    documents = documents_response.json()
    assert documents[0]["file_name"] == "policy.txt"

    query_response = client.post(
        "/chat/query",
        json={
            "question": "When can customers request a refund?",
            "top_k": 3,
            "use_reranking": True,
            "document_ids": [uploaded[0]["document_id"]],
            "search_mode": "hybrid",
            "response_language": "auto",
            "user_id": user_id,
        },
    )
    assert query_response.status_code == 200
    result = query_response.json()
    assert result["sources"]
    assert "policy.txt" in result["answer"]
    assert result["retrieval_debug"]["reranking_used"] is True
    assert result["retrieval_debug"]["search_mode"] == "hybrid"
    assert result["retrieval_debug"]["chunks"]
    assert result["sources"][0]["selection_reason"]
    assert result["sources"][0]["retrieval_method"] in {"hybrid", "vector", "keyword"}
    assert result["latency"]["total_latency_ms"] >= 0
    assert result["query_log_id"]
    assert result["detected_language"] == "english"

    history_response = client.get("/chat/history")
    assert history_response.status_code == 200
    history = history_response.json()
    assert history
    assert history[0]["question"] == "When can customers request a refund?"

    feedback_response = client.post(
        "/feedback",
        json={
            "query_log_id": result["query_log_id"],
            "question": "When can customers request a refund?",
            "answer": result["answer"],
            "feedback_value": "helpful",
            "comment": "Grounded answer.",
        },
    )
    assert feedback_response.status_code == 201
    assert client.get("/feedback/summary").json()["helpful"] == 1

    stats_response = client.get(f"/documents/{uploaded[0]['document_id']}/stats")
    assert stats_response.status_code == 200
    assert stats_response.json()["chunk_count"] >= 1

    reindex_response = client.post(f"/documents/{uploaded[0]['document_id']}/reindex")
    assert reindex_response.status_code == 200
    assert reindex_response.json()["chunk_count"] >= 1

    evaluation_response = client.post(
        "/evaluate/query",
        json={
            "question": "When can customers request a refund?",
            "expected_answer": "Customers may request a refund within 30 days of purchase.",
            "top_k": 3,
            "use_reranking": True,
            "document_ids": [uploaded[0]["document_id"]],
            "search_mode": "hybrid",
            "relevant_keywords": ["refund", "30 days"],
        },
    )
    assert evaluation_response.status_code == 200
    metrics = evaluation_response.json()["metrics"]
    assert "retrieval_precision_at_k" in metrics
    assert "citation_coverage" in metrics

    dataset_response = client.get("/evaluate/dataset")
    assert dataset_response.status_code == 200
    assert dataset_response.json()

    report_response = client.post(
        "/reports/generate",
        json={
            "topic": "refund policy",
            "document_ids": [uploaded[0]["document_id"]],
            "style": "Executive Summary",
            "length": "Short",
            "output_format": "Markdown",
        },
    )
    assert report_response.status_code == 200
    assert "refund policy" in report_response.json()["markdown"].lower()

    graph_status = client.get("/graph/status")
    assert graph_status.status_code == 200
    assert graph_status.json()["enabled"] is False

    admin_stats_response = client.get("/admin/stats")
    assert admin_stats_response.status_code == 200
    assert admin_stats_response.json()["total_questions_asked"] >= 1
