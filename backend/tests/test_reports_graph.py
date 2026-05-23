from __future__ import annotations

from app.chunker import TextChunk
from app.config import get_settings
from app.embeddings import HashingEmbedder
from app.graph_retriever import GraphRetriever
from app.graph_store import GraphStore
from app.rag_pipeline import RagPipeline
from app.report_generator import ReportGenerator
from app.reranker import SimpleReranker
from app.retriever import Retriever
from app.vector_store import LocalJsonVectorStore


def test_report_generator_mock_mode_is_grounded(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("VECTOR_STORE_BACKEND", "json")
    get_settings.cache_clear()
    settings = get_settings()
    embedder = HashingEmbedder()
    vector_store = LocalJsonVectorStore(tmp_path)
    chunks = [
        TextChunk(
            chunk_id="c1",
            document_id="d1",
            file_name="policy.md",
            page=1,
            text="Customers may request refunds within 30 days of purchase.",
        )
    ]
    vector_store.add_chunks(chunks, embedder.embed_documents([chunk.text for chunk in chunks]))
    pipeline = RagPipeline(
        settings=settings,
        retriever=Retriever(embedder, vector_store),
        reranker=SimpleReranker(),
    )

    report = ReportGenerator(pipeline).generate(
        topic="refund policy",
        document_ids=["d1"],
        style="Executive Summary",
        length="Short",
        output_format="Markdown",
    )

    assert "refund policy" in report["markdown"].lower()
    assert "policy.md" in report["markdown"]
    assert report["sources"]


def test_graphrag_disabled_fallback(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ENABLE_GRAPHRAG", "false")
    get_settings.cache_clear()
    settings = get_settings()
    graph_store = GraphStore(settings)
    vector_store = LocalJsonVectorStore(tmp_path)
    retriever = GraphRetriever(graph_store, vector_store)

    assert graph_store.status()["enabled"] is False
    assert retriever.retrieve("Who is connected?", top_k=3) == []

