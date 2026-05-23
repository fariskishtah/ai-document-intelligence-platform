from __future__ import annotations

from app.chunker import TextChunk
from app.embeddings import HashingEmbedder
from app.retriever import Retriever
from app.vector_store import LocalJsonVectorStore


def test_retrieval_ranks_relevant_chunks_and_supports_document_filter(tmp_path) -> None:
    chunks = [
        TextChunk(
            chunk_id="refund-1",
            document_id="doc-refund",
            file_name="refunds.txt",
            page=1,
            text="The refund policy allows customers to request a refund within 30 days.",
        ),
        TextChunk(
            chunk_id="security-1",
            document_id="doc-security",
            file_name="security.txt",
            page=1,
            text="The security policy requires encryption at rest and access reviews.",
        ),
    ]
    embedder = HashingEmbedder()
    vector_store = LocalJsonVectorStore(tmp_path)
    vector_store.add_chunks(chunks, embedder.embed_documents([chunk.text for chunk in chunks]))

    retriever = Retriever(embedder=embedder, vector_store=vector_store)

    refund_results = retriever.retrieve(
        "How long do customers have to request a refund?",
        top_k=2,
        search_mode="hybrid",
    )
    assert refund_results[0].document_id == "doc-refund"
    assert refund_results[0].score > 0
    assert refund_results[0].retrieval_method in {"hybrid", "vector", "keyword"}
    assert refund_results[0].selection_reason

    filtered_results = retriever.retrieve(
        "What security controls are required?",
        top_k=2,
        document_ids=["doc-security"],
        search_mode="keyword",
    )
    assert filtered_results
    assert all(result.document_id == "doc-security" for result in filtered_results)
    assert filtered_results[0].keyword_score > 0


def test_hybrid_retrieval_merges_keyword_and_vector_scores(tmp_path) -> None:
    chunks = [
        TextChunk(
            chunk_id="alpha",
            document_id="doc-a",
            file_name="alpha.txt",
            page=1,
            text="Enterprise support includes SOC2 controls and quarterly access reviews.",
        ),
        TextChunk(
            chunk_id="beta",
            document_id="doc-b",
            file_name="beta.txt",
            page=1,
            text="Catering menus include vegetarian options and seasonal desserts.",
        ),
    ]
    embedder = HashingEmbedder()
    vector_store = LocalJsonVectorStore(tmp_path)
    vector_store.add_chunks(chunks, embedder.embed_documents([chunk.text for chunk in chunks]))

    retriever = Retriever(embedder=embedder, vector_store=vector_store)
    results = retriever.retrieve("Which SOC2 controls require access reviews?", top_k=2)

    assert results[0].chunk_id == "alpha"
    assert results[0].vector_score > 0
    assert results[0].keyword_score > 0
    assert results[0].retrieval_method == "hybrid"
