from __future__ import annotations

from typing import Literal

from app.bm25 import BM25Retriever
from app.embeddings import Embedder
from app.language_utils import normalize_for_retrieval
from app.vector_store import ChromaVectorStore, LocalJsonVectorStore, RetrievedChunk

SearchMode = Literal["hybrid", "vector", "keyword", "graph", "hybrid_graph"]


class Retriever:
    """Coordinates semantic vector search, BM25 keyword search, and hybrid merging."""

    def __init__(self, embedder: Embedder, vector_store: ChromaVectorStore | LocalJsonVectorStore) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.last_debug: dict[str, int | str] = {}

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        document_ids: list[str] | None = None,
        search_mode: SearchMode = "hybrid",
    ) -> list[RetrievedChunk]:
        if not question.strip():
            return []

        search_mode = search_mode if search_mode in {"hybrid", "vector", "keyword"} else "hybrid"
        normalized_question = normalize_for_retrieval(question)
        candidate_k = max(top_k * 3, top_k)
        vector_results: list[RetrievedChunk] = []
        keyword_results: list[RetrievedChunk] = []

        if search_mode in {"hybrid", "vector"}:
            query_embedding = self.embedder.embed_query(normalized_question)
            vector_results = self.vector_store.similarity_search(
                query_embedding=query_embedding,
                top_k=candidate_k,
                document_ids=document_ids or [],
            )

        if search_mode in {"hybrid", "keyword"}:
            stored_chunks = self.vector_store.list_chunks(document_ids=document_ids or [])
            keyword_results = BM25Retriever(stored_chunks).search(normalized_question, candidate_k)

        if search_mode == "vector":
            self.last_debug = {
                "search_mode": search_mode,
                "vector_candidates": len(vector_results),
                "keyword_candidates": 0,
            }
            return _finalize_single_mode(vector_results, top_k)
        if search_mode == "keyword":
            self.last_debug = {
                "search_mode": search_mode,
                "vector_candidates": 0,
                "keyword_candidates": len(keyword_results),
            }
            return _finalize_single_mode(keyword_results, top_k)

        self.last_debug = {
            "search_mode": search_mode,
            "vector_candidates": len(vector_results),
            "keyword_candidates": len(keyword_results),
        }
        return merge_hybrid_results(
            vector_results=vector_results,
            keyword_results=keyword_results,
            top_k=top_k,
        )


def _finalize_single_mode(chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
    finalized: list[RetrievedChunk] = []
    for rank, chunk in enumerate(chunks[:top_k], start=1):
        result = chunk.clone()
        result.metadata["hybrid_rank"] = rank
        if result.retrieval_method == "vector":
            result.vector_score = result.score
            result.selection_reason = result.selection_reason or "Selected by vector similarity."
        if result.retrieval_method == "keyword":
            result.keyword_score = result.score
            result.selection_reason = result.selection_reason or "Selected by BM25 keyword relevance."
        finalized.append(result)
    return finalized


def merge_hybrid_results(
    vector_results: list[RetrievedChunk],
    keyword_results: list[RetrievedChunk],
    top_k: int,
    vector_weight: float = 0.65,
    keyword_weight: float = 0.35,
) -> list[RetrievedChunk]:
    """Merge vector and BM25 results with explainable component scores."""
    merged: dict[str, RetrievedChunk] = {}

    for rank, chunk in enumerate(vector_results, start=1):
        result = merged.setdefault(chunk.chunk_id, chunk.clone())
        result.vector_score = max(result.vector_score, chunk.score)
        result.metadata["vector_rank"] = rank
        result.metadata["vector_score"] = round(result.vector_score, 4)

    for rank, chunk in enumerate(keyword_results, start=1):
        result = merged.setdefault(chunk.chunk_id, chunk.clone())
        result.keyword_score = max(result.keyword_score, chunk.score)
        result.metadata["keyword_rank"] = rank
        result.metadata["keyword_score"] = round(result.keyword_score, 4)
        if chunk.metadata.get("matched_terms"):
            result.metadata["matched_terms"] = chunk.metadata["matched_terms"]

    finalized: list[RetrievedChunk] = []
    for result in merged.values():
        has_vector = "vector_rank" in result.metadata
        has_keyword = "keyword_rank" in result.metadata
        result.score = round(
            (vector_weight * result.vector_score) + (keyword_weight * result.keyword_score),
            4,
        )
        if has_vector and has_keyword:
            result.retrieval_method = "hybrid"
            matched_terms = result.metadata.get("matched_terms", [])
            keyword_reason = (
                f" and keyword overlap on {', '.join(matched_terms[:5])}"
                if matched_terms
                else " and BM25 keyword relevance"
            )
            result.selection_reason = (
                f"Selected by both semantic similarity ({result.vector_score:.3f})"
                f"{keyword_reason} ({result.keyword_score:.3f})."
            )
        elif has_vector:
            result.retrieval_method = "vector"
            result.selection_reason = (
                f"Selected by semantic similarity only (score {result.vector_score:.3f})."
            )
        else:
            result.retrieval_method = "keyword"
            matched_terms = result.metadata.get("matched_terms", [])
            result.selection_reason = (
                "Selected by BM25 keyword match"
                + (f" on {', '.join(matched_terms[:5])}." if matched_terms else ".")
            )
        result.metadata["hybrid_score"] = result.score
        finalized.append(result)

    finalized.sort(key=lambda item: item.score, reverse=True)
    for rank, result in enumerate(finalized[:top_k], start=1):
        result.metadata["hybrid_rank"] = rank
    return finalized[:top_k]
