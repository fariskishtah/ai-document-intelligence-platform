"""Graph-enhanced retrieval utilities."""

from __future__ import annotations

from app.graph_store import GraphStore
from app.vector_store import ChromaVectorStore, LocalJsonVectorStore, RetrievedChunk


class GraphRetriever:
    """Retrieve chunks connected to entities found in the user question."""

    def __init__(self, graph_store: GraphStore, vector_store: ChromaVectorStore | LocalJsonVectorStore) -> None:
        self.graph_store = graph_store
        self.vector_store = vector_store

    def retrieve(
        self,
        question: str,
        document_ids: list[str] | None = None,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        graph_rows = self.graph_store.query_related_chunks(
            question=question,
            document_ids=document_ids or [],
            top_k=top_k,
        )
        if not graph_rows:
            return []

        chunk_ids = {str(row["chunk_id"]): float(row.get("matches", 1)) for row in graph_rows}
        stored_chunks = self.vector_store.list_chunks(document_ids=document_ids or [])
        max_matches = max(chunk_ids.values()) if chunk_ids else 1.0
        results: list[RetrievedChunk] = []
        for chunk in stored_chunks:
            if chunk.chunk_id not in chunk_ids:
                continue
            result = chunk.clone()
            result.score = chunk_ids[chunk.chunk_id] / max_matches
            result.retrieval_method = "graph"
            result.metadata["graph_score"] = round(result.score, 4)
            result.selection_reason = "Selected from graph neighbors connected to question entities."
            results.append(result)
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:top_k]

