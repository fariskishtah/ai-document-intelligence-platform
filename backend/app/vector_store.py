from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.chunker import TextChunk
from app.config import Settings


logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """A chunk returned by vector, keyword, or hybrid retrieval."""

    chunk_id: str
    document_id: str
    file_name: str
    page: int
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    vector_score: float = 0.0
    keyword_score: float = 0.0
    retrieval_method: str = "vector"
    selection_reason: str = ""

    def clone(self) -> "RetrievedChunk":
        """Return a detached copy so reranking can mutate scores safely."""
        return RetrievedChunk(
            chunk_id=self.chunk_id,
            document_id=self.document_id,
            file_name=self.file_name,
            page=self.page,
            text=self.text,
            score=self.score,
            metadata=dict(self.metadata),
            vector_score=self.vector_score,
            keyword_score=self.keyword_score,
            retrieval_method=self.retrieval_method,
            selection_reason=self.selection_reason,
        )


class ChromaVectorStore:
    """Persistent ChromaDB-backed vector store."""

    def __init__(self, persist_dir: Path, collection_name: str) -> None:
        os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        self.collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            metadatas=[chunk.metadata() for chunk in chunks],
            embeddings=embeddings,
        )

    def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        available_count = self.collection.count()
        if available_count == 0:
            return []
        n_results = min(top_k, available_count)
        where = {"document_id": {"$in": document_ids}} if document_ids else None
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        chunks: list[RetrievedChunk] = []
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        ids = results.get("ids", [[]])[0]

        for chunk_id, document, metadata, distance in zip(ids, documents, metadatas, distances):
            score = max(0.0, min(1.0, 1.0 - float(distance)))
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(metadata.get("chunk_id") or chunk_id),
                    document_id=str(metadata.get("document_id", "")),
                    file_name=str(metadata.get("file_name", "")),
                    page=int(metadata.get("page", 1)),
                    text=document or "",
                    score=score,
                    metadata=dict(metadata),
                    vector_score=score,
                    retrieval_method="vector",
                    selection_reason="High semantic similarity to the question.",
                )
            )
        return chunks

    def delete_document(self, document_id: str) -> None:
        self.collection.delete(where={"document_id": document_id})

    def list_chunks(self, document_ids: list[str] | None = None) -> list[RetrievedChunk]:
        """Return persisted chunks for keyword search and diagnostics."""
        where = {"document_id": {"$in": document_ids}} if document_ids else None
        results = self.collection.get(where=where, include=["documents", "metadatas"])
        chunks: list[RetrievedChunk] = []
        documents = results.get("documents", [])
        metadatas = results.get("metadatas", [])
        ids = results.get("ids", [])
        for chunk_id, document, metadata in zip(ids, documents, metadatas):
            metadata = metadata or {}
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(metadata.get("chunk_id") or chunk_id),
                    document_id=str(metadata.get("document_id", "")),
                    file_name=str(metadata.get("file_name", "")),
                    page=int(metadata.get("page", 1)),
                    text=document or "",
                    score=0.0,
                    metadata=dict(metadata),
                    retrieval_method="stored",
                )
            )
        return chunks


class LocalJsonVectorStore:
    """Small cosine-search fallback for tests and local demos without Chroma installed."""

    def __init__(self, persist_dir: Path) -> None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        self.path = persist_dir / "fallback_vector_store.json"
        self.rows: list[dict[str, Any]] = self._load()

    def _load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []

    def _save(self) -> None:
        self.path.write_text(json.dumps(self.rows, ensure_ascii=True), encoding="utf-8")

    def add_chunks(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> None:
        existing_ids = {chunk.chunk_id for chunk in chunks}
        self.rows = [row for row in self.rows if row["id"] not in existing_ids]
        for chunk, embedding in zip(chunks, embeddings):
            self.rows.append(
                {
                    "id": chunk.chunk_id,
                    "text": chunk.text,
                    "metadata": chunk.metadata(),
                    "embedding": embedding,
                }
            )
        self._save()

    def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        allowed_ids = set(document_ids or [])
        scored: list[RetrievedChunk] = []
        for row in self.rows:
            metadata = row["metadata"]
            if allowed_ids and metadata.get("document_id") not in allowed_ids:
                continue
            score = _cosine_similarity(query_embedding, row["embedding"])
            scored.append(
                RetrievedChunk(
                    chunk_id=row["id"],
                    document_id=metadata.get("document_id", ""),
                    file_name=metadata.get("file_name", ""),
                    page=int(metadata.get("page", 1)),
                    text=row["text"],
                    score=score,
                    metadata=metadata,
                    vector_score=score,
                    retrieval_method="vector",
                    selection_reason="High semantic similarity to the question.",
                )
            )
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def delete_document(self, document_id: str) -> None:
        self.rows = [
            row for row in self.rows if row.get("metadata", {}).get("document_id") != document_id
        ]
        self._save()

    def list_chunks(self, document_ids: list[str] | None = None) -> list[RetrievedChunk]:
        allowed_ids = set(document_ids or [])
        chunks: list[RetrievedChunk] = []
        for row in self.rows:
            metadata = row.get("metadata", {})
            if allowed_ids and metadata.get("document_id") not in allowed_ids:
                continue
            chunks.append(
                RetrievedChunk(
                    chunk_id=row["id"],
                    document_id=metadata.get("document_id", ""),
                    file_name=metadata.get("file_name", ""),
                    page=int(metadata.get("page", 1)),
                    text=row.get("text", ""),
                    score=0.0,
                    metadata=dict(metadata),
                    retrieval_method="stored",
                )
            )
        return chunks


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return max(0.0, min(1.0, dot / (left_norm * right_norm)))


def get_vector_store(settings: Settings) -> ChromaVectorStore | LocalJsonVectorStore:
    if settings.vector_store_backend == "json":
        return LocalJsonVectorStore(settings.chroma_dir)

    try:
        return ChromaVectorStore(
            persist_dir=settings.chroma_dir,
            collection_name=settings.chroma_collection,
        )
    except ImportError:
        logger.warning("chromadb is not installed; using JSON vector-store fallback.")
        return LocalJsonVectorStore(settings.chroma_dir)
