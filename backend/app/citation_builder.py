from __future__ import annotations

from app.vector_store import RetrievedChunk


def build_sources(chunks: list[RetrievedChunk], preview_chars: int = 420) -> list[dict[str, object]]:
    """Build API-safe source cards from retrieved chunks."""
    sources: list[dict[str, object]] = []
    for chunk in chunks:
        sources.append(
            {
                "file_name": chunk.file_name,
                "page": chunk.page,
                "chunk_id": chunk.chunk_id,
                "score": round(float(chunk.score), 4),
                "text_preview": preview_text(chunk.text, preview_chars),
                "vector_score": round(float(chunk.vector_score), 4),
                "keyword_score": round(float(chunk.keyword_score), 4),
                "retrieval_method": chunk.retrieval_method,
                "selection_reason": chunk.selection_reason,
            }
        )
    return sources


def preview_text(text: str, max_chars: int = 420) -> str:
    """Return compact text suitable for source cards and retrieval debug panels."""
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return f"{compact[: max_chars - 3].rstrip()}..."
