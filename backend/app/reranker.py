from __future__ import annotations

import re

from app.vector_store import RetrievedChunk


TOKEN_RE = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)


class SimpleReranker:
    """Replaceable reranker combining vector score with lexical overlap."""

    def rerank(self, question: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        question_tokens = set(_tokens(question))
        if not question_tokens:
            return chunks[:top_k]

        for chunk in chunks:
            chunk_tokens = set(_tokens(chunk.text))
            overlap = len(question_tokens & chunk_tokens) / max(len(question_tokens), 1)
            chunk.metadata["initial_score"] = chunk.score
            chunk.metadata["keyword_overlap"] = overlap
            chunk.metadata["reranker"] = "weighted_score_plus_keyword_overlap"
            chunk.score = round((0.75 * chunk.score) + (0.25 * overlap), 4)
            chunk.selection_reason = (
                f"{chunk.selection_reason} Reranked with {overlap:.3f} query-term overlap."
            ).strip()

        return sorted(chunks, key=lambda item: item.score, reverse=True)[:top_k]


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text) if len(token) > 2]
