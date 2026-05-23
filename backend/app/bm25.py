"""Lightweight BM25 keyword retrieval over persisted document chunks."""

from __future__ import annotations

import math
import re
from collections import Counter

from app.vector_store import RetrievedChunk


TOKEN_RE = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)


class BM25Retriever:
    """In-memory BM25 index rebuilt from persisted chunks at query time."""

    def __init__(self, chunks: list[RetrievedChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = [chunk.clone() for chunk in chunks if chunk.text.strip()]
        self.k1 = k1
        self.b = b
        self.tokenized_chunks = [tokenize(chunk.text) for chunk in self.chunks]
        self.term_frequencies = [Counter(tokens) for tokens in self.tokenized_chunks]
        self.document_frequency = self._document_frequency()
        self.average_document_length = self._average_document_length()

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Return top BM25 matches normalized to the 0..1 score range."""
        query_terms = tokenize(query)
        if not query_terms or not self.chunks:
            return []

        raw_scores: list[float] = []
        for index, term_frequency in enumerate(self.term_frequencies):
            raw_scores.append(self._score_chunk(query_terms, term_frequency, index))

        max_score = max(raw_scores) if raw_scores else 0.0
        scored: list[RetrievedChunk] = []
        for chunk, raw_score in zip(self.chunks, raw_scores):
            if raw_score <= 0:
                continue
            normalized_score = raw_score / max_score if max_score > 0 else 0.0
            matched_terms = sorted(set(query_terms) & set(tokenize(chunk.text)))
            result = chunk.clone()
            result.score = round(normalized_score, 4)
            result.keyword_score = result.score
            result.retrieval_method = "keyword"
            result.metadata["bm25_raw_score"] = round(raw_score, 4)
            result.metadata["matched_terms"] = matched_terms[:12]
            if matched_terms:
                result.selection_reason = (
                    "Keyword match on: " + ", ".join(matched_terms[:6])
                )
            else:
                result.selection_reason = "Keyword score matched the query terms."
            scored.append(result)

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def _document_frequency(self) -> dict[str, int]:
        document_frequency: dict[str, int] = {}
        for tokens in self.tokenized_chunks:
            for token in set(tokens):
                document_frequency[token] = document_frequency.get(token, 0) + 1
        return document_frequency

    def _average_document_length(self) -> float:
        if not self.tokenized_chunks:
            return 0.0
        return sum(len(tokens) for tokens in self.tokenized_chunks) / len(self.tokenized_chunks)

    def _score_chunk(
        self,
        query_terms: list[str],
        term_frequency: Counter[str],
        chunk_index: int,
    ) -> float:
        score = 0.0
        document_count = len(self.chunks)
        document_length = len(self.tokenized_chunks[chunk_index])
        avg_length = self.average_document_length or 1.0

        for term in query_terms:
            if term not in term_frequency:
                continue
            df = self.document_frequency.get(term, 0)
            idf = math.log(1 + ((document_count - df + 0.5) / (df + 0.5)))
            frequency = term_frequency[term]
            denominator = frequency + self.k1 * (
                1 - self.b + self.b * (document_length / avg_length)
            )
            score += idf * ((frequency * (self.k1 + 1)) / denominator)
        return score


def tokenize(text: str) -> list[str]:
    """Tokenize text for keyword retrieval."""
    return [token.lower() for token in TOKEN_RE.findall(text) if len(token) > 2]
