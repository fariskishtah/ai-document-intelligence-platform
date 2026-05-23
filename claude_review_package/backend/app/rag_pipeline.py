from __future__ import annotations

import logging
import re
import time

import httpx

from app.citation_builder import build_sources, preview_text
from app.config import Settings
from app.graph_retriever import GraphRetriever
from app.language_utils import detect_language, dominant_language
from app.reranker import SimpleReranker
from app.retriever import Retriever, SearchMode, merge_hybrid_results
from app.vector_store import RetrievedChunk


logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a document-grounded assistant. Answer only using the provided context. "
    "If the answer is not in the documents, say that the documents do not contain enough information. "
    "Always cite sources using [file name, page number]."
)


class OpenAICompatibleChatClient:
    """Minimal OpenAI-compatible chat-completions client."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def complete(self, question: str, chunks: list[RetrievedChunk], response_language: str = "auto") -> str:
        headers = {"Content-Type": "application/json"}
        if self.settings.llm_api_key:
            headers["Authorization"] = f"Bearer {self.settings.llm_api_key}"

        response = httpx.post(
            f"{self.settings.llm_base_url.rstrip('/')}/chat/completions",
            headers=headers,
            json={
                "model": self.settings.llm_model,
                "temperature": self.settings.llm_temperature,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Question:\n{question}\n\n"
                            f"Context:\n{format_context(chunks)}\n\n"
                            f"Response language: {response_language}.\n"
                            "Write a concise, complete answer. Cite every factual claim."
                        ),
                    },
                ],
            },
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
        return payload["choices"][0]["message"]["content"].strip()


class RagPipeline:
    """End-to-end RAG orchestration for retrieval, reranking, generation, and debug output."""

    def __init__(
        self,
        settings: Settings,
        retriever: Retriever,
        reranker: SimpleReranker,
        graph_retriever: GraphRetriever | None = None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.reranker = reranker
        self.graph_retriever = graph_retriever
        self.chat_client = OpenAICompatibleChatClient(settings)

    def answer_question(
        self,
        question: str,
        top_k: int = 5,
        use_reranking: bool = True,
        document_ids: list[str] | None = None,
        search_mode: SearchMode = "hybrid",
        response_language: str = "auto",
    ) -> dict[str, object]:
        total_start = time.perf_counter()
        retrieval_start = time.perf_counter()
        retrieved_chunks = self.retrieve_context(
            question=question,
            top_k=top_k,
            document_ids=document_ids or [],
            search_mode=search_mode,
            use_reranking=use_reranking,
        )
        retrieval_latency_ms = (time.perf_counter() - retrieval_start) * 1000
        reranking_used = False
        chunks = retrieved_chunks
        if use_reranking and retrieved_chunks and not _already_reranked(retrieved_chunks):
            reranking_used = True

        language = dominant_language(question, response_language)
        generation_start = time.perf_counter()
        answer = self._generate_answer(question, chunks, language)
        generation_latency_ms = (time.perf_counter() - generation_start) * 1000
        total_latency_ms = (time.perf_counter() - total_start) * 1000
        confidence = calculate_confidence(chunks)
        graph_used = any(chunk.retrieval_method in {"graph", "hybrid_graph"} for chunk in chunks)

        return {
            "answer": answer,
            "sources": build_sources(chunks),
            "confidence": confidence,
            "retrieval_debug": {
                "top_k": top_k,
                "retrieved_chunks": len(chunks),
                "reranking_used": use_reranking and bool(retrieved_chunks),
                "document_filter_count": len(document_ids or []),
                "search_mode": search_mode,
                "vector_candidates": self.retriever.last_debug.get("vector_candidates", 0),
                "keyword_candidates": self.retriever.last_debug.get("keyword_candidates", 0),
                "graph_candidates": len([chunk for chunk in chunks if chunk.retrieval_method in {"graph", "hybrid_graph"}]),
                "graphrag_used": graph_used,
                "chunks": build_retrieval_debug(chunks),
            },
            "latency": {
                "retrieval_latency_ms": round(retrieval_latency_ms, 2),
                "generation_latency_ms": round(generation_latency_ms, 2),
                "total_latency_ms": round(total_latency_ms, 2),
            },
            "search_mode": search_mode,
            "detected_language": detect_language(question),
            "response_language": language,
            "graphrag_used": graph_used,
        }

    def retrieve_context(
        self,
        question: str,
        top_k: int,
        document_ids: list[str] | None,
        search_mode: SearchMode,
        use_reranking: bool = True,
    ) -> list[RetrievedChunk]:
        """Retrieve and optionally rerank context across vector, keyword, and graph modes."""
        base_mode: SearchMode = "hybrid"
        if search_mode in {"vector", "keyword", "hybrid"}:
            base_mode = search_mode
        if search_mode == "graph":
            base_results: list[RetrievedChunk] = []
            self.retriever.last_debug = {
                "search_mode": "graph",
                "vector_candidates": 0,
                "keyword_candidates": 0,
            }
        else:
            base_results = self.retriever.retrieve(
                question=question,
                top_k=top_k,
                document_ids=document_ids or [],
                search_mode=base_mode,
            )

        graph_results: list[RetrievedChunk] = []
        if search_mode in {"graph", "hybrid_graph"} and self.graph_retriever:
            graph_results = self.graph_retriever.retrieve(
                question=question,
                document_ids=document_ids or [],
                top_k=max(top_k * 2, top_k),
            )

        if search_mode == "graph":
            chunks = graph_results[:top_k]
        elif search_mode == "hybrid_graph" and graph_results:
            chunks = merge_hybrid_results(base_results, graph_results, top_k=top_k)
            for chunk in chunks:
                if chunk.chunk_id in {item.chunk_id for item in graph_results}:
                    chunk.retrieval_method = "hybrid_graph"
                    chunk.selection_reason = (
                        f"{chunk.selection_reason} GraphRAG also connected this chunk to question entities."
                    )
        else:
            chunks = base_results

        if use_reranking and chunks:
            chunks = self.reranker.rerank(question, chunks, top_k)
            for chunk in chunks:
                chunk.metadata["reranked"] = True
        return chunks[:top_k]

    def _generate_answer(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        response_language: str = "english",
    ) -> str:
        if not chunks:
            return "The documents do not contain enough information to answer this question."

        if self._should_use_mock_mode():
            return mock_grounded_answer(chunks, response_language)

        try:
            return self.chat_client.complete(question, chunks, response_language=response_language)
        except httpx.HTTPError as exc:
            logger.exception("LLM request failed; falling back to mock grounded answer.")
            return (
                "The configured LLM request failed, so I am returning the most relevant grounded "
                f"document excerpts instead.\n\n{mock_grounded_answer(chunks, response_language)}"
            )

    def _should_use_mock_mode(self) -> bool:
        if self.settings.llm_provider == "mock":
            return True
        if self.settings.llm_api_key:
            return False
        return self.settings.mock_llm_if_no_key and "openai.com" in self.settings.llm_base_url


def format_context(chunks: list[RetrievedChunk], max_chars_per_chunk: int = 2400) -> str:
    """Format retrieved chunks for the strict grounded generation prompt."""
    blocks: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        text = chunk.text[:max_chars_per_chunk]
        blocks.append(
            f"Source {index}: [{chunk.file_name}, page {chunk.page}], "
            f"chunk_id={chunk.chunk_id}, score={chunk.score:.3f}\n{text}"
        )
    return "\n\n".join(blocks)


def mock_grounded_answer(chunks: list[RetrievedChunk], response_language: str = "english") -> str:
    """Fallback answer that exposes grounded evidence when no LLM key is available."""
    bullets: list[str] = []
    for chunk in chunks[:3]:
        snippet = best_snippet(chunk.text)
        bullets.append(f"- {snippet} [{chunk.file_name}, page {chunk.page}]")
    if response_language == "arabic":
        return "أهم الأدلة المستخرجة من المستندات هي:\n\n" + "\n".join(bullets)
    return "The most relevant document evidence is:\n\n" + "\n".join(bullets)


def best_snippet(text: str) -> str:
    compact = preview_text(text, max_chars=520)
    sentences = re.split(r"(?<=[.!?])\s+", compact)
    selected = " ".join(sentences[:2]).strip()
    return selected or compact


def calculate_confidence(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "low"
    top_score = chunks[0].score
    strong_chunks = [chunk for chunk in chunks if chunk.score >= 0.65]
    if top_score >= 0.72 and len(strong_chunks) >= 2:
        return "high"
    if top_score >= 0.55:
        return "medium"
    return "low"


def build_retrieval_debug(chunks: list[RetrievedChunk]) -> list[dict[str, object]]:
    """Expose chunk-level retrieval details for API and UI debugging."""
    debug_rows: list[dict[str, object]] = []
    for rank, chunk in enumerate(chunks, start=1):
        matched_terms = chunk.metadata.get("matched_terms", [])
        if not isinstance(matched_terms, list):
            matched_terms = []
        debug_rows.append(
            {
                "rank": rank,
                "file_name": chunk.file_name,
                "page": chunk.page,
                "chunk_id": chunk.chunk_id,
                "final_score": round(float(chunk.score), 4),
                "vector_score": round(float(chunk.vector_score), 4),
                "keyword_score": round(float(chunk.keyword_score), 4),
                "retrieval_method": chunk.retrieval_method,
                "selection_reason": chunk.selection_reason,
                "matched_terms": [str(term) for term in matched_terms],
                "text_preview": preview_text(chunk.text, max_chars=650),
            }
        )
    return debug_rows


def _already_reranked(chunks: list[RetrievedChunk]) -> bool:
    return any(chunk.metadata.get("reranked") for chunk in chunks)
