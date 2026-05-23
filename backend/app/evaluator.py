from __future__ import annotations

import json
import logging
import re

import httpx

from app.rag_pipeline import RagPipeline
from app.retriever import SearchMode


TOKEN_RE = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)
logger = logging.getLogger(__name__)


class QueryEvaluator:
    """Evaluates retrieval quality, citation coverage, and faithfulness."""

    def __init__(self, pipeline: RagPipeline) -> None:
        self.pipeline = pipeline

    def evaluate(
        self,
        question: str,
        expected_answer: str,
        top_k: int = 5,
        use_reranking: bool = True,
        document_ids: list[str] | None = None,
        search_mode: SearchMode = "hybrid",
        response_language: str = "auto",
        relevant_chunk_ids: list[str] | None = None,
        relevant_keywords: list[str] | None = None,
    ) -> dict[str, object]:
        response = self.pipeline.answer_question(
            question=question,
            top_k=top_k,
            use_reranking=use_reranking,
            document_ids=document_ids or [],
            search_mode=search_mode,
            response_language=response_language,
        )
        source_text = " ".join(source["text_preview"] for source in response["sources"])
        answer = str(response["answer"])
        sources = list(response["sources"])
        llm_faithfulness = self._llm_faithfulness_score(answer=answer, context=source_text)
        fallback_faithfulness = overlap_ratio(answer, source_text)

        metrics = {
            "retrieval_precision": overlap_ratio(expected_answer, source_text),
            "retrieval_precision_at_k": retrieval_precision_at_k(
                expected_answer=expected_answer,
                sources=sources,
                relevant_chunk_ids=relevant_chunk_ids or [],
                relevant_keywords=relevant_keywords or [],
            ),
            "answer_faithfulness": (
                llm_faithfulness if llm_faithfulness is not None else fallback_faithfulness
            ),
            "answer_completeness": overlap_ratio(expected_answer, answer),
            "citation_coverage": citation_coverage(answer, sources),
        }

        notes = [
            "Retrieval precision uses expected-answer overlap unless relevant chunk ids or keywords are provided.",
        ]
        if llm_faithfulness is None:
            notes.append("Faithfulness used the mock lexical fallback because no LLM API key is configured.")
        else:
            notes.append("Faithfulness was scored by the configured OpenAI-compatible LLM judge.")

        return {
            "metrics": {key: round(value, 4) for key, value in metrics.items()},
            "answer": answer,
            "sources": sources,
            "confidence": response["confidence"],
            "notes": notes,
            "retrieval_debug": response["retrieval_debug"],
        }

    def _llm_faithfulness_score(self, answer: str, context: str) -> float | None:
        settings = self.pipeline.settings
        if not settings.llm_api_key or settings.llm_provider == "mock":
            return None

        prompt = (
            "Score whether the answer is fully supported by the context. "
            "Return strict JSON only with keys score and rationale. "
            "score must be a number from 0 to 1.\n\n"
            f"Context:\n{context[:6000]}\n\nAnswer:\n{answer[:3000]}"
        )
        try:
            response = httpx.post(
                f"{settings.llm_base_url.rstrip('/')}/chat/completions",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {settings.llm_api_key}",
                },
                json={
                    "model": settings.llm_model,
                    "temperature": 0,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a strict RAG faithfulness evaluator.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                },
                timeout=45,
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            parsed = json.loads(_extract_json(content))
            score = float(parsed.get("score", 0.0))
            return max(0.0, min(1.0, score))
        except Exception:
            logger.exception("LLM-as-judge faithfulness scoring failed; using lexical fallback.")
            return None


def tokenize(text: str) -> set[str]:
    return {token.lower() for token in TOKEN_RE.findall(text) if len(token) > 2}


def overlap_ratio(reference: str, candidate: str) -> float:
    reference_tokens = tokenize(reference)
    if not reference_tokens:
        return 0.0
    candidate_tokens = tokenize(candidate)
    return len(reference_tokens & candidate_tokens) / len(reference_tokens)


def retrieval_precision_at_k(
    expected_answer: str,
    sources: list[dict[str, object]],
    relevant_chunk_ids: list[str] | None = None,
    relevant_keywords: list[str] | None = None,
) -> float:
    """Estimate precision@k using labels when present, otherwise lexical relevance."""
    if not sources:
        return 0.0

    relevant_ids = set(relevant_chunk_ids or [])
    relevant_terms = {term.lower() for term in relevant_keywords or [] if term.strip()}
    expected_tokens = tokenize(expected_answer)
    relevant_count = 0

    for source in sources:
        chunk_id = str(source.get("chunk_id", ""))
        preview = str(source.get("text_preview", "")).lower()
        if relevant_ids and chunk_id in relevant_ids:
            relevant_count += 1
            continue
        if relevant_terms and any(term in preview for term in relevant_terms):
            relevant_count += 1
            continue
        preview_tokens = tokenize(preview)
        if expected_tokens and (len(expected_tokens & preview_tokens) / len(expected_tokens)) >= 0.3:
            relevant_count += 1

    return relevant_count / len(sources)


def citation_coverage(answer: str, sources: list[dict[str, object]]) -> float:
    if not sources:
        return 0.0
    cited_sources = 0
    for source in sources:
        file_name = str(source.get("file_name", ""))
        page = str(source.get("page", ""))
        if file_name in answer and page in answer:
            cited_sources += 1
    return cited_sources / len(sources)


def _extract_json(content: str) -> str:
    stripped = content.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped).strip()
        stripped = re.sub(r"```$", "", stripped).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end >= start:
        return stripped[start : end + 1]
    return stripped
