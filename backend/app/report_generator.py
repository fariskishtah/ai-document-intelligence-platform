"""Agentic-style grounded report generation."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from app.citation_builder import build_sources
from app.language_utils import dominant_language
from app.rag_pipeline import RagPipeline, best_snippet
from app.vector_store import RetrievedChunk


class ReportGenerator:
    """Generate structured reports from retrieved document evidence."""

    def __init__(self, pipeline: RagPipeline) -> None:
        self.pipeline = pipeline

    def generate(
        self,
        topic: str,
        document_ids: list[str],
        style: str,
        length: str,
        output_format: str,
        response_language: str = "auto",
        top_k: int = 8,
    ) -> dict[str, Any]:
        language = dominant_language(topic, response_language)
        chunks = self.pipeline.retrieve_context(
            question=topic,
            top_k=top_k,
            document_ids=document_ids,
            search_mode="hybrid",
            use_reranking=True,
        )
        is_mock = self.pipeline._should_use_mock_mode()  # noqa: SLF001 - intentional internal reuse.
        if is_mock:
            report = self._mock_report(topic, chunks, style, length, language)
        else:
            report = self._llm_report(topic, chunks, style, length, language)

        return {
            "title": report["title"],
            "markdown": report["markdown"],
            "json_report": report,
            "sources": build_sources(chunks),
            "source_trace": build_source_trace(chunks),
            "format": output_format,
            "mock": is_mock,
        }

    def _mock_report(
        self,
        topic: str,
        chunks: list[RetrievedChunk],
        style: str,
        length: str,
        language: str,
    ) -> dict[str, Any]:
        title = f"{style}: {topic}".strip()
        grouped = group_chunks_by_source(chunks)
        findings = [
            {
                "finding": best_snippet(chunk.text),
                "citation": f"[{chunk.file_name}, page {chunk.page}]",
                "score": round(chunk.score, 4),
            }
            for chunk in chunks[:8]
        ]
        missing = (
            "The uploaded documents do not contain enough evidence for this report."
            if not chunks
            else "No major missing evidence was detected, but conclusions are limited to uploaded documents."
        )
        sections = {
            "executive_summary": _summary_text(topic, findings, language),
            "key_findings": findings,
            "evidence_by_source": grouped,
            "risks_limitations": missing,
            "conclusion": _conclusion_text(topic, language),
        }
        markdown = render_markdown_report(
            title=title,
            topic=topic,
            style=style,
            length=length,
            generated_at=datetime.now(timezone.utc).isoformat(),
            sections=sections,
            language=language,
        )
        return {"title": title, "sections": sections, "markdown": markdown}

    def _llm_report(
        self,
        topic: str,
        chunks: list[RetrievedChunk],
        style: str,
        length: str,
        language: str,
    ) -> dict[str, Any]:
        prompt = (
            f"Generate a grounded {style} about {topic}. Length: {length}. "
            "Use these exact sections: Executive Summary, Key Findings, Evidence From Documents, "
            "Comparison Between Sources, Risks / Limitations, Conclusion, Sources. "
            "Every factual claim must include citations in [file name, page number] format. "
            "If evidence is missing, say what is missing."
        )
        try:
            markdown = self.pipeline.chat_client.complete(prompt, chunks, response_language=language)
            title = f"{style}: {topic}"
            return {
                "title": title,
                "sections": {"llm_generated": True},
                "markdown": f"# {title}\n\n{markdown}",
            }
        except Exception:
            return self._mock_report(topic, chunks, style, length, language)


def group_chunks_by_source(chunks: list[RetrievedChunk]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for chunk in chunks:
        grouped[chunk.file_name].append(f"{best_snippet(chunk.text)} [{chunk.file_name}, page {chunk.page}]")
    return dict(grouped)


def build_source_trace(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": chunk.chunk_id,
            "file_name": chunk.file_name,
            "page": chunk.page,
            "score": round(chunk.score, 4),
            "selection_reason": chunk.selection_reason,
        }
        for chunk in chunks
    ]


def render_markdown_report(
    title: str,
    topic: str,
    style: str,
    length: str,
    generated_at: str,
    sections: dict[str, Any],
    language: str,
) -> str:
    findings = sections["key_findings"]
    evidence = sections["evidence_by_source"]
    lines = [
        f"# {title}",
        "",
        f"Generated: {generated_at}",
        f"Style: {style}",
        f"Length: {length}",
        "",
        "## Executive Summary",
        sections["executive_summary"],
        "",
        "## Key Findings",
    ]
    if findings:
        for item in findings:
            lines.append(f"- {item['finding']} {item['citation']}")
    else:
        lines.append("- The selected documents did not provide enough evidence.")
    lines.extend(["", "## Evidence From Documents"])
    for source, snippets in evidence.items():
        lines.append(f"### {source}")
        for snippet in snippets:
            lines.append(f"- {snippet}")
    lines.extend(
        [
            "",
            "## Comparison Between Sources",
            "Evidence is grouped by source above. Differences should be interpreted only from the uploaded documents.",
            "",
            "## Risks / Limitations",
            sections["risks_limitations"],
            "",
            "## Conclusion",
            sections["conclusion"],
            "",
            "## Sources",
        ]
    )
    for source in evidence:
        lines.append(f"- {source}")
    return "\n".join(lines)


def _summary_text(topic: str, findings: list[dict[str, Any]], language: str) -> str:
    if language == "arabic":
        return f"يعرض هذا التقرير ملخصا موثقا حول {topic} اعتمادا فقط على المستندات المرفوعة."
    if not findings:
        return "The uploaded documents do not contain enough information to produce a complete report."
    return f"This report summarizes the strongest document-backed evidence related to {topic}."


def _conclusion_text(topic: str, language: str) -> str:
    if language == "arabic":
        return f"الخلاصة محدودة بما ورد في المستندات حول {topic}."
    return f"The conclusion is limited to the uploaded evidence retrieved for {topic}."
