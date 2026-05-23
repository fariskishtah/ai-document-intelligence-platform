"""Rule-based entity and relationship extraction for optional GraphRAG."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.chunker import TextChunk
from app.language_utils import detect_language


CAPITALIZED_RE = re.compile(r"\b[A-Z][A-Za-z0-9&.-]*(?:\s+[A-Z][A-Za-z0-9&.-]*){0,3}\b")
DATE_RE = re.compile(r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b", re.IGNORECASE)
ARABIC_TERM_RE = re.compile(r"[\u0600-\u06FF]{4,}(?:\s+[\u0600-\u06FF]{4,}){0,2}")
TECH_TERMS = {
    "rag",
    "retrieval",
    "embedding",
    "vector",
    "bm25",
    "neo4j",
    "api",
    "encryption",
    "authentication",
    "multi-factor",
    "sqlite",
    "chromadb",
}


@dataclass(frozen=True)
class ExtractedEntity:
    name: str
    entity_type: str
    language: str


@dataclass(frozen=True)
class ExtractedRelationship:
    subject: str
    relation: str
    object: str
    source_document_id: str
    source_file_name: str
    page: int
    chunk_id: str


class EntityExtractor:
    """Extract entities and simple co-occurrence relationships without requiring an LLM."""

    def extract_entities(self, text: str) -> list[ExtractedEntity]:
        language = detect_language(text)
        entities: dict[str, ExtractedEntity] = {}

        for match in CAPITALIZED_RE.findall(text):
            cleaned = match.strip()
            if len(cleaned) <= 2 or cleaned.lower() in {"the", "and"}:
                continue
            entity_type = "Organization" if _looks_like_org(cleaned) else "Topic"
            entities[cleaned.lower()] = ExtractedEntity(cleaned, entity_type, language)

        for match in DATE_RE.findall(text):
            entities[match.lower()] = ExtractedEntity(match, "Date", language)

        lower_text = text.lower()
        for term in TECH_TERMS:
            if term in lower_text:
                entities[term] = ExtractedEntity(term, "TechnicalTerm", language)

        for match in ARABIC_TERM_RE.findall(text):
            cleaned = match.strip()
            if len(cleaned) >= 4:
                entities[cleaned] = ExtractedEntity(cleaned, "Topic", language)

        return list(entities.values())[:40]

    def extract_relationships(self, chunk: TextChunk) -> list[ExtractedRelationship]:
        entities = self.extract_entities(chunk.text)
        relationships: list[ExtractedRelationship] = []
        for left, right in zip(entities, entities[1:]):
            relationships.append(
                ExtractedRelationship(
                    subject=left.name,
                    relation="RELATED_TO",
                    object=right.name,
                    source_document_id=chunk.document_id,
                    source_file_name=chunk.file_name,
                    page=chunk.page,
                    chunk_id=chunk.chunk_id,
                )
            )
        return relationships[:30]


def _looks_like_org(text: str) -> bool:
    markers = {"Inc", "LLC", "Ltd", "Company", "University", "OpenAI", "Microsoft", "Google"}
    return any(marker.lower() in text.lower() for marker in markers)

