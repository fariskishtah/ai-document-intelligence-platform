"""Optional Neo4j graph store for GraphRAG enrichment."""

from __future__ import annotations

import logging
from dataclasses import asdict

from app.chunker import TextChunk
from app.config import Settings
from app.entity_extractor import EntityExtractor, ExtractedRelationship


logger = logging.getLogger(__name__)


class GraphStore:
    """Neo4j-backed graph store with graceful disabled fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.extractor = EntityExtractor()
        self.driver = None
        if not settings.enable_graphrag:
            return
        try:
            from neo4j import GraphDatabase

            self.driver = GraphDatabase.driver(
                settings.neo4j_uri,
                auth=(settings.neo4j_username, settings.neo4j_password),
            )
            with self.driver.session() as session:
                session.run("RETURN 1")
        except Exception:
            logger.exception("Neo4j is unavailable; GraphRAG endpoints will use disabled fallback.")
            self.driver = None

    @property
    def enabled(self) -> bool:
        return self.settings.enable_graphrag

    @property
    def connected(self) -> bool:
        return bool(self.driver)

    def status(self) -> dict[str, object]:
        if not self.enabled:
            return {
                "enabled": False,
                "connected": False,
                "message": "GraphRAG is disabled. Set ENABLE_GRAPHRAG=true and start Neo4j to enable it.",
            }
        if not self.connected:
            return {
                "enabled": True,
                "connected": False,
                "message": "GraphRAG is enabled but Neo4j is not reachable.",
            }
        return {"enabled": True, "connected": True, "message": "GraphRAG is connected to Neo4j."}

    def build_document_graph(self, chunks: list[TextChunk]) -> dict[str, int | str]:
        """Extract entities and relationships from chunks and persist them to Neo4j."""
        if not self.connected:
            return {"entities": 0, "relationships": 0, "message": str(self.status()["message"])}

        entities_written = 0
        relationships_written = 0
        with self.driver.session() as session:
            for chunk in chunks:
                entities = self.extractor.extract_entities(chunk.text)
                relationships = self.extractor.extract_relationships(chunk)
                session.run(
                    """
                    MERGE (d:Document {document_id: $document_id})
                    SET d.file_name = $file_name
                    MERGE (c:Chunk {chunk_id: $chunk_id})
                    SET c.page = $page, c.text_preview = $text_preview
                    MERGE (d)-[:DOCUMENT_HAS_CHUNK]->(c)
                    """,
                    document_id=chunk.document_id,
                    file_name=chunk.file_name,
                    chunk_id=chunk.chunk_id,
                    page=chunk.page,
                    text_preview=chunk.text[:500],
                )
                for entity in entities:
                    label = "Topic" if entity.entity_type == "Topic" else "Entity"
                    session.run(
                        f"""
                        MERGE (e:{label} {{name: $name}})
                        SET e.entity_type = $entity_type, e.language = $language
                        WITH e
                        MATCH (c:Chunk {{chunk_id: $chunk_id}})
                        MERGE (c)-[:CHUNK_MENTIONS_ENTITY]->(e)
                        """,
                        name=entity.name,
                        entity_type=entity.entity_type,
                        language=entity.language,
                        chunk_id=chunk.chunk_id,
                    )
                for relationship in relationships:
                    self._write_relationship(session, relationship)
                entities_written += len(entities)
                relationships_written += len(relationships)

        return {
            "entities": entities_written,
            "relationships": relationships_written,
            "message": "Graph built successfully.",
        }

    def get_entities(self, document_id: str) -> list[dict[str, object]]:
        if not self.connected:
            return []
        with self.driver.session() as session:
            rows = session.run(
                """
                MATCH (d:Document {document_id: $document_id})-[:DOCUMENT_HAS_CHUNK]->(c:Chunk)
                MATCH (c)-[:CHUNK_MENTIONS_ENTITY]->(e)
                RETURN DISTINCT e.name AS name, e.entity_type AS entity_type, e.language AS language
                ORDER BY name
                LIMIT 250
                """,
                document_id=document_id,
            )
            return [dict(row) for row in rows]

    def get_relationships(self, document_id: str) -> list[dict[str, object]]:
        if not self.connected:
            return []
        with self.driver.session() as session:
            rows = session.run(
                """
                MATCH (d:Document {document_id: $document_id})-[:DOCUMENT_HAS_CHUNK]->(c:Chunk)
                MATCH (a)-[r:ENTITY_RELATED_TO_ENTITY]->(b)
                WHERE r.source_document_id = $document_id
                RETURN a.name AS subject, type(r) AS relation, b.name AS object,
                       r.source_file_name AS source_file_name, r.page AS page, r.chunk_id AS chunk_id
                ORDER BY subject
                LIMIT 500
                """,
                document_id=document_id,
            )
            return [dict(row) for row in rows]

    def query_related_chunks(
        self,
        question: str,
        document_ids: list[str] | None = None,
        top_k: int = 5,
    ) -> list[dict[str, object]]:
        if not self.connected:
            return []
        entities = self.extractor.extract_entities(question)
        entity_names = [entity.name for entity in entities]
        if not entity_names:
            return []
        with self.driver.session() as session:
            rows = session.run(
                """
                MATCH (c:Chunk)-[:CHUNK_MENTIONS_ENTITY]->(e)
                WHERE e.name IN $entity_names
                  AND ($document_ids = [] OR EXISTS {
                    MATCH (d:Document)-[:DOCUMENT_HAS_CHUNK]->(c)
                    WHERE d.document_id IN $document_ids
                  })
                RETURN c.chunk_id AS chunk_id, count(e) AS matches
                ORDER BY matches DESC
                LIMIT $top_k
                """,
                entity_names=entity_names,
                document_ids=document_ids or [],
                top_k=top_k,
            )
            return [dict(row) for row in rows]

    def _write_relationship(self, session, relationship: ExtractedRelationship) -> None:
        payload = asdict(relationship)
        session.run(
            """
            MERGE (a:Entity {name: $subject})
            MERGE (b:Entity {name: $object})
            MERGE (a)-[r:ENTITY_RELATED_TO_ENTITY {
                relation: $relation,
                source_document_id: $source_document_id,
                chunk_id: $chunk_id
            }]->(b)
            SET r.source_file_name = $source_file_name, r.page = $page
            """,
            **payload,
        )

