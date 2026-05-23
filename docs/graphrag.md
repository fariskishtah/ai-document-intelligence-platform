# GraphRAG Add-On

GraphRAG is optional. The core RAG product works normally when Neo4j is disabled or unavailable.

## Architecture

Uploaded chunks can be processed by `entity_extractor.py`, which emits entities and simple relationships. `graph_store.py` persists those objects to Neo4j when `ENABLE_GRAPHRAG=true`. `graph_retriever.py` can retrieve chunks connected to entities found in a user question.

## Entity Extraction

The default extractor is rule-based so the app works without an LLM API key. It extracts:

- people and organization-like capitalized names
- dates
- Arabic topic phrases
- technical terms such as RAG, embeddings, BM25, Neo4j, API, encryption, and authentication

Relationships are simple co-occurrence triples:

- subject
- relation
- object
- source document id
- source file name
- page
- chunk id

## Neo4j Schema

Nodes:

- `Document`
- `Chunk`
- `Entity`
- `Topic`

Relationships:

- `DOCUMENT_HAS_CHUNK`
- `CHUNK_MENTIONS_ENTITY`
- `ENTITY_RELATED_TO_ENTITY`
- `CHUNK_HAS_TOPIC`

## Retrieval Modes

- `graph`: retrieve only graph-connected chunks
- `hybrid_graph`: retrieve BM25/vector chunks, retrieve graph chunks, merge, then rerank

## Enable Neo4j

```bash
cp .env.example .env
# Set ENABLE_GRAPHRAG=true
docker compose --profile graph up --build
```

Neo4j browser runs at `http://localhost:7474`, and Bolt runs at `bolt://localhost:7687`.

## Limitations

- The fallback extractor is heuristic, not a full information extraction model.
- Graph retrieval quality improves with richer entity extraction and relationship typing.
- Neo4j is optional and intentionally excluded from default local startup.

## Future Improvements

- LLM-based entity and relationship extraction.
- Entity resolution and canonicalization.
- Community detection and graph summaries.
- Graph-aware citation scoring.

