# Architecture

The AI Document Intelligence Platform is a local-first Retrieval-Augmented Generation system for grounded multi-document question answering.

## Components

- FastAPI backend exposes ingestion, retrieval, chat history, and evaluation APIs.
- Streamlit frontend provides login, chat, document management, reports, GraphRAG, evaluation, and admin dashboards.
- SQLite stores users, document metadata, chat history, query logs, and feedback.
- ChromaDB stores persistent vector embeddings for document chunks.
- BM25 keyword retrieval is rebuilt from persisted chunks for each query.
- Hybrid retrieval merges vector and keyword candidates with explainable scores.
- Optional Neo4j stores entities, topics, chunks, documents, and relationships for GraphRAG retrieval.
- SentenceTransformers provides local embeddings by default.
- OpenAI-compatible APIs can be used for embeddings and answer generation.
- Mock LLM mode keeps the project runnable without paid API keys.

## Request Flow

```mermaid
flowchart TD
    A[User uploads files] --> B[FastAPI upload endpoint]
    B --> C[Document loader]
    C --> D[Text cleaner]
    D --> E[Recursive chunker]
    E --> F[Embedding provider]
    F --> G[ChromaDB vector store]
    B --> H[SQLite document metadata]

    I[User asks question] --> J[FastAPI query endpoint]
    J --> K[Embed question]
    K --> L[Chroma vector similarity search]
    J --> R[BM25 keyword search]
    L --> S[Hybrid score merge]
    R --> S
    S --> M[Optional reranker]
    M --> N[Grounded prompt builder]
    M --> D[Retrieval debug with scores and reasons]
    N --> O[OpenAI-compatible LLM or mock fallback]
    O --> P[Answer with citations]
    P --> Q[SQLite chat history and query logs]
    P --> X[Feedback loop and admin analytics]
    P --> Y[Agentic report generator]
```

## Data Model

Documents are tracked in SQLite with:

- document id
- file name and type
- storage path
- upload timestamp
- chunk count
- file size

Each vector chunk contains:

- chunk id
- document id
- file name
- page number
- chunk text
- embedding vector
- upload timestamp

Each retrieved source includes:

- final score
- vector score
- BM25 keyword score
- retrieval method
- matched terms when available
- selection reason
- text preview

## Grounding Strategy

The answer generator receives only retrieved context and a strict system prompt. If the documents do not contain enough information, it must say so. Returned sources include file names, pages, scores, chunk ids, and text previews so users can inspect the evidence.

## Hybrid Search

The retriever runs Chroma semantic search and BM25 keyword search, then merges candidates by chunk id. Hybrid matches get both component scores, while vector-only and keyword-only matches remain eligible. A lightweight reranker then combines the merged score with query-term overlap.

## Product Analytics

Every query log captures selected document ids, search mode, top K, confidence, retrieved source count, source JSON, retrieval latency, generation latency, total latency, detected language, and GraphRAG usage. Feedback records connect answer quality signals to questions and answers.

## Optional GraphRAG

When GraphRAG is enabled, chunks are processed by a rule-based entity extractor. Neo4j stores `Document`, `Chunk`, `Entity`, and `Topic` nodes, plus relationships between documents, chunks, and entities. The app remains fully functional if Neo4j is disabled or unavailable.

## Local-First Behavior

The default embedding provider is `sentence-transformers/all-MiniLM-L6-v2`. If `sentence-transformers` or `chromadb` is unavailable during lightweight testing, the backend can use deterministic hashing embeddings and a JSON vector-store fallback. Production runs should use ChromaDB.
