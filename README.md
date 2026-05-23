# AI Document Intelligence Platform

A professional Retrieval-Augmented Generation platform for uploading documents, asking grounded questions, inspecting citations, reviewing retrieved chunks, and evaluating answer quality.

This project is designed as a portfolio-ready full-stack AI engineering system. It demonstrates authentication, document ingestion, Arabic-English normalization, Chroma vector search, BM25 keyword retrieval, optional GraphRAG with Neo4j, agentic report generation, grounded answer generation, confidence scoring, feedback loops, analytics dashboards, evaluation, CI, and Dockerized deployment.

## Why This Project Matters

Most document chat demos hide the retrieval layer. This project exposes the evidence behind each answer: file name, page number, chunk id, relevance score, preview text, confidence, and retrieval debug metadata. That makes it easier to evaluate quality, diagnose failures, and reduce hallucinations.

## Architecture

```mermaid
flowchart LR
    UI[Streamlit UI] --> API[FastAPI Backend]
    API --> Loader[PDF/DOCX/TXT/MD Loader]
    Loader --> Cleaner[Text Cleaner]
    Cleaner --> Chunker[Recursive Chunker]
    Chunker --> Embedder[Embeddings]
    Embedder --> Chroma[ChromaDB]
    Chroma --> BM25[BM25 Keyword Index]
    API --> SQLite[SQLite Metadata and Chat History]
    UI --> Query[Question]
    Query --> API
    API --> Retriever[Hybrid Retriever]
    Retriever --> Chroma
    Retriever --> BM25
    Retriever --> Merger[Score Merge and Explain]
    Retriever --> Graph[Optional Neo4j GraphRAG]
    Merger --> Reranker[Simple Reranker]
    Reranker --> LLM[OpenAI-Compatible LLM or Mock Mode]
    LLM --> Answer[Grounded Answer with Citations]
    Reranker --> Debug[Retrieval Debug Panel]
    API --> Evaluator[Evaluation Metrics and LLM Judge]
    API --> Reports[Agentic Report Generator]
    API --> Admin[Admin Analytics and Feedback]
```

## Features

- Upload multiple PDF, DOCX, TXT, and MD files.
- Extract and clean document text.
- Preserve file name, document id, page number, chunk id, and upload timestamp.
- Split text into overlapping chunks with LangChain recursive splitting.
- Store embeddings in persistent ChromaDB.
- Store document metadata and chat history in SQLite.
- Login-protected Streamlit app with a default demo admin user.
- Combine Chroma vector search with BM25 keyword search.
- Add optional Neo4j GraphRAG retrieval modes: `graph` and `hybrid_graph`.
- Generate grounded Markdown, JSON, and PDF reports from selected documents.
- Log query latency, search mode, confidence, sources, detected language, and GraphRAG usage.
- Collect helpful/not-helpful feedback with optional comments.
- Show an Admin Dashboard with KPIs, tables, and charts.
- Support Arabic, English, and mixed Arabic-English documents/questions.
- Merge and rerank hybrid candidates with explainable component scores.
- Use local SentenceTransformers embeddings by default.
- Switch to OpenAI-compatible embeddings with environment variables.
- Use any OpenAI-compatible chat completion API.
- Run without an LLM API key through mock grounded answer mode.
- Query all documents or selected documents.
- Optional reranking with a replaceable lexical reranker.
- Return citations, source previews, vector scores, keyword scores, selection reasons, confidence, and retrieval debug data.
- Evaluate retrieval precision, precision@k, faithfulness, completeness, and citation coverage.
- Use LLM-as-judge faithfulness scoring when an API key exists, with mock lexical fallback otherwise.
- Ship a small evaluation dataset for repeatable demos.
- Run with Docker Compose.
- Run CI with GitHub Actions.
- Includes pytest coverage for auth, language support, retrieval, logging, feedback, reports, GraphRAG fallback, and API flow.

## Tech Stack

- Python 3.11+
- FastAPI
- Streamlit
- LangChain text splitters
- ChromaDB
- SentenceTransformers
- OpenAI-compatible HTTP APIs
- SQLite and SQLAlchemy
- Passlib/bcrypt
- Optional Neo4j
- ReportLab PDF export
- Docker and Docker Compose
- Pytest

## Folder Structure

```text
ai-document-intelligence-platform/
|-- backend/
|   |-- app/
|   |   |-- main.py
|   |   |-- config.py
|   |   |-- database.py
|   |   |-- models.py
|   |   |-- schemas.py
|   |   |-- document_loader.py
|   |   |-- text_cleaner.py
|   |   |-- chunker.py
|   |   |-- bm25.py
|   |   |-- auth.py
|   |   |-- language_utils.py
|   |   |-- entity_extractor.py
|   |   |-- graph_store.py
|   |   |-- graph_retriever.py
|   |   |-- report_generator.py
|   |   |-- report_exporter.py
|   |   |-- embeddings.py
|   |   |-- vector_store.py
|   |   |-- retriever.py
|   |   |-- reranker.py
|   |   |-- rag_pipeline.py
|   |   |-- citation_builder.py
|   |   |-- evaluator.py
|   |   |-- utils.py
|   |   |-- evaluation_dataset.json
|   |-- tests/
|   |-- requirements.txt
|   |-- Dockerfile
|-- frontend/
|   |-- streamlit_app.py
|   |-- requirements.txt
|   |-- Dockerfile
|-- data/
|   |-- uploads/
|   |-- chroma/
|   |-- sqlite/
|-- docs/
|   |-- architecture.md
|   |-- evaluation.md
|   |-- cv_points.md
|   |-- graphrag.md
|   |-- report_generator.md
|   |-- arabic_english_support.md
|   |-- deployment.md
|   |-- sample_policy.md
|   |-- sample_arabic_english_policy.md
|   |-- evaluation_dataset.json
|-- .github/
|   |-- workflows/
|   |   |-- ci.yml
|-- .env.example
|-- docker-compose.yml
|-- README.md
|-- LICENSE
```

## Run Locally

Create and activate a Python 3.11 environment:

```bash
cd ai-document-intelligence-platform
python3.11 -m venv .venv
source .venv/bin/activate
```

Install backend dependencies:

```bash
pip install -r backend/requirements.txt
```

Create your environment file:

```bash
cp .env.example .env
```

Start the backend:

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

In another terminal, start the frontend:

```bash
cd ai-document-intelligence-platform
source .venv/bin/activate
pip install -r frontend/requirements.txt
cd frontend
streamlit run streamlit_app.py
```

Open:

- Frontend: `http://localhost:8501`
- API docs: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

## Run With Docker

```bash
cd ai-document-intelligence-platform
cp .env.example .env
docker compose up --build
```

Open `http://localhost:8501`.

Default demo login:

- Username: `admin`
- Password: `admin123`

To enable optional Neo4j GraphRAG:

```bash
ENABLE_GRAPHRAG=true docker compose --profile graph up --build
```

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `EMBEDDING_PROVIDER` | `local` | `local`, `openai`, or `hash` |
| `EMBEDDING_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Local embedding model |
| `LOCAL_EMBEDDING_MODEL` | multilingual MiniLM | Backward-compatible local embedding variable |
| `OPENAI_API_KEY` | empty | API key for OpenAI embeddings |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Embedding API base URL |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI-compatible embedding model |
| `LLM_PROVIDER` | `openai-compatible` | `openai-compatible` or `mock` |
| `LLM_API_KEY` | empty | API key for chat completions |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible chat API base URL |
| `LLM_MODEL` | `gpt-4o-mini` | Chat completion model |
| `MOCK_LLM_IF_NO_KEY` | `true` | Use grounded excerpts when no API key is configured |
| `DEMO_USERNAME` | `admin` | Demo login username |
| `DEMO_PASSWORD` | `admin123` | Demo login password |
| `ENABLE_GRAPHRAG` | `false` | Enables Neo4j graph storage/retrieval |
| `NEO4J_URI` | `bolt://localhost:7687` | Neo4j Bolt URI |
| `NEO4J_USERNAME` | `neo4j` | Neo4j username |
| `NEO4J_PASSWORD` | `password` | Neo4j password |
| `VECTOR_STORE_BACKEND` | `chroma` | `chroma` for production, `json` for lightweight tests |
| `CHUNK_SIZE` | `900` | Chunk size in characters |
| `CHUNK_OVERLAP` | `150` | Chunk overlap in characters |
| `BACKEND_URL` | `http://localhost:8000` | Frontend backend URL |

## API Documentation

### `POST /documents/upload`

Upload one or more files.

Supported formats:

- PDF
- DOCX
- TXT
- MD

### `GET /documents`

Returns uploaded documents with metadata.

### `DELETE /documents/{document_id}`

Deletes document metadata, uploaded file, and related vector chunks.

### `POST /documents/{document_id}/reindex`

Re-extracts, cleans, chunks, embeds, and re-indexes a stored document.

### `GET /documents/{document_id}/stats`

Returns document usage, chunk count, source hit count, and file metadata.

### `POST /auth/login`

Authenticates a user against the SQLite users table.

### `POST /chat/query`

Request:

```json
{
  "question": "What is the refund policy?",
  "top_k": 5,
  "use_reranking": true,
  "search_mode": "hybrid",
  "response_language": "auto",
  "document_ids": []
}
```

Response:

```json
{
  "answer": "The most relevant document evidence is...",
  "sources": [
    {
      "file_name": "sample_policy.md",
      "page": 1,
      "chunk_id": "abc:p1:c1:def",
      "score": 0.87,
      "vector_score": 0.82,
      "keyword_score": 0.94,
      "retrieval_method": "hybrid",
      "selection_reason": "Selected by both semantic similarity and keyword overlap.",
      "text_preview": "Customers may request a refund within 30 days..."
    }
  ],
  "confidence": "high",
  "retrieval_debug": {
    "top_k": 5,
    "retrieved_chunks": 5,
    "reranking_used": true,
    "document_filter_count": 0,
    "search_mode": "hybrid",
    "vector_candidates": 15,
    "keyword_candidates": 15,
    "chunks": [
      {
        "rank": 1,
        "file_name": "sample_policy.md",
        "page": 1,
        "chunk_id": "abc:p1:c1:def",
        "final_score": 0.87,
        "vector_score": 0.82,
        "keyword_score": 0.94,
        "retrieval_method": "hybrid",
        "selection_reason": "Selected by both semantic similarity and keyword overlap.",
        "matched_terms": ["refund", "policy"],
        "text_preview": "Customers may request a refund within 30 days..."
      }
    ]
  },
  "latency": {
    "retrieval_latency_ms": 18.2,
    "generation_latency_ms": 2.4,
    "total_latency_ms": 20.6
  },
  "query_log_id": 12,
  "search_mode": "hybrid",
  "detected_language": "english",
  "response_language": "english",
  "graphrag_used": false
}
```

### `POST /chat/history`

Saves a chat record manually. The query endpoint also stores completed chats.

### `GET /chat/history`

Returns recent chat history.

### `POST /evaluate/query`

Evaluates retrieval and answer quality against an expected answer.

Optional fields:

- `search_mode`: `hybrid`, `vector`, `keyword`, `graph`, or `hybrid_graph`
- `relevant_chunk_ids`: exact relevance labels for precision@k
- `relevant_keywords`: keyword labels for precision@k when exact chunk ids are not known

### `GET /evaluate/dataset`

Returns sample evaluation questions from `docs/evaluation_dataset.json`.

### Feedback and Admin

- `POST /feedback`
- `GET /feedback/summary`
- `GET /admin/stats`
- `GET /admin/recent-questions`
- `GET /admin/recent-documents`
- `GET /admin/feedback-summary`
- `GET /admin/analytics`

### GraphRAG

- `GET /graph/status`
- `POST /graph/build/{document_id}`
- `GET /graph/entities/{document_id}`
- `GET /graph/relationships/{document_id}`
- `POST /graph/query`

### Reports

- `POST /reports/generate`
- `POST /reports/export/pdf`

## Screenshots

Add screenshots after running the app:

- `docs/screenshots/upload.png`
- `docs/screenshots/chat_with_sources.png`
- `docs/screenshots/documents.png`
- `docs/screenshots/reports.png`
- `docs/screenshots/graphrag.png`
- `docs/screenshots/admin_dashboard.png`
- `docs/screenshots/evaluation.png`

## Product Modules

Authentication:
The app creates a default demo admin user on startup using `DEMO_USERNAME` and `DEMO_PASSWORD`.

Analytics:
Every query is logged with selected documents, search mode, confidence, latency, retrieved chunk count, and sources.

Feedback:
Users can mark answers helpful or not helpful. Admin analytics summarize positive and negative feedback.

Agentic Reports:
The Reports tab follows a retrieve, group, outline, draft, verify, cite workflow and exports Markdown, JSON, and PDF.

GraphRAG:
GraphRAG is optional. When enabled, extracted entities and relationships are stored in Neo4j and can participate in `graph` and `hybrid_graph` retrieval.

Arabic-English Support:
Arabic normalization and multilingual embeddings improve retrieval for Arabic, English, and mixed-language questions.

## Example Questions

Upload `docs/sample_policy.md`, then ask:

- What is the refund window?
- What security controls are required?
- ما هي مدة طلب الاسترداد؟
- What are the متطلبات الأمان for production access?
- How quickly are support requests answered?
- Which policy requires manager approval?

## Evaluation

The evaluator returns five metrics:

- retrieval precision
- retrieval precision@k
- answer faithfulness
- answer completeness
- citation coverage

Faithfulness uses the configured OpenAI-compatible LLM as a judge when `LLM_API_KEY` is available. Without an API key, it falls back to deterministic lexical scoring so the app and CI remain runnable.

## Tests

```bash
cd ai-document-intelligence-platform/backend
pytest
```

The tests use hashing embeddings, mock LLM mode, SQLite, and the JSON vector-store fallback so they can run quickly without external services.

GitHub Actions runs compile checks and the backend test suite on pushes and pull requests.

## Known Limitations

- DOCX files do not expose true page numbers, so the loader uses page 1 for DOCX text.
- PDF extraction quality depends on embedded text quality.
- The simple reranker is lexical and should be replaced with a cross-encoder for higher precision.
- Lightweight evaluation metrics are useful proxies, not a substitute for labeled evaluation.
- The mock LLM mode returns grounded excerpts rather than synthesized prose.

## Future Improvements

- Advanced cross-encoder reranking.
- Production OAuth or SSO.
- Cloud deployment with managed storage.
- Document-level permissions.
- Async ingestion jobs for large files.
- Observability with tracing and retrieval analytics.
