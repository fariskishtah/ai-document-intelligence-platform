# Project Name

AI Document Intelligence Platform using Retrieval-Augmented Generation

# CV Bullets

- Built an end-to-end RAG system for multi-document question answering using FastAPI, Streamlit, LangChain, ChromaDB, and SQLite.
- Implemented document ingestion, text cleaning, chunking, embeddings, vector search, reranking, and citation-based answer generation.
- Added hybrid retrieval by combining Chroma semantic search with BM25 keyword search, merged scoring, and explainable source selection.
- Added authentication, query logging, feedback collection, admin analytics, optional Neo4j GraphRAG, Arabic-English support, and an agentic report generator.
- Designed a grounded response pipeline that reduces hallucinations by forcing answers to reference uploaded document sources.
- Added retrieval debugging, latency tracking, confidence scoring, chat history, evaluation datasets, precision@k, citation coverage, and LLM-as-judge faithfulness scoring.
- Containerized the application with Docker and structured the codebase for production-style maintainability.

# LinkedIn Post

I built an AI Document Intelligence Platform: a full-stack Retrieval-Augmented Generation system for asking grounded questions over uploaded documents.

The architecture uses FastAPI for the backend, Streamlit for the frontend, SQLite for users, metadata, logs, and feedback, ChromaDB for persistent vector search, BM25 for keyword retrieval, optional Neo4j for GraphRAG, and configurable embedding and LLM providers.

The most important design choice was grounding. The assistant is prompted to answer only from retrieved context, cite file names and page numbers, and say when the documents do not contain enough information. I also added source previews, vector and keyword scores, source selection reasons, confidence indicators, chat history, and an evaluation endpoint.

Tradeoffs: local embeddings make the project runnable without paid APIs, while OpenAI-compatible providers can improve answer quality. The evaluator uses LLM-as-judge faithfulness when a key exists and deterministic lexical fallbacks when it does not.

Future improvements include stronger cross-encoder reranking, managed auth, richer graph extraction, and cloud deployment.
