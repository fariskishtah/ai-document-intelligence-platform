# Evaluation

The platform includes a lightweight evaluation endpoint at `POST /evaluate/query`.

Input:

```json
{
  "question": "What is the refund period?",
  "expected_answer": "Customers can request refunds within 30 days.",
  "top_k": 5,
  "use_reranking": true,
  "search_mode": "hybrid",
  "document_ids": [],
  "relevant_keywords": ["refund", "30 days"]
}
```

## Metrics

`retrieval_precision`

Measures lexical overlap between the expected answer and retrieved source previews. It is a proxy for whether retrieval found evidence related to the expected answer.

`retrieval_precision_at_k`

Measures how many returned sources are relevant. It uses `relevant_chunk_ids` when provided, then `relevant_keywords`, then expected-answer overlap as a fallback.

`answer_faithfulness`

Uses an OpenAI-compatible LLM judge when `LLM_API_KEY` exists. If no API key is configured, it falls back to lexical overlap between the generated answer and retrieved source previews.

`answer_completeness`

Measures lexical overlap between the expected answer and generated answer. It is a proxy for whether the answer covered the expected concepts.

`citation_coverage`

Measures whether returned answers cite the retrieved file names and page numbers.

## Why Lightweight Metrics

The fallback metrics are intentionally simple so they can run locally and inside CI without paid APIs. They are useful for regression testing retrieval behavior and catching obvious failures.

## Dataset

Sample evaluation questions live in:

- `docs/evaluation_dataset.json`
- `backend/app/evaluation_dataset.json`

The backend exposes them through `GET /evaluate/dataset`, and the Streamlit evaluation tab can load them for repeatable demos.

## Production Evaluation Improvements

- Build a curated question-answer dataset for uploaded domains.
- Add human labels for relevant chunks.
- Track recall at K, mean reciprocal rank, and normalized discounted cumulative gain.
- Add larger domain-specific benchmark sets.
- Track hybrid, vector-only, and keyword-only retrieval performance separately.
- Log failed queries for iterative prompt and retrieval tuning.
