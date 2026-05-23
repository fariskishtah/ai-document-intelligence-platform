from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    document_id: str
    file_name: str
    file_type: str
    file_size: int
    chunk_count: int
    upload_timestamp: datetime


class FileUploadError(BaseModel):
    file_name: str
    error: str


class UploadResponse(BaseModel):
    documents: list[DocumentResponse]
    errors: list[FileUploadError] = Field(default_factory=list)


class DeleteResponse(BaseModel):
    document_id: str
    deleted: bool
    message: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=20)
    use_reranking: bool = True
    document_ids: list[str] = Field(default_factory=list)
    search_mode: Literal["hybrid", "vector", "keyword", "graph", "hybrid_graph"] = "hybrid"
    response_language: Literal["auto", "arabic", "english"] = "auto"
    user_id: int | None = None


class Source(BaseModel):
    file_name: str
    page: int
    chunk_id: str
    score: float
    text_preview: str
    vector_score: float = 0.0
    keyword_score: float = 0.0
    retrieval_method: str = "vector"
    selection_reason: str = ""


class RetrievedChunkDebug(BaseModel):
    rank: int
    file_name: str
    page: int
    chunk_id: str
    final_score: float
    vector_score: float = 0.0
    keyword_score: float = 0.0
    retrieval_method: str
    selection_reason: str
    matched_terms: list[str] = Field(default_factory=list)
    text_preview: str


class RetrievalDebug(BaseModel):
    top_k: int
    retrieved_chunks: int
    reranking_used: bool
    document_filter_count: int = 0
    search_mode: Literal["hybrid", "vector", "keyword", "graph", "hybrid_graph"] = "hybrid"
    vector_candidates: int = 0
    keyword_candidates: int = 0
    graph_candidates: int = 0
    graphrag_used: bool = False
    chunks: list[RetrievedChunkDebug] = Field(default_factory=list)


class LatencyMetrics(BaseModel):
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    total_latency_ms: float = 0.0


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
    confidence: Literal["high", "medium", "low"]
    retrieval_debug: RetrievalDebug
    latency: LatencyMetrics = Field(default_factory=LatencyMetrics)
    query_log_id: int | None = None
    search_mode: str = "hybrid"
    detected_language: str = "unknown"
    response_language: str = "auto"
    graphrag_used: bool = False


class ChatHistoryCreate(BaseModel):
    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    sources: list[Source] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "low"


class ChatHistoryResponse(BaseModel):
    id: int
    question: str
    answer: str
    sources: list[Source]
    confidence: str
    created_at: datetime


class EvaluationRequest(BaseModel):
    question: str = Field(..., min_length=1)
    expected_answer: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=20)
    use_reranking: bool = True
    document_ids: list[str] = Field(default_factory=list)
    search_mode: Literal["hybrid", "vector", "keyword", "graph", "hybrid_graph"] = "hybrid"
    response_language: Literal["auto", "arabic", "english"] = "auto"
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    relevant_keywords: list[str] = Field(default_factory=list)


class EvaluationResponse(BaseModel):
    metrics: dict[str, float]
    answer: str
    sources: list[Source]
    confidence: str
    notes: list[str] = Field(default_factory=list)
    retrieval_debug: dict[str, Any] = Field(default_factory=dict)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    role: str
    created_at: datetime


class LoginResponse(BaseModel):
    user: UserResponse
    message: str = "ok"


class FeedbackRequest(BaseModel):
    query_log_id: int | None = None
    question: str
    answer: str
    feedback_value: Literal["helpful", "not_helpful"]
    comment: str | None = None


class FeedbackResponse(BaseModel):
    id: int
    feedback_value: str
    message: str


class ReportRequest(BaseModel):
    topic: str = Field(..., min_length=1)
    document_ids: list[str] = Field(default_factory=list)
    style: Literal["Executive Summary", "Technical Report", "Academic Summary", "Business Memo"] = (
        "Executive Summary"
    )
    length: Literal["Short", "Medium", "Detailed"] = "Medium"
    output_format: Literal["Markdown", "JSON", "PDF"] = "Markdown"
    response_language: Literal["auto", "arabic", "english"] = "auto"
    top_k: int = Field(8, ge=1, le=30)


class ReportResponse(BaseModel):
    title: str
    markdown: str
    json_report: dict[str, Any]
    sources: list[Source]
    source_trace: list[dict[str, Any]]
    format: str = "Markdown"
    mock: bool = False  # True when no LLM key; local/mock fallback was used


class PdfExportRequest(BaseModel):
    title: str
    markdown: str
    sources: list[Source] = Field(default_factory=list)


class GraphQueryRequest(BaseModel):
    question: str
    document_ids: list[str] = Field(default_factory=list)
    top_k: int = Field(5, ge=1, le=20)


class GraphStatusResponse(BaseModel):
    enabled: bool
    connected: bool
    message: str
