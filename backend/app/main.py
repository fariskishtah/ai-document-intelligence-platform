from __future__ import annotations

import json
import logging
import time
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Awaitable, Callable

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from starlette.responses import Response

from app.auth import authenticate_user, ensure_demo_admin
from app.chunker import TextChunk, chunk_pages
from app.citation_builder import build_sources
from app.config import get_settings
from app.database import get_db, init_db
from app.document_loader import PageText, load_document_pages, non_empty_pages, save_upload_file
from app.embeddings import get_embedder
from app.entity_extractor import EntityExtractor
from app.evaluator import QueryEvaluator
from app.graph_retriever import GraphRetriever
from app.graph_store import GraphStore
from app.language_utils import detect_language
from app.models import ChatHistory, Document, Feedback, QueryLog, User
from app.rag_pipeline import RagPipeline
from app.reranker import SimpleReranker
from app.report_exporter import export_report_pdf
from app.report_generator import ReportGenerator
from app.retriever import Retriever
from app.schemas import (
    ChatHistoryCreate,
    ChatHistoryResponse,
    DeleteResponse,
    DocumentResponse,
    EvaluationRequest,
    EvaluationResponse,
    FeedbackRequest,
    FeedbackResponse,
    FileUploadError,
    GraphQueryRequest,
    GraphStatusResponse,
    LoginRequest,
    LoginResponse,
    PdfExportRequest,
    QueryRequest,
    QueryResponse,
    ReportRequest,
    ReportResponse,
    UploadResponse,
)
from app.text_cleaner import clean_text
from app.utils import configure_logging, from_json, to_json, utcnow
from app.vector_store import get_vector_store


settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    db = next(get_db())
    try:
        current_settings = get_settings()
        ensure_demo_admin(db, current_settings.demo_username, current_settings.demo_password)
    finally:
        db.close()
    yield


app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description="Production-style RAG API for multi-document intelligence with citations.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    start_time = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start_time) * 1000
    logger.info(
        "%s %s completed with %s in %.1f ms.",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response


@lru_cache
def get_graph_store() -> GraphStore:
    return GraphStore(get_settings())


@lru_cache
def get_pipeline() -> RagPipeline:
    current_settings = get_settings()
    embedder = get_embedder(current_settings)
    vector_store = get_vector_store(current_settings)
    retriever = Retriever(embedder=embedder, vector_store=vector_store)
    graph_retriever = GraphRetriever(get_graph_store(), vector_store)
    return RagPipeline(
        settings=current_settings,
        retriever=retriever,
        reranker=SimpleReranker(),
        graph_retriever=graph_retriever,
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": settings.app_name}


@app.post("/auth/login", response_model=LoginResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> LoginResponse:
    user = authenticate_user(db, payload.username, payload.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    return LoginResponse(user=user)


@app.post(
    "/documents/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_documents(
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
) -> UploadResponse:
    current_settings = get_settings()
    pipeline = get_pipeline()
    uploaded_documents: list[Document] = []
    errors: list[FileUploadError] = []

    for upload_file in files:
        document_id = uuid.uuid4().hex
        stored_path: Path | None = None
        try:
            logger.info("Starting upload ingestion for %s.", upload_file.filename)
            stored = await save_upload_file(
                upload_file=upload_file,
                upload_dir=current_settings.upload_dir,
                document_id=document_id,
                max_upload_mb=current_settings.max_upload_mb,
            )
            stored_path = stored.path
            raw_pages = load_document_pages(stored.path)
            cleaned_pages = [
                PageText(page_number=page.page_number, text=clean_text(page.text))
                for page in non_empty_pages(raw_pages)
            ]
            cleaned_pages = non_empty_pages(cleaned_pages)
            upload_timestamp = utcnow()
            chunks = chunk_pages(
                pages=cleaned_pages,
                document_id=document_id,
                file_name=stored.original_name,
                chunk_size=current_settings.chunk_size,
                chunk_overlap=current_settings.chunk_overlap,
                upload_timestamp=upload_timestamp.isoformat(),
            )

            if not chunks:
                raise ValueError("No extractable text was found in the document.")

            embeddings = pipeline.retriever.embedder.embed_documents([chunk.text for chunk in chunks])
            pipeline.retriever.vector_store.add_chunks(chunks, embeddings)
            if get_graph_store().connected:
                get_graph_store().build_document_graph(chunks)

            document = Document(
                document_id=document_id,
                file_name=stored.original_name,
                file_type=stored.file_type,
                storage_path=str(stored.path),
                file_size=stored.file_size,
                chunk_count=len(chunks),
                upload_timestamp=upload_timestamp,
            )
            db.add(document)
            db.commit()
            db.refresh(document)
            uploaded_documents.append(document)
            logger.info("Uploaded document %s with %s chunks.", document.file_name, len(chunks))
        except Exception as exc:  # noqa: BLE001 - endpoint should report per-file failures.
            db.rollback()
            if stored_path:
                stored_path.unlink(missing_ok=True)
            logger.exception("Failed to upload %s.", upload_file.filename)
            errors.append(
                FileUploadError(
                    file_name=upload_file.filename or "uploaded_document",
                    error=str(exc),
                )
            )

    if not uploaded_documents and errors:
        raise HTTPException(status_code=400, detail=[error.model_dump() for error in errors])

    return UploadResponse(
        documents=[DocumentResponse.model_validate(document) for document in uploaded_documents],
        errors=errors,
    )


@app.get("/documents", response_model=list[DocumentResponse])
def list_documents(db: Session = Depends(get_db)) -> list[DocumentResponse]:
    documents = db.query(Document).order_by(Document.upload_timestamp.desc()).all()
    return [DocumentResponse.model_validate(document) for document in documents]


@app.delete("/documents/{document_id}", response_model=DeleteResponse)
def delete_document(document_id: str, db: Session = Depends(get_db)) -> DeleteResponse:
    document = db.query(Document).filter(Document.document_id == document_id).first()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")

    pipeline = get_pipeline()
    pipeline.retriever.vector_store.delete_document(document_id)
    Path(document.storage_path).unlink(missing_ok=True)
    db.delete(document)
    db.commit()
    logger.info("Deleted document %s.", document_id)
    return DeleteResponse(
        document_id=document_id,
        deleted=True,
        message="Document metadata and vectors deleted.",
    )


@app.post("/chat/query", response_model=QueryResponse)
def query_documents(request: QueryRequest, db: Session = Depends(get_db)) -> QueryResponse:
    pipeline = get_pipeline()
    logger.info(
        "Running query with search_mode=%s top_k=%s document_filters=%s.",
        request.search_mode,
        request.top_k,
        len(request.document_ids),
    )
    result = pipeline.answer_question(
        question=request.question,
        top_k=request.top_k,
        use_reranking=request.use_reranking,
        document_ids=request.document_ids,
        search_mode=request.search_mode,
        response_language=request.response_language,
    )
    sources = result["sources"]
    latency = result.get("latency", {})

    chat = ChatHistory(
        question=request.question,
        answer=str(result["answer"]),
        sources_json=to_json(sources),
        confidence=str(result["confidence"]),
    )
    db.add(chat)
    db.commit()
    log = QueryLog(
        user_id=request.user_id,
        question=request.question,
        answer=str(result["answer"]),
        selected_document_ids=to_json(request.document_ids),
        search_mode=request.search_mode,
        top_k=request.top_k,
        confidence=str(result["confidence"]),
        retrieved_chunks_count=int(result["retrieval_debug"]["retrieved_chunks"]),  # type: ignore[index]
        sources_json=to_json(sources),
        retrieval_latency_ms=float(latency.get("retrieval_latency_ms", 0.0)),  # type: ignore[union-attr]
        generation_latency_ms=float(latency.get("generation_latency_ms", 0.0)),  # type: ignore[union-attr]
        total_latency_ms=float(latency.get("total_latency_ms", 0.0)),  # type: ignore[union-attr]
        detected_language=str(result.get("detected_language", "unknown")),
        graph_used=str(bool(result.get("graphrag_used", False))).lower(),
    )
    db.add(log)
    db.commit()
    db.refresh(log)
    result["query_log_id"] = log.id
    return QueryResponse.model_validate(result)


@app.post("/chat/history", response_model=ChatHistoryResponse, status_code=status.HTTP_201_CREATED)
def save_chat_history(
    payload: ChatHistoryCreate,
    db: Session = Depends(get_db),
) -> ChatHistoryResponse:
    chat = ChatHistory(
        question=payload.question,
        answer=payload.answer,
        sources_json=to_json([source.model_dump() for source in payload.sources]),
        confidence=payload.confidence,
    )
    db.add(chat)
    db.commit()
    db.refresh(chat)
    return _chat_to_response(chat)


@app.get("/chat/history", response_model=list[ChatHistoryResponse])
def get_chat_history(db: Session = Depends(get_db)) -> list[ChatHistoryResponse]:
    chats = db.query(ChatHistory).order_by(ChatHistory.created_at.desc()).limit(100).all()
    return [_chat_to_response(chat) for chat in chats]


@app.post("/evaluate/query", response_model=EvaluationResponse)
def evaluate_query(payload: EvaluationRequest) -> EvaluationResponse:
    evaluator = QueryEvaluator(get_pipeline())
    result = evaluator.evaluate(
        question=payload.question,
        expected_answer=payload.expected_answer,
        top_k=payload.top_k,
        use_reranking=payload.use_reranking,
        document_ids=payload.document_ids,
        search_mode=payload.search_mode,
        response_language=payload.response_language,
        relevant_chunk_ids=payload.relevant_chunk_ids,
        relevant_keywords=payload.relevant_keywords,
    )
    return EvaluationResponse.model_validate(result)


@app.get("/evaluate/dataset")
def get_evaluation_dataset() -> list[dict[str, object]]:
    candidates = [
        Path(__file__).resolve().parents[2] / "docs" / "evaluation_dataset.json",
        Path(__file__).resolve().parent / "evaluation_dataset.json",
    ]
    dataset_path = next((path for path in candidates if path.exists()), None)
    if dataset_path is None:
        return []
    try:
        return json.loads(dataset_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        logger.exception("Evaluation dataset is not valid JSON.")
        raise HTTPException(status_code=500, detail="Evaluation dataset is invalid JSON.") from exc


@app.post("/feedback", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED)
def submit_feedback(payload: FeedbackRequest, db: Session = Depends(get_db)) -> FeedbackResponse:
    feedback = Feedback(
        query_log_id=payload.query_log_id,
        question=payload.question,
        answer=payload.answer,
        feedback_value=payload.feedback_value,
        comment=payload.comment,
    )
    db.add(feedback)
    db.commit()
    db.refresh(feedback)
    return FeedbackResponse(id=feedback.id, feedback_value=feedback.feedback_value, message="Feedback saved.")


@app.get("/feedback/summary")
def feedback_summary(db: Session = Depends(get_db)) -> dict[str, int]:
    helpful = db.query(Feedback).filter(Feedback.feedback_value == "helpful").count()
    not_helpful = db.query(Feedback).filter(Feedback.feedback_value == "not_helpful").count()
    return {"helpful": helpful, "not_helpful": not_helpful, "total": helpful + not_helpful}


@app.get("/admin/stats")
def admin_stats(db: Session = Depends(get_db)) -> dict[str, object]:
    documents = db.query(Document).all()
    query_logs = db.query(QueryLog).all()
    users = db.query(User).count()
    feedback = feedback_summary(db)
    confidence_values = [_confidence_to_score(log.confidence) for log in query_logs]
    search_modes = Counter(log.search_mode for log in query_logs)
    return {
        "total_uploaded_documents": len(documents),
        "total_chunks_indexed": sum(document.chunk_count for document in documents),
        "total_questions_asked": len(query_logs),
        "total_users": users,
        "average_confidence_score": round(_average(confidence_values), 3),
        "average_latency": round(_average([log.total_latency_ms for log in query_logs]), 2),
        "low_confidence_answers": sum(1 for log in query_logs if log.confidence == "low"),
        "most_used_search_mode": search_modes.most_common(1)[0][0] if search_modes else "none",
        "positive_feedback_count": feedback["helpful"],
        "negative_feedback_count": feedback["not_helpful"],
    }


@app.get("/admin/recent-questions")
def admin_recent_questions(db: Session = Depends(get_db)) -> list[dict[str, object]]:
    rows = db.query(QueryLog).order_by(QueryLog.timestamp.desc()).limit(50).all()
    return [
        {
            "id": row.id,
            "question": row.question,
            "confidence": row.confidence,
            "search_mode": row.search_mode,
            "total_latency_ms": row.total_latency_ms,
            "timestamp": row.timestamp,
        }
        for row in rows
    ]


@app.get("/admin/recent-documents")
def admin_recent_documents(db: Session = Depends(get_db)) -> list[dict[str, object]]:
    rows = db.query(Document).order_by(Document.upload_timestamp.desc()).limit(50).all()
    return [DocumentResponse.model_validate(row).model_dump(mode="json") for row in rows]


@app.get("/admin/feedback-summary")
def admin_feedback_summary(db: Session = Depends(get_db)) -> dict[str, object]:
    summary = feedback_summary(db)
    rows = db.query(Feedback).order_by(Feedback.timestamp.desc()).limit(25).all()
    summary["recent_feedback"] = [
        {
            "id": row.id,
            "feedback_value": row.feedback_value,
            "comment": row.comment,
            "timestamp": row.timestamp,
        }
        for row in rows
    ]
    return summary


@app.get("/admin/analytics")
def admin_analytics(db: Session = Depends(get_db)) -> dict[str, object]:
    query_logs = db.query(QueryLog).order_by(QueryLog.timestamp.desc()).all()
    confidence_distribution = Counter(log.confidence for log in query_logs)
    search_mode_usage = Counter(log.search_mode for log in query_logs)
    questions_by_date = Counter(str(log.timestamp.date()) for log in query_logs)
    terms: Counter[str] = Counter()
    document_usage: Counter[str] = Counter()
    for log in query_logs:
        for source in from_json(log.sources_json, []):
            document_usage[str(source.get("file_name", "unknown"))] += 1
            for token in str(source.get("text_preview", "")).lower().split():
                cleaned = token.strip(".,;:()[]{}")
                if len(cleaned) > 4:
                    terms[cleaned] += 1
    low_confidence = [
        {
            "question": log.question,
            "answer": log.answer[:240],
            "confidence": log.confidence,
            "timestamp": log.timestamp,
        }
        for log in query_logs
        if log.confidence == "low"
    ][:25]
    return {
        "questions_over_time": dict(sorted(questions_by_date.items())),
        "confidence_distribution": dict(confidence_distribution),
        "search_mode_usage": dict(search_mode_usage),
        "feedback_distribution": feedback_summary(db),
        "lowest_confidence_answers": low_confidence,
        "most_common_matched_terms": terms.most_common(20),
        "most_used_documents": document_usage.most_common(20),
    }


@app.post("/documents/{document_id}/reindex", response_model=DocumentResponse)
def reindex_document(document_id: str, db: Session = Depends(get_db)) -> DocumentResponse:
    document = db.query(Document).filter(Document.document_id == document_id).first()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    path = Path(document.storage_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Stored file is missing.")

    pipeline = get_pipeline()
    pipeline.retriever.vector_store.delete_document(document_id)
    raw_pages = load_document_pages(path)
    cleaned_pages = [
        PageText(page_number=page.page_number, text=clean_text(page.text))
        for page in non_empty_pages(raw_pages)
    ]
    chunks = chunk_pages(
        pages=non_empty_pages(cleaned_pages),
        document_id=document_id,
        file_name=document.file_name,
        chunk_size=get_settings().chunk_size,
        chunk_overlap=get_settings().chunk_overlap,
        upload_timestamp=document.upload_timestamp.isoformat(),
    )
    if not chunks:
        raise HTTPException(status_code=400, detail="No extractable text was found.")
    embeddings = pipeline.retriever.embedder.embed_documents([chunk.text for chunk in chunks])
    pipeline.retriever.vector_store.add_chunks(chunks, embeddings)
    if get_graph_store().connected:
        get_graph_store().build_document_graph(chunks)
    document.chunk_count = len(chunks)
    db.commit()
    db.refresh(document)
    return DocumentResponse.model_validate(document)


@app.get("/documents/{document_id}/stats")
def document_stats(document_id: str, db: Session = Depends(get_db)) -> dict[str, object]:
    document = db.query(Document).filter(Document.document_id == document_id).first()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    query_logs = db.query(QueryLog).all()
    usage = 0
    source_hits = 0
    for log in query_logs:
        selected = from_json(log.selected_document_ids, [])
        if document_id in selected:
            usage += 1
        sources = from_json(log.sources_json, [])
        if any(source.get("file_name") == document.file_name for source in sources):
            source_hits += 1
    return {
        "document_id": document_id,
        "file_name": document.file_name,
        "file_type": document.file_type,
        "chunk_count": document.chunk_count,
        "file_size": document.file_size,
        "query_filter_usage": usage,
        "source_hit_count": source_hits,
        "upload_timestamp": document.upload_timestamp,
    }


@app.get("/graph/status", response_model=GraphStatusResponse)
def graph_status() -> GraphStatusResponse:
    return GraphStatusResponse.model_validate(get_graph_store().status())


@app.post("/graph/build/{document_id}")
def graph_build(document_id: str, db: Session = Depends(get_db)) -> dict[str, object]:
    document = db.query(Document).filter(Document.document_id == document_id).first()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    chunks = get_pipeline().retriever.vector_store.list_chunks(document_ids=[document_id])
    text_chunks = [
        _retrieved_to_text_chunk(chunk)
        for chunk in chunks
    ]
    return get_graph_store().build_document_graph(text_chunks)


@app.get("/graph/entities/{document_id}")
def graph_entities(document_id: str) -> list[dict[str, object]]:
    if get_graph_store().connected:
        return get_graph_store().get_entities(document_id)
    chunks = get_pipeline().retriever.vector_store.list_chunks(document_ids=[document_id])
    extractor = EntityExtractor()
    entities = []
    for chunk in chunks:
        for entity in extractor.extract_entities(chunk.text):
            entities.append({"name": entity.name, "entity_type": entity.entity_type, "language": entity.language})
    return entities[:250]


@app.get("/graph/relationships/{document_id}")
def graph_relationships(document_id: str) -> list[dict[str, object]]:
    if get_graph_store().connected:
        return get_graph_store().get_relationships(document_id)
    chunks = get_pipeline().retriever.vector_store.list_chunks(document_ids=[document_id])
    extractor = EntityExtractor()
    relationships = []
    for chunk in chunks:
        for relationship in extractor.extract_relationships(_retrieved_to_text_chunk(chunk)):
            relationships.append(relationship.__dict__)
    return relationships[:500]


@app.post("/graph/query")
def graph_query(payload: GraphQueryRequest) -> dict[str, object]:
    chunks = get_pipeline().retrieve_context(
        question=payload.question,
        top_k=payload.top_k,
        document_ids=payload.document_ids,
        search_mode="hybrid_graph",
        use_reranking=True,
    )
    return {"sources": build_sources(chunks), "debug": {"graphrag_used": bool(chunks)}}


@app.post("/reports/generate", response_model=ReportResponse)
def generate_report(payload: ReportRequest) -> ReportResponse:
    report = ReportGenerator(get_pipeline()).generate(
        topic=payload.topic,
        document_ids=payload.document_ids,
        style=payload.style,
        length=payload.length,
        output_format=payload.output_format,
        response_language=payload.response_language,
        top_k=payload.top_k,
    )
    return ReportResponse.model_validate(report)


@app.post("/reports/export/pdf")
def export_pdf(payload: PdfExportRequest) -> StreamingResponse:
    pdf_bytes = export_report_pdf(payload.title, payload.markdown, payload.sources)
    return StreamingResponse(
        iter([pdf_bytes]),
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="rag_report.pdf"'},
    )


def _chat_to_response(chat: ChatHistory) -> ChatHistoryResponse:
    return ChatHistoryResponse(
        id=chat.id,
        question=chat.question,
        answer=chat.answer,
        sources=from_json(chat.sources_json, []),
        confidence=chat.confidence,
        created_at=chat.created_at,
    )


def reset_runtime_caches() -> None:
    get_pipeline.cache_clear()
    get_graph_store.cache_clear()


def _confidence_to_score(confidence: str) -> float:
    return {"high": 1.0, "medium": 0.6, "low": 0.2}.get(confidence, 0.0)


def _average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _retrieved_to_text_chunk(chunk) -> TextChunk:
    return TextChunk(
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        file_name=chunk.file_name,
        page=chunk.page,
        text=chunk.text,
    )
