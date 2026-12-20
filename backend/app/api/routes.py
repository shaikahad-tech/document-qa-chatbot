"""HTTP API for the document Q&A chatbot.

Every endpoint in docs/CONTRACTS.md lives here. Bodies are pydantic models from
:mod:`app.models`; failures are raised as :class:`ApiError` and rendered as
``ErrorResponse`` by the handlers in :mod:`app.main`, so no traceback ever
reaches a client.

Only two things are caught locally: an unexpected failure of the answering
pipeline (which becomes a 503 rather than a 500) and a failing store in the
health probe (whose whole job is to report on a sick store). Everything else
propagates to the global handler.

Nothing request-scoped is read back off the shared container: the pipeline
returns the message id, conversation id, retrieval debug and notes in its
result, and the SSE stream runs entirely in the threadpool so a slow answer
never blocks the event loop.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile
from fastapi.responses import StreamingResponse
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from ..models import (
    API_VERSION,
    ChatRequest,
    ChatResponse,
    Citation,
    Conversation,
    ConversationListResponse,
    ConversationSummary,
    DeletedResponse,
    DocumentList,
    DocumentMeta,
    ErrorResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    Message,
    RetrievalDebug,
    SampleRequest,
    SamplesResponse,
)
from ..rag.pipeline import citation_payloads, conversation_title
from ..services.container import Container, get_container
from ..services.ingest import IngestionError, supported_extensions

logger = logging.getLogger(__name__)

__all__ = ["router"]

router = APIRouter(prefix="/api")

#: Answer used when there is nothing indexed to ground on.
NO_DOCUMENTS_ANSWER = (
    "I could not find that in the provided document. No documents have been indexed "
    "yet, so upload a PDF, DOCX, HTML, Markdown or text file first, then ask again."
)
STREAM_ERROR_DETAIL = "The answer stream failed. Please try again."
CHAT_UNAVAILABLE_DETAIL = (
    "The question answering service is temporarily unavailable. Please try again."
)
ERROR_CODES = {
    400: "bad_request",
    404: "not_found",
    413: "payload_too_large",
    415: "unsupported_media_type",
    422: "validation_error",
    500: "internal_error",
    503: "service_unavailable",
}
SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
    "Connection": "keep-alive",
}


class ApiError(HTTPException):
    """An HTTP error that carries a stable machine-readable code."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(status_code=status_code, detail=detail)
        self.code = ERROR_CODES.get(status_code, "error")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _question(container: Container, payload: ChatRequest) -> str:
    """The question to answer, or a 400 when the client sent a blank one."""
    question = (payload.question or "").strip()[: container.settings.max_question_chars]
    if not question:
        raise ApiError(400, "The question must not be blank.")
    return question


def _resolve_conversation(
    container: Container, conversation_id: str | None, question: str
) -> str:
    if not conversation_id:
        return container.store.create_conversation(conversation_title(question))
    if container.store.get_conversation(conversation_id) is None:
        raise ApiError(404, "Conversation not found.")
    return conversation_id


def _nothing_indexed(container: Container, document_ids: list[str] | None) -> bool:
    return not document_ids and container.store.count_chunks() == 0


def _persist_no_documents(
    container: Container, conversation_id: str, question: str
) -> str:
    """Record the refusal so the conversation history is complete."""
    container.store.add_message(conversation_id, "user", question)
    return container.store.add_message(conversation_id, "assistant", NO_DOCUMENTS_ANSWER)


def _citations(result: Any) -> list[Citation]:
    """The citations the answer actually used, from the one shared builder."""
    return [
        Citation.model_validate(payload)
        for payload in citation_payloads(result.contexts, result.answer)
    ]


def _debug(result: Any) -> RetrievalDebug:
    """Retrieval diagnostics carried by *this* result (never read off the container)."""
    raw = result.retrieval_debug or {}
    return RetrievalDebug(
        strategy=str(raw.get("strategy") or "hybrid"),
        embedder=str(raw.get("embedder") or ""),
        model=result.usage.model or str(raw.get("model") or ""),
        candidates=int(raw.get("candidates") or 0),
        top_k=int(raw.get("top_k") or 0),
        min_score=float(raw.get("min_score") or 0.0),
        scores=[float(score) for score in raw.get("scores") or []],
        latency_ms=result.latency_ms,
        notes=[str(note) for note in result.notes],
    )


def _message(raw: dict[str, Any], index: int) -> Message:
    citations = raw.get("citations") or []
    if isinstance(citations, str):
        try:
            citations = json.loads(citations)
        except json.JSONDecodeError:
            citations = []
    payload: dict[str, Any] = {
        "id": str(raw.get("id") or ""),
        "role": str(raw.get("role")),
        "content": str(raw.get("content") or ""),
        "citations": [
            _citation(item, position) for position, item in enumerate(citations, start=1)
        ],
    }
    if raw.get("created_at"):
        payload["created_at"] = raw["created_at"]
    return Message.model_validate(payload)


def _citation(raw: Any, index: int) -> Citation:
    return Citation(
        index=int(raw.get("index") or index),
        chunk_id=str(raw.get("chunk_id") or ""),
        document_id=str(raw.get("document_id") or ""),
        document_title=str(raw.get("document_title") or ""),
        page=raw.get("page"),
        heading=raw.get("heading"),
        snippet=str(raw.get("snippet") or ""),
        score=float(raw.get("score") or 0.0),
    )


def _safe_filename(raw: str | None) -> str:
    """Strip any client-supplied path components."""
    if not raw:
        return ""
    return raw.replace("\\", "/").split("/")[-1].strip()[:255]


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, default=str)}\n\n"


# --------------------------------------------------------------------------- #
# health
# --------------------------------------------------------------------------- #
@router.get("/health", response_model=HealthResponse, summary="Service health")
def health(
    response: Response,
    container: Container = Depends(get_container),
) -> HealthResponse:
    settings = container.settings
    documents = chunks = 0
    db = "ok"
    try:
        if not container.store.ping():
            raise RuntimeError("store ping failed")
        documents = len(container.store.list_documents())
        chunks = container.store.count_chunks()
    except Exception:
        logger.exception("health probe could not reach the store")
        db = "error"
    if db != "ok":
        # A dead store is not a healthy service: orchestration keys on the code.
        response.status_code = 503
    return HealthResponse(
        status="ok" if db == "ok" else "degraded",
        version=API_VERSION,
        llm_model=settings.llm_model,
        embed_model=settings.embed_model,
        embedder=getattr(container.embedder, "name", ""),
        gemini_enabled=settings.gemini_enabled,
        documents=documents,
        chunks=chunks,
        db=db,
    )


# --------------------------------------------------------------------------- #
# documents
# --------------------------------------------------------------------------- #
@router.get("/documents", response_model=DocumentList, summary="List documents")
def list_documents(container: Container = Depends(get_container)) -> DocumentList:
    return DocumentList(
        documents=[
            DocumentMeta.model_validate(document)
            for document in container.store.list_documents()
        ],
        total_chunks=container.store.count_chunks(),
    )


@router.post(
    "/documents",
    response_model=DocumentMeta,
    status_code=201,
    summary="Upload and ingest a document",
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        415: {"model": ErrorResponse},
    },
)
async def upload_document(
    file: UploadFile = File(..., description="PDF, DOCX, HTML, Markdown or text file"),
    container: Container = Depends(get_container),
) -> DocumentMeta:
    filename = _safe_filename(file.filename)
    if not filename:
        raise ApiError(400, "A filename is required.")

    allowed = supported_extensions()
    suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix not in allowed:
        raise ApiError(
            415,
            f"Unsupported file type {suffix or '(no extension)'}. "
            f"Supported types: {', '.join(sorted(allowed))}.",
        )

    limit = container.settings.max_upload_bytes
    try:
        data = await file.read(limit + 1)
    finally:
        await file.close()
    if not data:
        raise ApiError(400, "The uploaded file is empty.")
    if len(data) > limit:
        raise ApiError(413, f"The file is too large. The limit is {container.settings.max_upload_mb} MB.")

    try:
        document = await run_in_threadpool(
            container.ingestor.ingest_bytes, data, filename, file.content_type
        )
    except IngestionError as exc:
        raise ApiError(400, str(exc)) from exc
    return DocumentMeta.model_validate(document)


@router.post(
    "/documents/sample",
    response_model=DocumentMeta,
    summary="Ingest a bundled sample document",
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
async def ingest_sample(
    payload: SampleRequest,
    container: Container = Depends(get_container),
) -> DocumentMeta:
    try:
        document = await run_in_threadpool(container.ingestor.ingest_sample, payload.name)
    except IngestionError as exc:
        unknown = str(exc).startswith("Unknown sample")
        raise ApiError(404 if unknown else 400, str(exc)) from exc
    return DocumentMeta.model_validate(document)


@router.get("/samples", response_model=SamplesResponse, summary="List bundled samples")
def list_samples(container: Container = Depends(get_container)) -> SamplesResponse:
    return SamplesResponse.model_validate(
        {"samples": container.ingestor.list_samples()}
    )


@router.delete(
    "/documents/{document_id}",
    response_model=DeletedResponse,
    summary="Delete a document and its chunks",
    responses={404: {"model": ErrorResponse}},
)
def delete_document(
    document_id: str,
    container: Container = Depends(get_container),
) -> DeletedResponse:
    if not container.store.delete_document(document_id):
        raise ApiError(404, "Document not found.")
    return DeletedResponse(deleted=True)


# --------------------------------------------------------------------------- #
# chat
# --------------------------------------------------------------------------- #
def _chat(container: Container, payload: ChatRequest) -> ChatResponse:
    """Blocking chat implementation, executed in the threadpool."""
    question = _question(container, payload)
    conversation_id = _resolve_conversation(container, payload.conversation_id, question)

    if _nothing_indexed(container, payload.document_ids):
        try:
            message_id = _persist_no_documents(container, conversation_id, question)
        except Exception as exc:
            logger.exception("could not persist the no-documents refusal")
            raise ApiError(503, CHAT_UNAVAILABLE_DETAIL) from exc
        return ChatResponse(
            answer=NO_DOCUMENTS_ANSWER,
            conversation_id=conversation_id,
            message_id=message_id,
            grounded=False,
            refused=True,
        )

    try:
        result = container.pipeline.answer(
            question,
            document_ids=payload.document_ids,
            top_k=payload.top_k,
            conversation_id=conversation_id,
            persist=True,
        )
    except Exception as exc:
        logger.exception("chat pipeline failed for conversation %s", conversation_id)
        raise ApiError(503, CHAT_UNAVAILABLE_DETAIL) from exc

    return ChatResponse(
        answer=result.answer,
        citations=_citations(result),
        conversation_id=result.conversation_id or conversation_id,
        message_id=result.message_id,
        grounded=result.grounded,
        refused=result.refused,
        degraded=result.degraded,
        latency_ms=result.latency_ms,
        usage=result.usage.to_dict(),
        debug=_debug(result) if payload.include_debug else None,
    )


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Ask a question about the indexed documents",
    responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def chat(
    payload: ChatRequest, container: Container = Depends(get_container)
) -> ChatResponse:
    return await run_in_threadpool(_chat, container, payload)


async def _sse_stream(
    container: Container, payload: ChatRequest, conversation_id: str, question: str
) -> AsyncIterator[str]:
    """SSE frames for one turn, always terminated by ``data: [DONE]``.

    Every blocking step -- the store probes, the pipeline generator, the
    persistence writes inside it -- is driven through the threadpool, so one
    slow stream never stalls the event loop.
    """
    try:
        if await run_in_threadpool(_nothing_indexed, container, payload.document_ids):
            # Frame order is part of the contract: citations first, always.
            yield _sse({"type": "citations", "citations": []})
            try:
                message_id = await run_in_threadpool(
                    _persist_no_documents, container, conversation_id, question
                )
            except Exception as exc:
                logger.exception("could not persist the no-documents refusal")
                raise ApiError(503, CHAT_UNAVAILABLE_DETAIL) from exc
            yield _sse({"type": "token", "text": NO_DOCUMENTS_ANSWER})
            yield _sse(
                {
                    "type": "done",
                    "answer": NO_DOCUMENTS_ANSWER,
                    "grounded": False,
                    "refused": True,
                    "degraded": False,
                    "usage": {},
                    "message_id": message_id,
                    "conversation_id": conversation_id,
                    "latency_ms": 0,
                }
            )
        else:
            events = container.pipeline.stream_answer(
                question,
                document_ids=payload.document_ids,
                top_k=payload.top_k,
                conversation_id=conversation_id,
            )
            try:
                async for event in iterate_in_threadpool(events):
                    yield _sse(event)
            finally:
                events.close()
    except GeneratorExit:
        logger.info("client disconnected (conversation=%s)", conversation_id)
        raise
    except Exception:
        logger.exception("chat stream failed for conversation %s", conversation_id)
        yield _sse({"type": "error", "detail": STREAM_ERROR_DETAIL})
    yield "data: [DONE]\n\n"


@router.post(
    "/chat/stream",
    summary="Ask a question and stream the answer as SSE",
    response_class=StreamingResponse,
    responses={
        200: {"content": {"text/event-stream": {}}},
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
    },
)
async def chat_stream(
    payload: ChatRequest,
    container: Container = Depends(get_container),
) -> StreamingResponse:
    # Resolve the conversation before the stream opens so a 404 (and a blank
    # question's 400) is ordinary JSON rather than a broken event stream. The
    # resolution writes to SQLite, so it runs in the threadpool too.
    question = _question(container, payload)
    conversation_id = await run_in_threadpool(
        _resolve_conversation, container, payload.conversation_id, question
    )
    return StreamingResponse(
        _sse_stream(container, payload, conversation_id, question),
        media_type="text/event-stream",
        headers=dict(SSE_HEADERS),
    )


# --------------------------------------------------------------------------- #
# conversations & feedback
# --------------------------------------------------------------------------- #
@router.get(
    "/conversations",
    response_model=ConversationListResponse,
    summary="List conversations",
)
def list_conversations(
    container: Container = Depends(get_container),
) -> ConversationListResponse:
    return ConversationListResponse(
        conversations=[
            ConversationSummary.model_validate(row)
            for row in container.store.list_conversations()
        ]
    )


@router.get(
    "/conversations/{conversation_id}",
    response_model=Conversation,
    summary="Fetch one conversation with its messages",
    responses={404: {"model": ErrorResponse}},
)
def get_conversation(
    conversation_id: str,
    container: Container = Depends(get_container),
) -> Conversation:
    conversation = container.store.get_conversation(conversation_id)
    if not conversation:
        raise ApiError(404, "Conversation not found.")
    messages = [
        _message(raw, index)
        for index, raw in enumerate(conversation.get("messages") or [], start=1)
        if raw.get("role") in {"user", "assistant"}
    ]
    payload: dict[str, Any] = {
        "id": str(conversation.get("id") or conversation_id),
        "title": str(conversation.get("title") or "New conversation"),
        "messages": messages,
    }
    if conversation.get("created_at"):
        payload["created_at"] = conversation["created_at"]
    return Conversation.model_validate(payload)


@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    summary="Record thumbs up/down on an answer",
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
async def feedback(
    payload: FeedbackRequest,
    container: Container = Depends(get_container),
) -> FeedbackResponse:
    try:
        await run_in_threadpool(
            container.store.add_feedback,
            payload.message_id,
            payload.rating,
            payload.comment,
        )
    except ValueError as exc:
        # An unknown message id is a client error, not a server failure.
        raise ApiError(404, "Message not found.") from exc
    except Exception as exc:
        logger.exception("could not record feedback for %s", payload.message_id)
        raise ApiError(400, "Feedback could not be recorded for that message.") from exc
    return FeedbackResponse(ok=True)
