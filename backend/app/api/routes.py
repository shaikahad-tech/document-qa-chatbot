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

Three rules this module keeps, because a client has to be able to rely on them:

* **A conversation exists only once it has a message.** No route creates one up
  front. An abandoned or failed stream used to leave an empty conversation in
  ``GET /api/conversations`` for ever; now the conversation is created by the
  write that stores the first message (the pipeline does it for a normal turn,
  :func:`_persist_no_documents` for the empty-corpus refusal), so a turn that
  never reached persistence leaves nothing behind.
* **A citation list is labelled by scope.** The SSE ``citations`` frame is
  emitted before the answer exists, so it can only carry *candidates* - every
  retrieved passage - and says so with ``citations_scope: "retrieved"``. Where
  a citation list is authoritative - the ``done`` frame, ``POST /api/chat``,
  the stored message - it is the *cited* subset and says
  ``citations_scope: "cited"``. Same rule everywhere, one builder
  (:func:`citation_payloads`), so the stream, the response and the transcript
  cannot disagree.
* **A stream always ends with one ``done`` frame.** If the pipeline yields
  nothing, or dies before its own ``done``, the stream synthesises one marked
  ``incomplete: true`` (no ``message_id``: nothing was persisted) so a client
  never has to guess whether the turn finished.

Status codes: each route declares the codes it can return, :data:`ERROR_CODES`
turns them into stable ``code`` strings, and ``tests/test_api_chat.py`` walks
every route and fails if a code is emitted that is not documented here.
"""

from __future__ import annotations

import dataclasses
import ipaddress
import json
import logging
import re
import time
from collections.abc import AsyncIterator
from typing import Any

import anyio
from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import FileResponse, StreamingResponse
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from ..models import (
    API_VERSION,
    MESSAGE_PAGE_DEFAULT,
    MESSAGE_PAGE_MAX,
    ChatRequest,
    ChatResponse,
    Citation,
    Conversation,
    ConversationListResponse,
    ConversationRename,
    ConversationSummary,
    DeletedResponse,
    DocumentChunk,
    DocumentChunks,
    DocumentList,
    DocumentMeta,
    DocumentRename,
    ErrorResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    Message,
    ModelOption,
    RetrievalDebug,
    SampleRequest,
    SamplesResponse,
    SearchResponse,
    SearchResult,
    SettingsResponse,
    SettingsUpdate,
    SuggestionsResponse,
    TextRequest,
    UrlRequest,
)
from ..rag.guardrails import CITATION_RE
from ..rag.pipeline import SNIPPET_CHARS, citation_payloads, conversation_title
from ..services import settings as settings_service
from ..services.container import Container, get_container
from ..services.fetch import fetch_url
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
TRAILING_SLASH_DETAIL = (
    "Unknown API path: trailing slashes are not redirected. Use the documented path "
    "without a trailing slash."
)
ERROR_CODES = {
    400: "bad_request",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    408: "request_timeout",
    413: "payload_too_large",
    415: "unsupported_media_type",
    422: "validation_error",
    500: "internal_error",
    503: "service_unavailable",
}
#: Refusal for a settings write that did not come from this machine. The
#: server may be bound to 0.0.0.0 so the owner can reach it from their phone;
#: that must not make the API key writable from the network.
SETTINGS_NOT_LOCAL_DETAIL = (
    "Settings can only be changed from the machine the server runs on. Open the app at "
    "http://127.0.0.1 on that machine and try again."
)
SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
    "Connection": "keep-alive",
}

#: ``citations_scope`` values carried by the SSE frames.
CITATIONS_SCOPE_RETRIEVED = "retrieved"
CITATIONS_SCOPE_CITED = "cited"

#: Every HTTP method a trailing-slash variant of an API path may arrive with.
_ALL_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]

#: Indexes inside a citation group, e.g. ``[1]``, ``[1, 2]``, ``[1,2,3]``.
#: Mirrors ``app.rag.pipeline``'s own parser: the cited subset has to be
#: computed here too, because the stream's ``done`` frame is the only place a
#: streaming client can learn which candidates the answer actually used.
#: Any integer inside a marker group. The guardrail owns the grammar
#: (``CITATION_RE``); this only splits a matched group into indices.
_CITED_INDEX_RE = re.compile(r"-?\d+")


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


def _conversation_or_404(container: Container, conversation_id: str | None) -> str | None:
    """The conversation to continue, or ``None`` to create one at persist time.

    ``None`` is returned for an absent id on purpose: creating the conversation
    here would leave an empty one behind whenever the turn never gets as far as
    storing a message (an abandoned stream, a failed generator).
    """
    if not conversation_id:
        return None
    if container.store.get_conversation(conversation_id) is None:
        raise ApiError(404, "Conversation not found.")
    return conversation_id


def _nothing_indexed(container: Container, document_ids: list[str] | None) -> bool:
    return not document_ids and container.store.count_chunks() == 0


def _persist_no_documents(
    container: Container, conversation_id: str | None, question: str
) -> tuple[str, str]:
    """Record the refusal so the conversation history is complete.

    The conversation is created here, at the same moment as its first message,
    for the reason given on :func:`_conversation_or_404`.
    """
    if not conversation_id:
        conversation_id = container.store.create_conversation(conversation_title(question))
    message_id = container.store.add_turn(conversation_id, question, NO_DOCUMENTS_ANSWER)
    return conversation_id, message_id or ""


def _citations(result: Any) -> list[Citation]:
    """The citations the answer actually used, from the one shared builder."""
    return [
        Citation.model_validate(payload)
        for payload in citation_payloads(result.contexts, result.answer)
    ]


def _cited_payloads(candidates: list[dict[str, Any]], answer: str | None) -> list[dict[str, Any]]:
    """The candidates ``answer`` actually cited (all of them when it cited none).

    The same rule ``citation_payloads`` applies to a finished answer, applied to
    the payloads the stream already sent, so ``done.citations`` equals what
    ``POST /api/chat`` returns and what the transcript stores.
    """
    if not candidates:
        return []
    indexes = {
        int(number)
        for group in CITATION_RE.findall(answer or "")
        for number in _CITED_INDEX_RE.findall(group)
    }
    used = [payload for payload in candidates if int(payload.get("index") or 0) in indexes]
    return used or list(candidates)


def _citations_frame(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """The first frame of every stream: the retrieved candidates, labelled."""
    return {
        "type": "citations",
        "citations": list(candidates),
        "citations_scope": CITATIONS_SCOPE_RETRIEVED,
    }


def _incomplete_done(
    answer: str, conversation_id: str | None, candidates: list[dict[str, Any]]
) -> dict[str, Any]:
    """A ``done`` frame for a stream that never produced its own.

    ``incomplete`` is the signal: the turn did not finish normally, and
    ``message_id`` is empty because nothing was persisted.
    """
    return {
        "type": "done",
        "answer": answer,
        "citations": _cited_payloads(candidates, answer),
        "citations_scope": CITATIONS_SCOPE_CITED,
        "grounded": False,
        "refused": False,
        "degraded": False,
        "usage": {},
        "message_id": "",
        "conversation_id": conversation_id or "",
        "latency_ms": 0,
        "incomplete": True,
    }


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


async def _ingest(
    container: Container, data: bytes, filename: str, mime: str | None, title: str | None = None
) -> DocumentMeta:
    """Index bytes off the event loop; a document that cannot be read is a 400."""
    try:
        document = await run_in_threadpool(
            container.ingestor.ingest_bytes, data, filename, mime, title=title
        )
    except IngestionError as exc:
        raise ApiError(400, str(exc)) from exc
    container.invalidate_health()
    return DocumentMeta.model_validate(document)


def _search_snippet(text: str, query: str) -> str:
    """Up to ``SNIPPET_CHARS`` of ``text`` around the first place ``query`` matches.

    The whole phrase wins over a single word, and a long word over a short one:
    "the" matches everywhere and says nothing.
    """
    text = " ".join(text.split())
    terms = [query, *sorted(re.findall(r"\w+", query), key=len, reverse=True)]
    matches = (re.search(rf"\b{re.escape(term)}\b", text, re.IGNORECASE) for term in terms)
    match = next(filter(None, matches), None)
    middle = (match.start() + match.end()) // 2 if match else 0
    start = max(0, min(middle - SNIPPET_CHARS // 2, len(text) - SNIPPET_CHARS))
    end = start + SNIPPET_CHARS
    # Whole words only, unless the text has no spaces to cut at.
    if start:
        start = text.find(" ", start, middle) + 1 or start
    if end < len(text):
        end = max(text.rfind(" ", middle, end), 0) or end
    return ("..." if start else "") + text[start:end] + ("..." if end < len(text) else "")


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, default=str)}\n\n"


# --------------------------------------------------------------------------- #
# health
# --------------------------------------------------------------------------- #
@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health",
    responses={
        # Documented exception: a sick store is reported with a 503 that still
        # carries the health body (orchestration keys on the status code, the
        # body says which dependency failed) rather than the {detail, code}
        # envelope used by every other failure.
        503: {"model": HealthResponse, "description": "A dependency is unreachable."}
    },
)
def health(
    response: Response,
    container: Container = Depends(get_container),
) -> HealthResponse:
    settings = container.settings
    documents = chunks = 0
    db = "ok"
    index_error = getattr(container, "index_error", "")
    try:
        if not container.store.ping():
            raise RuntimeError("store ping failed")
        documents, chunks = container.health_counts()
        # The embedder can also change space while running (its provider failed).
        space = getattr(container.embedder, "space", None)
        if chunks and not index_error and container.store.vector_space() not in (None, space):
            index_error = "The search index was built with a different embedding model."
    except Exception:
        logger.exception("health probe could not reach the store")
        db = "error"
    if db != "ok":
        # A dead store is not a healthy service: orchestration keys on the code.
        response.status_code = 503
    return HealthResponse(
        status="ok" if db == "ok" else "degraded",
        version=API_VERSION,
        # LLM_MODEL may list several: name the one that answered, or is next.
        llm_model=str(getattr(container.generator, "model", "") or settings.llm_model),
        embed_model=settings.embed_model,
        embedder=getattr(container.embedder, "name", ""),
        gemini_enabled=settings.gemini_enabled,
        documents=documents,
        chunks=chunks,
        db=db,
        extensions=sorted(supported_extensions()),
        generator_degraded=settings.gemini_enabled
        and bool(getattr(container.generator, "degraded", False)),
        index_error=index_error,
    )


# --------------------------------------------------------------------------- #
# settings
# --------------------------------------------------------------------------- #
def _peer_is_loopback(request: Request) -> bool:
    """True when the TCP peer is this machine.

    The peer address comes from the socket (``scope["client"]``), never from
    ``X-Forwarded-For`` or ``X-Real-IP``: those are strings a client types, so
    trusting them would let anyone on the network write the owner's API key by
    sending one header. A request with no peer -- a Unix socket, a test
    transport that sets none -- is not loopback either.
    """
    peer = request.scope.get("client")
    host = (peer[0] if peer else "") or ""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    # ``::ffff:127.0.0.1`` is loopback arriving on a dual-stack socket, but
    # ``is_loopback`` is false for the IPv6 form, so unwrap it first.
    return (getattr(address, "ipv4_mapped", None) or address).is_loopback


def require_loopback(request: Request) -> None:
    """403 unless the request came from this machine."""
    if not _peer_is_loopback(request):
        logger.warning(
            "refused a settings write from %s", (request.scope.get("client") or ("?",))[0]
        )
        raise ApiError(403, SETTINGS_NOT_LOCAL_DETAIL)


def _gemini_client(request: Request) -> Any:
    """The HTTP client used to check a key. ``None`` outside the tests.

    The test suite puts an ``httpx.Client`` on a stub transport here so no test
    can reach Google by accident; production builds one per check and closes it.
    """
    return getattr(request.app.state, "gemini_http_client", None)


def _settings_payload(container: Container, models: list[str]) -> SettingsResponse:
    """The frozen settings body. The key is never part of it."""
    cfg = container.settings
    chosen = [name.strip() for name in cfg.llm_model.split(",") if name.strip()]
    configured = set(chosen)
    # A model the user already chose stays on the list even when Google no longer
    # offers it, so the picker never drops their own setting. An empty list means
    # we could not ask Google at all, and that stays empty.
    offered = [*models, *(name for name in chosen if name not in models)] if models else []
    return SettingsResponse(
        gemini_key_set=bool(cfg.gemini_api_key),
        gemini_key_hint=settings_service.key_hint(cfg.gemini_api_key),
        offline_mode=cfg.offline_mode,
        llm_model=cfg.llm_model,
        embeddings=cfg.embeddings,  # type: ignore[arg-type]
        models=[ModelOption(name=name, selected=name in configured) for name in offered],
        writable=settings_service.env_writable(cfg.env_path),
        # Everything here is applied to the running process before the response
        # is written, so there is never anything to restart for.
        needs_restart=False,
    )


def _available_models(request: Request, container: Container) -> list[str]:
    """Models the configured key may use, cached; ``[]`` when we cannot know."""
    cfg = container.settings
    if not cfg.gemini_enabled:
        return []
    return settings_service.models_for(
        cfg.gemini_api_key,
        timeout=min(cfg.request_timeout, settings_service.KEY_CHECK_TIMEOUT),
        client=_gemini_client(request),
    )


@router.get("/settings", response_model=SettingsResponse, summary="Read owner settings")
def read_settings(
    request: Request,
    container: Container = Depends(get_container),
) -> SettingsResponse:
    return _settings_payload(container, _available_models(request, container))


@router.put(
    "/settings",
    response_model=SettingsResponse,
    summary="Change owner settings",
    dependencies=[Depends(require_loopback)],
    responses={
        400: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
    },
)
def update_settings(
    request: Request,
    payload: SettingsUpdate,
    container: Container = Depends(get_container),
) -> SettingsResponse:
    """Validate, persist, then apply -- in that order, so a bad value changes nothing.

    The key is checked against Google before anything is written: a rejected
    key leaves both ``.env`` and the running process exactly as they were.
    """
    current = container.settings
    changes: dict[str, Any] = {}
    env_updates: dict[str, str] = {}
    key = ""
    checked_models: list[str] | None = None

    try:
        if payload.gemini_api_key is not None:
            key = settings_service.normalise_key(payload.gemini_api_key)
            changes["gemini_api_key"] = key or None
            env_updates["GEMINI_API_KEY"] = key
        if payload.offline_mode is not None:
            changes["offline_mode"] = payload.offline_mode
            env_updates["OFFLINE_MODE"] = "true" if payload.offline_mode else "false"
        if payload.llm_model is not None:
            models = settings_service.normalise_model_list(payload.llm_model)
            changes["llm_model"] = models
            env_updates["LLM_MODEL"] = models
        if payload.embeddings is not None:
            changes["embeddings"] = payload.embeddings
            env_updates["EMBEDDINGS"] = payload.embeddings

        if not changes:
            return _settings_payload(container, _available_models(request, container))

        # Build the new settings first: ``Settings.__post_init__`` rejects a
        # combination the rest of the app cannot run with.
        try:
            new_settings = dataclasses.replace(current, **changes)
        except ValueError as exc:
            raise ApiError(400, str(exc)) from None

        # Then the provider check: one request, whenever a key was given. It
        # runs even when the same request turns offline mode on -- typing a key
        # is a request to find out whether it works, and a key that is never
        # checked would sit there until the owner went online and got a
        # refusal instead of an answer.
        if key:
            checked_models = settings_service.list_models(
                key,
                timeout=min(current.request_timeout, settings_service.KEY_CHECK_TIMEOUT),
                client=_gemini_client(request),
            )

        if not settings_service.env_writable(current.env_path):
            raise ApiError(
                409,
                f"{current.env_path.name} cannot be written, so the change would be lost on "
                "the next restart. Fix the file's permissions and try again.",
            )
        settings_service.write_env(current.env_path, env_updates)
    except settings_service.SettingsError as exc:
        raise ApiError(exc.status_code, exc.detail) from None

    if payload.gemini_api_key is not None and current.gemini_api_key:
        # The replaced key's model list is no longer the answer to this
        # question. Only that key's entry: ``forget_models()`` with nothing
        # would also drop the list just fetched for the new one.
        settings_service.forget_models(current.gemini_api_key)
    settings_service.apply_runtime_settings(container, new_settings)
    if checked_models is None:
        checked_models = _available_models(request, container)
    return _settings_payload(container, checked_models)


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

    return await _ingest(container, data, filename, file.content_type)


@router.post(
    "/documents/text",
    response_model=DocumentMeta,
    status_code=201,
    summary="Index pasted text",
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
)
async def add_text(
    payload: TextRequest, container: Container = Depends(get_container)
) -> DocumentMeta:
    text = payload.text.strip()
    if not text:
        raise ApiError(400, "The text must not be blank.")
    title = (payload.title or "").strip() or " ".join(text.splitlines()[0].split())[:120]
    name = re.sub(r"[^\w -]+", " ", title)[:80].strip() or "Pasted text"
    return await _ingest(container, text.encode(), f"{name}.txt", "text/plain", title)


@router.post(
    "/documents/url",
    response_model=DocumentMeta,
    status_code=201,
    summary="Import a public web page, PDF or text file",
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
)
async def add_url(
    payload: UrlRequest, container: Container = Depends(get_container)
) -> DocumentMeta:
    try:
        page = await fetch_url(payload.url, container.settings.max_upload_bytes)
    except IngestionError as exc:
        raise ApiError(400, str(exc)) from exc
    return await _ingest(container, page.data, page.filename, page.mime)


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
        container.invalidate_health()
    except IngestionError as exc:
        unknown = str(exc).startswith("Unknown sample")
        raise ApiError(404 if unknown else 400, str(exc)) from exc
    return DocumentMeta.model_validate(document)


@router.get("/samples", response_model=SamplesResponse, summary="List bundled samples")
def list_samples(container: Container = Depends(get_container)) -> SamplesResponse:
    return SamplesResponse.model_validate(
        {"samples": container.ingestor.list_samples()}
    )


@router.patch(
    "/documents/{document_id}",
    response_model=DocumentMeta,
    summary="Rename a document",
    responses={
        404: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
)
def rename_document(
    document_id: str,
    payload: DocumentRename,
    container: Container = Depends(get_container),
) -> DocumentMeta:
    renamed = container.store.rename_document(document_id, payload.title)
    document = container.store.get_document(document_id) if renamed else None
    if document is None:
        raise ApiError(404, "Document not found.")
    return DocumentMeta.model_validate(document)


@router.get(
    "/documents/{document_id}/file",
    response_class=FileResponse,
    summary="Download the original file",
    responses={404: {"model": ErrorResponse}},
)
def document_file(
    document_id: str,
    container: Container = Depends(get_container),
) -> FileResponse:
    document = container.store.get_document(document_id)
    path = container.store.document_file(document_id)
    if document is None or path is None:
        raise ApiError(404, "The original file is not available.")
    # An uploaded HTML page must never run as one of ours: always a download,
    # never a type the browser would render.
    return FileResponse(
        path,
        media_type="application/octet-stream",
        filename=document["filename"],
        headers={"X-Content-Type-Options": "nosniff"},
    )


@router.get(
    "/search",
    response_model=SearchResponse,
    summary="Find passages by their words",
    responses={422: {"model": ErrorResponse}},
)
def search_passages(
    q: str = Query(..., min_length=1, max_length=200, description="Words to look for."),
    document_ids: list[str] | None = Query(None, max_length=50, description="Limit to these."),
    limit: int = Query(20, ge=1, le=100, description="How many passages to return."),
    container: Container = Depends(get_container),
) -> SearchResponse:
    q = q.strip()
    if not q:
        raise ApiError(422, "Enter a word to search for.")
    hits = container.store.keyword_search(q, top_k=limit, document_ids=document_ids)
    return SearchResponse(
        results=[
            SearchResult(
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                document_title=hit.document_title,
                page=hit.page,
                heading=hit.heading,
                snippet=_search_snippet(hit.text, q),
            )
            for hit in hits
        ]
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
    container.invalidate_health()
    return DeletedResponse(deleted=True)


@router.get(
    "/documents/{document_id}/chunks",
    response_model=DocumentChunks,
    summary="Read a document's passages, one page at a time",
    responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
)
def document_chunks(
    document_id: str,
    offset: int = Query(0, ge=0, description="How many passages to skip from the start."),
    limit: int = Query(20, ge=1, le=100, description="How many passages to return."),
    around: str | None = Query(
        None, description="A chunk id: return the page that contains it (overrides offset)."
    ),
    container: Container = Depends(get_container),
) -> DocumentChunks:
    document = container.store.get_document(document_id)
    if document is None:
        raise ApiError(404, "Document not found.")
    if around is not None:
        position = container.store.chunk_position(document_id, around)
        if position is None:
            raise ApiError(404, "Passage not found in this document.")
        offset = position // limit * limit
    total = document["chunk_count"]
    # Past the end there is nothing to read, and SQLite cannot bind an offset over 64 bits.
    rows = container.store.chunk_page(document_id, offset, limit) if offset < total else []
    return DocumentChunks(
        document=DocumentMeta.model_validate(document),
        chunks=[DocumentChunk.model_validate(row) for row in rows],
        total=total,
        offset=offset,
        limit=limit,
        has_more=offset + len(rows) < total,
    )


@router.get(
    "/documents/{document_id}/suggestions",
    response_model=SuggestionsResponse,
    summary="Questions worth asking about a document",
    responses={404: {"model": ErrorResponse}},
)
def document_suggestions(
    document_id: str,
    container: Container = Depends(get_container),
) -> SuggestionsResponse:
    document = container.store.get_document(document_id)
    if document is None:
        raise ApiError(404, "Document not found.")

    from ..rag.overview import suggest_questions

    chunks = container.store.all_chunks([document_id])
    return SuggestionsResponse(suggestions=suggest_questions(document["title"], chunks)[:4])


# --------------------------------------------------------------------------- #
# chat
# --------------------------------------------------------------------------- #
def _chat(container: Container, payload: ChatRequest) -> ChatResponse:
    """Blocking chat implementation, executed in the threadpool."""
    question = _question(container, payload)
    conversation_id = _conversation_or_404(container, payload.conversation_id)

    if _nothing_indexed(container, payload.document_ids):
        try:
            conversation_id, message_id = _persist_no_documents(
                container, conversation_id, question
            )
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
        conversation_id=result.conversation_id or conversation_id or "",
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
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def chat(
    payload: ChatRequest, container: Container = Depends(get_container)
) -> ChatResponse:
    return await run_in_threadpool(_chat, container, payload)


def _close_events(events: Any) -> None:
    """Close the pipeline generator, waiting out a step still running elsewhere."""
    while getattr(events, "gi_running", False):
        time.sleep(0.02)
    close = getattr(events, "close", None)
    if close is not None:
        close()


async def _sse_stream(
    container: Container, payload: ChatRequest, conversation_id: str | None, question: str
) -> AsyncIterator[str]:
    """SSE frames for one turn, always terminated by ``data: [DONE]``.

    Every blocking step -- the store probes, the pipeline generator, the
    persistence writes inside it -- is driven through the threadpool, so one
    slow stream never stalls the event loop.

    Frame order is part of the contract: one ``citations`` frame, zero or more
    ``token`` frames, one ``done`` frame, then the sentinel. The two frames a
    generator might not produce are synthesised at the end, so the order holds
    even when the pipeline yields nothing at all.
    """
    candidates: list[dict[str, Any]] = []
    streamed: list[str] = []
    seen_citations = False
    seen_done = False
    try:
        if await run_in_threadpool(_nothing_indexed, container, payload.document_ids):
            # Saved before the first frame, so a reader who leaves keeps the turn.
            try:
                conversation_id, message_id = await run_in_threadpool(
                    _persist_no_documents, container, conversation_id, question
                )
            except Exception:
                logger.exception("could not persist the no-documents refusal")
                seen_citations = True
                yield _sse(_citations_frame([]))
                yield _sse({"type": "error", "detail": STREAM_ERROR_DETAIL})
            else:
                seen_citations = True
                yield _sse(_citations_frame([]))
                streamed.append(NO_DOCUMENTS_ANSWER)
                yield _sse({"type": "token", "text": NO_DOCUMENTS_ANSWER})
                seen_done = True
                yield _sse(
                    {
                        "type": "done",
                        "answer": NO_DOCUMENTS_ANSWER,
                        "citations": [],
                        "citations_scope": CITATIONS_SCOPE_CITED,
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
                    kind = event.get("type")
                    if kind == "citations":
                        seen_citations = True
                        candidates = list(event.get("citations") or [])
                        event["citations_scope"] = CITATIONS_SCOPE_RETRIEVED
                    elif kind == "token":
                        streamed.append(str(event.get("text") or ""))
                    elif kind == "done":
                        seen_done = True
                        conversation_id = event.get("conversation_id") or conversation_id
                        # Candidates in, cited subset out: the same rule the
                        # HTTP response and the stored message follow.
                        event["citations"] = _cited_payloads(
                            candidates, event.get("answer")
                        )
                        event["citations_scope"] = CITATIONS_SCOPE_CITED
                    yield _sse(event)
            finally:
                # Closing an unfinished stream saves the turn. Shielded, because
                # a disconnect arrives as a cancellation, and off the event loop.
                with anyio.CancelScope(shield=True):
                    await run_in_threadpool(_close_events, events)
    except Exception:
        logger.exception("chat stream failed for conversation %s", conversation_id)
        # A failure after the pipeline's own ``done`` is not worth a second
        # terminal frame: the client already has the authoritative answer.
        if not seen_done:
            yield _sse({"type": "error", "detail": STREAM_ERROR_DETAIL})

    if not seen_citations:
        yield _sse(_citations_frame(candidates))
    if not seen_done:
        yield _sse(_incomplete_done("".join(streamed), conversation_id, candidates))
    yield "data: [DONE]\n\n"


@router.post(
    "/chat/stream",
    summary="Ask a question and stream the answer as SSE",
    response_class=StreamingResponse,
    responses={
        200: {"content": {"text/event-stream": {}}},
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
)
async def chat_stream(
    payload: ChatRequest,
    container: Container = Depends(get_container),
) -> StreamingResponse:
    # Resolve the question and the conversation before the stream opens so a
    # 404 (and a blank question's 400) is ordinary JSON rather than a broken
    # event stream. Verification reads SQLite, so it runs in the threadpool
    # too; the conversation itself is only created when a message is stored.
    question = _question(container, payload)
    conversation_id = await run_in_threadpool(
        _conversation_or_404, container, payload.conversation_id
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
    responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
)
def get_conversation(
    conversation_id: str,
    limit: int = Query(
        MESSAGE_PAGE_DEFAULT,
        ge=1,
        le=MESSAGE_PAGE_MAX,
        description=(
            f"How many messages to return, oldest first (default {MESSAGE_PAGE_DEFAULT}, "
            f"hard ceiling {MESSAGE_PAGE_MAX})."
        ),
    ),
    offset: int = Query(0, ge=0, description="How many messages to skip from the start."),
    container: Container = Depends(get_container),
) -> Conversation:
    conversation = container.store.get_conversation(conversation_id)
    if not conversation:
        raise ApiError(404, "Conversation not found.")
    rows = [
        raw
        for raw in (conversation.get("messages") or [])
        if raw.get("role") in {"user", "assistant"}
    ]
    total = len(rows)
    window = rows[offset : offset + limit]
    messages = [
        _message(raw, index) for index, raw in enumerate(window, start=offset + 1)
    ]
    payload: dict[str, Any] = {
        "id": str(conversation.get("id") or conversation_id),
        "title": str(conversation.get("title") or "New conversation"),
        "messages": messages,
        "total_messages": total,
        "limit": limit,
        "offset": offset,
        "has_more": offset + len(window) < total,
    }
    if conversation.get("created_at"):
        payload["created_at"] = conversation["created_at"]
    return Conversation.model_validate(payload)


@router.patch(
    "/conversations/{conversation_id}",
    response_model=ConversationSummary,
    summary="Rename a conversation",
    responses={
        404: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
)
def rename_conversation(
    conversation_id: str,
    payload: ConversationRename,
    container: Container = Depends(get_container),
) -> ConversationSummary:
    renamed = container.store.touch_conversation_title(conversation_id, payload.title)
    conversation = container.store.get_conversation(conversation_id) if renamed else None
    if conversation is None:
        raise ApiError(404, "Conversation not found.")
    return ConversationSummary(
        id=conversation["id"],
        title=conversation["title"],
        created_at=conversation["created_at"],
        message_count=len(conversation["messages"]),
    )


@router.delete(
    "/conversations/{conversation_id}",
    response_model=DeletedResponse,
    summary="Delete a conversation, its messages and their feedback",
    responses={404: {"model": ErrorResponse}},
)
def delete_conversation(
    conversation_id: str,
    container: Container = Depends(get_container),
) -> DeletedResponse:
    if not container.store.delete_conversation(conversation_id):
        raise ApiError(404, "Conversation not found.")
    return DeletedResponse(deleted=True)


@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    summary="Record thumbs up/down on an answer",
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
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
