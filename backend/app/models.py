"""Pydantic v2 schemas for the HTTP API.

These are the wire format. They are deliberately separate from the internal
dataclasses in `app.rag.types` so the retrieval layer can evolve without
breaking clients.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

API_VERSION = "1.0.0"

#: Default and hard ceiling for ``GET /api/conversations/{id}`` message paging.
#: A 10,000-message conversation was 5.6 MB of JSON in one response.
MESSAGE_PAGE_DEFAULT = 200
MESSAGE_PAGE_MAX = 1000


def _now() -> datetime:
    return datetime.now(UTC)


class DocumentMeta(BaseModel):
    """Public metadata for an ingested document."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    title: str
    mime: str = "text/plain"
    size_bytes: int = 0
    pages: int = 0
    chunk_count: int = 0
    created_at: datetime = Field(default_factory=_now)
    source: str = "upload"
    status: Literal["ready", "processing", "failed"] = "ready"
    #: True when the bytes matched an already-indexed document and nothing new
    #: was written. The record returned is the existing one.
    duplicate: bool = False
    #: True when ``GET /api/documents/{id}/file`` can serve the original.
    has_file: bool = False


#: A title a person typed: the length limits apply after stripping.
Title = Annotated[
    str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=120)
]


class DocumentRename(BaseModel):
    title: Title


class TextRequest(BaseModel):
    """Pasted text. The cap only validates the string; the body limit bites first."""

    text: str = Field(..., max_length=1024 * 1024, strict=True)
    title: str | None = Field(default=None, max_length=120, strict=True)


class UrlRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2000, strict=True)


class SearchResult(BaseModel):
    chunk_id: str
    document_id: str
    document_title: str
    page: int | None = None
    heading: str | None = None
    snippet: str


class SearchResponse(BaseModel):
    results: list[SearchResult] = Field(default_factory=list)


class DocumentList(BaseModel):
    documents: list[DocumentMeta]
    total_chunks: int = 0


class DocumentChunk(BaseModel):
    """One passage of a document, as stored."""

    id: str
    ordinal: int
    page: int | None = None
    heading: str | None = None
    text: str


class DocumentChunks(BaseModel):
    """One page of a document's passages."""

    document: DocumentMeta
    chunks: list[DocumentChunk]
    total: int
    offset: int
    limit: int
    has_more: bool


class SuggestionsResponse(BaseModel):
    suggestions: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    """A grounding reference. `index` is what the model writes as [n]."""

    index: int
    chunk_id: str
    document_id: str
    document_title: str
    page: int | None = None
    heading: str | None = None
    snippet: str
    score: float = 0.0


class RetrievalDebug(BaseModel):
    strategy: str = "hybrid"
    embedder: str = ""
    model: str = ""
    candidates: int = 0
    top_k: int = 0
    min_score: float = 0.0
    scores: list[float] = Field(default_factory=list)
    latency_ms: int = 0
    notes: list[str] = Field(default_factory=list)


#: One document id in a chat request filter: a non-blank string, nothing else.
DocumentId = Annotated[str, Field(strict=True, min_length=1)]


class ChatRequest(BaseModel):
    """One question.

    Every field is strict: ``top_k: "5"``, ``top_k: 2.0``, ``top_k: true``,
    ``include_debug: "yes"`` and ``document_ids: [""]`` were all coerced into
    something plausible, so a client with a bug got a 200 and a silently
    different retrieval instead of a 422. Pydantic's lax mode converts those;
    strict mode does not, and ``document_ids`` additionally rejects blank ids
    (an empty string matches no document, which silently changes the filter
    from "these documents" to "none of them").
    """

    question: str = Field(..., max_length=4000, strict=True)
    document_ids: list[DocumentId] | None = Field(
        default=None,
        max_length=50,
        description="Restrict retrieval to these documents. None = all.",
    )
    conversation_id: str | None = Field(default=None, min_length=1, strict=True)
    top_k: int | None = Field(default=None, ge=1, le=20, strict=True)
    include_debug: bool = Field(default=False, strict=True)

    @field_validator("question")
    @classmethod
    def _strip(cls, value: str) -> str:
        """Normalise whitespace; a blank question is a 400 from the route."""
        return value.strip()

    @field_validator("document_ids")
    @classmethod
    def _clean_document_ids(cls, value: list[str] | None) -> list[str] | None:
        """Strip each id and reject blanks, so a filter never means "nothing"."""
        if value is None:
            return None
        cleaned = [document_id.strip() for document_id in value]
        if any(not document_id for document_id in cleaned):
            raise ValueError("document_ids must not contain blank ids")
        return cleaned


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    conversation_id: str
    message_id: str
    grounded: bool = True
    refused: bool = False
    degraded: bool = False
    latency_ms: int = 0
    usage: dict[str, Any] = Field(default_factory=dict)
    debug: RetrievalDebug | None = None


class Message(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    citations: list[Citation] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_now)


class Conversation(BaseModel):
    id: str
    title: str = "New conversation"
    created_at: datetime = Field(default_factory=_now)
    messages: list[Message] = Field(default_factory=list)
    #: Messages in the whole conversation, not only the returned window.
    total_messages: int = 0
    #: The window that was returned, so a client can page without guessing.
    limit: int = MESSAGE_PAGE_DEFAULT
    offset: int = 0
    has_more: bool = False


class ConversationSummary(BaseModel):
    id: str
    title: str
    created_at: datetime = Field(default_factory=_now)
    message_count: int = 0


class ConversationRename(BaseModel):
    title: Title


class FeedbackRequest(BaseModel):
    """Thumbs up/down on one answer (strict, for the same reason as ChatRequest)."""

    message_id: str = Field(..., min_length=1, strict=True)
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=2000, strict=True)


class FeedbackResponse(BaseModel):
    ok: bool = True


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"] = "ok"
    version: str = API_VERSION
    llm_model: str = ""
    embed_model: str = ""
    embedder: str = ""
    gemini_enabled: bool = False
    documents: int = 0
    chunks: int = 0
    db: str = "ok"
    #: Upload types this server accepts, dot prefixed.
    extensions: list[str] = Field(default_factory=list)
    #: Gemini is on but its last call failed: answers are quoted passages for now.
    generator_degraded: bool = False
    #: Why questions may find nothing: the index does not fit the embedder.
    index_error: str = ""


#: Which index searches the library. Mirrors ``Settings.embeddings``.
EmbeddingsBackend = Literal["local", "gemini"]


class ModelOption(BaseModel):
    """One model the configured key may use."""

    name: str
    #: True when ``LLM_MODEL`` names it, so a client can tick it.
    selected: bool = False


class SettingsResponse(BaseModel):
    """The owner-editable settings.

    There is deliberately no field for the API key itself: the key is write
    only. ``gemini_key_hint`` is its last five characters, which is enough to
    tell two keys apart and not enough to use one.
    """

    gemini_key_set: bool = False
    gemini_key_hint: str = ""
    offline_mode: bool = False
    llm_model: str = ""
    embeddings: EmbeddingsBackend = "local"
    #: What the key can actually use, cached for about ten minutes; ``[]`` when
    #: there is no key, the app is offline, or Google could not be asked.
    models: list[ModelOption] = Field(default_factory=list)
    #: False when ``.env`` cannot be replaced: a change would not survive a restart.
    writable: bool = True
    #: Always false. Every change here takes effect immediately.
    needs_restart: bool = False


class SettingsUpdate(BaseModel):
    """A settings change. Every field is optional; omitted means "leave it".

    ``extra="forbid"`` so a misspelled field is a 422 rather than a silent
    no-op, and strict types for the same reason as :class:`ChatRequest`. The
    key is capped at 400 characters: a real one is ~40, and a megabyte of
    "key" has no business reaching the provider check.
    """

    model_config = ConfigDict(extra="forbid")

    #: A new key, or ``""`` to clear it and run fully offline.
    gemini_api_key: str | None = Field(default=None, max_length=400, strict=True)
    offline_mode: bool | None = Field(default=None, strict=True)
    llm_model: str | None = Field(default=None, max_length=400, strict=True)
    embeddings: EmbeddingsBackend | None = Field(default=None)


class ErrorResponse(BaseModel):
    detail: str
    code: str = "error"


class SampleRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=200, strict=True)


class SampleInfo(BaseModel):
    name: str
    title: str
    description: str = ""
    ingested: bool = False


class SamplesResponse(BaseModel):
    samples: list[SampleInfo] = Field(default_factory=list)


class DeletedResponse(BaseModel):
    deleted: bool = True


class ConversationListResponse(BaseModel):
    conversations: list[ConversationSummary] = Field(default_factory=list)
