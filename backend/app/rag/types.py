"""Core datatypes shared by the ingestion and retrieval layers.

Plain dataclasses on purpose: they cross module boundaries and must stay
cheap to construct inside tight loops (thousands of chunks per document).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Page:
    """One logical unit of a source document (a PDF page, an HTML section...)."""

    text: str
    number: int | None = None
    heading: str | None = None


@dataclass
class Chunk:
    """A retrievable slice of a document."""

    text: str
    ordinal: int
    page: int | None = None
    heading: str | None = None
    id: str | None = None
    document_id: str | None = None


@dataclass
class RetrievedChunk:
    """A chunk plus its relevance score and provenance."""

    chunk_id: str
    document_id: str
    document_title: str
    text: str
    ordinal: int = 0
    page: int | None = None
    heading: str | None = None
    #: Dense cosine similarity. This is the value ``MIN_SCORE`` filters on.
    score: float = 0.0
    dense_score: float = 0.0
    lexical_score: float = 0.0
    #: Dense/lexical blend used for *ordering* only; never compared to a floor.
    rank_score: float = 0.0
    #: Second-stage rerank score (see rag/rerank.py).
    rerank_score: float = 0.0


@dataclass
class Usage:
    """Token accounting returned by the LLM provider (best effort)."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "model": self.model,
        }


@dataclass
class GeneratedAnswer:
    """Raw model output before guardrails."""

    text: str
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    degraded: bool = False


@dataclass
class AnswerResult:
    """What the pipeline hands back to the API layer.

    Everything request-scoped lives here -- including the ids the API must
    return and the retrieval diagnostics -- because the pipeline itself is
    shared by every threadpool thread and must stay stateless.
    """

    answer: str
    contexts: list[RetrievedChunk] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    grounded: bool = True
    degraded: bool = False
    latency_ms: int = 0
    refused: bool = False
    notes: list[str] = field(default_factory=list)
    message_id: str = ""
    conversation_id: str = ""
    retrieval_debug: dict[str, Any] = field(default_factory=dict)
